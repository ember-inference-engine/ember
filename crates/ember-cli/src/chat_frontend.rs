//! Package chat-frontend selection: which renderer and which native output
//! parser a request uses.
//!
//! The selector is intentionally source-backed. A package's Qwen 3.8 or GLM 5.3
//! Jinja template is executed by the embedded engine (`ember_core::chat_jinja`)
//! rather than approximated. A package that declares neither a recognised
//! template nor a frontend marker is refused by name; it is never rendered with
//! Qwen `<|im_start|>` markers.
//!
//! DeepSeek V4.1 ships no Jinja template; its prompt format is a procedural
//! encoder. A patched package carries an authenticated package asset named
//! `deepseek_encoder` whose schema selects the renderer: `deepseek-encoder/2`
//! names the vendored native DSML encoder (`ember_core::dsml`, ported from
//! the pinned official reference at `vendor/deepseek-encoder/`, golden-tested
//! against the official vectors), and `deepseek-encoder/1` carries a Jinja
//! `chat_template` a package built for itself.
//!
//! A **raw official export** carries neither that asset nor the three patched
//! markers. For that package shape the DSML frontend is built from the
//! family's own constants: the same `deepseek-encoder/2` document the
//! packager would add, with the assistant, message-end and system markers the
//! encoder emits. The package's signed model identity must name V4.1; a
//! `｜Assistant｜` marker alone is not an identity. The package's authenticated
//! `tokenizer` must carry each marker as exactly one added token; otherwise
//! boot refuses with a typed error, because a split marker is not a control
//! token. A patched package keeps working and its signed asset values win. A
//! package that declares neither shape is refused by name — the encoder is
//! never invented for a different family.

use std::fmt;
use std::sync::Arc;

use crate::contract_stage::PackageContracts;
use crate::grammar_serve::GrammarRefusal;
use ember_core::chat::{ChatFormat, Message, RenderOptions, TemplateStyle};
use ember_core::chat_jinja::{ChatFamily, JinjaChatTemplate};
use ember_core::dsml::{
    DsmlEncoder, BUILTIN_ASSISTANT_MARKER, BUILTIN_MESSAGE_END_MARKER, BUILTIN_SYSTEM_MARKER,
};
use ember_core::tool_parser::NativeToolFormat;
use ember_core::Package;

/// The package's executable chat frontend.
#[derive(Clone)]
pub(crate) enum ChatFrontendKind {
    /// The pre-existing text renderers (reference/Qwen3.5 im_start, Gemma,
    /// Gemma 4, Mistral). They have no native frame parser.
    Legacy(ChatFormat),
    /// A package-provided native template executed by the embedded Jinja engine.
    Native(ChatFamily),
}

/// One boot's chat frontend. A refusal is stored rather than returned so a
/// package can still serve raw completion routes whose prompt is not rendered
/// by a chat template; any chat request that needs the template names the
/// refusal.
pub(crate) struct ChatFrontend {
    pub kind: ChatFrontendKind,
    pub style: TemplateStyle,
    jinja: Option<Arc<JinjaChatTemplate>>,
    /// The vendored DSML encoder, when a `deepseek-encoder/2` asset selected
    /// it. DeepSeek is the one family whose renderer is a procedural
    /// encoder, not a template.
    dsml: Option<Arc<ember_core::dsml::DsmlEncoder>>,
    /// The DSML encoder asset's declared separator. It documents what the
    /// encoder emits; the parser accepts both the official spaced spelling
    /// and the legacy unspaced one. Absent assets keep the historical space.
    dsml_tag_separator: String,
    refusal: Option<GrammarRefusal>,
}

/// A raw official DeepSeek V4.1 export's tokenizer cannot turn one of the
/// family's built-in markers into a control token. This is a **boot** refusal,
/// not a per-request one: the renderer marks every marker as a control-token
/// range, and `Tokenizer::encode_prompt` can only honour a marker that the
/// tokenizer carries as one added token. A package whose tokenizer splits the
/// marker would otherwise serve a prompt the model never saw.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BuiltinMarkerRefusal {
    marker: &'static str,
    found: usize,
}

impl BuiltinMarkerRefusal {
    /// The marker that failed the cross-check.
    #[cfg(test)]
    #[must_use]
    pub fn marker(&self) -> &'static str {
        self.marker
    }

    /// How many added-token entries carried the marker spelling (0 or >1).
    #[cfg(test)]
    #[must_use]
    pub fn found(&self) -> usize {
        self.found
    }
}

impl fmt::Display for BuiltinMarkerRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the raw DeepSeek V4.1 package's tokenizer carries {} added token(s) spelled {:?}; \
             the built-in encoder requires exactly one, because a marker split across ordinary \
             tokens is not a control token",
            self.found, self.marker
        )
    }
}

impl std::error::Error for BuiltinMarkerRefusal {}

impl ChatFrontend {
    /// Select the frontend the boot path uses, including the raw official
    /// DeepSeek V4.1 shape.
    ///
    /// A raw export has no `deepseek_encoder` asset and may carry no frontend
    /// marker. When the package's signed model identity names this family and
    /// no template/asset declares another renderer, the family's built-in
    /// encoder and its three markers are used. The signed assistant marker may
    /// be empty or already the V4.1 marker, but it never supplies the identity:
    /// `<｜Assistant｜>` is also a V3 spelling, so a non-V4.1 package keeps the
    /// base per-request refusal. Each marker must be exactly one added token
    /// in the package's authenticated `tokenizer`; otherwise this returns
    /// [`BuiltinMarkerRefusal`] and the caller refuses the boot. A patch, when
    /// present, is read by [`Self::select`] exactly as before and its values
    /// win.
    pub(crate) fn select_declared(
        template: Option<&str>,
        template_error: Option<&str>,
        assistant_marker: &str,
        encoder: Option<&[u8]>,
        raw_dsv41_family: bool,
        tokenizer: &ember_core::Tokenizer,
    ) -> std::result::Result<Self, BuiltinMarkerRefusal> {
        let template = template.filter(|text| !text.trim().is_empty());
        let dsml_marker =
            assistant_marker.contains("｜Assistant｜") || assistant_marker.contains("DSML");
        // The asset and the marker are signed declarations and keep priority.
        // A signed encoder asset is usable without a marker too: its values win
        // over the built-in description.
        if encoder.is_some()
            && template.is_none()
            && template_error.is_none()
            && assistant_marker.trim().is_empty()
        {
            return Ok(Self::deepseek(encoder, None));
        }
        // Built-in values apply only when neither is present, the package
        // declares no template either, and its signed identity names this
        // family. Marker shape is not an identity: `<｜Assistant｜>` is also a
        // V3 marker, so a non-V4.1 package falls through to the base
        // selection, which stores a per-request `external_encoder_required`
        // refusal instead of serving the V4.1 encoder or aborting the boot.
        if encoder.is_none()
            && template.is_none()
            && template_error.is_none()
            && raw_dsv41_family
            && (dsml_marker || assistant_marker.trim().is_empty())
        {
            return Self::builtin_dsv41(tokenizer);
        }
        Ok(Self::select_with_template_error(
            template,
            template_error,
            assistant_marker,
            encoder,
        ))
    }

    /// The frontend a raw official DeepSeek V4.1 export uses: the packager's
    /// own `deepseek-encoder/2` document plus the family's three markers,
    /// after proving the package tokenizer can encode each marker as one
    /// added token.
    fn builtin_dsv41(
        tokenizer: &ember_core::Tokenizer,
    ) -> std::result::Result<Self, BuiltinMarkerRefusal> {
        for marker in [
            BUILTIN_ASSISTANT_MARKER,
            BUILTIN_MESSAGE_END_MARKER,
            BUILTIN_SYSTEM_MARKER,
        ] {
            // The real V4.1 tokenizer flags BOS/EOS `special = true` but the
            // system and assistant markers `special = false`. `encode_prompt`
            // selects any added token by spelling, so "added, exactly once"
            // is the contract the renderer actually depends on; requiring the
            // `special` flag would refuse the real package.
            let found = tokenizer
                .added_tokens()
                .iter()
                .filter(|added| added.content == marker)
                .count();
            if found != 1 {
                return Err(BuiltinMarkerRefusal { marker, found });
            }
        }
        let encoder = DsmlEncoder::from_builtin_asset();
        let separator = encoder.tag_separator().to_owned();
        Ok(Self {
            kind: ChatFrontendKind::Native(ChatFamily::DeepSeekV41),
            style: dsml_style(),
            jinja: None,
            dsml: Some(Arc::new(encoder)),
            dsml_tag_separator: separator,
            refusal: None,
        })
    }

    /// Select the frontend from the package's own declarations. `template` is
    /// the authenticated `chat_template` asset; `assistant_marker` is the
    /// frontend contract's declared assistant marker.
    #[cfg(test)]
    pub fn select(template: Option<&str>, assistant_marker: &str, encoder: Option<&[u8]>) -> Self {
        Self::select_with_template_error(template, None, assistant_marker, encoder)
    }

    /// Select with a template that is present in the package but could not be
    /// read as UTF-8. That is a typed refusal, never a legacy fallback.
    fn select_with_template_error(
        template: Option<&str>,
        template_error: Option<&str>,
        assistant_marker: &str,
        encoder: Option<&[u8]>,
    ) -> Self {
        let template = template.filter(|text| !text.trim().is_empty());
        // The frontend contract's marker is authoritative for a family that
        // ships no Jinja template of its own. A DeepSeek marker always means
        // the external encoder, even if some other blob is present; a GLM
        // marker always means the GLM template.
        let marker_deepseek =
            assistant_marker.contains("｜Assistant｜") || assistant_marker.contains("DSML");
        if marker_deepseek {
            return Self::deepseek(encoder, template);
        }
        if let Some(error) = template_error {
            return Self {
                kind: ChatFrontendKind::Legacy(ChatFormat::Unknown),
                style: TemplateStyle {
                    format: ChatFormat::Unknown,
                    ..TemplateStyle::default()
                },
                jinja: None,
                dsml: None,
                dsml_tag_separator: " ".to_owned(),
                refusal: Some(GrammarRefusal::template(format!(
                    "the package's chat template is present but cannot be used: {error}"
                ))),
            };
        }
        if assistant_marker == "<|assistant|>" || assistant_marker.starts_with("<|assistant|>") {
            let Some(source) = template else {
                return Self {
                    kind: ChatFrontendKind::Native(ChatFamily::Glm53),
                    style: TemplateStyle::default(),
                    jinja: None,
                    dsml: None,
                    dsml_tag_separator: " ".to_owned(),
                    refusal: Some(GrammarRefusal::template(
                        "the package declares GLM 5.3 markers but ships no chat template; \
                         the GLM template is required",
                    )),
                };
            };
            if ChatFamily::detect(source) != Some(ChatFamily::Glm53) {
                return Self {
                    kind: ChatFrontendKind::Legacy(ChatFormat::Unknown),
                    style: TemplateStyle {
                        format: ChatFormat::Unknown,
                        ..TemplateStyle::default()
                    },
                    jinja: None,
                    dsml: None,
                    dsml_tag_separator: " ".to_owned(),
                    refusal: Some(GrammarRefusal::template(
                        "the frontend marker and the package's chat template name different \
                         families; a prompt is not rendered with either set of markers",
                    )),
                };
            }
            return match JinjaChatTemplate::compile(source) {
                Ok(jinja) => Self {
                    kind: ChatFrontendKind::Native(ChatFamily::Glm53),
                    style: TemplateStyle::of(source),
                    jinja: Some(Arc::new(jinja)),
                    dsml: None,
                    dsml_tag_separator: " ".to_owned(),
                    refusal: None,
                },
                Err(error) => Self {
                    kind: ChatFrontendKind::Native(ChatFamily::Glm53),
                    style: TemplateStyle::of(source),
                    jinja: None,
                    dsml: None,
                    dsml_tag_separator: " ".to_owned(),
                    refusal: Some(GrammarRefusal::template(format!(
                        "the package's GLM 5.3 chat template cannot be executed: {error}"
                    ))),
                },
            };
        }
        let native = template.and_then(ChatFamily::detect);
        if let Some(family) = native {
            if family == ChatFamily::DeepSeekV41 {
                return Self::deepseek(encoder, template);
            }
            if !assistant_marker.is_empty() {
                let agrees = match family {
                    ChatFamily::Qwen38 => assistant_marker.contains("<|im_start|>"),
                    ChatFamily::Glm53 => assistant_marker.contains("<|assistant|>"),
                    ChatFamily::DeepSeekV41 => {
                        assistant_marker.contains("｜Assistant｜")
                            || assistant_marker.contains("DSML")
                    }
                };
                if !agrees {
                    return Self {
                        kind: ChatFrontendKind::Legacy(ChatFormat::Unknown),
                        style: TemplateStyle {
                            format: ChatFormat::Unknown,
                            ..TemplateStyle::default()
                        },
                        jinja: None,
                        dsml: None,
                        dsml_tag_separator: " ".to_owned(),
                        refusal: Some(GrammarRefusal::template(
                            "the frontend marker and the package's chat template name different \
                             families; a prompt is not rendered with either set of markers",
                        )),
                    };
                }
            }
            // `native = template.and_then(ChatFamily::detect)`; `and_then`
            // returns `Some` only when `template` was `Some`, so this cannot
            // fire and the detected family always has its source.
            let source = template.expect("detect consumed a template");
            return match JinjaChatTemplate::compile(source) {
                Ok(jinja) => Self {
                    kind: ChatFrontendKind::Native(family),
                    style: TemplateStyle::of(source),
                    jinja: Some(Arc::new(jinja)),
                    dsml: None,
                    dsml_tag_separator: " ".to_owned(),
                    refusal: None,
                },
                Err(error) => Self {
                    kind: ChatFrontendKind::Native(family),
                    style: TemplateStyle::of(source),
                    jinja: None,
                    dsml: None,
                    dsml_tag_separator: " ".to_owned(),
                    refusal: Some(GrammarRefusal::template(format!(
                        "the package's {} chat template cannot be executed: {error}",
                        family_label(family)
                    ))),
                },
            };
        }

        if let Some(source) = template {
            let format = classify_legacy(source);
            if format != ChatFormat::Unknown {
                let marker_format = classify_marker(assistant_marker);
                // The authenticated template is the authority. A
                // marker/template disagreement is a typed refusal; the marker
                // never overrides the template's own family.
                if !assistant_marker.is_empty() && marker_format != format {
                    return Self {
                        kind: ChatFrontendKind::Legacy(ChatFormat::Unknown),
                        style: TemplateStyle {
                            format: ChatFormat::Unknown,
                            ..TemplateStyle::default()
                        },
                        jinja: None,
                        dsml: None,
                        dsml_tag_separator: " ".to_owned(),
                        refusal: Some(GrammarRefusal::template(
                            "the frontend marker and the package's chat template name different \
                             families; a prompt is not rendered with either set of markers",
                        )),
                    };
                }
                return Self {
                    kind: ChatFrontendKind::Legacy(format),
                    style: TemplateStyle::of(source),
                    jinja: None,
                    dsml: None,
                    dsml_tag_separator: " ".to_owned(),
                    refusal: None,
                };
            }
            return Self {
                kind: ChatFrontendKind::Legacy(ChatFormat::Unknown),
                style: TemplateStyle::of(source),
                jinja: None,
                dsml: None,
                dsml_tag_separator: " ".to_owned(),
                refusal: Some(GrammarRefusal::template(
                    "the package's chat template matches no supported family; \
                     a prompt is not rendered with another family's markers",
                )),
            };
        }

        // No template asset. The assistant marker is the package's own
        // declaration of its turn format; a recognised marker is not a silent
        // fallback. An empty or unknown marker is a typed refusal.
        let format = classify_marker(assistant_marker);
        if format != ChatFormat::Unknown {
            // The declared marker selects the renderer. Carry that format into
            // the style too: TemplateStyle::default() is ImStart and would
            // otherwise re-render a no-template Gemma/Mistral package with
            // Qwen markers.
            let style = match format {
                // These families have no thinking channel in their canonical
                // templates; the no-template path must not invent one.
                ChatFormat::Gemma | ChatFormat::Gemma4 | ChatFormat::Mistral => TemplateStyle {
                    format,
                    thinking_by_default: false,
                    reasoning_preamble: false,
                },
                _ => TemplateStyle {
                    format,
                    ..TemplateStyle::default()
                },
            };
            return Self {
                kind: ChatFrontendKind::Legacy(format),
                style,
                jinja: None,
                dsml: None,
                dsml_tag_separator: " ".to_owned(),
                refusal: None,
            };
        }
        if assistant_marker == "<|assistant|>" || assistant_marker.starts_with("<|assistant") {
            return Self {
                kind: ChatFrontendKind::Native(ChatFamily::Glm53),
                style: TemplateStyle::default(),
                jinja: None,
                dsml: None,
                dsml_tag_separator: " ".to_owned(),
                refusal: Some(GrammarRefusal::template(
                    "the package declares GLM 5.3 markers but ships no chat template; \
                     the GLM template is required",
                )),
            };
        }
        if assistant_marker.contains("｜Assistant｜") {
            return Self::deepseek(encoder, None);
        }
        Self {
            kind: ChatFrontendKind::Legacy(ChatFormat::Unknown),
            style: TemplateStyle {
                format: ChatFormat::Unknown,
                ..TemplateStyle::default()
            },
            jinja: None,
            dsml: None,
            dsml_tag_separator: " ".to_owned(),
            refusal: Some(GrammarRefusal::template(
                "the package declares no recognisable chat template or assistant marker; \
                 a prompt is not rendered with another family's markers",
            )),
        }
    }

    fn deepseek(encoder: Option<&[u8]>, _template: Option<&str>) -> Self {
        // The encoder asset is the authenticated interface, and it has two
        // schemas. `deepseek-encoder/2` selects the vendored native DSML
        // encoder (`ember_core::dsml`, ported from the pinned official
        // reference); `deepseek-encoder/1` carries a Jinja `chat_template` a
        // package built for itself. The shipped checkpoint snapshot has no
        // such asset, so a package that declares nothing fails closed by
        // name - the encoder is never invented here.
        let refused = |separator: &str, message: String| Self {
            kind: ChatFrontendKind::Native(ChatFamily::DeepSeekV41),
            style: dsml_style(),
            jinja: None,
            dsml: None,
            dsml_tag_separator: separator.to_owned(),
            refusal: Some(GrammarRefusal::external_encoder(message)),
        };
        let Some(encoder) = encoder else {
            return refused(
                " ",
                "DeepSeek V4.1 ships no Jinja chat template; an authenticated package \
                 asset `deepseek_encoder` (schema deepseek-encoder/2 for the vendored native \
                 DSML encoder, or deepseek-encoder/1 with a chat_template) is required"
                    .to_owned(),
            );
        };
        let parsed: serde_json::Value = match serde_json::from_slice(encoder) {
            Ok(value) => value,
            Err(error) => {
                return refused(
                    " ",
                    format!("the package's deepseek_encoder asset is not valid JSON: {error}"),
                )
            }
        };
        match parsed.get("schema").and_then(|value| value.as_str()) {
            Some("deepseek-encoder/2") => {
                match ember_core::dsml::DsmlEncoder::from_asset_doc(&parsed) {
                    Ok(enc) => {
                        let separator = enc.tag_separator().to_owned();
                        Self {
                            kind: ChatFrontendKind::Native(ChatFamily::DeepSeekV41),
                            style: dsml_style(),
                            jinja: None,
                            dsml: Some(Arc::new(enc)),
                            dsml_tag_separator: separator,
                            refusal: None,
                        }
                    }
                    Err(error) => refused(
                        " ",
                        format!("the package's deepseek_encoder asset is not valid: {error}"),
                    ),
                }
            }
            Some("deepseek-encoder/1") => {
                Self::deepseek_jinja(&parsed, |message| refused(" ", message))
            }
            _ => refused(
                " ",
                "the package's deepseek_encoder asset must declare schema \
                 \"deepseek-encoder/2\" (the vendored native DSML encoder) or \
                 \"deepseek-encoder/1\" (a package-provided Jinja chat_template)"
                    .to_owned(),
            ),
        }
    }

    /// The `deepseek-encoder/1` form: a package-shipped Jinja template.
    fn deepseek_jinja(parsed: &serde_json::Value, refused: impl Fn(String) -> Self) -> Self {
        let mut separator = " ".to_owned();
        if let Some(tag_separator) = parsed
            .get("tool_tag_separator")
            .and_then(|value| value.as_str())
        {
            separator = tag_separator.to_owned();
        }
        let source = parsed
            .get("chat_template")
            .and_then(|value| value.as_str())
            .filter(|text| !text.trim().is_empty());
        let Some(source) = source else {
            return refused(
                "the package's deepseek_encoder asset must declare schema \
                 deepseek-encoder/1 and a non-empty chat_template"
                    .to_owned(),
            );
        };
        if ChatFamily::detect(source) != Some(ChatFamily::DeepSeekV41) {
            return refused(
                "the package's deepseek_encoder chat_template does not name the DeepSeek/DSML \
                 family; any schema-valid template is not an encoder"
                    .to_owned(),
            );
        }
        match JinjaChatTemplate::compile(source) {
            Ok(jinja) => Self {
                kind: ChatFrontendKind::Native(ChatFamily::DeepSeekV41),
                style: TemplateStyle::of(source),
                jinja: Some(Arc::new(jinja)),
                dsml: None,
                dsml_tag_separator: separator,
                refusal: None,
            },
            Err(error) => refused(format!(
                "the package's deepseek_encoder chat_template cannot be executed: {error}"
            )),
        }
    }

    /// The native output parser this frontend declares, if any.
    pub fn native_format(&self) -> Option<NativeToolFormat> {
        match self.kind {
            ChatFrontendKind::Native(ChatFamily::Qwen38) => Some(NativeToolFormat::QwenCoder {
                wrapping_newlines: true,
                terminal_markers: vec!["<tool_call>".into()],
            }),
            ChatFrontendKind::Native(ChatFamily::Glm53) => Some(NativeToolFormat::GlmArgumentTags),
            ChatFrontendKind::Native(ChatFamily::DeepSeekV41) => Some(NativeToolFormat::Dsml {
                tag_separator: self.dsml_tag_separator.clone(),
            }),
            ChatFrontendKind::Legacy(_) => None,
        }
    }

    /// Whether this frontend is the native DeepSeek DSML encoder. The
    /// production recipe justifies prompt-control behavior only for this
    /// frontend; the other families keep their pre-recipe behavior.
    pub fn is_dsml(&self) -> bool {
        matches!(self.native_format(), Some(NativeToolFormat::Dsml { .. }))
    }

    /// The DSML tag separator this frontend renders with, for the package
    /// contract cross-check in [`load`]. `None` is a frontend that does not
    /// render DSML.
    fn dsml_tag_separator_declared(&self) -> Option<&str> {
        matches!(self.kind, ChatFrontendKind::Native(ChatFamily::DeepSeekV41))
            .then_some(self.dsml_tag_separator.as_str())
    }

    /// Whether the template's generation prompt opens a thinking block, so the
    /// generated text may carry reasoning before a `</think>` close. GLM's
    /// generation prompt always opens `<think>`; Qwen 3.8 follows
    /// `enable_thinking`; other families do not split.
    pub fn prompt_opens_thinking(&self, enable_thinking: Option<bool>) -> bool {
        match self.kind {
            ChatFrontendKind::Native(ChatFamily::Glm53) => true,
            ChatFrontendKind::Native(_) | ChatFrontendKind::Legacy(_) => {
                enable_thinking.unwrap_or(self.style.thinking_by_default)
            }
        }
    }

    pub fn is_native(&self) -> bool {
        matches!(self.kind, ChatFrontendKind::Native(_))
    }

    pub fn supports_images(&self) -> bool {
        match self.kind {
            ChatFrontendKind::Legacy(
                ChatFormat::ImStart | ChatFormat::Gemma | ChatFormat::Gemma4 | ChatFormat::Mistral,
            ) => true,
            ChatFrontendKind::Legacy(ChatFormat::Unknown | ChatFormat::DeepSeek) => false,
            ChatFrontendKind::Native(ChatFamily::Qwen38) => true,
            // DeepSeek V4.1's row-major image span is implemented for layout 7
            // . The encoder renders the image placeholder; serving
            // expands it into the declared span and refuses if the package's
            // layout or span is not staged.
            ChatFrontendKind::Native(ChatFamily::DeepSeekV41) => true,
            ChatFrontendKind::Native(_) => false,
        }
    }

    pub fn refusal(&self) -> Option<&GrammarRefusal> {
        self.refusal.as_ref()
    }

    /// Render a conversation through the selected frontend, with the
    /// control-token byte ranges when the frontend can name them.
    ///
    /// Only a range is a control token; the same spelling inside message
    /// content stays ordinary text. The Jinja frontends do not publish ranges,
    /// so their prompt is encoded with the historical whole-string tokenizer.
    pub fn render_prompt(
        &self,
        messages: &[Message],
        tools: Option<&[serde_json::Value]>,
        opts: &RenderOptions,
    ) -> Result<ember_core::dsml::RenderedPrompt, GrammarRefusal> {
        if let Some(refusal) = &self.refusal {
            return Err(refusal.clone());
        }
        match &self.kind {
            // The match guard `self.dsml.is_some()` is the `Some` proof for
            // this `expect`; a `None` encoder takes the `_` arm.
            ChatFrontendKind::Native(ChatFamily::DeepSeekV41) if self.dsml.is_some() => self
                .dsml
                .as_ref()
                .expect("the guard checked the encoder is present")
                .render_prompt(messages, tools, opts)
                .map_err(|error| GrammarRefusal::template(format!("dsml encoder: {error}"))),
            _ => self
                .render(messages, tools, opts)
                .map(|text| ember_core::dsml::RenderedPrompt {
                    text,
                    special_ranges: Vec::new(),
                    // A Jinja template publishes no control-token ranges, so
                    // the encoder cannot name the header's or the leading
                    // system preamble's end.
                    replay_end: None,
                    leading_system_end: None,
                }),
        }
    }

    /// Render only the messages after a proven DSML prefix.
    ///
    /// The admission cache calls this after it has proved that the covered
    /// messages and the render key are unchanged. Only the native DeepSeek
    /// encoder publishes the byte ranges and replay boundary a continuation
    /// needs; a Jinja template has neither, so the caller never asks one for a
    /// prefix. A misuse is a typed refusal rather than a silently different
    /// prompt.
    pub fn render_prompt_continuing(
        &self,
        messages: &[Message],
        start: usize,
        opts: &RenderOptions,
        prefix: &ember_core::dsml::RenderedPrefix,
        prefix_last_role: Option<&str>,
        declared_tools: bool,
    ) -> Result<ember_core::dsml::RenderedPrompt, GrammarRefusal> {
        if let Some(refusal) = &self.refusal {
            return Err(refusal.clone());
        }
        match &self.kind {
            ChatFrontendKind::Native(ChatFamily::DeepSeekV41) if self.dsml.is_some() => self
                .dsml
                .as_ref()
                .expect("the guard checked the encoder is present")
                .render_prompt_continuing(
                    messages,
                    start,
                    opts,
                    prefix,
                    prefix_last_role,
                    declared_tools,
                )
                .map_err(|error| GrammarRefusal::template(format!("dsml encoder: {error}"))),
            _ => Err(GrammarRefusal::template(
                "a rendered-prefix continuation is native DSML only",
            )),
        }
    }

    /// Render a conversation through the selected frontend.
    pub fn render(
        &self,
        messages: &[Message],
        tools: Option<&[serde_json::Value]>,
        opts: &RenderOptions,
    ) -> Result<String, GrammarRefusal> {
        if let Some(refusal) = &self.refusal {
            return Err(refusal.clone());
        }
        match &self.kind {
            ChatFrontendKind::Legacy(_) => ember_core::render_chat(messages, opts)
                .map_err(|error| GrammarRefusal::template(format!("chat template: {error}"))),
            // The match guard `self.dsml.is_some()` is the `Some` proof for
            // this `expect`; a `None` encoder takes the next arm.
            ChatFrontendKind::Native(ChatFamily::DeepSeekV41) if self.dsml.is_some() => self
                .dsml
                .as_ref()
                .expect("the guard checked the encoder is present")
                .render(messages, tools, opts)
                .map_err(|error| GrammarRefusal::template(format!("dsml encoder: {error}"))),
            ChatFrontendKind::Native(_) => {
                let Some(jinja) = &self.jinja else {
                    return Err(GrammarRefusal::template(
                        "the package's native chat template is not executable",
                    ));
                };
                jinja
                    .render(messages, tools, opts)
                    .map_err(|error| GrammarRefusal::template(format!("chat template: {error}")))
            }
        }
    }
}
/// The template style the vendored DSML encoder renders with: thinking mode
/// by default, an effort preamble in thinking mode, and the DSML turn markers.
///
/// The prompt encoder's own Python entry point takes `thinking_mode` as an
/// argument, and its `inference/generate.py` caller passes `"chat"`. The
/// serving front end is a different caller: the official Flare runtime defaults
/// both native DeepSeek encoders to thinking enabled and high effort
/// "DeepSeek V4 Flash";
/// `helios/src/frontend/deepseek.rs:156-157` inserts `thinking_mode: thinking`
/// when the request names neither switch). Prompt format is part of the model
/// contract, so an absent request control must produce the same prompt here.
/// An explicit `thinking: false` (or `--no-thinking`) still renders chat mode.
fn dsml_style() -> TemplateStyle {
    TemplateStyle {
        thinking_by_default: true,
        reasoning_preamble: true,
        format: ChatFormat::DeepSeek,
    }
}
fn family_label(family: ChatFamily) -> &'static str {
    match family {
        ChatFamily::Qwen38 => "Qwen 3.8",
        ChatFamily::Glm53 => "GLM 5.3",
        ChatFamily::DeepSeekV41 => "DeepSeek V4.1",
    }
}

/// Recognise only the legacy marker families. This is the exact set of
/// renderers `ember_core::chat::render` implements; anything else is `Unknown`.
fn classify_legacy(template: &str) -> ChatFormat {
    if template.contains("<start_of_turn>") {
        ChatFormat::Gemma
    } else if template.contains("<|turn>") {
        ChatFormat::Gemma4
    } else if template.contains("[INST]") {
        ChatFormat::Mistral
    } else if template.contains("<|im_start|>") {
        ChatFormat::ImStart
    } else {
        ChatFormat::Unknown
    }
}

fn classify_marker(marker: &str) -> ChatFormat {
    if marker.contains("<start_of_turn>") {
        ChatFormat::Gemma
    } else if marker.contains("<|turn>") {
        ChatFormat::Gemma4
    } else if marker.contains("[INST]") {
        ChatFormat::Mistral
    } else if marker.contains("<|im_start|>") {
        ChatFormat::ImStart
    } else {
        ChatFormat::Unknown
    }
}

fn decode_template_asset(bytes: Vec<u8>) -> Result<String, String> {
    String::from_utf8(bytes)
        .map_err(|error| format!("the chat_template asset is not valid UTF-8: {error}"))
}

/// Which renderer `FrontendSettings.prompt_encoder` names
/// (`runtime_package.proto:460-464`). `Unset` is a package that predates the
/// field; it keeps Ember's declaration-driven fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeclaredPromptEncoder {
    Unset,
    Jinja,
    DeepseekV4,
    DeepseekV41,
}

fn declared_prompt_encoder(
    settings: &ember_core::FrontendSettings,
) -> std::result::Result<DeclaredPromptEncoder, String> {
    match settings.prompt_encoder {
        None => Ok(DeclaredPromptEncoder::Unset),
        Some(0) => Ok(DeclaredPromptEncoder::Jinja),
        Some(1) => Ok(DeclaredPromptEncoder::DeepseekV4),
        Some(2) => Ok(DeclaredPromptEncoder::DeepseekV41),
        Some(other) => Err(format!(
            "the package declares unknown prompt_encoder {other}; the official runtime accepts \
             only 0 (Jinja), 1 (DeepSeek V4) and 2 (DeepSeek V4.1)"
        )),
    }
}

/// A frontend that boots but refuses every chat render with `reason`. Used for
/// a package whose own `FrontendSettings` names a renderer this build cannot
/// reproduce; refusing is safer than silently rendering another family's
/// markers.
fn refused_frontend(reason: &str) -> ChatFrontend {
    ChatFrontend {
        kind: ChatFrontendKind::Legacy(ChatFormat::Unknown),
        style: TemplateStyle {
            format: ChatFormat::Unknown,
            ..TemplateStyle::default()
        },
        jinja: None,
        dsml: None,
        dsml_tag_separator: " ".to_owned(),
        refusal: Some(GrammarRefusal::template(reason.to_owned())),
    }
}

/// Build a frontend from the package's authenticated assets and tokenizer.
///
/// The package's own `FrontendSettings.prompt_encoder` selects the renderer
/// when present. A raw official DeepSeek V4.1 export has no encoder asset and
/// no frontend marker; the family's built-in encoder is selected after the
/// tokenizer cross-check. Every other package keeps the existing
/// declaration-driven selection. The only error is [`BuiltinMarkerRefusal`]: a
/// raw family package whose own tokenizer cannot encode a built-in marker as
/// one added token refuses the boot rather than serving a split control marker.
pub(crate) fn load(
    package: &mut Package,
    contracts: &PackageContracts,
    tokenizer: &ember_core::Tokenizer,
) -> std::result::Result<ChatFrontend, BuiltinMarkerRefusal> {
    let (template, template_error) = match package.asset("chat_template") {
        Ok(_) => match package.read_blob("chat_template") {
            Ok(bytes) => match decode_template_asset(bytes) {
                Ok(text) => (Some(text), None),
                Err(error) => (None, Some(error)),
            },
            Err(error) => (
                None,
                Some(format!("the chat_template asset cannot be read: {error}")),
            ),
        },
        Err(error) if error.to_string().contains("no asset chat_template") => (None, None),
        Err(error) => (
            None,
            Some(format!(
                "the chat_template asset cannot be inspected: {error}"
            )),
        ),
    };
    // A declared-but-unreadable encoder (digest mismatch, unauthenticated
    // payload, short read) is a typed refusal naming the container error; it
    // must not be flattened into "absent", which would point the operator at
    // the wrong fix.
    let (encoder, encoder_error) = match package.read_blob("deepseek_encoder") {
        Ok(bytes) => (Some(bytes), None),
        Err(error) => match encoder_read_error(&error.to_string()) {
            None => (None, None),
            Some(message) => (None, Some(message)),
        },
    };
    let marker = &contracts.model.frontend.assistant_marker;
    // `FrontendSettings.prompt_encoder` is the package's own selector
    // (`helios/src/frontend/mod.rs:134-140,385-409`). Ember's fallback below
    // infers the family from signed identity only for packages that predate
    // the field; a declared selector must win, including its refusals.
    if let Some(encoding) = contracts.frontend.template_encoding {
        if encoding != 0 {
            return Ok(refused_frontend(
                "the package declares template_encoding TOKEN_SEGMENTS; Ember renders text \
                 templates only, and a token-segment template rendered as text would feed the \
                 model the wrong prompt",
            ));
        }
    }
    let declared = match declared_prompt_encoder(&contracts.frontend) {
        Ok(declared) => declared,
        Err(reason) => return Ok(refused_frontend(&reason)),
    };
    match declared {
        DeclaredPromptEncoder::Jinja => {
            if template.is_none() && template_error.is_none() {
                return Ok(refused_frontend(
                    "the package declares prompt_encoder JINJA but ships no chat_template \
                     asset; the official runtime requires the template for that encoder",
                ));
            }
            // PROMPT_JINJA: the template asset is the renderer, never a
            // built-in encoder, even for a package whose identity names
            // DeepSeek. The `deepseek_encoder` asset is an Ember/packager
            // invention with no official counterpart; a declared Jinja
            // encoder ignores it rather than letting it select DSML.
            return Ok(ChatFrontend::select_declared(
                template.as_deref(),
                template_error.as_deref(),
                marker,
                None,
                false,
                tokenizer,
            )
            .unwrap_or_else(|refusal| refused_frontend(&refusal.to_string())));
        }
        DeclaredPromptEncoder::DeepseekV41 => {
            if template.is_some() || template_error.is_some() {
                return Ok(refused_frontend(
                    "the package declares prompt_encoder DEEPSEEK_V41 and also ships a \
                     chat_template asset; the official runtime refuses an encoder that does not \
                     use the template",
                ));
            }
            if let Some(error) = encoder_error {
                return Ok(refused_frontend(&error));
            }
            let front = match encoder.as_deref() {
                Some(bytes) => ChatFrontend::deepseek(Some(bytes), None),
                None => ChatFrontend::builtin_dsv41(tokenizer)?,
            };
            if front.refusal().is_some() {
                return Ok(front);
            }
            if !front.is_dsml() {
                // `prompt_encoder=2` names the procedural encoder. A
                // `deepseek-encoder/1` Jinja asset is not that encoder, and
                // rendering it under the declared selector would serve a
                // prompt the official runtime never produces.
                return Ok(refused_frontend(
                    "the package declares prompt_encoder DEEPSEEK_V41 but its deepseek_encoder \
                     asset does not select the native DSML encoder; schema deepseek-encoder/2 \
                     is required for this selector",
                ));
            }
            if let Some(tools) = &contracts.model.frontend.tools {
                if tools.kind != 3 {
                    return Ok(refused_frontend(&format!(
                        "the package declares tool parser kind {}; the DeepSeek V4.1 frontend \
                         implements the DSML parser (kind 3), and rendering another family's \
                         tool grammar would feed the model a prompt it was not trained on",
                        tools.kind
                    )));
                }
                if tools.wrapping_newlines != 0 {
                    return Ok(refused_frontend(
                        "the package declares wrapping_newlines for the DSML tool parser; the \
                         official DSML parser accepts only 0",
                    ));
                }
                if let Some(separator) = front.dsml_tag_separator_declared() {
                    if separator != tools.tag_separator {
                        return Ok(refused_frontend(&format!(
                            "the package's tool parser declares tag_separator {:?} but its \
                             DeepSeek encoder emits {:?}; one of the two declarations is \
                             wrong and the prompt would not match the parser",
                            tools.tag_separator, separator
                        )));
                    }
                }
            }
            // Every declared turn terminator is control syntax in the
            // official parser; it must be one added token in this package's
            // tokenizer, or a reply would end on ordinary text.
            for marker in &contracts.model.frontend.message_end_markers {
                if marker.is_empty() {
                    continue;
                }
                let found = tokenizer
                    .added_tokens()
                    .iter()
                    .filter(|added| added.content == *marker)
                    .count();
                if found != 1 {
                    return Ok(refused_frontend(&format!(
                        "the package declares message_end_marker {marker:?}, but its \
                         tokenizer carries {found} added token(s) with that spelling; the \
                         marker is not control syntax"
                    )));
                }
            }
            return Ok(front);
        }
        DeclaredPromptEncoder::DeepseekV4 => {
            return Ok(refused_frontend(
                "the package declares prompt_encoder DEEPSEEK_V4; Ember implements the V4.1 \
                 encoder only, and a V4 prompt rendered with V4.1 markers would be wrong",
            ));
        }
        DeclaredPromptEncoder::Unset => {}
    }
    if let Some(error) = encoder_error {
        // The package declares a deepseek_encoder asset that cannot be read.
        // Refuse by name before any template selection could render another
        // family's markers for a DeepSeek-shaped request.
        return Ok(ChatFrontend {
            kind: ChatFrontendKind::Native(ChatFamily::DeepSeekV41),
            style: dsml_style(),
            jinja: None,
            dsml: None,
            dsml_tag_separator: " ".to_owned(),
            refusal: Some(GrammarRefusal::external_encoder(error)),
        });
    }
    ChatFrontend::select_declared(
        template.as_deref(),
        template_error.as_deref(),
        marker,
        encoder.as_deref(),
        package_is_dsv41(package, contracts),
        tokenizer,
    )
}

/// Whether the package's own signed identity names the DeepSeek V4.1 family.
///
/// The check is deliberately narrow. It is evaluated for every package at
/// [`load`], but it only gates the built-in frontend; that frontend then
/// cross-checks the package tokenizer. It never treats a marker as identity:
/// `<｜Assistant｜>` is also a V3 spelling, and a broad "DeepSeek" match would
/// let a V3 package reach the V4.1 encoder.
fn package_is_dsv41(package: &Package, contracts: &PackageContracts) -> bool {
    if is_dsv41_identity(&contracts.serving_model_id) {
        return true;
    }
    if let Some(payload2) = package.payload2_shared() {
        if is_dsv41_identity(&payload2.model_identity) {
            return true;
        }
    }
    if let Ok(metadata) = package.metadata() {
        if let Ok(facts) = metadata.facts() {
            if let Some(base) = &facts.info.base {
                if is_dsv41_identity(&base.id) || is_dsv41_architecture(&base.arch) {
                    return true;
                }
            }
        }
    }
    false
}

/// The model-id spellings of the DeepSeek V4.1 family. The official exporter's
/// plan and serving contract both name the checkpoint (`DeepSeek-V4.1-Flash-…`);
/// the variants cover the separators a producer has used.
fn is_dsv41_identity(identity: &str) -> bool {
    let identity = identity.to_ascii_lowercase();
    [
        "deepseek-v4.1",
        "deepseek_v4.1",
        "deepseekv4.1",
        "deepseek-v41",
        "deepseek_v41",
        "dsv41",
    ]
    .iter()
    .any(|needle| identity.contains(needle))
}

/// The checkpoint's own `architectures[0]`, when a format 4/6 package carries
/// it. Payload-2 has no architecture field; its `model_identity` is the
/// signal there.
fn is_dsv41_architecture(arch: &str) -> bool {
    arch.eq_ignore_ascii_case("DeepseekV4ForCausalLM")
}

/// Classify a `deepseek_encoder` read failure: `None` when the package
/// declares no encoder asset (an ordinary text package), or the typed
/// refusal message when an asset is declared but cannot be read. Flattening
/// the second into the first would tell the operator to add an asset the
/// package already carries.
fn encoder_read_error(error: &str) -> Option<String> {
    if error.contains("no asset deepseek_encoder") {
        None
    } else {
        Some(format!(
            "the deepseek_encoder asset cannot be read: {error}"
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const QWEN_MARKERS: &str = "<|im_start|>system\n# Tools\n<function=example_function_name>";
    const GLM_MARKERS: &str = "[gMASK]<sop><|assistant|><arg_key>";

    /// The exact 303-byte document `packager dsv41-encoder` writes. It is the
    /// patched package's `deepseek_encoder` asset and the raw path's built-in
    /// description; the equivalence test compares both paths against this one
    /// tokenizer.
    const DSV41_OFFICIAL_ASSET: &str =
        include_str!("../../../fixtures/deepseek/encoder/deepseek_encoder.official.json");

    /// The real DeepSeek V4.1 recipe tokenizer, frozen by the fixture generator.
    const DSV41_TOKENIZER_ZST: &[u8] =
        include_bytes!("../../../fixtures/deepseek/recipe/tokenizer.json.zst");

    fn dsv41_tokenizer() -> ember_core::Tokenizer {
        let bytes = zstd::stream::decode_all(DSV41_TOKENIZER_ZST)
            .expect("the frozen DSV41 tokenizer decompresses");
        ember_core::Tokenizer::from_json(&bytes).expect("the frozen DSV41 tokenizer parses")
    }

    /// A synthetic tokenizer carrying exactly the supplied added tokens, for
    /// the boot-refusal boundary. The base vocabulary is empty because the
    /// cross-check reads the added table, which is the table
    /// `Tokenizer::encode_prompt` uses for a control-token range.
    fn tokenizer_with_added(contents: &[(&str, u32)]) -> ember_core::Tokenizer {
        let added: Vec<serde_json::Value> = contents
            .iter()
            .map(|(content, id)| {
                serde_json::json!({
                    "id": id,
                    "content": content,
                    "special": false,
                })
            })
            .collect();
        let doc = serde_json::json!({
            "added_tokens": added,
            "model": {"vocab": {}},
            "pre_tokenizer": null,
        });
        ember_core::Tokenizer::from_json(&serde_json::to_vec(&doc).unwrap())
            .expect("the synthetic tokenizer parses")
    }

    fn message(role: &str, content: &str) -> Message {
        Message {
            role: role.to_owned(),
            content: content.to_owned(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    fn weather_tool() -> serde_json::Value {
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string", "description": "City name"}
                    },
                    "required": ["location"]
                }
            }
        })
    }

    /// The six serving shapes covered here. Each case is rendered through
    /// both frontends and encoded with the same package tokenizer.
    fn dsv41_conversation_cases() -> Vec<(
        &'static str,
        Vec<Message>,
        Option<Vec<serde_json::Value>>,
        RenderOptions,
    )> {
        let mut tool_call = Message::assistant("I will look it up.");
        tool_call
            .tool_calls
            .push(ember_core::chat::ToolCallMessage {
                id: Some("call_1".into()),
                name: "get_weather".into(),
                arguments: serde_json::json!({"location": "Paris"}),
            });
        let mut tool_result = message("tool", "{\"temperature_c\":21}");
        tool_result.tool_call_id = Some("call_1".into());
        let mut reasoning = Message::assistant("The answer is 42.");
        reasoning.reasoning = Some("Six times seven is forty-two.".into());
        let mut first_turn = Message::assistant("Four.");
        first_turn.reasoning = Some("Two plus two.".into());

        let base = RenderOptions {
            style: dsml_style(),
            ..RenderOptions::default()
        };
        let keep_reasoning = RenderOptions {
            preserve_thinking: Some(true),
            ..base.clone()
        };
        vec![
            (
                "plain",
                vec![Message::user("Hello there.")],
                None,
                base.clone(),
            ),
            (
                "system",
                vec![
                    Message::system("You are a helpful assistant."),
                    Message::user("Name the capital of France."),
                ],
                None,
                base.clone(),
            ),
            (
                "tools",
                vec![
                    Message::system("You are a helpful assistant."),
                    Message::user("What is the weather in Paris?"),
                ],
                Some(vec![weather_tool()]),
                base.clone(),
            ),
            (
                "tool results",
                vec![
                    Message::system("You are a helpful assistant."),
                    Message::user("What is the weather in Paris?"),
                    tool_call,
                    tool_result,
                ],
                Some(vec![weather_tool()]),
                base.clone(),
            ),
            (
                "reasoning",
                vec![
                    Message::user("What is six times seven?"),
                    reasoning,
                    Message::user("And plus zero?"),
                ],
                None,
                keep_reasoning.clone(),
            ),
            (
                "multi-turn",
                vec![
                    Message::system("Be brief."),
                    Message::user("What is two plus two?"),
                    first_turn,
                    Message::user("And three plus three?"),
                    Message::assistant("Six."),
                    Message::user("Thanks."),
                ],
                None,
                keep_reasoning,
            ),
        ]
    }

    #[test]
    fn a_qwen_marker_template_is_native_and_executable() {
        let front = ChatFrontend::select(
            Some("{{ messages }}<function=example_function_name>"),
            "<|im_start|>assistant\n",
            None,
        );
        assert!(front.is_native());
        assert!(front.refusal().is_none());
        assert!(matches!(
            front.native_format(),
            Some(NativeToolFormat::QwenCoder {
                wrapping_newlines: true,
                ..
            })
        ));
    }

    #[test]
    fn a_glm_marker_template_is_native_and_never_im_start() {
        let front = ChatFrontend::select(Some(GLM_MARKERS), "<|assistant|>", None);
        assert!(front.is_native());
        assert!(front.refusal().is_none());
        assert!(matches!(
            front.native_format(),
            Some(NativeToolFormat::GlmArgumentTags)
        ));
        assert_eq!(front.style.format, ChatFormat::Unknown);
    }

    #[test]
    fn an_absent_or_unknown_template_is_refused_not_im_start() {
        for (template, marker) in [(None, ""), (Some("nonsense"), ""), (None, "<weird>")] {
            let front = ChatFrontend::select(template, marker, None);
            assert_eq!(front.style.format, ChatFormat::Unknown);
            assert!(front.refusal().is_some(), "{template:?} {marker:?}");
            assert!(!front.is_native());
        }
    }

    #[test]
    fn an_absent_template_with_a_declared_im_start_marker_is_explicit() {
        let front = ChatFrontend::select(None, "<|im_start|>assistant\n", None);
        assert!(matches!(
            front.kind,
            ChatFrontendKind::Legacy(ChatFormat::ImStart)
        ));
        assert!(front.refusal().is_none());
    }

    #[test]
    fn deepseek_without_the_encoder_asset_fails_closed_by_name() {
        let front = ChatFrontend::select(None, "<｜Assistant｜>", None);
        assert!(front.is_native());
        let refusal = front.refusal().expect("typed refusal");
        assert_eq!(refusal.code(), "external_encoder_required");
        assert!(refusal.message().contains("deepseek_encoder"));
    }

    #[test]
    fn the_dsv41_identity_spellings_are_narrow() {
        for identity in [
            "DeepSeek-V4.1-Flash-1017",
            "deepseek-ai/DeepSeek-V4.1-Flash-1017-FLARE",
            "DeepSeek_V4.1",
            "dsv41-mini",
        ] {
            assert!(is_dsv41_identity(identity), "{identity}");
        }
        for identity in ["DeepSeek-V3.1", "Qwen3.8-Flash", "gemma-4-E2B-it", ""] {
            assert!(!is_dsv41_identity(identity), "{identity}");
        }
        assert!(is_dsv41_architecture("DeepseekV4ForCausalLM"));
        assert!(!is_dsv41_architecture("Qwen3ForCausalLM"));
    }

    /// The acceptance fixture: a raw official export (no asset, no marker) and
    /// a patched copy (303-byte asset + the three markers) select the same
    /// encoder and produce byte-identical prompts and token ids for plain,
    /// system, tools, tool-result, reasoning and multi-turn conversations.
    #[test]
    fn a_raw_official_dsv41_package_boots_and_renders_like_the_patched_one() {
        let tokenizer = dsv41_tokenizer();
        let raw = ChatFrontend::select_declared(
            None,
            None,
            "",
            None,
            is_dsv41_identity("DeepSeek-V4.1-Flash-1017"),
            &tokenizer,
        )
        .expect("a raw official DSV41 export boots");
        let patched = ChatFrontend::select_declared(
            None,
            None,
            ember_core::dsml::BUILTIN_ASSISTANT_MARKER,
            Some(DSV41_OFFICIAL_ASSET.as_bytes()),
            false,
            &tokenizer,
        )
        .expect("a patched DSV41 package boots");
        for front in [&raw, &patched] {
            assert!(front.refusal().is_none(), "{:?}", front.refusal());
            assert!(front.is_dsml());
            assert!(matches!(
                front.native_format(),
                Some(NativeToolFormat::Dsml { ref tag_separator }) if tag_separator == " "
            ));
        }
        for (label, messages, tools, opts) in dsv41_conversation_cases() {
            let raw_prompt = raw
                .render_prompt(&messages, tools.as_deref(), &opts)
                .unwrap_or_else(|error| panic!("{label}: raw: {error}"));
            let patched_prompt = patched
                .render_prompt(&messages, tools.as_deref(), &opts)
                .unwrap_or_else(|error| panic!("{label}: patched: {error}"));
            assert_eq!(raw_prompt, patched_prompt, "{label}: prompt bytes differ");
            let raw_ids = tokenizer
                .encode_prompt(&raw_prompt.text, &raw_prompt.special_ranges)
                .unwrap_or_else(|error| panic!("{label}: raw tokenizer: {error}"));
            let patched_ids = tokenizer
                .encode_prompt(&patched_prompt.text, &patched_prompt.special_ranges)
                .unwrap_or_else(|error| panic!("{label}: patched tokenizer: {error}"));
            assert_eq!(raw_ids, patched_ids, "{label}: token ids differ");
            assert!(!raw_ids.is_empty(), "{label}: prompt encoded to no tokens");
        }
    }

    /// A patched package's signed asset is the authority: the raw fallback's
    /// tokenizer cross-check is not applied and the asset's separator reaches
    /// the parser unchanged.
    #[test]
    fn a_patched_dsv41_package_keeps_its_asset_values() {
        let tokenizer = tokenizer_with_added(&[]);
        let asset =
            r#"{"schema":"deepseek-encoder/2","encoder":"deepseek-v4.1","tool_tag_separator":"~"}"#;
        // Both the normal patched shape (marker + asset) and an asset without a
        // marker use the signed asset, never the raw fallback.
        for marker in ["", ember_core::dsml::BUILTIN_ASSISTANT_MARKER] {
            let front = ChatFrontend::select_declared(
                None,
                None,
                marker,
                Some(asset.as_bytes()),
                false,
                &tokenizer,
            )
            .expect("the asset path does not need the raw marker cross-check");
            assert!(
                front.refusal().is_none(),
                "{marker:?}: {:?}",
                front.refusal()
            );
            assert!(matches!(
                front.native_format(),
                Some(NativeToolFormat::Dsml { tag_separator }) if tag_separator == "~"
            ));
        }
    }

    /// A raw family package whose tokenizer does not carry a built-in marker as
    /// exactly one added token refuses the boot with a typed error naming the
    /// marker and the count. A missing marker and a duplicated spelling both
    /// fail; the renderer would otherwise emit a control range that the
    /// tokenizer cannot encode as one token.
    /// `FrontendSettings.prompt_encoder` is the package's selector; the
    /// runtime refuses an unknown value rather than falling back to identity
    /// inference (`helios/src/frontend/mod.rs:145-157`).
    #[test]
    fn the_declared_prompt_encoder_selects_the_renderer_and_refuses_unknown_values() {
        let with = |value: Option<u64>| ember_core::FrontendSettings {
            prompt_encoder: value,
            ..ember_core::FrontendSettings::default()
        };
        assert_eq!(
            declared_prompt_encoder(&with(None)),
            Ok(DeclaredPromptEncoder::Unset)
        );
        assert_eq!(
            declared_prompt_encoder(&with(Some(0))),
            Ok(DeclaredPromptEncoder::Jinja)
        );
        assert_eq!(
            declared_prompt_encoder(&with(Some(1))),
            Ok(DeclaredPromptEncoder::DeepseekV4)
        );
        assert_eq!(
            declared_prompt_encoder(&with(Some(2))),
            Ok(DeclaredPromptEncoder::DeepseekV41)
        );
        let error = declared_prompt_encoder(&with(Some(9))).unwrap_err();
        assert!(error.contains("unknown prompt_encoder 9"), "{error}");
    }

    #[test]
    fn a_raw_dsv41_marker_that_is_not_one_token_refuses_the_boot() {
        use ember_core::dsml::{
            BUILTIN_ASSISTANT_MARKER, BUILTIN_MESSAGE_END_MARKER, BUILTIN_SYSTEM_MARKER,
        };
        let complete: [(&str, u32); 3] = [
            (BUILTIN_ASSISTANT_MARKER, 0),
            (BUILTIN_MESSAGE_END_MARKER, 1),
            (BUILTIN_SYSTEM_MARKER, 2),
        ];
        for (label, contents, expected_marker, expected_found) in [
            (
                "missing assistant",
                vec![
                    (BUILTIN_MESSAGE_END_MARKER, 1u32),
                    (BUILTIN_SYSTEM_MARKER, 2),
                ],
                BUILTIN_ASSISTANT_MARKER,
                0,
            ),
            (
                "missing system",
                vec![
                    (BUILTIN_ASSISTANT_MARKER, 0u32),
                    (BUILTIN_MESSAGE_END_MARKER, 1),
                ],
                BUILTIN_SYSTEM_MARKER,
                0,
            ),
            (
                "duplicate message end",
                vec![
                    (BUILTIN_ASSISTANT_MARKER, 0u32),
                    (BUILTIN_MESSAGE_END_MARKER, 1),
                    (BUILTIN_MESSAGE_END_MARKER, 3),
                    (BUILTIN_SYSTEM_MARKER, 2),
                ],
                BUILTIN_MESSAGE_END_MARKER,
                2,
            ),
        ] {
            let tokenizer = tokenizer_with_added(&contents);
            let error = match ChatFrontend::select_declared(None, None, "", None, true, &tokenizer)
            {
                Ok(_) => panic!("{label}: the boot must refuse a split marker"),
                Err(error) => error,
            };
            assert_eq!(error.marker(), expected_marker, "{label}");
            assert_eq!(error.found(), expected_found, "{label}");
            assert!(
                error.to_string().contains(expected_marker),
                "{label}: {error}"
            );
        }
        // The complete set still boots, so the refusal is the marker check and
        // not a blanket refusal of synthetic tokenizers.
        let tokenizer = tokenizer_with_added(&complete);
        let front = ChatFrontend::select_declared(None, None, "", None, true, &tokenizer)
            .expect("all three markers present");
        assert!(front.refusal().is_none());
    }

    /// A signed `｜Assistant｜` marker is also a DeepSeek V3 spelling; it is not
    /// an identity. A non-V4.1 package keeps the base per-request refusal and
    /// boot continues, even when the tokenizer carries all three built-in
    /// markers.
    #[test]
    fn a_non_v41_dsml_marker_keeps_the_per_request_refusal() {
        use ember_core::dsml::{
            BUILTIN_ASSISTANT_MARKER, BUILTIN_MESSAGE_END_MARKER, BUILTIN_SYSTEM_MARKER,
        };
        let tokenizer = tokenizer_with_added(&[
            (BUILTIN_ASSISTANT_MARKER, 0),
            (BUILTIN_MESSAGE_END_MARKER, 1),
            (BUILTIN_SYSTEM_MARKER, 2),
        ]);
        let front = ChatFrontend::select_declared(
            None,
            None,
            BUILTIN_ASSISTANT_MARKER,
            None,
            false,
            &tokenizer,
        )
        .expect("a non-V4.1 marker package keeps a bootable frontend");
        let refusal = front.refusal().expect("the base per-request refusal");
        assert_eq!(refusal.code(), "external_encoder_required");
    }

    /// The same non-V4.1 package missing `<｜System｜>` must not abort the boot.
    /// The raw cross-check never runs without the signed identity; the base
    /// selection stores the per-request refusal and boot continues.
    #[test]
    fn a_non_v41_dsml_marker_without_system_does_not_refuse_the_boot() {
        use ember_core::dsml::{BUILTIN_ASSISTANT_MARKER, BUILTIN_MESSAGE_END_MARKER};
        let tokenizer = tokenizer_with_added(&[
            (BUILTIN_ASSISTANT_MARKER, 0),
            (BUILTIN_MESSAGE_END_MARKER, 1),
        ]);
        let front = ChatFrontend::select_declared(
            None,
            None,
            BUILTIN_ASSISTANT_MARKER,
            None,
            false,
            &tokenizer,
        )
        .expect("a missing built-in marker is not a boot error without a V4.1 identity");
        let refusal = front.refusal().expect("the base per-request refusal");
        assert_eq!(refusal.code(), "external_encoder_required");
    }

    /// The marker-only shape is still supported for a V4.1-identified package:
    /// the marker does not add identity, but it does not block the built-in
    /// path, and the tokenizer cross-check still aborts the boot.
    #[test]
    fn a_v41_identity_with_the_dsml_marker_uses_the_builtin_cross_check() {
        use ember_core::dsml::{
            BUILTIN_ASSISTANT_MARKER, BUILTIN_MESSAGE_END_MARKER, BUILTIN_SYSTEM_MARKER,
        };
        let complete = tokenizer_with_added(&[
            (BUILTIN_ASSISTANT_MARKER, 0),
            (BUILTIN_MESSAGE_END_MARKER, 1),
            (BUILTIN_SYSTEM_MARKER, 2),
        ]);
        let front = ChatFrontend::select_declared(
            None,
            None,
            BUILTIN_ASSISTANT_MARKER,
            None,
            true,
            &complete,
        )
        .expect("a V4.1 package with the marker boots");
        assert!(front.is_dsml());
        assert!(front.refusal().is_none());

        let missing = tokenizer_with_added(&[
            (BUILTIN_ASSISTANT_MARKER, 0),
            (BUILTIN_MESSAGE_END_MARKER, 1),
        ]);
        let error = match ChatFrontend::select_declared(
            None,
            None,
            BUILTIN_ASSISTANT_MARKER,
            None,
            true,
            &missing,
        ) {
            Ok(_) => panic!("a V4.1 package must still cross-check every marker"),
            Err(error) => error,
        };
        assert_eq!(error.marker(), BUILTIN_SYSTEM_MARKER);
        assert_eq!(error.found(), 0);
    }

    #[test]
    fn deepseek_uses_a_supplied_authenticated_encoder_template() {
        let asset = r#"{"schema":"deepseek-encoder/1","chat_template":"{{ messages }}<｜DSML｜tool_calls>"}"#.as_bytes();
        let front = ChatFrontend::select(Some(QWEN_MARKERS), "<｜Assistant｜>", Some(asset));
        // The package's own template is not DeepSeek's; the encoder asset is.
        assert!(front.is_native());
        assert!(front.refusal().is_none());
        let rendered = front
            .render(
                &[ember_core::Message::user("hi")],
                None,
                &ember_core::RenderOptions::default(),
            )
            .expect("encoder template renders");
        assert!(rendered.contains("<｜DSML｜tool_calls>"), "{rendered}");
        assert!(!rendered.contains("<|im_start|>"), "{rendered}");
    }

    #[test]
    fn a_glm_marker_requires_a_glm_template_not_unknown_or_im_start() {
        for source in [
            "{{ messages }}",
            "<|im_start|>system\n{{ messages[0].content }}",
            "nonsense",
        ] {
            let front = ChatFrontend::select(Some(source), "<|assistant|>", None);
            assert!(!front.is_native(), "{source:?}");
            assert_eq!(front.style.format, ChatFormat::Unknown, "{source:?}");
            let refusal = front.refusal().expect("typed family refusal");
            assert!(
                refusal.message().contains("different families"),
                "{source:?}: {}",
                refusal.message()
            );
        }
    }

    #[test]
    fn a_non_utf8_template_asset_is_a_typed_refusal() {
        let error = decode_template_asset(vec![0xff, 0xfe, 0x00]).expect_err("non-UTF-8");
        assert!(error.contains("not valid UTF-8"), "{error}");
        assert!(decode_template_asset(b"{{ messages }}".to_vec()).is_ok());
    }

    #[test]
    fn a_present_unreadable_template_is_a_typed_refusal_not_im_start() {
        let front = ChatFrontend::select_with_template_error(
            None,
            Some("the chat_template asset is not valid UTF-8: invalid utf-8 sequence"),
            "<|im_start|>assistant\n",
            None,
        );
        assert!(!front.is_native());
        assert_eq!(front.style.format, ChatFormat::Unknown);
        assert!(front.refusal().is_some());
    }

    #[test]
    fn a_legacy_marker_and_legacy_template_must_name_the_same_family() {
        let gemma = "<start_of_turn>user\n{{ messages[0].content }}<end_of_turn>";
        let im_start = "<|im_start|>system\n{{ messages[0].content }}";
        for (source, marker) in [
            (gemma, "<|im_start|>assistant\n"),
            (im_start, "<start_of_turn>model"),
            (gemma, "<|turn>model"),
        ] {
            let front = ChatFrontend::select(Some(source), marker, None);
            assert!(matches!(
                front.kind,
                ChatFrontendKind::Legacy(ChatFormat::Unknown)
            ));
            assert!(front.refusal().is_some(), "{source:?} / {marker:?}");
        }
        // Matching legacy families still select their renderer.
        let front = ChatFrontend::select(Some(gemma), "<start_of_turn>model", None);
        assert!(matches!(
            front.kind,
            ChatFrontendKind::Legacy(ChatFormat::Gemma)
        ));
        assert!(front.refusal().is_none());
    }

    #[test]
    fn the_deepseek_encoder_separator_is_carried_to_the_parser() {
        for (tag, expected) in [("", ""), (" ", " ")] {
            let asset = format!(
                "{{\"schema\":\"deepseek-encoder/1\",\"tool_tag_separator\":\"{tag}\",\"chat_template\":\"{{{{ messages }}}}<｜DSML｜tool_calls>\"}}"
            );
            let front = ChatFrontend::select(None, "<｜Assistant｜>", Some(asset.as_bytes()));
            assert!(front.refusal().is_none(), "{tag:?}");
            assert!(matches!(
                front.native_format(),
                Some(NativeToolFormat::Dsml { tag_separator }) if tag_separator == expected
            ));
        }
    }

    #[test]
    fn a_schema_valid_encoder_template_must_still_name_deepseek() {
        let asset = r#"{"schema":"deepseek-encoder/1","chat_template":"{{ messages }}<|im_start|>assistant"}"#;
        let front = ChatFrontend::select(None, "<｜Assistant｜>", Some(asset.as_bytes()));
        let refusal = front.refusal().expect("typed encoder refusal");
        assert_eq!(refusal.code(), "external_encoder_required");
        assert!(
            refusal.message().contains("DeepSeek/DSML"),
            "{}",
            refusal.message()
        );
    }

    /// The checked-in vendored encoder document, the exact bytes a package
    /// carries as its `deepseek_encoder` asset.
    const DSML_ENCODER_ASSET: &str =
        include_str!("../../../fixtures/deepseek/encoder/deepseek_encoder.json");

    #[test]
    fn the_vendored_encoder_asset_selects_the_native_dsml_renderer() {
        let front =
            ChatFrontend::select(None, "<｜Assistant｜>", Some(DSML_ENCODER_ASSET.as_bytes()));
        assert!(front.is_native());
        assert!(front.refusal().is_none(), "{:?}", front.refusal());
        // The DSML turn markers flow into the render options' style.
        assert_eq!(front.style.format, ChatFormat::DeepSeek);
        // The DSML frontend renders the image marker; layout 7 supplies the span.
        assert!(front.supports_images());
        assert!(matches!(
            front.native_format(),
            Some(NativeToolFormat::Dsml { tag_separator }) if tag_separator == " "
        ));
    }

    #[test]
    fn the_vendored_encoder_renders_the_official_golden_bytes() {
        let front =
            ChatFrontend::select(None, "<｜Assistant｜>", Some(DSML_ENCODER_ASSET.as_bytes()));
        let opts = ember_core::RenderOptions {
            enable_thinking: Some(true),
            ..ember_core::RenderOptions::default()
        };
        let tools = serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather for a city — 天気. <b> & 'x'",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string", "description": "City name, e.g. Zürich 😀"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                    },
                    "required": ["location"]
                }
            }
        });
        let rendered = front
            .render(
                &[
                    ember_core::Message::system("You are a helpful assistant."),
                    ember_core::Message::user("What's the weather?"),
                ],
                Some(&[tools]),
                &opts,
            )
            .expect("the vendored encoder renders");
        let golden = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../ember-core/tests/chat_goldens/dsv41/tools_prompt.txt");
        let want = std::fs::read_to_string(&golden)
            .unwrap_or_else(|error| panic!("read {}: {error}", golden.display()));
        assert_eq!(rendered, want);
    }

    /// The prompt a GSM8K request renders with no `thinking` control is the
    /// official runtime's thinking prompt. The ledger's 46.92 % run sent
    /// exactly this shape (messages only, `temperature: 0`); Ember answered it
    /// with the chat-mode prompt below, which closes the thinking block before
    /// the model can reason. The difference is the model contract, not a
    /// sampling coincidence: every GSM8K item rendered this way.
    #[test]
    fn a_gsm8k_prompt_opens_thinking_like_the_official_runtime() {
        let front =
            ChatFrontend::select(None, "<｜Assistant｜>", Some(DSML_ENCODER_ASSET.as_bytes()));
        assert!(front.style.thinking_by_default);
        assert!(front.prompt_opens_thinking(None));
        let question = "A robe takes 2 bolts of blue fiber and half that much white fiber.  How many bolts in total does it take?";
        let opts = RenderOptions {
            style: front.style,
            ..RenderOptions::default()
        };
        let thinking = front
            .render(&[Message::user(question)], None, &opts)
            .expect("the vendored encoder renders");
        assert_eq!(
            thinking,
            concat!(
                "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 ",
                "(range 1-100, the higher the value, the more thorough the reasoning)",
                "\n\n<｜User｜>A robe takes 2 bolts of blue fiber and half that much white ",
                "fiber.  How many bolts in total does it take?<｜Assistant｜><think>"
            )
        );
        let chat = RenderOptions {
            enable_thinking: Some(false),
            ..opts.clone()
        };
        let chat_prompt = front
            .render(&[Message::user(question)], None, &chat)
            .expect("the vendored encoder renders chat");
        assert_eq!(
            chat_prompt,
            concat!(
                "<｜begin▁of▁sentence｜><｜User｜>A robe takes 2 bolts of blue fiber and half ",
                "that much white fiber.  How many bolts in total does it take?",
                "<｜Assistant｜></think>"
            )
        );
        assert!(!front.prompt_opens_thinking(Some(false)));
    }

    #[test]
    fn an_encoder_asset_with_an_unknown_schema_refuses_by_name() {
        let asset = r#"{"schema":"deepseek-encoder/9","chat_template":"{{ messages }}"}"#;
        let front = ChatFrontend::select(None, "<｜Assistant｜>", Some(asset.as_bytes()));
        let refusal = front.refusal().expect("typed schema refusal");
        assert_eq!(refusal.code(), "external_encoder_required");
        let message = refusal.message();
        assert!(message.contains("deepseek-encoder/2"), "{message}");
        assert!(message.contains("deepseek-encoder/1"), "{message}");
        // A refused asset never renders: not through Jinja, not legacy.
        assert!(front
            .render(
                &[ember_core::Message::user("hi")],
                None,
                &ember_core::RenderOptions::default()
            )
            .is_err());
    }

    #[test]
    fn an_invalid_vendored_encoder_document_never_falls_back() {
        for asset in [
            r#"{"schema":"deepseek-encoder/2","encoder":"deepseek-v3"}"#,
            r#"{"schema":"deepseek-encoder/2","encoder":"deepseek-v4.1","extra":1}"#,
            r#"{"schema":"deepseek-encoder/2","encoder":"deepseek-v4.1","reference_sha256":"00"}"#,
        ] {
            let front = ChatFrontend::select(None, "<｜Assistant｜>", Some(asset.as_bytes()));
            let refusal = front.refusal().expect("typed refusal");
            assert_eq!(refusal.code(), "external_encoder_required", "{asset}");
            let message = refusal.message();
            assert!(message.contains("deepseek_encoder"), "{asset}: {message}");
        }
    }
    #[test]
    fn an_absent_encoder_asset_is_not_an_unreadable_one() {
        assert_eq!(
            encoder_read_error("container: no asset deepseek_encoder in the manifest"),
            None
        );
        // A declared asset that fails its digest, or an unauthenticated
        // payload-2 image, is a typed refusal carrying the container error -
        // never "absent", and never a silent switch to another family.
        for error in [
            "container: asset deepseek_encoder digest mismatch",
            "payload 2: the image is not authenticated",
        ] {
            let message = encoder_read_error(error).expect("a typed refusal");
            assert!(message.contains("cannot be read"), "{error}: {message}");
            assert!(message.contains(error), "{error}: {message}");
        }
    }

    #[test]
    fn a_marker_that_disagrees_with_the_template_is_refused() {
        let front = ChatFrontend::select(
            Some("{{ messages }}<function=example_function_name>"),
            "<|assistant|>",
            None,
        );
        assert!(front.refusal().is_some());
        assert!(!front.is_native());
        assert_eq!(front.style.format, ChatFormat::Unknown);
    }

    #[test]
    fn a_declared_legacy_marker_carries_its_format_without_a_template() {
        for (marker, format) in [
            ("<start_of_turn>", ChatFormat::Gemma),
            ("<|turn>", ChatFormat::Gemma4),
            ("[INST]", ChatFormat::Mistral),
        ] {
            let front = ChatFrontend::select(None, marker, None);
            assert!(front.refusal().is_none(), "{marker}");
            assert_eq!(front.style.format, format, "{marker}");
            assert!(matches!(front.kind, ChatFrontendKind::Legacy(_)));
        }
    }

    #[test]
    fn im_start_stays_legacy() {
        let front = ChatFrontend::select(
            Some("{%- if enable_thinking is defined and enable_thinking is true %}<|im_start|>"),
            "<|im_start|>assistant\n",
            None,
        );
        assert!(!front.is_native());
        assert!(matches!(
            front.kind,
            ChatFrontendKind::Legacy(ChatFormat::ImStart)
        ));
    }
}
