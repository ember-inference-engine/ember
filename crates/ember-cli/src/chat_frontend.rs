//! Package chat-frontend selection: which renderer and which native output
//! parser a request uses.
//!
//! The selector is intentionally source-backed. A shipped Qwen 3.8 or GLM 5.3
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

use ember_core::chat::{ChatFormat, Message, RenderOptions, TemplateStyle};
use ember_core::chat_jinja::{ChatFamily, JinjaChatTemplate};
use ember_core::dsml::{
    DsmlEncoder, BUILTIN_ASSISTANT_MARKER, BUILTIN_MESSAGE_END_MARKER, BUILTIN_SYSTEM_MARKER,
};
use ember_core::tool_parser::NativeToolFormat;
use ember_core::Package;
use sha2::{Digest, Sha256};

use crate::contract_stage::PackageContracts;
use crate::grammar_serve::GrammarRefusal;

/// The stale `frontend.assistant_marker` carried by the existing Gemma 4
/// producer and control packages. It is the reference/Qwen marker, not a
/// declaration of those packages' family: the authenticated `chat_template`
/// beside it is Google's canonical Gemma 4 template.
const STALE_GEMMA4_ASSISTANT_MARKER: &str = "<|im_start|>assistant\n";

/// The exact authenticated canonical Gemma 4 `chat_template` identities that
/// may use [`STALE_GEMMA4_ASSISTANT_MARKER`]. These are bytes, not a shape:
/// a template that merely contains `<|turn>` and `<turn|>` is not Gemma.
///
/// The three digests cover the E2B checkpoint template, the annotated E2B
/// template used by the shipped producer/control packages, and the 12B-it /
/// 26B-A4B-it checkpoint template (the two are byte-identical). Tests include
/// these full templates verbatim under `fixtures/chat-templates/` and pin the
/// same digests.
const CANONICAL_GEMMA4_TEMPLATE_SHA256: [&str; 3] = [
    // E2B checkpoint `chat_template.jinja`, 18,569 bytes.
    "0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5",
    // Annotated E2B template used by the producer/control packages, 18,593 bytes.
    "da76abd7d9f6d3fb5e095998c3a7d02b13d3ea0305a29270577c9086e622c153",
    // 12B-it and 26B-A4B-it checkpoint `chat_template.jinja`, 18,683 bytes.
    "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4",
];

/// The package's executable chat frontend.
#[derive(Clone)]
pub(crate) enum ChatFrontendKind {
    /// The pre-existing text renderers (reference/Qwen3.5 im_start, Gemma,
    /// Gemma 4, Mistral). They have no native frame parser.
    Legacy(ChatFormat),
    /// A shipped native template executed by the embedded Jinja engine.
    Native(ChatFamily),
}

/// One boot's chat frontend. A refusal is stored rather than returned so a
/// package can still serve raw completion routes whose prompt is not rendered
/// by a chat template; any chat request that needs the template names the
/// refusal.
#[derive(Clone)]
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
    pub(crate) fn select_with_template_error(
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
        // The stale marker is only a compatibility identity for the exact
        // canonical Gemma 4 bytes. Anything else that carries both Gemma 4 turn
        // tokens is a mixed-family template and must not reach the native
        // DeepSeek/GLM detectors (which would otherwise turn a mixed template
        // into an encoder or native template).
        if assistant_marker == STALE_GEMMA4_ASSISTANT_MARKER {
            if let Some(source) = template {
                if has_gemma4_turn_pair(source) && !is_authenticated_canonical_gemma4(source) {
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
                // The authenticated template is the authority. One exact
                // compatibility carve-out exists for the already-shipped
                // Gemma 4 packages: their signed marker is the stale reference
                // value above, while the template is verified Gemma 4. Any
                // other marker/template disagreement stays a typed refusal;
                // the marker never selects Gemma markers and never overrides
                // the template's own family.
                let known_stale_gemma4_pair = assistant_marker == STALE_GEMMA4_ASSISTANT_MARKER
                    && format == ChatFormat::Gemma4
                    && is_authenticated_canonical_gemma4(source);
                if !assistant_marker.is_empty()
                    && marker_format != format
                    && !known_stale_gemma4_pair
                {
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
                 \"deepseek-encoder/1\" (a shipped Jinja chat_template)"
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
        matches!(self.kind, ChatFrontendKind::Native(ChatFamily::DeepSeekV41))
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
            // (docs/349). The encoder renders the image placeholder; serving
            // expands it into the declared span and refuses if the package's
            // layout or span is not staged.
            ChatFrontendKind::Native(ChatFamily::DeepSeekV41) => true,
            ChatFrontendKind::Native(_) => false,
        }
    }

    pub fn refusal(&self) -> Option<&GrammarRefusal> {
        self.refusal.as_ref()
    }

    /// The compiled native Jinja template when this frontend is healthy (no
    /// template refusal). Callers check `!self.is_dsml()` before using
    /// legacy-layout raw-JSON matching.
    pub(crate) fn jinja(&self) -> Option<&JinjaChatTemplate> {
        if self.refusal.is_some() {
            return None;
        }
        self.jinja.as_deref()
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
                    shared_context_end: None,
                    // A Jinja render names no assistant markers, so it never
                    // carries exact-continue evidence.
                    continues_marker: false,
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
    #[cfg(test)]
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

    /// Slice-backed variant of [`Self::render_prompt_continuing`] accepting
    /// borrowed prefix text and special-token ranges directly.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn render_prompt_continuing_parts(
        &self,
        messages: &[Message],
        start: usize,
        opts: &RenderOptions,
        prefix_text: &str,
        prefix_ranges: &[std::ops::Range<usize>],
        prefix_leading_system_end: Option<usize>,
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
                .render_prompt_continuing_parts(
                    messages,
                    start,
                    opts,
                    prefix_text,
                    prefix_ranges,
                    prefix_leading_system_end,
                    prefix_last_role,
                    declared_tools,
                )
                .map_err(|error| GrammarRefusal::template(format!("dsml encoder: {error}"))),
            _ => Err(GrammarRefusal::template(
                "a rendered-prefix continuation is native DSML only",
            )),
        }
    }

    /// Suffix-only variant of [`Self::render_prompt_continuing_parts`] that
    /// renders only the newly appended messages starting at `prefix_len` with
    /// absolute byte offsets and zero prefix copying.
    #[allow(clippy::too_many_arguments)]
    pub fn render_prompt_continuing_suffix(
        &self,
        messages: &[Message],
        start: usize,
        opts: &RenderOptions,
        prefix_len: usize,
        prefix_leading_system_end: Option<usize>,
        prefix_last_role: Option<&str>,
        declared_tools: bool,
    ) -> Result<ember_core::dsml::RenderedPromptSuffix, GrammarRefusal> {
        if let Some(refusal) = &self.refusal {
            return Err(refusal.clone());
        }
        match &self.kind {
            ChatFrontendKind::Native(ChatFamily::DeepSeekV41) if self.dsml.is_some() => self
                .dsml
                .as_ref()
                .expect("the guard checked the encoder is present")
                .render_prompt_continuing_suffix(
                    messages,
                    start,
                    opts,
                    prefix_len,
                    prefix_leading_system_end,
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
/// (`spark-local-inference/docs/model-preparation.md`, "DeepSeek V4 Flash";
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

/// Whether this is one of the exact authenticated canonical Gemma 4
/// templates. The digest is the acceptance rule; the structure checks are a
/// defensive assertion that a pinned digest still names Gemma 4 and no other
/// family's marker.
fn is_authenticated_canonical_gemma4(source: &str) -> bool {
    let digest = hex::encode(Sha256::digest(source.as_bytes()));
    CANONICAL_GEMMA4_TEMPLATE_SHA256.contains(&digest.as_str())
        && classify_legacy(source) == ChatFormat::Gemma4
        && has_gemma4_turn_pair(source)
        && !has_other_family_marker(source)
}

fn has_gemma4_turn_pair(source: &str) -> bool {
    source.contains("<|turn>") && source.contains("<turn|>")
}

fn has_other_family_marker(source: &str) -> bool {
    source.contains("<start_of_turn>")
        || source.contains("<|im_start|>")
        || source.contains("[INST]")
        || source.contains("[gMASK]")
        || source.contains("<|assistant|>")
        || source.contains("DSML")
        || source.contains("<｜Assistant｜>")
        || source.contains("<function=example_function_name>")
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
#[rustfmt::skip]
mod tests;
