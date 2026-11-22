//! The DeepSeek V4.1 DSML prompt encoder.
//!
//! DeepSeek V4.1 ships no Jinja chat template. The checkpoint's own prompt
//! format is defined by a procedural encoder (`encoding.py` in the
//! DeepSeek-V4.1-Flash-1017 release, MIT), vendored verbatim at
//! `vendor/deepseek-encoder/` and pinned by [`ENCODING_REFERENCE_SHA256`].
//! This module is a faithful port of that encoder: same input model (roles,
//! content blocks, tool calls, thinking modes, numeric reasoning effort,
//! mid-conversation system messages, quick-instruction tasks, image blocks),
//! same output bytes. The official test vectors
//! (`vendor/deepseek-encoder/tests/`) are golden-tested against this port.
//!
//! Two entry points:
//!
//! - [`DsmlEncoder::render`] maps ember's serving [`Message`] model onto the
//!   encoder. Image parts arrive as the `\u{0}EMBER_IMAGE_n\u{0}` sentinel and
//!   pass through untouched, so the serving image-span substitution
//!   ([`crate::chat::replace_image_placeholder`]) keeps its post-render place.
//! - [`DsmlEncoder::render_case`] runs the encoder's own input model
//!   directly, which is what the official vectors need.
//!
//! No claim here touches the real DSV41 package: the vendored reference is
//! the only encoder source this port was proven against.

use crate::chat::{Message, RenderOptions};
use crate::chat_jinja::python_dumps;
use crate::{Error, Result};
use serde_json::Value as Json;

/// sha256 of the vendored `vendor/deepseek-encoder/encoding.py`. An encoder
/// asset may pin this value; a mismatch is a drift refusal, not a warning.
pub const ENCODING_REFERENCE_SHA256: &str =
    "13231c592e958fb39e2af6001dae69d90e7a36b265702b9b390236fb387599e2";

/// The schema of a native encoder asset document (`deepseek-encoder/2`).
pub const ASSET_SCHEMA: &str = "deepseek-encoder/2";

/// The one encoder identity this port implements.
pub const ENCODER_ID: &str = "deepseek-v4.1";

/// The `deepseek-encoder/2` document the official packager derives from the
/// checkpoint's own `encoding/encoding.py`. A raw official export carries no
/// `deepseek_encoder` asset; `packager dsv41-encoder` writes exactly these
/// bytes (303 B, sha256 [`BUILTIN_ENCODER_ASSET_SHA256`]). The built-in
/// frontend parses this document instead of inventing an encoder description,
/// so a raw export and a patched copy select the same renderer.
pub const BUILTIN_ENCODER_ASSET: &[u8] = br#"{"schema":"deepseek-encoder/2","encoder":"deepseek-v4.1","license":"MIT (c) 2023 DeepSeek; DeepSeek-V4.1-Flash-1017 encoding/encoding.py (see the checkpoint's encoding/README.md and LICENSE)","tool_tag_separator":" ","reference_sha256":"13231c592e958fb39e2af6001dae69d90e7a36b265702b9b390236fb387599e2"}"#;

/// Byte length of [`BUILTIN_ENCODER_ASSET`], pinned by the packager.
pub const BUILTIN_ENCODER_ASSET_LEN: usize = 303;

/// SHA-256 of [`BUILTIN_ENCODER_ASSET`], pinned by the packager.
pub const BUILTIN_ENCODER_ASSET_SHA256: &str =
    "c992bb5fa8907217807c1b1153d2cd31170fc53d30dd8ff8ba502c43bcfa3ab5";

/// The built-in assistant-generation marker of the DeepSeek V4.1 family.
/// A raw export has no `frontend.assistant_marker`; this is the marker the
/// encoder emits, and the package's tokenizer must carry it as one added token.
pub const BUILTIN_ASSISTANT_MARKER: &str = ASSISTANT_SP;

/// The built-in message-end marker of the DeepSeek V4.1 family (`eos_token`).
pub const BUILTIN_MESSAGE_END_MARKER: &str = EOS;

/// The built-in system-turn marker of the DeepSeek V4.1 family.
pub const BUILTIN_SYSTEM_MARKER: &str = SYSTEM_SP;

const BOS: &str = "<｜begin▁of▁sentence｜>";
const EOS: &str = "<｜end▁of▁sentence｜>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const DSML: &str = "｜DSML｜";
const SYSTEM_SP: &str = "<｜System｜>";
const USER_SP: &str = "<｜User｜>";
const ASSISTANT_SP: &str = "<｜Assistant｜>";
const LATEST_REMINDER_SP: &str = "<｜latest_reminder｜>";
/// The checkpoint `encoding.py` reference's image spelling. Only the full
/// vendored vectors (`Case::from_vector`, `recipe_serving == false`) render
/// it; the serving API writes the official spelling below.
const LEGACY_IMAGE_PLACEHOLDER: &str = "<｜deepseek_image｜>";
/// The pinned official encoder's image spelling (`deepseek-recipe-core/src/
/// special_tokens.rs:69`). Serving writes it; the HTTP lowering substitutes
/// the checkpoint's `image_placeholder_token_id`. A user-supplied copy of
/// either spelling is control syntax and is refused.
const OFFICIAL_IMAGE_PLACEHOLDER: &str = "<｜image｜>";

/// The `Block::Image` spelling the case's renderer writes: the reference
/// vector corpus keeps the `encoding.py` spelling byte for byte, serving uses
/// the official one.
fn image_placeholder(recipe_serving: bool) -> &'static str {
    if recipe_serving {
        OFFICIAL_IMAGE_PLACEHOLDER
    } else {
        LEGACY_IMAGE_PLACEHOLDER
    }
}

/// `REASONING_EFFORT_TEMPLATE`. The V4.1 effort prefix.
const REASONING_EFFORT_TEMPLATE: &str = "Reasoning Effort: {budget} \
(range 1-100, the higher the value, the more thorough the reasoning)\n\n";

/// `TOOLS_TEMPLATE`, with the reference's format fields spelled as
/// `{dsml}`, `{calls}`, `{invoke}`, `{parameter}`, `{think_open}`,
/// `{think_close}` and `{tool_schemas}`; [`fill`] substitutes them without
/// rescanning the inserted values.
const TOOLS_TEMPLATE: &str = "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<{dsml}{calls}>\" block like the following:\n\n<{dsml}{calls}>\n<{dsml}{invoke} name=\"$TOOL_NAME\">\n<{dsml}{parameter} name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{dsml}{parameter}>\n...\n</{dsml}{invoke}>\n<{dsml}{invoke} name=\"$TOOL_NAME2\">\n...\n</{dsml}{invoke}>\n</{dsml}{calls}>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by {think_open}), you MUST output your complete reasoning inside {think_open}...{think_close} BEFORE any tool calls or final response.\n\nOtherwise, output directly after {think_close} with tool calls or final response.\n\n### Available Tool Schemas\n\n{tool_schemas}\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
const RESPONSE_FORMAT_TEMPLATE: &str =
    "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{schema}";
const TOOL_OUTPUT_TEMPLATE: &str = "<tool_result>{content}</tool_result>";

/// The quick-instruction task tokens (`encoding.py`, `DS_TASK_SP_TOKENS`).
const TASK_TOKENS: [(&str, &str); 6] = [
    ("action", "<｜action｜>"),
    ("query", "<｜query｜>"),
    ("authority", "<｜authority｜>"),
    ("domain", "<｜domain｜>"),
    ("title", "<｜title｜>"),
    ("read_url", "<｜read_url｜>"),
];

/// A rendered prompt and the byte ranges of its explicit control tokens.
///
/// Only the ranges are control tokens. The same spelling inside message
/// content, reasoning, a tool result or a tool argument is ordinary text, so
/// tokenization must encode it without the added vocabulary.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RenderedPrompt {
    pub text: String,
    pub special_ranges: Vec<std::ops::Range<usize>>,
    /// Byte offset in `text` just past the assistant header that opens the
    /// continuation, when the production encoder rendered one.
    ///
    /// Everything before it is the part of this prompt that every replay of the
    /// same conversation reproduces: the header itself is re-rendered, while
    /// the token after it is chosen from the client's history (the recorded
    /// client turns replay the closed marker where the generation prompt opened
    /// the block) and `tool_choice: required` appends a forced-call prefix
    /// after it. A caller that advertises a prefix must stop at or before this
    /// offset; `None` means the renderer emitted no such header (the
    /// full-fidelity checkpoint vectors, a Jinja template, a literal
    /// completion).
    pub replay_end: Option<usize>,
    /// Byte offset just past the last leading system message of the rendered
    /// conversation, when that conversation opens with at least one.
    ///
    /// This is the part every session rendered from the same harness preamble
    /// reproduces before its first user turn. A first-turn session checkpoint
    /// can store it instead of the page boundary past its own user message,
    /// which is what lets a later session share the head even when the task
    /// differs. The offset is recorded after context dropping, so a dropped
    /// opening can make a later system message the last leading one; the
    /// store's page-rounded span still has to match the next render's tokens.
    /// `None` when the rendered conversation opens with a non-system message
    /// or a renderer publishes no byte ranges.
    pub leading_system_end: Option<usize>,
}

/// A rendered conversation prefix a later render can append to.
///
/// `text` covers the first `start` messages of the full render, including the
/// leading BOS and the index-0 system markers, and stops **before** the final
/// assistant header. A continuation renders only the messages after `start`,
/// then writes the same header and marker the full render would. The result is
/// byte-identical when the covered messages, the render options and the tool
/// declarations are the same; the serving admission cache proves those
/// conditions before it hands one to [`DsmlEncoder::render_prompt_continuing`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RenderedPrefix {
    pub text: String,
    pub special_ranges: Vec<std::ops::Range<usize>>,
    /// The leading system preamble's byte end when the covered messages
    /// include it; see [`RenderedPrompt::leading_system_end`]. A continuation
    /// keeps it and extends it across suffix system messages so a first turn's
    /// session boundary is the same whether it was rendered fresh or continued.
    pub leading_system_end: Option<usize>,
    /// The conversation index the continuation renders from. Every covered
    /// message is before it, and it is at least one because every serving
    /// prompt opens with the BOS marker. A transformed render may merge
    /// adjacent user turns, so this is the converted prefix's length (plus an
    /// inserted system turn), not necessarily the merged case's count; the
    /// suffix render only depends on the value being greater than zero.
    pub start: usize,
}

/// Prompt accumulator that tracks control-token spans as it appends.
#[derive(Debug, Default)]
struct Out {
    text: String,
    special_ranges: Vec<std::ops::Range<usize>>,
}

impl Out {
    fn plain(&mut self, text: &str) {
        self.text.push_str(text);
    }

    fn special(&mut self, token: &str) {
        let start = self.text.len();
        self.text.push_str(token);
        self.special_ranges.push(start..self.text.len());
    }

    /// Fill a template in one pass. `special` names the placeholders whose
    /// value is a control token; every other placeholder is plain text.
    fn filled(
        &mut self,
        template: &str,
        plain_fields: &[(&str, &str)],
        special_fields: &[(&str, &str)],
    ) {
        let mut rest = template;
        while let Some(open) = rest.find('{') {
            self.plain(&rest[..open]);
            let after = &rest[open + 1..];
            match after.find('}') {
                Some(close) => {
                    let key = &after[..close];
                    if let Some((_, value)) = special_fields.iter().find(|(name, _)| *name == key) {
                        self.special(value);
                    } else if let Some((_, value)) =
                        plain_fields.iter().find(|(name, _)| *name == key)
                    {
                        self.plain(value);
                    } else {
                        self.plain(&rest[open..open + close + 2]);
                    }
                    rest = &after[close + 1..];
                }
                None => {
                    self.plain("{");
                    rest = after;
                }
            }
        }
        self.plain(rest);
    }

    fn append(&mut self, other: Out) {
        let base = self.text.len();
        self.text.push_str(&other.text);
        self.special_ranges.extend(
            other
                .special_ranges
                .into_iter()
                .map(|range| base + range.start..base + range.end),
        );
    }
}

/// Fill a `{field}` template in one pass, so a value that itself contains
/// braces (a JSON tool schema) is never re-substituted.
fn fill(template: &str, fields: &[(&str, &str)]) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        match after.find('}') {
            Some(close) => {
                let key = &after[..close];
                match fields.iter().find(|(name, _)| *name == key) {
                    Some((_, value)) => out.push_str(value),
                    None => {
                        out.push('{');
                        out.push_str(key);
                        out.push('}');
                    }
                }
                rest = &after[close + 1..];
            }
            None => {
                out.push('{');
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// The DSML tag names for one separator: ` calls`, ` invoke` and
/// ` parameter` when the separator is the official space.
fn tag(separator: &str, name: &str) -> String {
    format!("{separator}{name}")
}

/// The vendored DeepSeek V4.1 encoder, selected by an authenticated asset
/// document (or by tests directly).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DsmlEncoder {
    /// The separator inside DSML tag names. The official encoder writes a
    /// space (`<｜DSML｜ calls>`); the value is carried by the asset so the
    /// emitted tags and the output parser agree.
    tag_separator: String,
}

impl Default for DsmlEncoder {
    fn default() -> Self {
        Self {
            tag_separator: " ".to_owned(),
        }
    }
}

impl DsmlEncoder {
    /// The separator the output parser should accept for emitted tags.
    #[must_use]
    pub fn tag_separator(&self) -> &str {
        &self.tag_separator
    }

    /// The encoder selected by [`BUILTIN_ENCODER_ASSET`]. A raw official
    /// export carries no `deepseek_encoder` asset; this is the same document
    /// the packager's patch step would add. The constant is parsed, never
    /// bypassed, so a built-in encoder cannot drift from its pinned identity.
    #[must_use]
    pub fn from_builtin_asset() -> Self {
        let doc: Json = serde_json::from_slice(BUILTIN_ENCODER_ASSET)
            .expect("the built-in deepseek_encoder document is valid JSON");
        Self::from_asset_doc(&doc).expect("the built-in deepseek_encoder document is schema-valid")
    }

    /// Parse a `deepseek-encoder/2` asset document. Every key is checked:
    /// an unknown key, a wrong schema, an unknown encoder identity or a
    /// reference pin that disagrees with the vendored bytes is a typed
    /// refusal, because a document that "mostly" names the encoder could
    /// otherwise silently select a different prompt format.
    pub fn from_asset_doc(doc: &Json) -> Result<Self> {
        let object = doc.as_object().ok_or_else(|| {
            Error::Container("deepseek_encoder asset must be a JSON object".into())
        })?;
        for key in object.keys() {
            if !matches!(
                key.as_str(),
                "schema" | "encoder" | "tool_tag_separator" | "license" | "reference_sha256"
            ) {
                return Err(Error::Container(format!(
                    "deepseek_encoder asset carries unknown key {key:?}; accepted keys are \
                     schema, encoder, tool_tag_separator, license, reference_sha256"
                )));
            }
        }
        if object.get("schema").and_then(Json::as_str) != Some(ASSET_SCHEMA) {
            return Err(Error::Container(format!(
                "deepseek_encoder asset must declare schema {ASSET_SCHEMA:?} to select the \
                 native DSML encoder (schema deepseek-encoder/1 with a chat_template selects \
                 the Jinja form)"
            )));
        }
        if object.get("encoder").and_then(Json::as_str) != Some(ENCODER_ID) {
            return Err(Error::Container(format!(
                "deepseek_encoder asset names encoder {:?}; the only vendored encoder is \
                 {ENCODER_ID:?}",
                object.get("encoder").and_then(Json::as_str).unwrap_or("")
            )));
        }
        if let Some(pin) = object.get("reference_sha256") {
            let pin = pin
                .as_str()
                .ok_or_else(|| Error::Container("reference_sha256 must be a hex string".into()))?;
            if !pin.eq_ignore_ascii_case(ENCODING_REFERENCE_SHA256) {
                return Err(Error::Container(format!(
                    "deepseek_encoder asset pins reference sha256 {pin}, but the vendored \
                     encoder is {ENCODING_REFERENCE_SHA256}; refusing to run a drifted encoder"
                )));
            }
        }
        let tag_separator = match object.get("tool_tag_separator") {
            None => " ".to_owned(),
            Some(value) => value
                .as_str()
                .ok_or_else(|| Error::Container("tool_tag_separator must be a string".into()))?
                .to_owned(),
        };
        Ok(Self { tag_separator })
    }

    /// Render an ember serving conversation. See the module docs for the
    /// image-sentinel contract.
    pub fn render(
        &self,
        messages: &[Message],
        tools: Option<&[Json]>,
        opts: &RenderOptions,
    ) -> Result<String> {
        self.render_prompt(messages, tools, opts)
            .map(|prompt| prompt.text)
    }

    /// Render an ember serving conversation with its control-token ranges.
    pub fn render_prompt(
        &self,
        messages: &[Message],
        tools: Option<&[Json]>,
        opts: &RenderOptions,
    ) -> Result<RenderedPrompt> {
        if messages.is_empty() {
            return Err(Error::Container("No messages provided.".into()));
        }
        let case = Case::from_serving(messages, tools, opts, &self.tag_separator)?;
        self.run(&case)
    }

    /// Render the messages after a proven prefix, without re-rendering the
    /// conversation it covers.
    ///
    /// `messages` is the suffix only (the messages after `start` in the full
    /// conversation); the caller has already converted it and proved that the
    /// covered messages and the render key are unchanged. `prefix` must end
    /// before the assistant header, as [`RenderedPrefix`] describes.
    /// `prefix_last_role` is the role of the last covered message, and
    /// `declared_tools` says whether the full conversation declares tools
    /// (the suffix case carries no declarations, but tool presence decides
    /// whether assistant reasoning is kept).
    ///
    /// The result is byte-identical to [`Self::render_prompt`] on the full
    /// conversation when the caller's proof holds. A text-only adjacent user
    /// turn is rendered as the merge's `\n\n`-joined content; a tool turn or a
    /// context list is refused rather than rendered with a different
    /// structure, and the caller falls back to the full render.
    pub fn render_prompt_continuing(
        &self,
        messages: &[Message],
        start: usize,
        opts: &RenderOptions,
        prefix: &RenderedPrefix,
        prefix_last_role: Option<&str>,
        declared_tools: bool,
    ) -> Result<RenderedPrompt> {
        if messages.is_empty() {
            return Err(Error::Container(
                "a continuation needs at least one message after its prefix".into(),
            ));
        }
        if start == 0 || prefix.start != start {
            return Err(Error::Container(format!(
                "a continuation prefix covers {} message(s) from a claimed start {start}",
                prefix.start
            )));
        }
        // The prefix already carries the conversation's response-format
        // instruction (it was rendered on its leading system turn); attaching
        // it again to the suffix's own first message would duplicate it.
        let mut suffix_opts = opts.clone();
        suffix_opts.response_format = None;
        let case = Case::from_serving(messages, None, &suffix_opts, &self.tag_separator)?;
        if !case.context.is_empty() || case.messages.iter().any(|message| message.role == "tool") {
            return Err(Error::Container(
                "a continuation cannot render a tool turn or a context list".into(),
            ));
        }
        Self::checked(encode_text_continuation(
            &case.messages,
            start,
            prefix_last_role,
            prefix,
            &case,
            declared_tools,
        )?)
    }

    /// Render one full-fidelity encoder case (the official vector shape).
    pub fn render_case(&self, case: &Case) -> Result<String> {
        self.render_case_prompt(case).map(|prompt| prompt.text)
    }

    /// Render one full-fidelity encoder case with control-token ranges.
    pub fn render_case_prompt(&self, case: &Case) -> Result<RenderedPrompt> {
        self.run(case)
    }

    /// `encode_messages`: validate, merge tool messages, order tool results
    /// by their call order, process image blocks, then render. The order is
    /// load-bearing: results are sorted before images are processed, because
    /// the image order follows the final block order.
    ///
    /// A serving conversation with no tool turn, no two adjacent user turns
    /// and no structured content is already the post-transform list: every
    /// transform would only turn each text message into a single text block
    /// (and back), at the cost of several full copies of the prompt. The fast
    /// path renders the case's own list; [`Self::run_transformed`] is the
    /// reference the identity test compares it with.
    fn run(&self, case: &Case) -> Result<RenderedPrompt> {
        if case.recipe_serving && !needs_preprocessing(case) {
            return Self::checked(encode_text(&case.messages, 0, case)?);
        }
        self.run_transformed(case)
    }

    /// The full preprocessing path. [`Self::run`] takes the identity fast path
    /// for a serving conversation that needs none of it.
    fn run_transformed(&self, case: &Case) -> Result<RenderedPrompt> {
        // The checkpoint reference refused the image marker in text. The
        // pinned official encoder the serving path follows does not: a user or
        // tool-result text carrying `<｜image｜>` (or the older
        // `<｜deepseek_image｜>` spelling) is ordinary text and is encoded
        // without the added vocabulary, exactly like any other plain run. Only
        // the byte-for-byte reference-vector path keeps the refusal.
        if !case.recipe_serving {
            for message in case.context.iter().chain(&case.messages) {
                validate_no_image_tokens(message)?;
            }
        }
        let context = merge_tool_messages(case.context.clone());
        let messages = merge_tool_messages(case.messages.clone());
        let context_len = context.len();
        // Move both lists through the sort and the split; the previous form
        // cloned the whole message list twice more (`all` and `to_vec`) for no
        // gain.
        let mut sorted =
            sort_tool_results_by_call_order(context.into_iter().chain(messages).collect());
        let messages = sorted.split_off(context_len);
        let placeholder = image_placeholder(case.recipe_serving);
        let context = if sorted.is_empty() {
            Vec::new()
        } else {
            process_image_messages(sorted, placeholder, !case.recipe_serving)?
        };
        let messages = process_image_messages(messages, placeholder, !case.recipe_serving)?;
        let mut full = context;
        full.extend(messages);
        Self::checked(encode_text(&full, context_len, case)?)
    }

    /// Refuse a rendered prompt past the package's render limit.
    fn checked(prompt: RenderedPrompt) -> Result<RenderedPrompt> {
        if prompt.text.len() > crate::chat_jinja::MAX_RENDER_OUTPUT_BYTES {
            return Err(Error::Container(format!(
                "dsml prompt is {} bytes, over the {}-byte render limit",
                prompt.text.len(),
                crate::chat_jinja::MAX_RENDER_OUTPUT_BYTES
            )));
        }
        Ok(prompt)
    }
}

/// Whether any preprocessing transform can change a serving render.
///
/// `merge_tool_messages` rewrites every user turn into a single text block and
/// merges a tool result into the preceding user turn; two adjacent user turns
/// merge; `sort_tool_results_by_call_order` can reorder a user turn's tool
/// results; `process_image_messages` rewrites structured blocks. A list with
/// none of those is already the render's input, and the transforms on it are
/// only allocations.
fn needs_preprocessing(case: &Case) -> bool {
    !case.context.is_empty()
        || case.messages.iter().any(|message| message.role == "tool")
        || case
            .messages
            .iter()
            .any(|message| !matches!(message.content, Content::Text(_)))
        || case
            .messages
            .windows(2)
            .any(|pair| pair[0].role == "user" && pair[1].role == "user")
}

/// Whether a serving conversation's only preprocessing is the text-only
/// adjacent-user merge a continuation can reproduce.
///
/// [`Case::from_serving`] maps every [`Message`] content to plain text and
/// leaves `context` empty, so a tool turn is the only transform that changes a
/// render beyond joining adjacent user text with one blank line. A tool turn
/// takes [`DsmlEncoder::run_transformed`] in full; the text-only merge is
/// rendered by [`DsmlEncoder::render_prompt_continuing`] from the appended
/// user turn.
#[must_use]
pub fn serving_text_only(messages: &[Message]) -> bool {
    !messages.iter().any(|message| message.role == "tool")
}

/// One encoder case: messages plus the switches `encode_messages` takes.
#[derive(Debug, Clone, Default)]
pub struct Case {
    pub messages: Vec<DsmlMessage>,
    /// Prior turns the request does not pay for again. Serving always
    /// renders the whole conversation, so this stays empty there.
    pub context: Vec<DsmlMessage>,
    /// `thinking_mode == "thinking"`.
    pub thinking_mode: bool,
    /// `drop_thinking`, default true in the reference.
    pub drop_thinking: bool,
    pub reasoning_effort: Option<Effort>,
    /// The DSML tag separator the encoder writes inside tag names.
    tag_separator: String,
    /// `tool_choice` requires a call; open the tool-call block at the end.
    tool_choice_required: bool,
    /// Render with the production `deepseek-recipe` semantics (serving).
    /// The checkpoint's official vectors use the older `encoding.py` semantics,
    /// which this flag preserves for `render_case`.
    pub recipe_serving: bool,
}

impl Case {
    /// Map ember's serving model onto the encoder's. The image sentinel is
    /// carried, not interpreted.
    fn from_serving(
        messages: &[Message],
        tools: Option<&[Json]>,
        opts: &RenderOptions,
        tag_separator: &str,
    ) -> Result<Self> {
        let mut mapped = Vec::with_capacity(messages.len());
        for message in messages {
            mapped.push(DsmlMessage {
                role: message.role.clone(),
                content: Content::Text(message.content.clone()),
                reasoning: message.reasoning.clone(),
                tool_calls: message
                    .tool_calls
                    .iter()
                    .map(|call| DsmlToolCall {
                        id: call.id.clone(),
                        name: call.name.clone(),
                        arguments: call.arguments.clone(),
                    })
                    .collect(),
                tool_call_id: message.tool_call_id.clone(),
                tools: Vec::new(),
                response_format: None,
                task: None,
                wo_eos: false,
            });
        }
        // A response format renders in the first system turn, like the tool
        // prompt. Insert the empty system turn the production encoder uses
        // when the conversation does not start with one.
        if opts.response_format.is_some() && mapped.first().is_none_or(|m| m.role != "system") {
            mapped.insert(
                0,
                DsmlMessage {
                    role: "system".into(),
                    ..DsmlMessage::default()
                },
            );
        }
        // The official API carries tool declarations on the system turn
        // (`load_cases` attaches them to the first message, and
        // `render_message` renders them only there). Attaching them anywhere
        // else would silently drop the declaration - refuse instead.
        if let Some(tools) = tools.filter(|t| !t.is_empty()) {
            if mapped.is_empty() {
                return Err(Error::Container("No messages provided.".into()));
            }
            // The production encoder renders the tool prompt in the first
            // system turn and inserts an empty system turn when the
            // conversation does not start with one.
            if mapped[0].role != "system" {
                mapped.insert(
                    0,
                    DsmlMessage {
                        role: "system".into(),
                        ..DsmlMessage::default()
                    },
                );
            }
            mapped[0].tools = tools.to_vec();
        }
        if let Some(format) = &opts.response_format {
            if let Some(first) = mapped.first_mut() {
                if first.role == "system" {
                    first.response_format = Some(format.clone());
                }
            }
        }
        Ok(Case {
            messages: mapped,
            context: Vec::new(),
            // The serving front end follows the official runtime's default
            // (thinking enabled) and honours an explicit request control. The
            // style is the one the selected package frontend carries, so a
            // caller that passes a chat-style frontend or opts in with
            // `enable_thinking: Some(false)` still gets chat mode.
            thinking_mode: opts
                .enable_thinking
                .unwrap_or(opts.style.thinking_by_default),
            // The official `drop_thinking` default is True: reasoning before
            // the last user turn is stripped unless the caller keeps it.
            drop_thinking: !opts.preserve_thinking.unwrap_or(false),
            reasoning_effort: match &opts.reasoning_effort {
                None => None,
                Some(text) => Some(Effort::parse(text)?),
            },
            tag_separator: tag_separator.to_owned(),
            tool_choice_required: opts.tool_choice_required,
            recipe_serving: true,
        })
    }

    /// Parse one official vector document: its `messages`, plus the
    /// `thinking_mode`, `reasoning_effort`, `context` and `tools` switches.
    pub fn from_vector(doc: &Json, tag_separator: &str) -> Result<Self> {
        // `load_cases`: a bare message array is one case with no switches;
        // `encode_case` then applies the caller default, chat mode.
        let doc = match doc {
            Json::Array(list) => {
                if list.first().and_then(|m| m.get("role")).is_some() {
                    &serde_json::json!({ "messages": list, "thinking_mode": "chat" })
                } else {
                    return Err(Error::Container(
                        "vector array holds no message objects".into(),
                    ));
                }
            }
            Json::Object(_) => doc,
            other => {
                return Err(Error::Container(format!(
                    "a vector must be a case object or a message array: {other}"
                )))
            }
        };
        let mut case = Case {
            tag_separator: tag_separator.to_owned(),
            ..Case::default()
        };
        if let Some(mode) = doc.get("thinking_mode").and_then(Json::as_str) {
            match mode {
                "thinking" => case.thinking_mode = true,
                "chat" => case.thinking_mode = false,
                other => {
                    return Err(Error::Container(format!(
                        "invalid thinking_mode {other:?}; expected \"chat\" or \"thinking\""
                    )))
                }
            }
        }
        if let Some(effort) = doc.get("reasoning_effort") {
            case.reasoning_effort = Some(Effort::from_json(effort)?);
        }
        case.context = doc
            .get("context")
            .and_then(Json::as_array)
            .map(|list| {
                list.iter()
                    .map(DsmlMessage::from_json)
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?
            .unwrap_or_default();
        let mut messages = Vec::new();
        for message in doc
            .get("messages")
            .and_then(Json::as_array)
            .ok_or_else(|| Error::Container("vector has no messages array".into()))?
        {
            messages.push(DsmlMessage::from_json(message)?);
        }
        // `load_cases` attaches the case's tools to the first message.
        if let Some(tools) = doc.get("tools").and_then(Json::as_array) {
            if messages.is_empty() {
                return Err(Error::Container(
                    "a vector with tools must contain at least one message".into(),
                ));
            }
            messages[0].tools = tools.clone();
        }
        case.messages = messages;
        Ok(case)
    }
}

/// The numeric reasoning effort (`encoding.py`, V4.1 change 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Effort {
    Budget(u32),
    Low,
    /// `DEFAULT_REASONING_EFFORT = "high"`.
    #[default]
    High,
    Max,
}

impl Effort {
    fn parse(text: &str) -> Result<Self> {
        match text {
            "low" | "minimal" => Ok(Effort::Low),
            "high" | "medium" | "xhigh" => Ok(Effort::High),
            "max" | "ultra" => Ok(Effort::Max),
            other => other
                .parse::<u32>()
                .map(Effort::Budget)
                .map_err(|_| {
                    Error::Container(format!(
                        "invalid reasoning effort {other:?} for deepseek_v41; expected an \
                         integer in 1..=100 or one of \"low\", \"high\", \"max\""
                    ))
                })
                .and_then(Self::checked),
        }
    }

    fn from_json(value: &Json) -> Result<Self> {
        match value {
            Json::Number(n) => {
                let budget = n
                    .as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or_else(|| Error::Container(format!("invalid reasoning effort {value}")))?;
                Self::Budget(budget).checked()
            }
            Json::String(text) => Self::parse(text),
            other => Err(Error::Container(format!(
                "invalid reasoning effort {other}; expected an integer or a string"
            ))),
        }
    }

    fn checked(self) -> Result<Self> {
        match self {
            Effort::Budget(n) if (1..=100).contains(&n) => Ok(self),
            Effort::Budget(n) => Err(Error::Container(format!(
                "invalid reasoning effort {n} for deepseek_v41; should be an integer within \
                 1..=100 or one of \"low\", \"high\", \"max\""
            ))),
            Effort::Low | Effort::High | Effort::Max => Ok(self),
        }
    }

    fn budget(self) -> u32 {
        match self {
            Effort::Budget(n) => n,
            Effort::Low => 50,
            Effort::High => 75,
            Effort::Max => 100,
        }
    }
}

/// One content block. Text is the common case; image blocks and merged tool
/// results are the structured forms.
#[derive(Debug, Clone, PartialEq)]
pub enum Block {
    Text(String),
    Image {
        url: String,
    },
    ToolResult {
        tool_use_id: String,
        content: ToolContent,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum ToolContent {
    Text(String),
    Blocks(Vec<Block>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Content {
    Text(String),
    Blocks(Vec<Block>),
}

impl Default for Content {
    fn default() -> Self {
        Content::Text(String::new())
    }
}

impl Content {
    fn into_blocks(self) -> Vec<Block> {
        match self {
            Content::Blocks(blocks) => blocks,
            Content::Text(text) => vec![Block::Text(text)],
        }
    }
}

/// One tool call an assistant turn carries.
#[derive(Debug, Clone, PartialEq)]
pub struct DsmlToolCall {
    /// The call id results are ordered by.
    pub id: Option<String>,
    pub name: String,
    /// The arguments object; the reference also tolerates a JSON string
    /// (including a double-encoded one).
    pub arguments: Json,
}

/// The encoder's own message model: one field per field `render_message`
/// reads.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DsmlMessage {
    pub role: String,
    pub content: Content,
    pub reasoning: Option<String>,
    pub tool_calls: Vec<DsmlToolCall>,
    pub tool_call_id: Option<String>,
    /// Tool declarations this message carries (the system turn).
    pub tools: Vec<Json>,
    pub response_format: Option<Json>,
    pub task: Option<String>,
    pub wo_eos: bool,
}

impl DsmlMessage {
    fn from_json(doc: &Json) -> Result<Self> {
        let role = doc
            .get("role")
            .and_then(Json::as_str)
            .ok_or_else(|| Error::Container("vector message has no role".into()))?
            .to_owned();
        let mut content = match doc.get("content") {
            None | Some(Json::Null) => Content::Text(String::new()),
            Some(Json::String(text)) => Content::Text(text.clone()),
            Some(Json::Array(parts)) => Content::Blocks(blocks_from_json(parts)?),
            Some(other) => {
                return Err(Error::Container(format!(
                    "vector message content must be a string or an array of blocks: {other}"
                )))
            }
        };
        if let Some(parts) = doc.get("content_blocks").and_then(Json::as_array) {
            content = Content::Blocks(blocks_from_json(parts)?);
        }
        let tool_calls = doc
            .get("tool_calls")
            .and_then(Json::as_array)
            .map(|calls| {
                calls
                    .iter()
                    .map(|call| {
                        let function = call.get("function").ok_or_else(|| {
                            Error::Container("vector tool_call has no function".into())
                        })?;
                        let name =
                            function.get("name").and_then(Json::as_str).ok_or_else(|| {
                                Error::Container("vector tool_call has no name".into())
                            })?;
                        let arguments = match function.get("arguments") {
                            Some(Json::String(text)) => serde_json::from_str::<Json>(text)
                                .map_err(|error| {
                                    Error::Container(format!(
                                        "vector tool_call arguments are not valid JSON: {error}"
                                    ))
                                })?,
                            Some(other) => other.clone(),
                            None => Json::Object(serde_json::Map::new()),
                        };
                        Ok(DsmlToolCall {
                            id: call.get("id").and_then(Json::as_str).map(str::to_owned),
                            name: name.to_owned(),
                            arguments,
                        })
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?
            .unwrap_or_default();
        Ok(DsmlMessage {
            role,
            content,
            reasoning: doc
                .get("reasoning_content")
                .and_then(Json::as_str)
                .map(str::to_owned),
            tool_calls,
            tool_call_id: doc
                .get("tool_call_id")
                .and_then(Json::as_str)
                .map(str::to_owned),
            tools: doc
                .get("tools")
                .and_then(Json::as_array)
                .cloned()
                .unwrap_or_default(),
            response_format: doc.get("response_format").cloned(),
            task: doc.get("task").and_then(Json::as_str).map(str::to_owned),
            wo_eos: doc.get("wo_eos").and_then(Json::as_bool).unwrap_or(false),
        })
    }
}

fn blocks_from_json(parts: &[Json]) -> Result<Vec<Block>> {
    parts.iter().map(block_from_json).collect()
}

fn block_from_json(doc: &Json) -> Result<Block> {
    let kind = doc
        .get("type")
        .and_then(Json::as_str)
        .ok_or_else(|| Error::Container("vector content block has no type".into()))?;
    match kind {
        "text" => Ok(Block::Text(
            doc.get("text")
                .and_then(Json::as_str)
                .unwrap_or("")
                .to_owned(),
        )),
        "image" => {
            for key in ["source", "url", "data"] {
                if let Some(value) = doc.get(key) {
                    return Ok(Block::Image {
                        url: value.to_string(),
                    });
                }
            }
            Err(Error::Container(
                "image block does not contain a valid source".into(),
            ))
        }
        "image_url" => {
            let url = match doc.get("image_url") {
                Some(Json::String(url)) => url.clone(),
                Some(object) => object
                    .get("url")
                    .and_then(Json::as_str)
                    .unwrap_or("")
                    .to_owned(),
                _ => String::new(),
            };
            if url.is_empty() {
                return Err(Error::Container(
                    "image block does not contain a valid source".into(),
                ));
            }
            Ok(Block::Image { url })
        }
        "tool_result" => {
            let content = match doc.get("content") {
                Some(Json::String(text)) => ToolContent::Text(text.clone()),
                Some(Json::Array(parts)) => ToolContent::Blocks(blocks_from_json(parts)?),
                _ => ToolContent::Text(String::new()),
            };
            Ok(Block::ToolResult {
                tool_use_id: doc
                    .get("tool_use_id")
                    .and_then(Json::as_str)
                    .unwrap_or("")
                    .to_owned(),
                content,
            })
        }
        other => Err(Error::Container(format!(
            "vector content block type {other:?} is not supported"
        ))),
    }
}

/// `_validate_no_image_sp_tokens` for the reference vectors: the checkpoint
/// encoder refuses a user-supplied image marker. The serving path follows the
/// pinned official encoder instead, which treats the spelling as plain text.
///
/// The message never repeats the control spelling: a client that carries an
/// error into its next turn must not turn the error into a new refusal.
fn validate_no_image_tokens(message: &DsmlMessage) -> Result<()> {
    if let Content::Text(text) = &message.content {
        if text.contains(LEGACY_IMAGE_PLACEHOLDER) || text.contains(OFFICIAL_IMAGE_PLACEHOLDER) {
            return Err(Error::Container(
                "message content contains an image special token; images should be provided as \
                 image content blocks"
                    .into(),
            ));
        }
    }
    if let Some(reasoning) = &message.reasoning {
        if reasoning.contains(LEGACY_IMAGE_PLACEHOLDER)
            || reasoning.contains(OFFICIAL_IMAGE_PLACEHOLDER)
        {
            return Err(Error::Container(
                "reasoning_content contains an image special token".into(),
            ));
        }
    }
    Ok(())
}

/// `merge_tool_messages`: V4.1 has no standalone tool role; results become
/// `<tool_result>` blocks inside the preceding user turn.
fn merge_tool_messages(messages: Vec<DsmlMessage>) -> Vec<DsmlMessage> {
    let mut merged: Vec<DsmlMessage> = Vec::new();
    for message in messages {
        match message.role.as_str() {
            "tool" => {
                let mut message = message;
                let content = std::mem::take(&mut message.content);
                let block = Block::ToolResult {
                    tool_use_id: message.tool_call_id.clone().unwrap_or_default(),
                    content: match content {
                        Content::Blocks(blocks) => ToolContent::Blocks(blocks),
                        Content::Text(text) => ToolContent::Text(text),
                    },
                };
                let attach = matches!(merged.last(), Some(last) if last.role == "user"
                    && matches!(last.content, Content::Blocks(_)));
                if attach {
                    if let Some(Content::Blocks(blocks)) =
                        merged.last_mut().map(|message| &mut message.content)
                    {
                        blocks.push(block);
                    }
                } else {
                    merged.push(DsmlMessage {
                        role: "user".into(),
                        content: Content::Blocks(vec![block]),
                        ..DsmlMessage::default()
                    });
                }
            }
            "user" => {
                let mut message = message;
                let blocks = std::mem::take(&mut message.content).into_blocks();
                let attach = match merged.last() {
                    Some(last) => {
                        last.role == "user"
                            && matches!(last.content, Content::Blocks(_))
                            && last.task.is_none()
                    }
                    None => false,
                };
                if attach {
                    if let Some(Content::Blocks(existing)) =
                        merged.last_mut().map(|message| &mut message.content)
                    {
                        existing.extend(blocks);
                    }
                } else {
                    message.content = Content::Blocks(blocks);
                    merged.push(message);
                }
            }
            _ => merged.push(message),
        }
    }
    merged
}

/// `sort_tool_results_by_call_order`: inside one user turn, order the
/// `<tool_result>` blocks by the call order of the assistant turn before them.
fn sort_tool_results_by_call_order(mut messages: Vec<DsmlMessage>) -> Vec<DsmlMessage> {
    let mut order: Vec<(String, usize)> = Vec::new();
    for message in &mut messages {
        match message.role.as_str() {
            "assistant" if !message.tool_calls.is_empty() => {
                order.clear();
                for (index, call) in message.tool_calls.iter().enumerate() {
                    if let Some(id) = call.id.as_deref().filter(|id| !id.is_empty()) {
                        order.push((id.to_owned(), index));
                    }
                }
            }
            "user" => {
                let Content::Blocks(blocks) = &mut message.content else {
                    continue;
                };
                let tool_results = blocks
                    .iter()
                    .filter(|block| matches!(block, Block::ToolResult { .. }))
                    .count();
                if tool_results > 1 && !order.is_empty() {
                    let mut sorted: Vec<Block> = blocks
                        .iter()
                        .filter(|block| matches!(block, Block::ToolResult { .. }))
                        .cloned()
                        .collect();
                    sorted.sort_by_key(|block| match block {
                        Block::ToolResult { tool_use_id, .. } => order
                            .iter()
                            .find(|(id, _)| id == tool_use_id)
                            .map(|(_, index)| *index)
                            .unwrap_or(0),
                        _ => 0,
                    });
                    let mut next = 0usize;
                    for block in blocks.iter_mut() {
                        if matches!(block, Block::ToolResult { .. }) {
                            *block = sorted[next].clone();
                            next += 1;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    messages
}

/// `process_image_messages`: image blocks become the image placeholder as a
/// text block, in place.
fn process_image_messages(
    messages: Vec<DsmlMessage>,
    placeholder: &str,
    refuse_markers: bool,
) -> Result<Vec<DsmlMessage>> {
    let mut out = Vec::with_capacity(messages.len());
    for mut message in messages {
        let blocks = match std::mem::take(&mut message.content) {
            Content::Blocks(blocks) => blocks,
            other => {
                // Plain text is already the rendered form: put it back.
                message.content = other;
                out.push(message);
                continue;
            }
        };
        message.content =
            Content::Blocks(process_image_blocks(blocks, placeholder, refuse_markers)?);
        out.push(message);
    }
    Ok(out)
}

fn process_image_blocks(
    blocks: Vec<Block>,
    placeholder: &str,
    refuse_markers: bool,
) -> Result<Vec<Block>> {
    let mut out = Vec::with_capacity(blocks.len());
    for block in blocks {
        match block {
            Block::Image { .. } => out.push(Block::Text(placeholder.to_owned())),
            Block::ToolResult {
                tool_use_id,
                content: ToolContent::Blocks(nested),
            } => out.push(Block::ToolResult {
                tool_use_id,
                content: ToolContent::Blocks(process_image_blocks(
                    nested,
                    placeholder,
                    refuse_markers,
                )?),
            }),
            Block::Text(text) => {
                if refuse_markers
                    && (text.contains(LEGACY_IMAGE_PLACEHOLDER)
                        || text.contains(OFFICIAL_IMAGE_PLACEHOLDER))
                {
                    // Never echo the control spelling: an agent that quotes
                    // this error back into its next turn would poison the
                    // conversation.
                    return Err(Error::Container(
                        "text block contains an image placeholder: images should be separate \
                         content blocks"
                            .into(),
                    ));
                }
                out.push(Block::Text(text));
            }
            other => out.push(other),
        }
    }
    Ok(out)
}

/// `find_last_user_index`: mid-conversation system messages count as user
/// turns; a user turn holding only tool results does not. `usize::MAX` when
/// no turn qualifies.
fn find_last_user_index(messages: &[DsmlMessage]) -> usize {
    for (index, message) in messages.iter().enumerate().rev() {
        let is_turn = message.role == "user" || (message.role == "system" && index > 0);
        if !is_turn {
            continue;
        }
        if let Content::Blocks(blocks) = &message.content {
            if !blocks
                .iter()
                .any(|block| matches!(block, Block::Text(_) | Block::Image { .. }))
            {
                continue;
            }
        }
        return index;
    }
    usize::MAX
}

/// `_drop_thinking_messages`: the checkpoint reference drops non-essential
/// messages before the last user turn when thinking is dropped.
fn drop_thinking_messages(messages: &[DsmlMessage]) -> Vec<DsmlMessage> {
    let last_user = find_last_user_index(messages);
    messages
        .iter()
        .enumerate()
        .map(|(index, message)| (index, message.clone()))
        .filter_map(|(index, mut message)| {
            let keep = matches!(
                message.role.as_str(),
                "user" | "system" | "tool" | "latest_reminder" | "direct_search_results"
            ) || index >= last_user;
            if keep {
                Some(message)
            } else if message.role == "assistant" {
                message.reasoning = None;
                Some(message)
            } else {
                None
            }
        })
        .collect()
}

/// `_encode_messages_text`.
fn encode_text(full: &[DsmlMessage], context_len: usize, case: &Case) -> Result<RenderedPrompt> {
    let mut prompt = Out::default();
    if case.context.is_empty() {
        prompt.special(BOS);
    }
    // The reference keeps reasoning when the conversation renders a tool
    // prompt, and drops it otherwise. That is a rendering decision, not a
    // message filter: every message is still rendered.
    let has_tools = full.iter().any(|message| !message.tools.is_empty());
    let effective_drop = case.drop_thinking && !has_tools;
    // A serving render never takes the drop-thinking pass, and the case
    // already owns the message list: borrow it rather than cloning the whole
    // conversation just to index it. The `dropped` binding keeps the filtered
    // vector path's list alive for the render loop.
    let dropped;
    let (render_from, dropped_context_len): (&[DsmlMessage], usize) =
        if !case.recipe_serving && case.thinking_mode && effective_drop {
            dropped = drop_thinking_messages(full);
            (
                dropped.as_slice(),
                drop_thinking_messages(&case.context).len(),
            )
        } else {
            (full, context_len)
        };
    let mut leading_system_end = None;
    let mut leading_system = true;
    for index in dropped_context_len..render_from.len() {
        prompt.append(render_message(index, render_from, case, effective_drop)?);
        if leading_system {
            if render_from[index].role == "system" {
                leading_system_end = Some(prompt.text.len());
            } else {
                leading_system = false;
            }
        }
    }
    let replay_end = append_generation_tail(&mut prompt, case, has_tools);
    Ok(RenderedPrompt {
        text: prompt.text,
        special_ranges: prompt.special_ranges,
        replay_end,
        leading_system_end,
    })
}

/// Append the production generation prompt after the rendered messages.
///
/// The header is the last rendered bytes every replay reproduces. The marker
/// after it is not: the next render chooses it from the client's history (an
/// assistant turn whose reasoning was dropped renders the closed marker), and
/// a forced tool choice appends its call-block prefix after the marker.
fn append_generation_tail(prompt: &mut Out, case: &Case, has_tools: bool) -> Option<usize> {
    if !case.recipe_serving {
        return None;
    }
    prompt.special(ASSISTANT_SP);
    let replay_end = Some(prompt.text.len());
    prompt.special(if case.thinking_mode {
        THINK_OPEN
    } else {
        THINK_CLOSE
    });
    if case.tool_choice_required && has_tools {
        prompt.plain("\n\n<");
        prompt.special(DSML);
        prompt.plain(" calls>\n");
    }
    replay_end
}

/// Render `suffix` after a proven [`RenderedPrefix`].
///
/// The prefix carries the BOS marker, the index-0 markers and every covered
/// message, so the loop starts at the global index `start` (the prefix's own
/// message count) and the tail is the same [`append_generation_tail`] the full
/// render writes. A user turn directly after a user turn is the text-only
/// merge: `merge_tool_messages` joins the two bodies with one blank line and
/// the prefix already wrote the marker and the earlier body, so only the
/// separator and the appended body are written here. `declared_tools` is the
/// full conversation's tool presence; the suffix's case has no declarations,
/// so it is passed separately.
fn encode_text_continuation(
    suffix: &[DsmlMessage],
    start: usize,
    prefix_last_role: Option<&str>,
    prefix: &RenderedPrefix,
    case: &Case,
    declared_tools: bool,
) -> Result<RenderedPrompt> {
    let mut ordered = 0;
    for range in &prefix.special_ranges {
        if range.start < ordered || range.end < range.start || range.end > prefix.text.len() {
            return Err(Error::Container(
                "a continuation prefix carries a malformed control-token range".into(),
            ));
        }
        ordered = range.end;
    }
    let mut prompt = Out {
        text: prefix.text.clone(),
        special_ranges: prefix.special_ranges.clone(),
    };
    let effective_drop = case.drop_thinking && !declared_tools;
    // The prefix's recorded preamble end is this prompt's end unless the
    // prefix stops exactly at the preamble. A system-only first turn is then
    // extended by suffix system messages, and the full render names the later
    // end; a non-system suffix leaves the recorded end where it is.
    let mut leading_system_end = prefix.leading_system_end;
    let mut leading_system_open = prefix.leading_system_end == Some(prefix.text.len());
    let mut previous_role = prefix_last_role;
    for (offset, message) in suffix.iter().enumerate() {
        let role = message.role.as_str();
        if role == "user" && previous_role == Some("user") {
            prompt.plain("\n\n");
            prompt.plain(&user_content(message, image_placeholder(true)));
        } else {
            prompt.append(render_serving_message(
                start + offset,
                message,
                case,
                effective_drop,
            )?);
        }
        if leading_system_open {
            if role == "system" {
                leading_system_end = Some(prompt.text.len());
            } else {
                leading_system_open = false;
            }
        }
        previous_role = Some(role);
    }
    let replay_end = append_generation_tail(&mut prompt, case, declared_tools);
    Ok(RenderedPrompt {
        text: prompt.text,
        special_ranges: prompt.special_ranges,
        replay_end,
        // The prefix's end when it already closed the preamble, or the last
        // suffix system message when the prefix ended at the preamble.
        leading_system_end,
    })
}

/// `render_message`: one message of a full-fidelity (vector) render. A
/// serving case takes [`render_serving_message`] instead, which is the same
/// role blocks without the vector-only lookahead and generation prompt.
fn render_message(
    index: usize,
    messages: &[DsmlMessage],
    case: &Case,
    drop_thinking: bool,
) -> Result<Out> {
    if case.recipe_serving {
        return render_serving_message(index, &messages[index], case, drop_thinking);
    }
    let message = &messages[index];
    let role = message.role.as_str();
    let mut prompt = render_message_prefix(index, role, case);
    if !render_role_block(index, message, case, &mut prompt)? {
        // The checkpoint reference opens the assistant marker from the
        // preceding turn; this branch keeps its official-vector bytes.
        let last_user = find_last_user_index(messages);
        let prev_has_task = index > 0 && messages[index - 1].task.is_some();
        if case.thinking_mode && !prev_has_task && (!drop_thinking || index >= last_user) {
            if let Some(reasoning) = &message.reasoning {
                prompt.plain(reasoning);
            }
            prompt.special(THINK_CLOSE);
        }
        prompt.plain(&text_of(message));
        if !message.tool_calls.is_empty() {
            prompt.append(render_tool_calls(&message.tool_calls, &case.tag_separator)?);
        }
        if !message.wo_eos {
            prompt.special(EOS);
        }
    }

    let last_user = find_last_user_index(messages);
    let next_is_turn = messages
        .get(index + 1)
        .map(|next| !matches!(next.role.as_str(), "assistant" | "latest_reminder"))
        .unwrap_or(false);
    if next_is_turn {
        return Ok(prompt);
    }
    if message.task.is_none() && (role == "user" || (role == "system" && index > 0)) {
        prompt.special(ASSISTANT_SP);
        if case.thinking_mode && (!drop_thinking || index >= last_user) {
            prompt.special(THINK_OPEN);
        } else {
            prompt.special(THINK_CLOSE);
        }
    }
    render_task(message, case, &mut prompt)?;
    Ok(prompt)
}

/// The production (serving) render of one message.
///
/// It writes the same role blocks as [`render_message`] but the assistant
/// marker is the production one (open only when the reasoning block carries
/// bytes), and there is no vector-only generation-prompt postlude. `index` is
/// the message's position in the full conversation, so a continuation that
/// renders only a suffix still gets the index-0 and reasoning rules right.
fn render_serving_message(
    index: usize,
    message: &DsmlMessage,
    case: &Case,
    drop_thinking: bool,
) -> Result<Out> {
    let mut prompt = render_message_prefix(index, &message.role, case);
    if !render_role_block(index, message, case, &mut prompt)? {
        // The production encoder renders the assistant marker itself. The
        // marker is the thinking-open token only when the reasoning block
        // carries bytes; an empty block renders the closed marker.
        let mut reasoning_block = Out::default();
        if case.thinking_mode && index > 0 && !drop_thinking {
            if let Some(reasoning) = &message.reasoning {
                reasoning_block.plain(reasoning);
            }
            reasoning_block.special(THINK_CLOSE);
        }
        prompt.special(ASSISTANT_SP);
        prompt.special(if reasoning_block.text.is_empty() {
            THINK_CLOSE
        } else {
            THINK_OPEN
        });
        prompt.append(reasoning_block);
        prompt.plain(&text_of(message));
        if !message.tool_calls.is_empty() {
            prompt.append(render_tool_calls(&message.tool_calls, &case.tag_separator)?);
        }
        if !message.wo_eos {
            prompt.special(EOS);
        }
    }
    render_task(message, case, &mut prompt)?;
    Ok(prompt)
}

/// The reasoning-effort preamble and the index-0 system marker both renderers
/// write before a role block.
fn render_message_prefix(index: usize, role: &str, case: &Case) -> Out {
    let mut prompt = Out::default();
    let effort = case.reasoning_effort.unwrap_or_default();
    let effort_prefix = if index == 0 && case.thinking_mode {
        fill(
            REASONING_EFFORT_TEMPLATE,
            &[("budget", &effort.budget().to_string())],
        )
    } else {
        String::new()
    };
    if index == 0 && (!effort_prefix.is_empty() || role == "system") {
        prompt.special(SYSTEM_SP);
    }
    prompt.plain(&effort_prefix);
    prompt
}

/// Every role except `assistant`, whose marker differs between the serving and
/// the vector renderer. Returns false when the caller must write the assistant
/// block itself.
fn render_role_block(
    index: usize,
    message: &DsmlMessage,
    case: &Case,
    prompt: &mut Out,
) -> Result<bool> {
    match message.role.as_str() {
        "system" => {
            if index > 0 {
                prompt.special(SYSTEM_SP);
            }
            prompt.plain(&text_of(message));
            if !message.tools.is_empty() {
                prompt.plain("\n\n");
                prompt.append(render_tools(
                    &message.tools,
                    &case.tag_separator,
                    case.recipe_serving,
                )?);
            }
            if let Some(format) = &message.response_format {
                prompt.plain("\n\n");
                prompt.plain(&fill(
                    RESPONSE_FORMAT_TEMPLATE,
                    &[("schema", &python_dumps(format)?)],
                ));
            }
        }
        "user" => {
            prompt.special(USER_SP);
            prompt.plain(&user_content(
                message,
                image_placeholder(case.recipe_serving),
            ));
        }
        "latest_reminder" => {
            prompt.special(LATEST_REMINDER_SP);
            prompt.plain(&text_of(message));
        }
        "tool" => {
            return Err(Error::Container(
                "deepseek_v41 merges tool messages into user; preprocess with \
                 merge_tool_messages()"
                    .into(),
            ));
        }
        "assistant" => return Ok(false),
        other => {
            return Err(Error::Container(format!(
                "unknown message role {other:?} in the DeepSeek V4.1 encoder"
            )))
        }
    }
    Ok(true)
}

/// Quick-instruction tasks are not part of the V4.1 production encoder; keep
/// ember's task suffix for the packages that use it.
fn render_task(message: &DsmlMessage, case: &Case, prompt: &mut Out) -> Result<()> {
    let Some(task) = &message.task else {
        return Ok(());
    };
    let token = TASK_TOKENS
        .iter()
        .find(|(name, _)| name == task)
        .map(|(_, token)| *token)
        .ok_or_else(|| {
            Error::Container(format!(
                "invalid task '{task}'; valid tasks are action, query, authority, domain, \
                 title, read_url"
            ))
        })?;
    if task != "action" {
        prompt.special(token);
    } else {
        prompt.special(ASSISTANT_SP);
        prompt.special(if case.thinking_mode {
            THINK_OPEN
        } else {
            THINK_CLOSE
        });
        prompt.special(token);
    }
    Ok(())
}

/// The text a role renders: block content joins its text blocks with one
/// blank line (the reference sets the same joined text on the message).
fn text_of(message: &DsmlMessage) -> String {
    match &message.content {
        Content::Text(text) => text.clone(),
        Content::Blocks(blocks) => blocks
            .iter()
            .filter_map(|block| match block {
                Block::Text(text) => Some(text.clone()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n\n"),
    }
}

/// The user turn renders every block: text as text, tool results in their
/// wrapper, anything else named as unsupported.
fn user_content(message: &DsmlMessage, placeholder: &str) -> String {
    match &message.content {
        Content::Text(text) => text.clone(),
        Content::Blocks(blocks) => blocks
            .iter()
            .map(|block| match block {
                Block::Text(text) => text.clone(),
                Block::ToolResult { content, .. } => {
                    let inner = match content {
                        ToolContent::Text(text) => text.clone(),
                        ToolContent::Blocks(blocks) => blocks
                            .iter()
                            .map(|block| match block {
                                Block::Text(text) => text.clone(),
                                other => format!("[Unsupported {}]", block_kind(other)),
                            })
                            .collect::<Vec<_>>()
                            .join("\n\n"),
                    };
                    fill(TOOL_OUTPUT_TEMPLATE, &[("content", &inner)])
                }
                Block::Image { .. } => placeholder.to_owned(),
            })
            .collect::<Vec<_>>()
            .join("\n\n"),
    }
}

fn block_kind(block: &Block) -> &'static str {
    match block {
        Block::Text(_) => "text",
        Block::Image { .. } => "image",
        Block::ToolResult { .. } => "tool_result",
    }
}

/// `render_tools`.
fn render_tools(tools: &[Json], tag_separator: &str, recipe_serving: bool) -> Result<Out> {
    let mut schemas = Vec::with_capacity(tools.len());
    for tool in tools {
        let document = if recipe_serving {
            tool_from_openai_format(tool)?
        } else {
            tool_from_openai_format_legacy(tool)?
        };
        schemas.push(python_dumps(&document)?);
    }
    let mut out = Out::default();
    out.filled(
        TOOLS_TEMPLATE,
        &[
            ("calls", &tag(tag_separator, "calls")),
            ("invoke", &tag(tag_separator, "invoke")),
            ("parameter", &tag(tag_separator, "parameter")),
            ("tool_schemas", &schemas.join("\n")),
        ],
        &[
            ("dsml", DSML),
            ("think_open", THINK_OPEN),
            ("think_close", THINK_CLOSE),
        ],
    );
    Ok(out)
}

/// The function document the tool prompt serializes. The production encoder
/// lists exactly the name, description and parameter schema; the OpenAI
/// envelope and `strict` are request controls, not prompt material.
fn tool_from_openai_format(tool: &Json) -> Result<Json> {
    let object = tool.as_object().ok_or_else(|| {
        Error::Container("a tool declaration must be an object with a function".into())
    })?;
    let function = object
        .get("function")
        .and_then(Json::as_object)
        .ok_or_else(|| {
            Error::Container("a tool declaration must carry its function object".into())
        })?;
    let name = function
        .get("name")
        .and_then(Json::as_str)
        .ok_or_else(|| Error::Container("a tool function must carry a name".into()))?;
    let description = function
        .get("description")
        .and_then(Json::as_str)
        .unwrap_or("");
    let parameters = function
        .get("parameters")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    Ok(serde_json::json!({
        "name": name,
        "description": description,
        "parameters": parameters,
    }))
}

/// The checkpoint reference's function document: the declared function object
/// as written, including keys such as `strict` and any namespace merge.
fn tool_from_openai_format_legacy(tool: &Json) -> Result<Json> {
    let object = tool.as_object().ok_or_else(|| {
        Error::Container("a tool declaration must be an object with a function".into())
    })?;
    let mut function = object.get("function").cloned().ok_or_else(|| {
        Error::Container("a tool declaration must carry its function object".into())
    })?;
    let map = function.as_object_mut().ok_or_else(|| {
        Error::Container("a tool declaration's function must be an object".into())
    })?;
    let (namespace, description) = match object.get("namespace") {
        Some(Json::String(name)) => (Some(name.clone()), None),
        Some(value) => (
            value.get("name").and_then(Json::as_str).map(str::to_owned),
            value
                .get("description")
                .and_then(Json::as_str)
                .map(str::to_owned),
        ),
        None => (None, None),
    };
    let name = map
        .get("name")
        .and_then(Json::as_str)
        .ok_or_else(|| Error::Container("a tool function must carry a name".into()))?
        .to_owned();
    let (namespace, name) = split_tool_name(&name, namespace.as_deref())?;
    if let Some(description) = description {
        let existing = map.get("description").and_then(Json::as_str).unwrap_or("");
        map.insert(
            "description".into(),
            Json::String(format!("{description}\n{existing}")),
        );
    }
    map.insert(
        "name".into(),
        Json::String(match namespace {
            None => name,
            Some(namespace) => format!("{namespace}::{name}"),
        }),
    );
    Ok(function)
}

/// `_split_tool_name`.
fn split_tool_name(name: &str, namespace: Option<&str>) -> Result<(Option<String>, String)> {
    let (namespace, name) = match name.split_once("::") {
        None => (namespace.map(str::to_owned), name.to_owned()),
        Some((prefix, bare)) => {
            if let Some(explicit) = namespace {
                if explicit != prefix {
                    return Err(Error::Container(format!(
                        "conflicting tool namespaces: {explicit} != {prefix}"
                    )));
                }
            }
            (Some(prefix.to_owned()), bare.to_owned())
        }
    };
    if name.contains("::") {
        return Err(Error::Container(format!(
            "tool name must not contain '::': {name}"
        )));
    }
    if namespace
        .as_deref()
        .is_some_and(|namespace| namespace.contains("::"))
    {
        return Err(Error::Container(format!(
            "tool namespace must not contain '::': {}",
            namespace.unwrap_or_default()
        )));
    }
    Ok((namespace, name))
}

/// `_tool_name_for_encoding` for one call.
fn tool_name_for_encoding(call: &DsmlToolCall) -> Result<String> {
    let (namespace, name) = split_tool_name(&call.name, None)?;
    Ok(match namespace {
        None => name,
        Some(namespace) => format!("{namespace}::{name}"),
    })
}

/// `render_tool_calls`: the DSML block of an assistant turn.
fn render_tool_calls(calls: &[DsmlToolCall], tag_separator: &str) -> Result<Out> {
    let mut invocations: Vec<Out> = Vec::with_capacity(calls.len());
    for call in calls {
        let arguments = encode_arguments_to_dsml(call, tag_separator)?;
        let mut invocation = Out::default();
        invocation.filled(
            "<{dsml}{invoke} name=\"{name}\">\n",
            &[
                ("invoke", &tag(tag_separator, "invoke")),
                ("name", &tool_name_for_encoding(call)?),
            ],
            &[("dsml", DSML)],
        );
        invocation.append(arguments);
        invocation.plain("\n");
        invocation.filled(
            "</{dsml}{invoke}>",
            &[("invoke", &tag(tag_separator, "invoke"))],
            &[("dsml", DSML)],
        );
        invocations.push(invocation);
    }
    let mut out = Out::default();
    out.plain("\n\n");
    out.filled(
        "<{dsml}{calls}>\n",
        &[("calls", &tag(tag_separator, "calls"))],
        &[("dsml", DSML)],
    );
    for (index, invocation) in invocations.into_iter().enumerate() {
        if index > 0 {
            out.plain("\n");
        }
        out.append(invocation);
    }
    out.plain("\n");
    out.filled(
        "</{dsml}{calls}>",
        &[("calls", &tag(tag_separator, "calls"))],
        &[("dsml", DSML)],
    );
    Ok(out)
}

/// `encode_arguments_to_dsml`.
fn encode_arguments_to_dsml(call: &DsmlToolCall, tag_separator: &str) -> Result<Out> {
    let mut arguments = call.arguments.clone();
    for _ in 0..2 {
        match &arguments {
            Json::String(text) => match serde_json::from_str::<Json>(text) {
                Ok(parsed) => arguments = parsed,
                Err(_) => break,
            },
            _ => break,
        }
    }
    let entries: Vec<(String, &Json)> = match &arguments {
        Json::Object(map) => map.iter().map(|(k, v)| (k.clone(), v)).collect(),
        other => {
            return Err(Error::Container(format!(
                "tool call arguments for {} are not a JSON object: {other}",
                call.name
            )))
        }
    };
    let mut out = Out::default();
    for (index, (key, value)) in entries.iter().enumerate() {
        if index > 0 {
            out.plain("\n");
        }
        let (is_string, rendered) = match value {
            Json::String(text) => (true, text.clone()),
            other => (false, python_dumps(other)?),
        };
        out.filled(
            "<{dsml}{parameter} name=\"{key}\" string=\"{is_string}\">{value}</{dsml}{parameter}>",
            &[
                ("parameter", &tag(tag_separator, "parameter")),
                ("key", key),
                ("is_string", if is_string { "true" } else { "false" }),
                ("value", &rendered),
            ],
            &[("dsml", DSML)],
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vendor(name: &str) -> String {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../vendor/deepseek-encoder/tests")
            .join(name);
        std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()))
    }

    fn vector(index: u32) -> (Case, String) {
        let doc: Json = serde_json::from_str(&vendor(&format!("test_input_{index}.json"))).unwrap();
        let case = Case::from_vector(&doc, " ").unwrap();
        let output = vendor(&format!("test_output_{index}.txt"));
        (case, output)
    }

    #[test]
    fn official_vectors_render_byte_for_byte() {
        for index in 1..=5 {
            let (case, want) = vector(index);
            let got = DsmlEncoder::default().render_case(&case).unwrap();
            if got != want {
                eprintln!("--- vector {index} want ---\n{want}\n--- got ---\n{got}");
            }
            assert_eq!(got, want, "official vector {index} differs");
        }
    }

    fn golden(case: &str) -> String {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/chat_goldens/dsv41")
            .join(format!("{case}.txt"));
        std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()))
    }

    fn weather_tool() -> Json {
        serde_json::json!({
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
        })
    }

    /// One golden case in ember's serving shape, mirroring the oracle's case
    /// definitions in Ember's golden generator one for one.
    struct Serving {
        messages: Vec<Message>,
        tools: Option<Vec<Json>>,
        opts: crate::chat::RenderOptions,
    }

    fn serving(case: &str) -> Serving {
        let mut opts = crate::chat::RenderOptions::default();
        opts.style.format = crate::chat::ChatFormat::DeepSeek;
        // The golden corpus pins the official chat-mode cases explicitly; the
        // `think` cases below opt back in. Serving's default is thinking (see
        // `the_serving_default_is_thinking_and_explicit_chat_stays_chat`).
        opts.enable_thinking = Some(false);
        let mut think = || {
            opts.enable_thinking = Some(true);
        };
        match case {
            "plain" => Serving {
                messages: vec![Message::user("Hello there!")],
                tools: None,
                opts,
            },
            "system" => {
                think();
                Serving {
                    messages: vec![
                        Message::system("You are a helpful assistant."),
                        Message::user("What is 2+2?"),
                    ],
                    tools: None,
                    opts,
                }
            }
            "assistant_reasoning" => {
                think();
                let mut reply = Message::assistant("The Moon pulls the oceans.");
                reply.reasoning = Some("Tides come from gravity.".into());
                Serving {
                    messages: vec![
                        Message::user("Explain tides."),
                        reply,
                        Message::user("And the Sun?"),
                    ],
                    tools: None,
                    opts,
                }
            }
            "tool_history" => {
                think();
                let mut call = Message::assistant("");
                call.tool_calls = vec![crate::chat::ToolCallMessage {
                    id: Some("call_1".into()),
                    name: "get_weather".into(),
                    arguments: serde_json::json!({
                        "location": "Zürich",
                        "unit": "celsius",
                        "note": "emoji 😀 <tag> & 'quote'"
                    }),
                }];
                let mut result = Message::user("{\"temp\": 21, \"sky\": \"晴れ\"}");
                result.role = "tool".into();
                result.tool_call_id = Some("call_1".into());
                Serving {
                    messages: vec![Message::user("What's the weather in Zürich?"), call, result],
                    tools: None,
                    opts,
                }
            }
            "tools_prompt" => {
                think();
                Serving {
                    messages: vec![
                        Message::system("You are a helpful assistant."),
                        Message::user("What's the weather?"),
                    ],
                    tools: Some(vec![weather_tool()]),
                    opts,
                }
            }
            "empty_tools" => Serving {
                messages: vec![Message::user("What's the weather?")],
                tools: Some(Vec::new()),
                opts,
            },
            "image_prompt" => Serving {
                messages: vec![Message::user(
                    "See this:\u{0}EMBER_IMAGE_0\u{0}and that:\u{0}EMBER_IMAGE_1\u{0}what are they?",
                )],
                tools: None,
                opts,
            },
            other => panic!("unknown dsml golden case {other}"),
        }
    }

    /// The no-op fast path must render exactly the transformed path's bytes.
    /// The gate is the post-transform identity, not the fixture: the ordinary
    /// serving shapes take the fast path, while a tool turn, two adjacent user
    /// turns and structured content take the full path.
    ///
    /// This fails before the change because `run_transformed` and
    /// `needs_preprocessing` do not exist; the golden test
    /// `renders_the_serving_prompt_like_the_goldens` remains the byte gate for
    /// both paths.
    #[test]
    fn a_serving_fast_path_renders_the_transformed_path_byte_for_byte() {
        let encoder = DsmlEncoder::default();
        for case in [
            "plain",
            "system",
            "assistant_reasoning",
            "tools_prompt",
            "empty_tools",
            "image_prompt",
        ] {
            let spec = serving(case);
            let spec_case =
                Case::from_serving(&spec.messages, spec.tools.as_deref(), &spec.opts, " ").unwrap();
            let reference = encoder
                .run_transformed(&spec_case)
                .unwrap_or_else(|error| panic!("{case}: transformed: {error}"));
            let got = encoder
                .render_prompt(&spec.messages, spec.tools.as_deref(), &spec.opts)
                .unwrap_or_else(|error| panic!("{case}: rendered: {error}"));
            assert_eq!(got, reference, "{case}: the fast path differs");
        }

        let plain = serving("plain");
        assert!(!needs_preprocessing(
            &Case::from_serving(&plain.messages, None, &plain.opts, " ").unwrap()
        ));
        let tool = serving("tool_history");
        assert!(needs_preprocessing(
            &Case::from_serving(&tool.messages, None, &tool.opts, " ").unwrap()
        ));
        let merged = vec![Message::user("one"), Message::user("two")];
        assert!(needs_preprocessing(
            &Case::from_serving(&merged, None, &plain.opts, " ").unwrap()
        ));
        let structured = vec![DsmlMessage {
            role: "user".into(),
            content: Content::Blocks(vec![Block::Text("one".into())]),
            ..DsmlMessage::default()
        }];
        assert!(needs_preprocessing(&Case {
            messages: structured,
            recipe_serving: true,
            ..Case::default()
        }));
    }

    #[test]
    fn renders_the_serving_prompt_like_the_goldens() {
        for case in [
            "plain",
            "system",
            "assistant_reasoning",
            "tool_history",
            "tools_prompt",
            "empty_tools",
            "image_prompt",
        ] {
            let spec = serving(case);
            let encoder = DsmlEncoder::default();
            let mut got = encoder
                .render(&spec.messages, spec.tools.as_deref(), &spec.opts)
                .unwrap_or_else(|error| panic!("{case}: {error}"));
            if case == "image_prompt" {
                // The serving path swaps each sentinel for the family's
                // image block after rendering; the golden pins the result.
                for index in 0..2 {
                    let placeholder = crate::chat::image_placeholder(index);
                    let (block, _) = crate::chat::image_block(crate::chat::ChatFormat::DeepSeek, 0);
                    got = got.replace(&placeholder, &block);
                }
            }
            let want = golden(case);
            if got != want {
                eprintln!("--- {case} want ---\n{want}\n--- got ---\n{got}");
            }
            assert_eq!(got, want, "golden case {case} differs");
        }
    }

    /// The serving encoder writes the official `<｜image｜>` marker; only the
    /// full vendored `encoding.py` vectors keep the legacy
    /// `<｜deepseek_image｜>` spelling. The HTTP route also substitutes the
    /// marker for the checkpoint id, but the encoder API is reachable on its
    /// own, so the spelling must be right there too.
    #[test]
    fn the_serving_encoder_spells_the_official_image_marker() {
        let case = Case {
            messages: vec![DsmlMessage {
                role: "user".into(),
                content: Content::Blocks(vec![
                    Block::Text("look:".into()),
                    Block::Image {
                        url: "data:image/png;base64,AAAA".into(),
                    },
                ]),
                ..DsmlMessage::default()
            }],
            ..Case::default()
        };
        let encoder = DsmlEncoder::default();
        let mut serving = case.clone();
        serving.recipe_serving = true;
        let rendered = encoder.render_case(&serving).unwrap();
        assert!(
            rendered.contains("<｜image｜>"),
            "serving writes the official marker: {rendered:?}"
        );
        assert!(
            !rendered.contains("<｜deepseek_image｜>"),
            "serving does not write the legacy marker: {rendered:?}"
        );
        let rendered = encoder.render_case(&case).unwrap();
        assert!(
            rendered.contains("<｜deepseek_image｜>"),
            "the vendored vectors keep their byte-for-byte spelling: {rendered:?}"
        );
    }

    /// The serving default is the official runtime's thinking mode; an
    /// explicit control still selects chat. This is the regression that keeps
    /// the encoder from silently rendering `</think>` (a thinking-closed prompt)
    /// when a client sends no switch, which is what the GSM8K harness does.
    #[test]
    fn the_serving_default_is_thinking_and_explicit_chat_stays_chat() {
        let encoder = DsmlEncoder::default();
        let mut opts = crate::chat::RenderOptions::default();
        opts.style.format = crate::chat::ChatFormat::DeepSeek;
        let messages = [Message::user("Hello there!")];
        let thinking = encoder.render(&messages, None, &opts).unwrap();
        assert_eq!(
            thinking,
            concat!(
                "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 ",
                "(range 1-100, the higher the value, the more thorough the reasoning)",
                "\n\n<｜User｜>Hello there!<｜Assistant｜><think>"
            )
        );
        let chat = crate::chat::RenderOptions {
            enable_thinking: Some(false),
            ..opts.clone()
        };
        let rendered = encoder.render(&messages, None, &chat).unwrap();
        assert_eq!(rendered, golden("plain"));
        let explicit = crate::chat::RenderOptions {
            enable_thinking: Some(true),
            ..opts.clone()
        };
        assert_eq!(
            encoder.render(&messages, None, &explicit).unwrap(),
            thinking
        );
    }

    #[test]
    fn official_vector_goldens_match_the_corpus() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/chat_goldens/dsv41");
        for index in 1..=5 {
            let input =
                std::fs::read_to_string(dir.join(format!("official_{index}.json"))).unwrap();
            let doc: Json = serde_json::from_str(&input).unwrap();
            let case = Case::from_vector(&doc, " ").unwrap();
            let got = DsmlEncoder::default().render_case(&case).unwrap();
            let want = std::fs::read_to_string(dir.join(format!("official_{index}.txt"))).unwrap();
            assert_eq!(got, want, "official vector {index} differs from the corpus");
        }
    }

    #[test]
    fn the_asset_document_is_schema_valid() {
        let doc: Json = serde_json::from_str(include_str!(
            "../../../fixtures/deepseek/encoder/deepseek_encoder.json"
        ))
        .unwrap();
        let encoder = DsmlEncoder::from_asset_doc(&doc).unwrap();
        assert_eq!(encoder.tag_separator(), " ");
        assert_eq!(
            encoder.tag_separator(),
            DsmlEncoder::default().tag_separator()
        );
    }

    /// The raw-export fallback must be the exact document `packager
    /// dsv41-encoder` writes: 303 bytes, sha256 `c992bb5f…`. The fixture is
    /// the packager's canonical output, so a change to either the constant or
    /// the fixture fails here instead of silently changing the prompt format.
    #[test]
    fn the_builtin_encoder_document_equals_the_packager_asset() {
        assert_eq!(BUILTIN_ENCODER_ASSET.len(), BUILTIN_ENCODER_ASSET_LEN);
        assert_eq!(
            hex::encode(crate::crypto::sha256(BUILTIN_ENCODER_ASSET)),
            BUILTIN_ENCODER_ASSET_SHA256
        );
        assert_eq!(
            BUILTIN_ENCODER_ASSET,
            include_bytes!("../../../fixtures/deepseek/encoder/deepseek_encoder.official.json")
        );
        let encoder = DsmlEncoder::from_builtin_asset();
        assert_eq!(encoder.tag_separator(), " ");
    }

    #[test]
    fn an_asset_document_with_drifted_keys_or_pins_refuses() {
        let bad = serde_json::json!({
            "schema": "deepseek-encoder/2",
            "encoder": "deepseek-v4.1",
            "chat_template": "<｜Assistant｜>"
        });
        let err = DsmlEncoder::from_asset_doc(&bad).unwrap_err().to_string();
        assert!(err.contains("unknown key"), "{err}");
        let wrong_pin = serde_json::json!({
            "schema": "deepseek-encoder/2",
            "encoder": "deepseek-v4.1",
            "reference_sha256": &"0".repeat(64),
        });
        let err = DsmlEncoder::from_asset_doc(&wrong_pin)
            .unwrap_err()
            .to_string();
        assert!(err.contains("drifted"), "{err}");
        let wrong_id = serde_json::json!({
            "schema": "deepseek-encoder/2",
            "encoder": "deepseek-v3",
        });
        let err = DsmlEncoder::from_asset_doc(&wrong_id)
            .unwrap_err()
            .to_string();
        assert!(err.contains("deepseek-v4.1"), "{err}");
        let wrong_schema = serde_json::json!({"schema": "deepseek-encoder/9"});
        let err = DsmlEncoder::from_asset_doc(&wrong_schema)
            .unwrap_err()
            .to_string();
        assert!(err.contains("deepseek-encoder/2"), "{err}");
    }

    #[test]
    fn tools_without_a_leading_system_message_insert_an_empty_system_turn() {
        let opts = crate::chat::RenderOptions::default();
        let rendered = DsmlEncoder::default()
            .render(
                &[Message::user("What's the weather?")],
                Some(&[weather_tool()]),
                &opts,
            )
            .unwrap();
        assert!(
            rendered.starts_with(concat!(
                "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 ",
                "(range 1-100, the higher the value, the more thorough the reasoning)\n\n\n\n## Tools\n"
            )),
            "{rendered}"
        );
    }

    #[test]
    fn a_user_supplied_image_marker_is_plain_text_when_serving() {
        let opts = crate::chat::RenderOptions::default();
        let rendered = DsmlEncoder::default()
            .render(
                &[Message::user(
                    "look: <｜deepseek_image｜> and <｜image｜> literally",
                )],
                None,
                &opts,
            )
            .unwrap();
        // The official encoder pushes user text as plain text, so the marker
        // spelling survives verbatim and is encoded without the added
        // vocabulary (asserted by the golden row). It is not a control token.
        assert!(rendered.contains("<｜deepseek_image｜>"), "{rendered}");
        assert!(rendered.contains("<｜image｜>"), "{rendered}");
    }

    #[test]
    fn the_reference_vector_still_refuses_a_user_supplied_image_marker() {
        let case = Case::from_vector(
            &serde_json::json!({
                "messages": [{"role": "user", "content": "look: <｜deepseek_image｜>"}],
                "thinking_mode": "chat"
            }),
            " ",
        )
        .expect("vector");
        let err = DsmlEncoder::default()
            .render_case(&case)
            .unwrap_err()
            .to_string();
        assert!(err.contains("image special token"), "{err}");
        // The error must not quote the control spelling it refused.
        assert!(!err.contains("<｜deepseek_image｜>"), "{err}");
        assert!(!err.contains("<｜image｜>"), "{err}");
    }

    /// A continuation that starts from a proven prefix must render the same
    /// bytes as the full conversation, at every message boundary of every
    /// serving golden shape that takes the identity path.
    #[test]
    fn a_continuation_renders_the_full_conversation_byte_for_byte() {
        let encoder = DsmlEncoder::default();
        for case in [
            "plain",
            "system",
            "assistant_reasoning",
            "tools_prompt",
            "empty_tools",
        ] {
            let spec = serving(case);
            let full_case =
                Case::from_serving(&spec.messages, spec.tools.as_deref(), &spec.opts, " ")
                    .expect("full case");
            assert!(
                !needs_preprocessing(&full_case),
                "{case}: the test's full shape must take the identity path"
            );
            let full = encoder.run(&full_case).expect("full render");
            for split in 1..spec.messages.len() {
                let prefix_case = Case::from_serving(
                    &spec.messages[..split],
                    spec.tools.as_deref(),
                    &spec.opts,
                    " ",
                )
                .expect("prefix case");
                let prefix_render = encoder.run(&prefix_case).expect("prefix render");
                let replay_end = prefix_render.replay_end.expect("a serving prefix header");
                let cut = replay_end - BUILTIN_ASSISTANT_MARKER.len();
                assert_eq!(
                    prefix_render.text.get(cut..replay_end),
                    Some(BUILTIN_ASSISTANT_MARKER)
                );
                let prefix = RenderedPrefix {
                    text: prefix_render.text[..cut].to_owned(),
                    special_ranges: prefix_render
                        .special_ranges
                        .iter()
                        .filter(|range| range.end <= cut)
                        .cloned()
                        .collect(),
                    leading_system_end: prefix_render.leading_system_end,
                    start: prefix_case.messages.len(),
                };
                let continued = encoder
                    .render_prompt_continuing(
                        &spec.messages[split..],
                        prefix.start,
                        &spec.opts,
                        &prefix,
                        spec.messages[..split]
                            .last()
                            .map(|message| message.role.as_str()),
                        spec.tools.as_ref().is_some_and(|tools| !tools.is_empty()),
                    )
                    .unwrap_or_else(|error| {
                        panic!("{case} split {split}: the continuation renders: {error}")
                    });
                assert_eq!(
                    continued, full,
                    "{case} split {split}: the continuation differs from the full render"
                );
            }
        }
    }

    /// A user turn appended directly after a user turn is the text-only merge:
    /// the continuation writes the `\n\n` separator and the new body, not a
    /// second `<｜User｜>` marker.
    #[test]
    fn a_continuation_renders_the_text_only_user_merge() {
        let encoder = DsmlEncoder::default();
        let mut opts = crate::chat::RenderOptions::default();
        opts.style.format = crate::chat::ChatFormat::DeepSeek;
        opts.enable_thinking = Some(true);
        let previous = vec![
            Message::system("You are a coding assistant."),
            Message::user("Add 2 and 3."),
        ];
        let mut next = previous.clone();
        next.push(Message::user("Now double it."));
        next.push(Message::assistant("10"));
        next.push(Message::user("And the test?"));
        let full = encoder
            .render_prompt(&next, None, &opts)
            .expect("the merged conversation renders");
        let prefix_render = encoder
            .render_prompt(&previous, None, &opts)
            .expect("the prefix renders");
        let replay_end = prefix_render.replay_end.expect("header");
        let cut = replay_end - BUILTIN_ASSISTANT_MARKER.len();
        let prefix = RenderedPrefix {
            text: prefix_render.text[..cut].to_owned(),
            special_ranges: prefix_render
                .special_ranges
                .iter()
                .filter(|range| range.end <= cut)
                .cloned()
                .collect(),
            leading_system_end: prefix_render.leading_system_end,
            start: previous.len(),
        };
        let continued = encoder
            .render_prompt_continuing(
                &next[previous.len()..],
                prefix.start,
                &opts,
                &prefix,
                Some("user"),
                false,
            )
            .expect("the merged continuation renders");
        assert_eq!(continued, full);
        assert!(
            continued.text.contains("Add 2 and 3.\n\nNow double it."),
            "the merge is one blank line, not a second marker: {:?}",
            continued.text
        );
        assert_eq!(
            continued.text.matches("<｜User｜>").count(),
            2,
            "the three user turns render as the system's two user blocks plus the merge: {:?}",
            continued.text
        );
    }

    /// A prefix that ends at the leading system preamble is extended by suffix
    /// system messages, and a non-system message closes it at the prefix end.
    /// The continuation matches the full render in both cases.
    #[test]
    fn a_system_only_prefix_extends_its_preamble_end() {
        let encoder = DsmlEncoder::default();
        let mut opts = crate::chat::RenderOptions::default();
        opts.style.format = crate::chat::ChatFormat::DeepSeek;
        opts.enable_thinking = Some(false);
        let first = vec![Message::system("Policy")];
        let prefix_render = encoder
            .render_prompt(&first, None, &opts)
            .expect("the system prefix renders");
        let replay_end = prefix_render.replay_end.expect("header");
        let cut = replay_end - BUILTIN_ASSISTANT_MARKER.len();
        assert_eq!(
            prefix_render.leading_system_end,
            Some(cut),
            "a system-only first turn ends its preamble at the cut"
        );
        let prefix = RenderedPrefix {
            text: prefix_render.text[..cut].to_owned(),
            special_ranges: prefix_render
                .special_ranges
                .iter()
                .filter(|range| range.end <= cut)
                .cloned()
                .collect(),
            leading_system_end: prefix_render.leading_system_end,
            start: 1,
        };
        let suffix = vec![Message::system("More policy")];
        let mut all = first;
        all.extend(suffix.clone());
        let full = encoder
            .render_prompt(&all, None, &opts)
            .expect("the two-system prompt renders");
        let continued = encoder
            .render_prompt_continuing(&suffix, 1, &opts, &prefix, Some("system"), false)
            .expect("the system suffix continues");
        assert_eq!(continued, full);
        assert_eq!(
            continued.leading_system_end, full.leading_system_end,
            "the continuation extends the preamble across the suffix"
        );

        // The closing case: a user turn ends the preamble where the prefix
        // ended. Reporting None here disagreed with the fresh render's end.
        let suffix = vec![Message::user("Task")];
        let mut all = vec![Message::system("Policy")];
        all.extend(suffix.clone());
        let full = encoder
            .render_prompt(&all, None, &opts)
            .expect("the system-then-user prompt renders");
        let continued = encoder
            .render_prompt_continuing(&suffix, 1, &opts, &prefix, Some("system"), false)
            .expect("the user suffix continues");
        assert_eq!(continued, full);
        assert_eq!(
            continued.leading_system_end,
            Some(cut),
            "the closing suffix keeps the prefix's preamble end"
        );
    }

    /// A suffix the transforms would change is refused, so the caller falls
    /// back instead of publishing a prompt with a different structure.
    #[test]
    fn a_continuation_refuses_a_suffix_that_needs_preprocessing() {
        let encoder = DsmlEncoder::default();
        let mut opts = crate::chat::RenderOptions::default();
        opts.style.format = crate::chat::ChatFormat::DeepSeek;
        opts.enable_thinking = Some(false);
        let prefix_render = encoder
            .render_prompt(&[Message::user("Hello")], None, &opts)
            .expect("prefix");
        let replay_end = prefix_render.replay_end.expect("header");
        let cut = replay_end - BUILTIN_ASSISTANT_MARKER.len();
        let prefix = RenderedPrefix {
            text: prefix_render.text[..cut].to_owned(),
            special_ranges: prefix_render
                .special_ranges
                .iter()
                .filter(|range| range.end <= cut)
                .cloned()
                .collect(),
            leading_system_end: prefix_render.leading_system_end,
            start: 1,
        };
        let mut tool_result = Message::user("{\"ok\": true}");
        tool_result.role = "tool".into();
        assert!(
            encoder
                .render_prompt_continuing(&[tool_result], 1, &opts, &prefix, Some("user"), false)
                .is_err(),
            "a tool result cannot follow a continuation without preprocessing"
        );
        assert!(
            encoder
                .render_prompt_continuing(
                    &[Message::user("again")],
                    2,
                    &opts,
                    &prefix,
                    Some("user"),
                    false,
                )
                .is_err(),
            "a start that disagrees with the prefix is a caller bug"
        );
    }

    #[test]
    fn an_invalid_reasoning_effort_refuses_by_name() {
        let with_effort = |effort: &str| crate::chat::RenderOptions {
            reasoning_effort: Some(effort.to_owned()),
            ..crate::chat::RenderOptions::default()
        };
        // `xhigh`, `medium`, `ultra`, `minimal` and `none` alias the protocol
        // levels; only an unknown string or an out-of-range integer refuses.
        for accepted in ["xhigh", "medium", "ultra", "minimal", "high", "low", "max"] {
            assert!(
                DsmlEncoder::default()
                    .render(&[Message::user("hi")], None, &with_effort(accepted))
                    .is_ok(),
                "{accepted} should parse"
            );
        }
        let err = DsmlEncoder::default()
            .render(&[Message::user("hi")], None, &with_effort("bogus"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("reasoning effort"), "{err}");
        assert!(DsmlEncoder::default()
            .render(&[Message::user("hi")], None, &with_effort("101"))
            .is_err());
    }
}
