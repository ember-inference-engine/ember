//! Native per-family tool-call parsers (Qwen Coder, GLM argument tags, DSML).
//!
//! The model emits tool calls as text. This module turns that text into the
//! same event stream a server publishes to a streaming client: reasoning and
//! content deltas, then one begin/arguments/end run per call. It understands
//! three grammars, all of which are parsed incrementally so an arbitrary
//! chunk boundary (anywhere between two UTF-8 chars) produces exactly the same
//! events as one whole-text feed. The grammar facts for each family, and the
//! state machines that consume them, live in [`facts`].

use serde_json::{Map, Value};
use std::sync::Arc;

mod dsml_candidates;
mod dsml_frames;
mod dsml_gap;
mod facts;
mod fast_scan;
mod sampling_mask;
mod simd;

use self::dsml_candidates::RepeatHint;
use self::facts::*;
pub use self::facts::{DEFAULT_MAX_ARGUMENTS_BYTES, DSML_MAX_CALL_BYTES};
use self::fast_scan::*;
pub use self::sampling_mask::{
    DraftMaskCertificate, DraftMaskIndex, DraftMaskRows, DsmlMaskVocabulary,
};

/// The grammar a package declares for native tool-call text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NativeToolFormat {
    /// `<tool_call><function=name><parameter=key>value</parameter>...</function></tool_call>`
    QwenCoder {
        wrapping_newlines: bool,
        /// Declared terminal markers. They are informational here: the parser
        /// itself never needs to see them to complete a frame.
        terminal_markers: Vec<String>,
    },
    /// `<tool_call>name<arg_key>key</arg_key><arg_value>value</arg_value>...</tool_call>`
    GlmArgumentTags,
    /// DeepSeek DSML tool calls.
    Dsml { tag_separator: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NativeStage {
    Emit,
    Finish,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeParseError {
    pub stage: NativeStage,
    pub message: String,
}

const DUPLICATE_PARAMETER: &str = "duplicate parameter name in emitted tool call";

impl NativeParseError {
    /// Whether the stream ended inside an emitted call frame (the typed
    /// `incomplete emitted tool call` finish). A structural grammar refusal is
    /// not this: it fails at `Emit`, or at `Finish` with another message.
    #[must_use]
    pub fn is_incomplete(&self) -> bool {
        self.stage == NativeStage::Finish && self.message == INCOMPLETE
    }

    /// A repeated parameter cannot be reconciled with argument bytes already
    /// published, even if the token budget happens to end at the second key.
    #[must_use]
    pub fn is_duplicate_parameter(&self) -> bool {
        self.message == DUPLICATE_PARAMETER
    }

    #[must_use]
    pub fn emit(message: impl Into<String>) -> Self {
        Self {
            stage: NativeStage::Emit,
            message: message.into(),
        }
    }

    #[must_use]
    pub fn finish(message: impl Into<String>) -> Self {
        Self {
            stage: NativeStage::Finish,
            message: message.into(),
        }
    }

    /// Whether this refusal is the model's malformed frame rather than the
    /// request's forced choice. A frame refusal is passed through as content
    /// with a normal finish; a required or named `tool_choice` the output did
    /// not satisfy is still the request's contract failure.
    ///
    /// `NativeParseError` also carries tokenizer failures from
    /// [`parse_native_tokens`]; those name their own text and are refused by
    /// the caller before a frame is opened.
    #[must_use]
    pub fn is_frame_refusal(&self) -> bool {
        !self
            .message
            .starts_with("required tool choice was not satisfied")
            && !self.message.starts_with("tool_choice selects ")
            && !self.message.starts_with("undeclared tool ")
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum NativeEvent {
    Reasoning(String),
    Content(String),
    ToolBegin { index: usize, name: String },
    ToolArguments { index: usize, delta: String },
    ToolEnd { index: usize },
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParsedCall {
    pub name: String,
    pub arguments: String,
}

/// A model tool-call mistake the parser passed through instead of failing the
/// turn. The reference API returns the call or its text with a normal
/// `finish_reason`; the serving layer records this so the case is observable
/// without changing what the client receives (`docs/107`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeAnomaly {
    /// `tool_choice: auto` and a frame opener was not structurally followed by
    /// an invoke of a declared tool: prose, an empty frame, or a bare invoke
    /// that does not name a call. The bytes are the model's text, published
    /// verbatim with a normal finish, and parsing continues after the opener.
    /// This is distinct from [`Self::UndeclaredFrameAsText`], which names a
    /// well-formed invoke whose tool the request never declared.
    UnstructuredFrameAsText,
    /// `tool_choice: auto` and the model opened a frame naming a tool the
    /// request did not declare. The frame is the model's text, not a call: it
    /// is published verbatim as content with a normal finish, and parsing
    /// continues after it for real calls to declared tools.
    UndeclaredFrameAsText,
    /// The replay of a capped frame could not be reconstructed. The partial
    /// call the stream published is still reported with `length`; the request
    /// log names `native_tool_frame_malformed`. A malformed frame naming a
    /// declared tool is a terminal error instead, never this anomaly.
    MalformedFrame,
    /// A value that looked like JSON could not be parsed. It is kept as the
    /// raw text string, exactly the non-strict fallback the reference parser
    /// uses, so the arguments remain a valid JSON object.
    MalformedArguments,
    /// The token cap ended the turn inside a tool frame. The partial call the
    /// stream published is reported with `finish_reason: length`.
    CappedIncompleteCall,
    /// The model's own stop/EOS ended the turn inside an emitted tool frame.
    /// The stream already published the call prefix and a started stream
    /// cannot be retried, so the partial call is reported with
    /// `finish_reason: length` (the truncation signal) instead of a 500 that
    /// would end the conversation. A structural frame error keeps its 500.
    StoppedIncompleteCall,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParsedOutput {
    pub content: Option<String>,
    /// How many calls began before the first non-whitespace content byte.
    /// Zero when there is no content item.
    pub content_index: usize,
    pub reasoning: Option<String>,
    pub calls: Vec<ParsedCall>,
    /// The first passthrough mistake this parse saw, if any.
    pub anomaly: Option<NativeAnomaly>,
}

#[derive(Debug, Clone)]
pub struct ParserConfig {
    pub format: NativeToolFormat,
    /// Names the request declared. `Some` refuses an undeclared name with
    /// `undeclared tool <name>` when `require_call` or `selected_tool` forces
    /// a choice; under `auto` the frame is published verbatim as content and
    /// [`NativeAnomaly::UndeclaredFrameAsText`] is recorded. `None` disables
    /// name validation.
    pub declared_tools: Option<Vec<String>>,
    /// A named `tool_choice`. A call with another name fails with
    /// `tool_choice selects <name>`; zero calls also fails at finish.
    pub selected_tool: Option<String>,
    /// `tool_choice: required`.
    pub require_call: bool,
    /// `parallel_tool_calls: false`. A second ToolBegin is discarded, not an
    /// error: the parser stops at it, every later byte is dropped, and the
    /// first call is the result (official #333, `helios/src/server/protocol/
    /// encode.rs:505-508`). The lane keeps decoding; the tail is dropped.
    pub allow_parallel: bool,
    /// A serving projection publishes append-only argument bytes. Reject
    /// duplicate keys there: a final object cannot overwrite a published key.
    /// Structural/offline parsing retains its historical last-value semantics.
    pub reject_duplicate_parameters: bool,
    /// Per-call concatenated argument bound; default 8 MiB.
    pub max_arguments_bytes: usize,
    /// The bound on one complete call: its name plus its serialized argument
    /// object. The official DSML parser refuses a call above 1 MiB, checked
    /// while the call streams and again at its close
    /// (`helios/src/output/dsml.rs:22,41-46`). `None` checks no call bound.
    pub max_call_bytes: Option<usize>,
    /// Per-function `parameters` schemas, keyed by function name. When present,
    /// parameter values are converted by Ember's JSON-Schema layer
    /// (`SchemaTypes` / `ParameterSchema`): a string-typed parameter keeps
    /// the raw text as a string (including the token `null`), object/array
    /// parameters are JSON-decoded and their properties/items are converted
    /// recursively. An explicitly typed non-string scalar (`boolean`,
    /// `integer`, `number`, `null`) is buffered until the parameter close so
    /// that close can apply the conversion; its raw text is never published
    /// early as a string. A property with no declared type (or an empty schema)
    /// keeps the historical typed-value heuristic: valid JSON stays typed
    /// instead of being coerced to a string. `None` also keeps that historical
    /// heuristic.
    /// Rank-local parsers share this immutable tree; their parse state is separate.
    pub schemas: Option<Arc<Map<String, Value>>>,
    /// Begin parsing in reasoning mode: the caller already consumed the
    /// opening `<think>` token, so text is reasoning until a `</think>`
    /// control marker closes the block. `ParserConfig::new` leaves this off and
    /// starts at `Mode::Start`.
    pub starts_in_reasoning: bool,
    /// Begin parsing inside an open DSML call block: the rendered prompt ended
    /// with the `<｜DSML｜ calls>` opener a required or named tool choice
    /// forces, so the output starts at an invoke (`helios/src/model/
    /// prompt.rs:356-372`, `OutputStart::ToolBody`). Other formats ignore it.
    pub starts_in_tool_calls: bool,
    /// Constrain DSML invoke names strictly to `declared_tools` at the GPU
    /// sampling-mask layer even when `require_call` is false (used by
    /// `tool_choice: {"type": "allowed_tools", "mode": "auto", ...}` so the
    /// full prompt tool menu stays KV-cacheable while disallowed tools cannot
    /// be invoked).
    pub enforce_declared_tools: bool,
}

impl ParserConfig {
    #[must_use]
    pub fn new(format: NativeToolFormat) -> Self {
        Self {
            format,
            declared_tools: None,
            selected_tool: None,
            require_call: false,
            allow_parallel: true,
            reject_duplicate_parameters: false,
            max_arguments_bytes: DEFAULT_MAX_ARGUMENTS_BYTES,
            schemas: None,
            max_call_bytes: None,
            starts_in_reasoning: false,
            starts_in_tool_calls: false,
            enforce_declared_tools: false,
        }
    }

    /// Begin parsing as if the opening `<think>` had already been consumed.
    /// A leading `</think>` is then a control marker and the text before it is
    /// reasoning; text after it is content.
    #[must_use]
    pub fn starts_in_reasoning(mut self) -> Self {
        self.starts_in_reasoning = true;
        self
    }
}

const INCOMPLETE: &str = "incomplete emitted tool call";
const AMBIGUOUS: &str = "tool argument frame is ambiguous or malformed";
const CONTRADICTORY: &str = "contradictory function frame";
const REQUIRED: &str = "required tool choice was not satisfied";
const OVER_BOUND: &str =
    "tool arguments exceed the 8 MiB per-call bound; tool arguments exceed the 8 MiB response bound";
const STRING_FRAGMENT_CHARS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Start,
    Reasoning,
    AfterReasoning,
    Text,
    QwenCall,
    QwenFunction,
    QwenAfterFunction,
    /// An undeclared call under `auto`: the function element is published as
    /// content verbatim until its `</function>` close, then the outer frame
    /// continues to be parsed for declared calls.
    QwenTextFunction,
    QwenValue,
    GlmName,
    GlmKey,
    GlmValueStart,
    GlmValue,
    GlmArgs,
    /// An undeclared GLM call under `auto`: its single-call frame is content
    /// verbatim through `</tool_call>`.
    GlmTextCall,
    DsmlOuter,
    DsmlInvoke,
    /// An undeclared DSML invoke under `auto`: the invoke element is content
    /// verbatim through its close, then the outer frame continues.
    DsmlTextInvoke,
    /// An outer opener that was not followed by an invoke at all (prose, an
    /// empty frame, a bare/truncated invoke). Every byte through the outer
    /// close is text; inner tags are not reparsed as calls.
    DsmlTextFrame,
    DsmlValue,
    /// `parallel_tool_calls: false` met a second call: every later byte is
    /// dropped and the completed first call is the result.
    Discard,
}

impl Mode {
    fn in_tool_frame(self) -> bool {
        !matches!(
            self,
            Self::Start
                | Self::Reasoning
                | Self::AfterReasoning
                | Self::Text
                | Self::Discard
                | Self::QwenTextFunction
                | Self::GlmTextCall
                | Self::DsmlTextInvoke
                | Self::DsmlTextFrame
        )
    }
}

/// One tag found by the DSML value scanner. [`DSML_VALUE_TAGS`] is ordered
/// parameter open, parameter close, invoke open, invoke close, two spellings
/// each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DsmlValueTag {
    ParameterOpen,
    ParameterClose,
    InvokeOpen,
    InvokeClose,
}

fn dsml_value_tag(index: usize) -> DsmlValueTag {
    match index {
        0 | 1 => DsmlValueTag::ParameterOpen,
        2 | 3 => DsmlValueTag::ParameterClose,
        4 | 5 => DsmlValueTag::InvokeOpen,
        6 | 7 => DsmlValueTag::InvokeClose,
        _ => unreachable!("DSML_VALUE_TAGS is eight markers"),
    }
}

/// The structural decision at one invoke opening tag.
#[derive(Clone, Debug, PartialEq, Eq)]
enum DsmlInvokeDecision {
    /// A declared tool: the tag opens a real call.
    Call(String),
    /// A well-formed invoke of an undeclared tool: its element is text, and
    /// the frame may still hold a later declared call (round 1).
    TextInvoke,
    /// No usable invoke name: the outer frame is text, including inner tags.
    TextFrame,
}

/// What the bytes after a depth-zero parameter close say about that close.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DsmlCloseFollower {
    /// A sibling parameter open or the call's invoke close: the close ends the
    /// value.
    Ends,
    /// The buffer ends inside whitespace or a marker prefix; the decision
    /// needs another chunk.
    NeedMore,
    /// Anything else, including a second parameter close: this close is part
    /// of the value text.
    Content,
}

#[derive(Clone)]
struct CallState {
    name: String,
    content_offset: usize,
    args: Map<String, Value>,
    /// Cached `json_value_len` per `args` entry in insertion order for
    /// non-`mask_only` parsers (empty in `mask_only` mode).
    arg_json_lens: Vec<usize>,
    arguments: Option<String>,
    ended: bool,
    /// Argument key/value prefixes already published for this call. `finish_call`
    /// then only closes the JSON object; it never re-publishes the whole map.
    emitted_args: usize,
    /// Bytes of the argument object already published as deltas; the
    /// complete-call bound is checked against it while the call streams.
    streamed: usize,
}

impl CallState {
    fn ended_tombstone() -> Self {
        Self {
            name: String::new(),
            content_offset: 0,
            args: Map::new(),
            arg_json_lens: Vec::new(),
            arguments: None,
            ended: true,
            emitted_args: 0,
            streamed: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ValueOutputKind {
    /// The value may still turn out to be typed JSON or a plain string.
    Probe,
    /// The value is a string; its JSON body is published as it arrives.
    String,
    /// The value is typed JSON; the canonical serialization is published at
    /// the parameter close.
    Buffered,
}

/// The one argument value currently being accumulated. The parser emits only
/// append-only JSON fragments; `raw` remains the value's source text for the
/// final typed conversion.
#[derive(Clone)]
struct ValueOutput {
    call: usize,
    kind: ValueOutputKind,
    probe: String,
    /// A Qwen value may end with one newline that is wrapping, not content.
    /// One char is held inline until the next chunk (or close) decides.
    pending: Option<char>,
    skip_leading_newline: bool,
    hold_trailing_newline: bool,
    /// A partial bounded fragment. The split-invariant event API holds it
    /// across feeds; DSML SSE can publish decided string bytes immediately.
    body: String,
    body_chars: usize,
    /// Byte length of buffered un-flushed string body when `body` text storage
    /// is elided in `EmitMode::Discard`.
    body_len: usize,
    /// Escaped JSON byte length of the buffered un-flushed string body when
    /// `body` text storage is elided in `EmitMode::Discard`.
    body_json_len: usize,
    /// A mask-only parser can count an unwrapped, committed string without
    /// retaining its raw text: closing it cannot change the published bytes.
    elide_raw: bool,
}

impl ValueOutput {
    #[inline]
    pub(super) fn buffered_body_len(&self) -> usize {
        if self.body.is_empty() {
            self.body_len
        } else {
            self.body.len()
        }
    }

    #[inline]
    pub(super) fn pending_len(&self) -> usize {
        self.pending.map_or(0, char::len_utf8)
    }
}

/// Where one buffered byte came from, one entry per byte of `NativeParser::buf`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Provenance {
    /// A byte from an ordinary BPE token (or text with no token boundaries).
    Plain,
    /// A byte from one added-vocabulary token.
    Added,
    /// A byte with no known token boundary: matches any marker segment.
    Either,
}

/// How [`NativeParser`] emits plain prose and reasoning text into `events`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EmitMode {
    /// One event per Unicode scalar (preserves chunk-split invariance for
    /// callers that compare raw `Vec<NativeEvent>`).
    PerChar,
    /// One coalesced event per contiguous safe run (used by SSE streaming).
    Coalesced,
    /// Update `self.content` / `self.reasoning` without pushing prose/reasoning
    /// events (used by buffered `parse_native*` helpers that discard events).
    Discard,
}

/// Front-advancing byte buffer for [`NativeParser`].
///
/// Derefs to the unconsumed `&str` tail (`&data[head..]`), so consuming a prefix
/// advances `head` in O(1) instead of `memmove`-draining the remaining buffer on
/// every tag or parameter (which made whole-response parsing O(N^2)).
#[derive(Clone)]
struct BufCursor {
    data: String,
    head: usize,
}

impl BufCursor {
    fn new() -> Self {
        Self {
            data: String::new(),
            head: 0,
        }
    }

    fn push_str(&mut self, chunk: &str) {
        if self.head > 0 && self.data.len() + chunk.len() > self.data.capacity() {
            self.data.drain(..self.head);
            self.head = 0;
        }
        self.data.push_str(chunk);
    }

    fn drain_prefix(&mut self, bytes: usize) {
        self.head += bytes;
        if self.head == self.data.len() {
            self.data.clear();
            self.head = 0;
        } else if self.head >= 4096 && self.head * 2 >= self.data.len() {
            self.data.drain(..self.head);
            self.head = 0;
        }
    }

    fn take_all(&mut self) -> String {
        if self.head == 0 {
            std::mem::take(&mut self.data)
        } else {
            let out = self.data[self.head..].to_owned();
            self.data.clear();
            self.head = 0;
            out
        }
    }

    fn clear(&mut self) {
        self.data.clear();
        self.head = 0;
    }
}

impl std::ops::Deref for BufCursor {
    type Target = str;

    #[inline]
    fn deref(&self) -> &str {
        &self.data[self.head..]
    }
}

/// Front-advancing provenance vector kept in lockstep with [`BufCursor`].
#[derive(Clone)]
struct KindsCursor {
    data: Vec<Provenance>,
    head: usize,
}

impl KindsCursor {
    fn new() -> Self {
        Self {
            data: Vec::new(),
            head: 0,
        }
    }

    fn push_repeated(&mut self, len: usize, provenance: Provenance) {
        if self.head > 0 && self.data.len() + len > self.data.capacity() {
            self.data.drain(..self.head);
            self.head = 0;
        }
        let end = self.data.len() + len;
        self.data.resize(end, provenance);
    }

    fn drain_prefix(&mut self, bytes: usize) {
        self.head += bytes;
        if self.head == self.data.len() {
            self.data.clear();
            self.head = 0;
        } else if self.head >= 4096 && self.head * 2 >= self.data.len() {
            self.data.drain(..self.head);
            self.head = 0;
        }
    }

    fn clear(&mut self) {
        self.data.clear();
        self.head = 0;
    }
}

impl std::ops::Deref for KindsCursor {
    type Target = [Provenance];

    #[inline]
    fn deref(&self) -> &[Provenance] {
        &self.data[self.head..]
    }
}

/// Incremental native tool-call parser.
#[derive(Clone)]
pub struct NativeParser {
    // Trial parsers fork the cursor, not the immutable request tool schemas.
    config: Arc<ParserConfig>,
    emit_mode: EmitMode,
    /// Grammar/bound-only parser mode used by DSML sampling mask lanes and
    /// speculative draft trials: never retains prose/reasoning text, closed
    /// tool call payloads, or argument `Value` trees (storing exact serialized
    /// byte lengths in `call.args` values to enforce `max_arguments_bytes` and
    /// `max_call_bytes` identically).
    mask_only: bool,
    buf: BufCursor,
    /// Provenance of every byte in `buf`, kept in lockstep with it.
    kinds: KindsCursor,
    mode: Mode,
    calls: Vec<CallState>,
    content: String,
    reasoning: String,
    name_buf: String,
    key: String,
    raw: String,
    /// Exact byte length of the current parameter's raw value, kept in sync
    /// even when `mask_only` elides storing `raw` bytes for literal strings.
    raw_len: usize,
    /// Exact escaped JSON body byte length already flushed from `ValueOutput`
    /// for the current string parameter value. Together with
    /// `out.body` / `out.body_json_len`, equals `json_string_body_len(&raw)` in
    /// O(1) for both full and `mask_only` parsers.
    raw_flushed_json_len: usize,
    /// Exact serialized JSON length of the most recently closed value from
    /// [`Self::finish_value_stream`], recorded for `CallState::arg_json_lens`.
    last_closed_val_json_len: usize,
    string_literal: bool,
    value_output: Option<ValueOutput>,
    /// Invokes opened in the current DSML outer frame. A closed frame with
    /// none is malformed, never an ordinary zero-call result.
    dsml_invokes: usize,
    /// Bytes already consumed from the current frame opener that must be
    /// republished as content if the frame's name turns out to be undeclared:
    /// the outer opener, the whitespace before the first call, and the opening
    /// tag. It is dropped when the name is declared (the marker is control
    /// syntax, not text).
    frame_prefix: String,
    /// Some part of the current frame has already been published as content
    /// because a call name was undeclared. Later non-call bytes in the same
    /// outer frame are content too, so the example remains verbatim.
    frame_text: bool,
    /// Inside a DSML `string="true"` value, the balanced
    /// `<｜DSML｜ parameter>` opens whose closes are content, not the value's
    /// end. A model may write a whole frame in a string argument.
    dsml_value_param_depth: usize,
    /// The balanced `<｜DSML｜ invoke>` opens inside the same value. Their
    /// closes are content; an invoke close at depth zero is the call's own
    /// close and means the value was never terminated.
    dsml_value_invoke_depth: usize,
    /// A depth-zero parameter close was already passed as content because the
    /// bytes after it were not a valid sibling. If the call's invoke closes
    /// before another parameter close, that discarded close was the value's
    /// real end and the bytes after it are the malformed tail (TC-019).
    dsml_value_discarded_close: bool,
    /// A bare invoke (no outer `<｜DSML｜ calls>` frame) opened the current
    /// call. Its invoke close returns to ordinary text, not to an outer frame.
    dsml_bare_invoke: bool,
    /// Balanced `<｜DSML｜ calls>` frames nested inside a text frame. They are
    /// content; only the close that returns this to zero ends the text frame.
    dsml_text_outer_depth: usize,
    /// The first mistake this parse passed through instead of turning into a
    /// terminal error.
    /// Whether non-whitespace prose has already been drained in `Mode::GlmArgs`
    /// while waiting for the next marker to classify the error (`CONTRADICTORY`
    /// before `</tool_call>`, `AMBIGUOUS` before an argument tag, `INCOMPLETE`
    /// at EOS). Keeps `self.buf` O(1) instead of buffering unbounded prose.
    glm_args_prose: bool,
    anomaly: Option<NativeAnomaly>,
    error: Option<NativeParseError>,
    /// Cleared payload buffers returned by the previous publication's
    /// [`Self::recycle_publication`]. A streaming sink emits one or more owned
    /// event strings per publication; reusing their capacity keeps a warmed
    /// publication allocation-free without borrowing the caller's text.
    scratch: Vec<String>,
}

/// Payload buffers a parser retains between publications.
const SCRATCH_EVENTS: usize = 16;
/// A publication-sized payload is small; a larger buffer is not worth holding
/// on every idle lane.
const SCRATCH_CAPACITY: usize = 4 * 1024;

impl NativeParser {
    #[inline]
    fn emits_events(&self) -> bool {
        self.emit_mode != EmitMode::Discard
    }
    /// The configuration this parser was built with. A serving projection
    /// replays a prefix through a parser of the same grammar to ask a
    /// structural question (is a call's value open at this byte?).
    #[must_use]
    pub fn config(&self) -> &ParserConfig {
        &self.config
    }

    /// Retain the immutable grammar without copying its tool schemas. Parser
    /// state (including a partially parsed call) is never shared by this handle.
    #[must_use]
    pub fn shared_config(&self) -> Arc<ParserConfig> {
        Arc::clone(&self.config)
    }

    #[must_use]
    pub fn new(config: impl Into<Arc<ParserConfig>>) -> Self {
        let config = config.into();
        let mode = if config.starts_in_reasoning {
            Mode::Reasoning
        } else if config.starts_in_tool_calls
            && matches!(config.format, NativeToolFormat::Dsml { .. })
        {
            Mode::DsmlOuter
        } else {
            Mode::Start
        };
        Self {
            config,
            emit_mode: EmitMode::PerChar,
            mask_only: false,
            buf: BufCursor::new(),
            kinds: KindsCursor::new(),
            mode,
            calls: Vec::new(),
            content: String::new(),
            reasoning: String::new(),
            name_buf: String::new(),
            key: String::new(),
            raw: String::new(),
            raw_len: 0,
            raw_flushed_json_len: 0,
            last_closed_val_json_len: 0,
            string_literal: false,
            value_output: None,
            dsml_invokes: 0,
            frame_prefix: String::new(),
            frame_text: false,
            dsml_value_param_depth: 0,
            dsml_value_invoke_depth: 0,
            dsml_value_discarded_close: false,
            dsml_bare_invoke: false,
            dsml_text_outer_depth: 0,
            glm_args_prose: false,
            anomaly: None,
            error: None,
            scratch: Vec::new(),
        }
    }

    /// An empty payload buffer from the previous publication, when one is
    /// available. Every emitter appends before publishing, so capacity is the
    /// only property this needs.
    #[inline]
    fn take_scratch(&mut self) -> String {
        self.scratch.pop().unwrap_or_default()
    }

    /// Retain a published event payload for the next publication. The event is
    /// consumed at the same time, so this cannot leave a live buffer aliased.
    #[inline]
    fn recycle_payload(&mut self, payload: &mut String) {
        if payload.capacity() > 0
            && self.scratch.len() < SCRATCH_EVENTS
            && payload.capacity() <= SCRATCH_CAPACITY
        {
            payload.clear();
            self.scratch.push(std::mem::take(payload));
        }
    }

    /// Construct a lightweight grammar-and-bounds-only parser for DSML
    /// sampling mask tracking (`DsmlMaskVocabulary`).
    ///
    /// Preserves every grammar transition, duplicate-parameter check, and
    /// `max_arguments_bytes` / `max_call_bytes` refusal identically to
    /// [`Self::new`] while omitting retained prose, reasoning, closed call
    /// history, and argument `Value` trees. Not intended for [`Self::finish`].
    #[must_use]
    pub fn new_mask_only(config: impl Into<Arc<ParserConfig>>) -> Self {
        let mut parser = Self::new(config);
        parser.emit_mode = EmitMode::Discard;
        parser.mask_only = true;
        parser
    }

    #[inline]
    pub(super) fn raw_len(&self) -> usize {
        self.raw_len
    }

    fn can_elide_raw(&self, kind: ValueOutputKind) -> bool {
        kind == ValueOutputKind::String
            && !matches!(
                self.config.format,
                NativeToolFormat::QwenCoder {
                    wrapping_newlines: true,
                    ..
                }
            )
    }

    /// Clone only the grammar and bound state needed for speculative DSML
    /// draft mask trials (`prepare_draft_masks`).
    ///
    /// Omits accumulated `content`, `reasoning`, closed prior `calls`, drained
    /// `BufCursor`/`KindsCursor` history, full `call.args` `Value` trees, and
    /// elidable string `raw` bytes while remaining bit-exact for every mask
    /// decision and bound check.
    #[cfg(test)]
    pub(super) fn clone_for_mask_trial(&self) -> Self {
        let mut trial = Self::new_mask_only(Arc::clone(&self.config));
        trial.reset_for_mask_trial(self);
        trial
    }

    /// Reset `self` (a reusable `mask_only` trial parser) to mirror `src`'s
    /// grammar and bound state in-place, reusing `String`, `Vec`, `IndexMap`,
    /// and `ValueOutput` allocations across speculative draft mask calls.
    pub(super) fn reset_for_mask_trial(&mut self, src: &Self) {
        if !Arc::ptr_eq(&self.config, &src.config) {
            self.config = Arc::clone(&src.config);
        }
        self.emit_mode = EmitMode::Discard;
        self.mask_only = true;
        self.buf.data.clear();
        self.buf.data.push_str(&src.buf);
        self.buf.head = 0;
        self.kinds.data.clear();
        self.kinds.data.extend_from_slice(&src.kinds);
        self.kinds.head = 0;
        self.mode = src.mode;

        match src.calls.last() {
            None => self.calls.clear(),
            Some(last) if last.ended => {
                if let Some(dst) = self.calls.first_mut() {
                    dst.name.clear();
                    dst.content_offset = 0;
                    dst.args.clear();
                    dst.arg_json_lens.clear();
                    dst.arguments = None;
                    dst.ended = true;
                    dst.emitted_args = 0;
                    dst.streamed = 0;
                    self.calls.truncate(1);
                } else {
                    self.calls.push(CallState::ended_tombstone());
                }
            }
            Some(last) => {
                if self.calls.is_empty() {
                    self.calls.push(CallState::ended_tombstone());
                } else {
                    self.calls.truncate(1);
                }
                let dst = &mut self.calls[0];
                dst.name.clear();
                dst.name.push_str(&last.name);
                dst.content_offset = 0;
                dst.arg_json_lens.clear();
                dst.arguments = None;
                dst.ended = false;
                dst.emitted_args = last.emitted_args;
                dst.streamed = last.streamed;
                if src.mask_only {
                    let same = dst.args.len() == last.args.len()
                        && dst
                            .args
                            .iter()
                            .zip(last.args.iter())
                            .all(|((ak, av), (bk, bv))| ak == bk && av == bv);
                    if !same {
                        dst.args.clear();
                        for (k, v) in &last.args {
                            dst.args.insert(k.clone(), v.clone());
                        }
                    }
                } else if last.arg_json_lens.len() == last.args.len() {
                    let same = dst.args.len() == last.args.len()
                        && dst
                            .args
                            .iter()
                            .zip(last.args.keys().zip(last.arg_json_lens.iter()))
                            .all(|((ak, av), (bk, &blen))| {
                                ak == bk && av.as_u64() == Some(blen as u64)
                            });
                    if !same {
                        dst.args.clear();
                        for (k, &len) in last.args.keys().zip(last.arg_json_lens.iter()) {
                            dst.args
                                .insert(k.clone(), Value::Number((len as u64).into()));
                        }
                    }
                } else {
                    dst.args.clear();
                    for (k, v) in &last.args {
                        dst.args
                            .insert(k.clone(), Value::Number((json_value_len(v) as u64).into()));
                    }
                }
            }
        }

        self.content.clear();
        self.reasoning.clear();
        self.name_buf.clear();
        self.name_buf.push_str(&src.name_buf);
        self.key.clear();
        self.key.push_str(&src.key);
        self.raw.clear();
        self.raw_len = src.raw_len;
        self.raw_flushed_json_len = src.raw_flushed_json_len;
        self.last_closed_val_json_len = 0;
        self.string_literal = src.string_literal;
        match &src.value_output {
            None => {
                self.raw.push_str(&src.raw);
                self.value_output = None;
            }
            Some(out) => {
                let can_elide = src.can_elide_raw(out.kind);
                let body_len = out.buffered_body_len();
                let body_json_len = if out.body.is_empty() {
                    out.body_json_len
                } else {
                    json_string_body_len(&out.body)
                };
                if !can_elide {
                    self.raw.push_str(&src.raw);
                }
                let call_idx = self.calls.len().saturating_sub(1);
                if let Some(dst_out) = self.value_output.as_mut() {
                    dst_out.call = call_idx;
                    dst_out.kind = out.kind;
                    dst_out.probe.clear();
                    dst_out.probe.push_str(&out.probe);
                    dst_out.pending = out.pending;
                    dst_out.skip_leading_newline = out.skip_leading_newline;
                    dst_out.hold_trailing_newline = out.hold_trailing_newline;
                    dst_out.body.clear();
                    dst_out.body_chars = out.body_chars;
                    dst_out.body_len = body_len;
                    dst_out.body_json_len = body_json_len;
                    dst_out.elide_raw = can_elide;
                } else {
                    self.value_output = Some(ValueOutput {
                        call: call_idx,
                        kind: out.kind,
                        probe: out.probe.clone(),
                        pending: out.pending,
                        skip_leading_newline: out.skip_leading_newline,
                        hold_trailing_newline: out.hold_trailing_newline,
                        body: String::new(),
                        body_chars: out.body_chars,
                        body_len,
                        body_json_len,
                        elide_raw: can_elide,
                    });
                }
            }
        }

        self.dsml_invokes = src.dsml_invokes;
        self.frame_prefix.clear();
        self.frame_prefix.push_str(&src.frame_prefix);
        self.frame_text = src.frame_text;
        self.dsml_value_param_depth = src.dsml_value_param_depth;
        self.dsml_value_invoke_depth = src.dsml_value_invoke_depth;
        self.dsml_value_discarded_close = src.dsml_value_discarded_close;
        self.dsml_bare_invoke = src.dsml_bare_invoke;
        self.dsml_text_outer_depth = src.dsml_text_outer_depth;
        self.glm_args_prose = src.glm_args_prose;
        self.anomaly = src.anomaly;
        self.error.clone_from(&src.error);
        self.scratch.clear();
    }

    /// Release caller `Arc<ParserConfig>` and cap any oversized buffers before
    /// parking a reusable trial parser back in thread-local storage.
    pub(super) fn release_trial_resources(&mut self, idle_config: &Arc<ParserConfig>) {
        const MAX_RETAIN: usize = 64 * 1024;
        if !Arc::ptr_eq(&self.config, idle_config) {
            self.config = Arc::clone(idle_config);
        }
        if self.buf.data.capacity() > MAX_RETAIN {
            self.buf.data = String::new();
            self.buf.head = 0;
        }
        if self.kinds.data.capacity() > MAX_RETAIN {
            self.kinds.data = Vec::new();
            self.kinds.head = 0;
        }
        if self.raw.capacity() > MAX_RETAIN {
            self.raw = String::new();
        }
        if self.frame_prefix.capacity() > MAX_RETAIN {
            self.frame_prefix = String::new();
        }
        self.error = None;
    }

    /// Append text and return every event that became decidable. Safe for
    /// arbitrary UTF-8 chunk boundaries. A returned error poisons the parser.
    pub fn feed(&mut self, chunk: &str) -> Result<Vec<NativeEvent>, NativeParseError> {
        self.feed_with(chunk, Provenance::Either)
    }

    /// Append text for streaming. Coalesce prose/reasoning runs and publish
    /// safe DSML string bytes without waiting for a full fragment. The joined
    /// channels and complete calls are identical to [`Self::feed`]; individual
    /// SSE fragments can depend on the publication boundary.
    pub fn feed_coalesced(&mut self, chunk: &str) -> Result<Vec<NativeEvent>, NativeParseError> {
        let mut events = Vec::new();
        self.feed_coalesced_into(chunk, &mut events)?;
        Ok(events)
    }

    /// Replace `events` with this publication's events. A streaming sink can
    /// reuse its allocation without coalescing across publication boundaries.
    #[inline]
    pub fn feed_coalesced_into(
        &mut self,
        chunk: &str,
        events: &mut Vec<NativeEvent>,
    ) -> Result<(), NativeParseError> {
        events.clear();
        let prev = self.emit_mode;
        self.emit_mode = EmitMode::Coalesced;
        let result = self.feed_into(chunk, Provenance::Either, events);
        self.emit_mode = prev;
        if result.is_err() {
            events.clear();
        }
        result
    }

    /// Publish one visible slice, retaining plain/added provenance across
    /// its pieces. An error discards this publication's events as a unit.
    #[inline]
    pub fn feed_coalesced_segments_into<'a>(
        &mut self,
        pieces: impl Iterator<Item = (&'a str, bool)>,
        events: &mut Vec<NativeEvent>,
    ) -> Result<(), NativeParseError> {
        self.feed_publication(pieces.map(|(s, added)| (s, piece_kind(added))), events)
    }

    #[inline]
    fn feed_publication<'a>(
        &mut self,
        mut pieces: impl Iterator<Item = (&'a str, Provenance)>,
        events: &mut Vec<NativeEvent>,
    ) -> Result<(), NativeParseError> {
        events.clear();
        let prev = self.emit_mode;
        self.emit_mode = EmitMode::Coalesced;
        let result = pieces.try_for_each(|(s, kind)| self.feed_into(s, kind, events));
        self.emit_mode = prev;
        if result.is_err() {
            events.clear();
        }
        result
    }

    /// Drop a publication's events after the sink has written them. While a
    /// DSML string value is open, keep one bounded, empty fragment allocation
    /// in its body buffer for the next feed. No argument bytes survive here.
    #[inline]
    pub fn recycle_publication(&mut self, events: &mut Vec<NativeEvent>) {
        if events.is_empty() {
            return;
        }
        if self.mode == Mode::DsmlValue {
            let single = events.len() == 1;
            if let (Some(out), Some(NativeEvent::ToolArguments { delta, .. })) =
                (self.value_output.as_mut(), events.last_mut())
            {
                if out.kind == ValueOutputKind::String
                    && out.body.is_empty()
                    && delta.capacity() > out.body.capacity()
                    && delta.capacity() <= 6 * STRING_FRAGMENT_CHARS
                {
                    delta.clear();
                    std::mem::swap(&mut out.body, delta);
                    if delta.capacity() == 0 && single {
                        events.clear();
                        return;
                    }
                }
            }
        }
        for event in events.iter_mut() {
            match event {
                NativeEvent::Reasoning(payload)
                | NativeEvent::Content(payload)
                | NativeEvent::ToolBegin { name: payload, .. }
                | NativeEvent::ToolArguments { delta: payload, .. } => {
                    self.recycle_payload(payload);
                }
                NativeEvent::ToolEnd { .. } => {}
            }
        }
        events.clear();
    }

    /// Append one decoded token piece and return every event that became
    /// decidable. `added` marks a piece that is one added-vocabulary token; a
    /// `false` piece is ordinary BPE output. Marker patterns match their plain
    /// segments against plain bytes and their special spans (the `｜DSML｜`
    /// token, a whole `<think>`/`</think>`) against added bytes. [`Self::feed`]
    /// keeps its spelling-only behaviour by treating every byte as `Either`.
    #[inline]
    pub fn feed_kind(
        &mut self,
        chunk: &str,
        added: bool,
    ) -> Result<Vec<NativeEvent>, NativeParseError> {
        self.feed_with(chunk, piece_kind(added))
    }

    #[inline]
    fn feed_with(
        &mut self,
        chunk: &str,
        provenance: Provenance,
    ) -> Result<Vec<NativeEvent>, NativeParseError> {
        let mut events = Vec::new();
        self.feed_into(chunk, provenance, &mut events)?;
        Ok(events)
    }

    #[inline]
    fn feed_into(
        &mut self,
        chunk: &str,
        provenance: Provenance,
        events: &mut Vec<NativeEvent>,
    ) -> Result<(), NativeParseError> {
        if self.error.is_some() {
            return Err(self.error.clone().expect("checked above"));
        }
        if (self.mode.in_tool_frame() && chunk.is_empty()) || self.mode == Mode::Discard {
            return Ok(());
        }
        let chunk_bytes = chunk.as_bytes();
        // Zero-staging fast paths across all three tool-value modes: with no
        // held prefix and no tag-prefix candidate (ignoring ordinary `<` in
        // source code such as `Vec<T>` or `a < b`), stream `chunk` directly
        // without copying into `self.buf`/`self.kinds` or scanning markers.
        if self.buf.is_empty() {
            match self.mode {
                Mode::DsmlValue => {
                    if !has_dsml_tag_candidate(chunk) {
                        return self.stream_value_chunk(chunk, events);
                    }
                    let hold = if chunk_bytes.len() > 2
                        && chunk_bytes[chunk_bytes.len() - 2] == b'<'
                        && chunk_bytes[chunk_bytes.len() - 1] == b'/'
                    {
                        2
                    } else if chunk_bytes.len() > 1 && chunk_bytes[chunk_bytes.len() - 1] == b'<' {
                        1
                    } else {
                        0
                    };
                    if hold > 0 {
                        let split = chunk.len() - hold;
                        if !has_dsml_tag_candidate(&chunk[..split]) {
                            self.stream_value_chunk(&chunk[..split], events)?;
                            self.buf.push_str(&chunk[split..]);
                            self.kinds.push_repeated(hold, provenance);
                            return Ok(());
                        }
                    }
                }
                Mode::QwenValue => {
                    if !has_close_tag_candidate(chunk, b'p') {
                        return self.stream_value_chunk(chunk, events);
                    }
                    if chunk_bytes.len() > 1
                        && chunk_bytes[chunk_bytes.len() - 1] == b'<'
                        && !has_close_tag_candidate(&chunk[..chunk.len() - 1], b'p')
                    {
                        self.stream_value_chunk(&chunk[..chunk.len() - 1], events)?;
                        self.buf.push_str("<");
                        self.kinds.push_repeated(1, provenance);
                        return Ok(());
                    }
                }
                Mode::GlmValue => {
                    if !has_close_tag_candidate(chunk, b'a') {
                        return self.stream_value_chunk(chunk, events);
                    }
                    if chunk_bytes.len() > 1
                        && chunk_bytes[chunk_bytes.len() - 1] == b'<'
                        && !has_close_tag_candidate(&chunk[..chunk.len() - 1], b'a')
                    {
                        self.stream_value_chunk(&chunk[..chunk.len() - 1], events)?;
                        self.buf.push_str("<");
                        self.kinds.push_repeated(1, provenance);
                        return Ok(());
                    }
                }
                Mode::Start | Mode::Text if !chunk.is_empty() => {
                    if !has_text_marker_candidate(self.mode, &self.config.format, chunk) {
                        self.mode = Mode::Text;
                        self.emit_content_text(chunk, events);
                        return Ok(());
                    }
                    if matches!(self.config.format, NativeToolFormat::Dsml { .. }) {
                        let hold = if chunk_bytes.len() > 2
                            && chunk_bytes[chunk_bytes.len() - 2] == b'<'
                            && chunk_bytes[chunk_bytes.len() - 1] == b'/'
                        {
                            2
                        } else if chunk_bytes.len() > 1
                            && chunk_bytes[chunk_bytes.len() - 1] == b'<'
                        {
                            1
                        } else {
                            0
                        };
                        if hold > 0 {
                            let split = chunk.len() - hold;
                            if !has_text_marker_candidate(
                                self.mode,
                                &self.config.format,
                                &chunk[..split],
                            ) {
                                self.mode = Mode::Text;
                                self.emit_content_text(&chunk[..split], events);
                                self.buf.push_str(&chunk[split..]);
                                self.kinds.push_repeated(hold, provenance);
                                return Ok(());
                            }
                        }
                    }
                }
                Mode::Reasoning if !chunk.is_empty() && !has_close_tag_candidate(chunk, b't') => {
                    let safe = trim_trailing_newlines_len(chunk_bytes);
                    if safe > 0 {
                        self.emit_reasoning_text(&chunk[..safe], events);
                    }
                    if safe < chunk.len() {
                        let tail = &chunk[safe..];
                        self.buf.push_str(tail);
                        self.kinds.push_repeated(tail.len(), provenance);
                    }
                    return Ok(());
                }
                _ => {}
            }
        }
        self.feed_into_slow(chunk, provenance, events)
    }

    #[cold]
    #[inline(never)]
    fn feed_into_slow(
        &mut self,
        chunk: &str,
        provenance: Provenance,
        events: &mut Vec<NativeEvent>,
    ) -> Result<(), NativeParseError> {
        let chunk_bytes = chunk.as_bytes();
        // Common split-`<` case in code (`Vec<` followed by `u32>`): `self.buf`
        // holds only a lone `<` that cannot combine with `chunk[0]` into a tag.
        if self.buf.as_bytes() == b"<" && !chunk_bytes.is_empty() {
            match self.mode {
                Mode::QwenValue
                    if chunk_bytes[0] != b'/' && !has_close_tag_candidate(chunk, b'p') =>
                {
                    if self.value_output.as_ref().is_some_and(|out| {
                        matches!(
                            out.kind,
                            ValueOutputKind::String | ValueOutputKind::Buffered
                        ) && !out.skip_leading_newline
                    }) {
                        self.buf.clear();
                        self.kinds.clear();
                        self.stream_value_chunk("<", events)?;
                        return self.stream_value_chunk(chunk, events);
                    }
                }
                Mode::GlmValue
                    if chunk_bytes[0] != b'/' && !has_close_tag_candidate(chunk, b'a') =>
                {
                    if self.value_output.as_ref().is_some_and(|out| {
                        matches!(
                            out.kind,
                            ValueOutputKind::String | ValueOutputKind::Buffered
                        ) && !out.skip_leading_newline
                    }) {
                        self.buf.clear();
                        self.kinds.clear();
                        self.stream_value_chunk("<", events)?;
                        return self.stream_value_chunk(chunk, events);
                    }
                }
                Mode::DsmlValue
                    if !matches!(chunk_bytes[0], b'/' | 0xEF) && !has_dsml_tag_candidate(chunk) =>
                {
                    if !self.emits_events() {
                        self.buf.clear();
                        self.kinds.clear();
                        self.stream_value_chunk("<", events)?;
                        return self.stream_value_chunk(chunk, events);
                    }
                    self.buf.push_str(chunk);
                    let mut buf = std::mem::replace(&mut self.buf, BufCursor::new());
                    let res = self.stream_value_chunk(&buf, events);
                    buf.clear();
                    self.buf = buf;
                    self.kinds.clear();
                    return res;
                }
                _ => {}
            }
        }
        if self.mode == Mode::Reasoning
            && !chunk.is_empty()
            && !has_close_tag_candidate(chunk, b't')
            && self
                .buf
                .as_bytes()
                .iter()
                .all(|&b| b == b'\n' || b == b'\r')
        {
            // Common multi-line reasoning case: `self.buf` only holds the
            // trailing newline run from the previous chunk.
            let safe = trim_trailing_newlines_len(chunk_bytes);
            if safe == 0 {
                self.buf.push_str(chunk);
                self.kinds.push_repeated(chunk.len(), provenance);
            } else {
                let held_len = self.buf.len();
                self.emit_reasoning_prefix(held_len, events);
                self.emit_reasoning_text(&chunk[..safe], events);
                if safe < chunk.len() {
                    let tail = &chunk[safe..];
                    self.buf.push_str(tail);
                    self.kinds.push_repeated(tail.len(), provenance);
                }
            }
            return Ok(());
        }
        // Held-header / held-lookahead O(1) bypass: when the buffer at fixpoint
        // already begins with a provenance-verified opener whose step function
        // can only advance on `>` (or on a DSML marker / lookahead bound),
        // avoid rescanning the growing buffer O(N) on every incoming token.
        let held_until_gt = !chunk.contains('>')
            && match self.mode {
                Mode::DsmlInvoke => DSML_PARAMETER_OPEN
                    .iter()
                    .any(|&opener| self.buf.starts_with(opener)),
                Mode::DsmlValue => {
                    (DSML_PARAMETER_OPEN
                        .iter()
                        .any(|&opener| self.buf.starts_with(opener))
                        || DSML_INVOKE_OPEN
                            .iter()
                            .any(|&opener| self.buf.starts_with(opener)))
                        && self.buf.len().saturating_add(chunk.len())
                            <= self.config.max_arguments_bytes
                }
                Mode::DsmlOuter if !self.frame_text => {
                    DSML_INVOKE_OPEN
                        .iter()
                        .any(|&opener| self.buf.starts_with(opener))
                        && self
                            .frame_prefix
                            .len()
                            .saturating_add(self.buf.len())
                            .saturating_add(chunk.len())
                            < self.dsml_lookahead_bound()
                }
                Mode::DsmlOuter => {
                    DSML_INVOKE_OPEN
                        .iter()
                        .any(|&opener| self.buf.starts_with(opener))
                        && self.buf.len().saturating_add(chunk.len()) < self.dsml_lookahead_bound()
                }
                Mode::Text if matches!(self.config.format, NativeToolFormat::Dsml { .. }) => {
                    DSML_INVOKE_OPEN
                        .iter()
                        .any(|&opener| self.buf.starts_with(opener))
                        && self.buf.len().saturating_add(chunk.len()) < self.dsml_lookahead_bound()
                }
                Mode::QwenCall => self.buf.starts_with("<function="),
                Mode::QwenFunction => self.buf.starts_with("<parameter="),
                Mode::QwenAfterFunction if self.frame_text => self.buf.starts_with("<function="),
                _ => false,
            };
        // In DsmlTextInvoke, a buffer starting with `DSML_OUTER_OPEN` is held
        // waiting for the nearest value/frame DSML marker (max 24 UTF-8 bytes)
        // or `dsml_lookahead_bound()`. Skip rescanning when neither the 25-byte
        // overlap tail nor `chunk` can start a DSML marker and the bound is not
        // yet exceeded.
        let held_text_invoke_outer = !held_until_gt
            && self.mode == Mode::DsmlTextInvoke
            && !has_dsml_tag_candidate(chunk)
            && self.buf.len().saturating_add(chunk.len()) <= self.dsml_lookahead_bound()
            && DSML_OUTER_OPEN
                .iter()
                .find(|&&opener| self.buf.starts_with(opener))
                .is_some_and(|&opener| {
                    let rest = opener.len();
                    let tail_start = rest.max(self.buf.len().saturating_sub(25));
                    !has_dsml_tag_candidate_bytes(&self.buf.as_bytes()[tail_start..])
                });
        self.buf.push_str(chunk);
        self.kinds.push_repeated(chunk.len(), provenance);
        if held_until_gt || held_text_invoke_outer {
            return Ok(());
        }
        loop {
            if !self.step(events)? {
                break;
            }
        }
        Ok(())
    }

    /// Remove the consumed prefix from the byte buffer and its provenance mask
    /// together; every drain must go through here so they stay aligned.
    fn drain_buf(&mut self, bytes: usize) {
        self.buf.drain_prefix(bytes);
        self.kinds.drain_prefix(bytes);
    }

    /// Take the entire unconsumed buffer as an owned `String` and clear both
    /// cursors in lockstep.
    fn take_buf(&mut self) -> String {
        self.kinds.clear();
        self.buf.take_all()
    }

    /// Whether the parser has consumed a complete stream: no open frame and
    /// every begun call ended. A streaming lane reads this at cap/cancel before
    /// deciding whether a published `ToolBegin` is still provisional.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        // A held marker prefix is also unflushed: at a cap the stream has not
        // published those bytes while `finish` would append them to content.
        // A frame already published as text is not an open call: its outer
        // close may simply be absent at EOS (the review's stream/body
        // disagreement). `flush_final_text` publishes the held tail first.
        let text_frame =
            self.frame_text && matches!(self.mode, Mode::DsmlOuter | Mode::QwenAfterFunction);
        (!self.mode.in_tool_frame() || text_frame)
            && self.calls.iter().all(|call| call.ended)
            && self.buf.is_empty()
    }

    /// Whether a call frame is open and has not reached its close. A capped
    /// lane reads this to report the partial call it published as an anomaly.
    #[must_use]
    pub fn has_open_call(&self) -> bool {
        self.mode.in_tool_frame() || self.calls.iter().any(|call| !call.ended)
    }

    /// Whether a begun call has not reached its close. Unlike
    /// [`Self::has_open_call`], an outer frame or a text example is not a
    /// call: the serving reasoning split uses this to ask whether a close
    /// falls inside a call's value.
    #[must_use]
    pub fn has_unfinished_call(&self) -> bool {
        self.calls.iter().any(|call| !call.ended)
    }

    /// Whether the parser is still inside the reasoning block it began in
    /// (`ParserConfig::starts_in_reasoning`): no reasoning close has completed.
    #[must_use]
    pub fn in_reasoning(&self) -> bool {
        self.mode == Mode::Reasoning
    }

    /// The first tool-call mistake this parse passed through, if any.
    #[must_use]
    pub fn anomaly(&self) -> Option<NativeAnomaly> {
        self.anomaly
    }

    /// Record one passthrough mistake. The first one names the turn; later
    /// mistakes in the same call are the same turn's symptom.
    fn note_anomaly(&mut self, anomaly: NativeAnomaly) {
        if self.anomaly.is_none() {
            self.anomaly = Some(anomaly);
        }
    }

    /// End of generation. Any open frame is an incomplete call.
    pub fn finish(self) -> Result<ParsedOutput, NativeParseError> {
        self.finish_with_events().map(|(_, output)| output)
    }

    /// End of generation, returning the events for bytes the parser held back.
    ///
    /// The parser buffers a trailing marker prefix because a later chunk could
    /// complete it. At end of input those bytes are ordinary content or
    /// reasoning; this method publishes them as the final event and returns
    /// the same [`ParsedOutput`] as [`Self::finish`]. A streaming caller that
    /// compares events to a reference projection must append these events
    /// instead of replacing the projection with the final output.
    pub fn finish_with_events(
        mut self,
    ) -> Result<(Vec<NativeEvent>, ParsedOutput), NativeParseError> {
        if let Some(error) = self.error {
            return Err(error);
        }
        if self.calls.is_empty() && self.mode == Mode::DsmlOuter && self.config.starts_in_tool_calls
        {
            // The prompt opened the call block and the model never produced
            // an invoke inside it.
            return Err(NativeParseError::finish(REQUIRED));
        }
        // An outer opener that never began a declared invoke is not a call,
        // structurally. At EOS its held opener and tail are the model's text.
        // A forced choice is resolved below (REQUIRED), never as this text.
        if self.mode == Mode::DsmlOuter
            && !self.frame_text
            && self.dsml_invokes == 0
            && self.calls.is_empty()
        {
            self.note_anomaly(NativeAnomaly::UnstructuredFrameAsText);
            self.frame_text = true;
        }
        // A frame already published as text is not an open call: its tail is
        // the model's content and EOS simply ends it. A declared call frame
        // still open at EOS is the incomplete-call error.
        let text_frame = self.frame_text;
        if (self.mode.in_tool_frame() && !text_frame) || self.calls.iter().any(|call| !call.ended) {
            return Err(NativeParseError::finish(INCOMPLETE));
        }

        let pending = self.take_buf();
        let mut events = Vec::new();
        match self.mode {
            Mode::Start
            | Mode::Text
            | Mode::Discard
            | Mode::QwenTextFunction
            | Mode::GlmTextCall
            | Mode::DsmlTextInvoke
            | Mode::DsmlTextFrame => {
                if !pending.is_empty() {
                    self.content.push_str(&pending);
                    if self.emits_events() {
                        events.push(NativeEvent::Content(pending));
                    }
                }
            }
            Mode::DsmlOuter | Mode::QwenAfterFunction if text_frame => {
                let prefix = std::mem::take(&mut self.frame_prefix);
                if !prefix.is_empty() {
                    self.content.push_str(&prefix);
                    if self.emits_events() {
                        events.push(NativeEvent::Content(prefix));
                    }
                }
                if !pending.is_empty() {
                    self.content.push_str(&pending);
                    if self.emits_events() {
                        events.push(NativeEvent::Content(pending));
                    }
                }
            }
            Mode::AfterReasoning => {
                let text = pending.trim_start_matches(['\n', '\r']);
                if !text.is_empty() {
                    self.content.push_str(text);
                    if self.emits_events() {
                        events.push(NativeEvent::Content(text.to_owned()));
                    }
                }
            }
            Mode::Reasoning => {
                if !pending.is_empty() {
                    self.reasoning.push_str(&pending);
                    if self.emits_events() {
                        events.push(NativeEvent::Reasoning(pending));
                    }
                }
            }
            _ => unreachable!("tool frames were rejected above"),
        }

        if self.calls.is_empty()
            && (self.config.require_call || self.config.selected_tool.is_some())
        {
            return Err(NativeParseError::finish(REQUIRED));
        }

        let trimmed = self.content.trim_start();
        let content_index = if trimmed.is_empty() {
            0
        } else {
            let first_prose = self.content.len() - trimmed.len();
            self.calls
                .partition_point(|call| call.content_offset <= first_prose)
        };
        let content = (!trimmed.is_empty()).then_some(self.content);
        let reasoning = (!self.reasoning.is_empty()).then_some(self.reasoning);
        let calls = self
            .calls
            .into_iter()
            .map(|call| ParsedCall {
                name: call.name,
                arguments: call.arguments.unwrap_or_else(|| "{}".to_owned()),
            })
            .collect();
        Ok((
            events,
            ParsedOutput {
                content,
                content_index,
                reasoning,
                calls,
                anomaly: self.anomaly,
            },
        ))
    }

    /// Publish the bytes a text-mode parse still holds at end of generation.
    ///
    /// The streaming lane calls this once, before its final `is_complete`
    /// check, so a frame published as text with no outer close ends exactly
    /// as the buffered `finish` ends it. A declared call frame that is still
    /// open publishes nothing; the caller reports its incomplete-call error.
    pub fn flush_final_text(
        &mut self,
        events: &mut Vec<NativeEvent>,
    ) -> Result<(), NativeParseError> {
        if let Some(error) = &self.error {
            return Err(error.clone());
        }
        if self.calls.iter().any(|call| !call.ended) {
            return Ok(());
        }
        let forced = self.config.require_call || self.config.selected_tool.is_some();
        if self.mode == Mode::DsmlOuter
            && !self.frame_text
            && self.dsml_invokes == 0
            && self.calls.is_empty()
        {
            if forced {
                return Ok(());
            }
            self.note_anomaly(NativeAnomaly::UnstructuredFrameAsText);
            self.frame_text = true;
        }
        let flush = matches!(
            self.mode,
            Mode::Start
                | Mode::Text
                | Mode::Discard
                | Mode::QwenTextFunction
                | Mode::GlmTextCall
                | Mode::DsmlTextInvoke
                | Mode::DsmlTextFrame
                | Mode::AfterReasoning
                | Mode::Reasoning
        ) || (self.frame_text
            && matches!(self.mode, Mode::DsmlOuter | Mode::QwenAfterFunction));
        if !flush {
            return Ok(());
        }
        let pending = self.take_buf();
        match self.mode {
            Mode::Start
            | Mode::Text
            | Mode::Discard
            | Mode::QwenTextFunction
            | Mode::GlmTextCall
            | Mode::DsmlTextInvoke
            | Mode::DsmlTextFrame => {
                if !pending.is_empty() {
                    self.content.push_str(&pending);
                    events.push(NativeEvent::Content(pending));
                }
            }
            Mode::DsmlOuter | Mode::QwenAfterFunction => {
                let prefix = std::mem::take(&mut self.frame_prefix);
                if !prefix.is_empty() {
                    self.content.push_str(&prefix);
                    events.push(NativeEvent::Content(prefix));
                }
                if !pending.is_empty() {
                    self.content.push_str(&pending);
                    events.push(NativeEvent::Content(pending));
                }
            }
            Mode::AfterReasoning => {
                let text = pending.trim_start_matches(['\n', '\r']);
                if !text.is_empty() {
                    self.content.push_str(text);
                    events.push(NativeEvent::Content(text.to_owned()));
                }
            }
            Mode::Reasoning => {
                if !pending.is_empty() {
                    self.reasoning.push_str(&pending);
                    events.push(NativeEvent::Reasoning(pending));
                }
            }
            _ => unreachable!("only text modes are flushed"),
        }
        Ok(())
    }

    fn step(&mut self, events: &mut Vec<NativeEvent>) -> Result<bool, NativeParseError> {
        match self.mode {
            Mode::Start => self.step_start(),
            Mode::Reasoning => self.step_reasoning(events),
            Mode::AfterReasoning => self.step_after_reasoning(),
            Mode::Text => self.step_text(events),
            Mode::QwenCall => self.step_qwen_call(events),
            Mode::QwenFunction => self.step_qwen_function(),
            Mode::QwenAfterFunction => self.step_qwen_after_function(events),
            Mode::QwenTextFunction => self.step_qwen_text_function(events),
            Mode::QwenValue => self.step_qwen_value(events),
            Mode::GlmName => self.step_glm_name(events),
            Mode::GlmKey => self.step_glm_key(),
            Mode::GlmValueStart => self.step_glm_value_start(),
            Mode::GlmValue => self.step_glm_value(events),
            Mode::GlmArgs => self.step_glm_args(events),
            Mode::GlmTextCall => self.step_glm_text_call(events),
            Mode::DsmlOuter => self.step_dsml_outer(events),
            Mode::DsmlInvoke => self.step_dsml_invoke(events),
            Mode::DsmlTextInvoke => self.step_dsml_text_invoke(events),
            Mode::DsmlTextFrame => self.step_dsml_text_until_outer(events),
            Mode::DsmlValue => self.step_dsml_value(events),
            Mode::Discard => Ok(false),
        }
    }

    fn step_start(&mut self) -> Result<bool, NativeParseError> {
        if self.buf.is_empty() {
            return Ok(false);
        }
        if self.buf.len() < 7
            && "<think>".starts_with(&*self.buf)
            && partial_marker_fits(&self.kinds, &self.buf, 0, "<think>")
        {
            return Ok(false);
        }
        if self.buf.starts_with("<think>") && marker_matches(&self.kinds, 0, "<think>") {
            self.drain_buf(7);
            self.mode = Mode::Reasoning;
        } else {
            self.mode = Mode::Text;
        }
        Ok(true)
    }

    fn step_reasoning(&mut self, events: &mut Vec<NativeEvent>) -> Result<bool, NativeParseError> {
        let close = ["</think>"];
        if let Some((pos, len, _)) = find_marker(&self.buf, &self.kinds, &close) {
            // The production parser consumes the newlines that precede the
            // close marker as part of the marker, so they are not reasoning.
            let mut prefix = pos;
            while prefix > 0 {
                let previous = self.buf[..prefix].chars().next_back();
                match previous {
                    Some('\n' | '\r') => prefix -= previous.map(char::len_utf8).unwrap_or(1),
                    _ => break,
                }
            }
            self.emit_reasoning_prefix(prefix, events);
            // `emit_reasoning_prefix` consumed `prefix` bytes; the newlines
            // between the trimmed prefix and the marker are the marker's own
            // `NewlinesAndMarker` match and are dropped too.
            self.drain_buf(pos - prefix + len);
            self.mode = Mode::AfterReasoning;
            Ok(true)
        } else {
            // Hold a trailing newline run: it may belong to the close marker's
            // `NewlinesAndMarker` match and must not be published as reasoning.
            let mut safe = safe_prefix_len(&self.buf, &self.kinds, &close);
            while safe > 0 {
                let previous = self.buf[..safe].chars().next_back();
                match previous {
                    Some('\n' | '\r') => safe -= previous.map(char::len_utf8).unwrap_or(1),
                    _ => break,
                }
            }
            self.emit_reasoning_prefix(safe, events);
            Ok(false)
        }
    }

    fn step_after_reasoning(&mut self) -> Result<bool, NativeParseError> {
        let consumed = self
            .buf
            .chars()
            .take_while(|ch| matches!(ch, '\n' | '\r'))
            .count();
        if consumed > 0 {
            let bytes: usize = self.buf.chars().take(consumed).map(char::len_utf8).sum();
            self.drain_buf(bytes);
        }
        if self.buf.is_empty() {
            return Ok(false);
        }
        self.mode = Mode::Text;
        Ok(true)
    }

    fn step_text(&mut self, events: &mut Vec<NativeEvent>) -> Result<bool, NativeParseError> {
        let markers = text_markers(&self.config.format);
        if let Some((pos, len, index)) = find_marker(&self.buf, &self.kinds, markers) {
            let opener = markers[index];
            self.emit_content_prefix(pos, events);
            if matches!(self.config.format, NativeToolFormat::Dsml { .. })
                && DSML_INVOKE_OPEN.contains(&opener)
            {
                // A bare invoke is decided before its marker is consumed: the
                // exact tag is held until its name proves it a call or text.
                return self.step_dsml_bare_invoke(opener, events);
            }
            self.drain_buf(len);
            match &self.config.format {
                NativeToolFormat::QwenCoder { .. } if index == 0 => {
                    self.begin_frame(opener);
                    self.mode = Mode::QwenCall;
                }
                NativeToolFormat::GlmArgumentTags if index == 0 => {
                    self.begin_frame(opener);
                    self.name_buf.clear();
                    self.mode = Mode::GlmName;
                }
                NativeToolFormat::Dsml { .. } if DSML_OUTER_OPEN.contains(&opener) => {
                    // Only an outer open marker enters a frame; every close in
                    // the text set starts with `</` and is drained below
                    // without becoming content, as the frozen TC-034 row
                    // requires.
                    self.begin_frame(opener);
                    self.dsml_invokes = 0;
                    self.dsml_bare_invoke = false;
                    self.mode = Mode::DsmlOuter;
                }
                _ => {}
            }
            Ok(true)
        } else {
            let safe = safe_prefix_len(&self.buf, &self.kinds, markers);
            self.emit_content_prefix(safe, events);
            Ok(false)
        }
    }

    /// Publish the append-only pieces of one argument value. The raw source is
    /// accumulated for the typed conversion at close; the JSON encoding of a
    /// string is published as the bytes arrive.
    #[inline]
    fn stream_value_chunk(
        &mut self,
        chunk: &str,
        events: &mut Vec<NativeEvent>,
    ) -> Result<(), NativeParseError> {
        let next_raw_len = self.raw_len.saturating_add(chunk.len());
        if next_raw_len > self.config.max_arguments_bytes {
            return Err(self.fail_emit(OVER_BOUND));
        }
        if self.value_output.is_none() {
            self.init_value_output(events);
        }
        self.raw_len = next_raw_len;
        let elide_raw = !self.emits_events()
            && self
                .value_output
                .as_ref()
                .is_some_and(|out| out.elide_raw && out.body.is_empty());
        if elide_raw {
            if self.config.max_call_bytes.is_some() {
                self.account_streamed()?;
            }
            if !chunk.is_empty() {
                let call_idx = self.value_output.as_ref().expect("value output").call;
                self.push_string_body_discard(call_idx, chunk);
            }
            return Ok(());
        }
        self.raw.push_str(chunk);
        if self.config.max_call_bytes.is_some() {
            self.account_streamed()?;
        }
        if chunk.is_empty() {
            return Ok(());
        }
        if let Some(out) = self.value_output.as_mut() {
            match out.kind {
                ValueOutputKind::Buffered => return Ok(()),
                ValueOutputKind::String if !out.skip_leading_newline => {
                    let call_idx = out.call;
                    // DSML literal: no wrapping newline; short coalesced chunks
                    // publish directly as one fragment.
                    if self.mode == Mode::DsmlValue
                        && self.emit_mode == EmitMode::Coalesced
                        && chunk.len() <= STRING_FRAGMENT_CHARS
                        && out.body_chars == 0
                    {
                        self.push_string_fragment(chunk, events);
                        return Ok(());
                    }
                    if out.hold_trailing_newline {
                        let held = out.pending.take();
                        let bytes = chunk.as_bytes();
                        let last_b = bytes[bytes.len() - 1];
                        let (last, last_ch) = if last_b < 0x80 {
                            (bytes.len() - 1, last_b as char)
                        } else {
                            chunk
                                .char_indices()
                                .next_back()
                                .expect("chunk is non-empty")
                        };
                        out.pending = Some(last_ch);
                        let head = &chunk[..last];
                        let held_count = usize::from(held.is_some());
                        if self.emit_mode != EmitMode::Discard {
                            if head.is_ascii()
                                && out.body_chars + held_count + head.len() < STRING_FRAGMENT_CHARS
                            {
                                if let Some(ch) = held {
                                    out.body.push(ch);
                                }
                                out.body.push_str(head);
                                out.body_chars += held_count + head.len();
                                return Ok(());
                            }
                        } else if out.body.is_empty()
                            && out.body_chars + held_count + head.len() < STRING_FRAGMENT_CHARS
                        {
                            if let Some(head_esc) = ascii_json_body_len(head) {
                                let held_len = held.map_or(0, char::len_utf8);
                                let held_esc = held.map_or(0, json_char_len);
                                out.body_chars += held_count + head.len();
                                out.body_len += held_len + head.len();
                                out.body_json_len += held_esc + head_esc;
                                return Ok(());
                            }
                        }
                        if let Some(ch) = held {
                            let mut enc = [0u8; 4];
                            self.push_string_body(call_idx, ch.encode_utf8(&mut enc), events);
                        }
                        if !head.is_empty() {
                            self.push_string_body(call_idx, head, events);
                        }
                        return Ok(());
                    }
                    // Unwrapped string (GLM, non-wrapping Qwen, or long DSML):
                    // inline-append into `out.body` when staying below one
                    // 64-scalar fragment on non-partial-publish grammars.
                    let publish_partial = self.emit_mode == EmitMode::Coalesced
                        && matches!(self.config.format, NativeToolFormat::Dsml { .. });
                    if !publish_partial {
                        if self.emit_mode != EmitMode::Discard {
                            if chunk.is_ascii()
                                && out.body_chars + chunk.len() < STRING_FRAGMENT_CHARS
                            {
                                out.body.push_str(chunk);
                                out.body_chars += chunk.len();
                                return Ok(());
                            }
                        } else if out.body.is_empty()
                            && out.body_chars + chunk.len() < STRING_FRAGMENT_CHARS
                        {
                            if let Some(esc) = ascii_json_body_len(chunk) {
                                out.body_chars += chunk.len();
                                out.body_len += chunk.len();
                                out.body_json_len += esc;
                                return Ok(());
                            }
                        }
                    }
                    self.push_string_body(call_idx, chunk, events);
                    return Ok(());
                }
                _ => {}
            }
        }
        self.stream_value_chunk_slow(chunk, events);
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn stream_value_chunk_slow(&mut self, chunk: &str, events: &mut Vec<NativeEvent>) {
        self.drain_held_wrap(events);
        let data = self.strip_leading_wrap(chunk);
        if data.is_empty() {
            return;
        }
        self.emit_or_hold_trailing(data, events);
    }

    /// Charge the bytes this value has already published plus the raw text a
    /// buffered kind holds back against the complete-call bound.
    #[inline]
    fn account_streamed(&mut self) -> Result<(), NativeParseError> {
        let held = match self.value_output.as_ref().map(|out| out.kind) {
            Some(ValueOutputKind::Buffered) => self.raw_len,
            _ => 0,
        };
        let streamed = self.calls.last().map_or(0, |call| call.streamed);
        self.check_call_bound(streamed.saturating_add(held))
    }

    /// Publish the char held from the previous chunk. It is wrapping only
    /// until the next byte proves it is content.
    fn drain_held_wrap(&mut self, events: &mut Vec<NativeEvent>) {
        if let Some(ch) = self
            .value_output
            .as_mut()
            .and_then(|out| out.pending.take())
        {
            let mut enc = [0u8; 4];
            self.emit_value_content(ch.encode_utf8(&mut enc), events);
        }
    }

    /// Drop the opening wrapping newline once, before any value byte is
    /// published.
    fn strip_leading_wrap<'a>(&mut self, data: &'a str) -> &'a str {
        let skip = self
            .value_output
            .as_mut()
            .is_some_and(|out| std::mem::replace(&mut out.skip_leading_newline, false));
        if skip {
            data.strip_prefix('\n').unwrap_or(data)
        } else {
            data
        }
    }

    /// Publish the chunk, holding its final char when it may be the closing
    /// wrapping newline.
    fn emit_or_hold_trailing(&mut self, data: &str, events: &mut Vec<NativeEvent>) {
        let hold = self
            .value_output
            .as_ref()
            .is_some_and(|out| out.hold_trailing_newline);
        if !hold {
            self.emit_value_content(data, events);
            return;
        }
        let bytes = data.as_bytes();
        let last_b = bytes[bytes.len() - 1];
        let (last, last_ch) = if last_b < 0x80 {
            (bytes.len() - 1, last_b as char)
        } else {
            data.char_indices().next_back().expect("data is non-empty")
        };
        if last > 0 {
            self.emit_value_content(&data[..last], events);
        }
        if let Some(out) = self.value_output.as_mut() {
            out.pending = Some(last_ch);
        }
    }

    /// The declared `parameters.properties` schema for one call's argument key.
    /// The value stream and its close both resolve the key through this lookup
    /// so they convert with the same schema.
    fn value_schema(&self, call: usize, key: &str) -> Option<&Value> {
        let name = self.calls.get(call)?.name.as_str();
        self.config
            .schemas
            .as_ref()?
            .get(name)?
            .get("properties")?
            .get(key)
    }

    #[inline(always)]
    fn ensure_value_output(&mut self, events: &mut Vec<NativeEvent>) {
        if self.value_output.is_none() {
            self.init_value_output(events);
        }
    }

    #[cold]
    fn init_value_output(&mut self, events: &mut Vec<NativeEvent>) {
        let Some(index) = self.calls.len().checked_sub(1) else {
            return;
        };
        let force_string =
            self.string_literal && matches!(self.config.format, NativeToolFormat::Dsml { .. });
        // An explicitly typed non-string scalar is only final at close: the
        // schema conversion can turn `True` or `1` into `true`, so publishing
        // the raw text as a string early would pin the wrong JSON type.
        let kind = if force_string {
            ValueOutputKind::String
        } else if matches!(self.config.format, NativeToolFormat::Dsml { .. })
            || self
                .value_schema(index, &self.key)
                .is_some_and(|node| ParameterSchema { node }.needs_close_buffer())
        {
            ValueOutputKind::Buffered
        } else {
            ValueOutputKind::Probe
        };
        let elide_raw = self.mask_only && !self.emits_events() && self.can_elide_raw(kind);
        let dsml = matches!(self.config.format, NativeToolFormat::Dsml { .. });
        // DSML spaces the top level of the arguments object. Include both
        // key quotes in the delimiters so the prefix is one owned event.
        let prefix = match (self.calls[index].emitted_args, dsml) {
            (0, _) => "\"",
            (_, true) => ", \"",
            (_, false) => ",\"",
        };
        let suffix = if dsml { "\": " } else { "\":" };
        self.calls[index].emitted_args += 1;
        if self.emits_events() {
            let mut delta = self.take_scratch();
            delta.push_str(prefix);
            push_escaped_json_string_body(&self.key, &mut delta);
            delta.push_str(suffix);
            self.push_argument_fragment_owned(index, delta, events);
        } else {
            self.calls[index].streamed +=
                prefix.len() + json_string_body_len(&self.key) + suffix.len();
        }
        let wrapping = matches!(
            self.config.format,
            NativeToolFormat::QwenCoder {
                wrapping_newlines: true,
                ..
            }
        );
        self.value_output = Some(ValueOutput {
            call: index,
            kind,
            probe: String::new(),
            pending: None,
            skip_leading_newline: wrapping,
            hold_trailing_newline: wrapping,
            body: String::new(),
            body_chars: 0,
            body_len: 0,
            body_json_len: 0,
            elide_raw,
        });
        if kind == ValueOutputKind::String {
            self.push_argument_fragment(index, "\"", events);
        }
    }

    fn emit_value_content(&mut self, text: &str, events: &mut Vec<NativeEvent>) {
        if text.is_empty() {
            return;
        }
        let Some(out) = self.value_output.as_ref() else {
            return;
        };
        let index = out.call;
        match out.kind {
            ValueOutputKind::Probe => self.classify_probe(index, text, events),
            ValueOutputKind::String => self.push_string_body(index, text, events),
            ValueOutputKind::Buffered => {}
        }
    }

    /// Extend the probe with this text and act on the first byte that decides
    /// the value's kind. A probe stays held while its text could still be a
    /// JSON scalar or a plain string.
    fn classify_probe(&mut self, index: usize, text: &str, events: &mut Vec<NativeEvent>) {
        let decision = {
            let out = self.value_output.as_mut().expect("probe exists");
            out.probe.push_str(text);
            probe_decision(&out.probe)
        };
        match decision {
            ProbeDecision::Keep => {}
            ProbeDecision::String => {
                let can_elide = self.mask_only
                    && !self.emits_events()
                    && self.can_elide_raw(ValueOutputKind::String);
                let probe = {
                    let out = self.value_output.as_mut().expect("probe exists");
                    out.kind = ValueOutputKind::String;
                    out.elide_raw = can_elide;
                    std::mem::take(&mut out.probe)
                };
                if can_elide {
                    self.raw.clear();
                }
                self.push_argument_fragment(index, "\"", events);
                self.push_string_body(index, &probe, events);
            }
            ProbeDecision::Buffered => {
                let out = self.value_output.as_mut().expect("probe exists");
                out.kind = ValueOutputKind::Buffered;
                out.probe.clear();
            }
        }
    }

    fn finish_value_stream(
        &mut self,
        key: &str,
        events: &mut Vec<NativeEvent>,
    ) -> Result<Value, NativeParseError> {
        self.ensure_value_output(events);
        self.flush_held_wrap(events);
        self.flush_string_body(events);
        let out = self.value_output.take().expect("initialised above");
        let raw = std::mem::take(&mut self.raw);
        let raw_flushed_json_len = std::mem::take(&mut self.raw_flushed_json_len);
        self.raw_len = 0;
        if self.mask_only {
            let val_json_len = if out.elide_raw {
                2usize.saturating_add(raw_flushed_json_len)
            } else {
                let value = self.convert_closed_value(&out, raw, key);
                json_value_len(&value)
            };
            if let Some(call) = self.calls.get_mut(out.call) {
                call.streamed += match out.kind {
                    ValueOutputKind::String => 1,
                    ValueOutputKind::Probe | ValueOutputKind::Buffered => val_json_len,
                };
            }
            return Ok(Value::Number((val_json_len as u64).into()));
        }
        let value = self.convert_closed_value(&out, raw, key);
        let val_json_len = self.publish_closed_value(&out, &value, raw_flushed_json_len, events);
        debug_assert_eq!(val_json_len, json_value_len(&value));
        self.last_closed_val_json_len = val_json_len;
        Ok(value)
    }

    /// Emit the char held from the last chunk, unless it is exactly the
    /// closing wrapping newline. A held byte of any other shape is content.
    fn flush_held_wrap(&mut self, events: &mut Vec<NativeEvent>) {
        let out = self.value_output.as_mut().expect("initialised above");
        let pending = if out.hold_trailing_newline && out.pending == Some('\n') {
            out.pending = None;
            None
        } else {
            out.pending.take()
        };
        if let Some(ch) = pending {
            let mut enc = [0u8; 4];
            self.emit_value_content(ch.encode_utf8(&mut enc), events);
        }
    }

    /// The value at the parameter close.
    ///
    /// The streamed kind is part of the wire contract, not a hint: a committed
    /// String already published its opening quote and body, so it closes as
    /// exactly that string. Re-parsing its raw text would turn `42 ` into the
    /// number 42 and make the buffered call disagree with the deltas. Only an
    /// uncommitted Probe and a Buffered value use the typed parser.
    ///
    /// The declared parameters schema then guides the tag-to-JSON conversion.
    /// An explicitly typed non-string scalar was buffered for exactly this
    /// step; a String (including the token `null`) keeps its published wire
    /// form, and an untyped or empty schema keeps the typed heuristic.
    fn convert_closed_value(&mut self, out: &ValueOutput, raw: String, key: &str) -> Value {
        let text = self.value_text(&raw);
        if out.kind == ValueOutputKind::String {
            // A second JSON decode can change even a string into a different
            // string: a DSML literal containing `"x"` includes both quotes.
            // The stream already published them; the buffered call must too.
            return if text.len() == raw.len() {
                Value::String(raw)
            } else {
                Value::String(text.to_owned())
            };
        }
        let value = match self.config.format {
            NativeToolFormat::QwenCoder { .. } => self.qwen_value(&raw),
            NativeToolFormat::GlmArgumentTags => self.glm_value(&raw),
            NativeToolFormat::Dsml { .. } => self.dsml_value(&raw),
        };
        let Some(node) = self.value_schema(out.call, key) else {
            return value;
        };
        let schema = ParameterSchema { node };
        let converted = schema.coerce(text);
        if out.kind == ValueOutputKind::Probe && value.is_string() && !converted.is_string() {
            value
        } else {
            converted
        }
    }

    /// Publish the close of one value. String has already sent its opening
    /// quote, so only the close quote remains; Probe and Buffered have
    /// published nothing for the value and send its canonical JSON here.
    fn publish_closed_value(
        &mut self,
        out: &ValueOutput,
        value: &Value,
        raw_flushed_json_len: usize,
        events: &mut Vec<NativeEvent>,
    ) -> usize {
        match out.kind {
            ValueOutputKind::String => {
                self.push_argument_fragment(out.call, "\"", events);
                2usize.saturating_add(raw_flushed_json_len)
            }
            ValueOutputKind::Probe | ValueOutputKind::Buffered => {
                if !self.emits_events() {
                    let len = compact_json_value_len(value);
                    if let Some(call) = self.calls.get_mut(out.call) {
                        call.streamed += len;
                    }
                    return len;
                }
                let mut delta = self.take_scratch();
                push_compact_json_value(value, &mut delta);
                let len = delta.len();
                self.push_argument_fragment_owned(out.call, delta, events);
                len
            }
        }
    }

    /// Zero-allocation `EmitMode::Discard` mirror of [`Self::push_string_body`]:
    /// tracks exact 64-scalar flush cadence into `call.streamed` and
    /// `raw_flushed_json_len` without copying into `out.body`.
    #[inline]
    fn push_string_body_discard(&mut self, index: usize, text: &str) {
        if let Some(escaped) = ascii_json_body_len(text) {
            let out = self.value_output.as_mut().expect("value output");
            let total_chars = out.body_chars + text.len();
            if total_chars < STRING_FRAGMENT_CHARS {
                out.body_chars = total_chars;
                out.body_len += text.len();
                out.body_json_len += escaped;
                return;
            }
            let rem_chars = total_chars % STRING_FRAGMENT_CHARS;
            let flush_bytes = text.len() - rem_chars;
            let (flushed_delta, rem_escaped) = if rem_chars == 0 {
                (escaped, 0)
            } else {
                let rem_len = json_string_body_len(&text[flush_bytes..]);
                (escaped - rem_len, rem_len)
            };
            let flushed = out.body_json_len + flushed_delta;
            out.body_chars = rem_chars;
            out.body_len = rem_chars;
            out.body_json_len = rem_escaped;
            self.raw_flushed_json_len = self.raw_flushed_json_len.saturating_add(flushed);
            if let Some(call) = self.calls.get_mut(index) {
                call.streamed += flushed;
            }
            return;
        }
        let mut rest = text;
        while !rest.is_empty() {
            let out = self.value_output.as_mut().expect("value output");
            let need = STRING_FRAGMENT_CHARS - out.body_chars;
            let mut count = 0usize;
            let mut cut = rest.len();
            for (i, _) in rest.char_indices() {
                if count == need {
                    cut = i;
                    break;
                }
                count += 1;
            }
            let (piece, tail) = rest.split_at(cut);
            let escaped = json_string_body_len(piece);
            out.body_chars += count;
            out.body_len += piece.len();
            out.body_json_len += escaped;
            if out.body_chars == STRING_FRAGMENT_CHARS {
                let flushed = out.body_json_len;
                out.body_chars = 0;
                out.body_len = 0;
                out.body_json_len = 0;
                self.raw_flushed_json_len = self.raw_flushed_json_len.saturating_add(flushed);
                if let Some(call) = self.calls.get_mut(index) {
                    call.streamed += flushed;
                }
            }
            rest = tail;
        }
    }

    /// Cap each fragment in scalars so a UTF-8 character is never split.
    /// A DSML literal on the serving path is already a committed JSON string:
    /// a short, safe slice need not wait for 64 characters or a parameter close.
    fn push_string_body(&mut self, index: usize, text: &str, events: &mut Vec<NativeEvent>) {
        if !self.emits_events()
            && self
                .value_output
                .as_ref()
                .is_some_and(|out| out.body.is_empty())
        {
            self.push_string_body_discard(index, text);
            return;
        }
        let publish_partial = self.emit_mode == EmitMode::Coalesced
            && matches!(self.config.format, NativeToolFormat::Dsml { .. });
        if publish_partial
            && text.len() <= STRING_FRAGMENT_CHARS
            && self.value_output.as_ref().expect("value output").body_chars == 0
        {
            self.push_string_fragment(text, events);
            return;
        }
        let ascii = text.is_ascii();
        let mut rest = text;
        while !rest.is_empty() {
            let body_chars = self.value_output.as_ref().expect("value output").body_chars;
            let need = STRING_FRAGMENT_CHARS - body_chars;
            let (cut, count) = if ascii {
                let take = need.min(rest.len());
                (take, take)
            } else {
                let mut count = 0usize;
                let mut cut = rest.len();
                for (index, _) in rest.char_indices() {
                    if count == need {
                        cut = index;
                        break;
                    }
                    count += 1;
                }
                (cut, count)
            };
            let (piece, tail) = rest.split_at(cut);
            if body_chars == 0 && (publish_partial || count == STRING_FRAGMENT_CHARS) {
                self.push_string_fragment(piece, events);
            } else {
                let ready = {
                    let out = self.value_output.as_mut().expect("value output");
                    out.body.push_str(piece);
                    out.body_chars += count;
                    publish_partial || out.body_chars == STRING_FRAGMENT_CHARS
                };
                if ready {
                    let mut fragment = {
                        let out = self.value_output.as_mut().expect("value output");
                        out.body_chars = 0;
                        std::mem::take(&mut out.body)
                    };
                    self.push_string_fragment(&fragment, events);
                    fragment.clear();
                    if let Some(out) = self.value_output.as_mut() {
                        out.body = fragment;
                    }
                }
            }
            rest = tail;
        }
    }

    /// Publish one string fragment as the body of a JSON string (the quotes
    /// are already on the wire). Escaping is JSON's, so a fragment boundary is
    /// invisible in the joined deltas.
    #[inline]
    fn push_string_fragment(&mut self, piece: &str, events: &mut Vec<NativeEvent>) {
        if piece.is_empty() {
            return;
        }
        let Some(index) = self.value_output.as_ref().map(|out| out.call) else {
            return;
        };
        if !self.emits_events() {
            let escaped_len = json_string_body_len(piece);
            self.raw_flushed_json_len = self.raw_flushed_json_len.saturating_add(escaped_len);
            if let Some(call) = self.calls.get_mut(index) {
                call.streamed += escaped_len;
            }
            return;
        }
        let mut body = self
            .value_output
            .as_mut()
            .filter(|out| out.body.is_empty() && out.body.capacity() > 0)
            .map(|out| std::mem::take(&mut out.body))
            .unwrap_or_else(|| self.take_scratch());
        body.reserve(piece.len());
        push_escaped_json_string_body(piece, &mut body);
        self.raw_flushed_json_len = self.raw_flushed_json_len.saturating_add(body.len());
        self.push_argument_fragment_owned(index, body, events);
    }

    /// Publish a partial fragment at the parameter close.
    fn flush_string_body(&mut self, events: &mut Vec<NativeEvent>) {
        let Some(out) = self.value_output.as_ref() else {
            return;
        };
        if out.body_chars == 0 {
            return;
        }
        if !self.emits_events() && out.body.is_empty() {
            let out = self.value_output.as_mut().expect("value output");
            let call_idx = out.call;
            let flushed = out.body_json_len;
            out.body_chars = 0;
            out.body_len = 0;
            out.body_json_len = 0;
            self.raw_flushed_json_len = self.raw_flushed_json_len.saturating_add(flushed);
            if let Some(call) = self.calls.get_mut(call_idx) {
                call.streamed += flushed;
            }
            return;
        }
        let piece = {
            let out = self.value_output.as_mut().expect("value output");
            out.body_chars = 0;
            out.body_len = 0;
            out.body_json_len = 0;
            std::mem::take(&mut out.body)
        };
        self.push_string_fragment(&piece, events);
    }

    fn push_argument_fragment(&mut self, index: usize, delta: &str, events: &mut Vec<NativeEvent>) {
        if delta.is_empty() {
            return;
        }
        if let Some(call) = self.calls.get_mut(index) {
            call.streamed += delta.len();
        }
        if self.emits_events() {
            let mut payload = self.take_scratch();
            payload.push_str(delta);
            events.push(NativeEvent::ToolArguments {
                index,
                delta: payload,
            });
        }
    }

    #[inline]
    fn push_argument_fragment_owned(
        &mut self,
        index: usize,
        mut delta: String,
        events: &mut Vec<NativeEvent>,
    ) {
        if delta.is_empty() {
            self.recycle_payload(&mut delta);
            return;
        }
        if let Some(call) = self.calls.get_mut(index) {
            call.streamed += delta.len();
        }
        if self.emits_events() {
            events.push(NativeEvent::ToolArguments { index, delta });
        } else {
            self.recycle_payload(&mut delta);
        }
    }

    /// Refuse a call whose name plus argument object exceeds the complete-call
    /// bound. While a call streams, `arguments` counts the published deltas and
    /// the buffered value text the official parser has already appended
    /// verbatim; at the close it is the exact object.
    fn check_call_bound(&mut self, arguments: usize) -> Result<(), NativeParseError> {
        let Some(limit) = self.config.max_call_bytes else {
            return Ok(());
        };
        let Some(call) = self.calls.last() else {
            return Ok(());
        };
        if call.name.len().saturating_add(arguments) > limit {
            let bound = if limit % (1024 * 1024) == 0 {
                format!("{} MiB", limit / (1024 * 1024))
            } else {
                format!("{limit}-byte")
            };
            let message = format!("tool call exceeds the {bound} call bound");
            return Err(self.fail_emit(&message));
        }
        Ok(())
    }

    /// Open a call, or return `false` when `parallel_tool_calls: false` already
    /// has its call: the parser then discards this one and everything after it.
    fn begin_call(
        &mut self,
        name: String,
        events: &mut Vec<NativeEvent>,
    ) -> Result<bool, NativeParseError> {
        if !self.config.allow_parallel && !self.calls.is_empty() {
            self.mode = Mode::Discard;
            self.buf.clear();
            self.kinds.clear();
            return Ok(false);
        }
        // Name validation happens before this point: a declared name opens a
        // call; an undeclared name under `auto` never reaches here because its
        // frame is published as content (`frame_name_is_call`). A forced
        // choice's mismatch is the request's contract failure.
        if let Some(selected) = &self.config.selected_tool {
            if selected != &name {
                return Err(self.fail_finish(format!("tool_choice selects {name}")));
            }
        }
        let index = self.calls.len();
        let event_name = if self.emits_events() {
            let mut payload = self.take_scratch();
            payload.push_str(&name);
            Some(payload)
        } else {
            None
        };
        self.calls.push(CallState {
            name,
            content_offset: self.content.len(),
            args: Map::new(),
            arg_json_lens: Vec::new(),
            arguments: None,
            ended: false,
            emitted_args: 0,
            streamed: 0,
        });
        if let Some(name) = event_name {
            events.push(NativeEvent::ToolBegin { index, name });
        }
        self.push_argument_fragment(index, "{", events);
        Ok(true)
    }

    fn finish_call(&mut self, events: &mut Vec<NativeEvent>) -> Result<(), NativeParseError> {
        let index = self.calls.len().saturating_sub(1);
        let Some(call) = self.calls.get(index) else {
            return Err(self.fail_emit(AMBIGUOUS));
        };
        if call.ended {
            return Err(self.fail_emit(AMBIGUOUS));
        }
        // DSML has already counted the exact escaped argument bytes except
        // for `}`. An overwritten key was streamed twice but is retained once.
        let dsml_len = (matches!(self.config.format, NativeToolFormat::Dsml { .. })
            && call.emitted_args == call.args.len())
        .then(|| call.streamed.saturating_add(1));
        if self.mask_only {
            let arguments_len =
                dsml_len.unwrap_or_else(|| mask_arguments_len(&self.config.format, &call.args));
            if arguments_len > self.config.max_arguments_bytes {
                return Err(self.fail_emit(OVER_BOUND));
            }
            self.check_call_bound(arguments_len)?;
            // Free closed call payloads immediately and keep at most one empty
            // ended tombstone so `self.calls.is_empty()` preserves
            // `allow_parallel == false` semantics without unbounded retention.
            self.calls.truncate(1);
            self.calls[0] = CallState::ended_tombstone();
            return Ok(());
        }
        let arguments = match self.config.format {
            NativeToolFormat::Dsml { .. } => dsml_arguments(&call.args, dsml_len.unwrap_or(0)),
            NativeToolFormat::QwenCoder { .. } | NativeToolFormat::GlmArgumentTags => {
                compact_arguments(&call.args)
            }
        };
        if arguments.len() > self.config.max_arguments_bytes {
            return Err(self.fail_emit(OVER_BOUND));
        }
        self.check_call_bound(arguments.len())?;
        // Every value was published append-only while it arrived (the key
        // prefix at value start, then string fragments or one canonical typed
        // value at close). Only the object close remains here.
        if self.emits_events() {
            let mut payload = self.take_scratch();
            payload.push('}');
            events.push(NativeEvent::ToolArguments {
                index,
                delta: payload,
            });
        }
        let call = &mut self.calls[index];
        // The serialized object is the only argument payload needed after
        // close. Drop the map's storage as well as its keys and value trees.
        call.args = Map::new();
        call.arguments = Some(arguments);
        call.ended = true;
        if self.emits_events() {
            events.push(NativeEvent::ToolEnd { index });
        }
        Ok(())
    }

    fn begin_argument(&mut self, key: String) -> Result<(), NativeParseError> {
        if self.config.reject_duplicate_parameters
            && self
                .calls
                .last()
                .is_some_and(|call| call.args.contains_key(&key))
        {
            return Err(self.fail_emit(DUPLICATE_PARAMETER));
        }
        self.key = key;
        self.raw_len = 0;
        self.raw_flushed_json_len = 0;
        Ok(())
    }

    fn push_argument(&mut self, key: String, value: Value) {
        if let Some(call) = self.calls.last_mut() {
            if !self.mask_only && call.args.len() == call.arg_json_lens.len() {
                let len = self.last_closed_val_json_len;
                if let Some(pos) = call.args.keys().position(|k| k == &key) {
                    call.args.insert(key, value);
                    call.arg_json_lens[pos] = len;
                } else {
                    call.args.insert(key, value);
                    call.arg_json_lens.push(len);
                }
            } else {
                call.args.insert(key, value);
            }
        }
    }

    /// The value text after the grammar's own wrapping rules, before any
    /// typed/string decision. Streaming and buffered closure both use it. A
    /// wrapping grammar removes exactly one leading and one trailing newline.
    fn value_text<'a>(&self, raw: &'a str) -> &'a str {
        let wrapping = matches!(
            &self.config.format,
            NativeToolFormat::QwenCoder {
                wrapping_newlines: true,
                ..
            }
        );
        if !wrapping {
            return raw;
        }
        let without_leading = raw.strip_prefix('\n').unwrap_or(raw);
        without_leading
            .strip_suffix('\n')
            .unwrap_or(without_leading)
    }

    /// Parse typed JSON, keeping the exact source text as a string when it is
    /// not one JSON value. A malformed value is an anomaly, not a failed turn,
    /// because the client validates the arguments.
    fn typed_or_source(&mut self, text: &str, source: &str) -> Value {
        match typed_value(text) {
            Ok(value) => value,
            Err(()) => {
                self.note_anomaly(NativeAnomaly::MalformedArguments);
                Value::String(source.to_owned())
            }
        }
    }

    fn consume_ws(&mut self) {
        let bytes = self
            .buf
            .char_indices()
            .find(|(_, ch)| !ch.is_whitespace())
            .map_or(self.buf.len(), |(index, _)| index);
        if bytes > 0 {
            self.drain_buf(bytes);
        }
    }

    /// Consume leading whitespace inside a frame opener, keeping the bytes in
    /// [`Self::frame_prefix`]. If the frame's name turns out to be undeclared,
    /// those bytes are part of the verbatim text; a declared name drops them
    /// as control syntax.
    fn consume_frame_ws(&mut self) {
        let bytes = self
            .buf
            .char_indices()
            .find(|(_, ch)| !ch.is_whitespace())
            .map_or(self.buf.len(), |(index, _)| index);
        if bytes > 0 {
            self.frame_prefix.push_str(&self.buf[..bytes]);
            self.drain_buf(bytes);
        }
    }

    /// Publish `text` as content according to [`Self::emit_mode`].
    #[inline]
    fn emit_content_text(&mut self, text: &str, events: &mut Vec<NativeEvent>) {
        if text.is_empty() {
            return;
        }
        if !self.mask_only {
            self.content.push_str(text);
        }
        match self.emit_mode {
            EmitMode::PerChar => {
                events.reserve(text.len());
                for ch in text.chars() {
                    events.push(NativeEvent::Content(ch.to_string()));
                }
            }
            EmitMode::Coalesced => {
                if let Some(NativeEvent::Content(prev)) = events.last_mut() {
                    prev.push_str(text);
                } else {
                    let mut payload = self.take_scratch();
                    payload.push_str(text);
                    events.push(NativeEvent::Content(payload));
                }
            }
            EmitMode::Discard => {}
        }
    }

    /// Publish the frame's held opener and `tail` as the model's text. Sets
    /// [`Self::frame_text`] so later non-call bytes in the same outer frame
    /// are content too.
    fn emit_frame_text(&mut self, tail: &str, events: &mut Vec<NativeEvent>) {
        let prefix = std::mem::take(&mut self.frame_prefix);
        if !prefix.is_empty() {
            self.emit_content_text(&prefix, events);
        }
        if !tail.is_empty() {
            self.emit_content_text(tail, events);
        }
        self.frame_text = true;
    }

    /// Open a frame: hold its exact opener until the first call name decides
    /// whether the opener is control syntax (declared) or text (undeclared).
    fn begin_frame(&mut self, opener: &str) {
        self.frame_prefix.clear();
        self.frame_prefix.push_str(opener);
        self.frame_text = false;
        self.dsml_bare_invoke = false;
    }

    /// Whether an opened frame names a call this request may publish. `Err`
    /// is a forced choice the output did not satisfy; `Ok(false)` is an
    /// undeclared name under `auto`, which is the model's text, not a call.
    fn frame_name_is_call(&mut self, name: &str) -> Result<bool, NativeParseError> {
        let declared = self
            .config
            .declared_tools
            .as_ref()
            .is_none_or(|tools| tools.iter().any(|tool| tool == name));
        if declared {
            return Ok(true);
        }
        if self.config.require_call || self.config.selected_tool.is_some() {
            return Err(self.fail_finish(format!("undeclared tool {name}")));
        }
        self.note_anomaly(NativeAnomaly::UndeclaredFrameAsText);
        Ok(false)
    }

    /// The bytes held while the first invoke tag after an outer opener proves
    /// whether the frame is a call. The official DSML parser refuses a call
    /// above [`DSML_MAX_CALL_BYTES`], so the held opener, whitespace and tag
    /// can never need more than that; a longer prefix is not a call.
    fn dsml_lookahead_bound(&self) -> usize {
        self.config.max_call_bytes.unwrap_or(DSML_MAX_CALL_BYTES)
    }

    fn emit_content_prefix(&mut self, bytes: usize, events: &mut Vec<NativeEvent>) {
        if bytes == 0 {
            return;
        }
        let prefix = &self.buf[..bytes];
        if !self.mask_only {
            self.content.push_str(prefix);
        }
        match self.emit_mode {
            EmitMode::PerChar => {
                events.reserve(prefix.len());
                for ch in prefix.chars() {
                    events.push(NativeEvent::Content(ch.to_string()));
                }
            }
            EmitMode::Coalesced => {
                if let Some(NativeEvent::Content(prev)) = events.last_mut() {
                    prev.push_str(prefix);
                } else {
                    let mut payload = self.scratch.pop().unwrap_or_default();
                    payload.push_str(prefix);
                    events.push(NativeEvent::Content(payload));
                }
            }
            EmitMode::Discard => {}
        }
        self.drain_buf(bytes);
    }

    #[inline]
    fn emit_reasoning_text(&mut self, text: &str, events: &mut Vec<NativeEvent>) {
        if text.is_empty() {
            return;
        }
        if !self.mask_only {
            self.reasoning.push_str(text);
        }
        match self.emit_mode {
            EmitMode::PerChar => {
                events.reserve(text.len());
                for ch in text.chars() {
                    events.push(NativeEvent::Reasoning(ch.to_string()));
                }
            }
            EmitMode::Coalesced => {
                if let Some(NativeEvent::Reasoning(prev)) = events.last_mut() {
                    prev.push_str(text);
                } else {
                    let mut payload = self.take_scratch();
                    payload.push_str(text);
                    events.push(NativeEvent::Reasoning(payload));
                }
            }
            EmitMode::Discard => {}
        }
    }

    fn emit_reasoning_prefix(&mut self, bytes: usize, events: &mut Vec<NativeEvent>) {
        if bytes == 0 {
            return;
        }
        let prefix = &self.buf[..bytes];
        if !self.mask_only {
            self.reasoning.push_str(prefix);
        }
        match self.emit_mode {
            EmitMode::PerChar => {
                events.reserve(prefix.len());
                for ch in prefix.chars() {
                    events.push(NativeEvent::Reasoning(ch.to_string()));
                }
            }
            EmitMode::Coalesced => {
                if let Some(NativeEvent::Reasoning(prev)) = events.last_mut() {
                    prev.push_str(prefix);
                } else {
                    // `prefix` borrows `self.buf`; take only the scratch field.
                    let mut payload = self.scratch.pop().unwrap_or_default();
                    payload.push_str(prefix);
                    events.push(NativeEvent::Reasoning(payload));
                }
            }
            EmitMode::Discard => {}
        }
        self.drain_buf(bytes);
    }

    fn fail_emit(&mut self, message: &str) -> NativeParseError {
        self.fail(NativeParseError::emit(message))
    }

    fn fail_finish(&mut self, message: impl Into<String>) -> NativeParseError {
        self.fail(NativeParseError::finish(message))
    }

    fn fail(&mut self, error: NativeParseError) -> NativeParseError {
        self.error = Some(error.clone());
        error
    }
}

/// Bytes of leading whitespace in `s`.
fn leading_whitespace_len(s: &str) -> usize {
    s.char_indices()
        .find(|(_, ch)| !ch.is_whitespace())
        .map_or(s.len(), |(index, _)| index)
}

/// A complete control marker beginning at the cursor (not its BPE lookalike).
fn dsml_marker_len(s: &str, kinds: &[Provenance], markers: &[&str]) -> Option<usize> {
    markers
        .iter()
        .find(|marker| s.starts_with(**marker) && marker_matches(kinds, 0, marker))
        .map(|marker| marker.len())
}

/// Whether `s` is a proper prefix of any marker in `markers`: the bytes must
/// be held because the next chunk may still prove one.
fn is_partial_marker(s: &str, kinds: &[Provenance], markers: &[&str]) -> bool {
    !s.is_empty()
        && markers
            .iter()
            .any(|marker| marker.len() > s.len() && partial_marker_fits(kinds, s, 0, marker))
}

/// One attribute value from a tag whose full attribute list may not parse.
/// DSML names are the only attribute with a structural meaning here.
fn lenient_attribute(mut s: &str, wanted: &str) -> Option<String> {
    loop {
        s = s.trim_start();
        let eq = s.find('=')?;
        let key = s[..eq].trim();
        s = s[eq + 1..].trim_start();
        let (value, rest) = if let Some(stripped) = s.strip_prefix('"') {
            let end = stripped.find('"')?;
            (&stripped[..end], &stripped[end + 1..])
        } else if let Some(stripped) = s.strip_prefix('\'') {
            let end = stripped.find('\'')?;
            (&stripped[..end], &stripped[end + 1..])
        } else {
            let end = s.find(char::is_whitespace).unwrap_or(s.len());
            (&s[..end], &s[end..])
        };
        if key == wanted {
            return Some(value.to_owned());
        }
        s = rest;
    }
}

/// What the bytes after a depth-zero DSML parameter close say. Whitespace is
/// allowed between the close and a sibling or the invoke close; a partial
/// marker at the end of the buffer needs more bytes.
fn dsml_close_follower(s: &str, kinds: &[Provenance]) -> DsmlCloseFollower {
    let ws = leading_whitespace_len(s);
    let (s, kinds) = (&s[ws..], &kinds[ws..]);
    if s.is_empty() {
        return DsmlCloseFollower::NeedMore;
    }
    if dsml_marker_len(s, kinds, DSML_PARAMETER_OPEN).is_some()
        || dsml_marker_len(s, kinds, DSML_INVOKE_CLOSE).is_some()
    {
        return DsmlCloseFollower::Ends;
    }
    if is_partial_marker(s, kinds, DSML_PARAMETER_OPEN)
        || is_partial_marker(s, kinds, DSML_INVOKE_CLOSE)
    {
        return DsmlCloseFollower::NeedMore;
    }
    DsmlCloseFollower::Content
}

/// Buffered helper: feed the whole text then finish.
pub fn parse_native(
    config: impl Into<Arc<ParserConfig>>,
    text: &str,
) -> Result<ParsedOutput, NativeParseError> {
    let mut parser = NativeParser::new(config);
    parser.emit_mode = EmitMode::Discard;
    parser.feed_with(text, Provenance::Either)?;
    parser.finish()
}

fn piece_kind(added: bool) -> Provenance {
    if added {
        Provenance::Added
    } else {
        Provenance::Plain
    }
}

/// Buffered helper over decoded token pieces: each piece is fed with its own
/// provenance (added-vocabulary token or plain BPE output), then the parser
/// finishes.
pub fn parse_native_segments(
    config: ParserConfig,
    segments: &[crate::tokenizer::DecodedSegment],
) -> Result<ParsedOutput, NativeParseError> {
    parse_native_pieces(config, segments.iter().map(|s| (s.text.as_str(), s.added)))
}

/// Buffered projection of borrowed visible text with token provenance.
pub fn parse_native_pieces<'a>(
    config: impl Into<Arc<ParserConfig>>,
    pieces: impl Iterator<Item = (&'a str, bool)>,
) -> Result<ParsedOutput, NativeParseError> {
    let mut parser = NativeParser::new(config);
    parser.emit_mode = EmitMode::Discard;
    let mut events = Vec::new();
    for (s, added) in pieces {
        parser.feed_into(s, piece_kind(added), &mut events)?;
    }
    parser.finish()
}

/// Buffered helper over token ids: decode them into provenance-carrying pieces
/// and parse those. A marker spelled by ordinary BPE tokens stays text; the
/// same marker as an added-vocabulary token is control syntax.
pub fn parse_native_tokens(
    config: ParserConfig,
    tokenizer: &crate::tokenizer::Tokenizer,
    ids: &[u32],
) -> Result<ParsedOutput, NativeParseError> {
    let segments = tokenizer
        .decode_segments(ids)
        .map_err(|error| NativeParseError::emit(error.to_string()))?;
    parse_native_segments(config, &segments)
}

/// Serialize a call's top-level argument map using `pair_sep` between entries
/// and `kv_sep` between keys and values, pre-sizing the output buffer and using
/// SWAR string escaping for string values. Byte-identical to `serde_json` for
/// `(",", ":")` and to the reference DSML encoder for `(", ", ": ")`.
fn serialize_arguments_map(
    args: &Map<String, Value>,
    capacity: usize,
    pair_sep: &str,
    kv_sep: &str,
) -> String {
    let est = capacity.max(args.iter().fold(2usize, |acc, (k, v)| {
        let v_est = match v {
            Value::String(s) => s.len() + 2,
            _ => 16,
        };
        acc.saturating_add(k.len() + v_est + 4 + pair_sep.len() + kv_sep.len())
    }));
    let mut out = String::with_capacity(est);
    out.push('{');
    let mut first = true;
    for (key, value) in args {
        if !first {
            out.push_str(pair_sep);
        }
        first = false;
        out.push('"');
        push_escaped_json_string_body(key, &mut out);
        out.push('"');
        out.push_str(kv_sep);
        push_compact_json_value(value, &mut out);
    }
    out.push('}');
    out
}

/// Serialize a DSML call's arguments with the reference encoder's top-level
/// spacing: `", "` between properties and `": "` between a key and its value.
/// Nested JSON values keep `serde_json`'s compact form, and the result is
/// byte-identical to the concatenated streamed fragments. Insertion order is
/// the call's own, so the buffered call and the streamed key prefixes agree.
fn dsml_arguments(args: &Map<String, Value>, capacity: usize) -> String {
    serialize_arguments_map(args, capacity, ", ", ": ")
}

/// Serialize a Qwen/GLM call's arguments in compact JSON (`","` and `":"`),
/// byte-identical to `serde_json::to_string(args)`.
fn compact_arguments(args: &Map<String, Value>) -> String {
    serialize_arguments_map(args, 0, ",", ":")
}

/// Markers recognized in ordinary text. An outer open starts a tool frame; a
/// stray close is suppressed after a completed frame, preserving TC-034.
fn text_markers(format: &NativeToolFormat) -> &'static [&'static str] {
    match format {
        NativeToolFormat::Dsml { .. } => DSML_TEXT_MARKERS,
        NativeToolFormat::QwenCoder { .. } | NativeToolFormat::GlmArgumentTags => QWEN_TEXT_MARKERS,
    }
}

/// Byte span within a grammar marker supplied by an added token.
///
/// `<think>` and `</think>` are whole added tokens. Every DSML marker carries
/// the `｜DSML｜` added token between its plain `<`/`</` and the rest of its
/// spelling. Qwen and GLM markers are entirely plain bytes.
#[inline]
fn marker_special_span(marker: &str) -> Option<(usize, usize)> {
    if matches!(marker, "<think>" | "</think>") {
        return Some((0, marker.len()));
    }
    let plain = if marker.starts_with("</") { 2 } else { 1 };
    marker
        .as_bytes()
        .get(plain..)
        .is_some_and(|tail| tail.starts_with(DSML_TOKEN.as_bytes()))
        .then_some((plain, plain + DSML_TOKEN.len()))
}

/// Exact byte length of `serde_json::to_string(value).unwrap_or("null")`
/// without allocating a temporary `String`.
#[inline]
fn json_value_len(value: &Value) -> usize {
    compact_json_value_len(value)
}

/// Exact serialized byte length of a call's arguments object in `mask_only`
/// mode, where each entry in `args` holds its serialized `Value` byte length
/// as a `Value::Number(u64)`. Matches the serialized DSML arguments length
/// and `serde_json::to_string(&args).len()` for Qwen/GLM identically.
fn mask_arguments_len(format: &NativeToolFormat, args: &Map<String, Value>) -> usize {
    if args.is_empty() {
        return 2;
    }
    let (pair_sep, kv_sep) = match format {
        NativeToolFormat::Dsml { .. } => (2usize, 2usize),
        NativeToolFormat::QwenCoder { .. } | NativeToolFormat::GlmArgumentTags => (1usize, 1usize),
    };
    let mut len = 2usize.saturating_add(pair_sep.saturating_mul(args.len() - 1));
    for (key, value) in args {
        let val_len = usize::try_from(
            value
                .as_u64()
                .expect("mask_only call.args values hold serialized byte lengths"),
        )
        .unwrap_or(usize::MAX);
        len = len
            .saturating_add(2)
            .saturating_add(json_string_body_len(key))
            .saturating_add(kv_sep)
            .saturating_add(val_len);
    }
    len
}

#[cfg(test)]
/// Encode `piece` as the body of a JSON string (without surrounding quotes),
/// byte-identical to `serde_json::to_string(piece)` stripped of its outer `"`s.
fn escape_json_string_body(piece: &str) -> String {
    let mut out = String::with_capacity(piece.len());
    push_escaped_json_string_body(piece, &mut out);
    out
}

/// Check only the prefix of the marker covered by `kinds`. Each feed is a
/// UTF-8 string with one provenance, so all bytes of a scalar agree. Check
/// contiguous runs rather than decoding the static marker at every feed.
#[inline]
fn marker_prefix_matches(kinds: &[Provenance], marker: &str) -> bool {
    let Some((start, end)) = marker_special_span(marker) else {
        return !kinds.contains(&Provenance::Added);
    };
    let (plain, rest) = kinds.split_at(start.min(kinds.len()));
    let (added, suffix) = rest.split_at((end - start).min(rest.len()));
    !plain.contains(&Provenance::Added)
        && !added.contains(&Provenance::Plain)
        && !suffix.contains(&Provenance::Added)
}

/// Whether `marker` occurs at `pos` with provenance matching every segment.
fn marker_matches(kinds: &[Provenance], pos: usize, marker: &str) -> bool {
    kinds
        .get(pos..pos + marker.len())
        .is_some_and(|prefix| marker_prefix_matches(prefix, marker))
}

/// Whether the buffer suffix at `index` is a provenance-compatible prefix of
/// `marker`: a future chunk could still complete it as a control marker.
fn partial_marker_fits(kinds: &[Provenance], s: &str, index: usize, marker: &str) -> bool {
    let suffix = &s[index..];
    marker.starts_with(suffix) && marker_prefix_matches(&kinds[index..index + suffix.len()], marker)
}

/// Earliest provenance-matching marker starting at or before `max_start`,
/// preferring the longest marker at the same position. An occurrence whose
/// bytes do not fit the marker's plain and special segments is skipped so a
/// later spelling can still match.
fn find_marker_up_to<S: AsRef<str>>(
    s: &str,
    kinds: &[Provenance],
    markers: &[S],
    max_start: usize,
) -> Option<(usize, usize, usize)> {
    if markers.is_empty() || s.is_empty() {
        return None;
    }
    if markers
        .iter()
        .all(|m| m.as_ref().as_bytes().first() == Some(&b'<'))
    {
        let search_end = max_start.saturating_add(1).min(s.len());
        let sb = s.as_bytes();
        let mut from = 0usize;
        if markers.len() == 1 {
            let marker = markers[0].as_ref();
            let mb = marker.as_bytes();
            let next_byte = mb.get(1).copied();
            while let Some(pos) = simd::find_lt_with_next(sb, from, search_end, next_byte) {
                if sb[pos..].starts_with(mb) && marker_matches(kinds, pos, marker) {
                    return Some((pos, marker.len(), 0));
                }
                from = pos + 1;
            }
            return None;
        }
        let mut bits = [0u64; 4];
        let mut has_len1 = false;
        for m in markers {
            let mb = m.as_ref().as_bytes();
            if let Some(&b1) = mb.get(1) {
                bits[(b1 >> 6) as usize] |= 1u64 << (b1 & 63);
            } else {
                has_len1 = true;
            }
        }
        while let Some(pos) = simd::find_lt_with_mask(sb, from, search_end, &bits, has_len1) {
            let tail = &s[pos..];
            let mut best: Option<(usize, usize, usize)> = None;
            for (index, marker) in markers.iter().enumerate() {
                let marker = marker.as_ref();
                if best.is_some_and(|b| b.1 >= marker.len()) {
                    continue;
                }
                if tail.starts_with(marker) && marker_matches(kinds, pos, marker) {
                    best = Some((pos, marker.len(), index));
                }
            }
            if best.is_some() {
                return best;
            }
            from = pos + 1;
        }
        return None;
    }
    let mut best: Option<(usize, usize, usize)> = None;
    for (index, marker) in markers.iter().enumerate() {
        let marker = marker.as_ref();
        let cap = best.map_or(max_start, |b| b.0.min(max_start));
        let mut from = 0;
        while let Some(relative) = s[from..].find(marker) {
            let pos = from + relative;
            if pos > cap {
                break;
            }
            if marker_matches(kinds, pos, marker) {
                let candidate = (pos, marker.len(), index);
                best = match best {
                    Some(current) if current.0 < pos => Some(current),
                    Some(current) if current.0 == pos && current.1 >= marker.len() => Some(current),
                    _ => Some(candidate),
                };
                break;
            }
            from = pos + s[pos..].chars().next().map_or(1, char::len_utf8);
        }
    }
    best
}

/// Earliest provenance-matching marker, preferring the longest marker at the
/// same position. An occurrence whose bytes do not fit the marker's plain and
/// special segments is skipped so a later spelling can still match.
fn find_marker<S: AsRef<str>>(
    s: &str,
    kinds: &[Provenance],
    markers: &[S],
) -> Option<(usize, usize, usize)> {
    find_marker_up_to(s, kinds, markers, usize::MAX)
}

/// Longest suffix that could still become one of `markers` with a compatible
/// provenance.
fn safe_prefix_len<S: AsRef<str>>(s: &str, kinds: &[Provenance], markers: &[S]) -> usize {
    let max_len = markers.iter().map(|m| m.as_ref().len()).max().unwrap_or(0);
    if max_len == 0 || s.is_empty() {
        return s.len();
    }
    let mut start = s.len().saturating_sub(max_len);
    while start < s.len() && !s.is_char_boundary(start) {
        start += 1;
    }
    if markers
        .iter()
        .all(|m| m.as_ref().as_bytes().first() == Some(&b'<'))
    {
        let tail = &s[start..];
        let mut end = tail.len();
        while let Some(rel) = tail[..end].rfind('<') {
            let index = start + rel;
            if markers
                .iter()
                .any(|marker| partial_marker_fits(kinds, s, index, marker.as_ref()))
            {
                return index;
            }
            end = rel;
        }
        return s.len();
    }
    for (rel, _) in s[start..].char_indices().rev() {
        let index = start + rel;
        if markers
            .iter()
            .any(|marker| partial_marker_fits(kinds, s, index, marker.as_ref()))
        {
            return index;
        }
    }
    s.len()
}

/// Earliest marker in either list starting at or before `max_start`, plus
/// which list matched (`true` for `first`).
fn find_either_marker_up_to(
    s: &str,
    kinds: &[Provenance],
    first: &[&str],
    second: &[&str],
    max_start: usize,
) -> Option<(usize, usize, bool)> {
    if first.is_empty() {
        return find_marker_up_to(s, kinds, second, max_start)
            .map(|(pos, len, _)| (pos, len, false));
    }
    if second.is_empty() {
        return find_marker_up_to(s, kinds, first, max_start).map(|(pos, len, _)| (pos, len, true));
    }
    if first.iter().all(|m| m.as_bytes().first() == Some(&b'<'))
        && second.iter().all(|m| m.as_bytes().first() == Some(&b'<'))
    {
        let search_end = max_start.saturating_add(1).min(s.len());
        let sb = s.as_bytes();
        let mut bits = [0u64; 4];
        let mut has_len1 = false;
        for &m in first.iter().chain(second) {
            if let Some(&b1) = m.as_bytes().get(1) {
                bits[(b1 >> 6) as usize] |= 1u64 << (b1 & 63);
            } else {
                has_len1 = true;
            }
        }
        let mut from = 0usize;
        while let Some(pos) = simd::find_lt_with_mask(sb, from, search_end, &bits, has_len1) {
            let tail = &s[pos..];
            let mut best_first: Option<usize> = None;
            for &marker in first {
                if best_first.is_some_and(|len| len >= marker.len()) {
                    continue;
                }
                if tail.starts_with(marker) && marker_matches(kinds, pos, marker) {
                    best_first = Some(marker.len());
                }
            }
            if let Some(len) = best_first {
                return Some((pos, len, true));
            }
            let mut best_second: Option<usize> = None;
            for &marker in second {
                if best_second.is_some_and(|len| len >= marker.len()) {
                    continue;
                }
                if tail.starts_with(marker) && marker_matches(kinds, pos, marker) {
                    best_second = Some(marker.len());
                }
            }
            if let Some(len) = best_second {
                return Some((pos, len, false));
            }
            from = pos + 1;
        }
        return None;
    }
    let left = find_marker_up_to(s, kinds, first, max_start).map(|(pos, len, _)| (pos, len, true));
    let right = match left {
        Some((0, _, _)) => None,
        Some((lpos, _, _)) => find_marker_up_to(s, kinds, second, (lpos - 1).min(max_start))
            .map(|(pos, len, _)| (pos, len, false)),
        None => {
            find_marker_up_to(s, kinds, second, max_start).map(|(pos, len, _)| (pos, len, false))
        }
    };
    match (left, right) {
        (Some(left), Some(right)) => Some(if left.0 <= right.0 { left } else { right }),
        (left, right) => left.or(right),
    }
}

/// Earliest marker in either list, plus which list matched (`true` for
/// `first`).
fn find_either_marker(
    s: &str,
    kinds: &[Provenance],
    first: &[&str],
    second: &[&str],
) -> Option<(usize, usize, bool)> {
    find_either_marker_up_to(s, kinds, first, second, s.len())
}

/// `safe_prefix_len` over both marker lists. Taking the smaller hold point is
/// conservative: both lists are searched, so no partial marker is published.
fn safe_prefix_len_either(s: &str, kinds: &[Provenance], first: &[&str], second: &[&str]) -> usize {
    safe_prefix_len(s, kinds, first).min(safe_prefix_len(s, kinds, second))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProbeDecision {
    Keep,
    String,
    Buffered,
}

/// Decide whether the collected leading value bytes are already a string, are
/// a composite JSON value that must be canonicalised at close, or could still
/// become a JSON scalar. Only a composite/string-quoted start commits to typed
/// JSON early; a number/true/false/null probe stays held because plain text may
/// share its prefix.
fn probe_decision(probe: &str) -> ProbeDecision {
    let text = probe.trim_start();
    let Some(first) = text.chars().next() else {
        return ProbeDecision::Keep;
    };
    match first {
        // A composite or a quoted string can only be canonical JSON.
        '{' | '[' | '"' => return ProbeDecision::Buffered,
        // A digit or minus stays a number probe while the text is still a
        // valid number prefix.
        '-' | '0'..='9' => {
            return if json_number_prefix(text) {
                ProbeDecision::Keep
            } else {
                ProbeDecision::String
            };
        }
        _ => {}
    }
    // A scalar literal is stable only when it is exact. Trailing whitespace is
    // content, just as it is for a number: committing a string here and then
    // parsing it back as a boolean at close would retrofit the type after the
    // opening quote was published.
    for literal in ["true", "false", "null"] {
        if let Some(rest) = text.strip_prefix(literal) {
            return if rest.is_empty() {
                ProbeDecision::Keep
            } else {
                ProbeDecision::String
            };
        }
        if literal.starts_with(text) {
            return ProbeDecision::Keep;
        }
    }
    ProbeDecision::String
}

/// Whether `text` is a prefix of a JSON number. A valid complete number is a
/// prefix of itself; an incomplete exponent/sign/fraction is still possible.
fn json_number_prefix(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut index = 0;
    if bytes.get(index) == Some(&b'-') {
        index += 1;
    }
    if index == bytes.len() {
        return true;
    }
    match bytes[index] {
        b'0' => index += 1,
        b'1'..=b'9' => {
            while index < bytes.len() && bytes[index].is_ascii_digit() {
                index += 1;
            }
        }
        _ => return false,
    }
    if index == bytes.len() {
        return true;
    }
    if bytes[index] == b'.' {
        index += 1;
        if index == bytes.len() {
            return true;
        }
        if !bytes[index].is_ascii_digit() {
            return false;
        }
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            index += 1;
        }
        if index == bytes.len() {
            return true;
        }
    }
    if matches!(bytes[index], b'e' | b'E') {
        index += 1;
        if index == bytes.len() {
            return true;
        }
        if matches!(bytes[index], b'+' | b'-') {
            index += 1;
        }
        if index == bytes.len() {
            return true;
        }
        if !bytes[index].is_ascii_digit() {
            return false;
        }
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            index += 1;
        }
        return index == bytes.len();
    }
    false
}

/// Index of the first `>` outside a quoted attribute value within the first
/// `max_bytes` bytes of `s`.
fn find_tag_end_up_to(s: &str, max_bytes: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    let limit = bytes.len().min(max_bytes);
    let mut quote = 0u8;
    for (i, &b) in bytes[..limit].iter().enumerate() {
        if tag_byte_closes(&mut quote, b) {
            return Some(i);
        }
    }
    None
}

/// Index of the first `>` outside a quoted attribute value.
fn find_tag_end(s: &str) -> Option<usize> {
    find_tag_end_up_to(s, s.len())
}

fn tag_end_predicate() -> impl FnMut(char) -> bool {
    let mut quote = 0;
    move |ch| ch.is_ascii() && tag_byte_closes(&mut quote, ch as u8)
}

fn tag_byte_closes(quote: &mut u8, byte: u8) -> bool {
    if *quote != 0 {
        if *quote == byte {
            *quote = 0;
        }
    } else if matches!(byte, b'"' | b'\'') {
        *quote = byte;
    } else {
        return byte == b'>';
    }
    false
}

struct Attrs {
    name: Option<String>,
    name_count: usize,
    string: Option<bool>,
}

fn parse_attrs(mut s: &str) -> Option<Attrs> {
    let mut attrs = Attrs {
        name: None,
        name_count: 0,
        string: None,
    };
    loop {
        s = s.trim_start();
        if s.is_empty() {
            return Some(attrs);
        }
        let (key, value, rest) = dsml_candidates::attribute(s)?;
        match key {
            "name" => {
                attrs.name_count += 1;
                attrs.name = Some(value.to_owned());
            }
            "string" => attrs.string = Some(value == "true"),
            _ => {}
        }
        s = rest;
    }
}

/// Parse the leading `name`/`string` attributes of a DSML tag that never got
/// its `>`. The returned offset is where the value starts, so an agent writing
/// `<parameter name="p"VALUE</parameter>` keeps VALUE as the argument instead
/// of failing the whole call. Only the two structural keys are consumed; any
/// other bytes are the value, which is why an unknown attribute cannot turn
/// arbitrary JSON into control syntax.
fn parse_open_prefix(s: &str) -> Option<(Attrs, usize)> {
    let mut attrs = Attrs {
        name: None,
        name_count: 0,
        string: None,
    };
    let mut pos = 0usize;
    loop {
        let rest = &s[pos..];
        let trimmed = rest.trim_start();
        pos += rest.len() - trimmed.len();
        let rest = &s[pos..];
        if rest.is_empty() {
            break;
        }
        let key = if rest.starts_with("name") && rest[4..].trim_start().starts_with('=') {
            "name"
        } else if rest.starts_with("string") && rest[6..].trim_start().starts_with('=') {
            "string"
        } else {
            break;
        };
        let after_key = &rest[key.len()..];
        let after_key_trim = after_key.trim_start();
        let key_ws = after_key.len() - after_key_trim.len();
        let after_eq = after_key_trim.strip_prefix('=')?;
        let after_eq_trim = after_eq.trim_start();
        let eq_ws = after_eq.len() - after_eq_trim.len();
        let (value, used) = if let Some(stripped) = after_eq_trim.strip_prefix('"') {
            let end = stripped.find('"')?;
            (&stripped[..end], end + 2)
        } else if let Some(stripped) = after_eq_trim.strip_prefix('\'') {
            let end = stripped.find('\'')?;
            (&stripped[..end], end + 2)
        } else {
            let end = after_eq_trim
                .find(char::is_whitespace)
                .unwrap_or(after_eq_trim.len());
            (&after_eq_trim[..end], end)
        };
        match key {
            "name" => {
                attrs.name_count += 1;
                attrs.name = Some(value.to_owned());
            }
            "string" => attrs.string = Some(value == "true"),
            _ => unreachable!("only the two structural keys are matched"),
        }
        pos += key.len() + key_ws + 1 + eq_ws + used;
    }
    (pos > 0).then_some((attrs, pos))
}

/// The schema-free conversion every family used before schema guidance: a
/// whole JSON value keeps its type; text that only looks like JSON is the
/// model's malformed argument text; anything else is the literal string.
fn typed_value(text: &str) -> Result<Value, ()> {
    match serde_json::from_str::<Value>(text) {
        Ok(value) => Ok(value),
        Err(_) if json_shaped(text.trim()) => Err(()),
        Err(_) => Ok(Value::String(text.to_owned())),
    }
}

/// Decode a DSML value that must be exactly one JSON value, the way the
/// official DSML parser does: inside a one-element array, so the value may
/// nest at most 126 levels below it and nesting of 127 or more is not a value
/// (official #364, `helios/src/output/dsml.rs:56-60`, serde_json's 128-level
/// recursion bound). The other families keep serde_json's own bound.
fn dsml_json_value(text: &str) -> Option<Value> {
    let [value] = serde_json::from_str::<[Value; 1]>(&format!("[{text}]")).ok()?;
    Some(value)
}

/// A signed or unsigned 64-bit integer written as text. `+1` is accepted by
/// Rust's integer parser but is not JSON; the schema conversion still takes it
/// because the model wrote a number, not because the text is valid JSON.
fn json_integer(raw: &str) -> Option<Value> {
    let text = raw.trim();
    text.parse::<i64>()
        .ok()
        .map(Value::from)
        .or_else(|| text.parse::<u64>().ok().map(Value::from))
}

/// A finite `f64` written as text, e.g. `1.5`, `1.`, or `.5`. Non-finite
/// values are not JSON numbers, so `Number::from_f64` rejects them and the
/// caller keeps looking.
fn json_real(raw: &str) -> Option<Value> {
    let value = raw.trim().parse::<f64>().ok()?;
    serde_json::Number::from_f64(value).map(Value::Number)
}

/// The boolean spellings the reference wire accepts: JSON's own `true` and
/// `false`, the model's case variants, and `1`/`0`.
fn json_boolean(raw: &str) -> Option<Value> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" => Some(Value::Bool(true)),
        "false" | "0" => Some(Value::Bool(false)),
        _ => None,
    }
}

/// The JSON types one parameter schema admits, as one bit per type.
///
/// A request's `parameters` tree is JSON Schema; the wire is text. The model
/// may write `True`, `1`, `null`, or a whole object for the same declared
/// property. This set is the compiled answer to "which JSON types may this
/// value have", including `enum` alternatives and `anyOf`/`oneOf`/`allOf`
/// branches. Conversion then tries those types in one fixed order, so the
/// streamed and buffered forms cannot disagree about the JSON type.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SchemaTypes(u8);

impl SchemaTypes {
    const NULL: Self = Self(1 << 0);
    const INTEGER: Self = Self(1 << 1);
    const NUMBER: Self = Self(1 << 2);
    const BOOLEAN: Self = Self(1 << 3);
    const OBJECT: Self = Self(1 << 4);
    const ARRAY: Self = Self(1 << 5);
    const STRING: Self = Self(1 << 6);

    fn has(self, kind: Self) -> bool {
        self.0 & kind.0 != 0
    }

    fn add_name(&mut self, name: &str) {
        let bit = match name {
            "null" => Self::NULL,
            "integer" => Self::INTEGER,
            "number" => Self::NUMBER,
            "boolean" => Self::BOOLEAN,
            "object" => Self::OBJECT,
            "array" => Self::ARRAY,
            "string" => Self::STRING,
            // A name this layer does not know selects nothing, but it still
            // makes `enum` relevant: the node declared a type position.
            _ => return,
        };
        self.0 |= bit.0;
    }

    /// Add the type of one JSON `enum` alternative.
    fn add_json(&mut self, value: &Value) {
        let bit = match value {
            Value::Null => Self::NULL,
            Value::Bool(_) => Self::BOOLEAN,
            Value::Number(number) if number.is_i64() || number.is_u64() => Self::INTEGER,
            Value::Number(_) => Self::NUMBER,
            Value::String(_) => Self::STRING,
            Value::Array(_) => Self::ARRAY,
            Value::Object(_) => Self::OBJECT,
        };
        self.0 |= bit.0;
    }

    /// Collect one schema node. `enum` contributes only when this node
    /// declares a `type`; an untyped property stays on the historical
    /// typed-value path. `anyOf`/`oneOf`/`allOf` branches recurse.
    fn add_node(&mut self, node: &Value) {
        let mut declared = false;
        match node.get("type") {
            Some(Value::String(name)) => {
                self.add_name(name);
                declared = true;
            }
            Some(Value::Array(names)) => {
                for name in names {
                    if let Some(name) = name.as_str() {
                        self.add_name(name);
                        declared = true;
                    }
                }
            }
            _ => {}
        }
        if declared {
            if let Some(choices) = node.get("enum").and_then(Value::as_array) {
                for choice in choices {
                    self.add_json(choice);
                }
            }
        }
        for key in ["anyOf", "oneOf", "allOf"] {
            if let Some(branches) = node.get(key).and_then(Value::as_array) {
                for branch in branches {
                    self.add_node(branch);
                }
            }
        }
    }

    /// Whether a non-string scalar can still win at the parameter close, so
    /// the value must not be published as a string while it streams: the
    /// close could only accept the conversion by contradicting a quote the
    /// client already has.
    fn needs_close_buffer(self) -> bool {
        self.has(Self::NULL)
            || self.has(Self::INTEGER)
            || self.has(Self::NUMBER)
            || self.has(Self::BOOLEAN)
    }

    /// Convert the model's raw text into the JSON value the schema selects.
    /// Each type is a textual fallback, never a validation error: the order is
    /// null, integer, number, boolean, object, array, string, then the parsed
    /// value, then the literal text. Object/array accept any parsed JSON
    /// value, as the wire-compatible behaviour has always done.
    fn decode(self, raw: &str) -> Value {
        self.decode_if_not_literal_string(raw)
            .unwrap_or_else(|| Value::String(raw.to_owned()))
    }

    /// Same conversion as [`Self::decode`], returning `None` whenever the result
    /// would be `Value::String(raw.to_owned())`. Lets in-place coercion leave an
    /// already-owned `Value::String` untouched without allocating or parsing.
    fn decode_if_not_literal_string(self, raw: &str) -> Option<Value> {
        if self.has(Self::NULL) && raw.eq_ignore_ascii_case("null") {
            return Some(Value::Null);
        }
        if self.has(Self::INTEGER) {
            if let Some(value) = json_integer(raw) {
                return Some(value);
            }
        }
        fn parse_once<'a>(slot: &'a mut Option<Option<Value>>, raw: &str) -> &'a mut Option<Value> {
            slot.get_or_insert_with(|| serde_json::from_str::<Value>(raw).ok())
        }
        let mut parsed: Option<Option<Value>> = None;
        if self.has(Self::NUMBER) {
            let trimmed_first = raw
                .trim_start_matches([' ', '\t', '\r', '\n'])
                .as_bytes()
                .first()
                .copied();
            if matches!(trimmed_first, Some(b'-' | b'0'..=b'9')) {
                let slot = parse_once(&mut parsed, raw);
                if slot.as_ref().is_some_and(Value::is_number) {
                    return slot.take();
                }
            }
            if let Some(value) = json_integer(raw).or_else(|| json_real(raw)) {
                return Some(value);
            }
        }
        if self.has(Self::BOOLEAN) {
            if let Some(value) = json_boolean(raw) {
                return Some(value);
            }
        }
        if self.has(Self::OBJECT) || self.has(Self::ARRAY) {
            if let Some(value) = parse_once(&mut parsed, raw).take() {
                return Some(value);
            }
        }
        if self.has(Self::STRING) {
            return None;
        }
        parse_once(&mut parsed, raw).take()
    }
}

/// One parameter's schema node. Conversion recurses through declared object
/// properties and array items, so a `null` under `"type":"string"` becomes the
/// JSON string `"null"` at any depth.
struct ParameterSchema<'a> {
    node: &'a Value,
}

impl<'a> ParameterSchema<'a> {
    fn types(&self) -> SchemaTypes {
        let mut types = SchemaTypes::default();
        types.add_node(self.node);
        types
    }

    fn needs_close_buffer(&self) -> bool {
        self.types().needs_close_buffer()
    }

    fn coerce(&self, raw: &str) -> Value {
        let mut value = self.types().decode(raw);
        self.coerce_children(&mut value);
        value
    }

    fn coerce_children(&self, value: &mut Value) {
        if let Value::Object(fields) = value {
            if let Some(properties) = self.node.get("properties").and_then(Value::as_object) {
                for (key, field) in fields.iter_mut() {
                    let Some(node) = properties.get(key) else {
                        continue;
                    };
                    let child = ParameterSchema { node };
                    let child_types = child.types();
                    child.coerce_in_place(field, child_types);
                }
            }
        } else if let Value::Array(items) = value {
            if let Some(node) = self.node.get("items").filter(|node| node.is_object()) {
                let child = ParameterSchema { node };
                let child_types = child.types();
                for item in items.iter_mut() {
                    child.coerce_in_place(item, child_types);
                }
            }
        }
    }

    /// Coerce an already-parsed nested JSON value in place, matching
    /// `self.coerce(&value_text_for_schema(field))` without cloning strings or
    /// re-serializing and re-parsing nested objects/arrays.
    fn coerce_in_place(&self, field: &mut Value, types: SchemaTypes) {
        match field {
            Value::String(text) => {
                if types.0 == SchemaTypes::STRING.0 {
                    return;
                }
                if let Some(mut next) = types.decode_if_not_literal_string(text) {
                    self.coerce_children(&mut next);
                    *field = next;
                }
            }
            Value::Object(_) | Value::Array(_) => {
                if !types.has(SchemaTypes::OBJECT)
                    && !types.has(SchemaTypes::ARRAY)
                    && types.has(SchemaTypes::STRING)
                {
                    *field = Value::String(field.to_string());
                } else {
                    self.coerce_children(field);
                }
            }
            Value::Null => {
                if !types.has(SchemaTypes::NULL)
                    && !types.has(SchemaTypes::OBJECT)
                    && !types.has(SchemaTypes::ARRAY)
                    && types.has(SchemaTypes::STRING)
                {
                    *field = Value::String("null".to_owned());
                }
            }
            Value::Bool(b) => {
                if !types.has(SchemaTypes::BOOLEAN)
                    && !types.has(SchemaTypes::OBJECT)
                    && !types.has(SchemaTypes::ARRAY)
                    && types.has(SchemaTypes::STRING)
                {
                    *field = Value::String(if *b { "true" } else { "false" }.to_owned());
                }
            }
            Value::Number(n) => {
                if types.has(SchemaTypes::NUMBER)
                    || (types.has(SchemaTypes::INTEGER) && (n.is_i64() || n.is_u64()))
                {
                    return;
                }
                let text = n.to_string();
                let mut next = types.decode(&text);
                self.coerce_children(&mut next);
                *field = next;
            }
        }
    }
}

/// Whether the text announces a JSON value. This is not a validity test:
/// `{` alone is JSON-shaped, which is what makes a failed parse the model's
/// malformed argument text instead of ordinary prose.
fn json_shaped(text: &str) -> bool {
    text.starts_with('{')
        || text.starts_with('[')
        || text.starts_with('"')
        || matches!(text, "true" | "false" | "null")
        || json_number(text)
}

/// The JSON number grammar: `-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?`.
/// Written separately from `serde_json` because the malformed-text classifier
/// must call an out-of-range literal such as `1e999` JSON-shaped even though
/// serde_json cannot represent it.
fn json_number(text: &str) -> bool {
    let mut chars = text.chars().peekable();
    if chars.peek() == Some(&'-') {
        chars.next();
    }
    match chars.next() {
        Some('0') => {}
        Some('1'..='9') => {
            while matches!(chars.peek(), Some('0'..='9')) {
                chars.next();
            }
        }
        _ => return false,
    }
    if chars.peek() == Some(&'.') {
        chars.next();
        if !matches!(chars.peek(), Some('0'..='9')) {
            return false;
        }
        while matches!(chars.peek(), Some('0'..='9')) {
            chars.next();
        }
    }
    if matches!(chars.peek(), Some('e' | 'E')) {
        chars.next();
        if matches!(chars.peek(), Some('+' | '-')) {
            chars.next();
        }
        if !matches!(chars.peek(), Some('0'..='9')) {
            return false;
        }
        while matches!(chars.peek(), Some('0'..='9')) {
            chars.next();
        }
    }
    chars.next().is_none()
}

#[cfg(test)]
#[rustfmt::skip]
mod tests;

#[cfg(test)]
mod fast_path_tests {
    use super::*;

    fn dsml_format(sep: &str) -> NativeToolFormat {
        NativeToolFormat::Dsml {
            tag_separator: sep.to_owned(),
        }
    }

    #[test]
    fn dsml_held_parameter_header_keeps_quoted_and_recovery_closes_distinct() {
        let mut parser = NativeParser::new(ParserConfig::new(dsml_format(" ")));
        parser
            .feed("<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter")
            .unwrap();
        // The first `>` is quoted. The opening tag has no `>` of its own,
        // so only the provenance-matched parameter close can end the header.
        for piece in [" name=\"p", ">q\"", " string=\"true\"", "value</"] {
            assert!(parser.feed_kind(piece, false).unwrap().is_empty());
        }
        assert!(parser.feed_kind("｜DSML｜", true).unwrap().is_empty());
        parser.feed_kind(" parameter>", false).unwrap();
        parser.feed("</｜DSML｜ invoke></｜DSML｜ calls>").unwrap();
        let out = parser.finish().unwrap();
        assert_eq!(out.calls[0].arguments, r#"{"p>q": "value"}"#);
    }

    #[test]
    fn dsml_short_publication_keeps_pending_body_and_scalar_boundaries() {
        let mut parser = NativeParser::new(ParserConfig::new(dsml_format(" ")));
        let opener = "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\">\
                      <｜DSML｜ parameter name=\"cmd\" string=\"true\">";
        // A non-coalesced feed holds a partial body. The next short feed
        // must include it, not bypass it on the strength of its own length.
        parser.feed(&format!("{opener}held")).unwrap();
        let fragments = |events: Vec<NativeEvent>| {
            events
                .into_iter()
                .map(|event| match event {
                    NativeEvent::ToolArguments { delta, .. } => delta,
                    other => panic!("unexpected {other:?}"),
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(
            fragments(parser.feed_coalesced("\né").unwrap()),
            ["held\\né"]
        );
        let at_cap = "é".repeat(STRING_FRAGMENT_CHARS / 2);
        assert_eq!(fragments(parser.feed_coalesced(&at_cap).unwrap()), [at_cap]);
        let over = "🙂".repeat(STRING_FRAGMENT_CHARS + 1);
        assert_eq!(
            fragments(parser.feed_coalesced(&over).unwrap()),
            ["🙂".repeat(STRING_FRAGMENT_CHARS), "🙂".into()]
        );
    }

    #[test]
    fn dsml_argument_events_preserve_escaped_keys_and_typed_value_boundaries() {
        let mut parser = NativeParser::new(ParserConfig::new(dsml_format(" ")));
        let events = parser
            .feed_coalesced(
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\">\
                 <｜DSML｜ parameter name='a\"\\é' string=\"true\">x</｜DSML｜ parameter>\
                 <｜DSML｜ parameter name=\"n\" string=\"false\">[1, 2]</｜DSML｜ parameter>\
                 </｜DSML｜ invoke></｜DSML｜ calls>",
            )
            .unwrap();
        let deltas: Vec<_> = events
            .iter()
            .filter_map(|event| match event {
                NativeEvent::ToolArguments { index: 0, delta } => Some(delta.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            deltas,
            [
                "{",
                "\"a\\\"\\\\é\": ",
                "\"",
                "x",
                "\"",
                ", \"n\": ",
                "[1,2]",
                "}"
            ]
        );
        assert_eq!(parser.finish().unwrap().calls[0].arguments, deltas.concat());
    }

    #[test]
    fn recycled_dsml_publication_keeps_fragments_and_pending_bytes_separate() {
        let mut parser = NativeParser::new(ParserConfig::new(dsml_format(" ")));
        let mut events = parser
            .feed_coalesced(
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\">\
             <｜DSML｜ parameter name=\"cmd\" string=\"true\">abcdefgh",
            )
            .unwrap();
        let Some(NativeEvent::ToolArguments { delta, .. }) = events.last() else {
            panic!("missing first string fragment");
        };
        let storage = delta.as_ptr();
        parser.recycle_publication(&mut events);
        assert!(events.is_empty());
        parser.feed_coalesced_into("\"\n", &mut events).unwrap();
        let [NativeEvent::ToolArguments { delta, .. }] = events.as_slice() else {
            panic!("expected one escaped string fragment");
        };
        assert_eq!(delta, "\\\"\\n");
        assert_eq!(delta.as_ptr(), storage);
        parser.recycle_publication(&mut events);
        // A non-coalesced feed now uses the body as a real (nonempty)
        // partial fragment. Recycling must never overwrite such text.
        parser.feed("held").unwrap();
        parser.feed_coalesced_into("é", &mut events).unwrap();
        assert!(
            matches!(&events[..], [NativeEvent::ToolArguments { delta, .. }] if delta == "heldé")
        );
        parser.recycle_publication(&mut events);
        parser
            .feed_coalesced_into(
                "</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
                &mut events,
            )
            .unwrap();
        assert_eq!(
            parser.finish().unwrap().calls[0].arguments,
            "{\"cmd\": \"abcdefgh\\\"\\nheldé\"}"
        );
    }

    #[test]
    fn escape_json_string_body_matches_serde_json_across_ascii_and_unicode() {
        for b in 0u8..=0x7f {
            let s = (b as char).to_string();
            let quoted = serde_json::to_string(&s).unwrap();
            let want = &quoted[1..quoted.len() - 1];
            assert_eq!(escape_json_string_body(&s), want, "byte {b:#04x}");
            assert_eq!(json_string_body_len(&s), want.len(), "len byte {b:#04x}");
        }
        let mixed = "line1\n\t\"quote\"\\slash\x00\x08\x0c\x1f｜DSML｜\u{2028}\u{2029}🦀";
        let quoted = serde_json::to_string(mixed).unwrap();
        let want = &quoted[1..quoted.len() - 1];
        assert_eq!(escape_json_string_body(mixed), want);
        assert_eq!(json_string_body_len(mixed), want.len());
    }

    #[test]
    fn parse_native_matches_streaming_feed_including_bounds() {
        let mut text = String::from("<think>plan <x> & \"y\"</think>\n\nHello <world>!\n");
        text.push_str("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n");
        text.push_str("<｜DSML｜ parameter name=\"code\" string=\"true\">");
        for i in 0..80 {
            text.push_str(&format!("if a < b && c != \"{i}\" {{ ok(); }}\n"));
        }
        text.push_str("</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>");

        let make_cfg = |limit: Option<usize>| {
            let mut cfg = ParserConfig::new(dsml_format(" "));
            cfg.declared_tools = Some(vec!["lookup".to_owned()]);
            cfg.max_call_bytes = limit;
            cfg
        };

        let buffered = parse_native(make_cfg(None), &text).unwrap();
        let mut streamed = NativeParser::new(make_cfg(None));
        let mut events = Vec::new();
        for ch in text.chars() {
            let mut buf = [0u8; 4];
            events.extend(streamed.feed(ch.encode_utf8(&mut buf)).unwrap());
        }
        let (tail, streamed_out) = streamed.finish_with_events().unwrap();
        events.extend(tail);
        assert_eq!(buffered, streamed_out);
        assert!(!events.is_empty());

        let buf_err = parse_native(make_cfg(Some(128)), &text).unwrap_err();
        let mut p = NativeParser::new(make_cfg(Some(128)));
        let stream_err = p.feed(&text).unwrap_err();
        assert_eq!(buf_err, stream_err);
    }

    #[test]
    fn find_marker_and_safe_prefix_len_handle_lt_runs_and_provenance() {
        let mut s = "x < y < z ".repeat(30);
        s.push_str("<｜DSML｜ calls>");
        let kinds = vec![Provenance::Either; s.len()];
        let hit = find_marker(&s, &kinds, DSML_TEXT_MARKERS).unwrap();
        assert_eq!(hit.0, 300);
        assert_eq!(hit.1, "<｜DSML｜ calls>".len());

        let fake = "<｜DSML｜ calls> plain ";
        let real = "<｜DSML｜ calls>";
        let combined = format!("{fake}{real}");
        let mut prov = vec![Provenance::Plain; combined.len()];
        let dsml_at = fake.len() + 1;
        for slot in &mut prov[dsml_at..dsml_at + DSML_TOKEN.len()] {
            *slot = Provenance::Added;
        }
        let hit = find_marker(&combined, &prov, DSML_TEXT_MARKERS).unwrap();
        assert_eq!(hit.0, fake.len());

        let tail = format!("{}<<｜DSML", "abc < def ".repeat(40));
        let kinds = vec![Provenance::Either; tail.len()];
        let safe = safe_prefix_len(&tail, &kinds, DSML_TEXT_MARKERS);
        assert_eq!(&tail[safe..], "<｜DSML");
    }

    #[test]
    fn marker_provenance_checks_every_scalar_of_partial_and_complete_tags() {
        use Provenance::{Added, Either, Plain};
        for (marker, special) in [
            ("<tool_call>", 0..0),
            ("<think>", 0..7),
            ("</think>", 0..8),
            ("<｜DSML｜ invoke", 1..1 + DSML_TOKEN.len()),
            ("</｜DSML｜ parameter>", 2..2 + DSML_TOKEN.len()),
        ] {
            for (at, ch) in marker.char_indices() {
                for kind in [Plain, Added, Either] {
                    let mut kinds = vec![Either; marker.len()];
                    kinds[at..at + ch.len_utf8()].fill(kind);
                    let fits = kind == Either || (kind == Added) == special.contains(&at);
                    assert_eq!(marker_matches(&kinds, 0, marker), fits, "{marker}@{at}");
                    for (end, _) in marker.char_indices() {
                        assert_eq!(
                            partial_marker_fits(&kinds[..end], &marker[..end], 0, marker),
                            end <= at || fits,
                            "{marker}@{at} prefix={end}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn buf_cursor_and_single_pass_markers_match_streaming_on_large_payloads() {
        // Large DSML call (> 4 KiB to exercise BufCursor compaction, single-pass
        // find_either_marker, and bounded find_marker_up_to in step_dsml_invoke).
        let mut dsml = String::from("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"batch\">\n");
        for i in 0..160usize {
            dsml.push_str(&format!(
                "<｜DSML｜ parameter name=\"k{i}\" string=\"true\">seg {i}: a < b && c > d \"q\"</｜DSML｜ parameter>\n"
            ));
        }
        dsml.push_str("</｜DSML｜ invoke>\n</｜DSML｜ calls>");
        assert!(dsml.len() > 8192);

        let mut cfg = ParserConfig::new(dsml_format(" "));
        cfg.declared_tools = Some(vec!["batch".to_owned()]);
        let whole = parse_native(cfg.clone(), &dsml).expect("whole dsml");
        let mut streamed = NativeParser::new(cfg);
        let mut idx = 0usize;
        while idx < dsml.len() {
            let mut end = (idx + 7).min(dsml.len());
            while end < dsml.len() && !dsml.is_char_boundary(end) {
                end += 1;
            }
            streamed.feed(&dsml[idx..end]).expect("chunk dsml");
            idx = end;
        }
        let chunked = streamed.finish().expect("finish dsml");
        assert_eq!(whole, chunked);

        // Large QwenCoder call (> 4 KiB) verifying BufCursor parity.
        let mut qwen = String::from("<tool_call>\n<function=lookup>\n");
        for i in 0..160usize {
            qwen.push_str(&format!(
                "<parameter=p{i}>val_{i}_0123456789_abcdefghij</parameter>\n"
            ));
        }
        qwen.push_str("</function>\n</tool_call>");
        assert!(qwen.len() > 8192);

        let mut qcfg = ParserConfig::new(NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec!["<tool_call>".to_owned()],
        });
        qcfg.declared_tools = Some(vec!["lookup".to_owned()]);
        let q_whole = parse_native(qcfg.clone(), &qwen).expect("whole qwen");
        let mut q_streamed = NativeParser::new(qcfg);
        for chunk in qwen.as_bytes().chunks(11) {
            q_streamed
                .feed(std::str::from_utf8(chunk).expect("ascii"))
                .expect("chunk qwen");
        }
        assert_eq!(q_whole, q_streamed.finish().expect("finish qwen"));
    }

    #[test]
    fn find_either_marker_and_find_marker_up_to_preserve_tie_breaking_and_bounds() {
        let s = "012<ab>78<abc>def";
        let kinds = vec![Provenance::Either; s.len()];
        // Exact tie at offset 3: `first` wins (`left.0 <= right.0`), choosing longest in `first`.
        assert_eq!(
            find_either_marker(s, &kinds, &["<a", "<ab>"], &["<ab>"]),
            Some((3, 4, true))
        );
        // `second` earlier than `first`: `second` wins.
        assert_eq!(
            find_either_marker(s, &kinds, &["<abc>"], &["<ab>"]),
            Some((3, 4, false))
        );
        // Empty lists.
        assert_eq!(
            find_either_marker(s, &kinds, &[], &["<abc>"]),
            Some((9, 5, false))
        );
        assert_eq!(
            find_either_marker(s, &kinds, &["<abc>"], &[]),
            Some((9, 5, true))
        );
        // Bounded search: exact max_start boundary includes 9, excludes at 8.
        assert_eq!(find_marker_up_to(s, &kinds, &["<abc>"], 8), None);
        assert_eq!(find_marker_up_to(s, &kinds, &["<abc>"], 9), Some((9, 5, 0)));
        // Non-'<' fallback respects tie-breaking and earliest match.
        let plain = "xx alphabet beta";
        let pkinds = vec![Provenance::Either; plain.len()];
        assert_eq!(
            find_either_marker(plain, &pkinds, &["alpha", "alphabet"], &["alpha"]),
            Some((3, 8, true))
        );
        assert_eq!(
            find_either_marker(plain, &pkinds, &["beta"], &["alpha"]),
            Some((3, 5, false))
        );
        assert_eq!(find_marker_up_to(plain, &pkinds, &["beta"], 11), None);
        assert_eq!(
            find_marker_up_to(plain, &pkinds, &["beta"], 12),
            Some((12, 4, 0))
        );
    }

    #[test]
    fn lazy_decode_and_in_place_coerce_match_reference_across_edge_cases() {
        fn ref_decode(types: SchemaTypes, raw: &str) -> Value {
            let parsed = serde_json::from_str::<Value>(raw).ok();
            if types.has(SchemaTypes::NULL) && raw.eq_ignore_ascii_case("null") {
                return Value::Null;
            }
            if types.has(SchemaTypes::INTEGER) {
                if let Some(value) = json_integer(raw) {
                    return value;
                }
            }
            if types.has(SchemaTypes::NUMBER) {
                if let Some(value) = parsed
                    .as_ref()
                    .filter(|value| value.is_number())
                    .cloned()
                    .or_else(|| json_integer(raw))
                    .or_else(|| json_real(raw))
                {
                    return value;
                }
            }
            if types.has(SchemaTypes::BOOLEAN) {
                if let Some(value) = json_boolean(raw) {
                    return value;
                }
            }
            if types.has(SchemaTypes::OBJECT) || types.has(SchemaTypes::ARRAY) {
                if let Some(value) = parsed.clone() {
                    return value;
                }
            }
            if types.has(SchemaTypes::STRING) {
                return Value::String(raw.to_owned());
            }
            parsed.unwrap_or_else(|| Value::String(raw.to_owned()))
        }

        fn ref_coerce(node: &Value, raw: &str) -> Value {
            let ps = ParameterSchema { node };
            let mut value = ref_decode(ps.types(), raw);
            if let Value::Object(fields) = &mut value {
                if let Some(properties) = node.get("properties").and_then(Value::as_object) {
                    for (key, field) in fields.iter_mut() {
                        let Some(child) = properties.get(key) else {
                            continue;
                        };
                        let text = match &*field {
                            Value::String(s) => s.clone(),
                            other => other.to_string(),
                        };
                        *field = ref_coerce(child, &text);
                    }
                }
            } else if let Value::Array(items) = &mut value {
                if let Some(child) = node.get("items").filter(|n| n.is_object()) {
                    for item in items.iter_mut() {
                        let text = match &*item {
                            Value::String(s) => s.clone(),
                            other => other.to_string(),
                        };
                        *item = ref_coerce(child, &text);
                    }
                }
            }
            value
        }

        let schemas = [
            serde_json::json!({"type": "string"}),
            serde_json::json!({"type": "integer"}),
            serde_json::json!({"type": "number"}),
            serde_json::json!({"type": "boolean"}),
            serde_json::json!({"type": "null"}),
            serde_json::json!({"type": ["null", "string"]}),
            serde_json::json!({"type": ["integer", "string"]}),
            serde_json::json!({"type": ["number", "string"]}),
            serde_json::json!({"type": ["boolean", "string"]}),
            serde_json::json!({"type": ["object", "string"]}),
            serde_json::json!({}),
        ];
        let inputs = [
            "null",
            "NULL",
            "true",
            "FALSE",
            "0",
            "1",
            "-42",
            " 3.25 ",
            "1.5",
            "18446744073709551615",
            "{\"k\":\"v\",\"n\":1}",
            "[1,2,3]",
            "plain text",
            "1e999",
        ];
        for schema in &schemas {
            let ps = ParameterSchema { node: schema };
            for raw in inputs {
                assert_eq!(
                    ps.coerce(raw),
                    ref_coerce(schema, raw),
                    "schema={schema} raw={raw:?}"
                );
            }
        }

        let nested_schema = serde_json::json!({
            "type": "object",
            "properties": {
                "str_from_null": {"type": "string"},
                "str_from_bool": {"type": "string"},
                "str_from_num": {"type": "string"},
                "str_from_obj": {"type": "string"},
                "str_from_arr": {"type": "string"},
                "bool_from_one": {"type": "boolean"},
                "bool_from_zero": {"type": "boolean"},
                "int_from_float": {"type": ["integer", "string"]},
                "null_or_str_null": {"type": ["null", "string"]},
                "null_or_str_text": {"type": ["null", "string"]},
                "untyped": {},
                "deep": {
                    "type": "object",
                    "properties": {
                        "items": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "tag": {"type": "string"},
                                    "flag": {"type": "boolean"},
                                    "count": {"type": "integer"},
                                    "weight": {"type": "number"}
                                }
                            }
                        }
                    }
                }
            }
        });
        let raw_nested = serde_json::json!({
            "str_from_null": null,
            "str_from_bool": true,
            "str_from_num": 42,
            "str_from_obj": {"a": 1},
            "str_from_arr": [1, 2],
            "bool_from_one": 1,
            "bool_from_zero": 0,
            "int_from_float": 1.5,
            "null_or_str_null": "null",
            "null_or_str_text": "keep",
            "untyped": {"x": null},
            "deep": {
                "items": [
                    {"tag": null, "flag": 1, "count": "7", "weight": 0.5},
                    {"tag": "ok", "flag": false, "count": 9, "weight": "2.25"}
                ]
            }
        })
        .to_string();
        assert_eq!(
            ParameterSchema {
                node: &nested_schema
            }
            .coerce(&raw_nested),
            ref_coerce(&nested_schema, &raw_nested)
        );
    }

    #[test]
    fn mask_arguments_len_matches_dsml_and_compact_serializers_for_all_value_kinds() {
        let mut real = Map::new();
        let dsml = NativeToolFormat::Dsml {
            tag_separator: " ".into(),
        };
        let qwen = NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: Vec::new(),
        };
        assert_eq!(
            mask_arguments_len(&dsml, &real),
            dsml_arguments(&real, 0).len()
        );
        assert_eq!(
            mask_arguments_len(&qwen, &real),
            serde_json::to_string(&real).unwrap().len()
        );

        let entries: [(&str, Value); 8] = [
            ("plain", Value::String("hello world".into())),
            (
                "esc\"key\\k\n",
                Value::String("a\"b\\c\n\t\r\x08\x0c\x01日本語".into()),
            ),
            ("n", Value::Null),
            ("t", Value::Bool(true)),
            ("f", Value::Bool(false)),
            ("num", serde_json::json!(-42.5)),
            ("arr", serde_json::json!([1, "two", {"k": true}, null])),
            ("obj", serde_json::json!({"nested": [10, 20], "s": "x\"y"})),
        ];
        let mut mask_map = Map::new();
        for (k, v) in entries {
            mask_map.insert(
                k.to_owned(),
                Value::Number((json_value_len(&v) as u64).into()),
            );
            real.insert(k.to_owned(), v);
            assert_eq!(
                mask_arguments_len(&dsml, &mask_map),
                dsml_arguments(&real, 0).len(),
                "DSML length mismatch after key {k:?}"
            );
            assert_eq!(
                mask_arguments_len(&qwen, &mask_map),
                serde_json::to_string(&real).unwrap().len(),
                "compact length mismatch after key {k:?}"
            );
        }
    }

    #[test]
    fn mask_only_parser_and_trial_clone_match_full_parser_every_transition_and_bound() {
        let mut schemas = Map::new();
        schemas.insert(
            "write_file".to_owned(),
            serde_json::json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "meta": {"type": "object"},
                    "mixed": {"type": ["object", "string"]}
                }
            }),
        );
        let mut cfg = ParserConfig::new(NativeToolFormat::Dsml {
            tag_separator: " ".into(),
        });
        cfg.starts_in_reasoning = true;
        cfg.declared_tools = Some(vec!["write_file".to_owned()]);
        cfg.schemas = Some(Arc::new(schemas));
        cfg.max_call_bytes = Some(256 * 1024);
        cfg.max_arguments_bytes = 256 * 1024;
        let cfg = Arc::new(cfg);

        let big_reasoning = "reasoning trace line with symbols <> and utf8 日本語\n".repeat(160);
        let big_prose = "explanatory prose paragraph before calls.\n".repeat(120);
        let big_code = "fn sample() { println!(\"hi\\n\\t\x01日本語\"); }\n".repeat(200);
        let chunks: Vec<(&str, bool)> = vec![
            (&big_reasoning, false),
            ("</think>", true),
            (&big_prose, false),
            ("<", false),
            ("｜DSML｜", true),
            ("function_calls>\n<", false),
            ("｜DSML｜", true),
            ("invoke name=\"write_file\">\n<", false),
            ("｜DSML｜", true),
            (
                "parameter name=\"path\" string=\"true\">src/lib.rs</",
                false,
            ),
            ("｜DSML｜", true),
            ("parameter>\n<", false),
            ("｜DSML｜", true),
            ("parameter name=\"content\" string=\"true\">", false),
            (&big_code[..4096], false),
            (&big_code[4096..], false),
            ("</", false),
            ("｜DSML｜", true),
            ("parameter>\n<", false),
            ("｜DSML｜", true),
            (
                "parameter name=\"meta\" string=\"false\">{\"lines\": 200, \"ok\": true}</",
                false,
            ),
            ("｜DSML｜", true),
            ("parameter>\n<", false),
            ("｜DSML｜", true),
            (
                "parameter name=\"mixed\" string=\"true\">\"quoted\"</",
                false,
            ),
            ("｜DSML｜", true),
            ("parameter>\n</", false),
            ("｜DSML｜", true),
            ("invoke>\n<", false),
            ("｜DSML｜", true),
            ("invoke name=\"write_file\">\n<", false),
            ("｜DSML｜", true),
            (
                "parameter name=\"path\" string=\"true\">src/main.rs</",
                false,
            ),
            ("｜DSML｜", true),
            ("parameter>\n</", false),
            ("｜DSML｜", true),
            ("invoke>\n</", false),
            ("｜DSML｜", true),
            ("function_calls>", false),
        ];

        let mut full = NativeParser::new(Arc::clone(&cfg));
        full.emit_mode = EmitMode::Discard;
        let mut mask = NativeParser::new_mask_only(Arc::clone(&cfg));

        for (step, &(piece, added)) in chunks.iter().enumerate() {
            let r_full = full.feed_kind(piece, added);
            let r_mask = mask.feed_kind(piece, added);
            assert_eq!(r_full.is_ok(), r_mask.is_ok(), "step {step}");
            assert_eq!(full.mode, mask.mode, "mode mismatch at step {step}");
            assert_eq!(
                full.dsml_frame_open(),
                mask.dsml_frame_open(),
                "step {step}"
            );
            assert_eq!(
                full.has_unfinished_call(),
                mask.has_unfinished_call(),
                "step {step}"
            );
            assert_eq!(
                full.raw_len(),
                mask.raw_len(),
                "raw_len mismatch at step {step}"
            );
            assert!(
                mask.content.is_empty(),
                "mask_only must never retain content"
            );
            assert!(
                mask.reasoning.is_empty(),
                "mask_only must never retain reasoning"
            );
            assert!(
                mask.calls.len() <= 2,
                "mask_only must collapse closed calls"
            );

            if let (Some(fc), Some(mc)) = (full.calls.last(), mask.calls.last()) {
                assert_eq!(fc.ended, mc.ended, "ended mismatch at step {step}");
                if fc.ended {
                    assert!(
                        fc.args.is_empty(),
                        "ended call retained args at step {step}"
                    );
                } else {
                    assert_eq!(fc.streamed, mc.streamed, "streamed mismatch at step {step}");
                    assert_eq!(
                        fc.args.keys().collect::<Vec<_>>(),
                        mc.args.keys().collect::<Vec<_>>(),
                        "args keys mismatch at step {step}"
                    );
                }
            }
            if mask.value_output.as_ref().is_some_and(|out| out.elide_raw) {
                assert!(
                    mask.raw.is_empty(),
                    "elided string raw must stay empty at step {step}"
                );
            }

            // Fork trial clones from BOTH full and mask parsers and verify
            // identical grammar/bound behavior across the remaining suffix.
            let mut trial_full = full.clone_for_mask_trial();
            let mut trial_mask = mask.clone_for_mask_trial();
            assert!(trial_full.content.is_empty() && trial_full.reasoning.is_empty());
            assert!(trial_full.calls.len() <= 1);
            if trial_full
                .value_output
                .as_ref()
                .is_some_and(|out| out.elide_raw)
            {
                assert!(trial_full.raw.is_empty());
            }
            let mut ref_clone = full.clone();
            for &(tail_piece, tail_added) in &chunks[step + 1..] {
                let a = ref_clone.feed_kind(tail_piece, tail_added);
                let b = trial_full.feed_kind(tail_piece, tail_added);
                let c = trial_mask.feed_kind(tail_piece, tail_added);
                assert_eq!(a.is_ok(), b.is_ok(), "trial_full diverged from step {step}");
                assert_eq!(a.is_ok(), c.is_ok(), "trial_mask diverged from step {step}");
                assert_eq!(ref_clone.dsml_frame_open(), trial_full.dsml_frame_open());
                assert_eq!(ref_clone.dsml_frame_open(), trial_mask.dsml_frame_open());
            }
        }
    }

    #[test]
    fn mask_close_charges_the_final_object_after_a_dsml_key_overwrite() {
        let text = "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\">\
            <｜DSML｜ parameter name=\"x\" string=\"true\">first</｜DSML｜ parameter>\
            <｜DSML｜ parameter name=\"x\" string=\"true\">b</｜DSML｜ parameter>\
            </｜DSML｜ invoke></｜DSML｜ calls>";
        let bytes = r#"{"x": "b"}"#.len();
        for (limit, accepted) in [(bytes, true), (bytes - 1, false)] {
            let mut cfg = ParserConfig::new(NativeToolFormat::Dsml {
                tag_separator: " ".into(),
            });
            cfg.reject_duplicate_parameters = false;
            cfg.max_arguments_bytes = limit;
            let mut full = NativeParser::new(cfg.clone());
            let mut mask = NativeParser::new_mask_only(cfg);
            assert_eq!(full.feed(text).is_ok(), accepted);
            assert_eq!(mask.feed(text).is_ok(), accepted);
        }
    }

    #[test]
    fn mask_only_enforces_exact_max_arguments_bytes_and_max_call_bytes_boundaries() {
        let make_cfg = |max_args: usize, max_call: Option<usize>, reject_dups: bool| {
            let mut cfg = ParserConfig::new(NativeToolFormat::Dsml {
                tag_separator: " ".into(),
            });
            cfg.declared_tools = Some(vec!["run".to_owned()]);
            cfg.max_arguments_bytes = max_args;
            cfg.max_call_bytes = max_call;
            cfg.reject_duplicate_parameters = reject_dups;
            Arc::new(cfg)
        };

        // Payload with escaped quotes/newlines crossing 64-char fragment cadence
        // plus a second typed parameter and a duplicate-key overwrite case.
        let body = "a\"b\\c\n".repeat(15); // 90 raw bytes, 135 escaped JSON bytes
        let pieces: Vec<(&str, bool)> = vec![
            ("<", false),
            ("｜DSML｜", true),
            ("function_calls><", false),
            ("｜DSML｜", true),
            ("invoke name=\"run\"><", false),
            ("｜DSML｜", true),
            ("parameter name=\"cmd\" string=\"true\">", false),
            (&body[..30], false),
            (&body[30..70], false),
            (&body[70..], false),
            ("</", false),
            ("｜DSML｜", true),
            ("parameter><", false),
            ("｜DSML｜", true),
            ("parameter name=\"n\" string=\"false\">[1,2,3]</", false),
            ("｜DSML｜", true),
            ("parameter></", false),
            ("｜DSML｜", true),
            ("invoke></", false),
            ("｜DSML｜", true),
            ("function_calls>", false),
        ];

        // Exact serialized DSML arguments length:
        // `{"cmd": "` + 135 + `", "n": [1,2,3]}` = 9 + 135 + 15 = 159 bytes;
        // call name `"run"` is 3 bytes -> total call bytes = 162.
        for &(max_args, max_call) in &[
            (159, Some(162)),
            (158, Some(162)),
            (159, Some(161)),
            (89, None),
            (90, Some(120)),
            (200, Some(95)),
        ] {
            let cfg = make_cfg(max_args, max_call, true);
            let mut full = NativeParser::new(Arc::clone(&cfg));
            full.emit_mode = EmitMode::Discard;
            let mut mask = NativeParser::new_mask_only(Arc::clone(&cfg));
            let mut trial_from_mid = None;
            let mut full_from_mid = None;

            for (i, &(p, added)) in pieces.iter().enumerate() {
                let rf = full.feed_kind(p, added);
                let rm = mask.feed_kind(p, added);
                assert_eq!(
                    rf.is_ok(),
                    rm.is_ok(),
                    "max_args={max_args} max_call={max_call:?} diverged at piece {i}: full={rf:?} mask={rm:?}"
                );
                if i == 8 && rf.is_ok() {
                    trial_from_mid = Some(full.clone_for_mask_trial());
                    full_from_mid = Some(full.clone());
                } else if let (Some(ref mut tf), Some(ref mut fm)) =
                    (&mut trial_from_mid, &mut full_from_mid)
                {
                    assert_eq!(
                        fm.feed_kind(p, added).is_ok(),
                        tf.feed_kind(p, added).is_ok(),
                        "mid-call trial_clone diverged at piece {i} (max_args={max_args} max_call={max_call:?})"
                    );
                }
            }
        }

        // Verify allow_parallel=false discards a second call identically after
        // mask_only collapses the first closed call to its ended tombstone.
        let mut no_par = ParserConfig::new(NativeToolFormat::Dsml {
            tag_separator: " ".into(),
        });
        no_par.declared_tools = Some(vec!["run".to_owned()]);
        no_par.allow_parallel = false;
        let no_par = Arc::new(no_par);
        let two_calls = "<｜DSML｜function_calls>\
            <｜DSML｜invoke name=\"run\"><｜DSML｜parameter name=\"a\" string=\"true\">1</｜DSML｜parameter></｜DSML｜invoke>\
            <｜DSML｜invoke name=\"run\"><｜DSML｜parameter name=\"b\" string=\"true\">2</｜DSML｜parameter></｜DSML｜invoke>\
            </｜DSML｜function_calls>";
        let mut full = NativeParser::new(Arc::clone(&no_par));
        full.emit_mode = EmitMode::Discard;
        let mut mask = NativeParser::new_mask_only(no_par);
        full.feed(two_calls).unwrap();
        mask.feed(two_calls).unwrap();
        assert_eq!(full.mode, mask.mode);
        assert_eq!(mask.mode, Mode::Discard);
    }
}
