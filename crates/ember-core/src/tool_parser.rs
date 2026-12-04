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

mod dsml_frames;
mod facts;

use self::facts::*;
pub use self::facts::{DEFAULT_MAX_ARGUMENTS_BYTES, DSML_MAX_CALL_BYTES};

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
    pub schemas: Option<Map<String, Value>>,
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

struct CallState {
    name: String,
    content_offset: usize,
    args: Map<String, Value>,
    arguments: Option<String>,
    ended: bool,
    /// Argument key/value prefixes already published for this call. `finish_call`
    /// then only closes the JSON object; it never re-publishes the whole map.
    emitted_args: usize,
    /// Bytes of the argument object already published as deltas; the
    /// complete-call bound is checked against it while the call streams.
    streamed: usize,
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
struct ValueOutput {
    call: usize,
    kind: ValueOutputKind,
    probe: String,
    /// A Qwen value may end with one newline that is wrapping, not content.
    /// One char is held until the next chunk (or close) decides.
    pending: String,
    skip_leading_newline: bool,
    hold_trailing_newline: bool,
    /// A partial bounded fragment. The split-invariant event API holds it
    /// across feeds; DSML SSE can publish decided string bytes immediately.
    body: String,
    body_chars: usize,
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
pub struct NativeParser {
    config: ParserConfig,
    emit_mode: EmitMode,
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
    /// real end and the bytes after it are the malformed tail.
    dsml_value_discarded_close: bool,
    /// A bare invoke (no outer `<｜DSML｜ calls>` frame) opened the current
    /// call. Its invoke close returns to ordinary text, not to an outer frame.
    dsml_bare_invoke: bool,
    /// Balanced `<｜DSML｜ calls>` frames nested inside a text frame. They are
    /// content; only the close that returns this to zero ends the text frame.
    dsml_text_outer_depth: usize,
    /// The first mistake this parse passed through instead of turning into a
    /// terminal error.
    anomaly: Option<NativeAnomaly>,
    error: Option<NativeParseError>,
}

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

    #[must_use]
    pub fn new(config: ParserConfig) -> Self {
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
            buf: BufCursor::new(),
            kinds: KindsCursor::new(),
            mode,
            calls: Vec::new(),
            content: String::new(),
            reasoning: String::new(),
            name_buf: String::new(),
            key: String::new(),
            raw: String::new(),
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
            anomaly: None,
            error: None,
        }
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
        let prev = self.emit_mode;
        self.emit_mode = EmitMode::Coalesced;
        let result = self.feed_with(chunk, Provenance::Either);
        self.emit_mode = prev;
        result
    }

    /// Append one decoded token piece and return every event that became
    /// decidable. `added` marks a piece that is one added-vocabulary token; a
    /// `false` piece is ordinary BPE output. Marker patterns match their plain
    /// segments against plain bytes and their special spans (the `｜DSML｜`
    /// token, a whole `<think>`/`</think>`) against added bytes. [`Self::feed`]
    /// keeps its spelling-only behaviour by treating every byte as `Either`.
    pub fn feed_kind(
        &mut self,
        chunk: &str,
        added: bool,
    ) -> Result<Vec<NativeEvent>, NativeParseError> {
        let provenance = if added {
            Provenance::Added
        } else {
            Provenance::Plain
        };
        self.feed_with(chunk, provenance)
    }

    fn feed_with(
        &mut self,
        chunk: &str,
        provenance: Provenance,
    ) -> Result<Vec<NativeEvent>, NativeParseError> {
        if let Some(error) = &self.error {
            return Err(error.clone());
        }
        if (self.mode.in_tool_frame() && chunk.is_empty()) || self.mode == Mode::Discard {
            return Ok(Vec::new());
        }
        self.buf.push_str(chunk);
        self.kinds.push_repeated(chunk.len(), provenance);
        let mut events = Vec::new();
        loop {
            if !self.step(&mut events)? {
                break;
            }
        }
        Ok(events)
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
            let opener = markers[index].to_owned();
            self.emit_content_prefix(pos, events);
            if matches!(self.config.format, NativeToolFormat::Dsml { .. })
                && DSML_INVOKE_OPEN.contains(&opener.as_str())
            {
                // A bare invoke is decided before its marker is consumed: the
                // exact tag is held until its name proves it a call or text.
                return self.step_dsml_bare_invoke(&opener, events);
            }
            self.drain_buf(len);
            match &self.config.format {
                NativeToolFormat::QwenCoder { .. } if index == 0 => {
                    self.begin_frame(&opener);
                    self.mode = Mode::QwenCall;
                }
                NativeToolFormat::GlmArgumentTags if index == 0 => {
                    self.begin_frame(&opener);
                    self.name_buf.clear();
                    self.mode = Mode::GlmName;
                }
                NativeToolFormat::Dsml { .. } if DSML_OUTER_OPEN.contains(&opener.as_str()) => {
                    // Only an outer open marker enters a frame; every close in
                    // the text set starts with `</` and is drained below
                    // without becoming content.
                    self.begin_frame(&opener);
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
    fn stream_value_chunk(
        &mut self,
        chunk: &str,
        events: &mut Vec<NativeEvent>,
    ) -> Result<(), NativeParseError> {
        self.raw.push_str(chunk);
        if self.raw.len() > self.config.max_arguments_bytes {
            return Err(self.fail_emit(OVER_BOUND));
        }
        self.ensure_value_output(events);
        self.account_streamed()?;
        if chunk.is_empty() {
            return Ok(());
        }
        self.drain_held_wrap(events);
        let data = self.strip_leading_wrap(chunk);
        if data.is_empty() {
            return Ok(());
        }
        self.emit_or_hold_trailing(data, events);
        Ok(())
    }

    /// Charge the bytes this value has already published plus the raw text a
    /// buffered kind holds back against the complete-call bound.
    fn account_streamed(&mut self) -> Result<(), NativeParseError> {
        let held = match self.value_output.as_ref().map(|out| out.kind) {
            Some(ValueOutputKind::Buffered) => self.raw.len(),
            _ => 0,
        };
        let streamed = self.calls.last().map_or(0, |call| call.streamed);
        self.check_call_bound(streamed.saturating_add(held))
    }

    /// Publish the char held from the previous chunk. It is wrapping only
    /// until the next byte proves it is content.
    fn drain_held_wrap(&mut self, events: &mut Vec<NativeEvent>) {
        let pending = self
            .value_output
            .as_mut()
            .map(|out| std::mem::take(&mut out.pending))
            .unwrap_or_default();
        if !pending.is_empty() {
            self.emit_value_content(&pending, events);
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
        let last = data
            .char_indices()
            .next_back()
            .map(|(index, _)| index)
            .unwrap_or(0);
        if last > 0 {
            self.emit_value_content(&data[..last], events);
        }
        if let Some(out) = self.value_output.as_mut() {
            out.pending.push_str(&data[last..]);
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

    fn ensure_value_output(&mut self, events: &mut Vec<NativeEvent>) {
        if self.value_output.is_some() {
            return;
        }
        let Some(index) = self.calls.len().checked_sub(1) else {
            return;
        };
        let force_string =
            self.string_literal && matches!(self.config.format, NativeToolFormat::Dsml { .. });
        // An explicitly typed non-string scalar is only final at close: the
        // schema conversion can turn `True` or `1` into `true`, so publishing
        // the raw text as a string early would pin the wrong JSON type.
        let typed_buffer = self
            .value_schema(index, &self.key)
            .is_some_and(|node| ParameterSchema { node }.needs_close_buffer());
        let kind = if force_string {
            ValueOutputKind::String
        } else if typed_buffer || matches!(self.config.format, NativeToolFormat::Dsml { .. }) {
            ValueOutputKind::Buffered
        } else {
            ValueOutputKind::Probe
        };
        let Some(call_state) = self.calls.get_mut(index) else {
            return;
        };
        // The reference DSML encoder spaces the top level of the arguments
        // object (`", "` and `": "`); Qwen and GLM write compact JSON.
        let dsml = matches!(self.config.format, NativeToolFormat::Dsml { .. });
        let key = serde_json::to_string(&self.key).unwrap_or_else(|_| "\"\"".into());
        let delta = match (call_state.emitted_args, dsml) {
            (0, false) => format!("{key}:"),
            (0, true) => format!("{key}: "),
            (_, false) => format!(",{key}:"),
            (_, true) => format!(", {key}: "),
        };
        call_state.emitted_args += 1;
        self.push_argument_fragment(index, &delta, events);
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
            pending: String::new(),
            skip_leading_newline: wrapping,
            hold_trailing_newline: wrapping,
            body: String::new(),
            body_chars: 0,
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
                let probe = {
                    let out = self.value_output.as_mut().expect("probe exists");
                    out.kind = ValueOutputKind::String;
                    std::mem::take(&mut out.probe)
                };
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
        let value = if out.kind == ValueOutputKind::String
            && !matches!(
                self.config.format,
                NativeToolFormat::QwenCoder {
                    wrapping_newlines: true,
                    ..
                }
            )
            && self.value_schema(out.call, key).is_none()
        {
            // Fast path for untyped string values (e.g. DSML `string="true"`
            // parameters): move `raw` directly without two extra full copies.
            Value::String(raw)
        } else {
            let text = self.value_text(&raw).to_owned();
            self.convert_closed_value(&out, &raw, &text, key)
        };
        self.publish_closed_value(&out, &value, events);
        Ok(value)
    }

    /// Emit the char held from the last chunk, unless it is exactly the
    /// closing wrapping newline. A held byte of any other shape is content.
    fn flush_held_wrap(&mut self, events: &mut Vec<NativeEvent>) {
        let out = self.value_output.as_mut().expect("initialised above");
        let pending = if out.hold_trailing_newline && out.pending == "\n" {
            out.pending.clear();
            String::new()
        } else {
            std::mem::take(&mut out.pending)
        };
        if !pending.is_empty() {
            self.emit_value_content(&pending, events);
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
    fn convert_closed_value(
        &mut self,
        out: &ValueOutput,
        raw: &str,
        text: &str,
        key: &str,
    ) -> Value {
        let value = match out.kind {
            ValueOutputKind::String => Value::String(text.to_owned()),
            _ => match self.config.format {
                NativeToolFormat::QwenCoder { .. } => self.qwen_value(raw),
                NativeToolFormat::GlmArgumentTags => self.glm_value(raw),
                NativeToolFormat::Dsml { .. } => self.dsml_value(raw),
            },
        };
        let Some(node) = self.value_schema(out.call, key) else {
            return value;
        };
        let schema = ParameterSchema { node };
        match (out.kind, value.is_string()) {
            (ValueOutputKind::String, _) | (ValueOutputKind::Probe, true) => {
                let converted = schema.coerce(text);
                if converted.is_string() {
                    converted
                } else {
                    value
                }
            }
            _ => schema.coerce(text),
        }
    }

    /// Publish the close of one value. String has already sent its opening
    /// quote, so only the close quote remains; Probe and Buffered have
    /// published nothing for the value and send its canonical JSON here.
    fn publish_closed_value(
        &mut self,
        out: &ValueOutput,
        value: &Value,
        events: &mut Vec<NativeEvent>,
    ) {
        let delta = match out.kind {
            ValueOutputKind::String => "\"".to_owned(),
            ValueOutputKind::Probe | ValueOutputKind::Buffered => {
                serde_json::to_string(value).unwrap_or_else(|_| "null".into())
            }
        };
        self.push_argument_fragment(out.call, &delta, events);
    }

    /// Cap each fragment in scalars so a UTF-8 character is never split.
    /// A DSML literal on the serving path is already a committed JSON string:
    /// a short, safe slice need not wait for 64 characters or a parameter close.
    fn push_string_body(&mut self, _index: usize, text: &str, events: &mut Vec<NativeEvent>) {
        let publish_partial = self.emit_mode == EmitMode::Coalesced
            && matches!(self.config.format, NativeToolFormat::Dsml { .. });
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
    fn push_string_fragment(&mut self, piece: &str, events: &mut Vec<NativeEvent>) {
        if piece.is_empty() {
            return;
        }
        let Some(index) = self.value_output.as_ref().map(|out| out.call) else {
            return;
        };
        if !self.emits_events() {
            let escaped_len = json_string_body_len(piece);
            if let Some(call) = self.calls.get_mut(index) {
                call.streamed += escaped_len;
            }
            return;
        }
        let body = escape_json_string_body(piece);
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
        let piece = {
            let out = self.value_output.as_mut().expect("value output");
            out.body_chars = 0;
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
            events.push(NativeEvent::ToolArguments {
                index,
                delta: delta.to_owned(),
            });
        }
    }

    fn push_argument_fragment_owned(
        &mut self,
        index: usize,
        delta: String,
        events: &mut Vec<NativeEvent>,
    ) {
        if delta.is_empty() {
            return;
        }
        if let Some(call) = self.calls.get_mut(index) {
            call.streamed += delta.len();
        }
        if self.emits_events() {
            events.push(NativeEvent::ToolArguments { index, delta });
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
        let event_name = self.emits_events().then(|| name.clone());
        self.calls.push(CallState {
            name,
            content_offset: self.content.len(),
            args: Map::new(),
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
        let arguments = match self.config.format {
            NativeToolFormat::Dsml { .. } => dsml_arguments(&call.args),
            NativeToolFormat::QwenCoder { .. } | NativeToolFormat::GlmArgumentTags => {
                serde_json::to_string(&call.args).unwrap_or_else(|_| "{}".to_owned())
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
            events.push(NativeEvent::ToolArguments {
                index,
                delta: "}".to_owned(),
            });
        }
        let call = &mut self.calls[index];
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
        Ok(())
    }

    fn push_argument(&mut self, key: String, value: Value) {
        if let Some(call) = self.calls.last_mut() {
            call.args.insert(key, value);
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
            let whitespace = self.buf[..bytes].to_owned();
            self.frame_prefix.push_str(&whitespace);
            self.drain_buf(bytes);
        }
    }

    /// Publish `text` as content according to [`Self::emit_mode`].
    fn emit_content_text(&mut self, text: &str, events: &mut Vec<NativeEvent>) {
        if text.is_empty() {
            return;
        }
        self.content.push_str(text);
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
                    events.push(NativeEvent::Content(text.to_owned()));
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

    /// Decide one invoke tag. `attrs` is the parsed attribute list; when it
    /// did not parse, `raw_attrs` is scanned only for a `name` so a declared
    /// tool with broken attribute syntax stays a malformed-call error rather
    /// than silently becoming text.
    fn decide_dsml_invoke(
        &mut self,
        attrs: Option<&Attrs>,
        raw_attrs: &str,
    ) -> Result<DsmlInvokeDecision, NativeParseError> {
        if let Some(attrs) = attrs {
            if attrs.name_count > 1 {
                return Err(self.fail_finish(CONTRADICTORY));
            }
            let Some(name) = attrs.name.as_deref().filter(|name| !name.is_empty()) else {
                return Ok(DsmlInvokeDecision::TextFrame);
            };
            return if self.frame_name_is_call(name)? {
                Ok(DsmlInvokeDecision::Call(name.to_owned()))
            } else {
                Ok(DsmlInvokeDecision::TextInvoke)
            };
        }
        let Some(name) = lenient_attribute(raw_attrs, "name") else {
            return Ok(DsmlInvokeDecision::TextFrame);
        };
        if name.is_empty() {
            return Ok(DsmlInvokeDecision::TextFrame);
        }
        if self.frame_name_is_call(&name)? {
            // A declared tool whose attribute list does not parse is a
            // declared frame that broke the grammar: explicit error.
            return Err(self.fail_emit(AMBIGUOUS));
        }
        Ok(DsmlInvokeDecision::TextInvoke)
    }

    fn emit_content_prefix(&mut self, bytes: usize, events: &mut Vec<NativeEvent>) {
        if bytes == 0 {
            return;
        }
        let prefix = &self.buf[..bytes];
        self.content.push_str(prefix);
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
                    events.push(NativeEvent::Content(prefix.to_owned()));
                }
            }
            EmitMode::Discard => {}
        }
        self.drain_buf(bytes);
    }

    fn emit_reasoning_prefix(&mut self, bytes: usize, events: &mut Vec<NativeEvent>) {
        if bytes == 0 {
            return;
        }
        let prefix = &self.buf[..bytes];
        self.reasoning.push_str(prefix);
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
                    events.push(NativeEvent::Reasoning(prefix.to_owned()));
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

/// The marker length when `s` starts with a complete DSML invoke opener.
fn dsml_invoke_open_len(s: &str) -> Option<usize> {
    DSML_INVOKE_OPEN
        .iter()
        .find(|marker| s.starts_with(**marker))
        .map(|marker| marker.len())
}

/// Whether `s` is a proper prefix of any marker in `markers`: the bytes must
/// be held because the next chunk may still prove one.
fn is_partial_marker(s: &str, markers: &[&str]) -> bool {
    !s.is_empty()
        && markers
            .iter()
            .any(|marker| marker.len() > s.len() && marker.starts_with(s))
}

/// Whether `s` is a proper prefix of any DSML invoke opener.
fn is_partial_invoke_open(s: &str) -> bool {
    is_partial_marker(s, DSML_INVOKE_OPEN)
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
fn dsml_close_follower(s: &str) -> DsmlCloseFollower {
    let s = s.trim_start();
    if s.is_empty() {
        return DsmlCloseFollower::NeedMore;
    }
    if DSML_PARAMETER_OPEN
        .iter()
        .any(|marker| s.starts_with(marker))
        || DSML_INVOKE_CLOSE.iter().any(|marker| s.starts_with(marker))
    {
        return DsmlCloseFollower::Ends;
    }
    if DSML_PARAMETER_OPEN
        .iter()
        .any(|marker| marker.starts_with(s))
        || DSML_INVOKE_CLOSE.iter().any(|marker| marker.starts_with(s))
    {
        return DsmlCloseFollower::NeedMore;
    }
    DsmlCloseFollower::Content
}

/// Buffered helper: feed the whole text then finish.
pub fn parse_native(config: ParserConfig, text: &str) -> Result<ParsedOutput, NativeParseError> {
    let mut parser = NativeParser::new(config);
    parser.emit_mode = EmitMode::Discard;
    parser.feed_with(text, Provenance::Either)?;
    parser.finish()
}

/// Buffered helper over decoded token pieces: each piece is fed with its own
/// provenance (added-vocabulary token or plain BPE output), then the parser
/// finishes.
pub fn parse_native_segments(
    config: ParserConfig,
    segments: &[crate::tokenizer::DecodedSegment],
) -> Result<ParsedOutput, NativeParseError> {
    let mut parser = NativeParser::new(config);
    parser.emit_mode = EmitMode::Discard;
    for segment in segments {
        let provenance = if segment.added {
            Provenance::Added
        } else {
            Provenance::Plain
        };
        parser.feed_with(&segment.text, provenance)?;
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

/// Serialize a DSML call's arguments with the reference encoder's top-level
/// spacing: `", "` between properties and `": "` between a key and its value.
/// Nested JSON values keep `serde_json`'s compact form, and the result is
/// byte-identical to the concatenated streamed fragments. Insertion order is
/// the call's own, so the buffered call and the streamed key prefixes agree.
fn dsml_arguments(args: &Map<String, Value>) -> String {
    let estimated: usize = args
        .iter()
        .map(|(k, v)| {
            k.len()
                + 8
                + match v {
                    Value::String(s) => s.len() + 2,
                    _ => 16,
                }
        })
        .sum();
    let mut out = String::with_capacity(estimated.saturating_add(2));
    out.push('{');
    let mut first = true;
    for (key, value) in args {
        if !first {
            out.push_str(", ");
        }
        first = false;
        out.push('"');
        push_escaped_json_string_body(key, &mut out);
        out.push_str("\": ");
        match value {
            Value::String(s) => {
                out.push('"');
                push_escaped_json_string_body(s, &mut out);
                out.push('"');
            }
            _ => {
                out.push_str(&serde_json::to_string(value).unwrap_or_else(|_| "null".to_owned()));
            }
        }
    }
    out.push('}');
    out
}

/// Markers recognized in ordinary text. An outer open starts a tool frame; a
/// stray close is suppressed after a completed frame.
fn text_markers(format: &NativeToolFormat) -> &'static [&'static str] {
    match format {
        NativeToolFormat::Dsml { .. } => DSML_TEXT_MARKERS,
        NativeToolFormat::QwenCoder { .. } | NativeToolFormat::GlmArgumentTags => QWEN_TEXT_MARKERS,
    }
}

/// Byte span within `marker` that belongs to a special-token segment, computed
/// once per marker check instead of re-searching on every character.
///
/// `<think>` and `</think>` are whole added tokens. Every DSML marker carries
/// the `｜DSML｜` added token between its plain `<`/`</` and the rest of its
/// spelling. Qwen and GLM markers are entirely plain bytes.
#[inline]
fn marker_special_span(marker: &str) -> Option<(usize, usize)> {
    if matches!(marker, "<think>" | "</think>") {
        return Some((0, marker.len()));
    }
    marker
        .find(DSML_TOKEN)
        .map(|start| (start, start + DSML_TOKEN.len()))
}

/// Exact byte length of `piece` when encoded as a JSON string body (without
/// outer quotes), matching `serde_json::to_string(piece).len() - 2`.
fn json_string_body_len(piece: &str) -> usize {
    let mut len = piece.len();
    for &b in piece.as_bytes() {
        if b < 0x20 {
            len += match b {
                b'\x08' | b'\t' | b'\n' | b'\x0c' | b'\r' => 1,
                _ => 5,
            };
        } else if b == b'"' || b == b'\\' {
            len += 1;
        }
    }
    len
}

/// Append `piece` as the escaped body of a JSON string directly into `out`,
/// byte-identical to `serde_json::to_string(piece)` stripped of its outer `"`s.
fn push_escaped_json_string_body(piece: &str, out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let bytes = piece.as_bytes();
    let mut run_start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b >= 0x20 && b != b'"' && b != b'\\' {
            continue;
        }
        if run_start < i {
            out.push_str(&piece[run_start..i]);
        }
        match b {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            0x08 => out.push_str("\\b"),
            b'\t' => out.push_str("\\t"),
            b'\n' => out.push_str("\\n"),
            0x0c => out.push_str("\\f"),
            b'\r' => out.push_str("\\r"),
            _ => {
                let esc = [
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    HEX[(b >> 4) as usize],
                    HEX[(b & 0x0f) as usize],
                ];
                out.push_str(std::str::from_utf8(&esc).expect("ASCII hex escape"));
            }
        }
        run_start = i + 1;
    }
    if run_start < bytes.len() {
        out.push_str(&piece[run_start..]);
    }
}

/// Encode `piece` as the body of a JSON string (without surrounding quotes),
/// byte-identical to `serde_json::to_string(piece)` stripped of its outer `"`s.
fn escape_json_string_body(piece: &str) -> String {
    let mut out = String::with_capacity(piece.len());
    push_escaped_json_string_body(piece, &mut out);
    out
}

/// Whether one byte's provenance can stand in for a marker segment. A plain
/// byte never satisfies a special span, and an added token never satisfies a
/// plain segment; `Either` (text with no token boundaries) satisfies both.
#[inline]
fn provenance_fits(kind: Provenance, special: bool) -> bool {
    match kind {
        Provenance::Either => true,
        Provenance::Added => special,
        Provenance::Plain => !special,
    }
}

/// Whether `marker` occurs at `pos` with provenance matching every segment.
fn marker_matches(kinds: &[Provenance], pos: usize, marker: &str) -> bool {
    if pos + marker.len() > kinds.len() {
        return false;
    }
    let span = marker_special_span(marker);
    marker.char_indices().all(|(offset, _)| {
        let special = span.is_some_and(|(start, end)| offset >= start && offset < end);
        provenance_fits(kinds[pos + offset], special)
    })
}

/// Whether the buffer suffix at `index` is a provenance-compatible prefix of
/// `marker`: a future chunk could still complete it as a control marker.
fn partial_marker_fits(kinds: &[Provenance], s: &str, index: usize, marker: &str) -> bool {
    let suffix = &s[index..];
    if !marker.starts_with(suffix) {
        return false;
    }
    let span = marker_special_span(marker);
    marker
        .char_indices()
        .take_while(|(offset, _)| *offset < suffix.len())
        .all(|(offset, _)| {
            let special = span.is_some_and(|(start, end)| offset >= start && offset < end);
            provenance_fits(kinds[index + offset], special)
        })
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
        let search_end = if max_start >= s.len() {
            s.len()
        } else {
            let mut end = (max_start + 1).min(s.len());
            while end < s.len() && !s.is_char_boundary(end) {
                end += 1;
            }
            end
        };
        let mut from = 0usize;
        while let Some(rel) = s[from..search_end].find('<') {
            let pos = from + rel;
            if pos > max_start {
                break;
            }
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

/// Earliest marker in either list, plus which list matched (`true` for
/// `first`).
fn find_either_marker(
    s: &str,
    kinds: &[Provenance],
    first: &[&str],
    second: &[&str],
) -> Option<(usize, usize, bool)> {
    if first.is_empty() {
        return find_marker(s, kinds, second).map(|(pos, len, _)| (pos, len, false));
    }
    if second.is_empty() {
        return find_marker(s, kinds, first).map(|(pos, len, _)| (pos, len, true));
    }
    if first.iter().all(|m| m.as_bytes().first() == Some(&b'<'))
        && second.iter().all(|m| m.as_bytes().first() == Some(&b'<'))
    {
        let mut from = 0usize;
        while let Some(rel) = s[from..].find('<') {
            let pos = from + rel;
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
    let left = find_marker(s, kinds, first).map(|(pos, len, _)| (pos, len, true));
    let right = match left {
        Some((0, _, _)) => None,
        Some((lpos, _, _)) => {
            find_marker_up_to(s, kinds, second, lpos - 1).map(|(pos, len, _)| (pos, len, false))
        }
        None => find_marker(s, kinds, second).map(|(pos, len, _)| (pos, len, false)),
    };
    match (left, right) {
        (Some(left), Some(right)) => Some(if left.0 <= right.0 { left } else { right }),
        (left, right) => left.or(right),
    }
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

/// Index of the first `>` outside a quoted attribute value.
fn find_tag_end(s: &str) -> Option<usize> {
    let mut quote = None;
    for (index, ch) in s.char_indices() {
        match quote {
            Some(open) => {
                if ch == open {
                    quote = None;
                }
            }
            None => match ch {
                '"' | '\'' => quote = Some(ch),
                '>' => return Some(index),
                _ => {}
            },
        }
    }
    None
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
        let eq = s.find('=')?;
        let key = s[..eq].trim();
        if key.is_empty() {
            return None;
        }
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
}
