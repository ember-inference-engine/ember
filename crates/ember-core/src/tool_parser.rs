//! Portions derived from NVIDIA hyperflare-inference (Apache-2.0), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES and Flare contributors; modified.
//!
//! Native per-family tool-call parsers (Qwen Coder, GLM argument tags, DSML).
//!
//! The model emits tool calls as text. This module turns that text into the
//! same event stream a server publishes to a streaming client: reasoning and
//! content deltas, then one begin/arguments/end run per call. It understands
//! three grammars, all of which are parsed incrementally so an arbitrary
//! chunk boundary (anywhere between two UTF-8 chars) produces exactly the same
//! events as one whole-text feed.

use serde_json::{Map, Value};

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

impl NativeParseError {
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

#[derive(Debug, Clone, PartialEq)]
pub struct ParsedOutput {
    pub content: Option<String>,
    pub reasoning: Option<String>,
    pub calls: Vec<ParsedCall>,
}

#[derive(Debug, Clone)]
pub struct ParserConfig {
    pub format: NativeToolFormat,
    /// Names the request declared. `Some` refuses an undeclared name with
    /// `undeclared tool <name>`; `None` disables name validation.
    pub declared_tools: Option<Vec<String>>,
    /// A named `tool_choice`. A call with another name fails with
    /// `tool_choice selects <name>`; zero calls also fails at finish.
    pub selected_tool: Option<String>,
    /// `tool_choice: required`.
    pub require_call: bool,
    /// `parallel_tool_calls: false` fails on the second ToolBegin.
    pub allow_parallel: bool,
    /// Per-call concatenated argument bound; default 8 MiB.
    pub max_arguments_bytes: usize,
    /// Per-function `parameters` schemas, keyed by function name. When present,
    /// parameter values are converted by the official schema-guided rules:
    /// a string-typed parameter keeps the raw text as a string (including the
    /// token `null`), object/array parameters are JSON-decoded and their
    /// properties/items are converted recursively. An explicitly typed
    /// non-string scalar (`boolean`, `integer`, `number`, `null`) is buffered
    /// until the parameter close so that close can apply the schema
    /// conversion; its raw text is never published early as a string. A
    /// property with no declared type (or an empty schema) keeps the historical
    /// typed-value heuristic: valid JSON stays typed instead of being coerced
    /// to a string. `None` also keeps that historical heuristic.
    pub schemas: Option<Map<String, Value>>,
    /// Begin parsing in reasoning mode: the caller already consumed the
    /// opening `<think>` token, so text is reasoning until a `</think>`
    /// control marker closes the block. `ParserConfig::new` leaves this off and
    /// starts at `Mode::Start`.
    pub starts_in_reasoning: bool,
}

pub const DEFAULT_MAX_ARGUMENTS_BYTES: usize = 8 * 1024 * 1024;

impl ParserConfig {
    #[must_use]
    pub fn new(format: NativeToolFormat) -> Self {
        Self {
            format,
            declared_tools: None,
            selected_tool: None,
            require_call: false,
            allow_parallel: true,
            max_arguments_bytes: DEFAULT_MAX_ARGUMENTS_BYTES,
            schemas: None,
            starts_in_reasoning: false,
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
const INVALID_JSON: &str = "arguments are not valid JSON or not an object";
const PARALLEL: &str = "parallel tool calls are disabled";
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
    QwenValue,
    GlmName,
    GlmKey,
    GlmValueStart,
    GlmValue,
    GlmArgs,
    DsmlOuter,
    DsmlInvoke,
    DsmlValue,
}

impl Mode {
    fn in_tool_frame(self) -> bool {
        !matches!(
            self,
            Self::Start | Self::Reasoning | Self::AfterReasoning | Self::Text
        )
    }
}

struct CallState {
    name: String,
    args: Map<String, Value>,
    arguments: Option<String>,
    ended: bool,
    /// Argument key/value prefixes already published for this call. `finish_call`
    /// then only closes the JSON object; it never re-publishes the whole map.
    emitted_args: usize,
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
    /// Decoded string bytes waiting to be published as one bounded fragment.
    /// Fixed-size fragments make the event stream independent of network chunk
    /// boundaries while still publishing values before the parameter close.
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

/// Incremental native tool-call parser.
pub struct NativeParser {
    config: ParserConfig,
    buf: String,
    /// Provenance of every byte in `buf`, kept in lockstep with it.
    kinds: Vec<Provenance>,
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
    error: Option<NativeParseError>,
}

impl NativeParser {
    #[must_use]
    pub fn new(config: ParserConfig) -> Self {
        let mode = if config.starts_in_reasoning {
            Mode::Reasoning
        } else {
            Mode::Start
        };
        Self {
            config,
            buf: String::new(),
            kinds: Vec::new(),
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
            error: None,
        }
    }

    /// Append text and return every event that became decidable. Safe for
    /// arbitrary UTF-8 chunk boundaries. A returned error poisons the parser.
    pub fn feed(&mut self, chunk: &str) -> Result<Vec<NativeEvent>, NativeParseError> {
        self.feed_with(chunk, Provenance::Either)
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
        if self.mode.in_tool_frame() && chunk.is_empty() {
            return Ok(Vec::new());
        }
        self.buf.push_str(chunk);
        let end = self.kinds.len() + chunk.len();
        self.kinds.resize(end, provenance);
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
        self.buf.drain(..bytes);
        self.kinds.drain(..bytes);
    }

    /// Whether the parser has consumed a complete stream: no open frame and
    /// every begun call ended. A streaming lane reads this at cap/cancel before
    /// deciding whether a published `ToolBegin` is still provisional.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        // A held marker prefix is also unflushed: at a cap the stream has not
        // published those bytes while `finish` would append them to content.
        !self.mode.in_tool_frame()
            && self.calls.iter().all(|call| call.ended)
            && self.buf.is_empty()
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
        if self.mode.in_tool_frame() || self.calls.iter().any(|call| !call.ended) {
            return Err(NativeParseError::finish(INCOMPLETE));
        }

        let pending = std::mem::take(&mut self.buf);
        self.kinds.clear();
        let mut events = Vec::new();
        match self.mode {
            Mode::Start | Mode::Text => {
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
            _ => unreachable!("tool frames were rejected above"),
        }

        if self.calls.is_empty()
            && (self.config.require_call || self.config.selected_tool.is_some())
        {
            return Err(NativeParseError::finish(REQUIRED));
        }

        let content = (!self.content.trim().is_empty()).then_some(self.content);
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
                reasoning,
                calls,
            },
        ))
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
            Mode::QwenValue => self.step_qwen_value(events),
            Mode::GlmName => self.step_glm_name(events),
            Mode::GlmKey => self.step_glm_key(),
            Mode::GlmValueStart => self.step_glm_value_start(),
            Mode::GlmValue => self.step_glm_value(events),
            Mode::GlmArgs => self.step_glm_args(events),
            Mode::DsmlOuter => self.step_dsml_outer(events),
            Mode::DsmlInvoke => self.step_dsml_invoke(events),
            Mode::DsmlValue => self.step_dsml_value(events),
        }
    }

    fn step_start(&mut self) -> Result<bool, NativeParseError> {
        if self.buf.is_empty() {
            return Ok(false);
        }
        if self.buf.len() < 7
            && "<think>".starts_with(&self.buf)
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
            self.emit_content_prefix(pos, events);
            self.drain_buf(len);
            match &self.config.format {
                NativeToolFormat::QwenCoder { .. } if index == 0 => self.mode = Mode::QwenCall,
                NativeToolFormat::GlmArgumentTags if index == 0 => {
                    self.name_buf.clear();
                    self.mode = Mode::GlmName;
                }
                NativeToolFormat::Dsml { .. } if !markers[index].starts_with("</") => {
                    // Only an outer open marker enters a frame; every close in
                    // the text set starts with `</` and is drained below
                    // without becoming content, as the frozen TC-034 row
                    // requires.
                    self.dsml_invokes = 0;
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

    fn step_qwen_call(&mut self, events: &mut Vec<NativeEvent>) -> Result<bool, NativeParseError> {
        self.consume_ws();
        if self.buf.is_empty() {
            return Ok(false);
        }
        let markers = ["<function=", "</tool_call>", "<tool_call>"];
        if let Some((pos, len, index)) = find_marker(&self.buf, &self.kinds, &markers) {
            if !self.buf[..pos].trim().is_empty() {
                return Err(self.fail_emit(AMBIGUOUS));
            }
            if index != 0 {
                return Err(self.fail_finish(CONTRADICTORY));
            }
            let after = pos + len;
            let Some(close) = self.buf[after..].find('>') else {
                return Ok(false);
            };
            let name = self.buf[after..after + close].trim().to_owned();
            self.drain_buf(after + close + 1);
            if name.is_empty() {
                return Err(self.fail_emit(AMBIGUOUS));
            }
            self.begin_call(name, events)?;
            self.mode = Mode::QwenFunction;
            Ok(true)
        } else {
            let safe = safe_prefix_len(&self.buf, &self.kinds, &markers);
            if !self.buf[..safe].trim().is_empty() {
                return Err(self.fail_emit(AMBIGUOUS));
            }
            self.drain_buf(safe);
            Ok(false)
        }
    }

    fn step_qwen_function(&mut self) -> Result<bool, NativeParseError> {
        self.consume_ws();
        if self.buf.is_empty() {
            return Ok(false);
        }
        let markers = [
            "<parameter=",
            "</function>",
            "<function=",
            "</tool_call>",
            "</parameter>",
        ];
        if let Some((pos, len, index)) = find_marker(&self.buf, &self.kinds, &markers) {
            if !self.buf[..pos].trim().is_empty() {
                return Err(self.fail_emit(AMBIGUOUS));
            }
            match index {
                0 => {
                    let after = pos + len;
                    let Some(close) = self.buf[after..].find('>') else {
                        return Ok(false);
                    };
                    let key = self.buf[after..after + close].trim().to_owned();
                    self.drain_buf(after + close + 1);
                    if key.is_empty() {
                        return Err(self.fail_emit(AMBIGUOUS));
                    }
                    self.key = key;
                    self.raw.clear();
                    self.mode = Mode::QwenValue;
                    Ok(true)
                }
                1 => {
                    self.drain_buf(pos + len);
                    self.mode = Mode::QwenAfterFunction;
                    Ok(true)
                }
                _ => Err(self.fail_finish(CONTRADICTORY)),
            }
        } else {
            let safe = safe_prefix_len(&self.buf, &self.kinds, &markers);
            if !self.buf[..safe].trim().is_empty() {
                return Err(self.fail_emit(AMBIGUOUS));
            }
            self.drain_buf(safe);
            Ok(false)
        }
    }

    fn step_qwen_after_function(
        &mut self,
        events: &mut Vec<NativeEvent>,
    ) -> Result<bool, NativeParseError> {
        self.consume_ws();
        if self.buf.is_empty() {
            return Ok(false);
        }
        let markers = ["</tool_call>", "</function>", "<function=", "</parameter>"];
        if let Some((pos, len, index)) = find_marker(&self.buf, &self.kinds, &markers) {
            if !self.buf[..pos].trim().is_empty() {
                return Err(self.fail_emit(AMBIGUOUS));
            }
            if index != 0 {
                return Err(self.fail_finish(CONTRADICTORY));
            }
            self.drain_buf(pos + len);
            self.finish_call(events)?;
            self.mode = Mode::Text;
            Ok(true)
        } else {
            let safe = safe_prefix_len(&self.buf, &self.kinds, &markers);
            if !self.buf[..safe].trim().is_empty() {
                return Err(self.fail_emit(AMBIGUOUS));
            }
            self.drain_buf(safe);
            Ok(false)
        }
    }

    fn step_qwen_value(&mut self, events: &mut Vec<NativeEvent>) -> Result<bool, NativeParseError> {
        let close = ["</parameter>"];
        if let Some((pos, len, _)) = find_marker(&self.buf, &self.kinds, &close) {
            let piece = self.buf[..pos].to_owned();
            self.drain_buf(pos + len);
            self.stream_value_chunk(&piece, events)?;
            let key = std::mem::take(&mut self.key);
            let value = self.finish_value_stream(&key, events)?;
            self.push_argument(key, value);
            self.mode = Mode::QwenFunction;
            Ok(true)
        } else {
            let safe = safe_prefix_len(&self.buf, &self.kinds, &close);
            let piece = self.buf[..safe].to_owned();
            self.drain_buf(safe);
            self.stream_value_chunk(&piece, events)?;
            Ok(false)
        }
    }

    fn step_glm_name(&mut self, events: &mut Vec<NativeEvent>) -> Result<bool, NativeParseError> {
        let markers = ["<arg_key>", "</tool_call>"];
        if let Some((pos, len, index)) = find_marker(&self.buf, &self.kinds, &markers) {
            self.name_buf.push_str(&self.buf[..pos]);
            self.drain_buf(pos + len);
            let name = self.name_buf.trim().to_owned();
            self.name_buf.clear();
            if name.is_empty() {
                return Err(self.fail_emit(AMBIGUOUS));
            }
            self.begin_call(name, events)?;
            if index == 0 {
                self.key.clear();
                self.mode = Mode::GlmKey;
            } else {
                self.finish_call(events)?;
                self.mode = Mode::Text;
            }
            Ok(true)
        } else {
            let safe = safe_prefix_len(&self.buf, &self.kinds, &markers);
            self.name_buf.push_str(&self.buf[..safe]);
            self.drain_buf(safe);
            Ok(false)
        }
    }

    fn step_glm_key(&mut self) -> Result<bool, NativeParseError> {
        let close = ["</arg_key>"];
        if let Some((pos, len, _)) = find_marker(&self.buf, &self.kinds, &close) {
            self.key.push_str(&self.buf[..pos]);
            self.drain_buf(pos + len);
            let key = self.key.trim().to_owned();
            self.key = key;
            if self.key.is_empty() {
                return Err(self.fail_emit(AMBIGUOUS));
            }
            self.mode = Mode::GlmValueStart;
            Ok(true)
        } else {
            let safe = safe_prefix_len(&self.buf, &self.kinds, &close);
            self.key.push_str(&self.buf[..safe]);
            self.drain_buf(safe);
            Ok(false)
        }
    }

    fn step_glm_value_start(&mut self) -> Result<bool, NativeParseError> {
        self.consume_ws();
        if self.buf.is_empty() {
            return Ok(false);
        }
        let markers = ["<arg_value>", "</tool_call>", "<arg_key>"];
        if let Some((pos, len, index)) = find_marker(&self.buf, &self.kinds, &markers) {
            if !self.buf[..pos].trim().is_empty() || index != 0 {
                return Err(self.fail_emit(AMBIGUOUS));
            }
            self.drain_buf(pos + len);
            self.raw.clear();
            self.mode = Mode::GlmValue;
            Ok(true)
        } else {
            let safe = safe_prefix_len(&self.buf, &self.kinds, &markers);
            if !self.buf[..safe].trim().is_empty() {
                return Err(self.fail_emit(AMBIGUOUS));
            }
            self.drain_buf(safe);
            Ok(false)
        }
    }

    fn step_glm_value(&mut self, events: &mut Vec<NativeEvent>) -> Result<bool, NativeParseError> {
        let close = ["</arg_value>"];
        if let Some((pos, len, _)) = find_marker(&self.buf, &self.kinds, &close) {
            let piece = self.buf[..pos].to_owned();
            self.drain_buf(pos + len);
            self.stream_value_chunk(&piece, events)?;
            let key = std::mem::take(&mut self.key);
            let value = self.finish_value_stream(&key, events)?;
            self.push_argument(key, value);
            self.mode = Mode::GlmArgs;
            Ok(true)
        } else {
            let safe = safe_prefix_len(&self.buf, &self.kinds, &close);
            let piece = self.buf[..safe].to_owned();
            self.drain_buf(safe);
            self.stream_value_chunk(&piece, events)?;
            Ok(false)
        }
    }

    fn step_glm_args(&mut self, events: &mut Vec<NativeEvent>) -> Result<bool, NativeParseError> {
        self.consume_ws();
        if self.buf.is_empty() {
            return Ok(false);
        }
        let markers = ["<arg_key>", "</tool_call>", "</arg_value>", "</arg_key>"];
        if let Some((pos, len, index)) = find_marker(&self.buf, &self.kinds, &markers) {
            if !self.buf[..pos].trim().is_empty() {
                // A stray argument close is a malformed frame; arbitrary prose
                // before the tool-call close contradicts the frame.
                return if index == 1 {
                    Err(self.fail_finish(CONTRADICTORY))
                } else {
                    Err(self.fail_emit(AMBIGUOUS))
                };
            }
            match index {
                0 => {
                    self.drain_buf(pos + len);
                    self.key.clear();
                    self.mode = Mode::GlmKey;
                }
                1 => {
                    self.drain_buf(pos + len);
                    self.finish_call(events)?;
                    self.mode = Mode::Text;
                }
                _ => return Err(self.fail_emit(AMBIGUOUS)),
            }
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn step_dsml_outer(&mut self, events: &mut Vec<NativeEvent>) -> Result<bool, NativeParseError> {
        self.consume_ws();
        if self.buf.is_empty() {
            return Ok(false);
        }
        let Some((pos, len, is_invoke)) =
            find_either_marker(&self.buf, &self.kinds, DSML_INVOKE_OPEN, DSML_OUTER_CLOSE)
        else {
            let safe =
                safe_prefix_len_either(&self.buf, &self.kinds, DSML_INVOKE_OPEN, DSML_OUTER_CLOSE);
            if !self.buf[..safe].trim().is_empty() {
                return Err(self.fail_emit(AMBIGUOUS));
            }
            self.drain_buf(safe);
            return Ok(false);
        };
        if !self.buf[..pos].trim().is_empty() {
            return Err(self.fail_emit(AMBIGUOUS));
        }
        if !is_invoke {
            // A frame that closes without ever opening an invoke is malformed:
            // the text after the open marker is not ordinary content.
            if self.dsml_invokes == 0 {
                return Err(self.fail_emit(AMBIGUOUS));
            }
            self.drain_buf(pos + len);
            self.mode = Mode::Text;
            return Ok(true);
        }
        let Some(close) = find_tag_end(&self.buf[pos..]) else {
            return Ok(false);
        };
        let end = pos + close;
        let attrs = parse_attrs(&self.buf[pos + len..end]);
        self.drain_buf(end + 1);
        let Some(attrs) = attrs else {
            return Err(self.fail_emit(AMBIGUOUS));
        };
        if attrs.name_count > 1 {
            return Err(self.fail_finish(CONTRADICTORY));
        }
        let Some(name) = attrs.name.filter(|name| !name.is_empty()) else {
            return Err(self.fail_emit(AMBIGUOUS));
        };
        self.begin_call(name, events)?;
        self.dsml_invokes += 1;
        self.mode = Mode::DsmlInvoke;
        Ok(true)
    }

    fn step_dsml_invoke(
        &mut self,
        events: &mut Vec<NativeEvent>,
    ) -> Result<bool, NativeParseError> {
        self.consume_ws();
        if self.buf.is_empty() {
            return Ok(false);
        }
        let Some((pos, len, is_parameter)) = find_either_marker(
            &self.buf,
            &self.kinds,
            DSML_PARAMETER_OPEN,
            DSML_INVOKE_CLOSE,
        ) else {
            let safe = safe_prefix_len_either(
                &self.buf,
                &self.kinds,
                DSML_PARAMETER_OPEN,
                DSML_INVOKE_CLOSE,
            );
            if !self.buf[..safe].trim().is_empty() {
                return Err(self.fail_emit(AMBIGUOUS));
            }
            self.drain_buf(safe);
            return Ok(false);
        };
        if !self.buf[..pos].trim().is_empty() {
            return Err(self.fail_emit(AMBIGUOUS));
        }
        if !is_parameter {
            self.drain_buf(pos + len);
            self.finish_call(events)?;
            self.mode = Mode::DsmlOuter;
            return Ok(true);
        }
        let Some(close) = find_tag_end(&self.buf[pos..]) else {
            return Ok(false);
        };
        let end = pos + close;
        let attrs = parse_attrs(&self.buf[pos + len..end]);
        self.drain_buf(end + 1);
        let Some(attrs) = attrs else {
            return Err(self.fail_emit(AMBIGUOUS));
        };
        if attrs.name_count > 1 {
            return Err(self.fail_finish(CONTRADICTORY));
        }
        let Some(name) = attrs.name.filter(|name| !name.is_empty()) else {
            return Err(self.fail_emit(AMBIGUOUS));
        };
        self.key = name;
        self.raw.clear();
        self.string_literal = attrs.string == Some(true);
        self.mode = Mode::DsmlValue;
        Ok(true)
    }

    fn step_dsml_value(&mut self, events: &mut Vec<NativeEvent>) -> Result<bool, NativeParseError> {
        let close = DSML_PARAMETER_CLOSE;
        if let Some((pos, len, _)) = find_marker(&self.buf, &self.kinds, close) {
            let piece = self.buf[..pos].to_owned();
            self.drain_buf(pos + len);
            self.stream_value_chunk(&piece, events)?;
            let key = std::mem::take(&mut self.key);
            let value = self.finish_value_stream(&key, events)?;
            self.push_argument(key, value);
            self.mode = Mode::DsmlInvoke;
            Ok(true)
        } else {
            let safe = safe_prefix_len(&self.buf, &self.kinds, close);
            let piece = self.buf[..safe].to_owned();
            self.drain_buf(safe);
            self.stream_value_chunk(&piece, events)?;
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
        if chunk.is_empty() {
            return Ok(());
        }
        let mut data = chunk;
        let pending = {
            let out = self.value_output.as_mut().expect("initialised above");
            std::mem::take(&mut out.pending)
        };
        if !pending.is_empty() {
            self.emit_value_content(&pending, events);
        }
        let skip_leading = {
            let out = self.value_output.as_mut().expect("initialised above");
            std::mem::replace(&mut out.skip_leading_newline, false)
        };
        if skip_leading {
            if let Some(rest) = data.strip_prefix('\n') {
                data = rest;
            }
            if data.is_empty() {
                return Ok(());
            }
        }
        let hold_trailing = self
            .value_output
            .as_ref()
            .expect("initialised above")
            .hold_trailing_newline;
        if hold_trailing {
            let last = data
                .char_indices()
                .next_back()
                .map(|(index, _)| index)
                .unwrap_or(0);
            if last > 0 {
                self.emit_value_content(&data[..last], events);
            }
            self.value_output
                .as_mut()
                .expect("initialised above")
                .pending
                .push_str(&data[last..]);
        } else {
            self.emit_value_content(data, events);
        }
        Ok(())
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
        let typed_buffer = schema_needs_typed_buffer(self.value_schema(index, &self.key));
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
        let mut delta = String::new();
        if call_state.emitted_args > 0 {
            delta.push_str(if dsml { ", " } else { "," });
        }
        delta.push_str(&serde_json::to_string(&self.key).unwrap_or_else(|_| "\"\"".into()));
        delta.push_str(if dsml { ": " } else { ":" });
        call_state.emitted_args += 1;
        events.push(NativeEvent::ToolArguments { index, delta });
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
            ValueOutputKind::Probe => {
                let (decision, probe) = {
                    let out = self.value_output.as_mut().expect("present above");
                    out.probe.push_str(text);
                    (probe_decision(&out.probe), out.probe.clone())
                };
                match decision {
                    ProbeDecision::Keep => {}
                    ProbeDecision::String => {
                        let out = self.value_output.as_mut().expect("present above");
                        out.kind = ValueOutputKind::String;
                        out.probe.clear();
                        self.push_argument_fragment(index, "\"", events);
                        self.push_string_body(index, &probe, events);
                    }
                    ProbeDecision::Buffered => {
                        let out = self.value_output.as_mut().expect("present above");
                        out.kind = ValueOutputKind::Buffered;
                        out.probe.clear();
                    }
                }
            }
            ValueOutputKind::String => self.push_string_body(index, text, events),
            ValueOutputKind::Buffered => {}
        }
    }

    fn finish_value_stream(
        &mut self,
        key: &str,
        events: &mut Vec<NativeEvent>,
    ) -> Result<Value, NativeParseError> {
        self.ensure_value_output(events);
        let drop_pending = {
            let out = self.value_output.as_ref().expect("initialised above");
            out.hold_trailing_newline && out.pending == "\n"
        };
        let pending = {
            let out = self.value_output.as_mut().expect("initialised above");
            if drop_pending {
                out.pending.clear();
                String::new()
            } else {
                std::mem::take(&mut out.pending)
            }
        };
        if !pending.is_empty() {
            self.emit_value_content(&pending, events);
        }
        self.flush_string_body(events);
        let out = self.value_output.take().expect("initialised above");
        let raw = std::mem::take(&mut self.raw);
        let text = self.value_text(&raw).to_owned();
        // The value kind is part of the wire contract, not a hint: once a
        // String was committed the early opening quote and body are already
        // published, so close must keep exactly that string. Re-parsing the
        // raw text here would turn `42 ` into the number 42 and make the
        // buffered call disagree with the SSE deltas. Only a Probe that never
        // committed and a Buffered composite/typed value use the typed parser.
        let value = match out.kind {
            ValueOutputKind::String => Value::String(text.clone()),
            _ => match self.config.format {
                NativeToolFormat::QwenCoder { .. } => self.qwen_value(&raw)?,
                NativeToolFormat::GlmArgumentTags => self.glm_value(&raw)?,
                NativeToolFormat::Dsml { .. } => self.dsml_value(&raw)?,
            },
        };
        // The declared parameters schema guides the tag-to-JSON conversion.
        // Explicitly typed non-string scalars (boolean/integer/number/null)
        // are buffered until this close, so the conversion runs on the same
        // raw text the reference converts and the final arguments and the
        // streamed deltas stay identical. String-typed values (including the
        // token `null`) keep their raw text, and untyped/empty schemas keep the
        // historical typed heuristic. A String that was already published as a
        // quoted string keeps its wire form when the schema would produce a
        // non-string; that can only happen for the parser's whitespace-held
        // probe edge and never changes the type after the quote was emitted.
        let schema = self.value_schema(out.call, key).cloned();
        let value = match (out.kind, schema.as_ref()) {
            (_, None) => value,
            (ValueOutputKind::String, Some(schema)) => {
                let converted = schema_parameter_value(&text, Some(schema));
                if converted.is_string() {
                    converted
                } else {
                    value
                }
            }
            (ValueOutputKind::Probe, Some(schema)) if value.is_string() => {
                let converted = schema_parameter_value(&text, Some(schema));
                if converted.is_string() {
                    converted
                } else {
                    value
                }
            }
            (_, Some(schema)) => schema_parameter_value(&text, Some(schema)),
        };
        let index = out.call;
        match out.kind {
            ValueOutputKind::String => {
                self.push_argument_fragment(index, "\"", events);
            }
            ValueOutputKind::Probe => match &value {
                Value::String(text) => {
                    // Nothing was published for a Probe that stayed uncommitted,
                    // so the whole quoted string can be emitted here. This also
                    // covers a schema conversion that turns a typed scalar into
                    // a string (a nested `null` under `"type":"string"`).
                    let quoted = serde_json::to_string(text).unwrap_or_else(|_| "\"\"".into());
                    self.push_argument_fragment(index, &quoted, events);
                }
                other => {
                    let text = serde_json::to_string(other).unwrap_or_else(|_| "null".into());
                    self.push_argument_fragment(index, &text, events);
                }
            },
            ValueOutputKind::Buffered => {
                let text = serde_json::to_string(&value).unwrap_or_else(|_| "null".into());
                self.push_argument_fragment(index, &text, events);
            }
        }
        Ok(value)
    }

    fn push_string_body(&mut self, _index: usize, text: &str, events: &mut Vec<NativeEvent>) {
        let mut rest = text;
        let mut rest_chars = rest.chars().count();
        while rest_chars > 0 {
            let (need, buffered) = {
                let out = self.value_output.as_ref().expect("value output");
                (STRING_FRAGMENT_CHARS - out.body_chars, out.body_chars)
            };
            if rest_chars < need {
                let out = self.value_output.as_mut().expect("value output");
                out.body.push_str(rest);
                out.body_chars += rest_chars;
                return;
            }
            let cut = rest
                .char_indices()
                .nth(need)
                .map(|(index, _)| index)
                .unwrap_or(rest.len());
            let (piece, tail) = rest.split_at(cut);
            let fragment = if buffered > 0 {
                let out = self.value_output.as_mut().expect("value output");
                out.body.push_str(piece);
                out.body_chars = 0;
                std::mem::take(&mut out.body)
            } else {
                piece.to_owned()
            };
            self.push_string_fragment(&fragment, events);
            rest = tail;
            rest_chars -= need;
        }
    }

    fn push_string_fragment(&mut self, piece: &str, events: &mut Vec<NativeEvent>) {
        if piece.is_empty() {
            return;
        }
        let Some(index) = self.value_output.as_ref().map(|out| out.call) else {
            return;
        };
        let quoted = serde_json::to_string(piece).unwrap_or_else(|_| "\"\"".into());
        let body = quoted.get(1..quoted.len().saturating_sub(1)).unwrap_or("");
        self.push_argument_fragment(index, body, events);
    }

    fn flush_string_body(&mut self, events: &mut Vec<NativeEvent>) {
        let Some(out) = self.value_output.as_mut() else {
            return;
        };
        if out.body_chars == 0 {
            return;
        }
        out.body_chars = 0;
        let piece = std::mem::take(&mut out.body);
        self.push_string_fragment(&piece, events);
    }

    fn push_argument_fragment(&mut self, index: usize, delta: &str, events: &mut Vec<NativeEvent>) {
        if !delta.is_empty() {
            events.push(NativeEvent::ToolArguments {
                index,
                delta: delta.to_owned(),
            });
        }
    }

    fn begin_call(
        &mut self,
        name: String,
        events: &mut Vec<NativeEvent>,
    ) -> Result<(), NativeParseError> {
        if !self.config.allow_parallel && !self.calls.is_empty() {
            return Err(self.fail_emit(PARALLEL));
        }
        if let Some(declared) = &self.config.declared_tools {
            if !declared.iter().any(|declared| declared == &name) {
                return Err(self.fail_finish(format!("undeclared tool {name}")));
            }
        }
        if let Some(selected) = &self.config.selected_tool {
            if selected != &name {
                return Err(self.fail_finish(format!("tool_choice selects {name}")));
            }
        }
        let index = self.calls.len();
        self.calls.push(CallState {
            name: name.clone(),
            args: Map::new(),
            arguments: None,
            ended: false,
            emitted_args: 0,
        });
        events.push(NativeEvent::ToolBegin { index, name });
        events.push(NativeEvent::ToolArguments {
            index,
            delta: "{".to_owned(),
        });
        Ok(())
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
        // Every value was published append-only while it arrived (the key
        // prefix at value start, then string fragments or one canonical typed
        // value at close). Only the object close remains here.
        events.push(NativeEvent::ToolArguments {
            index,
            delta: "}".to_owned(),
        });
        let call = &mut self.calls[index];
        call.arguments = Some(arguments);
        call.ended = true;
        events.push(NativeEvent::ToolEnd { index });
        Ok(())
    }

    fn push_argument(&mut self, key: String, value: Value) {
        if let Some(call) = self.calls.last_mut() {
            call.args.insert(key, value);
        }
    }

    /// The value text after the grammar's own wrapping rules, before any
    /// typed/string decision. Streaming and buffered closure both use it.
    fn value_text<'a>(&self, raw: &'a str) -> &'a str {
        match &self.config.format {
            NativeToolFormat::QwenCoder {
                wrapping_newlines: true,
                ..
            } => {
                let text = raw.strip_prefix('\n').unwrap_or(raw);
                text.strip_suffix('\n').unwrap_or(text)
            }
            _ => raw,
        }
    }

    fn qwen_value(&mut self, raw: &str) -> Result<Value, NativeParseError> {
        let text = self.value_text(raw);
        match typed_value(text, false, false) {
            Ok(value) => Ok(value),
            Err(()) => Err(self.fail_finish(INVALID_JSON)),
        }
    }

    fn glm_value(&mut self, raw: &str) -> Result<Value, NativeParseError> {
        match typed_value(raw, false, false) {
            Ok(value) => Ok(value),
            Err(()) => Err(self.fail_finish(INVALID_JSON)),
        }
    }

    fn dsml_value(&mut self, raw: &str) -> Result<Value, NativeParseError> {
        match typed_value(raw, true, self.string_literal) {
            Ok(value) => Ok(value),
            Err(()) => Err(self.fail_finish(INVALID_JSON)),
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

    fn emit_content_prefix(&mut self, bytes: usize, events: &mut Vec<NativeEvent>) {
        if bytes == 0 {
            return;
        }
        let prefix = self.buf[..bytes].to_owned();
        for ch in prefix.chars() {
            self.content.push(ch);
            events.push(NativeEvent::Content(ch.to_string()));
        }
        self.drain_buf(bytes);
    }

    fn emit_reasoning_prefix(&mut self, bytes: usize, events: &mut Vec<NativeEvent>) {
        if bytes == 0 {
            return;
        }
        let prefix = self.buf[..bytes].to_owned();
        for ch in prefix.chars() {
            self.reasoning.push(ch);
            events.push(NativeEvent::Reasoning(ch.to_string()));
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

/// Buffered helper: feed the whole text then finish.
pub fn parse_native(config: ParserConfig, text: &str) -> Result<ParsedOutput, NativeParseError> {
    let mut parser = NativeParser::new(config);
    parser.feed(text)?;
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
    for segment in segments {
        parser.feed_kind(&segment.text, segment.added)?;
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
/// byte-identical to the concatenated streamed fragments.
fn dsml_arguments(args: &Map<String, Value>) -> String {
    let mut out = String::from("{");
    for (index, (key, value)) in args.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        out.push_str(&serde_json::to_string(key).unwrap_or_else(|_| "\"\"".to_owned()));
        out.push_str(": ");
        out.push_str(&serde_json::to_string(value).unwrap_or_else(|_| "null".to_owned()));
    }
    out.push('}');
    out
}

// Every accepted DSML tag spelling.
//
// The official DeepSeek 4.1 encoder declares `tag_separator = " "` and writes
// `<｜DSML｜ calls>` / `<｜DSML｜ invoke...>`; older model output and Ember
// releases use the unspaced `<｜DSML｜tool_calls>` family. Both families (and
// the space-only mix the old Ember composer produced) are accepted no matter
// which separator the package declares, so one package reads either encoder's
// bytes. The declared separator only documents what the encoder emits.
const DSML_OUTER_CLOSE: &[&str] = &[
    "</｜DSML｜ calls>",
    "</｜DSML｜calls>",
    "</｜DSML｜ tool_calls>",
    "</｜DSML｜tool_calls>",
];
const DSML_INVOKE_OPEN: &[&str] = &["<｜DSML｜ invoke", "<｜DSML｜invoke"];
const DSML_INVOKE_CLOSE: &[&str] = &["</｜DSML｜ invoke>", "</｜DSML｜invoke>"];
const DSML_PARAMETER_OPEN: &[&str] = &["<｜DSML｜ parameter", "<｜DSML｜parameter"];
const DSML_PARAMETER_CLOSE: &[&str] = &["</｜DSML｜ parameter>", "</｜DSML｜parameter>"];

const QWEN_TEXT_MARKERS: &[&str] = &["<tool_call>", "</tool_call>"];

/// DSML markers recognized in ordinary text. The outer opens start a frame;
/// stray closes are recognized so they can be dropped rather than published
/// as content (the frozen TC-034 "extra close frame" row expects no content).
const DSML_TEXT_MARKERS: &[&str] = &[
    "<｜DSML｜ calls>",
    "<｜DSML｜calls>",
    "<｜DSML｜ tool_calls>",
    "<｜DSML｜tool_calls>",
    "</｜DSML｜ calls>",
    "</｜DSML｜calls>",
    "</｜DSML｜ tool_calls>",
    "</｜DSML｜tool_calls>",
    "</｜DSML｜ invoke>",
    "</｜DSML｜invoke>",
    "</｜DSML｜ parameter>",
    "</｜DSML｜parameter>",
];

/// Markers recognized in ordinary text. An outer open starts a tool frame; a
/// stray close is suppressed after a completed frame, preserving TC-034.
fn text_markers(format: &NativeToolFormat) -> &'static [&'static str] {
    match format {
        NativeToolFormat::Dsml { .. } => DSML_TEXT_MARKERS,
        NativeToolFormat::QwenCoder { .. } | NativeToolFormat::GlmArgumentTags => QWEN_TEXT_MARKERS,
    }
}

/// The one added-vocabulary token inside a DSML tag.
const DSML_TOKEN: &str = "｜DSML｜";

/// Whether the marker byte at `offset` belongs to a special-token span.
///
/// `<think>` and `</think>` are whole added tokens. Every DSML marker carries
/// the `｜DSML｜` added token between its plain `<`/`</` and the rest of its
/// spelling. Qwen and GLM markers are entirely plain bytes.
fn marker_byte_special(marker: &str, offset: usize) -> bool {
    if matches!(marker, "<think>" | "</think>") {
        return true;
    }
    match marker.find(DSML_TOKEN) {
        Some(start) => offset >= start && offset < start + DSML_TOKEN.len(),
        None => false,
    }
}

/// Whether one byte's provenance can stand in for a marker segment. A plain
/// byte never satisfies a special span, and an added token never satisfies a
/// plain segment; `Either` (text with no token boundaries) satisfies both.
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
    marker.char_indices().all(|(offset, _)| {
        provenance_fits(kinds[pos + offset], marker_byte_special(marker, offset))
    })
}

/// Whether the buffer suffix at `index` is a provenance-compatible prefix of
/// `marker`: a future chunk could still complete it as a control marker.
fn partial_marker_fits(kinds: &[Provenance], s: &str, index: usize, marker: &str) -> bool {
    let suffix = &s[index..];
    if !marker.starts_with(suffix) {
        return false;
    }
    marker
        .char_indices()
        .take_while(|(offset, _)| *offset < suffix.len())
        .all(|(offset, _)| {
            provenance_fits(kinds[index + offset], marker_byte_special(marker, offset))
        })
}

/// Earliest provenance-matching marker, preferring the longest marker at the
/// same position. An occurrence whose bytes do not fit the marker's plain and
/// special segments is skipped so a later spelling can still match.
fn find_marker<S: AsRef<str>>(
    s: &str,
    kinds: &[Provenance],
    markers: &[S],
) -> Option<(usize, usize, usize)> {
    let mut best: Option<(usize, usize, usize)> = None;
    for (index, marker) in markers.iter().enumerate() {
        let marker = marker.as_ref();
        let mut from = 0;
        while let Some(relative) = s[from..].find(marker) {
            let pos = from + relative;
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

/// Longest suffix that could still become one of `markers` with a compatible
/// provenance.
fn safe_prefix_len<S: AsRef<str>>(s: &str, kinds: &[Provenance], markers: &[S]) -> usize {
    for (index, _) in s.char_indices().rev() {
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
    match (
        find_marker(s, kinds, first).map(|(pos, len, _)| (pos, len, true)),
        find_marker(s, kinds, second).map(|(pos, len, _)| (pos, len, false)),
    ) {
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
    if matches!(first, '{' | '[' | '"') {
        return ProbeDecision::Buffered;
    }
    for literal in ["true", "false", "null"] {
        if let Some(rest) = text.strip_prefix(literal) {
            // Only the exact literal is a stable scalar. Trailing whitespace is
            // content, just as it is for a number: committing a string here
            // and then parsing it back as a boolean at close would silently
            // retrofit the type after the opening quote was published.
            return if rest.is_empty() {
                ProbeDecision::Keep
            } else {
                ProbeDecision::String
            };
        } else if literal.starts_with(text) {
            return ProbeDecision::Keep;
        }
    }
    if first == '-' || first.is_ascii_digit() {
        return if json_number_prefix(text) {
            ProbeDecision::Keep
        } else {
            ProbeDecision::String
        };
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

fn typed_value(text: &str, json_only: bool, string_literal: bool) -> Result<Value, ()> {
    if string_literal {
        return Ok(Value::String(text.to_owned()));
    }
    match serde_json::from_str::<Value>(text) {
        Ok(value) => Ok(value),
        Err(_) if json_only || looks_like_json(text.trim()) => Err(()),
        Err(_) => Ok(Value::String(text.to_owned())),
    }
}

fn integer_value(raw: &str) -> Option<Value> {
    let raw = raw.trim();
    raw.parse::<i64>()
        .ok()
        .map(Value::from)
        .or_else(|| raw.parse::<u64>().ok().map(Value::from))
}

/// Collect the scalar kinds a schema declares, in the order the official
/// parser tries them. A missing or empty `type` contributes no kind, so the
/// caller keeps the historical typed-value path; only an explicit `type` can
/// select string coercion. `anyOf`/`oneOf`/`allOf` branches recurse, so a union
/// of explicitly typed alternatives still guides conversion.
fn parameter_types<'a>(schema: Option<&'a Value>, kinds: &mut Vec<&'a str>) {
    let Some(schema) = schema else {
        return;
    };
    let before_type = kinds.len();
    match schema.get("type") {
        Some(Value::String(kind)) => kinds.push(kind),
        Some(Value::Array(types)) => kinds.extend(types.iter().filter_map(Value::as_str)),
        _ => {}
    }
    let typed_here = kinds.len() > before_type;
    if typed_here {
        if let Some(values) = schema.get("enum").and_then(Value::as_array) {
            kinds.extend(values.iter().map(|value| match value {
                Value::Null => "null",
                Value::Bool(_) => "boolean",
                Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
                Value::Number(_) => "number",
                Value::String(_) => "string",
                Value::Array(_) => "array",
                Value::Object(_) => "object",
            }));
        }
    }
    for key in ["anyOf", "oneOf", "allOf"] {
        if let Some(branches) = schema.get(key).and_then(Value::as_array) {
            for branch in branches {
                parameter_types(Some(branch), kinds);
            }
        }
    }
}

/// Whether the declared kinds can convert raw text to a non-string JSON value
/// at the parameter close. Such a value cannot be published as a string while
/// it streams: the close could only accept the conversion by disagreeing with
/// the already-emitted quote and body, so the value is buffered instead.
fn schema_needs_typed_buffer(schema: Option<&Value>) -> bool {
    let mut kinds = Vec::new();
    parameter_types(schema, &mut kinds);
    kinds
        .iter()
        .any(|kind| matches!(kind, &"boolean" | &"integer" | &"number" | &"null"))
}

/// The official schema-guided scalar conversion: try the declared kinds in the
/// reference's order, then retain the parsed value (non-strict), then the raw
/// text as a string.
fn scalar_parameter_value(raw: &str, schema: Option<&Value>) -> Value {
    let mut kinds = Vec::new();
    parameter_types(schema, &mut kinds);
    let parsed = serde_json::from_str::<Value>(raw);
    let mut value = None;
    for kind in [
        "null", "integer", "number", "boolean", "object", "array", "string",
    ] {
        if !kinds.contains(&kind) {
            continue;
        }
        value = match kind {
            "null" if raw.eq_ignore_ascii_case("null") => Some(Value::Null),
            "integer" => integer_value(raw),
            "number" => parsed
                .as_ref()
                .ok()
                .filter(|value| value.is_number())
                .cloned()
                .or_else(|| integer_value(raw))
                .or_else(|| {
                    raw.trim()
                        .parse::<f64>()
                        .ok()
                        .and_then(serde_json::Number::from_f64)
                        .map(Value::Number)
                }),
            "boolean" => match raw.trim().to_ascii_lowercase().as_str() {
                "true" | "1" => Some(Value::Bool(true)),
                "false" | "0" => Some(Value::Bool(false)),
                _ => None,
            },
            "object" | "array" => parsed.as_ref().ok().cloned(),
            "string" => Some(Value::String(raw.into())),
            _ => None,
        };
        if value.is_some() {
            break;
        }
    }
    value
        .or_else(|| parsed.ok())
        .unwrap_or_else(|| Value::String(raw.into()))
}

/// Apply the declared property/items schema recursively, exactly as the pinned
/// reference does for ChatML tool parameters. A string-typed property keeps
/// the raw text, so a nested `null` under `"type":"string"` becomes `"null"`.
fn schema_parameter_value(raw: &str, schema: Option<&Value>) -> Value {
    let mut value = scalar_parameter_value(raw, schema);
    if let Some(schema) = schema {
        match &mut value {
            Value::Object(fields) => {
                for (key, value) in fields {
                    if let Some(property) = schema.get("properties").and_then(|p| p.get(key)) {
                        let raw = match value {
                            Value::String(text) => text.clone(),
                            _ => value.to_string(),
                        };
                        *value = schema_parameter_value(&raw, Some(property));
                    }
                }
            }
            Value::Array(items) => {
                if let Some(item_schema) = schema.get("items").filter(|v| v.is_object()) {
                    for value in items {
                        let raw = match value {
                            Value::String(text) => text.clone(),
                            _ => value.to_string(),
                        };
                        *value = schema_parameter_value(&raw, Some(item_schema));
                    }
                }
            }
            _ => {}
        }
    }
    value
}

fn looks_like_json(text: &str) -> bool {
    text.starts_with('{')
        || text.starts_with('[')
        || text.starts_with('"')
        || matches!(text, "true" | "false" | "null")
        || is_json_number(text)
}

fn is_json_number(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut index = 0;
    if bytes.is_empty() {
        return false;
    }
    if bytes[index] == b'-' {
        index += 1;
        if index == bytes.len() {
            return false;
        }
    }
    if bytes[index] == b'0' {
        index += 1;
    } else if bytes[index].is_ascii_digit() {
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            index += 1;
        }
    } else {
        return false;
    }
    if index < bytes.len() && bytes[index] == b'.' {
        index += 1;
        if index == bytes.len() || !bytes[index].is_ascii_digit() {
            return false;
        }
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            index += 1;
        }
    }
    if index < bytes.len() && matches!(bytes[index], b'e' | b'E') {
        index += 1;
        if index < bytes.len() && matches!(bytes[index], b'+' | b'-') {
            index += 1;
        }
        if index == bytes.len() || !bytes[index].is_ascii_digit() {
            return false;
        }
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            index += 1;
        }
    }
    index == bytes.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::{DecodedSegment, Tokenizer};
    use serde_json::Value;

    /// The exact official DeepSeek 4.1 spelling (`tag_separator = " "`): the
    /// outer frame is `<｜DSML｜ calls>`, and every nested tag carries the same
    /// separator, as helios emits it and the official parser tests pin it.
    const OFFICIAL_DSML_ONE: &str = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n\
        <｜DSML｜ parameter name=\"city\" string=\"true\">東京</｜DSML｜ parameter>\n\
        </｜DSML｜ invoke>\n</｜DSML｜ calls>";

    /// Two parallel official-spelled invokes in one outer frame, with a string
    /// and a typed scalar value.
    const OFFICIAL_DSML_TWO: &str = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n\
        <｜DSML｜ parameter name=\"city\" string=\"true\">東京</｜DSML｜ parameter>\n\
        </｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"lookup\">\
        <｜DSML｜ parameter name=\"n\" string=\"false\">3</｜DSML｜ parameter>\
        </｜DSML｜ invoke>\n</｜DSML｜ calls>";

    /// The legacy unspaced spelling of the same one-call frame.
    const LEGACY_DSML_ONE: &str = "<｜DSML｜tool_calls><｜DSML｜invoke name=\"lookup\">\
        <｜DSML｜parameter name=\"city\" string=\"true\">東京</｜DSML｜parameter>\
        </｜DSML｜invoke></｜DSML｜tool_calls>";

    fn dsml_format(tag_separator: &str) -> NativeToolFormat {
        NativeToolFormat::Dsml {
            tag_separator: tag_separator.to_owned(),
        }
    }

    fn parse_chunks(
        config: &ParserConfig,
        chunks: &[&str],
    ) -> (Vec<NativeEvent>, Result<ParsedOutput, NativeParseError>) {
        let mut parser = NativeParser::new(config.clone());
        let mut events = Vec::new();
        for chunk in chunks {
            match parser.feed(chunk) {
                Ok(mut produced) => events.append(&mut produced),
                Err(error) => return (events, Err(error)),
            }
        }
        (events, parser.finish())
    }

    #[test]
    fn dsml_official_spaced_literal_parses_one_call() {
        let output = parse_native(ParserConfig::new(dsml_format(" ")), OFFICIAL_DSML_ONE)
            .expect("official literal");
        assert_eq!(output.content, None, "no content fallback: {output:?}");
        assert_eq!(output.reasoning, None, "{output:?}");
        assert_eq!(output.calls.len(), 1, "{output:?}");
        assert_eq!(output.calls[0].name, "lookup");
        assert_eq!(output.calls[0].arguments, "{\"city\": \"東京\"}");
    }

    #[test]
    fn dsml_both_spellings_parse_with_either_declared_separator() {
        let expected = ParsedCall {
            name: "lookup".to_owned(),
            arguments: "{\"city\": \"東京\"}".to_owned(),
        };
        for separator in ["", " "] {
            let config = ParserConfig::new(dsml_format(separator));
            for literal in [OFFICIAL_DSML_ONE, LEGACY_DSML_ONE] {
                let output = parse_native(config.clone(), literal)
                    .unwrap_or_else(|error| panic!("{separator:?} {literal:?}: {error:?}"));
                assert_eq!(output.content, None, "{separator:?} {literal:?}");
                assert_eq!(
                    output.calls,
                    vec![expected.clone()],
                    "{separator:?} {literal:?}"
                );
            }
        }
    }

    #[test]
    fn dsml_official_literal_matches_at_every_split() {
        for separator in ["", " "] {
            let config = ParserConfig::new(dsml_format(separator));
            let (baseline_events, baseline_result) = parse_chunks(&config, &[OFFICIAL_DSML_TWO]);
            let baseline = baseline_result.expect("official literal baseline");
            assert_eq!(baseline.calls.len(), 2, "{baseline:?}");
            assert_eq!(baseline.content, None, "{baseline:?}");
            let splits = OFFICIAL_DSML_TWO
                .char_indices()
                .map(|(index, _)| index)
                .filter(|index| *index > 0)
                .chain([OFFICIAL_DSML_TWO.len()]);
            for split in splits {
                let label = format!("{separator:?} split at {split}");
                let (events, result) = parse_chunks(
                    &config,
                    &[&OFFICIAL_DSML_TWO[..split], &OFFICIAL_DSML_TWO[split..]],
                );
                assert_eq!(
                    result.as_ref().expect(&label),
                    &baseline,
                    "{label}: parsed output"
                );
                assert_eq!(events, baseline_events, "{label}: event stream");
            }
        }
    }

    #[test]
    fn dsml_official_buffered_and_incremental_arguments_agree() {
        let config = ParserConfig::new(dsml_format(" "));
        let buffered = parse_native(config.clone(), OFFICIAL_DSML_TWO).expect("buffered parse");
        assert_eq!(
            buffered
                .calls
                .iter()
                .map(|call| call.arguments.as_str())
                .collect::<Vec<_>>(),
            ["{\"city\": \"東京\"}", "{\"n\": 3}"]
        );
        let splits: Vec<usize> = OFFICIAL_DSML_TWO
            .char_indices()
            .map(|(index, _)| index)
            .skip(2)
            .step_by(5)
            .chain([OFFICIAL_DSML_TWO.len()])
            .collect();
        let mut starts = vec![0usize];
        starts.extend(splits);
        starts.dedup();
        let chunks: Vec<&str> = starts
            .windows(2)
            .map(|pair| &OFFICIAL_DSML_TWO[pair[0]..pair[1]])
            .collect();
        let (events, result) = parse_chunks(&config, &chunks);
        assert_eq!(result.expect("incremental parse"), buffered);
        let mut fragments = vec![String::new(); buffered.calls.len()];
        for event in events {
            if let NativeEvent::ToolArguments { index, delta } = event {
                fragments[index].push_str(&delta);
            }
        }
        for (index, call) in buffered.calls.iter().enumerate() {
            assert_eq!(fragments[index], call.arguments, "call {index} deltas");
        }
    }

    #[test]
    fn dsml_mixed_spellings_parse_within_one_frame() {
        let text = "<｜DSML｜ calls><｜DSML｜invoke name=\"lookup\">\
            <｜DSML｜ parameter name=\"city\" string=\"true\">東京</｜DSML｜parameter>\
            </｜DSML｜ invoke><｜DSML｜ invoke name=\"lookup\">\
            <｜DSML｜parameter name=\"n\" string=\"false\">3</｜DSML｜ parameter>\
            </｜DSML｜invoke></｜DSML｜ calls>";
        let output =
            parse_native(ParserConfig::new(dsml_format("")), text).expect("mixed spellings");
        assert_eq!(output.content, None, "{output:?}");
        assert_eq!(output.calls.len(), 2, "{output:?}");
        assert_eq!(output.calls[0].name, "lookup");
        assert_eq!(output.calls[0].arguments, "{\"city\": \"東京\"}");
        assert_eq!(output.calls[1].arguments, "{\"n\": 3}");
    }

    #[test]
    fn dsml_official_parallel_calls_have_contiguous_indices() {
        let (events, result) =
            parse_chunks(&ParserConfig::new(dsml_format(" ")), &[OFFICIAL_DSML_TWO]);
        let output = result.expect("parallel parse");
        assert_eq!(output.content, None, "{output:?}");
        assert_eq!(output.calls.len(), 2, "{output:?}");
        assert_eq!(output.calls[0].name, "lookup");
        assert_eq!(output.calls[1].name, "lookup");
        assert_eq!(output.calls[0].arguments, "{\"city\": \"東京\"}");
        assert_eq!(output.calls[1].arguments, "{\"n\": 3}");
        let indices = |pick: fn(&NativeEvent) -> Option<usize>| -> Vec<usize> {
            events.iter().filter_map(pick).collect()
        };
        assert_eq!(
            indices(|event| match event {
                NativeEvent::ToolBegin { index, .. } => Some(*index),
                _ => None,
            }),
            [0, 1]
        );
        assert_eq!(
            indices(|event| match event {
                NativeEvent::ToolEnd { index } => Some(*index),
                _ => None,
            }),
            [0, 1]
        );
    }

    #[test]
    fn dsml_malformed_official_frames_fail_closed() {
        let open = "<｜DSML｜ calls>";
        let close = "</｜DSML｜ calls>";
        let invoke = "<｜DSML｜ invoke name=\"lookup\">";
        let invoke_end = "</｜DSML｜ invoke>";
        let parameter = "<｜DSML｜ parameter name=\"n\" string=\"false\">3";
        let parameter_end = "</｜DSML｜ parameter>";
        let cases = [
            ("frame without an invoke", format!("{open}{close}")),
            (
                "invoke without its close",
                format!("{open}{invoke}{parameter}{parameter_end}{close}"),
            ),
            (
                "frame without its close",
                format!("{open}{invoke}{parameter}{parameter_end}{invoke_end}"),
            ),
            (
                "parameter without its close",
                format!("{open}{invoke}{parameter}"),
            ),
            (
                "invoke with an empty name",
                format!("{open}<｜DSML｜ invoke name=\"\">{invoke_end}{close}"),
            ),
            (
                "contradictory name attributes",
                format!("{open}<｜DSML｜ invoke name=\"a\" name=\"b\">{invoke_end}{close}"),
            ),
            (
                "prose before the invoke",
                format!("{open}oops{invoke}{invoke_end}{close}"),
            ),
            (
                "invoke header without a close",
                format!("{open}<｜DSML｜ invoke name=\"lookup\""),
            ),
            (
                "unclosed legacy frame",
                "<｜DSML｜tool_calls><｜DSML｜invoke name=\"lookup\">".to_owned(),
            ),
        ];
        for (label, text) in cases {
            for separator in ["", " "] {
                let error = parse_native(ParserConfig::new(dsml_format(separator)), &text)
                    .expect_err(label);
                assert!(
                    matches!(error.stage, NativeStage::Emit | NativeStage::Finish),
                    "{label}: {error:?}"
                );
                assert!(!error.message.is_empty(), "{label}");
            }
        }
    }

    #[test]
    fn qwen_wrapping_newlines_can_be_disabled() {
        let text = "<tool_call>\n<function=lookup>\n<parameter=query>\ncafé 世界\n\
                    </parameter>\n</function>\n</tool_call>";
        let wrapped = parse_native(
            ParserConfig::new(NativeToolFormat::QwenCoder {
                wrapping_newlines: true,
                terminal_markers: vec![],
            }),
            text,
        )
        .unwrap();
        assert_eq!(wrapped.calls[0].arguments, "{\"query\":\"café 世界\"}");
        let raw = parse_native(
            ParserConfig::new(NativeToolFormat::QwenCoder {
                wrapping_newlines: false,
                terminal_markers: vec![],
            }),
            text,
        )
        .unwrap();
        assert_eq!(raw.calls[0].arguments, "{\"query\":\"\\ncafé 世界\\n\"}");
    }

    /// Accepting RC1 integration: the tools schema declares `nullable` as
    /// `{"type":"string"}`. The model emits `null` for it inside a nested
    /// object; the official schema-guided converter returns the JSON string
    /// `"null"`, not JSON null. This regression fails on the parent parser
    /// (which JSON-decodes the nested object verbatim) and must stream the same
    /// converted arguments at every split.
    #[test]
    fn schema_guides_nested_string_typed_null_and_streams_identically() {
        let mut schemas = serde_json::Map::new();
        schemas.insert(
            "compute".to_owned(),
            serde_json::json!({
                "type": "object",
                "properties": {
                    "expr": {"type": "string"},
                    "options": {
                        "type": "object",
                        "properties": {
                            "scale": {"type": "number"},
                            "tags": {"type": "array", "items": {"type": "string"}},
                            "nullable": {"type": "string"}
                        },
                        "required": ["scale"]
                    }
                },
                "required": ["expr"]
            }),
        );
        let mut config = ParserConfig::new(NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec!["<tool_call>".to_owned()],
        });
        config.declared_tools = Some(vec!["compute".to_owned()]);
        config.schemas = Some(schemas);
        let text = "<tool_call>\n<function=compute>\n<parameter=expr>\n2+3\n</parameter>\n\
                    <parameter=options>\n{\"scale\": 1.5, \"tags\": [\"a\", \"b\"], \
                    \"nullable\": null}\n</parameter>\n</function>\n</tool_call>";
        let expected =
            r#"{"expr":"2+3","options":{"scale":1.5,"tags":["a","b"],"nullable":"null"}}"#;
        let (baseline_events, baseline_result) = parse_chunks(&config, &[text]);
        let baseline = baseline_result.expect("buffered parse");
        assert_eq!(baseline.calls[0].arguments, expected, "buffered arguments");

        let mut boundaries: Vec<usize> = text.char_indices().map(|(index, _)| index).collect();
        boundaries.push(text.len());
        for split in boundaries
            .iter()
            .copied()
            .filter(|at| *at > 0 && *at < text.len())
        {
            let (events, result) = parse_chunks(&config, &[&text[..split], &text[split..]]);
            assert_eq!(
                result.expect("split parse").calls[0].arguments,
                expected,
                "split at {split} arguments"
            );
            assert_eq!(events, baseline_events, "split at {split} events");
        }

        // A top-level string parameter has the same rule.
        let mut scalar = ParserConfig::new(NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec![],
        });
        scalar.declared_tools = Some(vec!["echo".to_owned()]);
        let mut schemas = serde_json::Map::new();
        schemas.insert(
            "echo".to_owned(),
            serde_json::json!({
                "type": "object",
                "properties": {"text": {"type": "string"}}
            }),
        );
        scalar.schemas = Some(schemas);
        let output = parse_native(
            scalar,
            "<tool_call>\n<function=echo>\n<parameter=text>\nnull\n</parameter>\n</function>\n</tool_call>",
        )
        .expect("top-level string parse");
        assert_eq!(output.calls[0].arguments, r#"{"text":"null"}"#);
    }

    /// A property with no declared `type` (or an empty schema)
    /// keeps the historical typed-value heuristic. JSON numbers, booleans,
    /// nulls, objects and arrays must not be coerced to their string spelling
    /// just because the request carries a production schema map.
    #[test]
    fn untyped_schema_properties_keep_the_historical_typed_values() {
        let mut schemas = serde_json::Map::new();
        schemas.insert(
            "lookup".to_owned(),
            serde_json::json!({
                "type": "object",
                "properties": {
                    "integer": {},
                    "fraction": {},
                    "boolean": {},
                    "nothing": {},
                    "object": {},
                    "array": {},
                    "text": {}
                }
            }),
        );
        let mut config = ParserConfig::new(NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec!["<tool_call>".to_owned()],
        });
        config.declared_tools = Some(vec!["lookup".to_owned()]);
        config.schemas = Some(schemas);
        let text = "<tool_call>\n<function=lookup>\n\
                    <parameter=integer>\n42\n</parameter>\n\
                    <parameter=fraction>\n1.5\n</parameter>\n\
                    <parameter=boolean>\ntrue\n</parameter>\n\
                    <parameter=nothing>\nnull\n</parameter>\n\
                    <parameter=object>\n{\"a\":[1,true,null]}\n</parameter>\n\
                    <parameter=array>\n[1,true,null]\n</parameter>\n\
                    <parameter=text>\nhello\n</parameter>\n\
                    </function>\n</tool_call>";
        let expected = r#"{"integer":42,"fraction":1.5,"boolean":true,"nothing":null,"object":{"a":[1,true,null]},"array":[1,true,null],"text":"hello"}"#;
        let (baseline_events, baseline_result) = parse_chunks(&config, &[text]);
        let baseline = baseline_result.expect("buffered parse");
        assert_eq!(baseline.calls[0].arguments, expected, "buffered arguments");

        let mut boundaries: Vec<usize> = text.char_indices().map(|(index, _)| index).collect();
        boundaries.push(text.len());
        for split in boundaries
            .iter()
            .copied()
            .filter(|at| *at > 0 && *at < text.len())
        {
            let (events, result) = parse_chunks(&config, &[&text[..split], &text[split..]]);
            assert_eq!(
                result.expect("split parse").calls[0].arguments,
                expected,
                "split at {split} arguments"
            );
            assert_eq!(events, baseline_events, "split at {split} events");
        }

        // An absent production schema entry is the same historical path.
        let mut absent = ParserConfig::new(NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec![],
        });
        absent.declared_tools = Some(vec!["echo".to_owned()]);
        let mut schemas = serde_json::Map::new();
        schemas.insert("echo".to_owned(), serde_json::json!({"type": "object"}));
        absent.schemas = Some(schemas);
        let output = parse_native(
            absent,
            "<tool_call>\n<function=echo>\n<parameter=value>\n42\n</parameter>\n</function>\n</tool_call>",
        )
        .expect("untyped top-level parse");
        assert_eq!(output.calls[0].arguments, r#"{"value":42}"#);
    }

    #[test]
    fn typed_values_and_literal_strings() {
        let text = "<tool_call>\n<function=lookup>\n<parameter=query>\nx\n</parameter>\n\
                    <parameter=n>\n42\n</parameter>\n\
                    <parameter=flag>\ntrue\n</parameter>\n\
                    <parameter=nothing>\nnull\n</parameter>\n\
                    </function>\n</tool_call>";
        let output = parse_native(
            ParserConfig::new(NativeToolFormat::QwenCoder {
                wrapping_newlines: true,
                terminal_markers: vec!["<tool_call>".to_owned()],
            }),
            text,
        )
        .unwrap();
        assert_eq!(
            output.calls[0].arguments,
            "{\"query\":\"x\",\"n\":42,\"flag\":true,\"nothing\":null}"
        );

        let literal = "<｜DSML｜tool_calls><｜DSML｜invoke name=\"lookup\">\
                       <｜DSML｜parameter name=\"data\" string=\"true\">{\"a\":1}\
                       </｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>";
        let output = parse_native(
            ParserConfig::new(NativeToolFormat::Dsml {
                tag_separator: String::new(),
            }),
            literal,
        )
        .unwrap();
        assert_eq!(output.calls[0].arguments, "{\"data\": \"{\\\"a\\\":1}\"}");

        let typed = literal.replace(" string=\"true\"", "");
        let output = parse_native(
            ParserConfig::new(NativeToolFormat::Dsml {
                tag_separator: String::new(),
            }),
            &typed,
        )
        .unwrap();
        assert_eq!(output.calls[0].arguments, "{\"data\": {\"a\":1}}");
    }

    /// A value's streamed JSON and the buffered argument string are one
    /// contract. The earlier fixture committed a string at the trailing space
    /// (`"42 "`), then close re-parsed the raw bytes as the number 42, so SSE
    /// and buffered disagreed. Scalar whitespace controls cover number, bool,
    /// null and string values in both probe grammars, at every split.
    #[test]
    fn scalar_whitespace_streams_exactly_the_buffered_arguments() {
        let qwen = NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec![],
        };
        let cases: &[(&str, NativeToolFormat, &str, &str)] = &[
            (
                "exact",
                qwen.clone(),
                "<tool_call>\n<function=lookup>\n<parameter=n>\n42 \n</parameter>\n</function>\n</tool_call>",
                r#"{"n":"42 "}"#,
            ),
            (
                "qwen number control",
                qwen.clone(),
                "<tool_call>\n<function=lookup>\n<parameter=n>\n42\n</parameter>\n</function>\n</tool_call>",
                r#"{"n":42}"#,
            ),
            (
                "qwen trailing tab",
                qwen.clone(),
                "<tool_call>\n<function=lookup>\n<parameter=n>\n42\t\n</parameter>\n</function>\n</tool_call>",
                "{\"n\":\"42\\t\"}",
            ),
            (
                "qwen boolean whitespace",
                qwen.clone(),
                "<tool_call>\n<function=lookup>\n<parameter=n>\ntrue \n</parameter>\n</function>\n</tool_call>",
                r#"{"n":"true "}"#,
            ),
            (
                "qwen null whitespace",
                qwen.clone(),
                "<tool_call>\n<function=lookup>\n<parameter=n>\nnull \n</parameter>\n</function>\n</tool_call>",
                r#"{"n":"null "}"#,
            ),
            (
                "qwen string whitespace",
                qwen.clone(),
                "<tool_call>\n<function=lookup>\n<parameter=n>\n 42 \n</parameter>\n</function>\n</tool_call>",
                r#"{"n":" 42 "}"#,
            ),
            (
                "glm number control",
                NativeToolFormat::GlmArgumentTags,
                "<tool_call>lookup<arg_key>n</arg_key><arg_value>42</arg_value></tool_call>",
                r#"{"n":42}"#,
            ),
            (
                "glm number whitespace",
                NativeToolFormat::GlmArgumentTags,
                "<tool_call>lookup<arg_key>n</arg_key><arg_value>42 </arg_value></tool_call>",
                r#"{"n":"42 "}"#,
            ),
            (
                "glm boolean whitespace",
                NativeToolFormat::GlmArgumentTags,
                "<tool_call>lookup<arg_key>n</arg_key><arg_value>true </arg_value></tool_call>",
                r#"{"n":"true "}"#,
            ),
            (
                "glm null whitespace",
                NativeToolFormat::GlmArgumentTags,
                "<tool_call>lookup<arg_key>n</arg_key><arg_value>null </arg_value></tool_call>",
                r#"{"n":"null "}"#,
            ),
        ];

        for (label, native_format, text, expected) in cases {
            let config = ParserConfig::new(native_format.clone());
            let (baseline_events, baseline_result) = parse_chunks(&config, &[text]);
            let baseline = baseline_result.unwrap_or_else(|error| panic!("{label}: {error:?}"));
            assert_eq!(baseline.calls.len(), 1, "{label}");
            assert_eq!(baseline.calls[0].arguments, *expected, "{label}: buffered");

            let concatenated = |events: &[NativeEvent]| {
                let mut arguments = String::new();
                for event in events {
                    if let NativeEvent::ToolArguments { delta, .. } = event {
                        arguments.push_str(delta);
                    }
                }
                arguments
            };
            assert_eq!(
                concatenated(&baseline_events),
                *expected,
                "{label}: whole-text SSE reconstruction"
            );

            for split in 1..text.len() {
                if !text.is_char_boundary(split) {
                    continue;
                }
                let split_label = format!("{label}@{split}");
                let (events, result) = parse_chunks(&config, &[&text[..split], &text[split..]]);
                assert_eq!(
                    result
                        .as_ref()
                        .unwrap_or_else(|error| panic!("{split_label}: {error:?}")),
                    &baseline,
                    "{split_label}: output"
                );
                assert_eq!(events, baseline_events, "{split_label}: event stream");
                assert_eq!(
                    concatenated(&events),
                    *expected,
                    "{split_label}: SSE reconstruction"
                );
            }

            let mut boundaries = vec![0usize];
            boundaries.extend(text.char_indices().map(|(index, _)| index).skip(1));
            boundaries.push(text.len());
            let chunks: Vec<&str> = boundaries
                .windows(2)
                .map(|pair| &text[pair[0]..pair[1]])
                .collect();
            let (events, result) = parse_chunks(&config, &chunks);
            assert_eq!(
                result.unwrap_or_else(|error| panic!("{label}: char chunks: {error:?}")),
                baseline,
                "{label}: char-by-char output"
            );
            assert_eq!(events, baseline_events, "{label}: char-by-char stream");
        }
    }

    #[test]
    fn name_parallel_choice_and_required_failures() {
        let format = NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec![],
        };
        let multi = "<tool_call>\n<function=lookup>\n<parameter=query>\na\n</parameter>\n\
                     </function>\n</tool_call>\n\
                     <tool_call>\n<function=compute>\n<parameter=expression>\n1+1\n\
                     </parameter>\n</function>\n</tool_call>";
        let mut config = ParserConfig::new(format.clone());
        config.allow_parallel = false;
        let error = parse_native(config, multi).unwrap_err();
        assert_eq!(error.stage, NativeStage::Emit);
        assert!(error.message.contains(PARALLEL));

        let one = "<tool_call>\n<function=lookup>\n<parameter=query>\nx\n</parameter>\n\
                   </function>\n</tool_call>";
        let mut config = ParserConfig::new(format.clone());
        config.declared_tools = Some(vec!["compute".to_owned()]);
        let error = parse_native(config, one).unwrap_err();
        assert_eq!(error.stage, NativeStage::Finish);
        assert!(error.message.contains("undeclared tool lookup"));

        let compute = "<tool_call>\n<function=compute>\n<parameter=expression>\n1+1\n\
                       </parameter>\n</function>\n</tool_call>";
        let mut config = ParserConfig::new(format);
        config.selected_tool = Some("lookup".to_owned());
        let error = parse_native(config, compute).unwrap_err();
        assert_eq!(error.stage, NativeStage::Finish);
        assert!(error.message.contains("tool_choice selects compute"));

        let mut config = ParserConfig::new(NativeToolFormat::GlmArgumentTags);
        config.require_call = true;
        let error = parse_native(config, "plain answer").unwrap_err();
        assert_eq!(error.stage, NativeStage::Finish);
        assert!(error.message.contains(REQUIRED));

        let mut config = ParserConfig::new(NativeToolFormat::Dsml {
            tag_separator: " ".to_owned(),
        });
        config.selected_tool = Some("lookup".to_owned());
        let error = parse_native(config, "").unwrap_err();
        assert_eq!(error.stage, NativeStage::Finish);
        assert!(error.message.contains(REQUIRED));
    }

    #[test]
    fn argument_bound_is_enforced_at_eight_mib() {
        let big = "x".repeat(DEFAULT_MAX_ARGUMENTS_BYTES + 1);
        let text = format!(
            "<tool_call><function=lookup><parameter=query>{big}</parameter></function></tool_call>"
        );
        let error = parse_native(
            ParserConfig::new(NativeToolFormat::QwenCoder {
                wrapping_newlines: true,
                terminal_markers: vec![],
            }),
            &text,
        )
        .unwrap_err();
        assert!(error.message.contains(OVER_BOUND), "{}", error.message);
    }

    #[test]
    fn large_argument_values_stream_before_the_parameter_close() {
        let value: String = "abcdefghij".repeat(20_000);
        let prefix = "<tool_call>\n<function=lookup>\n<parameter=query>\n";
        let suffix = "\n</parameter>\n</function>\n</tool_call>";
        let mut parser = NativeParser::new(ParserConfig::new(NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec![],
        }));
        let mut pre_close = Vec::new();
        pre_close.extend(parser.feed(prefix).expect("prefix"));
        for chunk in value.as_bytes().chunks(97) {
            let chunk = std::str::from_utf8(chunk).expect("ascii chunks");
            pre_close.extend(parser.feed(chunk).expect("value chunk"));
        }
        let deltas: Vec<&str> = pre_close
            .iter()
            .filter_map(|event| match event {
                NativeEvent::ToolArguments { delta, .. } => Some(delta.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            deltas.len() > 2,
            "a large value publishes many append-only fragments before close"
        );
        assert!(
            deltas.iter().any(|delta| delta.contains("abcdefgh")),
            "value bytes are published before </parameter>: {deltas:?}"
        );
        let largest = deltas.iter().map(|delta| delta.len()).max().unwrap_or(0);
        assert!(
            largest <= 128,
            "no terminal-only interior blob: largest pre-close fragment {largest}"
        );

        let mut all = pre_close;
        all.extend(parser.feed(suffix).expect("suffix"));
        let output = parser.finish().expect("complete call");
        let mut reconstructed = String::new();
        let mut post_close_largest = 0usize;
        for event in all {
            if let NativeEvent::ToolArguments { delta, .. } = event {
                post_close_largest = post_close_largest.max(delta.len());
                reconstructed.push_str(&delta);
            }
        }
        assert_eq!(reconstructed, output.calls[0].arguments);
        let expected = format!("{{\"query\":\"{value}\"}}");
        assert_eq!(reconstructed, expected);
        assert!(
            post_close_largest <= 128,
            "the close is not a serialized whole-map blob: {post_close_largest}"
        );
    }

    #[test]
    fn argument_bound_is_enforced_while_accumulating() {
        let mut parser = NativeParser::new(ParserConfig::new(NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec![],
        }));
        parser
            .feed("<tool_call>\n<function=lookup>\n<parameter=query>\n")
            .expect("prefix");
        let error = parser
            .feed(&"x".repeat(DEFAULT_MAX_ARGUMENTS_BYTES + 1))
            .expect_err("the bound trips before the parameter closes");
        assert!(error.message.contains(OVER_BOUND), "{}", error.message);
    }

    #[test]
    fn parse_native_matches_incremental() {
        let text = "<tool_call>lookup<arg_key>query</arg_key><arg_value>x</arg_value></tool_call>";
        let config = ParserConfig::new(NativeToolFormat::GlmArgumentTags);
        let buffered = parse_native(config.clone(), text).unwrap();
        let (_, incremental) = parse_chunks(&config, &[&text[..5], &text[5..17], &text[17..]]);
        assert_eq!(incremental.unwrap(), buffered);
    }

    /// A deterministic 20,000-case frame fuzz. The same bytes must produce the
    /// same parsed call or typed error whether they arrive whole or split at
    /// random UTF-8 boundaries; no input may panic. This mirrors the earlier check's
    /// parser fuzz without a request-time dependency.
    #[test]
    fn random_frame_fuzz_matches_whole_and_chunked_parsers() {
        const PIECES: &[&str] = &[
            "<tool_call>",
            "</tool_call>",
            "<function=",
            "</function>",
            "<parameter=",
            "</parameter>",
            "lookup",
            "n>",
            "42 ",
            "true ",
            "null ",
            "\n",
            " ",
            "x",
            "é",
            "😀",
            "{",
            "}",
            "[",
            "]",
            "\"",
            "<arg_key>",
            "</arg_key>",
            "<arg_value>",
            "</arg_value>",
            "<think>",
            "</think>",
            "<｜DSML｜tool_calls>",
            "</｜DSML｜tool_calls>",
            "<｜DSML｜invoke name=\"lookup\">",
            "</｜DSML｜invoke>",
            "<｜DSML｜parameter name=\"n\">",
            "</｜DSML｜parameter>",
            "<｜DSML｜ calls>",
            "</｜DSML｜ calls>",
            "<｜DSML｜ invoke name=\"lookup\">",
            "</｜DSML｜ invoke>",
            "<｜DSML｜ parameter name=\"n\">",
            "</｜DSML｜ parameter>",
        ];
        let formats = [
            NativeToolFormat::QwenCoder {
                wrapping_newlines: true,
                terminal_markers: vec![],
            },
            NativeToolFormat::GlmArgumentTags,
            NativeToolFormat::Dsml {
                tag_separator: String::new(),
            },
            NativeToolFormat::Dsml {
                tag_separator: " ".to_owned(),
            },
        ];
        let mut state = 0x1962_0290_6c63_6f64u64;
        let mut next = |bound: usize| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) as usize) % bound
        };
        for case in 0..20_000 {
            let pieces = 1 + next(18);
            let mut text = String::new();
            for _ in 0..pieces {
                text.push_str(PIECES[next(PIECES.len())]);
            }
            let config = ParserConfig::new(formats[next(formats.len())].clone());
            let whole = parse_native(config.clone(), &text);
            let (whole_events, whole_result) = parse_chunks(&config, &[&text]);

            let mut boundaries = vec![0usize];
            let mut offset = 0usize;
            while offset < text.len() {
                offset = (offset + 1 + next(17)).min(text.len());
                while !text.is_char_boundary(offset) {
                    offset += 1;
                }
                boundaries.push(offset);
            }
            if boundaries.last() != Some(&text.len()) {
                boundaries.push(text.len());
            }
            let chunks: Vec<&str> = boundaries
                .windows(2)
                .map(|pair| &text[pair[0]..pair[1]])
                .collect();
            let (chunk_events, chunk_result) = parse_chunks(&config, &chunks);

            assert_eq!(
                whole_result, chunk_result,
                "case {case}: whole vs chunked result for {text:?} in {chunks:?}"
            );
            assert_eq!(
                whole, chunk_result,
                "case {case}: parse_native vs incremental for {text:?}"
            );
            // An error poisons the feed that saw it and discards that feed's
            // private event vector, so only successful parses have a stable
            // published prefix to compare.
            if whole_result.is_ok() {
                assert_eq!(
                    whole_events, chunk_events,
                    "case {case}: whole vs chunked events for {text:?} in {chunks:?}"
                );
            }
        }
    }

    #[test]
    fn a_held_marker_prefix_is_not_complete() {
        let mut parser = NativeParser::new(ParserConfig::new(NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec![],
        }));
        parser.feed("hello ").unwrap();
        assert!(parser.is_complete(), "ordinary text is flushed");
        parser.feed("<tool").unwrap();
        assert!(
            !parser.is_complete(),
            "a held marker prefix would be lost by a streaming success"
        );
    }

    /// Two lanes never share a partial frame, a parser error or a call. A
    /// cancelled/short lane left dangling must not change the sibling's output.
    #[test]
    fn parsers_are_lane_local() {
        let mut left = NativeParser::new(ParserConfig::new(NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec![],
        }));
        let mut right = NativeParser::new(ParserConfig::new(NativeToolFormat::GlmArgumentTags));
        // The left lane stops inside an argument; the right lane completes a
        // different grammar to a different call.
        left.feed("<tool_call>\n<function=lookup>\n<parameter=query>\npartial")
            .unwrap();
        let events = right
            .feed("<tool_call>compute<arg_key>expression</arg_key><arg_value>1+1</arg_value></tool_call>")
            .unwrap();
        assert!(events.iter().any(|event| matches!(
            event,
            NativeEvent::ToolBegin { name, .. } if name == "compute"
        )));
        let right = right.finish().expect("right lane call");
        assert_eq!(right.calls.len(), 1);
        assert_eq!(right.calls[0].name, "compute");
        assert_eq!(right.calls[0].arguments, r#"{"expression":"1+1"}"#);
        let left = left.finish().expect_err("left lane is incomplete");
        assert!(left.message.contains(INCOMPLETE));
    }

    /// Defect A: `list_files.recursive` is declared `{"type":"boolean"}`, but
    /// the model may emit `True`. The Probe kind used to publish the leading
    /// bytes as a JSON string before close, and a published String could not be
    /// retyped, so Ember answered `"True"` where the pinned reference answers
    /// `true`. Explicitly typed non-string scalars are buffered until the
    /// parameter close, where the schema conversion runs on the same text the
    /// reference converts. Streamed and buffered arguments agree at every
    /// chunk boundary.
    #[test]
    fn schema_guides_boolean_scalars_like_the_reference_in_both_wire_forms() {
        fn list_files(property: Value) -> ParserConfig {
            let mut schemas = serde_json::Map::new();
            schemas.insert(
                "list_files".to_owned(),
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "recursive": property,
                        "options": {
                            "type": "object",
                            "properties": {
                                "flag": {"type": "boolean"},
                                "count": {"type": "integer"},
                                "label": {"type": "string"}
                            }
                        },
                        "tags": {"type": "array", "items": {"type": "boolean"}}
                    }
                }),
            );
            let mut config = ParserConfig::new(NativeToolFormat::QwenCoder {
                wrapping_newlines: true,
                terminal_markers: vec![],
            });
            config.declared_tools = Some(vec!["list_files".to_owned()]);
            config.schemas = Some(schemas);
            config
        }

        fn text(parameter: &str, value: &str) -> String {
            format!(
                "<tool_call>\n<function=list_files>\n<parameter={parameter}>\n{value}\n\
                 </parameter>\n</function>\n</tool_call>"
            )
        }

        fn check(config: &ParserConfig, text: &str, expected: &str, label: &str) {
            let (baseline_events, baseline_result) = parse_chunks(config, &[text]);
            let baseline = baseline_result
                .unwrap_or_else(|error| panic!("{label}: buffered parse failed: {error:?}"));
            assert_eq!(
                baseline.calls[0].arguments, expected,
                "{label}: buffered arguments"
            );

            let boundaries: Vec<usize> = text
                .char_indices()
                .map(|(index, _)| index)
                .chain(std::iter::once(text.len()))
                .filter(|at| *at > 0 && *at < text.len())
                .collect();
            for split in boundaries {
                let (events, result) = parse_chunks(config, &[&text[..split], &text[split..]]);
                let parsed = result.unwrap_or_else(|error| {
                    panic!("{label}@{split}: split parse failed: {error:?}")
                });
                assert_eq!(
                    parsed.calls[0].arguments, expected,
                    "{label}@{split}: split arguments"
                );
                assert_eq!(events, baseline_events, "{label}@{split}: split events");
            }

            let chars: Vec<&str> = text
                .char_indices()
                .map(|(index, ch)| &text[index..index + ch.len_utf8()])
                .collect();
            let (events, result) = parse_chunks(config, &chars);
            let parsed =
                result.unwrap_or_else(|error| panic!("{label}@chars: parse failed: {error:?}"));
            assert_eq!(
                parsed.calls[0].arguments, expected,
                "{label}@chars: arguments"
            );
            assert_eq!(events, baseline_events, "{label}@chars: events");
        }

        // The declared boolean schema is the wire form the model contradicts
        // with its own spelling; the pinned reference still answers `true`.
        let boolean = list_files(serde_json::json!({"type": "boolean"}));
        for (value, expected) in [
            ("true", r#"{"recursive":true}"#),
            ("false", r#"{"recursive":false}"#),
            ("True", r#"{"recursive":true}"#),
            ("TRUE", r#"{"recursive":true}"#),
            ("tRuE", r#"{"recursive":true}"#),
            ("False", r#"{"recursive":false}"#),
            ("FALSE", r#"{"recursive":false}"#),
            ("1", r#"{"recursive":true}"#),
            ("0", r#"{"recursive":false}"#),
            (" true ", r#"{"recursive":true}"#),
            ("yes", r#"{"recursive":"yes"}"#),
            ("2", r#"{"recursive":2}"#),
            ("null", r#"{"recursive":null}"#),
        ] {
            check(&boolean, &text("recursive", value), expected, value);
        }

        check(
            &boolean,
            &text("options", r#"{"flag":true,"count":3,"label":"x"}"#),
            r#"{"options":{"flag":true,"count":3,"label":"x"}}"#,
            "options",
        );
        check(
            &boolean,
            &text("tags", "[true,false,true]"),
            r#"{"tags":[true,false,true]}"#,
            "tags",
        );

        // A string-typed property keeps its raw text, including the literal
        // tokens `null` and an uppercase `True`.
        let string = list_files(serde_json::json!({"type": "string"}));
        for (value, expected) in [
            ("null", r#"{"recursive":"null"}"#),
            ("True", r#"{"recursive":"True"}"#),
        ] {
            check(&string, &text("recursive", value), expected, value);
        }
    }

    fn segment(text: &str, added: bool) -> DecodedSegment {
        DecodedSegment {
            text: text.to_owned(),
            added,
        }
    }

    /// Split `text` at every `｜DSML｜` occurrence: the marker becomes one
    /// added-token segment and everything between stays plain BPE output.
    fn dsml_added_segments(text: &str) -> Vec<DecodedSegment> {
        let mut out = Vec::new();
        let mut rest = text;
        while let Some(pos) = rest.find(DSML_TOKEN) {
            if pos > 0 {
                out.push(segment(&rest[..pos], false));
            }
            out.push(segment(DSML_TOKEN, true));
            rest = &rest[pos + DSML_TOKEN.len()..];
        }
        if !rest.is_empty() {
            out.push(segment(rest, false));
        }
        out
    }

    /// A toy byte-level BPE tokenizer: one id per printable scalar, the
    /// byte-level space marker, and the added control tokens. It lets
    /// `parse_native_tokens` be tested against the provenance that
    /// `Tokenizer::decode_segments` reports without shipping a model file.
    fn provenance_tokenizer() -> (Tokenizer, std::collections::HashMap<String, u32>) {
        let mut vocab = serde_json::Map::new();
        let mut by_text = std::collections::HashMap::new();
        let mut next = 0u32;
        for ch in (0x21u8..=0x7e).map(char::from) {
            vocab.insert(ch.to_string(), Value::from(next));
            by_text.insert(ch.to_string(), next);
            next += 1;
        }
        // Byte-level BPE stores a space as U+0120; it decodes back to ` `.
        vocab.insert("\u{0120}".to_owned(), Value::from(next));
        by_text.insert(" ".to_owned(), next);
        next += 1;
        for ch in ['東', '京'] {
            vocab.insert(ch.to_string(), Value::from(next));
            by_text.insert(ch.to_string(), next);
            next += 1;
        }
        let added = [
            ("<think>", 1000u32),
            ("</think>", 1001u32),
            (DSML_TOKEN, 1002u32),
        ];
        for (text, id) in added {
            by_text.insert(text.to_owned(), id);
        }
        let added_json: Vec<Value> = added
            .iter()
            .map(|(text, id)| serde_json::json!({"id": id, "content": text, "special": false}))
            .collect();
        let json = serde_json::json!({
            "added_tokens": added_json,
            "model": {"type": "BPE", "vocab": vocab, "merges": []},
            "pre_tokenizer": null,
        });
        let tokenizer =
            Tokenizer::from_json(&serde_json::to_vec(&json).expect("json")).expect("tokenizer");
        (tokenizer, by_text)
    }

    /// Build ids the way the tokenizer's raw-text scan would: a whole added
    /// marker wins over its scalars, everything else is one scalar per id.
    fn token_ids(by_text: &std::collections::HashMap<String, u32>, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let mut marker_hit = false;
            for marker in ["</think>", "<think>", DSML_TOKEN] {
                if let Some(tail) = rest.strip_prefix(marker) {
                    ids.push(*by_text.get(marker).expect("added marker"));
                    rest = tail;
                    marker_hit = true;
                    break;
                }
            }
            if marker_hit {
                continue;
            }
            let ch = rest.chars().next().expect("non-empty");
            let piece = &rest[..ch.len_utf8()];
            ids.push(*by_text.get(piece).expect("scalar in toy vocabulary"));
            rest = &rest[ch.len_utf8()..];
        }
        ids
    }

    #[test]
    fn plain_token_markers_are_content() {
        let config = ParserConfig::new(dsml_format(" "));
        let text = "Literal </think> and ｜DSML｜";
        let segments = [
            segment("Literal ", false),
            segment("</think>", false),
            segment(" and ", false),
            segment(DSML_TOKEN, false),
        ];
        let mut parser = NativeParser::new(config.clone());
        let mut content = String::new();
        for piece in &segments {
            for event in parser.feed_kind(&piece.text, piece.added).expect("feed") {
                match event {
                    NativeEvent::Content(delta) => content.push_str(&delta),
                    other => panic!("plain-token marker produced {other:?}"),
                }
            }
        }
        assert_eq!(content, text, "every byte stays content");
        let output = parser.finish().expect("finish");
        assert_eq!(output.content.as_deref(), Some(text));
        assert_eq!(output.reasoning, None);
        assert!(output.calls.is_empty(), "{output:?}");

        let whole = parse_native_segments(config, &[segment(text, false)]).expect("whole");
        assert_eq!(whole, output, "chunked and whole plain feeds agree");
    }

    #[test]
    fn finish_with_events_flushes_a_held_marker_prefix_as_content() {
        let config = ParserConfig::new(dsml_format(" "));
        let mut parser = NativeParser::new(config.clone());
        assert!(parser
            .feed("<thi")
            .expect("feed holds the prefix")
            .is_empty());
        let (events, output) = parser.finish_with_events().expect("finish");
        assert_eq!(events, vec![NativeEvent::Content("<thi".to_owned())]);
        assert_eq!(output.content.as_deref(), Some("<thi"));
        assert_eq!(output.reasoning, None);

        let mut whole = NativeParser::new(config);
        let mut text = String::new();
        for event in whole.feed("text<thi").expect("feed") {
            if let NativeEvent::Content(delta) = event {
                text.push_str(&delta);
            }
        }
        assert_eq!(text, "text<thi");
        let (events, output) = whole.finish_with_events().expect("finish");
        assert!(events.is_empty(), "the whole prefix was already emitted");
        assert_eq!(output.content.as_deref(), Some("text<thi"));
    }

    #[test]
    fn finish_with_events_flushes_held_reasoning_without_a_final_output_override() {
        let config = ParserConfig::new(dsml_format(" ")).starts_in_reasoning();
        let mut parser = NativeParser::new(config);
        let mut text = String::new();
        for event in parser.feed("why</think").expect("feed") {
            if let NativeEvent::Reasoning(delta) = event {
                text.push_str(&delta);
            }
        }
        assert_eq!(text, "why");
        let (events, output) = parser.finish_with_events().expect("finish");
        assert_eq!(
            events,
            vec![NativeEvent::Reasoning("</think".to_owned())],
            "the held close prefix is the only final event"
        );
        assert_eq!(output.reasoning.as_deref(), Some("why</think"));
        assert_eq!(output.content, None);
    }

    #[test]
    fn added_think_tokens_are_control() {
        let config = ParserConfig::new(dsml_format(" "));
        let output = parse_native_segments(
            config.clone(),
            &[
                segment("<think>", true),
                segment("why", false),
                segment("</think>", true),
                segment("answer", false),
            ],
        )
        .expect("added think");
        assert_eq!(output.reasoning.as_deref(), Some("why"));
        assert_eq!(output.content.as_deref(), Some("answer"));
        assert!(output.calls.is_empty(), "{output:?}");

        let text = "<think>why</think>answer";
        let plain = parse_native_segments(config, &[segment(text, false)]).expect("plain think");
        assert_eq!(plain.reasoning, None);
        assert_eq!(plain.content.as_deref(), Some(text));
        assert!(plain.calls.is_empty(), "{plain:?}");
    }

    #[test]
    fn dsml_markers_need_the_added_token() {
        let config = ParserConfig::new(dsml_format(" "));
        let output = parse_native_segments(config.clone(), &dsml_added_segments(OFFICIAL_DSML_ONE))
            .expect("added markers");
        assert_eq!(output.content, None, "{output:?}");
        assert_eq!(output.reasoning, None, "{output:?}");
        assert_eq!(output.calls.len(), 1, "{output:?}");
        assert_eq!(output.calls[0].name, "lookup");
        assert_eq!(output.calls[0].arguments, "{\"city\": \"東京\"}");

        let plain =
            parse_native_segments(config, &[segment(OFFICIAL_DSML_ONE, false)]).expect("plain");
        assert_eq!(plain.content.as_deref(), Some(OFFICIAL_DSML_ONE));
        assert!(plain.calls.is_empty(), "{plain:?}");
    }

    #[test]
    fn parse_native_tokens_decodes_provenance() {
        let (tokenizer, by_text) = provenance_tokenizer();
        let text = "<think>look</think><｜DSML｜ calls><｜DSML｜ invoke name=\"lookup\">\
                    <｜DSML｜ parameter name=\"city\" string=\"true\">東京</｜DSML｜ parameter>\
                    </｜DSML｜ invoke></｜DSML｜ calls>";
        let ids = token_ids(&by_text, text);
        let config = ParserConfig::new(dsml_format(" "));

        let whole = parse_native_tokens(config.clone(), &tokenizer, &ids).expect("tokens");
        assert_eq!(whole.reasoning.as_deref(), Some("look"));
        assert_eq!(whole.content, None, "{whole:?}");
        assert_eq!(whole.calls.len(), 1, "{whole:?}");
        assert_eq!(whole.calls[0].name, "lookup");
        assert_eq!(whole.calls[0].arguments, "{\"city\": \"東京\"}");

        let segments = tokenizer.decode_segments(&ids).expect("segments");
        assert!(
            segments.iter().filter(|piece| piece.added).count() > 1,
            "the stream must carry several added-token pieces: {segments:?}"
        );
        assert_eq!(
            parse_native_segments(config.clone(), &segments).expect("segments"),
            whole,
            "whole-stream decode agrees"
        );

        let mut per_token = NativeParser::new(config);
        for id in &ids {
            for piece in tokenizer
                .decode_segments(std::slice::from_ref(id))
                .expect("one token")
            {
                per_token.feed_kind(&piece.text, piece.added).expect("feed");
            }
        }
        assert_eq!(
            per_token.finish().expect("finish"),
            whole,
            "one-token-per-chunk agrees"
        );
    }

    #[test]
    fn dsml_arguments_use_reference_spacing() {
        let text = "<｜DSML｜ calls><｜DSML｜ invoke name=\"lookup\">\
                    <｜DSML｜ parameter name=\"city\" string=\"true\">東京</｜DSML｜ parameter>\
                    <｜DSML｜ parameter name=\"n\" string=\"false\">3</｜DSML｜ parameter>\
                    </｜DSML｜ invoke></｜DSML｜ calls>";
        for separator in ["", " "] {
            let config = ParserConfig::new(dsml_format(separator));
            let (events, result) = parse_chunks(&config, &[text]);
            let output = result.expect("spaced DSML");
            assert_eq!(
                output.calls[0].arguments, "{\"city\": \"東京\", \"n\": 3}",
                "{separator:?}"
            );
            let mut fragments = String::new();
            for event in events {
                if let NativeEvent::ToolArguments { delta, .. } = event {
                    fragments.push_str(&delta);
                }
            }
            assert_eq!(
                fragments, output.calls[0].arguments,
                "{separator:?}: streamed fragments match the call"
            );
        }

        // Only the top level is spaced; nested JSON keeps its compact form.
        let nested = "<｜DSML｜tool_calls><｜DSML｜invoke name=\"lookup\">\
                      <｜DSML｜parameter name=\"data\">{\"a\":[1,true,null],\"b\":{\"c\":\"d\"}}\
                      </｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>";
        let output = parse_native(ParserConfig::new(dsml_format("")), nested).unwrap();
        assert_eq!(
            output.calls[0].arguments,
            "{\"data\": {\"a\":[1,true,null],\"b\":{\"c\":\"d\"}}}"
        );
    }

    #[test]
    fn starts_in_reasoning_consumes_a_leading_close() {
        let config = ParserConfig::new(dsml_format(" ")).starts_in_reasoning();
        let output = parse_native_segments(
            config,
            &[
                segment("step by step", false),
                segment("</think>", true),
                segment("\nanswer", false),
            ],
        )
        .expect("reasoning start");
        assert_eq!(output.reasoning.as_deref(), Some("step by step"));
        assert_eq!(output.content.as_deref(), Some("answer"));
        assert!(output.calls.is_empty(), "{output:?}");

        // Without the flag the same stream starts as ordinary text.
        let text = "step by step</think>\nanswer";
        let plain =
            parse_native_segments(ParserConfig::new(dsml_format(" ")), &[segment(text, false)])
                .expect("default start");
        assert_eq!(plain.reasoning, None);
        assert_eq!(plain.content.as_deref(), Some(text));
    }
}
