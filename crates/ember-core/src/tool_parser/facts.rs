//! Format facts: native tool-call grammars (Qwen Coder, GLM argument tags, DSML).
//!
//! Every item below is a fact of the format, read from the upstream file named
//! beside it at the named commit. The logic that consumes these facts lives in
//! `tool_parser.rs`; this module states what the format itself declares.
//!
//! Sources and licence (one line per fact group):
//! * Qwen Coder grammar — `output/chatml.rs` and `output/tagged.rs` at
//!   `NVIDIA/hyperflare-inference` commit `18b16e17`, Apache License 2.0
//!   (Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES and Flare contributors);
//!   read 2026-11-27.
//! * GLM argument-tag grammar — `output/argument_tags.rs` at
//!   `NVIDIA/hyperflare-inference` commit `18b16e17`, Apache License 2.0
//!   (Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES and Flare contributors);
//!   read 2026-11-27.
//! * DSML frame and value grammar — `output/dsml.rs` at
//!   `NVIDIA/hyperflare-inference` commit `18b16e17`, Apache License 2.0
//!   (Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES and Flare contributors);
//!   read 2026-11-27. The frame follows the Apache-2.0 deepseek-recipe parser.
//!
//! Proving tests (in `tool_parser.rs`):
//! * the 258-row corpus at every chunk split — `corpus_fixtures_match_at_every_split`
//! * the official spaced literal — `dsml_official_spaced_literal_parses_one_call`
//! * both spellings with either declared separator —
//!   `dsml_both_spellings_parse_with_either_declared_separator`
//! * mixed spellings in one frame — `dsml_mixed_spellings_parse_within_one_frame`
//! * arbitrary chunking — `random_frame_fuzz_matches_whole_and_chunked_parsers`

use super::*;

pub const DEFAULT_MAX_ARGUMENTS_BYTES: usize = 8 * 1024 * 1024;

/// The official DSML parser's complete-call bound (name + argument object).
pub const DSML_MAX_CALL_BYTES: usize = 1024 * 1024;

// Every accepted DSML tag spelling.
//
// The official DeepSeek 4.1 encoder declares `tag_separator = " "` and writes
// `<｜DSML｜ calls>` / `<｜DSML｜ invoke ...>`; older model output and Ember
// releases use the unspaced `<｜DSML｜tool_calls>` family. Both families (and
// the space-only mix the old Ember composer produced) are accepted no matter
// which separator the package declares, so one package reads either encoder's
// bytes. The declared separator only documents what the encoder emits.
pub(super) const DSML_OUTER_CLOSE: &[&str] = &[
    "</｜DSML｜ calls>",
    "</｜DSML｜calls>",
    "</｜DSML｜ tool_calls>",
    "</｜DSML｜tool_calls>",
];
pub(super) const DSML_INVOKE_OPEN: &[&str] = &["<｜DSML｜ invoke", "<｜DSML｜invoke"];
pub(super) const DSML_INVOKE_CLOSE: &[&str] = &["</｜DSML｜ invoke>", "</｜DSML｜invoke>"];
pub(super) const DSML_PARAMETER_OPEN: &[&str] = &["<｜DSML｜ parameter", "<｜DSML｜parameter"];
pub(super) const DSML_PARAMETER_CLOSE: &[&str] = &["</｜DSML｜ parameter>", "</｜DSML｜parameter>"];

/// Every tag that structurally nests inside a DSML `string="true"` parameter
/// value. The order is the order [`DsmlValueTag`] maps: parameter open,
/// parameter close, invoke open, invoke close, two spellings each. A model
/// writing a file, a command or an example in a string parameter writes these
/// tags as text; the value scanner counts the balanced ones so an inner
/// parameter close is content, never the end of the outer value.
pub(super) const DSML_VALUE_TAGS: &[&str] = &[
    "<｜DSML｜ parameter",
    "<｜DSML｜parameter",
    "</｜DSML｜ parameter>",
    "</｜DSML｜parameter>",
    "<｜DSML｜ invoke",
    "<｜DSML｜invoke",
    "</｜DSML｜ invoke>",
    "</｜DSML｜invoke>",
];

pub(super) const QWEN_TEXT_MARKERS: &[&str] = &["<tool_call>", "</tool_call>"];

/// The outer open markers. They start a frame; inside an example that never
/// closed, a later one starts a fresh frame so a real call is never swallowed.
pub(super) const DSML_OUTER_OPEN: &[&str] = &[
    "<｜DSML｜ calls>",
    "<｜DSML｜calls>",
    "<｜DSML｜ tool_calls>",
    "<｜DSML｜tool_calls>",
];

/// DSML markers recognized in ordinary text. The outer opens start a
/// structural frame; a bare invoke open starts one only if its name is
/// declared (round 2 of #1147). Stray closes are recognized so they can be
/// dropped rather than published as content (the frozen TC-034 "extra close
/// frame" row expects no content).
pub(super) const DSML_TEXT_MARKERS: &[&str] = &[
    "<｜DSML｜ calls>",
    "<｜DSML｜calls>",
    "<｜DSML｜ tool_calls>",
    "<｜DSML｜tool_calls>",
    "<｜DSML｜ invoke",
    "<｜DSML｜invoke",
    "</｜DSML｜ calls>",
    "</｜DSML｜calls>",
    "</｜DSML｜ tool_calls>",
    "</｜DSML｜tool_calls>",
    "</｜DSML｜ invoke>",
    "</｜DSML｜invoke>",
    "</｜DSML｜ parameter>",
    "</｜DSML｜parameter>",
];

/// The one added-vocabulary token inside a DSML tag.
pub(super) const DSML_TOKEN: &str = "｜DSML｜";

impl NativeParser {
    pub(super) fn step_qwen_call(
        &mut self,
        events: &mut Vec<NativeEvent>,
    ) -> Result<bool, NativeParseError> {
        self.consume_frame_ws();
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
            let tag_end = after + close + 1;
            if name.is_empty() {
                return Err(self.fail_emit(AMBIGUOUS));
            }
            if !self.frame_name_is_call(&name)? {
                // The example is text, including the `<tool_call>` opener and
                // the opening tag; the rest of this function element follows
                // in `QwenTextFunction`.
                let tag = self.buf[..tag_end].to_owned();
                self.emit_frame_text(&tag, events);
                self.drain_buf(tag_end);
                self.mode = Mode::QwenTextFunction;
                return Ok(true);
            }
            self.frame_prefix.clear();
            self.drain_buf(tag_end);
            if !self.begin_call(name, events)? {
                return Ok(false);
            }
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

    /// An undeclared Qwen function is content verbatim through its
    /// `</function>` close. The outer `<tool_call>` frame then continues to be
    /// parsed, so a real declared call later in the same frame is still a
    /// call.
    pub(super) fn step_qwen_text_function(
        &mut self,
        events: &mut Vec<NativeEvent>,
    ) -> Result<bool, NativeParseError> {
        let close = ["</function>", "<tool_call>"];
        if let Some((pos, len, index)) = find_marker(&self.buf, &self.kinds, &close) {
            let text = self.buf[..pos].to_owned();
            self.drain_buf(pos);
            self.emit_content_text(&text, events);
            if index == 0 {
                let marker = self.buf[..len].to_owned();
                self.drain_buf(len);
                self.emit_content_text(&marker, events);
                self.mode = Mode::QwenAfterFunction;
            } else {
                // The example never closed; a later `<tool_call>` is a fresh
                // frame, so a real call is not swallowed.
                let opener = self.buf[..len].to_owned();
                self.drain_buf(len);
                self.begin_frame(&opener);
                self.mode = Mode::QwenCall;
            }
            Ok(true)
        } else {
            let safe = safe_prefix_len(&self.buf, &self.kinds, &close);
            let text = self.buf[..safe].to_owned();
            self.drain_buf(safe);
            self.emit_content_text(&text, events);
            Ok(false)
        }
    }

    pub(super) fn step_qwen_function(&mut self) -> Result<bool, NativeParseError> {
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
                    self.begin_argument(key)?;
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

    pub(super) fn step_qwen_after_function(
        &mut self,
        events: &mut Vec<NativeEvent>,
    ) -> Result<bool, NativeParseError> {
        if self.frame_text {
            return self.step_qwen_after_text_function(events);
        }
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

    /// The tail of a Qwen frame that has already published an undeclared
    /// function as text: its outer close is content, and a later declared
    /// function opens a real call.
    fn step_qwen_after_text_function(
        &mut self,
        events: &mut Vec<NativeEvent>,
    ) -> Result<bool, NativeParseError> {
        let markers = ["</tool_call>", "<function="];
        let Some((pos, len, index)) = find_marker(&self.buf, &self.kinds, &markers) else {
            let safe = safe_prefix_len(&self.buf, &self.kinds, &markers);
            let text = self.buf[..safe].to_owned();
            self.drain_buf(safe);
            self.emit_content_text(&text, events);
            return Ok(false);
        };
        let head = self.buf[..pos].to_owned();
        self.emit_content_text(&head, events);
        self.drain_buf(pos);
        if index == 0 {
            let close = self.buf[..len].to_owned();
            self.drain_buf(len);
            self.emit_content_text(&close, events);
            self.mode = Mode::Text;
            self.frame_text = false;
            return Ok(true);
        }
        // A later `<function=name>`: declared names are real calls; another
        // undeclared one is text again.
        let after = len;
        let Some(end) = self.buf[after..].find('>') else {
            return Ok(false);
        };
        let name = self.buf[after..after + end].trim().to_owned();
        let tag_end = after + end + 1;
        if name.is_empty() {
            return Err(self.fail_emit(AMBIGUOUS));
        }
        if !self.frame_name_is_call(&name)? {
            let tag = self.buf[..tag_end].to_owned();
            self.drain_buf(tag_end);
            self.emit_content_text(&tag, events);
            self.mode = Mode::QwenTextFunction;
            return Ok(true);
        }
        self.drain_buf(tag_end);
        if !self.begin_call(name, events)? {
            return Ok(false);
        }
        self.frame_text = false;
        self.mode = Mode::QwenFunction;
        Ok(true)
    }

    pub(super) fn step_qwen_value(
        &mut self,
        events: &mut Vec<NativeEvent>,
    ) -> Result<bool, NativeParseError> {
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

    pub(super) fn step_glm_name(
        &mut self,
        events: &mut Vec<NativeEvent>,
    ) -> Result<bool, NativeParseError> {
        let markers = ["<arg_key>", "</tool_call>"];
        if let Some((pos, len, index)) = find_marker(&self.buf, &self.kinds, &markers) {
            self.name_buf.push_str(&self.buf[..pos]);
            let raw_name = std::mem::take(&mut self.name_buf);
            self.drain_buf(pos);
            let name = raw_name.trim().to_owned();
            if name.is_empty() {
                self.name_buf = raw_name;
                return Err(self.fail_emit(AMBIGUOUS));
            }
            if !self.frame_name_is_call(&name)? {
                // An undeclared name makes the whole single-call GLM frame
                // text: the `<tool_call>` opener, the name and the rest.
                let mut text = raw_name;
                text.push_str(&self.buf[..len]);
                self.drain_buf(len);
                self.emit_frame_text(&text, events);
                if index == 0 {
                    self.mode = Mode::GlmTextCall;
                } else {
                    self.mode = Mode::Text;
                    self.frame_text = false;
                }
                return Ok(true);
            }
            self.frame_prefix.clear();
            self.drain_buf(len);
            if !self.begin_call(name, events)? {
                return Ok(false);
            }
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

    /// An undeclared GLM call is content verbatim through `</tool_call>`.
    pub(super) fn step_glm_text_call(
        &mut self,
        events: &mut Vec<NativeEvent>,
    ) -> Result<bool, NativeParseError> {
        let close = ["</tool_call>", "<tool_call>"];
        if let Some((pos, len, index)) = find_marker(&self.buf, &self.kinds, &close) {
            let text = self.buf[..pos].to_owned();
            self.drain_buf(pos);
            self.emit_content_text(&text, events);
            if index == 0 {
                let marker = self.buf[..len].to_owned();
                self.drain_buf(len);
                self.emit_content_text(&marker, events);
                self.mode = Mode::Text;
                self.frame_text = false;
            } else {
                let opener = self.buf[..len].to_owned();
                self.drain_buf(len);
                self.begin_frame(&opener);
                self.name_buf.clear();
                self.mode = Mode::GlmName;
            }
            Ok(true)
        } else {
            let safe = safe_prefix_len(&self.buf, &self.kinds, &close);
            let text = self.buf[..safe].to_owned();
            self.drain_buf(safe);
            self.emit_content_text(&text, events);
            Ok(false)
        }
    }

    pub(super) fn step_glm_key(&mut self) -> Result<bool, NativeParseError> {
        let close = ["</arg_key>"];
        if let Some((pos, len, _)) = find_marker(&self.buf, &self.kinds, &close) {
            self.key.push_str(&self.buf[..pos]);
            self.drain_buf(pos + len);
            let key = self.key.trim().to_owned();
            self.begin_argument(key)?;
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

    pub(super) fn step_glm_value_start(&mut self) -> Result<bool, NativeParseError> {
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

    pub(super) fn step_glm_value(
        &mut self,
        events: &mut Vec<NativeEvent>,
    ) -> Result<bool, NativeParseError> {
        let close = ["</arg_value>"];
        if let Some((pos, len, _)) = find_marker(&self.buf, &self.kinds, &close) {
            let piece = self.buf[..pos].to_owned();
            self.drain_buf(pos + len);
            self.stream_value_chunk(&piece, events)?;
            let key = std::mem::take(&mut self.key);
            let value = self.finish_value_stream(&key, events)?;
            self.push_argument(key, value);
            self.glm_args_prose = false;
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

    pub(super) fn step_glm_args(
        &mut self,
        events: &mut Vec<NativeEvent>,
    ) -> Result<bool, NativeParseError> {
        self.consume_ws();
        if self.buf.is_empty() {
            return Ok(false);
        }
        let markers = ["<arg_key>", "</tool_call>", "</arg_value>", "</arg_key>"];
        if let Some((pos, len, index)) = find_marker(&self.buf, &self.kinds, &markers) {
            if self.glm_args_prose || !self.buf[..pos].trim().is_empty() {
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
                    self.glm_args_prose = false;
                    self.mode = Mode::GlmKey;
                }
                1 => {
                    self.drain_buf(pos + len);
                    self.finish_call(events)?;
                    self.glm_args_prose = false;
                    self.mode = Mode::Text;
                }
                _ => return Err(self.fail_emit(AMBIGUOUS)),
            }
            Ok(true)
        } else {
            let safe = safe_prefix_len(&self.buf, &self.kinds, &markers);
            if !self.buf[..safe].trim().is_empty() {
                self.glm_args_prose = true;
            }
            self.drain_buf(safe);
            Ok(false)
        }
    }

    /// A Qwen value that looks like JSON but does not parse keeps its raw text
    /// as a string; the API documents that arguments are not always valid.
    pub(super) fn qwen_value(&mut self, raw: &str) -> Value {
        let text = self.value_text(raw);
        self.typed_or_source(text, text)
    }

    /// GLM writes the same typed heuristic without Qwen's wrapping rule.
    pub(super) fn glm_value(&mut self, raw: &str) -> Value {
        self.typed_or_source(raw, raw)
    }

    /// A `string="false"` value is the JSON text the model wrote. Text that is
    /// not exactly one JSON value is kept as a string of the raw text, never a
    /// failed call (official #359, `helios/src/output/dsml.rs:48-61`). Text
    /// that announced itself as JSON and then failed is the same malformed
    /// arguments case as the other families.
    pub(super) fn dsml_value(&mut self, raw: &str) -> Value {
        if self.string_literal {
            return Value::String(raw.to_owned());
        }
        match dsml_json_value(raw) {
            Some(value) => value,
            None => {
                if json_shaped(raw.trim()) {
                    self.note_anomaly(NativeAnomaly::MalformedArguments);
                }
                Value::String(raw.to_owned())
            }
        }
    }
}
