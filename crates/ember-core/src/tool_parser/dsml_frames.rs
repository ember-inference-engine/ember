//! The DSML frame and string-value state machines.
//!
//! These are Ember's own recovery rules on top of the format facts in
//! `facts.rs`: an outer opener is a call only when a declared invoke follows
//! it, and a string value may hold the frame grammar as balanced text.

use super::*;

impl NativeParser {
    pub(super) fn step_dsml_outer(
        &mut self,
        events: &mut Vec<NativeEvent>,
    ) -> Result<bool, NativeParseError> {
        if self.frame_text {
            return self.step_dsml_text_frame(events);
        }
        // Hold the opener only until the first invoke tag proves the frame is
        // a call. A longer prefix is not a call: publish the opener as text.
        let bound = self.dsml_lookahead_bound();
        let whitespace = leading_whitespace_len(&self.buf);
        if self.frame_prefix.len().saturating_add(whitespace) > bound {
            self.note_anomaly(NativeAnomaly::UnstructuredFrameAsText);
            self.emit_frame_text("", events);
            self.dsml_text_outer_depth = 0;
            self.mode = Mode::DsmlTextFrame;
            return Ok(true);
        }
        self.consume_frame_ws();
        if self.buf.is_empty() {
            return Ok(false);
        }
        // A prefix that may still become an invoke opener is held.
        if is_partial_invoke_open(&self.buf) || is_partial_marker(&self.buf, DSML_OUTER_CLOSE) {
            return Ok(false);
        }
        let invoke_opener = dsml_invoke_open_len(&self.buf);
        if invoke_opener.is_none() {
            let outer_close = DSML_OUTER_CLOSE
                .iter()
                .find(|marker| self.buf.starts_with(**marker))
                .map(|marker| marker.len());
            if let Some(len) = outer_close {
                if self.dsml_invokes > 0 {
                    // The frame opened real calls; this is its ordinary close.
                    self.drain_buf(len);
                    self.mode = Mode::Text;
                    self.frame_text = false;
                    return Ok(true);
                }
            } else if self.dsml_invokes > 0 {
                // After a declared call the frame must continue with an invoke
                // or close. Prose here is the declared frame's grammar break.
                return Err(self.fail_emit(AMBIGUOUS));
            }
            // Prose, a nested outer opener or an empty frame's close: the
            // opener is not followed by an invoke, so it is the model's text.
            // Parsing continues after it in the text-frame branch.
            self.note_anomaly(NativeAnomaly::UnstructuredFrameAsText);
            self.emit_frame_text("", events);
            self.dsml_text_outer_depth = 0;
            self.mode = Mode::DsmlTextFrame;
            return Ok(true);
        }
        let opener_len = invoke_opener.expect("checked above");
        let Some(end) = find_tag_end(&self.buf) else {
            if self.frame_prefix.len().saturating_add(self.buf.len()) > bound {
                let tail = self.take_buf();
                self.note_anomaly(NativeAnomaly::UnstructuredFrameAsText);
                self.emit_frame_text(&tail, events);
                self.dsml_text_outer_depth = 0;
                self.mode = Mode::DsmlTextFrame;
                return Ok(true);
            }
            return Ok(false);
        };
        let tag = self.buf[..end + 1].to_owned();
        let raw_attrs = self.buf[opener_len..end].to_owned();
        let attrs = parse_attrs(&raw_attrs);
        self.drain_buf(end + 1);
        match self.decide_dsml_invoke(attrs.as_ref(), &raw_attrs)? {
            DsmlInvokeDecision::Call(name) => {
                self.frame_prefix.clear();
                if !self.begin_call(name, events)? {
                    return Ok(false);
                }
                self.frame_text = false;
                self.dsml_invokes += 1;
                self.mode = Mode::DsmlInvoke;
            }
            DsmlInvokeDecision::TextInvoke => {
                self.note_anomaly(NativeAnomaly::UnstructuredFrameAsText);
                self.emit_frame_text(&tag, events);
                self.dsml_invokes += 1;
                self.mode = Mode::DsmlTextInvoke;
            }
            DsmlInvokeDecision::TextFrame => {
                self.note_anomaly(NativeAnomaly::UnstructuredFrameAsText);
                self.emit_frame_text(&tag, events);
                self.dsml_invokes = 0;
                self.dsml_text_outer_depth = 0;
                self.mode = Mode::DsmlTextFrame;
            }
        }
        Ok(true)
    }

    /// A frame whose opener was not followed by an invoke at all: every byte
    /// through the matching outer close is text, inner tags included. Nested
    /// outer frames are balanced so a complete example is never re-read as a
    /// call; the close that returns the nesting to zero ends the text.
    pub(super) fn step_dsml_text_until_outer(
        &mut self,
        events: &mut Vec<NativeEvent>,
    ) -> Result<bool, NativeParseError> {
        let Some((pos, len, is_close)) =
            find_either_marker(&self.buf, &self.kinds, DSML_OUTER_CLOSE, DSML_OUTER_OPEN)
        else {
            let safe =
                safe_prefix_len_either(&self.buf, &self.kinds, DSML_OUTER_CLOSE, DSML_OUTER_OPEN);
            let text = self.buf[..safe].to_owned();
            self.drain_buf(safe);
            self.emit_content_text(&text, events);
            return Ok(false);
        };
        if !is_close {
            let text = self.buf[..pos + len].to_owned();
            self.drain_buf(pos + len);
            self.emit_content_text(&text, events);
            self.dsml_text_outer_depth += 1;
            return Ok(true);
        }
        let text = self.buf[..pos + len].to_owned();
        self.drain_buf(pos + len);
        self.emit_content_text(&text, events);
        if self.dsml_text_outer_depth > 0 {
            self.dsml_text_outer_depth -= 1;
            return Ok(true);
        }
        self.mode = Mode::Text;
        self.frame_text = false;
        Ok(true)
    }

    /// The tail of an outer frame already published as text. The outer close
    /// is content; a later declared invoke is still a real call.
    pub(super) fn step_dsml_text_frame(
        &mut self,
        events: &mut Vec<NativeEvent>,
    ) -> Result<bool, NativeParseError> {
        let Some((pos, len, is_invoke)) =
            find_either_marker(&self.buf, &self.kinds, DSML_INVOKE_OPEN, DSML_OUTER_CLOSE)
        else {
            let safe =
                safe_prefix_len_either(&self.buf, &self.kinds, DSML_INVOKE_OPEN, DSML_OUTER_CLOSE);
            let text = self.buf[..safe].to_owned();
            self.drain_buf(safe);
            self.emit_content_text(&text, events);
            return Ok(false);
        };
        if !is_invoke {
            // Once the outer opener is text, its close is part of the example.
            let text = self.buf[..pos + len].to_owned();
            self.drain_buf(pos + len);
            self.emit_content_text(&text, events);
            self.mode = Mode::Text;
            self.frame_text = false;
            return Ok(true);
        }
        let head = self.buf[..pos].to_owned();
        self.drain_buf(pos);
        self.emit_content_text(&head, events);
        let Some(opener_len) = dsml_invoke_open_len(&self.buf) else {
            unreachable!("find_either_marker matched an invoke opener")
        };
        let Some(end) = find_tag_end(&self.buf) else {
            return Ok(false);
        };
        let tag = self.buf[..end + 1].to_owned();
        let raw_attrs = self.buf[opener_len..end].to_owned();
        let attrs = parse_attrs(&raw_attrs);
        self.drain_buf(end + 1);
        match self.decide_dsml_invoke(attrs.as_ref(), &raw_attrs)? {
            DsmlInvokeDecision::Call(name) => {
                self.frame_prefix.clear();
                if !self.begin_call(name, events)? {
                    return Ok(false);
                }
                self.frame_text = false;
                self.dsml_invokes += 1;
                self.mode = Mode::DsmlInvoke;
            }
            DsmlInvokeDecision::TextInvoke => {
                self.note_anomaly(NativeAnomaly::UnstructuredFrameAsText);
                self.emit_content_text(&tag, events);
                self.dsml_invokes += 1;
                self.mode = Mode::DsmlTextInvoke;
            }
            DsmlInvokeDecision::TextFrame => {
                self.note_anomaly(NativeAnomaly::UnstructuredFrameAsText);
                self.emit_content_text(&tag, events);
                self.dsml_text_outer_depth = 0;
                self.mode = Mode::DsmlTextFrame;
            }
        }
        Ok(true)
    }

    /// A bare invoke (no `<｜DSML｜ calls>` outer frame) is a call only when
    /// its tag is one: a complete attribute list naming a declared tool. Any
    /// other bare invoke is text through its close, then ordinary text.
    pub(super) fn step_dsml_bare_invoke(
        &mut self,
        opener: &str,
        events: &mut Vec<NativeEvent>,
    ) -> Result<bool, NativeParseError> {
        let opener_len = opener.len();
        let Some(end) = find_tag_end(&self.buf) else {
            if self.buf.len() > self.dsml_lookahead_bound() {
                let tail = self.take_buf();
                self.note_anomaly(NativeAnomaly::UnstructuredFrameAsText);
                self.emit_content_text(&tail, events);
                self.dsml_bare_invoke = true;
                self.mode = Mode::DsmlTextInvoke;
                return Ok(true);
            }
            return Ok(false);
        };
        let tag = self.buf[..end + 1].to_owned();
        let raw_attrs = self.buf[opener_len..end].to_owned();
        let attrs = parse_attrs(&raw_attrs);
        self.drain_buf(end + 1);
        match self.decide_dsml_invoke(attrs.as_ref(), &raw_attrs)? {
            DsmlInvokeDecision::Call(name) => {
                if !self.begin_call(name, events)? {
                    return Ok(false);
                }
                self.dsml_bare_invoke = true;
                self.dsml_invokes = 1;
                self.frame_text = false;
                self.mode = Mode::DsmlInvoke;
            }
            DsmlInvokeDecision::TextInvoke => {
                self.note_anomaly(NativeAnomaly::UnstructuredFrameAsText);
                self.emit_content_text(&tag, events);
                self.dsml_bare_invoke = true;
                self.dsml_invokes = 1;
                self.mode = Mode::DsmlTextInvoke;
            }
            DsmlInvokeDecision::TextFrame => {
                self.note_anomaly(NativeAnomaly::UnstructuredFrameAsText);
                self.emit_content_text(&tag, events);
                self.dsml_bare_invoke = false;
                self.dsml_invokes = 0;
                self.dsml_text_outer_depth = 0;
                self.mode = Mode::DsmlTextFrame;
            }
        }
        Ok(true)
    }

    /// An undeclared DSML invoke is content verbatim through its close; the
    /// outer frame then continues, so a later declared invoke is a real call.
    pub(super) fn step_dsml_text_invoke(
        &mut self,
        events: &mut Vec<NativeEvent>,
    ) -> Result<bool, NativeParseError> {
        if let Some((pos, len, is_close)) =
            find_either_marker(&self.buf, &self.kinds, DSML_INVOKE_CLOSE, DSML_OUTER_OPEN)
        {
            let text = self.buf[..pos].to_owned();
            self.drain_buf(pos);
            self.emit_content_text(&text, events);
            if is_close {
                let close = self.buf[..len].to_owned();
                self.drain_buf(len);
                self.emit_content_text(&close, events);
                if self.dsml_bare_invoke {
                    self.dsml_bare_invoke = false;
                    self.mode = Mode::Text;
                } else {
                    self.mode = Mode::DsmlOuter;
                }
            } else {
                // An outer opener here may be written inside a parameter value
                // of the example (a model quoting the format). It is that
                // value's text when the example's own parameter closes next;
                // it starts a fresh frame only when the example's value never
                // closes, which is the shape where invoke structure follows
                // before any parameter close (round 1's unclosed example).
                // The nearest marker after the opener decides, so a chunk
                // boundary inside the value holds the opener until one arrives.
                const VALUE_MARKERS: &[&str] = &[
                    "<｜DSML｜ parameter",
                    "<｜DSML｜parameter",
                    "</｜DSML｜ parameter>",
                    "</｜DSML｜parameter>",
                ];
                const FRAME_MARKERS: &[&str] = &[
                    "<｜DSML｜ invoke",
                    "<｜DSML｜invoke",
                    "</｜DSML｜ invoke>",
                    "</｜DSML｜invoke>",
                    "<｜DSML｜ calls>",
                    "<｜DSML｜calls>",
                    "<｜DSML｜ tool_calls>",
                    "<｜DSML｜tool_calls>",
                    "</｜DSML｜ calls>",
                    "</｜DSML｜calls>",
                    "</｜DSML｜ tool_calls>",
                    "</｜DSML｜tool_calls>",
                ];
                let rest = len;
                let Some((_, _, inside_value)) = find_either_marker(
                    &self.buf[rest..],
                    &self.kinds[rest..],
                    VALUE_MARKERS,
                    FRAME_MARKERS,
                ) else {
                    return Ok(false);
                };
                let opener = self.buf[..len].to_owned();
                self.drain_buf(len);
                if inside_value {
                    self.emit_content_text(&opener, events);
                    return Ok(true);
                }
                // The example never closed its invoke. A later outer opener is
                // a fresh frame: start it so a real declared call is parsed.
                self.begin_frame(&opener);
                self.dsml_invokes = 0;
                self.dsml_bare_invoke = false;
                self.mode = Mode::DsmlOuter;
            }
            Ok(true)
        } else {
            let safe =
                safe_prefix_len_either(&self.buf, &self.kinds, DSML_INVOKE_CLOSE, DSML_OUTER_OPEN);
            let text = self.buf[..safe].to_owned();
            self.drain_buf(safe);
            self.emit_content_text(&text, events);
            Ok(false)
        }
    }

    pub(super) fn step_dsml_invoke(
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
            if self.dsml_bare_invoke {
                self.dsml_bare_invoke = false;
                self.mode = Mode::Text;
            } else {
                self.mode = Mode::DsmlOuter;
            }
            return Ok(true);
        }
        let after = pos + len;
        let tag_end = find_tag_end(&self.buf[pos..]).map(|offset| pos + offset);
        let close_marker = match tag_end {
            Some(end) => end.checked_sub(after).and_then(|max_offset| {
                find_marker_up_to(
                    &self.buf[after..],
                    &self.kinds[after..],
                    DSML_PARAMETER_CLOSE,
                    max_offset,
                )
                .map(|(offset, length, _)| (after + offset, length))
            }),
            None => find_marker(
                &self.buf[after..],
                &self.kinds[after..],
                DSML_PARAMETER_CLOSE,
            )
            .map(|(offset, length, _)| (after + offset, length)),
        };
        // The model sometimes writes `<parameter name="p"VALUE</parameter>`:
        // the opening tag never gets its `>`, so the only `>` before the value
        // is the close's own. Recover the intended call from the attribute
        // prefix; a value that really contains `>` keeps a proper tag end
        // before the close and is not this shape.
        let unclosed = match (tag_end, close_marker) {
            (Some(end), Some((close_at, _))) => end >= close_at,
            (None, Some(_)) => true,
            _ => false,
        };
        if unclosed {
            let (close_at, _) = close_marker.expect("checked above");
            if let Some((attrs, value_start)) = parse_open_prefix(&self.buf[after..close_at]) {
                if attrs.name_count == 1 {
                    if let Some(name) = attrs.name.filter(|name| !name.is_empty()) {
                        self.drain_buf(after + value_start);
                        self.begin_argument(name)?;
                        self.raw.clear();
                        self.string_literal = attrs.string == Some(true);
                        self.dsml_value_param_depth = 0;
                        self.dsml_value_invoke_depth = 0;
                        self.dsml_value_discarded_close = false;
                        self.mode = Mode::DsmlValue;
                        return Ok(true);
                    }
                }
            }
            return Err(self.fail_emit(AMBIGUOUS));
        }
        let Some(close) = tag_end else {
            return Ok(false);
        };
        let attrs = parse_attrs(&self.buf[after..close]);
        self.drain_buf(close + 1);
        let Some(attrs) = attrs else {
            return Err(self.fail_emit(AMBIGUOUS));
        };
        if attrs.name_count > 1 {
            return Err(self.fail_finish(CONTRADICTORY));
        }
        let Some(name) = attrs.name.filter(|name| !name.is_empty()) else {
            return Err(self.fail_emit(AMBIGUOUS));
        };
        self.begin_argument(name)?;
        self.raw.clear();
        self.string_literal = attrs.string == Some(true);
        self.dsml_value_param_depth = 0;
        self.dsml_value_invoke_depth = 0;
        self.dsml_value_discarded_close = false;
        self.mode = Mode::DsmlValue;
        Ok(true)
    }

    /// A DSML string value may contain the frame grammar itself: an agent
    /// writing a file, a command or an example into a `string="true"`
    /// parameter. The value is scanned as balanced parameter/invoke nesting
    /// (an inner parameter close is content), and a depth-zero parameter close
    /// ends the value only when the bytes after it are a sibling parameter or
    /// the call's invoke close. The bytes are buffered anyway for the DSML
    /// value conversion, so holding the close until its follower decides costs
    /// no extra wire latency; the hold is bounded by the argument bound.
    ///
    /// The buffer may hold the whole value plus the closing tags that end it,
    /// so a length check at entry would count those tags against the bound and
    /// refuse a value that is exactly at it. The value bytes are
    /// charged as they drain; only the one path that can hold an unterminated
    /// inner tag is bounded here.
    pub(super) fn step_dsml_value(
        &mut self,
        events: &mut Vec<NativeEvent>,
    ) -> Result<bool, NativeParseError> {
        loop {
            let Some((pos, len, index)) = find_marker(&self.buf, &self.kinds, DSML_VALUE_TAGS)
            else {
                let safe = safe_prefix_len(&self.buf, &self.kinds, DSML_VALUE_TAGS);
                if safe == 0 {
                    self.stream_value_chunk("", events)?;
                } else if safe == self.buf.len() && safe >= 256 {
                    let piece = self.take_buf();
                    self.stream_value_chunk(&piece, events)?;
                } else {
                    let piece = self.buf[..safe].to_owned();
                    self.drain_buf(safe);
                    self.stream_value_chunk(&piece, events)?;
                }
                return Ok(false);
            };
            if pos > 0 {
                let piece = self.buf[..pos].to_owned();
                self.drain_buf(pos);
                self.stream_value_chunk(&piece, events)?;
                continue;
            }
            match dsml_value_tag(index) {
                DsmlValueTag::ParameterOpen | DsmlValueTag::InvokeOpen => {
                    let tag_end = find_tag_end(&self.buf);
                    // An inner open with no `>` before the value's close is a
                    // fragment the model wrote as text, not a nested tag. Do
                    // not raise the depth for it, or the real close would be
                    // swallowed.
                    // Only an inner invoke fragment is recovered this way. A
                    // parameter open is still counted when its `>` is the
                    // value close's own, because a real example may nest a
                    // whole parameter and its close.
                    let unterminated = if dsml_value_tag(index) == DsmlValueTag::InvokeOpen {
                        let next_close = match tag_end {
                            Some(end) => {
                                find_marker_up_to(&self.buf, &self.kinds, DSML_PARAMETER_CLOSE, end)
                                    .map(|(offset, _, _)| offset)
                            }
                            None => find_marker(&self.buf, &self.kinds, DSML_PARAMETER_CLOSE)
                                .map(|(offset, _, _)| offset),
                        };
                        match (tag_end, next_close) {
                            (None, Some(_)) => true,
                            (Some(end), Some(close)) => end >= close,
                            _ => false,
                        }
                    } else {
                        false
                    };
                    if unterminated {
                        let marker = self.buf[..len].to_owned();
                        self.drain_buf(len);
                        self.stream_value_chunk(&marker, events)?;
                        continue;
                    }
                    let Some(end) = tag_end else {
                        if self.buf.len() > self.config.max_arguments_bytes {
                            return Err(self.fail_emit(OVER_BOUND));
                        }
                        return Ok(false);
                    };
                    let tag = self.buf[..end + 1].to_owned();
                    self.drain_buf(end + 1);
                    self.stream_value_chunk(&tag, events)?;
                    if dsml_value_tag(index) == DsmlValueTag::ParameterOpen {
                        self.dsml_value_param_depth += 1;
                    } else {
                        self.dsml_value_invoke_depth += 1;
                    }
                }
                DsmlValueTag::ParameterClose => {
                    if self.dsml_value_param_depth > 0 {
                        let close = self.buf[..len].to_owned();
                        self.drain_buf(len);
                        self.stream_value_chunk(&close, events)?;
                        self.dsml_value_param_depth -= 1;
                        continue;
                    }
                    match dsml_close_follower(&self.buf[len..]) {
                        DsmlCloseFollower::Ends => {
                            self.drain_buf(len);
                            // An empty value has no chunk to initialise the
                            // argument prefix; do it before taking the key.
                            self.ensure_value_output(events);
                            let key = std::mem::take(&mut self.key);
                            let value = self.finish_value_stream(&key, events)?;
                            self.push_argument(key, value);
                            self.dsml_value_param_depth = 0;
                            self.dsml_value_invoke_depth = 0;
                            self.dsml_value_discarded_close = false;
                            self.mode = Mode::DsmlInvoke;
                            return Ok(true);
                        }
                        DsmlCloseFollower::NeedMore
                            if self.buf.len() > self.dsml_lookahead_bound() =>
                        {
                            // No bounded follower can still arrive; this close
                            // is content.
                            let close = self.buf[..len].to_owned();
                            self.drain_buf(len);
                            self.stream_value_chunk(&close, events)?;
                            self.dsml_value_discarded_close = true;
                        }
                        DsmlCloseFollower::NeedMore => return Ok(false),
                        DsmlCloseFollower::Content => {
                            let close = self.buf[..len].to_owned();
                            self.drain_buf(len);
                            self.stream_value_chunk(&close, events)?;
                            self.dsml_value_discarded_close = true;
                        }
                    }
                }
                DsmlValueTag::InvokeClose => {
                    if self.dsml_value_invoke_depth > 0 {
                        let close = self.buf[..len].to_owned();
                        self.drain_buf(len);
                        self.stream_value_chunk(&close, events)?;
                        self.dsml_value_invoke_depth -= 1;
                        continue;
                    }
                    if self.dsml_value_discarded_close {
                        // A parameter close already ended the value; bytes
                        // before the call's invoke close are the malformed
                        // tail.
                        return Err(self.fail_emit(AMBIGUOUS));
                    }
                    let close = self.buf[..len].to_owned();
                    self.drain_buf(len);
                    self.stream_value_chunk(&close, events)?;
                }
            }
        }
    }
}
