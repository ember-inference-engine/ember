//! The DSML frame and string-value state machines (round 2 of #1147).
//!
//! These are Ember's own recovery rules on top of the format facts in
//! `facts.rs`: an outer opener is a call only when a declared invoke follows
//! it, and a string value may hold the frame grammar as balanced text.

use super::*;

impl NativeParser {
    /// The matched DSML opener contains neither quotes nor `>`. Only its
    /// attribute suffix can change quote state or terminate the tag.
    fn dsml_tag_end(&self, opener_len: usize) -> Option<usize> {
        find_tag_end(&self.buf[opener_len..]).map(|offset| opener_len + offset)
    }

    /// Bounded variant of [`Self::dsml_tag_end`] that only considers tags whose
    /// total length (`end + 1`) is at most `max_total_len` bytes.
    fn dsml_tag_end_up_to(&self, opener_len: usize, max_total_len: usize) -> Option<usize> {
        let max_suffix = max_total_len.checked_sub(opener_len)?;
        find_tag_end_up_to(&self.buf[opener_len..], max_suffix).map(|offset| opener_len + offset)
    }

    /// Decide a complete invoke header while its bytes are still in the cursor.
    /// A declared call needs only the parsed name; text recovery publishes the
    /// original bytes, including whitespace and quoting, straight from the cursor.
    fn consume_dsml_invoke_tag(
        &mut self,
        opener_len: usize,
        end: usize,
        events: &mut Vec<NativeEvent>,
    ) -> Result<DsmlInvokeDecision, NativeParseError> {
        let decision = self.decide_dsml_invoke(opener_len, end);
        if matches!(
            decision,
            Ok(DsmlInvokeDecision::TextInvoke | DsmlInvokeDecision::TextFrame)
        ) {
            self.note_anomaly(NativeAnomaly::UnstructuredFrameAsText);
            if self.mode == Mode::DsmlOuter && !self.frame_text {
                self.emit_frame_text("", events);
            }
            self.emit_content_prefix(end + 1, events);
        } else {
            self.drain_buf(end + 1);
        }
        decision
    }

    fn decide_dsml_invoke(
        &mut self,
        opener_len: usize,
        end: usize,
    ) -> Result<DsmlInvokeDecision, NativeParseError> {
        let raw_attrs = &self.buf[opener_len..end];
        let (name, valid) = match parse_attrs(raw_attrs) {
            Some(attrs) if attrs.name_count > 1 => return Err(self.fail_finish(CONTRADICTORY)),
            Some(attrs) => (attrs.name, true),
            // Broken syntax after a declared name must still be a call error.
            None => (lenient_attribute(raw_attrs, "name"), false),
        };
        let Some(name) = name.filter(|name| !name.is_empty()) else {
            return Ok(DsmlInvokeDecision::TextFrame);
        };
        if !self.frame_name_is_call(&name)? {
            return Ok(DsmlInvokeDecision::TextInvoke);
        }
        if !valid {
            return Err(self.fail_emit(AMBIGUOUS));
        }
        Ok(DsmlInvokeDecision::Call(name))
    }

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
        if is_partial_marker(&self.buf, &self.kinds, DSML_INVOKE_OPEN)
            || is_partial_marker(&self.buf, &self.kinds, DSML_OUTER_CLOSE)
        {
            return Ok(false);
        }
        let invoke_opener = dsml_marker_len(&self.buf, &self.kinds, DSML_INVOKE_OPEN);
        if invoke_opener.is_none() {
            let outer_close = dsml_marker_len(&self.buf, &self.kinds, DSML_OUTER_CLOSE);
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
        let max_tag_len = bound.saturating_sub(self.frame_prefix.len());
        let Some(end) = self.dsml_tag_end_up_to(opener_len, max_tag_len) else {
            if self.frame_prefix.len().saturating_add(self.buf.len()) >= bound {
                self.note_anomaly(NativeAnomaly::UnstructuredFrameAsText);
                self.emit_frame_text("", events);
                self.emit_content_prefix(opener_len, events);
                self.dsml_text_outer_depth = 0;
                self.mode = Mode::DsmlTextFrame;
                return Ok(true);
            }
            return Ok(false);
        };
        match self.consume_dsml_invoke_tag(opener_len, end, events)? {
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
                self.dsml_invokes += 1;
                self.mode = Mode::DsmlTextInvoke;
            }
            DsmlInvokeDecision::TextFrame => {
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
        let bound = self.dsml_lookahead_bound();
        let opener_len = len;
        let Some(end) = self.dsml_tag_end_up_to(opener_len, bound) else {
            if self.buf.len() >= bound {
                self.note_anomaly(NativeAnomaly::UnstructuredFrameAsText);
                self.emit_content_prefix(opener_len, events);
                self.dsml_text_outer_depth = 0;
                self.mode = Mode::DsmlTextFrame;
                return Ok(true);
            }
            return Ok(false);
        };
        match self.consume_dsml_invoke_tag(opener_len, end, events)? {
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
                self.dsml_invokes += 1;
                self.mode = Mode::DsmlTextInvoke;
            }
            DsmlInvokeDecision::TextFrame => {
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
        let bound = self.dsml_lookahead_bound();
        let opener_len = opener.len();
        let Some(end) = self.dsml_tag_end_up_to(opener_len, bound) else {
            if self.buf.len() >= bound {
                self.note_anomaly(NativeAnomaly::UnstructuredFrameAsText);
                self.emit_content_prefix(opener_len, events);
                self.dsml_bare_invoke = true;
                self.mode = Mode::DsmlTextInvoke;
                return Ok(true);
            }
            return Ok(false);
        };
        match self.consume_dsml_invoke_tag(opener_len, end, events)? {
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
                self.dsml_bare_invoke = true;
                self.dsml_invokes = 1;
                self.mode = Mode::DsmlTextInvoke;
            }
            DsmlInvokeDecision::TextFrame => {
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
                let bound = self.dsml_lookahead_bound();
                let rest = len;
                let decision = bound.checked_sub(rest).and_then(|max_offset| {
                    find_either_marker_up_to(
                        &self.buf[rest..],
                        &self.kinds[rest..],
                        VALUE_MARKERS,
                        FRAME_MARKERS,
                        max_offset,
                    )
                });
                let inside_value = match decision {
                    Some((_, _, inside_value)) => inside_value,
                    None => {
                        let safe = safe_prefix_len_either(
                            &self.buf[rest..],
                            &self.kinds[rest..],
                            VALUE_MARKERS,
                            FRAME_MARKERS,
                        );
                        if rest.saturating_add(safe) > bound {
                            true
                        } else {
                            return Ok(false);
                        }
                    }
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
        // Leading whitespace is gone. A later marker cannot make any
        // intervening byte legal, so only examine the marker at the cursor.
        // A lone `<` is a compatible prefix of both spellings of either tag.
        let is_close = self.buf.starts_with("</");
        let markers = if is_close {
            DSML_INVOKE_CLOSE
        } else {
            DSML_PARAMETER_OPEN
        };
        let Some(len) = dsml_marker_len(&self.buf, &self.kinds, markers) else {
            return if is_partial_marker(&self.buf, &self.kinds, markers) {
                Ok(false)
            } else {
                Err(self.fail_emit(AMBIGUOUS))
            };
        };
        if is_close {
            self.drain_buf(len);
            self.finish_call(events)?;
            if self.dsml_bare_invoke {
                self.dsml_bare_invoke = false;
                self.mode = Mode::Text;
            } else {
                self.mode = Mode::DsmlOuter;
            }
            return Ok(true);
        }
        let after = len;
        // Both a complete header and the malformed-header recovery below
        // need a literal `>`. Until one arrives neither scan can succeed.
        if !self.buf[after..].contains('>') {
            return Ok(false);
        }
        let tag_end = self.dsml_tag_end(after);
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

    /// TC-019: an unmatched invoke close after a parameter close was
    /// discarded as content is a malformed tail, not part of the value.
    pub(super) fn value_invoke_close_is_malformed(&self) -> bool {
        self.dsml_value_discarded_close && self.dsml_value_invoke_depth == 0
    }

    fn stream_dsml_value_prefix(
        &mut self,
        bytes: usize,
        events: &mut Vec<NativeEvent>,
    ) -> Result<(), NativeParseError> {
        // Value streaming updates call/output state without reading either
        // input cursor. Lend it the bytes before drain_buf can compact them.
        let buf = std::mem::replace(&mut self.buf, BufCursor::new());
        let result = self.stream_value_chunk(&buf[..bytes], events);
        self.buf = buf;
        self.drain_buf(bytes); // consume both cursors even on a value-bound error
        result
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
    /// refuse a value that is exactly at it (TC-017). The value bytes are
    /// charged as they drain; only the one path that can hold an unterminated
    /// inner tag is bounded here.
    pub(super) fn step_dsml_value(
        &mut self,
        events: &mut Vec<NativeEvent>,
    ) -> Result<bool, NativeParseError> {
        loop {
            let (safe, tag) = scan_value_tag(&self.buf, &self.kinds);
            let Some(index) = tag else {
                if safe == 0 {
                    self.stream_value_chunk("", events)?;
                } else if safe == self.buf.len() && safe >= 256 && self.buf.head == 0 {
                    // Release a large whole allocation. With an advanced head,
                    // take_buf would copy the tail and retain the allocation.
                    let piece = self.take_buf();
                    self.stream_value_chunk(&piece, events)?;
                } else {
                    self.stream_dsml_value_prefix(safe, events)?;
                }
                return Ok(false);
            };
            if safe > 0 {
                self.stream_dsml_value_prefix(safe, events)?;
            }
            let marker = DSML_VALUE_TAGS[index];
            let len = marker.len();
            match dsml_value_tag(index) {
                DsmlValueTag::ParameterOpen | DsmlValueTag::InvokeOpen => {
                    let tag_end = self.dsml_tag_end(len);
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
                        self.drain_buf(len);
                        self.stream_value_chunk(marker, events)?;
                        continue;
                    }
                    let Some(end) = tag_end else {
                        if self.buf.len() > self.config.max_arguments_bytes {
                            return Err(self.fail_emit(OVER_BOUND));
                        }
                        return Ok(false);
                    };
                    self.stream_dsml_value_prefix(end + 1, events)?;
                    if dsml_value_tag(index) == DsmlValueTag::ParameterOpen {
                        self.dsml_value_param_depth += 1;
                    } else {
                        self.dsml_value_invoke_depth += 1;
                    }
                }
                DsmlValueTag::ParameterClose => {
                    if self.dsml_value_param_depth > 0 {
                        self.drain_buf(len);
                        self.stream_value_chunk(marker, events)?;
                        self.dsml_value_param_depth -= 1;
                        continue;
                    }
                    match dsml_close_follower(&self.buf[len..], &self.kinds[len..]) {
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
                            self.drain_buf(len);
                            self.stream_value_chunk(marker, events)?;
                            self.dsml_value_discarded_close = true;
                        }
                        DsmlCloseFollower::NeedMore => return Ok(false),
                        DsmlCloseFollower::Content => {
                            self.drain_buf(len);
                            self.stream_value_chunk(marker, events)?;
                            self.dsml_value_discarded_close = true;
                        }
                    }
                }
                DsmlValueTag::InvokeClose => {
                    if self.value_invoke_close_is_malformed() {
                        return Err(self.fail_emit(AMBIGUOUS));
                    }
                    if self.dsml_value_invoke_depth > 0 {
                        self.drain_buf(len);
                        self.stream_value_chunk(marker, events)?;
                        self.dsml_value_invoke_depth -= 1;
                        continue;
                    }
                    self.drain_buf(len);
                    self.stream_value_chunk(marker, events)?;
                }
            }
        }
    }
}

/// Bytes safe to stream and, if complete, the value tag that follows.
fn scan_value_tag(buf: &str, kinds: &[Provenance]) -> (usize, Option<usize>) {
    let bytes = buf.as_bytes();
    let mut from = 0usize;
    while let Some(rel) = buf[from..].find('<') {
        let pos = from + rel;
        let tail = &bytes[pos..];
        // Every entry in `DSML_VALUE_TAGS` begins with `<｜` (0x3C, 0xEF, ...)
        // or `</｜` (0x3C, 0x2F, 0xEF, ...). Skip ordinary `<` characters in
        // source code (`Vec<T>`, `a < b`, `<div>`, `</div>`) in one check.
        let candidates: &[usize] = if tail.len() == 1 {
            &[0, 1, 2, 3, 4, 5, 6, 7]
        } else {
            match tail[1] {
                0xEF => &[0, 1, 4, 5],
                b'/' => {
                    if tail.len() >= 3 && tail[2] != 0xEF {
                        from = pos + 1;
                        continue;
                    }
                    &[2, 3, 6, 7]
                }
                _ => {
                    from = pos + 1;
                    continue;
                }
            }
        };
        for &index in candidates {
            let marker = DSML_VALUE_TAGS[index];
            let n = tail.len().min(marker.len());
            if tail[..n] == marker.as_bytes()[..n]
                && marker_prefix_matches(&kinds[pos..pos + n], marker)
            {
                // The spellings are prefix-free and contain no second '<',
                // so neither a complete nor a partial match can hide another.
                return (pos, (n == marker.len()).then_some(index));
            }
        }
        from = pos + 1;
    }
    (buf.len(), None)
}
