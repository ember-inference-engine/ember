//! The visible-answer hold-back and the protocol render helpers; moved out of `serve.rs` unchanged (wave 2).
use super::*;

/// First answer-content byte in the visible token stream: `split_answer`'s
/// reasoning split, expressed as an offset for both response projections.
pub(crate) fn answer_content_state(
    tokenizer: &ember_core::Tokenizer,
    out: &[u32],
) -> Result<(usize, bool)> {
    let (start, marker_seen, _) = answer_content_state_with_close(tokenizer, out)?;
    Ok((start, marker_seen))
}

/// [`answer_content_state`] with the text close it found. The native view needs
/// the marker's byte range, not just the answer start, so its reasoning region
/// and its parser start name the same boundary as the buffered body.
pub(crate) fn answer_content_state_with_close(
    tokenizer: &ember_core::Tokenizer,
    out: &[u32],
) -> Result<(usize, bool, Option<ember_core::reasoning::ReasoningClose>)> {
    let full = tokenizer.decode_visible(out)?;
    let (close, _, answer) = split_answer_close(tokenizer, out)?;
    let channel_open = tokenizer.channel_open_id();
    let channel_close = tokenizer.channel_close_id();
    // Only a close event ends reasoning. `split_answer_close` also reports a
    // reasoning value for an open channel whose close has not arrived yet,
    // which must not release the answer gate.
    let marker_seen = close.is_some()
        || channel_open.is_some_and(|open| {
            out.contains(&open) && channel_close.is_some_and(|close| out.contains(&close))
        });
    let start = full.len().checked_sub(answer.len()).ok_or_else(|| {
        LogprobHttpError::invalid_output(
            "answer content is not a suffix of the decoded token stream",
        )
    })?;
    if !full[start..].eq(&answer) {
        return Err(LogprobHttpError::invalid_output(
            "answer content is not a suffix of the decoded token stream",
        )
        .into());
    }
    Ok((start, marker_seen, close))
}

/// The channel family's visible preamble starts with the channel name.
pub(crate) const CHANNEL_THOUGHT_PREFIX: &str = "thought\n";

/// The reasoning bytes of one visible prefix: `text[skip..end]` is
/// `reasoning_content`.
pub(crate) struct ReasoningRegion {
    /// Bytes of a channel name the buffered split strips.
    pub(crate) skip: usize,
    /// Exclusive end of the bytes that are reasoning right now.
    pub(crate) end: usize,
}

/// The prompt-opened reasoning region of a growing visible prefix.
///
/// `split_answer` owns the region's end once the token stream names it: a close
/// marker ends it before its own bytes (trimmed the way `split_reasoning`
/// trims), and a channel close ends it at the answer start. `tool` names the
/// first native tool marker for a lane whose parser must start after the
/// preamble; when one arrived before any close it ends the region untrimmed,
/// because the parser's input starts at that byte. Until either has completed
/// the region is optimistic: only `hold` trailing bytes (a possible marker
/// prefix) and the whitespace the buffered split trims are withheld, so the
/// first token is published instead of being held until thinking ends. `tail`
/// is the last publication's bound when no marker ever completed.
#[inline]
fn trim_end_len(text: &str, end: usize) -> usize {
    let mut end = end.min(text.len());
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].trim_end().len()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn reasoning_region(
    text: &str,
    answer: AnswerState,
    _trimmed: &TrimmedText,
    channel_seen: bool,
    finalizing: bool,
    hold: usize,
    tool: Option<usize>,
    tail: usize,
) -> ReasoningRegion {
    let marker_seen = answer.marker_seen;
    let answer_start = answer.start.min(text.len());
    let mut bound = if let Some(tool) = tool {
        tool.min(text.len())
    } else if marker_seen {
        // `split_reasoning` ends the reasoning region at the marker itself, not
        // at the answer boundary (which also skips the marker and the newlines
        // after it). The channel family has no text marker; its boundary is the
        // answer start.
        match answer.marker {
            Some((at, _)) => trim_end_len(text, at),
            None => trim_end_len(text, answer_start),
        }
    } else if finalizing {
        // Release the suffix the marker holdback and `trim_end` withheld, so
        // the stream ends at the bytes the buffered split reports.
        tail.min(text.len())
    } else {
        let pending_hold = answer
            .pending_close
            .map_or(0, |at| text.len().saturating_sub(at));
        trim_end_len(text, text.len().saturating_sub(hold.max(pending_hold)))
    };
    // The channel family renders its channel name before the content; the
    // buffered `reasoning_content` excludes it. Hold a partial name until it
    // completes, then start publishing after it. A tool marker ends a
    // preamble, it is not a channel body, so it keeps the whole region.
    let mut skip = 0usize;
    if channel_seen && tool.is_none() {
        let region = text.get(..bound).unwrap_or(text);
        if region == CHANNEL_THOUGHT_PREFIX {
            skip = CHANNEL_THOUGHT_PREFIX.len();
            bound = skip;
        } else if CHANNEL_THOUGHT_PREFIX.starts_with(region) {
            // `split_answer` strips only the complete preamble, so an unclosed
            // turn's partial name is buffered reasoning as-is. Hold it whole
            // while it could still complete; at finalisation it is released. A
            // closed turn's region is partial only when its reasoning is empty,
            // which the buffered body reports as no reasoning at all.
            bound = if finalizing && !marker_seen {
                region.len()
            } else {
                0
            };
        } else if let Some(rest) = region.strip_prefix(CHANNEL_THOUGHT_PREFIX) {
            skip = CHANNEL_THOUGHT_PREFIX.len();
            bound = skip + rest.len();
        }
    }
    ReasoningRegion { skip, end: bound }
}

/// Publish the reasoning-then-content projection of one visible prefix.
///
/// The buffered reply splits the output at the template's close marker
/// (`split_answer`) and reports the two regions as `message.reasoning_content`
/// and `message.content`. The plain stream used to publish the whole visible
/// prefix as `delta.content`, so a client that renders the regions separately
/// saw the thinking preamble and the marker inside the answer. This projection
/// publishes the preamble as `delta.reasoning_content` and the answer after the
/// marker as `delta.content`, with the buffered body's stop cut and the stream's
/// UTF-8 holdback. The native tool lane publishes its prompt-opened preamble
/// through the same [`reasoning_region`] rule, so the two sinks cannot drift.
///
/// While the marker has not arrived the projection is optimistic: publishing
/// reasoning as it is produced is what keeps the first token from being held
/// until the thinking block ends. A suffix that could still become a close
/// marker is withheld (`held_marker_prefix`), as is trailing whitespace that
/// `split_reasoning` trims. Finalisation releases the withheld suffix, so the
/// stream ends at the buffered bytes when no client stop string cuts the turn.
/// A turn whose prompt opened thinking and never closed it is projected the
/// same way in both transports: the unclosed text is reported in
/// `reasoning_content` with empty `content`, matching the channel family and
/// the native tool lane. A client stop string still breaks byte equality when
/// it cuts an unclosed turn: the optimistic publication does not withhold
/// stops, so the stop string (and later text) may already be on the wire when
/// finalisation learns the cut, and those bytes cannot be retracted.
#[allow(clippy::too_many_arguments)]
pub(crate) fn publish_chat_reasoning_into(
    out: &mut Vec<u8>,
    visible: &str,
    chunk: &ChunkMeta,
    stops: &[String],
    finalizing: bool,
    answer: AnswerState,
    trimmed: &TrimmedText,
    channel_seen: bool,
    stop: &mut StopCursor,
    reasoning_sent: &mut usize,
    sent: &mut usize,
    role_sent: &mut bool,
    usage: Option<ChatUsage>,
) -> Result<()> {
    publish_chat_reasoning_impl(
        out,
        None,
        None,
        visible,
        chunk,
        stops,
        finalizing,
        answer,
        trimmed,
        channel_seen,
        stop,
        reasoning_sent,
        sent,
        role_sent,
        usage,
    )
}

/// [`publish_chat_reasoning_into`] using a caller-owned per-lane
/// [`CachedChunkHead`] instead of the thread-local hash table.
#[allow(clippy::too_many_arguments)]
pub(crate) fn publish_chat_reasoning_with_cached_head_into(
    out: &mut Vec<u8>,
    cached: &mut super::wire::CachedChunkHead,
    visible: &str,
    chunk: &ChunkMeta,
    stops: &[String],
    finalizing: bool,
    answer: AnswerState,
    trimmed: &TrimmedText,
    channel_seen: bool,
    stop: &mut StopCursor,
    reasoning_sent: &mut usize,
    sent: &mut usize,
    role_sent: &mut bool,
    usage: Option<ChatUsage>,
) -> Result<()> {
    publish_chat_reasoning_impl(
        out,
        Some(cached),
        None,
        visible,
        chunk,
        stops,
        finalizing,
        answer,
        trimmed,
        channel_seen,
        stop,
        reasoning_sent,
        sent,
        role_sent,
        usage,
    )
}

/// [`publish_chat_reasoning_with_cached_head_into`] carrying an explicit
/// multi-choice `choice_index` (`n > 1`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn publish_chat_reasoning_choice_with_cached_head_into(
    out: &mut Vec<u8>,
    cached: &mut super::wire::CachedChunkHead,
    choice_index: usize,
    visible: &str,
    chunk: &ChunkMeta,
    stops: &[String],
    finalizing: bool,
    answer: AnswerState,
    trimmed: &TrimmedText,
    channel_seen: bool,
    stop: &mut StopCursor,
    reasoning_sent: &mut usize,
    sent: &mut usize,
    role_sent: &mut bool,
    usage: Option<ChatUsage>,
) -> Result<()> {
    publish_chat_reasoning_impl(
        out,
        Some(cached),
        Some(choice_index),
        visible,
        chunk,
        stops,
        finalizing,
        answer,
        trimmed,
        channel_seen,
        stop,
        reasoning_sent,
        sent,
        role_sent,
        usage,
    )
}

#[allow(clippy::too_many_arguments)]
fn publish_chat_reasoning_impl(
    out: &mut Vec<u8>,
    mut cached: Option<&mut super::wire::CachedChunkHead>,
    choice_index: Option<usize>,
    visible: &str,
    chunk: &ChunkMeta,
    stops: &[String],
    finalizing: bool,
    answer: AnswerState,
    trimmed: &TrimmedText,
    channel_seen: bool,
    stop: &mut StopCursor,
    reasoning_sent: &mut usize,
    sent: &mut usize,
    role_sent: &mut bool,
    usage: Option<ChatUsage>,
) -> Result<()> {
    let marker_seen = answer.marker_seen;
    let answer_start = answer.start.min(visible.len());
    let hold = if !marker_seen && !finalizing {
        held_marker_prefix(visible).map_or(0, |at| visible.len() - at)
    } else {
        0
    };
    // The last publication's bound when no marker ever completed. A
    // whitespace-only channel body is not buffered reasoning either, and a
    // text-marker turn is cut by a client stop exactly as the body cuts it.
    let tail = if finalizing && !marker_seen {
        if channel_seen {
            let body = visible
                .strip_prefix(CHANNEL_THOUGHT_PREFIX)
                .unwrap_or(visible);
            if body.trim().is_empty() {
                *reasoning_sent
            } else {
                visible.len()
            }
        } else {
            let cut = stop.cut(visible, stops, 0).unwrap_or(visible.len());
            if visible[..cut].trim().is_empty() {
                *reasoning_sent
            } else {
                cut
            }
        }
    } else {
        visible.len()
    };
    let region = reasoning_region(
        visible,
        answer,
        trimmed,
        channel_seen,
        finalizing,
        hold,
        None,
        tail,
    );
    if region.end > *reasoning_sent + region.skip {
        let piece = visible[region.skip..region.end]
            .get(*reasoning_sent..)
            .unwrap_or("");
        *reasoning_sent = region.end - region.skip;
        if !piece.is_empty() {
            if let (Some(idx), Some(head)) = (choice_index, cached.as_deref_mut()) {
                super::wire::write_chat_choice_delta_with_cached_head_into(
                    out,
                    head,
                    chunk,
                    idx,
                    "reasoning_content",
                    piece,
                    !*role_sent,
                    usage,
                );
            } else if let Some(head) = cached.as_deref_mut() {
                super::wire::write_sse_reasoning_delta_with_cached_head_into(
                    out,
                    head,
                    chunk,
                    piece,
                    !*role_sent,
                    usage,
                );
            } else {
                write_sse_reasoning_delta_into(out, chunk, piece, !*role_sent, usage);
            }
            *role_sent = true;
        }
    }
    if !marker_seen {
        return Ok(());
    }
    if *sent < answer_start {
        *sent = answer_start;
    }
    let (_cut, safe_end) = stop.cut_and_safe_end(visible, stops, finalizing, answer_start);
    if safe_end <= *sent {
        return Ok(());
    }
    let delta = visible
        .get((*sent).max(answer_start)..safe_end)
        .unwrap_or("");
    *sent = safe_end;
    if delta.is_empty() {
        return Ok(());
    }
    if let (Some(idx), Some(head)) = (choice_index, cached.as_deref_mut()) {
        super::wire::write_chat_choice_delta_with_cached_head_into(
            out,
            head,
            chunk,
            idx,
            "content",
            delta,
            !*role_sent,
            usage,
        );
    } else if let Some(head) = cached {
        super::wire::write_sse_delta_with_cached_head_into(
            out,
            head,
            delta,
            chunk,
            !*role_sent,
            None::<&serde_json::Value>,
            usage,
        )?;
    } else {
        write_sse_delta_into(out, delta, chunk, !*role_sent, None, usage)?;
    }
    *role_sent = true;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn publish_chat_reasoning(
    writer: &mut dyn std::io::Write,
    visible: &str,
    chunk: &ChunkMeta,
    stops: &[String],
    finalizing: bool,
    answer: AnswerState,
    trimmed: &TrimmedText,
    channel_seen: bool,
    stop: &mut StopCursor,
    reasoning_sent: &mut usize,
    sent: &mut usize,
    role_sent: &mut bool,
    usage: Option<ChatUsage>,
) -> Result<()> {
    let mut frame = Vec::with_capacity(256);
    publish_chat_reasoning_into(
        &mut frame,
        visible,
        chunk,
        stops,
        finalizing,
        answer,
        trimmed,
        channel_seen,
        stop,
        reasoning_sent,
        sent,
        role_sent,
        usage,
    )?;
    if !frame.is_empty() {
        writer
            .write_all(&frame)
            .and_then(|()| writer.flush())
            .map_err(|_| client_gone())?;
    }
    Ok(())
}

/// [`publish_chat_reasoning`] for a caller that has the whole visible prefix
/// and no publication cursors (retained as the whole-prefix test oracle).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn publish_chat_reasoning_full(
    writer: &mut dyn std::io::Write,
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    visible: &str,
    chunk: &ChunkMeta,
    stops: &[String],
    finalizing: bool,
    reasoning_sent: &mut usize,
    sent: &mut usize,
    role_sent: &mut bool,
    usage: Option<ChatUsage>,
) -> Result<()> {
    let (start, marker_seen, close) = answer_content_state_with_close(tokenizer, ids)?;
    let channel_seen = tokenizer
        .channel_open_id()
        .is_some_and(|open| ids.contains(&open));
    let trimmed = TrimmedText::default();
    let marker = close.map(|close| (close.at, close.len));
    let mut stop = StopCursor::default();
    publish_chat_reasoning(
        writer,
        visible,
        chunk,
        stops,
        finalizing,
        AnswerState {
            start,
            marker_seen,
            marker,
            pending_close: None,
        },
        &trimmed,
        channel_seen,
        &mut stop,
        reasoning_sent,
        sent,
        role_sent,
        usage,
    )
}

/// Incremental form of `Tokenizer::decode_visible` for an append-only token
/// stream. Complete UTF-8 is retained once; only an incomplete trailing
/// sequence waits for the next token. Until `finalizing`, the returned text
/// withholds a trailing U+FFFD that the whole-prefix lossy decode would append;
/// the final call releases it so the stream ends with the buffered bytes.
#[derive(Default)]
pub(crate) struct IncrementalVisibleText {
    pub(crate) seen: usize,
    pub(crate) pending: Vec<u8>,
    pub(crate) text: String,
    pub(crate) finalized: bool,
    /// Token bytes decoded since construction. The regression pin counts this
    /// so a publication cannot hide a whole-prefix re-decode.
    pub(crate) decoded_bytes: usize,
    /// [`Self::held_len`] after each consumed token, so a logprob projection
    /// can place a token's text boundary without decoding a prefix per token.
    pub(crate) ends: Vec<usize>,
    /// Visible byte ranges of added tokens, only for native token-aware parsing.
    pub(super) added: Vec<std::ops::Range<usize>>,
    /// Visible byte offsets (`decoded_bytes`) of added close-marker tokens
    /// collected during `ingest_native`, avoiding a second per-token scan in
    /// [`AnswerTrack`].
    pub(super) close_offsets: Vec<usize>,
    /// The safe prefix length of the last publication.
    pub(crate) safe_len: usize,
    /// Set if an incoming token slice ever shrank below `seen` or switched
    /// provenance mode mid-stream, invalidating finish-time reuse.
    retracted: bool,
    /// Whether every non-empty token batch was ingested with `MARK = true`.
    marked_provenance: bool,
    /// Last token id ingested, guarding finish-time reuse against mutated tails.
    last_token: Option<u32>,
}

impl IncrementalVisibleText {
    #[cfg(test)]
    pub(crate) fn update<'a>(
        &'a mut self,
        tokenizer: &ember_core::Tokenizer,
        ids: &[u32],
        finalizing: bool,
    ) -> Result<&'a str> {
        self.ingest(tokenizer, ids, finalizing)?;
        Ok(self.text())
    }

    /// Advance the decoder without holding a borrow of it, so a caller can read
    /// [`Self::text`] and [`Self::ends`] together.
    pub(crate) fn ingest(
        &mut self,
        tokenizer: &ember_core::Tokenizer,
        ids: &[u32],
        finalizing: bool,
    ) -> Result<usize> {
        self.ingest_with_ends::<true>(tokenizer, ids, finalizing)
    }

    /// Native publishers address the visible text by byte, never by token.
    /// They use `false` throughout the stream so no per-token offset table is
    /// built. Callers that consume `ends` must index from the first token.
    pub(super) fn ingest_with_ends<const INDEX: bool>(
        &mut self,
        tokenizer: &ember_core::Tokenizer,
        ids: &[u32],
        finalizing: bool,
    ) -> Result<usize> {
        self.ingest_visible::<INDEX, false>(tokenizer, ids, finalizing)
    }

    pub(super) fn ingest_native(
        &mut self,
        tokenizer: &ember_core::Tokenizer,
        ids: &[u32],
        finalizing: bool,
    ) -> Result<usize> {
        self.ingest_visible::<false, true>(tokenizer, ids, finalizing)
    }

    /// Pre-size the visible text buffer for a batch of `token_count` tokens so
    /// whole-reply decodes avoid repeated reallocations.
    #[inline]
    pub(crate) fn reserve_for_ids(&mut self, token_count: usize) {
        self.text.reserve(token_count.saturating_mul(4));
    }

    /// Close-marker byte offsets recorded inline during `ingest_native`,
    /// valid whenever the stream has not retracted or switched provenance mode.
    #[inline]
    pub(super) fn tracked_close_offsets(&self) -> Option<&[usize]> {
        (!self.retracted && (self.seen == 0 || self.marked_provenance))
            .then_some(self.close_offsets.as_slice())
    }

    fn ingest_visible<const INDEX: bool, const MARK: bool>(
        &mut self,
        tokenizer: &ember_core::Tokenizer,
        ids: &[u32],
        finalizing: bool,
    ) -> Result<usize> {
        // A published buffer is append-only by contract: the token hold-back
        // never retracts a token the sink could have consumed. The clamp keeps
        // a malformed caller from panicking the rank body if that contract is
        // ever broken; the already-emitted text is not withdrawn.
        if ids.len() < self.seen {
            self.retracted = true;
        }
        let new_ids = &ids[self.seen.min(ids.len())..];
        if !new_ids.is_empty() {
            if self.seen == 0 {
                self.marked_provenance = MARK;
            } else if self.marked_provenance != MARK {
                self.retracted = true;
            }
        }
        for &id in new_ids {
            if MARK && tokenizer.is_added(id) && !tokenizer.is_special(id) {
                if tokenizer.is_close_marker_token(id) {
                    let prefix = usize::from(!self.pending.is_empty()) * '\u{FFFD}'.len_utf8();
                    self.close_offsets.push(self.text.len() + prefix);
                }
                if let Some(piece) = tokenizer
                    .token_bytes_slice(id)
                    .and_then(|b| std::str::from_utf8(b).ok())
                    .filter(|s| !s.is_empty())
                {
                    // The decoder below renders an incomplete preceding scalar
                    // as one plain replacement before this valid token.
                    let prefix = usize::from(!self.pending.is_empty()) * '�'.len_utf8();
                    let start = self.text.len() + prefix;
                    self.added.push(start..start + piece.len());
                }
            }
            if self.pending.is_empty() {
                if let Some(valid) = tokenizer.visible_plain_utf8(id) {
                    self.decoded_bytes += valid.len();
                    self.text.push_str(valid);
                    if INDEX {
                        self.ends.push(self.text.len());
                    }
                    continue;
                }
            }
            if tokenizer.is_special(id) {
                if INDEX {
                    self.ends.push(self.held_len());
                }
                continue;
            }
            let bytes = tokenizer
                .token_bytes_slice(id)
                .ok_or_else(|| anyhow::anyhow!("no token for id {id}"))?;
            self.decoded_bytes += bytes.len();
            if self.pending.is_empty() {
                if let Ok(valid) = std::str::from_utf8(bytes) {
                    self.text.push_str(valid);
                    if INDEX {
                        self.ends.push(self.held_len());
                    }
                    continue;
                }
            }
            self.pending.extend_from_slice(bytes);
            let mut consumed = 0;
            loop {
                match std::str::from_utf8(&self.pending[consumed..]) {
                    Ok(valid) => {
                        self.text.push_str(valid);
                        consumed = self.pending.len();
                        break;
                    }
                    Err(error) => {
                        let valid = error.valid_up_to();
                        let valid = std::str::from_utf8(&self.pending[consumed..consumed + valid])
                            .expect("from_utf8 reported a valid prefix");
                        self.text.push_str(valid);
                        consumed += valid.len();
                        match error.error_len() {
                            Some(invalid) => {
                                self.text.push('\u{FFFD}');
                                consumed += invalid;
                            }
                            None => break,
                        }
                    }
                }
            }
            self.pending.drain(..consumed);
            if INDEX {
                self.ends.push(self.held_len());
            }
        }
        self.seen = ids.len();
        self.last_token = ids.last().copied();
        if finalizing && !self.pending.is_empty() {
            // The whole-answer lossy decode appends one replacement for an
            // incomplete tail; the stream has to end with the same bytes.
            self.text.push('\u{FFFD}');
            self.pending.clear();
        }
        self.finalized |= finalizing;
        self.safe_len = if self.finalized {
            self.text.len()
        } else {
            self.held_len()
        };
        Ok(self.safe_len)
    }

    /// The published text after the last [`Self::ingest`].
    pub(crate) fn text(&self) -> &str {
        &self.text[..self.safe_len]
    }

    /// Whether this finalized incremental decode matches `out` (and requested
    /// added-token provenance) verbatim so finish-time reply projection can
    /// borrow `self.text` / `self.added` without re-decoding `out`.
    pub(super) fn matches_finalized(&self, out: &[u32], want_provenance: bool) -> bool {
        !self.retracted
            && self.finalized
            && self.pending.is_empty()
            && self.seen == out.len()
            && self.last_token == out.last().copied()
            && (out.is_empty() || self.marked_provenance == want_provenance)
    }

    /// The text length a non-final publication may use: an incomplete UTF-8
    /// tail is not rendered yet, and a trailing replacement is held for the
    /// next token (it may be the first bytes of a split character).
    pub(crate) fn held_len(&self) -> usize {
        if self.pending.is_empty() {
            self.text
                .strip_suffix('\u{FFFD}')
                .map_or(self.text.len(), str::len)
        } else {
            self.text.len()
        }
    }

    /// Bytes decoded so far (test and receipt instrumentation).
    #[cfg(test)]
    pub(crate) fn decoded_bytes(&self) -> usize {
        self.decoded_bytes
    }

    /// Per-token non-final text length, aligned with the consumed ids.
    pub(crate) fn ends(&self) -> &[usize] {
        &self.ends
    }

    /// Whether a non-final call is withholding bytes the buffered answer has.
    #[cfg(test)]
    pub(crate) fn has_held_tail(&self) -> bool {
        !self.finalized && (!self.pending.is_empty() || self.text.ends_with('\u{FFFD}'))
    }
}

/// A tool opener ends a native preamble; a suffix that could become an opener
/// or a reasoning close must stay off the wire. All four spellings begin with
/// `<` and contain no other `<`, so one scan decides both. Only a surviving
/// partial spelling needs to be revisited on the next publication.
#[derive(Default)]
pub(crate) struct NativePreambleScan {
    seen: usize,
    held: usize,
    first_tool: Option<usize>,
    marked_provenance: Option<bool>,
}

impl NativePreambleScan {
    pub(crate) fn update(
        &mut self,
        text: &str,
        added: Option<&[std::ops::Range<usize>]>,
    ) -> (Option<usize>, usize) {
        let want_provenance = added.is_some();
        if text.len() < self.seen
            || self
                .marked_provenance
                .is_some_and(|prev| prev != want_provenance)
        {
            *self = Self::default();
        }
        self.marked_provenance = Some(want_provenance);
        if self.seen != text.len() && self.first_tool.is_none() {
            let from = self.seen - self.held;
            self.held = 0;
            for rel in memchr::memchr_iter(b'<', &text.as_bytes()[from..]) {
                let at = from + rel;
                let suffix = &text[at..];
                let opener = match added {
                    Some(added) => {
                        suffix.starts_with("<｜DSML｜")
                            && super::native::dsml_marker_added(at + 1, added)
                    }
                    None => NATIVE_TOOL_MARKERS.iter().any(|m| suffix.starts_with(m)),
                };
                if opener {
                    self.first_tool = Some(at);
                    break;
                }
                // With provenance, the whole added token arrives at once.
                // Only a lone `<` can still start a tool opener; that is
                // already a prefix of the reasoning markers below.
                let partial = |m: &&str| suffix.len() < m.len() && m.starts_with(suffix);
                if RESPONSES_TEXT_MARKERS.iter().any(partial)
                    || (added.is_none() && NATIVE_TOOL_MARKERS.iter().any(partial))
                {
                    self.held = suffix.len();
                    break;
                }
            }
        }
        self.seen = text.len();
        (self.first_tool, self.held)
    }

    /// Reuse the scanned first tool-marker byte offset when the preamble scan
    /// already covered `text_len` bytes with the same provenance mode.
    pub(super) fn finalized_tool(
        &self,
        text_len: usize,
        want_provenance: bool,
    ) -> Option<Option<usize>> {
        (self.seen == text_len && self.marked_provenance == Some(want_provenance))
            .then_some(self.first_tool)
    }
}

/// Upper bound on total stop-string bytes compiled into a streaming
/// Aho-Corasick trie per cursor. Real stop lists are tiny (a few strings,
/// typically under a few kilobytes); inputs beyond this cap fall back cleanly
/// to the legacy substring scan without allocating unbounded trie storage.
const MAX_STOP_AUTOMATON_BYTES: usize = 65_536;

/// High-bit tag in `StopTrie::single_target` marking a branching state whose
/// `(start, end)` slice lives in `multi_ranges[target & !STOP_MULTI_EDGE_BIT]`.
const STOP_MULTI_EDGE_BIT: u32 = 0x8000_0000;

/// Compact, zero-`unsafe` streaming Aho-Corasick automaton for `StopCursor`.
///
/// Root state `0` uses a direct `[u32; 256]` lookup table plus a SWAR 8-byte
/// root-skip loop when the stop list has `1..=4` distinct leading bytes. Every
/// non-root state stores an inline single-edge fast path (covering >99% of
/// trie nodes along linear stop chains) with sorted overflow slices only for
/// branching states.
struct StopTrie {
    root_next: [u32; 256],
    root_splats: [u64; 4],
    root_start_count: u8,
    fail: Vec<u32>,
    depth: Vec<u32>,
    max_match_len: Vec<u32>,
    single_byte: Vec<u8>,
    single_target: Vec<u32>,
    multi_ranges: Vec<(u32, u32)>,
    multi_bytes: Vec<u8>,
    multi_targets: Vec<u32>,
}

impl StopTrie {
    fn build(stops: &[String]) -> Self {
        let mut root_next = [0u32; 256];
        // Build trie transitions temporarily as small per-node edge lists for
        // non-root nodes so we can compact them into flat arrays once complete.
        let mut edges: Vec<Vec<(u8, u32)>> = vec![Vec::new()];
        let mut depth: Vec<u32> = vec![0];
        let mut max_match_len: Vec<u32> = vec![0];

        for stop in stops {
            let bytes = stop.as_bytes();
            if bytes.is_empty() {
                continue;
            }
            let first = bytes[0];
            let mut cur = root_next[first as usize];
            if cur == 0 {
                cur = edges.len() as u32;
                root_next[first as usize] = cur;
                edges.push(Vec::new());
                depth.push(1);
                max_match_len.push(0);
            }
            for &b in &bytes[1..] {
                let next = edges[cur as usize]
                    .iter()
                    .find_map(|&(eb, target)| (eb == b).then_some(target));
                if let Some(target) = next {
                    cur = target;
                } else {
                    let child = edges.len() as u32;
                    let child_depth = depth[cur as usize] + 1;
                    edges[cur as usize].push((b, child));
                    edges.push(Vec::new());
                    depth.push(child_depth);
                    max_match_len.push(0);
                    cur = child;
                }
            }
            let stop_len = bytes.len() as u32;
            if stop_len > max_match_len[cur as usize] {
                max_match_len[cur as usize] = stop_len;
            }
        }

        let num_states = edges.len();
        let mut single_byte = vec![0u8; num_states];
        let mut single_target = vec![0u32; num_states];
        let mut multi_ranges = Vec::new();
        let mut multi_bytes = Vec::new();
        let mut multi_targets = Vec::new();

        for (state, mut node_edges) in edges.into_iter().enumerate().skip(1) {
            match node_edges.len() {
                0 => {}
                1 => {
                    let (b, target) = node_edges[0];
                    single_byte[state] = b;
                    single_target[state] = target;
                }
                _ => {
                    node_edges.sort_unstable_by_key(|&(b, _)| b);
                    let start = multi_bytes.len() as u32;
                    for (b, target) in node_edges {
                        multi_bytes.push(b);
                        multi_targets.push(target);
                    }
                    let end = multi_bytes.len() as u32;
                    let multi_idx = multi_ranges.len() as u32;
                    multi_ranges.push((start, end));
                    single_target[state] = STOP_MULTI_EDGE_BIT | multi_idx;
                }
            }
        }

        let mut root_splats = [0u64; 4];
        let mut root_start_count = 0u8;
        let mut queue = std::collections::VecDeque::new();
        let mut fail = vec![0u32; num_states];
        for (byte, &child) in root_next.iter().enumerate() {
            if child != 0 {
                if root_start_count < 4 {
                    root_splats[root_start_count as usize] = u64::from_ne_bytes([byte as u8; 8]);
                    root_start_count += 1;
                } else {
                    root_start_count = 5;
                }
                fail[child as usize] = 0;
                queue.push_back(child);
            }
        }

        let mut trie = Self {
            root_next,
            root_splats,
            root_start_count,
            fail,
            depth,
            max_match_len,
            single_byte,
            single_target,
            multi_ranges,
            multi_bytes,
            multi_targets,
        };

        // BFS failure-link and dictionary-match length propagation.
        while let Some(u) = queue.pop_front() {
            let target = trie.single_target[u as usize];
            if target == 0 {
                continue;
            }
            let u_fail = trie.fail[u as usize];
            if target & STOP_MULTI_EDGE_BIT == 0 {
                let b = trie.single_byte[u as usize];
                let v = target;
                let f = trie.step(u_fail, b);
                trie.fail[v as usize] = f;
                let f_match = trie.max_match_len[f as usize];
                if f_match > trie.max_match_len[v as usize] {
                    trie.max_match_len[v as usize] = f_match;
                }
                queue.push_back(v);
            } else {
                let (start, end) = trie.multi_ranges[(target & !STOP_MULTI_EDGE_BIT) as usize];
                for idx in start as usize..end as usize {
                    let b = trie.multi_bytes[idx];
                    let v = trie.multi_targets[idx];
                    let f = trie.step(u_fail, b);
                    trie.fail[v as usize] = f;
                    let f_match = trie.max_match_len[f as usize];
                    if f_match > trie.max_match_len[v as usize] {
                        trie.max_match_len[v as usize] = f_match;
                    }
                    queue.push_back(v);
                }
            }
        }

        trie
    }

    #[inline(always)]
    fn child(&self, state: u32, byte: u8) -> Option<u32> {
        let idx = state as usize;
        let target = self.single_target[idx];
        if target == 0 {
            return None;
        }
        if target & STOP_MULTI_EDGE_BIT == 0 {
            return (self.single_byte[idx] == byte).then_some(target);
        }
        let (start, end) = self.multi_ranges[(target & !STOP_MULTI_EDGE_BIT) as usize];
        let bytes = &self.multi_bytes[start as usize..end as usize];
        if bytes.len() <= 8 {
            for (offset, &b) in bytes.iter().enumerate() {
                if b == byte {
                    return Some(self.multi_targets[start as usize + offset]);
                }
            }
            None
        } else {
            bytes
                .binary_search(&byte)
                .ok()
                .map(|offset| self.multi_targets[start as usize + offset])
        }
    }

    #[inline(always)]
    fn step(&self, mut state: u32, byte: u8) -> u32 {
        loop {
            if state == 0 {
                return self.root_next[byte as usize];
            }
            if let Some(next) = self.child(state, byte) {
                return next;
            }
            state = self.fail[state as usize];
        }
    }

    #[inline(always)]
    fn swar_root_skip(&self, bytes: &[u8], mut pos: usize, limit: usize) -> usize {
        const LO: u64 = 0x0101_0101_0101_0101;
        const HI: u64 = 0x8080_8080_8080_8080;
        let end8 = limit.saturating_sub(7);
        match self.root_start_count {
            1 => {
                let s0 = self.root_splats[0];
                while pos < end8 {
                    let w = u64::from_ne_bytes(bytes[pos..pos + 8].try_into().unwrap());
                    let x0 = w ^ s0;
                    if (x0.wrapping_sub(LO) & !x0 & HI) != 0 {
                        break;
                    }
                    pos += 8;
                }
            }
            2 => {
                let s0 = self.root_splats[0];
                let s1 = self.root_splats[1];
                while pos < end8 {
                    let w = u64::from_ne_bytes(bytes[pos..pos + 8].try_into().unwrap());
                    let x0 = w ^ s0;
                    let x1 = w ^ s1;
                    let m = (x0.wrapping_sub(LO) & !x0) | (x1.wrapping_sub(LO) & !x1);
                    if (m & HI) != 0 {
                        break;
                    }
                    pos += 8;
                }
            }
            3 => {
                let s0 = self.root_splats[0];
                let s1 = self.root_splats[1];
                let s2 = self.root_splats[2];
                while pos < end8 {
                    let w = u64::from_ne_bytes(bytes[pos..pos + 8].try_into().unwrap());
                    let x0 = w ^ s0;
                    let x1 = w ^ s1;
                    let x2 = w ^ s2;
                    let m = (x0.wrapping_sub(LO) & !x0)
                        | (x1.wrapping_sub(LO) & !x1)
                        | (x2.wrapping_sub(LO) & !x2);
                    if (m & HI) != 0 {
                        break;
                    }
                    pos += 8;
                }
            }
            4 => {
                let s0 = self.root_splats[0];
                let s1 = self.root_splats[1];
                let s2 = self.root_splats[2];
                let s3 = self.root_splats[3];
                while pos < end8 {
                    let w = u64::from_ne_bytes(bytes[pos..pos + 8].try_into().unwrap());
                    let x0 = w ^ s0;
                    let x1 = w ^ s1;
                    let x2 = w ^ s2;
                    let x3 = w ^ s3;
                    let m = (x0.wrapping_sub(LO) & !x0)
                        | (x1.wrapping_sub(LO) & !x1)
                        | (x2.wrapping_sub(LO) & !x2)
                        | (x3.wrapping_sub(LO) & !x3);
                    if (m & HI) != 0 {
                        break;
                    }
                    pos += 8;
                }
            }
            _ => {}
        }
        pos
    }

    /// Advance from `start` through `bytes`, returning `(final_state, earliest_match_start)`.
    ///
    /// Once a match starting at `best` is seen, scanning continues only up to
    /// `min(bytes.len(), best + longest - 1)` so any longer stop starting
    /// strictly before `best` that also finishes inside this chunk still wins,
    /// matching full-slice `min(tail.find(stop))` semantics bit-for-bit.
    fn scan(
        &self,
        bytes: &[u8],
        start: usize,
        base: usize,
        longest: usize,
        mut state: u32,
    ) -> (u32, Option<usize>) {
        let mut pos = start;
        let mut limit = bytes.len();
        let mut best: Option<usize> = None;
        while pos < limit {
            if state == 0 {
                if self.root_start_count >= 1 && self.root_start_count <= 4 {
                    pos = self.swar_root_skip(bytes, pos, limit);
                }
                while pos < limit {
                    let next = self.root_next[bytes[pos] as usize];
                    if next != 0 {
                        state = next;
                        let mlen = self.max_match_len[state as usize] as usize;
                        if mlen != 0 {
                            let match_start = pos + 1 - mlen;
                            if best.is_none_or(|b| match_start < b) {
                                best = Some(match_start);
                                if match_start == base {
                                    return (state, best);
                                }
                                limit = limit.min(match_start.saturating_add(longest - 1));
                            }
                        }
                        pos += 1;
                        break;
                    }
                    pos += 1;
                }
                continue;
            }
            state = self.step(state, bytes[pos]);
            let mlen = self.max_match_len[state as usize] as usize;
            if mlen != 0 {
                let match_start = pos + 1 - mlen;
                if best.is_none_or(|b| match_start < b) {
                    best = Some(match_start);
                    if match_start == base {
                        return (state, best);
                    }
                    limit = limit.min(match_start.saturating_add(longest - 1));
                }
            }
            pos += 1;
        }
        (state, best)
    }

    #[inline]
    fn holdback_depth(&self, state: u32) -> usize {
        self.depth[state as usize] as usize
    }
}

struct StopAutomaton {
    stops: Vec<String>,
    has_empty: bool,
    longest: usize,
    trie: Option<StopTrie>,
}

impl StopAutomaton {
    fn compile(stops: &[String]) -> Self {
        let mut has_empty = false;
        let mut longest = 0usize;
        let mut total_bytes = 0usize;
        for s in stops {
            if s.is_empty() {
                has_empty = true;
            } else {
                longest = longest.max(s.len());
                total_bytes = total_bytes.saturating_add(s.len());
            }
        }
        let trie = if has_empty || longest == 0 || total_bytes > MAX_STOP_AUTOMATON_BYTES {
            None
        } else {
            Some(StopTrie::build(stops))
        };
        Self {
            stops: stops.to_vec(),
            has_empty,
            longest,
            trie,
        }
    }

    #[inline]
    fn matches_stops(&self, stops: &[String]) -> bool {
        self.stops.len() == stops.len()
            && self
                .stops
                .iter()
                .zip(stops)
                .all(|(a, b)| a.as_bytes() == b.as_bytes())
    }
}

/// The first complete stop string in a growing projection. `base` is the first
/// byte the caller projects (answer content after a reasoning boundary); it only
/// ever advances, and a match before it does not count.
///
/// The compiled Aho-Corasick automaton is boxed and lazily populated only when
/// a request actually carries non-empty stop strings, keeping empty-stop lanes
/// allocation-free.
#[derive(Default)]
pub(crate) struct StopCursor {
    pub(crate) base: usize,
    pub(crate) scanned: usize,
    pub(crate) first: Option<usize>,
    ac_state: u32,
    compiled: Option<Box<StopAutomaton>>,
}

impl StopCursor {
    fn ensure_compiled(&mut self, stops: &[String]) -> bool {
        if self
            .compiled
            .as_deref()
            .is_some_and(|c| c.matches_stops(stops))
        {
            return false;
        }
        self.compiled = Some(Box::new(StopAutomaton::compile(stops)));
        true
    }

    /// Reuse the earliest stop-string offset when the cursor already scanned
    /// from `base` through `text_len` (or already latched a match at `base`).
    pub(super) fn finalized_cut(
        &self,
        stops: &[String],
        base: usize,
        text_len: usize,
    ) -> Option<Option<usize>> {
        if stops.is_empty() {
            return Some(None);
        }
        if let Some(compiled) = self.compiled.as_deref() {
            if !compiled.matches_stops(stops) {
                return None;
            }
            if compiled.has_empty {
                return Some(Some(base.min(text_len)));
            }
        } else if stops.iter().any(String::is_empty) {
            return Some(Some(base.min(text_len)));
        }
        let base = base.min(text_len);
        if self.base != base {
            return None;
        }
        if let Some(at) = self.first {
            return (at <= text_len).then_some(Some(at));
        }
        (self.scanned == text_len).then_some(None)
    }

    pub(crate) fn cut(&mut self, text: &str, stops: &[String], base: usize) -> Option<usize> {
        if stops.is_empty() {
            return None;
        }
        let recompiled = self.ensure_compiled(stops);
        // The chat routes keep an empty stop: it cuts the answer at its start.
        if self.compiled.as_deref().is_some_and(|c| c.has_empty) {
            return Some(base.min(text.len()));
        }
        let base = base.min(text.len());
        if recompiled || base > self.base || text.len() < self.scanned {
            // The projection (or stop set) moved: bytes before `base` are no
            // longer answer text, and bytes at/after it were never searched.
            // Rescan from the new boundary.
            self.base = base;
            self.first = None;
            self.scanned = base;
            self.ac_state = 0;
        }
        if let Some(at) = self.first {
            return Some(at);
        }
        let longest = self.compiled.as_deref().map_or(0, |c| c.longest);
        if longest == 0 || text.len() < self.scanned {
            return None;
        }
        if self.scanned == text.len() {
            return None;
        }
        let best = if let Some(trie) = self.compiled.as_deref().and_then(|c| c.trie.as_ref()) {
            let (next_state, found) =
                trie.scan(text.as_bytes(), self.scanned, base, longest, self.ac_state);
            self.ac_state = next_state;
            found
        } else {
            let mut from = self.scanned.saturating_sub(longest - 1).max(base);
            while from < text.len() && !text.is_char_boundary(from) {
                from += 1;
            }
            let mut found: Option<usize> = None;
            for stop in stops.iter().filter(|stop| !stop.is_empty()) {
                if let Some(at) = text.get(from..).and_then(|tail| tail.find(stop)) {
                    if found.is_none_or(|best| from + at < best) {
                        found = Some(from + at);
                    }
                }
            }
            found
        };
        self.scanned = text.len();
        if best.is_some() {
            self.first = best;
        }
        best
    }

    /// Advance the stop cursor through `text` and return `(cut, safe_end)` in
    /// one pass.
    ///
    /// When no stop matched and `finalizing` is false, the Aho-Corasick state's
    /// depth directly equals the longest live proper-prefix suffix of any stop
    /// string in `text[base..]`, giving `safe_end` in `O(1)` without rescanning
    /// the trailing `longest - 1` bytes.
    pub(crate) fn cut_and_safe_end(
        &mut self,
        text: &str,
        stops: &[String],
        finalizing: bool,
        base: usize,
    ) -> (Option<usize>, usize) {
        let cut = self.cut(text, stops, base);
        if let Some(at) = cut {
            return (Some(at), at.max(base).min(text.len()));
        }
        if finalizing || stops.is_empty() {
            return (None, text.len());
        }
        let clamped_base = base.min(text.len());
        if self.base == clamped_base && self.scanned == text.len() {
            if let Some(trie) = self.compiled.as_deref().and_then(|c| c.trie.as_ref()) {
                let depth = trie.holdback_depth(self.ac_state);
                debug_assert!(depth <= text.len() - clamped_base);
                let safe = text.len() - depth;
                debug_assert!(text.is_char_boundary(safe));
                return (None, safe);
            }
        }
        (None, stream_safe_end(text, stops, None, false, base))
    }
}

/// `str::trim_end`'s length for any prefix of a growing text: the end offset of
/// the last non-whitespace character before it. Keeping the positions makes a
/// marker-relative trim cheap without rescanning the prefix.
#[derive(Default)]
pub(crate) struct TrimmedText {
    #[cfg(test)]
    pub(crate) scanned: usize,
    #[cfg(test)]
    pub(crate) ends: Vec<usize>,
}

#[cfg(test)]
impl TrimmedText {
    pub(crate) fn update(&mut self, text: &str) {
        if self.scanned > text.len() {
            self.scanned = 0;
            self.ends.clear();
        }
        for (at, ch) in text[self.scanned..].char_indices() {
            if !ch.is_whitespace() {
                self.ends.push(self.scanned + at + ch.len_utf8());
            }
        }
        self.scanned = text.len();
    }

    /// `text[..end].trim_end().len()`.
    pub(crate) fn before(&self, end: usize) -> usize {
        let at = self.ends.partition_point(|&offset| offset <= end);
        if at == 0 {
            0
        } else {
            self.ends[at - 1]
        }
    }
}

/// The answer boundary of one visible prefix: the token stream's reasoning
/// projection (`split_answer`), with the same close-marker and channel rules,
/// kept as cursors instead of two whole decodes per publication.
#[derive(Clone, Copy)]
pub(crate) struct AnswerState {
    pub(crate) start: usize,
    pub(crate) marker_seen: bool,
    pub(crate) marker: Option<(usize, usize)>,
    pub(crate) pending_close: Option<usize>,
}

#[derive(Default)]
pub(crate) struct AnswerTrack {
    /// The reasoning close, shared with the buffered split and the replay.
    pub(crate) close: ember_core::reasoning::CloseScan,
    /// Visible byte offsets of added-vocabulary close tokens in `ids_seen`.
    pub(crate) close_offsets: Vec<usize>,
    /// UTF-8 lossy visible byte offset consumed from `ids_seen`.
    pub(crate) visible_offset: ember_core::reasoning::VisibleByteOffset,
    /// Whether this tokenizer carries a close marker as an added token.
    pub(crate) close_provenance: bool,
    pub(crate) provenance_known: bool,
    pub(crate) ids_seen: usize,
    pub(crate) channel_open: bool,
    pub(crate) channel_close: Option<usize>,
    pub(crate) channel_close_present: bool,
    /// The tokens after the first ordered channel close, decoded as their own
    /// append-only stream. Its length is the answer suffix, so the boundary is
    /// stable when the suffix ends in a split character.
    pub(crate) channel_suffix: IncrementalVisibleText,
    pub(crate) channel_fed: usize,
    pub(crate) marker_at: Option<(usize, usize)>,
    /// Bytes of the leading newlines after the first text marker already
    /// skipped. `split_reasoning` trims them from the answer start.
    pub(crate) marker_scan: usize,
    /// Set if an incoming token slice shrank below `ids_seen`.
    retracted: bool,
    /// Visible byte length covered by the last `finalizing = true` scan.
    finalized_text_len: Option<usize>,
    /// Whether the most recent scan reused caller-tracked close offsets instead
    /// of scanning `ids` into `self.close_offsets`.
    used_external_closes: bool,
}

/// Stack-backed close-marker offsets avoiding heap allocation for ordinary
/// replies (which contain at most one reasoning close marker).
pub(super) enum SmallCloseOffsets {
    Inline([usize; 8], usize),
    Heap(Vec<usize>),
}

impl SmallCloseOffsets {
    #[inline]
    pub(super) fn as_slice(&self) -> &[usize] {
        match self {
            Self::Inline(buf, len) => &buf[..*len],
            Self::Heap(vec) => vec.as_slice(),
        }
    }

    #[inline]
    fn push(&mut self, offset: usize) {
        match self {
            Self::Inline(buf, len) => {
                if *len < buf.len() {
                    buf[*len] = offset;
                    *len += 1;
                } else {
                    let mut vec = Vec::with_capacity(16);
                    vec.extend_from_slice(&buf[..*len]);
                    vec.push(offset);
                    *self = Self::Heap(vec);
                }
            }
            Self::Heap(vec) => vec.push(offset),
        }
    }
}

impl std::ops::Deref for SmallCloseOffsets {
    type Target = [usize];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

/// Collect added reasoning close-marker offsets matching `chat_reply_inner`'s
/// provenance contract without allocating on the heap for `<= 8` markers.
pub(super) fn collect_added_close_offsets(
    tokenizer: &ember_core::Tokenizer,
    out: &[u32],
    visible: &str,
    added: Option<&[std::ops::Range<usize>]>,
) -> Option<SmallCloseOffsets> {
    match added {
        Some(ranges) => {
            if !tokenizer.has_close_provenance() {
                return None;
            }
            let mut offsets = SmallCloseOffsets::Inline([0; 8], 0);
            for r in ranges {
                if ember_core::reasoning::is_close_marker(&visible[r.clone()]) {
                    offsets.push(r.start);
                }
            }
            Some(offsets)
        }
        None => {
            ember_core::reasoning::added_close_offsets(tokenizer, out).map(SmallCloseOffsets::Heap)
        }
    }
}

/// Where a protocol publication's answer bytes start.
#[derive(Clone, Copy)]
pub(crate) enum AnswerSource {
    /// A suffix of the published visible text, at this byte offset.
    Visible(usize),
    /// The channel body decoded as its own stream after `<channel|>`. It is not
    /// always a suffix of the visible text (a character can straddle the close
    /// token), so the protocol publishes the track's own bytes.
    Channel,
}

impl AnswerTrack {
    /// Consume the new ids and return the first real reasoning close in
    /// `text`. The channel suffix is decoded into its own stream.
    pub(crate) fn scan(
        &mut self,
        tokenizer: &ember_core::Tokenizer,
        ids: &[u32],
        text: &str,
        finalizing: bool,
    ) -> Result<Option<(usize, usize)>> {
        self.scan_with_closes(tokenizer, ids, text, finalizing, None)
    }

    /// Variant of [`Self::scan`] that accepts close-marker byte offsets
    /// already recorded by [`IncrementalVisibleText::ingest_native`], skipping
    /// the second per-token loop on non-channel tokenizers (including DSV41).
    pub(super) fn scan_with_closes(
        &mut self,
        tokenizer: &ember_core::Tokenizer,
        ids: &[u32],
        text: &str,
        finalizing: bool,
        precomputed_closes: Option<&[usize]>,
    ) -> Result<Option<(usize, usize)>> {
        if ids.len() < self.ids_seen {
            self.retracted = true;
        }
        let open = tokenizer.channel_open_id();
        let close = tokenizer.channel_close_id();
        if let Some(found) = self.close.result() {
            if open.is_none() && close.is_none() {
                self.ids_seen = ids.len();
                if finalizing && !self.retracted {
                    self.finalized_text_len = Some(text.len());
                }
                return Ok(Some((found.at, found.len)));
            }
        }
        if !self.provenance_known {
            self.close_provenance = tokenizer.has_close_provenance();
            self.provenance_known = true;
        }
        let need_channels = open.is_some() || close.is_some();
        let use_external = !need_channels
            && !self.retracted
            && ids.len() >= self.ids_seen
            && precomputed_closes.is_some();
        let added = if use_external {
            self.used_external_closes = true;
            self.ids_seen = ids.len();
            self.close_provenance
                .then_some(precomputed_closes.expect("checked above"))
        } else {
            if self.used_external_closes {
                self.close_offsets.clear();
                self.visible_offset.clear();
                self.ids_seen = 0;
                self.used_external_closes = false;
            }
            let scan_from = self.ids_seen.min(ids.len());
            if need_channels || self.close_provenance {
                for (index, &id) in ids[scan_from..].iter().enumerate() {
                    if need_channels {
                        if Some(id) == open {
                            self.channel_open = true;
                        }
                        if Some(id) == close {
                            self.channel_close_present = true;
                        }
                        // `split_answer` only honours a close that follows an open channel
                        // token; a stray `<channel|>` does not start the answer.
                        if Some(id) == close && self.channel_open && self.channel_close.is_none() {
                            let at = scan_from + index;
                            self.channel_close = Some(at);
                            self.channel_fed = at + 1;
                        }
                    }
                    if self.close_provenance && !tokenizer.is_special(id) {
                        if tokenizer.is_close_marker_token(id) {
                            if let Some(at) = self.visible_offset.offset_before_valid_starter() {
                                self.close_offsets.push(at);
                            }
                        }
                        let _ = self.visible_offset.push_token(tokenizer, id);
                    }
                }
            }
            self.ids_seen = ids.len();
            if self.channel_close.is_some() {
                let rest = ids.get(self.channel_fed..).unwrap_or(&[]);
                self.channel_suffix.ingest(tokenizer, rest, finalizing)?;
            }
            // A held incomplete UTF-8 tail is a suffix; the offsets of completed
            // tokens before it are exact, and no marker can complete inside it.
            self.close_provenance.then_some(&self.close_offsets[..])
        };
        let found = self
            .close
            .update(text, finalizing, added)
            .map(|close| (close.at, close.len));
        if finalizing && !self.retracted {
            self.finalized_text_len = Some(text.len());
        }
        Ok(found)
    }

    /// Reuse the finalized text reasoning close when `scan` already covered
    /// `ids_len` tokens and `text_len` visible bytes cleanly.
    pub(super) fn finalized_close(
        &self,
        ids_len: usize,
        text_len: usize,
    ) -> Option<Option<ember_core::reasoning::ReasoningClose>> {
        (!self.retracted
            && self.provenance_known
            && self.ids_seen == ids_len
            && self.finalized_text_len == Some(text_len))
        .then(|| self.close.result())
    }

    /// The chat projection (`split_answer`): the answer start for one visible
    /// prefix. A text marker wins while its reasoning region is non-empty; an
    /// empty one falls through to the channel rules.
    pub(crate) fn update(
        &mut self,
        tokenizer: &ember_core::Tokenizer,
        ids: &[u32],
        text: &str,
        finalizing: bool,
    ) -> Result<AnswerState> {
        self.update_with_closes(tokenizer, ids, text, finalizing, None)
    }

    pub(super) fn update_with_closes(
        &mut self,
        tokenizer: &ember_core::Tokenizer,
        ids: &[u32],
        text: &str,
        finalizing: bool,
        precomputed_closes: Option<&[usize]>,
    ) -> Result<AnswerState> {
        let marker = self.scan_with_closes(tokenizer, ids, text, finalizing, precomputed_closes)?;
        // A text close is the boundary whenever it completed, exactly as
        // `split_answer_close` returns it; the channel family is the fallback
        // only when no text close exists.
        let marker_mode = marker.is_some();
        let start = if marker_mode {
            let marker = marker.expect("a marker mode has a marker");
            self.marker_start(text, marker)
        } else if self.channel_close.is_some() {
            text.len().saturating_sub(self.channel_suffix.text().len())
        } else if self.channel_open {
            // `split_answer` drops an opened channel that has not closed: the
            // whole visible prefix is reasoning and the answer is empty.
            text.len()
        } else {
            0
        };
        Ok(AnswerState {
            start,
            marker_seen: marker.is_some() || (self.channel_open && self.channel_close_present),
            marker: self.marker_at,
            pending_close: self.close.pending_at(),
        })
    }

    /// The Responses projection (`responses_answer_from_visible`) over an
    /// append-only prefix: the earliest close event by token position wins. A
    /// text marker that completed before the `<channel|>` token keeps the
    /// answer after it; a marker in the channel's answer body is ordinary text.
    /// `ends` is the visible decoder's per-token text length, so the close
    /// token's boundary costs no prefix decode.
    pub(crate) fn update_responses(
        &mut self,
        tokenizer: &ember_core::Tokenizer,
        ids: &[u32],
        text: &str,
        ends: &[usize],
        finalizing: bool,
    ) -> Result<(AnswerSource, bool)> {
        let marker = self.scan(tokenizer, ids, text, finalizing)?;
        let close_boundary = self
            .channel_close
            .and_then(|at| ends.get(at).copied())
            .unwrap_or(text.len());
        let marker_before_close =
            marker.filter(|(at, len)| self.channel_close.is_some() && at + len <= close_boundary);
        let source = if marker_before_close.is_some() {
            let marker = marker.expect("a marker before the close is the marker");
            AnswerSource::Visible(self.marker_start(text, marker))
        } else if self.channel_close.is_some() {
            AnswerSource::Channel
        } else if let Some(marker) = marker {
            AnswerSource::Visible(self.marker_start(text, marker))
        } else if self.channel_open {
            // An opened channel that never closed is all reasoning; its answer
            // is empty, exactly as `responses_answer_from_visible` returns.
            AnswerSource::Visible(text.len())
        } else {
            AnswerSource::Visible(0)
        };
        Ok((source, marker.is_some() || self.channel_close.is_some()))
    }

    /// The answer start after a text marker: its end plus the newlines
    /// `split_reasoning` trims.
    pub(crate) fn marker_start(&mut self, text: &str, marker: (usize, usize)) -> usize {
        self.marker_at = Some(marker);
        let start = marker.0 + marker.1;
        self.marker_scan = self.marker_scan.max(start);
        while self.marker_scan < text.len() && text.as_bytes()[self.marker_scan] == b'\n' {
            self.marker_scan += 1;
        }
        self.marker_scan
    }
}

/// The longest suffix of `text` that is a proper prefix of a close marker.
pub(crate) fn partial_marker_prefix_len(text: &str) -> usize {
    held_marker_prefix(text).map_or(0, |at| text.len() - at)
}

/// The thinking-disabled Responses projection: every complete close marker and
/// the newlines that follow it are removed where they stand. The input only
/// grows, so each update copies new bytes only. `carry` holds the tail that
/// could still become a marker (including bytes a removed marker exposed); it
/// is never published early, except by the final publication, where nothing can
/// complete it and the buffered body keeps the bytes as answer text.
#[derive(Default)]
pub(crate) struct MarkerStripper {
    pub(crate) consumed: usize,
    pub(crate) out: String,
    pub(crate) carry: String,
    pub(crate) after_marker: bool,
}

impl MarkerStripper {
    pub(crate) fn update(&mut self, text: &str, finalizing: bool) -> &str {
        if self.consumed > text.len() {
            self.consumed = 0;
            self.out.clear();
            self.carry.clear();
            self.after_marker = false;
        }
        let delta = text.get(self.consumed..).unwrap_or("");
        self.consumed = text.len();
        let mut owned_buf = if self.carry.is_empty() {
            None
        } else {
            let mut buf = std::mem::take(&mut self.carry);
            buf.push_str(delta);
            Some(buf)
        };
        let src: &str = owned_buf.as_deref().unwrap_or(delta);
        let mut at = 0;
        let mut hold_from: Option<usize> = None;
        loop {
            if self.after_marker {
                while at < src.len() && src.as_bytes()[at] == b'\n' {
                    at += 1;
                }
                if at == src.len() {
                    break;
                }
                self.after_marker = false;
            }
            match earliest_text_marker(&src[at..]) {
                Some((marker_at, len)) => {
                    self.out.push_str(&src[at..at + marker_at]);
                    at += marker_at + len;
                    self.after_marker = true;
                }
                None => {
                    // The final publication settles the tail: a prefix of a
                    // close marker can no longer complete, and the buffered
                    // answer keeps those bytes as text.
                    let hold = if finalizing {
                        0
                    } else {
                        partial_marker_prefix_len(&src[at..])
                    };
                    let keep_end = src.len() - hold;
                    self.out.push_str(&src[at..keep_end]);
                    if hold > 0 {
                        hold_from = Some(keep_end);
                    }
                    break;
                }
            }
        }
        if let Some(mut buf) = owned_buf.take() {
            match hold_from {
                Some(start) => {
                    buf.drain(..start);
                }
                None => buf.clear(),
            }
            if buf.capacity() > 256 {
                buf.shrink_to(256);
            }
            self.carry = buf;
        } else if let Some(start) = hold_from {
            self.carry.push_str(&delta[start..]);
        }
        if finalizing {
            self.out.push_str(&self.carry);
            self.carry.clear();
            self.after_marker = false;
        } else {
            // Removing a marker can leave the published prefix ending in bytes
            // that are now a marker prefix; hold them until the next
            // publication too.
            let keep = partial_marker_prefix_len(&self.out);
            if keep > 0 {
                let keep_start = self.out.len() - keep;
                self.carry.insert_str(0, &self.out[keep_start..]);
                self.out.truncate(keep_start);
                // The two pieces share one suffix search: "<<" holds one byte,
                // not one from each piece.
                let hold = partial_marker_prefix_len(&self.carry);
                let flush_end = self.carry.len() - hold;
                self.out.push_str(&self.carry[..flush_end]);
                self.carry.drain(..flush_end);
            }
        }
        &self.out
    }
}

/// The append-only state one lane's streaming publication keeps: decoded text,
/// the answer boundary, stop and marker cursors. Every field advances over new
/// bytes only, so publishing round k after an 8k-token answer costs the same as
/// round 0.
#[derive(Default)]
pub(crate) struct PublicationState {
    pub(crate) visible: IncrementalVisibleText,
    pub(crate) answer: AnswerTrack,
    pub(crate) trimmed: TrimmedText,
    pub(crate) stops: StopCursor,
    pub(crate) protocol_stops: StopCursor,
    pub(crate) stripper: MarkerStripper,
    /// The start of the last protocol answer, in the coordinates of its source:
    /// an offset in the visible text, or 0 in the channel suffix. A reasoning
    /// gate can move it once, so a stop found before the move is discarded.
    pub(crate) protocol_base: usize,
    /// Whether the last protocol answer came from the channel suffix rather
    /// than a visible-text offset. The stop cursor is reset when the source or
    /// its base moves.
    pub(crate) protocol_channel: bool,
    pub(crate) tool: NativePreambleScan,
    pub(crate) host_stop: Option<super::host_stop::HostStopScanner>,
    /// Per-lane cached `stop_strings(&live.req)` so batch/MTP streaming lanes
    /// parse `req["stop"]` once per request instead of allocating a fresh
    /// `Vec<String>` on every published token.
    pub(crate) cached_stops: Option<Vec<String>>,
    /// Per-lane cached `responses_stop_strings(&live.req)` for `/v1/responses`
    /// and `/v1/messages` lanes.
    pub(crate) cached_responses_stops: Option<Vec<String>>,
    /// Per-lane cached SSE chunk header (`chat` or `completions`).
    pub(crate) cached_head: super::wire::CachedChunkHead,
}

impl PublicationState {
    /// Zero-allocation form of [`Self::protocol_stream_delta`] returning a
    /// slice borrowed from `self`'s incremental buffers.
    pub(crate) fn protocol_stream_delta_str(
        &mut self,
        tokenizer: &ember_core::Tokenizer,
        ids: &[u32],
        stops: &[String],
        reasoning_expected: bool,
        finalizing: bool,
        sent: &mut usize,
    ) -> Result<&str> {
        self.visible.ingest(tokenizer, ids, finalizing)?;
        let text = self.visible.text();
        let ends = self.visible.ends();
        let stops: std::borrow::Cow<'_, [String]> = if stops.iter().any(String::is_empty) {
            std::borrow::Cow::Owned(
                stops
                    .iter()
                    .filter(|stop| !stop.is_empty())
                    .cloned()
                    .collect(),
            )
        } else {
            std::borrow::Cow::Borrowed(stops)
        };
        let (delta, next, _) = protocol_delta_str(
            &mut self.answer,
            &mut self.stripper,
            &mut self.protocol_stops,
            &mut self.protocol_base,
            &mut self.protocol_channel,
            tokenizer,
            ids,
            text,
            ends,
            reasoning_expected,
            &stops,
            finalizing,
            *sent,
        )?;
        *sent = next;
        Ok(delta)
    }

    /// Advance the incremental Responses / Messages / Ollama projection over
    /// append-only `ids` and return the new answer suffix, updating `sent`.
    ///
    /// Empty stop strings are ignored on these routes (matching the buffered
    /// reply and `responses_stream_delta`), while non-empty stops cut and hold
    /// partial prefixes in O(1) amortized time per token.
    #[allow(dead_code)]
    pub(crate) fn protocol_stream_delta(
        &mut self,
        tokenizer: &ember_core::Tokenizer,
        ids: &[u32],
        stops: &[String],
        reasoning_expected: bool,
        finalizing: bool,
        sent: &mut usize,
    ) -> Result<String> {
        self.protocol_stream_delta_str(tokenizer, ids, stops, reasoning_expected, finalizing, sent)
            .map(str::to_owned)
    }
}

/// Zero-allocation form of [`protocol_delta`] returning a `&str` slice
/// borrowed from `text`, `answer_track`, or `stripper`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn protocol_delta_str<'a>(
    answer_track: &'a mut AnswerTrack,
    stripper: &'a mut MarkerStripper,
    protocol_stops: &mut StopCursor,
    protocol_base: &mut usize,
    protocol_channel: &mut bool,
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    text: &'a str,
    ends: &[usize],
    reasoning_expected: bool,
    stops: &[String],
    finalizing: bool,
    sent: usize,
) -> Result<(&'a str, usize, bool)> {
    let (answer, base, channel, close_seen) = if reasoning_expected {
        let (source, close) =
            answer_track.update_responses(tokenizer, ids, text, ends, finalizing)?;
        match source {
            AnswerSource::Visible(start) => (text.get(start..).unwrap_or(""), start, false, close),
            AnswerSource::Channel => (answer_track.channel_suffix.text(), 0, true, close),
        }
    } else {
        (stripper.update(text, finalizing), 0, false, true)
    };
    if reasoning_expected && !finalizing && !close_seen {
        // The whole visible text is still reasoning; nothing is answer.
        return Ok(("", sent, false));
    }
    if channel != *protocol_channel || base != *protocol_base {
        *protocol_channel = channel;
        *protocol_base = base;
        *protocol_stops = StopCursor::default();
    }
    let (_cut, safe_end) = protocol_stops.cut_and_safe_end(answer, stops, finalizing, 0);
    let next = sent.max(safe_end);
    let delta = if safe_end > sent {
        answer.get(sent..safe_end).unwrap_or("")
    } else {
        ""
    };
    Ok((delta, next, close_seen))
}

/// The next `/v1/messages` or `/v1/responses` answer delta from the
/// append-only text: reasoning gate, close-marker projection, stop cut and stop
/// holdback. Returns `(delta, next sent, close seen)`. Free rather than a
/// `PublicationState` method so the caller can hold `visible.text()` while the
/// projection cursors are borrowed mutably.
#[allow(clippy::too_many_arguments, dead_code)]
pub(crate) fn protocol_delta(
    answer_track: &mut AnswerTrack,
    stripper: &mut MarkerStripper,
    protocol_stops: &mut StopCursor,
    protocol_base: &mut usize,
    protocol_channel: &mut bool,
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    text: &str,
    ends: &[usize],
    reasoning_expected: bool,
    stops: &[String],
    finalizing: bool,
    sent: usize,
) -> Result<(String, usize, bool)> {
    let (delta, next, close_seen) = protocol_delta_str(
        answer_track,
        stripper,
        protocol_stops,
        protocol_base,
        protocol_channel,
        tokenizer,
        ids,
        text,
        ends,
        reasoning_expected,
        stops,
        finalizing,
        sent,
    )?;
    Ok((delta.to_owned(), next, close_seen))
}

/// The bytes a publication may put on the wire from `text[base..]`: a complete
/// stop cuts, and while `finalizing` is false a suffix that could still become a
/// stop is held. Only the last `max(stop len) - 1` bytes can hold such a suffix,
/// so this scans a constant window, not the answer.
pub(crate) fn stream_safe_end(
    text: &str,
    stops: &[String],
    cut: Option<usize>,
    finalizing: bool,
    base: usize,
) -> usize {
    if let Some(cut) = cut {
        return cut.max(base).min(text.len());
    }
    if finalizing || stops.is_empty() {
        return text.len();
    }
    let mut longest = 0usize;
    let mut first_bytes = [0u64; 4];
    for stop in stops {
        let bytes = stop.as_bytes();
        if !bytes.is_empty() {
            longest = longest.max(bytes.len());
            let b = bytes[0] as usize;
            first_bytes[b >> 6] |= 1u64 << (b & 63);
        }
    }
    if longest == 0 {
        return text.len();
    }
    let bytes = text.as_bytes();
    let mut at = text.len().saturating_sub(longest - 1).max(base);
    while at < bytes.len() {
        let b = bytes[at] as usize;
        if (first_bytes[b >> 6] & (1u64 << (b & 63))) != 0 {
            debug_assert!(text.is_char_boundary(at));
            let suffix = &bytes[at..];
            if stops.iter().any(|stop| {
                let sb = stop.as_bytes();
                !sb.is_empty() && suffix.len() < sb.len() && sb.starts_with(suffix)
            }) {
                return at;
            }
        }
        at += 1;
    }
    text.len()
}

#[cfg(test)]
mod tracked_close_tests {
    use super::*;

    #[test]
    fn answer_track_with_tracked_closes_matches_internal_scan() {
        let tok = ember_core::Tokenizer::from_json(
            br#"{
                "model":{"type":"BPE","vocab":{"hello":0,"</think>":1,"world":2,"\n":3}},
                "added_tokens":[{"id":10,"content":"</think>","special":false}]
            }"#,
        )
        .unwrap();
        // Plain `</think>` (id 1) is text; added `</think>` (id 10) is the real close.
        let ids = [0u32, 1, 0, 10, 3, 2];
        let mut vis = IncrementalVisibleText::default();
        vis.reserve_for_ids(ids.len());
        let mut fast = AnswerTrack::default();
        let mut slow = AnswerTrack::default();
        for len in 1..=ids.len() {
            let finalizing = len == ids.len();
            vis.ingest_native(&tok, &ids[..len], finalizing).unwrap();
            let text = vis.text();
            let a = fast
                .update_with_closes(
                    &tok,
                    &ids[..len],
                    text,
                    finalizing,
                    vis.tracked_close_offsets(),
                )
                .unwrap();
            let b = slow.update(&tok, &ids[..len], text, finalizing).unwrap();
            assert_eq!(a.start, b.start, "start mismatch at len={len}");
            assert_eq!(
                a.marker_seen, b.marker_seen,
                "marker_seen mismatch at len={len}"
            );
            assert_eq!(a.marker, b.marker, "marker mismatch at len={len}");
        }
        // Switching back to `None` after using external closes still matches cleanly.
        let text = vis.text();
        let a_after = fast.update(&tok, &ids, text, true).unwrap();
        let b_after = slow.update(&tok, &ids, text, true).unwrap();
        assert_eq!(
            (a_after.start, a_after.marker_seen, a_after.marker),
            (b_after.start, b_after.marker_seen, b_after.marker)
        );
        assert_eq!(
            fast.finalized_close(ids.len(), text.len()),
            slow.finalized_close(ids.len(), text.len())
        );

        // Verify SmallCloseOffsets handles >8 close markers without losing offsets.
        let mut small = SmallCloseOffsets::Inline([0; 8], 0);
        for i in 0..12 {
            small.push(i * 10);
        }
        assert_eq!(&*small, &[0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110]);
    }
}

#[cfg(test)]
mod stop_cursor_tests {
    use super::*;

    /// Verbatim pre-optimization `StopCursor` reference implementation used by
    /// the differential parity oracle and A/B benchmark.
    #[derive(Default)]
    struct LegacyStopCursor {
        base: usize,
        scanned: usize,
        first: Option<usize>,
    }

    impl LegacyStopCursor {
        fn cut(&mut self, text: &str, stops: &[String], base: usize) -> Option<usize> {
            if stops.is_empty() {
                return None;
            }
            if stops.iter().any(String::is_empty) {
                return Some(base.min(text.len()));
            }
            let base = base.min(text.len());
            if base > self.base || text.len() < self.scanned {
                self.base = base;
                self.first = None;
                self.scanned = base;
            }
            if let Some(at) = self.first {
                return Some(at);
            }
            let longest = stops.iter().map(String::len).max().unwrap_or(0);
            if longest == 0 || text.len() < self.scanned {
                return None;
            }
            let mut from = self.scanned.saturating_sub(longest - 1).max(base);
            while from < text.len() && !text.is_char_boundary(from) {
                from += 1;
            }
            let mut best: Option<usize> = None;
            for stop in stops.iter().filter(|stop| !stop.is_empty()) {
                if let Some(at) = text.get(from..).and_then(|tail| tail.find(stop)) {
                    if best.is_none_or(|best| from + at < best) {
                        best = Some(from + at);
                    }
                }
            }
            self.scanned = text.len();
            if best.is_some() {
                self.first = best;
            }
            best
        }
    }

    fn legacy_stream_safe_end(
        text: &str,
        stops: &[String],
        cut: Option<usize>,
        finalizing: bool,
        base: usize,
    ) -> usize {
        if let Some(cut) = cut {
            return cut.max(base).min(text.len());
        }
        if finalizing || stops.iter().all(String::is_empty) {
            return text.len();
        }
        let longest = stops.iter().map(String::len).max().unwrap_or(0);
        if longest == 0 {
            return text.len();
        }
        let mut at = text.len().saturating_sub(longest - 1).max(base);
        while at < text.len() {
            if text.is_char_boundary(at) {
                let suffix = &text[at..];
                if stops.iter().any(|stop| {
                    !stop.is_empty() && suffix.len() < stop.len() && stop.starts_with(suffix)
                }) {
                    return at;
                }
            }
            at += 1;
        }
        text.len()
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
        fn gen_range(&mut self, bound: usize) -> usize {
            ((self.next() >> 16) as usize) % bound
        }
    }

    #[test]
    fn stop_cursor_overlapping_longer_earlier_match_beats_earlier_finishing_shorter_match() {
        // "bcd" finishes at index 3 (start 1), while "abcde" finishes at index 4 (start 0).
        // When both arrive inside the same chunk, start 0 must win just like legacy `min(find)`.
        let stops = vec!["bcd".to_string(), "abcde".to_string()];
        let mut opt = StopCursor::default();
        let mut leg = LegacyStopCursor::default();
        let (cut_opt, safe_opt) = opt.cut_and_safe_end("abcde", &stops, false, 0);
        let cut_leg = leg.cut("abcde", &stops, 0);
        let safe_leg = legacy_stream_safe_end("abcde", &stops, cut_leg, false, 0);
        assert_eq!(cut_opt, Some(0));
        assert_eq!(cut_opt, cut_leg);
        assert_eq!(safe_opt, safe_leg);

        // When chunked across "abcd" then "abcde", "bcd" latches at 1 on the first call.
        let mut opt2 = StopCursor::default();
        let mut leg2 = LegacyStopCursor::default();
        assert_eq!(opt2.cut("abcd", &stops, 0), Some(1));
        assert_eq!(leg2.cut("abcd", &stops, 0), Some(1));
        assert_eq!(opt2.cut("abcde", &stops, 0), Some(1));
        assert_eq!(leg2.cut("abcde", &stops, 0), Some(1));
    }

    #[test]
    fn stop_cursor_swar_root_skip_parity_across_one_to_six_distinct_first_bytes() {
        let prefixes = ["a", "b", "c", "d", "e", "f"];
        for k in 1..=6 {
            let stops: Vec<String> = prefixes[..k]
                .iter()
                .map(|p| format!("{p}STOP{k}"))
                .collect();
            let mut text = String::new();
            for i in 0..40 {
                text.push_str("ZZZZZZZZZZZZZZZZ"); // 16 clean bytes
                if i == 25 {
                    text.push_str(&stops[k - 1]);
                } else if i % 7 == 0 {
                    // Partial prefix that fails and returns to root state 0.
                    text.push_str(&format!("{}STX", prefixes[i % k]));
                }
            }
            let mut opt = StopCursor::default();
            let mut leg = LegacyStopCursor::default();
            let mut len = 0;
            while len < text.len() {
                len = (len + 13).min(text.len());
                let slice = &text[..len];
                let (c_opt, s_opt) = opt.cut_and_safe_end(slice, &stops, false, 0);
                let c_leg = leg.cut(slice, &stops, 0);
                let s_leg = legacy_stream_safe_end(slice, &stops, c_leg, false, 0);
                assert_eq!(c_opt, c_leg, "k={k} len={len}");
                assert_eq!(s_opt, s_leg, "k={k} len={len}");
                assert_eq!(stream_safe_end(slice, &stops, c_leg, false, 0), s_leg);
            }
            assert!(opt.first.is_some(), "k={k} must match");
        }
    }

    #[test]
    fn stop_cursor_edge_cases_empty_utf8_base_advance_rewind_swap_and_large_fallback() {
        // 1. Empty stop in list cuts immediately at clamped base.
        let with_empty = vec!["END".to_string(), String::new()];
        let mut c = StopCursor::default();
        assert_eq!(
            c.cut_and_safe_end("hello", &with_empty, false, 2),
            (Some(2), 2)
        );
        assert_eq!(
            c.cut_and_safe_end("hello", &with_empty, false, 99),
            (Some(5), 5)
        );
        assert_eq!(c.finalized_cut(&with_empty, 2, 5), Some(Some(2)));

        // 2. Multi-byte UTF-8 stop split across calls + partial holdback at char boundary.
        let utf8_stops = vec!["é€🚀!".to_string(), "€🚀?".to_string()];
        let full = "prefix é€🚀 and é€🚀! tail";
        let mut opt = StopCursor::default();
        let mut leg = LegacyStopCursor::default();
        for (idx, ch) in full.char_indices() {
            let end = idx + ch.len_utf8();
            let slice = &full[..end];
            let (co, so) = opt.cut_and_safe_end(slice, &utf8_stops, false, 0);
            let cl = leg.cut(slice, &utf8_stops, 0);
            let sl = legacy_stream_safe_end(slice, &utf8_stops, cl, false, 0);
            assert_eq!(co, cl, "utf8 end={end}");
            assert_eq!(so, sl, "utf8 safe end={end}");
            assert!(slice.is_char_boundary(so));
        }

        // 3. Base advance clears earlier match and rescans from new base.
        let stops = vec!["STOP".to_string()];
        let text = "STOP middle STOP end";
        let mut opt = StopCursor::default();
        let mut leg = LegacyStopCursor::default();
        assert_eq!(opt.cut(text, &stops, 0), leg.cut(text, &stops, 0));
        assert_eq!(opt.cut(text, &stops, 4), leg.cut(text, &stops, 4));
        assert_eq!(opt.first, Some(12));

        // 4. Text rewind resets state and rescans cleanly.
        assert_eq!(opt.cut("ST", &stops, 0), leg.cut("ST", &stops, 0));
        assert_eq!(
            opt.cut_and_safe_end("ST", &stops, false, 0),
            (None, legacy_stream_safe_end("ST", &stops, None, false, 0))
        );

        // 5. Swapping stop list invalidates compiled automaton & `finalized_cut`.
        let other_stops = vec!["middle".to_string()];
        assert_eq!(opt.finalized_cut(&other_stops, 0, 2), None);
        assert_eq!(opt.cut(text, &other_stops, 0), Some(5));

        // 6. Total stop bytes > MAX_STOP_AUTOMATON_BYTES falls back cleanly.
        let huge_stop = "x".repeat(MAX_STOP_AUTOMATON_BYTES + 16);
        let huge_stops = vec![huge_stop.clone(), "NEEDLE".to_string()];
        let mut opt_huge = StopCursor::default();
        let mut leg_huge = LegacyStopCursor::default();
        assert_eq!(opt_huge.cut("abc NEED", &huge_stops, 0), None);
        assert!(opt_huge.compiled.as_ref().unwrap().trie.is_none());
        let (co, so) = opt_huge.cut_and_safe_end("abc NEEDLE!", &huge_stops, false, 0);
        let cl = leg_huge.cut("abc NEEDLE!", &huge_stops, 0);
        let sl = legacy_stream_safe_end("abc NEEDLE!", &huge_stops, cl, false, 0);
        assert_eq!((co, so), (cl, sl));
        assert_eq!(co, Some(4));
    }

    #[test]
    fn stop_cursor_randomized_differential_parity_matches_legacy_across_1000_trials() {
        let mut rng = Lcg(0x5EED_C0DE_2026_1213);
        let alphabet: [&str; 10] = ["a", "b", "c", "<", "\n", "é", "€", "🚀", "｜", "x"];

        let mut total_steps = 0usize;
        let mut saw_match = 0usize;
        let mut saw_holdback = 0usize;

        for trial in 0..1000usize {
            let num_stops = 1 + rng.gen_range(6);
            let mut stops = Vec::with_capacity(num_stops);
            for _ in 0..num_stops {
                let len = 1 + rng.gen_range(8);
                let mut s = String::new();
                for _ in 0..len {
                    // Bias toward small alphabet for dense overlaps and failure links.
                    let idx = if rng.gen_range(4) == 0 {
                        rng.gen_range(alphabet.len())
                    } else {
                        rng.gen_range(4)
                    };
                    s.push_str(alphabet[idx]);
                }
                stops.push(s);
            }
            if trial % 25 == 0 {
                // Inject overlapping prefix/suffix/substring stops explicitly.
                if let Some(first) = stops.first().cloned() {
                    let chars: Vec<char> = first.chars().collect();
                    if chars.len() >= 2 {
                        stops.push(chars[1..].iter().collect());
                        stops.push(chars[..chars.len() - 1].iter().collect());
                    }
                }
            }

            let num_chars = 8 + rng.gen_range(64);
            let mut full = String::new();
            let mut boundaries = vec![0usize];
            for _ in 0..num_chars {
                let idx = if rng.gen_range(5) == 0 {
                    rng.gen_range(alphabet.len())
                } else {
                    rng.gen_range(4)
                };
                full.push_str(alphabet[idx]);
                boundaries.push(full.len());
            }

            let mut opt = StopCursor::default();
            let mut leg = LegacyStopCursor::default();
            let mut base = 0usize;
            let mut b_idx = 0usize;

            while b_idx + 1 < boundaries.len() {
                let step = 1 + rng.gen_range(5);
                b_idx = (b_idx + step).min(boundaries.len() - 1);
                let text = &full[..boundaries[b_idx]];
                if rng.gen_range(12) == 0 && b_idx > 1 {
                    let candidate_base = boundaries[rng.gen_range(b_idx)];
                    if candidate_base >= base {
                        base = candidate_base;
                    }
                }
                let finalizing = b_idx + 1 == boundaries.len() && rng.gen_range(2) == 0;

                let (cut_opt, safe_opt) = opt.cut_and_safe_end(text, &stops, finalizing, base);
                let cut_leg = leg.cut(text, &stops, base);
                let safe_leg = legacy_stream_safe_end(text, &stops, cut_leg, finalizing, base);
                let safe_standalone = stream_safe_end(text, &stops, cut_leg, finalizing, base);

                assert_eq!(
                    cut_opt, cut_leg,
                    "cut mismatch trial={trial} base={base} text={text:?} stops={stops:?}"
                );
                assert_eq!(
                    safe_opt, safe_leg,
                    "safe_end mismatch trial={trial} base={base} finalizing={finalizing} text={text:?} stops={stops:?}"
                );
                assert_eq!(
                    safe_standalone, safe_leg,
                    "standalone stream_safe_end mismatch trial={trial} base={base} text={text:?} stops={stops:?}"
                );
                assert_eq!(
                    opt.finalized_cut(&stops, base, text.len()),
                    Some(cut_leg),
                    "finalized_cut mismatch trial={trial}"
                );

                total_steps += 1;
                if cut_opt.is_some() {
                    saw_match += 1;
                } else if safe_opt < text.len() {
                    saw_holdback += 1;
                }
            }
        }

        assert!(total_steps > 5_000);
        assert!(saw_match > 200, "oracle must exercise matches: {saw_match}");
        assert!(
            saw_holdback > 200,
            "oracle must exercise partial-prefix holdbacks: {saw_holdback}"
        );
    }

    #[test]
    #[ignore = "A/B microbenchmark; run with --release --ignored --nocapture --test-threads=1"]
    fn bench_stop_cursor_and_safe_end_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        fn run_stream(stops: &[String], tokens: &[&str], iters: usize) -> (f64, u64) {
            let total_tokens = tokens.len() * iters;
            let mut checksum = 0u64;
            let t0 = Instant::now();
            for _ in 0..iters {
                let mut cursor = StopCursor::default();
                let mut text = String::with_capacity(tokens.iter().map(|t| t.len()).sum());
                for tok in tokens {
                    text.push_str(tok);
                    let (cut, safe) =
                        cursor.cut_and_safe_end(black_box(&text), black_box(stops), false, 0);
                    checksum = checksum
                        .wrapping_add(safe as u64)
                        .wrapping_add(cut.map_or(0, |c| c as u64 + 1));
                }
            }
            let elapsed_ns = t0.elapsed().as_nanos() as f64;
            (elapsed_ns / total_tokens as f64, checksum)
        }

        let agent4: Vec<String> = ["\nUser:", "</tool_call>", "\nObservation:", "<|im_end|>"]
            .into_iter()
            .map(String::from)
            .collect();
        let long4x1k: Vec<String> = ['A', 'B', 'C', 'D']
            .into_iter()
            .map(|c| {
                let mut s = c.to_string().repeat(1020);
                s.push_str("STOP");
                s
            })
            .collect();
        let multi16: Vec<String> = (0..16)
            .map(|i| format!("{}__STOP_MARKER_{i:02}__", (b'a' + (i as u8)) as char))
            .collect();

        let sample_pieces = [
            "The ",
            "scheduler ",
            "routes ",
            "active ",
            "decode ",
            "lanes ",
            "across ",
            "four ",
            "ranks ",
            "with ",
            "bounded ",
            "latency ",
            "and ",
            "zero ",
            "copy ",
            "buffers.\n",
        ];
        let tokens_512: Vec<&str> = (0..512)
            .map(|i| sample_pieces[i % sample_pieces.len()])
            .collect();
        let clean64_piece = "The scheduler routes active decode lanes across four GPU ranks!!";
        let tokens_clean64: Vec<&str> = vec![clean64_piece; 256];

        let (ns_agent4, ck1) = run_stream(&agent4, &tokens_512, 200);
        let (ns_long4x1k, ck2) = run_stream(&long4x1k, &tokens_512, 20);
        let (ns_multi16, ck3) = run_stream(&multi16, &tokens_512, 100);
        let (ns_clean64, ck4) = run_stream(&agent4, &tokens_clean64, 200);

        let checksum = ck1 ^ ck2.rotate_left(13) ^ ck3.rotate_left(29) ^ ck4.rotate_left(47);
        println!(
            "BENCH_STOP_CURSOR checksum={checksum} agent4={ns_agent4:.2}ns/tok long4x1k={ns_long4x1k:.2}ns/tok multi16={ns_multi16:.2}ns/tok clean64_swar={ns_clean64:.2}ns/tok"
        );
    }

    #[test]
    fn marker_stripper_zero_alloc_steady_and_matches_legacy_oracle_across_splits() {
        #[derive(Default)]
        struct LegacyMarkerStripper {
            consumed: usize,
            out: String,
            carry: String,
            after_marker: bool,
        }

        impl LegacyMarkerStripper {
            fn update(&mut self, text: &str, finalizing: bool) -> &str {
                if self.consumed > text.len() {
                    self.consumed = 0;
                    self.out.clear();
                    self.carry.clear();
                    self.after_marker = false;
                }
                let mut buf = std::mem::take(&mut self.carry);
                buf.push_str(text.get(self.consumed..).unwrap_or(""));
                self.consumed = text.len();
                let mut at = 0;
                loop {
                    if self.after_marker {
                        while at < buf.len() && buf.as_bytes()[at] == b'\n' {
                            at += 1;
                        }
                        if at == buf.len() {
                            break;
                        }
                        self.after_marker = false;
                    }
                    match earliest_text_marker(&buf[at..]) {
                        Some((marker_at, len)) => {
                            self.out.push_str(&buf[at..at + marker_at]);
                            at += marker_at + len;
                            self.after_marker = true;
                        }
                        None => {
                            let hold = if finalizing {
                                0
                            } else {
                                partial_marker_prefix_len(&buf[at..])
                            };
                            self.out.push_str(&buf[at..buf.len() - hold]);
                            self.carry = buf[buf.len() - hold..].to_string();
                            break;
                        }
                    }
                }
                if finalizing {
                    self.out.push_str(&self.carry);
                    self.carry.clear();
                    self.after_marker = false;
                } else {
                    let keep = partial_marker_prefix_len(&self.out);
                    if keep > 0 {
                        let mut tail = self.out.split_off(self.out.len() - keep);
                        tail.push_str(&self.carry);
                        let hold = partial_marker_prefix_len(&tail);
                        self.out.push_str(&tail[..tail.len() - hold]);
                        self.carry = tail[tail.len() - hold..].to_string();
                    }
                }
                &self.out
            }
        }

        // 1. Differential parity across split markers, consecutive newlines after
        //    markers, exposed `<<` marker prefixes, retraction reset, and finalization.
        let streams: [&[&str]; 6] = [
            &["Hello", " world", "!", " plain text."],
            &["a<", "/thi", "nk>", "\n", "\n", "b"],
            &["<", "</think>", "/think>", "ok"],
            &["x<", "<", "/think>", "y<", "/th"],
            &["<<", "/thi", "nk>\n\n", "<", "/th", "ink>", "done"],
            &["foo<｜DSML｜", "bar", "</think>\n", "end<"],
        ];
        for (si, chunks) in streams.iter().enumerate() {
            let mut fast = MarkerStripper::default();
            let mut legacy = LegacyMarkerStripper::default();
            let mut text = String::new();
            for (ci, piece) in chunks.iter().enumerate() {
                text.push_str(piece);
                let got = fast.update(&text, false).to_owned();
                let want = legacy.update(&text, false).to_owned();
                assert_eq!(got, want, "stream {si} chunk {ci} mismatch");
                assert_eq!(
                    fast.carry, legacy.carry,
                    "stream {si} chunk {ci} carry mismatch"
                );
            }
            let got_fin = fast.update(&text, true).to_owned();
            let want_fin = legacy.update(&text, true).to_owned();
            assert_eq!(got_fin, want_fin, "stream {si} finalize mismatch");
            assert_eq!(fast.carry, legacy.carry);

            // Retraction reset path (`text.len() < self.consumed`).
            let got_reset = fast.update("z", false).to_owned();
            let want_reset = legacy.update("z", false).to_owned();
            assert_eq!(got_reset, want_reset, "stream {si} reset mismatch");
        }

        // 2. Steady-state streaming with pre-reserved `out` must perform 0 heap
        //    allocations per token when `carry` is empty.
        let mut fast = MarkerStripper::default();
        fast.out.reserve(4_096);
        let mut text = String::with_capacity(4_096);
        let pieces = ["The ", "quick ", "brown ", "fox ", "jumps ", "over.\n"];
        let (allocs, ()) = crate::serve::tests::count_allocations(|| {
            for i in 0..256 {
                text.push_str(pieces[i % pieces.len()]);
                let _ = fast.update(&text, false);
            }
            let _ = fast.update(&text, true);
        });
        assert_eq!(
            allocs.allocations, 0,
            "steady-state MarkerStripper::update allocated {} bytes",
            allocs.bytes
        );
        assert_eq!(fast.out, text);
    }

    #[test]
    fn native_preamble_scan_simd_matches_plain_and_provenance_boundaries() {
        let mut scan = NativePreambleScan::default();
        let mut text = String::new();
        // 1. Plain mode (`added = None`): multi-byte UTF-8 + plain `<` + partial
        //    `<to` hold + full `<tool_call>` detection.
        for (piece, expect_tool, expect_held) in [
            ("思考中 ", None, 0),
            ("a < b ", None, 0),
            ("<to", None, 3),
            ("ol_call>arg", Some(16), 0),
        ] {
            text.push_str(piece);
            let (tool, held) = scan.update(&text, None);
            assert_eq!(tool, expect_tool, "piece={piece:?} text={text:?}");
            assert_eq!(held, expect_held, "piece={piece:?} text={text:?}");
        }

        // 2. Switching to provenance mode (`None -> Some`) resets prior state
        //    (lines 778-783), ignores plain-BPE `<｜DSML｜`, holds trailing `<`,
        //    and latches only when the `｜DSML｜` span is in `added`.
        let mut prov_text = String::from("思考中 <｜DSML｜fake> ");
        assert_eq!(scan.update(&prov_text, Some(&[])), (None, 0));
        prov_text.push('<');
        assert_eq!(scan.update(&prov_text, Some(&[])), (None, 1));
        let real_at = prov_text.len() - 1;
        prov_text.push_str("｜DSML｜invoke>");
        let dsml_range = (real_at + 1)..(real_at + 1 + "｜DSML｜".len());
        assert_eq!(
            scan.update(&prov_text, Some(std::slice::from_ref(&dsml_range))),
            (Some(real_at), 0)
        );
        assert_eq!(
            scan.finalized_tool(prov_text.len(), true),
            Some(Some(real_at))
        );
        assert_eq!(scan.finalized_tool(prov_text.len(), false), None);

        // 3. Switching back (`Some -> None`) resets again and finds the earlier
        //    plain `<｜DSML｜` opener.
        let fake_at = prov_text.find("<｜DSML｜").unwrap();
        assert_eq!(scan.update(&prov_text, None), (Some(fake_at), 0));
    }
}
