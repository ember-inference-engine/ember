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
        trim_end_len(text, text.len().saturating_sub(hold))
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
            stop.cut(visible, stops, 0).unwrap_or(visible.len())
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
            write_sse_reasoning_delta_into(out, chunk, piece, !*role_sent, usage);
            *role_sent = true;
        }
    }
    if !marker_seen {
        return Ok(());
    }
    if *sent < answer_start {
        *sent = answer_start;
    }
    let cut = stop.cut(visible, stops, answer_start);
    let safe_end = stream_safe_end(visible, stops, cut, finalizing, answer_start);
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
    write_sse_delta_into(out, delta, chunk, !*role_sent, None, usage)?;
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
    /// The safe prefix length of the last publication.
    pub(crate) safe_len: usize,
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
        // A published buffer is append-only by contract: the token hold-back
        // never retracts a token the sink could have consumed. The clamp keeps
        // a malformed caller from panicking the rank body if that contract is
        // ever broken; the already-emitted text is not withdrawn.
        for &id in &ids[self.seen.min(ids.len())..] {
            if self.pending.is_empty() {
                if let Some(valid) = tokenizer.visible_plain_utf8(id) {
                    self.decoded_bytes += valid.len();
                    self.text.push_str(valid);
                    self.ends.push(self.text.len());
                    continue;
                }
            }
            if tokenizer.is_special(id) {
                self.ends.push(self.held_len());
                continue;
            }
            let bytes = tokenizer
                .token_bytes_slice(id)
                .ok_or_else(|| anyhow::anyhow!("no token for id {id}"))?;
            self.decoded_bytes += bytes.len();
            if self.pending.is_empty() {
                if let Ok(valid) = std::str::from_utf8(bytes) {
                    self.text.push_str(valid);
                    self.ends.push(self.held_len());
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
            self.ends.push(self.held_len());
        }
        self.seen = ids.len();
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

/// First position of any needle in an append-only text. Once a needle is
/// found its position never moves, so later updates scan only the tail that
/// could complete a new match.
#[derive(Default)]
pub(crate) struct GrowingNeedles {
    pub(crate) scanned: usize,
    pub(crate) first: Option<(usize, usize)>,
}

impl GrowingNeedles {
    pub(crate) fn update(&mut self, text: &str, needles: &[&str]) -> Option<(usize, usize)> {
        if text.len() < self.scanned {
            self.scanned = 0;
            self.first = None;
        }
        if let Some(found) = self.first {
            return Some(found);
        }
        let longest = needles.iter().map(|needle| needle.len()).max().unwrap_or(0);
        if longest == 0 {
            return None;
        }
        // A match may straddle the previous update's end, so start one needle
        // length short of it. A needle starts on a character boundary.
        let mut from = self.scanned.saturating_sub(longest - 1);
        while from < text.len() && !text.is_char_boundary(from) {
            from += 1;
        }
        let mut best: Option<(usize, usize)> = None;
        for needle in needles {
            if let Some(at) = text.get(from..).and_then(|tail| tail.find(needle)) {
                let found = (from + at, needle.len());
                if best.is_none_or(|best| found.0 < best.0) {
                    best = Some(found);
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

/// The first complete stop string in a growing projection. `base` is the first
/// byte the caller projects (answer content after a reasoning boundary); it only
/// ever advances, and a match before it does not count.
#[derive(Default)]
pub(crate) struct StopCursor {
    pub(crate) base: usize,
    pub(crate) scanned: usize,
    pub(crate) first: Option<usize>,
}

impl StopCursor {
    pub(crate) fn cut(&mut self, text: &str, stops: &[String], base: usize) -> Option<usize> {
        // The chat routes keep an empty stop: it cuts the answer at its start.
        if stops.iter().any(String::is_empty) {
            return Some(base.min(text.len()));
        }
        let base = base.min(text.len());
        if base > self.base || text.len() < self.scanned {
            // The projection moved: bytes before `base` are no longer answer
            // text, and bytes at/after it were never searched. Rescan from the
            // new boundary; it is inside the publication that moved it.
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
}

#[derive(Default)]
pub(crate) struct AnswerTrack {
    /// The reasoning close, shared with the buffered split and the replay.
    pub(crate) close: ember_core::reasoning::CloseScan,
    /// Visible byte offsets of added-vocabulary close tokens in `ids_seen`.
    pub(crate) close_offsets: Vec<usize>,
    /// Visible bytes consumed from `ids_seen`.
    pub(crate) visible_bytes: usize,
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
        let open = tokenizer.channel_open_id();
        let close = tokenizer.channel_close_id();
        if let Some(found) = self.close.result() {
            if open.is_none() && close.is_none() {
                self.ids_seen = ids.len();
                return Ok(Some((found.at, found.len)));
            }
        }
        let scan_from = self.ids_seen.min(ids.len());
        if !self.provenance_known {
            self.close_provenance = tokenizer.has_close_provenance();
            self.provenance_known = true;
        }
        let need_channels = open.is_some() || close.is_some();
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
                        self.close_offsets.push(self.visible_bytes);
                    }
                    self.visible_bytes += tokenizer.token_bytes_slice(id).map_or(0, <[u8]>::len);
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
        let added = self.close_provenance.then_some(&self.close_offsets[..]);
        Ok(self
            .close
            .update(text, finalizing, added)
            .map(|close| (close.at, close.len)))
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
        let marker = self.scan(tokenizer, ids, text, finalizing)?;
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
                    // The final publication settles the tail: a prefix of a
                    // close marker can no longer complete, and the buffered
                    // answer keeps those bytes as text.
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
            // Removing a marker can leave the published prefix ending in bytes
            // that are now a marker prefix; hold them until the next
            // publication too.
            let keep = partial_marker_prefix_len(&self.out);
            if keep > 0 {
                let mut tail = self.out.split_off(self.out.len() - keep);
                tail.push_str(&self.carry);
                // The two pieces share one suffix search: "<<" holds one byte,
                // not one from each piece.
                let hold = partial_marker_prefix_len(&tail);
                self.out.push_str(&tail[..tail.len() - hold]);
                self.carry = tail[tail.len() - hold..].to_string();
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
    pub(crate) tool: GrowingNeedles,
    pub(crate) host_stop: Option<super::host_stop::HostStopScanner>,
    /// Per-lane cached `stop_strings(&live.req)` so batch/MTP streaming lanes
    /// parse `req["stop"]` once per request instead of allocating a fresh
    /// `Vec<String>` on every published token.
    pub(crate) cached_stops: Option<Vec<String>>,
    /// Per-lane cached `responses_stop_strings(&live.req)` for `/v1/responses`
    /// and `/v1/messages` lanes.
    pub(crate) cached_responses_stops: Option<Vec<String>>,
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
    let cut = protocol_stops.cut(answer, stops, 0);
    let safe_end = stream_safe_end(answer, stops, cut, finalizing, 0);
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
