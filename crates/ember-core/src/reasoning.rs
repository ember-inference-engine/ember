//! Where a thinking preamble ends in visible generated text.
//! # What the stream can tell us
//! # The rule
//!
//! Reasoning ends at the **first** close marker that is not quoted:
//! # Streaming
//!
//! The scan is append-only and latches its first answer, so a published
//! reasoning delta can never be retracted. The only new hold is a close that
//! arrives while a code fence is open: it is provisional until the closing
//! fence (it was a cited example) or a native tool opener (it was the real
//! close, and the fence was never closed) or finalisation. The reasoning
//! bytes keep flowing meanwhile; what waits is the answer partition — the
//! `marker_seen` gate, `parse_from` and `content` — typically for the rest of
//! the fenced block, and at most for the turn.

/// The close markers that live in the visible text. Gemma's channel markers
/// are special tokens instead; `split_answer` handles those from the ids.
pub const CLOSE_MARKERS: [&str; 2] = ["</think>", "<｜end▁of▁thinking｜>"];

/// The native tool openers that settle a provisional fenced close.
const TOOL_MARKERS: [&str; 2] = ["<tool_call>", "<｜DSML｜"];

/// A fenced code block delimiter.
const FENCE: &str = "```";

/// The close marker and its byte length in the visible text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReasoningClose {
    pub at: usize,
    pub len: usize,
}

impl ReasoningClose {
    /// One past the marker's last byte.
    #[must_use]
    pub fn end(self) -> usize {
        self.at + self.len
    }
}

/// Whether `spelling` is one of the reasoning close markers.
#[must_use]
pub fn is_close_marker(spelling: &str) -> bool {
    CLOSE_MARKERS.contains(&spelling)
}

/// The first real reasoning close in `text`, or `None`.
///
/// This is the text-only form: the caller has no token ids, so every marker
/// the quote rules accept can close. See the module docs for the rule.
#[must_use]
pub fn reasoning_close(text: &str) -> Option<ReasoningClose> {
    let mut scan = CloseScan::default();
    scan.update(text, true, None)
}

/// The first real reasoning close, requiring each candidate to arrive as an
/// added-vocabulary token when `added` names the byte offsets of added close
/// tokens in `text`. `None` for `added` is the text-only rule.
#[must_use]
pub fn reasoning_close_with_tokens(text: &str, added: Option<&[usize]>) -> Option<ReasoningClose> {
    let mut scan = CloseScan::default();
    scan.update(text, true, added)
}

/// Why a marker is waiting for more text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pending {
    /// The marker is the last bytes of the prefix and is preceded by a
    /// backtick; one more byte decides whether it is inline code.
    NextByte(ReasoningClose),
    /// The closing delimiter, if one arrives, will be `fences[next_fence]`.
    Fence {
        close: ReasoningClose,
        next_fence: usize,
    },
}

/// The append-only close scanner shared by every serving projection.
///
/// `update` accepts a growing prefix and returns the same answer the buffered
/// [`reasoning_close`] would return for that prefix, latched once found.
#[derive(Default, Clone, Debug)]
pub struct CloseScan {
    /// Next possible close marker start, or tool opener start while a fence is pending.
    scanned: usize,
    /// Markers that start before this byte were already examined.
    skip_before: usize,
    /// First byte not yet examined for a fence delimiter.
    fence_scanned: usize,
    /// Byte offsets of ```` ``` ```` delimiters seen so far, in order.
    fences: Vec<usize>,
    /// One past the last delimiter run already consumed.
    fence_end: usize,
    pending: Option<Pending>,
    result: Option<ReasoningClose>,
}

impl CloseScan {
    /// Consume the new prefix bytes and return the first real close.
    ///
    /// `added` is the offset list from [`added_close_offsets`] when the
    /// caller has token ids; a marker that is not in it is ordinary text.
    pub fn update(
        &mut self,
        text: &str,
        finalizing: bool,
        added: Option<&[usize]>,
    ) -> Option<ReasoningClose> {
        if text.len() < self.scanned {
            *self = Self::default();
        }
        if let Some(result) = self.result {
            return Some(result);
        }
        self.scan_fences(text);
        loop {
            if let Some(pending) = self.pending {
                match self.settle(text, pending, finalizing, added) {
                    Settle::Quoted(next) => {
                        self.pending = None;
                        self.scanned = next;
                        self.skip_before = self.skip_before.max(next);
                        continue;
                    }
                    Settle::Real(close) => {
                        self.pending = None;
                        self.result = Some(close);
                        return Some(close);
                    }
                    Settle::Hold => return None,
                }
            }
            let close = self.next_marker(text)?;
            self.scanned = close.end();
            self.skip_before = self.skip_before.max(close.end());
            if added.is_some_and(|offsets| offsets.binary_search(&close.at).is_err()) {
                // A close spelled by ordinary tokens is text, not control
                // syntax. Keep looking; a real added-token close may follow.
                continue;
            }
            let next_fence = self.fences.partition_point(|&at| at < close.at);
            self.pending = if next_fence % 2 == 1 {
                Some(Pending::Fence { close, next_fence })
            } else if close.at > 0 && text.as_bytes()[close.at - 1] == b'`' {
                Some(Pending::NextByte(close))
            } else {
                self.result = Some(close);
                return Some(close);
            };
        }
    }

    /// The accepted close, if the scan has one.
    #[must_use]
    pub fn result(&self) -> Option<ReasoningClose> {
        self.result
    }

    /// Whether a candidate close is waiting for the byte or fence that decides
    /// it. A streaming projection that is holding has not named a boundary
    /// yet; the next publication or finalisation resolves it.
    #[must_use]
    pub fn holding(&self) -> bool {
        self.pending.is_some() && self.result.is_none()
    }

    fn scan_fences(&mut self, text: &str) {
        // The last run may have grown since it was recorded; its remaining
        // backticks are not a second delimiter. A fresh scan starts at zero.
        let mut fence_end = self.fence_end;
        if !self.fences.is_empty() {
            while text
                .get(fence_end..)
                .is_some_and(|tail| tail.starts_with('`'))
            {
                fence_end += 1;
            }
            self.fence_end = fence_end;
        }
        let mut from = self.fence_scanned.saturating_sub(FENCE.len() - 1);
        // A rescan window that starts inside an already consumed run would
        // find the same delimiter twice and invert the parity.
        from = from.max(fence_end);
        while from < text.len() && !text.is_char_boundary(from) {
            from += 1;
        }
        let mut rest = from;
        while let Some(at) = text.get(rest..).and_then(|tail| tail.find(FENCE)) {
            let at = rest + at;
            // A delimiter is a run of three or more backticks; consuming the
            // whole run keeps a four-backtick fence from counting twice.
            let mut end = at + FENCE.len();
            while text[end..].starts_with('`') {
                end += 1;
            }
            if self.fences.last().is_none_or(|last| *last < at) {
                self.fences.push(at);
            }
            self.fence_end = self.fence_end.max(end);
            rest = end;
        }
        self.fence_scanned = text.len().saturating_sub(FENCE.len() - 1);
        while self.fence_scanned < text.len() && !text.is_char_boundary(self.fence_scanned) {
            self.fence_scanned += 1;
        }
    }

    fn next_marker(&mut self, text: &str) -> Option<ReasoningClose> {
        let longest = CLOSE_MARKERS.iter().map(|m| m.len()).max().unwrap_or(0);
        let from = self.scanned;
        let tail = text.get(from..)?;
        let found = CLOSE_MARKERS
            .iter()
            .filter_map(|marker| tail.find(marker).map(|at| (from + at, marker.len())))
            .filter(|(at, _)| *at >= self.skip_before)
            .min_by_key(|(at, _)| *at)
            .map(|(at, len)| ReasoningClose { at, len });
        if found.is_none() {
            // A marker can straddle this update. Leave its possible start in
            // the unexamined tail; `skip_before` keeps an already examined
            // marker from being found twice.
            let mut next = text.len().saturating_sub(longest - 1);
            while next < text.len() && !text.is_char_boundary(next) {
                next += 1;
            }
            self.scanned = next.max(self.scanned);
        }
        found
    }

    fn settle(
        &mut self,
        text: &str,
        pending: Pending,
        finalizing: bool,
        added: Option<&[usize]>,
    ) -> Settle {
        match pending {
            Pending::NextByte(close) => match text.as_bytes().get(close.end()) {
                Some(b'`') => Settle::Quoted(close.end()),
                Some(_) => Settle::Real(close),
                None if finalizing => Settle::Real(close),
                None => Settle::Hold,
            },
            Pending::Fence { close, next_fence } => {
                let fence = self.fences.get(next_fence).copied();
                // Neither opener contains a backtick, so only the bytes before
                // the closing fence can turn this candidate into a real close.
                let tail = &text[self.scanned..fence.unwrap_or(text.len())];
                if TOOL_MARKERS.iter().any(|marker| tail.contains(marker)) {
                    if added.is_some_and(|offsets| offsets.binary_search(&close.at).is_err()) {
                        return Settle::Quoted(close.end());
                    }
                    return Settle::Real(close);
                }
                if let Some(at) = fence {
                    return Settle::Quoted(at + FENCE.len());
                }
                if finalizing {
                    return Settle::Real(close);
                }
                // A tool opener may straddle publications. Everything before
                // this overlap has been ruled out for this pending candidate.
                let overlap = TOOL_MARKERS.iter().map(|s| s.len() - 1).max().unwrap();
                let from = text.len().saturating_sub(overlap);
                self.scanned = self.scanned.max(text.ceil_char_boundary(from));
                Settle::Hold
            }
        }
    }
}

/// How a provisional close resolved.
enum Settle {
    /// Quoted; continue scanning at this byte.
    Quoted(usize),
    /// The real close.
    Real(ReasoningClose),
    /// More text is needed.
    Hold,
}

/// Byte offsets in `decode_visible(ids)` of added-vocabulary close tokens.
///
/// `None` when this tokenizer does not carry a close marker as a visible
/// (`special = false`) added token; the text rule is then the only available
/// rule. An incomplete UTF-8 tail at the end of the stream does not invalidate
/// the offsets of completed tokens before it, and a marker cannot be complete
/// inside that tail.
#[must_use]
pub fn added_close_offsets(
    tokenizer: &crate::tokenizer::Tokenizer,
    ids: &[u32],
) -> Option<Vec<usize>> {
    // Only a *visible* added marker can be checked against a text offset. A
    // special marker never reaches `decode_visible`; text that spells it did so
    // with ordinary tokens, which is the only signal that family has.
    if !tokenizer.has_close_provenance() {
        return None;
    }
    let mut out = Vec::new();
    let mut at = 0usize;
    for &id in ids {
        if tokenizer.is_special(id) {
            continue;
        }
        if tokenizer.is_close_marker_token(id) {
            out.push(at);
        }
        at = at.checked_add(tokenizer.token_bytes_slice(id)?.len())?;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close_at(text: &str) -> Option<(usize, usize)> {
        reasoning_close(text).map(|close| (close.at, close.len))
    }

    #[test]
    fn a_plain_close_is_the_first_one() {
        assert_eq!(close_at("thought</think>answer"), Some((7, 8)));
        assert_eq!(close_at("thought</think>one</think>two"), Some((7, 8)));
        assert_eq!(
            close_at("<｜end▁of▁thinking｜>answer"),
            Some((0, "<｜end▁of▁thinking｜>".len()))
        );
        assert_eq!(close_at("no marker"), None);
    }

    #[test]
    fn a_close_wrapped_in_backticks_is_a_citation() {
        let text = "we write `</think>` to close</think>answer";
        assert_eq!(close_at(text), Some((text.rfind("</think>").unwrap(), 8)));
        assert_eq!(close_at("only `</think>` here"), None);
        // A backtick before the marker without a closing backtick is not a
        // citation; the marker stands.
        assert_eq!(close_at("stray `</think>answer"), Some((7, 8)));
    }

    #[test]
    fn a_close_inside_a_closed_fence_is_a_citation() {
        let text = "example:\n```\n</think>\n```\nreal</think>answer";
        assert_eq!(close_at(text), text.rfind("</think>").map(|at| (at, 8)));
    }

    #[test]
    fn a_fence_that_never_closes_does_not_quote_the_close() {
        // Bundle 23: the model opens a fence for its example, writes the
        // close, then the real call; the fence is never closed.
        let text = "example:\n```\n<｜DSML｜tool_calls>\n</think>\n\n<｜DSML｜ calls>";
        assert_eq!(close_at(text), Some((text.find("</think>").unwrap(), 8)));
    }

    #[test]
    fn prose_after_a_cited_close_still_splits_at_the_real_close() {
        // Bundle 4: the prose cites the marker twice after the real close;
        // first, not last.
        let text = "thought</think>prose `</think>` more `<think>` `</think>` end";
        assert_eq!(close_at(text), Some((7, 8)));
    }

    #[test]
    fn the_incremental_scan_latches_the_buffered_answer() {
        let text = "thought `</think>` then ```\n</think>\n```\n done</think>answer";
        let want = reasoning_close(text);
        let mut scan = CloseScan::default();
        for end in 1..=text.len() {
            if !text.is_char_boundary(end) {
                continue;
            }
            let got = scan.update(&text[..end], false, None);
            if let Some(got) = got {
                assert_eq!(Some(got), want, "prefix {end}");
            }
        }
        assert_eq!(scan.update(text, true, None), want);
    }

    #[test]
    fn a_multibyte_character_after_a_stray_backtick_does_not_stall() {
        // The decision byte after the marker is raw: the first byte of `é` is
        // not a backtick, so the marker is real on that publication, not at
        // finalisation.
        let text = "stray `</think>é answer";
        let at = text.find('é').unwrap();
        let mut scan = CloseScan::default();
        assert_eq!(
            scan.update(&text[..at + 'é'.len_utf8()], false, None),
            Some(ReasoningClose {
                at: text.find("</think>").unwrap(),
                len: 8
            })
        );
        assert_eq!(
            reasoning_close(text),
            Some(ReasoningClose {
                at: text.find("</think>").unwrap(),
                len: 8
            })
        );
    }

    #[test]
    fn a_backtick_run_is_one_fence() {
        // Three or more backticks open one delimiter; a longer opening run
        // that grows across publications must not invert the fence parity.
        assert_eq!(close_at("````</think>x```"), None);
        assert_eq!(close_at("``````</think>x``````"), None);
        let mut scan = CloseScan::default();
        let text = "``````</think>``````";
        for end in 1..=text.len() {
            if !text.is_char_boundary(end) {
                continue;
            }
            assert_eq!(scan.update(&text[..end], false, None), None, "prefix {end}");
        }
        assert_eq!(scan.update(text, true, None), None);
    }

    #[test]
    fn a_prose_mention_is_a_close() {
        // The documented defect of a text-only rule: nothing marks the first
        // mention as quoted, so it closes. The token rule rejects it only when
        // the model spelled it with ordinary tokens (`added_close_offsets`).
        let text = "the marker </think> ends it</think>answer";
        assert_eq!(close_at(text), Some((11, 8)));
    }

    #[test]
    fn a_provisional_fenced_close_waits_for_the_tool_opener() {
        let mut scan = CloseScan::default();
        let first = "```\n</think>";
        assert_eq!(scan.update(first, false, None), None);
        let second = "```\n</think>\n\n<｜DSML｜ calls>";
        assert_eq!(
            scan.update(second, false, None),
            Some(ReasoningClose { at: 4, len: 8 })
        );
    }

    #[test]
    fn the_scan_agrees_with_the_buffered_rule_at_every_marker_prefix() {
        for body in [
            "reasoning</think>\n\n<｜DSML｜ calls>",
            "```text\n</think>\n```\n</think>answer",
            "<think>日本語</think>\n\nanswer",
            "`</think>` and an unfinished </thi",
        ] {
            let mut scan = CloseScan::default();
            for end in 1..=body.len() {
                if !body.is_char_boundary(end) {
                    continue;
                }
                let prefix = &body[..end];
                if let Some(got) = scan.update(prefix, false, None) {
                    assert_eq!(
                        Some(got),
                        reasoning_close(prefix),
                        "prefix {end} of {body:?}"
                    );
                }
            }
            assert_eq!(
                scan.update(body, true, None),
                reasoning_close(body),
                "final {body:?}"
            );
        }
    }

    #[test]
    fn the_scan_and_the_buffered_rule_agree_on_a_random_stream() {
        // A deterministic sweep over the alphabet that builds markers and
        // fences: every prefix the scan answers must equal the buffered rule,
        // and the final answer must latch. This is the regression for the
        // overlapping-fence parity bug.
        const ALPHABET: [&str; 11] = ["`", "<", "/", "t", "h", "i", "n", "k", ">", "\n", "x"];
        let mut seed = 0x1234_5678u64;
        for _ in 0..2_000 {
            let mut text = String::new();
            let len = 1 + (seed % 24) as usize;
            for _ in 0..len {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                text.push_str(ALPHABET[(seed as usize) % ALPHABET.len()]);
            }
            let want = reasoning_close(&text);
            let mut scan = CloseScan::default();
            for end in 1..=text.len() {
                if !text.is_char_boundary(end) {
                    continue;
                }
                if let Some(got) = scan.update(&text[..end], false, None) {
                    assert_eq!(
                        Some(got),
                        reasoning_close(&text[..end]),
                        "prefix {end} of {text:?}"
                    );
                }
            }
            assert_eq!(scan.update(&text, true, None), want, "{text:?}");
        }
    }

    #[test]
    fn a_plain_marker_spelled_by_tokens_is_text() {
        // The text has the marker, but no added token starts at its offset.
        let mut scan = CloseScan::default();
        let text = "a </think> b";
        assert_eq!(scan.update(text, true, Some(&[])), None);
        let mut scan = CloseScan::default();
        assert_eq!(
            scan.update(text, true, Some(&[2])),
            Some(ReasoningClose { at: 2, len: 8 })
        );
    }
}
