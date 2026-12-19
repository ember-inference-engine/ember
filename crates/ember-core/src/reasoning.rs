//! Where a thinking preamble ends in visible generated text.
//!
//! The rule is one function, [`reasoning_close`], so the buffered reply, the
//! two streaming projections and the offline bundle replay cannot disagree
//! about the boundary.
//!
//! # What the stream can tell us
//!
//! The V4.1 checkpoint tokenizer (`static/tokenizers/v41/tokenizer.json`,
//! sha256 `81f64d12…`) carries `</think>` as added token **128822**,
//! `special = false`, exactly like the frame marker `｜DSML｜` (128825) and
//! `<think>` (128821). `decode_visible` keeps it, so the text contains it.
//! The same spelling inside a backtick quote is still token 128822: the
//! encoder matches the added token wherever it appears, so the token kind
//! alone cannot tell a quoted close from the real one. A marker spelled by
//! ordinary BPE tokens is text, not control syntax (the same provenance rule
//! the frame parser applies), so when a caller has the ids it can reject that
//! spelling; that is the only fact the token stream adds.
//!
//! # The rule
//!
//! Reasoning ends at the **first** close marker that is not an exact
//! single-backtick inline citation:
//!
//! - a marker wrapped in single backticks (`` `</think>` ``, with neither a
//!   second leading backtick nor a second trailing backtick) is a citation
//!   (bundle 15 in `#1147`);
//! - triple-backtick code fences do **not** suppress a close marker: coding
//!   models routinely mention inline fences (`` ```go ``) or leave a scratchpad
//!   fence open inside `<think>` and then open/close code blocks in the answer
//!   (`#2008`), so parity across ```` ``` ```` would pair the thinking scratchpad
//!   with the answer's code fence and discard the model's real `</think>` token.
//!   An answer starting directly with a code fence after inline code in thinking
//!   (`` `file.rs`</think>```rust ``) is likewise a real close because the
//!   trailing backtick run has length `>= 2`, not a single closing backtick.
//!
//! "First", not "last": the last close in the text can be a prose citation
//! *after* the real close (bundle 4 writes three, the first one real), and
//! moving the boundary there would publish half the answer as reasoning. The
//! old replay used `rfind`; on the builder's 25 bundles it is the same place
//! as this rule, and the rule also agrees on prose answers.
//!
//! # Streaming
//!
//! The scan is append-only and latches its first answer, so a published
//! reasoning delta can never be retracted. The only hold is an inline
//! backtick-preceded marker (`` `</think> `` or `` `</think>` ``), which waits
//! at most two bytes (or finalisation) to distinguish `` `</think>` `` from
//! `` `</think>answer `` or `` `file`</think>```lang ``.

/// The close markers that live in the visible text. Gemma's channel markers
/// are special tokens instead; `split_answer` handles those from the ids.
pub const CLOSE_MARKERS: [&str; 2] = ["</think>", "<｜end▁of▁thinking｜>"];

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
    /// The marker is preceded by a single backtick; up to two following bytes
    /// decide whether it is an exact single-backtick citation (`` `</think>` ``)
    /// or a real close (such as `` stray `</think>answer `` or
    /// `` `file.rs`</think>```rust ``).
    Backtick(ReasoningClose),
}

/// The append-only close scanner shared by every serving projection.
///
/// `update` accepts a growing prefix and returns the same answer the buffered
/// [`reasoning_close`] would return for that prefix, latched once found.
#[derive(Default, Clone, Debug)]
pub struct CloseScan {
    /// Next possible close marker start.
    scanned: usize,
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
        loop {
            if let Some(pending) = self.pending {
                match self.settle(text, pending, finalizing) {
                    Settle::Quoted(next) => {
                        self.pending = None;
                        self.scanned = next;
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
            if added.is_some_and(|offsets| offsets.binary_search(&close.at).is_err()) {
                // A close spelled by ordinary tokens is text, not control
                // syntax. Keep looking; a real added-token close may follow.
                continue;
            }
            let bytes = text.as_bytes();
            let single_leading_backtick = close.at > 0
                && bytes[close.at - 1] == b'`'
                && (close.at == 1 || bytes[close.at - 2] != b'`');
            if single_leading_backtick {
                self.pending = Some(Pending::Backtick(close));
            } else {
                self.result = Some(close);
                return Some(close);
            }
        }
    }

    /// The accepted close, if the scan has one.
    #[must_use]
    pub fn result(&self) -> Option<ReasoningClose> {
        self.result
    }

    /// Byte offset of a provisional close waiting for its deciding byte(s),
    /// or `None` when settled or idle.
    #[must_use]
    pub fn pending_at(&self) -> Option<usize> {
        match self.pending {
            Some(Pending::Backtick(close)) if self.result.is_none() => Some(close.at),
            _ => None,
        }
    }

    /// Whether a candidate close is waiting for the byte(s) that decide it.
    /// A streaming projection that is holding has not named a boundary yet;
    /// the next publication or finalisation resolves it.
    #[must_use]
    pub fn holding(&self) -> bool {
        self.pending.is_some() && self.result.is_none()
    }

    fn next_marker(&mut self, text: &str) -> Option<ReasoningClose> {
        // Both close spellings start with '<' and contain no other '<'.
        // Ordinary prose is ruled out once; revisit only a trailing spelling
        // that can still complete on a future publication.
        let from = self.scanned;
        for (rel, _) in text.get(from..)?.match_indices('<') {
            let at = from + rel;
            let tail = &text[at..];
            for marker in CLOSE_MARKERS {
                if tail.starts_with(marker) {
                    return Some(ReasoningClose {
                        at,
                        len: marker.len(),
                    });
                }
                if marker.starts_with(tail) {
                    self.scanned = at;
                    return None;
                }
            }
        }
        self.scanned = text.len();
        None
    }

    fn settle(&mut self, text: &str, pending: Pending, finalizing: bool) -> Settle {
        let Pending::Backtick(close) = pending;
        let bytes = text.as_bytes();
        match bytes.get(close.end()) {
            Some(&b'`') => match bytes.get(close.end() + 1) {
                // `foo`</think>```lang or `foo`</think>`` is not an exact
                // single-backtick citation; treat the marker as the real close.
                Some(&b'`') => Settle::Real(close),
                Some(_) => Settle::Quoted(close.end() + 1),
                None if finalizing => Settle::Quoted(close.end() + 1),
                None => Settle::Hold,
            },
            Some(_) => Settle::Real(close),
            None if finalizing => Settle::Real(close),
            None => Settle::Hold,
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

/// Incremental UTF-8 lossy byte-length tracker matching `decode_visible`'s
/// `String::from_utf8_lossy` layout.
///
/// On the common valid-UTF-8 path (`pending` empty and `visible_plain_utf8`
/// hits), advancing is one integer addition with zero allocation. If an invalid
/// UTF-8 byte sequence precedes a close marker, the emitted `U+FFFD` expansion
/// is accounted for so added-token byte offsets still match `decode_visible`.
#[derive(Default, Clone, Debug)]
pub struct VisibleByteOffset {
    out_len: usize,
    pending: Vec<u8>,
}

impl VisibleByteOffset {
    /// Byte offset where the next valid UTF-8 starter (such as `<` in a close
    /// marker) will land in `decode_visible`.
    #[must_use]
    pub fn offset_before_valid_starter(&self) -> Option<usize> {
        if self.pending.is_empty() {
            Some(self.out_len)
        } else {
            self.out_len.checked_add('\u{FFFD}'.len_utf8())
        }
    }

    /// Byte length of already-confirmed UTF-8 bytes (excluding any incomplete
    /// trailing UTF-8 prefix still waiting in `pending`).
    #[must_use]
    pub fn confirmed_len(&self) -> usize {
        self.out_len
    }

    /// Total byte length after finalizing any incomplete trailing UTF-8 prefix
    /// as one `U+FFFD`, matching `decode_visible(ids).len()`.
    #[must_use]
    pub fn finalized_len(&self) -> Option<usize> {
        self.offset_before_valid_starter()
    }

    /// Advance by one token id. Special tokens are skipped, matching
    /// `decode_visible`. Returns `None` if `id` is unknown or length overflows.
    pub fn push_token(&mut self, tokenizer: &crate::tokenizer::Tokenizer, id: u32) -> Option<()> {
        if tokenizer.is_special(id) {
            return Some(());
        }
        if let Some(valid) = tokenizer.visible_plain_utf8(id) {
            if !self.pending.is_empty() {
                self.out_len = self.out_len.checked_add('\u{FFFD}'.len_utf8())?;
                self.pending.clear();
            }
            self.out_len = self.out_len.checked_add(valid.len())?;
            return Some(());
        }
        let bytes = tokenizer.token_bytes_slice(id)?;
        if self.pending.is_empty() && std::str::from_utf8(bytes).is_ok() {
            self.out_len = self.out_len.checked_add(bytes.len())?;
            return Some(());
        }
        self.pending.extend_from_slice(bytes);
        let mut cursor = 0usize;
        while cursor < self.pending.len() {
            match std::str::from_utf8(&self.pending[cursor..]) {
                Ok(valid) => {
                    self.out_len = self.out_len.checked_add(valid.len())?;
                    cursor = self.pending.len();
                }
                Err(err) => {
                    let valid = err.valid_up_to();
                    self.out_len = self.out_len.checked_add(valid)?;
                    cursor += valid;
                    match err.error_len() {
                        Some(bad_len) => {
                            self.out_len = self.out_len.checked_add('\u{FFFD}'.len_utf8())?;
                            cursor += bad_len;
                        }
                        None => break,
                    }
                }
            }
        }
        if cursor > 0 {
            self.pending.drain(..cursor);
        }
        Some(())
    }

    /// Reset to empty without freeing `pending` capacity.
    pub fn clear(&mut self) {
        self.out_len = 0;
        self.pending.clear();
    }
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
    let mut cursor = VisibleByteOffset::default();
    for &id in ids {
        if tokenizer.is_special(id) {
            continue;
        }
        if tokenizer.is_close_marker_token(id) {
            out.push(cursor.offset_before_valid_starter()?);
        }
        cursor.push_token(tokenizer, id)?;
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
        assert_eq!(close_at("only `</think>`"), None);
        // A backtick before the marker without a closing backtick is not a
        // citation; the marker stands.
        assert_eq!(close_at("stray `</think>answer"), Some((7, 8)));
        // Inline code ending in a backtick directly before the real close,
        // followed immediately by a fenced code block in the answer
        // (`file.rs`</think>```rust), is a real close, not a citation.
        let fenced_answer = "edit `lib.rs`</think>```rust\nfn f() {}\n```";
        assert_eq!(
            close_at(fenced_answer),
            Some((fenced_answer.find("</think>").unwrap(), 8))
        );
    }

    #[test]
    fn code_fences_in_reasoning_do_not_suppress_the_real_close() {
        // Inline triple-backtick mention in reasoning + fenced answer
        // (aider go/book-store shape, #2008).
        let inline_fence = "Opening fence ```go. SEARCH exact. Good.</think>```go\n<<<<<<< SEARCH\nfoo\n=======\nbar\n>>>>>>> REPLACE\n```";
        assert_eq!(
            close_at(inline_fence),
            Some((inline_fence.find("</think>").unwrap(), 8))
        );

        // Unclosed scratchpad code fence in reasoning + fenced answer
        // (aider java/wordy & rust/nucleotide-codons shape, #2008).
        let unclosed_fence =
            "draft:\n```java\nclass A {}\nLet's produce.</think>```java\nclass A { int x; }\n```";
        assert_eq!(
            close_at(unclosed_fence),
            Some((unclosed_fence.find("</think>").unwrap(), 8))
        );

        // Bundle 23: an unclosed fence before `</think>` and a native tool
        // opener settles immediately at `</think>` with no hold.
        let bundle_23 = "example:\n```\n<｜DSML｜tool_calls>\n</think>\n\n<｜DSML｜ calls>";
        let close = bundle_23.find("</think>").unwrap();
        let mut scan = CloseScan::default();
        assert_eq!(
            scan.update(&bundle_23[..close + 8], false, None),
            Some(ReasoningClose { at: close, len: 8 })
        );
        assert!(!scan.holding());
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
        for text in [
            "thought `</think>` then ```\nfoo\n```\n done</think>answer",
            "edit `lib.rs`</think>```rust\nfn main() {}\n```",
            "Opening fence ```go. Good.</think>```go\ncode\n```",
            "only `</think>`",
        ] {
            let want = reasoning_close(text);
            let mut scan = CloseScan::default();
            for end in 1..=text.len() {
                if !text.is_char_boundary(end) {
                    continue;
                }
                let got = scan.update(&text[..end], false, None);
                if let Some(got) = got {
                    assert_eq!(Some(got), want, "prefix {end} of {text:?}");
                }
            }
            assert_eq!(scan.update(text, true, None), want, "final {text:?}");
        }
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
    fn multi_backtick_runs_do_not_quote_a_close_marker() {
        // A marker preceded by >=2 backticks is never an exact single-backtick
        // citation, so it resolves immediately at the marker across every cut.
        for text in ["````</think>x```", "``````</think>``````", "```</think>```"] {
            let want = Some(ReasoningClose {
                at: text.find("</think>").unwrap(),
                len: 8,
            });
            let mut scan = CloseScan::default();
            for end in 1..=text.len() {
                if !text.is_char_boundary(end) {
                    continue;
                }
                let got = scan.update(&text[..end], false, None);
                if let Some(got) = got {
                    assert_eq!(Some(got), want, "prefix {end} of {text:?}");
                }
            }
            assert_eq!(scan.update(text, true, None), want, "{text:?}");
        }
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
    fn pending_at_tracks_the_provisional_backtick_hold() {
        let mut scan = CloseScan::default();
        assert_eq!(scan.pending_at(), None);
        let at = "thought `".len();
        assert_eq!(scan.update("thought `</think>", false, None), None);
        assert_eq!(scan.pending_at(), Some(at));
        assert_eq!(scan.update("thought `</think>`", false, None), None);
        assert_eq!(scan.pending_at(), Some(at));
        // A second trailing backtick settles immediately as the real close.
        assert_eq!(
            scan.update("thought `</think>``", false, None),
            Some(ReasoningClose { at, len: 8 })
        );
        assert_eq!(scan.pending_at(), None);
    }

    #[test]
    fn added_close_offsets_survives_lossy_utf8_prefixes() {
        // Token 0 is lone byte 0xC3 (invalid before ASCII `<`), token 1 is
        // 0xA9 (completing `é` when following 0xC3), token 2 is 0xFF (invalid),
        // token 3 is `</think>` (added, special = false).
        let tok = crate::tokenizer::Tokenizer::from_json(
            br#"{
              "version": "1.0",
              "added_tokens": [
                {"id": 3, "content": "</think>", "special": false},
                {"id": 4, "content": "<hidden>", "special": true}
              ],
              "model": {
                "type": "BPE",
                "vocab": {"\u00c3": 0, "\u00a9": 1, "\u00ff": 2, "a": 5},
                "merges": [],
                "byte_fallback": true
              },
              "normalizer": {"pattern": {"String": " "}, "content": "\u2581"}
            }"#,
        )
        .expect("tokenizer");
        for ids in [
            vec![0, 3, 5],       // lone 0xC3 -> U+FFFD (3 bytes) before </think>
            vec![0, 1, 3, 5],    // split valid `é` (2 bytes) before </think>
            vec![2, 4, 5, 3, 5], // invalid 0xFF + special + `a` before </think>
            vec![0, 2, 0, 3],    // multiple invalid bytes before </think>
        ] {
            let visible = tok.decode_visible(&ids).expect("decode_visible");
            let want = visible.find("</think>").expect("close in visible");
            let offsets = added_close_offsets(&tok, &ids).expect("offsets");
            assert_eq!(offsets, vec![want], "ids={ids:?} visible={visible:?}");
            assert_eq!(
                reasoning_close_with_tokens(&visible, Some(&offsets)),
                Some(ReasoningClose { at: want, len: 8 }),
                "ids={ids:?}"
            );
        }
    }

    #[test]
    fn the_scan_agrees_with_the_buffered_rule_on_every_skeleton_prefix() {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/tool_frame_skeletons.txt");
        let text = std::fs::read_to_string(path).expect("skeletons");
        let mut bodies = Vec::new();
        let mut body = String::new();
        for line in text.lines() {
            if line.starts_with("### ") {
                if !body.is_empty() {
                    bodies.push(std::mem::take(&mut body));
                }
            } else if !body.is_empty() || line.is_empty() {
                body.push_str(line);
                body.push('\n');
            }
        }
        bodies.push(body);
        for body in bodies {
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
                scan.update(&body, true, None),
                reasoning_close(&body),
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
    fn only_a_live_partial_close_is_revisited() {
        let prefix = "é <<other> </think> blah <｜end▁of";
        let plain = prefix.find("</think>").unwrap();
        let partial = prefix.rfind('<').unwrap();
        let mut scan = CloseScan::default();
        assert_eq!(scan.update(prefix, false, Some(&[])), None);

        // An offset arriving late cannot promote the already rejected plain
        // marker. It can still promote the one completing on this update.
        let text = format!("{prefix}▁thinking｜> answer");
        assert_eq!(
            scan.update(&text, false, Some(&[plain, partial])),
            Some(ReasoningClose {
                at: partial,
                len: CLOSE_MARKERS[1].len(),
            })
        );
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
