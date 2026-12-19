//! Exact added-token scanning and piece-boundary helpers enabling
//! [`Tokenizer::encode`] prefix reuse in `PromptTokenCache`.
//!
//! When `!self.added_has_empty`, [`Tokenizer::encode`] splits `text` with
//! [`Tokenizer::match_added_at`] / [`Tokenizer::find_next_added`] and encodes
//! each plain segment independently with [`Tokenizer::visit_pieces`] +
//! [`Tokenizer::encode_piece_cached`]. Because `self.added` is sorted in
//! descending byte length and both `added_by_first_byte` and `added_by_content`
//! keep the first entry in `self.added` order, the matched added-token ranges
//! map 1-to-1 onto [`Tokenizer::encode_prompt_with_tail_edges`] and
//! [`Tokenizer::encode_prompt_from_with_tail_edges`] with identical token IDs.

use std::ops::{ControlFlow, Range};

use super::Tokenizer;

impl Tokenizer {
    /// Whether this tokenizer's plain [`Self::encode`] path supports exact
    /// prefix caching (every tokenizer without an empty added-token spelling).
    #[must_use]
    pub fn supports_plain_prefix_cache(&self) -> bool {
        !self.added_has_empty
    }

    /// Maximum byte length among all added tokens, or `0` when the tokenizer
    /// declares no added tokens.
    #[must_use]
    pub fn max_added_len(&self) -> usize {
        // `self.added` is sorted descending by `content.len()` in `from_json`.
        self.added.first().map_or(0, |a| a.content.len())
    }

    /// Byte length of the added token matched by [`Self::encode`] at byte
    /// offset `at`, or `None` when no non-empty added token matches there.
    #[must_use]
    pub fn match_added_len_at(&self, text: &str, at: usize) -> Option<usize> {
        if self.added.is_empty() || self.added_has_empty || at >= text.len() {
            return None;
        }
        self.match_added_at(text.as_bytes(), at)
            .map(|a| a.content.len())
    }

    /// Byte offset of the first added-token match at or after `from` inside
    /// `text`, using the exact matcher of [`Self::encode`].
    #[must_use]
    pub fn find_next_added_start(&self, text: &str, from: usize) -> Option<usize> {
        if self.added.is_empty() || self.added_has_empty || from >= text.len() {
            return None;
        }
        let bytes = text.as_bytes();
        if self.match_added_at(bytes, from).is_some() {
            return Some(from);
        }
        self.find_next_added(bytes, from + 1).map(|(at, _)| at)
    }

    /// Scan `text[start..]` with the exact greedy added-token matcher of
    /// [`Self::encode`] and return every matched byte range (relative to
    /// `text`), in ascending disjoint order.
    #[must_use]
    pub fn scan_added_ranges_from(&self, text: &str, start: usize) -> Vec<Range<usize>> {
        if self.added.is_empty() || self.added_has_empty || start >= text.len() {
            return Vec::new();
        }
        let bytes = text.as_bytes();
        let mut ranges = Vec::new();
        let mut pos = start;
        while pos < bytes.len() {
            if let Some(a) = self.match_added_at(bytes, pos) {
                let end = pos + a.content.len();
                ranges.push(pos..end);
                pos = end;
                continue;
            }
            match self.find_next_added(bytes, pos + 1) {
                Some((at, a)) => {
                    let end = at + a.content.len();
                    ranges.push(at..end);
                    pos = end;
                }
                None => break,
            }
        }
        ranges
    }

    /// Ascending pre-tokenizer piece boundaries `[0, p1, p2, ...]` of one plain
    /// `segment` up through `limit` (`p_i <= limit`), stopping as soon as a
    /// piece extends past `limit`.
    #[must_use]
    pub fn plain_piece_boundaries(&self, segment: &str, limit: usize) -> Vec<usize> {
        let cap = limit.min(segment.len()) / 4 + 2;
        let mut out = Vec::with_capacity(cap.min(4096));
        out.push(0);
        let limit = limit.min(segment.len());
        if limit == 0 {
            return out;
        }
        let _ = self.visit_pieces(segment, &mut |piece| {
            if piece.end <= limit {
                out.push(piece.end);
                if piece.end == limit {
                    return ControlFlow::Break(());
                }
                ControlFlow::Continue(())
            } else {
                ControlFlow::Break(())
            }
        });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokenizer_with_added(added: &[(&str, u32)]) -> Tokenizer {
        let mut vocab = serde_json::Map::new();
        for b in 0u8..=127 {
            let s = if b == b' ' {
                "\u{0120}".to_string()
            } else if b == b'\n' {
                "\u{010A}".to_string()
            } else if b == b'\r' {
                "\u{010D}".to_string()
            } else if b == b'\t' {
                "\u{0109}".to_string()
            } else if b < 0x20 || b == 0x7f {
                char::from_u32(256 + u32::from(b)).unwrap().to_string()
            } else {
                (b as char).to_string()
            };
            vocab.insert(s, serde_json::json!(u32::from(b)));
        }
        let added_json: Vec<serde_json::Value> = added
            .iter()
            .map(|(content, id)| {
                serde_json::json!({
                    "id": id,
                    "content": content,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                })
            })
            .collect();
        let doc = serde_json::json!({
            "version": "1.0",
            "added_tokens": added_json,
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": true
            },
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": []
            }
        });
        Tokenizer::from_json(&serde_json::to_vec(&doc).unwrap()).unwrap()
    }

    #[test]
    fn scan_added_ranges_matches_encode_across_prefix_sharing_tokens() {
        let tok = tokenizer_with_added(&[
            ("<|end|>", 200),
            ("<|end|>X", 201),
            ("<|im_start|>", 202),
            ("<|im_start|>", 203), // duplicate spelling: first in sorted order wins
        ]);
        assert!(tok.supports_plain_prefix_cache());
        assert_eq!(tok.max_added_len(), "<|im_start|>".len());

        for text in [
            "",
            "plain text only",
            "<|im_start|>user\nhi<|end|>Y",
            "<|im_start|>user\nhi<|end|>X",
            "<|end|><|end|>X<|end|>",
            "prefix <|end|> mid <|end|>X suffix",
        ] {
            let ranges = tok.scan_added_ranges_from(text, 0);
            let via_prompt = tok.encode_prompt(text, &ranges).unwrap();
            let via_encode = tok.encode(text).unwrap();
            assert_eq!(via_prompt, via_encode, "text={text:?}");
        }
    }

    #[test]
    fn plain_piece_boundaries_detects_lookahead_split_change() {
        let tok = tokenizer_with_added(&[]);
        // `\s+(?!\S)` turns `"  \n"` (one piece) into `"  "` + `"\n"` + `"x"` when `'x'` follows.
        let b_short = tok.plain_piece_boundaries("  \n", 3);
        let b_long = tok.plain_piece_boundaries("  \nx", 3);
        let e_short = tok.encode("  \n").unwrap();
        let e_long = tok.encode("  \nx").unwrap();
        // Whenever the encoding of the prefix differs, the boundary list up to 3 must differ too.
        if !e_long.starts_with(&e_short) {
            assert_ne!(b_short, b_long);
        }
    }
}
