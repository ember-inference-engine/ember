//! The package's tokenizer: byte-level BPE with a GPT-4 style pre-tokenizer.
//!
//! The package ships two blobs in `Info` (payload-relative, like every other
//! offset in the manifest):
//!
//! | blob | size | contents |
//! |---|---|---|
//! | `chat_template` | 8,952 B | the raw Jinja template |
//! | `tokenizer` | 12,809,320 B | a complete HuggingFace `tokenizer.json` |
//!
//! The tokenizer blob is **valid JSON as stored** — `{"version": "1.0", ...}`,
//! no chat-template key — and its `offset + size` lands exactly on the end of
//! `flare.payload`, which is a useful check that the blob is not truncated.
//! It carries 248,044 vocabulary entries, 247,587 merges and 33 added tokens.
//!
//! Encoding is the standard pipeline: split on added tokens (they are matched
//! in the raw text), pre-tokenize the remainder with the file's own splits,
//! byte-level encode each piece, then merge by rank.
//!
//! The pre-tokenizer is the file's `Sequence` of `Isolated` splits, applied in
//! order: each split runs on every piece the previous one produced, so a later
//! pattern never sees across an earlier piece's edge. The published word
//! pattern ends `...|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+`. The `regex` crate has no
//! lookahead, so `\\s+(?!\\S)` is compiled as `\\s+` and its backtrack is done
//! by hand: a whitespace run followed by more text in its piece leaves its
//! last character to the next piece (`"  log"` is `" "`, `" log"`).
//! Dropping the lookahead instead tokenized every indented line differently
//! from the publisher (#998 c47852: +33 prompt tokens on a first agent turn).

mod decoded_table;
mod direct_vocab;
mod fast_json;
mod fast_pretok;
mod merge_rules;
mod piece_cache;
mod plain_edges;
mod simd;
mod worker_pool;
use self::decoded_table::DecodedTable;
use self::direct_vocab::{DirectVocab, VerifiedDirectPart};
use self::fast_json::{build_arena_str_map_indexed, try_parse_fast_json, FAST_JSON_MIN_BYTES};
use self::fast_pretok::{find_byte, find_byte2, FastPretok};
#[cfg(test)]
use self::fast_pretok::{
    is_deepseek_safe_cut, is_deepseek_v41_splits, is_gpt4_safe_cut, is_safe_non_num_non_cjk,
    upunct_len, visit_deepseek_ascii_pieces, visit_gpt4_ascii_pieces, DEEPSEEK_V41_SPLIT_0,
    DEEPSEEK_V41_SPLIT_1, DEEPSEEK_V41_SPLIT_2_ESCAPED, DEEPSEEK_V41_SPLIT_2_LITERAL,
};
#[cfg(test)]
use self::merge_rules::merge_by_rank_heap;
use self::merge_rules::{build_merge_rules, merge_by_rank, BuiltMerges, MergeRules, ParsedMerges};
use self::piece_cache::{next_tokenizer_uid, tl_get_or_encode, PieceCache, INLINE_PIECE_MAX_BYTES};

use crate::{Error, Result};
use regex::Regex;
use serde::Deserialize;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::ops::{ControlFlow, Range};
use std::sync::OnceLock;

const BYTE_LEVEL_PATTERN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+"
);

/// Find up to `parts - 1` provably exact piece cut offsets inside `segment`
/// under DeepSeek V4.1's three-split regex.
#[cfg(test)]
fn deepseek_safe_chunk_cuts(segment: &str, parts: usize) -> Vec<usize> {
    FastPretok::DeepSeekV41.safe_chunk_cuts(segment, parts)
}

/// One `Isolated` split of the pre-tokenizer: every match is a piece, and so is
/// every unmatched span between matches.
struct Split {
    regex: Regex,
    /// The declared pattern had `\s+(?!\S)`, compiled here as `\s+`;
    /// [`lookahead_give_back`] restores the backtrack.
    space_lookahead: bool,
}

impl Split {
    fn new(source: &str) -> Result<Self> {
        const LOOKAHEAD: &str = r"\s+(?!\S)";
        let regex = Regex::new(&source.replace(LOOKAHEAD, r"\s+"))
            .map_err(|e| Error::Container(format!("pre-tokenizer regex does not compile: {e}")))?;
        Ok(Split {
            regex,
            space_lookahead: source.contains(LOOKAHEAD),
        })
    }
}

/// The bytes `\s+(?!\S)` backtracks off a whitespace match that more text
/// follows: the run's last character, when the run is at least two characters.
///
/// A whitespace-only match ending in `\r` or `\n` is the earlier
/// `\s*[\r\n]+` alternative, which has no lookahead, so it keeps its span. A
/// one-character run fails the lookahead and falls through to the final
/// `\s+`, which matches it whole.
fn lookahead_give_back(matched: &str) -> Option<usize> {
    let mut chars = matched.chars();
    let last = chars.next_back()?;
    let mut rest = chars.peekable();
    (last != '\r'
        && last != '\n'
        && last.is_whitespace()
        && rest.peek().is_some()
        && rest.all(char::is_whitespace))
    .then(|| last.len_utf8())
}

/// Visit the pieces `splits` cut `text` into, in order and covering every byte,
/// as ranges offset by `base`. Each split runs on every piece of the one before.
fn visit_split_pieces<B>(
    splits: &[Split],
    text: &str,
    base: usize,
    f: &mut impl FnMut(Range<usize>) -> ControlFlow<B>,
) -> ControlFlow<B> {
    let Some((split, rest)) = splits.split_first() else {
        return f(base..base + text.len());
    };
    let mut last = 0;
    let mut at = 0;
    while at < text.len() {
        let Some(m) = split.regex.find_at(text, at) else {
            break;
        };
        if m.is_empty() {
            // An empty match is no piece; step past one character.
            at = m.end() + text[m.end()..].chars().next().map_or(1, char::len_utf8);
            continue;
        }
        let mut end = m.end();
        if split.space_lookahead && end < text.len() {
            if let Some(back) = lookahead_give_back(m.as_str()) {
                end -= back;
            }
        }
        if m.start() > last {
            visit_split_pieces(rest, &text[last..m.start()], base + last, f)?;
        }
        visit_split_pieces(rest, &text[m.start()..end], base + m.start(), f)?;
        last = end;
        at = end;
    }
    if last < text.len() {
        visit_split_pieces(rest, &text[last..], base + last, f)?;
    }
    ControlFlow::Continue(())
}

#[derive(Deserialize)]
struct Json {
    #[serde(default)]
    added_tokens: Vec<AddedJson>,
    model: Model,
    #[serde(default)]
    pre_tokenizer: Option<serde_json::Value>,
    #[serde(default)]
    normalizer: Option<serde_json::Value>,
}

/// Length sentinel in [`ArenaStrMap::entries`] marking an earlier occurrence of
/// a duplicate key that was overwritten by a later entry.
const SUPERSEDED_LEN: u32 = u32::MAX;

#[derive(Deserialize)]
struct AddedJson {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

/// Avalanche finalizer (SplitMix64) so low bucket bits and high tag bits are
/// uniformly distributed even for short UTF-8 tokens with shared prefixes/suffixes.
#[inline(always)]
fn avalanche_hash(bytes: &[u8]) -> u64 {
    let mut h = fx_hash_bytes(bytes) ^ (bytes.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h
}

/// Flat open-addressed `str -> u32` table backed by a single contiguous `String`
/// arena. Each bucket packs `(tag32 << 32) | entry_slot` (`0` = empty) so probe
/// collisions reject inside the bucket word without touching `entries` or `arena`.
#[derive(Default)]
struct ArenaStrMap {
    arena: String,
    /// `(offset, len, value)` for each entry (`len == SUPERSEDED_LEN` if overwritten).
    entries: Vec<(u32, u32, u32)>,
    /// Number of live (non-superseded) distinct keys.
    distinct_len: usize,
    /// Packed `(tag32 << 32) | entry_slot_1based` (`0` = empty bucket).
    buckets: Vec<u64>,
    mask: usize,
}

impl ArenaStrMap {
    #[inline]
    fn len(&self) -> usize {
        self.distinct_len
    }

    #[inline]
    fn key_at(&self, off: u32, len: u32) -> &str {
        let start = off as usize;
        &self.arena[start..start + len as usize]
    }

    fn grow(&mut self) {
        let new_cap = self.buckets.len().saturating_mul(2).max(64);
        let mut new_buckets = vec![0u64; new_cap];
        let new_mask = new_cap - 1;
        for (i, &(off, len, _)) in self.entries.iter().enumerate() {
            if len == SUPERSEDED_LEN {
                continue;
            }
            let key = self.key_at(off, len);
            let h = avalanche_hash(key.as_bytes());
            let tag = h & 0xffff_ffff_0000_0000;
            let mut idx = (h as usize) & new_mask;
            while new_buckets[idx] != 0 {
                idx = (idx + 1) & new_mask;
            }
            new_buckets[idx] = tag | ((i + 1) as u64);
        }
        self.buckets = new_buckets;
        self.mask = new_mask;
    }

    /// Commit a key already appended at `self.arena[start..start + len]`.
    /// On duplicate key, overwrites the existing value in place and truncates
    /// the duplicate copy from the tail of `self.arena`.
    fn insert_tail(
        &mut self,
        start: u32,
        len: u32,
        value: u32,
    ) -> std::result::Result<(), &'static str> {
        if len == SUPERSEDED_LEN {
            return Err("tokenizer symbol length exceeds u32");
        }
        if (self.distinct_len + 1) * 2 >= self.buckets.len() {
            self.grow();
        }
        let s = start as usize;
        let l = len as usize;
        let key_bytes = &self.arena.as_bytes()[s..s + l];
        let h = avalanche_hash(key_bytes);
        let tag = h & 0xffff_ffff_0000_0000;
        let mut idx = (h as usize) & self.mask;
        loop {
            let bucket = self.buckets[idx];
            if bucket == 0 {
                let entry_slot = u32::try_from(self.entries.len() + 1)
                    .map_err(|_| "tokenizer symbol map exceeds u32")?;
                self.entries.push((start, len, value));
                self.distinct_len += 1;
                self.buckets[idx] = tag | u64::from(entry_slot);
                return Ok(());
            }
            if (bucket & 0xffff_ffff_0000_0000) == tag {
                let slot = (bucket & 0xffff_ffff) as usize;
                let entry = &mut self.entries[slot - 1];
                if entry.1 == len {
                    let es = entry.0 as usize;
                    if &self.arena.as_bytes()[es..es + l] == key_bytes {
                        entry.2 = value;
                        self.arena.truncate(s);
                        return Ok(());
                    }
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }

    fn insert(&mut self, key: &str, value: u32) -> std::result::Result<(), &'static str> {
        let start =
            u32::try_from(self.arena.len()).map_err(|_| "tokenizer symbol arena exceeds u32")?;
        let len = u32::try_from(key.len()).map_err(|_| "tokenizer symbol length exceeds u32")?;
        self.arena.push_str(key);
        self.insert_tail(start, len, value)
    }

    #[inline]
    fn get_slot_bytes(&self, key_bytes: &[u8]) -> Option<usize> {
        if self.buckets.is_empty() {
            return None;
        }
        let len = key_bytes.len();
        let h = avalanche_hash(key_bytes);
        let tag = h & 0xffff_ffff_0000_0000;
        let mut idx = (h as usize) & self.mask;
        loop {
            let bucket = self.buckets[idx];
            if bucket == 0 {
                return None;
            }
            if (bucket & 0xffff_ffff_0000_0000) == tag {
                let slot = ((bucket & 0xffff_ffff) as usize) - 1;
                let &(off, elen, _) = &self.entries[slot];
                if elen as usize == len {
                    let start = off as usize;
                    if &self.arena.as_bytes()[start..start + len] == key_bytes {
                        return Some(slot);
                    }
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    fn get_slot(&self, key: &str) -> Option<usize> {
        self.get_slot_bytes(key.as_bytes())
    }

    #[inline]
    fn get(&self, key: &str) -> Option<u32> {
        self.get_slot(key).map(|slot| self.entries[slot].2)
    }
}

/// Custom `serde::Deserialize` wrapper that streams JSON `model.vocab` maps
/// directly into an [`ArenaStrMap`] without allocating a heap `String` per key
/// or rehashing during parse.
struct VocabMap(ArenaStrMap);

impl<'de> Deserialize<'de> for VocabMap {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct ArenaStrSeed<'a>(&'a mut String);
        impl<'de> serde::de::DeserializeSeed<'de> for ArenaStrSeed<'_> {
            type Value = (u32, u32);
            fn deserialize<D: serde::Deserializer<'de>>(
                self,
                deserializer: D,
            ) -> std::result::Result<Self::Value, D::Error> {
                struct StrVisitor<'a>(&'a mut String);
                impl<'de> serde::de::Visitor<'de> for StrVisitor<'_> {
                    type Value = (u32, u32);
                    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                        f.write_str("a token string")
                    }
                    fn visit_str<E: serde::de::Error>(
                        self,
                        v: &str,
                    ) -> std::result::Result<Self::Value, E> {
                        let start = u32::try_from(self.0.len())
                            .map_err(|_| E::custom("tokenizer vocab arena exceeds u32"))?;
                        let len = u32::try_from(v.len())
                            .map_err(|_| E::custom("tokenizer token length exceeds u32"))?;
                        if len == SUPERSEDED_LEN {
                            return Err(E::custom("tokenizer token length exceeds u32"));
                        }
                        self.0.push_str(v);
                        Ok((start, len))
                    }
                    fn visit_string<E: serde::de::Error>(
                        self,
                        v: String,
                    ) -> std::result::Result<Self::Value, E> {
                        self.visit_str(&v)
                    }
                }
                deserializer.deserialize_str(StrVisitor(self.0))
            }
        }

        struct VocabVisitor;
        impl<'de> serde::de::Visitor<'de> for VocabVisitor {
            type Value = VocabMap;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a map of token strings to u32 ids")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let cap = map.size_hint().unwrap_or(1024);
                let mut arena = String::with_capacity(cap.saturating_mul(8));
                let mut entries = Vec::with_capacity(cap);
                while let Some((start, len)) = map.next_key_seed(ArenaStrSeed(&mut arena))? {
                    let id: u32 = map.next_value()?;
                    entries.push((start, len, id));
                }
                let out = build_arena_str_map_indexed(
                    arena,
                    entries,
                    None,
                    configured_tokenizer_threads(),
                )
                .map_err(serde::de::Error::custom)?;
                Ok(VocabMap(out))
            }
        }
        deserializer.deserialize_map(VocabVisitor)
    }
}

/// One parsed merge rule stored as byte spans inside [`MergeList::arena`].
enum MergeEntry {
    Pair {
        left_off: u32,
        left_len: u32,
        right_off: u32,
        right_len: u32,
    },
    /// Malformed merge rule text, deferred so [`Tokenizer::from_json`] reports
    /// the exact `"merge {rank} is not a pair: ..."` error at the same stage.
    Invalid(String),
}

/// Flat-arena merge table replacing `#[serde(untagged)] enum Merge`.
/// Streams both space-joined `"a b"` lines and `["a", "b"]` two-element arrays
/// without `serde::__private::de::Content` buffering or per-merge heap `String`s.
#[derive(Default)]
struct MergeList {
    arena: String,
    entries: Vec<MergeEntry>,
}

impl<'de> Deserialize<'de> for MergeList {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct ArenaElemSeed<'a>(&'a mut String);
        impl<'de> serde::de::DeserializeSeed<'de> for ArenaElemSeed<'_> {
            type Value = (u32, u32);
            fn deserialize<D: serde::Deserializer<'de>>(
                self,
                deserializer: D,
            ) -> std::result::Result<Self::Value, D::Error> {
                struct ElemVisitor<'a>(&'a mut String);
                impl<'de> serde::de::Visitor<'de> for ElemVisitor<'_> {
                    type Value = (u32, u32);
                    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                        f.write_str("a merge token string")
                    }
                    fn visit_str<E: serde::de::Error>(
                        self,
                        v: &str,
                    ) -> std::result::Result<Self::Value, E> {
                        let start = u32::try_from(self.0.len())
                            .map_err(|_| E::custom("tokenizer merge arena exceeds u32"))?;
                        let len = u32::try_from(v.len())
                            .map_err(|_| E::custom("tokenizer merge token length exceeds u32"))?;
                        self.0.push_str(v);
                        Ok((start, len))
                    }
                    fn visit_string<E: serde::de::Error>(
                        self,
                        v: String,
                    ) -> std::result::Result<Self::Value, E> {
                        self.visit_str(&v)
                    }
                }
                deserializer.deserialize_str(ElemVisitor(self.0))
            }
        }

        struct MergeSeed<'a>(&'a mut MergeList);
        impl<'de> serde::de::DeserializeSeed<'de> for MergeSeed<'_> {
            type Value = ();
            fn deserialize<D: serde::Deserializer<'de>>(
                self,
                deserializer: D,
            ) -> std::result::Result<Self::Value, D::Error> {
                struct MergeVisitor<'a>(&'a mut MergeList);
                impl<'de> serde::de::Visitor<'de> for MergeVisitor<'_> {
                    type Value = ();
                    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                        f.write_str("a space-joined merge string or 2-element [left, right] array")
                    }
                    fn visit_str<E: serde::de::Error>(
                        self,
                        line: &str,
                    ) -> std::result::Result<Self::Value, E> {
                        let owned;
                        let text = if line.as_bytes().contains(&0) {
                            owned = line.replace('\u{0000}', " ");
                            owned.as_str()
                        } else {
                            line
                        };
                        let mut parts = text.split(' ');
                        let (Some(a), Some(b), None) = (parts.next(), parts.next(), parts.next())
                        else {
                            self.0.entries.push(MergeEntry::Invalid(text.to_owned()));
                            return Ok(());
                        };
                        let left_off = u32::try_from(self.0.arena.len())
                            .map_err(|_| E::custom("tokenizer merge arena exceeds u32"))?;
                        let left_len = u32::try_from(a.len())
                            .map_err(|_| E::custom("tokenizer merge token length exceeds u32"))?;
                        self.0.arena.push_str(a);
                        let right_off = u32::try_from(self.0.arena.len())
                            .map_err(|_| E::custom("tokenizer merge arena exceeds u32"))?;
                        let right_len = u32::try_from(b.len())
                            .map_err(|_| E::custom("tokenizer merge token length exceeds u32"))?;
                        self.0.arena.push_str(b);
                        self.0.entries.push(MergeEntry::Pair {
                            left_off,
                            left_len,
                            right_off,
                            right_len,
                        });
                        Ok(())
                    }
                    fn visit_string<E: serde::de::Error>(
                        self,
                        line: String,
                    ) -> std::result::Result<Self::Value, E> {
                        self.visit_str(&line)
                    }
                    fn visit_seq<A: serde::de::SeqAccess<'de>>(
                        self,
                        mut seq: A,
                    ) -> std::result::Result<Self::Value, A::Error> {
                        let Some((left_off, left_len)) =
                            seq.next_element_seed(ArenaElemSeed(&mut self.0.arena))?
                        else {
                            return Err(serde::de::Error::invalid_length(
                                0,
                                &"a 2-element merge pair",
                            ));
                        };
                        let Some((right_off, right_len)) =
                            seq.next_element_seed(ArenaElemSeed(&mut self.0.arena))?
                        else {
                            return Err(serde::de::Error::invalid_length(
                                1,
                                &"a 2-element merge pair",
                            ));
                        };
                        if seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                            return Err(serde::de::Error::invalid_length(
                                3,
                                &"a 2-element merge pair",
                            ));
                        }
                        let a =
                            &self.0.arena[left_off as usize..left_off as usize + left_len as usize];
                        let b = &self.0.arena
                            [right_off as usize..right_off as usize + right_len as usize];
                        if a.contains(' ') || b.contains(' ') {
                            let bad = format!("{a} {b}");
                            self.0.arena.truncate(left_off as usize);
                            self.0.entries.push(MergeEntry::Invalid(bad));
                        } else {
                            self.0.entries.push(MergeEntry::Pair {
                                left_off,
                                left_len,
                                right_off,
                                right_len,
                            });
                        }
                        Ok(())
                    }
                }
                deserializer.deserialize_any(MergeVisitor(self.0))
            }
        }

        struct MergeListVisitor;
        impl<'de> serde::de::Visitor<'de> for MergeListVisitor {
            type Value = MergeList;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a sequence of BPE merge rules")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let cap = seq.size_hint().unwrap_or(1024);
                let mut list = MergeList {
                    arena: String::with_capacity(cap.saturating_mul(8)),
                    entries: Vec::with_capacity(cap),
                };
                while seq.next_element_seed(MergeSeed(&mut list))?.is_some() {}
                Ok(list)
            }
        }
        deserializer.deserialize_seq(MergeListVisitor)
    }
}

#[derive(Deserialize)]
struct Model {
    vocab: VocabMap,
    #[serde(default)]
    merges: MergeList,
    /// SentencePiece-style files carry `true` and spell unmerged bytes `<0xNN>`.
    #[serde(default)]
    byte_fallback: bool,
}

/// An added token: matched in raw text before pre-tokenization.
#[derive(Debug, Clone)]
pub struct AddedToken {
    pub content: String,
    pub id: u32,
    pub special: bool,
}

/// One decoded output piece and the vocabulary it came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedSegment {
    pub text: String,
    /// The piece is one added-vocabulary token, not plain BPE output.
    pub added: bool,
}

/// A whole rendered prompt and the token index at every cut.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptEncoding {
    /// The ids of the whole rendered prompt.
    pub ids: Vec<u32>,
    /// `(byte offset, token index)` at `0`, at each special-token range start
    /// and end, at each pre-tokenizer piece start and end, and at `text.len()`,
    /// ascending and duplicate-free.
    pub edges: Vec<(usize, usize)>,
}

/// One control-token byte range whose id the package's signed contract names.
///
/// The renderer marks the range; the contract supplies the id. For a
/// row-major image this is `FrontendSettings.image_placeholder_token`: the
/// live checkpoint spells id 129264 `<｜deepseek_image｜>` while the pinned
/// recipe spells the same id `<｜image｜>`, and both are valid packages. The
/// declared id is therefore authoritative, and the tokenizer's spelling is
/// only a cross-check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeclaredControl {
    pub range: std::ops::Range<usize>,
    pub id: u32,
}

/// The part of a rendered prompt at or after a prompt cut.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptSuffix {
    /// Ids for the pieces at or after the cut.
    pub ids: Vec<u32>,
    /// Absolute byte offsets with token indices that count only [`Self::ids`].
    pub edges: Vec<(usize, usize)>,
}

/// Record `(byte, tokens)`, keeping one entry per byte offset. Adjacent special
/// tokens share a byte offset, and so do an empty prompt's start and end; the
/// vector is a lookup table and must have one value per byte. When two edges
/// share a byte (an empty range that still emitted an added id), the later
/// token index wins, matching the encoder's old in-order recording.
fn push_edge(edges: &mut Vec<(usize, usize)>, byte: usize, tokens: usize) {
    if let Some(last) = edges.last_mut() {
        if last.0 == byte {
            last.1 = tokens;
            return;
        }
    }
    edges.push((byte, tokens));
}

/// Record `byte` in an ascending offset list, keeping one entry per offset.
fn push_offset(offsets: &mut Vec<usize>, byte: usize) {
    if offsets.last() != Some(&byte) {
        offsets.push(byte);
    }
}

/// A plain segment at least this large is split across scoped threads. A
/// smaller one stays on the calling thread: a thread's spawn and join cost
/// more than the merge loop it would share.
const PARALLEL_SEGMENT_BYTES: usize = 32 * 1024;

/// The most threads one segment uses. Four ranks tokenize one prompt at the
/// same time, so one rank taking every core would leave the others waiting.
const MAX_TOKENIZER_THREADS: usize = 8;

#[cfg(test)]
thread_local! {
    /// A test's fixed thread count, so the parallel and sequential paths can
    /// be compared without mutating the process environment.
    static TOKENIZER_THREADS: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// Host parallelism cached once so repeated prompt encodes avoid
/// `sched_getaffinity` syscalls while still respecting Linux cgroup v2 CPU
/// quotas and runtime `EMBER_TOKENIZER_THREADS` overrides.
fn host_parallelism() -> usize {
    static PARALLELISM: OnceLock<usize> = OnceLock::new();
    *PARALLELISM.get_or_init(|| {
        let avail = std::thread::available_parallelism()
            .map(|threads| threads.get())
            .unwrap_or(1);
        #[cfg(target_os = "linux")]
        if let Ok(raw) = std::fs::read_to_string("/sys/fs/cgroup/cpu.max") {
            let mut parts = raw.split_whitespace();
            if let (Some(quota_str), Some(period_str)) = (parts.next(), parts.next()) {
                if let (Ok(quota), Ok(period)) =
                    (quota_str.parse::<u64>(), period_str.parse::<u64>())
                {
                    if quota > 0 && period > 0 {
                        let cgroup_cpus = (quota / period).max(1) as usize;
                        return avail.min(cgroup_cpus);
                    }
                }
            }
        }
        avail
    })
}

/// Thread budget for parallel tokenizer work, honoring `EMBER_TOKENIZER_THREADS`
/// (and test overrides) and clamping to `1..=MAX_TOKENIZER_THREADS`.
fn configured_tokenizer_threads() -> usize {
    #[cfg(test)]
    if let Some(threads) = TOKENIZER_THREADS.with(std::cell::Cell::get) {
        return threads.max(1);
    }
    let requested = std::env::var("EMBER_TOKENIZER_THREADS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|threads| *threads > 0)
        .unwrap_or_else(host_parallelism);
    requested.clamp(1, MAX_TOKENIZER_THREADS)
}

/// How many threads a plain segment of `bytes` may use for its pieces.
///
/// `EMBER_TOKENIZER_THREADS=1` selects the sequential path; any larger value
/// caps the automatic choice. The automatic choice is the host's available
/// parallelism, capped at [`MAX_TOKENIZER_THREADS`] and scaled to `bytes` so
/// modest prompts do not pay thread-spawn overhead for tiny chunks.
fn segment_threads(bytes: usize) -> usize {
    #[cfg(test)]
    if let Some(threads) = TOKENIZER_THREADS.with(std::cell::Cell::get) {
        return threads.max(1);
    }
    if bytes < PARALLEL_SEGMENT_BYTES {
        return 1;
    }
    let capped = configured_tokenizer_threads();
    let useful = (bytes / (16 * 1024)).max(1);
    capped.min(useful)
}

/// Run `body` with every large segment forced to `threads` threads, restoring
/// the test override even when `body` panics.
#[cfg(test)]
fn with_tokenizer_threads<R>(threads: usize, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TOKENIZER_THREADS.with(|slot| slot.set(self.0));
        }
    }
    let previous = TOKENIZER_THREADS.with(|slot| slot.replace(Some(threads.max(1))));
    let _restore = Restore(previous);
    body()
}

/// Sentinel in `Tokenizer::sym_direct` when an interned BPE symbol is not a
/// single direct vocabulary entry (so emission uses `sym_fallback`).
const NO_DIRECT: u32 = u32::MAX;

/// High-bit tag for a SentencePiece character that is absent from both the
/// base vocabulary and every merge operand. Such a character can never merge
/// with a neighbour; encoding its Unicode scalar value directly lets the
/// integer merge loop skip it without dropping back to string allocation.
const RAW_CHAR_BIT: u32 = 1 << 31;

/// Per encoder (or parallel worker), at most 1 MiB of memo slots on x86-64.
const MAX_PIECE_CACHE_ENTRIES: usize = 32_768;

/// Fast non-cryptographic hasher for the immutable `(left_sym, right_sym)` BPE
/// merge table built once from the signed package's `tokenizer.json`.
#[derive(Default)]
struct PairHasher(u64);

impl Hasher for PairHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        const K: u64 = 0x517c_c1b7_2722_0a95;
        while bytes.len() >= 8 {
            let word = u64::from_ne_bytes(bytes[..8].try_into().expect("8 bytes"));
            self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(K);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let word = u64::from(u32::from_ne_bytes(bytes[..4].try_into().expect("4 bytes")));
            self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(K);
            bytes = &bytes[4..];
        }
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(K);
        }
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        // Both operands must reach the low bucket bits. Multiplying the
        // packed pair alone sends every rule with the same right operand
        // to the same initial bucket for tables smaller than 2^32.
        let folded = self.0.rotate_left(5) ^ value ^ (value >> 32);
        let mixed = folded.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 = mixed ^ (mixed >> 32);
    }
}

type PairHashMap<K, V> = HashMap<K, V, BuildHasherDefault<PairHasher>>;

/// Fast 64-bit FxHash over an arbitrary byte slice.
#[inline(always)]
fn fx_hash_bytes(mut bytes: &[u8]) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mut h = 0u64;
    while bytes.len() >= 8 {
        let word = u64::from_ne_bytes(bytes[..8].try_into().expect("8 bytes"));
        h = (h.rotate_left(5) ^ word).wrapping_mul(K);
        bytes = &bytes[8..];
    }
    if bytes.len() >= 4 {
        let word = u64::from(u32::from_ne_bytes(bytes[..4].try_into().expect("4 bytes")));
        h = (h.rotate_left(5) ^ word).wrapping_mul(K);
        bytes = &bytes[4..];
    }
    for &b in bytes {
        h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(K);
    }
    h
}

/// Accumulated ids and cut edges for a prompt encode pass.
struct PromptBuffer {
    ids: Vec<u32>,
    edges: Vec<(usize, usize)>,
}

/// One element of a rendered prompt after explicit special-token ranges are
/// separated from plain text (and optionally split at exact piece cuts).
enum PromptItem<'a> {
    Plain {
        base: usize,
        text: &'a str,
        edge_start: bool,
        edge_end: bool,
        record_pieces: bool,
    },
    Control {
        start: usize,
        end: usize,
        id: u32,
    },
}

/// One element of raw `Tokenizer::encode` input after added tokens are matched.
#[derive(Clone, Copy)]
enum EncodeItem<'a> {
    Plain(&'a str),
    Added(u32),
}

/// Equal byte budget for the next worker group out of `rem_groups` remaining
/// groups covering `rem_bytes` plain bytes.
#[inline]
fn next_group_budget(rem_bytes: usize, rem_groups: usize) -> usize {
    if rem_groups <= 1 {
        return usize::MAX;
    }
    (rem_bytes / rem_groups).max(1)
}

/// Partition `EncodeItem`s into up to `threads` byte-balanced groups, splitting
/// plain segments at exact `fast_pretok` safe cuts whenever an item would cross
/// the current group's byte budget. Returns `(flat_items, group_ranges, max_group_bytes)`.
fn partition_encode_items_balanced<'a>(
    items: Vec<EncodeItem<'a>>,
    plain_bytes: usize,
    threads: usize,
    fast_pretok: FastPretok,
) -> (Vec<EncodeItem<'a>>, Vec<Range<usize>>, usize) {
    let mut flat = Vec::with_capacity(items.len() + threads);
    let mut groups = Vec::with_capacity(threads);
    let mut rem_bytes = plain_bytes;
    let mut rem_groups = threads;
    let mut group_start = 0usize;
    let mut acc = 0usize;
    let mut max_group = 0usize;
    let mut budget = next_group_budget(rem_bytes, rem_groups);

    let close_group = |flat_len: usize,
                       group_start: &mut usize,
                       acc: &mut usize,
                       rem_bytes: &mut usize,
                       rem_groups: &mut usize,
                       max_group: &mut usize,
                       budget: &mut usize,
                       groups: &mut Vec<Range<usize>>| {
        groups.push(*group_start..flat_len);
        *max_group = (*max_group).max(*acc);
        *rem_bytes = rem_bytes.saturating_sub(*acc);
        *rem_groups -= 1;
        *group_start = flat_len;
        *acc = 0;
        *budget = next_group_budget(*rem_bytes, *rem_groups);
    };

    for item in items {
        if rem_groups <= 1 {
            if let EncodeItem::Plain(seg) = item {
                acc += seg.len();
            }
            flat.push(item);
            continue;
        }
        match item {
            EncodeItem::Added(id) => flat.push(EncodeItem::Added(id)),
            EncodeItem::Plain(mut seg) => {
                while rem_groups > 1 && acc + seg.len() > budget {
                    let need = budget.saturating_sub(acc);
                    if need == 0 {
                        if flat.len() > group_start {
                            close_group(
                                flat.len(),
                                &mut group_start,
                                &mut acc,
                                &mut rem_bytes,
                                &mut rem_groups,
                                &mut max_group,
                                &mut budget,
                                &mut groups,
                            );
                            continue;
                        }
                        break;
                    }
                    if let Some(cut) = fast_pretok.safe_cut_near(seg, need) {
                        flat.push(EncodeItem::Plain(&seg[..cut]));
                        acc += cut;
                        seg = &seg[cut..];
                        close_group(
                            flat.len(),
                            &mut group_start,
                            &mut acc,
                            &mut rem_bytes,
                            &mut rem_groups,
                            &mut max_group,
                            &mut budget,
                            &mut groups,
                        );
                    } else if acc > 0 && flat.len() > group_start {
                        close_group(
                            flat.len(),
                            &mut group_start,
                            &mut acc,
                            &mut rem_bytes,
                            &mut rem_groups,
                            &mut max_group,
                            &mut budget,
                            &mut groups,
                        );
                    } else {
                        break;
                    }
                }
                if !seg.is_empty() {
                    flat.push(EncodeItem::Plain(seg));
                    acc += seg.len();
                    if rem_groups > 1 && acc >= budget {
                        close_group(
                            flat.len(),
                            &mut group_start,
                            &mut acc,
                            &mut rem_bytes,
                            &mut rem_groups,
                            &mut max_group,
                            &mut budget,
                            &mut groups,
                        );
                    }
                }
            }
        }
    }
    if group_start < flat.len() {
        groups.push(group_start..flat.len());
        max_group = max_group.max(acc);
    }
    (flat, groups, max_group)
}

/// Sentinel for `byte_dec_fast` entries that do not belong to the GPT-2 byte
/// alphabet.
const NO_BYTE_DEC: u16 = u16::MAX;

const NO_DECODED_SPAN: u32 = u32::MAX;

/// Sentinel in `Tokenizer::ascii_pair` marking a verified non-merging 2-byte
/// ASCII pair whose output is `[byte_direct[a], byte_direct[b]]`.
const ASCII_PAIR_SPLIT: u32 = NO_DIRECT - 1;

pub struct Tokenizer {
    /// Process-unique monotonic identifier isolating thread-local piece-cache entries.
    uid: u64,
    /// Number of entries in the base `model.vocab` table.
    vocab_len: usize,
    /// Flat UTF-8 arena and per-id `(offset, len)` spans for [`Self::token`]
    /// (`NO_DECODED_SPAN` marks absent ids; covers added tokens too).
    token_arena: String,
    token_spans: Vec<(u32, u32)>,
    /// Compact 8-byte-per-id decoded byte table and flags (`<= 7`-byte tokens
    /// stored inline alongside `SPECIAL | ADDED | CLOSE_MARKER | PLAIN_UTF8`).
    decoded: DecodedTable,
    /// Whether any non-special added token is a reasoning close marker.
    has_close_provenance: bool,
    has_dsml_provenance: bool,
    /// Pre-resolved `<|channel>` and `<channel|>` special token ids (if declared).
    channel_open_id: Option<u32>,
    channel_close_id: Option<u32>,
    /// `((left_sym as u64) << 32) | (right_sym as u64)` → `(rank, merged_sym)`.
    pair_merges: MergeRules,
    /// Raw byte `0..=255` → interned symbol id for byte-level BPE.
    byte_sym: [u32; 256],
    /// Raw single byte `0..=255` → direct vocab id for 1-byte byte-level BPE
    /// pieces, or [`NO_DIRECT`] when fallback is required.
    byte_direct: [u32; 256],
    /// Dense `128 * 128` (`64 KiB`) table for 2-byte ASCII byte-level BPE
    /// pieces: `< ASCII_PAIR_SPLIT` is a single direct token id,
    /// `ASCII_PAIR_SPLIT` emits `[byte_direct[a], byte_direct[b]]`, and
    /// `NO_DIRECT` falls back to general BPE. Empty for SentencePiece.
    ascii_pair: Box<[u32]>,
    /// Verified single-token byte-level BPE lookup (`raw_piece_bytes -> id`):
    /// every entry was verified at load time to merge through `pair_merges`
    /// into exactly `[id]`, bypassing the BPE merge loop on ~87% of pieces.
    direct_vocab: DirectVocab,
    /// Single character → interned symbol id for SentencePiece BPE.
    char_sym: HashMap<char, u32>,
    /// Interned symbol id → direct vocab id, or [`NO_DIRECT`].
    sym_direct: Vec<u32>,
    /// Pre-resolved fallback ids (or exact error text) for symbols with
    /// [`NO_DIRECT`] in [`Self::sym_direct`].
    sym_fallback: HashMap<u32, std::result::Result<Vec<u32>, String>>,
    /// Precomputed `<0x00>`..`<0xFF>` vocab ids for `byte_fallback` models.
    byte_fallback_ids: [Option<u32>; 256],
    added: Vec<AddedToken>,
    /// CSR offsets (length 257) into [`Self::added_by_first_byte`] per leading UTF-8 byte.
    added_first_byte_starts: [u32; 257],
    /// Indices into [`Self::added`] grouped by leading UTF-8 byte in ascending index order.
    added_by_first_byte: Vec<u32>,
    /// When all non-empty [`Self::added`] tokens share one leading byte, holds `Some(byte)`.
    added_single_first_byte: Option<u8>,
    /// When all non-empty [`Self::added`] tokens share exactly two leading bytes, holds `Some((a, b))`.
    added_two_first_bytes: Option<(u8, u8)>,
    /// Bitset of valid second bytes across all non-empty [`Self::added`] tokens
    /// (all bits set if any added token has length 1), used to reject false
    /// leading-byte hits like `<` in Rust generics without touching `added`.
    added_second_byte_mask: [u64; 4],
    /// True if any [`Self::added`] entry has an empty `content` string.
    added_has_empty: bool,
    /// Exact spelling → added token id (first match in `added` order).
    added_by_content: PairHashMap<String, u32>,
    /// Exact spelling → special added token id (first special match in `added` order).
    special_by_content: PairHashMap<String, u32>,
    /// The pre-tokenizer's splits, applied in order (see the module docs).
    splits: Vec<Split>,
    /// Recognized fast pre-tokenizer family, enabling the single-pass ASCII
    /// state machine, O(1) local piece-boundary checks, and safe parallel chunking.
    fast_pretok: FastPretok,
    /// SentencePiece style: a space is written `\u{2581}` and an unmerged byte is
    /// spelled `<0xNN>`, with no GPT-2 byte table in between. Decided by the
    /// file's own normalizer, not by the model's name.
    sentencepiece: bool,
    byte_fallback: bool,
}

/// Extract the declared pre-tokenizer regex split patterns (falling back to
/// [`BYTE_LEVEL_PATTERN`] when none are declared).
fn extract_split_sources(pre_tokenizer: Option<&serde_json::Value>) -> Vec<&str> {
    let declared: Vec<&str> = match pre_tokenizer {
        Some(p) => match p.pointer("/pretokenizers").and_then(|v| v.as_array()) {
            Some(splits) => splits
                .iter()
                .filter_map(|s| s.pointer("/pattern/Regex").and_then(|v| v.as_str()))
                .collect(),
            None => p
                .pointer("/pattern/Regex")
                .and_then(|v| v.as_str())
                .into_iter()
                .collect(),
        },
        None => Vec::new(),
    };
    if declared.is_empty() {
        vec![BYTE_LEVEL_PATTERN]
    } else {
        declared
    }
}

impl Tokenizer {
    /// Parse a `tokenizer.json`. The package's blob is valid JSON as stored.
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        Self::from_json_with_fast(bytes, bytes.len() >= FAST_JSON_MIN_BYTES)
    }

    fn from_json_with_fast(bytes: &[u8], use_fast_json: bool) -> Result<Self> {
        let threads = configured_tokenizer_threads();
        let fast_parsed = if use_fast_json {
            try_parse_fast_json(bytes, threads)?
        } else {
            None
        };
        let (
            added_json,
            normalizer,
            pre_tokenizer,
            byte_fallback,
            vocab,
            merges,
            precompiled_splits,
        ) = if let Some(parsed) = fast_parsed {
            (
                parsed.shell.added_tokens,
                parsed.shell.normalizer,
                parsed.shell.pre_tokenizer,
                parsed.shell.model.byte_fallback,
                parsed.vocab,
                ParsedMerges::Fast(parsed.merge_chunks),
                parsed.splits,
            )
        } else {
            let json: Json = serde_json::from_slice(bytes)
                .map_err(|e| Error::Container(format!("tokenizer.json does not parse: {e}")))?;
            (
                json.added_tokens,
                json.normalizer,
                json.pre_tokenizer,
                json.model.byte_fallback,
                json.model.vocab.0,
                ParsedMerges::Serde(json.model.merges),
                None,
            )
        };

        // Added tokens first: longest content wins at a given position, and
        // the publisher's list is small enough for a linear scan.
        let mut added: Vec<AddedToken> = added_json
            .into_iter()
            .map(|a| AddedToken {
                content: a.content,
                id: a.id,
                special: a.special,
            })
            .collect();
        added.sort_by_key(|a| std::cmp::Reverse(a.content.len()));
        let mut added_by_content: PairHashMap<String, u32> =
            PairHashMap::with_capacity_and_hasher(added.len(), Default::default());
        for a in &added {
            added_by_content.entry(a.content.clone()).or_insert(a.id);
        }

        let (byte_encoder, byte_dec_fast) = byte_tables();
        // A normalizer that rewrites `" "` to U+2581 is the SentencePiece spelling
        // (Gemma 3). Files without one are byte-level BPE (Qwen), where the space
        // becomes GPT-2's `\u{0120}` through the byte table.
        let sentencepiece = normalizer
            .as_ref()
            .and_then(|n| {
                let pattern = n.pointer("/pattern/String")?.as_str()?;
                let content = n.pointer("/content")?.as_str()?;
                Some(pattern == " " && content == "\u{2581}")
            })
            .unwrap_or(false);

        let mut byte_fallback_ids = [None; 256];
        if byte_fallback {
            const HEX: &[u8; 16] = b"0123456789ABCDEF";
            let mut tag = *b"<0x00>";
            for b in 0..=255u8 {
                tag[3] = HEX[(b >> 4) as usize];
                tag[4] = HEX[(b & 0x0f) as usize];
                let s = std::str::from_utf8(&tag).expect("ASCII hex tag");
                byte_fallback_ids[b as usize] = vocab.get(s);
            }
        }

        let BuiltMerges {
            pair_merges,
            byte_sym,
            char_sym,
            sym_direct,
            sym_fallback,
            slot_to_sym,
            total_merges,
        } = build_merge_rules(
            &vocab,
            &merges,
            sentencepiece,
            byte_fallback,
            &byte_fallback_ids,
            &byte_encoder,
            &byte_dec_fast,
            threads,
        )?;
        drop(merges);

        // A DeepSeek-style tokenizer declares a `Sequence` of isolated splits
        // (digits, CJK, then the word/punctuation pattern); the reference runs
        // them one after another (see the module docs).
        let sources = extract_split_sources(pre_tokenizer.as_ref());
        let fast_pretok = FastPretok::detect(&sources);
        let splits = match precompiled_splits {
            Some(compiled) => compiled?,
            None => sources
                .into_iter()
                .map(Split::new)
                .collect::<Result<Vec<_>>>()?,
        };

        let mut byte_direct = [NO_DIRECT; 256];
        let mut ascii_pair: Box<[u32]> = Box::new([]);
        let mut direct_vocab = DirectVocab::default();
        if !sentencepiece {
            for b in 0..=255usize {
                byte_direct[b] = sym_direct[byte_sym[b] as usize];
            }
            if vocab.len() >= 256 {
                let mut pairs = vec![NO_DIRECT; 128 * 128];
                for a in 0..128usize {
                    let sa = byte_sym[a];
                    let da = byte_direct[a];
                    let row = a << 7;
                    for b in 0..128usize {
                        let (rank, merged) = pair_merges.rule(sa, byte_sym[b]);
                        if rank != u32::MAX {
                            let direct = sym_direct[merged as usize];
                            if direct < ASCII_PAIR_SPLIT {
                                pairs[row | b] = direct;
                            }
                        } else if da < ASCII_PAIR_SPLIT && byte_direct[b] < ASCII_PAIR_SPLIT {
                            pairs[row | b] = ASCII_PAIR_SPLIT;
                        }
                    }
                }
                ascii_pair = pairs.into_boxed_slice();
            }
            let certified = if vocab.entries.len() >= 4096 {
                pair_merges.certify_byte_level_tree(sym_direct.len(), total_merges, threads)
            } else {
                Vec::new()
            };
            let vocab_arena = vocab.arena.as_str();
            let slot_to_sym_ref = slot_to_sym.as_slice();
            let certified_ref = certified.as_slice();
            let verify_chunk = |slot_base: usize, entries: &[(u32, u32, u32)]| {
                let mut part = VerifiedDirectPart::with_capacity(entries.len());
                let mut raw = Vec::with_capacity(64);
                let mut syms = Vec::with_capacity(64);
                for (i, &(off, len, vid)) in entries.iter().enumerate() {
                    if len == SUPERSEDED_LEN {
                        continue;
                    }
                    let tok_str = &vocab_arena[off as usize..off as usize + len as usize];
                    raw.clear();
                    let ok =
                        decoded_table::decode_gpt2_token_bytes(tok_str, &byte_dec_fast, &mut raw);
                    if !ok || raw.len() < 2 || raw.len() > DirectVocab::MAX_LEN {
                        continue;
                    }
                    if !certified_ref.is_empty() {
                        let sym = slot_to_sym_ref[slot_base + i] as usize;
                        if certified_ref.get(sym).copied().unwrap_or(false)
                            && sym_direct[sym] == vid
                        {
                            part.push(&raw, vid);
                            continue;
                        }
                    }
                    if raw.len() == 2 {
                        let (rank, merged) =
                            pair_merges.rule(byte_sym[raw[0] as usize], byte_sym[raw[1] as usize]);
                        if rank != u32::MAX {
                            let direct = sym_direct[merged as usize];
                            if direct != NO_DIRECT && direct == vid {
                                part.push(&raw, direct);
                            }
                        }
                        continue;
                    }
                    syms.clear();
                    for &b in &raw {
                        syms.push(byte_sym[b as usize]);
                    }
                    merge_by_rank(&mut syms, &pair_merges);
                    if syms.len() == 1 {
                        let direct = sym_direct[syms[0] as usize];
                        if direct != NO_DIRECT && direct == vid {
                            part.push(&raw, direct);
                        }
                    }
                }
                part
            };
            let entries = vocab.entries.as_slice();
            let verify_threads = if entries.len() >= 4096 { threads } else { 1 };
            let parts = if verify_threads > 1 {
                let chunk = entries.len().div_ceil(verify_threads);
                let chunk_count = entries.len().div_ceil(chunk);
                worker_pool::run_parallel(chunk_count, verify_threads, |idx| {
                    let lo = idx * chunk;
                    let hi = (lo + chunk).min(entries.len());
                    verify_chunk(lo, &entries[lo..hi])
                })
            } else {
                vec![verify_chunk(0, entries)]
            };
            direct_vocab = DirectVocab::from_verified_parts(parts, verify_threads);
        }

        let vocab_len = vocab.len();
        let max_id = vocab
            .entries
            .iter()
            .filter(|&&(_, len, _)| len != SUPERSEDED_LEN)
            .map(|&(_, _, id)| id)
            .chain(added.iter().map(|a| a.id))
            .max()
            .unwrap_or(0) as usize;
        let mut token_arena = vocab.arena;
        let mut token_spans = vec![(NO_DECODED_SPAN, 0u32); max_id + 1];
        for (off, len, id) in vocab.entries {
            if len == SUPERSEDED_LEN {
                continue;
            }
            if let Some(slot) = token_spans.get_mut(id as usize) {
                *slot = (off, len);
            }
        }
        for a in &added {
            if let Some(slot) = token_spans.get_mut(a.id as usize) {
                let start = u32::try_from(token_arena.len())
                    .map_err(|_| Error::Container("tokenizer token arena exceeds u32".into()))?;
                let len = u32::try_from(a.content.len())
                    .map_err(|_| Error::Container("tokenizer token length exceeds u32".into()))?;
                token_arena.push_str(&a.content);
                *slot = (start, len);
            }
        }

        let mut special_by_content = PairHashMap::default();
        let mut has_close_provenance = false;
        let mut has_dsml_provenance = false;
        for a in &added {
            if a.special {
                special_by_content.entry(a.content.clone()).or_insert(a.id);
            } else if crate::reasoning::is_close_marker(&a.content) {
                has_close_provenance = true;
            } else if a.content == "｜DSML｜" {
                has_dsml_provenance = true;
            }
        }
        let decoded = DecodedTable::build(
            token_arena.as_str(),
            &token_spans,
            &added,
            sentencepiece,
            byte_fallback,
            &byte_dec_fast,
            threads,
        )?;
        let channel_open_id = special_by_content.get("<|channel>").copied();
        let channel_close_id = special_by_content.get("<channel|>").copied();

        let mut first_byte_counts = [0u32; 256];
        let mut added_second_byte_mask = [0u64; 4];
        let mut added_has_len1 = false;
        let mut added_has_empty = false;
        for a in &added {
            let ab = a.content.as_bytes();
            if let Some(&b) = ab.first() {
                first_byte_counts[b as usize] += 1;
                if let Some(&b1) = ab.get(1) {
                    added_second_byte_mask[(b1 >> 6) as usize] |= 1u64 << (b1 & 63);
                } else {
                    added_has_len1 = true;
                }
            } else {
                added_has_empty = true;
            }
        }
        if added_has_len1 {
            added_second_byte_mask = [u64::MAX; 4];
        }
        let mut added_first_byte_starts = [0u32; 257];
        let mut distinct_first_bytes = 0usize;
        let mut first_pair = [0u8; 2];
        for b in 0..256 {
            added_first_byte_starts[b + 1] = added_first_byte_starts[b] + first_byte_counts[b];
            if first_byte_counts[b] > 0 {
                if distinct_first_bytes < 2 {
                    first_pair[distinct_first_bytes] = b as u8;
                }
                distinct_first_bytes += 1;
            }
        }
        let added_single_first_byte = (distinct_first_bytes == 1).then_some(first_pair[0]);
        let added_two_first_bytes =
            (distinct_first_bytes == 2).then_some((first_pair[0], first_pair[1]));
        let mut added_by_first_byte = vec![0u32; added_first_byte_starts[256] as usize];
        let mut write_pos = [0u32; 256];
        write_pos.copy_from_slice(&added_first_byte_starts[..256]);
        for (idx, a) in added.iter().enumerate() {
            if let Some(&b) = a.content.as_bytes().first() {
                let p = write_pos[b as usize] as usize;
                added_by_first_byte[p] = idx as u32;
                write_pos[b as usize] += 1;
            }
        }

        Ok(Tokenizer {
            uid: next_tokenizer_uid(),
            vocab_len,
            token_arena,
            token_spans,
            decoded,
            has_close_provenance,
            has_dsml_provenance,
            channel_open_id,
            channel_close_id,
            pair_merges,
            byte_sym,
            byte_direct,
            ascii_pair,
            direct_vocab,
            char_sym,
            sym_direct,
            sym_fallback,
            byte_fallback_ids,
            added,
            added_first_byte_starts,
            added_by_first_byte,
            added_single_first_byte,
            added_two_first_bytes,
            added_second_byte_mask,
            added_has_empty,
            added_by_content,
            special_by_content,
            splits,
            fast_pretok,
            sentencepiece,
            byte_fallback,
        })
    }

    pub fn added_tokens(&self) -> &[AddedToken] {
        &self.added
    }

    #[inline]
    pub(crate) fn uid(&self) -> u64 {
        self.uid
    }

    /// Token string for an id (added tokens included).
    #[inline]
    pub fn token(&self, id: u32) -> Option<&str> {
        let &(start, len) = self.token_spans.get(id as usize)?;
        if start == NO_DECODED_SPAN {
            return None;
        }
        let start = start as usize;
        Some(&self.token_arena[start..start + len as usize])
    }

    /// Borrow the precomputed rendered bytes for a single token id in O(1)
    /// without allocating. Matches [`Self::token_bytes`] byte-for-byte.
    #[inline]
    pub fn token_bytes_slice(&self, id: u32) -> Option<&[u8]> {
        self.decoded.bytes_slice(id)
    }

    /// Borrow a non-special, non-empty token whose decoded bytes were verified
    /// at load time to be valid UTF-8 without a trailing U+FFFD replacement.
    #[inline]
    pub fn visible_plain_utf8(&self, id: u32) -> Option<&str> {
        let bytes = self.decoded.plain_utf8_bytes(id)?;
        // SAFETY: `FLAG_PLAIN_UTF8` is only set in `DecodedTable::build` after
        // `std::str::from_utf8` validated this exact byte slice in immutable
        // `self.decoded`.
        Some(unsafe { std::str::from_utf8_unchecked(bytes) })
    }

    /// The bytes one token renders to — the same rules [`Self::decode`] applies,
    /// for a single id. A logprob entry's `bytes` field is the authoritative
    /// form of a token because a byte-fallback piece can be invalid UTF-8
    /// (`docs/56`); `token` on the wire is the lossy rendering of this.
    pub fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        self.token_bytes_slice(id).map(<[u8]>::to_vec)
    }

    /// Whether an id is an added special/control token. Logprob projection uses
    /// the same predicate as `decode_visible`, so an invisible marker can never
    /// acquire a content entry merely because `token_bytes` can render it.
    #[inline]
    pub fn is_special(&self, id: u32) -> bool {
        self.decoded.is_special(id)
    }

    /// Whether an id belongs to the added vocabulary. Unlike [`Self::is_special`]
    /// this includes the non-special control tokens (`<think>`, `</think>`,
    /// `｜DSML｜`, the role markers). Output parsing uses the added-vocabulary
    /// boundary as its provenance: a marker spelled by ordinary tokens is text,
    /// even when it decodes to the same characters.
    #[inline]
    pub fn is_added(&self, id: u32) -> bool {
        self.decoded.is_added(id)
    }

    /// Added controls seen by the output parser. Special IDs are invisible.
    #[inline]
    pub fn is_visible_added(&self, id: u32) -> bool {
        self.decoded.is_visible_added(id)
    }

    /// Whether an id is a visible (`special = false`) added reasoning close token.
    #[inline]
    pub fn is_close_marker_token(&self, id: u32) -> bool {
        self.decoded.is_close_marker(id)
    }

    /// Whether this tokenizer declares any visible (`special = false`) added
    /// reasoning close marker.
    #[inline]
    pub fn has_close_provenance(&self) -> bool {
        self.has_close_provenance
    }

    /// Whether visible output can distinguish an added DSML control from
    /// ordinary tokens with the same spelling.
    pub fn has_dsml_provenance(&self) -> bool {
        self.has_dsml_provenance
    }

    /// Decode output into pieces that remember whether each piece came from
    /// one added token.
    ///
    /// Every added token, including an invisible `special = true` control
    /// token, is decoded as its own piece with `added = true`; plain tokens
    /// between them are decoded together with `added = false`. This is the
    /// stream-decoder contract: the output parser decides which added tokens
    /// are markup. [`Self::decode_visible`] remains the client-facing filter.
    pub fn decode_segments(&self, ids: &[u32]) -> Result<Vec<DecodedSegment>> {
        let mut out = Vec::new();
        let mut plain_start = 0usize;
        for (i, &id) in ids.iter().enumerate() {
            if self.is_added(id) {
                if plain_start < i {
                    out.push(DecodedSegment {
                        text: self.decode(&ids[plain_start..i])?,
                        added: false,
                    });
                }
                out.push(DecodedSegment {
                    text: self.decode(&ids[i..=i])?,
                    added: true,
                });
                plain_start = i + 1;
            }
        }
        if plain_start < ids.len() {
            out.push(DecodedSegment {
                text: self.decode(&ids[plain_start..])?,
                added: false,
            });
        }
        Ok(out)
    }

    /// The id of a special token, by its text. Output handling needs this: a
    /// format's markers are special tokens, so they are gone from the decoded
    /// text and only the ids can say where a channel opened or closed.
    #[inline]
    pub fn special_id(&self, content: &str) -> Option<u32> {
        self.special_by_content.get(content).copied()
    }

    /// Cached id of `<|channel>` when declared as a special token.
    #[inline]
    pub fn channel_open_id(&self) -> Option<u32> {
        self.channel_open_id
    }

    /// Cached id of `<channel|>` when declared as a special token.
    #[inline]
    pub fn channel_close_id(&self) -> Option<u32> {
        self.channel_close_id
    }

    pub fn vocab_len(&self) -> usize {
        self.vocab_len
    }

    /// One past the highest token id this tokenizer can emit, added tokens
    /// included. `vocab_len` counts entries in the base vocabulary and is
    /// smaller when the id space has holes; a sampler bound must use this.
    #[must_use]
    pub fn id_space(&self) -> u32 {
        u32::try_from(self.token_spans.len()).unwrap_or(u32::MAX)
    }

    /// One past the largest id this tokenizer can name, including added
    /// special/control tokens. `vocab_len` is only the base BPE map; a package
    /// whose added tokens sit above it would otherwise treat their ids as
    /// out of vocabulary.
    pub fn id_bound(&self) -> usize {
        self.token_spans.len().max(self.vocab_len)
    }

    pub fn merges_len(&self) -> usize {
        self.pair_merges.len()
    }

    #[inline]
    fn match_added_in_bucket(
        &self,
        bytes: &[u8],
        at: usize,
        start: usize,
        end: usize,
    ) -> Option<&AddedToken> {
        let tail = &bytes[at..];
        for &idx in &self.added_by_first_byte[start..end] {
            let a = &self.added[idx as usize];
            if tail.starts_with(a.content.as_bytes()) {
                return Some(a);
            }
        }
        None
    }

    #[inline]
    fn match_added_at(&self, bytes: &[u8], at: usize) -> Option<&AddedToken> {
        let b = bytes[at] as usize;
        let s = self.added_first_byte_starts[b] as usize;
        let e = self.added_first_byte_starts[b + 1] as usize;
        if s == e {
            return None;
        }
        self.match_added_in_bucket(bytes, at, s, e)
    }

    #[inline(always)]
    fn added_second_byte_possible(&self, bytes: &[u8], at: usize) -> bool {
        match bytes.get(at + 1) {
            Some(&b1) => {
                (self.added_second_byte_mask[(b1 >> 6) as usize] & (1u64 << (b1 & 63))) != 0
            }
            None => self.added_second_byte_mask == [u64::MAX; 4],
        }
    }

    /// Find the next non-empty added-token match at or after `from` inside `bytes`.
    #[inline]
    fn find_next_added(&self, bytes: &[u8], from: usize) -> Option<(usize, &AddedToken)> {
        if let Some(trigger) = self.added_single_first_byte {
            let s = self.added_first_byte_starts[trigger as usize] as usize;
            let e = self.added_first_byte_starts[trigger as usize + 1] as usize;
            let mut scan = from;
            while scan < bytes.len() {
                let rel = find_byte(&bytes[scan..], trigger)?;
                let at = scan + rel;
                if self.added_second_byte_possible(bytes, at) {
                    if let Some(a) = self.match_added_in_bucket(bytes, at, s, e) {
                        return Some((at, a));
                    }
                }
                scan = at + 1;
            }
            return None;
        }
        if let Some((t0, t1)) = self.added_two_first_bytes {
            let mut scan = from;
            while scan < bytes.len() {
                let rel = find_byte2(&bytes[scan..], t0, t1)?;
                let at = scan + rel;
                if self.added_second_byte_possible(bytes, at) {
                    let b = bytes[at] as usize;
                    let s = self.added_first_byte_starts[b] as usize;
                    let e = self.added_first_byte_starts[b + 1] as usize;
                    if let Some(a) = self.match_added_in_bucket(bytes, at, s, e) {
                        return Some((at, a));
                    }
                }
                scan = at + 1;
            }
            return None;
        }
        let mut scan = from;
        while scan < bytes.len() {
            let b = bytes[scan] as usize;
            let s = self.added_first_byte_starts[b] as usize;
            let e = self.added_first_byte_starts[b + 1] as usize;
            if s < e && self.added_second_byte_possible(bytes, scan) {
                if let Some(a) = self.match_added_in_bucket(bytes, scan, s, e) {
                    return Some((scan, a));
                }
            }
            scan += 1;
        }
        None
    }

    /// Raw text → token ids.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        if self.added.is_empty() {
            let mut out = Vec::new();
            if !text.is_empty() {
                let mut cache = PieceCache::with_capacity(text.len() / 8);
                if segment_threads(text.len()) <= 1 {
                    out.reserve(text.len() / 3);
                }
                self.encode_segment_cached(text, &mut cache, &mut out)?;
            }
            return Ok(out);
        }
        if self.added_has_empty {
            let mut out = Vec::with_capacity(text.len() / 3);
            let mut cache = PieceCache::with_capacity(text.len() / 8);
            let mut rest = text;
            while !rest.is_empty() {
                if let Some(a) = self.added.iter().find(|a| rest.starts_with(&a.content)) {
                    out.push(a.id);
                    rest = &rest[a.content.len()..];
                    continue;
                }
                let next = self
                    .added
                    .iter()
                    .filter_map(|a| rest.find(&a.content))
                    .min()
                    .unwrap_or(rest.len());
                let (segment, tail) = rest.split_at(next.max(1));
                self.encode_segment_cached(segment, &mut cache, &mut out)?;
                rest = tail;
            }
            return Ok(out);
        }
        let bytes = text.as_bytes();
        if bytes.len() >= PARALLEL_SEGMENT_BYTES && segment_threads(bytes.len()) > 1 {
            let mut items: Vec<EncodeItem<'_>> = Vec::with_capacity(64);
            let mut plain_bytes = 0usize;
            let mut pos = 0usize;
            while pos < bytes.len() {
                if let Some(a) = self.match_added_at(bytes, pos) {
                    items.push(EncodeItem::Added(a.id));
                    pos += a.content.len();
                    continue;
                }
                match self.find_next_added(bytes, pos + 1) {
                    Some((at, a)) => {
                        let seg = &text[pos..at];
                        plain_bytes += seg.len();
                        items.push(EncodeItem::Plain(seg));
                        items.push(EncodeItem::Added(a.id));
                        pos = at + a.content.len();
                    }
                    None => {
                        let seg = &text[pos..];
                        plain_bytes += seg.len();
                        items.push(EncodeItem::Plain(seg));
                        break;
                    }
                }
            }
            let threads = segment_threads(plain_bytes);
            if threads > 1 {
                let (flat, groups, max_group) =
                    partition_encode_items_balanced(items, plain_bytes, threads, self.fast_pretok);
                if groups.len() >= 2 && max_group <= plain_bytes * 3 / 4 {
                    let mut out = Vec::new();
                    self.encode_items_parallel(&flat, &groups, &mut out)?;
                    return Ok(out);
                }
                let mut out = Vec::with_capacity(text.len() / 3);
                let mut cache = PieceCache::with_capacity(plain_bytes / 8);
                for item in flat {
                    match item {
                        EncodeItem::Plain(seg) => {
                            self.encode_segment_cached(seg, &mut cache, &mut out)?;
                        }
                        EncodeItem::Added(id) => out.push(id),
                    }
                }
                return Ok(out);
            }
            let mut out = Vec::with_capacity(text.len() / 3);
            let mut cache = PieceCache::with_capacity(plain_bytes / 8);
            for item in items {
                match item {
                    EncodeItem::Plain(seg) => {
                        self.encode_segment_cached(seg, &mut cache, &mut out)?;
                    }
                    EncodeItem::Added(id) => out.push(id),
                }
            }
            return Ok(out);
        }
        let mut out = Vec::with_capacity(text.len() / 3);
        let mut cache = PieceCache::with_capacity(text.len() / 8);
        let mut pos = 0usize;
        while pos < bytes.len() {
            if let Some(a) = self.match_added_at(bytes, pos) {
                out.push(a.id);
                pos += a.content.len();
                continue;
            }
            match self.find_next_added(bytes, pos + 1) {
                Some((at, a)) => {
                    self.encode_segment_cached(&text[pos..at], &mut cache, &mut out)?;
                    out.push(a.id);
                    pos = at + a.content.len();
                }
                None => {
                    self.encode_segment_cached(&text[pos..], &mut cache, &mut out)?;
                    break;
                }
            }
        }
        Ok(out)
    }

    fn encode_items_parallel(
        &self,
        flat: &[EncodeItem<'_>],
        groups: &[Range<usize>],
        out: &mut Vec<u32>,
    ) -> Result<()> {
        worker_pool::try_run_slot_ids(groups.len(), out, |gi, ids| {
            let group = &flat[groups[gi].clone()];
            let group_bytes: usize = group
                .iter()
                .map(|item| match item {
                    EncodeItem::Plain(seg) => seg.len(),
                    EncodeItem::Added(_) => 0,
                })
                .sum();
            let want_cap = group_bytes / 3 + group.len();
            if ids.capacity() < want_cap {
                ids.reserve(want_cap - ids.len());
            }
            let mut cache = PieceCache::with_capacity(group_bytes / 8);
            for &item in group {
                match item {
                    EncodeItem::Plain(seg) => {
                        self.encode_segment_pieces(seg, &mut cache, ids)?;
                    }
                    EncodeItem::Added(id) => ids.push(id),
                }
            }
            Ok(())
        })
    }

    fn encode_segment_cached<'a>(
        &self,
        segment: &'a str,
        cache: &mut PieceCache<'a>,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        // A large segment's pieces are independent BPE inputs, so they can be
        // encoded on scoped threads and concatenated in order. Every other
        // segment keeps the sequential loop below.
        let threads = segment_threads(segment.len());
        if threads > 1 {
            if self.fast_pretok.is_enabled() {
                let cuts = self.fast_pretok.balanced_chunk_cuts(segment, threads);
                if cuts.len() > 2 {
                    return self.encode_fast_chunks_parallel(segment, &cuts, out);
                }
            }
            let pieces = self.plain_pieces(segment);
            let mut counts = Vec::new();
            return self.encode_pieces(segment, &pieces, threads, out, &mut counts);
        }
        // The pretokenizer is a sequence of isolated splits. A match is its own
        // piece, and the bytes between matches are a piece too: the reference
        // pre-tokenizer leaves text its patterns do not cover (a ZWJ between two
        // emoji, for example) as an unmatched span, and dropping that span
        // silently changed the prompt's token ids.
        self.encode_segment_pieces(segment, cache, out)
    }

    /// Fused parallel pre-tokenization + BPE across provably-exact chunk cuts
    /// of one large plain segment.
    fn encode_fast_chunks_parallel(
        &self,
        segment: &str,
        cuts: &[usize],
        out: &mut Vec<u32>,
    ) -> Result<()> {
        let chunks = cuts.len() - 1;
        worker_pool::try_run_slot_ids(chunks, out, |ci, ids| {
            let sub = &segment[cuts[ci]..cuts[ci + 1]];
            let want_cap = sub.len() / 3;
            if ids.capacity() < want_cap {
                ids.reserve(want_cap - ids.len());
            }
            let mut cache = PieceCache::with_capacity(sub.len() / 16);
            self.encode_segment_pieces(sub, &mut cache, ids)
        })
    }

    /// Encode one plain segment using a caller-owned piece cache, optionally
    /// recording every piece boundary in `buf.edges`.
    #[allow(clippy::too_many_arguments)]
    fn encode_segment_edges_cached<'a>(
        &self,
        segment: &'a str,
        base: usize,
        edge_start: bool,
        edge_end: bool,
        record_piece_edges: bool,
        allow_inner_threads: bool,
        cache: &mut PieceCache<'a>,
        buf: &mut PromptBuffer,
    ) -> Result<()> {
        // Pieces cover the whole segment, without gaps or empty pieces:
        // after the first start, each piece start is the preceding end.
        if edge_start || record_piece_edges {
            push_edge(&mut buf.edges, base, buf.ids.len());
        }
        if allow_inner_threads {
            let threads = segment_threads(segment.len());
            if threads > 1 {
                if self.fast_pretok.is_enabled() {
                    let cuts = self.fast_pretok.balanced_chunk_cuts(segment, threads);
                    if cuts.len() > 2 {
                        let chunks = cuts.len() - 1;
                        if record_piece_edges {
                            worker_pool::try_run_slot_prompt(
                                chunks,
                                &mut buf.ids,
                                &mut buf.edges,
                                |ci, ids, edges| {
                                    let sub_start = cuts[ci];
                                    let sub = &segment[sub_start..cuts[ci + 1]];
                                    let mut sub_buf = PromptBuffer {
                                        ids: std::mem::take(ids),
                                        edges: std::mem::take(edges),
                                    };
                                    let want_ids = sub.len() / 3;
                                    if sub_buf.ids.capacity() < want_ids {
                                        sub_buf.ids.reserve(want_ids);
                                    }
                                    let want_edges = sub.len() / 3 + 2;
                                    if sub_buf.edges.capacity() < want_edges {
                                        sub_buf.edges.reserve(want_edges);
                                    }
                                    let mut local_cache = PieceCache::with_capacity(sub.len() / 16);
                                    sub_buf.edges.push((base + sub_start, 0));
                                    let res = self.encode_segment_pieces_with_edges(
                                        sub,
                                        base + sub_start,
                                        &mut local_cache,
                                        &mut sub_buf,
                                    );
                                    *ids = sub_buf.ids;
                                    *edges = sub_buf.edges;
                                    res
                                },
                            )?;
                        } else {
                            worker_pool::try_run_slot_ids(chunks, &mut buf.ids, |ci, ids| {
                                let sub = &segment[cuts[ci]..cuts[ci + 1]];
                                let want_ids = sub.len() / 3;
                                if ids.capacity() < want_ids {
                                    ids.reserve(want_ids);
                                }
                                let mut local_cache = PieceCache::with_capacity(sub.len() / 16);
                                self.encode_segment_pieces(sub, &mut local_cache, ids)
                            })?;
                        }
                        if edge_end {
                            push_edge(&mut buf.edges, base + segment.len(), buf.ids.len());
                        }
                        return Ok(());
                    }
                }
                let pieces = self.plain_pieces(segment);
                let first = buf.ids.len();
                let mut counts = Vec::with_capacity(pieces.len());
                self.encode_pieces(segment, &pieces, threads, &mut buf.ids, &mut counts)?;
                if record_piece_edges {
                    let mut token = first;
                    for (piece, count) in pieces.iter().zip(&counts) {
                        token += *count;
                        buf.edges.push((base + piece.end, token));
                    }
                }
                if edge_end {
                    push_edge(&mut buf.edges, base + segment.len(), buf.ids.len());
                }
                return Ok(());
            }
        }
        if record_piece_edges {
            self.encode_segment_pieces_with_edges(segment, base, cache, buf)?;
        } else {
            self.encode_segment_pieces(segment, cache, &mut buf.ids)?;
        }
        if edge_end {
            push_edge(&mut buf.edges, base + segment.len(), buf.ids.len());
        }
        Ok(())
    }

    /// Visit the pre-tokenizer pieces of one plain segment in order, covering
    /// every byte, until `f` breaks.
    #[inline]
    fn visit_pieces<B>(
        &self,
        segment: &str,
        f: &mut impl FnMut(Range<usize>) -> ControlFlow<B>,
    ) -> ControlFlow<B> {
        self.fast_pretok.visit_pieces(segment, 0, &self.splits, f)
    }

    /// The pre-tokenizer pieces of one plain segment, in order, covering every
    /// byte. A regex match and the unmatched span before it are each encoded on
    /// their own ([`Self::encode_piece_into`]), so each is one piece.
    fn plain_pieces(&self, segment: &str) -> Vec<Range<usize>> {
        let mut pieces = Vec::new();
        let _ = self.visit_pieces(segment, &mut |piece| {
            pieces.push(piece);
            ControlFlow::<()>::Continue(())
        });
        pieces
    }

    /// Encode `pieces` into `out` in order, on `threads` scoped threads when
    /// there is more than one piece and more than one thread.
    ///
    /// Each piece is already encoded independently, so concatenating the
    /// per-piece ids in order is exactly the sequential encode. `counts`
    /// receives one entry per piece: the ids that piece emitted, which is what
    /// the caller's edge builder needs.
    fn encode_pieces(
        &self,
        segment: &str,
        pieces: &[std::ops::Range<usize>],
        threads: usize,
        out: &mut Vec<u32>,
        counts: &mut Vec<usize>,
    ) -> Result<()> {
        if threads <= 1 || pieces.len() < 2 {
            let mut cache = PieceCache::with_capacity(pieces.len());
            if !self.sentencepiece {
                self.encode_byte_level_pieces_slice(
                    segment.as_bytes(),
                    pieces,
                    &mut cache,
                    out,
                    counts,
                )?;
            } else {
                for piece in pieces {
                    let before = out.len();
                    self.encode_sentencepiece_piece(&segment[piece.clone()], &mut cache, out)?;
                    counts.push(out.len() - before);
                }
            }
            return Ok(());
        }
        let chunk = pieces.len().div_ceil(threads);
        let groups: Vec<&[std::ops::Range<usize>]> = pieces.chunks(chunk).collect();
        let encoded = worker_pool::try_run_indexed(groups.len(), |gi| {
            let group = groups[gi];
            let mut ids = Vec::with_capacity(group.len());
            let mut piece_counts = Vec::with_capacity(group.len());
            let mut cache = PieceCache::with_capacity(group.len());
            if !self.sentencepiece {
                self.encode_byte_level_pieces_slice(
                    segment.as_bytes(),
                    group,
                    &mut cache,
                    &mut ids,
                    &mut piece_counts,
                )?;
            } else {
                for piece in group {
                    let before = ids.len();
                    self.encode_sentencepiece_piece(&segment[piece.clone()], &mut cache, &mut ids)?;
                    piece_counts.push(ids.len() - before);
                }
            }
            Ok::<_, Error>((ids, piece_counts))
        })?;
        for (ids, piece_counts) in encoded {
            out.extend_from_slice(&ids);
            counts.extend(piece_counts);
        }
        Ok(())
    }

    /// Whether `offset` is a pre-tokenizer piece boundary of `segment`.
    fn piece_boundary(&self, segment: &str, offset: usize) -> bool {
        // The pieces cover every byte, so a boundary is where one piece ends.
        if offset == 0 || offset == segment.len() {
            return true;
        }
        if offset > segment.len() || !segment.is_char_boundary(offset) {
            return false;
        }
        if self.fast_pretok.is_enabled() {
            let bytes = segment.as_bytes();
            if self.fast_pretok.is_safe_cut(bytes, offset) {
                return true;
            }
            let mut safe_before = 0usize;
            let mut back = offset - 1;
            while back > 0 {
                if self.fast_pretok.is_safe_cut(bytes, back) {
                    safe_before = back;
                    break;
                }
                back -= 1;
            }
            let mut safe_after = bytes.len();
            let mut fwd = offset + 1;
            while fwd < bytes.len() {
                if self.fast_pretok.is_safe_cut(bytes, fwd) {
                    safe_after = fwd;
                    break;
                }
                fwd += 1;
            }
            let target = offset - safe_before;
            return matches!(
                self.visit_pieces(&segment[safe_before..safe_after], &mut |piece| {
                    if piece.end < target {
                        ControlFlow::Continue(())
                    } else {
                        ControlFlow::Break(piece.end == target)
                    }
                }),
                ControlFlow::Break(true)
            );
        }
        matches!(
            self.visit_pieces(segment, &mut |piece| {
                if piece.end < offset {
                    ControlFlow::Continue(())
                } else {
                    ControlFlow::Break(piece.end == offset)
                }
            }),
            ControlFlow::Break(true)
        )
    }

    /// Whether `at` is a prompt cut: a special-token boundary, `0`,
    /// `text.len()`, or a piece boundary inside a plain segment.
    fn is_prompt_cut(
        &self,
        text: &str,
        special_ranges: &[std::ops::Range<usize>],
        at: usize,
    ) -> bool {
        if at == 0 || at == text.len() {
            return true;
        }
        let mut segment_start = 0;
        for range in special_ranges {
            if at < range.start {
                return self.piece_boundary(&text[segment_start..range.start], at - segment_start);
            }
            if at == range.start || at == range.end {
                return true;
            }
            if at < range.end {
                return false;
            }
            segment_start = range.end;
        }
        self.piece_boundary(&text[segment_start..], at - segment_start)
    }

    #[inline]
    fn encode_segment_pieces<'a>(
        &self,
        segment: &'a str,
        cache: &mut PieceCache<'a>,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        if let Some(res) = self.try_encode_byte_level_segment_avx2(segment, cache, out) {
            return res;
        }
        let flow = if !self.sentencepiece {
            let seg_bytes = segment.as_bytes();
            self.visit_pieces(segment, &mut |piece| match self.encode_byte_level_piece(
                &seg_bytes[piece.start..piece.end],
                cache,
                out,
            ) {
                Ok(()) => ControlFlow::Continue(()),
                Err(error) => ControlFlow::Break(error),
            })
        } else {
            self.visit_pieces(segment, &mut |piece| match self.encode_sentencepiece_piece(
                &segment[piece],
                cache,
                out,
            ) {
                Ok(()) => ControlFlow::Continue(()),
                Err(error) => ControlFlow::Break(error),
            })
        };
        match flow {
            ControlFlow::Continue(()) => Ok(()),
            ControlFlow::Break(error) => Err(error),
        }
    }

    #[inline]
    fn encode_segment_pieces_with_edges<'a>(
        &self,
        segment: &'a str,
        base: usize,
        cache: &mut PieceCache<'a>,
        buf: &mut PromptBuffer,
    ) -> Result<()> {
        if let Some(res) =
            self.try_encode_byte_level_segment_with_edges_avx2(segment, base, cache, buf)
        {
            return res;
        }
        let flow = if !self.sentencepiece {
            let seg_bytes = segment.as_bytes();
            self.visit_pieces(segment, &mut |piece| {
                if let Err(error) = self.encode_byte_level_piece(
                    &seg_bytes[piece.start..piece.end],
                    cache,
                    &mut buf.ids,
                ) {
                    return ControlFlow::Break(error);
                }
                buf.edges.push((base + piece.end, buf.ids.len()));
                ControlFlow::Continue(())
            })
        } else {
            self.visit_pieces(segment, &mut |piece| {
                if let Err(error) =
                    self.encode_sentencepiece_piece(&segment[piece.clone()], cache, &mut buf.ids)
                {
                    return ControlFlow::Break(error);
                }
                buf.edges.push((base + piece.end, buf.ids.len()));
                ControlFlow::Continue(())
            })
        };
        match flow {
            ControlFlow::Continue(()) => Ok(()),
            ControlFlow::Break(error) => Err(error),
        }
    }

    /// Encode one pre-tokenizer piece with verified direct-vocab shortcut and
    /// lock-free thread-local + per-call memoization.
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline(always)]
    fn encode_piece_cached<'a>(
        &self,
        piece: &'a str,
        cache: &mut PieceCache<'a>,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        if !self.sentencepiece {
            self.encode_byte_level_piece(piece.as_bytes(), cache, out)
        } else {
            self.encode_sentencepiece_piece(piece, cache, out)
        }
    }

    /// Byte-level BPE piece hot path operating directly on raw UTF-8 bytes
    /// without per-piece `str::is_char_boundary` checks and reusing the hash
    /// computed by [`DirectVocab::get_or_hash`] on multi-ID fallbacks.
    #[inline(always)]
    fn encode_byte_level_piece<'a>(
        &self,
        bytes: &'a [u8],
        cache: &mut PieceCache<'a>,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        let len = bytes.len();
        if len == 0 {
            return Ok(());
        }
        if len == 1 {
            let direct = self.byte_direct[bytes[0] as usize];
            if direct != NO_DIRECT {
                out.push(direct);
                return Ok(());
            }
            return self.encode_byte_level_fallback(
                bytes,
                avalanche_hash(bytes) as usize,
                cache,
                out,
            );
        }
        if len == 2 && (bytes[0] | bytes[1]) < 128 {
            if let Some(&entry) = self
                .ascii_pair
                .get(((bytes[0] as usize) << 7) | (bytes[1] as usize))
            {
                if entry < ASCII_PAIR_SPLIT {
                    out.push(entry);
                    return Ok(());
                }
                if entry == ASCII_PAIR_SPLIT {
                    out.push(self.byte_direct[bytes[0] as usize]);
                    out.push(self.byte_direct[bytes[1] as usize]);
                    return Ok(());
                }
            }
        }
        match self.direct_vocab.get_or_hash(bytes) {
            Ok(id) => {
                out.push(id);
                Ok(())
            }
            Err(hash) => self.encode_byte_level_fallback(bytes, hash, cache, out),
        }
    }

    #[inline(always)]
    fn encode_cached_miss<'a>(
        &self,
        bytes: &'a [u8],
        hash: usize,
        cache: &mut PieceCache<'a>,
        out: &mut Vec<u32>,
        encode: impl FnOnce(&mut Vec<u32>, &mut Vec<u32>) -> Result<()>,
    ) -> Result<()> {
        if bytes.len() <= INLINE_PIECE_MAX_BYTES && cache.allows_tl() {
            if !cache.slots.is_empty() {
                let index = hash & (cache.slots.len() - 1);
                if let Some((_, ids)) = cache.slots[index].as_ref().filter(|(key, _)| *key == bytes)
                {
                    out.extend_from_within(ids.clone());
                    return Ok(());
                }
            }
            let start = out.len();
            let handled = tl_get_or_encode(self.uid, hash, bytes, out, |dst| {
                encode(&mut cache.syms, dst)
            })?;
            if handled {
                return Ok(());
            }
            // Rare short piece that emitted > 6 IDs: remember in per-call overflow slots.
            if cache.slots.is_empty() {
                cache.slots = vec![None; cache.slot_count];
            }
            let index = hash & (cache.slots.len() - 1);
            cache.slots[index] = Some((bytes, start..out.len()));
            return Ok(());
        }
        if cache.slots.is_empty() {
            cache.slots = vec![None; cache.slot_count];
        }
        let index = hash & (cache.slots.len() - 1);
        let slot = &mut cache.slots[index];
        if let Some((_, ids)) = slot.as_ref().filter(|(key, _)| *key == bytes) {
            out.extend_from_within(ids.clone());
        } else {
            let start = out.len();
            encode(&mut cache.syms, out)?;
            *slot = Some((bytes, start..out.len()));
        }
        Ok(())
    }

    // Keep the cache-entry and merge machinery off the single-ID path.
    #[inline(never)]
    fn encode_byte_level_fallback<'a>(
        &self,
        bytes: &'a [u8],
        hash: usize,
        cache: &mut PieceCache<'a>,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        self.encode_cached_miss(bytes, hash, cache, out, |syms, dst| {
            self.encode_byte_level_into(bytes, syms, dst)
        })
    }

    #[inline(never)]
    fn encode_sentencepiece_piece<'a>(
        &self,
        piece: &'a str,
        cache: &mut PieceCache<'a>,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        let bytes = piece.as_bytes();
        if bytes.is_empty() {
            return Ok(());
        }
        let hash = avalanche_hash(bytes) as usize;
        self.encode_cached_miss(bytes, hash, cache, out, |syms, dst| {
            self.encode_sentencepiece_into(piece, syms, dst)
        })
    }

    #[inline(always)]
    fn emit_merged_syms(&self, syms: &[u32], out: &mut Vec<u32>) -> Result<()> {
        for &sym in syms {
            if sym & RAW_CHAR_BIT != 0 {
                let c = char::from_u32(sym & !RAW_CHAR_BIT).unwrap_or('\u{fffd}');
                if self.byte_fallback {
                    let mut buf = [0u8; 4];
                    let encoded = c.encode_utf8(&mut buf);
                    for &b in encoded.as_bytes() {
                        let id = self.byte_fallback_ids[b as usize].ok_or_else(|| {
                            Error::Container(format!("tokenizer has no byte token <0x{b:02X}>"))
                        })?;
                        out.push(id);
                    }
                } else {
                    let one = c.to_string();
                    return Err(Error::Container(format!(
                        "tokenizer has no id for symbol {one:?}"
                    )));
                }
                continue;
            }
            let direct = self.sym_direct[sym as usize];
            if direct != NO_DIRECT {
                out.push(direct);
            } else {
                match self.sym_fallback.get(&sym) {
                    Some(Ok(ids)) => out.extend_from_slice(ids),
                    Some(Err(msg)) => return Err(Error::Container(msg.clone())),
                    None => {
                        return Err(Error::Container(format!(
                            "tokenizer has no fallback entry for symbol {sym}"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Encode one byte-level BPE piece through precompiled integer-ID merges.
    #[inline]
    fn encode_byte_level_into(
        &self,
        bytes: &[u8],
        syms: &mut Vec<u32>,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        let len = bytes.len();
        if len <= 32 {
            let mut stack = [0u32; 32];
            for (dst, &b) in stack[..len].iter_mut().zip(bytes) {
                *dst = self.byte_sym[b as usize];
            }
            let out_len = self.pair_merges.merge_slice_small(&mut stack, len);
            return self.emit_merged_syms(&stack[..out_len], out);
        }
        syms.clear();
        for &b in bytes {
            syms.push(self.byte_sym[b as usize]);
        }
        merge_by_rank(syms, &self.pair_merges);
        self.emit_merged_syms(syms, out)
    }

    /// Encode one SentencePiece pre-tokenizer piece through char-symbol BPE.
    fn encode_sentencepiece_into(
        &self,
        piece: &str,
        syms: &mut Vec<u32>,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        syms.clear();
        // The normalizer's job: a space is the SentencePiece marker.
        for c in piece.chars() {
            let mapped = if c == ' ' { '\u{2581}' } else { c };
            match self.char_sym.get(&mapped) {
                Some(&sym) => syms.push(sym),
                None => syms.push(RAW_CHAR_BIT | (mapped as u32)),
            }
        }
        merge_by_rank(syms, &self.pair_merges);
        self.emit_merged_syms(syms, out)
    }

    /// Encode a rendered prompt with explicit special-token byte ranges.
    ///
    /// Each range must hold the exact spelling of an added token; the text
    /// between ranges is plain text and is tokenized without the added
    /// vocabulary, so a special-token spelling inside a user message, tool
    /// result or tool argument stays ordinary text. This is the reference
    /// contract: rendering shares the buffer with ordinary content, so only
    /// ranges the renderer marked are control tokens.
    ///
    /// A package whose signed contract names a control token's id may spell
    /// that id differently from the renderer. Use
    /// [`Self::encode_prompt_with_declared`] there; the spelling lookup in
    /// this function would refuse a valid package.
    pub fn encode_prompt(
        &self,
        text: &str,
        special_ranges: &[std::ops::Range<usize>],
    ) -> Result<Vec<u32>> {
        Ok(self
            .encode_prompt_slice(text, special_ranges, 0, &[], usize::MAX)?
            .ids)
    }

    /// [`Self::encode_prompt`] and the token index at every cut.
    ///
    /// The edges are `(byte offset, token index)` at `0`, at each range start
    /// and end, at each pre-tokenizer piece start and end, and at
    /// `text.len()`, ascending. Every segment between special tokens is
    /// encoded on its own and every piece of a plain segment is encoded on its
    /// own, so an edge is exactly where a caller may cut the prompt: ids for
    /// `text[..edge]` followed by ids for `text[edge..]` are the whole
    /// prompt's ids. Session reuse uses this to tokenize only the bytes a turn
    /// appended (`encode_prompt_from`).
    pub fn encode_prompt_with_edges(
        &self,
        text: &str,
        special_ranges: &[std::ops::Range<usize>],
    ) -> Result<PromptEncoding> {
        self.encode_prompt_with_edges_declared(text, special_ranges, &[])
    }

    /// [`Self::encode_prompt_with_edges`], recording pre-tokenizer piece edges
    /// only for plain segments overlapping `piece_edges_from..` and keeping
    /// structural segment edges (`0`, each range start/end, `text.len()`)
    /// everywhere else.
    ///
    /// Used by the admission token cache on a cold miss: earlier turns can only
    /// be cut at special-token boundaries, while a consecutive user turn with
    /// no assistant reply cuts at a piece boundary inside the final plain
    /// segment before the generation header. Omitting interior piece edges cuts
    /// cached entry bytes by ~2.5x without changing any token id or valid cut.
    pub fn encode_prompt_with_tail_edges(
        &self,
        text: &str,
        special_ranges: &[std::ops::Range<usize>],
        piece_edges_from: usize,
    ) -> Result<PromptEncoding> {
        let encoded = self.encode_prompt_slice(text, special_ranges, 0, &[], piece_edges_from)?;
        Ok(PromptEncoding {
            ids: encoded.ids,
            edges: encoded.edges,
        })
    }

    /// [`Self::encode_prompt`] with ids the package declares for named
    /// control-token ranges.
    ///
    /// A range in `declared` emits its declared id instead of looking the
    /// range's spelling up in the added vocabulary. The contract's id is
    /// authoritative because a package may spell a token differently from the
    /// encoder that rendered it: the live checkpoint spells the declared
    /// image-placeholder id 129264 `<｜deepseek_image｜>`, while the pinned
    /// recipe spells the same id `<｜image｜>`. A spelling lookup is only a
    /// cross-check here; it may not refuse a package whose id is present.
    ///
    /// The id must name a token this tokenizer can decode. A declared id this
    /// tokenizer does not carry is refused, because the prompt could not be
    /// staged or decoded; every declared range must also be one of
    /// `special_ranges`.
    pub fn encode_prompt_with_declared(
        &self,
        text: &str,
        special_ranges: &[std::ops::Range<usize>],
        declared: &[DeclaredControl],
    ) -> Result<Vec<u32>> {
        Ok(self
            .encode_prompt_slice(text, special_ranges, 0, declared, usize::MAX)?
            .ids)
    }

    fn encode_prompt_with_edges_declared(
        &self,
        text: &str,
        special_ranges: &[std::ops::Range<usize>],
        declared: &[DeclaredControl],
    ) -> Result<PromptEncoding> {
        let encoded = self.encode_prompt_slice(text, special_ranges, 0, declared, 0)?;
        Ok(PromptEncoding {
            ids: encoded.ids,
            edges: encoded.edges,
        })
    }

    /// Shared encoder for whole prompts and suffix cuts (`start..text.len()`).
    ///
    /// Plain segments between special-token ranges are independent BPE inputs.
    /// When the slice's total plain bytes reach [`PARALLEL_SEGMENT_BYTES`] and
    /// multiple segments are present, whole segments (pre-tokenization and BPE)
    /// are encoded in parallel across scoped threads — multi-turn agent prompts
    /// rarely have any single segment >= 32 KiB, so segment-only threading left
    /// 98%+ of their plain segments sequential. When fewer segments exist than
    /// twice the thread count, any single large segment still parallelizes over
    /// its own pieces.
    fn encode_prompt_slice<'a>(
        &self,
        text: &'a str,
        special_ranges: &[std::ops::Range<usize>],
        start: usize,
        declared: &[DeclaredControl],
        piece_edges_from: usize,
    ) -> Result<PromptSuffix> {
        let (plain_bytes, plain_count) =
            self.check_special_ranges_and_count(text, special_ranges, start)?;
        if !declared.is_empty() {
            self.check_declared_controls(special_ranges, declared)?;
        }
        if start > 0 {
            if !text.is_char_boundary(start) {
                return Err(Error::Container(
                    "the prompt start must lie on a character boundary".into(),
                ));
            }
            if !self.is_prompt_cut(text, special_ranges, start) {
                return Err(Error::Container(format!(
                    "the prompt start byte {start} is not an edge of the rendered structure"
                )));
            }
        }

        let declared_map = if !declared.is_empty() {
            let mut map = HashMap::with_capacity(declared.len());
            for control in declared {
                map.entry((control.range.start, control.range.end))
                    .or_insert(control.id);
            }
            Some(map)
        } else {
            None
        };

        let threads = segment_threads(plain_bytes);
        let want_groups =
            threads > 1 && (self.fast_pretok.is_enabled() || plain_count >= threads * 2);
        let split_pretok = if self.fast_pretok.is_enabled() {
            self.fast_pretok
        } else {
            FastPretok::None
        };

        // Single-pass `items`/`groups` construction with a 2-slot MRU cache for
        // repeated control spellings (e.g. `<｜User｜>` / `<｜Assistant｜>`),
        // eliminating both the double `Vec<PromptItem>` copy and thousands of
        // redundant `added_by_content` hash lookups on long multi-turn prompts.
        let mut flat: Vec<PromptItem<'_>> =
            Vec::with_capacity(special_ranges.len().saturating_mul(2) + threads + 1);
        let mut groups: Vec<Range<usize>> = if want_groups {
            Vec::with_capacity(threads)
        } else {
            Vec::new()
        };
        let mut rem_bytes = plain_bytes;
        let mut rem_groups = if want_groups { threads } else { 1 };
        let mut group_start = 0usize;
        let mut acc = 0usize;
        let mut max_group = 0usize;
        let mut budget = next_group_budget(rem_bytes, rem_groups);

        let close_group = |flat_len: usize,
                           group_start: &mut usize,
                           acc: &mut usize,
                           rem_bytes: &mut usize,
                           rem_groups: &mut usize,
                           max_group: &mut usize,
                           budget: &mut usize,
                           groups: &mut Vec<Range<usize>>| {
            groups.push(*group_start..flat_len);
            *max_group = (*max_group).max(*acc);
            *rem_bytes = rem_bytes.saturating_sub(*acc);
            *rem_groups -= 1;
            *group_start = flat_len;
            *acc = 0;
            *budget = next_group_budget(*rem_bytes, *rem_groups);
        };

        let push_plain = |mut base: usize,
                          mut seg: &'a str,
                          edge_end: bool,
                          record_pieces: bool,
                          flat: &mut Vec<PromptItem<'a>>,
                          groups: &mut Vec<Range<usize>>,
                          group_start: &mut usize,
                          acc: &mut usize,
                          rem_bytes: &mut usize,
                          rem_groups: &mut usize,
                          max_group: &mut usize,
                          budget: &mut usize| {
            if seg.is_empty() {
                return;
            }
            let mut edge_start = true;
            if want_groups {
                while *rem_groups > 1 && *acc + seg.len() > *budget {
                    let need = budget.saturating_sub(*acc);
                    if need == 0 {
                        if flat.len() > *group_start {
                            close_group(
                                flat.len(),
                                group_start,
                                acc,
                                rem_bytes,
                                rem_groups,
                                max_group,
                                budget,
                                groups,
                            );
                            continue;
                        }
                        break;
                    }
                    if let Some(cut) = split_pretok.safe_cut_near(seg, need) {
                        flat.push(PromptItem::Plain {
                            base,
                            text: &seg[..cut],
                            edge_start,
                            edge_end: false,
                            record_pieces,
                        });
                        *acc += cut;
                        base += cut;
                        seg = &seg[cut..];
                        edge_start = false;
                        close_group(
                            flat.len(),
                            group_start,
                            acc,
                            rem_bytes,
                            rem_groups,
                            max_group,
                            budget,
                            groups,
                        );
                    } else if *acc > 0 && flat.len() > *group_start {
                        close_group(
                            flat.len(),
                            group_start,
                            acc,
                            rem_bytes,
                            rem_groups,
                            max_group,
                            budget,
                            groups,
                        );
                    } else {
                        break;
                    }
                }
            }
            if !seg.is_empty() {
                let len = seg.len();
                flat.push(PromptItem::Plain {
                    base,
                    text: seg,
                    edge_start,
                    edge_end,
                    record_pieces,
                });
                *acc += len;
                if want_groups && *rem_groups > 1 && *acc >= *budget {
                    close_group(
                        flat.len(),
                        group_start,
                        acc,
                        rem_bytes,
                        rem_groups,
                        max_group,
                        budget,
                        groups,
                    );
                }
            }
        };

        let mut cursor = start;
        let mut mru0: (&str, u32) = ("", 0);
        let mut mru1: (&str, u32) = ("", 0);
        for range in special_ranges {
            if range.end <= start {
                continue;
            }
            let seg = &text[cursor..range.start];
            if !seg.is_empty() {
                push_plain(
                    cursor,
                    seg,
                    true,
                    cursor + seg.len() > piece_edges_from,
                    &mut flat,
                    &mut groups,
                    &mut group_start,
                    &mut acc,
                    &mut rem_bytes,
                    &mut rem_groups,
                    &mut max_group,
                    &mut budget,
                );
            }
            let spelling = &text[range.clone()];
            let id = if declared_map.is_none() {
                if !mru0.0.is_empty() && mru0.0 == spelling {
                    mru0.1
                } else if !mru1.0.is_empty() && mru1.0 == spelling {
                    std::mem::swap(&mut mru0, &mut mru1);
                    mru0.1
                } else {
                    let resolved = self.added_id(spelling)?;
                    mru1 = mru0;
                    mru0 = (spelling, resolved);
                    resolved
                }
            } else {
                self.control_id_with_map(spelling, range, declared_map.as_ref())?
            };
            flat.push(PromptItem::Control {
                start: range.start,
                end: range.end,
                id,
            });
            cursor = range.end;
        }
        let tail = &text[cursor..];
        if !tail.is_empty() {
            push_plain(
                cursor,
                tail,
                true,
                cursor + tail.len() > piece_edges_from,
                &mut flat,
                &mut groups,
                &mut group_start,
                &mut acc,
                &mut rem_bytes,
                &mut rem_groups,
                &mut max_group,
                &mut budget,
            );
        }
        if want_groups && group_start < flat.len() {
            groups.push(group_start..flat.len());
            max_group = max_group.max(acc);
        }

        if want_groups
            && groups.len() >= 2
            && (!self.fast_pretok.is_enabled() || max_group <= plain_bytes * 3 / 4)
        {
            return self.encode_prompt_items_parallel(&flat, &groups, start, text.len());
        }
        let items = flat;

        let mut buf = PromptBuffer {
            ids: Vec::with_capacity(plain_bytes / 3 + special_ranges.len()),
            edges: Vec::with_capacity(if piece_edges_from < text.len() {
                (text.len() - piece_edges_from) / 3 + special_ranges.len().saturating_mul(2) + 2
            } else {
                special_ranges.len().saturating_mul(2) + 2
            }),
        };
        buf.edges.push((start, 0));
        let mut cache = PieceCache::with_capacity(plain_bytes / 8);
        for item in &items {
            match *item {
                PromptItem::Plain {
                    base,
                    text: seg,
                    edge_start,
                    edge_end,
                    record_pieces,
                } => {
                    self.encode_segment_edges_cached(
                        seg,
                        base,
                        edge_start,
                        edge_end,
                        record_pieces,
                        threads > 1,
                        &mut cache,
                        &mut buf,
                    )?;
                }
                PromptItem::Control {
                    start: rstart,
                    end: rend,
                    id,
                } => {
                    push_edge(&mut buf.edges, rstart, buf.ids.len());
                    buf.ids.push(id);
                    push_edge(&mut buf.edges, rend, buf.ids.len());
                }
            }
        }
        push_edge(&mut buf.edges, text.len(), buf.ids.len());
        Ok(PromptSuffix {
            ids: buf.ids,
            edges: buf.edges,
        })
    }

    fn encode_prompt_items_parallel(
        &self,
        flat: &[PromptItem<'_>],
        groups: &[Range<usize>],
        start: usize,
        text_len: usize,
    ) -> Result<PromptSuffix> {
        let mut out = Vec::new();
        let mut edges = vec![(start, 0)];
        worker_pool::try_run_slot_prompt(groups.len(), &mut out, &mut edges, |gi, ids, ed| {
            let group = &flat[groups[gi].clone()];
            let mut group_bytes = 0usize;
            let mut edge_bytes = 0usize;
            for item in group {
                if let PromptItem::Plain {
                    text,
                    record_pieces,
                    ..
                } = item
                {
                    group_bytes += text.len();
                    if *record_pieces {
                        edge_bytes += text.len();
                    }
                }
            }
            let mut buf = PromptBuffer {
                ids: std::mem::take(ids),
                edges: std::mem::take(ed),
            };
            let want_ids = group_bytes / 3 + group.len();
            if buf.ids.capacity() < want_ids {
                buf.ids.reserve(want_ids);
            }
            let want_edges = edge_bytes / 3 + group.len().saturating_mul(2) + 2;
            if buf.edges.capacity() < want_edges {
                buf.edges.reserve(want_edges);
            }
            let mut cache = PieceCache::with_capacity(group_bytes / 8);
            let mut res = Ok(());
            for item in group {
                match *item {
                    PromptItem::Plain {
                        base,
                        text: seg,
                        edge_start,
                        edge_end,
                        record_pieces,
                    } => {
                        if let Err(err) = self.encode_segment_edges_cached(
                            seg,
                            base,
                            edge_start,
                            edge_end,
                            record_pieces,
                            false,
                            &mut cache,
                            &mut buf,
                        ) {
                            res = Err(err);
                            break;
                        }
                    }
                    PromptItem::Control {
                        start: rstart,
                        end: rend,
                        id,
                    } => {
                        push_edge(&mut buf.edges, rstart, buf.ids.len());
                        buf.ids.push(id);
                        push_edge(&mut buf.edges, rend, buf.ids.len());
                    }
                }
            }
            *ids = buf.ids;
            *ed = buf.edges;
            res
        })?;
        push_edge(&mut edges, text_len, out.len());
        Ok(PromptSuffix { ids: out, edges })
    }

    /// Every declared range must be a control range the renderer marked;
    /// otherwise the declaration is a caller bug and would be silently
    /// ignored.
    fn check_declared_controls(
        &self,
        special_ranges: &[std::ops::Range<usize>],
        declared: &[DeclaredControl],
    ) -> Result<()> {
        for control in declared {
            if special_ranges
                .binary_search_by_key(&(control.range.start, control.range.end), |r| {
                    (r.start, r.end)
                })
                .is_err()
            {
                return Err(Error::Container(format!(
                    "declared control-token id {} names byte range {:?}, which is not a \
                     control-token range",
                    control.id, control.range
                )));
            }
        }
        Ok(())
    }

    /// The id one control range emits: the declared id when the package names
    /// one, otherwise the spelling's added-vocabulary id.
    fn control_id_with_map(
        &self,
        spelling: &str,
        range: &std::ops::Range<usize>,
        declared: Option<&HashMap<(usize, usize), u32>>,
    ) -> Result<u32> {
        let Some(&declared_id) = declared.and_then(|map| map.get(&(range.start, range.end))) else {
            return self.added_id(spelling);
        };
        // The declared id is authoritative. The tokenizer's spelling for it is
        // only a cross-check: the live checkpoint and the pinned recipe spell
        // the same image-placeholder id differently, and neither is invalid.
        if self.token(declared_id).is_none() {
            return Err(Error::Container(format!(
                "the package declares control-token id {} for {spelling:?}, but its tokenizer \
                 has no such token",
                declared_id
            )));
        }
        Ok(declared_id)
    }

    /// Every byte offset at which `text` may be cut without re-tokenizing the
    /// bytes before it, up to `limit`.
    ///
    /// The set is `0`, every special-token range start and end, and every
    /// pre-tokenizer piece boundary at or below `limit` (plus `text.len()`
    /// when `limit` reaches it). It is computed without encoding any piece, so
    /// an admission cache can resolve a candidate cut before deciding to
    /// encode a suffix. Offsets are ascending and duplicate-free.
    pub fn prompt_cut_offsets(
        &self,
        text: &str,
        special_ranges: &[std::ops::Range<usize>],
        limit: usize,
    ) -> Result<Vec<usize>> {
        self.prompt_cut_offsets_from(text, special_ranges, 0, limit)
    }

    /// [`Self::prompt_cut_offsets`] for the region at or after `from`.
    ///
    /// `from` must itself be a cut (`0`, `text.len()`, a special-range
    /// start/end, or a piece boundary). Every returned offset is still a cut
    /// of the whole text; offsets before `from` are omitted. A caller that has
    /// already proved a structural prefix uses this to scan only the bytes
    /// after it, instead of re-running the pre-tokenizer over the entire
    /// prompt just to find a boundary near the appended turn.
    pub fn prompt_cut_offsets_from(
        &self,
        text: &str,
        special_ranges: &[std::ops::Range<usize>],
        from: usize,
        limit: usize,
    ) -> Result<Vec<usize>> {
        self.check_special_ranges(text, special_ranges)?;
        if from > text.len() || !text.is_char_boundary(from) {
            return Err(Error::Container(
                "the prompt cut start must lie on a character boundary".into(),
            ));
        }
        if !self.is_prompt_cut(text, special_ranges, from) {
            return Err(Error::Container(format!(
                "the prompt cut start byte {from} is not an edge of the rendered structure"
            )));
        }
        let limit = limit.clamp(from, text.len());
        let mut out = Vec::new();
        push_offset(&mut out, from);
        let mut start = from;
        for range in special_ranges {
            if range.end <= from {
                continue;
            }
            // `from` is a cut, so it lies at or before this range's start.
            self.segment_cut_offsets(&text[start..range.start], start, limit, &mut out);
            if range.start > limit {
                return Ok(out);
            }
            push_offset(&mut out, range.start);
            if range.end > limit {
                return Ok(out);
            }
            push_offset(&mut out, range.end);
            start = range.end;
        }
        if start < limit {
            self.segment_cut_offsets(&text[start..], start, limit, &mut out);
        }
        if limit == text.len() {
            push_offset(&mut out, text.len());
        }
        Ok(out)
    }

    /// Shortest prefix of `segment` of length `>= end` ending on a provably
    /// exact piece boundary (or `segment.len()`), so callers that only inspect
    /// pieces through `end` never scan or `is_ascii()`-check a huge trailing tail.
    fn prefix_covering<'a>(&self, segment: &'a str, end: usize) -> &'a str {
        if !self.fast_pretok.is_enabled() || end >= segment.len() {
            return segment;
        }
        let bytes = segment.as_bytes();
        let mut safe_end = end.max(1);
        while safe_end < bytes.len() && !self.fast_pretok.is_safe_cut(bytes, safe_end) {
            safe_end += 1;
        }
        &segment[..safe_end]
    }

    /// The piece boundaries of one plain segment at or below `limit`.
    ///
    /// A match that runs past `limit` contributes its start only: the
    /// truncated end is not a piece boundary, so it is not reported.
    fn segment_cut_offsets(&self, segment: &str, base: usize, limit: usize, out: &mut Vec<usize>) {
        let end = segment.len().min(limit.saturating_sub(base));
        if end == 0 {
            return;
        }
        let inspected = self.prefix_covering(segment, end);
        out.reserve(end / 3 + 2);
        let _ = self.visit_pieces(inspected, &mut |piece| {
            if piece.start >= end {
                return ControlFlow::Break(());
            }
            push_offset(out, base + piece.start);
            if piece.end > end {
                return ControlFlow::Break(());
            }
            push_offset(out, base + piece.end);
            ControlFlow::Continue(())
        });
        if end == segment.len() {
            push_offset(out, base + segment.len());
        }
    }

    /// The furthest pre-tokenizer piece boundary inside `segment` at or below
    /// `limit` that also appears in `allowed_cuts` (at `base + offset`), and
    /// how many tokens `segment[..offset]` encodes to.
    ///
    /// Used by the admission cache when two prompts diverge mid-segment inside
    /// an earlier turn whose interior piece edges were not kept resident: only
    /// that one plain segment's prefix up to the cut is inspected.
    pub fn plain_segment_cut(
        &self,
        segment: &str,
        base: usize,
        limit: usize,
        allowed_cuts: &[usize],
    ) -> Result<Option<(usize, usize)>> {
        let end = segment.len().min(limit);
        if end == 0 {
            return Ok(None);
        }
        let inspected = self.prefix_covering(segment, end);
        let mut pieces = Vec::new();
        let mut best_count = 0usize;
        let mut best_end = 0usize;
        let _ = self.visit_pieces(inspected, &mut |piece| {
            if piece.start >= end {
                return ControlFlow::Break(());
            }
            if piece.end > end {
                return ControlFlow::Break(());
            }
            pieces.push(piece.clone());
            if allowed_cuts.binary_search(&(base + piece.end)).is_ok() {
                best_count = pieces.len();
                best_end = piece.end;
            }
            ControlFlow::Continue(())
        });
        if best_count == 0 {
            return Ok(None);
        }
        let mut ids = Vec::with_capacity(best_count);
        let mut cache = PieceCache::with_capacity(best_count);
        if !self.sentencepiece {
            let seg_bytes = segment.as_bytes();
            for piece in &pieces[..best_count] {
                self.encode_byte_level_piece(
                    &seg_bytes[piece.start..piece.end],
                    &mut cache,
                    &mut ids,
                )?;
            }
        } else {
            for piece in &pieces[..best_count] {
                self.encode_sentencepiece_piece(&segment[piece.clone()], &mut cache, &mut ids)?;
            }
        }
        Ok(Some((base + best_end, ids.len())))
    }

    /// [`Self::encode_prompt`], also reporting the token index at `boundary`.
    ///
    /// `boundary` is a byte offset that must be a segment edge: `0`, the start
    /// or end of one of `special_ranges`, or `text.len()`. The reported index
    /// is the number of tokens the text before `boundary` encodes to, which is
    /// exactly the prefix a client that re-renders the same bytes reproduces.
    /// Asking for it here costs nothing: the segments are already encoded in
    /// this order, and a boundary inside a special token (which no renderer's
    /// structure edge can be) is an error rather than a silently split token.
    pub fn encode_prompt_split(
        &self,
        text: &str,
        special_ranges: &[std::ops::Range<usize>],
        boundary: usize,
    ) -> Result<(Vec<u32>, usize)> {
        let encoding = self.encode_prompt_with_tail_edges(text, special_ranges, usize::MAX)?;
        match encoding
            .edges
            .binary_search_by_key(&boundary, |(byte, _)| *byte)
        {
            Ok(index) => Ok((encoding.ids, encoding.edges[index].1)),
            Err(_) => {
                // Fall back to full piece edges only when a caller passed a
                // non-structural boundary (never reached by segment-edge callers).
                let full = self.encode_prompt_with_edges(text, special_ranges)?;
                match full
                    .edges
                    .binary_search_by_key(&boundary, |(byte, _)| *byte)
                {
                    Ok(index) => Ok((full.ids, full.edges[index].1)),
                    Err(_) => Err(Error::Container(format!(
                        "the replay boundary byte {boundary} is not an edge of the rendered structure"
                    ))),
                }
            }
        }
    }

    /// [`Self::encode_prompt`] for the pieces at or after `start`.
    ///
    /// `start` must be a prompt cut: `0`, `text.len()`, a start or end of one
    /// of `special_ranges`, or a pre-tokenizer piece boundary inside a plain
    /// segment ([`Self::prompt_cut_offsets`]). Every segment between special
    /// tokens is encoded on its own and every piece of a plain segment is
    /// encoded on its own, so the ids of the pieces before `start` followed by
    /// these ids are exactly [`Self::encode_prompt`]'s output for the same
    /// text. A byte inside a piece is still refused, because the merge table
    /// can look across it. The returned edges are absolute byte offsets with
    /// token indices that count only the returned ids, so a caller that
    /// already encoded the prefix can rebase them by its prefix length.
    pub fn encode_prompt_from(
        &self,
        text: &str,
        special_ranges: &[std::ops::Range<usize>],
        start: usize,
    ) -> Result<PromptSuffix> {
        self.encode_prompt_slice(text, special_ranges, start, &[], start)
    }

    /// Like [`Self::encode_prompt_from`], but record interior piece edges only
    /// in plain segments overlapping `piece_edges_from..`. The suffix start
    /// and all structural edges in the suffix are still returned.
    pub fn encode_prompt_from_with_tail_edges(
        &self,
        text: &str,
        special_ranges: &[std::ops::Range<usize>],
        start: usize,
        piece_edges_from: usize,
    ) -> Result<PromptSuffix> {
        self.encode_prompt_slice(
            text,
            special_ranges,
            start,
            &[],
            piece_edges_from.max(start),
        )
    }

    /// Like [`Self::encode_prompt_from_with_tail_edges`], on a suffix chunk
    /// covering logical bytes `chunk_base..chunk_base + chunk.len()` where
    /// `chunk_base` is `0` or the end of a preceding special range. Returned
    /// edge byte offsets are rebased into absolute prompt coordinates.
    pub fn encode_prompt_chunk_from_with_tail_edges(
        &self,
        chunk: &str,
        chunk_base: usize,
        abs_special_ranges: &[std::ops::Range<usize>],
        start: usize,
        piece_edges_from: usize,
    ) -> Result<PromptSuffix> {
        if chunk_base == 0 {
            return self.encode_prompt_from_with_tail_edges(
                chunk,
                abs_special_ranges,
                start,
                piece_edges_from,
            );
        }
        let chunk_end = chunk_base.saturating_add(chunk.len());
        if start < chunk_base || start > chunk_end {
            return Err(Error::Container(format!(
                "the prompt start byte {start} lies outside chunk {chunk_base}..{chunk_end}"
            )));
        }
        let mut stack: [std::ops::Range<usize>; 32] = std::array::from_fn(|_| 0..0);
        let mut stack_len = 0usize;
        let mut heap: Vec<std::ops::Range<usize>> = Vec::new();
        for r in abs_special_ranges {
            if r.end <= chunk_base {
                continue;
            }
            if r.start < chunk_base || r.end > chunk_end {
                return Err(Error::Container(
                    "special-token ranges must be ascending, disjoint and inside the prompt".into(),
                ));
            }
            let rel = (r.start - chunk_base)..(r.end - chunk_base);
            if heap.is_empty() && stack_len < stack.len() {
                stack[stack_len] = rel;
                stack_len += 1;
            } else {
                if heap.is_empty() {
                    heap.reserve(abs_special_ranges.len());
                    heap.extend_from_slice(&stack[..stack_len]);
                }
                heap.push(rel);
            }
        }
        let rel = if heap.is_empty() {
            &stack[..stack_len]
        } else {
            &heap
        };
        let mut out = self.encode_prompt_from_with_tail_edges(
            chunk,
            rel,
            start - chunk_base,
            piece_edges_from.saturating_sub(chunk_base),
        )?;
        for (byte, _) in &mut out.edges {
            *byte += chunk_base;
        }
        Ok(out)
    }

    /// The range rules shared by every prompt encoder: ascending, disjoint,
    /// inside the text, and on character boundaries. A malformed range table is
    /// refused before any segment is encoded, so a suffix encode reports the
    /// same refusal a full encode would.
    fn check_special_ranges(
        &self,
        text: &str,
        special_ranges: &[std::ops::Range<usize>],
    ) -> Result<()> {
        let _ = self.check_special_ranges_and_count(text, special_ranges, 0)?;
        Ok(())
    }

    fn check_special_ranges_and_count(
        &self,
        text: &str,
        special_ranges: &[std::ops::Range<usize>],
        slice_start: usize,
    ) -> Result<(usize, usize)> {
        let mut prev = 0usize;
        let mut cursor = slice_start;
        let mut plain_bytes = 0usize;
        let mut plain_count = 0usize;
        for range in special_ranges {
            if range.start < prev || range.end < range.start || range.end > text.len() {
                return Err(Error::Container(
                    "special-token ranges must be ascending, disjoint and inside the prompt".into(),
                ));
            }
            if !text.is_char_boundary(range.start) || !text.is_char_boundary(range.end) {
                return Err(Error::Container(
                    "special-token range boundaries must lie on character boundaries".into(),
                ));
            }
            if range.end > slice_start {
                if range.start > cursor {
                    plain_bytes += range.start - cursor;
                    plain_count += 1;
                }
                cursor = range.end;
            }
            prev = range.end;
        }
        if cursor < text.len() {
            plain_bytes += text.len() - cursor;
            plain_count += 1;
        }
        Ok((plain_bytes, plain_count))
    }

    /// The added-vocabulary id whose spelling is exactly `spelling`. The
    /// renderer's range table, not the text alone, is the provenance of a
    /// control token.
    fn added_id(&self, spelling: &str) -> Result<u32> {
        self.added_by_content.get(spelling).copied().ok_or_else(|| {
            Error::Container(format!(
                "special-token spelling {spelling:?} is not in the added vocabulary"
            ))
        })
    }

    /// Token ids → text. Added (special) tokens are emitted verbatim.
    /// Token ids → the text a client should see: the same as [`Self::decode`] with the
    /// added *special* tokens dropped.
    ///
    /// `decode` prints them on purpose - a prompt is built out of them, and a
    /// diagnostic that hides `<|im_start|>` cannot show what was staged. Model output is
    /// the other case: a package's end-of-turn id (`<|im_end|>`, `<end_of_turn>`) is a
    /// control token, and rendering it puts it in the answer.
    pub fn decode_visible(&self, ids: &[u32]) -> Result<String> {
        self.decoded.decode_ids(ids, true)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.decoded.decode_ids(ids, false)
    }
}

/// GPT-2's byte ↔ printable-character map (the same table every byte-level BPE
/// uses: 0..=255 minus the printable ranges get shifted above U+0100, so every
/// mapped character has codepoint `< 324`).
fn byte_tables() -> (Vec<char>, [u16; 324]) {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32)
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut cs: Vec<u32> = bs.clone();
    let mut n = 0u32;
    for b in 0..=255u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut enc = vec!['\0'; 256];
    let mut dec = [NO_BYTE_DEC; 324];
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).unwrap_or('\u{fffd}');
        enc[b as usize] = ch;
        dec[c as usize] = b as u16;
    }
    (enc, dec)
}

#[cfg(test)]
mod tests;
