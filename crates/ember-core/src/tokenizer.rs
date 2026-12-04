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
//! The tokenizer blob is **valid JSON as stored** — `{"version": "1.0",...}`,
//! no chat-template key — and its `offset + size` lands exactly on the end of
//! `flare.payload`, which is a useful check that the blob is not truncated.
//! It carries 248,044 vocabulary entries, 247,587 merges and 33 added tokens.
//!
//! Encoding is the standard pipeline: split on added tokens (they are matched
//! in the raw text), pre-tokenize the remainder with the file's own splits,
//! byte-level encode each piece, then merge by rank.
//!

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

/// Exact three-split pre-tokenizer sequence shipped by DeepSeek V4.1.
const DEEPSEEK_V41_SPLIT_0: &str = r"\p{N}{1,3}";
const DEEPSEEK_V41_SPLIT_1: &str = "[一-龥\u{3040}-ゟ゠-ヿ]+";
const DEEPSEEK_V41_SPLIT_2_LITERAL: &str = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";
const DEEPSEEK_V41_SPLIT_2_ESCAPED: &str = r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##;

fn is_deepseek_v41_splits(sources: &[&str]) -> bool {
    sources.len() == 3
        && sources[0] == DEEPSEEK_V41_SPLIT_0
        && sources[1] == DEEPSEEK_V41_SPLIT_1
        && (sources[2] == DEEPSEEK_V41_SPLIT_2_LITERAL
            || sources[2] == DEEPSEEK_V41_SPLIT_2_ESCAPED)
}

#[inline(always)]
fn is_ascii_punct_or_sym(b: u8) -> bool {
    matches!(b, b'!'..=b'/' | b':'..=b'@' | b'['..=b'`' | b'{'..=b'~')
}

#[inline(always)]
fn is_ascii_ws(b: u8) -> bool {
    matches!(b, b'\t' | b'\n' | 0x0b | 0x0c | b'\r' | b' ')
}

#[inline(always)]
fn is_ascii_non_ws_alnum(b: u8) -> bool {
    !is_ascii_ws(b) && !b.is_ascii_alphanumeric()
}

/// Recognized pre-tokenizer families that admit a single-pass ASCII state
/// machine and provably exact local cut boundaries across arbitrary UTF-8.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FastPretok {
    None,
    DeepSeekV41,
    /// Single-split GPT-4 / Qwen 2–3.8 / Llama 3 / `cl100k_base` regex family.
    Gpt4 {
        digit_max: u8,
        space_lookahead: bool,
    },
}

fn detect_gpt4_split(pat: &str) -> Option<FastPretok> {
    let rest = pat
        .strip_prefix("(?i:'s|'t|'re|'ve|'m|'ll|'d)|")
        .or_else(|| pat.strip_prefix("'(?i:[sdmt]|ll|ve|re)|"))?;
    let rest = rest
        .strip_prefix(r"[^\r\n\p{L}\p{N}]?")
        .or_else(|| rest.strip_prefix("[^\r\n\\p{L}\\p{N}]?"))?;
    let rest = rest
        .strip_prefix(r"[\p{L}\p{M}]+|")
        .or_else(|| rest.strip_prefix(r"\p{L}+|"))?;
    let (digit_max, rest) = if let Some(r) = rest.strip_prefix(r"\p{N}{1,3}|") {
        (3u8, r)
    } else if let Some(r) = rest.strip_prefix(r"\p{N}|") {
        (1u8, r)
    } else {
        return None;
    };
    let rest = rest
        .strip_prefix(r" ?[^\s\p{L}\p{M}\p{N}]+")
        .or_else(|| rest.strip_prefix(r" ?[^\s\p{L}\p{N}]+"))?;
    let rest = rest
        .strip_prefix(r"[\r\n]*|\s*[\r\n]+")
        .or_else(|| rest.strip_prefix("[\r\n]*|\\s*[\r\n]+"))?;
    let space_lookahead = match rest {
        r"|\s+(?!\S)|\s+" => true,
        r"|\s+" => false,
        _ => return None,
    };
    Some(FastPretok::Gpt4 {
        digit_max,
        space_lookahead,
    })
}

impl FastPretok {
    fn detect(sources: &[&str]) -> Self {
        if is_deepseek_v41_splits(sources) {
            return Self::DeepSeekV41;
        }
        if let [single] = sources {
            if let Some(gpt4) = detect_gpt4_split(single) {
                return gpt4;
            }
        }
        Self::None
    }

    #[inline(always)]
    fn is_enabled(self) -> bool {
        !matches!(self, Self::None)
    }

    #[inline(always)]
    fn is_safe_cut(self, bytes: &[u8], cut: usize) -> bool {
        match self {
            Self::None => false,
            Self::DeepSeekV41 => is_deepseek_safe_cut(bytes, cut),
            Self::Gpt4 { digit_max, .. } => is_gpt4_safe_cut(bytes, cut, digit_max),
        }
    }

    fn visit_ascii<B>(
        self,
        text: &str,
        base: usize,
        f: &mut impl FnMut(Range<usize>) -> ControlFlow<B>,
    ) -> ControlFlow<B> {
        match self {
            Self::DeepSeekV41 => visit_deepseek_ascii_pieces(text, base, f),
            Self::Gpt4 {
                digit_max,
                space_lookahead,
            } => visit_gpt4_ascii_pieces(text, base, digit_max, space_lookahead, f),
            Self::None => unreachable!("visit_ascii called with FastPretok::None"),
        }
    }

    /// Find up to `parts - 1` provably exact piece cut offsets inside `segment`.
    fn safe_chunk_cuts(self, segment: &str, parts: usize) -> Vec<usize> {
        let mut cuts = Vec::with_capacity(parts + 1);
        cuts.push(0);
        if parts > 1 && segment.len() >= 2 && self.is_enabled() {
            let bytes = segment.as_bytes();
            let step = segment.len().div_ceil(parts);
            for k in 1..parts {
                let mut cut = (k * step).clamp(1, bytes.len() - 1);
                let limit = ((k + 1) * step).min(bytes.len());
                while cut < limit {
                    if self.is_safe_cut(bytes, cut) {
                        if cut > *cuts.last().unwrap_or(&0) {
                            cuts.push(cut);
                        }
                        break;
                    }
                    cut += 1;
                }
            }
        }
        if *cuts.last().unwrap_or(&0) < segment.len() {
            cuts.push(segment.len());
        }
        cuts
    }
}

/// Exact single-pass pre-tokenizer for pure-ASCII slices under the GPT-4 /
/// Qwen 2–3.8 / Llama 3 (`cl100k_base`) single-split regex.
/// Caller guarantees `text.is_ascii()`.
fn visit_gpt4_ascii_pieces<B>(
    text: &str,
    base: usize,
    digit_max: u8,
    space_lookahead: bool,
    f: &mut impl FnMut(Range<usize>) -> ControlFlow<B>,
) -> ControlFlow<B> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let max_digits = usize::from(digit_max);
    let mut p = 0usize;
    while p < n {
        let b = bytes[p];
        // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if b == b'\'' && p + 1 < n {
            let c1 = bytes[p + 1].to_ascii_lowercase();
            if matches!(c1, b's' | b't' | b'm' | b'd') {
                let st = p;
                p += 2;
                f(base + st..base + p)?;
                continue;
            }
            if p + 2 < n {
                let c2 = bytes[p + 2].to_ascii_lowercase();
                if matches!((c1, c2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
                    let st = p;
                    p += 3;
                    f(base + st..base + p)?;
                    continue;
                }
            }
        }
        // Branch 2a: [\p{L}\p{M}]+
        if b.is_ascii_alphabetic() {
            let st = p;
            p += 1;
            while p < n && bytes[p].is_ascii_alphabetic() {
                p += 1;
            }
            f(base + st..base + p)?;
            continue;
        }
        // Branch 2b: [^\r\n\p{L}\p{N}][\p{L}\p{M}]+
        if b != b'\r'
            && b != b'\n'
            && !b.is_ascii_digit()
            && p + 1 < n
            && bytes[p + 1].is_ascii_alphabetic()
        {
            let st = p;
            p += 2;
            while p < n && bytes[p].is_ascii_alphabetic() {
                p += 1;
            }
            f(base + st..base + p)?;
            continue;
        }
        // Branch 3: \p{N} or \p{N}{1,3}
        if b.is_ascii_digit() {
            let st = p;
            let limit = (p + max_digits).min(n);
            p += 1;
            while p < limit && bytes[p].is_ascii_digit() {
                p += 1;
            }
            f(base + st..base + p)?;
            continue;
        }
        // Branch 4a: [^\s\p{L}\p{M}\p{N}]+[\r\n]*
        if is_ascii_non_ws_alnum(b) {
            let st = p;
            p += 1;
            while p < n && is_ascii_non_ws_alnum(bytes[p]) {
                p += 1;
            }
            while p < n && (bytes[p] == b'\r' || bytes[p] == b'\n') {
                p += 1;
            }
            f(base + st..base + p)?;
            continue;
        }
        // Branch 4b: ' '[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        if b == b' ' && p + 1 < n && is_ascii_non_ws_alnum(bytes[p + 1]) {
            let st = p;
            p += 2;
            while p < n && is_ascii_non_ws_alnum(bytes[p]) {
                p += 1;
            }
            while p < n && (bytes[p] == b'\r' || bytes[p] == b'\n') {
                p += 1;
            }
            f(base + st..base + p)?;
            continue;
        }
        // Branches 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+
        debug_assert!(is_ascii_ws(b));
        let st = p;
        let mut last_nl = None;
        let mut q = p;
        while q < n && is_ascii_ws(bytes[q]) {
            if bytes[q] == b'\r' || bytes[q] == b'\n' {
                last_nl = Some(q + 1);
            }
            q += 1;
        }
        if let Some(nl_end) = last_nl {
            f(base + st..base + nl_end)?;
            p = nl_end;
        } else if space_lookahead && q < n && q - st >= 2 {
            f(base + st..base + q - 1)?;
            p = q - 1;
        } else {
            f(base + st..base + q)?;
            p = q;
        }
    }
    ControlFlow::Continue(())
}

/// Whether `cut` (`0 < cut < bytes.len()`) is a provably exact piece boundary
/// under the single-split GPT-4 / Qwen / Llama 3 pattern across arbitrary UTF-8.
///
/// Four local byte transitions guarantee that no branch can bridge `(cut - 1, cut)`
/// and no `\s+(?!\S)` lookahead crosses `cut`:
/// 1. `[A-Za-z]` followed by an ASCII non-letter (`< 0x80`, not `[A-Za-z]`):
///    contraction and word branches end and cannot continue onto a non-letter or `\p{M}`.
/// 2. `[0-9]` followed by an ASCII byte when `digit_max == 1`, or an ASCII non-digit
///    when `digit_max == 3`: the `\p{N}` branch must end at `cut`.
/// 3. ASCII non-digit, non-whitespace followed by `[0-9]`: no branch bridges onto a
///    digit, and `prev` is non-whitespace so `\s+(?!\S)` cannot reach `cut`.
/// 4. `\n` followed by `[ \t]*` and an ASCII non-whitespace printable byte (`0x21..=0x7E`):
///    every `\n`-consuming branch ends at `cut` and no subsequent `\r`/`\n` exists in
///    the adjacent whitespace run.
#[inline(always)]
fn is_gpt4_safe_cut(bytes: &[u8], cut: usize, digit_max: u8) -> bool {
    let prev = bytes[cut - 1];
    let next = bytes[cut];
    if prev.is_ascii_alphabetic() && next < 0x80 && !next.is_ascii_alphabetic() {
        return true;
    }
    if prev.is_ascii_digit() && next < 0x80 && (digit_max == 1 || !next.is_ascii_digit()) {
        return true;
    }
    if prev < 0x80 && !prev.is_ascii_digit() && !is_ascii_ws(prev) && next.is_ascii_digit() {
        return true;
    }
    if prev == b'\n' {
        let mut q = cut;
        while q < bytes.len() && (bytes[q] == b' ' || bytes[q] == b'\t') {
            q += 1;
        }
        if q < bytes.len() && (0x21..=0x7e).contains(&bytes[q]) {
            return true;
        }
    }
    false
}

/// Exact single-pass pre-tokenizer for pure-ASCII slices under DeepSeek V4.1's
/// three-split sequence (`\p{N}{1,3}`, CJK, then the word/punct/whitespace
/// pattern with `\s+(?!\S)` lookahead). Caller guarantees `text.is_ascii()`.
fn visit_deepseek_ascii_pieces<B>(
    text: &str,
    base: usize,
    f: &mut impl FnMut(Range<usize>) -> ControlFlow<B>,
) -> ControlFlow<B> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    while i < n {
        if bytes[i].is_ascii_digit() {
            let start = i;
            let limit = (i + 3).min(n);
            i += 1;
            while i < limit && bytes[i].is_ascii_digit() {
                i += 1;
            }
            f(base + start..base + i)?;
            continue;
        }
        let span_start = i;
        while i < n && !bytes[i].is_ascii_digit() {
            i += 1;
        }
        let span_end = i;
        let mut p = span_start;
        while p < span_end {
            let b = bytes[p];
            if is_ascii_punct_or_sym(b) && p + 1 < span_end && bytes[p + 1].is_ascii_alphabetic() {
                let st = p;
                p += 2;
                while p < span_end && bytes[p].is_ascii_alphabetic() {
                    p += 1;
                }
                f(base + st..base + p)?;
                continue;
            }
            if b.is_ascii_alphabetic() {
                let st = p;
                p += 1;
                while p < span_end && bytes[p].is_ascii_alphabetic() {
                    p += 1;
                }
                f(base + st..base + p)?;
                continue;
            }
            if b != b'\r'
                && b != b'\n'
                && !is_ascii_punct_or_sym(b)
                && p + 1 < span_end
                && bytes[p + 1].is_ascii_alphabetic()
            {
                let st = p;
                p += 2;
                while p < span_end && bytes[p].is_ascii_alphabetic() {
                    p += 1;
                }
                f(base + st..base + p)?;
                continue;
            }
            if is_ascii_punct_or_sym(b) {
                let st = p;
                p += 1;
                while p < span_end && is_ascii_punct_or_sym(bytes[p]) {
                    p += 1;
                }
                while p < span_end && (bytes[p] == b'\r' || bytes[p] == b'\n') {
                    p += 1;
                }
                f(base + st..base + p)?;
                continue;
            }
            if b == b' ' && p + 1 < span_end && is_ascii_punct_or_sym(bytes[p + 1]) {
                let st = p;
                p += 2;
                while p < span_end && is_ascii_punct_or_sym(bytes[p]) {
                    p += 1;
                }
                while p < span_end && (bytes[p] == b'\r' || bytes[p] == b'\n') {
                    p += 1;
                }
                f(base + st..base + p)?;
                continue;
            }
            if is_ascii_ws(b) {
                let st = p;
                let mut last_nl = None;
                let mut q = p;
                while q < span_end && is_ascii_ws(bytes[q]) {
                    if bytes[q] == b'\r' || bytes[q] == b'\n' {
                        last_nl = Some(q + 1);
                    }
                    q += 1;
                }
                if let Some(nl_end) = last_nl {
                    f(base + st..base + nl_end)?;
                    p = nl_end;
                } else if q < span_end && q - st >= 2 {
                    f(base + st..base + q - 1)?;
                    p = q - 1;
                } else {
                    f(base + st..base + q)?;
                    p = q;
                }
                continue;
            }
            let st = p;
            p += 1;
            while p < span_end {
                let nb = bytes[p];
                if nb.is_ascii_alphabetic() || is_ascii_punct_or_sym(nb) || is_ascii_ws(nb) {
                    break;
                }
                if nb != b'\r'
                    && nb != b'\n'
                    && p + 1 < span_end
                    && bytes[p + 1].is_ascii_alphabetic()
                {
                    break;
                }
                p += 1;
            }
            f(base + st..base + p)?;
        }
    }
    ControlFlow::Continue(())
}

/// Whether `cut` (`0 < cut < bytes.len()`) is a provably exact piece boundary
/// under DeepSeek V4.1's three-split sequence across arbitrary UTF-8 input.
///
/// Four local byte transitions guarantee that no split in the sequence can
/// bridge `(cut - 1, cut)` and no `\s+(?!\S)` lookahead crosses `cut`:
/// 1. `[A-Za-z]` followed by an ASCII non-letter (`< 0x80`, not `[A-Za-z]`):
///    Split 2 matches `[A-Za-z]` only inside a word branch and cannot continue
///    onto an ASCII non-letter (no ASCII byte is `\p{L}` or `\p{M}`).
/// 2. `[0-9]` followed by an ASCII non-digit: Split 0 (`\p{N}{1,3}`) must end.
/// 3. ASCII non-digit followed by `[0-9]`: Split 0 (`\p{N}{1,3}`) must start.
/// 4. `\n` followed by `[ \t]*` and an ASCII non-whitespace printable byte
///    (`0x21..=0x7E`): Split 2's `\n`-consuming branches stop at `cut` because
///    the following whitespace run reaches a non-whitespace char without
///    another `\r` or `\n`.
#[inline(always)]
fn is_deepseek_safe_cut(bytes: &[u8], cut: usize) -> bool {
    let prev = bytes[cut - 1];
    let next = bytes[cut];
    if prev.is_ascii_alphabetic() && next < 0x80 && !next.is_ascii_alphabetic() {
        return true;
    }
    if prev.is_ascii_digit() && next < 0x80 && !next.is_ascii_digit() {
        return true;
    }
    if prev < 0x80 && !prev.is_ascii_digit() && next.is_ascii_digit() {
        return true;
    }
    if prev == b'\n' {
        let mut q = cut;
        while q < bytes.len() && (bytes[q] == b' ' || bytes[q] == b'\t') {
            q += 1;
        }
        if q < bytes.len() && (0x21..=0x7e).contains(&bytes[q]) {
            return true;
        }
    }
    false
}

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
    /// `(offset, len, value)` for each distinct key, in first-insertion order.
    entries: Vec<(u32, u32, u32)>,
    /// Packed `(tag32 << 32) | entry_slot_1based` (`0` = empty bucket).
    buckets: Vec<u64>,
    mask: usize,
}

impl ArenaStrMap {
    fn with_capacity(entries_cap: usize, arena_bytes: usize) -> Self {
        let cap = entries_cap.saturating_mul(2).next_power_of_two().max(64);
        Self {
            arena: String::with_capacity(arena_bytes),
            entries: Vec::with_capacity(entries_cap),
            buckets: vec![0u64; cap],
            mask: cap - 1,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.entries.len()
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
        if (self.entries.len() + 1) * 2 >= self.buckets.len() {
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
    fn get(&self, key: &str) -> Option<u32> {
        if self.buckets.is_empty() {
            return None;
        }
        let key_bytes = key.as_bytes();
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
                let slot = (bucket & 0xffff_ffff) as usize;
                let &(off, elen, val) = &self.entries[slot - 1];
                if elen as usize == len {
                    let start = off as usize;
                    if &self.arena.as_bytes()[start..start + len] == key_bytes {
                        return Some(val);
                    }
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

/// Custom `serde::Deserialize` wrapper that streams JSON `model.vocab` maps
/// directly into an [`ArenaStrMap`] without allocating a heap `String` per key.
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
                let mut out = ArenaStrMap::with_capacity(cap, cap.saturating_mul(8));
                while let Some((start, len)) = map.next_key_seed(ArenaStrSeed(&mut out.arena))? {
                    let id: u32 = map.next_value()?;
                    out.insert_tail(start, len, id)
                        .map_err(serde::de::Error::custom)?;
                }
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
/// `sched_getaffinity` syscalls while still respecting runtime
/// `EMBER_TOKENIZER_THREADS` overrides.
fn host_parallelism() -> usize {
    static PARALLELISM: OnceLock<usize> = OnceLock::new();
    *PARALLELISM.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|threads| threads.get())
            .unwrap_or(1)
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

/// Per-call cap on the pre-tokenizer piece memo table. Keeps transient memory
/// bounded even on pathological high-entropy prompts while covering virtually
/// every repeated piece in code and natural-language conversations.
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
        self.0 = (self.0.rotate_left(5) ^ value).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type PairHashMap<K, V> = HashMap<K, V, BuildHasherDefault<PairHasher>>;

/// Apply the lowest-ranked adjacent merge, leftmost on ties, until none remains.
/// Direct-vocab admission must use the same rule as encoding a cache miss.
///
/// Short pieces (`<= 32` symbols, the common case for natural-language words)
/// stay on the zero-allocation linear scan. Longer un-split pieces (long code
/// identifiers, hashes, base64, hex blobs) switch to an O(L log L) doubly-linked
/// list + min-heap over `(rank, left_idx)` so they never go quadratic.
#[inline]
fn merge_by_rank(syms: &mut Vec<u32>, pair_merges: &PairHashMap<u64, (u32, u32)>) {
    const HEAP_CUTOFF: usize = 32;
    if syms.len() <= HEAP_CUTOFF || syms.len() >= (u32::MAX - 1) as usize {
        while syms.len() > 1 {
            let mut best_idx = usize::MAX;
            let mut best_rank = u32::MAX;
            let mut best_merged = 0u32;
            for i in 0..syms.len() - 1 {
                let key = (u64::from(syms[i]) << 32) | u64::from(syms[i + 1]);
                if let Some(&(rank, merged)) = pair_merges.get(&key) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = i;
                        best_merged = merged;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            syms[best_idx] = best_merged;
            syms.remove(best_idx + 1);
        }
        return;
    }
    merge_by_rank_heap(syms, pair_merges);
}

fn merge_by_rank_heap(syms: &mut Vec<u32>, pair_merges: &PairHashMap<u64, (u32, u32)>) {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    const NONE: u32 = u32::MAX;
    const DEAD: u32 = u32::MAX - 1;

    let n = syms.len();
    let mut prev: Vec<u32> = Vec::with_capacity(n);
    let mut next: Vec<u32> = Vec::with_capacity(n);
    for i in 0..n as u32 {
        prev.push(if i == 0 { NONE } else { i - 1 });
        next.push(if i + 1 == n as u32 { NONE } else { i + 1 });
    }

    let mut heap: BinaryHeap<Reverse<(u32, u32)>> = BinaryHeap::with_capacity(n);
    for i in 0..n - 1 {
        let key = (u64::from(syms[i]) << 32) | u64::from(syms[i + 1]);
        if let Some(&(rank, _)) = pair_merges.get(&key) {
            if rank < u32::MAX {
                heap.push(Reverse((rank, i as u32)));
            }
        }
    }

    while let Some(Reverse((rank, left_u32))) = heap.pop() {
        let left = left_u32 as usize;
        let right_u32 = next[left];
        if right_u32 >= DEAD {
            continue;
        }
        let right = right_u32 as usize;
        let key = (u64::from(syms[left]) << 32) | u64::from(syms[right]);
        let Some(&(cur_rank, merged)) = pair_merges.get(&key) else {
            continue;
        };
        if cur_rank != rank {
            continue;
        }

        // Commit the merge into `left` and unlink `right`.
        syms[left] = merged;
        let after_u32 = next[right];
        next[right] = DEAD;
        next[left] = after_u32;
        if after_u32 != NONE {
            prev[after_u32 as usize] = left_u32;
            let key = (u64::from(merged) << 32) | u64::from(syms[after_u32 as usize]);
            if let Some(&(r, _)) = pair_merges.get(&key) {
                if r < u32::MAX {
                    heap.push(Reverse((r, left_u32)));
                }
            }
        }
        let before_u32 = prev[left];
        if before_u32 != NONE {
            let key = (u64::from(syms[before_u32 as usize]) << 32) | u64::from(merged);
            if let Some(&(r, _)) = pair_merges.get(&key) {
                if r < u32::MAX {
                    heap.push(Reverse((r, before_u32)));
                }
            }
        }
    }

    // Index 0 has no left neighbour so it is always the live head, and every
    // live index `cur` satisfies `cur >= out`, so in-place compaction is safe.
    let mut cur = 0u32;
    let mut out = 0usize;
    while cur != NONE {
        syms[out] = syms[cur as usize];
        out += 1;
        cur = next[cur as usize];
    }
    syms.truncate(out);
}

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

/// Flat open-addressed table of verified multi-byte single-token vocab entries
/// backed by one contiguous byte arena (zero per-entry heap allocations).
///
/// Each 8-byte slot packs `(hash_tag:13 | len:7 | offset:24 | id:20)` with
/// `0` meaning empty, keeping the table at ~2 MiB for 129k vocabularies.
#[derive(Default)]
struct DirectVocab {
    arena: Vec<u8>,
    slots: Vec<u64>,
    mask: usize,
}

impl DirectVocab {
    const ID_MASK: u64 = (1 << 20) - 1;
    const OFF_SHIFT: u32 = 20;
    const OFF_MASK: u64 = (1 << 24) - 1;
    const LEN_SHIFT: u32 = 44;
    const MAX_LEN: usize = (1 << 7) - 1;

    fn with_capacity(entries: usize) -> Self {
        let cap = entries.saturating_mul(2).max(16).next_power_of_two();
        Self {
            arena: Vec::with_capacity(entries.saturating_mul(7)),
            slots: vec![0u64; cap],
            mask: cap - 1,
        }
    }

    fn insert(&mut self, bytes: &[u8], id: u32) {
        let len = bytes.len();
        if len == 0
            || len > Self::MAX_LEN
            || self.slots.is_empty()
            || u64::from(id) > Self::ID_MASK
            || self.arena.len() as u64 > Self::OFF_MASK
        {
            return;
        }
        let h = fx_hash_bytes(bytes);
        let want_hi = ((h >> 51) << 7) | (len as u64);
        let mut idx = (h as usize) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot == 0 {
                let offset = self.arena.len() as u64;
                self.arena.extend_from_slice(bytes);
                self.slots[idx] =
                    (want_hi << Self::LEN_SHIFT) | (offset << Self::OFF_SHIFT) | u64::from(id);
                return;
            }
            if (slot >> Self::LEN_SHIFT) == want_hi {
                let offset = ((slot >> Self::OFF_SHIFT) & Self::OFF_MASK) as usize;
                if &self.arena[offset..offset + len] == bytes {
                    self.slots[idx] = (slot & !Self::ID_MASK) | u64::from(id);
                    return;
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn get(&self, bytes: &[u8]) -> Option<u32> {
        let len = bytes.len();
        if self.slots.is_empty() || len > Self::MAX_LEN {
            return None;
        }
        let h = fx_hash_bytes(bytes);
        let want_hi = ((h >> 51) << 7) | (len as u64);
        let mut idx = (h as usize) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot == 0 {
                return None;
            }
            if (slot >> Self::LEN_SHIFT) == want_hi {
                let offset = ((slot >> Self::OFF_SHIFT) & Self::OFF_MASK) as usize;
                if &self.arena[offset..offset + len] == bytes {
                    return Some((slot & Self::ID_MASK) as u32);
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[cfg(test)]
    fn clear(&mut self) {
        self.arena.clear();
        self.slots.clear();
        self.mask = 0;
    }
}

/// Per-call BPE scratch buffer and memo table from raw pre-tokenizer piece
/// slice to its emitted ids. Lazily allocated because `direct_vocab` handles
/// ~87% of pieces without touching this table. Uses `std`'s randomized hasher
/// because keys come from untrusted prompt bytes rather than the signed vocab.
struct PieceCache<'a> {
    syms: Vec<u32>,
    pool: Vec<u32>,
    map: HashMap<&'a str, (usize, usize)>,
}

impl<'a> PieceCache<'a> {
    fn with_capacity(pieces_hint: usize) -> Self {
        let cap = (pieces_hint / 16).min(MAX_PIECE_CACHE_ENTRIES);
        Self {
            syms: Vec::with_capacity(64),
            pool: Vec::with_capacity(cap.saturating_mul(2)),
            map: if cap >= 32 {
                HashMap::with_capacity(cap)
            } else {
                HashMap::new()
            },
        }
    }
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

/// Sentinel for `byte_dec_fast` entries that do not belong to the GPT-2 byte
/// alphabet.
const NO_BYTE_DEC: u16 = u16::MAX;

const TOKEN_FLAG_SPECIAL: u8 = 1;
const TOKEN_FLAG_ADDED: u8 = 2;
const TOKEN_FLAG_CLOSE_MARKER: u8 = 4;
const TOKEN_FLAG_PLAIN_UTF8: u8 = 8;
const NO_DECODED_SPAN: u32 = u32::MAX;

pub struct Tokenizer {
    /// Number of entries in the base `model.vocab` table.
    vocab_len: usize,
    /// Flat UTF-8 arena and per-id `(offset, len)` spans for [`Self::token`]
    /// (`NO_DECODED_SPAN` marks absent ids; covers added tokens too).
    token_arena: String,
    token_spans: Vec<(u32, u32)>,
    /// Per-id precomputed byte arena and `(offset, len)` spans for O(1) zero-alloc decode.
    decoded_arena: Vec<u8>,
    decoded_spans: Vec<(u32, u32)>,
    /// Per-id bitset (`TOKEN_FLAG_SPECIAL | TOKEN_FLAG_ADDED | TOKEN_FLAG_CLOSE_MARKER | TOKEN_FLAG_PLAIN_UTF8`).
    token_flags: Vec<u8>,
    /// Whether any non-special added token is a reasoning close marker.
    has_close_provenance: bool,
    /// Pre-resolved `<|channel>` and `<channel|>` special token ids (if declared).
    channel_open_id: Option<u32>,
    channel_close_id: Option<u32>,
    /// `((left_sym as u64) << 32) | (right_sym as u64)` → `(rank, merged_sym)`.
    pair_merges: PairHashMap<u64, (u32, u32)>,
    /// Raw byte `0..=255` → interned symbol id for byte-level BPE.
    byte_sym: [u32; 256],
    /// Raw single byte `0..=255` → direct vocab id for 1-byte byte-level BPE
    /// pieces, or [`NO_DIRECT`] when fallback is required.
    byte_direct: [u32; 256],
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

impl Tokenizer {
    /// Parse a `tokenizer.json`. The package's blob is valid JSON as stored.
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let json: Json = serde_json::from_slice(bytes)
            .map_err(|e| Error::Container(format!("tokenizer.json does not parse: {e}")))?;

        // Added tokens first: longest content wins at a given position, and
        // the publisher's list is small enough for a linear scan.
        let mut added: Vec<AddedToken> = json
            .added_tokens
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
        let sentencepiece = json
            .normalizer
            .as_ref()
            .and_then(|n| {
                let pattern = n.pointer("/pattern/String")?.as_str()?;
                let content = n.pointer("/content")?.as_str()?;
                Some(pattern == " " && content == "\u{2581}")
            })
            .unwrap_or(false);
        let byte_fallback = json.model.byte_fallback;

        let vocab = json.model.vocab.0;
        let merges = json.model.merges;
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

        let mut sym_id_map = ArenaStrMap::with_capacity(
            vocab.len().saturating_add(1024),
            vocab.arena.len().saturating_add(16_384),
        );
        let mut sym_direct: Vec<u32> = Vec::with_capacity(vocab.len().saturating_add(1024));
        let mut sym_fallback: HashMap<u32, std::result::Result<Vec<u32>, String>> = HashMap::new();

        let intern = |symbol: &str,
                      vocab: &ArenaStrMap,
                      sym_id_map: &mut ArenaStrMap,
                      sym_direct: &mut Vec<u32>,
                      sym_fallback: &mut HashMap<u32, std::result::Result<Vec<u32>, String>>|
         -> Result<u32> {
            if let Some(id) = sym_id_map.get(symbol) {
                return Ok(id);
            }
            let id = u32::try_from(sym_direct.len())
                .ok()
                .filter(|&n| n < RAW_CHAR_BIT)
                .ok_or_else(|| Error::Container("tokenizer symbol table exceeds u31".into()))?;
            sym_id_map
                .insert(symbol, id)
                .map_err(|msg| Error::Container(msg.into()))?;
            if let Some(vid) = vocab.get(symbol) {
                sym_direct.push(vid);
            } else {
                sym_direct.push(NO_DIRECT);
                let fallback = if byte_fallback {
                    let mut ids = Vec::with_capacity(symbol.len());
                    let mut err = None;
                    for b in symbol.as_bytes() {
                        match byte_fallback_ids[*b as usize] {
                            Some(vid) => ids.push(vid),
                            None => {
                                err = Some(format!("tokenizer has no byte token <0x{b:02X}>"));
                                break;
                            }
                        }
                    }
                    match err {
                        Some(msg) => Err(msg),
                        None => Ok(ids),
                    }
                } else {
                    let mut ids = Vec::with_capacity(symbol.chars().count());
                    let mut err = None;
                    let mut utf8 = [0u8; 4];
                    for c in symbol.chars() {
                        let one = c.encode_utf8(&mut utf8);
                        match vocab.get(one) {
                            Some(vid) => ids.push(vid),
                            None => {
                                err = Some(format!("tokenizer has no id for symbol {one:?}"));
                                break;
                            }
                        }
                    }
                    match err {
                        Some(msg) => Err(msg),
                        None => Ok(ids),
                    }
                };
                sym_fallback.insert(id, fallback);
            }
            Ok(id)
        };

        let mut byte_sym = [0u32; 256];
        let mut char_sym: HashMap<char, u32> = HashMap::new();
        if sentencepiece {
            for &(off, len, _) in &vocab.entries {
                let tok = vocab.key_at(off, len);
                let mut chars = tok.chars();
                if let (Some(c), None) = (chars.next(), chars.next()) {
                    let id = intern(
                        tok,
                        &vocab,
                        &mut sym_id_map,
                        &mut sym_direct,
                        &mut sym_fallback,
                    )?;
                    char_sym.insert(c, id);
                }
            }
        } else {
            for b in 0..=255usize {
                let mut buf = [0u8; 4];
                let s = byte_encoder[b].encode_utf8(&mut buf);
                byte_sym[b] = intern(
                    s,
                    &vocab,
                    &mut sym_id_map,
                    &mut sym_direct,
                    &mut sym_fallback,
                )?;
            }
        }

        let mut pair_merges: PairHashMap<u64, (u32, u32)> =
            PairHashMap::with_capacity_and_hasher(merges.entries.len(), Default::default());
        let mut merged_buf = String::new();
        for (rank, m) in merges.entries.iter().enumerate() {
            let (left, right): (&str, &str) = match m {
                MergeEntry::Pair {
                    left_off,
                    left_len,
                    right_off,
                    right_len,
                } => (
                    &merges.arena[*left_off as usize..*left_off as usize + *left_len as usize],
                    &merges.arena[*right_off as usize..*right_off as usize + *right_len as usize],
                ),
                MergeEntry::Invalid(bad) => {
                    return Err(Error::Container(format!(
                        "merge {rank} is not a pair: {bad:?}"
                    )));
                }
            };
            let lid = intern(
                left,
                &vocab,
                &mut sym_id_map,
                &mut sym_direct,
                &mut sym_fallback,
            )?;
            let rid = intern(
                right,
                &vocab,
                &mut sym_id_map,
                &mut sym_direct,
                &mut sym_fallback,
            )?;
            if sentencepiece {
                let mut lc = left.chars();
                if let (Some(c), None) = (lc.next(), lc.next()) {
                    char_sym.insert(c, lid);
                }
                let mut rc = right.chars();
                if let (Some(c), None) = (rc.next(), rc.next()) {
                    char_sym.insert(c, rid);
                }
            }
            merged_buf.clear();
            merged_buf.push_str(left);
            merged_buf.push_str(right);
            let mid = intern(
                &merged_buf,
                &vocab,
                &mut sym_id_map,
                &mut sym_direct,
                &mut sym_fallback,
            )?;
            let key = (u64::from(lid) << 32) | u64::from(rid);
            pair_merges.insert(key, (rank as u32, mid));
        }
        drop(merges);
        drop(sym_id_map);

        // A DeepSeek-style tokenizer declares a `Sequence` of isolated splits
        // (digits, CJK, then the word/punctuation pattern); the reference runs
        // them one after another (see the module docs).
        let declared: Vec<&str> = match json.pre_tokenizer.as_ref() {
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
        let sources = if declared.is_empty() {
            vec![BYTE_LEVEL_PATTERN]
        } else {
            declared
        };
        let fast_pretok = FastPretok::detect(&sources);
        let splits = sources
            .into_iter()
            .map(Split::new)
            .collect::<Result<Vec<_>>>()?;

        let mut byte_direct = [NO_DIRECT; 256];
        let mut direct_vocab = DirectVocab::default();
        if !sentencepiece {
            for b in 0..=255usize {
                byte_direct[b] = sym_direct[byte_sym[b] as usize];
            }
            let vocab_arena = vocab.arena.as_str();
            let verify_chunk = |entries: &[(u32, u32, u32)]| -> (Vec<u8>, Vec<(u32, u16, u32)>) {
                let mut arena = Vec::with_capacity(entries.len().saturating_mul(7));
                let mut verified = Vec::with_capacity(entries.len());
                let mut raw = Vec::with_capacity(64);
                let mut syms = Vec::with_capacity(64);
                for &(off, len, vid) in entries {
                    let tok_str = &vocab_arena[off as usize..off as usize + len as usize];
                    raw.clear();
                    let mut ok = true;
                    for ch in tok_str.chars() {
                        let code = ch as usize;
                        if code < byte_dec_fast.len() && byte_dec_fast[code] != NO_BYTE_DEC {
                            raw.push(byte_dec_fast[code] as u8);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if !ok || raw.len() < 2 || raw.len() > DirectVocab::MAX_LEN {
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
                            let off = arena.len() as u32;
                            let len = raw.len() as u16;
                            arena.extend_from_slice(&raw);
                            verified.push((off, len, direct));
                        }
                    }
                }
                (arena, verified)
            };
            let entries = vocab.entries.as_slice();
            let threads = if entries.len() >= 4096 {
                configured_tokenizer_threads()
            } else {
                1
            };
            let parts = if threads > 1 {
                let chunk = entries.len().div_ceil(threads);
                let groups: Vec<&[(u32, u32, u32)]> = entries.chunks(chunk).collect();
                std::thread::scope(|scope| {
                    let handles: Vec<_> = groups[1..]
                        .iter()
                        .map(|g| scope.spawn(move || verify_chunk(g)))
                        .collect();
                    let mut out = Vec::with_capacity(groups.len());
                    out.push(verify_chunk(groups[0]));
                    for h in handles {
                        out.push(h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)));
                    }
                    out
                })
            } else {
                vec![verify_chunk(entries)]
            };
            let total_verified: usize = parts.iter().map(|(_, v)| v.len()).sum();
            direct_vocab = DirectVocab::with_capacity(total_verified);
            for (arena, verified) in parts {
                for (off, len, id) in verified {
                    let start = off as usize;
                    direct_vocab.insert(&arena[start..start + len as usize], id);
                }
            }
        }

        let vocab_len = vocab.len();
        let max_id = vocab
            .entries
            .iter()
            .map(|&(_, _, id)| id)
            .chain(added.iter().map(|a| a.id))
            .max()
            .unwrap_or(0) as usize;
        let mut token_arena = vocab.arena;
        let mut token_spans = vec![(NO_DECODED_SPAN, 0u32); max_id + 1];
        for (off, len, id) in vocab.entries {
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

        let mut token_flags = vec![0u8; token_spans.len()];
        let mut special_by_content = PairHashMap::default();
        let mut has_close_provenance = false;
        for a in &added {
            if let Some(flags) = token_flags.get_mut(a.id as usize) {
                *flags |= TOKEN_FLAG_ADDED;
                if a.special {
                    *flags |= TOKEN_FLAG_SPECIAL;
                }
            }
            if a.special {
                special_by_content.entry(a.content.clone()).or_insert(a.id);
            } else if crate::reasoning::is_close_marker(&a.content) {
                has_close_provenance = true;
            }
        }
        let mut decoded_arena = Vec::with_capacity(token_spans.len().saturating_mul(6));
        let mut decoded_spans = vec![(NO_DECODED_SPAN, 0u32); token_spans.len()];
        for (id, &(tok_off, tok_len)) in token_spans.iter().enumerate() {
            if tok_off == NO_DECODED_SPAN {
                continue;
            }
            let tok = &token_arena[tok_off as usize..tok_off as usize + tok_len as usize];
            let flags = &mut token_flags[id];
            if (*flags & TOKEN_FLAG_ADDED) != 0
                && (*flags & TOKEN_FLAG_SPECIAL) == 0
                && crate::reasoning::is_close_marker(tok)
            {
                *flags |= TOKEN_FLAG_CLOSE_MARKER;
            }
            let start = u32::try_from(decoded_arena.len())
                .map_err(|_| Error::Container("tokenizer decoded byte arena exceeds u32".into()))?;
            if (*flags & TOKEN_FLAG_SPECIAL) != 0 {
                decoded_arena.extend_from_slice(tok.as_bytes());
            } else if sentencepiece
                && byte_fallback
                && tok
                    .strip_prefix("<0x")
                    .and_then(|t| t.strip_suffix('>'))
                    .and_then(|hex| u8::from_str_radix(hex, 16).ok())
                    .is_some()
            {
                let hex = &tok[3..tok.len() - 1];
                let b = u8::from_str_radix(hex, 16).expect("validated above");
                decoded_arena.push(b);
            } else {
                for c in tok.chars() {
                    if sentencepiece && c == '\u{2581}' {
                        decoded_arena.push(b' ');
                    } else {
                        let code = c as usize;
                        if code < byte_dec_fast.len() && byte_dec_fast[code] != NO_BYTE_DEC {
                            decoded_arena.push(byte_dec_fast[code] as u8);
                        } else {
                            let mut utf8 = [0u8; 4];
                            decoded_arena.extend_from_slice(c.encode_utf8(&mut utf8).as_bytes());
                        }
                    }
                }
            }
            let len = u32::try_from(decoded_arena.len() - start as usize)
                .map_err(|_| Error::Container("decoded token length exceeds u32".into()))?;
            if (*flags & TOKEN_FLAG_SPECIAL) == 0 && len > 0 {
                let slice = &decoded_arena[start as usize..start as usize + len as usize];
                if std::str::from_utf8(slice).is_ok_and(|s| !s.ends_with('\u{FFFD}')) {
                    *flags |= TOKEN_FLAG_PLAIN_UTF8;
                }
            }
            decoded_spans[id] = (start, len);
        }
        let channel_open_id = special_by_content.get("<|channel>").copied();
        let channel_close_id = special_by_content.get("<channel|>").copied();

        let mut first_byte_counts = [0u32; 256];
        let mut added_has_empty = false;
        for a in &added {
            if let Some(&b) = a.content.as_bytes().first() {
                first_byte_counts[b as usize] += 1;
            } else {
                added_has_empty = true;
            }
        }
        let mut added_first_byte_starts = [0u32; 257];
        let mut distinct_first_bytes = 0usize;
        let mut only_first_byte = 0u8;
        for b in 0..256 {
            added_first_byte_starts[b + 1] = added_first_byte_starts[b] + first_byte_counts[b];
            if first_byte_counts[b] > 0 {
                distinct_first_bytes += 1;
                only_first_byte = b as u8;
            }
        }
        let added_single_first_byte = (distinct_first_bytes == 1).then_some(only_first_byte);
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
            vocab_len,
            token_arena,
            token_spans,
            decoded_arena,
            decoded_spans,
            token_flags,
            has_close_provenance,
            channel_open_id,
            channel_close_id,
            pair_merges,
            byte_sym,
            byte_direct,
            direct_vocab,
            char_sym,
            sym_direct,
            sym_fallback,
            byte_fallback_ids,
            added,
            added_first_byte_starts,
            added_by_first_byte,
            added_single_first_byte,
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
        let &(start, len) = self.decoded_spans.get(id as usize)?;
        if start == NO_DECODED_SPAN {
            return None;
        }
        let start = start as usize;
        Some(&self.decoded_arena[start..start + len as usize])
    }

    /// Borrow a non-special, non-empty token whose decoded bytes were verified
    /// at load time to be valid UTF-8 without a trailing U+FFFD replacement.
    #[inline]
    pub fn visible_plain_utf8(&self, id: u32) -> Option<&str> {
        let idx = id as usize;
        if (*self.token_flags.get(idx)? & TOKEN_FLAG_PLAIN_UTF8) == 0 {
            return None;
        }
        let &(start, len) = self.decoded_spans.get(idx)?;
        let start = start as usize;
        let bytes = &self.decoded_arena[start..start + len as usize];
        // SAFETY: `TOKEN_FLAG_PLAIN_UTF8` is only set in `Tokenizer::from_json`
        // after `std::str::from_utf8` validated this exact slice of immutable
        // `decoded_arena`.
        Some(unsafe { std::str::from_utf8_unchecked(bytes) })
    }

    /// The bytes one token renders to — the same rules [`Self::decode`] applies,
    /// for a single id. A logprob entry's `bytes` field is the authoritative
    /// form of a token because a byte-fallback piece can be invalid UTF-8
    /// `token` on the wire is the lossy rendering of this.
    pub fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        self.token_bytes_slice(id).map(<[u8]>::to_vec)
    }

    /// Whether an id is an added special/control token. Logprob projection uses
    /// the same predicate as `decode_visible`, so an invisible marker can never
    /// acquire a content entry merely because `token_bytes` can render it.
    #[inline]
    pub fn is_special(&self, id: u32) -> bool {
        self.token_flags
            .get(id as usize)
            .is_some_and(|&flags| (flags & TOKEN_FLAG_SPECIAL) != 0)
    }

    /// Whether an id belongs to the added vocabulary. Unlike [`Self::is_special`]
    /// this includes the non-special control tokens (`<think>`, `</think>`,
    /// `｜DSML｜`, the role markers). Output parsing uses the added-vocabulary
    /// boundary as its provenance: a marker spelled by ordinary tokens is text,
    /// even when it decodes to the same characters.
    #[inline]
    pub fn is_added(&self, id: u32) -> bool {
        self.token_flags
            .get(id as usize)
            .is_some_and(|&flags| (flags & TOKEN_FLAG_ADDED) != 0)
    }

    /// Whether an id is a visible (`special = false`) added reasoning close token.
    #[inline]
    pub fn is_close_marker_token(&self, id: u32) -> bool {
        self.token_flags
            .get(id as usize)
            .is_some_and(|&flags| (flags & TOKEN_FLAG_CLOSE_MARKER) != 0)
    }

    /// Whether this tokenizer declares any visible (`special = false`) added
    /// reasoning close marker.
    #[inline]
    pub fn has_close_provenance(&self) -> bool {
        self.has_close_provenance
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
        let mut plain = Vec::new();
        for &id in ids {
            if self.is_added(id) {
                if !plain.is_empty() {
                    out.push(DecodedSegment {
                        text: self.decode(&plain)?,
                        added: false,
                    });
                    plain.clear();
                }
                out.push(DecodedSegment {
                    text: self.decode(&[id])?,
                    added: true,
                });
            } else {
                plain.push(id);
            }
        }
        if !plain.is_empty() {
            out.push(DecodedSegment {
                text: self.decode(&plain)?,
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

    /// Raw text → token ids.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut out = Vec::with_capacity(text.len() / 3);
        let mut cache = PieceCache::with_capacity(text.len() / 8);
        if self.added.is_empty() {
            if !text.is_empty() {
                self.encode_segment_cached(text, &mut cache, &mut out)?;
            }
            return Ok(out);
        }
        if self.added_has_empty {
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
        let mut pos = 0usize;
        while pos < bytes.len() {
            if let Some(a) = self.match_added_at(bytes, pos) {
                out.push(a.id);
                pos += a.content.len();
                continue;
            }
            let mut next_match: Option<(usize, &AddedToken)> = None;
            if let Some(trigger) = self.added_single_first_byte {
                let s = self.added_first_byte_starts[trigger as usize] as usize;
                let e = self.added_first_byte_starts[trigger as usize + 1] as usize;
                let mut scan = pos + 1;
                while scan < bytes.len() {
                    let Some(rel) = bytes[scan..].iter().position(|&b| b == trigger) else {
                        break;
                    };
                    let at = scan + rel;
                    if let Some(a) = self.match_added_in_bucket(bytes, at, s, e) {
                        next_match = Some((at, a));
                        break;
                    }
                    scan = at + 1;
                }
            } else {
                let mut scan = pos + 1;
                while scan < bytes.len() {
                    let b = bytes[scan] as usize;
                    let s = self.added_first_byte_starts[b] as usize;
                    let e = self.added_first_byte_starts[b + 1] as usize;
                    if s < e {
                        if let Some(a) = self.match_added_in_bucket(bytes, scan, s, e) {
                            next_match = Some((scan, a));
                            break;
                        }
                    }
                    scan += 1;
                }
            }
            match next_match {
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
                let cuts = self.fast_pretok.safe_chunk_cuts(segment, threads);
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
        match self.visit_pieces(segment, &mut |piece| match self.encode_piece_cached(
            &segment[piece],
            cache,
            out,
        ) {
            Ok(()) => ControlFlow::Continue(()),
            Err(error) => ControlFlow::Break(error),
        }) {
            ControlFlow::Continue(()) => Ok(()),
            ControlFlow::Break(error) => Err(error),
        }
    }

    /// Fused parallel pre-tokenization + BPE across provably-exact chunk cuts
    /// of one large plain segment.
    fn encode_fast_chunks_parallel(
        &self,
        segment: &str,
        cuts: &[usize],
        out: &mut Vec<u32>,
    ) -> Result<()> {
        let encode_chunk = |sub: &str| {
            let mut ids = Vec::with_capacity(sub.len() / 3);
            let mut cache = PieceCache::with_capacity(sub.len() / 16);
            match self.visit_pieces(sub, &mut |piece| match self.encode_piece_cached(
                &sub[piece],
                &mut cache,
                &mut ids,
            ) {
                Ok(()) => ControlFlow::Continue(()),
                Err(error) => ControlFlow::Break(error),
            }) {
                ControlFlow::Continue(()) => Ok::<_, Error>(ids),
                ControlFlow::Break(error) => Err(error),
            }
        };
        let parts = std::thread::scope(|scope| {
            let handles: Vec<_> = cuts[1..]
                .windows(2)
                .map(|w| {
                    let sub = &segment[w[0]..w[1]];
                    scope.spawn(move || encode_chunk(sub))
                })
                .collect();
            let mut out = Vec::with_capacity(handles.len() + 1);
            out.push(encode_chunk(&segment[cuts[0]..cuts[1]])?);
            for h in handles {
                out.push(
                    h.join()
                        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))?,
                );
            }
            Ok::<_, Error>(out)
        })?;
        let total: usize = parts.iter().map(Vec::len).sum();
        out.reserve(total);
        for part in parts {
            out.extend_from_slice(&part);
        }
        Ok(())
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
        if edge_start {
            push_edge(&mut buf.edges, base, buf.ids.len());
        }
        if allow_inner_threads {
            let threads = segment_threads(segment.len());
            if threads > 1 {
                if self.fast_pretok.is_enabled() {
                    let cuts = self.fast_pretok.safe_chunk_cuts(segment, threads);
                    if cuts.len() > 2 {
                        let encode_sub = |sub_start: usize, sub: &str| {
                            let mut ids = Vec::with_capacity(sub.len() / 3);
                            let mut edges = if record_piece_edges {
                                Vec::with_capacity(sub.len() / 4)
                            } else {
                                Vec::new()
                            };
                            let mut local_cache = PieceCache::with_capacity(sub.len() / 16);
                            let flow = self.visit_pieces(sub, &mut |piece| {
                                if record_piece_edges {
                                    push_edge(
                                        &mut edges,
                                        base + sub_start + piece.start,
                                        ids.len(),
                                    );
                                }
                                if let Err(error) = self.encode_piece_cached(
                                    &sub[piece.clone()],
                                    &mut local_cache,
                                    &mut ids,
                                ) {
                                    return ControlFlow::Break(error);
                                }
                                if record_piece_edges {
                                    push_edge(&mut edges, base + sub_start + piece.end, ids.len());
                                }
                                ControlFlow::Continue(())
                            });
                            if let ControlFlow::Break(error) = flow {
                                return Err(error);
                            }
                            Ok::<_, Error>((ids, edges))
                        };
                        let parts = std::thread::scope(|scope| {
                            let handles: Vec<_> = cuts[1..]
                                .windows(2)
                                .map(|w| {
                                    let sub_start = w[0];
                                    let sub = &segment[w[0]..w[1]];
                                    scope.spawn(move || encode_sub(sub_start, sub))
                                })
                                .collect();
                            let mut out = Vec::with_capacity(handles.len() + 1);
                            out.push(encode_sub(cuts[0], &segment[cuts[0]..cuts[1]])?);
                            for h in handles {
                                out.push(
                                    h.join()
                                        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))?,
                                );
                            }
                            Ok::<_, Error>(out)
                        })?;
                        let total_ids: usize = parts.iter().map(|(ids, _)| ids.len()).sum();
                        buf.ids.reserve(total_ids);
                        if record_piece_edges {
                            let total_edges: usize = parts.iter().map(|(_, e)| e.len()).sum();
                            buf.edges.reserve(total_edges);
                        }
                        for (part_ids, part_edges) in parts {
                            let tok_base = buf.ids.len();
                            buf.ids.extend_from_slice(&part_ids);
                            for (byte, tok) in part_edges {
                                push_edge(&mut buf.edges, byte, tok_base + tok);
                            }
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
                        push_edge(&mut buf.edges, base + piece.start, token);
                        token += *count;
                        push_edge(&mut buf.edges, base + piece.end, token);
                    }
                }
                if edge_end {
                    push_edge(&mut buf.edges, base + segment.len(), buf.ids.len());
                }
                return Ok(());
            }
        }
        let flow = self.visit_pieces(segment, &mut |piece| {
            if record_piece_edges {
                push_edge(&mut buf.edges, base + piece.start, buf.ids.len());
            }
            if let Err(error) =
                self.encode_piece_cached(&segment[piece.clone()], cache, &mut buf.ids)
            {
                return ControlFlow::Break(error);
            }
            if record_piece_edges {
                push_edge(&mut buf.edges, base + piece.end, buf.ids.len());
            }
            ControlFlow::Continue(())
        });
        if let ControlFlow::Break(error) = flow {
            return Err(error);
        }
        if edge_end {
            push_edge(&mut buf.edges, base + segment.len(), buf.ids.len());
        }
        Ok(())
    }

    /// Visit the pre-tokenizer pieces of one plain segment in order, covering
    /// every byte, until `f` breaks.
    fn visit_pieces<B>(
        &self,
        segment: &str,
        f: &mut impl FnMut(Range<usize>) -> ControlFlow<B>,
    ) -> ControlFlow<B> {
        if self.fast_pretok.is_enabled() {
            if segment.is_ascii() {
                return self.fast_pretok.visit_ascii(segment, 0, f);
            }
            // Mixed ASCII + non-ASCII segment: isolate only the narrow span
            // around each non-ASCII cluster bounded by provably exact cuts for
            // regex, keeping every surrounding ASCII span on the state machine.
            let bytes = segment.as_bytes();
            let n = bytes.len();
            let mut cur = 0usize;
            while cur < n {
                let Some(rel_non_ascii) = bytes[cur..].iter().position(|&b| b >= 0x80) else {
                    return self.fast_pretok.visit_ascii(&segment[cur..], cur, f);
                };
                let non_ascii = cur + rel_non_ascii;
                let mut safe_before = cur;
                let mut back = non_ascii;
                while back > cur {
                    if self.fast_pretok.is_safe_cut(bytes, back) {
                        safe_before = back;
                        break;
                    }
                    back -= 1;
                }
                if safe_before > cur {
                    self.fast_pretok
                        .visit_ascii(&segment[cur..safe_before], cur, f)?;
                }
                let mut safe_after = n;
                let mut fwd = non_ascii + 1;
                while fwd < n {
                    if self.fast_pretok.is_safe_cut(bytes, fwd) {
                        safe_after = fwd;
                        break;
                    }
                    fwd += 1;
                }
                visit_split_pieces(
                    &self.splits,
                    &segment[safe_before..safe_after],
                    safe_before,
                    f,
                )?;
                cur = safe_after;
            }
            return ControlFlow::Continue(());
        }
        visit_split_pieces(&self.splits, segment, 0, f)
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
            for piece in pieces {
                let before = out.len();
                self.encode_piece_cached(&segment[piece.clone()], &mut cache, out)?;
                counts.push(out.len() - before);
            }
            return Ok(());
        }
        let chunk = pieces.len().div_ceil(threads);
        let groups: Vec<&[std::ops::Range<usize>]> = pieces.chunks(chunk).collect();
        let encoded = std::thread::scope(|scope| {
            let handles: Vec<_> = groups
                .iter()
                .map(|group| {
                    scope.spawn(move || {
                        let mut ids = Vec::with_capacity(group.len());
                        let mut piece_counts = Vec::with_capacity(group.len());
                        let mut cache = PieceCache::with_capacity(group.len());
                        for piece in *group {
                            let before = ids.len();
                            self.encode_piece_cached(
                                &segment[piece.clone()],
                                &mut cache,
                                &mut ids,
                            )?;
                            piece_counts.push(ids.len() - before);
                        }
                        Ok::<_, Error>((ids, piece_counts))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                })
                .collect::<Result<Vec<_>>>()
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

    /// Encode one pre-tokenizer piece with verified direct-vocab shortcut and
    /// per-call memoization.
    #[inline]
    fn encode_piece_cached<'a>(
        &self,
        piece: &'a str,
        cache: &mut PieceCache<'a>,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        let bytes = piece.as_bytes();
        if bytes.is_empty() {
            return Ok(());
        }
        if !self.sentencepiece {
            if bytes.len() == 1 {
                let direct = self.byte_direct[bytes[0] as usize];
                if direct != NO_DIRECT {
                    out.push(direct);
                    return Ok(());
                }
            } else if let Some(id) = self.direct_vocab.get(bytes) {
                out.push(id);
                return Ok(());
            }
        }
        if let Some(&(start, len)) = cache.map.get(piece) {
            out.extend_from_slice(&cache.pool[start..start + len]);
            return Ok(());
        }
        if cache.map.len() < MAX_PIECE_CACHE_ENTRIES {
            let start = cache.pool.len();
            self.encode_piece_into(piece, &mut cache.syms, &mut cache.pool)?;
            let len = cache.pool.len() - start;
            cache.map.insert(piece, (start, len));
            out.extend_from_slice(&cache.pool[start..start + len]);
            Ok(())
        } else {
            self.encode_piece_into(piece, &mut cache.syms, out)
        }
    }

    /// Encode one pre-tokenizer piece through the byte-level (or SentencePiece)
    /// map and precompiled integer-ID BPE merges.
    #[inline]
    fn encode_piece_into(
        &self,
        piece: &str,
        syms: &mut Vec<u32>,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        syms.clear();
        if self.sentencepiece {
            // The normalizer's job: a space is the SentencePiece marker.
            for c in piece.chars() {
                let mapped = if c == ' ' { '\u{2581}' } else { c };
                match self.char_sym.get(&mapped) {
                    Some(&sym) => syms.push(sym),
                    None => syms.push(RAW_CHAR_BIT | (mapped as u32)),
                }
            }
        } else {
            // Byte-level encode: each UTF-8 byte maps to its interned vocab
            // character without heap allocation.
            for &b in piece.as_bytes() {
                syms.push(self.byte_sym[b as usize]);
            }
        }
        merge_by_rank(syms, &self.pair_merges);
        for &sym in syms.iter() {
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
    fn encode_prompt_slice(
        &self,
        text: &str,
        special_ranges: &[std::ops::Range<usize>],
        start: usize,
        declared: &[DeclaredControl],
        piece_edges_from: usize,
    ) -> Result<PromptSuffix> {
        self.check_special_ranges(text, special_ranges)?;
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
        let mut items: Vec<PromptItem<'_>> =
            Vec::with_capacity(special_ranges.len().saturating_mul(2) + 1);
        let mut cursor = start;
        let mut plain_bytes = 0usize;
        let mut plain_count = 0usize;
        for range in special_ranges {
            if range.end <= start {
                continue;
            }
            let seg = &text[cursor..range.start];
            if !seg.is_empty() {
                plain_bytes += seg.len();
                plain_count += 1;
                items.push(PromptItem::Plain {
                    base: cursor,
                    text: seg,
                    edge_start: true,
                    edge_end: true,
                    record_pieces: cursor + seg.len() > piece_edges_from,
                });
            }
            let id =
                self.control_id_with_map(&text[range.clone()], range, declared_map.as_ref())?;
            items.push(PromptItem::Control {
                start: range.start,
                end: range.end,
                id,
            });
            cursor = range.end;
        }
        let tail = &text[cursor..];
        if !tail.is_empty() {
            plain_bytes += tail.len();
            plain_count += 1;
            items.push(PromptItem::Plain {
                base: cursor,
                text: tail,
                edge_start: true,
                edge_end: true,
                record_pieces: cursor + tail.len() > piece_edges_from,
            });
        }

        let threads = segment_threads(plain_bytes);
        if threads > 1 {
            if self.fast_pretok.is_enabled() {
                let target = plain_bytes.div_ceil(threads).max(4096);
                let needs_split = items.iter().any(|item| match item {
                    PromptItem::Plain { text, .. } => text.len() > target,
                    PromptItem::Control { .. } => false,
                });
                if needs_split {
                    let mut balanced = Vec::with_capacity(items.len() + threads * 2);
                    plain_count = 0;
                    for item in items {
                        match item {
                            PromptItem::Plain {
                                base,
                                text: seg,
                                edge_start,
                                edge_end,
                                record_pieces,
                            } if seg.len() > target => {
                                let parts = seg.len().div_ceil(target).max(2);
                                let cuts = self.fast_pretok.safe_chunk_cuts(seg, parts);
                                let last_w = cuts.len().saturating_sub(2);
                                for (wi, w) in cuts.windows(2).enumerate() {
                                    plain_count += 1;
                                    balanced.push(PromptItem::Plain {
                                        base: base + w[0],
                                        text: &seg[w[0]..w[1]],
                                        edge_start: edge_start && wi == 0,
                                        edge_end: edge_end && wi == last_w,
                                        record_pieces,
                                    });
                                }
                            }
                            PromptItem::Plain { .. } => {
                                plain_count += 1;
                                balanced.push(item);
                            }
                            PromptItem::Control { .. } => balanced.push(item),
                        }
                    }
                    items = balanced;
                }
                let max_plain = items
                    .iter()
                    .map(|item| match item {
                        PromptItem::Plain { text, .. } => text.len(),
                        PromptItem::Control { .. } => 0,
                    })
                    .max()
                    .unwrap_or(0);
                // Only take outer item parallelism when plain bytes are
                // actually distributed across >=2 items; if an oversized
                // non-ASCII segment had no ASCII safe cuts (e.g. long CJK),
                // fall through so `encode_segment_edges_cached` retains inner
                // piece-level parallelism on that segment.
                if plain_count >= 2 && max_plain <= plain_bytes * 3 / 4 {
                    return self.encode_prompt_items_parallel(
                        &items,
                        start,
                        text.len(),
                        plain_bytes,
                        threads,
                    );
                }
            } else if plain_count >= threads * 2 {
                return self.encode_prompt_items_parallel(
                    &items,
                    start,
                    text.len(),
                    plain_bytes,
                    threads,
                );
            }
        }

        let mut buf = PromptBuffer {
            ids: Vec::with_capacity(plain_bytes / 3 + special_ranges.len()),
            edges: Vec::with_capacity(if piece_edges_from < text.len() {
                (text.len() - piece_edges_from) / 4 + special_ranges.len().saturating_mul(2) + 2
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
        items: &[PromptItem<'_>],
        start: usize,
        text_len: usize,
        plain_bytes: usize,
        threads: usize,
    ) -> Result<PromptSuffix> {
        let target = plain_bytes.div_ceil(threads).max(1);
        let mut groups: Vec<&[PromptItem<'_>]> = Vec::with_capacity(threads);
        let mut group_start = 0usize;
        let mut acc = 0usize;
        for (idx, item) in items.iter().enumerate() {
            if let PromptItem::Plain { text, .. } = item {
                acc += text.len();
            }
            if acc >= target && groups.len() + 1 < threads && idx + 1 < items.len() {
                groups.push(&items[group_start..=idx]);
                group_start = idx + 1;
                acc = 0;
            }
        }
        if group_start < items.len() {
            groups.push(&items[group_start..]);
        }

        let encode_group = |group: &[PromptItem<'_>]| -> Result<PromptBuffer> {
            let group_bytes: usize = group
                .iter()
                .map(|item| match item {
                    PromptItem::Plain { text, .. } => text.len(),
                    PromptItem::Control { .. } => 0,
                })
                .sum();
            let mut buf = PromptBuffer {
                ids: Vec::with_capacity(group_bytes / 3 + group.len()),
                edges: Vec::with_capacity(group.len().saturating_mul(2) + 2),
            };
            let mut cache = PieceCache::with_capacity(group_bytes / 8);
            for item in group {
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
                            false,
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
            Ok(buf)
        };

        let parts = std::thread::scope(|scope| {
            let handles: Vec<_> = groups[1..]
                .iter()
                .map(|group| scope.spawn(move || encode_group(group)))
                .collect();
            let mut out = Vec::with_capacity(groups.len());
            out.push(encode_group(groups[0])?);
            for handle in handles {
                out.push(
                    handle
                        .join()
                        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))?,
                );
            }
            Ok::<_, Error>(out)
        })?;

        let total_ids: usize = parts.iter().map(|part| part.ids.len()).sum();
        let total_edges: usize = parts.iter().map(|part| part.edges.len()).sum();
        let mut out = Vec::with_capacity(total_ids);
        let mut edges = Vec::with_capacity(total_edges + 2);
        edges.push((start, 0));
        for part in parts {
            let base_tok = out.len();
            out.extend_from_slice(&part.ids);
            for (byte, tok) in part.edges {
                push_edge(&mut edges, byte, base_tok + tok);
            }
        }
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
    /// pre-tokenizer piece boundary at or below `limit` plus `text.len()`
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
    /// `from` must itself be a cut `0`, `text.len()`, a special-range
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
        for piece in &pieces[..best_count] {
            self.encode_piece_cached(&segment[piece.clone()], &mut cache, &mut ids)?;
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

    /// The range rules shared by every prompt encoder: ascending, disjoint,
    /// inside the text, and on character boundaries. A malformed range table is
    /// refused before any segment is encoded, so a suffix encode reports the
    /// same refusal a full encode would.
    fn check_special_ranges(
        &self,
        text: &str,
        special_ranges: &[std::ops::Range<usize>],
    ) -> Result<()> {
        let mut start = 0;
        for range in special_ranges {
            if range.start < start || range.end < range.start || range.end > text.len() {
                return Err(Error::Container(
                    "special-token ranges must be ascending, disjoint and inside the prompt".into(),
                ));
            }
            if !text.is_char_boundary(range.start) || !text.is_char_boundary(range.end) {
                return Err(Error::Container(
                    "special-token range boundaries must lie on character boundaries".into(),
                ));
            }
            start = range.end;
        }
        Ok(())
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
        let mut bytes = Vec::with_capacity(ids.len().saturating_mul(4));
        for &id in ids {
            if self.is_special(id) {
                continue;
            }
            let slice = self
                .token_bytes_slice(id)
                .ok_or_else(|| Error::Container(format!("no token for id {id}")))?;
            bytes.extend_from_slice(slice);
        }
        Ok(match String::from_utf8(bytes) {
            Ok(text) => text,
            Err(err) => String::from_utf8_lossy(err.as_bytes()).into_owned(),
        })
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut bytes = Vec::with_capacity(ids.len().saturating_mul(4));
        for &id in ids {
            let slice = self
                .token_bytes_slice(id)
                .ok_or_else(|| Error::Container(format!("no token for id {id}")))?;
            bytes.extend_from_slice(slice);
        }
        Ok(match String::from_utf8(bytes) {
            Ok(text) => text,
            Err(err) => String::from_utf8_lossy(err.as_bytes()).into_owned(),
        })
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
mod tests {
    /// Model output must not carry control tokens. `decode` prints them on purpose
    /// (a prompt is built from them); `decode_visible` is what a client sees.
    #[test]
    fn visible_output_drops_special_tokens() {
        let json = r#"{
            "model": {"vocab": {"<|im_end|>": 5, "hi": 7}, "type": "BPE"},
            "added_tokens": [
                {"id": 5, "content": "<|im_end|>", "special": true},
                {"id": 7, "content": "hi", "special": false}
            ],
            "pre_tokenizer": null, "decoder": null
        }"#;
        let tok = Tokenizer::from_json(json.as_bytes()).expect("tokenizer");
        assert_eq!(tok.decode(&[7, 5]).unwrap(), "hi<|im_end|>");
        assert_eq!(tok.decode_visible(&[7, 5]).unwrap(), "hi");
    }

    /// Added tokens above the base BPE map must count toward the id bound; a
    /// raw-id request for such a token is inside the package vocabulary.
    #[test]
    fn id_bound_includes_added_tokens_above_the_base_map() {
        let json = r#"{
            "model": {"vocab": {"a": 0, "b": 1}, "type": "BPE"},
            "added_tokens": [
                {"id": 90, "content": "<special>", "special": true}
            ],
            "pre_tokenizer": null, "decoder": null
        }"#;
        let tok = Tokenizer::from_json(json.as_bytes()).expect("tokenizer");
        assert_eq!(tok.vocab_len(), 2);
        assert_eq!(tok.id_bound(), 91);
    }

    use super::*;

    /// A tiny hand-built tokenizer: enough to exercise the pipeline.
    fn tiny() -> Tokenizer {
        let json = serde_json::json!({
            "version": "1.0",
            "added_tokens": [
                {"id": 5, "content": "<|im_start|>", "special": true}
            ],
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": BYTE_LEVEL_PATTERN}}
            ]},
            "model": {
                "type": "BPE",
                "vocab": {
                    "a": 0, "b": 1, "c": 2, "ab": 3, "abc": 4,
                    "\u{0120}": 6, "\u{0120}h": 7, "h": 8, "i": 9,
                    "\u{0120}hi": 10
                },
                "merges": ["a b", "ab c", "\u{0120} h", "\u{0120}h i"]
            }
        });
        Tokenizer::from_json(&serde_json::to_vec(&json).unwrap()).unwrap()
    }

    /// A caller that already proved a prefix starts the piece scan at that
    /// cut; every later cut is still the full table's suffix.
    #[test]
    fn cut_offsets_from_a_known_cut_are_the_full_table_suffix() {
        let tok = tiny();
        let text = "abc<|im_start|>abc hi abc";
        let ranges = std::iter::once(3..15).collect::<Vec<_>>();
        let full: Vec<_> = tok
            .encode_prompt_with_edges(text, &ranges)
            .expect("full encode")
            .edges
            .into_iter()
            .map(|(byte, _)| byte)
            .collect();
        for (index, &from) in full.iter().enumerate() {
            for limit in from..=text.len() {
                let end = full.partition_point(|&byte| byte <= limit);
                assert_eq!(
                    tok.prompt_cut_offsets_from(text, &ranges, from, limit)
                        .expect("from a cut"),
                    full[index..end],
                    "bytes {from}..={limit}"
                );
            }
        }
        assert!(
            tok.prompt_cut_offsets_from(text, &ranges, 1, text.len())
                .is_err(),
            "a byte inside a piece is not a cut"
        );
    }

    #[test]
    fn id_space_covers_holes_and_added_tokens() {
        let tok = tiny();
        // Base ids 0..=10 with id 5 added; no holes below 10 here.
        assert_eq!(tok.id_space(), 11);
        let holed = Tokenizer::from_json(
            br#"{"model":{"vocab":{"a":0,"z":9},"type":"BPE"},
                 "added_tokens":[{"id":12,"content":"<eos>","special":true}],
                 "pre_tokenizer":null,"decoder":null}"#,
        )
        .expect("tokenizer");
        assert_eq!(holed.vocab_len(), 2);
        assert_eq!(holed.id_space(), 13);
        assert_eq!(holed.token(9), Some("z"));
        assert_eq!(holed.token(12), Some("<eos>"));
    }

    #[test]
    fn byte_tables_round_trip() {
        let (enc, dec) = byte_tables();
        for b in 0..=255u8 {
            assert_eq!(dec[enc[b as usize] as usize], u16::from(b));
        }
    }

    #[test]
    fn bpe_rank_and_leftmost_ties_govern_direct_vocab_hits() {
        // Both aaa and aab have vocab IDs and a final merge rule. But the
        // leftmost aa leaves [aa, a], never [a, aa]; aab depends on rank.
        for (first, second, aab_ids) in [("a a", "a b", &[4][..]), ("a b", "a a", &[0, 3][..])] {
            let json = serde_json::json!({"model": {
                "vocab": {"a": 0, "b": 1, "aa": 2, "ab": 3, "aab": 4, "aaa": 5},
                "merges": [first, second, "aa b", "a aa"]
            }});
            let tok = Tokenizer::from_json(&serde_json::to_vec(&json).unwrap()).unwrap();
            for n in 0..4 {
                // Each extra leading pair emits one aa without changing the
                // tail. Longer pieces take the ordinary BPE path.
                for (tail, ids) in [("aab", aab_ids), ("aaa", &[2, 0])] {
                    let piece = "aa".repeat(n) + tail;
                    let mut expected = vec![2; n];
                    expected.extend_from_slice(ids);
                    assert_eq!(tok.encode(&piece).unwrap(), expected, "{first}: {piece}");
                }
            }
        }
    }

    /// A large segment is encoded on scoped threads one pre-tokenizer piece at
    /// a time. The ids and the token index at every piece boundary must be the
    /// sequential encode's, including across a special-token range.
    #[test]
    fn parallel_pieces_match_the_sequential_encode() {
        let t = tiny();
        let mut text = "abc hi ".repeat(5_000);
        let special = text.len()..text.len() + "<|im_start|>".len();
        text.push_str("<|im_start|>");
        text.push_str(&"abc hi ".repeat(1_000));
        let ranges = [special];

        let sequential = with_tokenizer_threads(1, || t.encode_prompt_with_edges(&text, &ranges))
            .expect("sequential prompt");
        let parallel = with_tokenizer_threads(4, || t.encode_prompt_with_edges(&text, &ranges))
            .expect("parallel prompt");
        assert_eq!(parallel.ids, sequential.ids, "ids differ");
        assert_eq!(parallel.edges, sequential.edges, "edges differ");
        assert!(sequential.edges.len() > 10_000, "the text has many pieces");

        // `encode` (no ranges) takes the other parallel seam.
        let sequential = with_tokenizer_threads(1, || t.encode(&text)).expect("sequential");
        let parallel = with_tokenizer_threads(4, || t.encode(&text)).expect("parallel");
        assert_eq!(parallel, sequential);
    }

    /// The replay boundary is reported on the same pass as the ids, at a
    /// control-token edge, and an offset that would split a token is an error:
    /// a caller advertising a prompt prefix must never key a partial token.
    #[test]
    fn encode_prompt_split_reports_the_token_index_at_a_control_edge() {
        let t = tiny();
        let text = "abc<|im_start|>hi";
        let control = 3..15;
        let ranges = [control];
        let (ids, at) = t
            .encode_prompt_split(text, &ranges, 3)
            .expect("the control edge reports");
        assert_eq!(at, 1, "\"abc\" is one token");
        assert_eq!(ids, t.encode_prompt(text, &ranges).unwrap());
        let (ids, past) = t
            .encode_prompt_split(text, &ranges, text.len())
            .expect("the prompt end reports");
        assert_eq!(past, ids.len());
        assert!(
            t.encode_prompt_split(text, &ranges, 4).is_err(),
            "a boundary inside the control token is not a structure edge"
        );
    }

    /// A package's signed control-token id is authoritative: the range may
    /// spell a string this tokenizer carries at another id (the live
    /// checkpoint's image marker), and the declared id still encodes. A
    /// declaration for an id the tokenizer cannot name, or for a range the
    /// renderer did not mark, is refused.
    #[test]
    fn a_declared_control_id_wins_over_the_range_spelling() {
        let t = tiny();
        let text = "abc<|image|>hi";
        let control = 3..12;
        let ranges = [control.clone()];
        let error = t
            .encode_prompt(text, &ranges)
            .expect_err("the spelling is not in the added vocabulary")
            .to_string();
        assert!(error.contains("<|image|>"), "{error}");
        let declared = [DeclaredControl {
            range: control.clone(),
            id: 5,
        }];
        let ids = t
            .encode_prompt_with_declared(text, &ranges, &declared)
            .expect("the declared id resolves");
        assert_eq!(ids[1], 5);
        let tokenizer_spelling = 3..15;
        assert_eq!(
            ids,
            t.encode_prompt("abc<|im_start|>hi", &[tokenizer_spelling])
                .expect("the tokenizer's own spelling"),
            "the declared prompt is token-for-token the tokenizer's spelling"
        );

        let missing = [DeclaredControl {
            range: control,
            id: 99,
        }];
        let error = t
            .encode_prompt_with_declared(text, &ranges, &missing)
            .expect_err("an id the tokenizer cannot name is refused")
            .to_string();
        assert!(error.contains("has no such token"), "{error}");

        let stray = [DeclaredControl { range: 0..3, id: 5 }];
        let error = t
            .encode_prompt_with_declared(text, &ranges, &stray)
            .expect_err("a declaration outside the marked ranges is refused")
            .to_string();
        assert!(error.contains("not a control-token range"), "{error}");
    }

    #[test]
    fn added_tokens_match_before_pretokenization() {
        let t = tiny();
        assert_eq!(t.encode("<|im_start|>abc").unwrap(), vec![5, 4]);
    }

    #[test]
    fn space_becomes_the_byte_level_marker() {
        let t = tiny();
        assert_eq!(t.encode(" hi").unwrap(), vec![10]);
    }

    #[test]
    fn decode_reverses_the_byte_level_map() {
        let t = tiny();
        let ids = t.encode(" hi").unwrap();
        assert_eq!(t.decode(&ids).unwrap(), " hi");
        assert_eq!(t.decode(&[5]).unwrap(), "<|im_start|>");
    }

    #[test]
    fn token_bytes_matches_decode_per_token() {
        let t = tiny();
        // GPT-2 byte-level: the space marker maps back to a space byte.
        assert_eq!(t.token_bytes(7).unwrap(), b" h".to_vec());
        // Special tokens are verbatim.
        assert_eq!(t.token_bytes(5).unwrap(), b"<|im_start|>".to_vec());
        // An id past the vocab has no bytes; a logprob entry must fail on it.
        assert_eq!(t.token_bytes(999), None);
    }

    /// A DeepSeek-style `Sequence` split: reading only the first regex dropped
    /// every non-digit character, so this encoded as `[12]` (digits alone)
    /// instead of `[ab, 12]`.
    #[test]
    fn a_sequence_pre_tokenizer_keeps_every_declared_split() {
        let json = r#"{
            "model": {
                "type": "BPE",
                "vocab": {"a": 0, "b": 1, "ab": 2, "1": 3, "2": 4, "12": 5},
                "merges": ["a b", "1 2"]
            },
            "added_tokens": [],
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": "[0-9]+"}, "behavior": "Isolated"},
                    {"type": "Split", "pattern": {"Regex": "[a-z]+"}, "behavior": "Isolated"}
                ]
            },
            "normalizer": null, "decoder": null
        }"#;
        let tok = Tokenizer::from_json(json.as_bytes()).expect("tokenizer");
        assert_eq!(tok.encode("ab12").unwrap(), vec![2, 5]);
    }

    /// The pretokenizer leaves bytes between its matches alone. A ZWJ between
    /// two emoji is such a span; dropping it changed every emoji prompt's ids.
    #[test]
    fn pretokenizer_gaps_stay_in_the_stream() {
        let json = r#"{
            "model": {"type": "BPE", "vocab": {
                "G": 0, "\u0120": 1, "G\u0120": 2
            }, "merges": ["G \u0120"]},
            "added_tokens": [],
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "[A-Z]+"}, "behavior": "Isolated"}
            ]},
            "normalizer": null, "decoder": null
        }"#;
        let tok = Tokenizer::from_json(json.as_bytes()).expect("tokenizer");
        // `G G` matches only the two G runs; the space between them is a gap
        // and must still be encoded.
        assert_eq!(tok.encode("G G").unwrap(), vec![0, 1, 0]);
    }

    /// A tokenizer with a digit split, then the published word pattern's
    /// `\s+(?!\S)|\s+` tail.
    fn lookahead_tokenizer() -> Tokenizer {
        let json = r#"{
            "model": {"type": "BPE", "vocab": {
                "\u0120": 0, "\u0120\u0120": 1, "a": 2, "b": 3, "\u0120a": 4,
                "\u0120ab": 5, "ab": 6, "1": 7, "2": 8, "12": 9
            }, "merges": ["\u0120 a", "\u0120a b", "a b", "\u0120 \u0120", "1 2"]},
            "added_tokens": [],
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "[0-9]+"}, "behavior": "Isolated"},
                {"type": "Split", "pattern": {"Regex": " ?[a-z]+|\\s+(?!\\S)|\\s+"},
                 "behavior": "Isolated"}
            ]},
            "normalizer": null, "decoder": null
        }"#;
        Tokenizer::from_json(json.as_bytes()).expect("tokenizer")
    }

    #[test]
    fn a_space_run_before_a_word_leaves_its_last_space_to_the_word() {
        let t = lookahead_tokenizer();
        assert_eq!(t.encode("  ab").unwrap(), vec![0, 5]);
        // At the end of the text nothing follows, so the run stays whole.
        assert_eq!(t.encode("ab  ").unwrap(), vec![6, 1]);
    }

    /// The splits run in order: the digit split ends the space run's piece
    /// before the word pattern sees it, so the run is not cut. One union
    /// regex over both splits saw the digits after it.
    #[test]
    fn sequence_splits_apply_one_after_another() {
        let t = lookahead_tokenizer();
        assert_eq!(t.encode("  12").unwrap(), vec![1, 9]);
    }

    #[test]
    fn sentencepiece_byte_fallback_tokens_are_single_bytes() {
        let json = r#"{
            "model": {
                "vocab": {"<0x9B>": 1, "▁red": 2},
                "byte_fallback": true
            },
            "normalizer": {"type": "Replace", "pattern": {"String": " "},
                           "content": "\u2581"},
            "added_tokens": [], "pre_tokenizer": null, "decoder": null
        }"#;
        let tok = Tokenizer::from_json(json.as_bytes()).expect("tokenizer");
        assert_eq!(tok.token_bytes(1).unwrap(), vec![0x9B]);
        assert_eq!(tok.token_bytes(2).unwrap(), b" red".to_vec());
    }

    /// SentencePiece BPE with `byte_fallback`: characters in the vocabulary
    /// merge normally even when the same pre-tokenizer piece also carries an
    /// out-of-vocabulary Unicode character that falls back to `<0xNN>` bytes.
    #[test]
    fn sentencepiece_merges_and_byte_fallback_encode_mixed_pieces() {
        let json = r#"{
            "model": {
                "type": "BPE",
                "vocab": {
                    "▁": 0, "h": 1, "i": 2, "▁h": 3, "▁hi": 4,
                    "<0xF0>": 10, "<0x9F>": 11, "<0x9A>": 12, "<0x80>": 13
                },
                "merges": [["▁", "h"], ["▁h", "i"]],
                "byte_fallback": true
            },
            "normalizer": {"type": "Replace", "pattern": {"String": " "},
                           "content": "\u2581"},
            "added_tokens": [], "pre_tokenizer": null, "decoder": null
        }"#;
        let tok = Tokenizer::from_json(json.as_bytes()).expect("tokenizer");
        // U+1F680 ('🚀') encodes to UTF-8 bytes F0 9F 9A 80.
        assert_eq!(tok.encode(" hi🚀").unwrap(), vec![4, 10, 11, 12, 13]);
        assert_eq!(tok.decode(&[4, 10, 11, 12, 13]).unwrap(), " hi🚀");
    }

    /// Multi-segment prompts whose individual segments are all smaller than
    /// `PARALLEL_SEGMENT_BYTES` parallelize across segments and produce
    /// identical ids and edges to the sequential path.
    #[test]
    fn multi_segment_parallel_matches_sequential_ids_and_edges() {
        let t = tiny();
        let mut text = String::new();
        let mut ranges = Vec::new();
        for _ in 0..80 {
            text.push_str(&"abc hi ".repeat(70)); // ~490 B per segment (< 32 KiB)
            let start = text.len();
            text.push_str("<|im_start|>");
            ranges.push(start..text.len());
        }
        text.push_str("abc hi");

        let seq_full = with_tokenizer_threads(1, || t.encode_prompt_with_edges(&text, &ranges))
            .expect("sequential full");
        let par_full = with_tokenizer_threads(4, || t.encode_prompt_with_edges(&text, &ranges))
            .expect("parallel full");
        assert_eq!(par_full.ids, seq_full.ids);
        assert_eq!(par_full.edges, seq_full.edges);

        let tail_start = ranges.last().expect("ranges").end;
        let seq_tail = with_tokenizer_threads(1, || {
            t.encode_prompt_with_tail_edges(&text, &ranges, tail_start)
        })
        .expect("sequential tail");
        let par_tail = with_tokenizer_threads(4, || {
            t.encode_prompt_with_tail_edges(&text, &ranges, tail_start)
        })
        .expect("parallel tail");
        assert_eq!(par_tail.ids, seq_full.ids);
        assert_eq!(par_tail.edges, seq_tail.edges);
        assert!(
            par_tail.edges.len() < seq_full.edges.len() / 10,
            "tail-only edges drop earlier plain-segment piece edges: {} vs {}",
            par_tail.edges.len(),
            seq_full.edges.len()
        );
        // Every structural range boundary and every piece boundary at/after `tail_start` survives.
        for range in &ranges {
            assert!(par_tail
                .edges
                .binary_search_by_key(&range.start, |(b, _)| *b)
                .is_ok());
            assert!(par_tail
                .edges
                .binary_search_by_key(&range.end, |(b, _)| *b)
                .is_ok());
        }
        let full_tail: Vec<_> = seq_full
            .edges
            .iter()
            .copied()
            .filter(|&(b, _)| b >= tail_start)
            .collect();
        let par_tail_slice: Vec<_> = par_tail
            .edges
            .iter()
            .copied()
            .filter(|&(b, _)| b >= tail_start)
            .collect();
        assert_eq!(par_tail_slice, full_tail);
    }

    #[test]
    fn deepseek_ascii_state_machine_matches_regex_exhaustively_and_across_safe_cuts() {
        let splits = [
            Split::new(DEEPSEEK_V41_SPLIT_0).unwrap(),
            Split::new(DEEPSEEK_V41_SPLIT_1).unwrap(),
            Split::new(DEEPSEEK_V41_SPLIT_2_LITERAL).unwrap(),
        ];
        assert!(is_deepseek_v41_splits(&[
            DEEPSEEK_V41_SPLIT_0,
            DEEPSEEK_V41_SPLIT_1,
            DEEPSEEK_V41_SPLIT_2_LITERAL,
        ]));
        assert!(is_deepseek_v41_splits(&[
            DEEPSEEK_V41_SPLIT_0,
            DEEPSEEK_V41_SPLIT_1,
            DEEPSEEK_V41_SPLIT_2_ESCAPED,
        ]));
        // Representative character from every distinct ASCII class (11^4 = 14,641 strings).
        let alphabet: [u8; 11] = [
            b'\x00', b'\t', b'\n', b'\r', 0x0b, b' ', b'0', b'a', b'!', b'_', 0x7f,
        ];
        let mut fast = Vec::new();
        let mut exact = Vec::new();
        let mut buf = [0u8; 4];
        for len in 1..=4 {
            let total = alphabet.len().pow(len as u32);
            for mut code in 0..total {
                for slot in &mut buf[..len] {
                    *slot = alphabet[code % alphabet.len()];
                    code /= alphabet.len();
                }
                let text = std::str::from_utf8(&buf[..len]).unwrap();
                fast.clear();
                exact.clear();
                let _ = visit_deepseek_ascii_pieces(text, 0, &mut |r| {
                    fast.push(r);
                    ControlFlow::<()>::Continue(())
                });
                let _ = visit_split_pieces(&splits, text, 0, &mut |r| {
                    exact.push(r);
                    ControlFlow::<()>::Continue(())
                });
                assert_eq!(fast, exact, "ASCII state machine drifted on {text:?}");
                for cut in 1..len {
                    if is_deepseek_safe_cut(&buf[..len], cut) {
                        let mut cut_pieces = Vec::new();
                        let _ = visit_split_pieces(&splits, &text[..cut], 0, &mut |r| {
                            cut_pieces.push(r);
                            ControlFlow::<()>::Continue(())
                        });
                        let _ = visit_split_pieces(&splits, &text[cut..], cut, &mut |r| {
                            cut_pieces.push(r);
                            ControlFlow::<()>::Continue(())
                        });
                        assert_eq!(
                            cut_pieces, exact,
                            "is_deepseek_safe_cut drifted on {text:?} at cut {cut}"
                        );
                    }
                }
            }
        }

        // Mixed ASCII + CJK + emoji + combining marks + Unicode digits across
        // every single `is_deepseek_safe_cut` position.
        let mixed = concat!(
            "fn alpha_123() {\n",
            "    let x = \"hello — 世界 😀\";\n",
            "123456789\n",
            "a\u{0301}b 0\u{0661}2 \u{0661}0\n",
            "  !!foo\r\n",
            "    \n",
            "    bar_baz\n",
            "    \t!x\n",
            "\"k\":\"v—w\"\n",
            "end99\n",
            "Z"
        )
        .repeat(6);
        let mut whole = Vec::new();
        let _ = visit_split_pieces(&splits, &mixed, 0, &mut |r| {
            whole.push(r);
            ControlFlow::<()>::Continue(())
        });
        let mixed_bytes = mixed.as_bytes();
        for cut in 1..mixed_bytes.len().min(220) {
            if is_deepseek_safe_cut(mixed_bytes, cut) {
                let mut split_pair = Vec::new();
                let _ = visit_split_pieces(&splits, &mixed[..cut], 0, &mut |r| {
                    split_pair.push(r);
                    ControlFlow::<()>::Continue(())
                });
                let _ = visit_split_pieces(&splits, &mixed[cut..], cut, &mut |r| {
                    split_pair.push(r);
                    ControlFlow::<()>::Continue(())
                });
                assert_eq!(
                    split_pair, whole,
                    "is_deepseek_safe_cut drifted on mixed UTF-8 at byte {cut}"
                );
            }
        }
        let cuts = deepseek_safe_chunk_cuts(&mixed, 8);
        assert!(cuts.len() > 2, "must find safe cuts in multiline text");
        let mut chunked = Vec::new();
        for w in cuts.windows(2) {
            let sub = &mixed[w[0]..w[1]];
            if sub.is_ascii() {
                let _ = visit_deepseek_ascii_pieces(sub, w[0], &mut |r| {
                    chunked.push(r);
                    ControlFlow::<()>::Continue(())
                });
            } else {
                let _ = visit_split_pieces(&splits, sub, w[0], &mut |r| {
                    chunked.push(r);
                    ControlFlow::<()>::Continue(())
                });
            }
        }
        assert_eq!(
            chunked, whole,
            "safe chunk cuts must reproduce whole-segment regex pieces"
        );
    }

    #[test]
    fn direct_vocab_and_parallel_deepseek_single_segment_match_sequential_regex() {
        let json = serde_json::json!({
            "version": "1.0",
            "added_tokens": [
                {"id": 50, "content": "<|im_start|>", "special": true}
            ],
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": DEEPSEEK_V41_SPLIT_0}},
                {"type": "Split", "pattern": {"Regex": DEEPSEEK_V41_SPLIT_1}},
                {"type": "Split", "pattern": {"Regex": DEEPSEEK_V41_SPLIT_2_LITERAL}}
            ]},
            "model": {
                "type": "BPE",
                "vocab": {
                    "a": 0, "b": 1, "c": 2, "ab": 3, "abc": 4,
                    "\u{0120}": 6, "\u{0120}h": 7, "h": 8, "i": 9,
                    "\u{0120}hi": 10, "\u{010A}": 11, "1": 12, "2": 13, "12": 14,
                    "!": 15, "!a": 16
                },
                "merges": ["a b", "ab c", "\u{0120} h", "\u{0120}h i", "1 2", "! a"]
            }
        });
        let tok = Tokenizer::from_json(&serde_json::to_vec(&json).unwrap()).unwrap();
        assert_eq!(tok.fast_pretok, FastPretok::DeepSeekV41);
        assert_eq!(tok.direct_vocab.get(b"abc"), Some(4));
        assert_eq!(tok.direct_vocab.get(b" hi"), Some(10));
        assert_eq!(tok.direct_vocab.get(b"!a"), Some(16));

        let big = "abc hi !a 12\nabc hi\n12 !a abc\n".repeat(1500);
        assert!(big.len() > PARALLEL_SEGMENT_BYTES);
        let seq = with_tokenizer_threads(1, || tok.encode_prompt_with_edges(&big, &[])).unwrap();
        let par = with_tokenizer_threads(4, || tok.encode_prompt_with_edges(&big, &[])).unwrap();
        assert_eq!(par.ids, seq.ids);
        assert_eq!(par.edges, seq.edges);

        // Verify exact parity with direct-vocab & fast-pretok disabled.
        let mut slow = Tokenizer::from_json(&serde_json::to_vec(&json).unwrap()).unwrap();
        slow.fast_pretok = FastPretok::None;
        slow.direct_vocab.clear();
        slow.byte_direct = [NO_DIRECT; 256];
        let reference =
            with_tokenizer_threads(1, || slow.encode_prompt_with_edges(&big, &[])).unwrap();
        assert_eq!(par.ids, reference.ids);
        assert_eq!(par.edges, reference.edges);

        // Splitting one plain segment must preserve the exact public tail-edge
        // table when `piece_edges_from` lies inside that segment.
        let repeated = "a ".repeat(32_768);
        let tail_seq = with_tokenizer_threads(1, || {
            tok.encode_prompt_slice(&repeated, &[], 0, &[], 50_000)
        })
        .unwrap();
        let tail_par = with_tokenizer_threads(4, || {
            tok.encode_prompt_slice(&repeated, &[], 0, &[], 50_000)
        })
        .unwrap();
        assert_eq!(tail_par.ids, tail_seq.ids);
        assert_eq!(tail_par.edges, tail_seq.edges);
    }

    #[test]
    fn precomputed_detok_tables_match_flags_and_decode_visible() {
        let json = serde_json::json!({
            "version": "1.0",
            "added_tokens": [
                {"id": 5, "content": "<|im_start|>", "special": true},
                {"id": 6, "content": "</think>", "special": false}
            ],
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": BYTE_LEVEL_PATTERN}}
            ]},
            "model": {
                "type": "BPE",
                "vocab": {
                    "a": 0, "b": 1, "\u{0120}hi": 2, "é": 3
                },
                "merges": []
            }
        });
        let tok = Tokenizer::from_json(&serde_json::to_vec(&json).unwrap()).unwrap();
        assert!(tok.has_close_provenance());
        assert!(tok.is_special(5));
        assert!(tok.is_added(5));
        assert!(!tok.is_close_marker_token(5));
        assert_eq!(tok.special_id("<|im_start|>"), Some(5));
        assert_eq!(tok.special_id("</think>"), None);
        assert!(!tok.is_special(6));
        assert!(tok.is_added(6));
        assert!(tok.is_close_marker_token(6));
        assert_eq!(tok.token_bytes_slice(2), Some(&b" hi"[..]));
        assert_eq!(tok.token_bytes_slice(6), Some(&b"</think>"[..]));
        assert_eq!(tok.token_bytes_slice(99), None);
        for id in [0, 1, 2, 3, 5, 6] {
            assert_eq!(
                tok.token_bytes_slice(id).map(<[u8]>::to_vec),
                tok.token_bytes(id),
                "id {id}"
            );
        }
        assert_eq!(
            tok.decode_visible(&[5, 0, 2, 6, 1]).unwrap(),
            "a hi</think>b"
        );
        assert_eq!(
            tok.decode(&[5, 0, 2, 6, 1]).unwrap(),
            "<|im_start|>a hi</think>b"
        );
    }

    #[test]
    fn encode_first_byte_index_matches_naive_on_single_and_multi_prefix_added() {
        let build = |added: serde_json::Value| {
            let json = serde_json::json!({
                "version": "1.0",
                "added_tokens": added,
                "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": BYTE_LEVEL_PATTERN}}
                ]},
                "model": {
                    "type": "BPE",
                    "vocab": {
                        "a": 0, "b": 1, "c": 2, "x": 3, "\u{0120}": 4,
                        "<": 5, "[": 6, "|": 7, ">": 8, "]": 9, "é": 10
                    },
                    "merges": []
                }
            });
            Tokenizer::from_json(&serde_json::to_vec(&json).unwrap()).unwrap()
        };

        // Single leading byte (`<`) with overlapping prefix order: `from_json` sorts
        // `added` longest-first, so `<|a|>x` (21) wins over `<|a|>` (20) when followed by `x`.
        let single = build(serde_json::json!([
            {"id": 20, "content": "<|a|>", "special": true},
            {"id": 21, "content": "<|a|>x", "special": true},
            {"id": 22, "content": "<|b|>", "special": true}
        ]));
        assert_eq!(single.added_single_first_byte, Some(b'<'));
        assert_eq!(
            single.encode("a<|a|>xb<|a|>c<|b|>c<x").unwrap(),
            vec![0, 21, 1, 20, 2, 22, 2, 5, 3]
        );

        // Multiple leading bytes (`<`, `[`, UTF-8 `é`) preserving added-list precedence.
        let multi = build(serde_json::json!([
            {"id": 30, "content": "<|s|>", "special": true},
            {"id": 31, "content": "[x]", "special": true},
            {"id": 32, "content": "éa", "special": false}
        ]));
        assert_eq!(multi.added_single_first_byte, None);
        assert_eq!(
            multi.encode("a[x]b<|s|>céa<b[c").unwrap(),
            vec![0, 31, 1, 30, 2, 32, 5, 1, 6, 2]
        );

        // Declared control lookup and sorted-range validation preserve exact ids and errors.
        let text = "a<|s|>b[x]c";
        let ranges = vec![1..6, 7..10];
        let declared = vec![DeclaredControl {
            range: 7..10,
            id: 30,
        }];
        assert_eq!(
            multi
                .encode_prompt_with_declared(text, &ranges, &declared)
                .unwrap(),
            vec![0, 30, 1, 30, 2]
        );
        let bad = vec![DeclaredControl {
            range: 2..5,
            id: 30,
        }];
        let err = multi
            .encode_prompt_with_declared(text, &ranges, &bad)
            .unwrap_err()
            .to_string();
        assert!(err.contains("not a control-token range"), "{err}");
    }

    #[test]
    fn merge_by_rank_heap_matches_linear_oracle_across_lengths_and_ties() {
        fn linear_oracle(syms: &mut Vec<u32>, pair_merges: &PairHashMap<u64, (u32, u32)>) {
            while syms.len() > 1 {
                let mut best_idx = usize::MAX;
                let mut best_rank = u32::MAX;
                let mut best_merged = 0u32;
                for i in 0..syms.len() - 1 {
                    let key = (u64::from(syms[i]) << 32) | u64::from(syms[i + 1]);
                    if let Some(&(rank, merged)) = pair_merges.get(&key) {
                        if rank < best_rank {
                            best_rank = rank;
                            best_idx = i;
                            best_merged = merged;
                        }
                    }
                }
                if best_idx == usize::MAX {
                    break;
                }
                syms[best_idx] = best_merged;
                syms.remove(best_idx + 1);
            }
        }

        let mut pair_merges: PairHashMap<u64, (u32, u32)> = PairHashMap::default();
        // Cascading merges, self-merges, ties, and an explicit u32::MAX sentinel
        // (which must never be applied because the original requires `rank < u32::MAX`).
        let rules: &[(u32, u32, u32, u32)] = &[
            (0, 0, 0, 10),
            (1, 1, 1, 11),
            (0, 1, 2, 12),
            (1, 0, 3, 13),
            (2, 3, 4, 14),
            (10, 10, 5, 20),
            (10, 0, 6, 21),
            (0, 10, 7, 22),
            (12, 14, 8, 23),
            (20, 20, 9, 30),
            (11, 13, 10, 24),
            (21, 11, 11, 25),
            (4, 5, u32::MAX, 99),
        ];
        for &(l, r, rank, merged) in rules {
            pair_merges.insert((u64::from(l) << 32) | u64::from(r), (rank, merged));
        }

        // Sweep lengths spanning below and well above the heap cutoff (32),
        // including all-same runs (maximal leftmost ties) and mixed pseudo-random runs.
        for len in [0usize, 1, 2, 15, 32, 33, 48, 64, 129, 256] {
            let mut all_zeros = vec![0u32; len];
            let mut expected = all_zeros.clone();
            merge_by_rank(&mut all_zeros, &pair_merges);
            linear_oracle(&mut expected, &pair_merges);
            assert_eq!(all_zeros, expected, "all-zeros len={len}");
            if len > 1 {
                let mut direct_heap = vec![0u32; len];
                merge_by_rank_heap(&mut direct_heap, &pair_merges);
                assert_eq!(direct_heap, expected, "direct heap all-zeros len={len}");
            }
        }

        let mut rng = 0x1234_5678_9abc_def0u64;
        for case in 0..80usize {
            let len = 33 + (case * 3) % 160;
            let mut input = Vec::with_capacity(len);
            for _ in 0..len {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let sym = ((rng >> 32) % 8) as u32;
                input.push(if sym == 7 { RAW_CHAR_BIT | 0x41 } else { sym });
            }
            let mut got = input.clone();
            let mut want = input;
            merge_by_rank(&mut got, &pair_merges);
            linear_oracle(&mut want, &pair_merges);
            assert_eq!(got, want, "random case={case} len={len}");
        }
    }

    #[test]
    fn arena_vocab_and_merge_deserializer_matches_edge_cases() {
        // Duplicate vocab key (last wins, distinct count preserved), sparse id hole,
        // added token override, both `"a b"` (with NUL separator) and `["a", "b"]` merges.
        let json = r#"{
            "added_tokens": [
                {"id": 10, "content": "<override>", "special": true},
                {"id": 20, "content": "<sparse>", "special": false}
            ],
            "model": {
                "type": "BPE",
                "vocab": {
                    "a": 0,
                    "b": 1,
                    "a": 2,
                    "ab": 10
                },
                "merges": [
                    "a\u0000b",
                    ["ab", "b"]
                ]
            }
        }"#;
        let tok = Tokenizer::from_json(json.as_bytes()).expect("valid tokenizer");
        assert_eq!(tok.vocab_len(), 3);
        assert_eq!(tok.id_space(), 21);
        assert_eq!(tok.id_bound(), 21);
        assert_eq!(tok.merges_len(), 2);
        assert_eq!(tok.token(0), None);
        assert_eq!(tok.token(1), Some("b"));
        assert_eq!(tok.token(2), Some("a"));
        assert_eq!(tok.token(5), None);
        assert_eq!(tok.token(10), Some("<override>"));
        assert_eq!(tok.token(20), Some("<sparse>"));
        assert_eq!(tok.token(21), None);

        // Malformed merge rules report the exact rank and detail.
        for (bad_merge, expect_substr) in [
            (r#""onlyone""#, "merge 0 is not a pair"),
            (r#""a b c""#, "merge 0 is not a pair"),
            (r#"["a b", "c"]"#, "merge 0 is not a pair"),
            (r#"["a"]"#, "tokenizer.json does not parse"),
            (r#"["a", "b", "c"]"#, "tokenizer.json does not parse"),
        ] {
            let doc = format!(
                r#"{{"model":{{"type":"BPE","vocab":{{"a":0,"b":1}},"merges":[{bad_merge}]}}}}"#
            );
            let err = Tokenizer::from_json(doc.as_bytes())
                .err()
                .expect("malformed merge must fail")
                .to_string();
            assert!(
                err.contains(expect_substr),
                "bad_merge={bad_merge} err={err}"
            );
        }
    }

    #[test]
    fn gpt4_ascii_state_machine_matches_regex_exhaustively_and_across_safe_cuts() {
        const QWEN_PATTERN: &str = concat!(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}",
            r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        );
        const BYTE_LEVEL_LOOKAHEAD: &str = concat!(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}",
            r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        );
        const LLAMA3_PATTERN: &str = concat!(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}",
            r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        );
        const LLAMA3_ALT_CONTRACT: &str = concat!(
            r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}",
            r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        );
        const QWEN_LITERAL_CRLF: &str = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";

        assert_eq!(
            FastPretok::detect(&[BYTE_LEVEL_PATTERN]),
            FastPretok::Gpt4 {
                digit_max: 1,
                space_lookahead: false,
            }
        );
        assert_eq!(
            FastPretok::detect(&[QWEN_PATTERN]),
            FastPretok::Gpt4 {
                digit_max: 1,
                space_lookahead: true,
            }
        );
        assert_eq!(
            FastPretok::detect(&[BYTE_LEVEL_LOOKAHEAD]),
            FastPretok::Gpt4 {
                digit_max: 1,
                space_lookahead: true,
            }
        );
        assert_eq!(
            FastPretok::detect(&[LLAMA3_PATTERN]),
            FastPretok::Gpt4 {
                digit_max: 3,
                space_lookahead: true,
            }
        );
        assert_eq!(
            FastPretok::detect(&[LLAMA3_ALT_CONTRACT]),
            FastPretok::Gpt4 {
                digit_max: 3,
                space_lookahead: true,
            }
        );
        assert_eq!(
            FastPretok::detect(&[QWEN_LITERAL_CRLF]),
            FastPretok::Gpt4 {
                digit_max: 1,
                space_lookahead: true,
            }
        );
        assert_eq!(FastPretok::detect(&["[a-z]+"]), FastPretok::None);
        assert_eq!(
            FastPretok::detect(&[QWEN_PATTERN, "[0-9]+"]),
            FastPretok::None
        );

        let variants = [
            (BYTE_LEVEL_PATTERN, 1u8, false),
            (QWEN_PATTERN, 1u8, true),
            (BYTE_LEVEL_LOOKAHEAD, 1u8, true),
            (LLAMA3_PATTERN, 3u8, true),
        ];
        // Representative character from every distinct ASCII equivalence class,
        // including apostrophe + contraction letters (`'`, `s`, `r`, `e`),
        // control bytes (`\x00`, `\x0b`, `\x7f`), whitespace, digits, and punct.
        let alphabet: [u8; 13] = [
            b'\x00', b'\t', b'\n', b'\r', b' ', b'\'', b's', b'r', b'e', b'0', b'a', b'!', 0x7f,
        ];
        let mut fast = Vec::new();
        let mut exact = Vec::new();
        let mut buf = [0u8; 4];

        for &(pat, digit_max, space_lookahead) in &variants {
            let splits = [Split::new(pat).unwrap()];
            // Exhaustive 1..=3 bytes over full alphabet + 4-byte sweep over
            // core 10-char alphabet (10^4 = 10,000 strings per variant).
            let core: [u8; 10] = [
                b'\x00', b'\n', b'\r', b' ', b'\'', b's', b'r', b'e', b'0', b'!',
            ];
            for len in 1..=4 {
                let chars: &[u8] = if len <= 3 { &alphabet } else { &core };
                let total = chars.len().pow(len as u32);
                for mut code in 0..total {
                    for slot in &mut buf[..len] {
                        *slot = chars[code % chars.len()];
                        code /= chars.len();
                    }
                    let text = std::str::from_utf8(&buf[..len]).unwrap();
                    fast.clear();
                    exact.clear();
                    let _ =
                        visit_gpt4_ascii_pieces(text, 0, digit_max, space_lookahead, &mut |r| {
                            fast.push(r);
                            ControlFlow::<()>::Continue(())
                        });
                    let _ = visit_split_pieces(&splits, text, 0, &mut |r| {
                        exact.push(r);
                        ControlFlow::<()>::Continue(())
                    });
                    assert_eq!(
                        fast, exact,
                        "GPT-4 ASCII state machine drifted (d={digit_max}, la={space_lookahead}) on {text:?}"
                    );
                    for cut in 1..len {
                        if is_gpt4_safe_cut(&buf[..len], cut, digit_max) {
                            let mut cut_pieces = Vec::new();
                            let _ = visit_split_pieces(&splits, &text[..cut], 0, &mut |r| {
                                cut_pieces.push(r);
                                ControlFlow::<()>::Continue(())
                            });
                            let _ = visit_split_pieces(&splits, &text[cut..], cut, &mut |r| {
                                cut_pieces.push(r);
                                ControlFlow::<()>::Continue(())
                            });
                            assert_eq!(
                                cut_pieces, exact,
                                "is_gpt4_safe_cut drifted (d={digit_max}, la={space_lookahead}) on {text:?} at cut {cut}"
                            );
                        }
                    }
                }
            }

            // Explicit longer edge cases: case-insensitive contractions, double
            // quotes, leading spaces before digits/punct/newlines, control bytes.
            for sample in [
                "don't I'm you're we've they'll he'd it's",
                "DON'T I'M YOU'RE WE'VE THEY'LL HE'D IT'S",
                "'really 'ss ''s '''re 'Ve 'LL 'x '1 ' ",
                "  12345  6789   !@#\r\n  \n\r\n   \t\x0b\x0cfoo",
                "  \x00a  \x7fb  !!  \n  ",
                "1234567890   abc   ",
            ] {
                fast.clear();
                exact.clear();
                let _ = visit_gpt4_ascii_pieces(sample, 0, digit_max, space_lookahead, &mut |r| {
                    fast.push(r);
                    ControlFlow::<()>::Continue(())
                });
                let _ = visit_split_pieces(&splits, sample, 0, &mut |r| {
                    exact.push(r);
                    ControlFlow::<()>::Continue(())
                });
                assert_eq!(fast, exact, "sample mismatch on {sample:?}");
            }

            // Mixed UTF-8 across every `is_gpt4_safe_cut` position and chunking.
            let mixed = concat!(
                "fn alpha_123() {\n",
                "    // We're testing mixed UTF-8 — 世界 😀 — don't split!\n",
                "123456789\n",
                "a\u{0301}b 0\u{0661}2 \u{0661}0\n",
                "  !!foo're've'll'd'm't's\r\n",
                "    \n",
                "    bar_baz  123\n",
                "    \t!x\n",
                "\"k\":\"v—w\"\n",
                "end99\n",
                "Z"
            )
            .repeat(6);
            let mut whole = Vec::new();
            let _ = visit_split_pieces(&splits, &mixed, 0, &mut |r| {
                whole.push(r);
                ControlFlow::<()>::Continue(())
            });
            let mixed_bytes = mixed.as_bytes();
            for cut in 1..mixed_bytes.len().min(260) {
                if is_gpt4_safe_cut(mixed_bytes, cut, digit_max) {
                    let mut split_pair = Vec::new();
                    let _ = visit_split_pieces(&splits, &mixed[..cut], 0, &mut |r| {
                        split_pair.push(r);
                        ControlFlow::<()>::Continue(())
                    });
                    let _ = visit_split_pieces(&splits, &mixed[cut..], cut, &mut |r| {
                        split_pair.push(r);
                        ControlFlow::<()>::Continue(())
                    });
                    assert_eq!(
                        split_pair, whole,
                        "is_gpt4_safe_cut drifted on mixed UTF-8 (d={digit_max}, la={space_lookahead}) at byte {cut}"
                    );
                }
            }
            let fp = FastPretok::Gpt4 {
                digit_max,
                space_lookahead,
            };
            let cuts = fp.safe_chunk_cuts(&mixed, 8);
            assert!(cuts.len() > 2, "must find safe cuts in multiline text");
            let mut chunked = Vec::new();
            for w in cuts.windows(2) {
                let sub = &mixed[w[0]..w[1]];
                if sub.is_ascii() {
                    let _ = fp.visit_ascii(sub, w[0], &mut |r| {
                        chunked.push(r);
                        ControlFlow::<()>::Continue(())
                    });
                } else {
                    let _ = visit_split_pieces(&splits, sub, w[0], &mut |r| {
                        chunked.push(r);
                        ControlFlow::<()>::Continue(())
                    });
                }
            }
            assert_eq!(chunked, whole);
        }
    }

    #[test]
    fn gpt4_parallel_encode_and_local_piece_boundary_match_sequential_regex() {
        const QWEN_PATTERN: &str = concat!(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}",
            r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        );
        const LLAMA3_PATTERN: &str = concat!(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}",
            r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        );

        let build_tok = |pre_tok: serde_json::Value| -> Tokenizer {
            let mut vocab = serde_json::Map::new();
            let mut next_id = 0u32;
            let (byte_enc, _) = byte_tables();
            for b in 0u8..=255u8 {
                vocab.insert(byte_enc[b as usize].to_string(), serde_json::json!(next_id));
                next_id += 1;
            }
            // Include multi-space, multi-digit, and contraction merges so any
            // 1-byte piece-boundary mismatch changes token ids immediately.
            let merges = [
                ("\u{0120}", "\u{0120}"),
                ("\u{0120}\u{0120}", "\u{0120}"),
                ("1", "2"),
                ("12", "3"),
                ("'", "s"),
                ("'", "re"),
                ("\u{0120}", "a"),
                ("\u{0120}a", "b"),
            ];
            let mut merge_list = Vec::new();
            for (l, r) in merges {
                vocab.insert(format!("{l}{r}"), serde_json::json!(next_id));
                next_id += 1;
                merge_list.push(format!("{l} {r}"));
            }
            let doc = serde_json::json!({
                "version": "1.0",
                "added_tokens": [
                    {"id": next_id, "content": "<|im_start|>", "special": true}
                ],
                "pre_tokenizer": pre_tok,
                "model": {
                    "type": "BPE",
                    "vocab": vocab,
                    "merges": merge_list
                }
            });
            Tokenizer::from_json(&serde_json::to_vec(&doc).unwrap()).unwrap()
        };

        let cases: [(&str, serde_json::Value, FastPretok); 4] = [
            (
                "qwen",
                serde_json::json!({
                    "type": "Sequence",
                    "pretokenizers": [{"type": "Split", "pattern": {"Regex": QWEN_PATTERN}}]
                }),
                FastPretok::Gpt4 {
                    digit_max: 1,
                    space_lookahead: true,
                },
            ),
            (
                "byte_level_default",
                serde_json::Value::Null,
                FastPretok::Gpt4 {
                    digit_max: 1,
                    space_lookahead: false,
                },
            ),
            (
                "llama3",
                serde_json::json!({
                    "type": "Sequence",
                    "pretokenizers": [{"type": "Split", "pattern": {"Regex": LLAMA3_PATTERN}}]
                }),
                FastPretok::Gpt4 {
                    digit_max: 3,
                    space_lookahead: true,
                },
            ),
            (
                "deepseek",
                serde_json::json!({
                    "type": "Sequence",
                    "pretokenizers": [
                        {"type": "Split", "pattern": {"Regex": DEEPSEEK_V41_SPLIT_0}},
                        {"type": "Split", "pattern": {"Regex": DEEPSEEK_V41_SPLIT_1}},
                        {"type": "Split", "pattern": {"Regex": DEEPSEEK_V41_SPLIT_2_LITERAL}}
                    ]
                }),
                FastPretok::DeepSeekV41,
            ),
        ];

        let prompt = concat!(
            "   ab 1234 it's we're café — 世界\n",
            "    ab   123  !a\u{0301}b  0\u{0661}2\r\n"
        )
        .repeat(700);
        assert!(prompt.len() > PARALLEL_SEGMENT_BYTES);
        let short_mixed =
            "   ab 1234 it's we're café — 世界\n    ab   123  !a\u{0301}b  0\u{0661}2\r\n";

        for (label, pre_tok, expected_kind) in cases {
            let tok = build_tok(pre_tok.clone());
            assert_eq!(tok.fast_pretok, expected_kind, "{label}");
            let mut slow = build_tok(pre_tok);
            slow.fast_pretok = FastPretok::None;

            let ref_ids = with_tokenizer_threads(1, || slow.encode(&prompt)).unwrap();
            let seq_ids = with_tokenizer_threads(1, || tok.encode(&prompt)).unwrap();
            let par_ids = with_tokenizer_threads(4, || tok.encode(&prompt)).unwrap();
            assert_eq!(seq_ids, ref_ids, "{label} seq encode");
            assert_eq!(par_ids, ref_ids, "{label} par encode");

            let tail_from = prompt.len() - 4096;
            let ref_edges = with_tokenizer_threads(1, || {
                slow.encode_prompt_with_tail_edges(&prompt, &[], tail_from)
            })
            .unwrap();
            let par_edges = with_tokenizer_threads(4, || {
                tok.encode_prompt_with_tail_edges(&prompt, &[], tail_from)
            })
            .unwrap();
            assert_eq!(par_edges.ids, ref_edges.ids, "{label} tail ids");
            assert_eq!(par_edges.edges, ref_edges.edges, "{label} tail edges");

            // Exhaustive `piece_boundary` parity at every byte offset (including
            // non-char-boundaries inside multi-byte UTF-8 and out-of-bounds).
            for off in 0..=short_mixed.len() + 1 {
                assert_eq!(
                    tok.piece_boundary(short_mixed, off),
                    slow.piece_boundary(short_mixed, off),
                    "{label} piece_boundary mismatch at offset {off}"
                );
            }

            // `prompt_cut_offsets` and `plain_segment_cut` with mid-piece limits.
            for limit in [1, 5, 19, 32, short_mixed.len() - 3, short_mixed.len()] {
                let ref_cuts = slow.prompt_cut_offsets(short_mixed, &[], limit).unwrap();
                let fast_cuts = tok.prompt_cut_offsets(short_mixed, &[], limit).unwrap();
                assert_eq!(fast_cuts, ref_cuts, "{label} cuts at limit {limit}");
                let ref_seg = slow
                    .plain_segment_cut(short_mixed, 0, limit, &ref_cuts)
                    .unwrap();
                let fast_seg = tok
                    .plain_segment_cut(short_mixed, 0, limit, &ref_cuts)
                    .unwrap();
                assert_eq!(
                    fast_seg, ref_seg,
                    "{label} plain_segment_cut at limit {limit}"
                );
            }

            // Suffix slice starting at a boundary deep inside `prompt`.
            let deep_cut = prompt.len() - 256;
            let deep_cuts = slow.prompt_cut_offsets(&prompt, &[], prompt.len()).unwrap();
            let valid_start = *deep_cuts.iter().find(|&&c| c >= deep_cut).unwrap();
            let ref_slice = with_tokenizer_threads(1, || {
                slow.encode_prompt_slice(&prompt, &[], valid_start, &[], valid_start)
            })
            .unwrap();
            let fast_slice = with_tokenizer_threads(4, || {
                tok.encode_prompt_slice(&prompt, &[], valid_start, &[], valid_start)
            })
            .unwrap();
            assert_eq!(fast_slice.ids, ref_slice.ids, "{label} suffix ids");
            assert_eq!(fast_slice.edges, ref_slice.edges, "{label} suffix edges");
        }
    }
}
