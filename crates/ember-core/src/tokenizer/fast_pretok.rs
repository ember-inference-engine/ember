//! Table-driven single-pass pre-tokenizers (pure ASCII plus inline verified
//! Unicode `\p{P}`/`\p{S}` punctuation/symbols with local regex bailout) and
//! provably exact cut finders for DeepSeek V4.1 and GPT-4 / Qwen / Llama 3.

use super::{visit_split_pieces, Split};
use std::ops::{ControlFlow, Range};

/// Exact three-split pre-tokenizer sequence shipped by DeepSeek V4.1.
#[cfg(test)]
pub(super) const DEEPSEEK_V41_SPLIT_0: &str = r"\p{N}{1,3}";
#[cfg(not(test))]
const DEEPSEEK_V41_SPLIT_0: &str = r"\p{N}{1,3}";
#[cfg(test)]
pub(super) const DEEPSEEK_V41_SPLIT_1: &str = "[一-龥\u{3040}-ゟ゠-ヿ]+";
#[cfg(not(test))]
const DEEPSEEK_V41_SPLIT_1: &str = "[一-龥\u{3040}-ゟ゠-ヿ]+";
#[cfg(test)]
pub(super) const DEEPSEEK_V41_SPLIT_2_LITERAL: &str = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";
#[cfg(not(test))]
const DEEPSEEK_V41_SPLIT_2_LITERAL: &str = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";
#[cfg(test)]
pub(super) const DEEPSEEK_V41_SPLIT_2_ESCAPED: &str = r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##;
#[cfg(not(test))]
const DEEPSEEK_V41_SPLIT_2_ESCAPED: &str = r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##;

pub(super) fn is_deepseek_v41_splits(sources: &[&str]) -> bool {
    sources.len() == 3
        && sources[0] == DEEPSEEK_V41_SPLIT_0
        && sources[1] == DEEPSEEK_V41_SPLIT_1
        && (sources[2] == DEEPSEEK_V41_SPLIT_2_LITERAL
            || sources[2] == DEEPSEEK_V41_SPLIT_2_ESCAPED)
}

#[inline(always)]
fn is_ascii_ws(b: u8) -> bool {
    matches!(b, b'\t' | b'\n' | 0x0b | 0x0c | b'\r' | b' ')
}

const DS_NON_ASCII: u8 = 0;
const DS_DIGIT: u8 = 1;
const DS_ALPHA: u8 = 2;
const DS_PUNCT: u8 = 3;
const DS_WS: u8 = 4;
const DS_NL: u8 = 5;
const DS_CTRL: u8 = 6;

const DS_CLS: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut i = 0usize;
    while i < 128 {
        let b = i as u8;
        table[i] = if b >= b'0' && b <= b'9' {
            DS_DIGIT
        } else if (b >= b'A' && b <= b'Z') || (b >= b'a' && b <= b'z') {
            DS_ALPHA
        } else if (b >= b'!' && b <= b'/')
            || (b >= b':' && b <= b'@')
            || (b >= b'[' && b <= b'`')
            || (b >= b'{' && b <= b'~')
        {
            DS_PUNCT
        } else if b == b'\r' || b == b'\n' {
            DS_NL
        } else if b == b' ' || b == b'\t' || b == 0x0b || b == 0x0c {
            DS_WS
        } else {
            DS_CTRL
        };
        i += 1;
    }
    table
};

const G4_NON_ASCII: u8 = 0;
const G4_ALPHA: u8 = 1;
const G4_DIGIT: u8 = 2;
const G4_WS: u8 = 3;
const G4_NL: u8 = 4;
const G4_OTHER: u8 = 5;

const G4_CLS: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut i = 0usize;
    while i < 128 {
        let b = i as u8;
        table[i] = if (b >= b'A' && b <= b'Z') || (b >= b'a' && b <= b'z') {
            G4_ALPHA
        } else if b >= b'0' && b <= b'9' {
            G4_DIGIT
        } else if b == b'\r' || b == b'\n' {
            G4_NL
        } else if b == b' ' || b == b'\t' || b == 0x0b || b == 0x0c {
            G4_WS
        } else {
            G4_OTHER
        };
        i += 1;
    }
    table
};

/// Recognized pre-tokenizer families that admit a single-pass ASCII state
/// machine and provably exact local cut boundaries across arbitrary UTF-8.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FastPretok {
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

/// Safe subset of non-ASCII code points guaranteed to be neither `\p{N}` nor
/// CJK/Kana (`[一-龥\u{3040}-ゟ゠-ヿ]`), covering common technical punctuation
/// and symbols (`§`, `—`, `–`, `…`, `“`, `”`, `→`, `←`, `≠`, `≤`, box drawing).
#[inline(always)]
pub(super) fn is_safe_non_num_non_cjk(c: char) -> bool {
    let u = c as u32;
    (u < 0x80 && !(b'0' as u32..=b'9' as u32).contains(&u))
        || u == 0x00A7
        || (0x2000..=0x206F).contains(&u)
        || (0x2190..=0x23FF).contains(&u)
        || (0x2500..=0x26FF).contains(&u)
}

impl FastPretok {
    pub(super) fn detect(sources: &[&str]) -> Self {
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
    pub(super) fn is_enabled(self) -> bool {
        !matches!(self, Self::None)
    }

    #[inline(always)]
    pub(super) fn is_safe_cut(self, bytes: &[u8], cut: usize) -> bool {
        match self {
            Self::None => false,
            Self::DeepSeekV41 => is_deepseek_safe_cut(bytes, cut),
            Self::Gpt4 { digit_max, .. } => is_gpt4_safe_cut(bytes, cut, digit_max),
        }
    }

    /// Return the first split index in `splits` that needs to run on a narrow
    /// non-ASCII `span`. For DeepSeek V4.1, spans composed solely of non-digit
    /// ASCII and non-numeric/non-CJK symbols (e.g. `—`, `→`, `…`, `§`, smart
    /// quotes) cannot match splits 0 (`\p{N}{1,3}`) or 1 (CJK/Kana).
    #[inline]
    pub(super) fn non_ascii_split_start(self, span: &str, splits_len: usize) -> usize {
        if matches!(self, Self::DeepSeekV41)
            && splits_len == 3
            && span.chars().all(is_safe_non_num_non_cjk)
        {
            2
        } else {
            0
        }
    }

    #[inline]
    pub(super) fn visit_pieces<B>(
        self,
        text: &str,
        base: usize,
        splits: &[Split],
        f: &mut impl FnMut(Range<usize>) -> ControlFlow<B>,
    ) -> ControlFlow<B> {
        match self {
            Self::DeepSeekV41 => {
                if let Some(res) =
                    super::simd::try_visit_deepseek_pieces_avx2(text, base, splits, f)
                {
                    return res;
                }
                visit_deepseek_pieces(text, base, splits, f)
            }
            Self::Gpt4 {
                digit_max,
                space_lookahead,
            } => {
                if let Some(res) = super::simd::try_visit_gpt4_pieces_avx2(
                    text,
                    base,
                    digit_max,
                    space_lookahead,
                    splits,
                    f,
                ) {
                    return res;
                }
                visit_gpt4_pieces(text, base, digit_max, space_lookahead, splits, f)
            }
            Self::None => visit_split_pieces(splits, text, base, f),
        }
    }

    #[cfg(test)]
    pub(super) fn visit_ascii<B>(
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

    /// Find one provably exact piece cut offset near `want` inside `segment`
    /// (`0 < cut < segment.len()`), preferring a forward scan near `want` and
    /// falling back to a backward scan if the tail has no safe cut.
    pub(super) fn safe_cut_near(self, segment: &str, want: usize) -> Option<usize> {
        let bytes = segment.as_bytes();
        let n = bytes.len();
        if !self.is_enabled() || n < 2 {
            return None;
        }
        let anchor = want.clamp(1, n - 1);
        let fwd_limit = anchor.saturating_add(4096).min(n);
        let mut cut = anchor;
        while cut < fwd_limit {
            if self.is_safe_cut(bytes, cut) {
                return Some(cut);
            }
            cut += 1;
        }
        let mut back = anchor - 1;
        while back > 0 {
            if self.is_safe_cut(bytes, back) {
                return Some(back);
            }
            back -= 1;
        }
        while cut < n {
            if self.is_safe_cut(bytes, cut) {
                return Some(cut);
            }
            cut += 1;
        }
        None
    }

    /// Find up to `parts - 1` provably exact piece cut offsets inside `segment`,
    /// giving the final chunk (run on the calling thread after worker spawns)
    /// `3/4` weight when `segment` is large enough to overlap spawn latency.
    pub(super) fn balanced_chunk_cuts(self, segment: &str, parts: usize) -> Vec<usize> {
        let mut cuts = Vec::with_capacity(parts + 1);
        cuts.push(0);
        if parts > 1 && segment.len() >= 2 && self.is_enabled() {
            let n = segment.len();
            let discount = n >= 64 * 1024 && parts >= 3;
            let caller_w = if discount { 3usize } else { 4usize };
            let total_w = (parts - 1) * 4 + caller_w;
            for k in 1..parts {
                let want = ((n as u128 * (k * 4) as u128) / (total_w as u128)) as usize;
                let prev = *cuts.last().unwrap_or(&0);
                if want <= prev || want >= n {
                    continue;
                }
                if let Some(rel) = self.safe_cut_near(&segment[prev..], want - prev) {
                    let cut = prev + rel;
                    if cut > prev && cut < n {
                        cuts.push(cut);
                    }
                }
            }
        }
        if *cuts.last().unwrap_or(&0) < segment.len() {
            cuts.push(segment.len());
        }
        cuts
    }

    /// Find up to `parts - 1` provably exact piece cut offsets inside `segment`.
    #[cfg(test)]
    pub(super) fn safe_chunk_cuts(self, segment: &str, parts: usize) -> Vec<usize> {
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
#[cfg(test)]
pub(super) fn visit_gpt4_ascii_pieces<B>(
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
        let c = G4_CLS[b as usize];
        // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if b == b'\'' && p + 1 < n {
            let c1 = bytes[p + 1] | 0x20;
            if matches!(c1, b's' | b't' | b'm' | b'd') {
                let st = p;
                p += 2;
                f(base + st..base + p)?;
                continue;
            }
            if p + 2 < n {
                let c2 = bytes[p + 2] | 0x20;
                if matches!((c1, c2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
                    let st = p;
                    p += 3;
                    f(base + st..base + p)?;
                    continue;
                }
            }
        }
        // Branch 2a: [\p{L}\p{M}]+
        if c == G4_ALPHA {
            let st = p;
            p += 1;
            while p < n && G4_CLS[bytes[p] as usize] == G4_ALPHA {
                p += 1;
            }
            f(base + st..base + p)?;
            continue;
        }
        // Branch 2b: [^\r\n\p{L}\p{N}][\p{L}\p{M}]+
        if c != G4_NL && c != G4_DIGIT && p + 1 < n && G4_CLS[bytes[p + 1] as usize] == G4_ALPHA {
            let st = p;
            p += 2;
            while p < n && G4_CLS[bytes[p] as usize] == G4_ALPHA {
                p += 1;
            }
            f(base + st..base + p)?;
            continue;
        }
        // Branch 3: \p{N} or \p{N}{1,3}
        if c == G4_DIGIT {
            let st = p;
            let limit = (p + max_digits).min(n);
            p += 1;
            while p < limit && G4_CLS[bytes[p] as usize] == G4_DIGIT {
                p += 1;
            }
            f(base + st..base + p)?;
            continue;
        }
        // Branch 4a: [^\s\p{L}\p{M}\p{N}]+[\r\n]*
        if c == G4_OTHER {
            let st = p;
            p += 1;
            while p < n && G4_CLS[bytes[p] as usize] == G4_OTHER {
                p += 1;
            }
            while p < n && G4_CLS[bytes[p] as usize] == G4_NL {
                p += 1;
            }
            f(base + st..base + p)?;
            continue;
        }
        // Branch 4b: ' '[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        if b == b' ' && p + 1 < n && G4_CLS[bytes[p + 1] as usize] == G4_OTHER {
            let st = p;
            p += 2;
            while p < n && G4_CLS[bytes[p] as usize] == G4_OTHER {
                p += 1;
            }
            while p < n && G4_CLS[bytes[p] as usize] == G4_NL {
                p += 1;
            }
            f(base + st..base + p)?;
            continue;
        }
        // Branches 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+
        debug_assert!(c == G4_WS || c == G4_NL);
        let st = p;
        let mut last_nl = (c == G4_NL).then_some(p + 1);
        let mut q = p + 1;
        while q < n {
            let nc = G4_CLS[bytes[q] as usize];
            if nc == G4_WS {
                q += 1;
            } else if nc == G4_NL {
                q += 1;
                last_nl = Some(q);
            } else {
                break;
            }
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
#[inline(always)]
pub(super) fn is_gpt4_safe_cut(bytes: &[u8], cut: usize, digit_max: u8) -> bool {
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
#[cfg(test)]
pub(super) fn visit_deepseek_ascii_pieces<B>(
    text: &str,
    base: usize,
    f: &mut impl FnMut(Range<usize>) -> ControlFlow<B>,
) -> ControlFlow<B> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut p = 0usize;
    while p < n {
        let start = p;
        let b = bytes[p];
        let c = DS_CLS[b as usize];
        p += 1;
        if c == DS_ALPHA {
            while p < n && DS_CLS[bytes[p] as usize] == DS_ALPHA {
                p += 1;
            }
        } else if c == DS_DIGIT {
            let limit = (start + 3).min(n);
            while p < limit && DS_CLS[bytes[p] as usize] == DS_DIGIT {
                p += 1;
            }
        } else if c != DS_NL && p < n && DS_CLS[bytes[p] as usize] == DS_ALPHA {
            p += 1;
            while p < n && DS_CLS[bytes[p] as usize] == DS_ALPHA {
                p += 1;
            }
        } else if c == DS_PUNCT || (b == b' ' && p < n && DS_CLS[bytes[p] as usize] == DS_PUNCT) {
            while p < n && DS_CLS[bytes[p] as usize] == DS_PUNCT {
                p += 1;
            }
            while p < n && DS_CLS[bytes[p] as usize] == DS_NL {
                p += 1;
            }
        } else if c == DS_WS || c == DS_NL {
            let mut last_nl = (c == DS_NL).then_some(p);
            while p < n {
                let nc = DS_CLS[bytes[p] as usize];
                if nc == DS_WS {
                    p += 1;
                } else if nc == DS_NL {
                    p += 1;
                    last_nl = Some(p);
                } else {
                    break;
                }
            }
            if let Some(end) = last_nl {
                p = end;
            } else if p < n && DS_CLS[bytes[p] as usize] != DS_DIGIT && p - start >= 2 {
                p -= 1;
            }
        } else {
            while p < n {
                if DS_CLS[bytes[p] as usize] != DS_CTRL
                    || (p + 1 < n && DS_CLS[bytes[p + 1] as usize] == DS_ALPHA)
                {
                    break;
                }
                p += 1;
            }
        }
        f(base + start..base + p)?;
    }
    ControlFlow::Continue(())
}

/// Whether `cut` (`0 < cut < bytes.len()`) is a provably exact piece boundary
/// under DeepSeek V4.1's three-split sequence across arbitrary UTF-8 input.
#[inline(always)]
pub(super) fn is_deepseek_safe_cut(bytes: &[u8], cut: usize) -> bool {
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

/// Byte length (`2` or `3`) of a verified non-ASCII Unicode punctuation or
/// symbol (`[\p{P}\p{S}]`, disjoint from `\p{L}`, `\p{M}`, `\p{N}`, `\s`, and
/// CJK/Kana) starting at `bytes[p]` (where caller guarantees `bytes` is valid
/// UTF-8 and `bytes[p] >= 0x80`), or `0` if not in the fast set.
#[inline(always)]
pub(super) fn upunct_len(bytes: &[u8], p: usize) -> usize {
    let b0 = bytes[p];
    match b0 {
        0xE2 if p + 2 < bytes.len() => {
            let u =
                0x2000u32 | (u32::from(bytes[p + 1] & 0x3F) << 6) | u32::from(bytes[p + 2] & 0x3F);
            if matches!(
                u,
                0x2010..=0x2027 | 0x2030..=0x205E | 0x2190..=0x23FF | 0x2500..=0x26FF
            ) {
                3
            } else {
                0
            }
        }
        0xC2 if p + 1 < bytes.len() => {
            let u = 0x0080u32 | u32::from(bytes[p + 1] & 0x3F);
            if matches!(
                u,
                0x00A1..=0x00A9
                    | 0x00AB..=0x00AC
                    | 0x00AE..=0x00B1
                    | 0x00B4
                    | 0x00B6..=0x00B8
                    | 0x00BB
                    | 0x00BF
            ) {
                2
            } else {
                0
            }
        }
        0xC3 if p + 1 < bytes.len() => {
            let b1 = bytes[p + 1];
            if b1 == 0x97 || b1 == 0xB7 {
                // U+00D7 (×) and U+00F7 (÷)
                2
            } else {
                0
            }
        }
        0xEF if p + 2 < bytes.len() => {
            let b1 = bytes[p + 1];
            if b1 == 0xBC || b1 == 0xBD {
                let u = 0xF000u32 | (u32::from(b1 & 0x3F) << 6) | u32::from(bytes[p + 2] & 0x3F);
                if matches!(
                    u,
                    0xFF01..=0xFF0F | 0xFF1A..=0xFF20 | 0xFF3B..=0xFF40 | 0xFF5B..=0xFF65
                ) {
                    3
                } else {
                    0
                }
            } else {
                0
            }
        }
        _ => 0,
    }
}

#[cold]
#[inline(never)]
fn bail_non_ascii<B>(
    fast: FastPretok,
    text: &str,
    base: usize,
    start: usize,
    non_ascii: usize,
    splits: &[Split],
    f: &mut impl FnMut(Range<usize>) -> ControlFlow<B>,
) -> ControlFlow<B, usize> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut safe_after = n;
    let mut fwd = non_ascii + 1;
    while fwd < n {
        if fast.is_safe_cut(bytes, fwd) {
            safe_after = fwd;
            break;
        }
        fwd += 1;
    }
    let span = &text[start..safe_after];
    let split_start = fast.non_ascii_split_start(span, splits.len());
    visit_split_pieces(&splits[split_start..], span, base + start, f)?;
    ControlFlow::Continue(safe_after)
}

/// Single-pass pre-tokenizer for arbitrary UTF-8 under DeepSeek V4.1's
/// three-split sequence, handling ASCII and verified Unicode `\p{P}`/`\p{S}`
/// inline and bailing only narrow clusters around other non-ASCII scalars to
/// `splits` without an upfront `is_ascii()` full-buffer scan.
pub(super) fn visit_deepseek_pieces<B>(
    text: &str,
    base: usize,
    splits: &[Split],
    f: &mut impl FnMut(Range<usize>) -> ControlFlow<B>,
) -> ControlFlow<B> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut p = 0usize;
    while p < n {
        let start = p;
        let b = bytes[p];
        let c = DS_CLS[b as usize];
        if c == DS_ALPHA {
            p += 1;
            while p < n && DS_CLS[bytes[p] as usize] == DS_ALPHA {
                p += 1;
            }
            if p < n && bytes[p] >= 0x80 && upunct_len(bytes, p) == 0 {
                match bail_non_ascii(FastPretok::DeepSeekV41, text, base, start, p, splits, f) {
                    ControlFlow::Continue(next) => {
                        p = next;
                        continue;
                    }
                    ControlFlow::Break(brk) => return ControlFlow::Break(brk),
                }
            }
            f(base + start..base + p)?;
            continue;
        }
        if c == DS_NON_ASCII {
            let ulen = upunct_len(bytes, p);
            if ulen == 0 {
                match bail_non_ascii(FastPretok::DeepSeekV41, text, base, start, p, splits, f) {
                    ControlFlow::Continue(next) => {
                        p = next;
                        continue;
                    }
                    ControlFlow::Break(brk) => return ControlFlow::Break(brk),
                }
            }
            p += ulen;
            let mut bailed = false;
            while p < n {
                let nc = DS_CLS[bytes[p] as usize];
                if nc == DS_PUNCT {
                    p += 1;
                } else if nc == DS_NON_ASCII {
                    let next_ulen = upunct_len(bytes, p);
                    if next_ulen != 0 {
                        p += next_ulen;
                    } else {
                        match bail_non_ascii(
                            FastPretok::DeepSeekV41,
                            text,
                            base,
                            start,
                            p,
                            splits,
                            f,
                        ) {
                            ControlFlow::Continue(next) => {
                                p = next;
                                bailed = true;
                                break;
                            }
                            ControlFlow::Break(brk) => return ControlFlow::Break(brk),
                        }
                    }
                } else {
                    break;
                }
            }
            if bailed {
                continue;
            }
            while p < n && DS_CLS[bytes[p] as usize] == DS_NL {
                p += 1;
            }
            f(base + start..base + p)?;
            continue;
        }
        p += 1;
        if c == DS_DIGIT {
            let limit = (start + 3).min(n);
            while p < limit && DS_CLS[bytes[p] as usize] == DS_DIGIT {
                p += 1;
            }
            if p < limit && bytes[p] >= 0x80 && upunct_len(bytes, p) == 0 {
                match bail_non_ascii(FastPretok::DeepSeekV41, text, base, start, p, splits, f) {
                    ControlFlow::Continue(next) => {
                        p = next;
                        continue;
                    }
                    ControlFlow::Break(brk) => return ControlFlow::Break(brk),
                }
            }
        } else if c != DS_NL && p < n && DS_CLS[bytes[p] as usize] == DS_ALPHA {
            p += 1;
            while p < n && DS_CLS[bytes[p] as usize] == DS_ALPHA {
                p += 1;
            }
            if p < n && bytes[p] >= 0x80 && upunct_len(bytes, p) == 0 {
                match bail_non_ascii(FastPretok::DeepSeekV41, text, base, start, p, splits, f) {
                    ControlFlow::Continue(next) => {
                        p = next;
                        continue;
                    }
                    ControlFlow::Break(brk) => return ControlFlow::Break(brk),
                }
            }
        } else if c == DS_PUNCT
            || (b == b' '
                && p < n
                && (DS_CLS[bytes[p] as usize] == DS_PUNCT
                    || (bytes[p] >= 0x80 && upunct_len(bytes, p) != 0)))
        {
            let mut bailed = false;
            while p < n {
                let nc = DS_CLS[bytes[p] as usize];
                if nc == DS_PUNCT {
                    p += 1;
                } else if nc == DS_NON_ASCII {
                    let ulen = upunct_len(bytes, p);
                    if ulen != 0 {
                        p += ulen;
                    } else {
                        match bail_non_ascii(
                            FastPretok::DeepSeekV41,
                            text,
                            base,
                            start,
                            p,
                            splits,
                            f,
                        ) {
                            ControlFlow::Continue(next) => {
                                p = next;
                                bailed = true;
                                break;
                            }
                            ControlFlow::Break(brk) => return ControlFlow::Break(brk),
                        }
                    }
                } else {
                    break;
                }
            }
            if bailed {
                continue;
            }
            while p < n && DS_CLS[bytes[p] as usize] == DS_NL {
                p += 1;
            }
        } else if c == DS_WS || c == DS_NL {
            let mut last_nl = (c == DS_NL).then_some(p);
            let mut bailed = false;
            while p < n {
                let nc = DS_CLS[bytes[p] as usize];
                if nc == DS_WS {
                    p += 1;
                } else if nc == DS_NL {
                    p += 1;
                    last_nl = Some(p);
                } else if nc == DS_NON_ASCII {
                    if upunct_len(bytes, p) != 0 {
                        break;
                    }
                    match bail_non_ascii(FastPretok::DeepSeekV41, text, base, start, p, splits, f) {
                        ControlFlow::Continue(next) => {
                            p = next;
                            bailed = true;
                            break;
                        }
                        ControlFlow::Break(brk) => return ControlFlow::Break(brk),
                    }
                } else {
                    break;
                }
            }
            if bailed {
                continue;
            }
            if let Some(end) = last_nl {
                p = end;
            } else if p < n
                && (bytes[p] >= 0x80 || DS_CLS[bytes[p] as usize] != DS_DIGIT)
                && p - start >= 2
            {
                p -= 1;
            }
        } else {
            let mut bailed = false;
            while p < n {
                let nc = DS_CLS[bytes[p] as usize];
                if nc == DS_NON_ASCII {
                    if upunct_len(bytes, p) != 0 {
                        break;
                    }
                    match bail_non_ascii(FastPretok::DeepSeekV41, text, base, start, p, splits, f) {
                        ControlFlow::Continue(next) => {
                            p = next;
                            bailed = true;
                            break;
                        }
                        ControlFlow::Break(brk) => return ControlFlow::Break(brk),
                    }
                }
                if nc != DS_CTRL {
                    break;
                }
                if p + 1 < n {
                    let n2 = DS_CLS[bytes[p + 1] as usize];
                    if n2 == DS_ALPHA {
                        break;
                    }
                    if n2 == DS_NON_ASCII && upunct_len(bytes, p + 1) == 0 {
                        match bail_non_ascii(
                            FastPretok::DeepSeekV41,
                            text,
                            base,
                            start,
                            p + 1,
                            splits,
                            f,
                        ) {
                            ControlFlow::Continue(next) => {
                                p = next;
                                bailed = true;
                                break;
                            }
                            ControlFlow::Break(brk) => return ControlFlow::Break(brk),
                        }
                    }
                }
                p += 1;
            }
            if bailed {
                continue;
            }
        }
        f(base + start..base + p)?;
    }
    ControlFlow::Continue(())
}

/// Single-pass pre-tokenizer for arbitrary UTF-8 under GPT-4 / Qwen 2–3.8 /
/// Llama 3 (`cl100k_base`), handling ASCII and verified Unicode `\p{P}`/`\p{S}`
/// inline and bailing only narrow clusters around other non-ASCII scalars to
/// `splits`.
pub(super) fn visit_gpt4_pieces<B>(
    text: &str,
    base: usize,
    digit_max: u8,
    space_lookahead: bool,
    splits: &[Split],
    f: &mut impl FnMut(Range<usize>) -> ControlFlow<B>,
) -> ControlFlow<B> {
    let fast = FastPretok::Gpt4 {
        digit_max,
        space_lookahead,
    };
    let bytes = text.as_bytes();
    let n = bytes.len();
    let max_digits = usize::from(digit_max);
    let mut p = 0usize;
    while p < n {
        let start = p;
        let b = bytes[p];
        let c = G4_CLS[b as usize];
        // Branch 0: non-ASCII
        if c == G4_NON_ASCII {
            let ulen = upunct_len(bytes, p);
            if ulen == 0 {
                match bail_non_ascii(fast, text, base, start, p, splits, f) {
                    ControlFlow::Continue(next) => {
                        p = next;
                        continue;
                    }
                    ControlFlow::Break(brk) => return ControlFlow::Break(brk),
                }
            }
            p += ulen;
            // Branch 2b: [^\r\n\p{L}\p{N}][\p{L}\p{M}]+
            if p < n && G4_CLS[bytes[p] as usize] == G4_ALPHA {
                p += 1;
                while p < n && G4_CLS[bytes[p] as usize] == G4_ALPHA {
                    p += 1;
                }
                if p < n && bytes[p] >= 0x80 && upunct_len(bytes, p) == 0 {
                    match bail_non_ascii(fast, text, base, start, p, splits, f) {
                        ControlFlow::Continue(next) => {
                            p = next;
                            continue;
                        }
                        ControlFlow::Break(brk) => return ControlFlow::Break(brk),
                    }
                }
                f(base + start..base + p)?;
                continue;
            }
            // Branch 4a: [^\s\p{L}\p{M}\p{N}]+[\r\n]*
            let mut bailed = false;
            while p < n {
                let nc = G4_CLS[bytes[p] as usize];
                if nc == G4_OTHER {
                    p += 1;
                } else if nc == G4_NON_ASCII {
                    let next_ulen = upunct_len(bytes, p);
                    if next_ulen != 0 {
                        p += next_ulen;
                    } else {
                        match bail_non_ascii(fast, text, base, start, p, splits, f) {
                            ControlFlow::Continue(next) => {
                                p = next;
                                bailed = true;
                                break;
                            }
                            ControlFlow::Break(brk) => return ControlFlow::Break(brk),
                        }
                    }
                } else {
                    break;
                }
            }
            if bailed {
                continue;
            }
            while p < n && G4_CLS[bytes[p] as usize] == G4_NL {
                p += 1;
            }
            f(base + start..base + p)?;
            continue;
        }
        // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if b == b'\'' && p + 1 < n {
            let c1 = bytes[p + 1] | 0x20;
            if matches!(c1, b's' | b't' | b'm' | b'd') {
                p += 2;
                f(base + start..base + p)?;
                continue;
            }
            if p + 2 < n {
                let c2 = bytes[p + 2] | 0x20;
                if matches!((c1, c2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
                    p += 3;
                    f(base + start..base + p)?;
                    continue;
                }
            }
        }
        // Branch 2a: [\p{L}\p{M}]+
        if c == G4_ALPHA {
            p += 1;
            while p < n && G4_CLS[bytes[p] as usize] == G4_ALPHA {
                p += 1;
            }
            if p < n && bytes[p] >= 0x80 && upunct_len(bytes, p) == 0 {
                match bail_non_ascii(fast, text, base, start, p, splits, f) {
                    ControlFlow::Continue(next) => {
                        p = next;
                        continue;
                    }
                    ControlFlow::Break(brk) => return ControlFlow::Break(brk),
                }
            }
            f(base + start..base + p)?;
            continue;
        }
        // Branch 2b: [^\r\n\p{L}\p{N}][\p{L}\p{M}]+
        if c != G4_NL && c != G4_DIGIT && p + 1 < n && G4_CLS[bytes[p + 1] as usize] == G4_ALPHA {
            p += 2;
            while p < n && G4_CLS[bytes[p] as usize] == G4_ALPHA {
                p += 1;
            }
            if p < n && bytes[p] >= 0x80 && upunct_len(bytes, p) == 0 {
                match bail_non_ascii(fast, text, base, start, p, splits, f) {
                    ControlFlow::Continue(next) => {
                        p = next;
                        continue;
                    }
                    ControlFlow::Break(brk) => return ControlFlow::Break(brk),
                }
            }
            f(base + start..base + p)?;
            continue;
        }
        // Branch 3: \p{N} or \p{N}{1,3}
        if c == G4_DIGIT {
            let limit = (p + max_digits).min(n);
            p += 1;
            while p < limit && G4_CLS[bytes[p] as usize] == G4_DIGIT {
                p += 1;
            }
            if p < limit && bytes[p] >= 0x80 && upunct_len(bytes, p) == 0 {
                match bail_non_ascii(fast, text, base, start, p, splits, f) {
                    ControlFlow::Continue(next) => {
                        p = next;
                        continue;
                    }
                    ControlFlow::Break(brk) => return ControlFlow::Break(brk),
                }
            }
            f(base + start..base + p)?;
            continue;
        }
        // Branch 4a/4b: ' '?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        if c == G4_OTHER
            || (b == b' '
                && p + 1 < n
                && (G4_CLS[bytes[p + 1] as usize] == G4_OTHER
                    || (bytes[p + 1] >= 0x80 && upunct_len(bytes, p + 1) != 0)))
        {
            p += 1;
            let mut bailed = false;
            while p < n {
                let nc = G4_CLS[bytes[p] as usize];
                if nc == G4_OTHER {
                    p += 1;
                } else if nc == G4_NON_ASCII {
                    let ulen = upunct_len(bytes, p);
                    if ulen != 0 {
                        p += ulen;
                    } else {
                        match bail_non_ascii(fast, text, base, start, p, splits, f) {
                            ControlFlow::Continue(next) => {
                                p = next;
                                bailed = true;
                                break;
                            }
                            ControlFlow::Break(brk) => return ControlFlow::Break(brk),
                        }
                    }
                } else {
                    break;
                }
            }
            if bailed {
                continue;
            }
            while p < n && G4_CLS[bytes[p] as usize] == G4_NL {
                p += 1;
            }
            f(base + start..base + p)?;
            continue;
        }
        // Branches 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+
        debug_assert!(c == G4_WS || c == G4_NL);
        let mut last_nl = (c == G4_NL).then_some(p + 1);
        let mut q = p + 1;
        let mut bailed = false;
        while q < n {
            let nc = G4_CLS[bytes[q] as usize];
            if nc == G4_WS {
                q += 1;
            } else if nc == G4_NL {
                q += 1;
                last_nl = Some(q);
            } else if nc == G4_NON_ASCII {
                if upunct_len(bytes, q) != 0 {
                    break;
                }
                match bail_non_ascii(fast, text, base, start, q, splits, f) {
                    ControlFlow::Continue(next) => {
                        p = next;
                        bailed = true;
                        break;
                    }
                    ControlFlow::Break(brk) => return ControlFlow::Break(brk),
                }
            } else {
                break;
            }
        }
        if bailed {
            continue;
        }
        if let Some(nl_end) = last_nl {
            f(base + start..base + nl_end)?;
            p = nl_end;
        } else if space_lookahead && q < n && q - start >= 2 {
            f(base + start..base + q - 1)?;
            p = q - 1;
        } else {
            f(base + start..base + q)?;
            p = q;
        }
    }
    ControlFlow::Continue(())
}

/// Single-byte search (`memchr` equivalent): runtime-dispatched 4x32-byte AVX2
/// with zero-unsafe 64-bit SWAR fallback for short haystacks and non-AVX2 CPUs.
#[inline]
pub(super) fn find_byte(haystack: &[u8], needle: u8) -> Option<usize> {
    if let Some(res) = super::simd::try_find_byte_avx2(haystack, needle) {
        return res;
    }
    find_byte_swar(haystack, needle)
}

#[inline]
pub(super) fn find_byte_swar(haystack: &[u8], needle: u8) -> Option<usize> {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    let splat = u64::from(needle) * LO;
    let mut i = 0usize;
    let end8 = haystack.len() & !7;
    while i < end8 {
        let word = u64::from_le_bytes([
            haystack[i],
            haystack[i + 1],
            haystack[i + 2],
            haystack[i + 3],
            haystack[i + 4],
            haystack[i + 5],
            haystack[i + 6],
            haystack[i + 7],
        ]);
        let x = word ^ splat;
        let m = x.wrapping_sub(LO) & !x & HI;
        if m != 0 {
            return Some(i + (m.trailing_zeros() >> 3) as usize);
        }
        i += 8;
    }
    while i < haystack.len() {
        if haystack[i] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Two-byte search (`memchr2` equivalent): runtime-dispatched 4x32-byte AVX2
/// with zero-unsafe 64-bit SWAR fallback for short haystacks and non-AVX2 CPUs.
#[inline]
pub(super) fn find_byte2(haystack: &[u8], a: u8, b: u8) -> Option<usize> {
    if let Some(res) = super::simd::try_find_byte2_avx2(haystack, a, b) {
        return res;
    }
    find_byte2_swar(haystack, a, b)
}

#[inline]
pub(super) fn find_byte2_swar(haystack: &[u8], a: u8, b: u8) -> Option<usize> {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    let splat_a = u64::from(a) * LO;
    let splat_b = u64::from(b) * LO;
    let mut i = 0usize;
    let end8 = haystack.len() & !7;
    while i < end8 {
        let word = u64::from_le_bytes([
            haystack[i],
            haystack[i + 1],
            haystack[i + 2],
            haystack[i + 3],
            haystack[i + 4],
            haystack[i + 5],
            haystack[i + 6],
            haystack[i + 7],
        ]);
        let xa = word ^ splat_a;
        let xb = word ^ splat_b;
        let m = (xa.wrapping_sub(LO) & !xa & HI) | (xb.wrapping_sub(LO) & !xb & HI);
        if m != 0 {
            return Some(i + (m.trailing_zeros() >> 3) as usize);
        }
        i += 8;
    }
    while i < haystack.len() {
        if haystack[i] == a || haystack[i] == b {
            return Some(i);
        }
        i += 1;
    }
    None
}
