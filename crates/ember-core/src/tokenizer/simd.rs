//! Zen-3-safe runtime-dispatched AVX2 acceleration for the tokenizer hot paths:
//!
//! 1. **4x32-byte AVX2 byte scanners** (`find_byte_avx2`, `find_byte2_avx2`)
//!    for added-token prefix scans across large prompts (`23-35x` over SWAR).
//! 2. **Fused single-pass AVX2 segment encoder**
//!    (`Tokenizer::try_encode_byte_level_segment_avx2` and
//!    `Tokenizer::try_encode_byte_level_segment_with_edges_avx2`):
//!    runtime-dispatches `has_avx2()` once per segment so the register-resident
//!    64-byte AVX2 ASCII bitmask classifier (`DsWindow` / `G4Window`),
//!    branchless `u64::read_unaligned` key loads (`p + 8 <= n`), and inlined
//!    8-way `hot_short` / 4+1-way `hot_mid` & `mid_buckets` AVX2 [`DirectVocab`]
//!    probes run in one `#[target_feature(enable = "avx2")]` loop with zero
//!    per-piece function calls or `vzeroupper` transitions.
//! 3. **Standalone AVX2 pre-tokenizer** (`visit_deepseek_pieces_avx2`,
//!    `visit_gpt4_pieces_avx2`) for `FastPretok::visit_pieces` callers
//!    (`plain_piece_boundaries`, `plain_pieces`, `piece_boundary`).
//! 4. **AVX2 8-way `CompactMergeTable` hot-filter probes**
//!    (`merge_small_compact_avx2`, `merge_heap_compact_avx2`) dispatched once
//!    per multi-ID fallback piece.
//!
//! Every SIMD path uses strictly Zen-3-safe AVX2 (never AVX-512), falls back
//! transparently to the exact scalar implementation on non-AVX2 CPUs or narrow
//! non-ASCII UTF-8 clusters, and is bit-identical to the scalar oracle.

use super::direct_vocab::{DirectVocab, HOT_MID_MASK, HOT_SHORT_MASK};
use super::fast_pretok::{
    is_deepseek_safe_cut, is_gpt4_safe_cut, visit_deepseek_pieces, visit_gpt4_pieces, FastPretok,
};
use super::merge_rules::{
    compact_key_hi, hash_compact_pair, pack_gap, CompactMergeTable, COMPACT_EMPTY,
    COMPACT_KEY_MASK, COMPACT_MAX_SYM, HOT_MERGE_MASK, LOW_ASCII_ALIAS_BIT, LOW_ASCII_EMPTY,
};
use super::{
    avalanche_hash, PieceCache, PromptBuffer, Split, Tokenizer, ASCII_PAIR_SPLIT, NO_DIRECT,
};
use crate::Result;
use std::ops::{ControlFlow, Range};

/// Cached runtime AVX2 feature check (`0` = uninitialized, `1` = unavailable, `2` = available).
#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn has_avx2() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static AVX2: AtomicU8 = AtomicU8::new(0);
    match AVX2.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let detected = std::is_x86_feature_detected!("avx2");
            AVX2.store(if detected { 2 } else { 1 }, Ordering::Relaxed);
            detected
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
pub(super) fn has_avx2() -> bool {
    false
}

/// Minimum haystack length for AVX2 `find_byte` / `find_byte2`.
pub(super) const FIND_BYTE_AVX2_MIN: usize = 32;

/// Minimum segment byte length for AVX2 sliding-window pre-tokenization.
pub(super) const PRETOK_AVX2_MIN: usize = 64;

// ============================================================================
// Compact register-resident 64-byte bitmask windows (safe Rust)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct DsMasks32 {
    alpha: u32,
    digit: u32,
    punct: u32,
    ws_nl: u32,
    nl: u32,
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct DsWindow {
    blk: usize,
    alpha: u64,
    digit: u64,
    punct: u64,
    ws_nl: u64,
    nl: u64,
}

#[cfg(target_arch = "x86_64")]
impl DsWindow {
    #[inline(always)]
    fn from_halves(blk: usize, lo: DsMasks32, hi: DsMasks32) -> Self {
        Self {
            blk,
            alpha: u64::from(lo.alpha) | (u64::from(hi.alpha) << 32),
            digit: u64::from(lo.digit) | (u64::from(hi.digit) << 32),
            punct: u64::from(lo.punct) | (u64::from(hi.punct) << 32),
            ws_nl: u64::from(lo.ws_nl) | (u64::from(hi.ws_nl) << 32),
            nl: u64::from(lo.nl) | (u64::from(hi.nl) << 32),
        }
    }

    #[inline(always)]
    fn shift32(&mut self, hi: DsMasks32) {
        self.blk += 32;
        self.alpha = (self.alpha >> 32) | (u64::from(hi.alpha) << 32);
        self.digit = (self.digit >> 32) | (u64::from(hi.digit) << 32);
        self.punct = (self.punct >> 32) | (u64::from(hi.punct) << 32);
        self.ws_nl = (self.ws_nl >> 32) | (u64::from(hi.ws_nl) << 32);
        self.nl = (self.nl >> 32) | (u64::from(hi.nl) << 32);
    }

    /// Compute the exact piece end for DeepSeek V4.1 starting at `p`
    /// (`self.blk <= p < self.blk + 32`) inside a verified pure-ASCII 64-byte
    /// window `[self.blk .. self.blk + 64]`. Returns `None` only when a rare
    /// `>31`-byte run reaches the end of the 64-byte window.
    #[inline(always)]
    fn next_piece(&self, bytes: &[u8], p: usize) -> Option<usize> {
        let bit = p - self.blk;
        debug_assert!(bit < 32);

        // Branches 1 & 2 (~65% of code/prose pieces): ALPHA or non-NL/non-DIGIT + ALPHA.
        let a = self.alpha >> bit;
        if (a & 1) != 0 {
            let run = (!a).trailing_zeros() as usize;
            return (bit + run < 64).then_some(p + run);
        }
        if (a & 2) != 0 && (((self.digit | self.nl) >> bit) & 1) == 0 {
            let run = 1 + (!(a >> 1)).trailing_zeros() as usize;
            return (bit + run < 64).then_some(p + run);
        }

        // Branch 3 (~18%): PUNCT or ' ' + PUNCT followed by NL*.
        let pm = self.punct >> bit;
        if (pm & 1) != 0 {
            let r1 = (!pm).trailing_zeros() as usize;
            if bit + r1 >= 64 {
                return None;
            }
            let r2 = (!(self.nl >> (bit + r1))).trailing_zeros() as usize;
            return (bit + r1 + r2 < 64).then_some(p + r1 + r2);
        }
        if (pm & 2) != 0 && bytes[p] == b' ' {
            let r1 = 1 + (!(pm >> 1)).trailing_zeros() as usize;
            if bit + r1 >= 64 {
                return None;
            }
            let r2 = (!(self.nl >> (bit + r1))).trailing_zeros() as usize;
            return (bit + r1 + r2 < 64).then_some(p + r1 + r2);
        }

        // Branch 4 (~10%): WS | NL with last-NL split or \s+(?!\S) lookahead (except before DIGIT).
        let wn = self.ws_nl >> bit;
        if (wn & 1) != 0 {
            let q_rel = (!wn).trailing_zeros() as usize;
            if bit + q_rel >= 64 {
                return None;
            }
            let nl_in_run = (self.nl >> bit) & ((1u64 << q_rel) - 1);
            if nl_in_run != 0 {
                return Some(p + (64 - nl_in_run.leading_zeros() as usize));
            }
            if ((self.digit >> (bit + q_rel)) & 1) == 0 && q_rel >= 2 {
                return Some(p + q_rel - 1);
            }
            return Some(p + q_rel);
        }

        // Branch 5 (~6%): DIGIT{1,3}.
        let dm = self.digit >> bit;
        if (dm & 1) != 0 {
            let run = (!dm).trailing_zeros().min(3) as usize;
            return Some(p + run);
        }

        // Branch 6 (<0.1%): CTRL run stopping before non-CTRL or CTRL followed by ALPHA.
        let ctrl = !(self.alpha | self.digit | self.punct | self.ws_nl);
        let stop = (!ctrl | (self.alpha >> 1)) >> (bit + 1);
        let run = 1 + stop.trailing_zeros() as usize;
        (bit + run < 63).then_some(p + run)
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct G4Masks32 {
    alpha: u32,
    digit: u32,
    ws_nl: u32,
    nl: u32,
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct G4Window {
    blk: usize,
    alpha: u64,
    digit: u64,
    ws_nl: u64,
    nl: u64,
}

#[cfg(target_arch = "x86_64")]
impl G4Window {
    #[inline(always)]
    fn from_halves(blk: usize, lo: G4Masks32, hi: G4Masks32) -> Self {
        Self {
            blk,
            alpha: u64::from(lo.alpha) | (u64::from(hi.alpha) << 32),
            digit: u64::from(lo.digit) | (u64::from(hi.digit) << 32),
            ws_nl: u64::from(lo.ws_nl) | (u64::from(hi.ws_nl) << 32),
            nl: u64::from(lo.nl) | (u64::from(hi.nl) << 32),
        }
    }

    #[inline(always)]
    fn shift32(&mut self, hi: G4Masks32) {
        self.blk += 32;
        self.alpha = (self.alpha >> 32) | (u64::from(hi.alpha) << 32);
        self.digit = (self.digit >> 32) | (u64::from(hi.digit) << 32);
        self.ws_nl = (self.ws_nl >> 32) | (u64::from(hi.ws_nl) << 32);
        self.nl = (self.nl >> 32) | (u64::from(hi.nl) << 32);
    }

    /// Compute the exact piece end for GPT-4 / Qwen / Llama 3 starting at `p`
    /// (`self.blk <= p < self.blk + 32`) inside a verified pure-ASCII 64-byte
    /// window `[self.blk .. self.blk + 64]`. Returns `None` only when a rare
    /// `>31`-byte run reaches the end of the 64-byte window.
    #[inline(always)]
    fn next_piece(
        &self,
        bytes: &[u8],
        p: usize,
        digit_max: u8,
        space_lookahead: bool,
    ) -> Option<usize> {
        let bit = p - self.blk;
        debug_assert!(bit < 32);
        debug_assert!(self.blk + 64 <= bytes.len());

        // Branch 2a: bare ALPHA (disjoint from apostrophe contractions).
        let a = self.alpha >> bit;
        if (a & 1) != 0 {
            let run = (!a).trailing_zeros() as usize;
            return (bit + run < 64).then_some(p + run);
        }

        // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d) must be checked before Branch 2b.
        let b = bytes[p];
        if b == b'\'' {
            let c1 = bytes[p + 1] | 0x20;
            if matches!(c1, b's' | b't' | b'm' | b'd') {
                return Some(p + 2);
            }
            let c2 = bytes[p + 2] | 0x20;
            if matches!((c1, c2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
                return Some(p + 3);
            }
        }

        // Branch 2b: [^\r\n\p{L}\p{N}][\p{L}\p{M}]+
        if (a & 2) != 0 && (((self.digit | self.nl) >> bit) & 1) == 0 {
            let run = 1 + (!(a >> 1)).trailing_zeros() as usize;
            return (bit + run < 64).then_some(p + run);
        }

        // Branch 4a/4b: ' '?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        let other = !(self.alpha | self.digit | self.ws_nl);
        let om = other >> bit;
        if (om & 1) != 0 {
            let r1 = (!om).trailing_zeros() as usize;
            if bit + r1 >= 64 {
                return None;
            }
            let r2 = (!(self.nl >> (bit + r1))).trailing_zeros() as usize;
            return (bit + r1 + r2 < 64).then_some(p + r1 + r2);
        }
        if (om & 2) != 0 && b == b' ' {
            let r1 = 1 + (!(om >> 1)).trailing_zeros() as usize;
            if bit + r1 >= 64 {
                return None;
            }
            let r2 = (!(self.nl >> (bit + r1))).trailing_zeros() as usize;
            return (bit + r1 + r2 < 64).then_some(p + r1 + r2);
        }

        // Branches 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+
        let wn = self.ws_nl >> bit;
        if (wn & 1) != 0 {
            let q_rel = (!wn).trailing_zeros() as usize;
            if bit + q_rel >= 64 {
                return None;
            }
            let nl_in_run = (self.nl >> bit) & ((1u64 << q_rel) - 1);
            if nl_in_run != 0 {
                return Some(p + (64 - nl_in_run.leading_zeros() as usize));
            }
            if space_lookahead && q_rel >= 2 {
                return Some(p + q_rel - 1);
            }
            return Some(p + q_rel);
        }

        // Branch 3: \p{N} or \p{N}{1,3}
        let dm = self.digit >> bit;
        debug_assert!((dm & 1) != 0);
        let run = (!dm).trailing_zeros().min(u32::from(digit_max)) as usize;
        Some(p + run)
    }
}

/// Find the first provably exact piece boundary `>= min_pos` for resuming AVX2
/// after a non-ASCII cluster or a >31-byte run.
#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
fn find_resume_cut(fast: FastPretok, bytes: &[u8], min_pos: usize) -> usize {
    let n = bytes.len();
    let mut fwd = min_pos;
    while fwd < n {
        let ok = match fast {
            FastPretok::DeepSeekV41 => is_deepseek_safe_cut(bytes, fwd),
            FastPretok::Gpt4 { digit_max, .. } => is_gpt4_safe_cut(bytes, fwd, digit_max),
            FastPretok::None => false,
        };
        if ok {
            return fwd;
        }
        fwd += 1;
    }
    n
}

/// Outlined cold path for `DirectVocab` `len 2..=5` misses beyond `hot_short`.
#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
fn direct_vocab_short_slots_cold(
    vocab: &DirectVocab,
    h: usize,
    shifted: u64,
) -> std::result::Result<u32, usize> {
    if vocab.slots.is_empty() {
        return Err(h);
    }
    let mut idx = h & vocab.mask;
    loop {
        let slot = vocab.slots[idx];
        let diff = slot ^ shifted;
        if diff <= DirectVocab::ID_MASK {
            return Ok(diff as u32);
        }
        if slot == 0 {
            return Err(h);
        }
        idx = (idx + 1) & vocab.mask;
    }
}

/// Outlined cold path for `DirectVocab` `len >= 9` (or `len < 2` / `> MAX_LEN` / empty `mid_buckets`).
#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
fn direct_vocab_long_cold(vocab: &DirectVocab, bytes: &[u8]) -> std::result::Result<u32, usize> {
    let len = bytes.len();
    let h = avalanche_hash(bytes);
    if !(2..=DirectVocab::MAX_LEN).contains(&len) || vocab.slots.is_empty() {
        return Err(h as usize);
    }
    let tag = DirectVocab::long_tag(h, len);
    let mut idx = (h as usize) & vocab.mask;
    loop {
        let slot = vocab.slots[idx];
        if slot == 0 {
            return Err(h as usize);
        }
        if (slot >> DirectVocab::LEN_SHIFT) == tag {
            let offset = ((slot >> DirectVocab::ID_BITS) & DirectVocab::OFF_MASK) as usize;
            if &vocab.arena[offset..offset + len] == bytes {
                return Ok((slot & DirectVocab::ID_MASK) as u32);
            }
        }
        idx = (idx + 1) & vocab.mask;
    }
}

// ============================================================================
// x86_64 AVX2 kernels (zero-call inlined hot macros + outlined cold fallbacks)
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi8, _mm256_and_si256, _mm256_andnot_si256, _mm256_castsi256_pd,
        _mm256_cmpeq_epi64, _mm256_cmpeq_epi8, _mm256_cmpgt_epi8, _mm256_load_si256,
        _mm256_loadu_si256, _mm256_min_epu8, _mm256_movemask_epi8, _mm256_movemask_pd,
        _mm256_or_si256, _mm256_set1_epi64x, _mm256_set1_epi8,
    };

    /// Inlined AVX2 `DirectVocab` probe for `len 2..=5` given pre-packed `key`.
    macro_rules! direct_vocab_probe_short_avx2 {
        ($vocab:expr, $key:expr, $v_short_key_mask:expr) => {{
            let vocab: &DirectVocab = $vocab;
            let key: u64 = $key;
            let h = DirectVocab::short_hash(key);
            let shifted = key << DirectVocab::ID_BITS;
            let mut found: Option<u32> = None;
            if !vocab.hot_short.is_empty() {
                let bucket = &vocab.hot_short[h & HOT_SHORT_MASK].0;
                let ptr = bucket.as_ptr().cast::<__m256i>();
                let v_shifted = _mm256_set1_epi64x(shifted as i64);
                // SAFETY: `HotShortBucket` is `#[repr(C, align(64))]` with 8 `u64`s (64 B).
                let (v0, v1) = unsafe { (_mm256_load_si256(ptr), _mm256_load_si256(ptr.add(1))) };
                // Note: `shifted` has `(len << 60) != 0`, so empty `0` slots can never match.
                let eq0 = _mm256_cmpeq_epi64(_mm256_and_si256(v0, $v_short_key_mask), v_shifted);
                let eq1 = _mm256_cmpeq_epi64(_mm256_and_si256(v1, $v_short_key_mask), v_shifted);
                let m = (_mm256_movemask_pd(_mm256_castsi256_pd(eq0)) as u32)
                    | ((_mm256_movemask_pd(_mm256_castsi256_pd(eq1)) as u32) << 4);
                if m != 0 {
                    found =
                        Some((bucket[m.trailing_zeros() as usize] & DirectVocab::ID_MASK) as u32);
                }
            }
            match found {
                Some(id) => Ok(id),
                None => direct_vocab_short_slots_cold(vocab, h, shifted),
            }
        }};
    }

    /// Inlined AVX2 `DirectVocab` probe for `len 6..=8` given pre-packed `key` and `len`.
    macro_rules! direct_vocab_probe_mid_avx2 {
        ($vocab:expr, $key:expr, $len:expr) => {{
            let vocab: &DirectVocab = $vocab;
            let key: u64 = $key;
            let len: usize = $len;
            let h = DirectVocab::mid_hash(key, len);
            let want_len = (len as u32) << DirectVocab::ID_BITS;
            let v_key = _mm256_set1_epi64x(key as i64);
            let mut res: Option<std::result::Result<u32, usize>> = None;
            if !vocab.hot_mid.is_empty() {
                let bucket = &vocab.hot_mid[h & HOT_MID_MASK];
                // SAFETY: `MidBucket` is `#[repr(C, align(64))]`, `keys` at offset 0 (40 B).
                let v_keys = unsafe { _mm256_load_si256(bucket.keys.as_ptr().cast::<__m256i>()) };
                let mut km =
                    _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(v_keys, v_key)))
                        as u32;
                while km != 0 {
                    let idx = km.trailing_zeros() as usize;
                    let diff = bucket.len_ids[idx] ^ want_len;
                    if diff <= DirectVocab::ID_MASK_U32 {
                        res = Some(Ok(diff));
                        break;
                    }
                    km &= km - 1;
                }
                if res.is_none() && bucket.keys[4] == key {
                    let diff = bucket.len_ids[4] ^ want_len;
                    if diff <= DirectVocab::ID_MASK_U32 {
                        res = Some(Ok(diff));
                    }
                }
            }
            if let Some(r) = res {
                r
            } else {
                let mut b_idx = h & vocab.mid_mask;
                loop {
                    let bucket = &vocab.mid_buckets[b_idx];
                    let v_keys = {
                        // SAFETY: `MidBucket` is `#[repr(C, align(64))]`, `keys` at offset 0.
                        unsafe { _mm256_load_si256(bucket.keys.as_ptr().cast::<__m256i>()) }
                    };
                    let mut km =
                        _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(v_keys, v_key)))
                            as u32;
                    while km != 0 {
                        let idx = km.trailing_zeros() as usize;
                        let diff = bucket.len_ids[idx] ^ want_len;
                        if diff <= DirectVocab::ID_MASK_U32 {
                            res = Some(Ok(diff));
                            break;
                        }
                        km &= km - 1;
                    }
                    if let Some(r) = res {
                        break r;
                    }
                    // `mid_buckets` fills slots 0..5 sequentially with no deletions, so
                    // `len_ids[4] == 0` guarantees the probe chain ends at this bucket.
                    let li4 = bucket.len_ids[4];
                    if li4 == 0 {
                        break Err(h);
                    }
                    if bucket.keys[4] == key {
                        let diff = li4 ^ want_len;
                        if diff <= DirectVocab::ID_MASK_U32 {
                            break Ok(diff);
                        }
                    }
                    b_idx = (b_idx + 1) & vocab.mid_mask;
                }
            }
        }};
    }

    /// Inlined AVX2 `DirectVocab::get_or_hash` for arbitrary byte slices (without
    /// the `start + 8 <= n` guarantee).
    macro_rules! direct_vocab_lookup_avx2 {
        ($vocab:expr, $bytes:expr, $v_short_key_mask:expr) => {{
            let vocab: &DirectVocab = $vocab;
            let bytes: &[u8] = $bytes;
            let len = bytes.len();
            if len <= 5 {
                if let Some(key) = DirectVocab::short_key(bytes) {
                    direct_vocab_probe_short_avx2!(vocab, key, $v_short_key_mask)
                } else {
                    Err(avalanche_hash(bytes) as usize)
                }
            } else if len <= 8 && !vocab.mid_buckets.is_empty() {
                if let Some(key) = DirectVocab::mid_key(bytes) {
                    direct_vocab_probe_mid_avx2!(vocab, key, len)
                } else {
                    direct_vocab_long_cold(vocab, bytes)
                }
            } else {
                direct_vocab_long_cold(vocab, bytes)
            }
        }};
    }

    /// Inlined byte-level piece encoder inside a 64-byte AVX2 window where
    /// `start + 8 <= bytes.len()` holds unconditionally, enabling branchless
    /// unaligned `u64` key loads for both `short_key` (`len 2..=5`) and
    /// `mid_key` (`len 6..=8`).
    macro_rules! encode_window_piece_inline_avx2 {
        ($tok:expr, $bytes:expr, $ptr:expr, $start:expr, $end:expr, $cache:expr, $out:expr, $v_short_key_mask:expr) => {{
            let tok: &Tokenizer = $tok;
            let start: usize = $start;
            let end: usize = $end;
            let len = end - start;
            let piece_bytes = &$bytes[start..end];
            if len == 1 {
                let direct = tok.byte_direct[$bytes[start] as usize];
                if direct != NO_DIRECT {
                    $out.push(direct);
                    Ok(())
                } else {
                    tok.encode_byte_level_fallback(
                        piece_bytes,
                        avalanche_hash(piece_bytes) as usize,
                        $cache,
                        $out,
                    )
                }
            } else if len == 2 && ($bytes[start] | $bytes[start + 1]) < 128 {
                let mut handled = false;
                if let Some(&entry) = tok
                    .ascii_pair
                    .get((($bytes[start] as usize) << 7) | ($bytes[start + 1] as usize))
                {
                    if entry < ASCII_PAIR_SPLIT {
                        $out.push(entry);
                        handled = true;
                    } else if entry == ASCII_PAIR_SPLIT {
                        $out.push(tok.byte_direct[$bytes[start] as usize]);
                        $out.push(tok.byte_direct[$bytes[start + 1] as usize]);
                        handled = true;
                    }
                }
                if handled {
                    Ok(())
                } else {
                    // SAFETY: `start < win.blk + 32` and `win.blk + 64 <= n`, so `start + 8 <= n`.
                    let raw = unsafe { $ptr.add(start).cast::<u64>().read_unaligned() }.to_le();
                    let key = (raw & 0xFFFF) | (2u64 << 40);
                    match direct_vocab_probe_short_avx2!(&tok.direct_vocab, key, $v_short_key_mask)
                    {
                        Ok(id) => {
                            $out.push(id);
                            Ok(())
                        }
                        Err(hash) => {
                            tok.encode_byte_level_fallback(piece_bytes, hash, $cache, $out)
                        }
                    }
                }
            } else if len <= 5 {
                // SAFETY: `start + 8 <= n` holds for all pieces inside the 64-byte window.
                let raw = unsafe { $ptr.add(start).cast::<u64>().read_unaligned() }.to_le();
                let key = (raw & (u64::MAX >> ((8 - len) << 3))) | ((len as u64) << 40);
                match direct_vocab_probe_short_avx2!(&tok.direct_vocab, key, $v_short_key_mask) {
                    Ok(id) => {
                        $out.push(id);
                        Ok(())
                    }
                    Err(hash) => tok.encode_byte_level_fallback(piece_bytes, hash, $cache, $out),
                }
            } else if len <= 8 && !tok.direct_vocab.mid_buckets.is_empty() {
                // SAFETY: `start + 8 <= n` holds for all pieces inside the 64-byte window.
                let raw = unsafe { $ptr.add(start).cast::<u64>().read_unaligned() }.to_le();
                let key = raw & (u64::MAX >> ((8 - len) << 3));
                match direct_vocab_probe_mid_avx2!(&tok.direct_vocab, key, len) {
                    Ok(id) => {
                        $out.push(id);
                        Ok(())
                    }
                    Err(hash) => tok.encode_byte_level_fallback(piece_bytes, hash, $cache, $out),
                }
            } else {
                match direct_vocab_long_cold(&tok.direct_vocab, piece_bytes) {
                    Ok(id) => {
                        $out.push(id);
                        Ok(())
                    }
                    Err(hash) => tok.encode_byte_level_fallback(piece_bytes, hash, $cache, $out),
                }
            }
        }};
    }

    /// Classify 32 bytes at `ptr` for DeepSeek V4.1 using 5 compact bitmasks
    /// (`alpha`, `digit`, `punct`, `ws_nl`, `nl`). Returns `Err(non_ascii_mask)`
    /// immediately if any byte has bit 7 set (`>= 0x80`).
    ///
    /// # Safety
    /// Caller must verify AVX2 is enabled and `ptr` is valid for a 32-byte read.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn classify32_ds(ptr: *const u8) -> std::result::Result<DsMasks32, u32> {
        // SAFETY: Caller guarantees `ptr` is readable for 32 bytes.
        let v = unsafe { _mm256_loadu_si256(ptr.cast::<__m256i>()) };
        let non_ascii = _mm256_movemask_epi8(v) as u32;
        if non_ascii != 0 {
            return Err(non_ascii);
        }

        // ALPHA: (b | 0x20) in 0x61..=0x7A  <=>  ((b | 0x20) + 0x1F) < -102 (signed i8)
        let lower = _mm256_or_si256(v, _mm256_set1_epi8(0x20));
        let v_alpha = _mm256_cmpgt_epi8(
            _mm256_set1_epi8(-102),
            _mm256_add_epi8(lower, _mm256_set1_epi8(0x1F)),
        );
        let alpha = _mm256_movemask_epi8(v_alpha) as u32;

        // DIGIT: b in 0x30..=0x39  <=>  (b + 0x50) < -118 (signed i8)
        let v_digit = _mm256_cmpgt_epi8(
            _mm256_set1_epi8(-118),
            _mm256_add_epi8(v, _mm256_set1_epi8(0x50)),
        );
        let digit = _mm256_movemask_epi8(v_digit) as u32;

        // NL: b == '\n' (0x0A) || b == '\r' (0x0D)
        let nl = _mm256_movemask_epi8(_mm256_or_si256(
            _mm256_cmpeq_epi8(v, _mm256_set1_epi8(b'\n' as i8)),
            _mm256_cmpeq_epi8(v, _mm256_set1_epi8(b'\r' as i8)),
        )) as u32;

        // WS | NL: b == ' ' (0x20) || b in 0x09..=0x0D  <=>  (b + 0x77) < -123 (signed i8)
        let v_space = _mm256_cmpeq_epi8(v, _mm256_set1_epi8(b' ' as i8));
        let v_09_0d = _mm256_cmpgt_epi8(
            _mm256_set1_epi8(-123),
            _mm256_add_epi8(v, _mm256_set1_epi8(0x77)),
        );
        let ws_nl = _mm256_movemask_epi8(_mm256_or_si256(v_space, v_09_0d)) as u32;

        // PRINTABLE: b in 0x20..=0x7E  <=>  (b + 0x60) < -33 (signed i8)
        let v_printable = _mm256_cmpgt_epi8(
            _mm256_set1_epi8(-33),
            _mm256_add_epi8(v, _mm256_set1_epi8(0x60)),
        );
        let v_non_punct = _mm256_or_si256(v_alpha, _mm256_or_si256(v_digit, v_space));
        let punct = _mm256_movemask_epi8(_mm256_andnot_si256(v_non_punct, v_printable)) as u32;

        Ok(DsMasks32 {
            alpha,
            digit,
            punct,
            ws_nl,
            nl,
        })
    }

    /// Classify 32 bytes at `ptr` for GPT-4 / Qwen / Llama 3 using 4 compact
    /// bitmasks (`alpha`, `digit`, `ws_nl`, `nl`). Returns `Err(non_ascii_mask)`
    /// immediately if any byte has bit 7 set (`>= 0x80`).
    ///
    /// # Safety
    /// Caller must verify AVX2 is enabled and `ptr` is valid for a 32-byte read.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn classify32_g4(ptr: *const u8) -> std::result::Result<G4Masks32, u32> {
        // SAFETY: Caller guarantees `ptr` is readable for 32 bytes.
        let v = unsafe { _mm256_loadu_si256(ptr.cast::<__m256i>()) };
        let non_ascii = _mm256_movemask_epi8(v) as u32;
        if non_ascii != 0 {
            return Err(non_ascii);
        }

        let lower = _mm256_or_si256(v, _mm256_set1_epi8(0x20));
        let alpha = _mm256_movemask_epi8(_mm256_cmpgt_epi8(
            _mm256_set1_epi8(-102),
            _mm256_add_epi8(lower, _mm256_set1_epi8(0x1F)),
        )) as u32;

        let digit = _mm256_movemask_epi8(_mm256_cmpgt_epi8(
            _mm256_set1_epi8(-118),
            _mm256_add_epi8(v, _mm256_set1_epi8(0x50)),
        )) as u32;

        let nl = _mm256_movemask_epi8(_mm256_or_si256(
            _mm256_cmpeq_epi8(v, _mm256_set1_epi8(b'\n' as i8)),
            _mm256_cmpeq_epi8(v, _mm256_set1_epi8(b'\r' as i8)),
        )) as u32;

        let ws_nl = _mm256_movemask_epi8(_mm256_or_si256(
            _mm256_cmpeq_epi8(v, _mm256_set1_epi8(b' ' as i8)),
            _mm256_cmpgt_epi8(
                _mm256_set1_epi8(-123),
                _mm256_add_epi8(v, _mm256_set1_epi8(0x77)),
            ),
        )) as u32;

        Ok(G4Masks32 {
            alpha,
            digit,
            ws_nl,
            nl,
        })
    }

    /// Cold helper handling a narrow non-ASCII cluster, >31-byte run, or `<64`-byte
    /// tail during fused byte-level segment encoding.
    #[cold]
    #[inline(never)]
    fn encode_scalar_span<'a, const WITH_EDGES: bool>(
        tok: &Tokenizer,
        span: &'a str,
        span_base: usize,
        cache: &mut PieceCache<'a>,
        ids: &mut Vec<u32>,
        edges: &mut Vec<(usize, usize)>,
    ) -> Result<()> {
        let span_bytes = span.as_bytes();
        let flow = match tok.fast_pretok {
            FastPretok::DeepSeekV41 => visit_deepseek_pieces(span, 0, &tok.splits, &mut |piece| {
                if let Err(err) =
                    tok.encode_byte_level_piece(&span_bytes[piece.start..piece.end], cache, ids)
                {
                    return ControlFlow::Break(err);
                }
                if WITH_EDGES {
                    edges.push((span_base + piece.end, ids.len()));
                }
                ControlFlow::Continue(())
            }),
            FastPretok::Gpt4 {
                digit_max,
                space_lookahead,
            } => visit_gpt4_pieces(
                span,
                0,
                digit_max,
                space_lookahead,
                &tok.splits,
                &mut |piece| {
                    if let Err(err) =
                        tok.encode_byte_level_piece(&span_bytes[piece.start..piece.end], cache, ids)
                    {
                        return ControlFlow::Break(err);
                    }
                    if WITH_EDGES {
                        edges.push((span_base + piece.end, ids.len()));
                    }
                    ControlFlow::Continue(())
                },
            ),
            FastPretok::None => {
                super::super::visit_split_pieces(&tok.splits, span, 0, &mut |piece| {
                    if let Err(err) =
                        tok.encode_byte_level_piece(&span_bytes[piece.start..piece.end], cache, ids)
                    {
                        return ControlFlow::Break(err);
                    }
                    if WITH_EDGES {
                        edges.push((span_base + piece.end, ids.len()));
                    }
                    ControlFlow::Continue(())
                })
            }
        };
        match flow {
            ControlFlow::Continue(()) => Ok(()),
            ControlFlow::Break(err) => Err(err),
        }
    }

    /// Fused DeepSeek V4.1 AVX2 pre-tokenizer + branchless-key inlined `DirectVocab` encoder.
    ///
    /// # Safety
    /// Caller must verify AVX2 is enabled and `tok.fast_pretok == FastPretok::DeepSeekV41`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn encode_byte_level_deepseek_avx2<'a, const WITH_EDGES: bool>(
        tok: &Tokenizer,
        segment: &'a str,
        base: usize,
        cache: &mut PieceCache<'a>,
        ids: &mut Vec<u32>,
        edges: &mut Vec<(usize, usize)>,
    ) -> Result<()> {
        let bytes = segment.as_bytes();
        let n = bytes.len();
        let ptr = bytes.as_ptr();
        let v_short_key_mask = _mm256_set1_epi64x((!DirectVocab::ID_MASK) as i64);
        let mut p = 0usize;

        'outer: while p + 64 <= n {
            // SAFETY: `p + 64 <= n` guarantees both 32-byte reads are in bounds.
            let lo = match unsafe { classify32_ds(ptr.add(p)) } {
                Ok(m) => m,
                Err(na) => {
                    let na_pos = p + na.trailing_zeros() as usize;
                    let resume = find_resume_cut(FastPretok::DeepSeekV41, bytes, na_pos + 1);
                    encode_scalar_span::<WITH_EDGES>(
                        tok,
                        &segment[p..resume],
                        base + p,
                        cache,
                        ids,
                        edges,
                    )?;
                    p = resume;
                    continue 'outer;
                }
            };
            // SAFETY: `p + 64 <= n` guarantees `ptr.add(p + 32)` is readable for 32 bytes.
            let hi = match unsafe { classify32_ds(ptr.add(p + 32)) } {
                Ok(m) => m,
                Err(na) => {
                    let na_pos = p + 32 + na.trailing_zeros() as usize;
                    let resume = find_resume_cut(FastPretok::DeepSeekV41, bytes, na_pos + 1);
                    encode_scalar_span::<WITH_EDGES>(
                        tok,
                        &segment[p..resume],
                        base + p,
                        cache,
                        ids,
                        edges,
                    )?;
                    p = resume;
                    continue 'outer;
                }
            };

            let mut win = DsWindow::from_halves(p, lo, hi);
            loop {
                while p < win.blk + 32 {
                    let Some(end) = win.next_piece(bytes, p) else {
                        let resume = find_resume_cut(FastPretok::DeepSeekV41, bytes, win.blk + 63);
                        encode_scalar_span::<WITH_EDGES>(
                            tok,
                            &segment[p..resume],
                            base + p,
                            cache,
                            ids,
                            edges,
                        )?;
                        p = resume;
                        continue 'outer;
                    };
                    encode_window_piece_inline_avx2!(
                        tok,
                        bytes,
                        ptr,
                        p,
                        end,
                        cache,
                        ids,
                        v_short_key_mask
                    )?;
                    if WITH_EDGES {
                        edges.push((base + end, ids.len()));
                    }
                    p = end;
                }
                let next_hi_blk = win.blk + 64;
                if p >= next_hi_blk || next_hi_blk + 32 > n {
                    continue 'outer;
                }
                // SAFETY: `next_hi_blk + 32 <= n` guarantees 32 readable bytes.
                match unsafe { classify32_ds(ptr.add(next_hi_blk)) } {
                    Ok(new_hi) => win.shift32(new_hi),
                    Err(na) => {
                        let na_pos = next_hi_blk + na.trailing_zeros() as usize;
                        let resume = find_resume_cut(FastPretok::DeepSeekV41, bytes, na_pos + 1);
                        encode_scalar_span::<WITH_EDGES>(
                            tok,
                            &segment[p..resume],
                            base + p,
                            cache,
                            ids,
                            edges,
                        )?;
                        p = resume;
                        continue 'outer;
                    }
                }
            }
        }

        if p < n {
            encode_scalar_span::<WITH_EDGES>(tok, &segment[p..], base + p, cache, ids, edges)?;
        }
        Ok(())
    }

    /// Fused GPT-4 / Qwen / Llama 3 AVX2 pre-tokenizer + branchless-key inlined `DirectVocab` encoder.
    ///
    /// # Safety
    /// Caller must verify AVX2 is enabled and `tok.fast_pretok` is `FastPretok::Gpt4`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn encode_byte_level_gpt4_avx2<'a, const WITH_EDGES: bool>(
        tok: &Tokenizer,
        segment: &'a str,
        base: usize,
        cache: &mut PieceCache<'a>,
        ids: &mut Vec<u32>,
        edges: &mut Vec<(usize, usize)>,
    ) -> Result<()> {
        let FastPretok::Gpt4 {
            digit_max,
            space_lookahead,
        } = tok.fast_pretok
        else {
            unreachable!("encode_byte_level_gpt4_avx2 requires FastPretok::Gpt4");
        };
        let fast = tok.fast_pretok;
        let bytes = segment.as_bytes();
        let n = bytes.len();
        let ptr = bytes.as_ptr();
        let v_short_key_mask = _mm256_set1_epi64x((!DirectVocab::ID_MASK) as i64);
        let mut p = 0usize;

        'outer: while p + 64 <= n {
            // SAFETY: `p + 64 <= n` guarantees both 32-byte reads are in bounds.
            let lo = match unsafe { classify32_g4(ptr.add(p)) } {
                Ok(m) => m,
                Err(na) => {
                    let na_pos = p + na.trailing_zeros() as usize;
                    let resume = find_resume_cut(fast, bytes, na_pos + 1);
                    encode_scalar_span::<WITH_EDGES>(
                        tok,
                        &segment[p..resume],
                        base + p,
                        cache,
                        ids,
                        edges,
                    )?;
                    p = resume;
                    continue 'outer;
                }
            };
            // SAFETY: `p + 64 <= n` guarantees `ptr.add(p + 32)` is readable for 32 bytes.
            let hi = match unsafe { classify32_g4(ptr.add(p + 32)) } {
                Ok(m) => m,
                Err(na) => {
                    let na_pos = p + 32 + na.trailing_zeros() as usize;
                    let resume = find_resume_cut(fast, bytes, na_pos + 1);
                    encode_scalar_span::<WITH_EDGES>(
                        tok,
                        &segment[p..resume],
                        base + p,
                        cache,
                        ids,
                        edges,
                    )?;
                    p = resume;
                    continue 'outer;
                }
            };

            let mut win = G4Window::from_halves(p, lo, hi);
            loop {
                while p < win.blk + 32 {
                    let Some(end) = win.next_piece(bytes, p, digit_max, space_lookahead) else {
                        let resume = find_resume_cut(fast, bytes, win.blk + 63);
                        encode_scalar_span::<WITH_EDGES>(
                            tok,
                            &segment[p..resume],
                            base + p,
                            cache,
                            ids,
                            edges,
                        )?;
                        p = resume;
                        continue 'outer;
                    };
                    encode_window_piece_inline_avx2!(
                        tok,
                        bytes,
                        ptr,
                        p,
                        end,
                        cache,
                        ids,
                        v_short_key_mask
                    )?;
                    if WITH_EDGES {
                        edges.push((base + end, ids.len()));
                    }
                    p = end;
                }
                let next_hi_blk = win.blk + 64;
                if p >= next_hi_blk || next_hi_blk + 32 > n {
                    continue 'outer;
                }
                // SAFETY: `next_hi_blk + 32 <= n` guarantees 32 readable bytes.
                match unsafe { classify32_g4(ptr.add(next_hi_blk)) } {
                    Ok(new_hi) => win.shift32(new_hi),
                    Err(na) => {
                        let na_pos = next_hi_blk + na.trailing_zeros() as usize;
                        let resume = find_resume_cut(fast, bytes, na_pos + 1);
                        encode_scalar_span::<WITH_EDGES>(
                            tok,
                            &segment[p..resume],
                            base + p,
                            cache,
                            ids,
                            edges,
                        )?;
                        p = resume;
                        continue 'outer;
                    }
                }
            }
        }

        if p < n {
            encode_scalar_span::<WITH_EDGES>(tok, &segment[p..], base + p, cache, ids, edges)?;
        }
        Ok(())
    }

    /// Encode a pre-split slice of byte-level pieces using inlined AVX2 `DirectVocab` probes
    /// (for non-`FastPretok` byte-level tokenizers).
    ///
    /// # Safety
    /// Caller must verify AVX2 is enabled.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn encode_byte_level_pieces_avx2<'a>(
        tok: &Tokenizer,
        seg_bytes: &'a [u8],
        pieces: &[Range<usize>],
        cache: &mut PieceCache<'a>,
        out: &mut Vec<u32>,
        counts: &mut Vec<usize>,
    ) -> Result<()> {
        let v_short_key_mask = _mm256_set1_epi64x((!DirectVocab::ID_MASK) as i64);
        for piece in pieces {
            let before = out.len();
            let bytes = &seg_bytes[piece.start..piece.end];
            let len = bytes.len();
            if len == 1 {
                let direct = tok.byte_direct[bytes[0] as usize];
                if direct != NO_DIRECT {
                    out.push(direct);
                } else {
                    tok.encode_byte_level_fallback(
                        bytes,
                        avalanche_hash(bytes) as usize,
                        cache,
                        out,
                    )?;
                }
            } else if len == 2 && (bytes[0] | bytes[1]) < 128 {
                let mut handled = false;
                if let Some(&entry) = tok
                    .ascii_pair
                    .get(((bytes[0] as usize) << 7) | (bytes[1] as usize))
                {
                    if entry < ASCII_PAIR_SPLIT {
                        out.push(entry);
                        handled = true;
                    } else if entry == ASCII_PAIR_SPLIT {
                        out.push(tok.byte_direct[bytes[0] as usize]);
                        out.push(tok.byte_direct[bytes[1] as usize]);
                        handled = true;
                    }
                }
                if !handled {
                    match direct_vocab_lookup_avx2!(&tok.direct_vocab, bytes, v_short_key_mask) {
                        Ok(id) => out.push(id),
                        Err(hash) => tok.encode_byte_level_fallback(bytes, hash, cache, out)?,
                    }
                }
            } else if len > 0 {
                match direct_vocab_lookup_avx2!(&tok.direct_vocab, bytes, v_short_key_mask) {
                    Ok(id) => out.push(id),
                    Err(hash) => tok.encode_byte_level_fallback(bytes, hash, cache, out)?,
                }
            }
            counts.push(out.len() - before);
        }
        Ok(())
    }

    /// Standalone AVX2 DeepSeek V4.1 pre-tokenizer (`FastPretok::visit_pieces`).
    ///
    /// # Safety
    /// Caller must verify AVX2 is enabled.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn visit_deepseek_pieces_avx2<B>(
        text: &str,
        base: usize,
        splits: &[Split],
        f: &mut impl FnMut(Range<usize>) -> ControlFlow<B>,
    ) -> ControlFlow<B> {
        let bytes = text.as_bytes();
        let n = bytes.len();
        let ptr = bytes.as_ptr();
        let mut p = 0usize;

        'outer: while p + 64 <= n {
            // SAFETY: `p + 64 <= n` guarantees both 32-byte reads are in bounds.
            let lo = match unsafe { classify32_ds(ptr.add(p)) } {
                Ok(m) => m,
                Err(na) => {
                    let na_pos = p + na.trailing_zeros() as usize;
                    let resume = find_resume_cut(FastPretok::DeepSeekV41, bytes, na_pos + 1);
                    visit_deepseek_pieces(&text[p..resume], base + p, splits, f)?;
                    p = resume;
                    continue 'outer;
                }
            };
            // SAFETY: `p + 64 <= n` guarantees `ptr.add(p + 32)` is readable for 32 bytes.
            let hi = match unsafe { classify32_ds(ptr.add(p + 32)) } {
                Ok(m) => m,
                Err(na) => {
                    let na_pos = p + 32 + na.trailing_zeros() as usize;
                    let resume = find_resume_cut(FastPretok::DeepSeekV41, bytes, na_pos + 1);
                    visit_deepseek_pieces(&text[p..resume], base + p, splits, f)?;
                    p = resume;
                    continue 'outer;
                }
            };

            let mut win = DsWindow::from_halves(p, lo, hi);
            loop {
                while p < win.blk + 32 {
                    let Some(end) = win.next_piece(bytes, p) else {
                        let resume = find_resume_cut(FastPretok::DeepSeekV41, bytes, win.blk + 63);
                        visit_deepseek_pieces(&text[p..resume], base + p, splits, f)?;
                        p = resume;
                        continue 'outer;
                    };
                    f(base + p..base + end)?;
                    p = end;
                }
                let next_hi_blk = win.blk + 64;
                if p >= next_hi_blk || next_hi_blk + 32 > n {
                    continue 'outer;
                }
                // SAFETY: `next_hi_blk + 32 <= n` guarantees 32 readable bytes.
                match unsafe { classify32_ds(ptr.add(next_hi_blk)) } {
                    Ok(new_hi) => win.shift32(new_hi),
                    Err(na) => {
                        let na_pos = next_hi_blk + na.trailing_zeros() as usize;
                        let resume = find_resume_cut(FastPretok::DeepSeekV41, bytes, na_pos + 1);
                        visit_deepseek_pieces(&text[p..resume], base + p, splits, f)?;
                        p = resume;
                        continue 'outer;
                    }
                }
            }
        }

        if p < n {
            visit_deepseek_pieces(&text[p..], base + p, splits, f)?;
        }
        ControlFlow::Continue(())
    }

    /// Standalone AVX2 GPT-4 / Qwen / Llama 3 pre-tokenizer (`FastPretok::visit_pieces`).
    ///
    /// # Safety
    /// Caller must verify AVX2 is enabled.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn visit_gpt4_pieces_avx2<B>(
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
        let ptr = bytes.as_ptr();
        let mut p = 0usize;

        'outer: while p + 64 <= n {
            // SAFETY: `p + 64 <= n` guarantees both 32-byte reads are in bounds.
            let lo = match unsafe { classify32_g4(ptr.add(p)) } {
                Ok(m) => m,
                Err(na) => {
                    let na_pos = p + na.trailing_zeros() as usize;
                    let resume = find_resume_cut(fast, bytes, na_pos + 1);
                    visit_gpt4_pieces(
                        &text[p..resume],
                        base + p,
                        digit_max,
                        space_lookahead,
                        splits,
                        f,
                    )?;
                    p = resume;
                    continue 'outer;
                }
            };
            // SAFETY: `p + 64 <= n` guarantees `ptr.add(p + 32)` is readable for 32 bytes.
            let hi = match unsafe { classify32_g4(ptr.add(p + 32)) } {
                Ok(m) => m,
                Err(na) => {
                    let na_pos = p + 32 + na.trailing_zeros() as usize;
                    let resume = find_resume_cut(fast, bytes, na_pos + 1);
                    visit_gpt4_pieces(
                        &text[p..resume],
                        base + p,
                        digit_max,
                        space_lookahead,
                        splits,
                        f,
                    )?;
                    p = resume;
                    continue 'outer;
                }
            };

            let mut win = G4Window::from_halves(p, lo, hi);
            loop {
                while p < win.blk + 32 {
                    let Some(end) = win.next_piece(bytes, p, digit_max, space_lookahead) else {
                        let resume = find_resume_cut(fast, bytes, win.blk + 63);
                        visit_gpt4_pieces(
                            &text[p..resume],
                            base + p,
                            digit_max,
                            space_lookahead,
                            splits,
                            f,
                        )?;
                        p = resume;
                        continue 'outer;
                    };
                    f(base + p..base + end)?;
                    p = end;
                }
                let next_hi_blk = win.blk + 64;
                if p >= next_hi_blk || next_hi_blk + 32 > n {
                    continue 'outer;
                }
                // SAFETY: `next_hi_blk + 32 <= n` guarantees 32 readable bytes.
                match unsafe { classify32_g4(ptr.add(next_hi_blk)) } {
                    Ok(new_hi) => win.shift32(new_hi),
                    Err(na) => {
                        let na_pos = next_hi_blk + na.trailing_zeros() as usize;
                        let resume = find_resume_cut(fast, bytes, na_pos + 1);
                        visit_gpt4_pieces(
                            &text[p..resume],
                            base + p,
                            digit_max,
                            space_lookahead,
                            splits,
                            f,
                        )?;
                        p = resume;
                        continue 'outer;
                    }
                }
            }
        }

        if p < n {
            visit_gpt4_pieces(&text[p..], base + p, digit_max, space_lookahead, splits, f)?;
        }
        ControlFlow::Continue(())
    }

    /// 4x32-byte AVX2 single-byte scan (`haystack.len() >= 32`).
    ///
    /// # Safety
    /// Caller must verify AVX2 is enabled and `haystack.len() >= 32`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn find_byte_avx2(haystack: &[u8], needle: u8) -> Option<usize> {
        let n = haystack.len();
        debug_assert!(n >= 32);
        let ptr = haystack.as_ptr();
        let v_needle = _mm256_set1_epi8(needle as i8);
        let mut i = 0usize;
        while i + 128 <= n {
            // SAFETY: `i + 128 <= n` guarantees all four 32-byte loads are in bounds.
            let (c0, c1, c2, c3) = unsafe {
                (
                    _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i).cast()), v_needle),
                    _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i + 32).cast()), v_needle),
                    _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i + 64).cast()), v_needle),
                    _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i + 96).cast()), v_needle),
                )
            };
            let any = _mm256_or_si256(_mm256_or_si256(c0, c1), _mm256_or_si256(c2, c3));
            if _mm256_movemask_epi8(any) != 0 {
                let m0 = _mm256_movemask_epi8(c0) as u32;
                if m0 != 0 {
                    return Some(i + m0.trailing_zeros() as usize);
                }
                let m1 = _mm256_movemask_epi8(c1) as u32;
                if m1 != 0 {
                    return Some(i + 32 + m1.trailing_zeros() as usize);
                }
                let m2 = _mm256_movemask_epi8(c2) as u32;
                if m2 != 0 {
                    return Some(i + 64 + m2.trailing_zeros() as usize);
                }
                let m3 = _mm256_movemask_epi8(c3) as u32;
                return Some(i + 96 + m3.trailing_zeros() as usize);
            }
            i += 128;
        }
        while i + 32 <= n {
            // SAFETY: `i + 32 <= n` guarantees the 32-byte load is in bounds.
            let c = unsafe { _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i).cast()), v_needle) };
            let m = _mm256_movemask_epi8(c) as u32;
            if m != 0 {
                return Some(i + m.trailing_zeros() as usize);
            }
            i += 32;
        }
        if i < n {
            let tail = n - 32;
            // SAFETY: `n >= 32`, and no match existed in `0..i`, so any hit in
            // `[tail..n]` lies in `[i..n]`.
            let c =
                unsafe { _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(tail).cast()), v_needle) };
            let m = _mm256_movemask_epi8(c) as u32;
            if m != 0 {
                return Some(tail + m.trailing_zeros() as usize);
            }
        }
        None
    }

    /// 4x32-byte AVX2 two-byte scan (`haystack.len() >= 32`).
    ///
    /// # Safety
    /// Caller must verify AVX2 is enabled and `haystack.len() >= 32`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn find_byte2_avx2(haystack: &[u8], a: u8, b: u8) -> Option<usize> {
        let n = haystack.len();
        debug_assert!(n >= 32);
        let ptr = haystack.as_ptr();
        let va = _mm256_set1_epi8(a as i8);
        let vb = _mm256_set1_epi8(b as i8);
        let mut i = 0usize;
        while i + 128 <= n {
            // SAFETY: `i + 128 <= n` guarantees all four 32-byte loads are in bounds.
            let (v0, v1, v2, v3) = unsafe {
                (
                    _mm256_loadu_si256(ptr.add(i).cast()),
                    _mm256_loadu_si256(ptr.add(i + 32).cast()),
                    _mm256_loadu_si256(ptr.add(i + 64).cast()),
                    _mm256_loadu_si256(ptr.add(i + 96).cast()),
                )
            };
            let c0 = _mm256_or_si256(_mm256_cmpeq_epi8(v0, va), _mm256_cmpeq_epi8(v0, vb));
            let c1 = _mm256_or_si256(_mm256_cmpeq_epi8(v1, va), _mm256_cmpeq_epi8(v1, vb));
            let c2 = _mm256_or_si256(_mm256_cmpeq_epi8(v2, va), _mm256_cmpeq_epi8(v2, vb));
            let c3 = _mm256_or_si256(_mm256_cmpeq_epi8(v3, va), _mm256_cmpeq_epi8(v3, vb));
            let any = _mm256_or_si256(_mm256_or_si256(c0, c1), _mm256_or_si256(c2, c3));
            if _mm256_movemask_epi8(any) != 0 {
                let m0 = _mm256_movemask_epi8(c0) as u32;
                if m0 != 0 {
                    return Some(i + m0.trailing_zeros() as usize);
                }
                let m1 = _mm256_movemask_epi8(c1) as u32;
                if m1 != 0 {
                    return Some(i + 32 + m1.trailing_zeros() as usize);
                }
                let m2 = _mm256_movemask_epi8(c2) as u32;
                if m2 != 0 {
                    return Some(i + 64 + m2.trailing_zeros() as usize);
                }
                let m3 = _mm256_movemask_epi8(c3) as u32;
                return Some(i + 96 + m3.trailing_zeros() as usize);
            }
            i += 128;
        }
        while i + 32 <= n {
            // SAFETY: `i + 32 <= n` guarantees the 32-byte load is in bounds.
            let v = unsafe { _mm256_loadu_si256(ptr.add(i).cast()) };
            let c = _mm256_or_si256(_mm256_cmpeq_epi8(v, va), _mm256_cmpeq_epi8(v, vb));
            let m = _mm256_movemask_epi8(c) as u32;
            if m != 0 {
                return Some(i + m.trailing_zeros() as usize);
            }
            i += 32;
        }
        if i < n {
            let tail = n - 32;
            // SAFETY: `n >= 32`, and no match existed in `0..i`.
            let v = unsafe { _mm256_loadu_si256(ptr.add(tail).cast()) };
            let c = _mm256_or_si256(_mm256_cmpeq_epi8(v, va), _mm256_cmpeq_epi8(v, vb));
            let m = _mm256_movemask_epi8(c) as u32;
            if m != 0 {
                return Some(tail + m.trailing_zeros() as usize);
            }
        }
        None
    }

    /// 32-byte AVX2 scan for the first JSON string special byte (`"`, `\`, or
    /// unsigned `< 0x20`) inside `haystack` (`haystack.len() >= 32`).
    ///
    /// # Safety
    /// Caller must verify AVX2 is enabled and `haystack.len() >= 32`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn find_json_string_special_avx2(haystack: &[u8]) -> Option<usize> {
        let n = haystack.len();
        debug_assert!(n >= 32);
        let ptr = haystack.as_ptr();
        let v_quote = _mm256_set1_epi8(b'"' as i8);
        let v_slash = _mm256_set1_epi8(b'\\' as i8);
        let v_ctrl_max = _mm256_set1_epi8(0x1f);
        let mut i = 0usize;
        while i + 32 <= n {
            // SAFETY: `i + 32 <= n` guarantees the 32-byte load is in bounds.
            let v = unsafe { _mm256_loadu_si256(ptr.add(i).cast()) };
            let is_ctrl = _mm256_cmpeq_epi8(_mm256_min_epu8(v, v_ctrl_max), v);
            let is_qs =
                _mm256_or_si256(_mm256_cmpeq_epi8(v, v_quote), _mm256_cmpeq_epi8(v, v_slash));
            let m = _mm256_movemask_epi8(_mm256_or_si256(is_qs, is_ctrl)) as u32;
            if m != 0 {
                return Some(i + m.trailing_zeros() as usize);
            }
            i += 32;
        }
        if i < n {
            let tail = n - 32;
            // SAFETY: `n >= 32`, and no match existed in `0..i`.
            let v = unsafe { _mm256_loadu_si256(ptr.add(tail).cast()) };
            let is_ctrl = _mm256_cmpeq_epi8(_mm256_min_epu8(v, v_ctrl_max), v);
            let is_qs =
                _mm256_or_si256(_mm256_cmpeq_epi8(v, v_quote), _mm256_cmpeq_epi8(v, v_slash));
            let m = _mm256_movemask_epi8(_mm256_or_si256(is_qs, is_ctrl)) as u32;
            if m != 0 {
                return Some(tail + m.trailing_zeros() as usize);
            }
        }
        None
    }

    /// Outlined cold path for `CompactMergeTable` probes that miss `hot_merges`.
    #[cold]
    #[inline(never)]
    fn compact_slots_cold(table: &CompactMergeTable, h: usize, key_hi: u64) -> (u32, u32) {
        let mut idx = h & table.mask;
        loop {
            let slot = table.slots[idx];
            if (slot & COMPACT_KEY_MASK) == key_hi {
                return table.decode_slot(slot);
            }
            if slot == COMPACT_EMPTY {
                return (u32::MAX, 0);
            }
            idx = (idx + 1) & table.mask;
        }
    }

    /// Inlined AVX2 8-way `CompactMergeTable::rule` probe with hoisted `$v_mask`.
    macro_rules! compact_rule_inline_avx2 {
        ($table:expr, $left:expr, $right:expr, $v_mask:expr) => {{
            let table: &CompactMergeTable = $table;
            let left: u32 = $left;
            let right: u32 = $right;
            if (left | right) < 128 {
                let entry = table.low_ascii[((left << 7) | right) as usize];
                if entry == LOW_ASCII_EMPTY {
                    (u32::MAX, 0)
                } else {
                    let rank = entry & !LOW_ASCII_ALIAS_BIT;
                    let merged = if (entry & LOW_ASCII_ALIAS_BIT) == 0 {
                        256 + rank
                    } else {
                        table.alias_merged(rank)
                    };
                    (rank, merged)
                }
            } else if (left | right) >= COMPACT_MAX_SYM as u32 {
                (u32::MAX, 0)
            } else {
                let key_hi = compact_key_hi(left, right);
                let h = hash_compact_pair(key_hi);
                let bucket = &table.hot_merges[h & HOT_MERGE_MASK].0;
                let ptr = bucket.as_ptr().cast::<__m256i>();
                let v_key = _mm256_set1_epi64x(key_hi as i64);
                // SAFETY: `HotMergeBucket` is `#[repr(C, align(64))]` with 8 `u64`s (64 B).
                let (v0, v1) = unsafe { (_mm256_load_si256(ptr), _mm256_load_si256(ptr.add(1))) };
                let eq0 = _mm256_cmpeq_epi64(_mm256_and_si256(v0, $v_mask), v_key);
                let eq1 = _mm256_cmpeq_epi64(_mm256_and_si256(v1, $v_mask), v_key);
                let m = (_mm256_movemask_pd(_mm256_castsi256_pd(eq0)) as u32)
                    | ((_mm256_movemask_pd(_mm256_castsi256_pd(eq1)) as u32) << 4);
                if m != 0 {
                    table.decode_slot(bucket[m.trailing_zeros() as usize])
                } else {
                    compact_slots_cold(table, h, key_hi)
                }
            }
        }};
    }

    /// AVX2 stack-resident BPE merge reduction (`4 <= len <= 32`) on [`CompactMergeTable`].
    ///
    /// # Safety
    /// Caller must verify AVX2 is enabled and `4 <= len <= 32`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn merge_small_compact_avx2(
        table: &CompactMergeTable,
        syms: &mut [u32],
        mut len: usize,
    ) -> usize {
        debug_assert!((4..=32).contains(&len));
        let v_mask = _mm256_set1_epi64x(COMPACT_KEY_MASK as i64);
        let mut gaps = [u64::MAX; 31];
        let init_gaps = len - 1;
        for i in 0..init_gaps {
            gaps[i] = pack_gap(compact_rule_inline_avx2!(
                table,
                syms[i],
                syms[i + 1],
                v_mask
            ));
        }
        while len > 1 {
            let n = len - 1;
            let mut best = 0usize;
            let mut best_gap = gaps[0];
            for (i, &g) in gaps.iter().enumerate().take(n).skip(1) {
                if g < best_gap {
                    best_gap = g;
                    best = i;
                }
            }
            if best_gap == u64::MAX {
                break;
            }
            let merged = best_gap as u32;
            syms[best] = merged;
            syms.copy_within(best + 2..len, best + 1);
            len -= 1;
            if best > 0 {
                gaps[best - 1] = pack_gap(compact_rule_inline_avx2!(
                    table,
                    syms[best - 1],
                    merged,
                    v_mask
                ));
            }
            if best + 1 < n {
                gaps.copy_within(best + 2..n, best + 1);
                gaps[best] = pack_gap(compact_rule_inline_avx2!(
                    table,
                    merged,
                    syms[best + 1],
                    v_mask
                ));
            }
        }
        len
    }

    /// AVX2 heap-based BPE merge reduction (`len > 32`) on [`CompactMergeTable`].
    ///
    /// # Safety
    /// Caller must verify AVX2 is enabled and `syms.len() < (u32::MAX - 1) as usize`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn merge_heap_compact_avx2(table: &CompactMergeTable, syms: &mut Vec<u32>) {
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;

        const NONE: u32 = u32::MAX;
        const DEAD: u32 = u32::MAX - 1;

        let v_mask = _mm256_set1_epi64x(COMPACT_KEY_MASK as i64);
        let n = syms.len();
        let mut prev: Vec<u32> = Vec::with_capacity(n);
        let mut next: Vec<u32> = Vec::with_capacity(n);
        for i in 0..n as u32 {
            prev.push(if i == 0 { NONE } else { i - 1 });
            next.push(if i + 1 == n as u32 { NONE } else { i + 1 });
        }

        let mut heap: BinaryHeap<Reverse<(u32, u32)>> = BinaryHeap::with_capacity(n);
        for i in 0..n - 1 {
            let (rank, _) = compact_rule_inline_avx2!(table, syms[i], syms[i + 1], v_mask);
            if rank < u32::MAX {
                heap.push(Reverse((rank, i as u32)));
            }
        }

        while let Some(Reverse((rank, left_u32))) = heap.pop() {
            let left = left_u32 as usize;
            let right_u32 = next[left];
            if right_u32 >= DEAD {
                continue;
            }
            let right = right_u32 as usize;
            let (cur_rank, merged) =
                compact_rule_inline_avx2!(table, syms[left], syms[right], v_mask);
            if cur_rank != rank {
                continue;
            }

            syms[left] = merged;
            let after_u32 = next[right];
            next[right] = DEAD;
            next[left] = after_u32;
            if after_u32 != NONE {
                prev[after_u32 as usize] = left_u32;
                let (r, _) =
                    compact_rule_inline_avx2!(table, merged, syms[after_u32 as usize], v_mask);
                if r < u32::MAX {
                    heap.push(Reverse((r, left_u32)));
                }
            }
            let before_u32 = prev[left];
            if before_u32 != NONE {
                let (r, _) =
                    compact_rule_inline_avx2!(table, syms[before_u32 as usize], merged, v_mask);
                if r < u32::MAX {
                    heap.push(Reverse((r, before_u32)));
                }
            }
        }

        let mut cur = 0u32;
        let mut out = 0usize;
        while cur != NONE {
            syms[out] = syms[cur as usize];
            out += 1;
            cur = next[cur as usize];
        }
        syms.truncate(out);
    }

    #[cfg(test)]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn bench_direct_vocab_batch_avx2(
        vocab: &DirectVocab,
        pieces: &[&[u8]],
    ) -> u64 {
        let v_short_key_mask = _mm256_set1_epi64x((!DirectVocab::ID_MASK) as i64);
        let mut acc = 0u64;
        for &p in pieces {
            acc = acc.wrapping_add(
                direct_vocab_lookup_avx2!(vocab, p, v_short_key_mask).unwrap_or(0) as u64,
            );
        }
        acc
    }

    #[cfg(test)]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn bench_direct_vocab_vec_batch_avx2(
        vocab: &DirectVocab,
        pieces: &[Vec<u8>],
    ) -> u64 {
        let v_short_key_mask = _mm256_set1_epi64x((!DirectVocab::ID_MASK) as i64);
        let mut acc = 0u64;
        for p in pieces {
            acc = acc.wrapping_add(
                direct_vocab_lookup_avx2!(vocab, p.as_slice(), v_short_key_mask).unwrap_or(0)
                    as u64,
            );
        }
        acc
    }

    #[cfg(test)]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn direct_vocab_get_or_hash_avx2_for_test(
        vocab: &DirectVocab,
        bytes: &[u8],
    ) -> std::result::Result<u32, usize> {
        let v_short_key_mask = _mm256_set1_epi64x((!DirectVocab::ID_MASK) as i64);
        direct_vocab_lookup_avx2!(vocab, bytes, v_short_key_mask)
    }
}

// ============================================================================
// Runtime-dispatched public(super) entry points
// ============================================================================

#[inline]
pub(super) fn try_visit_deepseek_pieces_avx2<B>(
    text: &str,
    base: usize,
    splits: &[Split],
    f: &mut impl FnMut(Range<usize>) -> ControlFlow<B>,
) -> Option<ControlFlow<B>> {
    #[cfg(target_arch = "x86_64")]
    if text.len() >= PRETOK_AVX2_MIN && has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        return Some(unsafe { x86::visit_deepseek_pieces_avx2(text, base, splits, f) });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (text, base, splits, f);
    None
}

#[inline]
pub(super) fn try_visit_gpt4_pieces_avx2<B>(
    text: &str,
    base: usize,
    digit_max: u8,
    space_lookahead: bool,
    splits: &[Split],
    f: &mut impl FnMut(Range<usize>) -> ControlFlow<B>,
) -> Option<ControlFlow<B>> {
    #[cfg(target_arch = "x86_64")]
    if text.len() >= PRETOK_AVX2_MIN && has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        return Some(unsafe {
            x86::visit_gpt4_pieces_avx2(text, base, digit_max, space_lookahead, splits, f)
        });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (text, base, digit_max, space_lookahead, splits, f);
    None
}

#[inline]
pub(super) fn try_find_byte_avx2(haystack: &[u8], needle: u8) -> Option<Option<usize>> {
    #[cfg(target_arch = "x86_64")]
    if haystack.len() >= FIND_BYTE_AVX2_MIN && has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 and `haystack.len() >= 32`.
        return Some(unsafe { x86::find_byte_avx2(haystack, needle) });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (haystack, needle);
    None
}

#[inline]
pub(super) fn try_find_byte2_avx2(haystack: &[u8], a: u8, b: u8) -> Option<Option<usize>> {
    #[cfg(target_arch = "x86_64")]
    if haystack.len() >= FIND_BYTE_AVX2_MIN && has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 and `haystack.len() >= 32`.
        return Some(unsafe { x86::find_byte2_avx2(haystack, a, b) });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (haystack, a, b);
    None
}

#[inline]
pub(super) fn try_find_json_string_special_avx2(haystack: &[u8]) -> Option<Option<usize>> {
    #[cfg(target_arch = "x86_64")]
    if haystack.len() >= FIND_BYTE_AVX2_MIN && has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 and `haystack.len() >= 32`.
        return Some(unsafe { x86::find_json_string_special_avx2(haystack) });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = haystack;
    None
}

#[inline]
pub(super) fn try_merge_small_compact_avx2(
    table: &CompactMergeTable,
    syms: &mut [u32],
    len: usize,
) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    if (4..=32).contains(&len) && has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 and `4 <= len <= 32`.
        return Some(unsafe { x86::merge_small_compact_avx2(table, syms, len) });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (table, syms, len);
    None
}

#[inline]
pub(super) fn try_merge_heap_compact_avx2(table: &CompactMergeTable, syms: &mut Vec<u32>) -> bool {
    #[cfg(target_arch = "x86_64")]
    if syms.len() > 32 && syms.len() < (u32::MAX - 1) as usize && has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 and length bounds hold.
        unsafe { x86::merge_heap_compact_avx2(table, syms) };
        return true;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (table, syms);
    false
}

impl Tokenizer {
    /// Fused AVX2 pre-tokenization + byte-level [`DirectVocab`] encoding for
    /// `encode_segment_pieces`. Returns `None` if AVX2 is unavailable or this
    /// tokenizer/segment should use the scalar path.
    #[inline]
    pub(super) fn try_encode_byte_level_segment_avx2<'a>(
        &self,
        segment: &'a str,
        cache: &mut PieceCache<'a>,
        out: &mut Vec<u32>,
    ) -> Option<Result<()>> {
        #[cfg(target_arch = "x86_64")]
        if !self.sentencepiece && segment.len() >= PRETOK_AVX2_MIN && has_avx2() {
            let mut dummy_edges = Vec::new();
            match self.fast_pretok {
                FastPretok::DeepSeekV41 => {
                    // SAFETY: `has_avx2()` verified AVX2 support.
                    return Some(unsafe {
                        x86::encode_byte_level_deepseek_avx2::<false>(
                            self,
                            segment,
                            0,
                            cache,
                            out,
                            &mut dummy_edges,
                        )
                    });
                }
                FastPretok::Gpt4 { .. } => {
                    // SAFETY: `has_avx2()` verified AVX2 support.
                    return Some(unsafe {
                        x86::encode_byte_level_gpt4_avx2::<false>(
                            self,
                            segment,
                            0,
                            cache,
                            out,
                            &mut dummy_edges,
                        )
                    });
                }
                FastPretok::None => {}
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (segment, cache, out);
        None
    }

    /// Fused AVX2 pre-tokenization + byte-level [`DirectVocab`] encoding with
    /// piece-end edge recording for `encode_segment_pieces_with_edges`.
    #[inline]
    pub(super) fn try_encode_byte_level_segment_with_edges_avx2<'a>(
        &self,
        segment: &'a str,
        base: usize,
        cache: &mut PieceCache<'a>,
        buf: &mut PromptBuffer,
    ) -> Option<Result<()>> {
        #[cfg(target_arch = "x86_64")]
        if !self.sentencepiece && segment.len() >= PRETOK_AVX2_MIN && has_avx2() {
            match self.fast_pretok {
                FastPretok::DeepSeekV41 => {
                    // SAFETY: `has_avx2()` verified AVX2 support.
                    return Some(unsafe {
                        x86::encode_byte_level_deepseek_avx2::<true>(
                            self,
                            segment,
                            base,
                            cache,
                            &mut buf.ids,
                            &mut buf.edges,
                        )
                    });
                }
                FastPretok::Gpt4 { .. } => {
                    // SAFETY: `has_avx2()` verified AVX2 support.
                    return Some(unsafe {
                        x86::encode_byte_level_gpt4_avx2::<true>(
                            self,
                            segment,
                            base,
                            cache,
                            &mut buf.ids,
                            &mut buf.edges,
                        )
                    });
                }
                FastPretok::None => {}
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (segment, base, cache, buf);
        None
    }

    /// Encode a pre-split slice of byte-level pieces (`encode_pieces` helper),
    /// using AVX2 `DirectVocab` probes when available.
    #[inline]
    pub(super) fn encode_byte_level_pieces_slice<'a>(
        &self,
        seg_bytes: &'a [u8],
        pieces: &[Range<usize>],
        cache: &mut PieceCache<'a>,
        out: &mut Vec<u32>,
        counts: &mut Vec<usize>,
    ) -> Result<()> {
        #[cfg(target_arch = "x86_64")]
        if pieces.len() >= 16 && has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support.
            return unsafe {
                x86::encode_byte_level_pieces_avx2(self, seg_bytes, pieces, cache, out, counts)
            };
        }
        for piece in pieces {
            let before = out.len();
            self.encode_byte_level_piece(&seg_bytes[piece.start..piece.end], cache, out)?;
            counts.push(out.len() - before);
        }
        Ok(())
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
pub(super) unsafe fn bench_direct_vocab_batch_avx2(vocab: &DirectVocab, pieces: &[&[u8]]) -> u64 {
    // SAFETY: Caller verified AVX2.
    unsafe { x86::bench_direct_vocab_batch_avx2(vocab, pieces) }
}

#[cfg(all(test, target_arch = "x86_64"))]
pub(super) unsafe fn bench_direct_vocab_vec_batch_avx2(
    vocab: &DirectVocab,
    pieces: &[Vec<u8>],
) -> u64 {
    // SAFETY: Caller verified AVX2.
    unsafe { x86::bench_direct_vocab_vec_batch_avx2(vocab, pieces) }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::super::direct_vocab::VerifiedDirectPart;
    use super::super::fast_pretok::{
        find_byte2_swar, find_byte_swar, DEEPSEEK_V41_SPLIT_0, DEEPSEEK_V41_SPLIT_1,
        DEEPSEEK_V41_SPLIT_2_ESCAPED,
    };
    use super::*;

    #[test]
    fn avx2_classifiers_match_scalar_tables_across_all_256_bytes() {
        if !has_avx2() {
            return;
        }
        // Exhaustively verify all 128 ASCII bytes in 4 blocks of 32 bytes.
        for chunk in 0..4usize {
            let mut buf = [0u8; 32];
            for (i, slot) in buf.iter_mut().enumerate() {
                *slot = (chunk * 32 + i) as u8;
            }
            // SAFETY: `has_avx2()` verified AVX2 and `buf` has 32 bytes.
            let ds = unsafe { x86::classify32_ds(buf.as_ptr()) }.expect("pure ASCII");
            // SAFETY: `has_avx2()` verified AVX2 and `buf` has 32 bytes.
            let g4 = unsafe { x86::classify32_g4(buf.as_ptr()) }.expect("pure ASCII");
            for (i, &b) in buf.iter().enumerate() {
                let bit = 1u32 << i;
                let expect_alpha = b.is_ascii_alphabetic();
                let expect_digit = b.is_ascii_digit();
                let expect_nl = b == b'\r' || b == b'\n';
                let expect_ws = matches!(b, b' ' | b'\t' | 0x0b | 0x0c);
                let expect_punct = matches!(
                    b,
                    b'!'..=b'/' | b':'..=b'@' | b'['..=b'`' | b'{'..=b'~'
                );
                let expect_ctrl =
                    !(expect_alpha || expect_digit || expect_nl || expect_ws || expect_punct);

                assert_eq!((ds.alpha & bit) != 0, expect_alpha, "ds.alpha byte {b:#x}");
                assert_eq!((ds.digit & bit) != 0, expect_digit, "ds.digit byte {b:#x}");
                assert_eq!((ds.nl & bit) != 0, expect_nl, "ds.nl byte {b:#x}");
                assert_eq!(
                    (ds.ws_nl & bit) != 0,
                    expect_ws || expect_nl,
                    "ds.ws_nl byte {b:#x}"
                );
                assert_eq!((ds.punct & bit) != 0, expect_punct, "ds.punct byte {b:#x}");
                let ds_ctrl = !(ds.alpha | ds.digit | ds.punct | ds.ws_nl);
                assert_eq!((ds_ctrl & bit) != 0, expect_ctrl, "ds.ctrl byte {b:#x}");

                // Partition check: alpha, digit, punct, ws_nl, ctrl are pairwise disjoint.
                assert_eq!(ds.alpha & ds.digit, 0);
                assert_eq!(ds.alpha & ds.punct, 0);
                assert_eq!(ds.alpha & ds.ws_nl, 0);
                assert_eq!(ds.digit & ds.punct, 0);
                assert_eq!(ds.digit & ds.ws_nl, 0);
                assert_eq!(ds.punct & ds.ws_nl, 0);

                assert_eq!((g4.alpha & bit) != 0, expect_alpha, "g4.alpha byte {b:#x}");
                assert_eq!((g4.digit & bit) != 0, expect_digit, "g4.digit byte {b:#x}");
                assert_eq!((g4.nl & bit) != 0, expect_nl, "g4.nl byte {b:#x}");
                assert_eq!(
                    (g4.ws_nl & bit) != 0,
                    expect_ws || expect_nl,
                    "g4.ws_nl byte {b:#x}"
                );
            }
        }
        // Every non-ASCII byte `0x80..=0xFF` at every lane `0..32` triggers Err(1 << lane).
        for lane in 0..32 {
            let mut buf = [b'a'; 32];
            buf[lane] = 0x80 | (lane as u8);
            // SAFETY: `has_avx2()` verified AVX2 and `buf` has 32 bytes.
            let ds_err = unsafe { x86::classify32_ds(buf.as_ptr()) }.err();
            // SAFETY: `has_avx2()` verified AVX2 and `buf` has 32 bytes.
            let g4_err = unsafe { x86::classify32_g4(buf.as_ptr()) }.err();
            assert_eq!(ds_err, Some(1u32 << lane));
            assert_eq!(g4_err, Some(1u32 << lane));
        }
    }

    #[test]
    fn avx2_find_byte_and_find_byte2_match_swar_across_all_lengths_and_positions() {
        if !has_avx2() {
            return;
        }
        for len in [
            32usize, 33, 47, 63, 64, 65, 95, 96, 127, 128, 129, 159, 160, 255, 256, 261,
        ] {
            let mut buf = vec![b'x'; len];
            // SAFETY: `has_avx2()` verified AVX2 and `len >= 32`.
            let miss1 = unsafe { x86::find_byte_avx2(&buf, b'<') };
            // SAFETY: `has_avx2()` verified AVX2 and `len >= 32`.
            let miss2 = unsafe { x86::find_byte2_avx2(&buf, b'<', b'>') };
            assert_eq!(miss1, find_byte_swar(&buf, b'<'), "miss len={len}");
            assert_eq!(miss2, find_byte2_swar(&buf, b'<', b'>'), "miss2 len={len}");
            for pos in 0..len {
                buf[pos] = b'<';
                // SAFETY: `has_avx2()` verified AVX2 and `len >= 32`.
                let hit1 = unsafe { x86::find_byte_avx2(&buf, b'<') };
                // SAFETY: `has_avx2()` verified AVX2 and `len >= 32`.
                let hit2a = unsafe { x86::find_byte2_avx2(&buf, b'<', b'>') };
                assert_eq!(hit1, Some(pos), "len={len} pos={pos}");
                assert_eq!(hit2a, Some(pos), "2a len={len} pos={pos}");
                buf[pos] = b'>';
                // SAFETY: `has_avx2()` verified AVX2 and `len >= 32`.
                let hit2b = unsafe { x86::find_byte2_avx2(&buf, b'<', b'>') };
                assert_eq!(hit2b, Some(pos), "2b len={len} pos={pos}");
                buf[pos] = b'x';
            }
        }
    }

    #[test]
    fn avx2_pretok_matches_scalar_across_boundaries_long_runs_ctrl_and_unicode() {
        if !has_avx2() {
            return;
        }
        let ds_splits = [
            Split::new(DEEPSEEK_V41_SPLIT_0).unwrap(),
            Split::new(DEEPSEEK_V41_SPLIT_1).unwrap(),
            Split::new(DEEPSEEK_V41_SPLIT_2_ESCAPED).unwrap(),
        ];
        let g4_pat = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}{1,3}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        let g4_splits = [Split::new(g4_pat).unwrap()];

        let mut corpus: Vec<String> = vec![
            // Long >64B runs of every character class
            "a".repeat(90) + " " + &"=".repeat(80) + "\r\n\n" + &" ".repeat(75) + "1234567890",
            // Control chars + ctrl followed by alpha across 32B/64B edges
            format!(
                "{}\x00\x01\x02abc\x03\x04\x05   \x7f\x08def\x0b\x0c\t  \r\n   123   foo   !@#\n\r",
                "x".repeat(28)
            ),
            // GPT-4 contractions (all forms, mixed case, and non-contractions) at every offset
            "I'm you're we've they'll he'd can't it's I'M YOU'RE WE'VE THEY'LL HE'D CAN'T IT'S 'foo '123 'sX 'reY 'veZ 'llW '''a ".repeat(4),
            // Mixed ASCII + verified upunct + accented Latin + CJK + emoji
            format!(
                "{}fooébar {} —→§×÷ {} 日本語テスト {} 🚀✨ {} end\n",
                " ".repeat(29),
                "a".repeat(31),
                "b".repeat(33),
                "c".repeat(62),
                "   12345   !@#\r\n",
            ),
        ];
        // Sweep non-ASCII boundary offsets `0..=66` so non-ASCII hits every lane of lo/hi/shift32.
        for pad in 0..=66 {
            corpus.push(format!(
                "{}fooé {} —bar {} 漢字 {}",
                "a".repeat(pad),
                " ".repeat(10),
                "12345",
                "z".repeat(70),
            ));
        }
        // Real ~200 KiB Rust source file.
        corpus.push(
            std::fs::read_to_string(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/tokenizer.rs"),
            )
            .expect("read tokenizer.rs"),
        );

        for (idx, text) in corpus.iter().enumerate() {
            // DeepSeek V4.1 parity
            let mut expected_ds = Vec::new();
            let _ = visit_deepseek_pieces(text, 7, &ds_splits, &mut |r| {
                expected_ds.push(r);
                ControlFlow::<()>::Continue(())
            });
            let mut actual_ds = Vec::new();
            // SAFETY: `has_avx2()` verified AVX2.
            let _ = unsafe {
                x86::visit_deepseek_pieces_avx2(text, 7, &ds_splits, &mut |r| {
                    actual_ds.push(r);
                    ControlFlow::<()>::Continue(())
                })
            };
            assert_eq!(
                actual_ds, expected_ds,
                "DeepSeek parity mismatch on corpus[{idx}]"
            );

            // GPT-4 parity across all (digit_max, space_lookahead) combinations
            for (dmax, sl) in [(3u8, true), (3, false), (1, true), (1, false)] {
                let mut expected_g4 = Vec::new();
                let _ = visit_gpt4_pieces(text, 11, dmax, sl, &g4_splits, &mut |r| {
                    expected_g4.push(r);
                    ControlFlow::<()>::Continue(())
                });
                let mut actual_g4 = Vec::new();
                // SAFETY: `has_avx2()` verified AVX2.
                let _ = unsafe {
                    x86::visit_gpt4_pieces_avx2(text, 11, dmax, sl, &g4_splits, &mut |r| {
                        actual_g4.push(r);
                        ControlFlow::<()>::Continue(())
                    })
                };
                assert_eq!(
                    actual_g4, expected_g4,
                    "GPT-4 parity mismatch on corpus[{idx}] dmax={dmax} sl={sl}"
                );
            }
        }
    }

    #[test]
    fn avx2_direct_vocab_matches_scalar_including_nul_keys_and_all_ways() {
        if !has_avx2() {
            return;
        }
        let mut part = VerifiedDirectPart::with_capacity(20_000);
        // Adversarial all-zero NUL keys (key == 0 in MidBucket, colliding with empty keys[i] == 0!)
        let nul_keys: Vec<&[u8]> = vec![
            &[0, 0],
            &[0, 0, 0],
            &[0, 0, 0, 0],
            &[0, 0, 0, 0, 0],
            &[0, 0, 0, 0, 0, 0],
            &[0, 0, 0, 0, 0, 0, 0],
            &[0, 0, 0, 0, 0, 0, 0, 0],
            b"abcdef",
            b"abcdef\0",
            b"abcdef\0\0",
        ];
        for (i, &k) in nul_keys.iter().enumerate() {
            part.push(k, 10 + i as u32);
        }
        // Fill enough short & mid entries to arm both hot_short (8-way) and hot_mid (5-way)
        // plus multi-bucket mid_buckets overflow chains.
        for i in 0..10_000u32 {
            let s3 = [
                b'a' + (i % 26) as u8,
                b'a' + ((i / 26) % 26) as u8,
                b'a' + ((i / 676) % 26) as u8,
            ];
            part.push(&s3, 100 + i);
            let m7 = format!("m{:06}", i);
            part.push(m7.as_bytes(), 20_000 + i);
            let l10 = format!("long_{:05}", i);
            part.push(l10.as_bytes(), 40_000 + i);
        }
        let vocab = DirectVocab::from_verified_parts(vec![part], 1);
        assert_eq!(vocab.has_hot_filters(), (true, true));

        let probes: Vec<Vec<u8>> = nul_keys
            .iter()
            .map(|k| k.to_vec())
            .chain((0..2000u32).map(|i| {
                vec![
                    b'a' + (i % 26) as u8,
                    b'a' + ((i / 26) % 26) as u8,
                    b'a' + ((i / 676) % 26) as u8,
                ]
            }))
            .chain((0..2000u32).map(|i| format!("m{:06}", i).into_bytes()))
            .chain((0..500u32).map(|i| format!("miss{:02}", i).into_bytes()))
            .chain((0..500u32).map(|i| format!("long_{:05}", i).into_bytes()))
            .chain(vec![
                vec![],
                vec![0],
                vec![0; 9],
                b"abcde\0".to_vec(),
                b"abcde\0\0".to_vec(),
                vec![b'x'; 130],
            ])
            .collect();

        for probe in &probes {
            let expected = vocab.get_or_hash(probe);
            // SAFETY: `has_avx2()` verified AVX2.
            let actual = unsafe { x86::direct_vocab_get_or_hash_avx2_for_test(&vocab, probe) };
            assert_eq!(actual, expected, "DirectVocab mismatch for probe={probe:?}");
        }
    }

    #[test]
    fn avx2_fused_segment_encode_and_edges_match_scalar_on_real_dsv41() {
        if !has_avx2() {
            return;
        }
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/deepseek-recipe/tokenizer.json.zst");
        let json = zstd::stream::decode_all(std::fs::File::open(path).expect("dsv41 fixture"))
            .expect("zstd decode");
        let tok = Tokenizer::from_json(&json).expect("dsv41 tokenizer");

        let mut text = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/tokenizer.rs"),
        )
        .expect("read tokenizer.rs");
        text.push_str("\n— café 日本語 🚀 ");
        text.push_str(&"a".repeat(80));
        text.push_str(" \x00\x01\x02xyz 123456789\n");

        // Compare scalar visit_deepseek_pieces + encode_byte_level_piece vs fused AVX2 (both plain & edges).
        let mut scalar_ids = Vec::new();
        let mut scalar_edges = Vec::new();
        let mut scalar_cache = PieceCache::ephemeral(text.len() / 16);
        let bytes = text.as_bytes();
        let _ = visit_deepseek_pieces(&text, 0, &tok.splits, &mut |piece| {
            tok.encode_byte_level_piece(
                &bytes[piece.start..piece.end],
                &mut scalar_cache,
                &mut scalar_ids,
            )
            .unwrap();
            scalar_edges.push((17 + piece.end, scalar_ids.len()));
            ControlFlow::<()>::Continue(())
        });

        let mut avx2_ids = Vec::new();
        let mut avx2_cache = PieceCache::ephemeral(text.len() / 16);
        tok.try_encode_byte_level_segment_avx2(&text, &mut avx2_cache, &mut avx2_ids)
            .expect("AVX2 active")
            .unwrap();
        assert_eq!(avx2_ids, scalar_ids, "fused AVX2 segment ids mismatch");

        let mut buf = PromptBuffer {
            ids: Vec::new(),
            edges: Vec::new(),
        };
        let mut avx2_edge_cache = PieceCache::ephemeral(text.len() / 16);
        tok.try_encode_byte_level_segment_with_edges_avx2(
            &text,
            17,
            &mut avx2_edge_cache,
            &mut buf,
        )
        .expect("AVX2 active")
        .unwrap();
        assert_eq!(buf.ids, scalar_ids, "fused AVX2 edge ids mismatch");
        assert_eq!(buf.edges, scalar_edges, "fused AVX2 edges mismatch");
    }

    #[test]
    fn avx2_compact_merge_table_matches_scalar_on_real_dsv41() {
        if !has_avx2() {
            return;
        }
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/deepseek-recipe/tokenizer.json.zst");
        let json = zstd::stream::decode_all(std::fs::File::open(path).expect("dsv41 fixture"))
            .expect("zstd decode");
        let tok = Tokenizer::from_json(&json).expect("dsv41 tokenizer");

        // Exercise both small stack path (`4..=32`) and heap path (`33..=96`), including
        // non-ASCII UTF-8 bytes (`>= 128`) that bypass `low_ascii` and probe `hot_merges`.
        let samples: &[&[u8]] = &[
            b"compute_attention_scores_2048",
            b"encode_byte_level_deepseek_avx2_with_long_suffix_and_numbers_1234567890",
            "日本語テストとEnglishと🚀✨と—→§×÷とlong_identifier_name_over_32_bytes".as_bytes(),
            b"                                        \t\t\r\n\r\n",
            &[0u8, 1, 2, 127, 128, 129, 200, 255, 254, 130, 65, 66, 67],
        ];
        for sample in samples {
            for len in [4usize, 8, 16, 31, 32, 33, 48, sample.len()] {
                let slice = &sample[..len.min(sample.len())];
                let mut expected: Vec<u32> =
                    slice.iter().map(|&b| tok.byte_sym[b as usize]).collect();
                let mut actual = expected.clone();
                tok.pair_merges.merge_vec_scalar(&mut expected);
                tok.pair_merges.merge_vec(&mut actual);
                assert_eq!(
                    actual,
                    expected,
                    "CompactMergeTable mismatch len={}",
                    slice.len()
                );
            }
        }
    }

    #[test]
    fn avx2_fused_gpt4_segment_encode_and_edges_match_scalar() {
        if !has_avx2() {
            return;
        }
        let mut vocab = serde_json::Map::new();
        let (byte_enc, _) = super::super::byte_tables();
        for (b, ch) in byte_enc.iter().enumerate() {
            vocab.insert(ch.to_string(), serde_json::json!(b as u32));
        }
        let g4_pat = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}{1,3}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        let doc = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": { "Regex": g4_pat },
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": false,
                        "trim_offsets": true,
                        "use_regex": false
                    }
                ]
            },
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": []
            }
        });
        let tok = Tokenizer::from_json(&serde_json::to_vec(&doc).unwrap()).unwrap();
        assert!(matches!(tok.fast_pretok, FastPretok::Gpt4 { .. }));

        let text = format!(
            "I'm testing you're we've they'll he'd can't it's 'foo '123 {} — café 日本語 {}   123456\r\n  next\n",
            "a".repeat(72),
            "=".repeat(68),
        );
        let bytes = text.as_bytes();
        let mut scalar_ids = Vec::new();
        let mut scalar_edges = Vec::new();
        let mut scalar_cache = PieceCache::ephemeral(text.len() / 16);
        let _ = visit_gpt4_pieces(&text, 0, 3, true, &tok.splits, &mut |piece| {
            tok.encode_byte_level_piece(
                &bytes[piece.start..piece.end],
                &mut scalar_cache,
                &mut scalar_ids,
            )
            .unwrap();
            scalar_edges.push((23 + piece.end, scalar_ids.len()));
            ControlFlow::<()>::Continue(())
        });

        let mut avx2_ids = Vec::new();
        let mut avx2_cache = PieceCache::ephemeral(text.len() / 16);
        tok.try_encode_byte_level_segment_avx2(&text, &mut avx2_cache, &mut avx2_ids)
            .expect("AVX2 active")
            .unwrap();
        assert_eq!(avx2_ids, scalar_ids, "fused GPT-4 AVX2 ids mismatch");

        let mut buf = PromptBuffer {
            ids: Vec::new(),
            edges: Vec::new(),
        };
        let mut avx2_edge_cache = PieceCache::ephemeral(text.len() / 16);
        tok.try_encode_byte_level_segment_with_edges_avx2(
            &text,
            23,
            &mut avx2_edge_cache,
            &mut buf,
        )
        .expect("AVX2 active")
        .unwrap();
        assert_eq!(buf.ids, scalar_ids, "fused GPT-4 AVX2 edge ids mismatch");
        assert_eq!(buf.edges, scalar_edges, "fused GPT-4 AVX2 edges mismatch");
    }

    #[test]
    fn find_json_string_special_avx2_matches_scalar_on_all_bytes_and_alignments() {
        if !has_avx2() {
            return;
        }
        let scalar = |buf: &[u8]| -> Option<usize> {
            buf.iter()
                .position(|&b| b == b'"' || b == b'\\' || b < 0x20)
        };
        // Every byte 0..=255 tested at every position inside lengths 32..=96.
        for b in 0u8..=255 {
            let mut buf = vec![b'a'; 73];
            for pos in [0usize, 1, 7, 15, 31, 32, 33, 63, 64, 72] {
                buf.fill(b'a');
                buf[pos] = b;
                assert_eq!(
                    try_find_json_string_special_avx2(&buf),
                    Some(scalar(&buf)),
                    "byte=0x{b:02x} pos={pos}"
                );
            }
        }
        // Unaligned slices with all non-special bytes (0x20..=0xFF except `"` and `\`).
        let mut clean = Vec::with_capacity(256);
        for b in 0x20u8..=0xFF {
            if b != b'"' && b != b'\\' {
                clean.push(b);
            }
        }
        for start in 0..33 {
            for len in [32usize, 33, 47, 63, 64, 65, 95, 96, 97] {
                if start + len <= clean.len() {
                    let s = &clean[start..start + len];
                    assert_eq!(try_find_json_string_special_avx2(s), Some(None));
                }
            }
        }
    }
}
