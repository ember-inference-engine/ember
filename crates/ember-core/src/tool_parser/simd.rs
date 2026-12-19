//! Zen-3-safe runtime-dispatched AVX2 bitmask, tag-candidate, and JSON-escape
//! primitives plus fast non-cryptographic hashing for internal tokenizer/tag
//! maps inside [`super`].
//!
//! Every SIMD fast path is runtime-gated via `is_x86_feature_detected!("avx2")`
//! cached in an `AtomicU8` (zero AVX-512, zero compile-time `-C target-cpu`
//! assumptions) with a bit-identical portable scalar/SWAR fallback.

use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};

/// Fast non-cryptographic FxHash-style hasher for trusted internal tokenizer
/// pieces and static DSML tag prefixes (never exposed to untrusted user keys).
#[derive(Default, Clone, Copy)]
pub(super) struct FastBuildHasher;

pub(super) struct FastHasher(u64);

const FX_K: u64 = 0x517c_c1b7_2722_0a95;

impl FastHasher {
    #[inline(always)]
    fn mix(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(FX_K);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let w = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes"));
            self.mix(w);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let w = u32::from_le_bytes(bytes[..4].try_into().expect("4 bytes"));
            self.mix(u64::from(w));
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let w = u16::from_le_bytes(bytes[..2].try_into().expect("2 bytes"));
            self.mix(u64::from(w));
            bytes = &bytes[2..];
        }
        if let Some(&b) = bytes.first() {
            self.mix(u64::from(b));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }
}

impl BuildHasher for FastBuildHasher {
    type Hasher = FastHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastHasher(0)
    }
}

pub(super) type FastMap<K, V> = HashMap<K, V, FastBuildHasher>;

#[inline]
pub(super) fn fast_map_new<K, V>() -> FastMap<K, V> {
    HashMap::with_hasher(FastBuildHasher)
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn has_avx2() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    // 0 = uninitialized, 1 = absent, 2 = present
    static AVX2_STATE: AtomicU8 = AtomicU8::new(0);
    match AVX2_STATE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let detected = std::is_x86_feature_detected!("avx2");
            AVX2_STATE.store(if detected { 2 } else { 1 }, Ordering::Relaxed);
            detected
        }
    }
}

/// Bitwise AND `dst[i] &= src[i]` across `0..dst.len().min(src.len())`.
#[inline]
pub(super) fn bitmask_and_in_place(dst: &mut [u32], src: &[u32]) {
    let n = dst.len().min(src.len());
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 8 && has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support on this CPU.
            unsafe {
                bitmask_and_in_place_avx2(&mut dst[..n], &src[..n]);
            }
            return;
        }
    }
    bitmask_and_in_place_scalar(&mut dst[..n], &src[..n]);
}

#[inline]
pub(super) fn bitmask_and_in_place_scalar(dst: &mut [u32], src: &[u32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d &= s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn bitmask_and_in_place_avx2(dst: &mut [u32], src: &[u32]) {
    use std::arch::x86_64::{__m256i, _mm256_and_si256, _mm256_loadu_si256, _mm256_storeu_si256};
    let n = dst.len();
    let dptr = dst.as_mut_ptr();
    let sptr = src.as_ptr();
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n == dst.len() == src.len()`, so all four 32-byte
        // unaligned loads and stores at offsets `i`, `i+8`, `i+16`, `i+24` are in bounds.
        unsafe {
            let d0 = _mm256_loadu_si256(dptr.add(i).cast::<__m256i>());
            let s0 = _mm256_loadu_si256(sptr.add(i).cast::<__m256i>());
            let d1 = _mm256_loadu_si256(dptr.add(i + 8).cast::<__m256i>());
            let s1 = _mm256_loadu_si256(sptr.add(i + 8).cast::<__m256i>());
            let d2 = _mm256_loadu_si256(dptr.add(i + 16).cast::<__m256i>());
            let s2 = _mm256_loadu_si256(sptr.add(i + 16).cast::<__m256i>());
            let d3 = _mm256_loadu_si256(dptr.add(i + 24).cast::<__m256i>());
            let s3 = _mm256_loadu_si256(sptr.add(i + 24).cast::<__m256i>());
            _mm256_storeu_si256(dptr.add(i).cast::<__m256i>(), _mm256_and_si256(d0, s0));
            _mm256_storeu_si256(dptr.add(i + 8).cast::<__m256i>(), _mm256_and_si256(d1, s1));
            _mm256_storeu_si256(dptr.add(i + 16).cast::<__m256i>(), _mm256_and_si256(d2, s2));
            _mm256_storeu_si256(dptr.add(i + 24).cast::<__m256i>(), _mm256_and_si256(d3, s3));
        }
        i += 32;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`, so the 32-byte unaligned load/store at `i` is in bounds.
        unsafe {
            let d = _mm256_loadu_si256(dptr.add(i).cast::<__m256i>());
            let s = _mm256_loadu_si256(sptr.add(i).cast::<__m256i>());
            _mm256_storeu_si256(dptr.add(i).cast::<__m256i>(), _mm256_and_si256(d, s));
        }
        i += 8;
    }
    while i < n {
        // SAFETY: `i < n == dst.len() == src.len()`.
        unsafe {
            *dptr.add(i) &= *sptr.add(i);
        }
        i += 1;
    }
}

/// Bitwise OR `dst[i] |= src[i]` across `0..dst.len().min(src.len())`.
#[inline]
pub(super) fn bitmask_or_in_place(dst: &mut [u32], src: &[u32]) {
    let n = dst.len().min(src.len());
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 8 && has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support on this CPU.
            unsafe {
                bitmask_or_in_place_avx2(&mut dst[..n], &src[..n]);
            }
            return;
        }
    }
    bitmask_or_in_place_scalar(&mut dst[..n], &src[..n]);
}

#[inline]
pub(super) fn bitmask_or_in_place_scalar(dst: &mut [u32], src: &[u32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d |= s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn bitmask_or_in_place_avx2(dst: &mut [u32], src: &[u32]) {
    use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_or_si256, _mm256_storeu_si256};
    let n = dst.len();
    let dptr = dst.as_mut_ptr();
    let sptr = src.as_ptr();
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n == dst.len() == src.len()`.
        unsafe {
            let d0 = _mm256_loadu_si256(dptr.add(i).cast::<__m256i>());
            let s0 = _mm256_loadu_si256(sptr.add(i).cast::<__m256i>());
            let d1 = _mm256_loadu_si256(dptr.add(i + 8).cast::<__m256i>());
            let s1 = _mm256_loadu_si256(sptr.add(i + 8).cast::<__m256i>());
            let d2 = _mm256_loadu_si256(dptr.add(i + 16).cast::<__m256i>());
            let s2 = _mm256_loadu_si256(sptr.add(i + 16).cast::<__m256i>());
            let d3 = _mm256_loadu_si256(dptr.add(i + 24).cast::<__m256i>());
            let s3 = _mm256_loadu_si256(sptr.add(i + 24).cast::<__m256i>());
            _mm256_storeu_si256(dptr.add(i).cast::<__m256i>(), _mm256_or_si256(d0, s0));
            _mm256_storeu_si256(dptr.add(i + 8).cast::<__m256i>(), _mm256_or_si256(d1, s1));
            _mm256_storeu_si256(dptr.add(i + 16).cast::<__m256i>(), _mm256_or_si256(d2, s2));
            _mm256_storeu_si256(dptr.add(i + 24).cast::<__m256i>(), _mm256_or_si256(d3, s3));
        }
        i += 32;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n == dst.len() == src.len()`.
        unsafe {
            let d = _mm256_loadu_si256(dptr.add(i).cast::<__m256i>());
            let s = _mm256_loadu_si256(sptr.add(i).cast::<__m256i>());
            _mm256_storeu_si256(dptr.add(i).cast::<__m256i>(), _mm256_or_si256(d, s));
        }
        i += 8;
    }
    while i < n {
        // SAFETY: `i < n == dst.len() == src.len()`.
        unsafe {
            *dptr.add(i) |= *sptr.add(i);
        }
        i += 1;
    }
}

/// Count elements `w != needle` in `words`.
#[inline]
pub(super) fn bitmask_count_ne(words: &[u32], needle: u32) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if words.len() >= 8 && has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support on this CPU.
            return unsafe { bitmask_count_ne_avx2(words, needle) };
        }
    }
    bitmask_count_ne_scalar(words, needle)
}

#[inline]
pub(super) fn bitmask_count_ne_scalar(words: &[u32], needle: u32) -> usize {
    words.iter().filter(|&&w| w != needle).count()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn bitmask_count_ne_avx2(words: &[u32], needle: u32) -> usize {
    use std::arch::x86_64::{
        __m256i, _mm256_castsi256_ps, _mm256_cmpeq_epi32, _mm256_loadu_si256, _mm256_movemask_ps,
        _mm256_set1_epi32,
    };
    let n = words.len();
    let ptr = words.as_ptr();
    let vn = _mm256_set1_epi32(needle as i32);
    let mut count = 0usize;
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n == words.len()`.
        let packed = unsafe {
            let v0 = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
            let v1 = _mm256_loadu_si256(ptr.add(i + 8).cast::<__m256i>());
            let v2 = _mm256_loadu_si256(ptr.add(i + 16).cast::<__m256i>());
            let v3 = _mm256_loadu_si256(ptr.add(i + 24).cast::<__m256i>());
            let m0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v0, vn))) as u32;
            let m1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v1, vn))) as u32;
            let m2 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v2, vn))) as u32;
            let m3 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v3, vn))) as u32;
            m0 | (m1 << 8) | (m2 << 16) | (m3 << 24)
        };
        count += (!packed).count_ones() as usize;
        i += 32;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n == words.len()`.
        let m = unsafe {
            let v = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
            _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, vn))) as u32
        };
        count += ((!m) & 0xFF).count_ones() as usize;
        i += 8;
    }
    while i < n {
        // SAFETY: `i < n == words.len()`.
        let w = unsafe { *ptr.add(i) };
        if w != needle {
            count += 1;
        }
        i += 1;
    }
    count
}

/// Fast candidate check: returns `true` iff `bytes` contains `'<'` followed by
/// EOF, `b1`, or `'/'` followed by EOF or `b2_after_slash`.
#[inline]
pub(super) fn has_lt_followed_by_2(bytes: &[u8], b1: u8, b2_after_slash: u8) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() >= 32 && has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support on this CPU.
            return unsafe { has_lt_followed_by_2_avx2(bytes, b1, b2_after_slash) };
        }
    }
    has_lt_followed_by_2_scalar(bytes, b1, b2_after_slash)
}

#[inline]
pub(super) fn has_lt_followed_by_2_scalar(bytes: &[u8], b1: u8, b2_after_slash: u8) -> bool {
    let len = bytes.len();
    let mut i = 0usize;
    while i < len {
        if bytes[i] == b'<' {
            let next = i + 1;
            if next == len {
                return true;
            }
            let nb = bytes[next];
            if nb == b1 || (nb == b'/' && (next + 1 == len || bytes[next + 1] == b2_after_slash)) {
                return true;
            }
        }
        i += 1;
    }
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn has_lt_followed_by_2_avx2(bytes: &[u8], b1: u8, b2_after_slash: u8) -> bool {
    use std::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_or_si256,
        _mm256_set1_epi8,
    };
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let vlt = _mm256_set1_epi8(b'<' as i8);
    let mut i = 0usize;

    let check_mask = |base: usize, mut mask: u32| -> bool {
        while mask != 0 {
            let pos = base + mask.trailing_zeros() as usize;
            let next = pos + 1;
            if next == len {
                return true;
            }
            // SAFETY: `next < len`.
            let nb = unsafe { *ptr.add(next) };
            if nb == b1 {
                return true;
            }
            if nb == b'/' {
                if next + 1 == len {
                    return true;
                }
                // SAFETY: `next + 1 < len`.
                let b2 = unsafe { *ptr.add(next + 1) };
                if b2 == b2_after_slash {
                    return true;
                }
            }
            mask &= mask - 1;
        }
        false
    };

    while i + 64 <= len {
        // SAFETY: `i + 64 <= len`, so both 32-byte unaligned loads are in bounds.
        let (eq0, eq1) = unsafe {
            let v0 = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
            let v1 = _mm256_loadu_si256(ptr.add(i + 32).cast::<__m256i>());
            (_mm256_cmpeq_epi8(v0, vlt), _mm256_cmpeq_epi8(v1, vlt))
        };
        if _mm256_movemask_epi8(_mm256_or_si256(eq0, eq1)) != 0 {
            let m0 = _mm256_movemask_epi8(eq0) as u32;
            if m0 != 0 && check_mask(i, m0) {
                return true;
            }
            let m1 = _mm256_movemask_epi8(eq1) as u32;
            if m1 != 0 && check_mask(i + 32, m1) {
                return true;
            }
        }
        i += 64;
    }
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len`.
        let m = unsafe {
            let v = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
            _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vlt)) as u32
        };
        if m != 0 && check_mask(i, m) {
            return true;
        }
        i += 32;
    }
    has_lt_followed_by_2_scalar(&bytes[i..], b1, b2_after_slash)
}

/// Fast candidate check: returns `true` iff `bytes` contains `'<'` followed by
/// EOF, or `'/'` followed by EOF or `third`.
#[inline]
pub(super) fn has_lt_close_tag(bytes: &[u8], third: u8) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() >= 32 && has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support on this CPU.
            return unsafe { has_lt_close_tag_avx2(bytes, third) };
        }
    }
    has_lt_close_tag_scalar(bytes, third)
}

#[inline]
pub(super) fn has_lt_close_tag_scalar(bytes: &[u8], third: u8) -> bool {
    let len = bytes.len();
    let mut i = 0usize;
    while i < len {
        if bytes[i] == b'<' {
            let next = i + 1;
            if next == len || (bytes[next] == b'/' && (next + 1 == len || bytes[next + 1] == third))
            {
                return true;
            }
        }
        i += 1;
    }
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn has_lt_close_tag_avx2(bytes: &[u8], third: u8) -> bool {
    use std::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_or_si256,
        _mm256_set1_epi8,
    };
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let vlt = _mm256_set1_epi8(b'<' as i8);
    let mut i = 0usize;

    let check_mask = |base: usize, mut mask: u32| -> bool {
        while mask != 0 {
            let pos = base + mask.trailing_zeros() as usize;
            let next = pos + 1;
            if next == len {
                return true;
            }
            // SAFETY: `next < len`.
            let nb = unsafe { *ptr.add(next) };
            if nb == b'/' {
                if next + 1 == len {
                    return true;
                }
                // SAFETY: `next + 1 < len`.
                let b2 = unsafe { *ptr.add(next + 1) };
                if b2 == third {
                    return true;
                }
            }
            mask &= mask - 1;
        }
        false
    };

    while i + 64 <= len {
        // SAFETY: `i + 64 <= len`.
        let (eq0, eq1) = unsafe {
            let v0 = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
            let v1 = _mm256_loadu_si256(ptr.add(i + 32).cast::<__m256i>());
            (_mm256_cmpeq_epi8(v0, vlt), _mm256_cmpeq_epi8(v1, vlt))
        };
        if _mm256_movemask_epi8(_mm256_or_si256(eq0, eq1)) != 0 {
            let m0 = _mm256_movemask_epi8(eq0) as u32;
            if m0 != 0 && check_mask(i, m0) {
                return true;
            }
            let m1 = _mm256_movemask_epi8(eq1) as u32;
            if m1 != 0 && check_mask(i + 32, m1) {
                return true;
            }
        }
        i += 64;
    }
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len`.
        let m = unsafe {
            let v = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
            _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vlt)) as u32
        };
        if m != 0 && check_mask(i, m) {
            return true;
        }
        i += 32;
    }
    has_lt_close_tag_scalar(&bytes[i..], third)
}

/// Find the earliest index `pos` in `from..end` (where `end <= bytes.len()`)
/// with `bytes[pos] == b'<'` and either `next_byte` matching `bytes[pos + 1]`
/// (`Some(nb)` requires `pos + 1 < bytes.len() && bytes[pos + 1] == nb`), or
/// any `'<'` when `next_byte` is `None`.
#[inline]
pub(super) fn find_lt_with_next(
    bytes: &[u8],
    from: usize,
    end: usize,
    next_byte: Option<u8>,
) -> Option<usize> {
    debug_assert!(from <= end && end <= bytes.len());
    #[cfg(target_arch = "x86_64")]
    {
        if end.saturating_sub(from) >= 32 && has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support on this CPU.
            return unsafe { find_lt_with_next_avx2(bytes, from, end, next_byte) };
        }
    }
    find_lt_with_next_scalar(bytes, from, end, next_byte)
}

#[inline]
pub(super) fn find_lt_with_next_scalar(
    bytes: &[u8],
    mut i: usize,
    end: usize,
    next_byte: Option<u8>,
) -> Option<usize> {
    let total = bytes.len();
    match next_byte {
        Some(nb) => {
            while i < end {
                if bytes[i] == b'<' && i + 1 < total && bytes[i + 1] == nb {
                    return Some(i);
                }
                i += 1;
            }
        }
        None => {
            while i < end {
                if bytes[i] == b'<' {
                    return Some(i);
                }
                i += 1;
            }
        }
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_lt_with_next_avx2(
    bytes: &[u8],
    mut i: usize,
    end: usize,
    next_byte: Option<u8>,
) -> Option<usize> {
    use std::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_or_si256,
        _mm256_set1_epi8,
    };
    let total = bytes.len();
    let ptr = bytes.as_ptr();
    let vlt = _mm256_set1_epi8(b'<' as i8);

    let check_mask = |base: usize, mut mask: u32| -> Option<usize> {
        while mask != 0 {
            let pos = base + mask.trailing_zeros() as usize;
            match next_byte {
                Some(nb) => {
                    if pos + 1 < total {
                        // SAFETY: `pos + 1 < total == bytes.len()`.
                        let b1 = unsafe { *ptr.add(pos + 1) };
                        if b1 == nb {
                            return Some(pos);
                        }
                    }
                }
                None => return Some(pos),
            }
            mask &= mask - 1;
        }
        None
    };

    while i + 64 <= end {
        // SAFETY: `i + 64 <= end <= bytes.len()`.
        let (eq0, eq1) = unsafe {
            let v0 = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
            let v1 = _mm256_loadu_si256(ptr.add(i + 32).cast::<__m256i>());
            (_mm256_cmpeq_epi8(v0, vlt), _mm256_cmpeq_epi8(v1, vlt))
        };
        if _mm256_movemask_epi8(_mm256_or_si256(eq0, eq1)) != 0 {
            let m0 = _mm256_movemask_epi8(eq0) as u32;
            if m0 != 0 {
                if let Some(pos) = check_mask(i, m0) {
                    return Some(pos);
                }
            }
            let m1 = _mm256_movemask_epi8(eq1) as u32;
            if m1 != 0 {
                if let Some(pos) = check_mask(i + 32, m1) {
                    return Some(pos);
                }
            }
        }
        i += 64;
    }
    while i + 32 <= end {
        // SAFETY: `i + 32 <= end <= bytes.len()`.
        let m = unsafe {
            let v = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
            _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vlt)) as u32
        };
        if m != 0 {
            if let Some(pos) = check_mask(i, m) {
                return Some(pos);
            }
        }
        i += 32;
    }
    find_lt_with_next_scalar(bytes, i, end, next_byte)
}

/// Find the earliest index `pos` in `from..end` (where `end <= bytes.len()`)
/// with `bytes[pos] == b'<'` whose next byte satisfies the 256-bit `second_mask`
/// (or any `'<'` when `has_len1` is true).
#[inline]
pub(super) fn find_lt_with_mask(
    bytes: &[u8],
    from: usize,
    end: usize,
    second_mask: &[u64; 4],
    has_len1: bool,
) -> Option<usize> {
    debug_assert!(from <= end && end <= bytes.len());
    if has_len1 {
        return find_lt_with_next(bytes, from, end, None);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if end.saturating_sub(from) >= 32 && has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support on this CPU.
            return unsafe { find_lt_with_mask_avx2(bytes, from, end, second_mask) };
        }
    }
    find_lt_with_mask_scalar(bytes, from, end, second_mask)
}

#[inline]
pub(super) fn find_lt_with_mask_scalar(
    bytes: &[u8],
    mut i: usize,
    end: usize,
    second_mask: &[u64; 4],
) -> Option<usize> {
    let total = bytes.len();
    while i < end {
        if bytes[i] == b'<' {
            let next = i + 1;
            if next >= total {
                return None;
            }
            let b1 = bytes[next];
            if (second_mask[(b1 >> 6) as usize] & (1u64 << (b1 & 63))) != 0 {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_lt_with_mask_avx2(
    bytes: &[u8],
    mut i: usize,
    end: usize,
    second_mask: &[u64; 4],
) -> Option<usize> {
    use std::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_or_si256,
        _mm256_set1_epi8,
    };
    let total = bytes.len();
    let ptr = bytes.as_ptr();
    let vlt = _mm256_set1_epi8(b'<' as i8);

    let check_mask = |base: usize, mut mask: u32| -> Option<usize> {
        while mask != 0 {
            let pos = base + mask.trailing_zeros() as usize;
            let next = pos + 1;
            if next >= total {
                return None;
            }
            // SAFETY: `next < total == bytes.len()`.
            let b1 = unsafe { *ptr.add(next) };
            if (second_mask[(b1 >> 6) as usize] & (1u64 << (b1 & 63))) != 0 {
                return Some(pos);
            }
            mask &= mask - 1;
        }
        None
    };

    while i + 64 <= end {
        // SAFETY: `i + 64 <= end <= bytes.len()`.
        let (eq0, eq1) = unsafe {
            let v0 = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
            let v1 = _mm256_loadu_si256(ptr.add(i + 32).cast::<__m256i>());
            (_mm256_cmpeq_epi8(v0, vlt), _mm256_cmpeq_epi8(v1, vlt))
        };
        if _mm256_movemask_epi8(_mm256_or_si256(eq0, eq1)) != 0 {
            let m0 = _mm256_movemask_epi8(eq0) as u32;
            if m0 != 0 {
                if let Some(pos) = check_mask(i, m0) {
                    return Some(pos);
                }
            }
            let m1 = _mm256_movemask_epi8(eq1) as u32;
            if m1 != 0 {
                if let Some(pos) = check_mask(i + 32, m1) {
                    return Some(pos);
                }
            }
        }
        i += 64;
    }
    while i + 32 <= end {
        // SAFETY: `i + 32 <= end <= bytes.len()`.
        let m = unsafe {
            let v = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
            _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vlt)) as u32
        };
        if m != 0 {
            if let Some(pos) = check_mask(i, m) {
                return Some(pos);
            }
        }
        i += 32;
    }
    find_lt_with_mask_scalar(bytes, i, end, second_mask)
}

#[inline(always)]
pub(super) fn json_byte_extra_len(b: u8) -> usize {
    if b < 0x20 {
        match b {
            b'\x08' | b'\t' | b'\n' | b'\x0c' | b'\r' => 1,
            _ => 5,
        }
    } else if b == b'"' || b == b'\\' {
        1
    } else {
        0
    }
}

/// Append `piece` as an escaped JSON string body into `out` using AVX2 when
/// available, or 8-byte SWAR fallback.
#[inline]
pub(super) fn push_escaped_json_string_body(piece: &str, out: &mut String) {
    #[cfg(target_arch = "x86_64")]
    {
        if piece.len() >= 32 && has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support on this CPU.
            unsafe {
                push_escaped_json_string_body_avx2(piece, out);
            }
            return;
        }
    }
    push_escaped_json_string_body_swar(piece, out);
}

#[inline]
pub(super) fn push_escaped_json_string_body_swar(piece: &str, out: &mut String) {
    let bytes = piece.as_bytes();
    let len = bytes.len();
    let mut run_start = 0usize;
    let mut i = 0usize;
    while i + 8 <= len {
        let w = u64::from_le_bytes(bytes[i..i + 8].try_into().expect("8 bytes"));
        let mask = super::fast_scan::word_json_escape_mask(w);
        if mask == 0 {
            i += 8;
            continue;
        }
        let hit = i + ((mask.trailing_zeros() as usize) >> 3);
        if run_start < hit {
            out.push_str(&piece[run_start..hit]);
        }
        super::fast_scan::push_escaped_byte(bytes[hit], out);
        run_start = hit + 1;
        i = run_start;
    }
    while i < len {
        let b = bytes[i];
        if b < 0x20 || b == b'"' || b == b'\\' {
            if run_start < i {
                out.push_str(&piece[run_start..i]);
            }
            super::fast_scan::push_escaped_byte(b, out);
            run_start = i + 1;
        }
        i += 1;
    }
    if run_start < len {
        out.push_str(&piece[run_start..]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn push_escaped_json_string_body_avx2(piece: &str, out: &mut String) {
    use std::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_min_epu8, _mm256_movemask_epi8,
        _mm256_or_si256, _mm256_set1_epi8,
    };
    let bytes = piece.as_bytes();
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let v1f = _mm256_set1_epi8(0x1f);
    let vq = _mm256_set1_epi8(b'"' as i8);
    let vbs = _mm256_set1_epi8(b'\\' as i8);
    let mut run_start = 0usize;
    let mut i = 0usize;

    let mut flush_mask = |base: usize, mut mask: u32, run_start: &mut usize| {
        while mask != 0 {
            let hit = base + mask.trailing_zeros() as usize;
            if *run_start < hit {
                out.push_str(&piece[*run_start..hit]);
            }
            // SAFETY: `hit < len == bytes.len()`.
            let b = unsafe { *ptr.add(hit) };
            super::fast_scan::push_escaped_byte(b, out);
            *run_start = hit + 1;
            mask &= mask - 1;
        }
    };

    while i + 64 <= len {
        // SAFETY: `i + 64 <= len`.
        let (e0, e1) = unsafe {
            let v0 = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
            let v1 = _mm256_loadu_si256(ptr.add(i + 32).cast::<__m256i>());
            let e0 = _mm256_or_si256(
                _mm256_or_si256(
                    _mm256_cmpeq_epi8(_mm256_min_epu8(v0, v1f), v0),
                    _mm256_cmpeq_epi8(v0, vq),
                ),
                _mm256_cmpeq_epi8(v0, vbs),
            );
            let e1 = _mm256_or_si256(
                _mm256_or_si256(
                    _mm256_cmpeq_epi8(_mm256_min_epu8(v1, v1f), v1),
                    _mm256_cmpeq_epi8(v1, vq),
                ),
                _mm256_cmpeq_epi8(v1, vbs),
            );
            (e0, e1)
        };
        if _mm256_movemask_epi8(_mm256_or_si256(e0, e1)) != 0 {
            let m0 = _mm256_movemask_epi8(e0) as u32;
            if m0 != 0 {
                flush_mask(i, m0, &mut run_start);
            }
            let m1 = _mm256_movemask_epi8(e1) as u32;
            if m1 != 0 {
                flush_mask(i + 32, m1, &mut run_start);
            }
        }
        i += 64;
    }
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len`.
        let m = unsafe {
            let v = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
            let e = _mm256_or_si256(
                _mm256_or_si256(
                    _mm256_cmpeq_epi8(_mm256_min_epu8(v, v1f), v),
                    _mm256_cmpeq_epi8(v, vq),
                ),
                _mm256_cmpeq_epi8(v, vbs),
            );
            _mm256_movemask_epi8(e) as u32
        };
        if m != 0 {
            flush_mask(i, m, &mut run_start);
        }
        i += 32;
    }
    while i + 8 <= len {
        let w = u64::from_le_bytes(bytes[i..i + 8].try_into().expect("8 bytes"));
        let mask = super::fast_scan::word_json_escape_mask(w);
        if mask == 0 {
            i += 8;
            continue;
        }
        let hit = i + ((mask.trailing_zeros() as usize) >> 3);
        if run_start < hit {
            out.push_str(&piece[run_start..hit]);
        }
        super::fast_scan::push_escaped_byte(bytes[hit], out);
        run_start = hit + 1;
        i = run_start;
    }
    while i < len {
        let b = bytes[i];
        if b < 0x20 || b == b'"' || b == b'\\' {
            if run_start < i {
                out.push_str(&piece[run_start..i]);
            }
            super::fast_scan::push_escaped_byte(b, out);
            run_start = i + 1;
        }
        i += 1;
    }
    if run_start < len {
        out.push_str(&piece[run_start..]);
    }
}

/// Extra bytes needed to JSON-escape `bytes` (without outer quotes).
#[inline]
pub(super) fn json_string_body_extra_len(bytes: &[u8]) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() >= 32 && has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support on this CPU.
            return unsafe { json_string_body_extra_len_avx2(bytes) };
        }
    }
    json_string_body_extra_len_swar(bytes)
}

#[inline]
pub(super) fn json_string_body_extra_len_swar(bytes: &[u8]) -> usize {
    let mut extra = 0usize;
    let (chunks, rem) = bytes.as_chunks::<8>();
    for chunk in chunks {
        let w = u64::from_le_bytes(*chunk);
        if super::fast_scan::word_json_escape_mask(w) != 0 {
            for &b in chunk {
                extra += json_byte_extra_len(b);
            }
        }
    }
    for &b in rem {
        extra += json_byte_extra_len(b);
    }
    extra
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn json_string_body_extra_len_avx2(bytes: &[u8]) -> usize {
    use std::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_min_epu8, _mm256_movemask_epi8,
        _mm256_or_si256, _mm256_set1_epi8,
    };
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let v1f = _mm256_set1_epi8(0x1f);
    let vq = _mm256_set1_epi8(b'"' as i8);
    let vbs = _mm256_set1_epi8(b'\\' as i8);
    let mut extra = 0usize;
    let mut i = 0usize;

    let tally = |base: usize, mut mask: u32, acc: &mut usize| {
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            // SAFETY: `base + lane < len`.
            let b = unsafe { *ptr.add(base + lane) };
            *acc += json_byte_extra_len(b);
            mask &= mask - 1;
        }
    };

    while i + 64 <= len {
        // SAFETY: `i + 64 <= len`.
        let (e0, e1) = unsafe {
            let v0 = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
            let v1 = _mm256_loadu_si256(ptr.add(i + 32).cast::<__m256i>());
            let e0 = _mm256_or_si256(
                _mm256_or_si256(
                    _mm256_cmpeq_epi8(_mm256_min_epu8(v0, v1f), v0),
                    _mm256_cmpeq_epi8(v0, vq),
                ),
                _mm256_cmpeq_epi8(v0, vbs),
            );
            let e1 = _mm256_or_si256(
                _mm256_or_si256(
                    _mm256_cmpeq_epi8(_mm256_min_epu8(v1, v1f), v1),
                    _mm256_cmpeq_epi8(v1, vq),
                ),
                _mm256_cmpeq_epi8(v1, vbs),
            );
            (e0, e1)
        };
        if _mm256_movemask_epi8(_mm256_or_si256(e0, e1)) != 0 {
            let m0 = _mm256_movemask_epi8(e0) as u32;
            if m0 != 0 {
                tally(i, m0, &mut extra);
            }
            let m1 = _mm256_movemask_epi8(e1) as u32;
            if m1 != 0 {
                tally(i + 32, m1, &mut extra);
            }
        }
        i += 64;
    }
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len`.
        let m = unsafe {
            let v = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
            let e = _mm256_or_si256(
                _mm256_or_si256(
                    _mm256_cmpeq_epi8(_mm256_min_epu8(v, v1f), v),
                    _mm256_cmpeq_epi8(v, vq),
                ),
                _mm256_cmpeq_epi8(v, vbs),
            );
            _mm256_movemask_epi8(e) as u32
        };
        if m != 0 {
            tally(i, m, &mut extra);
        }
        i += 32;
    }
    extra + json_string_body_extra_len_swar(&bytes[i..])
}

/// Single-pass ASCII validation + exact JSON-escape extra byte count.
/// Returns `None` if `bytes` contains any byte `>= 0x80`.
#[inline]
pub(super) fn ascii_json_body_extra_len(bytes: &[u8]) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() >= 32 && has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support on this CPU.
            return unsafe { ascii_json_body_extra_len_avx2(bytes) };
        }
    }
    ascii_json_body_extra_len_swar(bytes)
}

#[inline]
pub(super) fn ascii_json_body_extra_len_swar(bytes: &[u8]) -> Option<usize> {
    let mut extra = 0usize;
    let (chunks, rem) = bytes.as_chunks::<8>();
    for chunk in chunks {
        let w = u64::from_le_bytes(*chunk);
        if (w & 0x8080_8080_8080_8080) != 0 {
            return None;
        }
        if super::fast_scan::word_json_escape_mask(w) != 0 {
            for &b in chunk {
                extra += json_byte_extra_len(b);
            }
        }
    }
    for &b in rem {
        if b >= 0x80 {
            return None;
        }
        extra += json_byte_extra_len(b);
    }
    Some(extra)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn ascii_json_body_extra_len_avx2(bytes: &[u8]) -> Option<usize> {
    use std::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_min_epu8, _mm256_movemask_epi8,
        _mm256_or_si256, _mm256_set1_epi8,
    };
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let v1f = _mm256_set1_epi8(0x1f);
    let vq = _mm256_set1_epi8(b'"' as i8);
    let vbs = _mm256_set1_epi8(b'\\' as i8);
    let mut extra = 0usize;
    let mut i = 0usize;

    let tally = |base: usize, mut mask: u32, acc: &mut usize| {
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            // SAFETY: `base + lane < len`.
            let b = unsafe { *ptr.add(base + lane) };
            *acc += json_byte_extra_len(b);
            mask &= mask - 1;
        }
    };

    while i + 64 <= len {
        // SAFETY: `i + 64 <= len`.
        let (v0, v1) = unsafe {
            (
                _mm256_loadu_si256(ptr.add(i).cast::<__m256i>()),
                _mm256_loadu_si256(ptr.add(i + 32).cast::<__m256i>()),
            )
        };
        if _mm256_movemask_epi8(_mm256_or_si256(v0, v1)) != 0 {
            return None;
        }
        let e0 = _mm256_or_si256(
            _mm256_or_si256(
                _mm256_cmpeq_epi8(_mm256_min_epu8(v0, v1f), v0),
                _mm256_cmpeq_epi8(v0, vq),
            ),
            _mm256_cmpeq_epi8(v0, vbs),
        );
        let e1 = _mm256_or_si256(
            _mm256_or_si256(
                _mm256_cmpeq_epi8(_mm256_min_epu8(v1, v1f), v1),
                _mm256_cmpeq_epi8(v1, vq),
            ),
            _mm256_cmpeq_epi8(v1, vbs),
        );
        if _mm256_movemask_epi8(_mm256_or_si256(e0, e1)) != 0 {
            let m0 = _mm256_movemask_epi8(e0) as u32;
            if m0 != 0 {
                tally(i, m0, &mut extra);
            }
            let m1 = _mm256_movemask_epi8(e1) as u32;
            if m1 != 0 {
                tally(i + 32, m1, &mut extra);
            }
        }
        i += 64;
    }
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len`.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i).cast::<__m256i>()) };
        if _mm256_movemask_epi8(v) != 0 {
            return None;
        }
        let e = _mm256_or_si256(
            _mm256_or_si256(
                _mm256_cmpeq_epi8(_mm256_min_epu8(v, v1f), v),
                _mm256_cmpeq_epi8(v, vq),
            ),
            _mm256_cmpeq_epi8(v, vbs),
        );
        let m = _mm256_movemask_epi8(e) as u32;
        if m != 0 {
            tally(i, m, &mut extra);
        }
        i += 32;
    }
    Some(extra + ascii_json_body_extra_len_swar(&bytes[i..])?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitmask_simd_matches_scalar_across_all_lengths_and_patterns() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_u32 = || -> u32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u32
        };
        let mut lengths: Vec<usize> = (0..=135).collect();
        lengths.push(4040);
        for len in lengths {
            let mut a: Vec<u32> = (0..len).map(|_| next_u32()).collect();
            let b: Vec<u32> = (0..len).map(|_| next_u32()).collect();
            let mut a_scalar = a.clone();
            bitmask_and_in_place(&mut a, &b);
            bitmask_and_in_place_scalar(&mut a_scalar, &b);
            assert_eq!(a, a_scalar, "bitmask_and_in_place mismatch len={len}");

            let mut c: Vec<u32> = (0..len).map(|_| next_u32()).collect();
            let mut c_scalar = c.clone();
            bitmask_or_in_place(&mut c, &b);
            bitmask_or_in_place_scalar(&mut c_scalar, &b);
            assert_eq!(c, c_scalar, "bitmask_or_in_place mismatch len={len}");

            // Sparse + dense needle counts (`0` and `u32::MAX` and arbitrary)
            let mut w = vec![u32::MAX; len];
            for i in (0..len).step_by(7) {
                w[i] = 0;
            }
            if len > 0 {
                w[len - 1] = 0xDEAD_BEEF;
            }
            for needle in [0u32, u32::MAX, 0xDEAD_BEEF, 0x1234_5678] {
                assert_eq!(
                    bitmask_count_ne(&w, needle),
                    bitmask_count_ne_scalar(&w, needle),
                    "bitmask_count_ne mismatch len={len} needle={needle:#x}"
                );
            }
        }
    }

    #[test]
    fn lt_tag_and_marker_scanners_match_scalar_across_all_offsets_and_boundaries() {
        for len in [
            0usize, 1, 2, 15, 16, 31, 32, 33, 63, 64, 65, 95, 96, 127, 128, 133,
        ] {
            // Clean background containing frequent benign `<` (`<a`, `</b`, `<x`)
            let mut base = vec![b'a'; len];
            for i in (0..len).step_by(9) {
                base[i] = b'<';
                if i + 2 < len {
                    base[i + 1] = b'/';
                    base[i + 2] = b'z';
                }
            }
            assert_eq!(
                has_lt_followed_by_2(&base, 0xEF, 0xEF),
                has_lt_followed_by_2_scalar(&base, 0xEF, 0xEF),
                "base dsml len={len}"
            );
            assert_eq!(
                has_lt_close_tag(&base, b'p'),
                has_lt_close_tag_scalar(&base, b'p'),
                "base close len={len}"
            );

            // Inject every candidate trigger at every byte offset
            for pos in 0..len {
                for pat in [
                    &b"<"[..],
                    &b"</"[..],
                    &[b'<', 0xEF][..],
                    &[b'<', b'/', 0xEF][..],
                    &b"<t"[..],
                    &b"</t"[..],
                    &b"</p"[..],
                    &b"<x"[..],
                ] {
                    let mut buf = base.clone();
                    let n = pat.len().min(len - pos);
                    buf[pos..pos + n].copy_from_slice(&pat[..n]);
                    assert_eq!(
                        has_lt_followed_by_2(&buf, 0xEF, 0xEF),
                        has_lt_followed_by_2_scalar(&buf, 0xEF, 0xEF),
                        "dsml len={len} pos={pos} pat={pat:?}"
                    );
                    assert_eq!(
                        has_lt_followed_by_2(&buf, b't', b't'),
                        has_lt_followed_by_2_scalar(&buf, b't', b't'),
                        "qwen len={len} pos={pos} pat={pat:?}"
                    );
                    assert_eq!(
                        has_lt_close_tag(&buf, b'p'),
                        has_lt_close_tag_scalar(&buf, b'p'),
                        "close len={len} pos={pos} pat={pat:?}"
                    );

                    let mut mask = [0u64; 4];
                    for &b1 in &[0xEFu8, b'/', b't'] {
                        mask[(b1 >> 6) as usize] |= 1u64 << (b1 & 63);
                    }
                    for &end in &[len, len.saturating_sub(1), pos.saturating_add(1).min(len)] {
                        for &from in &[0usize, pos.min(end), 1.min(end)] {
                            for nb in [None, Some(0xEFu8), Some(b'/'), Some(b't')] {
                                assert_eq!(
                                    find_lt_with_next(&buf, from, end, nb),
                                    find_lt_with_next_scalar(&buf, from, end, nb),
                                    "find_lt_with_next len={len} pos={pos} from={from} end={end} nb={nb:?}"
                                );
                            }
                            assert_eq!(
                                find_lt_with_mask(&buf, from, end, &mask, false),
                                find_lt_with_mask_scalar(&buf, from, end, &mask),
                                "find_lt_with_mask len={len} pos={pos} from={from} end={end}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn json_escape_and_ascii_simd_match_swar_and_serde_across_all_boundaries() {
        let mut samples: Vec<String> = Vec::new();
        // Lengths spanning 0..=135 with clean, sparse, dense, and multi-byte UTF-8 payloads
        for len in [
            0usize, 1, 7, 8, 15, 31, 32, 33, 63, 64, 65, 95, 96, 127, 128, 135,
        ] {
            samples.push("a".repeat(len));
            let mut s = "x".repeat(len);
            if len > 0 {
                let mut bytes = s.into_bytes();
                for i in (0..len).step_by(5) {
                    bytes[i] = match i % 4 {
                        0 => b'"',
                        1 => b'\\',
                        2 => b'\n',
                        _ => 0x01,
                    };
                }
                s = String::from_utf8(bytes).unwrap();
            }
            samples.push(s);
        }
        // Every ASCII byte 0..=127 placed at every offset 0..=64 inside a 96-byte string
        for offset in 0..=64 {
            let mut s = "z".repeat(offset);
            for b in 0u8..=127 {
                s.push(b as char);
            }
            s.push_str(&"q".repeat(33));
            samples.push(s);
        }
        // Non-ASCII UTF-8 bytes placed at every offset across 32B and 64B lanes
        for offset in [0usize, 1, 15, 30, 31, 32, 33, 62, 63, 64, 65, 95, 96] {
            let mut s = "a".repeat(offset);
            s.push_str("é\"\\🚀\t\x07日本語");
            s.push_str(&"b".repeat(40));
            samples.push(s);
        }
        for s in &samples {
            let expected = serde_json::to_string(s).unwrap();
            let expected_body = &expected[1..expected.len() - 1];

            let mut out_simd = String::new();
            let mut out_swar = String::new();
            push_escaped_json_string_body(s, &mut out_simd);
            push_escaped_json_string_body_swar(s, &mut out_swar);
            assert_eq!(out_simd, expected_body);
            assert_eq!(out_swar, expected_body);

            let extra_simd = json_string_body_extra_len(s.as_bytes());
            let extra_swar = json_string_body_extra_len_swar(s.as_bytes());
            assert_eq!(s.len() + extra_simd, expected_body.len());
            assert_eq!(extra_simd, extra_swar);

            let ascii_simd = ascii_json_body_extra_len(s.as_bytes());
            let ascii_swar = ascii_json_body_extra_len_swar(s.as_bytes());
            assert_eq!(ascii_simd, ascii_swar);
            if s.is_ascii() {
                assert_eq!(ascii_simd.map(|e| s.len() + e), Some(expected_body.len()));
            } else {
                assert_eq!(ascii_simd, None);
            }
        }
    }
}
