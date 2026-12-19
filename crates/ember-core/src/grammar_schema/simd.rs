//! Zen-3-safe runtime-dispatched x86_64 SIMD scanners and SHA-256 acceleration
//! for [`super`] (`grammar_schema`).
//!
//! Every SIMD path is runtime-gated via `is_x86_feature_detected!` cached in an
//! [`AtomicU8`], uses only Zen-3-safe ISAs (SSE2, AVX2, BMI1, BMI2 — zero
//! AVX-512), and delegates to portable SWAR/scalar fallbacks on non-x86 or
//! pre-AVX2 CPUs. On CPUs with hardware `SHA-NI` (e.g., AMD Zen 3, Intel Ice
//! Lake+), [`FastSha256`] delegates directly to `sha2::Sha256`'s hardware
//! backend; on AVX2+BMI1+BMI2 CPUs without `SHA-NI` (e.g., Intel Skylake /
//! Cascade Lake), it uses an interleaved 2-block AVX2+BMI2 compressor directly
//! over the 2 KiB streaming buffer.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
#[cfg(target_arch = "x86_64")]
use std::sync::atomic::{AtomicU8, Ordering};

use sha2::{Digest, Sha256};

#[cfg(target_arch = "x86_64")]
const FEAT_INIT: u8 = 1 << 0;
#[cfg(target_arch = "x86_64")]
const FEAT_AVX2: u8 = 1 << 1;
#[cfg(target_arch = "x86_64")]
const FEAT_BMI12: u8 = 1 << 2;
#[cfg(target_arch = "x86_64")]
const FEAT_SHA_NI: u8 = 1 << 3;

#[cfg(target_arch = "x86_64")]
static CPU_FEATURES: AtomicU8 = AtomicU8::new(0);

#[cfg(target_arch = "x86_64")]
#[cold]
fn detect_cpu_features() -> u8 {
    let mut flags = FEAT_INIT;
    if std::arch::is_x86_feature_detected!("avx2") {
        flags |= FEAT_AVX2;
    }
    if std::arch::is_x86_feature_detected!("bmi1") && std::arch::is_x86_feature_detected!("bmi2") {
        flags |= FEAT_BMI12;
    }
    if std::arch::is_x86_feature_detected!("sha")
        && std::arch::is_x86_feature_detected!("sse4.1")
        && std::arch::is_x86_feature_detected!("ssse3")
    {
        flags |= FEAT_SHA_NI;
    }
    CPU_FEATURES.store(flags, Ordering::Relaxed);
    flags
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn cpu_features() -> u8 {
    let f = CPU_FEATURES.load(Ordering::Relaxed);
    if f != 0 {
        f
    } else {
        detect_cpu_features()
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) fn has_avx2() -> bool {
    (cpu_features() & FEAT_AVX2) != 0
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
#[allow(dead_code)]
pub(super) fn has_avx2() -> bool {
    false
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn use_avx2_bmi2_sha256() -> bool {
    let f = cpu_features();
    (f & (FEAT_AVX2 | FEAT_BMI12)) == (FEAT_AVX2 | FEAT_BMI12) && (f & FEAT_SHA_NI) == 0
}

/// Portable 8-byte SWAR scan returning the index of the first byte in `bytes`
/// that requires JSON string escaping (`< 0x20`, `'"'`, or `'\\'`), or `None`
/// when the entire slice can be emitted verbatim inside quotes.
#[inline]
pub(super) fn first_json_escape_byte_swar(bytes: &[u8]) -> Option<usize> {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const CTRL: u64 = 0x2020_2020_2020_2020;
    const QUOTE: u64 = LO * (b'"' as u64);
    const SLASH: u64 = LO * (b'\\' as u64);

    let mut i = 0usize;
    let chunks = bytes.chunks_exact(8);
    let rem = chunks.remainder();
    for chunk in chunks {
        let word = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        let has_ctrl = word.wrapping_sub(CTRL) & !word & HI;
        let q = word ^ QUOTE;
        let has_quote = q.wrapping_sub(LO) & !q & HI;
        let s = word ^ SLASH;
        let has_slash = s.wrapping_sub(LO) & !s & HI;
        let hit = has_ctrl | has_quote | has_slash;
        if hit != 0 {
            return Some(i + ((hit.trailing_zeros() as usize) >> 3));
        }
        i += 8;
    }
    for &b in rem {
        if b < 0x20 || b == b'"' || b == b'\\' {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn first_json_escape_byte_avx2(bytes: &[u8]) -> Option<usize> {
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let v_ctrl = _mm256_set1_epi8(0x1f);
    let v_quote = _mm256_set1_epi8(b'"' as i8);
    let v_slash = _mm256_set1_epi8(b'\\' as i8);

    let mut i = 0usize;
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len`, so reading 32 unaligned bytes from `ptr.add(i)` is in bounds.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        // Unsigned `b <= 0x1f` iff `min_epu8(b, 0x1f) == b`, exact for all `0x00..=0xff`.
        let is_ctrl = _mm256_cmpeq_epi8(_mm256_min_epu8(v, v_ctrl), v);
        let is_quote = _mm256_cmpeq_epi8(v, v_quote);
        let is_slash = _mm256_cmpeq_epi8(v, v_slash);
        let hit = _mm256_or_si256(_mm256_or_si256(is_ctrl, is_quote), is_slash);
        let mask = _mm256_movemask_epi8(hit) as u32;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 32;
    }
    first_json_escape_byte_swar(&bytes[i..]).map(|off| i + off)
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn first_json_escape_byte_sse2(bytes: &[u8]) -> Option<usize> {
    // SAFETY: SSE2 is architecturally guaranteed on all x86_64 targets;
    // `bytes.len() >= 16` is checked by the caller before entering the 16B load.
    unsafe {
        let len = bytes.len();
        let ptr = bytes.as_ptr();
        let v_ctrl = _mm_set1_epi8(0x1f);
        let v_quote = _mm_set1_epi8(b'"' as i8);
        let v_slash = _mm_set1_epi8(b'\\' as i8);
        let mut i = 0usize;
        while i + 16 <= len {
            let v = _mm_loadu_si128(ptr.add(i) as *const __m128i);
            let is_ctrl = _mm_cmpeq_epi8(_mm_min_epu8(v, v_ctrl), v);
            let is_quote = _mm_cmpeq_epi8(v, v_quote);
            let is_slash = _mm_cmpeq_epi8(v, v_slash);
            let hit = _mm_or_si128(_mm_or_si128(is_ctrl, is_quote), is_slash);
            let mask = _mm_movemask_epi8(hit) as u32;
            if mask != 0 {
                return Some(i + mask.trailing_zeros() as usize);
            }
            i += 16;
        }
        first_json_escape_byte_swar(&bytes[i..]).map(|off| i + off)
    }
}

/// Returns the index of the first byte in `bytes` requiring JSON escaping
/// (`< 0x20`, `'"'`, or `'\\'`), using runtime-dispatched AVX2 (32B), SSE2
/// (16B), or portable 8-byte SWAR.
#[inline]
pub(super) fn first_json_escape_byte(bytes: &[u8]) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() >= 32 && has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support at runtime.
            return unsafe { first_json_escape_byte_avx2(bytes) };
        }
        if bytes.len() >= 16 {
            return first_json_escape_byte_sse2(bytes);
        }
    }
    first_json_escape_byte_swar(bytes)
}

/// Portable 8-byte SWAR scan from `i` (inside an already-opened JSON string)
/// to the byte immediately following the closing `'"'`.
#[inline]
pub(super) fn skip_json_string_body_swar(bytes: &[u8], mut i: usize) -> Option<usize> {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const QUOTE: u64 = LO * (b'"' as u64);
    const SLASH: u64 = LO * (b'\\' as u64);

    let len = bytes.len();
    loop {
        if i >= len {
            return None;
        }
        let chunks = bytes[i..].chunks_exact(8);
        for chunk in chunks {
            let word = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            let q = word ^ QUOTE;
            let has_quote = q.wrapping_sub(LO) & !q & HI;
            let s = word ^ SLASH;
            let has_slash = s.wrapping_sub(LO) & !s & HI;
            let hit = has_quote | has_slash;
            if hit != 0 {
                i += (hit.trailing_zeros() as usize) >> 3;
                break;
            }
            i += 8;
        }
        let &b = bytes.get(i)?;
        match b {
            b'"' => return Some(i + 1),
            b'\\' => i = i.checked_add(2)?,
            _ => i += 1,
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn skip_json_string_body_avx2(bytes: &[u8], mut i: usize) -> Option<usize> {
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let v_quote = _mm256_set1_epi8(b'"' as i8);
    let v_slash = _mm256_set1_epi8(b'\\' as i8);

    // Fast-path the first 32 bytes: resolves >95% of short JSON schema strings
    // (`"string"`, `"object"`, `"eq"`, property names) in a single 32B load
    // without touching a 128B unrolled loop.
    if i + 32 <= len {
        // SAFETY: `i + 32 <= len`, so reading 32 unaligned bytes from `ptr.add(i)` is in bounds.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let h = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_quote), _mm256_cmpeq_epi8(v, v_slash));
        let mask = _mm256_movemask_epi8(h) as u32;
        if mask != 0 {
            i += mask.trailing_zeros() as usize;
            // SAFETY: `i < len` because the set bit lies inside `[i, i + 32)`.
            let hit = unsafe { *ptr.add(i) };
            if hit == b'"' {
                return Some(i + 1);
            }
            i = i.checked_add(2)?;
        } else {
            i += 32;
        }
    }

    if i >= len {
        return None;
    }
    // Unrolled 128B/iter scan across long prose strings (e.g. multi-KB chat messages).
    while i + 128 <= len {
        // SAFETY: `i + 128 <= len`, so all four 32-byte unaligned loads are in bounds.
        let (v0, v1, v2, v3) = unsafe {
            (
                _mm256_loadu_si256(ptr.add(i) as *const __m256i),
                _mm256_loadu_si256(ptr.add(i + 32) as *const __m256i),
                _mm256_loadu_si256(ptr.add(i + 64) as *const __m256i),
                _mm256_loadu_si256(ptr.add(i + 96) as *const __m256i),
            )
        };
        let h0 = _mm256_or_si256(
            _mm256_cmpeq_epi8(v0, v_quote),
            _mm256_cmpeq_epi8(v0, v_slash),
        );
        let h1 = _mm256_or_si256(
            _mm256_cmpeq_epi8(v1, v_quote),
            _mm256_cmpeq_epi8(v1, v_slash),
        );
        let h2 = _mm256_or_si256(
            _mm256_cmpeq_epi8(v2, v_quote),
            _mm256_cmpeq_epi8(v2, v_slash),
        );
        let h3 = _mm256_or_si256(
            _mm256_cmpeq_epi8(v3, v_quote),
            _mm256_cmpeq_epi8(v3, v_slash),
        );
        let combined = _mm256_or_si256(_mm256_or_si256(h0, h1), _mm256_or_si256(h2, h3));
        if _mm256_movemask_epi8(combined) == 0 {
            i += 128;
            continue;
        }
        let m0 = _mm256_movemask_epi8(h0) as u32;
        if m0 != 0 {
            i += m0.trailing_zeros() as usize;
        } else {
            let m1 = _mm256_movemask_epi8(h1) as u32;
            if m1 != 0 {
                i += 32 + m1.trailing_zeros() as usize;
            } else {
                let m2 = _mm256_movemask_epi8(h2) as u32;
                if m2 != 0 {
                    i += 64 + m2.trailing_zeros() as usize;
                } else {
                    let m3 = _mm256_movemask_epi8(h3) as u32;
                    i += 96 + m3.trailing_zeros() as usize;
                }
            }
        }
        // SAFETY: `i < len` because the set bit lies inside `[i, i + 128)`.
        let hit = unsafe { *ptr.add(i) };
        if hit == b'"' {
            return Some(i + 1);
        }
        i = i.checked_add(2)?;
        if i >= len {
            return None;
        }
    }
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len`, so reading 32 unaligned bytes from `ptr.add(i)` is in bounds.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let h = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_quote), _mm256_cmpeq_epi8(v, v_slash));
        let mask = _mm256_movemask_epi8(h) as u32;
        if mask == 0 {
            i += 32;
            continue;
        }
        i += mask.trailing_zeros() as usize;
        // SAFETY: `i < len` because the set bit lies inside `[i, i + 32)`.
        let hit = unsafe { *ptr.add(i) };
        if hit == b'"' {
            return Some(i + 1);
        }
        i = i.checked_add(2)?;
        if i >= len {
            return None;
        }
    }
    skip_json_string_body_swar(bytes, i)
}

/// Scans from `i` (immediately after an opening `'"'`) to the byte right after
/// the matching closing `'"'`, honoring `\` escapes identically to
/// [`skip_json_string_body_swar`].
#[inline]
pub(super) fn skip_json_string_body(bytes: &[u8], i: usize) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len().saturating_sub(i) >= 32 && has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support at runtime.
            return unsafe { skip_json_string_body_avx2(bytes, i) };
        }
    }
    skip_json_string_body_swar(bytes, i)
}

/// Portable scalar fallback for skipping a JSON object/array body starting at
/// `start_after_open` (immediately after `{` or `[`), matching delimiter depth
/// and skipping string literals identically to the original `skip_json_value`.
#[inline]
pub(super) fn skip_json_container_body_scalar(
    bytes: &[u8],
    start_after_open: usize,
) -> Option<usize> {
    let mut depth = 1usize;
    let mut pos = start_after_open;
    while depth > 0 {
        match *bytes.get(pos)? {
            b'"' => pos = skip_json_string_body(bytes, pos + 1)?,
            b'{' | b'[' => {
                depth += 1;
                pos += 1;
            }
            b'}' | b']' => {
                depth -= 1;
                pos += 1;
            }
            _ => pos += 1,
        }
    }
    Some(pos)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn skip_json_container_body_avx2(bytes: &[u8], start_after_open: usize) -> Option<usize> {
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let v_0x20 = _mm256_set1_epi8(0x20);
    // `(b | 0x20) == 0x7b` matches exactly `'{'` (0x7b) and `'['` (0x5b).
    // `(b | 0x20) == 0x7d` matches exactly `'}'` (0x7d) and `']'` (0x5d).
    let v_open = _mm256_set1_epi8(0x7b);
    let v_close = _mm256_set1_epi8(0x7d);
    let v_quote = _mm256_set1_epi8(b'"' as i8);

    let mut depth = 1usize;
    let mut pos = start_after_open;

    while depth > 0 {
        if pos + 32 <= len {
            // SAFETY: `pos + 32 <= len`, so reading 32 unaligned bytes from `ptr.add(pos)` is in bounds.
            let v = unsafe { _mm256_loadu_si256(ptr.add(pos) as *const __m256i) };
            let v_or20 = _mm256_or_si256(v, v_0x20);
            let is_open = _mm256_cmpeq_epi8(v_or20, v_open);
            let is_close = _mm256_cmpeq_epi8(v_or20, v_close);
            let is_quote = _mm256_cmpeq_epi8(v, v_quote);
            let hit = _mm256_or_si256(_mm256_or_si256(is_open, is_close), is_quote);
            let mut mask = _mm256_movemask_epi8(hit) as u32;
            if mask == 0 {
                pos += 32;
                continue;
            }
            let mut resumed_after_string = false;
            while mask != 0 {
                let tz = mask.trailing_zeros() as usize;
                let p = pos + tz;
                // SAFETY: `tz < 32` and `pos + 32 <= len`, so `p < len`.
                let b = unsafe { *ptr.add(p) };
                if b == b'"' {
                    // SAFETY: AVX2 is active in this function.
                    pos = unsafe { skip_json_string_body_avx2(bytes, p + 1)? };
                    resumed_after_string = true;
                    break;
                } else if (b | 0x20) == 0x7b {
                    depth += 1;
                } else {
                    depth -= 1;
                    if depth == 0 {
                        return Some(p + 1);
                    }
                }
                mask &= mask - 1;
            }
            if !resumed_after_string {
                pos += 32;
            }
        } else {
            match *bytes.get(pos)? {
                b'"' => {
                    // SAFETY: AVX2 is active in this function.
                    pos = unsafe { skip_json_string_body_avx2(bytes, pos + 1)? };
                }
                b'{' | b'[' => {
                    depth += 1;
                    pos += 1;
                }
                b'}' | b']' => {
                    depth -= 1;
                    pos += 1;
                }
                _ => pos += 1,
            }
        }
    }
    Some(pos)
}

/// Skips a JSON container (`{...}` or `[...]`) starting at `start_after_open`
/// (the byte immediately after `{` or `[`), returning the index right after
/// the matching closing delimiter.
#[inline]
pub(super) fn skip_json_container_body(bytes: &[u8], start_after_open: usize) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len().saturating_sub(start_after_open) >= 32 && has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support at runtime.
            return unsafe { skip_json_container_body_avx2(bytes, start_after_open) };
        }
    }
    skip_json_container_body_scalar(bytes, start_after_open)
}

/// Portable 8-byte SWAR scan checking whether `bytes` contains `'\\'` or the
/// ASCII substring `"imum"` (present in all four numeric bound keywords).
#[inline]
pub(super) fn raw_schema_may_have_numeric_bound_swar(bytes: &[u8]) -> bool {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const SLASH: u64 = LO * (b'\\' as u64);
    const LOWER_I: u64 = LO * (b'i' as u64);

    let len = bytes.len();
    let mut i = 0usize;
    let chunks = bytes.chunks_exact(8);
    let rem = chunks.remainder();
    for chunk in chunks {
        let word = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        let s = word ^ SLASH;
        if (s.wrapping_sub(LO) & !s & HI) != 0 {
            return true;
        }
        let q = word ^ LOWER_I;
        let mut hits = q.wrapping_sub(LO) & !q & HI;
        while hits != 0 {
            let lane = (hits.trailing_zeros() as usize) >> 3;
            let pos = i + lane;
            if pos + 4 <= len && &bytes[pos..pos + 4] == b"imum" {
                return true;
            }
            hits &= hits - 1;
        }
        i += 8;
    }
    for &b in rem {
        if b == b'\\' || (b == b'i' && i + 4 <= len && &bytes[i..i + 4] == b"imum") {
            return true;
        }
        i += 1;
    }
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn raw_schema_may_have_numeric_bound_avx2(bytes: &[u8]) -> bool {
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let v_slash = _mm256_set1_epi8(b'\\' as i8);
    let v_i = _mm256_set1_epi8(b'i' as i8);
    let v_m = _mm256_set1_epi8(b'm' as i8);

    // Filter on `'\\'` OR two-byte `"im"` so common keywords (`"string"`,
    // `"items"`, `"properties"`, `"description"`, `"required"`, `"integer"`)
    // never trigger a scalar branch.
    let mut i = 0usize;
    while i + 35 <= len {
        // SAFETY: `i + 35 <= len`, so both `ptr.add(i)` (32B) and `ptr.add(i + 1)` (32B)
        // as well as any 4-byte `imum` check at `pos <= i + 31` (`pos + 4 <= i + 35 <= len`)
        // are strictly in bounds.
        let (v0, v1) = unsafe {
            (
                _mm256_loadu_si256(ptr.add(i) as *const __m256i),
                _mm256_loadu_si256(ptr.add(i + 1) as *const __m256i),
            )
        };
        let eq_slash = _mm256_cmpeq_epi8(v0, v_slash);
        let eq_im = _mm256_and_si256(_mm256_cmpeq_epi8(v0, v_i), _mm256_cmpeq_epi8(v1, v_m));
        let hit = _mm256_or_si256(eq_slash, eq_im);
        let mut mask = _mm256_movemask_epi8(hit) as u32;
        if mask != 0 {
            if _mm256_movemask_epi8(eq_slash) != 0 {
                return true;
            }
            while mask != 0 {
                let pos = i + mask.trailing_zeros() as usize;
                if &bytes[pos..pos + 4] == b"imum" {
                    return true;
                }
                mask &= mask - 1;
            }
        }
        i += 32;
    }
    raw_schema_may_have_numeric_bound_swar(&bytes[i..])
}

/// Returns `true` if `bytes` contains `'\\'` or `"imum"`.
#[inline]
pub(super) fn raw_schema_may_have_numeric_bound(bytes: &[u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() >= 35 && has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support at runtime.
            return unsafe { raw_schema_may_have_numeric_bound_avx2(bytes) };
        }
    }
    raw_schema_may_have_numeric_bound_swar(bytes)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn is_all_ascii_avx2(bytes: &[u8]) -> bool {
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let mut i = 0usize;
    while i + 128 <= len {
        // SAFETY: `i + 128 <= len`, so four 32-byte unaligned loads from `ptr.add(i)` are in bounds.
        let (v0, v1, v2, v3) = unsafe {
            (
                _mm256_loadu_si256(ptr.add(i) as *const __m256i),
                _mm256_loadu_si256(ptr.add(i + 32) as *const __m256i),
                _mm256_loadu_si256(ptr.add(i + 64) as *const __m256i),
                _mm256_loadu_si256(ptr.add(i + 96) as *const __m256i),
            )
        };
        let acc = _mm256_or_si256(_mm256_or_si256(v0, v1), _mm256_or_si256(v2, v3));
        if _mm256_movemask_epi8(acc) != 0 {
            return false;
        }
        i += 128;
    }
    let mut tail_or = _mm256_setzero_si256();
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len`, so reading 32 unaligned bytes from `ptr.add(i)` is in bounds.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        tail_or = _mm256_or_si256(tail_or, v);
        i += 32;
    }
    if _mm256_movemask_epi8(tail_or) != 0 {
        return false;
    }
    let mut rem_or = 0u8;
    for &b in &bytes[i..] {
        rem_or |= b;
    }
    (rem_or & 0x80) == 0
}

/// UTF-8 validation with a 128B/iter AVX2 all-ASCII fast path, falling back to
/// `std::str::from_utf8` whenever any non-ASCII byte is present.
#[inline]
pub(super) fn fast_from_utf8(bytes: &[u8]) -> Result<&str, std::str::Utf8Error> {
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() >= 128 && has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support at runtime.
            if unsafe { is_all_ascii_avx2(bytes) } {
                // SAFETY: `is_all_ascii_avx2` verified every byte has its high bit
                // clear (`< 0x80`), which is unconditionally valid UTF-8.
                return Ok(unsafe { std::str::from_utf8_unchecked(bytes) });
            }
        }
    }
    std::str::from_utf8(bytes)
}

// ---------------------------------------------------------------------------
// FIPS 180-4 SHA-256 streaming sink with interleaved 2-block AVX2+BMI2
// acceleration on CPUs lacking SHA-NI (and native `sha2::Sha256` on SHA-NI
// / portable targets).
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

#[cfg(target_arch = "x86_64")]
const SHA256_IV: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2")]
#[inline]
unsafe fn rotr32_avx2<const R: i32, const L: i32>(v: __m256i) -> __m256i {
    _mm256_or_si256(_mm256_srli_epi32::<R>(v), _mm256_slli_epi32::<L>(v))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn sha256_compress_1block_bmi2(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 16];
    for (dst, chunk) in w.iter_mut().zip(block.chunks_exact(4)) {
        *dst = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;

    macro_rules! rnd {
        ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $wk:expr) => {{
            let hw = $h.wrapping_add($wk);
            let ch = (($f ^ $g) & $e) ^ $g;
            let s1 = $e.rotate_right(6) ^ $e.rotate_right(11) ^ $e.rotate_right(25);
            let s0 = $a.rotate_right(2) ^ $a.rotate_right(13) ^ $a.rotate_right(22);
            let maj = ($a & $b) ^ ($c & ($a ^ $b));
            let t1 = hw.wrapping_add(ch).wrapping_add(s1);
            let t2 = s0.wrapping_add(maj);
            $d = $d.wrapping_add(t1);
            $h = t1.wrapping_add(t2);
        }};
    }
    macro_rules! upd {
        ($i:expr) => {{
            let w15 = w[($i + 1) & 15];
            let w2 = w[($i + 14) & 15];
            let s0 = w15.rotate_right(7) ^ w15.rotate_right(18) ^ (w15 >> 3);
            let s1 = w2.rotate_right(17) ^ w2.rotate_right(19) ^ (w2 >> 10);
            let nw = w[$i & 15]
                .wrapping_add(s0)
                .wrapping_add(w[($i + 9) & 15])
                .wrapping_add(s1);
            w[$i & 15] = nw;
            nw
        }};
    }

    for i in (0..16).step_by(8) {
        rnd!(a, b, c, d, e, f, g, h, SHA256_K[i].wrapping_add(w[i]));
        rnd!(
            h,
            a,
            b,
            c,
            d,
            e,
            f,
            g,
            SHA256_K[i + 1].wrapping_add(w[i + 1])
        );
        rnd!(
            g,
            h,
            a,
            b,
            c,
            d,
            e,
            f,
            SHA256_K[i + 2].wrapping_add(w[i + 2])
        );
        rnd!(
            f,
            g,
            h,
            a,
            b,
            c,
            d,
            e,
            SHA256_K[i + 3].wrapping_add(w[i + 3])
        );
        rnd!(
            e,
            f,
            g,
            h,
            a,
            b,
            c,
            d,
            SHA256_K[i + 4].wrapping_add(w[i + 4])
        );
        rnd!(
            d,
            e,
            f,
            g,
            h,
            a,
            b,
            c,
            SHA256_K[i + 5].wrapping_add(w[i + 5])
        );
        rnd!(
            c,
            d,
            e,
            f,
            g,
            h,
            a,
            b,
            SHA256_K[i + 6].wrapping_add(w[i + 6])
        );
        rnd!(
            b,
            c,
            d,
            e,
            f,
            g,
            h,
            a,
            SHA256_K[i + 7].wrapping_add(w[i + 7])
        );
    }
    for i in (16..64).step_by(8) {
        let w0 = upd!(i);
        rnd!(a, b, c, d, e, f, g, h, SHA256_K[i].wrapping_add(w0));
        let w1 = upd!(i + 1);
        rnd!(h, a, b, c, d, e, f, g, SHA256_K[i + 1].wrapping_add(w1));
        let w2 = upd!(i + 2);
        rnd!(g, h, a, b, c, d, e, f, SHA256_K[i + 2].wrapping_add(w2));
        let w3 = upd!(i + 3);
        rnd!(f, g, h, a, b, c, d, e, SHA256_K[i + 3].wrapping_add(w3));
        let w4 = upd!(i + 4);
        rnd!(e, f, g, h, a, b, c, d, SHA256_K[i + 4].wrapping_add(w4));
        let w5 = upd!(i + 5);
        rnd!(d, e, f, g, h, a, b, c, SHA256_K[i + 5].wrapping_add(w5));
        let w6 = upd!(i + 6);
        rnd!(c, d, e, f, g, h, a, b, SHA256_K[i + 6].wrapping_add(w6));
        let w7 = upd!(i + 7);
        rnd!(b, c, d, e, f, g, h, a, SHA256_K[i + 7].wrapping_add(w7));
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn sha256_compress_2blocks_avx2_bmi2(state: &mut [u32; 8], blocks: &[u8; 128]) {
    let bswap = _mm256_setr_epi8(
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8,
        15, 14, 13, 12,
    );
    let p = blocks.as_ptr();
    let load_pair = |off: usize| -> __m256i {
        // SAFETY: `blocks` is 128 bytes and `off` is in `{0, 16, 32, 48}`, so `p.add(off)`
        // reads 16 bytes strictly within block 0 (`0..64`).
        let a = unsafe { _mm_loadu_si128(p.add(off) as *const __m128i) };
        // SAFETY: `blocks` is 128 bytes and `off` is in `{0, 16, 32, 48}`, so `p.add(64 + off)`
        // reads 16 bytes strictly within block 1 (`64..128`).
        let b = unsafe { _mm_loadu_si128(p.add(64 + off) as *const __m128i) };
        _mm256_shuffle_epi8(
            _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(a), b),
            bswap,
        )
    };
    let mut x0 = load_pair(0);
    let mut x1 = load_pair(16);
    let mut x2 = load_pair(32);
    let mut x3 = load_pair(48);

    let mut wk0 = [0u32; 64];
    let mut wk1 = [0u32; 64];

    macro_rules! store_wk {
        ($v:expr, $off:expr) => {{
            // SAFETY: `$off` is always a multiple of 4 in `0..=60`, so reading 4 u32s
            // from `SHA256_K[$off..$off+4]` and writing 4 u32s to `wk0`/`wk1` is in bounds.
            unsafe {
                let k = _mm_loadu_si128(SHA256_K.as_ptr().add($off) as *const __m128i);
                let kv = _mm256_broadcastsi128_si256(k);
                let s = _mm256_add_epi32($v, kv);
                _mm_storeu_si128(
                    wk0.as_mut_ptr().add($off) as *mut __m128i,
                    _mm256_castsi256_si128(s),
                );
                _mm_storeu_si128(
                    wk1.as_mut_ptr().add($off) as *mut __m128i,
                    _mm256_extracti128_si256::<1>(s),
                );
            }
        }};
    }
    store_wk!(x0, 0);
    store_wk!(x1, 4);
    store_wk!(x2, 8);
    store_wk!(x3, 12);

    macro_rules! msg_step {
        ($x0:ident, $x1:ident, $x2:ident, $x3:ident, $off:expr) => {{
            let w15 = _mm256_alignr_epi8::<4>($x1, $x0);
            let w7 = _mm256_alignr_epi8::<4>($x3, $x2);
            // SAFETY: AVX2+BMI1+BMI2 is active in this function.
            let s0 = unsafe {
                _mm256_xor_si256(
                    _mm256_xor_si256(rotr32_avx2::<7, 25>(w15), rotr32_avx2::<18, 14>(w15)),
                    _mm256_srli_epi32::<3>(w15),
                )
            };
            let tmp = _mm256_add_epi32(_mm256_add_epi32($x0, s0), w7);
            let w2_lo = _mm256_srli_si256::<8>($x3);
            // SAFETY: AVX2+BMI1+BMI2 is active in this function.
            let s1_lo = unsafe {
                _mm256_xor_si256(
                    _mm256_xor_si256(rotr32_avx2::<17, 15>(w2_lo), rotr32_avx2::<19, 13>(w2_lo)),
                    _mm256_srli_epi32::<10>(w2_lo),
                )
            };
            let lo_done = _mm256_add_epi32(tmp, s1_lo);
            let w2_hi = _mm256_slli_si256::<8>(lo_done);
            // SAFETY: AVX2+BMI1+BMI2 is active in this function.
            let s1_hi = unsafe {
                _mm256_xor_si256(
                    _mm256_xor_si256(rotr32_avx2::<17, 15>(w2_hi), rotr32_avx2::<19, 13>(w2_hi)),
                    _mm256_srli_epi32::<10>(w2_hi),
                )
            };
            $x0 = _mm256_add_epi32(lo_done, s1_hi);
            store_wk!($x0, $off);
        }};
    }

    macro_rules! rnd {
        ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $wk:expr) => {{
            let hw = $h.wrapping_add($wk);
            let ch = (($f ^ $g) & $e) ^ $g;
            let s1 = $e.rotate_right(6) ^ $e.rotate_right(11) ^ $e.rotate_right(25);
            let s0 = $a.rotate_right(2) ^ $a.rotate_right(13) ^ $a.rotate_right(22);
            let maj = ($a & $b) ^ ($c & ($a ^ $b));
            let t1 = hw.wrapping_add(ch).wrapping_add(s1);
            let t2 = s0.wrapping_add(maj);
            $d = $d.wrapping_add(t1);
            $h = t1.wrapping_add(t2);
        }};
    }

    // Interleave 2-block AVX2 message schedule generation with block 0 scalar rounds
    // so vector schedule ops execute concurrently with the scalar critical path.
    let [mut a, mut b0, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    let mut r = 0usize;
    while r < 48 {
        msg_step!(x0, x1, x2, x3, r + 16);
        // SAFETY: `r < 48` and `r` is a multiple of 16, so `r..r+16` are all `< 64`.
        unsafe {
            rnd!(a, b0, c, d, e, f, g, h, *wk0.get_unchecked(r));
            rnd!(h, a, b0, c, d, e, f, g, *wk0.get_unchecked(r + 1));
            rnd!(g, h, a, b0, c, d, e, f, *wk0.get_unchecked(r + 2));
            rnd!(f, g, h, a, b0, c, d, e, *wk0.get_unchecked(r + 3));
        }

        msg_step!(x1, x2, x3, x0, r + 20);
        // SAFETY: `r + 4..r + 8` are `< 64`.
        unsafe {
            rnd!(e, f, g, h, a, b0, c, d, *wk0.get_unchecked(r + 4));
            rnd!(d, e, f, g, h, a, b0, c, *wk0.get_unchecked(r + 5));
            rnd!(c, d, e, f, g, h, a, b0, *wk0.get_unchecked(r + 6));
            rnd!(b0, c, d, e, f, g, h, a, *wk0.get_unchecked(r + 7));
        }

        msg_step!(x2, x3, x0, x1, r + 24);
        // SAFETY: `r + 8..r + 12` are `< 64`.
        unsafe {
            rnd!(a, b0, c, d, e, f, g, h, *wk0.get_unchecked(r + 8));
            rnd!(h, a, b0, c, d, e, f, g, *wk0.get_unchecked(r + 9));
            rnd!(g, h, a, b0, c, d, e, f, *wk0.get_unchecked(r + 10));
            rnd!(f, g, h, a, b0, c, d, e, *wk0.get_unchecked(r + 11));
        }

        msg_step!(x3, x0, x1, x2, r + 28);
        // SAFETY: `r + 12..r + 16` are `< 64`.
        unsafe {
            rnd!(e, f, g, h, a, b0, c, d, *wk0.get_unchecked(r + 12));
            rnd!(d, e, f, g, h, a, b0, c, *wk0.get_unchecked(r + 13));
            rnd!(c, d, e, f, g, h, a, b0, *wk0.get_unchecked(r + 14));
            rnd!(b0, c, d, e, f, g, h, a, *wk0.get_unchecked(r + 15));
        }
        r += 16;
    }

    for j in (48..64).step_by(8) {
        // SAFETY: `j` is 48 or 56, so `j..j+8` are all `< 64`.
        unsafe {
            rnd!(a, b0, c, d, e, f, g, h, *wk0.get_unchecked(j));
            rnd!(h, a, b0, c, d, e, f, g, *wk0.get_unchecked(j + 1));
            rnd!(g, h, a, b0, c, d, e, f, *wk0.get_unchecked(j + 2));
            rnd!(f, g, h, a, b0, c, d, e, *wk0.get_unchecked(j + 3));
            rnd!(e, f, g, h, a, b0, c, d, *wk0.get_unchecked(j + 4));
            rnd!(d, e, f, g, h, a, b0, c, *wk0.get_unchecked(j + 5));
            rnd!(c, d, e, f, g, h, a, b0, *wk0.get_unchecked(j + 6));
            rnd!(b0, c, d, e, f, g, h, a, *wk0.get_unchecked(j + 7));
        }
    }
    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b0);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);

    let [mut a, mut b0, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for j in (0..64).step_by(8) {
        // SAFETY: `j` is in `{0, 8, .., 56}`, so `j..j+8` are all `< 64`.
        unsafe {
            rnd!(a, b0, c, d, e, f, g, h, *wk1.get_unchecked(j));
            rnd!(h, a, b0, c, d, e, f, g, *wk1.get_unchecked(j + 1));
            rnd!(g, h, a, b0, c, d, e, f, *wk1.get_unchecked(j + 2));
            rnd!(f, g, h, a, b0, c, d, e, *wk1.get_unchecked(j + 3));
            rnd!(e, f, g, h, a, b0, c, d, *wk1.get_unchecked(j + 4));
            rnd!(d, e, f, g, h, a, b0, c, *wk1.get_unchecked(j + 5));
            rnd!(c, d, e, f, g, h, a, b0, *wk1.get_unchecked(j + 6));
            rnd!(b0, c, d, e, f, g, h, a, *wk1.get_unchecked(j + 7));
        }
    }
    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b0);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn sha256_compress_blocks_avx2_bmi2(state: &mut [u32; 8], blocks: &[u8]) {
    let mut off = 0usize;
    while off + 128 <= blocks.len() {
        // SAFETY: `off + 128 <= blocks.len()`, so casting to `&[u8; 128]` is in bounds
        // and AVX2+BMI1+BMI2 are active.
        unsafe {
            let pair = &*(blocks.as_ptr().add(off) as *const [u8; 128]);
            sha256_compress_2blocks_avx2_bmi2(state, pair);
        }
        off += 128;
    }
    while off + 64 <= blocks.len() {
        // SAFETY: `off + 64 <= blocks.len()`, so casting to `&[u8; 64]` is in bounds
        // and AVX2+BMI1+BMI2 are active.
        unsafe {
            let blk = &*(blocks.as_ptr().add(off) as *const [u8; 64]);
            sha256_compress_1block_bmi2(state, blk);
        }
        off += 64;
    }
}

enum ShaBackend {
    #[cfg(target_arch = "x86_64")]
    Avx2Bmi2 {
        state: [u32; 8],
        total_bytes: u64,
    },
    Native(Sha256),
}

/// Buffered streaming FIPS 180-4 SHA-256 hasher with a 2 KiB (32-block) stack
/// buffer to eliminate per-token call overhead and double-buffering.
pub(super) struct FastSha256 {
    backend: ShaBackend,
    buf: [u8; 2048],
    len: usize,
}

impl FastSha256 {
    #[inline]
    pub(super) fn new() -> Self {
        #[cfg(target_arch = "x86_64")]
        let backend = if use_avx2_bmi2_sha256() {
            ShaBackend::Avx2Bmi2 {
                state: SHA256_IV,
                total_bytes: 0,
            }
        } else {
            ShaBackend::Native(Sha256::new())
        };
        #[cfg(not(target_arch = "x86_64"))]
        let backend = ShaBackend::Native(Sha256::new());

        Self {
            backend,
            buf: [0u8; 2048],
            len: 0,
        }
    }

    #[cfg(all(test, target_arch = "x86_64"))]
    fn new_avx2_bmi2_forced() -> Self {
        Self {
            backend: ShaBackend::Avx2Bmi2 {
                state: SHA256_IV,
                total_bytes: 0,
            },
            buf: [0u8; 2048],
            len: 0,
        }
    }

    /// Compresses all full 64-byte blocks currently in `self.buf`, keeping any
    /// `< 64` byte tail at the front of `self.buf`.
    #[inline]
    fn flush_full_blocks(&mut self) {
        let full = self.len & !63usize;
        if full == 0 {
            return;
        }
        match &mut self.backend {
            #[cfg(target_arch = "x86_64")]
            ShaBackend::Avx2Bmi2 { state, total_bytes } => {
                // SAFETY: `ShaBackend::Avx2Bmi2` is only constructed when AVX2+BMI1+BMI2
                // were verified at runtime (or in AVX2+BMI1+BMI2 unit tests).
                unsafe { sha256_compress_blocks_avx2_bmi2(state, &self.buf[..full]) };
                *total_bytes += full as u64;
            }
            ShaBackend::Native(h) => {
                h.update(&self.buf[..full]);
            }
        }
        let rem = self.len - full;
        if rem > 0 {
            self.buf.copy_within(full..self.len, 0);
        }
        self.len = rem;
    }

    #[inline]
    pub(super) fn push_byte(&mut self, b: u8) {
        if self.len == self.buf.len() {
            self.flush_full_blocks();
        }
        self.buf[self.len] = b;
        self.len += 1;
    }

    #[inline]
    pub(super) fn push_bytes(&mut self, mut data: &[u8]) {
        if data.len() <= self.buf.len() - self.len {
            self.buf[self.len..self.len + data.len()].copy_from_slice(data);
            self.len += data.len();
            return;
        }
        self.flush_full_blocks();
        // If `self.len` (now `< 64`) plus `data` still fits in `self.buf`, copy directly.
        if data.len() <= self.buf.len() - self.len {
            self.buf[self.len..self.len + data.len()].copy_from_slice(data);
            self.len += data.len();
            return;
        }
        // Top up any partial 64B block first so large slices feed aligned 64B chunks directly.
        if self.len > 0 {
            let need = 64 - self.len;
            self.buf[self.len..64].copy_from_slice(&data[..need]);
            self.len = 64;
            self.flush_full_blocks();
            data = &data[need..];
        }
        let full = data.len() & !63usize;
        if full > 0 {
            match &mut self.backend {
                #[cfg(target_arch = "x86_64")]
                ShaBackend::Avx2Bmi2 { state, total_bytes } => {
                    // SAFETY: `ShaBackend::Avx2Bmi2` requires AVX2+BMI1+BMI2 verified at construction.
                    unsafe { sha256_compress_blocks_avx2_bmi2(state, &data[..full]) };
                    *total_bytes += full as u64;
                }
                ShaBackend::Native(h) => {
                    h.update(&data[..full]);
                }
            }
            data = &data[full..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.len = data.len();
        }
    }

    #[inline]
    pub(super) fn push_quoted_plain(&mut self, bytes: &[u8]) {
        let total = bytes.len() + 2;
        if total <= self.buf.len() - self.len {
            let start = self.len;
            self.buf[start] = b'"';
            self.buf[start + 1..start + 1 + bytes.len()].copy_from_slice(bytes);
            self.buf[start + 1 + bytes.len()] = b'"';
            self.len = start + total;
        } else {
            self.push_byte(b'"');
            self.push_bytes(bytes);
            self.push_byte(b'"');
        }
    }

    #[inline]
    pub(super) fn push_entry_key_plain(&mut self, with_comma: bool, bytes: &[u8]) {
        let prefix = usize::from(with_comma);
        let total = prefix + bytes.len() + 3;
        if total <= self.buf.len() - self.len {
            let mut pos = self.len;
            if with_comma {
                self.buf[pos] = b',';
                pos += 1;
            }
            self.buf[pos] = b'"';
            pos += 1;
            self.buf[pos..pos + bytes.len()].copy_from_slice(bytes);
            pos += bytes.len();
            self.buf[pos] = b'"';
            self.buf[pos + 1] = b':';
            self.len = pos + 2;
        } else {
            if with_comma {
                self.push_byte(b',');
            }
            self.push_quoted_plain(bytes);
            self.push_byte(b':');
        }
    }

    pub(super) fn finalize(mut self) -> [u8; 32] {
        self.flush_full_blocks();
        match self.backend {
            #[cfg(target_arch = "x86_64")]
            ShaBackend::Avx2Bmi2 {
                mut state,
                total_bytes,
            } => {
                let total = total_bytes + self.len as u64;
                let bit_len = total.wrapping_mul(8);
                let mut pad = [0u8; 128];
                pad[..self.len].copy_from_slice(&self.buf[..self.len]);
                pad[self.len] = 0x80;
                let pad_len = if self.len < 56 { 64 } else { 128 };
                pad[pad_len - 8..pad_len].copy_from_slice(&bit_len.to_be_bytes());
                // SAFETY: `ShaBackend::Avx2Bmi2` requires AVX2+BMI1+BMI2 verified at construction.
                unsafe { sha256_compress_blocks_avx2_bmi2(&mut state, &pad[..pad_len]) };
                let mut out = [0u8; 32];
                for (dst, word) in out.chunks_exact_mut(4).zip(state.iter()) {
                    dst.copy_from_slice(&word.to_be_bytes());
                }
                out
            }
            ShaBackend::Native(mut h) => {
                if self.len > 0 {
                    h.update(&self.buf[..self.len]);
                }
                h.finalize().into()
            }
        }
    }
}

impl std::io::Write for FastSha256 {
    #[inline]
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        self.push_bytes(data);
        Ok(data.len())
    }

    #[inline]
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx2_scanners_match_scalar_bit_for_bit() {
        // 1. `first_json_escape_byte`: every length 0..=140 and every escape byte position/value.
        for len in 0..=140 {
            let mut buf = vec![b'a'; len];
            assert_eq!(
                first_json_escape_byte(&buf),
                first_json_escape_byte_swar(&buf)
            );
            // High-bit UTF-8 bytes (>= 0x80) must never trigger as control bytes.
            for (idx, b) in buf.iter_mut().enumerate() {
                *b = if idx % 3 == 0 { 0xc3 } else { 0xa9 };
            }
            assert_eq!(first_json_escape_byte(&buf), None);
            for pos in [0, 1, 7, 15, 16, 31, 32, 63, 64, len.saturating_sub(1)] {
                if pos < len {
                    for special in [0x00u8, 0x0a, 0x1f, b'"', b'\\'] {
                        buf[pos] = special;
                        assert_eq!(
                            first_json_escape_byte(&buf),
                            first_json_escape_byte_swar(&buf),
                            "mismatch len={len} pos={pos} special={special:#x}"
                        );
                        buf[pos] = b'x';
                    }
                }
            }
        }

        // 2. `skip_json_string_body`: escaped quotes, double backslashes, trailing lone slash,
        //    and lengths crossing 32B/64B boundaries.
        let mut cases: Vec<String> = vec![
            String::new(),
            r#"""#.to_string(),
            r#"\"hello\""#.to_string(),
            r#"\\"a""#.to_string(),
            r#"\\\"a""#.to_string(),
            r#"unterminated\"#.to_string(),
            "a".repeat(130) + r#"\"still in string\"end""#,
            "b".repeat(63) + r#"\"# + r#"""# + "tail\"",
            "c".repeat(64) + r#"\\""#,
            "d".repeat(65) + "\"",
        ];
        for k in [
            0usize, 1, 15, 16, 31, 32, 33, 62, 63, 64, 65, 95, 96, 127, 128,
        ] {
            cases.push(format!("{}\"", "x".repeat(k)));
            cases.push(format!("{}\\\"\"", "x".repeat(k)));
            cases.push(format!("{}\\\\\"", "x".repeat(k)));
            cases.push(format!("{}\\", "x".repeat(k)));
        }
        for s in &cases {
            let b = s.as_bytes();
            assert_eq!(
                skip_json_string_body(b, 0),
                skip_json_string_body_swar(b, 0),
                "skip_json_string_body mismatch for {s:?}"
            );
        }

        // 3. `skip_json_container_body`: nested objects/arrays + quoted braces/brackets.
        let container_cases = [
            r#"{}"#,
            r#"[]"#,
            r#"{"a":"[not}closed","b":[1,2,{"c":"\"}\""},[]]}tail"#,
            &format!(
                r#"[{{"role":"user","content":"{}"}},{{"nested":[{{"k":"}}]"}}]}}]extra"#,
                "lorem ipsum ".repeat(200)
            ),
            r#"{"unterminated":[1,2,3"#,
        ];
        for c in container_cases {
            let b = c.as_bytes();
            assert_eq!(
                skip_json_container_body(b, 1),
                skip_json_container_body_scalar(b, 1),
                "skip_json_container_body mismatch for len={}",
                b.len()
            );
        }

        // 4. `raw_schema_may_have_numeric_bound`: boundary positions for `"imum"` and `'\\'`.
        for len in 0..=120 {
            let mut buf = vec![b'i'; len];
            assert_eq!(
                raw_schema_may_have_numeric_bound(&buf),
                raw_schema_may_have_numeric_bound_swar(&buf)
            );
            for pos in [
                0,
                1,
                28,
                29,
                30,
                31,
                32,
                33,
                34,
                63,
                64,
                len.saturating_sub(4),
            ] {
                if pos + 4 <= len {
                    buf[pos..pos + 4].copy_from_slice(b"imum");
                    assert_eq!(
                        raw_schema_may_have_numeric_bound(&buf),
                        raw_schema_may_have_numeric_bound_swar(&buf),
                        "imum mismatch len={len} pos={pos}"
                    );
                    buf[pos..pos + 4].fill(b'i');
                }
                if pos < len {
                    buf[pos] = b'\\';
                    assert_eq!(
                        raw_schema_may_have_numeric_bound(&buf),
                        raw_schema_may_have_numeric_bound_swar(&buf),
                        "slash mismatch len={len} pos={pos}"
                    );
                    buf[pos] = b'i';
                }
            }
        }

        // 5. `fast_from_utf8`: valid ASCII, valid multi-byte UTF-8, invalid UTF-8 across boundaries.
        for len in [0usize, 1, 31, 32, 127, 128, 129, 255, 256, 513] {
            let ascii = vec![b'z'; len];
            assert_eq!(fast_from_utf8(&ascii), std::str::from_utf8(&ascii));
            if len >= 2 {
                let mut utf8 = ascii.clone();
                utf8[len - 2] = 0xc3;
                utf8[len - 1] = 0xa9;
                assert_eq!(fast_from_utf8(&utf8), std::str::from_utf8(&utf8));
                let mut bad = ascii;
                bad[len - 1] = 0xff;
                assert_eq!(
                    fast_from_utf8(&bad).is_err(),
                    std::str::from_utf8(&bad).is_err()
                );
            }
        }
    }

    #[test]
    fn fast_sha256_matches_sha2_reference_across_lengths_and_chunking() {
        let mut msg = Vec::with_capacity(4200);
        for i in 0usize..4200 {
            msg.push((i.wrapping_mul(131) ^ (i >> 3) ^ 0x5a) as u8);
        }
        let lengths = [
            0usize, 1, 54, 55, 56, 57, 63, 64, 65, 119, 120, 127, 128, 129, 191, 192, 255, 256,
            511, 512, 1023, 1024, 2047, 2048, 2049, 2112, 4096, 4199,
        ];
        for &len in &lengths {
            let slice = &msg[..len];
            let expected: [u8; 32] = Sha256::digest(slice).into();

            // Single-shot push_bytes via default runtime dispatch.
            let mut h = FastSha256::new();
            h.push_bytes(slice);
            assert_eq!(h.finalize(), expected, "single-shot len={len}");

            // Mixed small chunks + push_byte.
            let mut h2 = FastSha256::new();
            let mut pos = 0usize;
            let mut step = 1usize;
            while pos < len {
                let end = (pos + step).min(len);
                if end - pos == 1 {
                    h2.push_byte(slice[pos]);
                } else {
                    h2.push_bytes(&slice[pos..end]);
                }
                pos = end;
                step = (step * 7 + 3) % 251 + 1;
            }
            assert_eq!(h2.finalize(), expected, "chunked len={len}");

            // Explicitly exercise the AVX2+BMI2 compressor whenever the host supports it.
            #[cfg(target_arch = "x86_64")]
            if (cpu_features() & (FEAT_AVX2 | FEAT_BMI12)) == (FEAT_AVX2 | FEAT_BMI12) {
                let mut h3 = FastSha256::new_avx2_bmi2_forced();
                h3.push_bytes(slice);
                assert_eq!(h3.finalize(), expected, "forced avx2_bmi2 len={len}");
            }
        }
    }

    /// Direct differential test for `#2443` review NOTE 2: exercise `push_quoted_plain`
    /// and `push_entry_key_plain` (`with_comma = false | true`) across small lengths and
    /// across the 2048-byte internal buffer-flush boundary against `Sha256::digest`.
    #[test]
    fn fast_sha256_plain_helpers_match_sha2_reference() {
        let alphabet: Vec<u8> = (0usize..260).map(|i| b'a' + (i % 26) as u8).collect();
        let lengths = [
            0usize, 1, 2, 7, 15, 31, 32, 55, 56, 63, 64, 65, 127, 128, 255, 260,
        ];
        // Pre-fill lengths spanning both inline-buffer and exact flush-overflow edges (2048B).
        let prefills = [0usize, 1, 63, 64, 2040, 2043, 2044, 2045, 2046, 2047, 2048];
        let pad = vec![b'x'; 2048];

        for &prefill in &prefills {
            for &len in &lengths {
                let key = &alphabet[..len];

                // 1. `push_quoted_plain`
                let mut ref_q = Vec::with_capacity(prefill + len + 2);
                ref_q.extend_from_slice(&pad[..prefill]);
                ref_q.push(b'"');
                ref_q.extend_from_slice(key);
                ref_q.push(b'"');
                let want_q: [u8; 32] = Sha256::digest(&ref_q).into();

                let mut h = FastSha256::new();
                h.push_bytes(&pad[..prefill]);
                h.push_quoted_plain(key);
                assert_eq!(
                    h.finalize(),
                    want_q,
                    "push_quoted_plain prefill={prefill} len={len}"
                );

                // 2. `push_entry_key_plain` with and without leading comma
                for with_comma in [false, true] {
                    let mut ref_k = Vec::with_capacity(prefill + len + 4);
                    ref_k.extend_from_slice(&pad[..prefill]);
                    if with_comma {
                        ref_k.push(b',');
                    }
                    ref_k.push(b'"');
                    ref_k.extend_from_slice(key);
                    ref_k.push(b'"');
                    ref_k.push(b':');
                    let want_k: [u8; 32] = Sha256::digest(&ref_k).into();

                    let mut hk = FastSha256::new();
                    hk.push_bytes(&pad[..prefill]);
                    hk.push_entry_key_plain(with_comma, key);
                    assert_eq!(
                        hk.finalize(),
                        want_k,
                        "push_entry_key_plain prefill={prefill} len={len} comma={with_comma}"
                    );

                    #[cfg(target_arch = "x86_64")]
                    if (cpu_features() & (FEAT_AVX2 | FEAT_BMI12)) == (FEAT_AVX2 | FEAT_BMI12) {
                        let mut hk_avx = FastSha256::new_avx2_bmi2_forced();
                        hk_avx.push_bytes(&pad[..prefill]);
                        hk_avx.push_entry_key_plain(with_comma, key);
                        assert_eq!(
                            hk_avx.finalize(),
                            want_k,
                            "forced avx2 push_entry_key_plain prefill={prefill} len={len} comma={with_comma}"
                        );
                    }
                }
            }
        }
    }
}
