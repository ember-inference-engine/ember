//! Runtime-dispatched AVX2 (with portable 32-byte scalar fallback) byte-diff
//! and uniform-byte scanners for [`super::WaveResident`].
//!
//! Avoids the 32 KiB static `ALL_FF_PAGE` / `ALL_00_PAGE` L1D reference tables
//! on AVX2 hosts (`_mm256_set1_epi8` broadcasts `fill` in one register) and
//! accelerates both forward (`first_diff_bytes`, `first_not_byte`) and reverse
//! (`last_diff_bytes`, `last_not_byte`) subrange diffing on 16 KiB–4 MiB
//! `sampling_grammar_mask` and `page_tables` spans.

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2() -> bool {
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

#[inline(always)]
fn load_le_u64_4(block: &[u8; 32]) -> [u64; 4] {
    let [b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, b28, b29, b30, b31] =
        *block;
    [
        u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]),
        u64::from_le_bytes([b8, b9, b10, b11, b12, b13, b14, b15]),
        u64::from_le_bytes([b16, b17, b18, b19, b20, b21, b22, b23]),
        u64::from_le_bytes([b24, b25, b26, b27, b28, b29, b30, b31]),
    ]
}

#[inline]
pub(super) fn first_not_byte_scalar(bytes: &[u8], fill: u8) -> Option<usize> {
    let word = u64::from_le_bytes([fill; 8]);
    let (wide, tail) = bytes.as_chunks::<32>();
    for (i, block) in wide.iter().enumerate() {
        let [w0, w1, w2, w3] = load_le_u64_4(block);
        let d0 = w0 ^ word;
        let d1 = w1 ^ word;
        let d2 = w2 ^ word;
        let d3 = w3 ^ word;
        if (d0 | d1 | d2 | d3) != 0 {
            let base = i * 32;
            if d0 != 0 {
                return Some(base + (d0.trailing_zeros() as usize / 8));
            }
            if d1 != 0 {
                return Some(base + 8 + (d1.trailing_zeros() as usize / 8));
            }
            if d2 != 0 {
                return Some(base + 16 + (d2.trailing_zeros() as usize / 8));
            }
            return Some(base + 24 + (d3.trailing_zeros() as usize / 8));
        }
    }
    let base = wide.len() * 32;
    let (chunks, rem) = tail.as_chunks::<8>();
    for (i, c) in chunks.iter().enumerate() {
        let diff = u64::from_le_bytes(*c) ^ word;
        if diff != 0 {
            return Some(base + i * 8 + (diff.trailing_zeros() as usize / 8));
        }
    }
    let rem_base = base + chunks.len() * 8;
    rem.iter()
        .position(|&b| b != fill)
        .map(|off| rem_base + off)
}

#[inline]
fn last_not_byte_scalar(bytes: &[u8], fill: u8) -> usize {
    let word = u64::from_le_bytes([fill; 8]);
    let (wide, tail) = bytes.as_chunks::<32>();
    let base = wide.len() * 32;
    let (chunks, rem) = tail.as_chunks::<8>();
    let rem_base = base + chunks.len() * 8;
    if let Some(off) = rem.iter().rposition(|&b| b != fill) {
        return rem_base + off;
    }
    for (i, c) in chunks.iter().enumerate().rev() {
        let diff = u64::from_le_bytes(*c) ^ word;
        if diff != 0 {
            return base + i * 8 + (7 - (diff.leading_zeros() as usize / 8));
        }
    }
    for (i, block) in wide.iter().enumerate().rev() {
        let [w0, w1, w2, w3] = load_le_u64_4(block);
        let d0 = w0 ^ word;
        let d1 = w1 ^ word;
        let d2 = w2 ^ word;
        let d3 = w3 ^ word;
        if (d0 | d1 | d2 | d3) != 0 {
            let block_base = i * 32;
            if d3 != 0 {
                return block_base + 24 + (7 - (d3.leading_zeros() as usize / 8));
            }
            if d2 != 0 {
                return block_base + 16 + (7 - (d2.leading_zeros() as usize / 8));
            }
            if d1 != 0 {
                return block_base + 8 + (7 - (d1.leading_zeros() as usize / 8));
            }
            return block_base + (7 - (d0.leading_zeros() as usize / 8));
        }
    }
    unreachable!("prefix was not uniform")
}

#[inline]
fn first_diff_bytes_scalar(a: &[u8], b: &[u8]) -> Option<usize> {
    debug_assert_eq!(a.len(), b.len());
    let (wide_a, tail_a) = a.as_chunks::<32>();
    let (wide_b, tail_b) = b.as_chunks::<32>();
    for (i, (ba, bb)) in wide_a.iter().zip(wide_b).enumerate() {
        let [a0, a1, a2, a3] = load_le_u64_4(ba);
        let [b0, b1, b2, b3] = load_le_u64_4(bb);
        let d0 = a0 ^ b0;
        let d1 = a1 ^ b1;
        let d2 = a2 ^ b2;
        let d3 = a3 ^ b3;
        if (d0 | d1 | d2 | d3) != 0 {
            let base = i * 32;
            if d0 != 0 {
                return Some(base + (d0.trailing_zeros() as usize / 8));
            }
            if d1 != 0 {
                return Some(base + 8 + (d1.trailing_zeros() as usize / 8));
            }
            if d2 != 0 {
                return Some(base + 16 + (d2.trailing_zeros() as usize / 8));
            }
            return Some(base + 24 + (d3.trailing_zeros() as usize / 8));
        }
    }
    let base = wide_a.len() * 32;
    let (chunks_a, rem_a) = tail_a.as_chunks::<8>();
    let (chunks_b, rem_b) = tail_b.as_chunks::<8>();
    for (i, (ca, cb)) in chunks_a.iter().zip(chunks_b).enumerate() {
        let diff = u64::from_le_bytes(*ca) ^ u64::from_le_bytes(*cb);
        if diff != 0 {
            return Some(base + i * 8 + (diff.trailing_zeros() as usize / 8));
        }
    }
    let rem_base = base + chunks_a.len() * 8;
    rem_a
        .iter()
        .zip(rem_b)
        .position(|(x, y)| x != y)
        .map(|off| rem_base + off)
}

#[inline]
fn last_diff_bytes_scalar(a: &[u8], b: &[u8]) -> usize {
    debug_assert_eq!(a.len(), b.len());
    let (wide_a, tail_a) = a.as_chunks::<32>();
    let (wide_b, tail_b) = b.as_chunks::<32>();
    let base = wide_a.len() * 32;
    let (chunks_a, rem_a) = tail_a.as_chunks::<8>();
    let (chunks_b, rem_b) = tail_b.as_chunks::<8>();
    let rem_base = base + chunks_a.len() * 8;
    if let Some(off) = rem_a.iter().zip(rem_b).rposition(|(x, y)| x != y) {
        return rem_base + off;
    }
    for (i, (ca, cb)) in chunks_a.iter().zip(chunks_b).enumerate().rev() {
        let diff = u64::from_le_bytes(*ca) ^ u64::from_le_bytes(*cb);
        if diff != 0 {
            return base + i * 8 + (7 - (diff.leading_zeros() as usize / 8));
        }
    }
    for (i, (ba, bb)) in wide_a.iter().zip(wide_b).enumerate().rev() {
        let [a0, a1, a2, a3] = load_le_u64_4(ba);
        let [b0, b1, b2, b3] = load_le_u64_4(bb);
        let d0 = a0 ^ b0;
        let d1 = a1 ^ b1;
        let d2 = a2 ^ b2;
        let d3 = a3 ^ b3;
        if (d0 | d1 | d2 | d3) != 0 {
            let block_base = i * 32;
            if d3 != 0 {
                return block_base + 24 + (7 - (d3.leading_zeros() as usize / 8));
            }
            if d2 != 0 {
                return block_base + 16 + (7 - (d2.leading_zeros() as usize / 8));
            }
            if d1 != 0 {
                return block_base + 8 + (7 - (d1.leading_zeros() as usize / 8));
            }
            return block_base + (7 - (d0.leading_zeros() as usize / 8));
        }
    }
    unreachable!("slices differed")
}

/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn first_not_byte_avx2(bytes: &[u8], fill: u8) -> Option<usize> {
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8,
        _mm256_set1_epi8,
    };
    let n = bytes.len();
    let ptr = bytes.as_ptr();
    let vfill = _mm256_set1_epi8(fill as i8);
    let mut i = 0usize;
    while i + 128 <= n {
        // SAFETY: `i + 128 <= bytes.len()` ensures all four 32-byte unaligned loads are in bounds.
        let (eq0, eq1, eq2, eq3) = unsafe {
            (
                _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i).cast::<__m256i>()), vfill),
                _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i + 32).cast::<__m256i>()), vfill),
                _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i + 64).cast::<__m256i>()), vfill),
                _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i + 96).cast::<__m256i>()), vfill),
            )
        };
        let all = _mm256_and_si256(_mm256_and_si256(eq0, eq1), _mm256_and_si256(eq2, eq3));
        if _mm256_movemask_epi8(all) != -1i32 {
            let m0 = !(_mm256_movemask_epi8(eq0) as u32);
            if m0 != 0 {
                return Some(i + m0.trailing_zeros() as usize);
            }
            let m1 = !(_mm256_movemask_epi8(eq1) as u32);
            if m1 != 0 {
                return Some(i + 32 + m1.trailing_zeros() as usize);
            }
            let m2 = !(_mm256_movemask_epi8(eq2) as u32);
            if m2 != 0 {
                return Some(i + 64 + m2.trailing_zeros() as usize);
            }
            let m3 = !(_mm256_movemask_epi8(eq3) as u32);
            return Some(i + 96 + m3.trailing_zeros() as usize);
        }
        i += 128;
    }
    while i + 32 <= n {
        // SAFETY: `i + 32 <= bytes.len()` ensures the 32-byte unaligned load is in bounds.
        let eq =
            unsafe { _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i).cast::<__m256i>()), vfill) };
        let m = !(_mm256_movemask_epi8(eq) as u32);
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
        i += 32;
    }
    first_not_byte_scalar(&bytes[i..], fill).map(|off| i + off)
}

/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn last_not_byte_avx2(bytes: &[u8], fill: u8) -> usize {
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8,
        _mm256_set1_epi8,
    };
    let ptr = bytes.as_ptr();
    let vfill = _mm256_set1_epi8(fill as i8);
    let mut rem = bytes.len();
    while rem >= 128 {
        let base = rem - 128;
        // SAFETY: `base + 128 == rem <= bytes.len()` ensures all four 32-byte loads are in bounds.
        let (eq3, eq2, eq1, eq0) = unsafe {
            (
                _mm256_cmpeq_epi8(
                    _mm256_loadu_si256(ptr.add(base + 96).cast::<__m256i>()),
                    vfill,
                ),
                _mm256_cmpeq_epi8(
                    _mm256_loadu_si256(ptr.add(base + 64).cast::<__m256i>()),
                    vfill,
                ),
                _mm256_cmpeq_epi8(
                    _mm256_loadu_si256(ptr.add(base + 32).cast::<__m256i>()),
                    vfill,
                ),
                _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(base).cast::<__m256i>()), vfill),
            )
        };
        let all = _mm256_and_si256(_mm256_and_si256(eq0, eq1), _mm256_and_si256(eq2, eq3));
        if _mm256_movemask_epi8(all) != -1i32 {
            let m3 = !(_mm256_movemask_epi8(eq3) as u32);
            if m3 != 0 {
                return base + 96 + (31 - m3.leading_zeros() as usize);
            }
            let m2 = !(_mm256_movemask_epi8(eq2) as u32);
            if m2 != 0 {
                return base + 64 + (31 - m2.leading_zeros() as usize);
            }
            let m1 = !(_mm256_movemask_epi8(eq1) as u32);
            if m1 != 0 {
                return base + 32 + (31 - m1.leading_zeros() as usize);
            }
            let m0 = !(_mm256_movemask_epi8(eq0) as u32);
            return base + (31 - m0.leading_zeros() as usize);
        }
        rem = base;
    }
    while rem >= 32 {
        let base = rem - 32;
        // SAFETY: `base + 32 == rem <= bytes.len()` ensures the 32-byte load is in bounds.
        let eq = unsafe {
            _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(base).cast::<__m256i>()), vfill)
        };
        let m = !(_mm256_movemask_epi8(eq) as u32);
        if m != 0 {
            return base + (31 - m.leading_zeros() as usize);
        }
        rem = base;
    }
    last_not_byte_scalar(&bytes[..rem], fill)
}

/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")` and `a.len() == b.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn first_diff_bytes_avx2(a: &[u8], b: &[u8]) -> Option<usize> {
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8,
    };
    let n = a.len().min(b.len());
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0usize;
    while i + 128 <= n {
        // SAFETY: `i + 128 <= n <= a.len().min(b.len())` ensures all loads are in bounds.
        let (eq0, eq1, eq2, eq3) = unsafe {
            (
                _mm256_cmpeq_epi8(
                    _mm256_loadu_si256(pa.add(i).cast::<__m256i>()),
                    _mm256_loadu_si256(pb.add(i).cast::<__m256i>()),
                ),
                _mm256_cmpeq_epi8(
                    _mm256_loadu_si256(pa.add(i + 32).cast::<__m256i>()),
                    _mm256_loadu_si256(pb.add(i + 32).cast::<__m256i>()),
                ),
                _mm256_cmpeq_epi8(
                    _mm256_loadu_si256(pa.add(i + 64).cast::<__m256i>()),
                    _mm256_loadu_si256(pb.add(i + 64).cast::<__m256i>()),
                ),
                _mm256_cmpeq_epi8(
                    _mm256_loadu_si256(pa.add(i + 96).cast::<__m256i>()),
                    _mm256_loadu_si256(pb.add(i + 96).cast::<__m256i>()),
                ),
            )
        };
        let all = _mm256_and_si256(_mm256_and_si256(eq0, eq1), _mm256_and_si256(eq2, eq3));
        if _mm256_movemask_epi8(all) != -1i32 {
            let m0 = !(_mm256_movemask_epi8(eq0) as u32);
            if m0 != 0 {
                return Some(i + m0.trailing_zeros() as usize);
            }
            let m1 = !(_mm256_movemask_epi8(eq1) as u32);
            if m1 != 0 {
                return Some(i + 32 + m1.trailing_zeros() as usize);
            }
            let m2 = !(_mm256_movemask_epi8(eq2) as u32);
            if m2 != 0 {
                return Some(i + 64 + m2.trailing_zeros() as usize);
            }
            let m3 = !(_mm256_movemask_epi8(eq3) as u32);
            return Some(i + 96 + m3.trailing_zeros() as usize);
        }
        i += 128;
    }
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n <= a.len().min(b.len())` ensures both 32-byte loads are in bounds.
        let eq = unsafe {
            _mm256_cmpeq_epi8(
                _mm256_loadu_si256(pa.add(i).cast::<__m256i>()),
                _mm256_loadu_si256(pb.add(i).cast::<__m256i>()),
            )
        };
        let m = !(_mm256_movemask_epi8(eq) as u32);
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
        i += 32;
    }
    first_diff_bytes_scalar(&a[i..n], &b[i..n]).map(|off| i + off)
}

/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")` and `a.len() == b.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn last_diff_bytes_avx2(a: &[u8], b: &[u8]) -> usize {
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8,
    };
    let n = a.len().min(b.len());
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut rem = n;
    while rem >= 128 {
        let base = rem - 128;
        // SAFETY: `base + 128 == rem <= n <= a.len().min(b.len())` ensures all loads are in bounds.
        let (eq3, eq2, eq1, eq0) = unsafe {
            (
                _mm256_cmpeq_epi8(
                    _mm256_loadu_si256(pa.add(base + 96).cast::<__m256i>()),
                    _mm256_loadu_si256(pb.add(base + 96).cast::<__m256i>()),
                ),
                _mm256_cmpeq_epi8(
                    _mm256_loadu_si256(pa.add(base + 64).cast::<__m256i>()),
                    _mm256_loadu_si256(pb.add(base + 64).cast::<__m256i>()),
                ),
                _mm256_cmpeq_epi8(
                    _mm256_loadu_si256(pa.add(base + 32).cast::<__m256i>()),
                    _mm256_loadu_si256(pb.add(base + 32).cast::<__m256i>()),
                ),
                _mm256_cmpeq_epi8(
                    _mm256_loadu_si256(pa.add(base).cast::<__m256i>()),
                    _mm256_loadu_si256(pb.add(base).cast::<__m256i>()),
                ),
            )
        };
        let all = _mm256_and_si256(_mm256_and_si256(eq0, eq1), _mm256_and_si256(eq2, eq3));
        if _mm256_movemask_epi8(all) != -1i32 {
            let m3 = !(_mm256_movemask_epi8(eq3) as u32);
            if m3 != 0 {
                return base + 96 + (31 - m3.leading_zeros() as usize);
            }
            let m2 = !(_mm256_movemask_epi8(eq2) as u32);
            if m2 != 0 {
                return base + 64 + (31 - m2.leading_zeros() as usize);
            }
            let m1 = !(_mm256_movemask_epi8(eq1) as u32);
            if m1 != 0 {
                return base + 32 + (31 - m1.leading_zeros() as usize);
            }
            let m0 = !(_mm256_movemask_epi8(eq0) as u32);
            return base + (31 - m0.leading_zeros() as usize);
        }
        rem = base;
    }
    while rem >= 32 {
        let base = rem - 32;
        // SAFETY: `base + 32 == rem <= n <= a.len().min(b.len())` ensures both loads are in bounds.
        let eq = unsafe {
            _mm256_cmpeq_epi8(
                _mm256_loadu_si256(pa.add(base).cast::<__m256i>()),
                _mm256_loadu_si256(pb.add(base).cast::<__m256i>()),
            )
        };
        let m = !(_mm256_movemask_epi8(eq) as u32);
        if m != 0 {
            return base + (31 - m.leading_zeros() as usize);
        }
        rem = base;
    }
    last_diff_bytes_scalar(&a[..rem], &b[..rem])
}

#[inline]
pub(in crate::serve) fn first_not_byte(bytes: &[u8], fill: u8) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    if bytes.len() >= 32 && has_avx2() {
        // SAFETY: `has_avx2()` confirmed CPU support for AVX2.
        return unsafe { first_not_byte_avx2(bytes, fill) };
    }
    first_not_byte_scalar(bytes, fill)
}

#[inline]
pub(in crate::serve) fn last_not_byte(bytes: &[u8], fill: u8) -> usize {
    #[cfg(target_arch = "x86_64")]
    if bytes.len() >= 32 && has_avx2() {
        // SAFETY: `has_avx2()` confirmed CPU support for AVX2.
        return unsafe { last_not_byte_avx2(bytes, fill) };
    }
    last_not_byte_scalar(bytes, fill)
}

#[inline]
pub(in crate::serve) fn first_diff_bytes(a: &[u8], b: &[u8]) -> Option<usize> {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if a.len() >= 32 && has_avx2() {
        // SAFETY: `has_avx2()` confirmed CPU support for AVX2 and `a.len() == b.len()`.
        return unsafe { first_diff_bytes_avx2(a, b) };
    }
    if a.len() >= 64 && a == b {
        return None;
    }
    first_diff_bytes_scalar(a, b)
}

#[inline]
pub(in crate::serve) fn last_diff_bytes(a: &[u8], b: &[u8]) -> usize {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if a.len() >= 32 && has_avx2() {
        // SAFETY: `has_avx2()` confirmed CPU support for AVX2 and `a.len() == b.len()`.
        return unsafe { last_diff_bytes_avx2(a, b) };
    }
    last_diff_bytes_scalar(a, b)
}

#[inline]
pub(in crate::serve) fn is_all_byte(bytes: &[u8], target: u8) -> bool {
    first_not_byte(bytes, target).is_none()
}

#[inline]
fn first_not_u32_scalar(words: &[u32], fill: u32) -> Option<usize> {
    words.iter().position(|&w| w != fill)
}

#[inline]
fn last_not_u32_scalar(words: &[u32], fill: u32) -> usize {
    words
        .iter()
        .rposition(|&w| w != fill)
        .expect("slice contained a non-fill word")
}

#[inline]
fn first_diff_u32_scalar(a: &[u32], b: &[u32]) -> Option<usize> {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).position(|(x, y)| x != y)
}

#[inline]
fn last_diff_u32_scalar(a: &[u32], b: &[u32]) -> usize {
    debug_assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .rposition(|(x, y)| x != y)
        .expect("slices differed")
}

/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn first_not_u32_avx2(words: &[u32], fill: u32) -> Option<usize> {
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_cmpeq_epi32, _mm256_loadu_si256, _mm256_movemask_epi8,
        _mm256_set1_epi32,
    };
    let n = words.len();
    let ptr = words.as_ptr();
    let vfill = _mm256_set1_epi32(fill as i32);
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= words.len()` guarantees 128 bytes readable from `ptr.add(i)`.
        let (eq0, eq1, eq2, eq3) = unsafe {
            (
                _mm256_cmpeq_epi32(_mm256_loadu_si256(ptr.add(i).cast::<__m256i>()), vfill),
                _mm256_cmpeq_epi32(_mm256_loadu_si256(ptr.add(i + 8).cast::<__m256i>()), vfill),
                _mm256_cmpeq_epi32(_mm256_loadu_si256(ptr.add(i + 16).cast::<__m256i>()), vfill),
                _mm256_cmpeq_epi32(_mm256_loadu_si256(ptr.add(i + 24).cast::<__m256i>()), vfill),
            )
        };
        let all = _mm256_and_si256(_mm256_and_si256(eq0, eq1), _mm256_and_si256(eq2, eq3));
        if _mm256_movemask_epi8(all) != -1i32 {
            let m0 = !(_mm256_movemask_epi8(eq0) as u32);
            if m0 != 0 {
                return Some(i + (m0.trailing_zeros() as usize >> 2));
            }
            let m1 = !(_mm256_movemask_epi8(eq1) as u32);
            if m1 != 0 {
                return Some(i + 8 + (m1.trailing_zeros() as usize >> 2));
            }
            let m2 = !(_mm256_movemask_epi8(eq2) as u32);
            if m2 != 0 {
                return Some(i + 16 + (m2.trailing_zeros() as usize >> 2));
            }
            let m3 = !(_mm256_movemask_epi8(eq3) as u32);
            return Some(i + 24 + (m3.trailing_zeros() as usize >> 2));
        }
        i += 32;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= words.len()` guarantees 32 bytes readable from `ptr.add(i)`.
        let eq =
            unsafe { _mm256_cmpeq_epi32(_mm256_loadu_si256(ptr.add(i).cast::<__m256i>()), vfill) };
        let m = !(_mm256_movemask_epi8(eq) as u32);
        if m != 0 {
            return Some(i + (m.trailing_zeros() as usize >> 2));
        }
        i += 8;
    }
    first_not_u32_scalar(&words[i..], fill).map(|off| i + off)
}

/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")` and that `words` contains a non-`fill` word.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn last_not_u32_avx2(words: &[u32], fill: u32) -> usize {
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_cmpeq_epi32, _mm256_loadu_si256, _mm256_movemask_epi8,
        _mm256_set1_epi32,
    };
    let ptr = words.as_ptr();
    let vfill = _mm256_set1_epi32(fill as i32);
    let mut rem = words.len();
    while rem >= 32 {
        let base = rem - 32;
        // SAFETY: `base + 32 == rem <= words.len()` guarantees 128 bytes readable from `ptr.add(base)`.
        let (eq3, eq2, eq1, eq0) = unsafe {
            (
                _mm256_cmpeq_epi32(
                    _mm256_loadu_si256(ptr.add(base + 24).cast::<__m256i>()),
                    vfill,
                ),
                _mm256_cmpeq_epi32(
                    _mm256_loadu_si256(ptr.add(base + 16).cast::<__m256i>()),
                    vfill,
                ),
                _mm256_cmpeq_epi32(
                    _mm256_loadu_si256(ptr.add(base + 8).cast::<__m256i>()),
                    vfill,
                ),
                _mm256_cmpeq_epi32(_mm256_loadu_si256(ptr.add(base).cast::<__m256i>()), vfill),
            )
        };
        let all = _mm256_and_si256(_mm256_and_si256(eq0, eq1), _mm256_and_si256(eq2, eq3));
        if _mm256_movemask_epi8(all) != -1i32 {
            let m3 = !(_mm256_movemask_epi8(eq3) as u32);
            if m3 != 0 {
                return base + 24 + ((31 - m3.leading_zeros() as usize) >> 2);
            }
            let m2 = !(_mm256_movemask_epi8(eq2) as u32);
            if m2 != 0 {
                return base + 16 + ((31 - m2.leading_zeros() as usize) >> 2);
            }
            let m1 = !(_mm256_movemask_epi8(eq1) as u32);
            if m1 != 0 {
                return base + 8 + ((31 - m1.leading_zeros() as usize) >> 2);
            }
            let m0 = !(_mm256_movemask_epi8(eq0) as u32);
            return base + ((31 - m0.leading_zeros() as usize) >> 2);
        }
        rem = base;
    }
    while rem >= 8 {
        let base = rem - 8;
        // SAFETY: `base + 8 == rem <= words.len()` guarantees 32 bytes readable from `ptr.add(base)`.
        let eq = unsafe {
            _mm256_cmpeq_epi32(_mm256_loadu_si256(ptr.add(base).cast::<__m256i>()), vfill)
        };
        let m = !(_mm256_movemask_epi8(eq) as u32);
        if m != 0 {
            return base + ((31 - m.leading_zeros() as usize) >> 2);
        }
        rem = base;
    }
    last_not_u32_scalar(&words[..rem], fill)
}

/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")` and `a.len() == b.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn first_diff_u32_avx2(a: &[u32], b: &[u32]) -> Option<usize> {
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_cmpeq_epi32, _mm256_loadu_si256, _mm256_movemask_epi8,
    };
    let n = a.len().min(b.len());
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n <= a.len().min(b.len())` guarantees all loads are in bounds.
        let (eq0, eq1, eq2, eq3) = unsafe {
            (
                _mm256_cmpeq_epi32(
                    _mm256_loadu_si256(pa.add(i).cast::<__m256i>()),
                    _mm256_loadu_si256(pb.add(i).cast::<__m256i>()),
                ),
                _mm256_cmpeq_epi32(
                    _mm256_loadu_si256(pa.add(i + 8).cast::<__m256i>()),
                    _mm256_loadu_si256(pb.add(i + 8).cast::<__m256i>()),
                ),
                _mm256_cmpeq_epi32(
                    _mm256_loadu_si256(pa.add(i + 16).cast::<__m256i>()),
                    _mm256_loadu_si256(pb.add(i + 16).cast::<__m256i>()),
                ),
                _mm256_cmpeq_epi32(
                    _mm256_loadu_si256(pa.add(i + 24).cast::<__m256i>()),
                    _mm256_loadu_si256(pb.add(i + 24).cast::<__m256i>()),
                ),
            )
        };
        let all = _mm256_and_si256(_mm256_and_si256(eq0, eq1), _mm256_and_si256(eq2, eq3));
        if _mm256_movemask_epi8(all) != -1i32 {
            let m0 = !(_mm256_movemask_epi8(eq0) as u32);
            if m0 != 0 {
                return Some(i + (m0.trailing_zeros() as usize >> 2));
            }
            let m1 = !(_mm256_movemask_epi8(eq1) as u32);
            if m1 != 0 {
                return Some(i + 8 + (m1.trailing_zeros() as usize >> 2));
            }
            let m2 = !(_mm256_movemask_epi8(eq2) as u32);
            if m2 != 0 {
                return Some(i + 16 + (m2.trailing_zeros() as usize >> 2));
            }
            let m3 = !(_mm256_movemask_epi8(eq3) as u32);
            return Some(i + 24 + (m3.trailing_zeros() as usize >> 2));
        }
        i += 32;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n <= a.len().min(b.len())` guarantees both 32-byte loads are in bounds.
        let eq = unsafe {
            _mm256_cmpeq_epi32(
                _mm256_loadu_si256(pa.add(i).cast::<__m256i>()),
                _mm256_loadu_si256(pb.add(i).cast::<__m256i>()),
            )
        };
        let m = !(_mm256_movemask_epi8(eq) as u32);
        if m != 0 {
            return Some(i + (m.trailing_zeros() as usize >> 2));
        }
        i += 8;
    }
    first_diff_u32_scalar(&a[i..n], &b[i..n]).map(|off| i + off)
}

/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")`, `a.len() == b.len()`, and `a != b`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn last_diff_u32_avx2(a: &[u32], b: &[u32]) -> usize {
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_cmpeq_epi32, _mm256_loadu_si256, _mm256_movemask_epi8,
    };
    let n = a.len().min(b.len());
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut rem = n;
    while rem >= 32 {
        let base = rem - 32;
        // SAFETY: `base + 32 == rem <= n <= a.len().min(b.len())` guarantees all loads are in bounds.
        let (eq3, eq2, eq1, eq0) = unsafe {
            (
                _mm256_cmpeq_epi32(
                    _mm256_loadu_si256(pa.add(base + 24).cast::<__m256i>()),
                    _mm256_loadu_si256(pb.add(base + 24).cast::<__m256i>()),
                ),
                _mm256_cmpeq_epi32(
                    _mm256_loadu_si256(pa.add(base + 16).cast::<__m256i>()),
                    _mm256_loadu_si256(pb.add(base + 16).cast::<__m256i>()),
                ),
                _mm256_cmpeq_epi32(
                    _mm256_loadu_si256(pa.add(base + 8).cast::<__m256i>()),
                    _mm256_loadu_si256(pb.add(base + 8).cast::<__m256i>()),
                ),
                _mm256_cmpeq_epi32(
                    _mm256_loadu_si256(pa.add(base).cast::<__m256i>()),
                    _mm256_loadu_si256(pb.add(base).cast::<__m256i>()),
                ),
            )
        };
        let all = _mm256_and_si256(_mm256_and_si256(eq0, eq1), _mm256_and_si256(eq2, eq3));
        if _mm256_movemask_epi8(all) != -1i32 {
            let m3 = !(_mm256_movemask_epi8(eq3) as u32);
            if m3 != 0 {
                return base + 24 + ((31 - m3.leading_zeros() as usize) >> 2);
            }
            let m2 = !(_mm256_movemask_epi8(eq2) as u32);
            if m2 != 0 {
                return base + 16 + ((31 - m2.leading_zeros() as usize) >> 2);
            }
            let m1 = !(_mm256_movemask_epi8(eq1) as u32);
            if m1 != 0 {
                return base + 8 + ((31 - m1.leading_zeros() as usize) >> 2);
            }
            let m0 = !(_mm256_movemask_epi8(eq0) as u32);
            return base + ((31 - m0.leading_zeros() as usize) >> 2);
        }
        rem = base;
    }
    while rem >= 8 {
        let base = rem - 8;
        // SAFETY: `base + 8 == rem <= n <= a.len().min(b.len())` guarantees both loads are in bounds.
        let eq = unsafe {
            _mm256_cmpeq_epi32(
                _mm256_loadu_si256(pa.add(base).cast::<__m256i>()),
                _mm256_loadu_si256(pb.add(base).cast::<__m256i>()),
            )
        };
        let m = !(_mm256_movemask_epi8(eq) as u32);
        if m != 0 {
            return base + ((31 - m.leading_zeros() as usize) >> 2);
        }
        rem = base;
    }
    last_diff_u32_scalar(&a[..rem], &b[..rem])
}

#[inline]
pub(in crate::serve) fn first_not_u32(words: &[u32], fill: u32) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    if words.len() >= 8 && has_avx2() {
        // SAFETY: `has_avx2()` confirmed CPU support for AVX2.
        return unsafe { first_not_u32_avx2(words, fill) };
    }
    first_not_u32_scalar(words, fill)
}

#[inline]
pub(in crate::serve) fn last_not_u32(words: &[u32], fill: u32) -> usize {
    #[cfg(target_arch = "x86_64")]
    if words.len() >= 8 && has_avx2() {
        // SAFETY: `has_avx2()` confirmed CPU support for AVX2.
        return unsafe { last_not_u32_avx2(words, fill) };
    }
    last_not_u32_scalar(words, fill)
}

#[inline]
pub(in crate::serve) fn is_all_u32(words: &[u32], fill: u32) -> bool {
    first_not_u32(words, fill).is_none()
}

#[inline]
pub(in crate::serve) fn first_diff_u32(a: &[u32], b: &[u32]) -> Option<usize> {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if a.len() >= 8 && has_avx2() {
        // SAFETY: `has_avx2()` confirmed CPU support for AVX2 and `a.len() == b.len()`.
        return unsafe { first_diff_u32_avx2(a, b) };
    }
    first_diff_u32_scalar(a, b)
}

#[inline]
pub(in crate::serve) fn last_diff_u32(a: &[u32], b: &[u32]) -> usize {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if a.len() >= 8 && has_avx2() {
        // SAFETY: `has_avx2()` confirmed CPU support for AVX2 and `a.len() == b.len()`.
        return unsafe { last_diff_u32_avx2(a, b) };
    }
    last_diff_u32_scalar(a, b)
}

/// Minimal differing `u32` word range `lo..hi` between equal-length slices `a`
/// and `b`, or `None` if identical.
#[inline]
pub(in crate::serve) fn changed_words_u32(a: &[u32], b: &[u32]) -> Option<std::ops::Range<usize>> {
    debug_assert_eq!(a.len(), b.len());
    let first = first_diff_u32(a, b)?;
    let last = first + last_diff_u32(&a[first..], &b[first..]) + 1;
    Some(first..last)
}

/// Minimal differing `u32` word range `lo..hi` of `words` relative to a uniform
/// `fill` word (e.g. `u32::MAX` or `0`), eliminating `&all_ones` memory reads.
#[inline]
pub(in crate::serve) fn changed_words_vs_fill_u32(
    words: &[u32],
    fill: u32,
) -> Option<std::ops::Range<usize>> {
    let first = first_not_u32(words, fill)?;
    let last = first + last_not_u32(&words[first..], fill) + 1;
    Some(first..last)
}

/// Minimal differing `u32` word range `(lo_w, hi_w)` between little-endian
/// byte image `prev_le` and `mask` (`prev_le.len() == mask.len() * 4`).
#[inline]
pub(in crate::serve) fn changed_u32_le_bytes_vs_words(
    prev_le: &[u8],
    mask: &[u32],
) -> Option<(usize, usize)> {
    debug_assert_eq!(prev_le.len(), mask.len() * 4);
    if mask.is_empty() {
        return None;
    }
    #[cfg(target_endian = "little")]
    {
        // SAFETY: On little-endian targets `u32` has identical byte layout to
        // little-endian bytes and `mask.len() * 4` matches its byte span.
        let mask_bytes =
            unsafe { std::slice::from_raw_parts(mask.as_ptr().cast::<u8>(), prev_le.len()) };
        let first_byte = first_diff_bytes(prev_le, mask_bytes)?;
        let first_w = first_byte >> 2;
        let tail_start = first_w << 2;
        let last_rel_byte = last_diff_bytes(&prev_le[tail_start..], &mask_bytes[tail_start..]);
        Some((first_w, first_w + (last_rel_byte >> 2) + 1))
    }
    #[cfg(not(target_endian = "little"))]
    {
        let (chunks, _) = prev_le.as_chunks::<4>();
        let first = chunks
            .iter()
            .zip(mask)
            .position(|(c, &m)| u32::from_le_bytes(*c) != m)?;
        let last = first
            + chunks[first..]
                .iter()
                .zip(&mask[first..])
                .rposition(|(c, &m)| u32::from_le_bytes(*c) != m)
                .expect("at least one word differed")
            + 1;
        Some((first, last))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx2_and_scalar_diff_and_not_byte_match_across_lengths_and_offsets() {
        for fill in [0x00u8, 0x5Au8, 0xFFu8] {
            for len in [
                0usize, 1, 7, 8, 15, 31, 32, 33, 63, 64, 95, 127, 128, 129, 255, 256, 257, 300,
                512, 16_384,
            ] {
                let a = vec![fill; len];
                assert_eq!(first_not_byte(&a, fill), first_not_byte_scalar(&a, fill));
                assert!(is_all_byte(&a, fill));
                assert_eq!(first_diff_bytes(&a, &a), first_diff_bytes_scalar(&a, &a));
                assert_eq!(first_diff_bytes(&a, &a), None);
                if len == 0 {
                    continue;
                }
                let mut probe_offsets = vec![0usize, len - 1, len / 2];
                for edge in [1, 7, 8, 31, 32, 33, 63, 64, 95, 96, 127, 128, 129, 255, 256] {
                    if edge < len {
                        probe_offsets.push(edge);
                        probe_offsets.push(len - 1 - edge);
                    }
                }
                probe_offsets.sort_unstable();
                probe_offsets.dedup();
                for &pos in &probe_offsets {
                    let mut b = a.clone();
                    b[pos] = fill ^ 0x01;
                    assert_eq!(
                        first_not_byte(&b, fill),
                        Some(pos),
                        "first_not_byte len={len} pos={pos} fill={fill:#x}"
                    );
                    assert_eq!(
                        first_not_byte(&b, fill),
                        first_not_byte_scalar(&b, fill),
                        "first_not_byte scalar parity len={len} pos={pos}"
                    );
                    assert_eq!(
                        last_not_byte(&b, fill),
                        pos,
                        "last_not_byte len={len} pos={pos} fill={fill:#x}"
                    );
                    assert_eq!(
                        last_not_byte(&b, fill),
                        last_not_byte_scalar(&b, fill),
                        "last_not_byte scalar parity len={len} pos={pos}"
                    );
                    assert_eq!(
                        first_diff_bytes(&a, &b),
                        Some(pos),
                        "first_diff_bytes len={len} pos={pos}"
                    );
                    assert_eq!(
                        first_diff_bytes(&a, &b),
                        first_diff_bytes_scalar(&a, &b),
                        "first_diff_bytes scalar parity len={len} pos={pos}"
                    );
                    assert_eq!(
                        last_diff_bytes(&a, &b),
                        pos,
                        "last_diff_bytes len={len} pos={pos}"
                    );
                    assert_eq!(
                        last_diff_bytes(&a, &b),
                        last_diff_bytes_scalar(&a, &b),
                        "last_diff_bytes scalar parity len={len} pos={pos}"
                    );
                }
                if len >= 2 {
                    let mut b = a.clone();
                    let p0 = len / 5;
                    let p1 = (len * 4 / 5).max(p0 + 1).min(len - 1);
                    b[p0] = fill ^ 0x33;
                    b[p1] = fill ^ 0x77;
                    assert_eq!(first_not_byte(&b, fill), Some(p0));
                    assert_eq!(last_not_byte(&b, fill), p1);
                    assert_eq!(first_diff_bytes(&a, &b), Some(p0));
                    assert_eq!(last_diff_bytes(&a, &b), p1);
                }
            }
        }
        // Exercise unaligned starting addresses (1..32 byte misalignment).
        let base_a = vec![0xFFu8; 600];
        let mut base_b = base_a.clone();
        base_b[301] = 0xAA;
        base_b[444] = 0x55;
        for skew in 1..32 {
            let a = &base_a[skew..skew + 512];
            let b = &base_b[skew..skew + 512];
            assert_eq!(first_not_byte(b, 0xFF), Some(301 - skew));
            assert_eq!(last_not_byte(b, 0xFF), 444 - skew);
            assert_eq!(first_diff_bytes(a, b), Some(301 - skew));
            assert_eq!(last_diff_bytes(a, b), 444 - skew);
        }
    }

    #[test]
    fn avx2_and_scalar_u32_word_diff_and_fill_match_across_lengths_and_offsets() {
        for fill in [0u32, 0xA55A_1234, u32::MAX] {
            for len in [
                0usize, 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 257,
                4_096,
            ] {
                let a = vec![fill; len];
                let a_le: Vec<u8> = a.iter().flat_map(|w| w.to_le_bytes()).collect();
                assert!(is_all_u32(&a, fill));
                assert_eq!(changed_words_vs_fill_u32(&a, fill), None);
                assert_eq!(changed_words_u32(&a, &a), None);
                assert_eq!(changed_u32_le_bytes_vs_words(&a_le, &a), None);
                if len == 0 {
                    continue;
                }
                let mut probes = vec![0usize, len - 1, len / 2];
                for edge in [1, 7, 8, 9, 15, 16, 31, 32, 33, 63, 64] {
                    if edge < len {
                        probes.push(edge);
                        probes.push(len - 1 - edge);
                    }
                }
                probes.sort_unstable();
                probes.dedup();
                for &pos in &probes {
                    let mut b = a.clone();
                    // Test differences in each of the 4 bytes of the word.
                    for shift in [0u32, 8, 16, 24] {
                        b[pos] = fill ^ (1u32 << shift);
                        assert!(!is_all_u32(&b, fill));
                        assert_eq!(
                            changed_words_vs_fill_u32(&b, fill),
                            Some(pos..pos + 1),
                            "vs_fill len={len} pos={pos} shift={shift}"
                        );
                        assert_eq!(
                            changed_words_u32(&a, &b),
                            Some(pos..pos + 1),
                            "u32 diff len={len} pos={pos} shift={shift}"
                        );
                        assert_eq!(
                            changed_u32_le_bytes_vs_words(&a_le, &b),
                            Some((pos, pos + 1)),
                            "le_bytes_vs_words len={len} pos={pos} shift={shift}"
                        );
                    }
                }
                if len >= 2 {
                    let mut b = a.clone();
                    let p0 = len / 5;
                    let p1 = (len * 4 / 5).max(p0 + 1).min(len - 1);
                    b[p0] = fill ^ 0x0000_0001;
                    b[p1] = fill ^ 0x8000_0000;
                    assert_eq!(changed_words_vs_fill_u32(&b, fill), Some(p0..p1 + 1));
                    assert_eq!(changed_words_u32(&a, &b), Some(p0..p1 + 1));
                    assert_eq!(changed_u32_le_bytes_vs_words(&a_le, &b), Some((p0, p1 + 1)));
                }
            }
        }
    }

    #[test]
    #[ignore = "CPU A/B microbenchmark for AVX2 u32 grammar-mask diffing and dense resident scanners"]
    fn bench_simd_diff_u32_and_dense_resident() {
        // 128K-word (512 KiB) packed grammar mask (16 columns x 8K vocab words).
        let n_words = 131_072usize;
        let all_ones = vec![u32::MAX; n_words];
        let mut mask = vec![u32::MAX; n_words];
        mask[12_345] = 0xFFFF_FFFE;
        mask[118_765] = 0x7FFF_FFFF;
        let mut prev = mask.clone();
        prev[50_000] = 0x1234_5678;
        prev[80_000] = 0x8765_4321;
        let prev_le: Vec<u8> = prev.iter().flat_map(|w| w.to_le_bytes()).collect();

        fn old_changed_words_chunk64(
            previous: &[u32],
            next: &[u32],
        ) -> Option<std::ops::Range<usize>> {
            const CHUNK: usize = 64;
            let mut start = 0usize;
            while start < previous.len() {
                let end = (start + CHUNK).min(previous.len());
                if previous[start..end] != next[start..end] {
                    start += previous[start..end]
                        .iter()
                        .zip(&next[start..end])
                        .position(|(a, b)| a != b)
                        .unwrap();
                    break;
                }
                start = end;
            }
            if start == previous.len() {
                return None;
            }
            let mut end = previous.len();
            while end > start {
                let s = end.saturating_sub(CHUNK).max(start);
                if previous[s..end] != next[s..end] {
                    let rel = previous[s..end]
                        .iter()
                        .zip(&next[s..end])
                        .rposition(|(a, b)| a != b)
                        .unwrap();
                    end = s + rel + 1;
                    break;
                }
                end = s;
            }
            Some(start..end)
        }

        fn old_dense_diff_u32_scalar(prev_le: &[u8], mask: &[u32]) -> Option<(usize, usize)> {
            let (chunks, _) = prev_le.as_chunks::<4>();
            let first = chunks
                .iter()
                .zip(mask)
                .position(|(c, &m)| u32::from_le_bytes(*c) != m)?;
            let last = first
                + chunks[first..]
                    .iter()
                    .zip(&mask[first..])
                    .rposition(|(c, &m)| u32::from_le_bytes(*c) != m)
                    .unwrap()
                + 1;
            Some((first, last))
        }

        let iters = 2_000u32;

        // 1) All-ones uniform scan (`is_all_u32` vs scalar `iter().all()`).
        let mut uni_new_ns = 0.0f64;
        let mut uni_old_ns = 0.0f64;
        for _ in 0..20 {
            let t0 = std::time::Instant::now();
            for _ in 0..(iters / 20) {
                assert!(is_all_u32(std::hint::black_box(&all_ones), u32::MAX));
            }
            uni_new_ns += t0.elapsed().as_secs_f64() * 1e9;
            let t1 = std::time::Instant::now();
            for _ in 0..(iters / 20) {
                assert!(std::hint::black_box(&all_ones)
                    .iter()
                    .all(|&w| w == u32::MAX));
            }
            uni_old_ns += t1.elapsed().as_secs_f64() * 1e9;
        }
        let uni_new_us = uni_new_ns / (1e3 * f64::from(iters));
        let uni_old_us = uni_old_ns / (1e3 * f64::from(iters));

        // 2) `changed_words_vs_fill_u32` (zero `&all_ones` read) vs old `changed_words(&all_ones, &mask)`.
        let mut fill_new_ns = 0.0f64;
        let mut fill_old_ns = 0.0f64;
        for _ in 0..20 {
            let t0 = std::time::Instant::now();
            for _ in 0..(iters / 20) {
                let r = changed_words_vs_fill_u32(std::hint::black_box(&mask), u32::MAX);
                std::hint::black_box(r);
            }
            fill_new_ns += t0.elapsed().as_secs_f64() * 1e9;
            let t1 = std::time::Instant::now();
            for _ in 0..(iters / 20) {
                let r = old_changed_words_chunk64(
                    std::hint::black_box(&all_ones),
                    std::hint::black_box(&mask),
                );
                std::hint::black_box(r);
            }
            fill_old_ns += t1.elapsed().as_secs_f64() * 1e9;
        }
        let fill_new_us = fill_new_ns / (1e3 * f64::from(iters));
        let fill_old_us = fill_old_ns / (1e3 * f64::from(iters));
        assert_eq!(
            changed_words_vs_fill_u32(&mask, u32::MAX),
            old_changed_words_chunk64(&all_ones, &mask)
        );

        // 3) `changed_words_u32` vs old chunk-64 `changed_words` (full-row equal + sparse diff).
        let mut diff_new_ns = 0.0f64;
        let mut diff_old_ns = 0.0f64;
        for _ in 0..20 {
            let t0 = std::time::Instant::now();
            for _ in 0..(iters / 20) {
                let r = changed_words_u32(std::hint::black_box(&prev), std::hint::black_box(&mask));
                std::hint::black_box(r);
            }
            diff_new_ns += t0.elapsed().as_secs_f64() * 1e9;
            let t1 = std::time::Instant::now();
            for _ in 0..(iters / 20) {
                let r = old_changed_words_chunk64(
                    std::hint::black_box(&prev),
                    std::hint::black_box(&mask),
                );
                std::hint::black_box(r);
            }
            diff_old_ns += t1.elapsed().as_secs_f64() * 1e9;
        }
        let diff_new_us = diff_new_ns / (1e3 * f64::from(iters));
        let diff_old_us = diff_old_ns / (1e3 * f64::from(iters));
        assert_eq!(
            changed_words_u32(&prev, &mask),
            old_changed_words_chunk64(&prev, &mask)
        );

        // 4) Dense resident `changed_u32_le_bytes_vs_words` vs scalar `chunks.zip(mask)`.
        let mut dense_new_ns = 0.0f64;
        let mut dense_old_ns = 0.0f64;
        for _ in 0..20 {
            let t0 = std::time::Instant::now();
            for _ in 0..(iters / 20) {
                let r = changed_u32_le_bytes_vs_words(
                    std::hint::black_box(&prev_le),
                    std::hint::black_box(&mask),
                );
                std::hint::black_box(r);
            }
            dense_new_ns += t0.elapsed().as_secs_f64() * 1e9;
            let t1 = std::time::Instant::now();
            for _ in 0..(iters / 20) {
                let r = old_dense_diff_u32_scalar(
                    std::hint::black_box(&prev_le),
                    std::hint::black_box(&mask),
                );
                std::hint::black_box(r);
            }
            dense_old_ns += t1.elapsed().as_secs_f64() * 1e9;
        }
        let dense_new_us = dense_new_ns / (1e3 * f64::from(iters));
        let dense_old_us = dense_old_ns / (1e3 * f64::from(iters));
        assert_eq!(
            changed_u32_le_bytes_vs_words(&prev_le, &mask),
            old_dense_diff_u32_scalar(&prev_le, &mask)
        );

        eprintln!(
            "BENCH_SIMD_DIFF all_ones512k={uni_old_us:.2}->{uni_new_us:.2}us ({:.2}x) | vs_fill512k={fill_old_us:.2}->{fill_new_us:.2}us ({:.2}x) | diff512k={diff_old_us:.2}->{diff_new_us:.2}us ({:.2}x) | dense_u32le512k={dense_old_us:.2}->{dense_new_us:.2}us ({:.2}x)",
            uni_old_us / uni_new_us,
            fill_old_us / fill_new_us,
            diff_old_us / diff_new_us,
            dense_old_us / dense_new_us,
        );
    }
}
