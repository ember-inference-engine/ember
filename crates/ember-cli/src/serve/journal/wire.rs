//! Byte-exact, zero-allocation JSON wire formatters for the default-on request
//! and round journal writer thread.
//!
//! Every helper produces the exact byte sequence `serde_json` emits for the
//! corresponding primitive, string, or payload field while writing directly
//! into a reusable `Vec<u8>` buffer before flushing to the segment file.

use base64::Engine as _;

const DIGIT_PAIRS: &[u8; 200] = b"\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

const ESC_CHAR: [u8; 256] = {
    let mut table = [0u8; 256];
    table[0x08] = b'b';
    table[0x09] = b't';
    table[0x0A] = b'n';
    table[0x0C] = b'f';
    table[0x0D] = b'r';
    table[b'"' as usize] = b'"';
    table[b'\\' as usize] = b'\\';
    table
};

const LO_ONES: u64 = 0x0101_0101_0101_0101;
const HI_BITS: u64 = 0x8080_8080_8080_8080;
const SPACES: u64 = 0x2020_2020_2020_2020;
const QUOTES: u64 = 0x2222_2222_2222_2222;
const SLASHES: u64 = 0x5C5C_5C5C_5C5C_5C5C;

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

#[inline]
pub(crate) fn push_u64(dst: &mut Vec<u8>, mut n: u64) {
    if n < 10 {
        dst.push(b'0' + n as u8);
        return;
    }
    if n < 100 {
        let idx = (n as usize) * 2;
        dst.extend_from_slice(&DIGIT_PAIRS[idx..idx + 2]);
        return;
    }
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    while n >= 100 {
        let rem = (n % 100) as usize * 2;
        n /= 100;
        pos -= 2;
        buf[pos] = DIGIT_PAIRS[rem];
        buf[pos + 1] = DIGIT_PAIRS[rem + 1];
    }
    if n >= 10 {
        let idx = n as usize * 2;
        pos -= 2;
        buf[pos] = DIGIT_PAIRS[idx];
        buf[pos + 1] = DIGIT_PAIRS[idx + 1];
    } else {
        pos -= 1;
        buf[pos] = b'0' + n as u8;
    }
    dst.extend_from_slice(&buf[pos..]);
}

#[inline]
pub(crate) fn push_i64(dst: &mut Vec<u8>, n: i64) {
    if n < 0 {
        dst.push(b'-');
    }
    push_u64(dst, n.unsigned_abs());
}

#[inline]
pub(crate) fn push_u32(dst: &mut Vec<u8>, n: u32) {
    push_u64(dst, u64::from(n));
}

#[inline]
pub(crate) fn push_u16(dst: &mut Vec<u8>, n: u16) {
    push_u64(dst, u64::from(n));
}

#[inline]
pub(crate) fn push_usize(dst: &mut Vec<u8>, n: usize) {
    push_u64(dst, n as u64);
}

#[inline]
pub(crate) fn push_bool(dst: &mut Vec<u8>, v: bool) {
    dst.extend_from_slice(if v { b"true" } else { b"false" });
}

#[inline]
pub(crate) fn push_opt_u16(dst: &mut Vec<u8>, v: Option<u16>) {
    match v {
        Some(n) => push_u16(dst, n),
        None => dst.extend_from_slice(b"null"),
    }
}

#[inline]
pub(crate) fn push_opt_u32(dst: &mut Vec<u8>, v: Option<u32>) {
    match v {
        Some(n) => push_u32(dst, n),
        None => dst.extend_from_slice(b"null"),
    }
}

#[inline(always)]
fn byte_needs_json_escape(b: u8) -> bool {
    b < 0x20 || b == b'"' || b == b'\\'
}

#[cold]
#[inline(never)]
fn push_u00xx_escape(dst: &mut Vec<u8>, b: u8) {
    dst.extend_from_slice(&[
        b'\\',
        b'u',
        b'0',
        b'0',
        HEX_LOWER[usize::from(b >> 4)],
        HEX_LOWER[usize::from(b & 0x0F)],
    ]);
}

#[inline(always)]
fn push_escape_byte(dst: &mut Vec<u8>, b: u8) {
    let c = ESC_CHAR[b as usize];
    if c != 0 {
        dst.extend_from_slice(&[b'\\', c]);
    } else {
        push_u00xx_escape(dst, b);
    }
}

/// Bit 7 of the lowest matching lane is set iff a byte is `< 0x20`, `"` or `\`.
/// Because both `0x22` and `0x5C` have bit 7 clear, `!word & HI_BITS` equals
/// `!(word ^ QUOTES) & HI_BITS` and `!(word ^ SLASHES) & HI_BITS`.
#[inline(always)]
fn escape_mask_le(word: u64) -> u64 {
    let hi = !word & HI_BITS;
    let lt_space = word.wrapping_sub(SPACES);
    let q = word ^ QUOTES;
    let has_quote = q.wrapping_sub(LO_ONES);
    let b = word ^ SLASHES;
    let has_slash = b.wrapping_sub(LO_ONES);
    (lt_space | has_quote | has_slash) & hi
}

/// Find the offset of the first byte in `bytes` that is either non-ASCII
/// (`>= 0x80`) or requires JSON escaping (`< 0x20`, `"` or `\`).
#[inline]
fn find_non_ascii_or_escape_swar(bytes: &[u8]) -> Option<usize> {
    let mut off = 0usize;
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let word = u64::from_le_bytes(chunk.try_into().expect("8 bytes"));
        let mask = (word & HI_BITS) | escape_mask_le(word);
        if mask != 0 {
            return Some(off + (mask.trailing_zeros() >> 3) as usize);
        }
        off += 8;
    }
    for (j, &b) in chunks.remainder().iter().enumerate() {
        if !(0x20..0x80).contains(&b) || b == b'"' || b == b'\\' {
            return Some(off + j);
        }
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
/// # Safety
/// Caller guarantees `dst` is writable for at least 6 bytes.
unsafe fn write_u00xx_raw(dst: *mut u8, b: u8) -> usize {
    // SAFETY: caller guarantees `dst` is writable for 6 bytes.
    unsafe {
        *dst = b'\\';
        *dst.add(1) = b'u';
        *dst.add(2) = b'0';
        *dst.add(3) = b'0';
        *dst.add(4) = HEX_LOWER[usize::from(b >> 4)];
        *dst.add(5) = HEX_LOWER[usize::from(b & 0x0F)];
    }
    6
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
/// # Safety
/// Caller guarantees `dst` is writable for at least 6 bytes.
unsafe fn write_escape_byte_raw(dst: *mut u8, b: u8) -> usize {
    let c = ESC_CHAR[b as usize];
    if c != 0 {
        // SAFETY: caller guarantees `dst` is writable for at least 6 bytes (>= 2).
        unsafe {
            *dst = b'\\';
            *dst.add(1) = c;
        }
        2
    } else {
        // SAFETY: caller guarantees `dst` is writable for at least 6 bytes.
        unsafe { write_u00xx_raw(dst, b) }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
/// # Safety
/// Caller guarantees `len <= 32`, `src` is readable for `len` bytes, `dst` is
/// writable for `len` bytes, and `src` and `dst` do not overlap.
unsafe fn copy_le32(src: *const u8, dst: *mut u8, len: usize) {
    // SAFETY: every branch reads strictly within `[src, src + len)` and writes
    // strictly within `[dst, dst + len)` on non-overlapping buffers.
    unsafe {
        if len >= 16 {
            std::ptr::copy_nonoverlapping(src, dst, 16);
            std::ptr::copy_nonoverlapping(src.add(len - 16), dst.add(len - 16), 16);
        } else if len >= 8 {
            std::ptr::copy_nonoverlapping(src, dst, 8);
            std::ptr::copy_nonoverlapping(src.add(len - 8), dst.add(len - 8), 8);
        } else if len >= 4 {
            std::ptr::copy_nonoverlapping(src, dst, 4);
            std::ptr::copy_nonoverlapping(src.add(len - 4), dst.add(len - 4), 4);
        } else if len >= 2 {
            std::ptr::copy_nonoverlapping(src, dst, 2);
            *dst.add(len - 1) = *src.add(len - 1);
        } else if len == 1 {
            *dst = *src;
        }
    }
}

/// Fused single-pass AVX2 ASCII validation + JSON escaping for journal payloads.
///
/// Returns `None` when the entire slice is pure ASCII (now JSON-escaped into
/// `dst_vec`), or `Some(pos)` on the first chunk/byte containing a byte
/// `>= 0x80`, with `dst_vec` already containing the escaped prefix `bytes[..pos]`.
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")` and reserve at least
/// `bytes.len()` spare bytes in `dst_vec`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn push_payload_ascii_avx2(dst_vec: &mut Vec<u8>, bytes: &[u8]) -> Option<usize> {
    use std::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_max_epu8, _mm256_movemask_epi8,
        _mm256_or_si256, _mm256_set1_epi8, _mm256_storeu_si256,
    };

    debug_assert!(dst_vec.capacity() - dst_vec.len() >= bytes.len());
    let len = bytes.len();
    let src = bytes.as_ptr();
    let v_1f = _mm256_set1_epi8(0x1f);
    let v_quot = _mm256_set1_epi8(b'"' as i8);
    let v_bslash = _mm256_set1_epi8(b'\\' as i8);

    let mut cur = dst_vec.len();
    let mut dst = dst_vec.as_mut_ptr();
    let mut cap = dst_vec.capacity();
    let mut pos = 0usize;

    // Stage 1: fused 64-byte clean ASCII scan + copy (`or(esc, v)` catches bit 7
    // for non-ASCII bytes alongside `< 0x20`, `"`, `\` in one extra `vpor`).
    let mut hit = false;
    while pos + 64 <= len {
        // SAFETY: `pos + 64 <= len` and spare capacity is `>= len - pos >= 64`.
        let (v0, v1) = unsafe {
            let v0 = _mm256_loadu_si256(src.add(pos).cast::<__m256i>());
            let v1 = _mm256_loadu_si256(src.add(pos + 32).cast::<__m256i>());
            _mm256_storeu_si256(dst.add(cur).cast::<__m256i>(), v0);
            _mm256_storeu_si256(dst.add(cur + 32).cast::<__m256i>(), v1);
            (v0, v1)
        };
        let e0 = _mm256_or_si256(
            _mm256_cmpeq_epi8(_mm256_max_epu8(v0, v_1f), v_1f),
            _mm256_or_si256(
                _mm256_cmpeq_epi8(v0, v_quot),
                _mm256_cmpeq_epi8(v0, v_bslash),
            ),
        );
        let e1 = _mm256_or_si256(
            _mm256_cmpeq_epi8(_mm256_max_epu8(v1, v_1f), v_1f),
            _mm256_or_si256(
                _mm256_cmpeq_epi8(v1, v_quot),
                _mm256_cmpeq_epi8(v1, v_bslash),
            ),
        );
        let h0 = _mm256_or_si256(e0, v0);
        let h1 = _mm256_or_si256(e1, v1);
        if _mm256_movemask_epi8(_mm256_or_si256(h0, h1)) == 0 {
            pos += 64;
            cur += 64;
            continue;
        }
        if _mm256_movemask_epi8(h0) == 0 {
            pos += 32;
            cur += 32;
        }
        hit = true;
        break;
    }

    if !hit && pos + 32 <= len {
        // SAFETY: `pos + 32 <= len` and spare capacity is `>= len - pos >= 32`.
        let v0 = unsafe {
            let v0 = _mm256_loadu_si256(src.add(pos).cast::<__m256i>());
            _mm256_storeu_si256(dst.add(cur).cast::<__m256i>(), v0);
            v0
        };
        let e0 = _mm256_or_si256(
            _mm256_cmpeq_epi8(_mm256_max_epu8(v0, v_1f), v_1f),
            _mm256_or_si256(
                _mm256_cmpeq_epi8(v0, v_quot),
                _mm256_cmpeq_epi8(v0, v_bslash),
            ),
        );
        if _mm256_movemask_epi8(_mm256_or_si256(e0, v0)) == 0 {
            pos += 32;
            cur += 32;
        } else {
            hit = true;
        }
    }

    if !hit {
        let tail = &bytes[pos..];
        let Some(rel) = find_non_ascii_or_escape_swar(tail) else {
            if !tail.is_empty() {
                // SAFETY: `tail.len() < 32` and spare capacity is `>= tail.len()`.
                unsafe { copy_le32(src.add(pos), dst.add(cur), tail.len()) };
                cur += tail.len();
            }
            // SAFETY: all bytes up to `cur` are initialized (`cur <= dst_vec.capacity()`).
            unsafe { dst_vec.set_len(cur) };
            return None;
        };
        if rel > 0 {
            // SAFETY: `rel < tail.len() < 32` and spare capacity is `>= tail.len()`.
            unsafe { copy_le32(src.add(pos), dst.add(cur), rel) };
            cur += rel;
        }
        pos += rel;
        if bytes[pos] >= 0x80 {
            // SAFETY: all bytes up to `cur` are initialized (`cur <= dst_vec.capacity()`).
            unsafe { dst_vec.set_len(cur) };
            return Some(pos);
        }
        // Remaining `< 32` bytes starting at an ASCII escape.
        let need = (len - pos) * 6;
        if cap - cur < need {
            // SAFETY: all bytes up to `cur` are initialized (`cur <= cap`).
            unsafe { dst_vec.set_len(cur) };
            dst_vec.reserve(need);
            dst = dst_vec.as_mut_ptr();
        }
        for i in pos..len {
            // SAFETY: `i < len` and `need` reserves 6 writable bytes per remaining byte.
            unsafe {
                let b = *src.add(i);
                if b >= 0x80 {
                    dst_vec.set_len(cur);
                    return Some(i);
                }
                if byte_needs_json_escape(b) {
                    cur += write_escape_byte_raw(dst.add(cur), b);
                } else {
                    *dst.add(cur) = b;
                    cur += 1;
                }
            }
        }
        // SAFETY: all bytes up to `cur` are initialized (`cur <= dst_vec.capacity()`).
        unsafe { dst_vec.set_len(cur) };
        return None;
    }

    // Stage 2: 32-byte chunked AVX2 ASCII escape drain (with instant non-ASCII bailout).
    while pos + 64 <= len {
        if cap - cur < 224 {
            // SAFETY: all bytes up to `cur` are initialized (`cur <= cap`).
            unsafe { dst_vec.set_len(cur) };
            let extra = (len - pos)
                .saturating_add((len - pos) >> 2)
                .saturating_add(224);
            dst_vec.reserve(extra);
            dst = dst_vec.as_mut_ptr();
            cap = dst_vec.capacity();
        }
        // SAFETY: `pos + 64 <= len` and `cap - cur >= 224 >= 32`.
        let v = unsafe {
            let v = _mm256_loadu_si256(src.add(pos).cast::<__m256i>());
            _mm256_storeu_si256(dst.add(cur).cast::<__m256i>(), v);
            v
        };
        let e = _mm256_or_si256(
            _mm256_cmpeq_epi8(_mm256_max_epu8(v, v_1f), v_1f),
            _mm256_or_si256(_mm256_cmpeq_epi8(v, v_quot), _mm256_cmpeq_epi8(v, v_bslash)),
        );
        let mut mask = _mm256_movemask_epi8(_mm256_or_si256(e, v)) as u32;
        if mask == 0 {
            cur += 32;
            pos += 32;
            continue;
        }
        if _mm256_movemask_epi8(v) != 0 {
            // SAFETY: `cur` is the exact start of chunk `pos`; bytes `[..cur)` are initialized.
            unsafe { dst_vec.set_len(cur) };
            return Some(pos);
        }
        let bit = mask.trailing_zeros() as usize;
        cur += bit;
        // SAFETY: `pos + bit < len` and remaining capacity is `>= 193 >= 6`.
        cur += unsafe { write_escape_byte_raw(dst.add(cur), *src.add(pos + bit)) };
        let mut prev = bit + 1;
        mask &= mask - 1;
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            let run = bit - prev;
            // SAFETY: `pos + prev + 32 <= pos + 64 <= len`; remaining capacity is
            // `>= 32` for the 32B over-copy plus `>= 6` for the escape write.
            unsafe {
                let t = _mm256_loadu_si256(src.add(pos + prev).cast::<__m256i>());
                _mm256_storeu_si256(dst.add(cur).cast::<__m256i>(), t);
                cur += run;
                cur += write_escape_byte_raw(dst.add(cur), *src.add(pos + bit));
            }
            prev = bit + 1;
            mask &= mask - 1;
        }
        let rem = 32 - prev;
        // SAFETY: `pos + prev + 32 <= pos + 64 <= len` and `cap - cur >= 32`.
        unsafe {
            let t = _mm256_loadu_si256(src.add(pos + prev).cast::<__m256i>());
            _mm256_storeu_si256(dst.add(cur).cast::<__m256i>(), t);
        }
        cur += rem;
        pos += 32;
    }

    // Final `< 64` bytes safely bounded.
    let need = (len - pos) * 6;
    if need > 0 && cap - cur < need {
        // SAFETY: all bytes up to `cur` are initialized (`cur <= cap`).
        unsafe { dst_vec.set_len(cur) };
        dst_vec.reserve(need);
        dst = dst_vec.as_mut_ptr();
    }
    for i in pos..len {
        // SAFETY: `i < len` and `need` covers up to 6 writable bytes per input byte.
        unsafe {
            let b = *src.add(i);
            if b >= 0x80 {
                dst_vec.set_len(cur);
                return Some(i);
            }
            if byte_needs_json_escape(b) {
                cur += write_escape_byte_raw(dst.add(cur), b);
            } else {
                *dst.add(cur) = b;
                cur += 1;
            }
        }
    }
    // SAFETY: all bytes up to `cur` are initialized (`cur <= dst_vec.capacity()`).
    unsafe { dst_vec.set_len(cur) };
    None
}

/// Append a JSON-escaped string literal matching `serde_json` byte-for-byte.
pub(crate) fn push_json_str(dst: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    dst.reserve(bytes.len() + (bytes.len() >> 4) + 2);
    dst.push(b'"');
    crate::protocols::write_json_str_body(dst, s);
    dst.push(b'"');
}

#[inline]
pub(crate) fn push_opt_json_str(dst: &mut Vec<u8>, s: Option<&str>) {
    match s {
        Some(text) => push_json_str(dst, text),
        None => dst.extend_from_slice(b"null"),
    }
}

/// Append a quoted standard-base64 JSON string directly into `dst` without
/// allocating an intermediate `String` or running a JSON escape scan (standard
/// base64 emits only `[A-Za-z0-9+/=]`).
pub(crate) fn push_base64_json_str(dst: &mut Vec<u8>, bytes: &[u8]) {
    let max_len = base64::encoded_len(bytes.len(), true).unwrap_or(0);
    dst.reserve(max_len + 2);
    dst.push(b'"');
    let start = dst.len();
    dst.resize(start + max_len, 0);
    let written = base64::engine::general_purpose::STANDARD
        .encode_slice(bytes, &mut dst[start..])
        .expect("base64::encoded_len covers output");
    dst.truncate(start + written);
    dst.push(b'"');
}

/// Portable SWAR payload body encoder (used for `< 32`-byte payloads and on
/// CPUs without AVX2).
fn push_payload_pair_body_swar(dst: &mut Vec<u8>, mark: usize, base64_key: &[u8], bytes: &[u8]) {
    let mut rest = bytes;
    while let Some(hit) = find_non_ascii_or_escape_swar(rest) {
        let b = rest[hit];
        if b >= 0x80 {
            if let Ok(valid_suffix) = std::str::from_utf8(&rest[hit..]) {
                if hit > 0 {
                    dst.extend_from_slice(&rest[..hit]);
                }
                crate::protocols::write_json_str_body(dst, valid_suffix);
                dst.push(b'"');
                dst.extend_from_slice(base64_key);
                dst.extend_from_slice(b"null");
                return;
            }
            dst.truncate(mark);
            dst.extend_from_slice(b"null");
            dst.extend_from_slice(base64_key);
            push_base64_json_str(dst, bytes);
            return;
        }
        if hit > 0 {
            dst.extend_from_slice(&rest[..hit]);
        }
        push_escape_byte(dst, b);
        rest = &rest[hit + 1..];
    }
    if !rest.is_empty() {
        dst.extend_from_slice(rest);
    }
    dst.push(b'"');
    dst.extend_from_slice(base64_key);
    dst.extend_from_slice(b"null");
}

/// Append a pair of `(text_field, base64_field)` JSON entries matching
/// [`super::payload_fields`] without allocating an intermediate `String` for
/// UTF-8 or base64 payloads.
///
/// For ASCII payloads, UTF-8 validation and JSON escaping execute in one
/// combined AVX2 (`>= 32 B`, runtime-dispatched) or 8-byte SWAR pass. On the
/// first non-ASCII byte (`>= 0x80`), `std::str::from_utf8` validates only the
/// suffix once; invalid UTF-8 rolls back `dst` to the field start and emits
/// `null` + base64.
pub(crate) fn push_payload_pair(
    dst: &mut Vec<u8>,
    text_key: &[u8],
    base64_key: &[u8],
    body: Option<&[u8]>,
    force_base64: bool,
) {
    dst.extend_from_slice(text_key);
    let Some(bytes) = body else {
        dst.extend_from_slice(b"null");
        dst.extend_from_slice(base64_key);
        dst.extend_from_slice(b"null");
        return;
    };
    if force_base64 {
        dst.extend_from_slice(b"null");
        dst.extend_from_slice(base64_key);
        push_base64_json_str(dst, bytes);
        return;
    }
    let mark = dst.len();
    dst.reserve(bytes.len() + (bytes.len() >> 4) + 2 + base64_key.len() + 4);
    dst.push(b'"');
    #[cfg(target_arch = "x86_64")]
    if bytes.len() >= 32 && has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support and `dst.reserve(...)` above
        // guarantees at least `bytes.len() + 1` spare bytes after pushing `b'"'`.
        if let Some(na_pos) = unsafe { push_payload_ascii_avx2(dst, bytes) } {
            if let Ok(valid_suffix) = std::str::from_utf8(&bytes[na_pos..]) {
                crate::protocols::write_json_str_body(dst, valid_suffix);
                dst.push(b'"');
                dst.extend_from_slice(base64_key);
                dst.extend_from_slice(b"null");
                return;
            }
            dst.truncate(mark);
            dst.extend_from_slice(b"null");
            dst.extend_from_slice(base64_key);
            push_base64_json_str(dst, bytes);
            return;
        }
        dst.push(b'"');
        dst.extend_from_slice(base64_key);
        dst.extend_from_slice(b"null");
        return;
    }
    push_payload_pair_body_swar(dst, mark, base64_key, bytes);
}

pub(crate) fn push_headers_pairs(dst: &mut Vec<u8>, headers: &[(String, String)]) {
    dst.push(b'[');
    for (idx, (k, v)) in headers.iter().enumerate() {
        if idx > 0 {
            dst.push(b',');
        }
        dst.push(b'[');
        push_json_str(dst, k);
        dst.push(b',');
        push_json_str(dst, v);
        dst.push(b']');
    }
    dst.push(b']');
}

pub(crate) fn push_envelope_head(dst: &mut Vec<u8>, schema: &str, ts_us: u64, kind: &str) {
    dst.extend_from_slice(b"{\"schema\":");
    push_json_str(dst, schema);
    dst.extend_from_slice(b",\"ts_us\":");
    push_u64(dst, ts_us);
    dst.extend_from_slice(b",\"kind\":");
    push_json_str(dst, kind);
    dst.extend_from_slice(b",\"data\":");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::journal::payload_fields;
    use serde::Serialize;

    #[test]
    fn swar_json_string_escaper_matches_serde_for_every_byte_and_alignment() {
        // Test every ASCII byte 0x00..=0x7F at every alignment 0..=9 inside
        // multi-word and tail positions, plus UTF-8 multibyte & SSE frames.
        let mut all_ascii = String::new();
        for b in 0u8..=0x7F {
            all_ascii.push(b as char);
        }
        for pad in 0..=9usize {
            let s = format!("{}{all_ascii}{}", "a".repeat(pad), "z".repeat(pad));
            let mut got = Vec::new();
            push_json_str(&mut got, &s);
            assert_eq!(got, serde_json::to_vec(&s).unwrap(), "pad={pad}");
        }
        let edge_cases = [
            "",
            "plain",
            "\"\"\"\\\\\\\r\n\t\x08\x0c\x00\x1f\x7f",
            "UTF-8 café \u{0080}\u{2028}\u{2029} 🚀 漢字",
            "data: {\"delta\":\"hello \\\"world\\\"\\n\"}\r\n\r\n",
        ];
        for s in edge_cases {
            let mut got = Vec::new();
            push_json_str(&mut got, s);
            assert_eq!(got, serde_json::to_vec(s).unwrap(), "case={s:?}");
        }
    }

    #[test]
    fn base64_and_integer_writers_match_serde_byte_for_byte() {
        for n in [0u64, 1, 9, 10, 99, 100, 999, 1_000, u64::MAX - 1, u64::MAX] {
            let mut got = Vec::new();
            push_u64(&mut got, n);
            assert_eq!(got, serde_json::to_vec(&n).unwrap());
        }
        for n in [i64::MIN, i64::MIN + 1, -100, -10, -1, 0, 1, 10, i64::MAX] {
            let mut got = Vec::new();
            push_i64(&mut got, n);
            assert_eq!(got, serde_json::to_vec(&n).unwrap());
        }
        for len in [0usize, 1, 2, 3, 4, 17, 255] {
            let raw: Vec<u8> = (0..len).map(|i| (i * 37) as u8).collect();
            let mut got = Vec::new();
            push_base64_json_str(&mut got, &raw);
            let expected_str = base64::engine::general_purpose::STANDARD.encode(&raw);
            assert_eq!(got, serde_json::to_vec(&expected_str).unwrap());
        }
    }

    #[test]
    fn single_pass_payload_pair_matches_payload_fields_and_serde_byte_for_byte() {
        #[derive(Serialize)]
        struct Pair {
            t: Option<String>,
            b: Option<String>,
        }
        let samples: Vec<(Option<&[u8]>, bool)> = vec![
            (None, false),
            (None, true),
            (Some(b""), false),
            (Some(b"plain ascii payload"), false),
            (
                Some(b"{\"delta\":\"quote \\\" and newline\\n\"}\n\n"),
                false,
            ),
            (
                Some("prefix \"quote\" café 漢字\n\r\"end\"".as_bytes()),
                false,
            ),
            (Some(b"\xff\xfe"), false),
            (Some(b"\"escaped\" then bad utf8 \xff tail"), false),
            (Some(b"truncated multibyte \xe4\xb8"), false),
            (Some(b"forced base64 valid utf8"), true),
        ];
        for (idx, (raw, force_b64)) in samples.into_iter().enumerate() {
            for pad in 0..=8usize {
                let padded: Option<Vec<u8>> = raw.map(|b| {
                    let mut v = vec![b'a'; pad];
                    v.extend_from_slice(b);
                    v
                });
                let mut got = vec![b'{'];
                push_payload_pair(
                    &mut got,
                    b"\"t\":",
                    b",\"b\":",
                    padded.as_deref(),
                    force_b64,
                );
                got.push(b'}');
                let (t, b) = payload_fields(padded, force_b64);
                let expected = serde_json::to_vec(&Pair { t, b }).unwrap();
                assert_eq!(got, expected, "sample={idx} pad={pad}");
            }
        }
    }

    #[test]
    fn avx2_and_swar_payload_pair_match_serde_across_simd_and_utf8_boundaries() {
        #[derive(Serialize)]
        struct Pair {
            t: Option<String>,
            b: Option<String>,
        }
        let check = |raw: &[u8], label: &str| {
            let mut got_prod = vec![b'{'];
            push_payload_pair(&mut got_prod, b"\"t\":", b",\"b\":", Some(raw), false);
            got_prod.push(b'}');

            let mut got_swar = vec![b'{'];
            got_swar.extend_from_slice(b"\"t\":");
            let mark = got_swar.len();
            got_swar.push(b'"');
            push_payload_pair_body_swar(&mut got_swar, mark, b",\"b\":", raw);
            got_swar.push(b'}');

            let (t, b) = payload_fields(Some(raw.to_vec()), false);
            let expected = serde_json::to_vec(&Pair { t, b }).unwrap();
            assert_eq!(got_prod, expected, "prod mismatch on {label}");
            assert_eq!(got_swar, expected, "swar mismatch on {label}");
        };

        // Pure ASCII clean & escaped across every length 0..=130.
        for len in 0..=130usize {
            let clean = vec![b'a'; len];
            check(&clean, &format!("clean len={len}"));
            let mut dense = Vec::with_capacity(len);
            for i in 0..len {
                dense.push(match i % 5 {
                    0 => b'"',
                    1 => b'\\',
                    2 => b'\n',
                    3 => (i % 32) as u8,
                    _ => b'k',
                });
            }
            check(&dense, &format!("dense len={len}"));
        }

        // Valid multibyte UTF-8 & invalid UTF-8 bytes placed at every offset 0..=66
        // (straddling 31/32 and 63/64 AVX2 boundaries) with both clean and escaped prefixes.
        let tails: &[(&str, &[u8])] = &[
            ("valid_2b", "é\"tail\n".as_bytes()),
            ("valid_3b", "中\"tail\n".as_bytes()),
            ("valid_4b", "🦀\"tail\n".as_bytes()),
            ("bad_ff", b"\xfftail"),
            ("bad_trunc", b"\xe4\xb8"),
            ("bad_cont", b"\x80abc"),
        ];
        for (name, tail) in tails {
            for pad in 0..=66usize {
                let mut clean_pref = vec![b'a'; pad];
                clean_pref.extend_from_slice(tail);
                check(&clean_pref, &format!("clean_pref {name} pad={pad}"));

                let mut esc_pref = Vec::with_capacity(pad + tail.len());
                for i in 0..pad {
                    esc_pref.push(if i % 4 == 0 { b'"' } else { b'x' });
                }
                esc_pref.extend_from_slice(tail);
                check(&esc_pref, &format!("esc_pref {name} pad={pad}"));
            }
        }
    }

    #[test]
    #[ignore = "microbenchmark: run with --release -- --ignored --nocapture"]
    fn journal_wire_payload_avx2_vs_swar_bench() {
        use std::hint::black_box;
        use std::time::Instant;

        let sse_frame = "data: {\"id\":\"chatcmpl-123\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello \\\"world\\\"\\n\"}}]}\n\n";
        let mut bad_late = sse_frame.repeat(20).into_bytes();
        bad_late.push(0xFF);
        bad_late.extend_from_slice(b"tail");
        let cases: Vec<(&str, Vec<u8>, usize)> = vec![
            (
                "ascii_clean_4k",
                "abcdefghijklmnopqrstuvwxyz012345".repeat(128).into_bytes(),
                20_000,
            ),
            (
                "ascii_clean_64k",
                "abcdefghijklmnopqrstuvwxyz012345".repeat(2048).into_bytes(),
                2_000,
            ),
            ("sse_dense_4k", sse_frame.repeat(30).into_bytes(), 10_000),
            ("sse_dense_64k", sse_frame.repeat(480).into_bytes(), 1_000),
            (
                "utf8_mid_4k",
                format!(
                    "{}你好世界 café 🚀\n{}",
                    sse_frame.repeat(10),
                    sse_frame.repeat(20)
                )
                .into_bytes(),
                10_000,
            ),
            ("invalid_utf8_late", bad_late, 10_000),
        ];

        let mut checksum = 0usize;
        for (name, bytes, iters) in &cases {
            let mut swar_out = Vec::with_capacity(bytes.len() * 2 + 128);
            swar_out.extend_from_slice(b"\"body\":");
            let mark = swar_out.len();
            swar_out.push(b'"');
            push_payload_pair_body_swar(&mut swar_out, mark, b",\"b64\":", bytes);

            let mut prod_out = Vec::with_capacity(bytes.len() * 2 + 128);
            push_payload_pair(
                &mut prod_out,
                b"\"body\":",
                b",\"b64\":",
                Some(bytes),
                false,
            );
            assert_eq!(swar_out, prod_out, "parity mismatch on {name}");
            checksum = checksum.wrapping_add(prod_out.len());

            let run_median = |mut f: Box<dyn FnMut(&mut Vec<u8>)>| -> f64 {
                let mut buf = Vec::with_capacity(bytes.len() * 2 + 128);
                for _ in 0..64 {
                    buf.clear();
                    f(&mut buf);
                    black_box(&buf);
                }
                let mut runs = [0.0f64; 3];
                for slot in &mut runs {
                    let t0 = Instant::now();
                    for _ in 0..*iters {
                        buf.clear();
                        f(&mut buf);
                        black_box(&buf);
                    }
                    *slot = t0.elapsed().as_nanos() as f64 / *iters as f64;
                }
                runs.sort_by(|a, b| a.total_cmp(b));
                runs[1]
            };

            let slice = bytes.as_slice();
            let swar_ns = run_median(Box::new(|b| {
                let raw = black_box(slice);
                b.extend_from_slice(b"\"body\":");
                let m = b.len();
                b.reserve(raw.len() + (raw.len() >> 4) + 16);
                b.push(b'"');
                push_payload_pair_body_swar(b, m, b",\"b64\":", raw);
            }));
            let prod_ns = run_median(Box::new(|b| {
                push_payload_pair(b, b"\"body\":", b",\"b64\":", Some(black_box(slice)), false);
            }));
            eprintln!(
                "JOURNAL_WIRE_BENCH {name:18} len={:6} swar_ns={swar_ns:8.1} prod_ns={prod_ns:8.1} speedup={:4.2}x",
                bytes.len(),
                swar_ns / prod_ns
            );
        }
        eprintln!("JOURNAL_WIRE_BENCH checksum={checksum}");
    }
}
