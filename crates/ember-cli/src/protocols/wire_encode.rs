//! Direct JSON string (runtime-dispatched AVX2 with portable SWAR fallback),
//! decimal integer, and reusable scratch buffer primitives shared by the SSE,
//! NDJSON, and journal streaming writers.
//!
//! Every routine preserves exact byte-for-byte parity with
//! `serde_json::to_writer` (`CompactFormatter` / RFC 8259 string escaping)
//! without per-token `serde_json` Serializer dispatch or heap allocations.

use std::cell::RefCell;

const DEC_PAIRS: &[u8; 200] = b"\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";

const DEC_PAIRS_STR: &str = "\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

/// Second byte of each 2-byte RFC 8259 escape (`\"`, `\\`, `\b`, `\t`, `\n`,
/// `\f`, `\r`), or `0` for control bytes that require `\u00xx`.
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

/// Upper bound on retained capacity for the per-thread streaming wire buffer
/// so an unusually large frame does not pin heap memory permanently.
const WIRE_SCRATCH_MAX_CAP: usize = 16 * 1024;

thread_local! {
    static WIRE_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Run `f` with a cleared per-thread byte buffer, avoiding a per-token
/// `Vec` allocation in the `std::io::Write` streaming wrappers.
///
/// Re-entrant calls (for example a test sink that writes another frame from
/// inside `Write::write_all`) transparently fall back to a transient `Vec`.
#[inline]
pub(crate) fn with_wire_buf<R>(f: impl FnOnce(&mut Vec<u8>) -> R) -> R {
    WIRE_SCRATCH.with(|cell| match cell.try_borrow_mut() {
        Ok(mut buf) => {
            buf.clear();
            let out = f(&mut buf);
            if buf.capacity() > WIRE_SCRATCH_MAX_CAP {
                *buf = Vec::new();
            }
            out
        }
        Err(_) => {
            let mut buf = Vec::with_capacity(256);
            f(&mut buf)
        }
    })
}

/// Write a decimal `u64` directly into `out` without `serde_json` or
/// `fmt::Write` overhead.
#[inline]
pub(crate) fn write_u64_ascii(out: &mut Vec<u8>, mut value: u64) {
    if value < 10 {
        out.push(b'0' + value as u8);
        return;
    }
    if value < 100 {
        let i = (value as usize) * 2;
        out.extend_from_slice(&DEC_PAIRS[i..i + 2]);
        return;
    }
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    while value >= 100 {
        let rem = (value % 100) as usize * 2;
        value /= 100;
        pos -= 2;
        buf[pos] = DEC_PAIRS[rem];
        buf[pos + 1] = DEC_PAIRS[rem + 1];
    }
    if value >= 10 {
        let rem = (value as usize) * 2;
        pos -= 2;
        buf[pos] = DEC_PAIRS[rem];
        buf[pos + 1] = DEC_PAIRS[rem + 1];
    } else {
        pos -= 1;
        buf[pos] = b'0' + value as u8;
    }
    out.extend_from_slice(&buf[pos..]);
}

/// Write a decimal `i64` directly into `out` without `serde_json` or
/// `fmt::Write` overhead.
#[inline]
pub(crate) fn write_i64_ascii(out: &mut Vec<u8>, value: i64) {
    if value < 0 {
        out.push(b'-');
    }
    write_u64_ascii(out, value.unsigned_abs());
}

/// Write an arbitrary [`serde_json::Value`] directly into `out` in compact JSON
/// form, matching `serde_json::to_writer(&mut *out, value)` byte-for-byte
/// without per-node `serde_json` Serializer dispatch.
pub(crate) fn write_json_value_into(out: &mut Vec<u8>, value: &serde_json::Value) {
    match value {
        serde_json::Value::Null => out.extend_from_slice(b"null"),
        serde_json::Value::Bool(true) => out.extend_from_slice(b"true"),
        serde_json::Value::Bool(false) => out.extend_from_slice(b"false"),
        serde_json::Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                write_u64_ascii(out, u);
            } else if let Some(i) = n.as_i64() {
                write_i64_ascii(out, i);
            } else {
                serde_json::to_writer(&mut *out, n).expect("JSON number serialises to Vec");
            }
        }
        serde_json::Value::String(s) => write_json_str(out, s),
        serde_json::Value::Array(items) => {
            out.push(b'[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                write_json_value_into(out, item);
            }
            out.push(b']');
        }
        serde_json::Value::Object(map) => {
            out.push(b'{');
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                write_json_str(out, k);
                out.push(b':');
                write_json_value_into(out, v);
            }
            out.push(b'}');
        }
    }
}

#[inline(always)]
fn byte_needs_json_escape(b: u8) -> bool {
    b < 0x20 || b == b'"' || b == b'\\'
}

/// Bit 7 of the lowest matching lane is set iff a byte is `< 0x20`, `"` or `\`.
/// Because both `0x22` and `0x5C` have bit 7 clear, `!word & HI` equals
/// `!(word ^ QUOT) & HI` and `!(word ^ BSLASH) & HI`.
#[inline(always)]
fn escape_mask_le(word: u64) -> u64 {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const SP: u64 = 0x2020_2020_2020_2020;
    const QUOT: u64 = 0x2222_2222_2222_2222;
    const BSLASH: u64 = 0x5c5c_5c5c_5c5c_5c5c;
    let hi = !word & HI;
    let ctrl = word.wrapping_sub(SP);
    let quot = (word ^ QUOT).wrapping_sub(LO);
    let bslash = (word ^ BSLASH).wrapping_sub(LO);
    (ctrl | quot | bslash) & hi
}

/// Find the index of the first byte in `bytes[pos..]` that requires JSON
/// string escaping (`< 0x20`, `"` or `\`), scanning 8 bytes at a time via SWAR.
///
/// For every byte prior to the first match, `b >= 0x20`, `b != '"'`, and
/// `b != '\\'`, so none of the three bytewise subtractions can borrow into a
/// higher lane; the lowest set high bit in `mask` therefore identifies the
/// exact offset of the first byte needing escape via `trailing_zeros() >> 3`.
#[inline]
fn find_json_escape_swar(bytes: &[u8], mut pos: usize) -> Option<usize> {
    let len = bytes.len();
    while pos + 8 <= len {
        let w = u64::from_le_bytes(bytes[pos..pos + 8].try_into().expect("8 bytes"));
        let mask = escape_mask_le(w);
        if mask != 0 {
            return Some(pos + ((mask.trailing_zeros() as usize) >> 3));
        }
        pos += 8;
    }
    while pos < len {
        if byte_needs_json_escape(bytes[pos]) {
            return Some(pos);
        }
        pos += 1;
    }
    None
}

#[cold]
#[inline(never)]
fn push_u00xx_escape(out: &mut Vec<u8>, b: u8) {
    out.extend_from_slice(&[
        b'\\',
        b'u',
        b'0',
        b'0',
        HEX_LOWER[(b >> 4) as usize],
        HEX_LOWER[(b & 0x0f) as usize],
    ]);
}

#[inline(always)]
fn push_escape_byte(out: &mut Vec<u8>, b: u8) {
    let c = ESC_CHAR[b as usize];
    if c != 0 {
        out.extend_from_slice(&[b'\\', c]);
    } else {
        push_u00xx_escape(out, b);
    }
}

#[inline(never)]
fn write_json_str_body_escaped_swar(out: &mut Vec<u8>, bytes: &[u8], mut esc: usize) {
    let mut start = 0usize;
    loop {
        if esc > start {
            out.extend_from_slice(&bytes[start..esc]);
        }
        push_escape_byte(out, bytes[esc]);
        start = esc + 1;
        match find_json_escape_swar(bytes, start) {
            Some(next) => esc = next,
            None => {
                if start < bytes.len() {
                    out.extend_from_slice(&bytes[start..]);
                }
                return;
            }
        }
    }
}

#[inline]
fn write_json_str_body_swar(out: &mut Vec<u8>, bytes: &[u8]) {
    let Some(esc) = find_json_escape_swar(bytes, 0) else {
        out.extend_from_slice(bytes);
        return;
    };
    write_json_str_body_escaped_swar(out, bytes, esc);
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
        *dst.add(4) = HEX_LOWER[(b >> 4) as usize];
        *dst.add(5) = HEX_LOWER[(b & 0x0f) as usize];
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

/// Fused single-pass AVX2 JSON escaper (`64 B` clean scan+copy, `32 B` bitmask
/// drain with zero-branch over-copy while `pos + 64 <= len`).
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")` and reserve at least
/// `bytes.len()` spare bytes in `out`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn write_json_str_body_avx2(out: &mut Vec<u8>, bytes: &[u8]) {
    use std::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_max_epu8, _mm256_movemask_epi8,
        _mm256_or_si256, _mm256_set1_epi8, _mm256_storeu_si256,
    };

    debug_assert!(out.capacity() - out.len() >= bytes.len());
    let len = bytes.len();
    let src = bytes.as_ptr();
    let v_1f = _mm256_set1_epi8(0x1f);
    let v_quot = _mm256_set1_epi8(b'"' as i8);
    let v_bslash = _mm256_set1_epi8(b'\\' as i8);

    let mut cur = out.len();
    let mut dst = out.as_mut_ptr();
    let mut pos = 0usize;

    // Stage 1: fused 64-byte clean scan + copy. Because `out` has at least
    // `len - pos` spare bytes while zero escapes have been emitted, speculative
    // 64B/32B stores stay strictly within `out.capacity()`.
    let mut hit_escape = false;
    while pos + 64 <= len {
        // SAFETY: `pos + 64 <= len` and spare capacity is `>= len - pos >= 64`.
        let (v0, v1) = unsafe {
            let v0 = _mm256_loadu_si256(src.add(pos).cast::<__m256i>());
            let v1 = _mm256_loadu_si256(src.add(pos + 32).cast::<__m256i>());
            _mm256_storeu_si256(dst.add(cur).cast::<__m256i>(), v0);
            _mm256_storeu_si256(dst.add(cur + 32).cast::<__m256i>(), v1);
            (v0, v1)
        };
        let h0 = _mm256_or_si256(
            _mm256_cmpeq_epi8(_mm256_max_epu8(v0, v_1f), v_1f),
            _mm256_or_si256(
                _mm256_cmpeq_epi8(v0, v_quot),
                _mm256_cmpeq_epi8(v0, v_bslash),
            ),
        );
        let h1 = _mm256_or_si256(
            _mm256_cmpeq_epi8(_mm256_max_epu8(v1, v_1f), v_1f),
            _mm256_or_si256(
                _mm256_cmpeq_epi8(v1, v_quot),
                _mm256_cmpeq_epi8(v1, v_bslash),
            ),
        );
        if _mm256_movemask_epi8(_mm256_or_si256(h0, h1)) == 0 {
            pos += 64;
            cur += 64;
            continue;
        }
        if _mm256_movemask_epi8(h0) == 0 {
            pos += 32;
            cur += 32;
        }
        hit_escape = true;
        break;
    }

    if !hit_escape && pos + 32 <= len {
        // SAFETY: `pos + 32 <= len` and spare capacity is `>= len - pos >= 32`.
        let v0 = unsafe {
            let v0 = _mm256_loadu_si256(src.add(pos).cast::<__m256i>());
            _mm256_storeu_si256(dst.add(cur).cast::<__m256i>(), v0);
            v0
        };
        let h0 = _mm256_or_si256(
            _mm256_cmpeq_epi8(_mm256_max_epu8(v0, v_1f), v_1f),
            _mm256_or_si256(
                _mm256_cmpeq_epi8(v0, v_quot),
                _mm256_cmpeq_epi8(v0, v_bslash),
            ),
        );
        if _mm256_movemask_epi8(h0) == 0 {
            pos += 32;
            cur += 32;
        } else {
            hit_escape = true;
        }
    }

    if !hit_escape {
        let tail_len = len - pos;
        if let Some(esc) = find_json_escape_swar(bytes, pos) {
            let clean = esc - pos;
            if clean > 0 {
                // SAFETY: `clean < tail_len < 32` and spare capacity is `>= tail_len`.
                unsafe { copy_le32(src.add(pos), dst.add(cur), clean) };
                cur += clean;
            }
            // SAFETY: all bytes up to `cur` are initialized (`cur <= out.capacity()`).
            unsafe { out.set_len(cur) };
            out.reserve((len - esc) * 6);
            dst = out.as_mut_ptr();
            for i in esc..len {
                // SAFETY: `i < len`; `out.reserve((len - esc) * 6)` ensures every
                // byte in `esc..len` has up to 6 writable bytes remaining.
                unsafe {
                    let b = *src.add(i);
                    if byte_needs_json_escape(b) {
                        cur += write_escape_byte_raw(dst.add(cur), b);
                    } else {
                        *dst.add(cur) = b;
                        cur += 1;
                    }
                }
            }
            // SAFETY: all bytes up to `cur` are initialized (`cur <= out.capacity()`).
            unsafe { out.set_len(cur) };
            return;
        }
        if tail_len > 0 {
            // SAFETY: `tail_len < 32` and spare capacity is `>= tail_len`.
            unsafe { copy_le32(src.add(pos), dst.add(cur), tail_len) };
            cur += tail_len;
        }
        // SAFETY: all bytes up to `cur` are initialized (`cur <= out.capacity()`).
        unsafe { out.set_len(cur) };
        return;
    }

    // Stage 2: 32-byte chunked AVX2 bitmask drain. Maintaining `cap - cur >= 224`
    // (32*6 worst-case expansion + 32-byte over-copy headroom) and `pos + 64 <= len`
    // lets every inter-escape run copy unconditionally with a single 32B vector op.
    // SAFETY: all bytes up to `cur` are initialized (`cur <= out.capacity()`).
    unsafe { out.set_len(cur) };
    let extra = (len - pos)
        .saturating_add((len - pos) >> 2)
        .saturating_add(224);
    out.reserve(extra);
    dst = out.as_mut_ptr();
    let mut cap = out.capacity();

    while pos + 64 <= len {
        if cap - cur < 224 {
            // SAFETY: all bytes up to `cur` are initialized (`cur <= cap`).
            unsafe { out.set_len(cur) };
            let extra = (len - pos)
                .saturating_add((len - pos) >> 2)
                .saturating_add(224);
            out.reserve(extra);
            dst = out.as_mut_ptr();
            cap = out.capacity();
        }
        // SAFETY: `pos + 64 <= len` and `cap - cur >= 224 >= 32`.
        let v = unsafe {
            let v = _mm256_loadu_si256(src.add(pos).cast::<__m256i>());
            _mm256_storeu_si256(dst.add(cur).cast::<__m256i>(), v);
            v
        };
        let h = _mm256_or_si256(
            _mm256_cmpeq_epi8(_mm256_max_epu8(v, v_1f), v_1f),
            _mm256_or_si256(_mm256_cmpeq_epi8(v, v_quot), _mm256_cmpeq_epi8(v, v_bslash)),
        );
        let mut mask = _mm256_movemask_epi8(h) as u32;
        if mask == 0 {
            cur += 32;
            pos += 32;
            continue;
        }
        let bit = mask.trailing_zeros() as usize;
        cur += bit;
        // SAFETY: `pos + bit < pos + 32 < len`; `cur` moved at most 31 bytes from
        // chunk start, leaving `>= 193` writable bytes.
        cur += unsafe { write_escape_byte_raw(dst.add(cur), *src.add(pos + bit)) };
        let mut prev = bit + 1;
        mask &= mask - 1;
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            let run = bit - prev;
            // SAFETY: `pos + prev + 32 <= pos + 64 <= len`; remaining capacity is
            // `>= 32` for the 32B over-copy plus `>= 6` for the escape write because
            // total chunk output is bounded by `32 * 6 = 192 <= 224 - 32`.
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
        // SAFETY: `pos + prev + 32 <= pos + 64 <= len`, and `cap - cur >= 32`
        // (even after 32 escapes, `224 - 192 = 32`).
        unsafe {
            let t = _mm256_loadu_si256(src.add(pos + prev).cast::<__m256i>());
            _mm256_storeu_si256(dst.add(cur).cast::<__m256i>(), t);
        }
        cur += rem;
        pos += 32;
    }

    // Final `< 64` bytes: exact bounded copy (no over-reads past `bytes.len()`).
    let rem_bytes = len - pos;
    if rem_bytes > 0 {
        let need = rem_bytes * 6;
        if cap - cur < need {
            // SAFETY: all bytes up to `cur` are initialized (`cur <= cap`).
            unsafe { out.set_len(cur) };
            out.reserve(need);
            dst = out.as_mut_ptr();
        }
        if pos + 32 <= len {
            // SAFETY: `pos + 32 <= len` and remaining capacity is `>= 32 * 6 = 192`.
            let v = unsafe {
                let v = _mm256_loadu_si256(src.add(pos).cast::<__m256i>());
                _mm256_storeu_si256(dst.add(cur).cast::<__m256i>(), v);
                v
            };
            let h = _mm256_or_si256(
                _mm256_cmpeq_epi8(_mm256_max_epu8(v, v_1f), v_1f),
                _mm256_or_si256(_mm256_cmpeq_epi8(v, v_quot), _mm256_cmpeq_epi8(v, v_bslash)),
            );
            let mut mask = _mm256_movemask_epi8(h) as u32;
            if mask == 0 {
                cur += 32;
            } else {
                let bit = mask.trailing_zeros() as usize;
                cur += bit;
                // SAFETY: `pos + bit < len` and remaining capacity is `>= 6`.
                cur += unsafe { write_escape_byte_raw(dst.add(cur), *src.add(pos + bit)) };
                let mut prev = bit + 1;
                mask &= mask - 1;
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    let run = bit - prev;
                    if run > 0 {
                        // SAFETY: `run < 32`, `pos + prev + run < len`, writable within `need`.
                        unsafe { copy_le32(src.add(pos + prev), dst.add(cur), run) };
                        cur += run;
                    }
                    // SAFETY: `pos + bit < len`, writable within `need`.
                    cur += unsafe { write_escape_byte_raw(dst.add(cur), *src.add(pos + bit)) };
                    prev = bit + 1;
                    mask &= mask - 1;
                }
                let rem = 32 - prev;
                if rem > 0 {
                    // SAFETY: `rem < 32`, `pos + prev + rem == pos + 32 <= len`, writable within `need`.
                    unsafe { copy_le32(src.add(pos + prev), dst.add(cur), rem) };
                    cur += rem;
                }
            }
            pos += 32;
        }
        for i in pos..len {
            // SAFETY: `i < len`; `need == rem_bytes * 6` covers up to 6 bytes per input byte.
            unsafe {
                let b = *src.add(i);
                if byte_needs_json_escape(b) {
                    cur += write_escape_byte_raw(dst.add(cur), b);
                } else {
                    *dst.add(cur) = b;
                    cur += 1;
                }
            }
        }
    }
    // SAFETY: all bytes up to `cur` are initialized (`cur <= out.capacity()`).
    unsafe { out.set_len(cur) };
}

#[inline]
fn write_json_str_body_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    if bytes.len() >= 32 && has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support and caller reserved `>= bytes.len()`.
        unsafe { write_json_str_body_avx2(out, bytes) };
        return;
    }
    write_json_str_body_swar(out, bytes);
}

/// Write the JSON-escaped body of `s` (without surrounding quotes) into `out`.
#[inline]
pub(crate) fn write_json_str_body(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    out.reserve(bytes.len());
    write_json_str_body_bytes(out, bytes);
}

/// Write a quoted, JSON-escaped string directly into `out`, matching
/// `serde_json::to_writer(&mut *out, s)` byte-for-byte.
#[inline]
pub(crate) fn write_json_str(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    out.reserve(bytes.len() + 2);
    out.push(b'"');
    write_json_str_body_bytes(out, bytes);
    out.push(b'"');
}

/// Write a decimal `u64` directly into a `String` without `std::fmt` overhead
/// or heap allocation.
#[inline]
pub(crate) fn push_u64_str(out: &mut String, mut value: u64) {
    if value < 10 {
        out.push((b'0' + value as u8) as char);
        return;
    }
    if value < 100 {
        let i = (value as usize) * 2;
        out.push_str(&DEC_PAIRS_STR[i..i + 2]);
        return;
    }
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    while value >= 100 {
        let rem = (value % 100) as usize * 2;
        value /= 100;
        pos -= 2;
        buf[pos] = DEC_PAIRS[rem];
        buf[pos + 1] = DEC_PAIRS[rem + 1];
    }
    if value >= 10 {
        let rem = (value as usize) * 2;
        pos -= 2;
        buf[pos] = DEC_PAIRS[rem];
        buf[pos + 1] = DEC_PAIRS[rem + 1];
    } else {
        pos -= 1;
        buf[pos] = b'0' + value as u8;
    }
    out.push_str(std::str::from_utf8(&buf[pos..]).expect("decimal digits are ASCII"));
}

/// Write a decimal `i64` directly into a `String` without `std::fmt` overhead
/// or heap allocation.
#[inline]
pub(crate) fn push_i64_str(out: &mut String, value: i64) {
    if value < 0 {
        out.push('-');
    }
    push_u64_str(out, value.unsigned_abs());
}

/// Write a JSON `f64` directly into a `String`, matching
/// `serde_json::Value::from(value).to_string()` byte-for-byte without heap
/// allocation (`+0.0` -> `"0.0"`, non-finite -> `"null"`, finite -> `ryu`).
#[inline]
pub(crate) fn push_json_f64_str(out: &mut String, value: f64) {
    if value.to_bits() == 0 {
        out.push_str("0.0");
        return;
    }
    if !value.is_finite() {
        out.push_str("null");
        return;
    }
    struct StackBuf {
        buf: [u8; 32],
        len: usize,
    }
    impl std::io::Write for StackBuf {
        #[inline]
        fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
            let avail = self.buf.len() - self.len;
            if data.len() > avail {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WriteZero,
                    "stack float buffer overflow",
                ));
            }
            self.buf[self.len..self.len + data.len()].copy_from_slice(data);
            self.len += data.len();
            Ok(data.len())
        }
        #[inline]
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut stack = StackBuf {
        buf: [0u8; 32],
        len: 0,
    };
    serde_json::to_writer(&mut stack, &value).expect("finite f64 fits in 32-byte stack buffer");
    out.push_str(std::str::from_utf8(&stack.buf[..stack.len]).expect("JSON float is ASCII"));
}

/// Write `f64` in Rust `Display` (`{}`) format directly into a `String`,
/// skipping `core::fmt::float` for positive zero (`"0"`).
#[inline]
pub(crate) fn push_f64_display_str(out: &mut String, value: f64) {
    if value.to_bits() == 0 {
        out.push('0');
        return;
    }
    use std::fmt::Write as _;
    let _ = write!(out, "{value}");
}

/// Write `f64` in fixed 6-decimal (`{:.6}`) format directly into a `String`,
/// skipping `core::fmt::float` for positive zero (`"0.000000"`).
#[inline]
pub(crate) fn push_f64_fixed6_str(out: &mut String, value: f64) {
    if value.to_bits() == 0 {
        out.push_str("0.000000");
        return;
    }
    use std::fmt::Write as _;
    let _ = write!(out, "{value:.6}");
}

/// Truncates a `String`'s backing buffer back to its pre-call valid UTF-8
/// length if an allocation panics while writing escaped bytes.
struct Utf8Guard<'a> {
    buf: &'a mut Vec<u8>,
    orig_len: usize,
}

impl Drop for Utf8Guard<'_> {
    fn drop(&mut self) {
        self.buf.truncate(self.orig_len);
    }
}

/// Write the JSON-escaped body of `s` (without surrounding quotes) directly
/// into a `String` using AVX2 (or SWAR fallback) with zero UTF-8 re-validation.
#[inline]
pub(crate) fn push_json_str_body(out: &mut String, s: &str) {
    let orig_len = out.len();
    let guard = Utf8Guard {
        // SAFETY: `s` is valid UTF-8 and every JSON escape target (`< 0x20`, `"`, `\`)
        // and replacement sequence is ASCII (`< 0x80`), so the appended bytes remain
        // strictly valid UTF-8. `Utf8Guard` restores `orig_len` on any unwind.
        buf: unsafe { out.as_mut_vec() },
        orig_len,
    };
    write_json_str_body(guard.buf, s);
    std::mem::forget(guard);
}

/// Write a quoted, JSON-escaped string directly into a `String`, matching
/// `serde_json::to_string(s)` byte-for-byte with zero UTF-8 re-validation.
#[inline]
pub(crate) fn push_json_str(out: &mut String, s: &str) {
    let orig_len = out.len();
    let guard = Utf8Guard {
        // SAFETY: `s` is valid UTF-8 and the enclosing quotes plus all JSON escape
        // sequences are ASCII (`< 0x80`), so the appended bytes remain strictly valid
        // UTF-8. `Utf8Guard` restores `orig_len` on any unwind.
        buf: unsafe { out.as_mut_vec() },
        orig_len,
    };
    write_json_str(guard.buf, s);
    std::mem::forget(guard);
}

/// Write an arbitrary [`serde_json::Value`] directly into a `String` in
/// compact JSON form, matching `value.to_string()` byte-for-byte without
/// allocating an intermediate `String` or `Vec<u8>`.
pub(crate) fn push_json_value_str(out: &mut String, value: &serde_json::Value) {
    match value {
        serde_json::Value::Null => out.push_str("null"),
        serde_json::Value::Bool(true) => out.push_str("true"),
        serde_json::Value::Bool(false) => out.push_str("false"),
        serde_json::Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                push_u64_str(out, u);
            } else if let Some(i) = n.as_i64() {
                push_i64_str(out, i);
            } else if let Some(f) = n.as_f64() {
                push_json_f64_str(out, f);
            } else {
                use std::fmt::Write as _;
                let _ = write!(out, "{n}");
            }
        }
        serde_json::Value::String(s) => push_json_str(out, s),
        serde_json::Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                push_json_value_str(out, item);
            }
            out.push(']');
        }
        serde_json::Value::Object(map) => {
            out.push('{');
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                push_json_str(out, k);
                out.push(':');
                push_json_value_str(out, v);
            }
            out.push('}');
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_json_str_matches_serde_json_exhaustively() {
        // Every single ASCII byte 0x00..=0x7F and representative UTF-8 scalars.
        for b in 0u8..=0x7f {
            let bytes = [b];
            let s = std::str::from_utf8(&bytes).unwrap();
            let mut got = Vec::new();
            write_json_str(&mut got, s);
            let want = serde_json::to_vec(s).unwrap();
            assert_eq!(got, want, "byte 0x{b:02x}");
        }
        let specials: &[u8] = &[
            0x00, 0x01, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x1e, 0x1f, 0x20, b'"', b'\\',
            0x7f,
        ];
        for &sp in specials {
            for prefix_len in 0..=17 {
                for suffix_len in 0..=17 {
                    let mut raw = vec![b'a'; prefix_len];
                    raw.push(sp);
                    raw.extend(std::iter::repeat_n(b'z', suffix_len));
                    let s = std::str::from_utf8(&raw).unwrap();
                    let mut got = Vec::new();
                    write_json_str(&mut got, s);
                    let want = serde_json::to_vec(s).unwrap();
                    assert_eq!(
                        got, want,
                        "sp=0x{sp:02x} prefix={prefix_len} suffix={suffix_len}"
                    );
                }
            }
        }
        // Multibyte UTF-8 including U+0080, U+009F (0xc2 0x9f), U+2028, U+2029, emoji,
        // CJK, and dense JSON tool-call argument fragments.
        for sample in [
            "",
            "hello world",
            "plain_identifier_1234567890",
            "\u{0080}\u{009f}\u{07ff}\u{0800}\u{2028}\u{2029}αβγ中文🦀",
            "{\"path\":\"crates/ember-cli/src/serve/wire.rs\",\"content\":\"fn main() {\\n\\tprintln!(\\\"hi\\\");\\n}\\n\"}",
            "\"\"\"\\\\\\\n\r\t\x08\x0c\x00\x1f",
            "abcdefgh\u{009f}ijklmno\"pqrstuv\\wxyz0123\n456789",
        ] {
            let mut got = Vec::new();
            write_json_str(&mut got, sample);
            let want = serde_json::to_vec(sample).unwrap();
            assert_eq!(got, want, "sample={sample:?}");
        }
    }

    #[test]
    fn write_u64_ascii_matches_std_decimal_across_all_widths() {
        let mut cases: Vec<u64> = (0..=1_024).collect();
        let mut p = 1u64;
        for _ in 0..20 {
            cases.push(p.saturating_sub(1));
            cases.push(p);
            cases.push(p.saturating_add(1));
            p = p.saturating_mul(10);
        }
        cases.extend([u32::MAX as u64, u64::MAX - 1, u64::MAX]);
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..500 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            cases.push(state);
        }
        let mut buf = Vec::new();
        for v in cases {
            buf.clear();
            write_u64_ascii(&mut buf, v);
            assert_eq!(std::str::from_utf8(&buf).unwrap(), v.to_string(), "v={v}");
        }
    }

    #[test]
    fn with_wire_buf_handles_reentrancy_and_trims_oversized_capacity() {
        let outer = with_wire_buf(|buf| {
            buf.extend_from_slice(b"outer");
            let inner = with_wire_buf(|nested| {
                nested.extend_from_slice(b"inner");
                nested.clone()
            });
            assert_eq!(inner, b"inner");
            buf.clone()
        });
        assert_eq!(outer, b"outer");

        with_wire_buf(|buf| {
            buf.resize(WIRE_SCRATCH_MAX_CAP + 4096, b'x');
        });
        with_wire_buf(|buf| {
            assert!(buf.is_empty());
            assert!(buf.capacity() <= WIRE_SCRATCH_MAX_CAP);
        });
    }

    #[test]
    fn push_str_numeric_and_json_helpers_match_serde_and_std_exhaustively() {
        let mut s = String::new();
        for v in (0..=1_024u64).chain([u32::MAX as u64, u64::MAX - 1, u64::MAX]) {
            s.clear();
            push_u64_str(&mut s, v);
            assert_eq!(s, v.to_string(), "u64={v}");
        }
        for v in (-1_024..=1_024i64).chain([i64::MIN, i64::MIN + 1, i64::MAX - 1, i64::MAX]) {
            s.clear();
            push_i64_str(&mut s, v);
            assert_eq!(s, v.to_string(), "i64={v}");
        }
        let floats = [
            0.0f64,
            -0.0,
            1.0,
            -1.0,
            0.000_000_5,
            0.000_025,
            0.123_456_789,
            1.0 / 3.0,
            1e-9,
            1e-6,
            1e20,
            12345.678901234,
            f64::MIN_POSITIVE,
            f64::MAX,
            f64::MIN,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for f in floats {
            s.clear();
            push_json_f64_str(&mut s, f);
            assert_eq!(
                s,
                serde_json::Value::from(f).to_string(),
                "json f64={f:?} bits={:#x}",
                f.to_bits()
            );
            s.clear();
            push_f64_display_str(&mut s, f);
            assert_eq!(s, format!("{f}"), "display f64={f:?}");
            s.clear();
            push_f64_fixed6_str(&mut s, f);
            assert_eq!(s, format!("{f:.6}"), "fixed6 f64={f:?}");
        }
        for b in 0u8..=0x7f {
            let bytes = [b];
            let sample = std::str::from_utf8(&bytes).unwrap();
            s.clear();
            push_json_str(&mut s, sample);
            assert_eq!(s, serde_json::to_string(sample).unwrap(), "byte=0x{b:02x}");
        }
        let val = serde_json::json!({
            "z_null": null,
            "a_bools": [true, false],
            "nums": [0, -1, 42, -9_000_000_000_000_i64, 18_446_744_073_709_551_615_u64, 0.0, -0.0, 2.75],
            "text": "quote\"slash\\nl\ntab\tctrl\x07utf8🦀",
            "nested": {"k": [1, {"inner": "ok"}]},
        });
        s.clear();
        push_json_value_str(&mut s, &val);
        assert_eq!(s, val.to_string());

        let mut bytes_out = Vec::new();
        for v in (-1_024..=1_024i64).chain([i64::MIN, i64::MIN + 1, i64::MAX - 1, i64::MAX]) {
            bytes_out.clear();
            write_i64_ascii(&mut bytes_out, v);
            assert_eq!(bytes_out, v.to_string().as_bytes(), "write_i64={v}");
        }
        bytes_out.clear();
        write_json_value_into(&mut bytes_out, &val);
        assert_eq!(bytes_out, serde_json::to_vec(&val).unwrap());
    }

    #[test]
    fn avx2_and_swar_json_escapers_match_serde_across_simd_boundaries() {
        // Test every ASCII escape/control byte at every offset 0..=66 (straddling
        // 8/16/32/64-byte boundaries) and every suffix length across chunk tails.
        let specials: &[u8] = &[
            0x00, 0x01, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x1e, 0x1f, 0x20, b'"', b'\\',
            0x7f,
        ];
        let mut got_vec = Vec::new();
        let mut got_swar = Vec::new();
        let mut got_str = String::new();
        for &sp in specials {
            for prefix_len in [
                0usize, 1, 7, 8, 15, 16, 30, 31, 32, 33, 62, 63, 64, 65, 95, 96,
            ] {
                for suffix_len in [0usize, 1, 7, 15, 31, 32, 33, 63, 64, 65] {
                    let mut raw = vec![b'a'; prefix_len];
                    raw.push(sp);
                    raw.extend(std::iter::repeat_n(b'z', suffix_len));
                    let s = std::str::from_utf8(&raw).unwrap();
                    let want = serde_json::to_vec(s).unwrap();

                    got_vec.clear();
                    write_json_str(&mut got_vec, s);
                    assert_eq!(
                        got_vec, want,
                        "write sp=0x{sp:02x} p={prefix_len} s={suffix_len}"
                    );

                    got_swar.clear();
                    got_swar.push(b'"');
                    write_json_str_body_swar(&mut got_swar, s.as_bytes());
                    got_swar.push(b'"');
                    assert_eq!(
                        got_swar, want,
                        "swar sp=0x{sp:02x} p={prefix_len} s={suffix_len}"
                    );

                    got_str.clear();
                    push_json_str(&mut got_str, s);
                    assert_eq!(
                        got_str.as_bytes(),
                        want.as_slice(),
                        "push sp=0x{sp:02x} p={prefix_len} s={suffix_len}"
                    );
                }
            }
        }

        // Worst-case 6x expansion across multiple 32B/64B chunks (all 0x00..=0x1f).
        for n in [0usize, 1, 31, 32, 33, 63, 64, 65, 96, 128, 160, 257] {
            let raw: Vec<u8> = (0..n).map(|i| (i % 32) as u8).collect();
            let s = std::str::from_utf8(&raw).unwrap();
            let want = serde_json::to_vec(s).unwrap();
            got_vec.clear();
            write_json_str(&mut got_vec, s);
            assert_eq!(got_vec, want, "all-ctrl n={n}");
            got_str.clear();
            push_json_str(&mut got_str, s);
            assert_eq!(got_str.as_bytes(), want.as_slice(), "all-ctrl push n={n}");
        }

        // Multibyte UTF-8 scalars straddling 31/32 and 63/64 boundaries + dense JSON.
        for pad in 0..=66usize {
            for scalar in ["\u{0080}", "\u{009f}", "é", "中", "🦀", "\u{2028}"] {
                let s = format!(
                    "{}{scalar}\"quote\"\\slash\n{scalar}{}",
                    "x".repeat(pad),
                    "y".repeat(66 - pad)
                );
                let want = serde_json::to_vec(&s).unwrap();
                got_vec.clear();
                write_json_str(&mut got_vec, &s);
                assert_eq!(got_vec, want, "utf8 pad={pad} scalar={scalar:?}");
                got_str.clear();
                push_json_str(&mut got_str, &s);
                assert_eq!(got_str.as_bytes(), want.as_slice(), "utf8 push pad={pad}");
            }
        }
    }

    #[test]
    #[ignore = "microbenchmark: run with --release -- --ignored --nocapture"]
    fn wire_encode_avx2_vs_swar_bench() {
        use std::hint::black_box;
        use std::time::Instant;

        let json_frag = "{\"path\":\"crates/ember-cli/src/serve/wire.rs\",\"content\":\"fn main() {\\n\\tprintln!(\\\"hi\\\");\\n}\\n\"},";
        let cases: Vec<(&str, String, usize)> = vec![
            ("short_clean_5", "hello".to_owned(), 500_000),
            ("short_esc_10", "hi \"ok\"\n\\z".to_owned(), 500_000),
            ("clean_64", "a".repeat(64), 200_000),
            (
                "clean_256",
                "abcdefghijklmnopqrstuvwxyz012345".repeat(8),
                100_000,
            ),
            (
                "clean_4k",
                "abcdefghijklmnopqrstuvwxyz012345".repeat(128),
                20_000,
            ),
            (
                "clean_64k",
                "abcdefghijklmnopqrstuvwxyz012345".repeat(2048),
                2_000,
            ),
            ("dense_json_192", json_frag.repeat(2), 50_000),
            ("dense_json_4k", json_frag.repeat(42), 10_000),
            ("dense_json_16k", json_frag.repeat(168), 3_000),
            ("dense_json_64k", json_frag.repeat(672), 1_000),
            (
                "code_nl_4k",
                "    let total_tokens = batch.live_tokens.saturating_add(draft_count);\n"
                    .repeat(60),
                15_000,
            ),
            (
                "utf8_mixed_4k",
                "你好世界 café 🚀 DeepSeek-V4.1 reasoning token stream 漢字 αβγ — \"quote\"\n"
                    .repeat(50),
                10_000,
            ),
        ];

        let mut checksum = 0usize;
        for (name, sample, iters) in &cases {
            let mut swar_out = Vec::with_capacity(sample.len() * 2 + 64);
            swar_out.push(b'"');
            write_json_str_body_swar(&mut swar_out, sample.as_bytes());
            swar_out.push(b'"');
            let mut prod_out = Vec::with_capacity(sample.len() * 2 + 64);
            write_json_str(&mut prod_out, sample);
            assert_eq!(swar_out, prod_out, "parity mismatch on {name}");
            checksum = checksum.wrapping_add(prod_out.len());

            let run_median = |mut f: Box<dyn FnMut(&mut Vec<u8>)>| -> f64 {
                let mut buf = Vec::with_capacity(sample.len() * 2 + 64);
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

            let s = sample.as_str();
            let swar_ns = run_median(Box::new(|b| {
                let bytes = black_box(s).as_bytes();
                b.reserve(bytes.len() + 2);
                b.push(b'"');
                write_json_str_body_swar(b, bytes);
                b.push(b'"');
            }));
            let prod_ns = run_median(Box::new(|b| write_json_str(b, black_box(s))));
            eprintln!(
                "WIRE_ENCODE_BENCH {name:16} len={:6} swar_ns={swar_ns:8.1} prod_ns={prod_ns:8.1} speedup={:4.2}x",
                sample.len(),
                swar_ns / prod_ns
            );
        }
        eprintln!("WIRE_ENCODE_BENCH checksum={checksum}");
    }
}
