//! Fast, bounded, zero-allocation JSON wire helpers for the planner ledger.
//!
//! Every helper emits the exact byte sequence `serde_json` produces for the
//! corresponding Rust primitive or struct field, while enforcing the fleet
//! segment's hard byte cap inside an inline reusable `Vec<u8>` before flushing
//! each completed record to the underlying `BufWriter<File>`.

use std::io::{self, Write};

const DIGIT_PAIRS: &[u8; 200] = b"\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";

/// Hard-budgeted sink over a reusable `Vec<u8>` scratch buffer.
///
/// Enforces the byte ceiling before extending `buf`, so an oversized record
/// halts serialization at the first write that would cross the reservation
/// without allocating past `remaining`.
pub(crate) struct BudgetVecWriter<'a> {
    buf: &'a mut Vec<u8>,
    remaining: u64,
    used: u64,
    exhausted: bool,
}

impl<'a> BudgetVecWriter<'a> {
    #[inline]
    pub(crate) fn new(buf: &'a mut Vec<u8>, remaining: u64) -> Self {
        buf.clear();
        Self {
            buf,
            remaining,
            used: 0,
            exhausted: false,
        }
    }

    #[inline]
    pub(crate) fn used(&self) -> u64 {
        self.used
    }

    #[inline]
    pub(crate) fn exhausted(&self) -> bool {
        self.exhausted
    }
}

impl Write for BudgetVecWriter<'_> {
    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let len = bytes.len() as u64;
        if len > self.remaining {
            self.exhausted = true;
            return Err(io::Error::other("fleet segment byte budget exhausted"));
        }
        self.buf.extend_from_slice(bytes);
        self.remaining -= len;
        self.used += len;
        Ok(bytes.len())
    }

    #[inline(always)]
    fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
        let len = bytes.len() as u64;
        if len > self.remaining {
            self.exhausted = true;
            return Err(io::Error::other("fleet segment byte budget exhausted"));
        }
        self.buf.extend_from_slice(bytes);
        self.remaining -= len;
        self.used += len;
        Ok(())
    }

    #[inline]
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[inline]
pub(crate) fn write_u64<W: Write + ?Sized>(out: &mut W, mut n: u64) -> io::Result<()> {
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
    out.write_all(&buf[pos..])
}

#[inline]
pub(crate) fn write_i64<W: Write + ?Sized>(out: &mut W, n: i64) -> io::Result<()> {
    if n >= 0 {
        return write_u64(out, n as u64);
    }
    let mut buf = [0u8; 21];
    let mut mag = n.unsigned_abs();
    let mut pos = buf.len();
    while mag >= 100 {
        let rem = (mag % 100) as usize * 2;
        mag /= 100;
        pos -= 2;
        buf[pos] = DIGIT_PAIRS[rem];
        buf[pos + 1] = DIGIT_PAIRS[rem + 1];
    }
    if mag >= 10 {
        let idx = mag as usize * 2;
        pos -= 2;
        buf[pos] = DIGIT_PAIRS[idx];
        buf[pos + 1] = DIGIT_PAIRS[idx + 1];
    } else {
        pos -= 1;
        buf[pos] = b'0' + mag as u8;
    }
    pos -= 1;
    buf[pos] = b'-';
    out.write_all(&buf[pos..])
}

#[inline]
pub(crate) fn write_u32<W: Write + ?Sized>(out: &mut W, n: u32) -> io::Result<()> {
    write_u64(out, u64::from(n))
}

#[inline]
pub(crate) fn write_u8<W: Write + ?Sized>(out: &mut W, n: u8) -> io::Result<()> {
    write_u64(out, u64::from(n))
}

#[inline]
pub(crate) fn write_usize<W: Write + ?Sized>(out: &mut W, n: usize) -> io::Result<()> {
    write_u64(out, n as u64)
}

#[inline]
pub(crate) fn write_bool<W: Write + ?Sized>(out: &mut W, v: bool) -> io::Result<()> {
    out.write_all(if v { b"true" } else { b"false" })
}

#[inline]
pub(crate) fn write_opt_u64<W: Write + ?Sized>(out: &mut W, v: Option<u64>) -> io::Result<()> {
    match v {
        Some(n) => write_u64(out, n),
        None => out.write_all(b"null"),
    }
}

#[inline]
pub(crate) fn write_opt_u32<W: Write + ?Sized>(out: &mut W, v: Option<u32>) -> io::Result<()> {
    match v {
        Some(n) => write_u32(out, n),
        None => out.write_all(b"null"),
    }
}

#[inline]
pub(crate) fn write_opt_u8<W: Write + ?Sized>(out: &mut W, v: Option<u8>) -> io::Result<()> {
    match v {
        Some(n) => write_u8(out, n),
        None => out.write_all(b"null"),
    }
}

#[inline]
pub(crate) fn write_opt_usize<W: Write + ?Sized>(out: &mut W, v: Option<usize>) -> io::Result<()> {
    match v {
        Some(n) => write_usize(out, n),
        None => out.write_all(b"null"),
    }
}

/// Write a JSON string literal byte-for-byte identically to `serde_json`.
///
/// Fast-paths plain ASCII strings containing no quotes, backslashes, or control
/// bytes (covering every graph name, role, site, route, and reject reason).
#[inline]
pub(crate) fn write_json_str<W: Write + ?Sized>(out: &mut W, s: &str) -> io::Result<()> {
    let bytes = s.as_bytes();
    if bytes.iter().all(|&b| b >= 0x20 && b != b'"' && b != b'\\') {
        out.write_all(b"\"")?;
        out.write_all(bytes)?;
        out.write_all(b"\"")
    } else {
        serde_json::to_writer(out, s).map_err(io::Error::other)
    }
}

#[inline]
pub(crate) fn write_opt_json_str<W: Write + ?Sized>(
    out: &mut W,
    s: Option<&str>,
) -> io::Result<()> {
    match s {
        Some(text) => write_json_str(out, text),
        None => out.write_all(b"null"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primitive_writers_match_serde_json_byte_for_byte() {
        for v in [
            0u64,
            1,
            9,
            10,
            99,
            100,
            999,
            1_000,
            12_345_678_901_234,
            u64::MAX - 1,
            u64::MAX,
        ] {
            let mut got = Vec::new();
            write_u64(&mut got, v).unwrap();
            assert_eq!(got, serde_json::to_vec(&v).unwrap(), "u64 {v}");
        }
        for v in [
            i64::MIN,
            i64::MIN + 1,
            -100_000,
            -100,
            -99,
            -10,
            -9,
            -1,
            0,
            1,
            9,
            10,
            99,
            100,
            i64::MAX,
        ] {
            let mut got = Vec::new();
            write_i64(&mut got, v).unwrap();
            assert_eq!(got, serde_json::to_vec(&v).unwrap(), "i64 {v}");
        }
        for s in [
            "",
            "packed-speculative32x8-drafts7-tokens128",
            "quote\"slash\\ctrl\n\t\x01utf8-é-🚀",
        ] {
            let mut got = Vec::new();
            write_json_str(&mut got, s).unwrap();
            assert_eq!(got, serde_json::to_vec(s).unwrap(), "str {s:?}");
        }
    }

    #[test]
    fn budget_vec_writer_enforces_exact_cap_without_exceeding_remaining() {
        let mut buf = Vec::new();
        {
            let mut w = BudgetVecWriter::new(&mut buf, 10);
            w.write_all(b"hello").unwrap();
            assert_eq!(w.used(), 5);
            assert!(!w.exhausted());
            w.write_all(b"12345").unwrap();
            assert_eq!(w.used(), 10);
            assert!(!w.exhausted());
            assert!(w.write_all(b"!").is_err());
            assert!(w.exhausted());
            assert_eq!(w.used(), 10);
        }
        assert_eq!(buf, b"hello12345");

        {
            let mut w = BudgetVecWriter::new(&mut buf, 4);
            assert!(w.write(b"12345").is_err());
            assert!(w.exhausted());
            assert_eq!(w.used(), 0);
        }
        assert!(buf.is_empty());
    }
}
