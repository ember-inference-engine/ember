//! Minimal protobuf wire-format reader and writer.
//!
//! Flare ships no `.proto` files; every schema in this crate was recovered
//! empirically (see `docs/01-format.md`). A generic decoder is therefore the
//! right primitive: it lets us parse what is there, tolerate fields we have
//! not identified, and re-emit bytes exactly.

use crate::Error;

/// A decoded field value. Byte strings borrow from the input.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Val<'a> {
    Varint(u64),
    Fixed64(u64),
    Fixed32(u32),
    Bytes(&'a [u8]),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Field<'a> {
    pub num: u32,
    pub wire: u8,
    pub value: Val<'a>,
}

impl<'a> Field<'a> {
    pub(crate) const EMPTY: Self = Self {
        num: 0,
        wire: 0,
        value: Val::Varint(0),
    };

    pub fn as_u64(&self) -> Option<u64> {
        match self.value {
            Val::Varint(v) => Some(v),
            Val::Fixed64(v) => Some(v),
            Val::Fixed32(v) => Some(v as u64),
            Val::Bytes(_) => None,
        }
    }
    pub fn as_bytes(&self) -> Option<&'a [u8]> {
        match self.value {
            Val::Bytes(b) => Some(b),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&'a str> {
        self.as_bytes().and_then(|b| std::str::from_utf8(b).ok())
    }
    pub fn as_f32(&self) -> Option<f32> {
        match self.value {
            Val::Fixed32(v) => Some(f32::from_bits(v)),
            Val::Varint(v) => Some(f32::from_bits(v as u32)),
            Val::Fixed64(v) => Some(f32::from_bits(v as u32)),
            Val::Bytes(_) => None,
        }
    }
}

#[inline]
pub fn read_varint(buf: &[u8], pos: &mut usize) -> Result<u64, Error> {
    let p = *pos;
    if p < buf.len() {
        let b0 = buf[p];
        if b0 < 0x80 {
            *pos = p + 1;
            return Ok(u64::from(b0));
        }
        if p + 1 < buf.len() {
            let b1 = buf[p + 1];
            if b1 < 0x80 {
                *pos = p + 2;
                return Ok(u64::from(b0 & 0x7f) | (u64::from(b1) << 7));
            }
            if p + 2 < buf.len() {
                let b2 = buf[p + 2];
                if b2 < 0x80 {
                    *pos = p + 3;
                    return Ok(u64::from(b0 & 0x7f)
                        | (u64::from(b1 & 0x7f) << 7)
                        | (u64::from(b2) << 14));
                }
                if p + 3 < buf.len() {
                    let b3 = buf[p + 3];
                    if b3 < 0x80 {
                        *pos = p + 4;
                        return Ok(u64::from(b0 & 0x7f)
                            | (u64::from(b1 & 0x7f) << 7)
                            | (u64::from(b2 & 0x7f) << 14)
                            | (u64::from(b3) << 21));
                    }
                }
            }
        }
    }
    read_varint_slow(buf, pos)
}

/// Largest field number a protobuf wire key can carry (`2^29 - 1`).
pub(crate) const MAX_FIELD_NUMBER: u64 = (1 << 29) - 1;

#[cold]
fn read_varint_slow(buf: &[u8], pos: &mut usize) -> Result<u64, Error> {
    let mut out: u64 = 0;
    let mut shift = 0u32;
    loop {
        if *pos >= buf.len() {
            return Err(Error::Protobuf("truncated varint".into()));
        }
        let b = buf[*pos];
        *pos += 1;
        // A u64 varint is at most ten bytes. The tenth byte may carry only
        // bit 63 (0 or 1), never continuation or overflow bits.
        if shift > 63 || (shift == 63 && b > 1) {
            return Err(Error::Protobuf("varint overflow".into()));
        }
        out |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Ok(out);
        }
        shift += 7;
    }
}

/// Zero-allocation streaming iterator over protobuf wire fields.
#[derive(Clone)]
pub struct FieldIter<'a> {
    buf: &'a [u8],
    pos: usize,
}

/// Stream every field of a protobuf message without allocating a `Vec`.
#[inline]
pub fn iter_fields(buf: &[u8]) -> FieldIter<'_> {
    FieldIter { buf, pos: 0 }
}

impl<'a> Iterator for FieldIter<'a> {
    type Item = Result<Field<'a>, Error>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.buf.len() {
            return None;
        }
        let buf = self.buf;
        let mut i = self.pos;
        let key = match read_varint(buf, &mut i) {
            Ok(v) => v,
            Err(e) => {
                self.pos = buf.len();
                return Some(Err(e));
            }
        };
        let raw_num = key >> 3;
        if raw_num == 0 {
            self.pos = buf.len();
            return Some(Err(Error::Protobuf(format!("field 0 at byte {i}"))));
        }
        if raw_num > MAX_FIELD_NUMBER {
            self.pos = buf.len();
            return Some(Err(Error::Protobuf(format!(
                "field number {raw_num} at byte {i} exceeds {MAX_FIELD_NUMBER}"
            ))));
        }
        let num = raw_num as u32;
        let wire = (key & 7) as u8;
        let value = match wire {
            0 => match read_varint(buf, &mut i) {
                Ok(v) => Val::Varint(v),
                Err(e) => {
                    self.pos = buf.len();
                    return Some(Err(e));
                }
            },
            1 => {
                if i + 8 > buf.len() {
                    self.pos = buf.len();
                    return Some(Err(Error::Protobuf("truncated fixed64".into())));
                }
                let v = u64::from_le_bytes(buf[i..i + 8].try_into().unwrap());
                i += 8;
                Val::Fixed64(v)
            }
            5 => {
                if i + 4 > buf.len() {
                    self.pos = buf.len();
                    return Some(Err(Error::Protobuf("truncated fixed32".into())));
                }
                let v = u32::from_le_bytes(buf[i..i + 4].try_into().unwrap());
                i += 4;
                Val::Fixed32(v)
            }
            2 => {
                let len = match read_varint(buf, &mut i) {
                    Ok(v) => v,
                    Err(e) => {
                        self.pos = buf.len();
                        return Some(Err(e));
                    }
                };
                let len_usize = match usize::try_from(len) {
                    Ok(v) => v,
                    Err(_) => {
                        self.pos = buf.len();
                        return Some(Err(Error::Protobuf(format!(
                            "field {num} length exceeds the host address space"
                        ))));
                    }
                };
                let end = match i.checked_add(len_usize) {
                    Some(v) => v,
                    None => {
                        self.pos = buf.len();
                        return Some(Err(Error::Protobuf(format!(
                            "field {num} length overflows the host address space"
                        ))));
                    }
                };
                if end > buf.len() {
                    self.pos = buf.len();
                    return Some(Err(Error::Protobuf(format!(
                        "truncated field {num}: want {len}, have {}",
                        buf.len() - i
                    ))));
                }
                let v = &buf[i..end];
                i = end;
                Val::Bytes(v)
            }
            3 | 4 => {
                self.pos = buf.len();
                return Some(Err(Error::Protobuf(format!(
                    "group wire type in field {num}"
                ))));
            }
            _ => {
                self.pos = buf.len();
                return Some(Err(Error::Protobuf(format!(
                    "wire type {wire} in field {num}"
                ))));
            }
        };
        self.pos = i;
        Some(Ok(Field { num, wire, value }))
    }
}

/// Decode every field of a message. Fails on truncated input, so it doubles as
/// a validity check: a byte string is a message iff this returns `Ok`.
pub fn fields(buf: &[u8]) -> Result<Vec<Field<'_>>, Error> {
    let mut out = Vec::new();
    for field in iter_fields(buf) {
        out.push(field?);
    }
    Ok(out)
}

/// True when `buf` is a well-formed message (used to tell "bytes" from "message").
pub fn is_message(buf: &[u8]) -> bool {
    if buf.is_empty() {
        return false;
    }
    for field in iter_fields(buf) {
        if field.is_err() {
            return false;
        }
    }
    true
}

/// Random access view over one message.
#[derive(Clone, Copy)]
pub struct Msg<'a>(pub &'a [u8]);

impl<'a> Msg<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Msg(buf)
    }
    pub fn fields(&self) -> Result<Vec<Field<'a>>, Error> {
        fields(self.0)
    }
    pub fn get(&self, num: u32) -> Result<Option<Val<'a>>, Error> {
        let mut found = None;
        for field in iter_fields(self.0) {
            let field = field?;
            if found.is_none() && field.num == num {
                found = Some(field.value);
            }
        }
        Ok(found)
    }
    pub fn all(&self, num: u32) -> Result<Vec<Val<'a>>, Error> {
        let mut out = Vec::new();
        for field in iter_fields(self.0) {
            let field = field?;
            if field.num == num {
                out.push(field.value);
            }
        }
        Ok(out)
    }
    pub fn u64(&self, num: u32) -> Result<Option<u64>, Error> {
        let mut found = None;
        for field in iter_fields(self.0) {
            let field = field?;
            if found.is_none() && field.num == num {
                found = Some(field);
            }
        }
        Ok(found.and_then(|f| f.as_u64()))
    }
    pub fn u64_or(&self, num: u32, default: u64) -> Result<u64, Error> {
        Ok(self.u64(num)?.unwrap_or(default))
    }
    /// A protobuf `int32`. A negative value is sign-extended to ten varint
    /// bytes, so the low 32 bits are the two's-complement value (`-1` for
    /// `0xFFFF_FFFF_FFFF_FFFF`).
    pub fn i32(&self, num: u32) -> Result<Option<i32>, Error> {
        Ok(self.u64(num)?.map(|value| value as u32 as i32))
    }
    pub fn bytes(&self, num: u32) -> Result<Option<&'a [u8]>, Error> {
        let mut found = None;
        for field in iter_fields(self.0) {
            let field = field?;
            if found.is_none() && field.num == num {
                found = Some(field);
            }
        }
        Ok(found.and_then(|f| f.as_bytes()))
    }
    pub fn msg(&self, num: u32) -> Result<Option<Msg<'a>>, Error> {
        Ok(self.bytes(num)?.map(Msg))
    }
    pub fn msgs(&self, num: u32) -> Result<Vec<Msg<'a>>, Error> {
        let mut out = Vec::new();
        for field in iter_fields(self.0) {
            let field = field?;
            if field.num == num {
                if let Val::Bytes(b) = field.value {
                    out.push(Msg(b));
                }
            }
        }
        Ok(out)
    }
    pub fn string(&self, num: u32) -> Result<Option<String>, Error> {
        Ok(self
            .bytes(num)?
            .map(|b| String::from_utf8_lossy(b).into_owned()))
    }
    pub fn str_or(&self, num: u32, default: &str) -> Result<String, Error> {
        Ok(self.string(num)?.unwrap_or_else(|| default.to_string()))
    }
    pub fn f32(&self, num: u32) -> Result<Option<f32>, Error> {
        let mut found = None;
        for field in iter_fields(self.0) {
            let field = field?;
            if found.is_none() && field.num == num {
                found = Some(field);
            }
        }
        Ok(found.and_then(|f| f.as_f32()))
    }
    /// Packed varint list (protobuf `repeated uint32` in one length-delimited field).
    pub fn packed_varints(&self, num: u32) -> Result<Vec<u64>, Error> {
        let mut out = Vec::new();
        for field in iter_fields(self.0) {
            let f = field?;
            if f.num != num {
                continue;
            }
            match f.value {
                Val::Bytes(b) => {
                    out.reserve(b.len() / 4);
                    let mut i = 0;
                    while i < b.len() {
                        out.push(read_varint(b, &mut i)?);
                    }
                }
                Val::Varint(v) => out.push(v),
                _ => {}
            }
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------- writing

pub fn put_varint(out: &mut Vec<u8>, v: u64) {
    let mut v = v;
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            out.push(b | 0x80);
        } else {
            out.push(b);
            return;
        }
    }
}

pub fn put_tag(out: &mut Vec<u8>, num: u32, wire: u8) {
    put_varint(out, ((num as u64) << 3) | wire as u64);
}

pub fn put_u64(out: &mut Vec<u8>, num: u32, v: u64) {
    put_tag(out, num, 0);
    put_varint(out, v);
}

pub fn put_bytes(out: &mut Vec<u8>, num: u32, b: &[u8]) {
    put_tag(out, num, 2);
    put_varint(out, b.len() as u64);
    out.extend_from_slice(b);
}

pub fn put_str(out: &mut Vec<u8>, num: u32, s: &str) {
    put_bytes(out, num, s.as_bytes());
}

/// One unpacked `fixed32` float value (`repeated float` wire form 2 of 2).
pub fn put_f32(out: &mut Vec<u8>, num: u32, v: f32) {
    put_tag(out, num, 5);
    out.extend_from_slice(&v.to_bits().to_le_bytes());
}

/// One packed `repeated float` value (wire form 1 of 2).
pub fn put_packed_f32(out: &mut Vec<u8>, num: u32, values: &[f32]) {
    let mut body = Vec::with_capacity(values.len() * 4);
    for value in values {
        body.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    put_bytes(out, num, &body);
}

pub fn put_msg(out: &mut Vec<u8>, num: u32, body: &[u8]) {
    put_bytes(out, num, body);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_scalars() {
        let mut b = Vec::new();
        put_u64(&mut b, 1, 950);
        put_str(&mut b, 2, "module-0");
        let f = fields(&b).unwrap();
        assert_eq!(f.len(), 2);
        assert_eq!(f[0].as_u64(), Some(950));
        assert_eq!(f[1].as_str(), Some("module-0"));
    }

    #[test]
    fn rejects_truncated() {
        assert!(fields(&[0x0a, 0x05, 0x01]).is_err());
    }

    #[test]
    fn a_max_length_varint_is_refused_without_overflowing() {
        // field 1, wire 2, then a ten-byte varint for u64::MAX.
        let mut buf = vec![0x0a];
        buf.extend_from_slice(&[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01]);
        let error = fields(&buf).unwrap_err();
        assert!(matches!(error, Error::Protobuf(_)), "{error:?}");
    }

    #[test]
    fn read_varint_covers_one_to_ten_byte_boundaries() {
        let values = [
            0u64,
            1,
            127,
            128,
            255,
            16_383,
            16_384,
            (1u64 << 21) - 1,
            1u64 << 21,
            u64::from(u32::MAX),
            u64::MAX,
        ];
        let mut buf = Vec::new();
        for &v in &values {
            put_varint(&mut buf, v);
        }
        let mut pos = 0usize;
        for &want in &values {
            assert_eq!(read_varint(&buf, &mut pos).unwrap(), want);
        }
        assert_eq!(pos, buf.len());
        // Truncated 2-byte varint must fail cleanly.
        let mut tpos = 0;
        assert!(read_varint(&[0x80], &mut tpos).is_err());
        let mut opos = 0;
        assert!(read_varint(&[0x80; 11], &mut opos).is_err());
    }

    #[test]
    fn msg_accessors_reject_trailing_malformed_bytes() {
        let mut buf = Vec::new();
        put_u64(&mut buf, 1, 42);
        put_bytes(&mut buf, 2, b"ok");
        put_f32(&mut buf, 3, 1.5);
        // Append a truncated length-delimited field 4.
        buf.extend_from_slice(&[0x22, 0x08, 0x01]);
        let msg = Msg::new(&buf);
        assert!(!is_message(&buf));
        assert!(msg.get(1).is_err());
        assert!(msg.u64(1).is_err());
        assert!(msg.bytes(2).is_err());
        assert!(msg.f32(3).is_err());
        assert!(msg.all(1).is_err());
        assert!(msg.msgs(2).is_err());
        assert!(msg.packed_varints(1).is_err());
    }

    #[test]
    fn a_ten_byte_varint_with_overflow_bits_is_refused() {
        let mut pos = 0;
        let max = [0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01];
        assert_eq!(read_varint(&max, &mut pos).unwrap(), u64::MAX);
        let mut pos = 0;
        let zero = [0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x00];
        assert_eq!(read_varint(&zero, &mut pos).unwrap(), 0);
        for ending in [0x02u8, 0x7f, 0x81] {
            let mut buf = [0xffu8; 10];
            buf[9] = ending;
            let mut pos = 0;
            let error = read_varint(&buf, &mut pos).unwrap_err();
            assert!(
                matches!(&error, Error::Protobuf(message) if message.contains("overflow")),
                "{error:?}"
            );
        }
    }

    #[test]
    fn a_field_number_past_the_protobuf_limit_is_refused_not_truncated() {
        let mut aliased = Vec::new();
        // Field number 2^32 + 1 truncates to field 1 if cast to u32.
        put_varint(&mut aliased, (((1u64 << 32) + 1) << 3) | 2);
        aliased.push(0);
        assert!(fields(&aliased).is_err());
        assert!(!is_message(&aliased));
        assert!(Msg::new(&aliased).bytes(1).is_err());

        let mut past_limit = Vec::new();
        put_varint(&mut past_limit, (MAX_FIELD_NUMBER + 1) << 3);
        put_varint(&mut past_limit, 1);
        assert!(fields(&past_limit).is_err());
        assert!(Msg::new(&past_limit).u64(1).is_err());

        let mut max = Vec::new();
        put_varint(&mut max, MAX_FIELD_NUMBER << 3);
        put_varint(&mut max, 7);
        let decoded = fields(&max).unwrap();
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded[0].num, MAX_FIELD_NUMBER as u32);
        assert_eq!(decoded[0].as_u64(), Some(7));
    }

    #[test]
    fn read_varint_three_and_four_byte_boundaries_and_truncation() {
        let values = [
            16_384u64,
            129_280,
            (1u64 << 21) - 1,
            1u64 << 21,
            (1u64 << 28) - 1,
            1u64 << 28,
        ];
        let mut buf = Vec::new();
        for &v in &values {
            put_varint(&mut buf, v);
        }
        let mut pos = 0usize;
        for &want in &values {
            assert_eq!(read_varint(&buf, &mut pos).unwrap(), want);
        }
        assert_eq!(pos, buf.len());
        for truncated in [
            &[0x80u8, 0x80][..],
            &[0x80, 0x80, 0x80],
            &[0x80, 0x80, 0x80, 0x80],
        ] {
            let mut p = 0;
            assert!(read_varint(truncated, &mut p).is_err());
        }
    }
}
