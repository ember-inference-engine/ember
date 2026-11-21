//! Minimal protobuf wire-format reader and writer.
//!
//! Flare ships no `.proto` files; every schema in this crate was recovered
//! empirically. A generic decoder is therefore the
//! right primitive: it lets us parse what is there, tolerate fields we have
//! not identified, and re-emit bytes exactly.

use crate::Error;

/// A decoded field value. Byte strings borrow from the input.
#[derive(Debug, Clone, PartialEq)]
pub enum Val<'a> {
    Varint(u64),
    Fixed64(u64),
    Fixed32(u32),
    Bytes(&'a [u8]),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Field<'a> {
    pub num: u32,
    pub wire: u8,
    pub value: Val<'a>,
}

impl<'a> Field<'a> {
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

pub fn read_varint(buf: &[u8], pos: &mut usize) -> Result<u64, Error> {
    let mut out: u64 = 0;
    let mut shift = 0u32;
    loop {
        if *pos >= buf.len() {
            return Err(Error::Protobuf("truncated varint".into()));
        }
        let b = buf[*pos];
        *pos += 1;
        if shift >= 64 {
            return Err(Error::Protobuf("varint overflow".into()));
        }
        out |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Ok(out);
        }
        shift += 7;
    }
}

/// Decode every field of a message. Fails on truncated input, so it doubles as
/// a validity check: a byte string is a message iff this returns `Ok`.
pub fn fields(buf: &[u8]) -> Result<Vec<Field<'_>>, Error> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < buf.len() {
        let key = read_varint(buf, &mut i)?;
        let num = (key >> 3) as u32;
        let wire = (key & 7) as u8;
        if num == 0 {
            return Err(Error::Protobuf(format!("field 0 at byte {i}")));
        }
        let value = match wire {
            0 => Val::Varint(read_varint(buf, &mut i)?),
            1 => {
                if i + 8 > buf.len() {
                    return Err(Error::Protobuf("truncated fixed64".into()));
                }
                let v = u64::from_le_bytes(buf[i..i + 8].try_into().unwrap());
                i += 8;
                Val::Fixed64(v)
            }
            5 => {
                if i + 4 > buf.len() {
                    return Err(Error::Protobuf("truncated fixed32".into()));
                }
                let v = u32::from_le_bytes(buf[i..i + 4].try_into().unwrap());
                i += 4;
                Val::Fixed32(v)
            }
            2 => {
                let len = read_varint(buf, &mut i)?;
                let end = i
                    .checked_add(usize::try_from(len).map_err(|_| {
                        Error::Protobuf(format!(
                            "field {num} length exceeds the host address space"
                        ))
                    })?)
                    .ok_or_else(|| {
                        Error::Protobuf(format!(
                            "field {num} length overflows the host address space"
                        ))
                    })?;
                if end > buf.len() {
                    return Err(Error::Protobuf(format!(
                        "truncated field {num}: want {len}, have {}",
                        buf.len() - i
                    )));
                }
                let v = &buf[i..end];
                i = end;
                Val::Bytes(v)
            }
            3 | 4 => return Err(Error::Protobuf(format!("group wire type in field {num}"))),
            _ => return Err(Error::Protobuf(format!("wire type {wire} in field {num}"))),
        };
        out.push(Field { num, wire, value });
    }
    Ok(out)
}

/// True when `buf` is a well-formed message (used to tell "bytes" from "message").
pub fn is_message(buf: &[u8]) -> bool {
    !buf.is_empty() && fields(buf).is_ok()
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
        Ok(fields(self.0)?
            .into_iter()
            .find(|f| f.num == num)
            .map(|f| f.value))
    }
    pub fn all(&self, num: u32) -> Result<Vec<Val<'a>>, Error> {
        Ok(fields(self.0)?
            .into_iter()
            .filter(|f| f.num == num)
            .map(|f| f.value)
            .collect())
    }
    pub fn u64(&self, num: u32) -> Result<Option<u64>, Error> {
        Ok(fields(self.0)?
            .into_iter()
            .find(|f| f.num == num)
            .and_then(|f| f.as_u64()))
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
        Ok(fields(self.0)?
            .into_iter()
            .find(|f| f.num == num)
            .and_then(|f| f.as_bytes()))
    }
    pub fn msg(&self, num: u32) -> Result<Option<Msg<'a>>, Error> {
        Ok(self.bytes(num)?.map(Msg))
    }
    pub fn msgs(&self, num: u32) -> Result<Vec<Msg<'a>>, Error> {
        Ok(self
            .all(num)?
            .into_iter()
            .filter_map(|v| match v {
                Val::Bytes(b) => Some(Msg(b)),
                _ => None,
            })
            .collect())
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
        Ok(fields(self.0)?
            .into_iter()
            .find(|f| f.num == num)
            .and_then(|f| f.as_f32()))
    }
    /// Packed varint list (protobuf `repeated uint32` in one length-delimited field).
    pub fn packed_varints(&self, num: u32) -> Result<Vec<u64>, Error> {
        let mut out = Vec::new();
        for f in fields(self.0)?.into_iter().filter(|f| f.num == num) {
            match f.value {
                Val::Bytes(b) => {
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
}
