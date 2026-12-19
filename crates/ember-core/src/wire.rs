//! A package wire, as a declared schema and a one-pass decoder.
//!
//! Every message a package envelope carries is described by a [`Schema`]: the
//! field numbers the package format uses, the wire shape each field carries,
//! and the schema of a nested message. [`Message::decode`] checks a payload
//! against its schema once; the accessors then read typed values without
//! re-walking the bytes.
//!
//! The decoder is deliberately narrow. A field number the schema does not
//! declare is ignored, because a protobuf reader must tolerate fields it does
//! not know. A declared field with the wrong wire shape is refused with the
//! message, field number and field name, because every caller of this module
//! would otherwise read a default and silently lose the declaration.

use crate::pb::{self, Field as RawField, Val};
use crate::{Error, Result};

/// The wire shape a declared field carries.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Wire {
    /// A scalar number: varint, fixed32 or fixed64. The package readers have
    /// always accepted all three for a scalar field (a fixed-width encoding of
    /// the same number is not a different value).
    Number,
    /// A varint only. A field the format declares this way is not a fixed-width
    /// number: a length-delimited or fixed value is a contradiction.
    Varint,
    /// A length-delimited value: bytes, a string, or a nested message.
    Bytes,
    /// A packed repeated scalar: either one length-delimited run of varints or
    /// the unpacked repeated-varint form.
    Packed,
}

impl Wire {
    #[inline]
    fn accepts(self, wire: u8) -> bool {
        match self {
            Wire::Number => matches!(wire, 0 | 1 | 5),
            Wire::Varint => wire == 0,
            Wire::Bytes => wire == 2,
            Wire::Packed => matches!(wire, 0 | 2),
        }
    }

    #[cold]
    fn name(self) -> &'static str {
        match self {
            Wire::Number => "a scalar number",
            Wire::Varint => "a varint",
            Wire::Bytes => "a length-delimited value",
            Wire::Packed => "a packed scalar list",
        }
    }
}

/// One declared field.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Field {
    pub num: u32,
    pub name: &'static str,
    pub wire: Wire,
    /// The nested message's schema for a length-delimited message field.
    pub sub: Option<&'static Schema>,
}

impl Field {
    pub const fn number(num: u32, name: &'static str) -> Self {
        Field {
            num,
            name,
            wire: Wire::Number,
            sub: None,
        }
    }

    pub const fn varint(num: u32, name: &'static str) -> Self {
        Field {
            num,
            name,
            wire: Wire::Varint,
            sub: None,
        }
    }

    pub const fn bytes(num: u32, name: &'static str) -> Self {
        Field {
            num,
            name,
            wire: Wire::Bytes,
            sub: None,
        }
    }

    pub const fn packed(num: u32, name: &'static str) -> Self {
        Field {
            num,
            name,
            wire: Wire::Packed,
            sub: None,
        }
    }

    pub const fn message(num: u32, name: &'static str, sub: &'static Schema) -> Self {
        Field {
            num,
            name,
            wire: Wire::Bytes,
            sub: Some(sub),
        }
    }
}

/// One message's declared fields.
#[derive(Debug)]
pub(crate) struct Schema {
    pub name: &'static str,
    pub fields: &'static [Field],
}

impl Schema {
    #[inline]
    pub fn field(&self, num: u32) -> Option<&'static Field> {
        let idx = num.wrapping_sub(1) as usize;
        if let Some(field) = self.fields.get(idx) {
            if field.num == num {
                return Some(field);
            }
        }
        self.fields.iter().find(|field| field.num == num)
    }
}

/// Append one packed-or-unpacked repeated varint field directly into `out`.
#[inline]
pub(crate) fn push_packed_varints(field: RawField<'_>, out: &mut Vec<u64>) -> Result<()> {
    match field.value {
        Val::Bytes(bytes) => {
            if !bytes.is_empty() {
                // Short packed lists (function parameter sizes, tensor shapes,
                // strides) are mostly 1-byte varints, so reserving `bytes.len()`
                // below 16 B eliminates repeated 0->4->8->16 heap reallocations.
                let hint = if bytes.len() < 16 {
                    bytes.len()
                } else {
                    bytes.len() / 3
                };
                out.reserve(hint);
            }
            let mut pos = 0usize;
            while pos < bytes.len() {
                out.push(pb::read_varint(bytes, &mut pos)?);
            }
        }
        Val::Varint(value) => out.push(value),
        _ => {}
    }
    Ok(())
}

/// Visit every varint carried by a packed-or-unpacked repeated field without
/// allocating an intermediate `Vec<u64>`.
#[inline]
pub(crate) fn visit_packed_varints<F>(field: RawField<'_>, mut on_value: F) -> Result<()>
where
    F: FnMut(u64) -> Result<()>,
{
    match field.value {
        Val::Bytes(bytes) => {
            let mut pos = 0usize;
            while pos < bytes.len() {
                on_value(pb::read_varint(bytes, &mut pos)?)?;
            }
        }
        Val::Varint(value) => on_value(value)?,
        _ => {}
    }
    Ok(())
}

const INLINE_FIELDS: usize = 6;

enum FieldStorage<'a> {
    Inline {
        buf: [RawField<'a>; INLINE_FIELDS],
        len: u8,
    },
    Heap(Vec<RawField<'a>>),
}

impl<'a> FieldStorage<'a> {
    #[inline]
    fn empty() -> Self {
        Self::Inline {
            buf: [RawField::EMPTY; INLINE_FIELDS],
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, field: RawField<'a>) {
        match self {
            Self::Inline { buf, len } => {
                let n = usize::from(*len);
                if n < INLINE_FIELDS {
                    buf[n] = field;
                    *len += 1;
                } else {
                    let mut vec = Vec::with_capacity(INLINE_FIELDS * 2);
                    vec.extend_from_slice(buf);
                    vec.push(field);
                    *self = Self::Heap(vec);
                }
            }
            Self::Heap(vec) => vec.push(field),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[RawField<'a>] {
        match self {
            Self::Inline { buf, len } => &buf[..usize::from(*len)],
            Self::Heap(vec) => vec.as_slice(),
        }
    }
}

/// One decoded message: the raw fields plus the schema they were checked
/// against.
pub(crate) struct Message<'a> {
    schema: &'static Schema,
    raw: &'a [u8],
    fields: FieldStorage<'a>,
}

impl<'a> Message<'a> {
    /// Stream every field of `raw`, validating declared fields against
    /// `schema` in a single pass with zero field-vector allocation.
    #[inline]
    pub fn visit<F>(raw: &'a [u8], schema: &'static Schema, mut on_field: F) -> Result<()>
    where
        F: FnMut(RawField<'a>) -> Result<()>,
    {
        for field in pb::iter_fields(raw) {
            let field = field?;
            if let Some(declared) = schema.field(field.num) {
                if !declared.wire.accepts(field.wire) {
                    return Err(Error::Manifest(format!(
                        "{} field {} ({}): wire type {} is not {}",
                        schema.name,
                        field.num,
                        declared.name,
                        field.wire,
                        declared.wire.name()
                    )));
                }
            }
            on_field(field)?;
        }
        Ok(())
    }

    /// Decode `raw` once and refuse any declared field whose wire shape
    /// contradicts the schema.
    pub fn decode(raw: &'a [u8], schema: &'static Schema) -> Result<Self> {
        let mut fields = FieldStorage::empty();
        Self::visit(raw, schema, |field| {
            fields.push(field);
            Ok(())
        })?;
        Ok(Message {
            schema,
            raw,
            fields,
        })
    }

    /// An empty message of `schema`, for an absent optional submessage whose
    /// fields all take their defaults.
    pub fn empty(schema: &'static Schema) -> Message<'static> {
        Message {
            schema,
            raw: &[],
            fields: FieldStorage::empty(),
        }
    }

    pub fn raw(&self) -> &'a [u8] {
        self.raw
    }

    pub fn all_fields(&self) -> &[RawField<'a>] {
        self.fields.as_slice()
    }

    fn first(&self, num: u32) -> Option<&RawField<'a>> {
        self.fields.as_slice().iter().find(|field| field.num == num)
    }

    fn sub(&self, num: u32) -> Result<&'static Schema> {
        self.schema
            .field(num)
            .and_then(|field| field.sub)
            .ok_or_else(|| {
                Error::Manifest(format!(
                    "{} field {num} is not declared as a message",
                    self.schema.name
                ))
            })
    }

    /// The first declared scalar, or 0 when absent.
    pub fn u64(&self, num: u32) -> u64 {
        self.opt_u64(num).unwrap_or(0)
    }

    pub fn opt_u64(&self, num: u32) -> Option<u64> {
        self.first(num).and_then(RawField::as_u64)
    }

    /// A protobuf `int32`: the low 32 bits of the varint, sign-extended.
    pub fn i32(&self, num: u32) -> Option<i32> {
        self.opt_u64(num).map(|value| value as u32 as i32)
    }

    pub fn f32(&self, num: u32) -> Option<f32> {
        self.first(num).and_then(RawField::as_f32)
    }

    /// The first length-delimited value, or `None` when absent.
    pub fn bytes(&self, num: u32) -> Option<&'a [u8]> {
        self.first(num).and_then(RawField::as_bytes)
    }

    /// A length-delimited string, lossily decoded.
    pub fn string(&self, num: u32) -> String {
        self.bytes(num)
            .map(|bytes| String::from_utf8_lossy(bytes).into_owned())
            .unwrap_or_default()
    }

    /// The first nested message, decoded against its declared schema.
    pub fn msg(&self, num: u32) -> Result<Option<Message<'a>>> {
        let schema = self.sub(num)?;
        self.bytes(num)
            .map(|bytes| Message::decode(bytes, schema))
            .transpose()
    }

    /// Lazy iterator over every nested message of a repeated field, avoiding
    /// intermediate `Vec<&[u8]>` and `Vec<Message>` allocations.
    pub fn msgs_iter(&self, num: u32) -> Result<impl Iterator<Item = Result<Message<'a>>> + '_> {
        let schema = self.sub(num)?;
        Ok(self
            .bytes_iter(num)
            .map(move |bytes| Message::decode(bytes, schema)))
    }

    /// Every nested message of a repeated field, in declaration order.
    pub fn msgs(&self, num: u32) -> Result<Vec<Message<'a>>> {
        let schema = self.sub(num)?;
        self.bytes_iter(num)
            .map(|bytes| Message::decode(bytes, schema))
            .collect()
    }

    /// Lazy iterator over every length-delimited occurrence of a repeated field.
    pub fn bytes_iter(&self, num: u32) -> impl Iterator<Item = &'a [u8]> + '_ {
        self.fields
            .as_slice()
            .iter()
            .filter(move |field| field.num == num)
            .filter_map(RawField::as_bytes)
    }

    /// Every length-delimited occurrence of a repeated field.
    pub fn all_bytes(&self, num: u32) -> Vec<&'a [u8]> {
        self.bytes_iter(num).collect()
    }

    /// Every packed-varint value of a repeated scalar field. The manifest uses
    /// the packed form, but the unpacked repeated-varint form means the same
    /// list, so both are read.
    pub fn packed_varints(&self, num: u32) -> Result<Vec<u64>> {
        let mut out = Vec::new();
        for field in self
            .fields
            .as_slice()
            .iter()
            .filter(|field| field.num == num)
        {
            match field.value {
                Val::Bytes(bytes) => {
                    let mut pos = 0usize;
                    while pos < bytes.len() {
                        out.push(pb::read_varint(bytes, &mut pos)?);
                    }
                }
                Val::Varint(value) => out.push(value),
                _ => {}
            }
        }
        Ok(out)
    }

    /// Every scalar field at or above `min`, in declaration order, including
    /// declared fields: the content-identity record keeps the raw list.
    pub fn numeric_fields_from(&self, min: u32) -> Vec<(u64, u64)> {
        self.fields
            .as_slice()
            .iter()
            .filter(|field| field.num >= min)
            .filter_map(|field| field.as_u64().map(|value| (u64::from(field.num), value)))
            .collect()
    }
}
