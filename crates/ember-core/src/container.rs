//! The safetensors-shaped container.
//!
//! A Flare package *is* a safetensors file as far as the Hub is concerned:
//!
//! ```text
//! 0            8            u64 LE header length (4088 in gb202)
//! 8            hdrlen       JSON header
//! 8+hdrlen     payload      flare.payload   (U8)
//! ...          metadata     flare.metadata  (U8, protobuf Manifest)
//! ```
//!
//! The one bug everyone writes first: `data_offsets` are relative to the end of
//! the header, not to the start of the file.

use crate::{Error, Result};
use serde::de::{self, MapAccess, Visitor};
use serde::Deserialize;
use std::collections::btree_map::Entry;
use std::collections::BTreeMap;
use std::fmt;
use std::io::{Read, Seek, SeekFrom};

#[derive(Debug, Clone, Deserialize)]
pub struct TensorEntry {
    pub dtype: String,
    pub shape: Vec<u64>,
    pub data_offsets: [u64; 2],
}

#[derive(Debug, Clone)]
pub struct Header {
    pub __metadata__: BTreeMap<String, String>,
    pub tensors: BTreeMap<String, TensorEntry>,
}

/// A safetensors header is a JSON object. `serde_json`'s map deserializer
/// silently keeps the last value for a duplicated key; two readers can then
/// disagree about which tensor a package carries. Reject a repeated top-level
/// key during decode, exactly as the reference reader does.
impl<'de> Deserialize<'de> for Header {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct HeaderVisitor;
        impl<'de> Visitor<'de> for HeaderVisitor {
            type Value = Header;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a safetensors header object")
            }
            fn visit_map<A>(self, mut map: A) -> std::result::Result<Header, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut saw_metadata = false;
                let mut metadata = BTreeMap::new();
                let mut tensors = BTreeMap::new();
                while let Some(key) = map.next_key::<String>()? {
                    if key == "__metadata__" {
                        if saw_metadata {
                            return Err(de::Error::custom(format!("duplicate header key {key:?}")));
                        }
                        saw_metadata = true;
                        metadata = map.next_value()?;
                    } else {
                        match tensors.entry(key) {
                            Entry::Occupied(occupied) => {
                                return Err(de::Error::custom(format!(
                                    "duplicate header key {:?}",
                                    occupied.key()
                                )));
                            }
                            Entry::Vacant(vacant) => {
                                vacant.insert(map.next_value::<TensorEntry>()?);
                            }
                        }
                    }
                }
                Ok(Header {
                    __metadata__: metadata,
                    tensors,
                })
            }
        }
        deserializer.deserialize_map(HeaderVisitor)
    }
}

#[derive(Debug, Clone)]
pub struct Layout {
    pub header_len: u64,
    /// Absolute file offset where tensor data starts.
    pub base: u64,
    pub header: Header,
}

impl Layout {
    pub fn tensor_abs(&self, name: &str) -> Option<(u64, u64)> {
        let t = self.header.tensors.get(name)?;
        let begin = t.data_offsets[0];
        let end = t.data_offsets[1];
        let len = end.checked_sub(begin)?;
        let start = self.base.checked_add(begin)?;
        Some((start, len))
    }

    /// Reject a header whose tensor extents cannot be addressed inside `file_len`.
    ///
    /// `data_offsets` are untrusted JSON integers. Without this check a
    /// reversed range (`end < begin`) or a range past EOF panics in
    /// [`Layout::tensor_abs`] or asks for an allocation larger than the file.
    pub fn validate(&self, file_len: u64) -> Result<()> {
        let data_len = file_len.checked_sub(self.base).ok_or_else(|| {
            Error::Container(format!(
                "header ends at {} B but the file is only {file_len} B",
                self.base
            ))
        })?;
        for (name, tensor) in &self.header.tensors {
            let [begin, end] = tensor.data_offsets;
            if end < begin {
                return Err(Error::Container(format!(
                    "tensor {name:?} has reversed data_offsets [{begin}, {end}]"
                )));
            }
            if end > data_len {
                return Err(Error::Container(format!(
                    "tensor {name:?} ends at {end} B but the container data is only \
                     {data_len} B (truncated package?)"
                )));
            }
        }
        Ok(())
    }

    pub fn is_flare(&self) -> bool {
        self.header
            .__metadata__
            .get("format")
            .map(|f| f == "flare")
            .unwrap_or(false)
    }
}

/// Bound on the serialized metadata tensor this reader materializes.
pub const MAX_METADATA: u64 = 128 << 20;

/// Read the 8-byte length and the JSON header.
pub fn read_header<R: Read + Seek>(r: &mut R) -> Result<Layout> {
    r.seek(SeekFrom::Start(0))?;
    let mut len_buf = [0u8; 8];
    r.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    // 100 MiB is far past any plausible header and catches "this is not a
    // safetensors file" before we allocate.
    if header_len == 0 || header_len > 100 * 1024 * 1024 {
        return Err(Error::Container(format!(
            "implausible header length {header_len} (not a safetensors container?)"
        )));
    }
    let mut buf = vec![0u8; header_len as usize];
    r.read_exact(&mut buf)?;
    let header: Header = serde_json::from_slice(&buf)?;
    Ok(Layout {
        header_len,
        base: 8 + header_len,
        header,
    })
}

/// Read just the manifest tensor from a package, given a seekable reader.
pub fn read_metadata<R: Read + Seek>(r: &mut R) -> Result<(Layout, Vec<u8>)> {
    let layout = read_header(r)?;
    let file_len = stream_len(r)?;
    layout.validate(file_len)?;
    let name = if layout.header.tensors.contains_key("flare.metadata") {
        "flare.metadata"
    } else {
        // Bare manifests are legal input to most tools.
        return Err(Error::Container(
            "container has no flare.metadata tensor".into(),
        ));
    };
    let (off, len) = layout.tensor_abs(name).ok_or_else(|| {
        Error::Container("flare.metadata has an unaddressable tensor extent".into())
    })?;
    if len > MAX_METADATA {
        return Err(Error::Container(format!(
            "flare.metadata declares {len} B; this reader accepts at most {MAX_METADATA} B"
        )));
    }
    let len = usize::try_from(len).map_err(|_| {
        Error::Container("flare.metadata is wider than the host address space".into())
    })?;
    r.seek(SeekFrom::Start(off))?;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok((layout, buf))
}

fn stream_len<R: Seek>(r: &mut R) -> Result<u64> {
    let position = r.stream_position()?;
    let end = r.seek(SeekFrom::End(0))?;
    r.seek(SeekFrom::Start(position))?;
    Ok(end)
}

/// True when the first bytes look like a raw protobuf manifest rather than a
/// container (used by CLIs that accept either).
pub fn is_bare_manifest(buf: &[u8]) -> bool {
    !(buf.len() >= 8 && u64::from_le_bytes(buf[..8].try_into().unwrap()) < 1 << 24)
        && crate::pb::fields(buf).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn container(header: &[u8], payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header);
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn a_reversed_tensor_range_is_refused_without_panicking() {
        let header = br#"{"t":{"dtype":"U8","shape":[8],"data_offsets":[9,0]}}"#;
        let bytes = container(header, b"12345678");
        let error = read_metadata(&mut Cursor::new(bytes)).unwrap_err();
        assert!(error.to_string().contains("reversed"), "{error}");
    }

    #[test]
    fn a_tensor_past_eof_is_refused_without_allocating() {
        let header = br#"{"t":{"dtype":"U8","shape":[18446744073709551615],"data_offsets":[0,18446744073709551615]}}"#;
        let bytes = container(header, b"12345678");
        let error = read_metadata(&mut Cursor::new(bytes)).unwrap_err();
        assert!(error.to_string().contains("truncated package"), "{error}");
    }

    #[test]
    fn an_unaddressable_tensor_abs_is_none_rather_than_an_overflow() {
        let header = br#"{"t":{"dtype":"U8","shape":[8],"data_offsets":[18446744073709551615,18446744073709551615]}}"#;
        let bytes = container(header, b"12345678");
        let layout = read_header(&mut Cursor::new(bytes)).unwrap();
        assert_eq!(layout.tensor_abs("t"), None);
    }

    #[test]
    fn metadata_beyond_the_reader_bound_is_refused() {
        let header = br#"{"flare.metadata":{"dtype":"U8","shape":[134217729],"data_offsets":[0,134217729]}}"#;
        let bytes = container(header, &vec![0u8; 134_217_729]);
        let error = read_metadata(&mut Cursor::new(bytes)).unwrap_err();
        assert!(error.to_string().contains("accepts at most"), "{error}");
    }
}

#[cfg(test)]
mod duplicate_key_tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn a_duplicate_top_level_header_key_is_refused() {
        let header = br#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(b"x");
        let error = read_header(&mut Cursor::new(bytes)).unwrap_err();
        assert!(
            error.to_string().contains("duplicate header key"),
            "{error}"
        );
    }
}
