//! `content_id` v1: an additive identity over the package's actual content.
//!
//! The legacy `package_id` hashes the plan, not the bytes shipped beside it.
//! `content_id` hashes the prepared plan, every graph and cubin **plaintext**,
//! every named asset and five declared capacities, under one versioned domain
//! separator. Flarepack writes the declaration into signed data:
//!
//! * format 4: `Fact.f13` (inside signed section 1);
//! * format 6: `PublisherMetadata.f13` (inside signed group 1);
//! * payload format 2 (ABI5): `PackageBody.publisher.f13`, the same nested
//!   `PublisherMetadata` field 13, inside the Ed25519-signed package body.
//!   A v2.1 declaration uses `PackageBody.publisher.f14` instead: its scope is
//!   the v2 rank set, but storage and asset slices enter the preimage as their
//!   length plus a recorded SHA-256 digest, and field 14 carries the signed
//!   per-slice table that lets a reader recompose the id without reading the
//!   slice bodies.
//!
//! Absence is a legacy package; it is not an error unless the caller asks for
//! `require`. A digest match alone is not a verdict: the caller must also have
//! verified the section/group that carries the declaration, which this module
//! checks itself before reporting [`ContentVerification::verified`].
//!
//! Payload format 2 has no encrypted or zstd-wrapped plan: its plan section is
//! the exact signed `ServingContract.model_contract` re-encoded by
//! [`canonical_plan_bytes`]. Graphs and kernels are the authenticated plaintext
//! of the selected deployment's rank-0 resources; assets are the signed
//! frontend payloads. The five capacities are the same names formats 4 and 6
//! use.
//!
//! The bytes hashed here are the *plain* ones: format-4 table-3 resources are
//! AEAD-decrypted, format-6 resources are zstd-decompressed and chunk-checked.
//! Hashing ciphertext or the zstd frame would produce a different id and is
//! refused by the cross-format tests against the flarepack producer.

use std::collections::HashMap;

use crate::manifest::{Directory, Manifest};
use crate::payload::{Metadata, Package};
use crate::pb::{read_varint, Msg, Val};
use crate::{Error, Result};
use sha2::{Digest, Sha256};

/// The only content-identity version this reader accepts.
pub const VERSION: u64 = 1;
/// The only digest algorithm this reader accepts.
pub const ALGORITHM: &str = "sha256";
/// The fixed section order. The hasher emits exactly these, once each.
pub const SECTIONS: [&str; 5] = ["plan", "graphs", "kernels", "assets", "capacities"];
/// Domain separator; the trailing NUL makes the prefix unambiguous.
const DOMAIN: &[u8] = b"flarepack.content-id.v1\0";

/// The rank-set content-identity version.
pub const VERSION_V2: u64 = 2;
/// The composable rank-set version (wire version 3; prose "v2.1").
///
/// It covers the same scope as [`VERSION_V2`] but frames a storage or asset
/// slice as its length plus its recorded SHA-256 digest instead of its bytes.
/// The per-slice records ride in `PublisherMetadata.content_identity_v21`
/// (field 14), so a reader can check the signed table and a 4 KiB
/// prefix/suffix witness without streaming the whole payload.
pub const VERSION_V21: u64 = 3;
/// The fixed section order for a v2/v2.1 rank-set declaration.
pub const SECTIONS_V2: [&str; 4] = ["plan", "ranks", "assets", "capacities"];
/// Payload-2 `PublisherMetadata.content_identity_v21`, the v2.1 carrier.
pub const DECLARATION_V21_FIELD: u32 = 14;
/// Sections whose v2.1 items are framed by digest.
pub const DIGEST_SECTIONS: [&str; 2] = ["storage", "assets"];
/// The prefix/suffix witness window in bytes.
pub const WITNESS_BYTES: u64 = 4096;
/// Rank value that marks an asset record (assets are package-scoped).
pub const ASSET_RANK: u32 = u32::MAX;
/// Domain separator for the v2 rank-set digest.
const DOMAIN_V2: &[u8] = b"flarepack.content-id.v2\0";
/// Domain separator for a single rank's digest.
const RANK_DOMAIN_V2: &[u8] = b"flarepack.content-id.v2.rank\0";
/// Domain separator for the v2.1 outer digest.
const DOMAIN_V21: &[u8] = b"flarepack.content-id.v2.1\0";
/// Domain separator for one rank's v2.1 digest.
const RANK_DOMAIN_V21: &[u8] = b"flarepack.content-id.v2.1.rank\0";

/// The derived-identity kind reported by the boot line and folded into the
/// cache key. This is a derivation scheme, not a signed content-id version:
/// its digest is computed from the package's signed metadata digests, so it
/// deliberately differs from a plaintext `content_id` declaration.
pub const DERIVED_KIND: &str = "derived-v2";
/// Domain separator for the derived-v2 digest. A different domain is what
/// guarantees a derived digest can never equal a declared v1/v2 digest for
/// the same package.
const DERIVED_DOMAIN: &[u8] = b"flarepack.content-id.derived-v2\0";
/// Domain separator for one rank's derived-v2 digest.
const DERIVED_RANK_DOMAIN: &[u8] = b"flarepack.content-id.derived-v2.rank\0";
/// Domain separator for one derived item's digest material.
const DERIVED_ITEM_DOMAIN: &[u8] = b"flarepack.content-id.derived-item.v2\0";

/// Encode one item's digest material: a domain tag, the item kind and
/// length-prefixed fields. Every field is something the package signs (a
/// SHA-256 digest, a length or an extent), never a payload byte.
pub(crate) fn derived_item(kind: &str, fields: &[&[u8]]) -> Vec<u8> {
    let field_bytes: usize = fields.iter().map(|f| 8 + f.len()).sum();
    let mut out = Vec::with_capacity(DERIVED_ITEM_DOMAIN.len() + 8 + kind.len() + field_bytes);
    out.extend_from_slice(DERIVED_ITEM_DOMAIN);
    out.extend_from_slice(&(kind.len() as u64).to_le_bytes());
    out.extend_from_slice(kind.as_bytes());
    for field in fields {
        out.extend_from_slice(&(field.len() as u64).to_le_bytes());
        out.extend_from_slice(field);
    }
    out
}

type FieldSpan<'a> = (u32, u8, Val<'a>, usize, usize);

/// Zero-allocation single-field protobuf reader returning `(num, wire, val, start, end)`.
/// Enforces the exact same wire checks and error diagnostics as `pb::fields`.
fn next_field_span<'a>(buf: &'a [u8], pos: &mut usize) -> Result<Option<FieldSpan<'a>>> {
    if *pos >= buf.len() {
        return Ok(None);
    }
    let start = *pos;
    let key = read_varint(buf, pos)?;
    let raw_num = key >> 3;
    if raw_num == 0 {
        return Err(Error::Protobuf(format!("field 0 at byte {}", *pos)));
    }
    if raw_num > crate::pb::MAX_FIELD_NUMBER {
        return Err(Error::Protobuf(format!(
            "field number {raw_num} exceeds {}",
            crate::pb::MAX_FIELD_NUMBER
        )));
    }
    let num = raw_num as u32;
    let wire = (key & 7) as u8;
    let value = match wire {
        0 => Val::Varint(read_varint(buf, pos)?),
        1 => {
            if *pos + 8 > buf.len() {
                return Err(Error::Protobuf("truncated fixed64".into()));
            }
            let v = u64::from_le_bytes(buf[*pos..*pos + 8].try_into().unwrap());
            *pos += 8;
            Val::Fixed64(v)
        }
        5 => {
            if *pos + 4 > buf.len() {
                return Err(Error::Protobuf("truncated fixed32".into()));
            }
            let v = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap());
            *pos += 4;
            Val::Fixed32(v)
        }
        2 => {
            let len = read_varint(buf, pos)?;
            let end = (*pos)
                .checked_add(usize::try_from(len).map_err(|_| {
                    Error::Protobuf(format!("field {num} length exceeds the host address space"))
                })?)
                .ok_or_else(|| {
                    Error::Protobuf(format!(
                        "field {num} length overflows the host address space"
                    ))
                })?;
            if end > buf.len() {
                return Err(Error::Protobuf(format!(
                    "truncated field {num}: want {len}, have {}",
                    buf.len() - *pos
                )));
            }
            let v = &buf[*pos..end];
            *pos = end;
            Val::Bytes(v)
        }
        3 | 4 => return Err(Error::Protobuf(format!("group wire type in field {num}"))),
        _ => return Err(Error::Protobuf(format!("wire type {wire} in field {num}"))),
    };
    Ok(Some((num, wire, value, start, *pos)))
}

#[inline]
fn val_as_u64(v: &Val<'_>) -> Option<u64> {
    match *v {
        Val::Varint(n) => Some(n),
        Val::Fixed64(n) => Some(n),
        Val::Fixed32(n) => Some(n as u64),
        Val::Bytes(_) => None,
    }
}

#[inline]
fn val_as_bytes<'a>(v: &Val<'a>) -> Option<&'a [u8]> {
    match *v {
        Val::Bytes(b) => Some(b),
        _ => None,
    }
}

/// Format 4: `Fact.f13`.
pub const FACTS_FIELD: u32 = 13;
/// Format 6: `PublisherMetadata.f13`.
pub const METADATA_FIELD: u32 = 13;

/// One per-slice digest record carried by a v2.1 declaration.
///
/// `payload_id`, `offset` and `nbytes` name the exact signed slice the digest
/// covers, so the record can be reused only for a slice that did not move.
/// `prefix` and `suffix` are SHA-256 over the first and last
/// [`WITNESS_BYTES`] bytes; a reader checks those windows before accepting the
/// recorded digest as proof for a large payload slice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContentIdentityItem {
    pub section: String,
    pub rank: u32,
    pub name: String,
    pub payload_id: Vec<u8>,
    pub offset: u64,
    pub nbytes: u64,
    pub digest: [u8; 32],
    pub prefix: [u8; 32],
    pub suffix: [u8; 32],
}

impl ContentIdentityItem {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        // Single-pass scan to EOF so malformed trailing protobuf bytes preserve
        // identical error precedence to `Msg::fields`, while avoiding 9 full
        // re-parses and `Vec<Field>` allocations per item.
        let mut first: [Option<Val<'_>>; 9] = [const { None }; 9];
        let mut pos = 0usize;
        while let Some((num, _, val, _, _)) = next_field_span(bytes, &mut pos)? {
            if (1..=9).contains(&num) {
                let slot = &mut first[(num - 1) as usize];
                if slot.is_none() {
                    *slot = Some(val);
                }
            }
        }
        let section = first[0]
            .as_ref()
            .and_then(val_as_bytes)
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .unwrap_or_default();
        if !DIGEST_SECTIONS.contains(&section.as_str()) {
            return Err(Error::Manifest(format!(
                "content identity item section {section:?} is not a digest section"
            )));
        }
        let rank = first[1].as_ref().and_then(val_as_u64).unwrap_or(0);
        let rank = u32::try_from(rank).map_err(|_| {
            Error::Manifest(format!("content identity item rank {rank} is out of range"))
        })?;
        if section == "assets" && rank != ASSET_RANK {
            return Err(Error::Manifest(
                "content identity asset digest carries a rank".into(),
            ));
        }
        if section == "storage" && rank == ASSET_RANK {
            return Err(Error::Manifest(
                "content identity storage digest uses the asset rank".into(),
            ));
        }
        let name = first[2]
            .as_ref()
            .and_then(val_as_bytes)
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .unwrap_or_default();
        let payload_id = first[3]
            .as_ref()
            .and_then(val_as_bytes)
            .ok_or_else(|| Error::Manifest("content identity item has no payload id".into()))?
            .to_vec();
        if payload_id.len() != 32 {
            return Err(Error::Manifest(format!(
                "content identity item payload id is {} bytes, expected 32",
                payload_id.len()
            )));
        }
        let fixed = |index: usize, what: &str| -> Result<[u8; 32]> {
            let bytes = first[index]
                .as_ref()
                .and_then(val_as_bytes)
                .ok_or_else(|| Error::Manifest(format!("content identity item has no {what}")))?;
            bytes.try_into().map_err(|_| {
                Error::Manifest(format!("content identity item {what} is not 32 bytes"))
            })
        };
        Ok(Self {
            section,
            rank,
            name,
            payload_id,
            offset: first[4].as_ref().and_then(val_as_u64).unwrap_or(0),
            nbytes: first[5].as_ref().and_then(val_as_u64).unwrap_or(0),
            digest: fixed(6, "digest")?,
            prefix: fixed(7, "prefix witness")?,
            suffix: fixed(8, "suffix witness")?,
        })
    }

    /// Encode this record as a `content_identity_v21` field-5 message.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        crate::pb::put_str(&mut out, 1, &self.section);
        if self.rank != 0 {
            crate::pb::put_u64(&mut out, 2, u64::from(self.rank));
        }
        crate::pb::put_str(&mut out, 3, &self.name);
        crate::pb::put_bytes(&mut out, 4, &self.payload_id);
        if self.offset != 0 {
            crate::pb::put_u64(&mut out, 5, self.offset);
        }
        if self.nbytes != 0 {
            crate::pb::put_u64(&mut out, 6, self.nbytes);
        }
        crate::pb::put_bytes(&mut out, 7, &self.digest);
        crate::pb::put_bytes(&mut out, 8, &self.prefix);
        crate::pb::put_bytes(&mut out, 9, &self.suffix);
        out
    }

    /// The canonical `(section, rank, name, digest)` order both the producer
    /// and this reader sort by.
    pub(crate) fn order_key(&self) -> (u8, u32, &[u8], [u8; 32]) {
        let section = match self.section.as_str() {
            "storage" => 0,
            _ => 1,
        };
        (section, self.rank, self.name.as_bytes(), self.digest)
    }
}

/// Sort v2.1 records into their canonical order.
pub(crate) fn sort_identity_items(items: &mut [ContentIdentityItem]) {
    items.sort_by(|a, b| a.order_key().cmp(&b.order_key()));
}

/// A parsed `ContentIdentity` declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContentIdentity {
    pub version: u64,
    pub algorithm: String,
    pub digest: [u8; 32],
    pub sections: Vec<String>,
    /// v2.1 per-slice records in canonical `(section, rank, name, digest)`
    /// order. Empty for v1/v2.
    pub items: Vec<ContentIdentityItem>,
    /// Exact message bytes, so callers that re-emit a declaration do not lose
    /// unknown fields.
    pub raw: Vec<u8>,
}

impl ContentIdentity {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let mut counts = [0usize; 3];
        let mut first: [Option<Val<'_>>; 3] = [const { None }; 3];
        let mut raw_sections: Vec<Val<'_>> = Vec::new();
        let mut raw_items: Vec<Val<'_>> = Vec::new();
        let mut pos = 0usize;
        while let Some((num, _, val, _, _)) = next_field_span(bytes, &mut pos)? {
            match num {
                1..=3 => {
                    let idx = (num - 1) as usize;
                    counts[idx] += 1;
                    if first[idx].is_none() {
                        first[idx] = Some(val);
                    }
                }
                4 => raw_sections.push(val),
                5 => raw_items.push(val),
                _ => {}
            }
        }
        for (idx, &count) in counts.iter().enumerate() {
            if count > 1 {
                let number = idx + 1;
                return Err(Error::Manifest(format!(
                    "content identity field {number} occurs {count} times"
                )));
            }
        }
        let version = first[0].as_ref().and_then(val_as_u64).unwrap_or(0);
        let algorithm = first[1]
            .as_ref()
            .and_then(val_as_bytes)
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .unwrap_or_default();
        let digest = first[2]
            .as_ref()
            .and_then(val_as_bytes)
            .ok_or_else(|| Error::Manifest("content identity has no digest".into()))?;
        if digest.len() != 32 {
            return Err(Error::Manifest(format!(
                "content identity digest is {} bytes, expected 32",
                digest.len()
            )));
        }
        let mut sections = Vec::with_capacity(raw_sections.len());
        for v in raw_sections {
            let Val::Bytes(b) = v else {
                return Err(Error::Manifest(
                    "content identity section name is not bytes".into(),
                ));
            };
            sections.push(
                std::str::from_utf8(b)
                    .map_err(|e| Error::Manifest(format!("content identity section name: {e}")))?
                    .to_string(),
            );
        }
        let mut items = Vec::new();
        if version == VERSION_V21 {
            items.reserve(raw_items.len());
            for value in raw_items {
                let Val::Bytes(item_bytes) = value else {
                    return Err(Error::Manifest(
                        "content identity item is not a message".into(),
                    ));
                };
                items.push(ContentIdentityItem::parse(item_bytes)?);
            }
        }
        Ok(Self {
            version,
            algorithm,
            digest: digest.try_into().unwrap(),
            sections,
            items,
            raw: bytes.to_vec(),
        })
    }

    /// Fail closed unless this is a supported version with its exact
    /// algorithm and section list. A future declaration parses (so `inspect`
    /// can print it) but cannot be verified.
    pub fn validate(&self) -> Result<()> {
        let expected: &[&str] = match self.version {
            VERSION => &SECTIONS,
            VERSION_V2 | VERSION_V21 => &SECTIONS_V2,
            other => {
                return Err(Error::Manifest(format!(
                    "content identity version {other} is unsupported, expected {VERSION}, \
                     {VERSION_V2} or {VERSION_V21}"
                )));
            }
        };
        if self.algorithm != ALGORITHM {
            return Err(Error::Manifest(format!(
                "content identity algorithm {:?} is unsupported, expected {ALGORITHM:?}",
                self.algorithm
            )));
        }
        if !self
            .sections
            .iter()
            .map(String::as_str)
            .eq(expected.iter().copied())
        {
            let declared: Vec<&str> = self.sections.iter().map(String::as_str).collect();
            return Err(Error::Manifest(format!(
                "content identity sections {declared:?} do not match {expected:?}"
            )));
        }
        if self.version == VERSION_V21 {
            let mut previous: Option<(u8, u32, &[u8], [u8; 32])> = None;
            for item in &self.items {
                let key = item.order_key();
                if let Some(prev) = previous {
                    if key < prev {
                        return Err(Error::Manifest(
                            "content identity item table is not in canonical order".into(),
                        ));
                    }
                }
                previous = Some(key);
            }
        } else if !self.items.is_empty() {
            return Err(Error::Manifest(
                "content identity v1/v2 carries a v2.1 item table".into(),
            ));
        }
        Ok(())
    }

    pub fn hex(&self) -> String {
        hex::encode(self.digest)
    }
}

/// The declared identity from a format-4 manifest (`Facts.f13`).
pub fn read_v4(manifest: &Manifest<'_>) -> Result<Option<ContentIdentity>> {
    let facts = Msg::new(manifest.section(1)?);
    let mut found: Option<&[u8]> = None;
    for f in facts.fields()? {
        if f.num != FACTS_FIELD {
            continue;
        }
        let Val::Bytes(b) = f.value else {
            return Err(Error::Manifest(
                "content identity field is not a message".into(),
            ));
        };
        if found.is_some() {
            return Err(Error::Manifest(
                "content identity field occurs more than once".into(),
            ));
        }
        found = Some(b);
    }
    let parsed = found.map(ContentIdentity::parse).transpose()?;
    if parsed
        .as_ref()
        .is_some_and(|identity| identity.version == VERSION_V21)
    {
        return Err(Error::Manifest(
            "content identity v2.1 is only carried by payload format 2".into(),
        ));
    }
    Ok(parsed)
}

/// The declared identity from a format-6 envelope
/// (`PublisherMetadata.f13`, inside signature group 1).
pub fn read_v6(envelope: &crate::format6::Format6<'_>) -> Result<Option<ContentIdentity>> {
    let metadata = Msg::new(envelope.groups[0].body);
    let mut found: Option<&[u8]> = None;
    for f in metadata.fields()? {
        if f.num != METADATA_FIELD {
            continue;
        }
        let Val::Bytes(b) = f.value else {
            return Err(Error::Manifest(
                "content identity field is not a message".into(),
            ));
        };
        if found.is_some() {
            return Err(Error::Manifest(
                "content identity field occurs more than once".into(),
            ));
        }
        found = Some(b);
    }
    let parsed = found.map(ContentIdentity::parse).transpose()?;
    if parsed
        .as_ref()
        .is_some_and(|identity| identity.version == VERSION_V21)
    {
        return Err(Error::Manifest(
            "content identity v2.1 is only carried by payload format 2".into(),
        ));
    }
    Ok(parsed)
}

/// The declaration in whichever envelope this package carries.
pub fn read(metadata: &Metadata<'_>) -> Result<Option<ContentIdentity>> {
    match metadata {
        Metadata::V4(m) => read_v4(m),
        Metadata::V6(f) => read_v6(f),
        Metadata::P2(p) => Ok(p.content_identity().cloned()),
    }
}

/// Re-encode a prepared plan with field 1 normalized to 1.
///
/// Flarepack's format-4 plan authors field 1 = 1 and its format-6 exporter
/// rewrites the same plan to 2. The content identity deliberately hashes the
/// normalized form so both exports of one model are identical. Every other
/// field, including fields this reader does not understand, is emitted in its
/// stored order with its original wire type.
pub fn canonical_plan_bytes(raw: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(raw.len() + 2);
    let mut saw_version = false;
    let mut pos = 0usize;
    while let Some((num, _, _, start, end)) = next_field_span(raw, &mut pos)? {
        if num == 1 {
            if !saw_version {
                crate::pb::put_tag(&mut out, 1, 0);
                crate::pb::put_varint(&mut out, 1);
                saw_version = true;
            }
            continue;
        }
        out.extend_from_slice(&raw[start..end]);
    }
    if !saw_version {
        crate::pb::put_tag(&mut out, 1, 0);
        crate::pb::put_varint(&mut out, 1);
    }
    Ok(out)
}

fn put_name(hasher: &mut Sha256, name: &str) {
    hasher.update((name.len() as u64).to_le_bytes());
    hasher.update(name.as_bytes());
}

/// Incremental v1 digest writer. The caller emits the five sections in
/// [`SECTIONS`] order and each item in `(name, data)` sorted order.
#[derive(Debug, Default)]
pub struct ContentIdStream {
    hasher: Sha256,
}

impl ContentIdStream {
    pub fn new() -> Self {
        Self::with_domain(DOMAIN)
    }

    /// The v2 rank-set digest ([`content_id_v2`]): the same section and item
    /// framing under [`DOMAIN_V2`]. Payload format 2 streams its sections
    /// through this writer so a multi-rank package's digest is computed
    /// without holding every rank's weights in memory.
    pub fn new_v2() -> Self {
        Self::with_domain(DOMAIN_V2)
    }

    /// One rank's v2 digest ([`rank_content_id_v2`]).
    pub fn new_rank_v2() -> Self {
        Self::with_domain(RANK_DOMAIN_V2)
    }

    /// The v2.1 outer digest ([`DOMAIN_V21`]).
    pub fn new_v21() -> Self {
        Self::with_domain(DOMAIN_V21)
    }

    /// One rank's v2.1 digest ([`RANK_DOMAIN_V21`]).
    pub fn new_rank_v21() -> Self {
        Self::with_domain(RANK_DOMAIN_V21)
    }

    /// The derived-v2 digest: the same section and item framing as a
    /// declaration, under [`DERIVED_DOMAIN`] and over signed metadata
    /// digests rather than payload plaintext.
    pub fn new_derived() -> Self {
        Self::with_domain(DERIVED_DOMAIN)
    }

    /// One rank's derived-v2 digest under [`DERIVED_RANK_DOMAIN`].
    pub fn new_derived_rank() -> Self {
        Self::with_domain(DERIVED_RANK_DOMAIN)
    }

    /// Emit one section of already-materialized items in `(name, data)` order,
    /// the framing [`put_section`] uses.
    pub fn put_items(&mut self, name: &str, mut items: Vec<(String, Vec<u8>)>) {
        sort_items(&mut items);
        self.begin_section(name, items.len());
        for (item, data) in &items {
            self.begin_item(item, data.len() as u64);
            self.update(data);
        }
    }

    fn with_domain(domain: &[u8]) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(domain);
        Self { hasher }
    }

    pub fn begin_section(&mut self, name: &str, items: usize) {
        put_name(&mut self.hasher, name);
        self.hasher.update((items as u64).to_le_bytes());
    }

    pub fn begin_item(&mut self, name: &str, len: u64) {
        put_name(&mut self.hasher, name);
        self.hasher.update(len.to_le_bytes());
    }

    pub fn update(&mut self, data: &[u8]) {
        self.hasher.update(data);
    }

    /// The capacities section, in the order both versions frame it.
    pub fn put_capacities(&mut self, capacities: &[(String, u64)]) {
        put_capacities(&mut self.hasher, capacities);
    }

    pub fn finish(self) -> [u8; 32] {
        self.hasher.finalize().into()
    }
}

fn put_section(hasher: &mut Sha256, name: &str, items: &[(String, Vec<u8>)]) {
    put_name(hasher, name);
    hasher.update((items.len() as u64).to_le_bytes());
    for (item, data) in items {
        put_name(hasher, item);
        hasher.update((data.len() as u64).to_le_bytes());
        hasher.update(data);
    }
}

fn put_capacities(hasher: &mut Sha256, capacities: &[(String, u64)]) {
    put_name(hasher, "capacities");
    hasher.update((capacities.len() as u64).to_le_bytes());
    for (name, value) in capacities {
        put_name(hasher, name);
        hasher.update(8u64.to_le_bytes());
        hasher.update(value.to_le_bytes());
    }
}

fn put_single_item_section(hasher: &mut Sha256, section: &str, item: &str, data: &[u8]) {
    put_name(hasher, section);
    hasher.update(1u64.to_le_bytes());
    put_name(hasher, item);
    hasher.update((data.len() as u64).to_le_bytes());
    hasher.update(data);
}

fn put_section_borrowed(hasher: &mut Sha256, name: &str, items: &[(&str, &[u8])]) {
    put_name(hasher, name);
    hasher.update((items.len() as u64).to_le_bytes());
    for &(item, data) in items {
        put_name(hasher, item);
        hasher.update((data.len() as u64).to_le_bytes());
        hasher.update(data);
    }
}

fn put_capacities_borrowed(hasher: &mut Sha256, capacities: &[(&str, u64)]) {
    put_name(hasher, "capacities");
    hasher.update((capacities.len() as u64).to_le_bytes());
    for &(name, value) in capacities {
        put_name(hasher, name);
        hasher.update(8u64.to_le_bytes());
        hasher.update(value.to_le_bytes());
    }
}

/// Zero-clone v1 content-id digest over borrowed slices. Produces the exact
/// same SHA-256 as [`content_id`] without cloning graph, kernel, or asset
/// byte buffers.
pub fn content_id_borrowed(
    plan: &[u8],
    graphs: &[(&str, &[u8])],
    kernels: &[(&str, &[u8])],
    assets: &[(&str, &[u8])],
    capacities: &[(&str, u64)],
) -> [u8; 32] {
    fn sort_borrowed<'a, 'b>(src: &[(&'a str, &'b [u8])]) -> Vec<(&'a str, &'b [u8])> {
        let mut items = src.to_vec();
        items.sort_by(|a, b| {
            a.0.as_bytes()
                .cmp(b.0.as_bytes())
                .then_with(|| a.1.cmp(b.1))
        });
        items
    }
    let graphs = sort_borrowed(graphs);
    let kernels = sort_borrowed(kernels);
    let assets = sort_borrowed(assets);
    let mut caps = capacities.to_vec();
    caps.sort_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(&b.1)));

    let mut hasher = Sha256::new();
    hasher.update(DOMAIN);
    put_single_item_section(&mut hasher, "plan", "plan", plan);
    put_section_borrowed(&mut hasher, "graphs", &graphs);
    put_section_borrowed(&mut hasher, "kernels", &kernels);
    put_section_borrowed(&mut hasher, "assets", &assets);
    put_capacities_borrowed(&mut hasher, &caps);
    hasher.finalize().into()
}

/// Compute the v1 digest over the five sections. Items are sorted by
/// `(name, data)`; capacities by `(name, value)`. Duplicate names are legal and
/// ordered by data, never deduplicated.
pub fn content_id(
    plan: &[u8],
    mut graphs: Vec<(String, Vec<u8>)>,
    mut kernels: Vec<(String, Vec<u8>)>,
    mut assets: Vec<(String, Vec<u8>)>,
    mut capacities: Vec<(String, u64)>,
) -> [u8; 32] {
    sort_items(&mut graphs);
    sort_items(&mut kernels);
    sort_items(&mut assets);
    capacities.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut hasher = Sha256::new();
    hasher.update(DOMAIN);
    put_single_item_section(&mut hasher, "plan", "plan", plan);
    put_section(&mut hasher, "graphs", &graphs);
    put_section(&mut hasher, "kernels", &kernels);
    put_section(&mut hasher, "assets", &assets);
    put_capacities(&mut hasher, &capacities);
    hasher.finalize().into()
}

fn sort_items(items: &mut [(String, Vec<u8>)]) {
    items.sort_by(|a, b| {
        a.0.as_bytes()
            .cmp(b.0.as_bytes())
            .then_with(|| a.1.cmp(&b.1))
    });
}

/// Compute one rank's digest: its identity, graphs, kernels and storage under
/// the rank domain separator. Items in every section are sorted by
/// `(name, data)`; the `rank` section carries exactly `body`, `deployment`,
/// `id` and `world`.
pub fn rank_content_id_v2(
    world: usize,
    rank: u32,
    deployment_id: &str,
    rank_body_sha256: [u8; 32],
    mut graphs: Vec<(String, Vec<u8>)>,
    mut kernels: Vec<(String, Vec<u8>)>,
    mut storage: Vec<(String, Vec<u8>)>,
) -> [u8; 32] {
    sort_items(&mut graphs);
    sort_items(&mut kernels);
    sort_items(&mut storage);

    let id_bytes = (rank as u64).to_le_bytes();
    let world_bytes = (world as u64).to_le_bytes();
    let rank_items: [(&str, &[u8]); 4] = [
        ("body", &rank_body_sha256),
        ("deployment", deployment_id.as_bytes()),
        ("id", &id_bytes),
        ("world", &world_bytes),
    ];

    let mut hasher = Sha256::new();
    hasher.update(RANK_DOMAIN_V2);
    put_name(&mut hasher, "rank");
    hasher.update((rank_items.len() as u64).to_le_bytes());
    for (item, data) in rank_items {
        put_name(&mut hasher, item);
        hasher.update((data.len() as u64).to_le_bytes());
        hasher.update(data);
    }
    put_section(&mut hasher, "graphs", &graphs);
    put_section(&mut hasher, "kernels", &kernels);
    put_section(&mut hasher, "storage", &storage);
    hasher.finalize().into()
}

/// Compute the v2 rank-set digest over the four [`SECTIONS_V2`] sections.
/// Items are sorted by `(name, data)`; capacities by `(name, value)`. Duplicate
/// names are legal and ordered by data, never deduplicated.
pub fn content_id_v2(
    plan: &[u8],
    mut ranks: Vec<(String, Vec<u8>)>,
    mut assets: Vec<(String, Vec<u8>)>,
    mut capacities: Vec<(String, u64)>,
) -> [u8; 32] {
    sort_items(&mut ranks);
    sort_items(&mut assets);
    capacities.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut hasher = Sha256::new();
    hasher.update(DOMAIN_V2);
    put_single_item_section(&mut hasher, "plan", "plan", plan);
    put_section(&mut hasher, "ranks", &ranks);
    put_section(&mut hasher, "assets", &assets);
    put_capacities(&mut hasher, &capacities);
    hasher.finalize().into()
}

/// The five declared capacities, in the one order both formats use.
pub fn capacity_items(
    concurrency: u64,
    max_context: u64,
    page_tokens: u64,
    prefill_chunk: u64,
    vocab: u64,
) -> Vec<(String, u64)> {
    [
        ("concurrency", concurrency),
        ("max_context", max_context),
        ("page_tokens", page_tokens),
        ("prefill_chunk", prefill_chunk),
        ("vocab", vocab),
    ]
    .into_iter()
    .map(|(name, value)| (name.to_string(), value))
    .collect()
}

/// The outcome of comparing a declared identity with the packaged bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContentVerification {
    pub declared: Option<ContentIdentity>,
    pub recomputed: Option<[u8; 32]>,
    /// True only when the digest matches **and** the signed carrier verified.
    pub verified: bool,
}

impl ContentVerification {
    pub fn declared_hex(&self) -> Option<String> {
        self.declared.as_ref().map(ContentIdentity::hex)
    }

    pub fn recomputed_hex(&self) -> Option<String> {
        self.recomputed.map(hex::encode)
    }
}

/// An identity derived from an undeclared package's signed metadata, plus the
/// volume of digest material fed to the hasher.
///
/// This is not a declaration: nothing signs it and [`ContentVerification`]
/// never reports it as `verified`. It exists so an opt-in consumer (the
/// package-identity field of the prefix/session cache) can distinguish
/// packages that carry no `content_id` without inventing a signed fact. The
/// kind is [`DERIVED_KIND`]; the section framing and item order are the ones
/// the declaration for the package kind uses, but the domain separator is
/// distinct and each item is signed digest material rather than payload bytes:
///
/// * [`VERSION`] for a format-4/6 package: those envelopes define only the
///   v1 sections;
/// * [`VERSION_V2`] for every payload-2 package, including a one-rank package.
///   V1 commits only rank 0 and has no storage section, so it cannot name a
///   rank set or a changed weight/Engram payload digest; v2 commits every
///   rank's signed body, resource digests and stored extent digests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DerivedContentIdentity {
    pub identity: ContentIdentity,
    /// Digest-material bytes hashed (signed digests, extents, the canonical
    /// plan and the declared capacities), not payload bytes and not the file
    /// size. Section and item names/lengths are additional framing.
    pub bytes_hashed: u64,
}

impl DerivedContentIdentity {
    /// The derivation scheme this digest belongs to. A cache key must name it
    /// so a derived digest is never confused with a signed declaration.
    pub fn kind(&self) -> &'static str {
        DERIVED_KIND
    }

    pub fn new(version: u64, digest: [u8; 32], bytes_hashed: u64) -> Self {
        let sections: &[&str] = match version {
            VERSION_V2 => &SECTIONS_V2,
            _ => &SECTIONS,
        };
        Self {
            identity: ContentIdentity {
                version,
                algorithm: ALGORITHM.to_string(),
                digest,
                sections: sections.iter().map(|name| (*name).to_string()).collect(),
                items: Vec::new(),
                // Deliberately empty: a derived identity has no wire bytes and
                // must never be re-emitted as if a publisher had signed it.
                raw: Vec::new(),
            },
            bytes_hashed,
        }
    }
}

/// Verify the declaration, if any, against the package's content.
///
/// * No declaration: returns `declared: None` and never invents an id.
/// * Declaration present: validates it, re-verifies the signed carrier, requires
///   the publisher key (format-4 resources cannot be decrypted without it),
///   recomputes every section and compares. Any missing file/resource/asset is
///   an error; the digest is never computed over a smaller item set.
pub fn verify(
    pkg: &mut Package,
    metadata: &Metadata<'_>,
    publisher_key: &[u8; 32],
) -> Result<ContentVerification> {
    // Payload format 2 computes the digest while it authenticates the signed
    // package, deployment and rank bodies, and refuses before materializing
    // the synthetic image. Authentication also covers an absent declaration
    // (it stores `declared: None`), so a caller can report the truthful
    // unextended-control result without inventing an id.
    if let Metadata::P2(p2) = metadata {
        // A serving boot may have admitted the package on signatures and
        // structure while the byte-level pass is still running. Re-entering
        // `authenticate` here would turn the fast path back into a full hash,
        // so only an unadmitted package is fully authenticated. An admitted
        // package reports its signed declaration (and the recomputed digest
        // once the deferred pass lands).
        if !p2.is_authenticated() {
            p2.authenticate(publisher_key)?;
        }
        return Ok(p2.content_verification());
    }
    let Some(declared) = read(metadata)? else {
        return Ok(ContentVerification {
            declared: None,
            recomputed: None,
            verified: false,
        });
    };
    declared.validate()?;
    let signed = match metadata {
        Metadata::V4(m) => {
            crate::crypto::verify_all(m, publisher_key)?;
            true
        }
        Metadata::V6(f6) => {
            f6.verify(publisher_key)?;
            true
        }
        Metadata::P2(_) => unreachable!("handled above"),
    };

    let recomputed = match metadata {
        Metadata::V4(m) => recompute_v4(pkg, m, publisher_key)?.0,
        Metadata::V6(f6) => recompute_v6(pkg, metadata, f6)?.0,
        Metadata::P2(_) => unreachable!("handled above"),
    };
    if recomputed != declared.digest {
        return Err(Error::Crypto(format!(
            "content_id mismatch: the signed declaration is {} but the packaged \
             content hashes to {}",
            hex::encode(declared.digest),
            hex::encode(recomputed)
        )));
    }
    Ok(ContentVerification {
        declared: Some(declared),
        recomputed: Some(recomputed),
        verified: signed,
    })
}

/// Derive the identity a declaration would carry for a package that has none.
///
/// This is the opt-in path for the prefix/session cache: a verified legacy
/// package can be named without inventing a signed declaration. A package that
/// already declares an identity is refused here; call [`verify`] and compare
/// the declaration instead. The caller supplies an already opened, signature-
/// verified package (format 4/6 are re-verified here because their metadata is
/// only trusted after the envelope verifies; a payload-2 package must be
/// admitted by the caller, and this function does not re-run its byte pass).
///
/// The returned digest is the **derived-v2** kind ([`DERIVED_KIND`]), not a
/// declared `content_id`: it is computed from the package's signed metadata
/// digests (table-3/catalog/resource SHA-256s, payload descriptor ids, asset
/// digests) plus the declared capacities, under a distinct domain separator.
/// It therefore deliberately differs from a plaintext declaration and never
/// reports `verified`. Only the canonical plan (kilobytes) and the declared
/// scalar capacities are hashed as plaintext. No weight, Engram, executable or
/// asset byte is read.
///
/// The section layout is the one a declaration for this package kind uses:
///
/// * [`VERSION`] for a format-4/6 package (the only content-id contract those
///   envelopes define);
/// * [`VERSION_V2`] for every payload-2 package, including a one-rank package.
///   V1 commits selected rank 0 only and has no storage section; v2 commits
///   the complete signed rank set and every rank's stored extent digests, so
///   each rank derives the same package-wide value and a changed weight/
///   Engram payload digest changes the identity. The v2 derivation never reads
///   a materialized slice.
pub fn derive(
    _pkg: &mut Package,
    metadata: &Metadata<'_>,
    publisher_key: &[u8; 32],
) -> Result<DerivedContentIdentity> {
    if read(metadata)?.is_some() {
        return Err(Error::Manifest(
            "the package declares a content identity; compare the declaration instead of \
             deriving one"
                .into(),
        ));
    }
    match metadata {
        Metadata::V4(manifest) => {
            crate::crypto::verify_all(manifest, publisher_key)?;
            let (digest, bytes_hashed) = derive_v4(manifest)?;
            Ok(DerivedContentIdentity::new(VERSION, digest, bytes_hashed))
        }
        Metadata::V6(envelope) => {
            envelope.verify(publisher_key)?;
            let (digest, bytes_hashed) = derive_v6(envelope)?;
            Ok(DerivedContentIdentity::new(VERSION, digest, bytes_hashed))
        }
        Metadata::P2(p2) => {
            if !p2.is_authenticated() {
                return Err(Error::Crypto(
                    "payload-format-2 package has not been admitted; a derived content \
                     identity may only name a verified package"
                        .into(),
                ));
            }
            p2.derive_content_id()
        }
    }
}

fn index_table3(dir: &Directory) -> HashMap<u64, &crate::manifest::Row> {
    let mut map = HashMap::with_capacity(dir.table3.len());
    for r in &dir.table3 {
        map.entry(r.offset).or_insert(r);
    }
    map
}

/// Minimum aggregate payload bytes before parallelizing `recompute_v4` /
/// `recompute_v6` resource verification across CPU cores.
#[cfg(unix)]
const PARALLEL_CONTENT_MIN_BYTES: u64 = 64 << 10;

/// Maximum worker threads for parallel `recompute_v4` / `recompute_v6`.
#[cfg(unix)]
const PARALLEL_CONTENT_MAX_WORKERS: usize = 16;

#[cfg(unix)]
fn read_primary_into_reusable(
    pkg: &Package,
    offset: u64,
    size: u64,
    buf: &mut Vec<u8>,
) -> Result<usize> {
    let len = usize::try_from(size).map_err(|_| {
        Error::Container("payload read is wider than the host address space".into())
    })?;
    if buf.len() < len {
        buf.try_reserve(len - buf.len()).map_err(|e| {
            Error::Container(format!("cannot allocate {len} B for a payload read: {e}"))
        })?;
        buf.resize(len, 0);
    }
    pkg.read_primary_payload_at(offset, &mut buf[..len])?;
    Ok(len)
}

#[cfg(unix)]
fn read_primary_exact_vec(pkg: &Package, offset: u64, size: u64) -> Result<Vec<u8>> {
    let len = usize::try_from(size).map_err(|_| {
        Error::Container("payload read is wider than the host address space".into())
    })?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).map_err(|e| {
        Error::Container(format!("cannot allocate {len} B for a payload read: {e}"))
    })?;
    buf.resize(len, 0);
    pkg.read_primary_payload_at(offset, &mut buf)?;
    Ok(buf)
}

fn recompute_v4(
    pkg: &mut Package,
    manifest: &Manifest<'_>,
    publisher_key: &[u8; 32],
) -> Result<([u8; 32], u64)> {
    let facts = manifest.facts()?;
    let base = facts.info.base.as_ref().ok_or_else(|| {
        Error::Manifest("content identity: manifest has no BaseModel block".into())
    })?;
    let plan = canonical_plan_bytes(&base.plan.raw)?;
    let dir = manifest.directory()?;
    let namespace = &facts.namespace;
    let files_by_name = dir.files_by_name();
    let table3_by_off = index_table3(&dir);

    #[cfg(unix)]
    if pkg.can_parallel_read_primary() {
        enum V4Job<'a> {
            Graph {
                name: String,
                row: &'a crate::manifest::Row,
            },
            Module {
                name: String,
                row: &'a crate::manifest::Row,
            },
            Asset(crate::manifest::Asset),
        }

        let mut jobs: Vec<V4Job<'_>> = Vec::with_capacity(dir.graphs.len() + dir.modules.len() + 8);
        let mut stop_err: Option<Error> = None;
        let mut total_bytes = 0u64;

        'collect: {
            for graph in &dir.graphs {
                let Some(file) = files_by_name.get(graph.file.as_str()).copied() else {
                    stop_err = Some(Error::Manifest(format!(
                        "graph {} names missing file {}",
                        graph.name, graph.file
                    )));
                    break 'collect;
                };
                let Some(row) = table3_by_off.get(&file.offset).copied() else {
                    stop_err = Some(Error::Manifest(format!(
                        "graph {} file {} at +{} is not in table 3",
                        graph.name, graph.file, file.offset
                    )));
                    break 'collect;
                };
                total_bytes = total_bytes.saturating_add(row.size);
                jobs.push(V4Job::Graph {
                    name: graph.name.clone(),
                    row,
                });
            }
            for module in &dir.modules {
                let Some(file) = files_by_name.get(module.cubin.as_str()).copied() else {
                    stop_err = Some(Error::Manifest(format!(
                        "module {} names missing file {}",
                        module.name, module.cubin
                    )));
                    break 'collect;
                };
                let Some(row) = table3_by_off.get(&file.offset).copied() else {
                    stop_err = Some(Error::Manifest(format!(
                        "module {} file {} at +{} is not in table 3",
                        module.name, module.cubin, file.offset
                    )));
                    break 'collect;
                };
                total_bytes = total_bytes.saturating_add(row.size);
                jobs.push(V4Job::Module {
                    name: module.name.clone(),
                    row,
                });
            }
            let payload_len = match pkg.payload_len() {
                Ok(n) => n,
                Err(e) => {
                    stop_err = Some(e);
                    break 'collect;
                }
            };
            let declared_assets = match manifest.assets() {
                Ok(a) => a,
                Err(e) => {
                    stop_err = Some(e);
                    break 'collect;
                }
            };
            for asset in declared_assets {
                let end = match asset.end() {
                    Ok(e) => e,
                    Err(e) => {
                        stop_err = Some(e);
                        break 'collect;
                    }
                };
                if end > payload_len {
                    stop_err = Some(Error::Container(format!(
                        "content identity: asset {} ends at {end} B but the payload is {payload_len} B",
                        asset.name,
                    )));
                    break 'collect;
                }
                total_bytes = total_bytes.saturating_add(asset.size);
                jobs.push(V4Job::Asset(asset));
            }
        }

        let workers = if jobs.len() >= 2 && total_bytes >= PARALLEL_CONTENT_MIN_BYTES {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(PARALLEL_CONTENT_MAX_WORKERS)
                .min(jobs.len())
        } else {
            1
        };

        if workers > 1 {
            use std::sync::atomic::{AtomicUsize, Ordering};
            use std::sync::Mutex;

            let pkg_ref: &Package = pkg;
            let jobs_ref = jobs.as_slice();
            let next = AtomicUsize::new(0);
            let lowest_err = AtomicUsize::new(jobs.len());
            let slots: Vec<Mutex<Option<Result<Vec<u8>>>>> =
                (0..jobs.len()).map(|_| Mutex::new(None)).collect();

            std::thread::scope(|scope| {
                for _ in 0..workers {
                    let next_ref = &next;
                    let lowest_ref = &lowest_err;
                    let slots_ref = &slots;
                    scope.spawn(move || {
                        let mut ct_buf = Vec::new();
                        loop {
                            let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                            if idx >= jobs_ref.len() || idx >= lowest_ref.load(Ordering::Acquire) {
                                break;
                            }
                            let res = match &jobs_ref[idx] {
                                V4Job::Graph { name, row } => (|| -> Result<Vec<u8>> {
                                    let len = read_primary_into_reusable(
                                        pkg_ref,
                                        row.offset,
                                        row.size,
                                        &mut ct_buf,
                                    )?;
                                    let key = crate::crypto::derive_resource_key(
                                        publisher_key,
                                        &manifest.hash_a,
                                        namespace,
                                        row.offset,
                                    );
                                    crate::crypto::decrypt_resource(
                                        &ct_buf[..len],
                                        &key,
                                        &manifest.hash_a,
                                        row.offset,
                                        row.plain,
                                    )
                                })()
                                .map_err(|e| {
                                    Error::Crypto(format!("content identity: graph {name}: {e}"))
                                }),
                                V4Job::Module { name, row } => (|| -> Result<Vec<u8>> {
                                    let len = read_primary_into_reusable(
                                        pkg_ref,
                                        row.offset,
                                        row.size,
                                        &mut ct_buf,
                                    )?;
                                    let key = crate::crypto::derive_resource_key(
                                        publisher_key,
                                        &manifest.hash_a,
                                        namespace,
                                        row.offset,
                                    );
                                    crate::crypto::decrypt_resource(
                                        &ct_buf[..len],
                                        &key,
                                        &manifest.hash_a,
                                        row.offset,
                                        row.plain,
                                    )
                                })()
                                .map_err(|e| {
                                    Error::Crypto(format!("content identity: module {name}: {e}"))
                                }),
                                V4Job::Asset(asset) => (|| -> Result<Vec<u8>> {
                                    let bytes =
                                        read_primary_exact_vec(pkg_ref, asset.offset, asset.size)?;
                                    let actual = crate::crypto::sha256(&bytes);
                                    if actual != asset.digest()? {
                                        return Err(Error::Crypto(format!(
                                            "content identity: asset {} digest mismatch",
                                            asset.name
                                        )));
                                    }
                                    Ok(bytes)
                                })(),
                            };
                            if res.is_err() {
                                lowest_ref.fetch_min(idx, Ordering::AcqRel);
                            }
                            *slots_ref[idx]
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(res);
                        }
                    });
                }
            });

            let mut graphs = Vec::with_capacity(dir.graphs.len());
            let mut kernels = Vec::with_capacity(dir.modules.len());
            let mut assets = Vec::new();
            for (job, slot) in jobs.into_iter().zip(slots) {
                let bytes = slot
                    .into_inner()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .expect("parallel v4 content slot must be filled up to first error")?;
                match job {
                    V4Job::Graph { name, .. } => graphs.push((name, bytes)),
                    V4Job::Module { name, .. } => kernels.push((name, bytes)),
                    V4Job::Asset(asset) => assets.push((asset.name, bytes)),
                }
            }
            if let Some(err) = stop_err {
                return Err(err);
            }
            let capacities = capacity_items(
                dir.max_active(),
                base.max_context,
                base.plan.page_tokens,
                base.prefill_chunk,
                base.plan.vocab,
            );
            let bytes_hashed = item_bytes(&plan, &graphs, &kernels, &assets, &capacities);
            return Ok((
                content_id(&plan, graphs, kernels, assets, capacities),
                bytes_hashed,
            ));
        }
    }

    let mut graphs = Vec::with_capacity(dir.graphs.len());
    for graph in &dir.graphs {
        let file = files_by_name
            .get(graph.file.as_str())
            .copied()
            .ok_or_else(|| {
                Error::Manifest(format!(
                    "graph {} names missing file {}",
                    graph.name, graph.file
                ))
            })?;
        let row = table3_by_off.get(&file.offset).copied().ok_or_else(|| {
            Error::Manifest(format!(
                "graph {} file {} at +{} is not in table 3",
                graph.name, graph.file, file.offset
            ))
        })?;
        let bytes = pkg
            .decrypt_resource(manifest, publisher_key, namespace, row)
            .map_err(|e| Error::Crypto(format!("content identity: graph {}: {e}", graph.name)))?;
        graphs.push((graph.name.clone(), bytes));
    }
    let mut kernels = Vec::with_capacity(dir.modules.len());
    for module in &dir.modules {
        let file = files_by_name
            .get(module.cubin.as_str())
            .copied()
            .ok_or_else(|| {
                Error::Manifest(format!(
                    "module {} names missing file {}",
                    module.name, module.cubin
                ))
            })?;
        let row = table3_by_off.get(&file.offset).copied().ok_or_else(|| {
            Error::Manifest(format!(
                "module {} file {} at +{} is not in table 3",
                module.name, module.cubin, file.offset
            ))
        })?;
        let bytes = pkg
            .decrypt_resource(manifest, publisher_key, namespace, row)
            .map_err(|e| Error::Crypto(format!("content identity: module {}: {e}", module.name)))?;
        kernels.push((module.name.clone(), bytes));
    }
    let assets = read_assets_v4(pkg, manifest)?;
    let capacities = capacity_items(
        dir.max_active(),
        base.max_context,
        base.plan.page_tokens,
        base.prefill_chunk,
        base.plan.vocab,
    );
    let bytes_hashed = item_bytes(&plan, &graphs, &kernels, &assets, &capacities);
    Ok((
        content_id(&plan, graphs, kernels, assets, capacities),
        bytes_hashed,
    ))
}

/// The item data bytes the digest consumes. Framing (section and item names,
/// counts and lengths) adds a few dozen bytes per item; this is the volume a
/// caller reports as the derivation cost.
fn item_bytes(
    plan: &[u8],
    graphs: &[(String, Vec<u8>)],
    kernels: &[(String, Vec<u8>)],
    assets: &[(String, Vec<u8>)],
    capacities: &[(String, u64)],
) -> u64 {
    let mut bytes = plan.len() as u64;
    for section in [graphs, kernels, assets] {
        for (_, data) in section {
            bytes += data.len() as u64;
        }
    }
    bytes + capacity_bytes(capacities)
}

/// The item bytes in the capacities section: its name plus one `u64` value.
pub(crate) fn capacity_bytes(capacities: &[(String, u64)]) -> u64 {
    capacities
        .iter()
        .map(|(name, _)| (name.len() + 16) as u64)
        .sum()
}

fn read_assets_v4(pkg: &mut Package, manifest: &Manifest<'_>) -> Result<Vec<(String, Vec<u8>)>> {
    let mut out = Vec::new();
    let payload_len = pkg.payload_len()?;
    for asset in manifest.assets()? {
        if asset.end()? > payload_len {
            return Err(Error::Container(format!(
                "content identity: asset {} ends at {} B but the payload is {payload_len} B",
                asset.name,
                asset.end()?
            )));
        }
        let bytes = pkg.read_payload(asset.offset, asset.size)?;
        let actual = crate::crypto::sha256(&bytes);
        if actual != asset.digest()? {
            return Err(Error::Crypto(format!(
                "content identity: asset {} digest mismatch",
                asset.name
            )));
        }
        out.push((asset.name, bytes));
    }
    Ok(out)
}

fn recompute_v6(
    pkg: &mut Package,
    metadata: &Metadata<'_>,
    envelope: &crate::format6::Format6<'_>,
) -> Result<([u8; 32], u64)> {
    let index = Msg::new(envelope.index);
    let contract = index.msg(10)?.ok_or_else(|| {
        Error::Manifest("content identity: model index has no serving contract".into())
    })?;
    let plan_msg = contract.msg(3)?.ok_or_else(|| {
        Error::Manifest("content identity: serving contract has no model contract".into())
    })?;
    let plan = canonical_plan_bytes(plan_msg.0)?;
    let page_tokens = plan_msg.msg(5)?.map_or(0, |b| b.u64_or(1, 0).unwrap_or(0));
    let vocab = plan_msg.u64_or(2, 0)?;
    let max_context = contract.u64_or(4, 0)?;
    let prefill_chunk = contract.u64_or(5, 0)?;

    #[cfg(unix)]
    if pkg.can_parallel_read_primary() {
        enum V6Job {
            Graph { name: String, offset: u64 },
            Module { name: String, offset: u64 },
            Asset(crate::manifest::Asset),
        }

        let mut active: Option<u64> = None;
        let mut jobs: Vec<V6Job> = Vec::new();
        let mut stop_err: Option<Error> = None;
        let mut total_bytes = 0u64;

        'collect: {
            for rank in &envelope.ranks {
                let dir = match Directory::parse_bundle(Msg::new(rank.bundle)) {
                    Ok(d) => d,
                    Err(e) => {
                        stop_err = Some(e);
                        break 'collect;
                    }
                };
                if let Some(prev) = active {
                    if prev != dir.max_active() {
                        stop_err = Some(Error::Manifest(format!(
                            "rank {} execution max_active {} disagrees with {prev}",
                            rank.rank,
                            dir.max_active()
                        )));
                        break 'collect;
                    }
                } else {
                    active = Some(dir.max_active());
                }
                let files_by_name = dir.files_by_name();
                for graph in &dir.graphs {
                    let Some(file) = files_by_name.get(graph.file.as_str()).copied() else {
                        stop_err = Some(Error::Manifest(format!(
                            "rank {} graph {} names missing file {}",
                            rank.rank, graph.name, graph.file
                        )));
                        break 'collect;
                    };
                    let Some((_, entry)) = envelope.resources.get(&file.offset) else {
                        stop_err = Some(Error::Manifest(format!(
                            "no signed resource is catalogued at +{:#x}",
                            file.offset
                        )));
                        break 'collect;
                    };
                    if entry.stored_bytes != file.size {
                        stop_err = Some(Error::Manifest(format!(
                            "resource at +{:#x} stores {} B but the file table declares {} B",
                            file.offset, entry.stored_bytes, file.size
                        )));
                        break 'collect;
                    }
                    total_bytes = total_bytes.saturating_add(entry.stored_bytes);
                    jobs.push(V6Job::Graph {
                        name: graph.name.clone(),
                        offset: file.offset,
                    });
                }
                for module in &dir.modules {
                    let Some(file) = files_by_name.get(module.cubin.as_str()).copied() else {
                        stop_err = Some(Error::Manifest(format!(
                            "rank {} module {} names missing file {}",
                            rank.rank, module.name, module.cubin
                        )));
                        break 'collect;
                    };
                    let Some((_, entry)) = envelope.resources.get(&file.offset) else {
                        stop_err = Some(Error::Manifest(format!(
                            "no signed resource is catalogued at +{:#x}",
                            file.offset
                        )));
                        break 'collect;
                    };
                    if entry.stored_bytes != file.size {
                        stop_err = Some(Error::Manifest(format!(
                            "resource at +{:#x} stores {} B but the file table declares {} B",
                            file.offset, entry.stored_bytes, file.size
                        )));
                        break 'collect;
                    }
                    total_bytes = total_bytes.saturating_add(entry.stored_bytes);
                    jobs.push(V6Job::Module {
                        name: module.name.clone(),
                        offset: file.offset,
                    });
                }
            }
            let declared_assets = match envelope.assets() {
                Ok(a) => a,
                Err(e) => {
                    stop_err = Some(e);
                    break 'collect;
                }
            };
            for asset in declared_assets {
                total_bytes = total_bytes.saturating_add(asset.size);
                jobs.push(V6Job::Asset(asset));
            }
        }

        let workers = if jobs.len() >= 2 && total_bytes >= PARALLEL_CONTENT_MIN_BYTES {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(PARALLEL_CONTENT_MAX_WORKERS)
                .min(jobs.len())
        } else {
            1
        };

        if workers > 1 {
            use std::sync::atomic::{AtomicUsize, Ordering};
            use std::sync::Mutex;

            let pkg_ref: &Package = pkg;
            let jobs_ref = jobs.as_slice();
            let next = AtomicUsize::new(0);
            let lowest_err = AtomicUsize::new(jobs.len());
            let slots: Vec<Mutex<Option<Result<Vec<u8>>>>> =
                (0..jobs.len()).map(|_| Mutex::new(None)).collect();

            std::thread::scope(|scope| {
                for _ in 0..workers {
                    let next_ref = &next;
                    let lowest_ref = &lowest_err;
                    let slots_ref = &slots;
                    scope.spawn(move || {
                        let mut stored_buf = Vec::new();
                        let mut read_into =
                            |off: u64, dst: &mut [u8]| pkg_ref.read_primary_payload_at(off, dst);
                        loop {
                            let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                            if idx >= jobs_ref.len() || idx >= lowest_ref.load(Ordering::Acquire) {
                                break;
                            }
                            let res = match &jobs_ref[idx] {
                                V6Job::Graph { offset, .. } | V6Job::Module { offset, .. } => {
                                    envelope.read_resource_with_buf(
                                        *offset,
                                        &mut stored_buf,
                                        &mut read_into,
                                    )
                                }
                                V6Job::Asset(asset) => (|| -> Result<Vec<u8>> {
                                    let bytes =
                                        read_primary_exact_vec(pkg_ref, asset.offset, asset.size)?;
                                    let actual = crate::crypto::sha256(&bytes);
                                    if actual != asset.digest()? {
                                        return Err(Error::Crypto(format!(
                                            "content identity: asset {} digest mismatch",
                                            asset.name
                                        )));
                                    }
                                    Ok(bytes)
                                })(),
                            };
                            if res.is_err() {
                                lowest_ref.fetch_min(idx, Ordering::AcqRel);
                            }
                            *slots_ref[idx]
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(res);
                        }
                    });
                }
            });

            let mut graphs = Vec::new();
            let mut kernels = Vec::new();
            let mut assets = Vec::new();
            for (job, slot) in jobs.into_iter().zip(slots) {
                let bytes = slot
                    .into_inner()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .expect("parallel v6 content slot must be filled up to first error")?;
                match job {
                    V6Job::Graph { name, .. } => graphs.push((name, bytes)),
                    V6Job::Module { name, .. } => kernels.push((name, bytes)),
                    V6Job::Asset(asset) => assets.push((asset.name, bytes)),
                }
            }
            if let Some(err) = stop_err {
                return Err(err);
            }
            let capacities = capacity_items(
                active.unwrap_or(0),
                max_context,
                page_tokens,
                prefill_chunk,
                vocab,
            );
            let bytes_hashed = item_bytes(&plan, &graphs, &kernels, &assets, &capacities);
            return Ok((
                content_id(&plan, graphs, kernels, assets, capacities),
                bytes_hashed,
            ));
        }
    }

    let mut active: Option<u64> = None;
    let mut graphs = Vec::new();
    let mut kernels = Vec::new();
    for rank in &envelope.ranks {
        let dir = Directory::parse_bundle(Msg::new(rank.bundle))?;
        if let Some(active) = active {
            if active != dir.max_active() {
                return Err(Error::Manifest(format!(
                    "rank {} execution max_active {} disagrees with {active}",
                    rank.rank,
                    dir.max_active()
                )));
            }
        } else {
            active = Some(dir.max_active());
        }
        let files_by_name = dir.files_by_name();
        for graph in &dir.graphs {
            let file = files_by_name
                .get(graph.file.as_str())
                .copied()
                .ok_or_else(|| {
                    Error::Manifest(format!(
                        "rank {} graph {} names missing file {}",
                        rank.rank, graph.name, graph.file
                    ))
                })?;
            let bytes = pkg.read_resource(metadata, file.offset, file.size)?;
            graphs.push((graph.name.clone(), bytes));
        }
        for module in &dir.modules {
            let file = files_by_name
                .get(module.cubin.as_str())
                .copied()
                .ok_or_else(|| {
                    Error::Manifest(format!(
                        "rank {} module {} names missing file {}",
                        rank.rank, module.name, module.cubin
                    ))
                })?;
            let bytes = pkg.read_resource(metadata, file.offset, file.size)?;
            kernels.push((module.name.clone(), bytes));
        }
    }

    let mut assets = Vec::new();
    for asset in envelope.assets()? {
        let bytes = pkg.read_payload(asset.offset, asset.size)?;
        let actual = crate::crypto::sha256(&bytes);
        if actual != asset.digest()? {
            return Err(Error::Crypto(format!(
                "content identity: asset {} digest mismatch",
                asset.name
            )));
        }
        assets.push((asset.name, bytes));
    }
    let capacities = capacity_items(
        active.unwrap_or(0),
        max_context,
        page_tokens,
        prefill_chunk,
        vocab,
    );
    let bytes_hashed = item_bytes(&plan, &graphs, &kernels, &assets, &capacities);
    Ok((
        content_id(&plan, graphs, kernels, assets, capacities),
        bytes_hashed,
    ))
}

/// The signed digest material for one format-4 table-3 resource row.
///
/// Format 4's table 3 carries the SHA-256 of the stored ciphertext against the
/// signed row extent. Hashing that digest (not decrypting the row) identifies
/// the same resource: the ciphertext is what the publisher signed, and the
/// plaintext is a deterministic function of it.
fn derived_v4_resource_item(row: &crate::manifest::Row) -> Vec<u8> {
    derived_item(
        "format4.resource",
        &[
            row.sha256.as_slice(),
            &row.offset.to_le_bytes(),
            &row.size.to_le_bytes(),
            &row.plain.to_le_bytes(),
        ],
    )
}

/// The signed digest material for one format-4 asset: its independently
/// signed SHA-256 plus the payload extent.
fn derived_v4_asset_item(asset: &crate::manifest::Asset) -> Result<Vec<u8>> {
    let digest = asset.digest()?;
    Ok(derived_item(
        "format4.asset",
        &[
            digest.as_slice(),
            &asset.offset.to_le_bytes(),
            &asset.size.to_le_bytes(),
        ],
    ))
}

/// The signed digest material for one format-6 catalog row.
fn derived_v6_resource_item(compressed: bool, row: &crate::format6::ProtectedResource) -> Vec<u8> {
    let offset = row.offset.to_le_bytes();
    let stored = row.stored_bytes.to_le_bytes();
    let plain = row.plain_bytes.to_le_bytes();
    let flag = [u8::from(compressed)];
    let mut fields: Vec<&[u8]> = vec![&flag, &offset, &stored, &plain];
    fields.extend(row.sha256.iter().map(|digest| digest.as_slice()));
    derived_item("format6.resource", &fields)
}

/// The signed digest material for one format-6 asset.
fn derived_v6_asset_item(asset: &crate::manifest::Asset) -> Result<Vec<u8>> {
    let digest = asset.digest()?;
    Ok(derived_item(
        "format6.asset",
        &[
            digest.as_slice(),
            &asset.offset.to_le_bytes(),
            &asset.size.to_le_bytes(),
        ],
    ))
}

/// Derive a format-4 identity from the signed manifest, not the payload.
///
/// The plan section is the only plaintext hashed: the canonical model contract
/// is kilobytes and the package signs no separate plan digest. Graphs, kernels
/// and assets contribute their signed table-3 section-2 digests; the five
/// capacities are small declared scalars. No payload byte is read.
fn derive_v4(manifest: &Manifest<'_>) -> Result<([u8; 32], u64)> {
    let facts = manifest.facts()?;
    let base = facts.info.base.as_ref().ok_or_else(|| {
        Error::Manifest("content identity: manifest has no BaseModel block".into())
    })?;
    let plan = canonical_plan_bytes(&base.plan.raw)?;
    let dir = manifest.directory()?;
    let mut bytes_hashed = plan.len() as u64;
    let files_by_name = dir.files_by_name();
    let table3_by_off = index_table3(&dir);

    let mut graphs = Vec::with_capacity(dir.graphs.len());
    for graph in &dir.graphs {
        let file = files_by_name
            .get(graph.file.as_str())
            .copied()
            .ok_or_else(|| {
                Error::Manifest(format!(
                    "graph {} names missing file {}",
                    graph.name, graph.file
                ))
            })?;
        let row = table3_by_off.get(&file.offset).copied().ok_or_else(|| {
            Error::Manifest(format!(
                "graph {} file {} at +{} is not in table 3",
                graph.name, graph.file, file.offset
            ))
        })?;
        let item = derived_v4_resource_item(row);
        bytes_hashed += item.len() as u64;
        graphs.push((graph.name.clone(), item));
    }

    let mut kernels = Vec::with_capacity(dir.modules.len());
    for module in &dir.modules {
        let file = files_by_name
            .get(module.cubin.as_str())
            .copied()
            .ok_or_else(|| {
                Error::Manifest(format!(
                    "module {} names missing file {}",
                    module.name, module.cubin
                ))
            })?;
        let row = table3_by_off.get(&file.offset).copied().ok_or_else(|| {
            Error::Manifest(format!(
                "module {} file {} at +{} is not in table 3",
                module.name, module.cubin, file.offset
            ))
        })?;
        let item = derived_v4_resource_item(row);
        bytes_hashed += item.len() as u64;
        kernels.push((module.name.clone(), item));
    }

    let mut assets = Vec::new();
    for asset in manifest.assets()? {
        let item = derived_v4_asset_item(&asset)?;
        bytes_hashed += item.len() as u64;
        assets.push((asset.name, item));
    }

    let capacities = capacity_items(
        dir.max_active(),
        base.max_context,
        base.plan.page_tokens,
        base.prefill_chunk,
        base.plan.vocab,
    );
    bytes_hashed += capacity_bytes(&capacities);

    let mut stream = ContentIdStream::new_derived();
    stream.put_items("plan", vec![("plan".to_string(), plan)]);
    stream.put_items("graphs", graphs);
    stream.put_items("kernels", kernels);
    stream.put_items("assets", assets);
    stream.put_capacities(&capacities);
    Ok((stream.finish(), bytes_hashed))
}

/// Derive a format-6 identity from the signed envelope's catalog digests.
///
/// The envelope's executable catalog carries per-stored-chunk SHA-256s; the
/// asset table carries each asset's digest. Those are exactly the values the
/// loader verifies. The plan and capacities are small signed scalars, so they
/// are hashed directly. No payload byte is read.
fn derive_v6(envelope: &crate::format6::Format6<'_>) -> Result<([u8; 32], u64)> {
    let index = Msg::new(envelope.index);
    let contract = index.msg(10)?.ok_or_else(|| {
        Error::Manifest("content identity: model index has no serving contract".into())
    })?;
    let plan_msg = contract.msg(3)?.ok_or_else(|| {
        Error::Manifest("content identity: serving contract has no model contract".into())
    })?;
    let plan = canonical_plan_bytes(plan_msg.0)?;
    let page_tokens = plan_msg.msg(5)?.map_or(0, |b| b.u64_or(1, 0).unwrap_or(0));
    let vocab = plan_msg.u64_or(2, 0)?;
    let max_context = contract.u64_or(4, 0)?;
    let prefill_chunk = contract.u64_or(5, 0)?;
    let mut bytes_hashed = plan.len() as u64;

    let mut active: Option<u64> = None;
    let mut graphs = Vec::new();
    let mut kernels = Vec::new();
    for rank in &envelope.ranks {
        let dir = Directory::parse_bundle(Msg::new(rank.bundle))?;
        if let Some(active) = active {
            if active != dir.max_active() {
                return Err(Error::Manifest(format!(
                    "rank {} execution max_active {} disagrees with {active}",
                    rank.rank,
                    dir.max_active()
                )));
            }
        } else {
            active = Some(dir.max_active());
        }
        let files_by_name = dir.files_by_name();
        for graph in &dir.graphs {
            let file = files_by_name
                .get(graph.file.as_str())
                .copied()
                .ok_or_else(|| {
                    Error::Manifest(format!(
                        "rank {} graph {} names missing file {}",
                        rank.rank, graph.name, graph.file
                    ))
                })?;
            let (compressed, row) = envelope.resources.get(&file.offset).ok_or_else(|| {
                Error::Manifest(format!(
                    "rank {} graph {} file {} at +{} is not in the signed catalog",
                    rank.rank, graph.name, graph.file, file.offset
                ))
            })?;
            if row.stored_bytes != file.size {
                return Err(Error::Manifest(format!(
                    "rank {} graph {} file {} stores {} B but the catalog says {} B",
                    rank.rank, graph.name, graph.file, file.size, row.stored_bytes
                )));
            }
            let item = derived_v6_resource_item(*compressed, row);
            bytes_hashed += item.len() as u64;
            graphs.push((graph.name.clone(), item));
        }
        for module in &dir.modules {
            let file = files_by_name
                .get(module.cubin.as_str())
                .copied()
                .ok_or_else(|| {
                    Error::Manifest(format!(
                        "rank {} module {} names missing file {}",
                        rank.rank, module.name, module.cubin
                    ))
                })?;
            let (compressed, row) = envelope.resources.get(&file.offset).ok_or_else(|| {
                Error::Manifest(format!(
                    "rank {} module {} file {} at +{} is not in the signed catalog",
                    rank.rank, module.name, module.cubin, file.offset
                ))
            })?;
            if row.stored_bytes != file.size {
                return Err(Error::Manifest(format!(
                    "rank {} module {} file {} stores {} B but the catalog says {} B",
                    rank.rank, module.name, module.cubin, file.size, row.stored_bytes
                )));
            }
            let item = derived_v6_resource_item(*compressed, row);
            bytes_hashed += item.len() as u64;
            kernels.push((module.name.clone(), item));
        }
    }

    let mut assets = Vec::new();
    for asset in envelope.assets()? {
        let item = derived_v6_asset_item(&asset)?;
        bytes_hashed += item.len() as u64;
        assets.push((asset.name, item));
    }

    let capacities = capacity_items(
        active.unwrap_or(0),
        max_context,
        page_tokens,
        prefill_chunk,
        vocab,
    );
    bytes_hashed += capacity_bytes(&capacities);

    let mut stream = ContentIdStream::new_derived();
    stream.put_items("plan", vec![("plan".to_string(), plan)]);
    stream.put_items("graphs", graphs);
    stream.put_items("kernels", kernels);
    stream.put_items("assets", assets);
    stream.put_capacities(&capacities);
    Ok((stream.finish(), bytes_hashed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pb::{fields, put_bytes, put_str, put_u64};

    #[test]
    fn a_field_number_past_the_protobuf_limit_is_refused_not_truncated() {
        let mut raw = Vec::new();
        crate::pb::put_varint(&mut raw, (((1u64 << 32) + 1) << 3) | 2);
        raw.push(0);
        let mut pos = 0;
        let error = next_field_span(&raw, &mut pos).unwrap_err();
        assert!(error.to_string().contains("field number"), "{error}");
    }

    #[test]
    fn capacity_items_are_named() {
        let c = capacity_items(8, 262_144, 16, 512, 248_320);
        assert_eq!(
            c,
            vec![
                ("concurrency".to_string(), 8),
                ("max_context".to_string(), 262_144),
                ("page_tokens".to_string(), 16),
                ("prefill_chunk".to_string(), 512),
                ("vocab".to_string(), 248_320),
            ]
        );
    }

    #[test]
    fn the_empty_vector_matches_flarepack() {
        let got = content_id(&[], Vec::new(), Vec::new(), Vec::new(), Vec::new());
        assert_eq!(
            hex::encode(got),
            "1b35d8e21260f8b4a006b1fa77d85a49fd579bf7d724a049a80b6d9ffa2e961e"
        );
    }

    #[test]
    fn empty_sections_are_emitted_with_their_names() {
        let mut stream = ContentIdStream::new();
        stream.begin_section("plan", 1);
        stream.begin_item("plan", 0);
        for name in ["graphs", "kernels", "assets", "capacities"] {
            stream.begin_section(name, 0);
        }
        assert_eq!(
            stream.finish(),
            content_id(&[], vec![], vec![], vec![], vec![])
        );
    }

    #[test]
    fn row_order_and_duplicate_names_do_not_change_the_digest() {
        let a = vec![("g".to_string(), vec![2u8]), ("g".to_string(), vec![1u8])];
        let b = vec![("g".to_string(), vec![1u8]), ("g".to_string(), vec![2u8])];
        assert_eq!(
            content_id(b"p", a, vec![], vec![], vec![("z".to_string(), 1)]),
            content_id(b"p", b, vec![], vec![], vec![("z".to_string(), 1)])
        );
    }

    #[test]
    fn canonical_plan_rewrites_only_field_one_and_keeps_unknown_fields() {
        let mut raw = Vec::new();
        put_u64(&mut raw, 1, 2);
        put_u64(&mut raw, 2, 248_320);
        put_bytes(&mut raw, 99, b"unknown");
        let got = canonical_plan_bytes(&raw).unwrap();
        let f = fields(&got).unwrap();
        assert_eq!(
            f[0],
            crate::pb::Field {
                num: 1,
                wire: 0,
                value: Val::Varint(1)
            }
        );
        assert_eq!(f[1].num, 2);
        assert_eq!(f[2].num, 99);
        assert_eq!(f[2].as_bytes(), Some(&b"unknown"[..]));
    }

    #[test]
    fn canonical_plan_appends_a_missing_field_one() {
        let mut raw = Vec::new();
        put_str(&mut raw, 2, "x");
        let got = canonical_plan_bytes(&raw).unwrap();
        let f = fields(&got).unwrap();
        assert_eq!(f.len(), 2);
        assert_eq!(f[1].num, 1);
    }

    #[test]
    fn identity_validation_is_exact() {
        let digest = [7u8; 32];
        let mut raw = Vec::new();
        put_u64(&mut raw, 1, 1);
        put_str(&mut raw, 2, "sha256");
        put_bytes(&mut raw, 3, &digest);
        for s in SECTIONS {
            put_str(&mut raw, 4, s);
        }
        let id = ContentIdentity::parse(&raw).unwrap();
        id.validate().unwrap();
        let mut bad = raw.clone();
        bad[0] = 0x10; // field 2 on the wire: shifts the parse, must fail
        assert!(ContentIdentity::parse(&bad).is_err());

        let mut wrong = Vec::new();
        put_u64(&mut wrong, 1, 2);
        put_str(&mut wrong, 2, "sha256");
        put_bytes(&mut wrong, 3, &digest);
        for s in SECTIONS {
            put_str(&mut wrong, 4, s);
        }
        assert!(ContentIdentity::parse(&wrong).unwrap().validate().is_err());
    }

    #[test]
    fn duplicate_declaration_fields_are_rejected() {
        let mut raw = Vec::new();
        put_u64(&mut raw, 1, 1);
        put_u64(&mut raw, 1, 1);
        put_str(&mut raw, 2, "sha256");
        put_bytes(&mut raw, 3, &[0u8; 32]);
        assert!(ContentIdentity::parse(&raw).is_err());
    }

    fn declaration(version: u64, sections: &[&str]) -> Vec<u8> {
        let mut raw = Vec::new();
        put_u64(&mut raw, 1, version);
        put_str(&mut raw, 2, "sha256");
        put_bytes(&mut raw, 3, &[7u8; 32]);
        for s in sections {
            put_str(&mut raw, 4, s);
        }
        raw
    }

    #[test]
    fn v2_validation_uses_the_rank_set_sections() {
        let raw = declaration(VERSION_V2, &SECTIONS_V2);
        ContentIdentity::parse(&raw).unwrap().validate().unwrap();

        let old = declaration(VERSION_V2, &SECTIONS);
        assert!(ContentIdentity::parse(&old).unwrap().validate().is_err());

        let v1_new = declaration(VERSION, &SECTIONS_V2);
        assert!(ContentIdentity::parse(&v1_new).unwrap().validate().is_err());

        let v4 = declaration(4, &SECTIONS_V2);
        let err = ContentIdentity::parse(&v4).unwrap().validate().unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains('1') && msg.contains('2') && msg.contains('3'),
            "{msg}"
        );
    }

    fn item(section: &str, rank: u32, name: &str, digest: u8, offset: u64) -> ContentIdentityItem {
        ContentIdentityItem {
            section: section.to_string(),
            rank,
            name: name.to_string(),
            payload_id: vec![0xAA; 32],
            offset,
            nbytes: 4096,
            digest: [digest; 32],
            prefix: [0xBB; 32],
            suffix: [0xCC; 32],
        }
    }

    fn v21_declaration(items: &[ContentIdentityItem], digest: [u8; 32]) -> Vec<u8> {
        let mut raw = Vec::new();
        put_u64(&mut raw, 1, VERSION_V21);
        put_str(&mut raw, 2, "sha256");
        put_bytes(&mut raw, 3, &digest);
        for s in SECTIONS_V2 {
            put_str(&mut raw, 4, s);
        }
        for item in items {
            put_bytes(&mut raw, 5, &item.encode());
        }
        raw
    }

    #[test]
    fn v21_parses_its_item_table_and_keeps_the_v2_sections() {
        let raw = v21_declaration(&[item("storage", 0, "weights", 1, 0)], [9; 32]);
        let id = ContentIdentity::parse(&raw).unwrap();
        id.validate().unwrap();
        assert_eq!(id.version, VERSION_V21);
        assert_eq!(id.sections, SECTIONS_V2.to_vec());
        assert_eq!(id.items.len(), 1);
        assert_eq!(id.items[0].section, "storage");
        assert_eq!(id.items[0].rank, 0);
        assert_eq!(id.items[0].name, "weights");
        assert_eq!(id.items[0].digest, [1; 32]);

        // The asset record is package-scoped and carries the asset rank.
        let asset = v21_declaration(&[item("assets", ASSET_RANK, "tokenizer", 2, 0)], [9; 32]);
        let asset = ContentIdentity::parse(&asset).unwrap();
        asset.validate().unwrap();
        assert_eq!(asset.items[0].rank, ASSET_RANK);

        let wrong_rank = v21_declaration(&[item("assets", 0, "tokenizer", 2, 0)], [9; 32]);
        assert!(ContentIdentity::parse(&wrong_rank).is_err());
        let storage_asset_rank =
            v21_declaration(&[item("storage", ASSET_RANK, "weights", 2, 0)], [9; 32]);
        assert!(ContentIdentity::parse(&storage_asset_rank).is_err());
        let bad_section = v21_declaration(&[item("graphs", 0, "decode1", 2, 0)], [9; 32]);
        assert!(ContentIdentity::parse(&bad_section).is_err());
    }

    #[test]
    fn v21_refuses_an_item_table_out_of_canonical_order() {
        let first = item("storage", 0, "a", 1, 0);
        let second = item("storage", 0, "b", 1, 0);
        let ordered = v21_declaration(&[first.clone(), second.clone()], [9; 32]);
        ContentIdentity::parse(&ordered)
            .unwrap()
            .validate()
            .unwrap();
        let reversed = v21_declaration(&[second, first], [9; 32]);
        let err = ContentIdentity::parse(&reversed)
            .unwrap()
            .validate()
            .unwrap_err();
        assert!(err.to_string().contains("canonical order"), "{err}");
    }

    #[test]
    fn v1_digest_is_sensitive_to_every_section() {
        let base = content_id(
            b"p",
            vec![("g".to_string(), b"G".to_vec())],
            vec![("k".to_string(), b"K".to_vec())],
            vec![("a".to_string(), b"A".to_vec())],
            vec![("concurrency".to_string(), 8)],
        );
        let cases = [
            content_id(
                b"q",
                vec![("g".to_string(), b"G".to_vec())],
                vec![("k".to_string(), b"K".to_vec())],
                vec![("a".to_string(), b"A".to_vec())],
                vec![("concurrency".to_string(), 8)],
            ),
            content_id(
                b"p",
                vec![("g".to_string(), b"H".to_vec())],
                vec![("k".to_string(), b"K".to_vec())],
                vec![("a".to_string(), b"A".to_vec())],
                vec![("concurrency".to_string(), 8)],
            ),
            content_id(
                b"p",
                vec![("g".to_string(), b"G".to_vec())],
                vec![("k".to_string(), b"L".to_vec())],
                vec![("a".to_string(), b"A".to_vec())],
                vec![("concurrency".to_string(), 8)],
            ),
            content_id(
                b"p",
                vec![("g".to_string(), b"G".to_vec())],
                vec![("k".to_string(), b"K".to_vec())],
                vec![("a".to_string(), b"B".to_vec())],
                vec![("concurrency".to_string(), 8)],
            ),
            content_id(
                b"p",
                vec![("g".to_string(), b"G".to_vec())],
                vec![("k".to_string(), b"K".to_vec())],
                vec![("a".to_string(), b"A".to_vec())],
                vec![("concurrency".to_string(), 9)],
            ),
        ];
        for other in cases {
            assert_ne!(base, other, "a changed section must change the digest");
        }
    }

    #[test]
    fn v1_digest_is_pinned() {
        let got = content_id(
            b"plan-bytes",
            vec![("g".to_string(), b"G".to_vec())],
            vec![("k".to_string(), b"K".to_vec())],
            vec![("a".to_string(), b"x".to_vec())],
            vec![("concurrency".to_string(), 8)],
        );
        assert_eq!(
            hex::encode(got),
            "bfa4d222f11d60cceba4fed05a47146798cb78985fe545ceabbf3c2bae7e19ad"
        );
    }

    fn v2_sample() -> [u8; 32] {
        content_id_v2(
            b"plan-bytes",
            vec![
                ("r0".to_string(), b"alpha".to_vec()),
                ("r1".to_string(), b"beta".to_vec()),
            ],
            vec![("a".to_string(), b"x".to_vec())],
            vec![("concurrency".to_string(), 8)],
        )
    }

    #[test]
    fn v2_digest_is_pinned() {
        assert_eq!(
            hex::encode(v2_sample()),
            "0c220cc6810702edf0ed70debee48f282d26d7c239c3e06a7fef061e4f5fbdb2"
        );
    }

    #[test]
    fn v2_digest_is_sensitive_to_every_section() {
        let base = v2_sample();
        let plan = content_id_v2(
            b"plan-bytes2",
            vec![
                ("r0".to_string(), b"alpha".to_vec()),
                ("r1".to_string(), b"beta".to_vec()),
            ],
            vec![("a".to_string(), b"x".to_vec())],
            vec![("concurrency".to_string(), 8)],
        );
        let ranks = content_id_v2(
            b"plan-bytes",
            vec![
                ("r0".to_string(), b"alpha".to_vec()),
                ("r1".to_string(), b"gamma".to_vec()),
            ],
            vec![("a".to_string(), b"x".to_vec())],
            vec![("concurrency".to_string(), 8)],
        );
        let assets = content_id_v2(
            b"plan-bytes",
            vec![
                ("r0".to_string(), b"alpha".to_vec()),
                ("r1".to_string(), b"beta".to_vec()),
            ],
            vec![("a".to_string(), b"y".to_vec())],
            vec![("concurrency".to_string(), 8)],
        );
        let capacities = content_id_v2(
            b"plan-bytes",
            vec![
                ("r0".to_string(), b"alpha".to_vec()),
                ("r1".to_string(), b"beta".to_vec()),
            ],
            vec![("a".to_string(), b"x".to_vec())],
            vec![("concurrency".to_string(), 9)],
        );
        for other in [plan, ranks, assets, capacities] {
            assert_ne!(base, other);
        }
        // Ranking order is normalized, not part of the identity.
        let permuted = content_id_v2(
            b"plan-bytes",
            vec![
                ("r1".to_string(), b"beta".to_vec()),
                ("r0".to_string(), b"alpha".to_vec()),
            ],
            vec![("a".to_string(), b"x".to_vec())],
            vec![("concurrency".to_string(), 8)],
        );
        assert_eq!(base, permuted);
    }

    #[test]
    fn v2_duplicate_names_are_not_deduplicated() {
        let both = content_id_v2(
            b"p",
            vec![
                ("dup".to_string(), b"a".to_vec()),
                ("dup".to_string(), b"b".to_vec()),
            ],
            Vec::new(),
            Vec::new(),
        );
        assert_eq!(
            hex::encode(both),
            "71d682331d1fbd64f078080c34363882dc4040e863030ad4d173762cdc71187b"
        );
        let permuted = content_id_v2(
            b"p",
            vec![
                ("dup".to_string(), b"b".to_vec()),
                ("dup".to_string(), b"a".to_vec()),
            ],
            Vec::new(),
            Vec::new(),
        );
        assert_eq!(both, permuted);
        let single = content_id_v2(
            b"p",
            vec![("dup".to_string(), b"a".to_vec())],
            Vec::new(),
            Vec::new(),
        );
        assert_ne!(both, single);
    }

    fn rank_sample() -> [u8; 32] {
        rank_content_id_v2(
            0,
            0,
            "d0",
            [0u8; 32],
            vec![("g".to_string(), b"G".to_vec())],
            vec![("k".to_string(), b"K".to_vec())],
            vec![("s".to_string(), b"S".to_vec())],
        )
    }

    #[test]
    fn rank_digest_is_pinned() {
        assert_eq!(
            hex::encode(rank_sample()),
            "615b4e95a76563d9866cf86f3dd683f8dbf7a56bcad5cec88d520d159f260351"
        );
    }

    #[test]
    fn rank_digest_is_sensitive_to_world_rank_id_and_body() {
        let base = rank_sample();
        let world = rank_content_id_v2(
            1,
            0,
            "d0",
            [0u8; 32],
            vec![("g".to_string(), b"G".to_vec())],
            vec![("k".to_string(), b"K".to_vec())],
            vec![("s".to_string(), b"S".to_vec())],
        );
        let id = rank_content_id_v2(
            0,
            1,
            "d0",
            [0u8; 32],
            vec![("g".to_string(), b"G".to_vec())],
            vec![("k".to_string(), b"K".to_vec())],
            vec![("s".to_string(), b"S".to_vec())],
        );
        let mut body = [0u8; 32];
        body[0] = 1;
        let hashed = rank_content_id_v2(
            0,
            0,
            "d0",
            body,
            vec![("g".to_string(), b"G".to_vec())],
            vec![("k".to_string(), b"K".to_vec())],
            vec![("s".to_string(), b"S".to_vec())],
        );
        assert_eq!(
            hex::encode(world),
            "e35c9f04be1aeddabbf7795860a873c83615da50a0258df81b3c5c3e379494db"
        );
        assert_eq!(
            hex::encode(id),
            "089b49d52b1fc9bc03780a0f947fa2bec1897a4de8e5a28d4fd42b4039c4b9da"
        );
        assert_eq!(
            hex::encode(hashed),
            "b3b7efcf8aedc9d86677147d75816666d003095cce892e5bad7f44d1fdbcb59d"
        );
        assert_ne!(base, world);
        assert_ne!(base, id);
        assert_ne!(base, hashed);
    }

    #[test]
    fn rank_digest_is_sensitive_to_deployment_items() {
        let base = rank_sample();
        let deployment = rank_content_id_v2(
            0,
            0,
            "d1",
            [0u8; 32],
            vec![("g".to_string(), b"G".to_vec())],
            vec![("k".to_string(), b"K".to_vec())],
            vec![("s".to_string(), b"S".to_vec())],
        );
        let graph = rank_content_id_v2(
            0,
            0,
            "d0",
            [0u8; 32],
            vec![("g".to_string(), b"H".to_vec())],
            vec![("k".to_string(), b"K".to_vec())],
            vec![("s".to_string(), b"S".to_vec())],
        );
        let kernel = rank_content_id_v2(
            0,
            0,
            "d0",
            [0u8; 32],
            vec![("g".to_string(), b"G".to_vec())],
            vec![("k".to_string(), b"L".to_vec())],
            vec![("s".to_string(), b"S".to_vec())],
        );
        let storage_name = rank_content_id_v2(
            0,
            0,
            "d0",
            [0u8; 32],
            vec![("g".to_string(), b"G".to_vec())],
            vec![("k".to_string(), b"K".to_vec())],
            vec![("t".to_string(), b"S".to_vec())],
        );
        let storage_bytes = rank_content_id_v2(
            0,
            0,
            "d0",
            [0u8; 32],
            vec![("g".to_string(), b"G".to_vec())],
            vec![("k".to_string(), b"K".to_vec())],
            vec![("s".to_string(), b"T".to_vec())],
        );
        assert_eq!(
            hex::encode(deployment),
            "c9c5356401a880c75223bd3b181692976ccff70d6a572bf53eea8bece6bb289b"
        );
        assert_eq!(
            hex::encode(graph),
            "470d5f239757bc93369dd06cb6187af5422469f99916cb1a16a9716d511f5a7a"
        );
        assert_eq!(
            hex::encode(kernel),
            "43aa93b0acfa11283661b922f018df08f469345f93c97340ba87d7ef3280cad6"
        );
        assert_eq!(
            hex::encode(storage_name),
            "af042d400b5de42bf70a40d8d2709f396544497d7dc1a3b418526afd4d02b645"
        );
        assert_eq!(
            hex::encode(storage_bytes),
            "80516087838f01c597463fbe9c97560ee8bfc1b278c68a051897d69e1f0bcefd"
        );
        for other in [deployment, graph, kernel, storage_name, storage_bytes] {
            assert_ne!(base, other);
        }
    }

    #[test]
    fn content_id_borrowed_matches_owned_across_unsorted_and_duplicate_names() {
        let plan = b"canonical-plan-bytes";
        let graphs = vec![
            ("z_graph".to_string(), b"g2".to_vec()),
            ("a_graph".to_string(), b"g_b".to_vec()),
            ("a_graph".to_string(), b"g_a".to_vec()),
        ];
        let kernels = vec![
            ("k1".to_string(), b"bin1".to_vec()),
            ("k0".to_string(), b"bin0".to_vec()),
        ];
        let assets = vec![("tok".to_string(), b"vocab".to_vec())];
        let caps = vec![
            ("vocab".to_string(), 129280),
            ("concurrency".to_string(), 32),
            ("concurrency".to_string(), 16),
        ];

        let g_ref: Vec<(&str, &[u8])> = graphs
            .iter()
            .map(|(n, b)| (n.as_str(), b.as_slice()))
            .collect();
        let k_ref: Vec<(&str, &[u8])> = kernels
            .iter()
            .map(|(n, b)| (n.as_str(), b.as_slice()))
            .collect();
        let a_ref: Vec<(&str, &[u8])> = assets
            .iter()
            .map(|(n, b)| (n.as_str(), b.as_slice()))
            .collect();
        let c_ref: Vec<(&str, u64)> = caps.iter().map(|(n, v)| (n.as_str(), *v)).collect();

        assert_eq!(
            content_id_borrowed(plan, &g_ref, &k_ref, &a_ref, &c_ref),
            content_id(plan, graphs, kernels, assets, caps)
        );
        assert_eq!(
            content_id_borrowed(&[], &[], &[], &[], &[]),
            content_id(&[], Vec::new(), Vec::new(), Vec::new(), Vec::new())
        );
    }

    #[test]
    fn parallel_recompute_v4_and_v6_match_digest_and_preserve_error_precedence() {
        use crate::pb::put_msg;
        use ed25519_dalek::{Signer, SigningKey};

        let make_container = |payload: &[u8], manifest: &[u8]| -> Vec<u8> {
            let header = serde_json::json!({
                "__metadata__": {"format": "flare"},
                "flare.payload": {
                    "dtype": "U8",
                    "shape": [payload.len()],
                    "data_offsets": [0, payload.len()],
                },
                "flare.metadata": {
                    "dtype": "U8",
                    "shape": [manifest.len()],
                    "data_offsets": [payload.len(), payload.len() + manifest.len()],
                },
            });
            let header = serde_json::to_vec(&header).unwrap();
            let mut bytes = Vec::with_capacity(8 + header.len() + payload.len() + manifest.len());
            bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
            bytes.extend_from_slice(&header);
            bytes.extend_from_slice(payload);
            bytes.extend_from_slice(manifest);
            bytes
        };

        let dir = std::env::temp_dir().join(format!(
            "ember-content-par-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        // --- Format-4: >= 64 KiB payload so the parallel path runs ---
        let pk = [0x42u8; 32];
        let hash_a = [0x11u8; 32];
        let hash_b = [0x22u8; 32];
        let ns = "test.v4";
        let mut payload4 = Vec::new();
        let mut bundle4 = Vec::new();
        put_bytes(&mut bundle4, 1, b"\x0c\x00");
        put_msg(&mut bundle4, 8, &[]);
        let mut exec4 = Vec::new();
        put_u64(&mut exec4, 1, 8);
        put_msg(&mut bundle4, 7, &exec4);
        let mut table3 = Vec::new();
        let mut expected_graphs4 = Vec::new();
        let mut expected_kernels4 = Vec::new();
        let mut graph_offs4 = Vec::new();
        let mut mod_offs4 = Vec::new();

        for i in 0..8usize {
            let pt = vec![(i as u8).wrapping_mul(17).wrapping_add(1); 8 << 10];
            let off = payload4.len() as u64;
            graph_offs4.push(off);
            let key = crate::crypto::derive_resource_key(&pk, &hash_a, ns, off);
            let ct = crate::crypto::encrypt_resource(&pt, &key, &hash_a, off).unwrap();
            let sha = crate::crypto::sha256(&ct);
            payload4.extend_from_slice(&ct);
            let fname = format!("graph-{i:02}.bin");
            let gname = format!("g{i:02}");
            expected_graphs4.push((gname.clone(), pt));
            let mut span = Vec::new();
            put_u64(&mut span, 1, off);
            put_u64(&mut span, 2, ct.len() as u64);
            let mut frow = Vec::new();
            put_str(&mut frow, 1, &fname);
            put_msg(&mut frow, 2, &span);
            put_msg(&mut bundle4, 9, &frow);
            let mut grow = Vec::new();
            put_str(&mut grow, 1, &gname);
            put_str(&mut grow, 3, &fname);
            put_msg(&mut bundle4, 5, &grow);
            let mut hrow = Vec::new();
            put_u64(&mut hrow, 1, off);
            put_u64(&mut hrow, 2, ct.len() as u64);
            put_u64(&mut hrow, 3, (8 << 10) as u64);
            put_bytes(&mut hrow, 4, &sha);
            put_msg(&mut table3, 1, &hrow);
        }
        for i in 0..8usize {
            let pt = vec![(i as u8).wrapping_mul(31).wrapping_add(5); 8 << 10];
            let off = payload4.len() as u64;
            mod_offs4.push(off);
            let key = crate::crypto::derive_resource_key(&pk, &hash_a, ns, off);
            let ct = crate::crypto::encrypt_resource(&pt, &key, &hash_a, off).unwrap();
            let sha = crate::crypto::sha256(&ct);
            payload4.extend_from_slice(&ct);
            let fname = format!("mod-{i:02}.cubin");
            let mname = format!("m{i:02}");
            expected_kernels4.push((mname.clone(), pt));
            let mut span = Vec::new();
            put_u64(&mut span, 1, off);
            put_u64(&mut span, 2, ct.len() as u64);
            let mut frow = Vec::new();
            put_str(&mut frow, 1, &fname);
            put_msg(&mut frow, 2, &span);
            put_msg(&mut bundle4, 9, &frow);
            let mut mrow = Vec::new();
            put_str(&mut mrow, 1, &mname);
            put_str(&mut mrow, 2, &fname);
            put_msg(&mut bundle4, 3, &mrow);
            let mut hrow = Vec::new();
            put_u64(&mut hrow, 1, off);
            put_u64(&mut hrow, 2, ct.len() as u64);
            put_u64(&mut hrow, 3, (8 << 10) as u64);
            put_bytes(&mut hrow, 4, &sha);
            put_msg(&mut table3, 1, &hrow);
        }
        let mut info4 = Vec::new();
        put_u64(&mut info4, 1, 1);
        let mut sec2 = Vec::new();
        let mut expected_assets4 = Vec::new();
        let mut asset_offs4 = Vec::new();
        for (i, aname) in ["tokenizer", "chat_template"].iter().enumerate() {
            let abytes = vec![(i as u8).wrapping_add(0x33); 16 << 10];
            let off = payload4.len() as u64;
            asset_offs4.push(off);
            let sha = crate::crypto::sha256(&abytes);
            payload4.extend_from_slice(&abytes);
            expected_assets4.push(((*aname).to_string(), abytes));
            let mut span = Vec::new();
            put_u64(&mut span, 1, off);
            put_u64(&mut span, 2, (16 << 10) as u64);
            let mut arow = Vec::new();
            put_str(&mut arow, 1, aname);
            put_msg(&mut arow, 2, &span);
            put_str(&mut arow, 3, &hex::encode(sha));
            put_msg(&mut info4, 5, &arow);
            let mut s2row = Vec::new();
            put_u64(&mut s2row, 1, off);
            put_u64(&mut s2row, 2, (16 << 10) as u64);
            put_u64(&mut s2row, 3, (16 << 10) as u64);
            put_bytes(&mut s2row, 4, &sha);
            put_msg(&mut sec2, 1, &s2row);
        }
        let mut pbufs = Vec::new();
        put_u64(&mut pbufs, 1, 16);
        let mut plan4 = Vec::new();
        put_u64(&mut plan4, 1, 1);
        put_u64(&mut plan4, 2, 32000);
        put_msg(&mut plan4, 5, &pbufs);
        let mut base4 = Vec::new();
        put_str(&mut base4, 1, "test/v4");
        put_msg(&mut base4, 3, &plan4);
        put_u64(&mut base4, 4, 4096);
        put_u64(&mut base4, 5, 512);
        put_msg(&mut info4, 10, &base4);

        let mut sec1 = Vec::new();
        put_msg(&mut sec1, 1, &info4);
        put_str(&mut sec1, 2, ns);
        let mut sec4 = Vec::new();
        put_msg(&mut sec4, 2, &bundle4);
        put_msg(&mut sec4, 3, &table3);
        let mut man4_raw = Vec::new();
        put_u64(&mut man4_raw, 1, 4);
        put_bytes(&mut man4_raw, 2, &hash_a);
        put_bytes(&mut man4_raw, 3, &hash_b);
        for (id, body) in [(1u64, &sec1), (2, &sec2), (3, &vec![]), (4, &sec4)] {
            let mut rec = Vec::new();
            put_u64(&mut rec, 1, id);
            put_bytes(&mut rec, 2, body);
            put_msg(&mut man4_raw, 4, &rec);
        }
        let caps4 = capacity_items(0, 4096, 16, 512, 32000);
        let expected_plan4 = canonical_plan_bytes(&plan4).unwrap();
        let expected_v4 = content_id(
            &expected_plan4,
            expected_graphs4,
            expected_kernels4,
            expected_assets4,
            caps4,
        );

        let p4_ok = dir.join("v4-ok.safetensors");
        std::fs::write(&p4_ok, make_container(&payload4, &man4_raw)).unwrap();
        let mut pkg4 = Package::open(&p4_ok).unwrap();
        let raw4 = pkg4.manifest_raw.clone();
        let man4 = Manifest::parse(&raw4).unwrap();
        assert_eq!(recompute_v4(&mut pkg4, &man4, &pk).unwrap().0, expected_v4);

        // Corrupt both graph 1 and module 5: lowest-index graph 1 error must win.
        let mut bad_p4 = payload4.clone();
        bad_p4[graph_offs4[1] as usize] ^= 0xff;
        bad_p4[mod_offs4[5] as usize] ^= 0xff;
        let p4_bad = dir.join("v4-bad-both.safetensors");
        std::fs::write(&p4_bad, make_container(&bad_p4, &man4_raw)).unwrap();
        let mut pkg4_bad = Package::open(&p4_bad).unwrap();
        let err = recompute_v4(&mut pkg4_bad, &man4, &pk)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("graph g01"),
            "expected graph g01 error, got {err}"
        );

        // Corrupt only asset 0: asset digest mismatch must surface cleanly.
        let mut bad_a4 = payload4;
        bad_a4[asset_offs4[0] as usize] ^= 0xff;
        let p4_bad_a = dir.join("v4-bad-asset.safetensors");
        std::fs::write(&p4_bad_a, make_container(&bad_a4, &man4_raw)).unwrap();
        let mut pkg4_bad_a = Package::open(&p4_bad_a).unwrap();
        let err = recompute_v4(&mut pkg4_bad_a, &man4, &pk)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("asset tokenizer digest mismatch"),
            "expected asset mismatch, got {err}"
        );

        // --- Format-6: 2 ranks, >= 64 KiB payload so the parallel path runs ---
        let signing = SigningKey::from_bytes(&[7u8; 32]);
        let package_id = [0x42u8; 32];
        let signer = crate::crypto::sha256(&signing.verifying_key().to_bytes());
        let signed = |kind: u32, body: &[u8]| -> Vec<u8> {
            let mut g = Vec::new();
            put_u64(&mut g, 1, kind as u64);
            put_bytes(&mut g, 2, body);
            let msg = crate::crypto::signature_message_v6(&package_id, &signer, kind as u64, body);
            let sig = signing.sign(&msg);
            put_bytes(&mut g, 3, sig.to_bytes().as_ref());
            g
        };
        let mut payload6 = vec![0x5au8; 8192];
        let mut rank_groups = Vec::new();
        let mut expected_graphs6 = Vec::new();
        let mut expected_kernels6 = Vec::new();
        let mut r0_g1_off = 0u64;
        let mut r1_m2_off = 0u64;
        for rank in 0..2usize {
            let mut bundle = Vec::new();
            put_bytes(&mut bundle, 1, b"\x0c\x00");
            put_msg(&mut bundle, 8, &[]);
            let mut exec = Vec::new();
            put_u64(&mut exec, 1, 4);
            put_msg(&mut bundle, 7, &exec);
            let mut exes = Vec::new();
            for i in 0..4usize {
                let mut pt = vec![0u8; 16 << 10];
                for (j, b) in pt.iter_mut().enumerate() {
                    *b = ((rank * 131 + i * 23 + (j >> 2)) & 0xff) as u8;
                }
                let comp = zstd::bulk::compress(&pt, 1).unwrap();
                let off = payload6.len() as u64;
                if rank == 0 && i == 1 {
                    r0_g1_off = off;
                }
                let digest = crate::crypto::sha256(&comp);
                payload6.extend_from_slice(&comp);
                let fname = format!("g-r{rank}-{i}.bin");
                let gname = format!("g-r{rank}-{i}");
                expected_graphs6.push((gname.clone(), pt));
                let mut span = Vec::new();
                put_u64(&mut span, 1, off);
                put_u64(&mut span, 2, comp.len() as u64);
                let mut frow = Vec::new();
                put_str(&mut frow, 1, &fname);
                put_msg(&mut frow, 2, &span);
                put_msg(&mut bundle, 9, &frow);
                let mut grow = Vec::new();
                put_str(&mut grow, 1, &gname);
                put_str(&mut grow, 3, &fname);
                put_msg(&mut bundle, 5, &grow);
                let mut rrow = Vec::new();
                put_u64(&mut rrow, 1, off);
                put_u64(&mut rrow, 2, comp.len() as u64);
                put_u64(&mut rrow, 3, (16 << 10) as u64);
                put_bytes(&mut rrow, 4, &digest);
                put_msg(&mut exes, 1, &rrow);
            }
            for i in 0..4usize {
                let mut pt = vec![0u8; 16 << 10];
                for (j, b) in pt.iter_mut().enumerate() {
                    *b = ((rank * 79 + i * 41 + (j >> 2)) & 0xff) as u8;
                }
                let comp = zstd::bulk::compress(&pt, 1).unwrap();
                let off = payload6.len() as u64;
                if rank == 1 && i == 2 {
                    r1_m2_off = off;
                }
                let digest = crate::crypto::sha256(&comp);
                payload6.extend_from_slice(&comp);
                let fname = format!("m-r{rank}-{i}.cubin");
                let mname = format!("m-r{rank}-{i}");
                expected_kernels6.push((mname.clone(), pt));
                let mut span = Vec::new();
                put_u64(&mut span, 1, off);
                put_u64(&mut span, 2, comp.len() as u64);
                let mut frow = Vec::new();
                put_str(&mut frow, 1, &fname);
                put_msg(&mut frow, 2, &span);
                put_msg(&mut bundle, 9, &frow);
                let mut mrow = Vec::new();
                put_str(&mut mrow, 1, &mname);
                put_str(&mut mrow, 2, &fname);
                put_msg(&mut bundle, 3, &mrow);
                let mut rrow = Vec::new();
                put_u64(&mut rrow, 1, off);
                put_u64(&mut rrow, 2, comp.len() as u64);
                put_u64(&mut rrow, 3, (16 << 10) as u64);
                put_bytes(&mut rrow, 4, &digest);
                put_msg(&mut exes, 1, &rrow);
            }
            let w_off = (rank * 4096) as u64;
            let mut sdata = Vec::new();
            put_u64(&mut sdata, 1, 4096);
            put_bytes(
                &mut sdata,
                2,
                &crate::crypto::sha256(&payload6[w_off as usize..w_off as usize + 4096]),
            );
            put_u64(&mut sdata, 3, w_off);
            let mut rbody = Vec::new();
            if rank != 0 {
                put_u64(&mut rbody, 1, rank as u64);
            }
            put_msg(&mut rbody, 2, &bundle);
            put_msg(&mut rbody, 3, &exes);
            put_msg(&mut rbody, 4, &[]);
            put_msg(&mut rbody, 5, &sdata);
            rank_groups.push(signed(4, &rbody));
        }

        let mut index6 = Vec::new();
        put_u64(&mut index6, 1, 4);
        let mut support6 = Vec::new();
        let mut expected_assets6 = Vec::new();
        for (i, aname) in ["tokenizer", "chat_template"].iter().enumerate() {
            let abytes = vec![(i as u8).wrapping_add(0x77); 32 << 10];
            let off = payload6.len() as u64;
            let sha = crate::crypto::sha256(&abytes);
            payload6.extend_from_slice(&abytes);
            expected_assets6.push(((*aname).to_string(), abytes));
            let mut span = Vec::new();
            put_u64(&mut span, 1, off);
            put_u64(&mut span, 2, (32 << 10) as u64);
            let mut arow = Vec::new();
            put_str(&mut arow, 1, aname);
            put_msg(&mut arow, 2, &span);
            put_str(&mut arow, 3, &hex::encode(sha));
            put_msg(&mut index6, 5, &arow);
            let mut rrow = Vec::new();
            put_u64(&mut rrow, 1, off);
            put_u64(&mut rrow, 2, (32 << 10) as u64);
            put_u64(&mut rrow, 3, (32 << 10) as u64);
            put_bytes(&mut rrow, 4, &sha);
            put_msg(&mut support6, 1, &rrow);
        }
        let mut mc6 = Vec::new();
        put_u64(&mut mc6, 1, 2);
        put_u64(&mut mc6, 2, 32000);
        put_msg(&mut mc6, 5, &pbufs);
        let mut contract6 = Vec::new();
        put_str(&mut contract6, 1, "test/v6");
        put_str(&mut contract6, 2, "identity");
        put_msg(&mut contract6, 3, &mc6);
        put_u64(&mut contract6, 4, 4096);
        put_u64(&mut contract6, 5, 512);
        put_msg(&mut index6, 10, &contract6);

        let mut shared_data6 = Vec::new();
        put_u64(&mut shared_data6, 1, 0);
        put_bytes(&mut shared_data6, 2, &crate::crypto::sha256(&[]));
        put_u64(&mut shared_data6, 3, 0);

        let mut meta6 = Vec::new();
        put_msg(&mut meta6, 1, &index6);
        put_str(&mut meta6, 2, "local-development");
        put_str(&mut meta6, 3, "local-development");
        put_bytes(&mut meta6, 4, &crate::crypto::sha256(&support6));
        put_bytes(&mut meta6, 4, &crate::crypto::sha256(&shared_data6));
        put_u64(&mut meta6, 5, 1);
        put_u64(&mut meta6, 6, 2);

        let mut env6 = Vec::new();
        put_u64(&mut env6, 1, crate::format6::VERSION);
        put_bytes(&mut env6, 2, &package_id);
        put_bytes(&mut env6, 3, &signer);
        put_msg(&mut env6, 4, &signed(1, &meta6));
        put_msg(&mut env6, 4, &signed(2, &support6));
        put_msg(&mut env6, 4, &signed(3, &shared_data6));
        for rg in &rank_groups {
            put_msg(&mut env6, 5, rg);
        }

        let caps6 = capacity_items(0, 4096, 16, 512, 32000);
        let expected_plan6 = canonical_plan_bytes(&mc6).unwrap();
        let expected_v6 = content_id(
            &expected_plan6,
            expected_graphs6,
            expected_kernels6,
            expected_assets6,
            caps6,
        );

        let p6_ok = dir.join("v6-ok.safetensors");
        std::fs::write(&p6_ok, make_container(&payload6, &env6)).unwrap();
        let mut pkg6 = Package::open(&p6_ok).unwrap();
        let raw6 = pkg6.manifest_raw.clone();
        let meta = Metadata::parse(&raw6, pkg6.payload_len().unwrap()).unwrap();
        let f6 = meta.as_format6().unwrap();
        assert_eq!(recompute_v6(&mut pkg6, &meta, f6).unwrap().0, expected_v6);

        // Corrupt both rank-0 graph 1 and rank-1 module 2: lowest-index rank-0
        // graph 1 offset error must win deterministically.
        let mut bad_p6 = payload6;
        bad_p6[r0_g1_off as usize] ^= 0xff;
        bad_p6[r1_m2_off as usize] ^= 0xff;
        let p6_bad = dir.join("v6-bad-both.safetensors");
        std::fs::write(&p6_bad, make_container(&bad_p6, &env6)).unwrap();
        let mut pkg6_bad = Package::open(&p6_bad).unwrap();
        let err = recompute_v6(&mut pkg6_bad, &meta, f6)
            .unwrap_err()
            .to_string();
        let want_off = format!("+{r0_g1_off:#x}");
        assert!(
            err.contains(&want_off),
            "expected rank-0 graph 1 offset {want_off}, got {err}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
