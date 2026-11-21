//! `content_id` v1: an additive identity over the package's actual content.
//!
//! The legacy `package_id` hashes the plan, not the bytes shipped beside it.
//! `content_id` hashes the prepared plan, every graph and cubin **plaintext**,
//! every named asset and five declared capacities, under one versioned domain
//! separator. Packager writes the declaration into signed data:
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
//! refused by the cross-format tests against the packager producer.

use crate::manifest::{Directory, Manifest};
use crate::payload::{Metadata, Package};
use crate::pb::{fields, Field, Msg, Val};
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
    let mut out = Vec::with_capacity(DERIVED_ITEM_DOMAIN.len() + 8 + kind.len() + fields.len() * 8);
    out.extend_from_slice(DERIVED_ITEM_DOMAIN);
    out.extend_from_slice(&(kind.len() as u64).to_le_bytes());
    out.extend_from_slice(kind.as_bytes());
    for field in fields {
        out.extend_from_slice(&(field.len() as u64).to_le_bytes());
        out.extend_from_slice(field);
    }
    out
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
        let msg = Msg::new(bytes);
        let section = msg.str_or(1, "")?;
        if !DIGEST_SECTIONS.contains(&section.as_str()) {
            return Err(Error::Manifest(format!(
                "content identity item section {section:?} is not a digest section"
            )));
        }
        let rank = msg.u64_or(2, 0)?;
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
        let name = msg.str_or(3, "")?;
        let payload_id = msg
            .bytes(4)?
            .ok_or_else(|| Error::Manifest("content identity item has no payload id".into()))?
            .to_vec();
        if payload_id.len() != 32 {
            return Err(Error::Manifest(format!(
                "content identity item payload id is {} bytes, expected 32",
                payload_id.len()
            )));
        }
        let fixed = |number: u32, what: &str| -> Result<[u8; 32]> {
            let bytes = msg
                .bytes(number)?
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
            offset: msg.u64_or(5, 0)?,
            nbytes: msg.u64_or(6, 0)?,
            digest: fixed(7, "digest")?,
            prefix: fixed(8, "prefix witness")?,
            suffix: fixed(9, "suffix witness")?,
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
        let msg = Msg::new(bytes);
        for number in [1u32, 2, 3] {
            let count = msg.fields()?.iter().filter(|f| f.num == number).count();
            if count > 1 {
                return Err(Error::Manifest(format!(
                    "content identity field {number} occurs {count} times"
                )));
            }
        }
        let version = msg.u64_or(1, 0)?;
        let algorithm = msg.str_or(2, "")?;
        let digest = msg
            .bytes(3)?
            .ok_or_else(|| Error::Manifest("content identity has no digest".into()))?;
        if digest.len() != 32 {
            return Err(Error::Manifest(format!(
                "content identity digest is {} bytes, expected 32",
                digest.len()
            )));
        }
        let mut sections = Vec::new();
        for v in msg.all(4)? {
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
            for value in msg.all(5)? {
                let Val::Bytes(bytes) = value else {
                    return Err(Error::Manifest(
                        "content identity item is not a message".into(),
                    ));
                };
                items.push(ContentIdentityItem::parse(bytes)?);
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
        let declared: Vec<&str> = self.sections.iter().map(String::as_str).collect();
        if declared != expected {
            return Err(Error::Manifest(format!(
                "content identity sections {declared:?} do not match {expected:?}"
            )));
        }
        if self.version == VERSION_V21 {
            let mut previous: Option<(u8, u32, Vec<u8>, [u8; 32])> = None;
            for item in &self.items {
                let key = item.order_key();
                if let Some((section, rank, name, digest)) = &previous {
                    if (key.0, key.1, key.2, key.3) < (*section, *rank, name.as_slice(), *digest) {
                        return Err(Error::Manifest(
                            "content identity item table is not in canonical order".into(),
                        ));
                    }
                }
                previous = Some((key.0, key.1, key.2.to_vec(), key.3));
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
/// Packager's format-4 plan authors field 1 = 1 and its format-6 exporter
/// rewrites the same plan to 2. The content identity deliberately hashes the
/// normalized form so both exports of one model are identical. Every other
/// field, including fields this reader does not understand, is emitted in its
/// stored order with its original wire type.
pub fn canonical_plan_bytes(raw: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut saw_version = false;
    for f in fields(raw)? {
        if f.num == 1 {
            if !saw_version {
                crate::pb::put_tag(&mut out, 1, 0);
                crate::pb::put_varint(&mut out, 1);
                saw_version = true;
            }
            continue;
        }
        put_field(&mut out, &f);
    }
    if !saw_version {
        crate::pb::put_tag(&mut out, 1, 0);
        crate::pb::put_varint(&mut out, 1);
    }
    Ok(out)
}

fn put_field(out: &mut Vec<u8>, f: &Field<'_>) {
    crate::pb::put_tag(out, f.num, f.wire);
    match f.value {
        Val::Varint(v) => crate::pb::put_varint(out, v),
        Val::Fixed64(v) => out.extend_from_slice(&v.to_le_bytes()),
        Val::Fixed32(v) => out.extend_from_slice(&v.to_le_bytes()),
        Val::Bytes(b) => {
            crate::pb::put_varint(out, b.len() as u64);
            out.extend_from_slice(b);
        }
    }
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
    graphs.sort_by(|a, b| {
        a.0.as_bytes()
            .cmp(b.0.as_bytes())
            .then_with(|| a.1.cmp(&b.1))
    });
    kernels.sort_by(|a, b| {
        a.0.as_bytes()
            .cmp(b.0.as_bytes())
            .then_with(|| a.1.cmp(&b.1))
    });
    assets.sort_by(|a, b| {
        a.0.as_bytes()
            .cmp(b.0.as_bytes())
            .then_with(|| a.1.cmp(&b.1))
    });
    capacities.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut hasher = Sha256::new();
    hasher.update(DOMAIN);
    put_section(&mut hasher, "plan", &[("plan".to_string(), plan.to_vec())]);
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
    let mut rank_items = vec![
        ("body".to_string(), rank_body_sha256.to_vec()),
        ("deployment".to_string(), deployment_id.as_bytes().to_vec()),
        ("id".to_string(), (rank as u64).to_le_bytes().to_vec()),
        ("world".to_string(), (world as u64).to_le_bytes().to_vec()),
    ];
    sort_items(&mut rank_items);
    sort_items(&mut graphs);
    sort_items(&mut kernels);
    sort_items(&mut storage);

    let mut hasher = Sha256::new();
    hasher.update(RANK_DOMAIN_V2);
    put_section(&mut hasher, "rank", &rank_items);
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
    put_section(&mut hasher, "plan", &[("plan".to_string(), plan.to_vec())]);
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
///   envelopes define;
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

    let mut graphs = Vec::with_capacity(dir.graphs.len());
    for graph in &dir.graphs {
        let file = dir.file(&graph.file).ok_or_else(|| {
            Error::Manifest(format!(
                "graph {} names missing file {}",
                graph.name, graph.file
            ))
        })?;
        let row = dir
            .table3
            .iter()
            .find(|r| r.offset == file.offset)
            .ok_or_else(|| {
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
        let file = dir.file(&module.cubin).ok_or_else(|| {
            Error::Manifest(format!(
                "module {} names missing file {}",
                module.name, module.cubin
            ))
        })?;
        let row = dir
            .table3
            .iter()
            .find(|r| r.offset == file.offset)
            .ok_or_else(|| {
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
        for graph in &dir.graphs {
            let file = dir.file(&graph.file).ok_or_else(|| {
                Error::Manifest(format!(
                    "rank {} graph {} names missing file {}",
                    rank.rank, graph.name, graph.file
                ))
            })?;
            let bytes = pkg.read_resource(metadata, file.offset, file.size)?;
            graphs.push((graph.name.clone(), bytes));
        }
        for module in &dir.modules {
            let file = dir.file(&module.cubin).ok_or_else(|| {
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

    let mut graphs = Vec::with_capacity(dir.graphs.len());
    for graph in &dir.graphs {
        let file = dir.file(&graph.file).ok_or_else(|| {
            Error::Manifest(format!(
                "graph {} names missing file {}",
                graph.name, graph.file
            ))
        })?;
        let row = dir
            .table3
            .iter()
            .find(|r| r.offset == file.offset)
            .ok_or_else(|| {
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
        let file = dir.file(&module.cubin).ok_or_else(|| {
            Error::Manifest(format!(
                "module {} names missing file {}",
                module.name, module.cubin
            ))
        })?;
        let row = dir
            .table3
            .iter()
            .find(|r| r.offset == file.offset)
            .ok_or_else(|| {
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
        for graph in &dir.graphs {
            let file = dir.file(&graph.file).ok_or_else(|| {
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
            let file = dir.file(&module.cubin).ok_or_else(|| {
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
    use crate::pb::{put_bytes, put_str, put_u64};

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
    fn the_empty_vector_matches_packager() {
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
}
