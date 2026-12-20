//! The Flare manifest (`flare.metadata`): a version-4 protobuf with four
//! signed sections.
//!
//! ```text
//! Manifest { u32 version=1; bytes hash_a=2; bytes hash_b=3;
//!            Section sections=4 (ids 1..3); Section section4=5 (payload dir) }
//! Section  { u32 id=1; bytes payload=2; bytes signature=3 }
//! ```
//!
//! `hash_a` is the package id, `hash_b` is SHA-256 of the publisher's Ed25519
//! public key (a fingerprint, not the key — see `crypto.rs`).

use self::schema::*;
use crate::pb::{Msg, Val};
use crate::wire::{Field, Message, Schema};
use crate::{Error, Result};
use serde::Serialize;
use std::collections::HashSet;

#[derive(Debug, Clone)]
pub struct Section<'a> {
    pub id: u64,
    /// Rank index for a directory record that carries one (section 5 field 3 as
    /// a varint; rank 0 omits it). A tp4 package repeats the directory once per
    /// rank, so the records themselves are the rank count.
    pub rank: Option<u64>,
    pub payload: &'a [u8],
    pub signature: Option<[u8; 64]>,
}

#[derive(Debug, Clone)]
pub struct Manifest<'a> {
    pub raw: &'a [u8],
    pub version: u64,
    pub hash_a: [u8; 32],
    pub hash_b: [u8; 32],
    pub sections: Vec<Section<'a>>,
}

fn fixed32<const N: usize>(v: &[u8]) -> Result<[u8; N]> {
    if v.len() != N {
        return Err(Error::Manifest(format!(
            "expected {N} bytes, got {}",
            v.len()
        )));
    }
    Ok(v.try_into().unwrap())
}

impl<'a> Manifest<'a> {
    pub fn parse(raw: &'a [u8]) -> Result<Self> {
        let top = Message::decode(raw, &MANIFEST)?;
        let version = top.u64(1);
        let hash_a = fixed32::<32>(top.bytes(2).unwrap_or(&[]))?;
        let hash_b = fixed32::<32>(top.bytes(3).unwrap_or(&[]))?;
        let mut sections = Vec::new();
        let mut dir_ordinal = 0usize;
        for f in top.all_fields() {
            if f.num != 4 && f.num != 5 {
                continue;
            }
            let Val::Bytes(body) = f.value else { continue };
            let m = Message::decode(body, &SECTION)?;
            let sig = match m.bytes(3) {
                Some(b) if b.len() == 64 => Some(<[u8; 64]>::try_from(b).unwrap()),
                _ => None,
            };
            let payload = m.bytes(2).unwrap_or(&[]);
            let id = m.u64(1);
            // A tensor-parallel package repeats the directory once per rank; the
            // rank index is field 1 *inside* the payload. Only directory records
            // are probed. Omission means rank 0; when present, the field must be
            // exactly one varint — a different wire type or a repetition is
            // refused here at parse time (fail closed). A payload that is not a
            // well-formed message at all still yields `None` here and is refused
            // by `Directory::parse` downstream.
            let rank = if id == 4 {
                dir_ordinal += 1;
                let mut first_f1: Option<crate::pb::Field<'_>> = None;
                let mut second_f1: Option<crate::pb::Field<'_>> = None;
                let mut valid = true;
                for field in crate::pb::iter_fields(payload) {
                    let Ok(field) = field else {
                        valid = false;
                        break;
                    };
                    if field.num == 1 {
                        if first_f1.is_none() {
                            first_f1 = Some(field);
                        } else if second_f1.is_none() {
                            second_f1 = Some(field);
                        }
                    }
                }
                if !valid {
                    None
                } else {
                    match (first_f1, second_f1) {
                        (Some(f), None) => match f.value {
                            Val::Varint(v) => Some(v),
                            _ => {
                                return Err(Error::Manifest(format!(
                                    "directory record {dir_ordinal} carries rank field 1 as wire type {}, not a varint",
                                    f.wire
                                )))
                            }
                        },
                        (Some(a), Some(b)) => {
                            return Err(Error::Manifest(format!(
                                "directory record {dir_ordinal} repeats rank field 1 ({} then {}); the rank field may appear at most once",
                                wire_name(a.wire),
                                wire_name(b.wire)
                            )))
                        }
                        (None, _) => None,
                    }
                }
            } else {
                None
            };
            sections.push(Section {
                id,
                rank,
                payload,
                signature: sig,
            });
        }
        if sections.len() < 4 {
            return Err(Error::Manifest(format!(
                "expected 4 sections, found {}",
                sections.len()
            )));
        }
        Ok(Manifest {
            raw,
            version,
            hash_a,
            hash_b,
            sections,
        })
    }

    /// Tensor-parallel degree: the package carries one directory record per
    /// rank (1 for the single-GPU packages).
    pub fn ranks(&self) -> usize {
        self.sections.iter().filter(|s| s.id == 4).count()
    }

    /// Directory record for one rank, in declaration order.
    pub fn directories(&self) -> Vec<(Option<u64>, &'a [u8])> {
        self.sections
            .iter()
            .filter(|s| s.id == 4)
            .map(|s| (s.rank, s.payload))
            .collect()
    }

    pub fn section(&self, id: u64) -> Result<&'a [u8]> {
        self.sections
            .iter()
            .find(|s| s.id == id)
            .map(|s| s.payload)
            .ok_or_else(|| Error::Manifest(format!("no section {id}")))
    }

    pub fn facts(&self) -> Result<Facts> {
        Facts::parse(self.section(1)?)
    }

    pub fn directory(&self) -> Result<Directory> {
        Directory::parse(self.section(4)?)
    }

    pub fn external(&self) -> Result<External> {
        let m = Message::decode(self.section(3)?, &EXTERNAL)?;
        // Section 3 also lists the container's payload shards as repeated
        // { size = 2, name = 3 }: a package can be a primary file plus
        // `flare-data` companions, and this is the only signed list of them.
        let mut shards = Vec::new();
        for s in m.msgs_iter(4)? {
            let s = s?;
            shards.push(Shard {
                size: s.u64(2),
                name: s.string(3),
            });
        }
        Ok(External {
            size: m.u64(1),
            sha256: m.bytes(2).unwrap_or(&[]).to_vec(),
            shards,
        })
    }

    /// Section 2's asset digest rows, in declaration order.
    ///
    /// The section is a flat `repeated Row`: each field-1 record *is* a row,
    /// not a wrapper around rows. The old two-level probe silently returned an
    /// empty table on every package because a row's field 1 is the offset
    /// varint, not a nested message.
    pub fn verify_rows(&self) -> Result<Vec<Row>> {
        let mut out = Vec::new();
        Message::visit(self.section(2)?, &SECTION_TWO, |field| {
            if field.num == 1 {
                if let Some(bytes) = field.as_bytes() {
                    out.push(Row::parse_raw(bytes)?);
                }
            }
            Ok(())
        })?;
        Ok(out)
    }

    /// The package's named assets: `Info.blobs` (the legacy asset table) joined
    /// with section 2's digest rows.
    ///
    /// The record shape is `{ name = 1; payload = 2 { offset = 1; size = 2 };
    /// sha256 = 3 }` — byte-for-byte the same triple as the newer
    /// `ModelIndex.assets` entry, but stored in section 1 of this manifest
    /// version rather than in section 4. Section 2 repeats the digest as raw
    /// bytes; a disagreement makes the package malformed, so it is an error
    /// rather than a reason to prefer one copy.
    pub fn assets(&self) -> Result<Vec<Asset>> {
        let assets = self.facts()?.info.blobs;
        let rows = self.verify_rows()?;
        // No early return for an empty section 2: a package that names an
        // asset but carries no digest row is malformed, and the loop below
        // reports exactly which asset has no row. An empty package (no assets,
        // no rows) still succeeds.
        // Pre-index rows by `(offset, size)` in O(R): `Some(i)` = unique row,
        // `None` = duplicate row covering the same span.
        let mut row_index: std::collections::HashMap<(u64, u64), Option<usize>> =
            std::collections::HashMap::with_capacity(rows.len());
        for (i, row) in rows.iter().enumerate() {
            row_index
                .entry((row.offset, row.size))
                .and_modify(|slot| *slot = None)
                .or_insert(Some(i));
        }
        let mut used = vec![false; rows.len()];
        for asset in &assets {
            asset.end()?;
            let digest = asset.digest()?;
            let i = match row_index.get(&(asset.offset, asset.size)) {
                Some(Some(i)) => *i,
                Some(None) => {
                    return Err(Error::Manifest(format!(
                        "asset {}: more than one digest row covers {} (+{} B)",
                        asset.name, asset.offset, asset.size
                    )));
                }
                None => {
                    return Err(Error::Manifest(format!(
                        "asset {} at {} (+{} B) has no digest row in section 2",
                        asset.name, asset.offset, asset.size
                    )));
                }
            };
            used[i] = true;
            if rows[i].plain != asset.size {
                return Err(Error::Manifest(format!(
                    "asset {}: section 2 plain length {} differs from its span size {}",
                    asset.name, rows[i].plain, asset.size
                )));
            }
            if rows[i].sha256 != digest {
                return Err(Error::Manifest(format!(
                    "asset {}: section 2 digest conflicts with the manifest digest",
                    asset.name
                )));
            }
        }
        if let Some(i) = used.iter().position(|used| !used) {
            return Err(Error::Manifest(format!(
                "section 2 digest row at {} (+{} B) names no asset",
                rows[i].offset, rows[i].size
            )));
        }
        Ok(assets)
    }

    /// One named asset, with the same digest/duplicate validation as [`assets`].
    pub fn asset(&self, name: &str) -> Result<Asset> {
        self.assets()?
            .into_iter()
            .find(|asset| asset.name == name)
            .ok_or_else(|| Error::Manifest(format!("no asset {name} in the manifest")))
    }
}

fn wire_name(wire: u8) -> &'static str {
    match wire {
        0 => "varint",
        1 => "fixed64",
        5 => "fixed32",
        _ => "bytes",
    }
}

// ------------------------------------------------------------ wire schema
//
// One table per message the v4 manifest carries. The field numbers and wire
// shapes are the package format's; the decoder and every validator below are
// Ember's. A field the table does not declare is ignored, as protobuf requires;
// a declared field carrying the wrong shape is refused with its name.

#[rustfmt::skip]
mod schema {
    use super::{Field, Schema};

    pub(super) static MANIFEST: Schema = Schema { name: "Manifest", fields: &[
        Field::number(1, "version"), Field::bytes(2, "hash_a"), Field::bytes(3, "hash_b"),
        Field::message(4, "sections", &SECTION), Field::message(5, "section4", &SECTION),
    ]};

    pub(super) static SECTION: Schema = Schema { name: "Section", fields: &[
        Field::number(1, "id"), Field::bytes(2, "payload"), Field::bytes(3, "signature"),
    ]};

    pub(super) static FACTS: Schema = Schema { name: "Facts", fields: &[
        Field::message(1, "info", &INFO), Field::bytes(2, "namespace"),
        Field::bytes(3, "source"), Field::bytes(4, "hashes"), Field::number(6, "flag"),
        Field::message(12, "grammar", &GRAMMAR),
    ]};

    pub(super) static INFO: Schema = Schema { name: "Info", fields: &[
        Field::number(1, "version"), Field::message(5, "blobs", &ASSET),
        Field::message(6, "engram", &ENGRAM), Field::message(7, "sampling", &SAMPLING),
        Field::message(8, "tokens", &TOKENS), Field::message(10, "base", &BASE_MODEL),
    ]};

    pub(super) static ASSET: Schema = Schema { name: "Asset", fields: &[
        Field::bytes(1, "name"), Field::message(2, "span", &SPAN), Field::bytes(3, "sha256"),
    ]};

    pub(super) static SPAN: Schema = Schema { name: "Span", fields: &[
        Field::number(1, "offset"), Field::number(2, "size"), Field::bytes(3, "filename"),
    ]};

    pub(super) static ENGRAM: Schema = Schema { name: "Engram", fields: &[
        Field::number(2, "vocab_hint"), Field::number(3, "vocab"),
        Field::message(4, "plan", &ENGRAM_PLAN),
    ]};

    pub(super) static ENGRAM_PLAN: Schema = Schema { name: "EngramPlan", fields: &[
        Field::number(1, "layers"), Field::number(2, "weights_bytes"),
        Field::number(3, "scale_bytes"), Field::number(4, "scale_block"),
        Field::message(5, "plane_weights_a", &PLANE),
        Field::message(6, "plane_weights_b", &PLANE), Field::bytes(8, "names"),
        Field::number(12, "flags"), Field::bytes(13, "request_buffer"),
        Field::number(14, "global_scale"),
    ]};

    pub(super) static PLANE: Schema = Schema { name: "Plane", fields: &[
        Field::number(1, "plane"), Field::number(2, "weight"),
    ]};

    pub(super) static SAMPLING: Schema = Schema { name: "Sampling", fields: &[
        Field::number(1, "seed"), Field::number(2, "temperature"),
        Field::number(3, "top_k"), Field::number(4, "top_p"), Field::number(5, "min_p"),
        Field::number(6, "repetition_penalty"), Field::number(7, "presence_penalty"),
        Field::number(8, "frequency_penalty"),
        Field::message(9, "ranges", &SAMPLING_RANGES),
    ]};

    pub(super) static SAMPLING_RANGES: Schema = Schema { name: "SamplingRanges", fields: &[
        Field::message(1, "temperature", &FLOAT_RANGE),
        Field::message(2, "top_k", &INT_RANGE),
        Field::message(3, "top_p", &FLOAT_RANGE), Field::message(4, "min_p", &FLOAT_RANGE),
        Field::message(5, "repetition_penalty", &FLOAT_RANGE),
        Field::message(6, "presence_penalty", &FLOAT_RANGE),
        Field::message(7, "frequency_penalty", &FLOAT_RANGE),
    ]};

    pub(super) static FLOAT_RANGE: Schema = Schema { name: "SamplingFloatRange", fields: &[
        Field::number(1, "min"), Field::number(2, "max"),
    ]};

    pub(super) static INT_RANGE: Schema = Schema { name: "SamplingIntRange", fields: &[
        Field::number(1, "min"), Field::number(2, "max"),
    ]};

    pub(super) static TOKENS: Schema = Schema { name: "Tokens", fields: &[
        Field::message(1, "special", &SPECIAL_TOKENS), Field::bytes(2, "image_settings"),
        Field::packed(3, "eos_ids"), Field::bytes(5, "eot"),
    ]};

    pub(super) static SPECIAL_TOKENS: Schema = Schema { name: "SpecialTokens", fields: &[
        Field::bytes(2, "tokens"),
    ]};

    pub(super) static BASE_MODEL: Schema = Schema { name: "BaseModel", fields: &[
        Field::bytes(1, "id"), Field::bytes(2, "commit"),
        Field::message(3, "plan", &PLAN), Field::number(4, "max_context"),
        Field::number(5, "prefill_chunk"), Field::number(6, "pages"),
        Field::bytes(14, "spec"), Field::bytes(17, "arch"),
    ]};

    pub(super) static PLAN: Schema = Schema { name: "Plan", fields: &[
        Field::number(1, "tp"), Field::number(2, "vocab"),
        Field::message(4, "geometry", &GEOMETRY),
        Field::message(5, "buffers", &PLAN_BUFFERS),
    ]};

    pub(super) static GEOMETRY: Schema = Schema { name: "Geometry", fields: &[
        Field::number(1, "hidden"), Field::number(2, "dim_a"), Field::number(3, "dim_b"),
        Field::packed(4, "packed"), Field::number(5, "tail"),
    ]};

    pub(super) static PLAN_BUFFERS: Schema = Schema { name: "PlanBuffers", fields: &[
        Field::number(1, "page_tokens"), Field::message(2, "buffers", &BUFFER_NAMED),
    ]};

    pub(super) static BUFFER_NAMED: Schema = Schema { name: "PlanBuffer", fields: &[
        Field::number(1, "id"), Field::message(2, "body", &BUFFER_BODY),
        Field::number(3, "flags"),
    ]};

    pub(super) static BUFFER_BODY: Schema = Schema { name: "PlanBufferBody", fields: &[
        Field::bytes(1, "name"), Field::number(3, "offset"), Field::number(4, "size"),
    ]};

    pub(super) static EXTERNAL: Schema = Schema { name: "External", fields: &[
        Field::number(1, "size"), Field::bytes(2, "sha256"),
        Field::message(4, "shards", &SHARD),
    ]};

    pub(super) static SHARD: Schema = Schema { name: "Shard", fields: &[
        Field::number(2, "size"), Field::bytes(3, "name"),
    ]};

    pub(super) static SECTION_TWO: Schema = Schema { name: "SectionTwo", fields: &[
        Field::message(1, "rows", &HASH_ROW),
    ]};

    pub(super) static HASH_ROW: Schema = Schema { name: "HashRow", fields: &[
        Field::number(1, "offset"), Field::number(2, "size"), Field::number(3, "plain"),
        Field::bytes(4, "sha256"),
    ]};

    pub(super) static DIRECTORY: Schema = Schema { name: "Directory", fields: &[
        Field::number(1, "rank"), Field::message(2, "bundle", &BUNDLE),
        Field::message(3, "table3", &TABLE), Field::message(4, "table4", &TABLE),
        Field::message(5, "footer", &FOOTER),
    ]};

    pub(super) static TABLE: Schema = Schema { name: "DirectoryTable", fields: &[
        Field::message(1, "rows", &HASH_ROW),
    ]};

    pub(super) static BUNDLE: Schema = Schema { name: "Bundle", fields: &[
        Field::bytes(1, "magic"), Field::message(2, "allocations", &DEVICE),
        Field::message(3, "resources", &MODULE), Field::message(4, "modules", &CATALOG),
        Field::message(5, "graphs", &GRAPH), Field::message(6, "reservations", &RESERVATION),
        Field::message(7, "execution", &SCHEDULER), Field::message(8, "context", &CONTEXT),
        Field::message(9, "files", &FILE),
    ]};

    pub(super) static DEVICE: Schema = Schema { name: "Allocation", fields: &[
        Field::bytes(1, "name"), Field::number(2, "size"), Field::number(3, "size2"),
        Field::bytes(4, "storage"), Field::message(5, "extents", &EXTENT),
        Field::number(7, "va"),
    ]};

    pub(super) static EXTENT: Schema = Schema { name: "Extent", fields: &[
        Field::number(1, "dst_offset"), Field::number(2, "length"),
    ]};

    pub(super) static MODULE: Schema = Schema { name: "Module", fields: &[
        Field::bytes(1, "name"), Field::bytes(2, "cubin"),
        Field::message(3, "globals", &GLOBAL),
    ]};

    pub(super) static GLOBAL: Schema = Schema { name: "Global", fields: &[
        Field::bytes(1, "symbol"), Field::bytes(2, "file"), Field::number(3, "size"),
    ]};

    pub(super) static CATALOG: Schema = Schema { name: "CatalogRow", fields: &[
        Field::bytes(1, "module"), Field::bytes(2, "function"), Field::bytes(3, "kinds"),
        Field::message(4, "attributes", &ATTRIBUTE),
    ]};

    pub(super) static ATTRIBUTE: Schema = Schema { name: "Attribute", fields: &[
        Field::number(1, "id"), Field::number(2, "value"),
    ]};

    pub(super) static GRAPH: Schema = Schema { name: "Graph", fields: &[
        Field::bytes(1, "name"), Field::number(2, "kind"), Field::bytes(3, "file"),
        Field::number(4, "non_edge_records"), Field::number(5, "edge_records"),
        Field::bytes(6, "kernel_ids"),
    ]};

    pub(super) static FILE: Schema = Schema { name: "File", fields: &[
        Field::bytes(1, "name"), Field::message(2, "location", &LOCATION),
    ]};

    pub(super) static LOCATION: Schema = Schema { name: "Location", fields: &[
        Field::number(1, "offset"), Field::number(2, "size"),
    ]};

    pub(super) static RESERVATION: Schema = Schema { name: "Reservation", fields: &[
        Field::number(1, "base"), Field::number(2, "size"),
    ]};

    pub(super) static SCHEDULER: Schema = Schema { name: "ExecutionManifest", fields: &[
        Field::number(1, "abi_version"), Field::number(2, "concurrency"),
        Field::number(3, "state_pool_bytes"),
        Field::message(4, "buffers", &SCHEDULER_BUFFER),
    ]};

    pub(super) static SCHEDULER_BUFFER: Schema = Schema { name: "SchedulerBuffer", fields: &[
        Field::bytes(1, "name"), Field::number(2, "capacity"), Field::bytes(3, "dtype"),
        Field::packed(4, "shape"), Field::packed(5, "layout"),
        Field::message(6, "backing", &BACKING),
    ]};

    pub(super) static BACKING: Schema = Schema { name: "AllocationReference", fields: &[
        Field::bytes(1, "name"), Field::number(2, "offset"), Field::bytes(3, "extra"),
    ]};

    pub(super) static CONTEXT: Schema = Schema { name: "CudaContext", fields: &[
        Field::number(1, "flags"), Field::number(2, "cache"),
        Field::message(3, "limits", &LIMIT),
    ]};

    pub(super) static LIMIT: Schema = Schema { name: "CudaLimit", fields: &[
        Field::number(1, "id"), Field::number(2, "value"),
    ]};

    pub(super) static FOOTER: Schema = Schema { name: "Footer", fields: &[
        Field::number(1, "total"), Field::bytes(2, "hash"), Field::number(3, "external"),
    ]};

    pub(super) static GRAMMAR: Schema = Schema { name: "GrammarCapability", fields: &[
        Field::number(1, "version"), Field::number(2, "consumer"),
        Field::number(3, "mask_words"), Field::number(4, "bit_order"),
        Field::bytes(5, "schema_sha256"),
    ]};
}

// -------------------------------------------------------------- section 1

#[derive(Debug, Clone, Default, Serialize)]
pub struct Facts {
    pub namespace: String,
    pub source: String,
    pub hashes: Vec<String>,
    pub info: Info,
    /// Section-1 field 12: the package's structured-output claim (docs/67).
    pub grammar: Option<GrammarCapability>,
    /// The exact section-1 payload. The signed bytes are the source of truth
    /// for declarations (contracts, content identity) so a caller never has to
    /// search the file tail, where appended bytes would shadow them.
    #[serde(skip)]
    pub raw: Vec<u8>,
}

/// The package's grammar-mask capability claim (`Facts.f12`, docs/67).
///
/// Absent means no claim and the package is grammar-incapable; present means the
/// sampler must apply `sampling_grammar_mask`, the full buffer trio must exist,
/// and a real `grammar_mask_kernel` node must bind the mask. Ember refuses a
/// malformed or unbacked claim at boot rather than serving it unconstrained.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct GrammarCapability {
    pub version: u64,
    /// 1 = the sampler applies `sampling_grammar_mask`.
    pub consumer: u64,
    /// `ceil(vocab/32)`; 0 means derive from the declared vocabulary then check.
    pub mask_words: u64,
    /// 1 = LSB-first (`pack_vob`).
    pub bit_order: u64,
    /// Field 5 (additive, optional): the SHA-256 of the canonical JSON schema
    /// the package was verified against. Absent means the claim pins no schema.
    pub schema_sha256: Option<[u8; 32]>,
}

impl GrammarCapability {
    pub(crate) fn parse(m: Msg<'_>) -> Result<Self> {
        Self::from_message(Message::decode(m.0, &GRAMMAR)?)
    }

    fn from_message(m: Message<'_>) -> Result<Self> {
        let schema_sha256 = match m.bytes(5) {
            None => None,
            Some(bytes) => {
                let len = bytes.len();
                let digest: [u8; 32] = bytes.try_into().map_err(|_| {
                    Error::Manifest(format!(
                        "grammar capability: schema_sha256 must be 32 bytes, got {len}"
                    ))
                })?;
                Some(digest)
            }
        };
        let capability = GrammarCapability {
            version: m.u64(1),
            consumer: m.u64(2),
            mask_words: m.u64(3),
            bit_order: m.u64(4),
            schema_sha256,
        };
        if capability.version != 1 || capability.consumer != 1 || capability.bit_order != 1 {
            return Err(Error::Manifest(format!(
                "grammar capability: unsupported version/consumer/bit_order {:?}",
                capability
            )));
        }
        Ok(capability)
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Info {
    pub version: u64,
    /// The legacy asset table (`Info.blobs = 5`). Named for the wire field so
    /// existing JSON keeps its shape; [`Info::assets`] is the semantic view.
    pub blobs: Vec<Asset>,
    pub engram: Option<Engram>,
    pub sampling: Option<Sampling>,
    pub tokens: Option<Tokens>,
    pub base: Option<BaseModel>,
    /// The exact `Info` message bytes (`Facts.f1`).
    #[serde(skip)]
    pub raw: Vec<u8>,
    /// The exact `Info.f8` bytes (format 4 `Info.tokens`, format 6
    /// `ModelIndex.frontend`): both carry the stop ids and image settings.
    #[serde(skip)]
    pub frontend_raw: Vec<u8>,
}

impl Info {
    /// The named payload assets in this package (`blobs` is the wire name).
    pub fn assets(&self) -> &[Asset] {
        &self.blobs
    }
}

/// A named payload range and its SHA-256.
///
/// The legacy manifest writes this as `Info.blobs`; the newer runtime index
/// writes the same `{ name = 1; payload = 2; sha256 = 3 }` record as
/// `ModelIndex.assets`. Ember parses the legacy carrier (section 1); the
/// `ModelIndex` carrier (section 4 field 5) is a different manifest version and
/// is not represented by [`Directory`], whose field 5 is the footer.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct Asset {
    pub name: String,
    /// Payload-relative byte offset (`Span.offset = 1`).
    pub offset: u64,
    /// Byte length (`Span.size = 2`).
    pub size: u64,
    /// Lowercase hex SHA-256 of the payload bytes (`Asset.sha256 = 3`).
    pub sha256: String,
}

/// The pre-rename name for [`Asset`].
pub type Blob = Asset;

impl Asset {
    /// One past the last payload byte, or an error if the span overflows `u64`.
    pub fn end(&self) -> Result<u64> {
        self.offset.checked_add(self.size).ok_or_else(|| {
            Error::Manifest(format!("asset {}: payload span overflows u64", self.name))
        })
    }

    /// Decode the record's hex digest to the 32 raw bytes section 2 uses.
    pub fn digest(&self) -> Result<[u8; 32]> {
        let mut out = [0u8; 32];
        hex::decode_to_slice(&self.sha256, &mut out)
            .map_err(|e| Error::Manifest(format!("asset {}: invalid sha256: {e}", self.name)))?;
        Ok(out)
    }

    /// The asset names the reader accepts. Upstream writes only `tokenizer`
    /// and `chat_template`; ember also carries `deepseek_encoder`, because
    /// the DeepSeek V4.1 checkpoint ships its prompt encoder as an external
    /// asset that never lands in the snapshot, and a package that wants to
    /// serve DSML chat must be able to carry the (vendored or official)
    /// encoder document alongside its template. The two signed kindle overlay
    /// assets (`kindle.nodes`, `kindle.kernels`) are also accepted so a
    /// package can carry the node patch without rewriting its graphs. An
    /// asset with an unknown name is still a publisher/runtime contract
    /// mismatch, not data the runtime can safely ignore.
    pub const SUPPORTED_NAMES: [&'static str; 5] = [
        "tokenizer",
        "chat_template",
        "deepseek_encoder",
        "kindle.nodes",
        "kindle.kernels",
    ];

    fn parse(m: Message<'_>) -> Result<Self> {
        let name = m.string(1);
        if name.is_empty() {
            return Err(Error::Manifest("asset has an empty name".into()));
        }
        if !Self::SUPPORTED_NAMES.contains(&name.as_str()) {
            return Err(Error::Manifest(format!(
                "unsupported runtime frontend asset {name:?}; only {} are supported",
                Self::SUPPORTED_NAMES.join(", ")
            )));
        }
        let payload = m
            .msg(2)?
            .ok_or_else(|| Error::Manifest(format!("asset {name}: no payload span")))?;
        // `Span.filename = 3` belongs to the newer companion-aware index. A
        // version-4 asset addresses the one logical payload; refusing an
        // explicit filename is better than silently reading the wrong bytes.
        if let Some(file) = payload.bytes(3) {
            if !file.is_empty() {
                return Err(Error::Manifest(format!(
                    "asset {name}: payload file {:?} is not supported by this manifest version",
                    String::from_utf8_lossy(file)
                )));
            }
        }
        let offset = payload.u64(1);
        let size = payload.u64(2);
        let sha = m
            .bytes(3)
            .ok_or_else(|| Error::Manifest(format!("asset {name}: no sha256")))?;
        let sha256 = std::str::from_utf8(sha)
            .map_err(|_| Error::Manifest(format!("asset {name}: sha256 is not UTF-8")))?;
        if sha256.len() != 64 || !sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(Error::Manifest(format!(
                "asset {name}: sha256 must be 64 hex characters"
            )));
        }
        let asset = Asset {
            name,
            offset,
            size,
            sha256: sha256.to_ascii_lowercase(),
        };
        asset.end()?;
        Ok(asset)
    }
}

/// One asset record read from the format-6 `ModelIndex`, which carries the
/// same `{ name = 1; span = 2; sha256 = 3 }` shape in a different envelope.
pub(crate) fn asset_of(m: Msg<'_>) -> Result<Asset> {
    Asset::parse(Message::decode(m.0, &ASSET)?)
}

#[derive(Debug, Clone, Serialize)]
pub struct Engram {
    pub vocab_hint: u64,
    pub vocab: u64,
    pub layers: u64,
    pub weights_bytes: u64,
    pub scale_bytes: u64,
    pub scale_block: u64,
    pub plane_weights: Vec<u64>,
    pub names: Vec<String>,
    pub flags: u64,
    pub request_buffer: String,
    pub global_scale: f32,
}

/// One declared sampling bound. The official runtime reads both ends as
/// optional protobuf fields and rejects a range that omits either
/// (`helios/src/runtime_package/protobuf.rs:83-107`, commit `18b16e17`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct SamplingRange<T> {
    pub min: T,
    pub max: T,
}

impl<T: Copy> SamplingRange<T> {
    /// The range the official runtime substitutes when the package declares
    /// none: the parameter is fixed at its default
    /// (`helios/src/server/request.rs:479-482,534`, commit `18b16e17`).
    pub fn fixed(value: T) -> Self {
        Self {
            min: value,
            max: value,
        }
    }
}

/// `DefaultSamplingParameters.ranges` (`helios/proto/runtime_package.proto:443-451`,
/// commit `18b16e17`). A field that is absent has no declared range and is
/// pinned to the default.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct SamplingRanges {
    pub temperature: Option<SamplingRange<f32>>,
    pub top_k: Option<SamplingRange<i32>>,
    pub top_p: Option<SamplingRange<f32>>,
    pub min_p: Option<SamplingRange<f32>>,
    pub repetition_penalty: Option<SamplingRange<f32>>,
    pub presence_penalty: Option<SamplingRange<f32>>,
    pub frequency_penalty: Option<SamplingRange<f32>>,
}

impl SamplingRanges {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.temperature.is_none()
            && self.top_k.is_none()
            && self.top_p.is_none()
            && self.min_p.is_none()
            && self.repetition_penalty.is_none()
            && self.presence_penalty.is_none()
            && self.frequency_penalty.is_none()
    }

    /// `SamplingRanges::validate` (`helios/src/model.rs:183-211`, commit
    /// `18b16e17`): every declared range must contain the default, and the
    /// range's own endpoints must be valid sampling parameters.
    pub fn validate(&self, defaults: &Sampling) -> std::result::Result<(), String> {
        defaults.validate()?;
        let mut min = *defaults;
        let mut max = *defaults;
        fn apply<T: Copy + PartialOrd>(
            name: &str,
            range: Option<SamplingRange<T>>,
            default: T,
            min: &mut T,
            max: &mut T,
        ) -> std::result::Result<(), String> {
            let Some(range) = range else {
                return Ok(());
            };
            if range.min > default || default > range.max {
                return Err(format!("sampling range must contain the default: {name}"));
            }
            *min = range.min;
            *max = range.max;
            Ok(())
        }
        apply(
            "temperature",
            self.temperature,
            defaults.temperature,
            &mut min.temperature,
            &mut max.temperature,
        )?;
        apply(
            "top_k",
            self.top_k,
            defaults.top_k,
            &mut min.top_k,
            &mut max.top_k,
        )?;
        apply(
            "top_p",
            self.top_p,
            defaults.top_p,
            &mut min.top_p,
            &mut max.top_p,
        )?;
        apply(
            "min_p",
            self.min_p,
            defaults.min_p,
            &mut min.min_p,
            &mut max.min_p,
        )?;
        apply(
            "repeat_penalty",
            self.repetition_penalty,
            defaults.repeat_penalty,
            &mut min.repeat_penalty,
            &mut max.repeat_penalty,
        )?;
        apply(
            "presence_penalty",
            self.presence_penalty,
            defaults.presence_penalty,
            &mut min.presence_penalty,
            &mut max.presence_penalty,
        )?;
        apply(
            "frequency_penalty",
            self.frequency_penalty,
            defaults.frequency_penalty,
            &mut min.frequency_penalty,
            &mut max.frequency_penalty,
        )?;
        min.validate()?;
        max.validate()?;
        Ok(())
    }
}

/// `DefaultSamplingParameters` (`helios/proto/runtime_package.proto:423-434`,
/// commit `18b16e17`). The defaults are the official struct's
/// (`helios/src/model.rs:126-141`), not zeros: an older package that omits a
/// field gets the value the official runtime would have required it to declare.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Sampling {
    pub seed: u64,
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    #[serde(rename = "repetition_penalty")]
    pub repeat_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    #[serde(skip_serializing_if = "SamplingRanges::is_empty")]
    pub ranges: SamplingRanges,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            seed: 0,
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            ranges: SamplingRanges::default(),
        }
    }
}

impl Sampling {
    /// `SamplingParameters::validate` (`helios/src/model.rs:225-253`, commit
    /// `18b16e17`). `top_k` is the admission `int32`: `-1` means "no cutoff".
    pub fn validate(&self) -> std::result::Result<(), String> {
        if self.temperature == 0. {
            return Err(
                "temperature=0 is unsupported because greedy decoding incorrectly collapses \
                 the model's probability distribution, and is not appropriate for most use cases"
                    .into(),
            );
        }
        if !self.temperature.is_finite() || self.temperature < f32::MIN_POSITIVE {
            return Err("temperature must be a positive normal FP32 value".into());
        }
        // One predicate per control. A zero/subnormal probability is not a
        // usable distribution, so it is refused rather than clamped.
        let controls = [
            self.temperature.is_normal(),
            self.top_p.is_normal() && (0. ..=1.).contains(&self.top_p),
            self.min_p.is_finite() && (0. ..=1.).contains(&self.min_p),
            self.repeat_penalty.is_normal() && self.repeat_penalty > 0.,
            self.presence_penalty.is_finite(),
            self.frequency_penalty.is_finite(),
        ];
        if controls.iter().any(|valid| !valid) || self.top_k < -1 {
            return Err("invalid sampling parameters".into());
        }
        Ok(())
    }
}

/// The eight scalar `DefaultSamplingParameters` fields, without the ranges.
///
/// `/v1/models` publishes these as `flare.sampling_defaults` and the ranges
/// separately as `flare.sampling_ranges`; serializing [`Sampling`] directly
/// duplicated the ranges inside the defaults block (review 416 N3).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct SamplingDefaults {
    pub seed: u64,
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    #[serde(rename = "repetition_penalty")]
    pub repeat_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
}

impl Sampling {
    /// The scalar fields alone, for the model card's `sampling_defaults`.
    #[must_use]
    pub fn scalars(&self) -> SamplingDefaults {
        SamplingDefaults {
            seed: self.seed,
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            min_p: self.min_p,
            repeat_penalty: self.repeat_penalty,
            presence_penalty: self.presence_penalty,
            frequency_penalty: self.frequency_penalty,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Tokens {
    pub eos: String,
    pub eot: String,
    pub special: Vec<String>,
    pub eos_ids: Vec<u64>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct BaseModel {
    pub id: String,
    pub commit: String,
    pub plan: Plan,
    pub max_context: u64,
    /// Field 5: the serving prefill chunk. Content identity hashes it as part
    /// of the declared capacities, so it is named here rather than left in
    /// `extra`.
    pub prefill_chunk: u64,
    /// Field 6 of the base-model record is the *page* budget, not a layer count.
    /// It read plausibly for the reference package (96 pages, 96 layers would be a
    /// coincidence) and for Gemma (96 pages read as 96 layers), so the label went
    /// unchallenged until a 28-layer model printed 80.
    pub pages: u64,
    pub spec: String,
    pub arch: String,
    pub extra: Vec<(u64, u64)>,
    /// The exact `BaseModel`/`ServingContract` message bytes.
    #[serde(skip)]
    pub raw: Vec<u8>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Plan {
    /// Wire field 1: the plan schema version (1 for format 4, 2 for the format-6
    /// model contract), not the tensor-parallel degree. The legacy name is kept
    /// for the printed JSON.
    pub tp: u64,
    pub vocab: u64,
    pub geom: Vec<u64>,
    pub buffers: Vec<Buffer>,
    /// `Plan.f5.f1`: tokens per KV page.
    pub page_tokens: u64,
    /// The exact prepared-plan bytes. Content identity normalizes field 1 and
    /// hashes these bytes, so re-encoding the typed view is not equivalent.
    #[serde(skip)]
    pub raw: Vec<u8>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Buffer {
    pub id: u64,
    pub name: String,
    pub offset: u64,
    pub size: u64,
    pub flags: u64,
}

impl Facts {
    /// The named payload assets in this package.
    pub fn assets(&self) -> &[Asset] {
        self.info.assets()
    }

    pub fn parse(buf: &[u8]) -> Result<Self> {
        let m = Message::decode(buf, &FACTS)?;
        let mut hashes = Vec::new();
        for b in m.bytes_iter(4) {
            hashes.push(hex::encode(b));
        }
        let info = match m.msg(1)? {
            Some(i) => Info::parse(i)?,
            None => Info::default(),
        };
        let grammar = match m.msg(12)? {
            Some(g) => Some(GrammarCapability::from_message(g)?),
            None => None,
        };
        Ok(Facts {
            namespace: m.string(2),
            source: m.string(3),
            hashes,
            info,
            grammar,
            raw: buf.to_vec(),
        })
    }
}

impl Info {
    fn parse(m: Message<'_>) -> Result<Self> {
        let mut blobs = Vec::new();
        let mut names = HashSet::new();
        for b in m.msgs_iter(5)? {
            let asset = Asset::parse(b?)?;
            if !names.insert(asset.name.clone()) {
                return Err(Error::Manifest(format!(
                    "duplicate asset name {}",
                    asset.name
                )));
            }
            blobs.push(asset);
        }
        let engram = match m.msg(6)? {
            Some(e) => {
                let p = match e.msg(4)? {
                    Some(p) => p,
                    None => Message::empty(&ENGRAM_PLAN),
                };
                let mut plane_weights = Vec::new();
                for f in [5u32, 6u32] {
                    for plane in p.msgs_iter(f)? {
                        plane_weights.push(plane?.u64(2));
                    }
                }
                let mut names = Vec::new();
                for b in p.bytes_iter(8) {
                    names.push(String::from_utf8_lossy(b).into_owned());
                }
                Some(Engram {
                    vocab_hint: e.u64(2),
                    vocab: e.u64(3),
                    layers: p.u64(1),
                    weights_bytes: p.u64(2),
                    scale_bytes: p.u64(3),
                    scale_block: p.u64(4),
                    plane_weights,
                    names,
                    flags: p.u64(12),
                    request_buffer: p.string(13),
                    global_scale: p.f32(14).unwrap_or(0.0),
                })
            }
            None => None,
        };
        let sampling = match m.msg(7)? {
            Some(s) => Some(sampling_message(s)?),
            None => None,
        };
        let tokens = match m.msg(8)? {
            Some(t) => Some(tokens_message(t)?),
            None => None,
        };
        let base = match m.msg(10)? {
            Some(b) => {
                let plan = match b.msg(3)? {
                    Some(p) => plan_message(p)?,
                    None => Plan::default(),
                };
                Some(BaseModel {
                    id: b.string(1),
                    commit: b.string(2),
                    plan,
                    max_context: b.u64(4),
                    prefill_chunk: b.u64(5),
                    pages: b.u64(6),
                    spec: b.string(14),
                    arch: b.string(17),
                    extra: b.numeric_fields_from(4),
                    raw: b.raw().to_vec(),
                })
            }
            None => None,
        };
        Ok(Info {
            version: m.u64(1),
            blobs,
            engram,
            sampling,
            tokens,
            base,
            raw: m.raw().to_vec(),
            frontend_raw: m.bytes(8).unwrap_or(&[]).to_vec(),
        })
    }
}

// -------------------------------------------------------------- shared parsers

/// The prepared plan inside a model contract (`BaseModel.plan` for format 4,
/// `ServingContract.model_contract` for format 6 — same wire shape).
pub(crate) fn plan_of(p: Msg<'_>) -> Result<Plan> {
    plan_message(Message::decode(p.0, &PLAN)?)
}

fn plan_message(p: Message<'_>) -> Result<Plan> {
    let mut buffers = Vec::new();
    let mut page_tokens = 0u64;
    if let Some(bs) = p.msg(5)? {
        page_tokens = bs.u64(1);
        for z in bs.msgs_iter(2)? {
            let z = z?;
            let body = match z.msg(2)? {
                Some(body) => body,
                None => Message::empty(&BUFFER_BODY),
            };
            buffers.push(Buffer {
                id: z.u64(1),
                name: body.string(1),
                offset: body.u64(3),
                size: body.u64(4),
                flags: z.u64(3),
            });
        }
    }
    // Geometry is {1: hidden, 2: ?, 3: ?, 4: packed [..], 5: ?}
    let mut geom = Vec::new();
    if let Some(g) = p.msg(4)? {
        for f in [1u32, 2, 3] {
            if let Some(v) = g.opt_u64(f) {
                geom.push(v);
            }
        }
        geom.extend(g.packed_varints(4)?);
        if let Some(v) = g.opt_u64(5) {
            geom.push(v);
        }
    }
    Ok(Plan {
        tp: p.u64(1),
        vocab: p.u64(2),
        geom,
        buffers,
        page_tokens,
        raw: p.raw().to_vec(),
    })
}

/// `Info.sampling` (format 4) — the same record the format-6 `ModelIndex`
/// carries at field 7.
pub(crate) fn sampling_of(s: Msg<'_>) -> Result<Sampling> {
    sampling_message(Message::decode(s.0, &SAMPLING)?)
}

fn sampling_message(s: Message<'_>) -> Result<Sampling> {
    let defaults = Sampling::default();
    let mut sampling = Sampling {
        seed: s.opt_u64(1).unwrap_or(defaults.seed),
        temperature: s.f32(2).unwrap_or(defaults.temperature),
        // The producer writes `top_k` as an int32; `-1` travels as a
        // sign-extended varint.
        top_k: s.i32(3).unwrap_or(defaults.top_k),
        top_p: s.f32(4).unwrap_or(defaults.top_p),
        min_p: s.f32(5).unwrap_or(defaults.min_p),
        repeat_penalty: s.f32(6).unwrap_or(defaults.repeat_penalty),
        presence_penalty: s.f32(7).unwrap_or(defaults.presence_penalty),
        frequency_penalty: s.f32(8).unwrap_or(defaults.frequency_penalty),
        ranges: SamplingRanges::default(),
    };
    if let Some(ranges) = s.msg(9)? {
        sampling.ranges = SamplingRanges {
            temperature: float_range(ranges.msg(1)?)?,
            top_k: int_range(ranges.msg(2)?)?,
            top_p: float_range(ranges.msg(3)?)?,
            min_p: float_range(ranges.msg(4)?)?,
            repetition_penalty: float_range(ranges.msg(5)?)?,
            presence_penalty: float_range(ranges.msg(6)?)?,
            frequency_penalty: float_range(ranges.msg(7)?)?,
        };
    }
    sampling
        .ranges
        .validate(&sampling)
        .map_err(Error::Manifest)?;
    Ok(sampling)
}

/// One `SamplingFloatRange`; a present range must carry both ends, because a
/// bound the package did not declare is not the same as a zero bound.
fn float_range(range: Option<Message<'_>>) -> Result<Option<SamplingRange<f32>>> {
    let Some(range) = range else {
        return Ok(None);
    };
    let bound = |num: u32, name: &str| {
        range
            .f32(num)
            .ok_or_else(|| Error::Manifest(format!("sampling float range has no {name}")))
    };
    Ok(Some(SamplingRange {
        min: bound(1, "min")?,
        max: bound(2, "max")?,
    }))
}

/// One `SamplingIntRange`; `top_k` is the only int range in the contract.
fn int_range(range: Option<Message<'_>>) -> Result<Option<SamplingRange<i32>>> {
    let Some(range) = range else {
        return Ok(None);
    };
    let bound = |num: u32, name: &str| {
        range
            .i32(num)
            .ok_or_else(|| Error::Manifest(format!("sampling int range has no {name}")))
    };
    Ok(Some(SamplingRange {
        min: bound(1, "min")?,
        max: bound(2, "max")?,
    }))
}

/// `Info.tokens` (format 4) — for format 6 the same bytes are the
/// `FrontendSettings`, whose field 3 is the packed stop-id list either way.
pub(crate) fn tokens_of(t: Msg<'_>) -> Result<Tokens> {
    tokens_message(Message::decode(t.0, &TOKENS)?)
}

fn tokens_message(t: Message<'_>) -> Result<Tokens> {
    // field 1 = { 2: repeated string } — the special-token table
    let mut special = Vec::new();
    if let Some(sm) = t.msg(1)? {
        for b in sm.bytes_iter(2) {
            special.push(String::from_utf8_lossy(b).into_owned());
        }
    }
    // Field 3 is the stop-id list, packed varints (the packager's own
    // numbering: facts.info f8.f3). Field 2 is *not* it - it holds the image
    // settings, and reading those as ids gave 65536, 16777216, 48, 248056...
    // for a Qwen3.5 package, which is a min_pixels value and an image token.
    let eos_ids = t.packed_varints(3)?;
    let eos = special.first().cloned().unwrap_or_default();
    Ok(Tokens {
        eos,
        eot: t.string(5),
        special,
        eos_ids,
    })
}

// -------------------------------------------------------------- section 4

#[derive(Debug, Clone, Serialize)]
pub struct External {
    pub size: u64,
    pub sha256: Vec<u8>,
    /// Payload shards beyond the primary file, in order (section 3 field 4).
    pub shards: Vec<Shard>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Shard {
    pub size: u64,
    pub name: String,
}

#[derive(Debug, Clone, Copy, Serialize, Default)]
pub struct Row {
    pub offset: u64,
    pub size: u64,
    pub plain: u64,
    pub sha256: [u8; 32],
}

impl Row {
    fn parse_raw(raw: &[u8]) -> Result<Self> {
        let mut offset = None;
        let mut size = None;
        let mut plain = None;
        let mut sha = None;
        Message::visit(raw, &HASH_ROW, |field| {
            match field.num {
                1 if offset.is_none() => offset = Some(field.as_u64().unwrap_or(0)),
                2 if size.is_none() => size = Some(field.as_u64().unwrap_or(0)),
                3 if plain.is_none() => plain = Some(field.as_u64().unwrap_or(0)),
                4 if sha.is_none() => sha = Some(field.as_bytes()),
                _ => {}
            }
            Ok(())
        })?;
        Ok(Row {
            offset: offset.unwrap_or(0),
            size: size.unwrap_or(0),
            plain: plain.unwrap_or(0),
            sha256: fixed32::<32>(sha.flatten().unwrap_or(&[0u8; 32]))?,
        })
    }
    pub fn sha256_hex(&self) -> String {
        hex::encode(self.sha256)
    }
    pub fn chunks(&self) -> u64 {
        if self.plain == 0 {
            0
        } else {
            self.plain.div_ceil(crate::crypto::CHUNK)
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Footer {
    pub total: u64,
    pub hash: [u8; 32],
    pub external: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Reservation {
    pub base: u64,
    pub size: u64,
}

#[derive(Debug, Clone, Serialize)]
pub enum Backing {
    /// A declared allocation: `device-NNN` plus a byte offset.
    Device { device: String, offset: u64 },
    /// A runtime-sized KV plane selected by name (`kv-48-selector`).
    Kv { selector: String },
    /// Something we have not identified yet, preserved.
    Other { name: String, extra: Vec<u8> },
}

impl Backing {
    /// Classify one scheduler binding's `Reference{allocation, offset}`.
    ///
    /// Protobuf omits a zero scalar, so an offset-0 reference arrives with
    /// field 2 absent. That absence is meaningful and must survive: the
    /// format-6 reader treats it as a `kv-*` selector (`Backing::Kv`) or an
    /// unresolved zero-offset name (`Backing::Other`), never as an explicit
    /// `Backing::Device{offset: 0}`. Collapsing the two loses
    /// `arena_selector`, and a runtime-sized KV allocation (`nbytes == 0`)
    /// is then sized by its 2 MiB declared fallback instead of the scheduler
    /// capacity row (docs/142).
    ///
    /// This is the legacy manifest reader's rule. The payload-2 adapter uses
    /// the same `kv-*` classification but keeps its historical
    /// `Backing::Device{offset: 0}` for other zero-offset references, because
    /// `RequestFrame::address` resolves only `Device` and changing that for
    /// every payload-2 row would alter the staging path; see
    /// `payload2::scheduler_buffers`.
    #[must_use]
    pub fn from_reference(name: String, offset: Option<u64>, extra: Vec<u8>) -> Self {
        match (offset, name) {
            (Some(offset), device) => Backing::Device { device, offset },
            (None, selector) if selector.starts_with("kv-") => Backing::Kv { selector },
            (None, name) => Backing::Other { name, extra },
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SchedulerBuffer {
    pub name: String,
    pub capacity: u64,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub layout: Vec<u64>,
    pub backing: Backing,
}

/// A persistent buffer produced by a startup tuning graph and consumed by a
/// serving graph. `ember serve` launches every referenced producer before it
/// accepts a request ([`SchedulerLayout::referenced_tuning_graphs`]).
#[derive(Debug, Clone, Serialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TunedBinding {
    pub buffer: String,
    pub tuning_graph: String,
}

/// One serving graph from the execution manifest (`ExecutionGraph`).
#[derive(Debug, Clone, Serialize)]
pub struct ExecutionGraphRow {
    pub name: String,
    /// The wire kind string (`decode`, `prefill`, ...). Not used for dispatch.
    pub kind: String,
    pub sampling_mode: String,
    pub batch_capacity: u64,
    pub token_capacity: u64,
    pub packed_token_capacity: u64,
    pub prefill_capacity: u64,
    pub draft_tokens: Option<u64>,
    pub verify_tokens: Option<u64>,
    pub speculation_enabled: Option<bool>,
    pub draft_source: u64,
    pub confidence_width: u64,
    pub estimated_duration_ns: u64,
    pub input_bindings: Vec<InputBindingRow>,
    pub tuned_bindings: Vec<TunedBinding>,
}

/// One host-frame input span (`InputBinding`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct InputBindingRow {
    pub buffer: String,
    pub host_offset: u64,
    pub nbytes: u64,
}

/// One startup tuning producer (`TuningGraph`).
#[derive(Debug, Clone, Serialize)]
pub struct TuningGraphRow {
    pub name: String,
    pub outputs: Vec<String>,
    pub status_buffer: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct SchedulerLayout {
    /// Execution ABI of the manifest that produced this layout (`Execution`
    /// field 1) — the field the plan's scheduler table always carried.
    pub abi_version: u64,
    pub concurrency: u64,
    /// Bytes reserved for the shared request/state row pool.
    pub state_pool_bytes: u64,
    pub buffers: Vec<SchedulerBuffer>,
    /// Serving graphs (`Execution.graphs`).
    pub graphs: Vec<ExecutionGraphRow>,
    /// Startup tuning producers (`Execution.tuning_graphs`).
    pub tuning_graphs: Vec<TuningGraphRow>,
}

impl SchedulerLayout {
    /// The startup producers some serving graph's `tuned_bindings` names, in
    /// manifest order: the graphs a runtime must launch, each to status 0,
    /// before it serves (Flare `ExecutionManifest::referenced_tuning_graphs`).
    /// An unreferenced producer is never launched.
    pub fn referenced_tuning_graphs(&self) -> Vec<&TuningGraphRow> {
        let referenced: std::collections::HashSet<&str> = self
            .graphs
            .iter()
            .flat_map(|g| g.tuned_bindings.iter().map(|b| b.tuning_graph.as_str()))
            .collect();
        self.tuning_graphs
            .iter()
            .filter(|g| referenced.contains(g.name.as_str()))
            .collect()
    }
}

/// CUDA context settings declared by `BundleIndex` field 8.
#[derive(Debug, Clone, Default, Serialize, PartialEq, Eq)]
pub struct CudaContext {
    pub flags: u32,
    pub cache: u32,
    pub limits: Vec<CudaLimit>,
}

/// One `Context.Limit { id = 1; value = 2 }` entry.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct CudaLimit {
    pub id: u64,
    pub value: u64,
}

impl CudaContext {
    fn parse(message: Message<'_>) -> Result<Self> {
        let flags = u32::try_from(message.u64(1))
            .map_err(|_| Error::Manifest("CUDA context flags exceed int32".into()))?;
        let cache = u32::try_from(message.u64(2))
            .map_err(|_| Error::Manifest("CUDA cache config exceeds int32".into()))?;
        let mut limits = Vec::new();
        for limit in message.msgs_iter(3)? {
            let limit = limit?;
            limits.push(CudaLimit {
                id: limit.u64(1),
                value: limit.u64(2),
            });
        }
        let context = CudaContext {
            flags,
            cache,
            limits,
        };
        context.validate()?;
        Ok(context)
    }

    /// The upstream reader accepts cache modes 0..=3 and CUDA limit ids 0..=6.
    pub fn validate(&self) -> Result<()> {
        if self.cache > 3 || self.limits.iter().any(|limit| limit.id > 6) {
            return Err(Error::Manifest(
                "unsupported CUDA context configuration".into(),
            ));
        }
        Ok(())
    }

    /// The upstream `CUfunc_cache` name for a validated cache mode.
    pub fn cache_name(cache: u32) -> &'static str {
        match cache {
            0 => "prefer-none",
            1 => "prefer-shared",
            2 => "prefer-l1",
            3 => "prefer-equal",
            _ => "unsupported",
        }
    }

    /// The upstream `CUlimit` name for a validated limit id.
    pub fn limit_name(id: u64) -> &'static str {
        match id {
            0 => "stack-size",
            1 => "printf-fifo-size",
            2 => "malloc-heap-size",
            3 => "dev-runtime-sync-depth",
            4 => "dev-runtime-pending-launch-count",
            5 => "max-l2-fetch-granularity",
            6 => "persisting-l2-cache-size",
            _ => "unsupported",
        }
    }

    /// One-line diagnostic of the context the boot applies at
    /// `cuCtxCreate`/`cuCtxSetLimit`/`cuCtxSetCacheConfig`.
    pub fn summary(&self) -> String {
        let limits = if self.limits.is_empty() {
            "none".to_string()
        } else {
            self.limits
                .iter()
                .map(|limit| format!("{}={}", Self::limit_name(limit.id), limit.value))
                .collect::<Vec<_>>()
                .join(",")
        };
        format!(
            "flags {} cache {} limits {}",
            self.flags,
            Self::cache_name(self.cache),
            limits
        )
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Directory {
    pub magic: Vec<u8>,
    /// The three VA reservations the runtime restores (bundle field 6).
    pub reservations: Vec<Reservation>,
    /// Scheduler buffer table (bundle field 7): the request's staging surface.
    pub scheduler: Option<SchedulerLayout>,
    /// CUDA context configuration (bundle field 8).
    pub context: CudaContext,
    pub devices: Vec<Device>,
    pub modules: Vec<ModuleResource>,
    pub catalog: Vec<CatalogRow>,
    pub graphs: Vec<GraphRow>,
    pub files: Vec<FileRow>,
    pub table3: Vec<Row>,
    pub table4: Vec<Row>,
    pub footer: Footer,
    pub reservations_sha: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct Extent {
    /// Byte offset **inside the destination allocation**, not inside the file.
    /// The source is read sequentially from the storage file: the extent
    /// lengths sum to exactly the file size across the 544 payload files.
    pub dst_offset: u64,
    pub length: u64,
}

/// Where an allocation lives (`Allocation.memory`). Legacy manifests carry no
/// field, so their allocations are device allocations; a payload-2 package can
/// say otherwise and the loader must map it accordingly (or refuse `Peer`).
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq, Default)]
pub enum Memory {
    #[default]
    Device,
    MappedHost,
    Peer,
}

#[derive(Debug, Clone, Serialize)]
pub struct Device {
    pub name: String,
    pub size: u64,
    pub size2: u64,
    pub storage: String,
    pub extents: Vec<Extent>,
    pub va: u64,
    /// `Allocation.memory`; [`Memory::Device`] for every legacy manifest.
    pub memory: Memory,
    /// `Allocation.relocations` count. Ember copies stored bytes verbatim and
    /// does not apply relocations; the count is surfaced so a package that
    /// needs them is visible rather than silently misloaded.
    pub relocations: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct Global {
    pub symbol: String,
    pub file: String,
    pub size: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModuleResource {
    pub name: String,
    pub cubin: String,
    pub globals: Vec<Global>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CatalogRow {
    pub module: String,
    pub function: String,
    /// One entry per declared parameter: the argument's width in bytes.
    /// Legacy manifests pack these as a byte string; ABI5 declares full
    /// `uint64` widths (a 440 B TMA descriptor is a real parameter), so the
    /// model carries `u32`, wide enough for every width and still compact.
    pub kinds: Vec<u32>,
    pub attrs: Vec<Attribute>,
}

/// One `Function.attributes` entry: the pair the official loader passes to
/// `cuFuncSetAttribute(handle, id, value)` verbatim
/// (`helios/src/runtime_package/mod.rs:744-749`). Both fields are `int32` on
/// the wire; the value is signed, so a negative attribute value is stored as
/// one rather than dropped.
#[derive(Debug, Clone, Serialize, PartialEq, Eq, Hash)]
pub struct Attribute {
    pub id: u32,
    pub value: i32,
}

#[derive(Debug, Clone, Serialize)]
pub struct GraphRow {
    pub name: String,
    pub kind: u64,
    /// `GraphIndex.flags` when the carrier declares it. The payload-2
    /// `GraphIndex` carries it as its own field 2 (the `RankBody` bundle's
    /// field 5 is a different record); the legacy bundle's field 5 subfield 2
    /// is `kind` (`manifest.rs:1310`), so format 4 and format 6 rows are
    /// `None` and the launch policy keeps its global default.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flags: Option<u64>,
    pub file: String,
    pub non_edge_records: u64,
    pub edge_records: u64,
    pub kernel_ids: Vec<u8>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FileRow {
    pub name: String,
    pub offset: u64,
    pub size: u64,
}

impl Directory {
    /// Parse a format-4 section-4 payload: `{ rank?, bundle }` plus the
    /// manifest-level tables and footer that only this format carries.
    pub fn parse(buf: &[u8]) -> Result<Self> {
        let mut bundle_bytes: Option<&[u8]> = None;
        let mut table3_bytes: Vec<&[u8]> = Vec::new();
        let mut table4_bytes: Vec<&[u8]> = Vec::new();
        let mut footer_bytes: Option<&[u8]> = None;
        Message::visit(buf, &DIRECTORY, |field| {
            match field.num {
                2 if bundle_bytes.is_none() => bundle_bytes = field.as_bytes(),
                3 => {
                    if let Some(b) = field.as_bytes() {
                        table3_bytes.push(b);
                    }
                }
                4 => {
                    if let Some(b) = field.as_bytes() {
                        table4_bytes.push(b);
                    }
                }
                5 if footer_bytes.is_none() => footer_bytes = field.as_bytes(),
                _ => {}
            }
            Ok(())
        })?;
        let bundle_raw =
            bundle_bytes.ok_or_else(|| Error::Manifest("directory has no bundle".into()))?;
        let mut out = Self::bundle_from_raw(bundle_raw)?;

        let mut table3 = Vec::new();
        for t in table3_bytes {
            Message::visit(t, &TABLE, |field| {
                if field.num == 1 {
                    if let Some(bytes) = field.as_bytes() {
                        table3.push(Row::parse_raw(bytes)?);
                    }
                }
                Ok(())
            })?;
        }
        let mut table4 = Vec::new();
        for t in table4_bytes {
            Message::visit(t, &TABLE, |field| {
                if field.num == 1 {
                    if let Some(bytes) = field.as_bytes() {
                        table4.push(Row::parse_raw(bytes)?);
                    }
                }
                Ok(())
            })?;
        }
        let footer_msg = match footer_bytes {
            Some(bytes) => Message::decode(bytes, &FOOTER)?,
            None => Message::empty(&FOOTER),
        };
        out.table3 = table3;
        out.table4 = table4;
        out.footer = Footer {
            total: footer_msg.u64(1),
            hash: fixed32::<32>(footer_msg.bytes(2).unwrap_or(&[0u8; 32]))?,
            external: footer_msg.u64(3),
        };
        Ok(out)
    }

    /// Parse the `BundleIndex` itself (bundle field 2 of either format's rank
    /// record). Format 6 carries no manifest-level tables or footer, so those
    /// stay empty here.
    pub fn parse_bundle(bundle: Msg<'_>) -> Result<Self> {
        Self::bundle_from_raw(bundle.0)
    }

    fn bundle_from_raw(raw: &[u8]) -> Result<Self> {
        let mut magic_bytes: Option<&[u8]> = None;
        let mut context_bytes: Option<&[u8]> = None;
        let mut scheduler_bytes: Option<&[u8]> = None;
        let mut reservations = Vec::new();
        let mut devices = Vec::new();
        let mut modules = Vec::new();
        let mut catalog = Vec::new();
        let mut graphs = Vec::new();
        let mut files = Vec::new();

        // Single-pass schema-validated decode of the entire BundleIndex:
        // avoids materializing a 7,000+ element `Vec<RawField>` and scanning it
        // eight times, while preserving exact field/error semantics.
        Message::visit(raw, &BUNDLE, |field| {
            match field.num {
                1 if magic_bytes.is_none() => magic_bytes = field.as_bytes(),
                2 => {
                    if let Some(bytes) = field.as_bytes() {
                        let mut name = None;
                        let mut size = None;
                        let mut size2 = None;
                        let mut storage = None;
                        let mut extents = Vec::new();
                        let mut va = None;
                        Message::visit(bytes, &DEVICE, |f| {
                            match f.num {
                                1 if name.is_none() => name = Some(f.as_bytes()),
                                2 if size.is_none() => size = Some(f.as_u64().unwrap_or(0)),
                                3 if size2.is_none() => size2 = Some(f.as_u64().unwrap_or(0)),
                                4 if storage.is_none() => storage = Some(f.as_bytes()),
                                5 => {
                                    if let Some(eb) = f.as_bytes() {
                                        let mut dst_offset = None;
                                        let mut length = None;
                                        Message::visit(eb, &EXTENT, |ef| {
                                            match ef.num {
                                                1 if dst_offset.is_none() => {
                                                    dst_offset = Some(ef.as_u64().unwrap_or(0));
                                                }
                                                2 if length.is_none() => {
                                                    length = Some(ef.as_u64().unwrap_or(0));
                                                }
                                                _ => {}
                                            }
                                            Ok(())
                                        })?;
                                        extents.push(Extent {
                                            dst_offset: dst_offset.unwrap_or(0),
                                            length: length.unwrap_or(0),
                                        });
                                    }
                                }
                                7 if va.is_none() => va = Some(f.as_u64().unwrap_or(0)),
                                _ => {}
                            }
                            Ok(())
                        })?;
                        devices.push(Device {
                            name: name
                                .flatten()
                                .map(|b| String::from_utf8_lossy(b).into_owned())
                                .unwrap_or_default(),
                            size: size.unwrap_or(0),
                            size2: size2.unwrap_or(0),
                            storage: storage
                                .flatten()
                                .map(|b| String::from_utf8_lossy(b).into_owned())
                                .unwrap_or_default(),
                            extents,
                            va: va.unwrap_or(0),
                            memory: Memory::Device,
                            relocations: 0,
                        });
                    }
                }
                3 => {
                    if let Some(bytes) = field.as_bytes() {
                        let mut name = None;
                        let mut cubin = None;
                        let mut globals = Vec::new();
                        Message::visit(bytes, &MODULE, |f| {
                            match f.num {
                                1 if name.is_none() => name = Some(f.as_bytes()),
                                2 if cubin.is_none() => cubin = Some(f.as_bytes()),
                                3 => {
                                    if let Some(gb) = f.as_bytes() {
                                        let mut symbol = None;
                                        let mut file = None;
                                        let mut size = None;
                                        Message::visit(gb, &GLOBAL, |gf| {
                                            match gf.num {
                                                1 if symbol.is_none() => {
                                                    symbol = Some(gf.as_bytes())
                                                }
                                                2 if file.is_none() => file = Some(gf.as_bytes()),
                                                3 if size.is_none() => {
                                                    size = Some(gf.as_u64().unwrap_or(0));
                                                }
                                                _ => {}
                                            }
                                            Ok(())
                                        })?;
                                        globals.push(Global {
                                            symbol: symbol
                                                .flatten()
                                                .map(|b| String::from_utf8_lossy(b).into_owned())
                                                .unwrap_or_default(),
                                            file: file
                                                .flatten()
                                                .map(|b| String::from_utf8_lossy(b).into_owned())
                                                .unwrap_or_default(),
                                            size: size.unwrap_or(0),
                                        });
                                    }
                                }
                                _ => {}
                            }
                            Ok(())
                        })?;
                        modules.push(ModuleResource {
                            name: name
                                .flatten()
                                .map(|b| String::from_utf8_lossy(b).into_owned())
                                .unwrap_or_default(),
                            cubin: cubin
                                .flatten()
                                .map(|b| String::from_utf8_lossy(b).into_owned())
                                .unwrap_or_default(),
                            globals,
                        });
                    }
                }
                4 => {
                    if let Some(bytes) = field.as_bytes() {
                        let mut module = None;
                        let mut function = None;
                        let mut kinds = None;
                        let mut attrs = Vec::new();
                        Message::visit(bytes, &CATALOG, |f| {
                            match f.num {
                                1 if module.is_none() => module = Some(f.as_bytes()),
                                2 if function.is_none() => function = Some(f.as_bytes()),
                                3 if kinds.is_none() => kinds = Some(f.as_bytes()),
                                4 => {
                                    if let Some(ab) = f.as_bytes() {
                                        let mut id = None;
                                        let mut value = None;
                                        Message::visit(ab, &ATTRIBUTE, |af| {
                                            match af.num {
                                                1 if id.is_none() => {
                                                    let raw = af.as_u64().unwrap_or(0);
                                                    id = Some(u32::try_from(raw).map_err(|_| {
                                                        Error::Manifest(format!(
                                                            "catalog function attribute id {raw} is wider than u32"
                                                        ))
                                                    })?);
                                                }
                                                2 if value.is_none() => {
                                                    value = Some(af.as_u64().unwrap_or(0) as i32);
                                                }
                                                _ => {}
                                            }
                                            Ok(())
                                        })?;
                                        attrs.push(Attribute {
                                            id: id.unwrap_or(0),
                                            value: value.unwrap_or(0),
                                        });
                                    }
                                }
                                _ => {}
                            }
                            Ok(())
                        })?;
                        catalog.push(CatalogRow {
                            module: module
                                .flatten()
                                .map(|b| String::from_utf8_lossy(b).into_owned())
                                .unwrap_or_default(),
                            function: function
                                .flatten()
                                .map(|b| String::from_utf8_lossy(b).into_owned())
                                .unwrap_or_default(),
                            kinds: kinds
                                .flatten()
                                .unwrap_or(&[])
                                .iter()
                                .map(|b| u32::from(*b))
                                .collect(),
                            attrs,
                        });
                    }
                }
                5 => {
                    if let Some(bytes) = field.as_bytes() {
                        let mut name = None;
                        let mut kind = None;
                        let mut file = None;
                        let mut non_edge_records = None;
                        let mut edge_records = None;
                        let mut kernel_ids = None;
                        Message::visit(bytes, &GRAPH, |f| {
                            match f.num {
                                1 if name.is_none() => name = Some(f.as_bytes()),
                                2 if kind.is_none() => kind = Some(f.as_u64().unwrap_or(0)),
                                3 if file.is_none() => file = Some(f.as_bytes()),
                                4 if non_edge_records.is_none() => {
                                    non_edge_records = Some(f.as_u64().unwrap_or(0));
                                }
                                5 if edge_records.is_none() => {
                                    edge_records = Some(f.as_u64().unwrap_or(0));
                                }
                                6 if kernel_ids.is_none() => kernel_ids = Some(f.as_bytes()),
                                _ => {}
                            }
                            Ok(())
                        })?;
                        graphs.push(GraphRow {
                            name: name
                                .flatten()
                                .map(|b| String::from_utf8_lossy(b).into_owned())
                                .unwrap_or_default(),
                            kind: kind.unwrap_or(0),
                            flags: None,
                            file: file
                                .flatten()
                                .map(|b| String::from_utf8_lossy(b).into_owned())
                                .unwrap_or_default(),
                            non_edge_records: non_edge_records.unwrap_or(0),
                            edge_records: edge_records.unwrap_or(0),
                            kernel_ids: kernel_ids.flatten().unwrap_or(&[]).to_vec(),
                        });
                    }
                }
                6 => {
                    if let Some(bytes) = field.as_bytes() {
                        let mut base = None;
                        let mut size = None;
                        Message::visit(bytes, &RESERVATION, |f| {
                            match f.num {
                                1 if base.is_none() => base = Some(f.as_u64().unwrap_or(0)),
                                2 if size.is_none() => size = Some(f.as_u64().unwrap_or(0)),
                                _ => {}
                            }
                            Ok(())
                        })?;
                        reservations.push(Reservation {
                            base: base.unwrap_or(0),
                            size: size.unwrap_or(0),
                        });
                    }
                }
                7 if scheduler_bytes.is_none() => scheduler_bytes = field.as_bytes(),
                8 if context_bytes.is_none() => context_bytes = field.as_bytes(),
                9 => {
                    if let Some(bytes) = field.as_bytes() {
                        let mut name = None;
                        let mut loc_bytes = None;
                        Message::visit(bytes, &FILE, |f| {
                            match f.num {
                                1 if name.is_none() => name = Some(f.as_bytes()),
                                2 if loc_bytes.is_none() => loc_bytes = Some(f.as_bytes()),
                                _ => {}
                            }
                            Ok(())
                        })?;
                        let mut offset = None;
                        let mut size = None;
                        if let Some(lb) = loc_bytes.flatten() {
                            Message::visit(lb, &LOCATION, |lf| {
                                match lf.num {
                                    1 if offset.is_none() => {
                                        offset = Some(lf.as_u64().unwrap_or(0));
                                    }
                                    2 if size.is_none() => size = Some(lf.as_u64().unwrap_or(0)),
                                    _ => {}
                                }
                                Ok(())
                            })?;
                        }
                        files.push(FileRow {
                            name: name
                                .flatten()
                                .map(|b| String::from_utf8_lossy(b).into_owned())
                                .unwrap_or_default(),
                            offset: offset.unwrap_or(0),
                            size: size.unwrap_or(0),
                        });
                    }
                }
                _ => {}
            }
            Ok(())
        })?;

        let context = CudaContext::parse(Message::decode(
            context_bytes.ok_or_else(|| Error::Manifest("bundle has no CUDA context".into()))?,
            &CONTEXT,
        )?)?;

        let scheduler = match scheduler_bytes {
            Some(sb) => {
                let l = Message::decode(sb, &SCHEDULER)?;
                let mut buffers = Vec::new();
                for b in l.msgs_iter(4)? {
                    let b = b?;
                    let backing = match b.msg(6)? {
                        Some(bk) => Backing::from_reference(
                            bk.string(1),
                            bk.opt_u64(2),
                            bk.bytes(3).unwrap_or(&[]).to_vec(),
                        ),
                        None => Backing::Other {
                            name: String::new(),
                            extra: Vec::new(),
                        },
                    };
                    buffers.push(SchedulerBuffer {
                        name: b.string(1),
                        capacity: b.u64(2),
                        dtype: b.string(3),
                        shape: b.packed_varints(4)?,
                        layout: b.packed_varints(5)?,
                        backing,
                    });
                }
                Some(SchedulerLayout {
                    abi_version: l.u64(1),
                    concurrency: l.u64(2),
                    state_pool_bytes: l.u64(3),
                    buffers,
                    graphs: Vec::new(),
                    tuning_graphs: Vec::new(),
                })
            }
            None => None,
        };

        Ok(Directory {
            magic: magic_bytes.unwrap_or(&[]).to_vec(),
            reservations,
            context,
            scheduler,
            devices,
            modules,
            catalog,
            graphs,
            files,
            table3: Vec::new(),
            table4: Vec::new(),
            footer: Footer {
                total: 0,
                hash: [0u8; 32],
                external: 0,
            },
            reservations_sha: String::new(),
        })
    }

    /// The execution block's `max_active` (bundle field 7 field 2). The same
    /// wire field is parsed as `SchedulerLayout.concurrency`; content identity
    /// calls it `concurrency`.
    pub fn max_active(&self) -> u64 {
        self.scheduler.as_ref().map_or(0, |s| s.concurrency)
    }

    /// File table lookup: `graph-28.bin` → payload offset and size.
    pub fn file(&self, name: &str) -> Option<&FileRow> {
        self.files.iter().find(|f| f.name == name)
    }

    /// Index a borrowed directory for repeated file lookups. As in [`Self::file`],
    /// the first row wins if a name occurs more than once.
    pub fn files_by_name(&self) -> std::collections::HashMap<&str, &FileRow> {
        let mut files = std::collections::HashMap::with_capacity(self.files.len());
        for file in &self.files {
            files.entry(file.name.as_str()).or_insert(file);
        }
        files
    }

    pub fn graph(&self, name: &str) -> Option<&GraphRow> {
        self.graphs.iter().find(|g| g.name == name)
    }

    pub fn device(&self, name: &str) -> Option<&Device> {
        self.devices.iter().find(|d| d.name == name)
    }

    /// Every allocation in the VA arena, sorted by address, for address→device
    /// attribution of node arguments.
    pub fn va_sorted(&self) -> Vec<&Device> {
        let mut v: Vec<&Device> = self.devices.iter().filter(|d| d.va != 0).collect();
        v.sort_by_key(|d| d.va);
        v
    }
}

#[cfg(test)]
#[rustfmt::skip]
mod tests;
