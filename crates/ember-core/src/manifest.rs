//! The Flare manifest (`flare.metadata`): a version-4 protobuf with four
//! signed sections.
//!
//! ```text
//! Manifest { u32 version=1; bytes hash_a=2; bytes hash_b=3;
//!            Section sections=4 (ids 1..3); Section section4=5 (payload dir) }
//! Section { u32 id=1; bytes payload=2; bytes signature=3 }
//! ```
//!
//! `hash_a` is the package id, `hash_b` is SHA-256 of the publisher's Ed25519
//! public key (a fingerprint, not the key — see `crypto.rs`).

use crate::pb::{Msg, Val};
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
        let top = Msg::new(raw);
        let version = top.u64_or(1, 0)?;
        let hash_a = fixed32::<32>(top.bytes(2)?.unwrap_or(&[]))?;
        let hash_b = fixed32::<32>(top.bytes(3)?.unwrap_or(&[]))?;
        let mut sections = Vec::new();
        let mut dir_ordinal = 0usize;
        for f in crate::pb::fields(raw)? {
            if f.num != 4 && f.num != 5 {
                continue;
            }
            let Val::Bytes(body) = f.value else { continue };
            let m = Msg::new(body);
            let sig = match m.bytes(3)? {
                Some(b) if b.len() == 64 => Some(<[u8; 64]>::try_from(b).unwrap()),
                _ => None,
            };
            let payload = m.bytes(2)?.unwrap_or(&[]);
            let id = m.u64_or(1, 0)?;
            // A tensor-parallel package repeats the directory once per rank; the
            // rank index is field 1 *inside* the payload. Only directory records
            // are probed. Omission means rank 0; when present, the field must be
            // exactly one varint — a different wire type or a repetition is
            // refused here at parse time (fail closed). A payload that is not a
            // well-formed message at all still yields `None` here and is refused
            // by `Directory::parse` downstream.
            let rank = if id == 4 {
                dir_ordinal += 1;
                match Msg::new(payload).fields() {
                    Err(_) => None,
                    Ok(fs) => {
                        let mut hits = fs.into_iter().filter(|f| f.num == 1);
                        match (hits.next(), hits.next()) {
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
        let m = Msg::new(self.section(3)?);
        // Section 3 also lists the container's payload shards as repeated
        // { size = 2, name = 3 }: a package can be a primary file plus
        // `flare-data` companions, and this is the only signed list of them.
        let mut shards = Vec::new();
        for s in m.msgs(4)? {
            let sm = s;
            shards.push(Shard {
                size: sm.u64_or(2, 0)?,
                name: String::from_utf8_lossy(sm.bytes(3)?.unwrap_or(&[])).into_owned(),
            });
        }
        Ok(External {
            size: m.u64_or(1, 0)?,
            sha256: m.bytes(2)?.unwrap_or(&[]).to_vec(),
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
        let sec = Msg::new(self.section(2)?);
        let mut out = Vec::new();
        for r in sec.msgs(1)? {
            out.push(Row::parse(r)?);
        }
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
        let mut used = vec![false; rows.len()];
        for asset in &assets {
            asset.end()?;
            let digest = asset.digest()?;
            let mut found = None;
            for (i, row) in rows.iter().enumerate() {
                if row.offset == asset.offset && row.size == asset.size {
                    if found.is_some() {
                        return Err(Error::Manifest(format!(
                            "asset {}: more than one digest row covers {} (+{} B)",
                            asset.name, asset.offset, asset.size
                        )));
                    }
                    found = Some(i);
                }
            }
            let Some(i) = found else {
                return Err(Error::Manifest(format!(
                    "asset {} at {} (+{} B) has no digest row in section 2",
                    asset.name, asset.offset, asset.size
                )));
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

// -------------------------------------------------------------- section 1

#[derive(Debug, Clone, Default, Serialize)]
pub struct Facts {
    pub namespace: String,
    pub source: String,
    pub hashes: Vec<String>,
    pub info: Info,
    /// Section-1 field 12: the package's structured-output claim.
    pub grammar: Option<GrammarCapability>,
    /// The exact section-1 payload. The signed bytes are the source of truth
    /// for declarations (contracts, content identity) so a caller never has to
    /// search the file tail, where appended bytes would shadow them.
    #[serde(skip)]
    pub raw: Vec<u8>,
}

/// The package's grammar-mask capability claim.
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
        let schema_sha256 = match m.get(5)? {
            None => None,
            Some(Val::Bytes(bytes)) => {
                let len = bytes.len();
                let digest: [u8; 32] = bytes.try_into().map_err(|_| {
                    Error::Manifest(format!(
                        "grammar capability: schema_sha256 must be 32 bytes, got {len}"
                    ))
                })?;
                Some(digest)
            }
            Some(_) => {
                return Err(Error::Manifest(
                    "grammar capability: schema_sha256 must be a 32-byte string".into(),
                ))
            }
        };
        let capability = GrammarCapability {
            version: m.u64_or(1, 0)?,
            consumer: m.u64_or(2, 0)?,
            mask_words: m.u64_or(3, 0)?,
            bit_order: m.u64_or(4, 0)?,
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
    /// encoder document alongside its template. An asset with an unknown name
    /// is still a publisher/runtime contract mismatch, not data the runtime
    /// can safely ignore.
    pub const SUPPORTED_NAMES: [&'static str; 3] =
        ["tokenizer", "chat_template", "deepseek_encoder"];

    pub(crate) fn parse(m: Msg<'_>) -> Result<Self> {
        let name = m.str_or(1, "")?;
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
        if let Some(file) = payload.bytes(3)? {
            if !file.is_empty() {
                return Err(Error::Manifest(format!(
                    "asset {name}: payload file {:?} is not supported by this manifest version",
                    String::from_utf8_lossy(file)
                )));
            }
        }
        let offset = payload.u64_or(1, 0)?;
        let size = payload.u64_or(2, 0)?;
        let sha = m
            .bytes(3)?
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
        macro_rules! bounds {
            ($field:ident, $range:ident) => {
                if let Some(range) = self.$range {
                    if !(range.min <= defaults.$field && defaults.$field <= range.max) {
                        return Err(format!(
                            "sampling range must contain the default: {}",
                            stringify!($field)
                        ));
                    }
                    min.$field = range.min;
                    max.$field = range.max;
                }
            };
        }
        bounds!(temperature, temperature);
        bounds!(top_k, top_k);
        bounds!(top_p, top_p);
        bounds!(min_p, min_p);
        bounds!(repeat_penalty, repetition_penalty);
        bounds!(presence_penalty, presence_penalty);
        bounds!(frequency_penalty, frequency_penalty);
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
        let values = [
            self.temperature,
            self.top_p,
            self.min_p,
            self.repeat_penalty,
            self.presence_penalty,
            self.frequency_penalty,
        ];
        if values.iter().any(|value| !value.is_finite())
            || !(0. < self.top_p && self.top_p <= 1.)
            || !(0. ..=1.).contains(&self.min_p)
            || self.repeat_penalty <= 0.
            || [self.temperature, self.top_p, self.repeat_penalty]
                .iter()
                .any(|value| *value > 0. && *value < f32::MIN_POSITIVE)
            || self.top_k < -1
        {
            return Err("invalid sampling parameters".into());
        }
        Ok(())
    }
}

/// The eight scalar `DefaultSamplingParameters` fields, without the ranges.
///
/// `/v1/models` publishes these as `flare.sampling_defaults` and the ranges
/// separately as `flare.sampling_ranges`; serializing [`Sampling`] directly
/// duplicated the ranges inside the defaults block.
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
        let m = Msg::new(buf);
        let mut hashes = Vec::new();
        for v in m.all(4)? {
            if let Val::Bytes(b) = v {
                hashes.push(hex::encode(b));
            }
        }
        let info = match m.msg(1)? {
            Some(i) => Info::parse(i)?,
            None => Info::default(),
        };
        let grammar = match m.msg(12)? {
            Some(g) => Some(GrammarCapability::parse(g)?),
            None => None,
        };
        Ok(Facts {
            namespace: m.str_or(2, "")?,
            source: m.str_or(3, "")?,
            hashes,
            info,
            grammar,
            raw: buf.to_vec(),
        })
    }
}

impl Info {
    fn parse(m: Msg<'_>) -> Result<Self> {
        let mut blobs = Vec::new();
        let mut names = HashSet::new();
        for b in m.msgs(5)? {
            let asset = Asset::parse(b)?;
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
                let p = e.msg(4)?.unwrap_or(Msg::new(&[]));
                let mut plane_weights = Vec::new();
                for f in [5u32, 6u32] {
                    for plane in p.msgs(f)? {
                        plane_weights.push(plane.u64_or(2, 0)?);
                    }
                }
                let mut names = Vec::new();
                for v in p.all(8)? {
                    if let Val::Bytes(b) = v {
                        names.push(String::from_utf8_lossy(b).into_owned());
                    }
                }
                Some(Engram {
                    vocab_hint: e.u64_or(2, 0)?,
                    vocab: e.u64_or(3, 0)?,
                    layers: p.u64_or(1, 0)?,
                    weights_bytes: p.u64_or(2, 0)?,
                    scale_bytes: p.u64_or(3, 0)?,
                    scale_block: p.u64_or(4, 0)?,
                    plane_weights,
                    names,
                    flags: p.u64_or(12, 0)?,
                    request_buffer: p.str_or(13, "")?,
                    global_scale: p.f32(14)?.unwrap_or(0.0),
                })
            }
            None => None,
        };
        let sampling = match m.msg(7)? {
            Some(s) => Some(sampling_of(s)?),
            None => None,
        };
        let tokens = match m.msg(8)? {
            Some(t) => Some(tokens_of(t)?),
            None => None,
        };
        let base = match m.msg(10)? {
            Some(b) => {
                let plan = match b.msg(3)? {
                    Some(p) => plan_of(p)?,
                    None => Plan::default(),
                };
                let mut extra = Vec::new();
                for f in crate::pb::fields(b.0)? {
                    if let Some(v) = f.as_u64() {
                        if f.num >= 4 {
                            extra.push((f.num as u64, v));
                        }
                    }
                }
                Some(BaseModel {
                    id: b.str_or(1, "")?,
                    commit: b.str_or(2, "")?,
                    plan,
                    max_context: b.u64_or(4, 0)?,
                    prefill_chunk: b.u64_or(5, 0)?,
                    pages: b.u64_or(6, 0)?,
                    spec: b.str_or(14, "")?,
                    arch: b.str_or(17, "")?,
                    extra,
                    raw: b.0.to_vec(),
                })
            }
            None => None,
        };
        Ok(Info {
            version: m.u64_or(1, 0)?,
            blobs,
            engram,
            sampling,
            tokens,
            base,
            raw: m.0.to_vec(),
            frontend_raw: m.bytes(8)?.unwrap_or(&[]).to_vec(),
        })
    }
}

// -------------------------------------------------------------- shared parsers

/// The prepared plan inside a model contract (`BaseModel.plan` for format 4,
/// `ServingContract.model_contract` for format 6 — same wire shape).
pub(crate) fn plan_of(p: Msg<'_>) -> Result<Plan> {
    let mut buffers = Vec::new();
    if let Some(bs) = p.msg(5)? {
        for z in bs.msgs(2)? {
            let body = z.msg(2)?.unwrap_or(Msg::new(&[]));
            buffers.push(Buffer {
                id: z.u64_or(1, 0)?,
                name: body.str_or(1, "")?,
                offset: body.u64_or(3, 0)?,
                size: body.u64_or(4, 0)?,
                flags: z.u64_or(3, 0)?,
            });
        }
    }
    // Geometry is {1: hidden, 2: ?, 3: ?, 4: packed [..], 5: ?}
    let mut geom = Vec::new();
    if let Some(g) = p.msg(4)? {
        for f in [1u32, 2, 3] {
            if let Some(v) = g.u64(f)? {
                geom.push(v);
            }
        }
        geom.extend(g.packed_varints(4)?);
        if let Some(v) = g.u64(5)? {
            geom.push(v);
        }
    }
    Ok(Plan {
        tp: p.u64_or(1, 0)?,
        vocab: p.u64_or(2, 0)?,
        geom,
        buffers,
        page_tokens: p.msg(5)?.map_or(Ok(0), |b| b.u64_or(1, 0))?,
        raw: p.0.to_vec(),
    })
}

/// `Info.sampling` (format 4) — the same record the format-6 `ModelIndex`
/// carries at field 7.
pub(crate) fn sampling_of(s: Msg<'_>) -> Result<Sampling> {
    let defaults = Sampling::default();
    let mut sampling = Sampling {
        seed: s.u64(1)?.unwrap_or(defaults.seed),
        temperature: s.f32(2)?.unwrap_or(defaults.temperature),
        // The producer writes `top_k` as an int32; `-1` travels as a
        // sign-extended varint (`helios/proto/runtime_package.proto:426`,
        // commit `18b16e17`).
        top_k: s.i32(3)?.unwrap_or(defaults.top_k),
        top_p: s.f32(4)?.unwrap_or(defaults.top_p),
        min_p: s.f32(5)?.unwrap_or(defaults.min_p),
        repeat_penalty: s.f32(6)?.unwrap_or(defaults.repeat_penalty),
        presence_penalty: s.f32(7)?.unwrap_or(defaults.presence_penalty),
        frequency_penalty: s.f32(8)?.unwrap_or(defaults.frequency_penalty),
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

/// One `SamplingFloatRange`; a present range must carry both ends
/// (`helios/src/runtime_package/protobuf.rs:83-107`, commit `18b16e17`).
fn float_range(range: Option<Msg<'_>>) -> Result<Option<SamplingRange<f32>>> {
    let Some(range) = range else {
        return Ok(None);
    };
    let bound = |num: u32, name: &str| {
        range
            .f32(num)?
            .ok_or_else(|| Error::Manifest(format!("sampling float range has no {name}")))
    };
    Ok(Some(SamplingRange {
        min: bound(1, "min")?,
        max: bound(2, "max")?,
    }))
}

/// One `SamplingIntRange`; `top_k` is the only int range in the contract.
fn int_range(range: Option<Msg<'_>>) -> Result<Option<SamplingRange<i32>>> {
    let Some(range) = range else {
        return Ok(None);
    };
    let bound = |num: u32, name: &str| {
        range
            .i32(num)?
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
    // field 1 = { 2: repeated string } — the special-token table
    let mut special = Vec::new();
    if let Some(sm) = t.msg(1)? {
        for v in sm.all(2)? {
            if let Val::Bytes(b) = v {
                special.push(String::from_utf8_lossy(b).into_owned());
            }
        }
    }
    // Field 3 is the stop-id list, packed varints (the packager's own
    // numbering: facts.info f8.f3). Field 2 is *not* it - it holds the image
    // settings, and reading those as ids gave 65536, 16777216, 48, 248056...
    // for a Qwen3.5 package, which is a min_pixels value and an image token.
    let mut eos_ids = Vec::new();
    if let Some(bytes) = t.bytes(3)? {
        let mut pos = 0usize;
        while pos < bytes.len() {
            match crate::pb::read_varint(bytes, &mut pos) {
                Ok(v) => eos_ids.push(v),
                Err(_) => break,
            }
        }
    }
    let eos = special.first().cloned().unwrap_or_default();
    Ok(Tokens {
        eos,
        eot: t.str_or(5, "")?,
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
    fn parse(m: Msg<'_>) -> Result<Self> {
        Ok(Row {
            offset: m.u64_or(1, 0)?,
            size: m.u64_or(2, 0)?,
            plain: m.u64_or(3, 0)?,
            sha256: fixed32::<32>(m.bytes(4)?.unwrap_or(&[0u8; 32]))?,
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
    /// capacity row.
    ///
    /// This is the legacy manifest reader's rule. The payload-2 adapter uses
    /// the same `kv-*` classification but keeps its historical
    /// `Backing::Device{offset: 0}` for other zero-offset references, because
    /// `RequestFrame::address` resolves only `Device` and changing that for
    /// every payload-2 row would alter the staging path; see
    /// `payload2::scheduler_buffers`.
    #[must_use]
    pub fn from_reference(name: String, offset: Option<u64>, extra: Vec<u8>) -> Self {
        match offset {
            Some(offset) => Backing::Device {
                device: name,
                offset,
            },
            None if name.starts_with("kv-") => Backing::Kv { selector: name },
            None => Backing::Other { name, extra },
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
/// serving graph. `emit`-time validated only; ember refuses to execute tuning
/// graphs, so a referenced binding is a load error, not a boot step.
#[derive(Debug, Clone, Serialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TunedBinding {
    pub buffer: String,
    pub tuning_graph: String,
}

/// One serving graph from the execution manifest (`ExecutionGraph`).
#[derive(Debug, Clone, Serialize)]
pub struct ExecutionGraphRow {
    pub name: String,
    /// The wire kind string (`decode`, `prefill`,...). Not used for dispatch.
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
    /// Serving graphs (`Execution.graphs`), including any tuning graphs.
    pub graphs: Vec<ExecutionGraphRow>,
    /// Startup tuning producers (`Execution.tuning_graphs`).
    pub tuning_graphs: Vec<TuningGraphRow>,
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
    fn parse(message: Msg<'_>) -> Result<Self> {
        let flags = u32::try_from(message.u64_or(1, 0)?)
            .map_err(|_| Error::Manifest("CUDA context flags exceed int32".into()))?;
        let cache = u32::try_from(message.u64_or(2, 0)?)
            .map_err(|_| Error::Manifest("CUDA cache config exceeds int32".into()))?;
        let mut limits = Vec::new();
        for limit in message.msgs(3)? {
            limits.push(CudaLimit {
                id: limit.u64_or(1, 0)?,
                value: limit.u64_or(2, 0)?,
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
        let dir = Msg::new(buf);
        let bundle = dir
            .msg(2)?
            .ok_or_else(|| Error::Manifest("directory has no bundle".into()))?;
        let mut out = Self::parse_bundle(bundle)?;

        let mut table3 = Vec::new();
        for t in dir.msgs(3)? {
            for r in t.msgs(1)? {
                table3.push(Row::parse(r)?);
            }
        }
        let mut table4 = Vec::new();
        for t in dir.msgs(4)? {
            for r in t.msgs(1)? {
                table4.push(Row::parse(r)?);
            }
        }
        let footer_msg = dir.msg(5)?.unwrap_or(Msg::new(&[]));
        out.table3 = table3;
        out.table4 = table4;
        out.footer = Footer {
            total: footer_msg.u64_or(1, 0)?,
            hash: fixed32::<32>(footer_msg.bytes(2)?.unwrap_or(&[0u8; 32]))?,
            external: footer_msg.u64_or(3, 0)?,
        };
        Ok(out)
    }

    /// Parse the `BundleIndex` itself (bundle field 2 of either format's rank
    /// record). Format 6 carries no manifest-level tables or footer, so those
    /// stay empty here.
    pub fn parse_bundle(bundle: Msg<'_>) -> Result<Self> {
        let magic = bundle.bytes(1)?.unwrap_or(&[]).to_vec();

        let context = CudaContext::parse(
            bundle
                .msg(8)?
                .ok_or_else(|| Error::Manifest("bundle has no CUDA context".into()))?,
        )?;

        let mut reservations = Vec::new();
        for r in bundle.msgs(6)? {
            reservations.push(Reservation {
                base: r.u64_or(1, 0)?,
                size: r.u64_or(2, 0)?,
            });
        }

        let scheduler = match bundle.msg(7)? {
            Some(l) => {
                let mut buffers = Vec::new();
                for b in l.msgs(4)? {
                    let backing = match b.msg(6)? {
                        Some(bk) => Backing::from_reference(
                            bk.str_or(1, "")?,
                            bk.u64(2)?,
                            bk.bytes(3)?.unwrap_or(&[]).to_vec(),
                        ),
                        None => Backing::Other {
                            name: String::new(),
                            extra: Vec::new(),
                        },
                    };
                    buffers.push(SchedulerBuffer {
                        name: b.str_or(1, "")?,
                        capacity: b.u64_or(2, 0)?,
                        dtype: b.str_or(3, "")?,
                        shape: b.packed_varints(4)?,
                        layout: b.packed_varints(5)?,
                        backing,
                    });
                }
                Some(SchedulerLayout {
                    abi_version: l.u64_or(1, 0)?,
                    concurrency: l.u64_or(2, 0)?,
                    state_pool_bytes: l.u64_or(3, 0)?,
                    buffers,
                    graphs: Vec::new(),
                    tuning_graphs: Vec::new(),
                })
            }
            None => None,
        };

        let mut devices = Vec::new();
        for d in bundle.msgs(2)? {
            let mut extents = Vec::new();
            for e in d.msgs(5)? {
                extents.push(Extent {
                    dst_offset: e.u64_or(1, 0)?,
                    length: e.u64_or(2, 0)?,
                });
            }
            devices.push(Device {
                name: d.str_or(1, "")?,
                size: d.u64_or(2, 0)?,
                size2: d.u64_or(3, 0)?,
                storage: d.str_or(4, "")?,
                extents,
                va: d.u64_or(7, 0)?,
                // The legacy bundle has no `memory` field: every allocation it
                // describes is a device allocation.
                memory: Memory::Device,
                relocations: 0,
            });
        }

        let mut modules = Vec::new();
        for m in bundle.msgs(3)? {
            let mut globals = Vec::new();
            for g in m.msgs(3)? {
                globals.push(Global {
                    symbol: g.str_or(1, "")?,
                    file: g.str_or(2, "")?,
                    size: g.u64_or(3, 0)?,
                });
            }
            modules.push(ModuleResource {
                name: m.str_or(1, "")?,
                cubin: m.str_or(2, "")?,
                globals,
            });
        }

        let mut catalog = Vec::new();
        for c in bundle.msgs(4)? {
            let mut attrs = Vec::new();
            for a in c.msgs(4)? {
                attrs.push(Attribute {
                    id: a.u64_or(1, 0)? as u32,
                    // A protobuf `int32` is a sign-extended varint: `as i32`
                    // recovers the signed value.
                    value: a.u64_or(2, 0)? as i32,
                });
            }
            catalog.push(CatalogRow {
                module: c.str_or(1, "")?,
                function: c.str_or(2, "")?,
                kinds: c
                    .bytes(3)?
                    .unwrap_or(&[])
                    .iter()
                    .map(|b| u32::from(*b))
                    .collect(),
                attrs,
            });
        }

        let mut graphs = Vec::new();
        for g in bundle.msgs(5)? {
            graphs.push(GraphRow {
                name: g.str_or(1, "")?,
                kind: g.u64_or(2, 0)?,
                flags: None,
                file: g.str_or(3, "")?,
                non_edge_records: g.u64_or(4, 0)?,
                edge_records: g.u64_or(5, 0)?,
                kernel_ids: g.bytes(6)?.unwrap_or(&[]).to_vec(),
            });
        }

        let mut files = Vec::new();
        for f in bundle.msgs(9)? {
            let loc = f.msg(2)?.unwrap_or(Msg::new(&[]));
            files.push(FileRow {
                name: f.str_or(1, "")?,
                offset: loc.u64_or(1, 0)?,
                size: loc.u64_or(2, 0)?,
            });
        }

        Ok(Directory {
            magic,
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
mod tests {
    use super::*;
    use crate::pb::{put_bytes, put_msg, put_str, put_u64};

    /// A tensor-parallel package: one directory record per rank, the rank index
    /// inside the payload (absent for rank 0), plus the section-3 shard table a
    /// multi-file container uses. Shape taken from the official
    /// DeepSeek-V4.1-Flash-1017-FLARE gb202 package.
    #[test]
    fn a_grammar_capability_is_decoded_and_validated() {
        fn body(schema: Option<&[u8]>) -> Vec<u8> {
            let mut body = Vec::new();
            put_u64(&mut body, 1, 1);
            put_u64(&mut body, 2, 1);
            put_u64(&mut body, 3, 7_760);
            put_u64(&mut body, 4, 1);
            if let Some(schema) = schema {
                put_bytes(&mut body, 5, schema);
            }
            body
        }
        fn facts(body: &[u8]) -> Vec<u8> {
            let mut facts = Vec::new();
            put_msg(&mut facts, 12, body);
            facts
        }

        // Field 5 absent: the old claim still parses and pins no schema.
        let parsed = Facts::parse(&facts(&body(None))).unwrap().grammar.unwrap();
        assert_eq!(parsed.mask_words, 7_760);
        assert_eq!(parsed.consumer, 1);
        assert_eq!(parsed.schema_sha256, None);

        // Field 5 present: exactly 32 bytes become the pinned digest.
        let digest = [0x5au8; 32];
        let parsed = Facts::parse(&facts(&body(Some(&digest))))
            .unwrap()
            .grammar
            .unwrap();
        assert_eq!(parsed.schema_sha256, Some(digest));
        let json = serde_json::to_value(parsed).unwrap();
        assert_eq!(json["mask_words"], 7_760);
        let pinned = json["schema_sha256"].as_array().unwrap();
        assert_eq!(pinned.len(), 32);
        assert!(pinned.iter().all(|b| b.as_u64() == Some(0x5a)));

        // Any other length, or a non-bytes value, is a manifest error naming
        // the field; the byte length is part of the schema, so 31 and 33 both
        // fail.
        for len in [31usize, 33] {
            let err = Facts::parse(&facts(&body(Some(&vec![0u8; len]))))
                .unwrap_err()
                .to_string();
            assert!(err.contains("schema_sha256"), "{err}");
        }
        let mut non_bytes = body(None);
        put_u64(&mut non_bytes, 5, 32);
        let err = Facts::parse(&facts(&non_bytes)).unwrap_err().to_string();
        assert!(err.contains("schema_sha256"), "{err}");

        for (field, value) in [(1u32, 2u64), (2, 0), (4, 2)] {
            let mut body = Vec::new();
            for (id, v) in [(1u32, 1u64), (2, 1), (3, 7_760), (4, 1)] {
                put_u64(&mut body, id, if id == field { value } else { v });
            }
            let mut buf = Vec::new();
            put_msg(&mut buf, 12, &body);
            let err = Facts::parse(&buf).unwrap_err().to_string();
            assert!(err.contains("grammar capability"), "{err}");
        }
    }

    fn synthetic_tp4() -> Vec<u8> {
        let mut man = Vec::new();
        put_u64(&mut man, 1, 4); // version
        put_bytes(&mut man, 2, &[0x11; 32]); // package id
        put_bytes(&mut man, 3, &[0x22; 32]); // key fingerprint

        // Section 1/2 payloads are irrelevant here; sections must exist.
        for id in [1u64, 2] {
            let mut body = Vec::new();
            put_u64(&mut body, 1, id);
            put_bytes(&mut body, 2, &[0u8; 4]);
            put_msg(&mut man, 4, &body);
        }

        // Section 3 (signed): total, sha256, then one record per shard.
        let mut sec3 = Vec::new();
        put_u64(&mut sec3, 1, 202_758_034_112);
        put_bytes(&mut sec3, 2, &[0x33; 32]);
        for (size, name) in [
            (98_305_579_008u64, "pkg-data-01-of-08.safetensors"),
            (3_072_049_344, "pkg-data-02-of-08.safetensors"),
            (98_308_270_592, "pkg-data-03-of-08.safetensors"),
            (3_072_135_168, "pkg-data-04-of-08.safetensors"),
        ] {
            let mut sh = Vec::new();
            put_u64(&mut sh, 2, size);
            put_str(&mut sh, 3, name);
            put_msg(&mut sec3, 4, &sh);
        }
        let mut rec = Vec::new();
        put_u64(&mut rec, 1, 3);
        put_bytes(&mut rec, 2, &sec3);
        put_bytes(&mut rec, 3, &[0u8; 64]);
        put_msg(&mut man, 4, &rec);

        // One directory record per rank: payload = {rank (omitted for 0), bundle}.
        for rank in 0..4u64 {
            let mut bundle = Vec::new();
            put_bytes(&mut bundle, 1, b"\x0c\x00");
            put_msg(&mut bundle, 8, &[]);
            let mut payload = Vec::new();
            if rank > 0 {
                put_u64(&mut payload, 1, rank);
            }
            put_msg(&mut payload, 2, &bundle);
            let mut rec = Vec::new();
            put_u64(&mut rec, 1, 4);
            put_bytes(&mut rec, 2, &payload);
            put_bytes(&mut rec, 3, &[0u8; 64]);
            put_msg(&mut man, 5, &rec);
        }
        man
    }

    #[test]
    fn tensor_parallel_package_reports_ranks_and_shards() {
        let raw = synthetic_tp4();
        let man = Manifest::parse(&raw).unwrap();
        assert_eq!(man.ranks(), 4);
        let idx: Vec<u64> = man
            .directories()
            .iter()
            .map(|(r, _)| r.unwrap_or(0))
            .collect();
        assert_eq!(idx, vec![0, 1, 2, 3]);

        let ext = man.external().unwrap();
        assert_eq!(ext.size, 202_758_034_112);
        assert_eq!(ext.shards.len(), 4);
        assert_eq!(ext.shards[0].size, 98_305_579_008);
        assert_eq!(ext.shards[0].name, "pkg-data-01-of-08.safetensors");
        assert_eq!(
            ext.shards.iter().map(|s| s.size).sum::<u64>(),
            ext.size,
            "the declared shard sizes account for the whole payload"
        );
    }

    #[test]
    fn single_gpu_package_has_one_directory_and_no_shards() {
        let raw = synthetic_tp4();
        // Rebuild with only rank 0 and no section 3 shard records.
        let mut man = Vec::new();
        put_u64(&mut man, 1, 4);
        put_bytes(&mut man, 2, &[0x11; 32]);
        put_bytes(&mut man, 3, &[0x22; 32]);
        for id in [1u64, 2, 3] {
            let mut body = Vec::new();
            put_u64(&mut body, 1, id);
            // Section 3 is the payload description; an empty message is a valid
            // "one file, no shards" statement.
            put_bytes(&mut body, 2, &[0x08, 0x00]);
            put_msg(&mut man, 4, &body);
        }
        let mut bundle = Vec::new();
        put_bytes(&mut bundle, 1, b"\x0c\x00");
        put_msg(&mut bundle, 8, &[]);
        let mut payload = Vec::new();
        put_msg(&mut payload, 2, &bundle);
        let mut rec = Vec::new();
        put_u64(&mut rec, 1, 4);
        put_bytes(&mut rec, 2, &payload);
        put_bytes(&mut rec, 3, &[0u8; 64]);
        put_msg(&mut man, 5, &rec);

        let m = Manifest::parse(&man).unwrap();
        assert_eq!(m.ranks(), 1);
        assert_eq!(m.directories()[0].0, None);
        assert!(m.external().unwrap().shards.is_empty());
        let _ = raw;
    }

    // ---------------------------------------------------------- assets

    fn digest(bytes: &[u8]) -> [u8; 32] {
        use sha2::Digest;
        sha2::Sha256::digest(bytes).into()
    }

    fn asset_record(name: &str, offset: u64, size: u64, sha: &[u8; 32]) -> Vec<u8> {
        asset_record_sha(name, offset, size, &hex::encode(sha))
    }

    fn span(offset: u64, size: u64) -> Vec<u8> {
        let mut span = Vec::new();
        put_u64(&mut span, 1, offset);
        put_u64(&mut span, 2, size);
        span
    }

    fn asset_record_full(name: &str, span: Option<&[u8]>, sha: Option<&[u8]>) -> Vec<u8> {
        let mut asset = Vec::new();
        put_str(&mut asset, 1, name);
        if let Some(span) = span {
            put_msg(&mut asset, 2, span);
        }
        if let Some(sha) = sha {
            // An absent digest is a missing field; a present one is a string.
            // The schema calls this field `sha256`, not `bytes`, but protobuf
            // wire type 2 is identical. Keep raw bytes so non-UTF-8 is
            // representable.
            put_bytes(&mut asset, 3, sha);
        }
        asset
    }

    fn asset_record_sha(name: &str, offset: u64, size: u64, sha: &str) -> Vec<u8> {
        asset_record_full(name, Some(&span(offset, size)), Some(sha.as_bytes()))
    }

    fn asset_record_with_filename(
        name: &str,
        offset: u64,
        size: u64,
        filename: &str,
        sha: &[u8; 32],
    ) -> Vec<u8> {
        let mut payload = span(offset, size);
        put_str(&mut payload, 3, filename);
        asset_record_full(name, Some(&payload), Some(hex::encode(sha).as_bytes()))
    }

    fn section_payload(id: u64, payload: &[u8]) -> Vec<u8> {
        let mut rec = Vec::new();
        put_u64(&mut rec, 1, id);
        put_bytes(&mut rec, 2, payload);
        rec
    }

    fn manifest(sec1: &[u8], sec2: &[u8]) -> Vec<u8> {
        let mut man = Vec::new();
        put_u64(&mut man, 1, 4);
        put_bytes(&mut man, 2, &[0x11; 32]);
        put_bytes(&mut man, 3, &[0x22; 32]);
        for (id, payload) in [(1u64, sec1), (2, sec2), (3, &[][..]), (4, &[][..])] {
            put_msg(&mut man, 4, &section_payload(id, payload));
        }
        man
    }

    fn section1(assets: &[Vec<u8>]) -> Vec<u8> {
        let mut info = Vec::new();
        put_u64(&mut info, 1, 1);
        for asset in assets {
            put_msg(&mut info, 5, asset);
        }
        let mut sec = Vec::new();
        put_msg(&mut sec, 1, &info);
        sec
    }

    fn digest_row(offset: u64, size: u64, plain: u64, sha: &[u8; 32]) -> Vec<u8> {
        let mut row = Vec::new();
        put_u64(&mut row, 1, offset);
        put_u64(&mut row, 2, size);
        put_u64(&mut row, 3, plain);
        put_bytes(&mut row, 4, sha);
        row
    }

    fn section2(rows: &[Vec<u8>]) -> Vec<u8> {
        let mut sec = Vec::new();
        for row in rows {
            put_msg(&mut sec, 1, row);
        }
        sec
    }

    #[test]
    fn assets_join_info_blobs_and_section_two() {
        let sha = digest(b"asset");
        let raw = manifest(
            &section1(&[asset_record("tokenizer", 2, 5, &sha)]),
            &section2(&[digest_row(2, 5, 5, &sha)]),
        );
        let man = Manifest::parse(&raw).unwrap();
        let rows = man.verify_rows().unwrap();
        assert_eq!(rows.len(), 1, "section 2 is a flat repeated row");
        let assets = man.assets().unwrap();
        assert_eq!(assets.len(), 1);
        assert_eq!(assets[0].name, "tokenizer");
        assert_eq!(assets[0].offset, 2);
        assert_eq!(assets[0].size, 5);
        assert_eq!(assets[0].sha256, hex::encode(sha));
        assert_eq!(assets[0].digest().unwrap(), sha);
        assert_eq!(man.asset("tokenizer").unwrap(), assets[0]);
        assert_eq!(man.facts().unwrap().info.assets().len(), 1);
    }

    #[test]
    fn duplicate_asset_names_are_rejected() {
        let sha = digest(b"x");
        let raw = manifest(
            &section1(&[
                asset_record("tokenizer", 0, 1, &sha),
                asset_record("tokenizer", 1, 1, &sha),
            ]),
            &section2(&[]),
        );
        let err = Manifest::parse(&raw).unwrap().assets().unwrap_err();
        assert!(
            err.to_string().contains("duplicate asset name tokenizer"),
            "{err}"
        );
    }

    #[test]
    fn conflicting_section_two_digest_is_rejected() {
        let raw = manifest(
            &section1(&[asset_record("tokenizer", 0, 2, &digest(b"ok"))]),
            &section2(&[digest_row(0, 2, 2, &digest(b"no"))]),
        );
        let err = Manifest::parse(&raw).unwrap().assets().unwrap_err();
        assert!(err.to_string().contains("digest conflicts"), "{err}");
    }

    #[test]
    fn an_unknown_asset_name_is_rejected_in_the_legacy_carrier_too() {
        let sha = digest(b"x");
        let raw = manifest(
            &section1(&[asset_record("vision", 0, 1, &sha)]),
            &section2(&[digest_row(0, 1, 1, &sha)]),
        );
        let err = Manifest::parse(&raw).unwrap().assets().unwrap_err();
        assert!(
            err.to_string()
                .contains("unsupported runtime frontend asset \"vision\""),
            "{err}"
        );
    }

    #[test]
    fn section_two_must_name_every_asset() {
        let raw = manifest(
            &section1(&[asset_record("tokenizer", 0, 2, &digest(b"ok"))]),
            &section2(&[]),
        );
        let err = Manifest::parse(&raw).unwrap().assets().unwrap_err();
        assert!(err.to_string().contains("has no digest row"), "{err}");
    }

    #[test]
    fn section_two_row_without_an_asset_is_rejected() {
        let raw = manifest(
            &section1(&[]),
            &section2(&[digest_row(7, 3, 3, &digest(b"abc"))]),
        );
        let err = Manifest::parse(&raw).unwrap().assets().unwrap_err();
        assert!(err.to_string().contains("names no asset"), "{err}");
    }

    #[test]
    fn section_two_plain_length_must_match_the_asset() {
        let raw = manifest(
            &section1(&[asset_record("tokenizer", 0, 2, &digest(b"ok"))]),
            &section2(&[digest_row(0, 2, 3, &digest(b"ok"))]),
        );
        let err = Manifest::parse(&raw).unwrap().assets().unwrap_err();
        assert!(err.to_string().contains("plain length"), "{err}");
    }

    #[test]
    fn asset_with_a_non_empty_filename_is_rejected() {
        let raw = manifest(
            &section1(&[asset_record_with_filename(
                "tokenizer",
                0,
                1,
                "part.safetensors",
                &digest(b"x"),
            )]),
            &section2(&[]),
        );
        let err = Manifest::parse(&raw).unwrap().assets().unwrap_err();
        assert!(err.to_string().contains("payload file"), "{err}");
    }

    #[test]
    fn asset_without_a_payload_span_is_rejected() {
        let raw = manifest(
            &section1(&[asset_record_full(
                "tokenizer",
                None,
                Some(hex::encode(digest(b"x")).as_bytes()),
            )]),
            &section2(&[]),
        );
        let err = Manifest::parse(&raw).unwrap().assets().unwrap_err();
        assert!(err.to_string().contains("no payload span"), "{err}");
    }

    #[test]
    fn asset_without_a_digest_is_rejected() {
        let raw = manifest(
            &section1(&[asset_record_full("tokenizer", Some(&span(0, 1)), None)]),
            &section2(&[]),
        );
        let err = Manifest::parse(&raw).unwrap().assets().unwrap_err();
        assert!(err.to_string().contains("no sha256"), "{err}");
    }

    #[test]
    fn asset_with_a_non_utf8_digest_is_rejected() {
        let raw = manifest(
            &section1(&[asset_record_full(
                "tokenizer",
                Some(&span(0, 1)),
                Some(&[0xff, 0xfe]),
            )]),
            &section2(&[]),
        );
        let err = Manifest::parse(&raw).unwrap().assets().unwrap_err();
        assert!(err.to_string().contains("not UTF-8"), "{err}");
    }

    #[test]
    fn asset_with_an_empty_name_is_rejected() {
        let raw = manifest(
            &section1(&[asset_record("", 0, 1, &digest(b"x"))]),
            &section2(&[]),
        );
        let err = Manifest::parse(&raw).unwrap().assets().unwrap_err();
        assert!(err.to_string().contains("empty name"), "{err}");
    }

    #[test]
    fn duplicate_digest_rows_for_one_span_are_rejected() {
        let sha = digest(b"ok");
        let raw = manifest(
            &section1(&[asset_record("tokenizer", 0, 2, &sha)]),
            &section2(&[digest_row(0, 2, 2, &sha), digest_row(0, 2, 2, &sha)]),
        );
        let err = Manifest::parse(&raw).unwrap().assets().unwrap_err();
        assert!(
            err.to_string().contains("more than one digest row"),
            "{err}"
        );
    }

    #[test]
    fn malformed_asset_digest_is_rejected() {
        let raw = manifest(
            &section1(&[asset_record_sha("tokenizer", 0, 1, "zz")]),
            &section2(&[]),
        );
        let err = Manifest::parse(&raw).unwrap().assets().unwrap_err();
        assert!(err.to_string().contains("64 hex characters"), "{err}");
    }

    #[test]
    fn overflowing_asset_span_is_rejected() {
        let raw = manifest(
            &section1(&[asset_record("tokenizer", u64::MAX, 2, &digest(b"x"))]),
            &section2(&[]),
        );
        let err = Manifest::parse(&raw).unwrap().assets().unwrap_err();
        assert!(err.to_string().contains("overflows u64"), "{err}");
    }

    #[test]
    fn package_without_assets_has_an_empty_table() {
        let raw = manifest(&section1(&[]), &section2(&[]));
        let man = Manifest::parse(&raw).unwrap();
        assert!(man.verify_rows().unwrap().is_empty());
        assert!(man.assets().unwrap().is_empty());
        assert!(man.asset("tokenizer").is_err());
    }

    #[test]
    fn bundle_context_is_required() {
        let err = Directory::parse_bundle(Msg::new(&[])).unwrap_err();
        assert!(
            err.to_string().contains("bundle has no CUDA context"),
            "{err}"
        );
    }

    #[test]
    fn bundle_context_decodes_flags_cache_and_limits() {
        let mut context = Vec::new();
        put_u64(&mut context, 1, 24);
        put_u64(&mut context, 2, 2);
        let mut limit = Vec::new();
        put_u64(&mut limit, 2, 1024); // omitted id defaults to stack size (0)
        put_msg(&mut context, 3, &limit);
        let mut limit = Vec::new();
        put_u64(&mut limit, 1, 6);
        put_u64(&mut limit, 2, 25_165_824);
        put_msg(&mut context, 3, &limit);
        let mut bundle = Vec::new();
        put_msg(&mut bundle, 8, &context);

        let dir = Directory::parse_bundle(Msg::new(&bundle)).unwrap();
        assert_eq!(dir.context.flags, 24);
        assert_eq!(dir.context.cache, 2);
        assert_eq!(
            dir.context.limits,
            vec![
                CudaLimit { id: 0, value: 1024 },
                CudaLimit {
                    id: 6,
                    value: 25_165_824
                },
            ]
        );
    }

    #[test]
    fn bundle_context_summary_names_the_applied_configuration() {
        let context = CudaContext {
            flags: 24,
            cache: 3,
            limits: vec![
                CudaLimit { id: 0, value: 1024 },
                CudaLimit {
                    id: 6,
                    value: 25_165_824,
                },
            ],
        };
        assert_eq!(
            context.summary(),
            "flags 24 cache prefer-equal limits stack-size=1024,persisting-l2-cache-size=25165824"
        );
        assert_eq!(
            CudaContext::default().summary(),
            "flags 0 cache prefer-none limits none"
        );
    }

    #[test]
    fn bundle_context_rejects_unsupported_cuda_enums() {
        let mut context = Vec::new();
        put_u64(&mut context, 2, 4);
        let mut bundle = Vec::new();
        put_msg(&mut bundle, 8, &context);
        assert!(Directory::parse_bundle(Msg::new(&bundle)).is_err());

        let mut context = Vec::new();
        let mut limit = Vec::new();
        put_u64(&mut limit, 1, 7);
        put_u64(&mut limit, 2, 1);
        put_msg(&mut context, 3, &limit);
        let mut bundle = Vec::new();
        put_msg(&mut bundle, 8, &context);
        assert!(Directory::parse_bundle(Msg::new(&bundle)).is_err());
    }

    #[test]
    fn gb202_context_matches_the_pinned_package() {
        let raw = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/gb202-manifest.bin"
        ))
        .unwrap();
        let context = Manifest::parse(&raw).unwrap().directory().unwrap().context;
        assert_eq!(context.flags, 24);
        assert_eq!(context.cache, 0);
        assert_eq!(
            context.limits,
            vec![
                CudaLimit { id: 0, value: 1024 },
                CudaLimit {
                    id: 1,
                    value: 9_240_576
                },
                CudaLimit {
                    id: 2,
                    value: 8_388_608
                },
                CudaLimit { id: 4, value: 2048 },
                CudaLimit { id: 5, value: 64 },
                CudaLimit {
                    id: 6,
                    value: 25_165_824
                },
            ]
        );
    }

    #[test]
    fn gb202_assets_match_the_section_two_digests() {
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
        let raw = std::fs::read(format!("{base}/gb202-manifest.bin")).unwrap();
        let man = Manifest::parse(&raw).unwrap();
        let rows = man.verify_rows().unwrap();
        assert_eq!(rows.len(), 2, "chat_template and tokenizer");
        let assets = man.assets().unwrap();
        assert_eq!(
            assets.iter().map(|a| a.name.as_str()).collect::<Vec<_>>(),
            vec!["chat_template", "tokenizer"]
        );
        for (asset, row) in assets.iter().zip(&rows) {
            assert_eq!(asset.offset, row.offset);
            assert_eq!(asset.size, row.size);
            assert_eq!(asset.digest().unwrap(), row.sha256);
        }
    }
    /// The official package record is `DefaultSamplingParameters`
    /// (`helios/proto/runtime_package.proto:423-451`, commit `18b16e17`):
    /// eight scalar fields and optional ranges. `top_k` is an `int32`, so the
    /// `-1` keep-all sentinel arrives as a sign-extended varint. DSV41's
    /// declared ranges (`deepseek41/recipe.py:55-56`) must survive the parse.
    #[test]
    fn sampling_decodes_the_signed_top_k_and_declared_ranges() {
        use crate::pb::put_f32;
        let mut sampling = Vec::new();
        put_u64(&mut sampling, 1, 42); // seed
        put_f32(&mut sampling, 2, 1.0); // temperature
        put_u64(&mut sampling, 3, u64::MAX); // int32 top_k = -1
        put_f32(&mut sampling, 4, 1.0); // top_p
        put_f32(&mut sampling, 5, 0.0); // min_p
        put_f32(&mut sampling, 6, 1.0); // repetition_penalty
        put_f32(&mut sampling, 7, 0.0); // presence_penalty
        put_f32(&mut sampling, 8, 0.0); // frequency_penalty
        let mut ranges = Vec::new();
        let mut top_p = Vec::new();
        put_f32(&mut top_p, 1, 0.95);
        put_f32(&mut top_p, 2, 1.0);
        put_msg(&mut ranges, 3, &top_p); // SamplingRanges.top_p
        let mut repetition = Vec::new();
        put_f32(&mut repetition, 1, 1.0);
        put_f32(&mut repetition, 2, 1.1);
        put_msg(&mut ranges, 5, &repetition); // repetition_penalty
        put_msg(&mut sampling, 9, &ranges);
        let parsed = sampling_of(crate::pb::Msg::new(&sampling)).expect("official record parses");
        assert_eq!(parsed.seed, 42);
        assert_eq!(parsed.top_k, -1);
        assert_eq!(parsed.temperature, 1.0);
        assert_eq!(parsed.top_p, 1.0);
        assert_eq!(parsed.repeat_penalty, 1.0);
        assert_eq!(
            parsed.ranges.top_p,
            Some(SamplingRange {
                min: 0.95,
                max: 1.0
            })
        );
        assert_eq!(
            parsed.ranges.repetition_penalty,
            Some(SamplingRange { min: 1.0, max: 1.1 })
        );
        assert!(parsed.ranges.temperature.is_none());
    }

    /// A declared `temperature` range (field 1) survives the package decode and
    /// reaches the resolver's refusal, so the client contract is shown to come
    /// from a package rather than a test-injected record.
    #[test]
    fn a_declared_temperature_range_is_decoded_and_refuses_outside_values() {
        use crate::pb::put_f32;
        let mut sampling = Vec::new();
        put_u64(&mut sampling, 1, 0); // seed
        put_f32(&mut sampling, 2, 1.0); // temperature
        put_u64(&mut sampling, 3, u64::MAX); // top_k -1
        put_f32(&mut sampling, 4, 1.0); // top_p
        put_f32(&mut sampling, 5, 0.0); // min_p
        put_f32(&mut sampling, 6, 1.0); // repetition_penalty
        put_f32(&mut sampling, 7, 0.0); // presence_penalty
        put_f32(&mut sampling, 8, 0.0); // frequency_penalty
        let mut ranges = Vec::new();
        let mut temperature = Vec::new();
        put_f32(&mut temperature, 1, 0.01);
        put_f32(&mut temperature, 2, 2.0);
        put_msg(&mut ranges, 1, &temperature); // SamplingRanges.temperature
        put_msg(&mut sampling, 9, &ranges);
        let parsed = sampling_of(crate::pb::Msg::new(&sampling)).expect("temperature range parses");
        assert_eq!(
            parsed.ranges.temperature,
            Some(SamplingRange {
                min: 0.01,
                max: 2.0
            })
        );
        let policy = crate::sampling::SamplingPolicy::package(parsed);
        let refused = policy
            .resolve(&crate::sampling::SamplingRequest {
                temperature: Some(2.5),
                ..crate::sampling::SamplingRequest::default()
            })
            .expect_err("2.5 is outside the decoded window");
        assert_eq!(
            refused,
            "temperature = 2.5 is outside the supported range 0.01..=2.0 \
             (0 resolves to the window minimum)"
        );
    }

    /// An absent `min`/`max` inside a present range is a malformed package, not
    /// a zero bound (`helios/src/runtime_package/protobuf.rs:83-107`).
    #[test]
    fn a_sampling_range_missing_a_bound_is_refused() {
        use crate::pb::put_f32;
        let mut sampling = Vec::new();
        put_f32(&mut sampling, 2, 1.0);
        put_u64(&mut sampling, 3, 20);
        put_f32(&mut sampling, 4, 0.95);
        put_f32(&mut sampling, 5, 0.0);
        put_f32(&mut sampling, 6, 1.0);
        put_f32(&mut sampling, 7, 0.0);
        put_f32(&mut sampling, 8, 0.0);
        let mut ranges = Vec::new();
        let mut top_p = Vec::new();
        put_f32(&mut top_p, 1, 0.5);
        put_msg(&mut ranges, 3, &top_p);
        put_msg(&mut sampling, 9, &ranges);
        let error = sampling_of(crate::pb::Msg::new(&sampling)).expect_err("range has no max");
        assert!(format!("{error}").contains("sampling float range has no max"));
    }
}
