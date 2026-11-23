//! Portions derived from NVIDIA hyperflare-inference (Apache-2.0), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES and Flare contributors; modified.
//!
//! Format 6: the signed `ProtectedIndex` envelope.
//!
//! Format 6 is not a new graph or weight format — it wraps the same logical
//! bundle format 4 carries, but authenticates it in pieces the reader checks
//! independently (`helios/src/runtime_package/protection.rs` upstream is the
//! contract, `packager --format 6` is the producer:
//!
//! ```text
//! ProtectedIndex { version=6, package_id, signer,
//!                   groups[1..3] = PublisherMetadata | ResourceCatalog | StoredData,
//!                   ranks[] = RankProtection }
//! PublisherMetadata { index: ModelIndex, namespace, official_source,
//!                     group_hashes = sha256(groups[1..3].body), development, ranks }
//! RankProtection { rank, bundle: BundleIndex,
//!                     executables: ResourceCatalog (zstd frames),
//!                     support: ResourceCatalog (plaintext),
//!                     data: StoredData }
//! ```
//!
//! Every group is signed under `flare-package-signature-v6`. Executables are
//! independent zstd frames whose *stored* bytes are hashed per 4 MiB chunk
//! (there is no per-chunk GCM tag in this layout); support resources and assets
//! are plaintext with exactly one digest; a rank's stored data is its weights
//! range with one SHA-256. Every check here fails closed and names the group,
//! row or chunk that failed.
//!
//! The envelope is parsed natively into ember's own structures (`Facts`,
//! `Directory`, `Asset`, `Plan`); nothing is re-encoded into a format-4
//! manifest and re-parsed.

use crate::manifest::{self, Asset, BaseModel, Directory, External, Facts, Info, Plan};
use crate::pb::{Msg, Val};
use crate::{Error, Result};
use std::collections::BTreeMap;

/// Envelope version this module reads.
pub const VERSION: u64 = 6;
/// Compressed and plain resources are chunked (and hashed) at 4 MiB of
/// *stored* bytes; the AES-GCM tag of format 4 has no equivalent here.
pub const CHUNK: u64 = 4 << 20;
/// Upstream's bound on one resource's chunk count (`MAX_EXECUTABLE_CHUNKS`).
pub const MAX_CHUNKS: u64 = 1 << 20;
/// Upstream's fixed decoder window (`WINDOW_LOG`); a frame needing more is
/// rejected rather than decompressed with a maximally hostile window.
const WINDOW_LOG: u32 = 23;

// -------------------------------------------------------------- wire records

/// One signed group: `{ kind = 1; body = 2; signature = 3 }`.
#[derive(Debug, Clone)]
pub struct Group<'a> {
    pub kind: u64,
    pub body: &'a [u8],
    pub signature: [u8; 64],
}

/// One catalog row: `{ offset = 1; stored_bytes = 2; plain_bytes = 3;
/// repeated bytes sha256 = 4 }`.
#[derive(Debug, Clone)]
pub struct ProtectedResource {
    pub offset: u64,
    pub stored_bytes: u64,
    pub plain_bytes: u64,
    /// One digest per stored 4 MiB chunk for executables, exactly one for
    /// plaintext support resources.
    pub sha256: Vec<[u8; 32]>,
}

impl ProtectedResource {
    /// The catalog row's expected digest count: chunked when compressed,
    /// single when plain.
    fn expected_digests(&self, compressed: bool) -> u64 {
        if compressed {
            self.stored_bytes.div_ceil(CHUNK)
        } else {
            1
        }
    }

    fn parse(m: Msg<'_>) -> Result<Self> {
        let mut sha256 = Vec::new();
        for f in m.fields()? {
            if f.num == 4 {
                if let Val::Bytes(b) = f.value {
                    let d: [u8; 32] = b
                        .try_into()
                        .map_err(|_| Error::Manifest("resource digest is not 32 bytes".into()))?;
                    sha256.push(d);
                }
            }
        }
        Ok(ProtectedResource {
            offset: m.u64_or(1, 0)?,
            stored_bytes: m.u64_or(2, 0)?,
            plain_bytes: m.u64_or(3, 0)?,
            sha256,
        })
    }
}

/// One stored-data range: `{ nbytes = 1; sha256 = 2; offset = 3;
/// repeated Span parts = 4 }`. An empty `parts` retains the primary-file range
/// `{offset, nbytes}`.
#[derive(Debug, Clone)]
pub struct StoredData {
    pub nbytes: u64,
    pub sha256: [u8; 32],
    pub offset: u64,
    pub parts: Vec<Span>,
}

/// `Span { offset = 1; nbytes = 2; filename = 3 }`; the filename selects a
/// companion payload file and only model-index version 5 may name one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Span {
    pub offset: u64,
    pub nbytes: u64,
    pub filename: String,
}

/// One rank's protection record: bundle, its compressed executables, its
/// plaintext support resources and its stored data.
#[derive(Debug, Clone)]
pub struct RankProtection<'a> {
    pub rank: u64,
    pub bundle: &'a [u8],
    pub executables: Vec<ProtectedResource>,
    pub support: Vec<ProtectedResource>,
    pub data: StoredData,
}

/// A parsed format-6 envelope.
#[derive(Debug, Clone)]
pub struct Format6<'a> {
    pub raw: &'a [u8],
    pub package_id: [u8; 32],
    /// SHA-256 of the publisher's Ed25519 public key (same fingerprint role
    /// as format 4's `hash_b`).
    pub signer: [u8; 32],
    /// Kinds 1..3 in order: PublisherMetadata, shared ResourceCatalog, shared
    /// StoredData.
    pub groups: Vec<Group<'a>>,
    /// Kind 4, one per rank in rank order.
    pub rank_groups: Vec<Group<'a>>,
    pub namespace: String,
    pub official_source: String,
    pub development: bool,
    pub declared_ranks: u64,
    /// `ModelIndex.version`: 4 uses only the primary payload; 5 permits
    /// companion files.
    pub index_version: u64,
    /// The `ModelIndex` body (`PublisherMetadata.index`).
    pub index: &'a [u8],
    pub ranks: Vec<RankProtection<'a>>,
    /// The payload length this envelope was parsed against: the container's
    /// `flare.payload` extent, or `u64::MAX` for a bare envelope blob whose
    /// payload is not at hand.
    pub payload_len: u64,
    /// Every catalog entry (shared support, per-rank executables, per-rank
    /// support) keyed by payload offset, mirroring the reader's single map.
    pub resources: BTreeMap<u64, (bool, ProtectedResource)>,
    /// The shared stored data, then each rank's, in index order.
    pub data: Vec<StoredData>,
}

fn fixed32<const N: usize>(v: &[u8], what: &str) -> Result<[u8; N]> {
    v.try_into()
        .map_err(|_| Error::Manifest(format!("{what} must be {N} bytes, got {}", v.len())))
}

fn parse_group<'a>(m: Msg<'a>, what: &str) -> Result<Group<'a>> {
    Ok(Group {
        kind: m.u64_or(1, 0)?,
        body: m.bytes(2)?.unwrap_or(&[]),
        signature: fixed32::<64>(m.bytes(3)?.unwrap_or(&[]), &format!("{what} signature"))?,
    })
}

fn parse_catalog(body: &[u8], what: &str) -> Result<Vec<ProtectedResource>> {
    let m = Msg::new(body);
    let mut out = Vec::new();
    for (i, r) in m.msgs(1)?.into_iter().enumerate() {
        let row = ProtectedResource::parse(r)
            .map_err(|e| Error::Manifest(format!("{what} row {i}: {e}")))?;
        out.push(row);
    }
    Ok(out)
}

/// The reader's `add_catalog` checks: non-empty sizes, bounded extents, digest
/// count matching the storage layout, no duplicate offsets.
fn add_catalog(
    resources: &mut BTreeMap<u64, (bool, ProtectedResource)>,
    catalog: Vec<ProtectedResource>,
    compressed: bool,
    payload_len: u64,
    what: &str,
) -> Result<()> {
    let maximum = MAX_CHUNKS * CHUNK;
    for row in catalog {
        let count = row.expected_digests(compressed);
        let what_row = format!("{what} resource at +{}", row.offset);
        if row.plain_bytes == 0 || row.stored_bytes == 0 {
            return Err(Error::Manifest(format!("{what_row}: empty resource")));
        }
        if row.plain_bytes > maximum || row.stored_bytes > maximum {
            return Err(Error::Manifest(format!(
                "{what_row}: resource exceeds the {} GiB bound",
                maximum >> 30
            )));
        }
        if !compressed && row.stored_bytes != row.plain_bytes {
            return Err(Error::Manifest(format!(
                "{what_row}: a plaintext resource cannot store {} B of {} B",
                row.stored_bytes, row.plain_bytes
            )));
        }
        if count != row.sha256.len() as u64 {
            return Err(Error::Manifest(format!(
                "{what_row}: {} digest(s) for {} stored chunk(s)",
                row.sha256.len(),
                count
            )));
        }
        if row
            .offset
            .checked_add(row.stored_bytes)
            .is_none_or(|end| end > payload_len)
        {
            return Err(Error::Manifest(format!(
                "{what_row} (+{} B) exceeds the {} B payload",
                row.stored_bytes, payload_len
            )));
        }
        if resources.insert(row.offset, (compressed, row)).is_some() {
            return Err(Error::Manifest(format!(
                "{what_row}: a resource is already catalogued at this offset"
            )));
        }
    }
    Ok(())
}

fn parse_stored_data(body: &[u8], payload_len: u64, index_version: u64) -> Result<StoredData> {
    let m = Msg::new(body);
    let mut data = StoredData {
        nbytes: m.u64_or(1, 0)?,
        sha256: fixed32::<32>(m.bytes(2)?.unwrap_or(&[]), "stored-data sha256")?,
        offset: m.u64_or(3, 0)?,
        parts: Vec::new(),
    };
    for p in m.msgs(4)? {
        data.parts.push(Span {
            offset: p.u64_or(1, 0)?,
            nbytes: p.u64_or(2, 0)?,
            filename: p.str_or(3, "")?,
        });
    }
    if data.parts.is_empty() {
        if data
            .offset
            .checked_add(data.nbytes)
            .is_none_or(|end| end > payload_len)
        {
            return Err(Error::Manifest(format!(
                "stored data at +{} (+{} B) exceeds the {} B payload",
                data.offset, data.nbytes, payload_len
            )));
        }
        if data.nbytes > 0 {
            data.parts.push(Span {
                offset: data.offset,
                nbytes: data.nbytes,
                filename: String::new(),
            });
        }
    } else {
        let total = data
            .parts
            .iter()
            .try_fold(0u64, |sum, part| sum.checked_add(part.nbytes));
        if data.offset != 0 || total != Some(data.nbytes) {
            let counted = total.map_or_else(
                || "an overflowing total".to_string(),
                |total| format!("{total} B"),
            );
            return Err(Error::Manifest(format!(
                "stored-data parts total {counted} but the range declares {} B",
                data.nbytes
            )));
        }
    }
    for part in &data.parts {
        if !part.filename.is_empty() && index_version != 5 {
            return Err(Error::Manifest(
                "companion payload files require model index 5".into(),
            ));
        }
        if part.nbytes == 0
            || part
                .offset
                .checked_add(part.nbytes)
                .is_none_or(|end| part.filename.is_empty() && end > payload_len)
        {
            return Err(Error::Manifest(format!(
                "stored-data part at +{} (+{} B) is empty or out of range",
                part.offset, part.nbytes
            )));
        }
    }
    Ok(data)
}

impl<'a> Format6<'a> {
    /// Parse and structurally validate the envelope. Signature verification is
    /// [`Format6::verify`]; payload-extent checks use `payload_len` (pass
    /// `u64::MAX` only for a bare envelope blob with no payload to check
    /// against).
    pub fn parse(raw: &'a [u8], payload_len: u64) -> Result<Self> {
        let top = Msg::new(raw);
        let version = top.u64_or(1, 0)?;
        if version != VERSION {
            return Err(Error::Manifest(format!(
                "format-6 envelope version is {version}; this reader requires 6"
            )));
        }
        let package_id = fixed32::<32>(top.bytes(2)?.unwrap_or(&[]), "package id")?;
        let signer = fixed32::<32>(top.bytes(3)?.unwrap_or(&[]), "signer fingerprint")?;

        let mut groups = Vec::new();
        for (i, g) in top.msgs(4)?.into_iter().enumerate() {
            let group = parse_group(g, &format!("group {}", i + 1))?;
            if group.kind != i as u64 + 1 {
                return Err(Error::Manifest(format!(
                    "group {} carries kind {} (kinds must be 1..3 in order)",
                    i + 1,
                    group.kind
                )));
            }
            groups.push(group);
        }
        if groups.len() != 3 {
            return Err(Error::Manifest(format!(
                "the envelope holds {} shared group(s); format 6 requires exactly 3",
                groups.len()
            )));
        }
        let mut rank_groups = Vec::new();
        for (i, g) in top.msgs(5)?.into_iter().enumerate() {
            let group = parse_group(g, &format!("rank group {i}"))?;
            if group.kind != 4 {
                return Err(Error::Manifest(format!(
                    "rank group {i} carries kind {} (rank groups are kind 4)",
                    group.kind
                )));
            }
            rank_groups.push(group);
        }
        if rank_groups.is_empty() {
            return Err(Error::Manifest(
                "the envelope carries no rank; format 6 requires at least one".into(),
            ));
        }

        // ---- group 1: PublisherMetadata -----------------------------------
        let meta = Msg::new(groups[0].body);
        let index = meta
            .bytes(1)?
            .ok_or_else(|| Error::Manifest("the signed metadata carries no model index".into()))?;
        let namespace = meta.str_or(2, "")?;
        let official_source = meta.str_or(3, "")?;
        let development = meta.u64_or(5, 0)? != 0;
        let declared_ranks = meta.u64_or(6, 0)?;
        let mut group_hashes = Vec::new();
        for h in meta.all(4)? {
            if let Val::Bytes(b) = h {
                group_hashes.push(fixed32::<32>(b, "group hash")?);
            }
        }
        if group_hashes.len() != 2
            || group_hashes
                .iter()
                .zip(&groups[1..])
                .any(|(hash, group)| *hash != crate::crypto::sha256(group.body))
        {
            return Err(Error::Manifest(
                "group hashes do not commit to the shared catalog and stored data".into(),
            ));
        }

        let index_msg = Msg::new(index);
        let index_version = index_msg.u64_or(1, 0)?;
        if !matches!(index_version, 4 | 5) {
            return Err(Error::Manifest(format!(
                "model index version {index_version} is not supported (4 or 5)"
            )));
        }
        if !index_msg.msgs(2)?.is_empty() {
            return Err(Error::Manifest(
                "the shared model index carries rank bundles; format 6 keeps them per rank".into(),
            ));
        }
        if declared_ranks as usize != rank_groups.len() {
            return Err(Error::Manifest(format!(
                "the metadata declares {declared_ranks} rank(s) but the envelope signs {}",
                rank_groups.len()
            )));
        }

        // ---- groups 2 and 3: the shared catalog and stored data -----------
        let mut resources = BTreeMap::new();
        let shared_support = parse_catalog(groups[1].body, "shared support catalog")?;
        add_catalog(
            &mut resources,
            shared_support,
            false,
            payload_len,
            "shared support",
        )?;
        let mut data = vec![parse_stored_data(
            groups[2].body,
            payload_len,
            index_version,
        )?];

        // ---- the rank groups ----------------------------------------------
        let mut ranks = Vec::new();
        for (i, group) in rank_groups.iter().enumerate() {
            let m = Msg::new(group.body);
            let rank = m.u64_or(1, 0)?;
            let bundle = m
                .bytes(2)?
                .ok_or_else(|| Error::Manifest(format!("rank {i} carries no bundle")))?;
            let executables =
                parse_catalog(m.bytes(3)?.unwrap_or(&[]), &format!("rank {i} executables"))?;
            let support = parse_catalog(m.bytes(4)?.unwrap_or(&[]), &format!("rank {i} support"))?;
            let stored = parse_stored_data(m.bytes(5)?.unwrap_or(&[]), payload_len, index_version)?;
            if rank as usize != i {
                return Err(Error::Manifest(format!(
                    "rank group {i} declares rank {rank}; ranks must be signed in order"
                )));
            }
            add_catalog(
                &mut resources,
                executables.clone(),
                true,
                payload_len,
                "executable",
            )?;
            add_catalog(
                &mut resources,
                support.clone(),
                false,
                payload_len,
                "rank support",
            )?;
            data.push(stored);
            ranks.push(RankProtection {
                rank,
                bundle,
                executables,
                support,
                data: data[data.len() - 1].clone(),
            });
        }

        let out = Format6 {
            raw,
            package_id,
            signer,
            groups,
            rank_groups,
            namespace,
            official_source,
            development,
            declared_ranks,
            index_version,
            index,
            ranks,
            payload_len,
            resources,
            data,
        };
        out.check_abi_and_contract()?;
        Ok(out)
    }

    /// The execution-ABI and model-contract gates: format 6 requires ABI 4 and
    /// a version-2 prepared model contract, and rejects anything else by name.
    fn check_abi_and_contract(&self) -> Result<()> {
        for rank in &self.ranks {
            let bundle = Msg::new(rank.bundle);
            let execution = bundle.msg(7)?.ok_or_else(|| {
                Error::Manifest(format!(
                    "rank {} bundle has no execution block; format 6 requires ABI 4",
                    rank.rank
                ))
            })?;
            let abi = execution.u64_or(1, 0)?;
            if abi != 4 {
                return Err(Error::Manifest(format!(
                    "rank {} declares execution ABI {abi}; format 6 requires 4 \
                     (format 4 packages carry ABI 3 — re-export with --format 6)",
                    rank.rank
                )));
            }
            let dir = Directory::parse_bundle(Msg::new(rank.bundle))?;
            if dir.graphs.iter().any(|graph| graph.kind == 8) {
                let name = dir
                    .graphs
                    .iter()
                    .find(|graph| graph.kind == 8)
                    .map_or("<unnamed>", |graph| graph.name.as_str());
                return Err(Error::Manifest(format!(
                    "rank {} declares speculative graph {name:?} (operation 8); format-6 \
                     speculative execution is NOT_EXECUTED by this build and the package \
                     is refused rather than running the dense fallback silently",
                    rank.rank
                )));
            }
        }
        let contract = Msg::new(self.index)
            .msg(10)?
            .ok_or_else(|| Error::Manifest("the model index carries no serving contract".into()))?;
        let model_id = contract.str_or(1, "")?;
        if model_id.is_empty() {
            return Err(Error::Manifest(
                "the serving contract has no model id".into(),
            ));
        }
        let model = contract
            .bytes(3)?
            .ok_or_else(|| Error::Manifest("the serving contract has no model contract".into()))?;
        let version = Msg::new(model).u64_or(1, 0)?;
        if version != 2 {
            return Err(Error::Manifest(format!(
                "prepared model contract version is {version}; format 6 requires 2"
            )));
        }
        Ok(())
    }

    /// The publisher namespace/source rule, ported from the reader's
    /// `source_valid`: a development package is `local-development` in both
    /// fields; otherwise the source is a Hugging Face repository under the
    /// publisher's namespace.
    fn check_publisher_source(&self) -> Result<()> {
        let namespace = &self.namespace;
        let valid = !namespace.is_empty()
            && namespace.len() <= 96
            && namespace.as_bytes()[0].is_ascii_alphanumeric()
            && namespace
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
        if !valid {
            return Err(Error::Manifest(format!(
                "publisher namespace {namespace:?} is not a valid owner name"
            )));
        }
        let source = &self.official_source;
        let source_ok = if self.development {
            namespace == "local-development" && source == "local-development"
        } else {
            source
                .strip_prefix(&format!("https://huggingface.co/{namespace}/"))
                .is_some_and(|repository| {
                    !repository.is_empty()
                        && repository.len() <= 96
                        && repository.as_bytes()[0].is_ascii_alphanumeric()
                        && repository
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
                })
        };
        if !source_ok {
            let expected = if self.development {
                "local-development".to_string()
            } else {
                format!("https://huggingface.co/{namespace}/<repository>")
            };
            return Err(Error::Manifest(format!(
                "publisher source {source:?} is invalid for namespace {namespace:?} \
                 (expected {expected})"
            )));
        }
        Ok(())
    }

    /// Verify every group signature under the format-6 domain, then the
    /// resource-membership rules. Returns the verified group kinds.
    pub fn verify(&self, publisher_public_key: &[u8; 32]) -> Result<Vec<u64>> {
        self.check_publisher_source()?;
        let fingerprint = crate::crypto::sha256(publisher_public_key);
        if fingerprint != self.signer {
            return Err(Error::Crypto(format!(
                "publisher key fingerprint {} does not sign this package (signer {})",
                hex::encode(fingerprint),
                hex::encode(self.signer)
            )));
        }
        let mut verified = Vec::new();
        for group in self.groups.iter().chain(&self.rank_groups) {
            let label = match group.kind {
                1 => "group 1 (publisher metadata)".to_string(),
                2 => "group 2 (shared support catalog)".to_string(),
                3 => "group 3 (shared stored data)".to_string(),
                k => format!("rank group (kind {k})"),
            };
            crate::crypto::verify_group_v6(
                &self.package_id,
                &self.signer,
                group,
                publisher_public_key,
            )
            .map_err(|e| Error::Crypto(format!("{label}: {e}")))?;
            verified.push(group.kind);
        }
        self.validate_membership()?;
        Ok(verified)
    }

    /// Port of the reader's membership validation: every resource the bundle
    /// names is classified, inside the payload, non-overlapping, and not
    /// inside stored data; stored data itself is non-overlapping; no catalog
    /// row goes unreferenced.
    fn validate_membership(&self) -> Result<()> {
        // Stored-data ranges: the shared row then each rank's.
        let mut ordered_parts: Vec<Span> = Vec::new();
        for data in &self.data {
            ordered_parts.extend(data.parts.iter().cloned());
        }
        ordered_parts.sort_by_key(|p| (p.filename.clone(), p.offset));
        if ordered_parts.windows(2).any(|pair| {
            let first_end = pair[0].offset.saturating_add(pair[0].nbytes);
            pair[1].filename == pair[0].filename && pair[1].offset < first_end
        }) {
            return Err(Error::Manifest("stored-data ranges overlap".into()));
        }

        let mut spans: Vec<(u64, Span)> = Vec::new();
        let mut protected = 0usize;
        let directories: Vec<Directory> = self
            .ranks
            .iter()
            .map(|rank| Directory::parse_bundle(Msg::new(rank.bundle)))
            .collect::<Result<_>>()?;
        for (position, rank) in self.ranks.iter().enumerate() {
            let rank_dir = &directories[position];
            let mut roles: BTreeMap<String, u64> = BTreeMap::new();
            let mut add = |name: &str, kind: u64| -> Result<()> {
                match roles.insert(name.to_owned(), kind) {
                    None => Ok(()),
                    Some(old) if old == kind => Ok(()),
                    Some(old) => Err(Error::Manifest(format!(
                        "rank {}: resource {name:?} is classified both {old} and {kind}",
                        rank.rank
                    ))),
                }
            };
            for module in &rank_dir.modules {
                add(&module.cubin, 2)?;
                for global in &module.globals {
                    add(&global.file, 3)?;
                }
            }
            for graph in &rank_dir.graphs {
                add(&graph.file, 2)?;
            }
            for device in &rank_dir.devices {
                if !device.storage.is_empty() {
                    add(&device.storage, 4)?;
                }
            }
            if roles.len() != rank_dir.files.len() {
                let unclassified: Vec<&String> = rank_dir
                    .files
                    .iter()
                    .map(|f| &f.name)
                    .filter(|n| !roles.contains_key(*n))
                    .collect();
                return Err(Error::Manifest(format!(
                    "rank {} names {} file(s) but classifies {}; unclassified: {:?}",
                    rank.rank,
                    rank_dir.files.len(),
                    roles.len(),
                    unclassified
                )));
            }
            for file in &rank_dir.files {
                let Some(&kind) = roles.get(&file.name) else {
                    continue;
                };
                let span = Span {
                    offset: file.offset,
                    nbytes: file.size,
                    filename: String::new(),
                };
                if kind == 4 {
                    let owner = &self.data[position + 1];
                    if !owner.parts.iter().any(|part| {
                        part.offset
                            .checked_add(part.nbytes)
                            .is_some_and(|part_end| {
                                span.offset >= part.offset
                                    && span
                                        .offset
                                        .checked_add(span.nbytes)
                                        .is_some_and(|end| end <= part_end)
                            })
                    }) {
                        return Err(Error::Manifest(format!(
                            "rank {}: stored file {} at +{} (+{} B) is outside its \
                             signed stored-data range",
                            rank.rank, file.name, span.offset, span.nbytes
                        )));
                    }
                }
                spans.push((kind, span));
            }
        }

        // Assets must sit at a catalog row with exactly one matching digest.
        for asset in self.assets()? {
            let Some((_, entry)) = self.resources.get(&asset.offset) else {
                return Err(Error::Manifest(format!(
                    "asset {} at +{} is not covered by a signed catalog row",
                    asset.name, asset.offset
                )));
            };
            if entry.sha256.len() != 1 || hex::encode(entry.sha256[0]) != asset.sha256 {
                return Err(Error::Manifest(format!(
                    "asset {} digest differs from the publisher catalog",
                    asset.name
                )));
            }
            spans.push((
                3,
                Span {
                    offset: asset.offset,
                    nbytes: asset.size,
                    filename: String::new(),
                },
            ));
        }

        spans.sort_by_key(|(_, s)| (s.filename.clone(), s.offset));
        let mut end = 0u64;
        let mut filename = "";
        let mut primary_end = 0u64;
        for (kind, span) in &spans {
            if span.filename != filename {
                end = 0;
                filename = &span.filename;
            }
            if span.nbytes == 0 || span.offset < end {
                return Err(Error::Manifest(format!(
                    "resource at +{:#x} (+{} B) is empty or overlaps the previous resource",
                    span.offset, span.nbytes
                )));
            }
            let Some(stop) = span.offset.checked_add(span.nbytes) else {
                return Err(Error::Manifest(format!(
                    "resource at +{:#x} (+{} B) overflows the payload address space",
                    span.offset, span.nbytes
                )));
            };
            end = stop;
            if span.filename.is_empty() {
                primary_end = end;
            }
            if *kind != 4 {
                let Some((compressed, entry)) = self.resources.get(&span.offset) else {
                    return Err(Error::Manifest(format!(
                        "resource at +{:#x} is not in a signed catalog",
                        span.offset
                    )));
                };
                if *compressed != (*kind == 2) || entry.stored_bytes != span.nbytes {
                    return Err(Error::Manifest(format!(
                        "resource at +{:#x} classification mismatch: kind {kind}, \
                         catalog stores {} B",
                        span.offset, entry.stored_bytes
                    )));
                }
                if ordered_parts.iter().any(|range| {
                    range
                        .offset
                        .checked_add(range.nbytes)
                        .is_some_and(|range_end| span.offset < range_end && range.offset < end)
                }) {
                    return Err(Error::Manifest(format!(
                        "protected resource at +{:#x} lies inside stored data",
                        span.offset
                    )));
                }
                protected += 1;
            }
        }
        if protected != self.resources.len() {
            let referenced: std::collections::BTreeSet<u64> = spans
                .iter()
                .filter(|(k, _)| *k != 4)
                .map(|(_, s)| s.offset)
                .collect();
            let unreferenced: Vec<u64> = self
                .resources
                .keys()
                .filter(|offset| !referenced.contains(offset))
                .copied()
                .collect();
            return Err(Error::Manifest(format!(
                "{} catalog row(s) are referenced by no bundle or asset (offsets {:?})",
                self.resources.len() - protected,
                unreferenced
            )));
        }
        let payload_len = self.payload_len;
        if payload_len != u64::MAX && primary_end != payload_len {
            return Err(Error::Manifest(format!(
                "the primary payload holds {payload_len} B but its resources end at {primary_end} B"
            )));
        }
        Ok(())
    }

    // -------------------------------------------------------- ember views

    /// The rank-0 bundle as ember's `Directory` (allocations, scheduler,
    /// modules, catalog, graphs, file table).
    pub fn directory(&self) -> Result<Directory> {
        let rank = self
            .ranks
            .first()
            .ok_or_else(|| Error::Manifest("no rank in the envelope".into()))?;
        Directory::parse_bundle(Msg::new(rank.bundle))
    }

    /// The envelope's named assets (`ModelIndex.assets`), each checked against
    /// the signed catalog exactly as the reader checks it.
    pub fn assets(&self) -> Result<Vec<Asset>> {
        let index = Msg::new(self.index);
        let mut assets = Vec::new();
        let mut names = std::collections::HashSet::new();
        for a in index.msgs(5)? {
            let asset = Asset::parse(a)?;
            if !names.insert(asset.name.clone()) {
                return Err(Error::Manifest(format!(
                    "duplicate asset name {}",
                    asset.name
                )));
            }
            let end = asset.end()?;
            if asset.size == 0 {
                return Err(Error::Manifest(format!(
                    "asset {}: empty payload span at +{}",
                    asset.name, asset.offset
                )));
            }
            if self.payload_len != u64::MAX && end > self.payload_len {
                return Err(Error::Manifest(format!(
                    "asset {} ends at {} B but the payload is only {} B",
                    asset.name, end, self.payload_len
                )));
            }
            assets.push(asset);
        }
        Ok(assets)
    }

    /// The facts a v4 package carried in section 1, built natively from
    /// `PublisherMetadata` and the `ModelIndex`.
    pub fn facts(&self) -> Result<Facts> {
        let index = Msg::new(self.index);
        let mut info = Info {
            version: self.index_version,
            raw: self.index.to_vec(),
            frontend_raw: index.bytes(8)?.unwrap_or(&[]).to_vec(),
            ..Info::default()
        };
        for a in index.msgs(5)? {
            info.blobs.push(Asset::parse(a)?);
        }
        if let Some(s) = index.msg(7)? {
            info.sampling = Some(manifest::sampling_of(s)?);
        }
        if let Some(t) = index.msg(8)? {
            info.tokens = Some(manifest::tokens_of(t)?);
        }
        if let Some(c) = index.msg(10)? {
            let plan = match c.msg(3)? {
                Some(p) => manifest::plan_of(p)?,
                None => Plan::default(),
            };
            let mut extra = Vec::new();
            for f in c.fields()? {
                if let Some(v) = f.as_u64() {
                    if f.num >= 4 {
                        extra.push((f.num as u64, v));
                    }
                }
            }
            info.base = Some(BaseModel {
                id: c.str_or(1, "")?,
                commit: c.str_or(2, "")?,
                plan,
                max_context: c.u64_or(4, 0)?,
                prefill_chunk: c.u64_or(5, 0)?,
                pages: c.u64_or(6, 0)?,
                spec: c.str_or(14, "")?,
                arch: c.str_or(17, "")?,
                extra,
                raw: c.0.to_vec(),
            });
        }
        // The grammar claim lives in the signed metadata block (the format-6
        // equivalent of section-1 field 12); accept it from PublisherMetadata
        // or the ModelIndex so a packager that placed it in either signed
        // carrier is still read from the manifest rather than guessed.
        let meta = Msg::new(self.groups[0].body);
        let mut grammar = None;
        for message in [meta.msg(12)?, Msg::new(self.index).msg(12)?]
            .into_iter()
            .flatten()
        {
            if grammar.is_some() {
                return Err(Error::Manifest(
                    "grammar capability is declared in both signed metadata carriers".into(),
                ));
            }
            grammar = Some(manifest::GrammarCapability::parse(message)?);
        }
        Ok(Facts {
            namespace: self.namespace.clone(),
            source: self.official_source.clone(),
            hashes: Vec::new(),
            info,
            grammar,
            raw: self.groups[0].body.to_vec(),
        })
    }

    /// The signed `ServingContract` (`ModelIndex.f10`), parsed from the
    /// envelope's own `ModelIndex` bytes. Never from the file tail.
    pub fn serving_contract(&self) -> Result<crate::contract::ServingContract> {
        let index = Msg::new(self.index);
        let body = index
            .bytes(10)?
            .ok_or_else(|| Error::Manifest("the model index carries no serving contract".into()))?;
        crate::contract::ServingContract::parse_record(body)
            .ok_or_else(|| Error::Manifest("serving contract could not be parsed".into()))
    }

    /// The signed `ModelContract` (`ServingContract.f3`) with its graph
    /// contracts, cache geometry, vision capacity and frontend contract.
    pub fn model_contract(&self) -> Result<crate::contract::ModelContract> {
        let index = Msg::new(self.index);
        let contract = index
            .msg(10)?
            .ok_or_else(|| Error::Manifest("the model index carries no serving contract".into()))?;
        let body = contract
            .bytes(3)?
            .ok_or_else(|| Error::Manifest("the serving contract has no model contract".into()))?;
        crate::contract::parse_model_contract(body).ok_or_else(|| {
            Error::Manifest("the signed model contract carries no graph contracts".into())
        })
    }

    /// The signed `FrontendSettings` (`ModelIndex.f8`). Absence is the empty
    /// declaration (stop ids and image settings default), not an error.
    pub fn frontend_settings(&self) -> Result<crate::contract::FrontendSettings> {
        let index = Msg::new(self.index);
        match index.bytes(8)? {
            Some(body) => crate::contract::FrontendSettings::parse_record(body),
            None => Ok(crate::contract::FrontendSettings::default()),
        }
    }

    /// Format 6 keeps every resource in the primary payload (until model
    /// index 5 companions, which this reader does not stage): the external
    /// view is one file and no shards.
    pub fn external(&self, payload_len: u64) -> External {
        External {
            size: payload_len,
            sha256: Vec::new(),
            shards: Vec::new(),
        }
    }

    // -------------------------------------------------------- resource reads

    /// Read one catalog resource by payload offset: verify every stored-chunk
    /// digest, then decompress (executables) or return (support) the bytes.
    /// `read` supplies payload bytes at an offset.
    pub fn read_resource(
        &self,
        offset: u64,
        read: &mut dyn FnMut(u64, u64) -> Result<Vec<u8>>,
    ) -> Result<Vec<u8>> {
        let Some((compressed, entry)) = self.resources.get(&offset) else {
            return Err(Error::Manifest(format!(
                "no signed resource is catalogued at +{offset:#x}"
            )));
        };
        let stored = read(entry.offset, entry.stored_bytes).map_err(|e| {
            Error::Container(format!(
                "resource at +{offset:#x}: reading {} stored bytes: {e}",
                entry.stored_bytes
            ))
        })?;
        if *compressed {
            // One digest per stored 4 MiB chunk: the compressed stream is
            // authenticated before the decoder sees a byte of it.
            for (i, digest) in entry.sha256.iter().enumerate() {
                let start = (i as u64 * CHUNK) as usize;
                let stop = (((i as u64 + 1) * CHUNK).min(entry.stored_bytes)) as usize;
                let actual = crate::crypto::sha256(&stored[start..stop]);
                if actual != *digest {
                    return Err(Error::Crypto(format!(
                        "resource at +{offset:#x}: stored chunk {i} digest mismatch \
                         (expected {}, got {})",
                        hex::encode(digest),
                        hex::encode(actual)
                    )));
                }
            }
        } else {
            // A plaintext resource carries one digest over its whole range.
            let actual = crate::crypto::sha256(&stored);
            if entry.sha256.len() != 1 || actual != entry.sha256[0] {
                return Err(Error::Crypto(format!(
                    "resource at +{offset:#x}: plaintext digest mismatch (expected {}, got {})",
                    entry.sha256.first().map(hex::encode).unwrap_or_default(),
                    hex::encode(actual)
                )));
            }
        }
        if *compressed {
            let plain = decompress_single_frame(&stored, entry.plain_bytes)
                .map_err(|e| Error::Crypto(format!("resource at +{offset:#x}: {e}")))?;
            Ok(plain)
        } else {
            Ok(stored)
        }
    }

    /// Stream every stored-data range and verify its SHA-256. This is the
    /// weights check the reader performs at `Verify stored data`.
    pub fn verify_stored_data(
        &self,
        read: &mut dyn FnMut(u64, u64) -> Result<Vec<u8>>,
    ) -> Result<()> {
        use sha2::Digest;
        for (i, data) in self.data.iter().enumerate() {
            let what = if i == 0 { "shared" } else { "rank" };
            let mut hash = sha2::Sha256::new();
            for part in &data.parts {
                let mut pos = 0u64;
                while pos < part.nbytes {
                    let count = (part.nbytes - pos).min(CHUNK);
                    let at = part.offset.checked_add(pos).ok_or_else(|| {
                        Error::Container(format!(
                            "{what} stored data part at +{} overflows u64",
                            part.offset
                        ))
                    })?;
                    let bytes = read(at, count).map_err(|e| {
                        Error::Container(format!(
                            "{what} stored data part at +{at}: reading {count} B: {e}"
                        ))
                    })?;
                    hash.update(&bytes);
                    pos += count;
                }
            }
            let actual: [u8; 32] = hash.finalize().into();
            if actual != data.sha256 {
                return Err(Error::Crypto(format!(
                    "{what} stored-data digest mismatch (expected {}, got {})",
                    hex::encode(data.sha256),
                    hex::encode(actual)
                )));
            }
        }
        Ok(())
    }

    /// Read and fully verify every catalog resource (chunk digests, zstd
    /// frame, plain length). Returns `(offset, plain_len)` per resource.
    pub fn verify_resources(
        &self,
        read: &mut dyn FnMut(u64, u64) -> Result<Vec<u8>>,
    ) -> Result<Vec<(u64, u64)>> {
        let mut out = Vec::new();
        for (&offset, (_, entry)) in &self.resources {
            let plain = self.read_resource(offset, read)?;
            if plain.len() as u64 != entry.plain_bytes {
                return Err(Error::Crypto(format!(
                    "resource at +{offset:#x} decoded to {} B but declares {} B",
                    plain.len(),
                    entry.plain_bytes
                )));
            }
            out.push((offset, entry.plain_bytes));
        }
        Ok(out)
    }
}

/// Decode exactly one zstd frame into `expected` bytes, mirroring the
/// reader's `single_frame` decoder with its fixed window bound.
pub fn decompress_single_frame(stored: &[u8], expected: u64) -> Result<Vec<u8>> {
    use std::io::Read;
    // A catalog row is signed, but a hostile signer may still declare a
    // four-terabyte plaintext. This reader materializes a resource in memory,
    // so bound it and reserve fallibly instead of aborting on allocation.
    const MAX_DECODED: u64 = 1 << 30;
    if expected == 0 || expected > MAX_DECODED {
        return Err(Error::Crypto(format!(
            "zstd frame declares {expected} B; in-memory resources are limited to {MAX_DECODED} B"
        )));
    }
    let capacity = usize::try_from(expected)
        .map_err(|_| Error::Crypto("zstd frame is wider than the host address space".into()))?;
    let mut decoder = zstd::stream::read::Decoder::with_buffer(std::io::Cursor::new(stored))
        .map_err(|e| Error::Crypto(format!("zstd decoder failed to start: {e}")))?;
    decoder = decoder.single_frame();
    decoder
        .window_log_max(WINDOW_LOG)
        .map_err(|e| Error::Crypto(format!("zstd window rejected: {e}")))?;
    let mut plain = Vec::new();
    plain.try_reserve_exact(capacity).map_err(|e| {
        Error::Crypto(format!(
            "cannot allocate {capacity} B for a zstd frame: {e}"
        ))
    })?;
    decoder
        .by_ref()
        .take(expected + 1)
        .read_to_end(&mut plain)
        .map_err(|e| Error::Crypto(format!("zstd frame is corrupt: {e}")))?;
    if plain.len() as u64 != expected {
        return Err(Error::Crypto(format!(
            "zstd frame decoded to {} B but the catalog declares {expected} B",
            plain.len()
        )));
    }
    Ok(plain)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::pb::{put_bytes, put_msg, put_str, put_u64};
    use ed25519_dalek::{Signer, SigningKey};
    use sha2::Digest as _;

    /// Everything a minimal but fully valid format-6 package needs, small
    /// enough to build and sign in microseconds: a weights range, two zstd
    /// executables (a graph and a cubin), one plaintext asset, and a bundle
    /// whose file table names exactly those resources.
    #[allow(dead_code)]
    pub(crate) struct Fixture {
        pub payload: Vec<u8>,
        pub envelope: Vec<u8>,
        pub signing: SigningKey,
        pub weights: Vec<u8>,
        pub graph_plain: Vec<u8>,
        pub cubin_plain: Vec<u8>,
        pub asset: Vec<u8>,
        pub exe_offsets: [u64; 2],
        pub asset_offset: u64,
    }

    fn sha256(bytes: &[u8]) -> [u8; 32] {
        sha2::Sha256::digest(bytes).into()
    }

    fn chunk_digests(stored: &[u8]) -> Vec<[u8; 32]> {
        stored.chunks(CHUNK as usize).map(sha256).collect()
    }

    fn zstd_compress(plain: &[u8]) -> Vec<u8> {
        zstd::bulk::compress(plain, 3).expect("test zstd compress")
    }

    fn span(offset: u64, nbytes: u64) -> Vec<u8> {
        let mut s = Vec::new();
        put_u64(&mut s, 1, offset);
        put_u64(&mut s, 2, nbytes);
        s
    }

    fn resource_row(offset: u64, stored: u64, plain: u64, digests: &[[u8; 32]]) -> Vec<u8> {
        let mut row = Vec::new();
        put_u64(&mut row, 1, offset);
        put_u64(&mut row, 2, stored);
        put_u64(&mut row, 3, plain);
        for d in digests {
            put_bytes(&mut row, 4, d);
        }
        row
    }

    fn catalog(rows: &[Vec<u8>]) -> Vec<u8> {
        let mut c = Vec::new();
        for row in rows {
            put_msg(&mut c, 1, row);
        }
        c
    }

    fn stored_data(nbytes: u64, sha: [u8; 32], offset: u64) -> Vec<u8> {
        let mut d = Vec::new();
        put_u64(&mut d, 1, nbytes);
        put_bytes(&mut d, 2, sha.as_ref());
        put_u64(&mut d, 3, offset);
        d
    }

    /// Walk the envelope's top-level fields; returns `(field, start, end)`
    /// spans so a test can remove or patch exactly one entry.
    fn top_level_fields(buf: &[u8]) -> Vec<(u32, usize, usize)> {
        fn varint(b: &[u8], i: &mut usize) -> u64 {
            let mut v = 0u64;
            let mut shift = 0;
            while *i < b.len() {
                let x = b[*i];
                *i += 1;
                v |= ((x & 0x7f) as u64) << shift;
                if x & 0x80 == 0 {
                    break;
                }
                shift += 7;
            }
            v
        }
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < buf.len() {
            let start = i;
            let key = varint(buf, &mut i);
            let (num, wire) = ((key >> 3) as u32, (key & 7) as u32);
            match wire {
                0 => {
                    varint(buf, &mut i);
                }
                1 => i += 8,
                5 => i += 4,
                2 => {
                    let len = varint(buf, &mut i) as usize;
                    i += len;
                }
                _ => break,
            }
            out.push((num, start, i));
        }
        out
    }

    /// Build-time tamper options: each produces a correctly signed envelope
    /// (except `envelope`, which mutates the finished bytes so a signature or
    /// commitment must fail).
    /// A post-signing envelope rewriter (the tamper matrix).
    pub(crate) type EnvelopeMutate<'m> = Option<&'m dyn Fn(&mut Vec<u8>)>;

    #[derive(Default)]
    pub(crate) struct Opts<'m> {
        /// Add a correctly signed file-table row that nothing classifies.
        pub stray_file: bool,
        /// Write a wrong digest into the signed support catalog (the asset's).
        pub wrong_asset_digest: bool,
        /// Replace the asset's name (unknown-kind tests).
        pub asset_name: Option<&'static str>,
        /// Replace the asset's declared span (offset, length).
        pub asset_span: Option<(u64, u64)>,
        /// Add a second asset row with this name and span.
        pub extra_asset: Option<(&'static str, u64, u64)>,
        /// Give the asset's span a companion filename (must be refused).
        pub asset_filename: Option<&'static str>,
        /// Write no ModelIndex asset rows at all.
        pub omit_assets: bool,
        /// Rewrite the finished envelope bytes.
        pub envelope: EnvelopeMutate<'m>,
    }

    /// Build the fixture. `mutate` rewrites the finished envelope (tamper
    /// matrix); see [`Opts`] for the signed variants.
    #[allow(clippy::type_complexity)]
    pub(crate) fn build_variant(mutate: EnvelopeMutate<'_>, stray_file: bool) -> Fixture {
        build(Opts {
            stray_file,
            envelope: mutate,
            ..Opts::default()
        })
    }

    /// A fully valid **two-rank** format-6 package: two signed kind-4 groups,
    /// each with its own bundle, executables catalog, support catalog and
    /// `StoredData` range. The per-rank payload ranges are disjoint and both
    /// inside the primary payload, which is what the consumer-side rank and
    /// shard-span tests need without a 10 GB checkpoint.
    #[allow(dead_code)]
    pub(crate) fn build_two_rank() -> Fixture {
        build_two_rank_impl(0)
    }

    /// A two-rank fixture whose `StoredData` uses the explicit `parts` form
    /// (model-index 5 style) instead of the `{offset, nbytes}` shorthand.
    #[allow(dead_code)]
    pub(crate) fn build_two_rank_parts() -> Fixture {
        build_two_rank_impl(1)
    }

    /// A two-rank fixture whose primary range is split into two parts; the
    /// consumer must refuse the ambiguous span rather than collapse it.
    #[allow(dead_code)]
    pub(crate) fn build_two_rank_multipart() -> Fixture {
        build_two_rank_impl(2)
    }

    fn build_two_rank_impl(stored_form: u8) -> Fixture {
        let signing = SigningKey::from_bytes(&[7u8; 32]);
        let align = |n: u64| n.div_ceil(4096) * 4096;
        let weights = [vec![0x5au8; 4096], vec![0x6bu8; 4096]];
        let graph_plain = [
            b"rank 0 graph record blob, padded".to_vec(),
            b"rank 1 graph record blob, padded".to_vec(),
        ];
        let cubin_plain = [
            b"\x7fELF rank 0 cubin image".to_vec(),
            b"\x7fELF rank 1 cubin image".to_vec(),
        ];
        let asset = b"tokenizer-json-bytes".to_vec();
        let graph_stored = [
            zstd_compress(&graph_plain[0]),
            zstd_compress(&graph_plain[1]),
        ];
        let cubin_stored = [
            zstd_compress(&cubin_plain[0]),
            zstd_compress(&cubin_plain[1]),
        ];

        let weights_end = (weights[0].len() + weights[1].len()) as u64;
        let graph0_off = align(weights_end);
        let cubin0_off = graph0_off + align(graph_stored[0].len() as u64);
        let asset_off = cubin0_off + align(cubin_stored[0].len() as u64);
        let graph1_off = asset_off + align(asset.len() as u64);
        let cubin1_off = graph1_off + align(graph_stored[1].len() as u64);
        let payload_len = cubin1_off + cubin_stored[1].len() as u64;
        let offsets = [(graph0_off, cubin0_off), (graph1_off, cubin1_off)];

        let mut payload = vec![0u8; payload_len as usize];
        payload[..weights[0].len()].copy_from_slice(&weights[0]);
        payload[weights[0].len()..weights[0].len() + weights[1].len()].copy_from_slice(&weights[1]);
        payload[graph0_off as usize..graph0_off as usize + graph_stored[0].len()]
            .copy_from_slice(&graph_stored[0]);
        payload[cubin0_off as usize..cubin0_off as usize + cubin_stored[0].len()]
            .copy_from_slice(&cubin_stored[0]);
        payload[asset_off as usize..asset_off as usize + asset.len()].copy_from_slice(&asset);
        payload[graph1_off as usize..graph1_off as usize + graph_stored[1].len()]
            .copy_from_slice(&graph_stored[1]);
        payload[cubin1_off as usize..cubin1_off as usize + cubin_stored[1].len()]
            .copy_from_slice(&cubin_stored[1]);

        let bundle = |rank: usize| {
            let (graph_off, cubin_off) = offsets[rank];
            let mut bundle = Vec::new();
            put_bytes(&mut bundle, 1, b"\x0c\x00");
            put_msg(&mut bundle, 8, &[]);
            let mut file = Vec::new();
            put_str(&mut file, 1, "graph.bin");
            put_msg(
                &mut file,
                2,
                &span(graph_off, graph_stored[rank].len() as u64),
            );
            put_msg(&mut bundle, 9, &file);
            let mut file = Vec::new();
            put_str(&mut file, 1, "module.cubin");
            put_msg(
                &mut file,
                2,
                &span(cubin_off, cubin_stored[rank].len() as u64),
            );
            put_msg(&mut bundle, 9, &file);
            let mut module = Vec::new();
            put_str(
                &mut module,
                1,
                if rank == 0 { "module-0" } else { "module-1" },
            );
            put_str(&mut module, 2, "module.cubin");
            put_msg(&mut bundle, 3, &module);
            let mut graph = Vec::new();
            put_str(&mut graph, 1, "decode1");
            put_str(&mut graph, 3, "graph.bin");
            put_msg(&mut bundle, 5, &graph);
            let mut execution = Vec::new();
            put_u64(&mut execution, 1, 4);
            put_msg(&mut bundle, 7, &execution);
            bundle
        };

        let executables = |rank: usize| {
            let (graph_off, cubin_off) = offsets[rank];
            catalog(&[
                resource_row(
                    graph_off,
                    graph_stored[rank].len() as u64,
                    graph_plain[rank].len() as u64,
                    &chunk_digests(&graph_stored[rank]),
                ),
                resource_row(
                    cubin_off,
                    cubin_stored[rank].len() as u64,
                    cubin_plain[rank].len() as u64,
                    &chunk_digests(&cubin_stored[rank]),
                ),
            ])
        };

        let support_body = catalog(&[resource_row(
            asset_off,
            asset.len() as u64,
            asset.len() as u64,
            &[sha256(&asset)],
        )]);
        let shared_data = stored_data(0, sha256(&[]), 0);

        let mut metadata = Vec::new();
        let mut index = Vec::new();
        put_u64(&mut index, 1, 4);
        let mut asset_row = Vec::new();
        put_str(&mut asset_row, 1, "tokenizer");
        put_msg(&mut asset_row, 2, &span(asset_off, asset.len() as u64));
        put_str(&mut asset_row, 3, &hex::encode(sha256(&asset)));
        put_msg(&mut index, 5, &asset_row);
        let mut model_contract = Vec::new();
        put_u64(&mut model_contract, 1, 2);
        let mut contract = Vec::new();
        put_str(&mut contract, 1, "test/two-rank-tiny-model");
        put_str(&mut contract, 2, "identity");
        put_msg(&mut contract, 3, &model_contract);
        put_msg(&mut index, 10, &contract);
        put_msg(&mut metadata, 1, &index);
        put_str(&mut metadata, 2, "local-development");
        put_str(&mut metadata, 3, "local-development");
        put_bytes(&mut metadata, 4, sha256(&support_body).as_ref());
        put_bytes(&mut metadata, 4, sha256(&shared_data).as_ref());
        put_u64(&mut metadata, 5, 1);
        put_u64(&mut metadata, 6, 2);

        let package_id = [0x42u8; 32];
        let signer = sha256(&signing.verifying_key().to_bytes());
        let signed = |kind: u32, body: &[u8]| -> Vec<u8> {
            let mut g = Vec::new();
            put_u64(&mut g, 1, kind as u64);
            put_bytes(&mut g, 2, body);
            let message =
                crate::crypto::signature_message_v6(&package_id, &signer, kind as u64, body);
            let signature = signing.sign(&message);
            put_bytes(&mut g, 3, signature.to_bytes().as_ref());
            g
        };
        let mut envelope = Vec::new();
        put_u64(&mut envelope, 1, VERSION);
        put_bytes(&mut envelope, 2, package_id.as_ref());
        put_bytes(&mut envelope, 3, signer.as_ref());
        put_msg(&mut envelope, 4, &signed(1, &metadata));
        put_msg(&mut envelope, 4, &signed(2, &support_body));
        put_msg(&mut envelope, 4, &signed(3, &shared_data));
        for rank in 0..2usize {
            let mut body = Vec::new();
            if rank != 0 {
                put_u64(&mut body, 1, rank as u64);
            }
            put_msg(&mut body, 2, &bundle(rank));
            put_msg(&mut body, 3, &executables(rank));
            put_msg(&mut body, 4, &catalog(&[]));
            let offset = if rank == 0 {
                0
            } else {
                weights[0].len() as u64
            };
            let data = match stored_form {
                0 => stored_data(weights[rank].len() as u64, sha256(&weights[rank]), offset),
                1 => {
                    let mut data = Vec::new();
                    put_u64(&mut data, 1, weights[rank].len() as u64);
                    put_bytes(&mut data, 2, sha256(&weights[rank]).as_ref());
                    put_u64(&mut data, 3, 0);
                    put_msg(&mut data, 4, &span(offset, weights[rank].len() as u64));
                    data
                }
                _ => {
                    let half = weights[rank].len() as u64 / 2;
                    let mut data = Vec::new();
                    put_u64(&mut data, 1, weights[rank].len() as u64);
                    put_bytes(&mut data, 2, sha256(&weights[rank]).as_ref());
                    put_u64(&mut data, 3, 0);
                    put_msg(&mut data, 4, &span(offset, half));
                    put_msg(&mut data, 4, &span(offset + half, half));
                    data
                }
            };
            put_msg(&mut body, 5, &data);
            put_msg(&mut envelope, 5, &signed(4, &body));
        }

        Fixture {
            payload,
            envelope,
            signing,
            weights: weights[0].clone(),
            graph_plain: graph_plain[0].clone(),
            cubin_plain: cubin_plain[0].clone(),
            asset,
            exe_offsets: [graph0_off, cubin0_off],
            asset_offset: asset_off,
        }
    }

    pub(crate) fn build(opts: Opts<'_>) -> Fixture {
        let signing = SigningKey::from_bytes(&[7u8; 32]);
        let weights = vec![0x5au8; 8192];
        let graph_plain = b"a graph record blob, padded".to_vec();
        let cubin_plain = b"\x7fELF cubin image".to_vec();
        let asset = b"tokenizer-json-bytes".to_vec();

        let align = |n: u64| n.div_ceil(4096) * 4096;
        let exe0 = align(weights.len() as u64);
        let graph_stored = zstd_compress(&graph_plain);
        let cubin_stored = zstd_compress(&cubin_plain);
        let exe1 = exe0 + align(graph_stored.len() as u64);
        let asset_offset = exe1 + align(cubin_stored.len() as u64);
        let stray_offset = asset_offset + align(asset.len() as u64);
        let stray = b"unclassified-bytes".to_vec();
        // The payload ends exactly at its last resource: membership rejects a
        // primary payload that outlives its classified resources.
        let payload_len = if opts.stray_file {
            stray_offset + stray.len() as u64
        } else {
            asset_offset + asset.len() as u64
        };

        let mut payload = vec![0u8; payload_len as usize];
        payload[..weights.len()].copy_from_slice(&weights);
        payload[exe0 as usize..exe0 as usize + graph_stored.len()].copy_from_slice(&graph_stored);
        payload[exe1 as usize..exe1 as usize + cubin_stored.len()].copy_from_slice(&cubin_stored);
        payload[asset_offset as usize..asset_offset as usize + asset.len()].copy_from_slice(&asset);
        if opts.stray_file {
            payload[stray_offset as usize..].copy_from_slice(&stray);
        }

        // The bundle: a file table with one graph and one module cubin (plus
        // the stray row when requested), an execution block at ABI 4.
        let mut bundle = Vec::new();
        put_bytes(&mut bundle, 1, b"\x0c\x00"); // architecture
        put_msg(&mut bundle, 8, &[]); // default CUDA context
        let mut file = Vec::new();
        put_str(&mut file, 1, "graph.bin");
        put_msg(&mut file, 2, &span(exe0, graph_stored.len() as u64));
        put_msg(&mut bundle, 9, &file);
        let mut file = Vec::new();
        put_str(&mut file, 1, "module.cubin");
        put_msg(&mut file, 2, &span(exe1, cubin_stored.len() as u64));
        put_msg(&mut bundle, 9, &file);
        if opts.stray_file {
            let mut file = Vec::new();
            put_str(&mut file, 1, "stray.bin");
            put_msg(&mut file, 2, &span(stray_offset, stray.len() as u64));
            put_msg(&mut bundle, 9, &file);
        }
        let mut module = Vec::new();
        put_str(&mut module, 1, "module-0");
        put_str(&mut module, 2, "module.cubin");
        put_msg(&mut bundle, 3, &module);
        let mut graph = Vec::new();
        put_str(&mut graph, 1, "decode1");
        put_str(&mut graph, 3, "graph.bin");
        put_msg(&mut bundle, 5, &graph);
        let mut execution = Vec::new();
        put_u64(&mut execution, 1, 4); // ABI 4
        put_msg(&mut bundle, 7, &execution);

        // ModelIndex: version 4, one asset, a serving contract with a
        // version-2 model contract.
        let mut index = Vec::new();
        put_u64(&mut index, 1, 4);
        let asset_name = opts.asset_name.unwrap_or("tokenizer");
        let (asset_row_offset, asset_row_len) = opts
            .asset_span
            .unwrap_or((asset_offset, asset.len() as u64));
        let mut asset_span = span(asset_row_offset, asset_row_len);
        if let Some(filename) = opts.asset_filename {
            put_str(&mut asset_span, 3, filename);
        }
        if !opts.omit_assets {
            let mut asset_row = Vec::new();
            put_str(&mut asset_row, 1, asset_name);
            put_msg(&mut asset_row, 2, &asset_span);
            put_str(&mut asset_row, 3, &hex::encode(sha256(&asset)));
            put_msg(&mut index, 5, &asset_row);
            if let Some((name, off, len)) = opts.extra_asset {
                let mut extra = Vec::new();
                put_str(&mut extra, 1, name);
                put_msg(&mut extra, 2, &span(off, len));
                put_str(&mut extra, 3, &hex::encode(sha256(&asset)));
                put_msg(&mut index, 5, &extra);
            }
        }
        let mut model_contract = Vec::new();
        put_u64(&mut model_contract, 1, 2);
        let mut contract = Vec::new();
        put_str(&mut contract, 1, "test/tiny-model");
        put_str(&mut contract, 2, "identity");
        put_msg(&mut contract, 3, &model_contract);
        put_msg(&mut index, 10, &contract);

        let mut asset_digest = sha256(&asset);
        if opts.wrong_asset_digest {
            asset_digest[0] ^= 0xff;
        }
        let support_body = catalog(&[resource_row(
            asset_offset,
            asset.len() as u64,
            asset.len() as u64,
            &[asset_digest],
        )]);
        let shared_data = stored_data(0, sha256(&[]), 0);
        let executables_body = catalog(&[
            resource_row(
                exe0,
                graph_stored.len() as u64,
                graph_plain.len() as u64,
                &chunk_digests(&graph_stored),
            ),
            resource_row(
                exe1,
                cubin_stored.len() as u64,
                cubin_plain.len() as u64,
                &chunk_digests(&cubin_stored),
            ),
        ]);

        let mut rank = Vec::new();
        put_msg(&mut rank, 2, &bundle);
        put_msg(&mut rank, 3, &executables_body);
        put_msg(&mut rank, 4, &catalog(&[]));
        put_msg(
            &mut rank,
            5,
            &stored_data(weights.len() as u64, sha256(&weights), 0),
        );

        let mut metadata = Vec::new();
        put_msg(&mut metadata, 1, &index);
        put_str(&mut metadata, 2, "local-development");
        put_str(&mut metadata, 3, "local-development");
        put_bytes(&mut metadata, 4, sha256(&support_body).as_ref());
        put_bytes(&mut metadata, 4, sha256(&shared_data).as_ref());
        put_u64(&mut metadata, 5, 1); // development
        put_u64(&mut metadata, 6, 1); // ranks

        let package_id = [0x42u8; 32];
        let signer = sha256(&signing.verifying_key().to_bytes());
        let signed = |kind: u32, body: &[u8]| -> Vec<u8> {
            let mut g = Vec::new();
            put_u64(&mut g, 1, kind as u64);
            put_bytes(&mut g, 2, body);
            let message =
                crate::crypto::signature_message_v6(&package_id, &signer, kind as u64, body);
            let signature = signing.sign(&message);
            put_bytes(&mut g, 3, signature.to_bytes().as_ref());
            g
        };
        let mut envelope = Vec::new();
        put_u64(&mut envelope, 1, VERSION);
        put_bytes(&mut envelope, 2, package_id.as_ref());
        put_bytes(&mut envelope, 3, signer.as_ref());
        put_msg(&mut envelope, 4, &signed(1, &metadata));
        put_msg(&mut envelope, 4, &signed(2, &support_body));
        put_msg(&mut envelope, 4, &signed(3, &shared_data));
        put_msg(&mut envelope, 5, &signed(4, &rank));
        if let Some(mutate) = opts.envelope {
            mutate(&mut envelope);
        }

        Fixture {
            payload,
            envelope,
            signing,
            weights,
            graph_plain,
            cubin_plain,
            asset,
            exe_offsets: [exe0, exe1],
            asset_offset,
        }
    }

    fn parse_ok(f: &Fixture) -> Format6<'_> {
        Format6::parse(&f.envelope, f.payload.len() as u64).expect("fixture parses")
    }

    fn memory_reader(payload: &[u8]) -> impl FnMut(u64, u64) -> Result<Vec<u8>> + '_ {
        move |off, len| Ok(payload[off as usize..(off + len) as usize].to_vec())
    }

    fn flip(buf: &mut [u8], at: usize) {
        buf[at] ^= 0xff;
    }

    #[test]
    fn stored_data_parts_sum_is_checked_before_formatting() {
        // Two individually valid parts whose total overflows u64. The error is
        // a refusal; computing the sum for the message must not panic.
        let mut body = stored_data(0, [0u8; 32], 0);
        put_msg(&mut body, 4, &span(0, u64::MAX));
        put_msg(&mut body, 4, &span(1, 1));
        let error = parse_stored_data(&body, u64::MAX, 4).unwrap_err();
        assert!(error.to_string().contains("overflowing total"), "{error}");
    }

    #[test]
    fn an_oversized_decoded_frame_is_refused_before_allocating() {
        let error = decompress_single_frame(b"not a frame", (1u64 << 30) + 1).unwrap_err();
        assert!(error.to_string().contains("in-memory resources"), "{error}");
    }

    #[test]
    fn fixture_parses_and_verifies() {
        let f = build(Opts::default());
        let env = parse_ok(&f);
        assert_eq!(env.package_id, [0x42u8; 32]);
        assert_eq!(env.signer, sha256(&f.signing.verifying_key().to_bytes()));
        assert!(env.development);
        assert_eq!(env.ranks.len(), 1);
        let verified = env.verify(&f.signing.verifying_key().to_bytes()).unwrap();
        assert_eq!(verified, vec![1, 2, 3, 4]);
    }

    #[test]
    fn native_views_match_the_fixture() {
        let f = build(Opts::default());
        let env = parse_ok(&f);
        let facts = env.facts().unwrap();
        assert_eq!(facts.namespace, "local-development");
        assert_eq!(facts.info.base.as_ref().unwrap().id, "test/tiny-model");
        let assets = env.assets().unwrap();
        assert_eq!(assets.len(), 1);
        assert_eq!(assets[0].name, "tokenizer");
        let dir = env.directory().unwrap();
        assert_eq!(dir.graphs.len(), 1);
        assert_eq!(dir.graphs[0].name, "decode1");
        assert_eq!(dir.files.len(), 2);
        assert_eq!(dir.modules.len(), 1);
        assert_eq!(facts.info.blobs.len(), 1);
    }

    #[test]
    fn executables_round_trip_through_chunk_digests_and_zstd() {
        let f = build(Opts::default());
        let env = parse_ok(&f);
        for (offset, plain) in [
            (f.exe_offsets[0], &f.graph_plain),
            (f.exe_offsets[1], &f.cubin_plain),
        ] {
            let bytes = env
                .read_resource(offset, &mut memory_reader(&f.payload))
                .unwrap();
            assert_eq!(&bytes, plain);
        }
        env.verify_stored_data(&mut memory_reader(&f.payload))
            .unwrap();
        env.verify_resources(&mut memory_reader(&f.payload))
            .unwrap();
    }

    // ------------------------------------------------- the tamper matrix

    #[test]
    fn a_flipped_zstd_frame_byte_fails_the_chunk_digest_by_name() {
        let f = build(Opts::default());
        let env = parse_ok(&f);
        let mut payload = f.payload.clone();
        flip(&mut payload, f.exe_offsets[0] as usize + 3);
        let err = env
            .read_resource(f.exe_offsets[0], &mut memory_reader(&payload))
            .unwrap_err()
            .to_string();
        assert!(err.contains("stored chunk 0 digest mismatch"), "{err}");
        assert!(err.contains(&format!("+{:#x}", f.exe_offsets[0])), "{err}");
    }

    #[test]
    fn a_flipped_weights_byte_fails_the_stored_data_digest() {
        let f = build(Opts::default());
        let env = parse_ok(&f);
        let mut payload = f.payload.clone();
        flip(&mut payload, 100);
        let err = env
            .verify_stored_data(&mut memory_reader(&payload))
            .unwrap_err()
            .to_string();
        assert!(err.contains("rank stored-data digest mismatch"), "{err}");
    }

    #[test]
    fn a_flipped_asset_byte_fails_the_plaintext_digest() {
        let f = build(Opts::default());
        let env = parse_ok(&f);
        let mut payload = f.payload.clone();
        flip(&mut payload, f.asset_offset as usize + 2);
        let err = env
            .read_resource(f.asset_offset, &mut memory_reader(&payload))
            .unwrap_err()
            .to_string();
        assert!(err.contains("plaintext digest mismatch"), "{err}");
    }

    #[test]
    fn a_tampered_catalog_digest_is_rejected_against_a_correct_payload() {
        // The mirror of the flipped-payload test: the payload is intact and
        // the *signed* digest is wrong (the envelope is rebuilt and re-signed
        // around the wrong digest, so the group hashes and signatures all
        // pass). The asset's own record still carries the true digest, so the
        // signed-catalog join catches the disagreement first — the same check
        // the upstream reader makes — and the byte-level comparison is
        // covered from the other side by `a_flipped_asset_byte_...`.
        let f = build(Opts {
            wrong_asset_digest: true,
            ..Opts::default()
        });
        let env = parse_ok(&f);
        let err = env
            .verify(&f.signing.verifying_key().to_bytes())
            .expect_err("a catalog digest that disagrees with the asset record must fail")
            .to_string();
        assert!(
            err.contains("asset tokenizer digest differs from the publisher catalog"),
            "{err}"
        );
    }

    #[test]
    fn a_tampered_signature_fails_as_a_format6_signature_error() {
        let f = build(Opts::default());
        let mut env_bytes = f.envelope.clone();
        // Flip one byte inside the final 64-byte signature (the rank group's).
        let at = env_bytes.len() - 5;
        flip(&mut env_bytes, at);
        let env = Format6::parse(&env_bytes, f.payload.len() as u64).unwrap();
        let err = env
            .verify(&f.signing.verifying_key().to_bytes())
            .unwrap_err()
            .to_string();
        assert!(err.contains("format-6 signature invalid"), "{err}");
        assert!(
            !err.contains("InvalidTag"),
            "a v6 failure must not surface as the v4 AES error: {err}"
        );
    }

    #[test]
    fn a_tampered_metadata_body_fails_its_signature() {
        let f = build(Opts::default());
        let mut env_bytes = f.envelope.clone();
        // Corrupt one byte of the signed metadata body (the model id string)
        // without changing any length: the signature must fail.
        let pos = env_bytes
            .windows(15)
            .position(|w| w == b"test/tiny-model")
            .expect("model id in envelope");
        flip(&mut env_bytes, pos + 14);
        let env = Format6::parse(&env_bytes, f.payload.len() as u64).unwrap();
        let err = env
            .verify(&f.signing.verifying_key().to_bytes())
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("group 1 (publisher metadata)") && err.contains("signature invalid"),
            "{err}"
        );
    }

    #[test]
    fn a_tampered_group_hash_is_rejected_at_parse() {
        let f = build(Opts::default());
        let mut env_bytes = f.envelope.clone();
        // The two group hashes are the first two 32-byte fields (key 0x22 0x20)
        // of the envelope: both live in PublisherMetadata before any catalog
        // digest appears.
        let digest_at = env_bytes
            .windows(2)
            .position(|w| w == [0x22, 0x20])
            .expect("group hash field")
            + 2;
        env_bytes[digest_at] ^= 0xff;
        let err = Format6::parse(&env_bytes, f.payload.len() as u64)
            .expect_err("group-hash mismatch must fail parse");
        assert!(
            err.to_string().contains("group hashes"),
            "{}",
            err.to_string()
        );
    }

    #[test]
    fn truncating_the_payload_fails_the_span_bounds() {
        let f = build(Opts::default());
        let err = Format6::parse(&f.envelope, f.asset_offset + 4)
            .expect_err("spans must fit the payload");
        let msg = err.to_string();
        assert!(
            msg.contains("exceeds the") || msg.contains("out of range"),
            "the error must name the payload bound: {msg}"
        );
    }

    #[test]
    fn an_unclassified_resource_is_rejected_by_membership() {
        let f = build_variant(None, true);
        let env = parse_ok(&f);
        let err = env
            .verify(&f.signing.verifying_key().to_bytes())
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("unclassified") && err.contains("stray.bin"),
            "{err}"
        );
    }

    #[test]
    fn abi3_is_rejected_explicitly() {
        let f = build(Opts::default());
        let mut env_bytes = f.envelope.clone();
        // The execution block is `{ 1: 4 }` (field 7, two-byte body): the
        // unique run 0x3a 0x02 0x08 0x04 inside the bundle. Patch the ABI
        // varint; parse must name ABI 3.
        let needle = [0x3au8, 0x02, 0x08, 0x04];
        let at = env_bytes
            .windows(needle.len())
            .position(|w| w == needle)
            .expect("execution block pattern");
        env_bytes[at + 3] = 3;
        let err =
            Format6::parse(&env_bytes, f.payload.len() as u64).expect_err("ABI 3 must be rejected");
        assert!(err.to_string().contains("ABI 3"), "{}", err.to_string());
    }

    #[test]
    fn model_contract_version_1_is_rejected_explicitly() {
        let f = build(Opts::default());
        let mut env_bytes = f.envelope.clone();
        // The model contract is `{ 1: 2 }` (key 0x08, varint 2) directly after
        // the serving contract's field-3 tag (0x1a 0x02). The pattern is
        // unique because no other field pair ends with a length-2 field-3
        // message holding only a version varint.
        let needle = [0x1au8, 0x02, 0x08, 0x02];
        let at = env_bytes
            .windows(needle.len())
            .position(|w| w == needle)
            .expect("model contract version varint");
        env_bytes[at + 3] = 1;
        let err = Format6::parse(&env_bytes, f.payload.len() as u64)
            .expect_err("contract v1 must be rejected");
        assert!(
            err.to_string()
                .contains("prepared model contract version is 1"),
            "{}",
            err
        );
    }

    // ------------------------------------------------------- asset matrix

    #[test]
    fn an_unknown_asset_name_is_refused() {
        let f = build(Opts {
            asset_name: Some("vision"),
            ..Opts::default()
        });
        let env = parse_ok(&f);
        let err = env.assets().unwrap_err().to_string();
        assert!(err.contains("unsupported runtime frontend asset"), "{err}");
        assert!(err.contains("vision"), "{err}");
    }

    #[test]
    fn a_duplicate_asset_name_is_refused() {
        let f = build(Opts {
            extra_asset: Some(("tokenizer", 0, 8)),
            ..Opts::default()
        });
        let env = parse_ok(&f);
        let err = env.assets().unwrap_err().to_string();
        assert!(err.contains("duplicate asset name tokenizer"), "{err}");
    }

    #[test]
    fn an_asset_outside_the_payload_is_refused_before_verify() {
        let f = build(Opts::default());
        let outside = f.payload.len() as u64 + 1;
        let f = build(Opts {
            asset_span: Some((outside, 4)),
            ..Opts::default()
        });
        let env = Format6::parse(&f.envelope, f.payload.len() as u64).unwrap();
        let err = env.assets().unwrap_err().to_string();
        assert!(err.contains("asset tokenizer ends at"), "{err}");
        // A bare envelope has no payload to bound against; inspect can still
        // read the declaration.
        assert!(Format6::parse(&f.envelope, u64::MAX)
            .unwrap()
            .assets()
            .is_ok());
    }

    #[test]
    fn a_zero_length_asset_is_refused() {
        let f = build(Opts {
            asset_span: Some((0, 0)),
            ..Opts::default()
        });
        let env = parse_ok(&f);
        let err = env.assets().unwrap_err().to_string();
        assert!(err.contains("empty payload span"), "{err}");
    }

    #[test]
    fn an_asset_with_a_companion_filename_is_refused() {
        let f = build(Opts {
            asset_filename: Some("companion.safetensors"),
            ..Opts::default()
        });
        let env = parse_ok(&f);
        let err = env.assets().unwrap_err().to_string();
        assert!(err.contains("payload file"), "{err}");
    }

    #[test]
    fn an_omitted_asset_is_visible_as_missing() {
        let f = build(Opts {
            omit_assets: true,
            ..Opts::default()
        });
        let env = parse_ok(&f);
        assert!(env.assets().unwrap().is_empty());
    }

    #[test]
    fn the_wrong_publisher_key_is_named() {
        let f = build(Opts::default());
        let env = parse_ok(&f);
        let other = SigningKey::from_bytes(&[9u8; 32]);
        let err = env
            .verify(&other.verifying_key().to_bytes())
            .unwrap_err()
            .to_string();
        assert!(err.contains("does not sign this package"), "{err}");
    }

    #[test]
    fn v6_needs_three_shared_groups() {
        let f = build(Opts::default());
        let mut env_bytes = f.envelope.clone();
        let fields = top_level_fields(&env_bytes);
        let third: Vec<(usize, usize)> = fields
            .iter()
            .filter(|(num, _, _)| *num == 4)
            .map(|(_, s, e)| (*s, *e))
            .collect();
        let (start, end) = third[2];
        env_bytes.drain(start..end);
        let err = Format6::parse(&env_bytes, f.payload.len() as u64)
            .expect_err("two shared groups must be rejected");
        assert!(err.to_string().contains("shared group"), "{}", err);
    }

    #[test]
    fn mutation_check_the_chunk_digest_comparison_is_load_bearing() {
        // If the chunk-digest comparison were vacuous (digest vs itself, or
        // never executed), a flipped stored byte would slip through. Assert
        // the failure prints two different well-formed digests.
        let f = build(Opts::default());
        let env = parse_ok(&f);
        let mut payload = f.payload.clone();
        flip(&mut payload, f.exe_offsets[0] as usize + 3);
        let err = env
            .read_resource(f.exe_offsets[0], &mut memory_reader(&payload))
            .unwrap_err()
            .to_string();
        let (_, rest) = err.split_once("expected ").expect("digest pair printed");
        let (expected, got) = rest.split_once(", got ").expect("both digests printed");
        let got = got.trim_end_matches(')');
        assert_eq!(expected.len(), 64, "{err}");
        assert_eq!(got.len(), 64, "{err}");
        assert_ne!(expected, got, "the printed digests must differ: {err}");
    }

    #[test]
    fn a_corrupt_zstd_frame_is_named_after_the_digest_passes() {
        // Corrupt the stored frame *and* patch the catalog digest to match, so
        // the digest check passes and the decompression step is the next to
        // speak: the decoder must name the resource, not return garbage.
        let f = build(Opts::default());
        let mut payload = f.payload.clone();
        flip(&mut payload, f.exe_offsets[0] as usize + 3);
        let mut env_bytes = f.envelope.clone();
        // The executables catalog lives in the rank group (the last quarter of
        // the envelope); its first digest is the first 0x22 0x20 run there.
        let rank_start = env_bytes.len() * 3 / 4;
        let mut digest_at = None;
        let mut i = rank_start;
        while i + 2 < env_bytes.len() {
            if env_bytes[i..i + 2] == [0x22, 0x20] {
                digest_at = Some(i + 2);
                break;
            }
            i += 1;
        }
        let digest_at = digest_at.expect("executable digest");
        let stored_len = {
            let env = parse_ok(&f);
            env.resources[&f.exe_offsets[0]].1.stored_bytes as usize
        };
        let stored = &payload[f.exe_offsets[0] as usize..f.exe_offsets[0] as usize + stored_len];
        let now = crate::crypto::sha256(stored);
        env_bytes[digest_at..digest_at + 32].copy_from_slice(&now);
        let env = Format6::parse(&env_bytes, f.payload.len() as u64).unwrap();
        let err = env
            .read_resource(f.exe_offsets[0], &mut memory_reader(&payload))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("zstd") || err.contains("decoded"),
            "the decoder must name its failure: {err}"
        );
    }
}
