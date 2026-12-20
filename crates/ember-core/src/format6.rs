//! Format 6: the signed `ProtectedIndex` envelope.
//!
//! Format 6 is not a new graph or weight format — it wraps the same logical
//! bundle format 4 carries, but authenticates it in pieces the reader checks
//! independently. The envelope's field numbers and shapes are declared in
//! `format6/wire.rs`; `flarepack --format 6` is the producer:
//!
//! ```text
//! ProtectedIndex  { version=6, package_id, signer,
//!                   groups[1..3] = PublisherMetadata | ResourceCatalog | StoredData,
//!                   ranks[]      = RankProtection }
//! PublisherMetadata { index: ModelIndex, namespace, official_source,
//!                     group_hashes = sha256(groups[1..3].body), development, ranks }
//! RankProtection    { rank, bundle: BundleIndex,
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

mod wire;

use self::wire::{facts, PUBLISHER_METADATA, RANK_PROTECTION, RESOURCE_CATALOG, STORED_DATA};
use crate::manifest::{self, Asset, BaseModel, Directory, External, Facts, Info, Plan};
use crate::pb::Msg;
use crate::wire::Message;
use crate::{Error, Result};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};

/// Envelope version this module reads.
pub const VERSION: u64 = facts::VERSION;
/// Compressed and plain resources are chunked (and hashed) at 4 MiB of
/// *stored* bytes; the AES-GCM tag of format 4 has no equivalent here.
pub const CHUNK: u64 = facts::CHUNK;
/// Upstream's bound on one resource's chunk count (`MAX_EXECUTABLE_CHUNKS`).
pub const MAX_CHUNKS: u64 = facts::MAX_CHUNKS;
/// Upstream's fixed decoder window (`WINDOW_LOG`); a frame needing more is
/// rejected rather than decompressed with a maximally hostile window.
const WINDOW_LOG: u32 = facts::WINDOW_LOG;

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

    fn parse(m: Message<'_>) -> Result<Self> {
        let mut sha256 = Vec::new();
        for digest in m.all_bytes(4) {
            sha256.push(fixed32::<32>(digest, "resource digest")?);
        }
        Ok(ProtectedResource {
            offset: m.u64(1),
            stored_bytes: m.u64(2),
            plain_bytes: m.u64(3),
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
    /// `ModelIndex.version`: 4 uses only the primary payload; 5 also permits
    /// companions on the wire, but this reader accepts only primary parts.
    pub index_version: u64,
    /// The `ModelIndex` body (`PublisherMetadata.index`).
    pub index: &'a [u8],
    pub ranks: Vec<RankProtection<'a>>,
    /// The payload length this envelope was parsed against: the container's
    /// `flare.payload` extent, or `u64::MAX` for a bare envelope blob whose
    /// payload is not at hand.
    pub payload_len: u64,
    /// Every catalog entry (shared support, per-rank executables, per-rank
    /// support) keyed by payload offset, one map for the whole envelope.
    pub resources: BTreeMap<u64, (bool, ProtectedResource)>,
    /// The shared stored data, then each rank's, in index order.
    pub data: Vec<StoredData>,
}

fn fixed32<const N: usize>(v: &[u8], what: &str) -> Result<[u8; N]> {
    v.try_into()
        .map_err(|_| Error::Manifest(format!("{what} must be {N} bytes, got {}", v.len())))
}

/// A publisher owner name: 1..=96 bytes, leading alphanumeric, then
/// alphanumerics, `-` or `_`.
fn owner_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    bytes.len() <= 96
        && bytes.first().is_some_and(u8::is_ascii_alphanumeric)
        && bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
}

/// A repository name under a Hugging Face owner: 1..=96 bytes, leading
/// alphanumeric, then alphanumerics, `.`, `-` or `_`.
fn repository_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    bytes.len() <= 96
        && bytes.first().is_some_and(u8::is_ascii_alphanumeric)
        && bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
}

fn group_record<'a>(m: Message<'a>, what: &str) -> Result<Group<'a>> {
    Ok(Group {
        kind: m.u64(1),
        body: m.bytes(2).unwrap_or(&[]),
        signature: fixed32::<64>(m.bytes(3).unwrap_or(&[]), &format!("{what} signature"))?,
    })
}

/// The rows of an already-decoded `ResourceCatalog`.
fn catalog_rows(m: Message<'_>, what: &str) -> Result<Vec<ProtectedResource>> {
    let mut out = Vec::new();
    for (i, row) in m.msgs(1)?.into_iter().enumerate() {
        out.push(
            ProtectedResource::parse(row)
                .map_err(|e| Error::Manifest(format!("{what} row {i}: {e}")))?,
        );
    }
    Ok(out)
}

fn parse_catalog(body: &[u8], what: &str) -> Result<Vec<ProtectedResource>> {
    let catalog = Message::decode(body, &RESOURCE_CATALOG)
        .map_err(|e| Error::Manifest(format!("{what}: {e}")))?;
    catalog_rows(catalog, what)
}

/// The catalog checks: non-empty sizes, bounded extents, a digest count that
/// matches the storage layout (one per stored 4 MiB chunk when compressed, one
/// for a plaintext range), and no two rows at one payload offset.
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

fn stored_data_record(m: Message<'_>, payload_len: u64, index_version: u64) -> Result<StoredData> {
    let mut data = StoredData {
        nbytes: m.u64(1),
        sha256: fixed32::<32>(m.bytes(2).unwrap_or(&[]), "stored-data sha256")?,
        offset: m.u64(3),
        parts: Vec::new(),
    };
    for part in m.msgs(4)? {
        data.parts.push(Span {
            offset: part.u64(1),
            nbytes: part.u64(2),
            filename: part.string(3),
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
        // Both stored-data verifiers take primary offsets, not filenames.
        // Never authenticate unrelated primary bytes for a companion part.
        if !part.filename.is_empty() {
            let reason = if index_version == 5 {
                "companion payload files are not supported by this reader"
            } else {
                "companion payload files require model index 5"
            };
            return Err(Error::Manifest(reason.into()));
        }
        if part.nbytes == 0
            || part
                .offset
                .checked_add(part.nbytes)
                .is_none_or(|end| end > payload_len)
        {
            return Err(Error::Manifest(format!(
                "stored-data part at +{} (+{} B) is empty or out of range",
                part.offset, part.nbytes
            )));
        }
    }
    Ok(data)
}

fn parse_stored_data(body: &[u8], payload_len: u64, index_version: u64) -> Result<StoredData> {
    let m = Message::decode(body, &STORED_DATA)?;
    stored_data_record(m, payload_len, index_version)
}

impl<'a> Format6<'a> {
    /// Parse and structurally validate the envelope. Signature verification is
    /// [`Format6::verify`]; payload-extent checks use `payload_len` (pass
    /// `u64::MAX` only for a bare envelope blob with no payload to check
    /// against).
    pub fn parse(raw: &'a [u8], payload_len: u64) -> Result<Self> {
        let top = Message::decode(raw, &self::wire::PROTECTED_INDEX)?;
        let version = top.u64(1);
        if version != VERSION {
            return Err(Error::Manifest(format!(
                "format-6 envelope version is {version}; this reader requires 6"
            )));
        }
        let package_id = fixed32::<32>(top.bytes(2).unwrap_or(&[]), "package id")?;
        let signer = fixed32::<32>(top.bytes(3).unwrap_or(&[]), "signer fingerprint")?;

        let mut groups = Vec::new();
        for (i, g) in top.msgs(4)?.into_iter().enumerate() {
            let group = group_record(g, &format!("group {}", i + 1))?;
            if group.kind != facts::PUBLISHER_GROUP + i as u64 {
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
            let group = group_record(g, &format!("rank group {i}"))?;
            if group.kind != facts::RANK_GROUP {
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
        let meta = Message::decode(groups[0].body, &PUBLISHER_METADATA)?;
        let index = meta
            .bytes(1)
            .ok_or_else(|| Error::Manifest("the signed metadata carries no model index".into()))?;
        let namespace = meta.string(2);
        let official_source = meta.string(3);
        let development = meta.u64(5) != 0;
        let declared_ranks = meta.u64(6);
        let mut group_hashes = Vec::new();
        for digest in meta.all_bytes(4) {
            group_hashes.push(fixed32::<32>(digest, "group hash")?);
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
        let index_version = index_msg.u64_or(facts::index::VERSION, 0)?;
        if !facts::MODEL_INDEX_VERSIONS.contains(&index_version) {
            return Err(Error::Manifest(format!(
                "model index version {index_version} is not supported (4 or 5)"
            )));
        }
        if !index_msg.msgs(facts::index::RANKS)?.is_empty() {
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
            let m = Message::decode(group.body, &RANK_PROTECTION)
                .map_err(|e| Error::Manifest(format!("rank group {i}: {e}")))?;
            let rank = m.u64(1);
            let bundle = m
                .bytes(2)
                .ok_or_else(|| Error::Manifest(format!("rank {i} carries no bundle")))?;
            let executables = match m.msg(3)? {
                Some(catalog) => catalog_rows(catalog, &format!("rank {i} executables"))?,
                None => Vec::new(),
            };
            let support = match m.msg(4)? {
                Some(catalog) => catalog_rows(catalog, &format!("rank {i} support"))?,
                None => Vec::new(),
            };
            let stored = match m.msg(5)? {
                Some(data) => stored_data_record(data, payload_len, index_version)?,
                None => {
                    stored_data_record(Message::empty(&STORED_DATA), payload_len, index_version)?
                }
            };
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
            let execution = bundle.msg(facts::BUNDLE_EXECUTION)?.ok_or_else(|| {
                Error::Manifest(format!(
                    "rank {} bundle has no execution block; format 6 requires ABI 4",
                    rank.rank
                ))
            })?;
            let abi = execution.u64_or(facts::EXECUTION_ABI_FIELD, 0)?;
            if abi != facts::EXECUTION_ABI {
                return Err(Error::Manifest(format!(
                    "rank {} declares execution ABI {abi}; format 6 requires 4 \
                     (format 4 packages carry ABI 3 — re-export with --format 6)",
                    rank.rank
                )));
            }
            // Scan only graph records (BundleIndex field 5) instead of
            // materializing the full Directory (catalog, devices, modules,
            // files) that `validate_membership` and `directory` parse later.
            for graph in Msg::new(rank.bundle).msgs(5)? {
                if graph.u64_or(2, 0)? == facts::SPECULATIVE_GRAPH_KIND {
                    let name = graph.str_or(1, "<unnamed>")?;
                    let name = if name.is_empty() { "<unnamed>" } else { &name };
                    return Err(Error::Manifest(format!(
                        "rank {} declares speculative graph {name:?} (operation 8); format-6 \
                         speculative execution is NOT_EXECUTED by this build and the package \
                         is refused rather than running the dense fallback silently",
                        rank.rank
                    )));
                }
            }
        }
        let contract = Msg::new(self.index)
            .msg(facts::index::CONTRACT)?
            .ok_or_else(|| Error::Manifest("the model index carries no serving contract".into()))?;
        let model_id = contract.str_or(facts::contract::MODEL_ID, "")?;
        if model_id.is_empty() {
            return Err(Error::Manifest(
                "the serving contract has no model id".into(),
            ));
        }
        let model = contract
            .bytes(facts::contract::PLAN)?
            .ok_or_else(|| Error::Manifest("the serving contract has no model contract".into()))?;
        let version = Msg::new(model).u64_or(facts::INDEX_VERSION_FIELD, 0)?;
        if version != facts::MODEL_CONTRACT_VERSION {
            return Err(Error::Manifest(format!(
                "prepared model contract version is {version}; format 6 requires 2"
            )));
        }
        Ok(())
    }

    /// The publisher identity rule: a development package names
    /// `local-development` in both fields; a published package's source is a
    /// Hugging Face repository under its own namespace. Both names are bounded
    /// and restricted to the characters a publisher owner/repository may use,
    /// so neither can be used to smuggle a path or a query into a URL.
    fn check_publisher_source(&self) -> Result<()> {
        let namespace = &self.namespace;
        if !owner_name(namespace) {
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
                .is_some_and(repository_name)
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
        let vk = crate::crypto::parse_verifying_key(publisher_public_key)?;
        let all_groups: Vec<&Group<'_>> = self.groups.iter().chain(&self.rank_groups).collect();
        let verify_one = |group: &Group<'_>| -> Result<u64> {
            crate::crypto::verify_group_v6_with_key(&self.package_id, &self.signer, group, &vk)
                .map_err(|e| {
                    let label = match group.kind {
                        facts::PUBLISHER_GROUP => "group 1 (publisher metadata)".to_string(),
                        facts::RESOURCE_GROUP => "group 2 (shared support catalog)".to_string(),
                        facts::STORED_GROUP => "group 3 (shared stored data)".to_string(),
                        k => format!("rank group (kind {k})"),
                    };
                    Error::Crypto(format!("{label}: {e}"))
                })?;
            Ok(group.kind)
        };
        let total_group_bytes: usize = all_groups.iter().map(|g| g.body.len()).sum();
        let verified: Vec<u64> = if all_groups.len() <= 1
            || total_group_bytes < crate::crypto::PARALLEL_VERIFY_MIN_BYTES
        {
            all_groups
                .iter()
                .map(|g| verify_one(g))
                .collect::<Result<_>>()?
        } else {
            let results: Vec<Result<u64>> = std::thread::scope(|scope| {
                let handles: Vec<_> = all_groups
                    .iter()
                    .skip(1)
                    .map(|g| scope.spawn(move || verify_one(g)))
                    .collect();
                let mut out = Vec::with_capacity(all_groups.len());
                out.push(verify_one(all_groups[0]));
                for handle in handles {
                    out.push(handle.join().unwrap_or_else(|_| {
                        Err(Error::Crypto("format-6 verifier panicked".into()))
                    }));
                }
                out
            });
            results.into_iter().collect::<Result<_>>()?
        };
        self.validate_membership()?;
        Ok(verified)
    }

    /// The envelope's membership rule: every resource the bundle names is
    /// classified, inside the payload, non-overlapping, and not inside stored
    /// data; stored data itself is non-overlapping; no catalog row goes
    /// unreferenced.
    fn validate_membership(&self) -> Result<()> {
        // A resource is one of three kinds. The kind is not a wire field: it
        // follows from where the bundle names the file (executable, support or
        // stored data), and a file named twice under different kinds is
        // ambiguous rather than one of them.
        const EXECUTABLE: u64 = 2;
        const SUPPORT: u64 = 3;
        const STORED: u64 = 4;

        // 1. The signed stored-data ranges do not overlap. The shared range is
        // first in `data`; the sort is by companion file then offset, so the
        // same range in two files is not an overlap.
        let mut stored: Vec<&Span> = self
            .data
            .iter()
            .flat_map(|data| data.parts.iter())
            .collect();
        stored.sort_by(|a, b| {
            a.filename
                .cmp(&b.filename)
                .then_with(|| a.offset.cmp(&b.offset))
        });
        for pair in stored.windows(2) {
            if pair[0].filename != pair[1].filename {
                continue;
            }
            let Some(end) = pair[0].offset.checked_add(pair[0].nbytes) else {
                return Err(Error::Manifest(
                    "stored-data range overflows the payload address space".into(),
                ));
            };
            if pair[1].offset < end {
                return Err(Error::Manifest("stored-data ranges overlap".into()));
            }
        }

        // 2. Every file the bundle names is classified exactly once, and a
        // stored file lies wholly inside its rank's signed stored-data range.
        let directories: Vec<Directory> = self
            .ranks
            .iter()
            .map(|rank| Directory::parse_bundle(Msg::new(rank.bundle)))
            .collect::<Result<_>>()?;
        fn claim<'r>(
            roles: &mut HashMap<&'r str, u64>,
            rank_id: u64,
            name: &'r str,
            kind: u64,
        ) -> Result<()> {
            match roles.insert(name, kind) {
                None => Ok(()),
                Some(old) if old == kind => Ok(()),
                Some(old) => Err(Error::Manifest(format!(
                    "rank {rank_id}: resource {name:?} is classified both {old} and {kind}",
                ))),
            }
        }
        let mut spans: Vec<(u64, Span)> = Vec::new();
        for (position, rank) in self.ranks.iter().enumerate() {
            let directory = &directories[position];
            let mut roles: HashMap<&str, u64> = HashMap::with_capacity(directory.files.len());
            for module in &directory.modules {
                claim(&mut roles, rank.rank, &module.cubin, EXECUTABLE)?;
                for global in &module.globals {
                    claim(&mut roles, rank.rank, &global.file, SUPPORT)?;
                }
            }
            for graph in &directory.graphs {
                claim(&mut roles, rank.rank, &graph.file, EXECUTABLE)?;
            }
            for device in &directory.devices {
                if !device.storage.is_empty() {
                    claim(&mut roles, rank.rank, &device.storage, STORED)?;
                }
            }
            if roles.len() != directory.files.len() {
                let unclassified: Vec<&String> = directory
                    .files
                    .iter()
                    .map(|file| &file.name)
                    .filter(|name| !roles.contains_key(name.as_str()))
                    .collect();
                return Err(Error::Manifest(format!(
                    "rank {} names {} file(s) but classifies {}; unclassified: {:?}",
                    rank.rank,
                    directory.files.len(),
                    roles.len(),
                    unclassified
                )));
            }
            let mut rank_parts: Vec<(u64, u64)> = self.data[position + 1]
                .parts
                .iter()
                .filter_map(|part| Some((part.offset, part.offset.checked_add(part.nbytes)?)))
                .collect();
            rank_parts.sort_unstable_by_key(|&(start, _)| start);
            let mut max_part_end = 0u64;
            for (_, end) in &mut rank_parts {
                max_part_end = max_part_end.max(*end);
                *end = max_part_end;
            }
            for file in &directory.files {
                let Some(&kind) = roles.get(file.name.as_str()) else {
                    continue;
                };
                let span = Span {
                    offset: file.offset,
                    nbytes: file.size,
                    filename: String::new(),
                };
                if kind == STORED {
                    let owns = span.offset.checked_add(span.nbytes).is_some_and(|begin| {
                        let pos = rank_parts.partition_point(|&(start, _)| start <= span.offset);
                        pos > 0 && rank_parts[pos - 1].1 >= begin
                    });
                    if !owns {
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

        // 3. Every asset is a plaintext catalog row with one matching digest,
        // and the asset span participates in the global non-overlap walk.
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
                SUPPORT,
                Span {
                    offset: asset.offset,
                    nbytes: asset.size,
                    filename: String::new(),
                },
            ));
        }

        // 4. One walk, sorted by companion file then offset: no empty span, no
        // overlap, no overflow, no protected span inside stored data, and the
        // catalog and the bundle name the same resources.
        spans.sort_by(|(_, a), (_, b)| {
            a.filename
                .cmp(&b.filename)
                .then_with(|| a.offset.cmp(&b.offset))
        });
        let mut stored_spans: Vec<(u64, u64)> = stored
            .iter()
            .filter_map(|range| {
                let range_end = range.offset.checked_add(range.nbytes)?;
                (range.offset < range_end).then_some((range.offset, range_end))
            })
            .collect();
        if stored_spans.len() > 1 {
            stored_spans.sort_unstable_by_key(|&(start, _)| start);
            let mut write = 0usize;
            for read in 1..stored_spans.len() {
                let (start, end) = stored_spans[read];
                if start <= stored_spans[write].1 {
                    stored_spans[write].1 = stored_spans[write].1.max(end);
                } else {
                    write += 1;
                    stored_spans[write] = (start, end);
                }
            }
            stored_spans.truncate(write + 1);
        }
        let mut previous_end = 0u64;
        let mut filename = "";
        let mut primary_end = 0u64;
        let mut referenced = HashSet::with_capacity(self.resources.len());
        let mut protected = 0usize;
        for (kind, span) in &spans {
            if span.filename != filename {
                previous_end = 0;
                filename = &span.filename;
            }
            if span.nbytes == 0 || span.offset < previous_end {
                return Err(Error::Manifest(format!(
                    "resource at +{:#x} (+{} B) is empty or overlaps the previous resource",
                    span.offset, span.nbytes
                )));
            }
            let Some(end) = span.offset.checked_add(span.nbytes) else {
                return Err(Error::Manifest(format!(
                    "resource at +{:#x} (+{} B) overflows the payload address space",
                    span.offset, span.nbytes
                )));
            };
            previous_end = end;
            if span.filename.is_empty() {
                primary_end = end;
            }
            if *kind == STORED {
                continue;
            }
            let Some((compressed, entry)) = self.resources.get(&span.offset) else {
                return Err(Error::Manifest(format!(
                    "resource at +{:#x} is not in a signed catalog",
                    span.offset
                )));
            };
            if *compressed != (*kind == EXECUTABLE) || entry.stored_bytes != span.nbytes {
                return Err(Error::Manifest(format!(
                    "resource at +{:#x} classification mismatch: kind {kind}, \
                     catalog stores {} B",
                    span.offset, entry.stored_bytes
                )));
            }
            let stored_pos = stored_spans.partition_point(|&(start, _)| start < end);
            let inside_stored = stored_pos > 0 && stored_spans[stored_pos - 1].1 > span.offset;
            if inside_stored {
                return Err(Error::Manifest(format!(
                    "protected resource at +{:#x} lies inside stored data",
                    span.offset
                )));
            }
            referenced.insert(span.offset);
            protected += 1;
        }
        if protected != self.resources.len() {
            let unreferenced: Vec<u64> = self
                .resources
                .keys()
                .filter(|offset| !referenced.contains(offset))
                .copied()
                .collect();
            return Err(Error::Manifest(format!(
                "{} catalog row(s) are referenced by no bundle or asset (offsets {:?})",
                self.resources.len().saturating_sub(referenced.len()),
                unreferenced
            )));
        }
        if self.payload_len != u64::MAX && primary_end != self.payload_len {
            return Err(Error::Manifest(format!(
                "the primary payload holds {} B but its resources end at {primary_end} B",
                self.payload_len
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
        let mut names = std::collections::HashSet::new();
        Msg::new(self.index)
            .msgs(facts::index::ASSETS)?
            .into_iter()
            .map(|row| {
                let asset = manifest::asset_of(row)?;
                if !names.insert(asset.name.clone()) {
                    return Err(Error::Manifest(format!(
                        "duplicate asset name {}",
                        asset.name
                    )));
                }
                if asset.size == 0 {
                    return Err(Error::Manifest(format!(
                        "asset {}: empty payload span at +{}",
                        asset.name, asset.offset
                    )));
                }
                let end = asset.end()?;
                if self.payload_len != u64::MAX && end > self.payload_len {
                    return Err(Error::Manifest(format!(
                        "asset {} ends at {} B but the payload is only {} B",
                        asset.name, end, self.payload_len
                    )));
                }
                Ok(asset)
            })
            .collect()
    }

    /// The facts a v4 package carried in section 1, built natively from
    /// `PublisherMetadata` and the `ModelIndex`.
    pub fn facts(&self) -> Result<Facts> {
        let index = Msg::new(self.index);
        let info = Info {
            version: self.index_version,
            blobs: index
                .msgs(facts::index::ASSETS)?
                .into_iter()
                .map(manifest::asset_of)
                .collect::<Result<_>>()?,
            engram: None,
            sampling: index
                .msg(facts::index::SAMPLING)?
                .map(manifest::sampling_of)
                .transpose()?,
            tokens: index
                .msg(facts::index::TOKENS)?
                .map(manifest::tokens_of)
                .transpose()?,
            base: index
                .msg(facts::index::CONTRACT)?
                .map(base_model)
                .transpose()?,
            raw: self.index.to_vec(),
            frontend_raw: index.bytes(facts::index::TOKENS)?.unwrap_or(&[]).to_vec(),
        };
        Ok(Facts {
            namespace: self.namespace.clone(),
            source: self.official_source.clone(),
            hashes: Vec::new(),
            info,
            grammar: grammar_carrier(Msg::new(self.groups[0].body), index)?,
            raw: self.groups[0].body.to_vec(),
        })
    }

    /// The signed `ServingContract` (`ModelIndex.f10`), parsed from the
    /// envelope's own `ModelIndex` bytes. Never from the file tail.
    pub fn serving_contract(&self) -> Result<crate::contract::ServingContract> {
        let index = Msg::new(self.index);
        let body = index
            .bytes(facts::index::CONTRACT)?
            .ok_or_else(|| Error::Manifest("the model index carries no serving contract".into()))?;
        crate::contract::ServingContract::parse_record(body)
            .ok_or_else(|| Error::Manifest("serving contract could not be parsed".into()))
    }

    /// The signed [`crate::ParallelismContract`] declared in
    /// `ModelIndex.preparation` (`field 12`), defaulting to TP when omitted.
    pub fn parallelism(&self) -> Result<crate::ParallelismContract> {
        let index = Msg::new(self.index);
        crate::preparation::declared_parallelism(index.msg(12)?, self.ranks.len())
    }

    /// The signed `ModelContract` (`ServingContract.f3`) with its graph
    /// contracts, cache geometry, vision capacity and frontend contract.
    pub fn model_contract(&self) -> Result<crate::contract::ModelContract> {
        let index = Msg::new(self.index);
        let contract = index
            .msg(facts::index::CONTRACT)?
            .ok_or_else(|| Error::Manifest("the model index carries no serving contract".into()))?;
        let body = contract
            .bytes(facts::contract::PLAN)?
            .ok_or_else(|| Error::Manifest("the serving contract has no model contract".into()))?;
        crate::contract::parse_model_contract(body).ok_or_else(|| {
            Error::Manifest("the signed model contract carries no graph contracts".into())
        })
    }

    /// The signed `FrontendSettings` (`ModelIndex.f8`). Absence is the empty
    /// declaration (stop ids and image settings default), not an error.
    pub fn frontend_settings(&self) -> Result<crate::contract::FrontendSettings> {
        let index = Msg::new(self.index);
        match index.bytes(facts::index::TOKENS)? {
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
        if stored.len() as u64 != entry.stored_bytes {
            return Err(Error::Container(format!(
                "resource at +{offset:#x}: read {} B but the catalog declares {} B",
                stored.len(),
                entry.stored_bytes
            )));
        }
        if *compressed {
            // One digest per stored 4 MiB chunk: the compressed stream is
            // authenticated before the decoder sees a byte of it. The catalog
            // check already made the counts equal; the zip is that statement.
            if entry.sha256.len() != stored.chunks(CHUNK as usize).count() {
                return Err(Error::Crypto(format!(
                    "resource at +{offset:#x}: {} digest(s) for {} stored chunk(s)",
                    entry.sha256.len(),
                    stored.chunks(CHUNK as usize).count()
                )));
            }
            let chunk_count = entry.sha256.len();
            let workers = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(chunk_count);
            if workers >= 2 {
                let per_worker = chunk_count.div_ceil(workers);
                let stored_slice = stored.as_slice();
                let digests = entry.sha256.as_slice();
                let first_mismatch: Option<(usize, [u8; 32], [u8; 32])> =
                    std::thread::scope(|scope| {
                        let mut handles = Vec::with_capacity(workers);
                        for worker in 0..workers {
                            let lo = worker * per_worker;
                            if lo >= chunk_count {
                                break;
                            }
                            let hi = (lo + per_worker).min(chunk_count);
                            handles.push(scope.spawn(move || {
                                for (i, expected) in digests.iter().enumerate().take(hi).skip(lo) {
                                    let start = i * (CHUNK as usize);
                                    let end = (start + CHUNK as usize).min(stored_slice.len());
                                    let actual = crate::crypto::sha256(&stored_slice[start..end]);
                                    if actual != *expected {
                                        return Some((i, *expected, actual));
                                    }
                                }
                                None
                            }));
                        }
                        let mut best = None;
                        for handle in handles {
                            let res = handle
                                .join()
                                .expect("format6 read_resource sha256 worker panicked");
                            if best.is_none() {
                                best = res;
                            }
                        }
                        best
                    });
                if let Some((i, expected, actual)) = first_mismatch {
                    return Err(Error::Crypto(format!(
                        "resource at +{offset:#x}: stored chunk {i} digest mismatch \
                         (expected {}, got {})",
                        hex::encode(expected),
                        hex::encode(actual)
                    )));
                }
            } else {
                for (i, (chunk, digest)) in stored
                    .chunks(CHUNK as usize)
                    .zip(entry.sha256.iter())
                    .enumerate()
                {
                    let actual = crate::crypto::sha256(chunk);
                    if actual != *digest {
                        return Err(Error::Crypto(format!(
                            "resource at +{offset:#x}: stored chunk {i} digest mismatch \
                             (expected {}, got {})",
                            hex::encode(digest),
                            hex::encode(actual)
                        )));
                    }
                }
            }
        } else {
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
            decompress_single_frame(&stored, entry.plain_bytes)
                .map_err(|e| Error::Crypto(format!("resource at +{offset:#x}: {e}")))
        } else {
            Ok(stored)
        }
    }

    /// Read and authenticate one catalog resource into plaintext using a
    /// caller-owned `stored_buf` scratch buffer and positional `read_into`
    /// callback. Designed for worker pools decoding many resources in parallel
    /// (reuses the compressed scratch buffer and avoids nested thread spawning).
    pub(crate) fn read_resource_with_buf(
        &self,
        offset: u64,
        stored_buf: &mut Vec<u8>,
        read_into: &mut dyn FnMut(u64, &mut [u8]) -> Result<()>,
    ) -> Result<Vec<u8>> {
        let Some((compressed, entry)) = self.resources.get(&offset) else {
            return Err(Error::Manifest(format!(
                "no signed resource is catalogued at +{offset:#x}"
            )));
        };
        let stored_len = usize::try_from(entry.stored_bytes).map_err(|_| {
            Error::Container(format!(
                "resource at +{offset:#x}: stored size {} B exceeds host address space",
                entry.stored_bytes
            ))
        })?;
        if stored_buf.len() < stored_len {
            stored_buf
                .try_reserve(stored_len - stored_buf.len())
                .map_err(|e| {
                    Error::Container(format!(
                        "resource at +{offset:#x}: cannot allocate {stored_len} B for stored bytes: {e}"
                    ))
                })?;
            stored_buf.resize(stored_len, 0);
        }
        let stored = &mut stored_buf[..stored_len];
        read_into(entry.offset, stored).map_err(|e| {
            Error::Container(format!(
                "resource at +{offset:#x}: reading {} stored bytes: {e}",
                entry.stored_bytes
            ))
        })?;
        if *compressed {
            let chunk_count = stored.chunks(CHUNK as usize).count();
            if entry.sha256.len() != chunk_count {
                return Err(Error::Crypto(format!(
                    "resource at +{offset:#x}: {} digest(s) for {} stored chunk(s)",
                    entry.sha256.len(),
                    chunk_count
                )));
            }
            for (i, (chunk, digest)) in stored
                .chunks(CHUNK as usize)
                .zip(entry.sha256.iter())
                .enumerate()
            {
                let actual = crate::crypto::sha256(chunk);
                if actual != *digest {
                    return Err(Error::Crypto(format!(
                        "resource at +{offset:#x}: stored chunk {i} digest mismatch \
                         (expected {}, got {})",
                        hex::encode(digest),
                        hex::encode(actual)
                    )));
                }
            }
            decompress_single_frame(stored, entry.plain_bytes)
                .map_err(|e| Error::Crypto(format!("resource at +{offset:#x}: {e}")))
        } else {
            let actual = crate::crypto::sha256(stored);
            if entry.sha256.len() != 1 || actual != entry.sha256[0] {
                return Err(Error::Crypto(format!(
                    "resource at +{offset:#x}: plaintext digest mismatch (expected {}, got {})",
                    entry.sha256.first().map(hex::encode).unwrap_or_default(),
                    hex::encode(actual)
                )));
            }
            Ok(stored.to_vec())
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
                let mut at = part.offset;
                let mut left = part.nbytes;
                while left > 0 {
                    let count = left.min(CHUNK);
                    let bytes = read(at, count).map_err(|e| {
                        Error::Container(format!(
                            "{what} stored data part at +{at}: reading {count} B: {e}"
                        ))
                    })?;
                    if bytes.len() as u64 != count {
                        return Err(Error::Container(format!(
                            "{what} stored data part at +{at}: read {} B, expected {count} B",
                            bytes.len()
                        )));
                    }
                    hash.update(&bytes);
                    at = at.checked_add(count).ok_or_else(|| {
                        Error::Container(format!("{what} stored data part at +{at} overflows u64"))
                    })?;
                    left -= count;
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

    /// Stream every stored-data range through one reusable chunk buffer (no
    /// per-4 MiB allocation per chunk) and verify its SHA-256.
    pub fn verify_stored_data_into(
        &self,
        read_into: &mut dyn FnMut(u64, &mut [u8]) -> Result<()>,
    ) -> Result<()> {
        let mut buf = Vec::new();
        for (i, data) in self.data.iter().enumerate() {
            verify_one_stored_data(i, data, &mut buf, read_into)?;
        }
        Ok(())
    }

    /// Verify every stored-data range across worker threads using a thread-safe
    /// positioned reader (`pread`), reusing one chunk buffer per worker and
    /// preserving deterministic lowest-index error precedence.
    pub fn verify_stored_data_parallel<F>(&self, read_into: F) -> Result<()>
    where
        F: Fn(u64, &mut [u8]) -> Result<()> + Sync,
    {
        let workers = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(self.data.len())
            .min(8);
        if workers <= 1 {
            let mut buf = Vec::new();
            let mut read_mut = |off: u64, dst: &mut [u8]| read_into(off, dst);
            for (i, data) in self.data.iter().enumerate() {
                verify_one_stored_data(i, data, &mut buf, &mut read_mut)?;
            }
            return Ok(());
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        let results: Vec<std::sync::Mutex<Option<Result<()>>>> = (0..self.data.len())
            .map(|_| std::sync::Mutex::new(None))
            .collect();
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    let mut buf = Vec::new();
                    let mut read_mut = |off: u64, dst: &mut [u8]| read_into(off, dst);
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= self.data.len() {
                            break;
                        }
                        let res = verify_one_stored_data(i, &self.data[i], &mut buf, &mut read_mut);
                        *results[i].lock().expect("result mutex poisoned") = Some(res);
                    }
                });
            }
        });
        for slot in results {
            if let Some(res) = slot.into_inner().expect("result mutex poisoned") {
                res?;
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
        self.resources
            .iter()
            .map(|(&offset, (_, entry))| {
                let plain = self.read_resource(offset, read)?;
                if plain.len() as u64 != entry.plain_bytes {
                    return Err(Error::Crypto(format!(
                        "resource at +{offset:#x} decoded to {} B but declares {} B",
                        plain.len(),
                        entry.plain_bytes
                    )));
                }
                Ok((offset, entry.plain_bytes))
            })
            .collect()
    }

    /// Verify every catalog resource through one reusable stored-bytes buffer.
    pub fn verify_resources_into(
        &self,
        read_into: &mut dyn FnMut(u64, &mut [u8]) -> Result<()>,
    ) -> Result<Vec<(u64, u64)>> {
        let mut stored_buf = Vec::new();
        let mut out = Vec::with_capacity(self.resources.len());
        for (&offset, &(compressed, ref entry)) in &self.resources {
            out.push(verify_one_resource(
                offset,
                compressed,
                entry,
                &mut stored_buf,
                read_into,
            )?);
        }
        Ok(out)
    }

    /// Verify every catalog resource across worker threads using a thread-safe
    /// positioned reader (`pread`), preserving deterministic `BTreeMap` offset
    /// ordering for both returned entries and first-error precedence.
    pub fn verify_resources_parallel<F>(&self, read_into: F) -> Result<Vec<(u64, u64)>>
    where
        F: Fn(u64, &mut [u8]) -> Result<()> + Sync,
    {
        let entries: Vec<(u64, bool, &ProtectedResource)> = self
            .resources
            .iter()
            .map(|(&offset, (compressed, entry))| (offset, *compressed, entry))
            .collect();
        let workers = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(entries.len())
            .min(8);
        if workers <= 1 {
            let mut stored_buf = Vec::new();
            let mut read_mut = |off: u64, dst: &mut [u8]| read_into(off, dst);
            let mut out = Vec::with_capacity(entries.len());
            for (offset, compressed, entry) in entries {
                out.push(verify_one_resource(
                    offset,
                    compressed,
                    entry,
                    &mut stored_buf,
                    &mut read_mut,
                )?);
            }
            return Ok(out);
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        type ResourceSlot = std::sync::Mutex<Option<Result<(u64, u64)>>>;
        let results: Vec<ResourceSlot> = (0..entries.len())
            .map(|_| std::sync::Mutex::new(None))
            .collect();
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    let mut stored_buf = Vec::new();
                    let mut read_mut = |off: u64, dst: &mut [u8]| read_into(off, dst);
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= entries.len() {
                            break;
                        }
                        let (offset, compressed, entry) = entries[i];
                        let res = verify_one_resource(
                            offset,
                            compressed,
                            entry,
                            &mut stored_buf,
                            &mut read_mut,
                        );
                        *results[i].lock().expect("result mutex poisoned") = Some(res);
                    }
                });
            }
        });
        let mut out = Vec::with_capacity(entries.len());
        for slot in results {
            if let Some(res) = slot.into_inner().expect("result mutex poisoned") {
                out.push(res?);
            }
        }
        Ok(out)
    }
}

fn verify_one_stored_data(
    index: usize,
    data: &StoredData,
    buf: &mut Vec<u8>,
    read_into: &mut dyn FnMut(u64, &mut [u8]) -> Result<()>,
) -> Result<()> {
    use sha2::Digest;
    let what = if index == 0 { "shared" } else { "rank" };
    let mut hash = sha2::Sha256::new();
    for part in &data.parts {
        let mut at = part.offset;
        let mut left = part.nbytes;
        while left > 0 {
            let count = left.min(CHUNK);
            let count_usize = count as usize;
            if buf.len() < count_usize {
                buf.resize(count_usize, 0);
            }
            let slice = &mut buf[..count_usize];
            read_into(at, slice).map_err(|e| {
                Error::Container(format!(
                    "{what} stored data part at +{at}: reading {count} B: {e}"
                ))
            })?;
            hash.update(slice);
            at = at.checked_add(count).ok_or_else(|| {
                Error::Container(format!("{what} stored data part at +{at} overflows u64"))
            })?;
            left -= count;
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
    Ok(())
}

fn verify_one_resource(
    offset: u64,
    compressed: bool,
    entry: &ProtectedResource,
    stored_buf: &mut Vec<u8>,
    read_into: &mut dyn FnMut(u64, &mut [u8]) -> Result<()>,
) -> Result<(u64, u64)> {
    let stored_len = usize::try_from(entry.stored_bytes).map_err(|_| {
        Error::Container(format!(
            "resource at +{offset:#x}: stored size {} B exceeds host address space",
            entry.stored_bytes
        ))
    })?;
    if stored_buf.len() < stored_len {
        stored_buf.resize(stored_len, 0);
    }
    let stored = &mut stored_buf[..stored_len];
    read_into(entry.offset, stored).map_err(|e| {
        Error::Container(format!(
            "resource at +{offset:#x}: reading {} stored bytes: {e}",
            entry.stored_bytes
        ))
    })?;
    if compressed {
        let chunk_count = stored.chunks(CHUNK as usize).count();
        if entry.sha256.len() != chunk_count {
            return Err(Error::Crypto(format!(
                "resource at +{offset:#x}: {} digest(s) for {} stored chunk(s)",
                entry.sha256.len(),
                chunk_count
            )));
        }
        for (i, (chunk, digest)) in stored
            .chunks(CHUNK as usize)
            .zip(entry.sha256.iter())
            .enumerate()
        {
            let actual = crate::crypto::sha256(chunk);
            if actual != *digest {
                return Err(Error::Crypto(format!(
                    "resource at +{offset:#x}: stored chunk {i} digest mismatch \
                     (expected {}, got {})",
                    hex::encode(digest),
                    hex::encode(actual)
                )));
            }
        }
        let plain = decompress_single_frame(stored, entry.plain_bytes)
            .map_err(|e| Error::Crypto(format!("resource at +{offset:#x}: {e}")))?;
        if plain.len() as u64 != entry.plain_bytes {
            return Err(Error::Crypto(format!(
                "resource at +{offset:#x} decoded to {} B but declares {} B",
                plain.len(),
                entry.plain_bytes
            )));
        }
    } else {
        let actual = crate::crypto::sha256(stored);
        if entry.sha256.len() != 1 || actual != entry.sha256[0] {
            return Err(Error::Crypto(format!(
                "resource at +{offset:#x}: plaintext digest mismatch (expected {}, got {})",
                entry.sha256.first().map(hex::encode).unwrap_or_default(),
                hex::encode(actual)
            )));
        }
        if stored.len() as u64 != entry.plain_bytes {
            return Err(Error::Crypto(format!(
                "resource at +{offset:#x} decoded to {} B but declares {} B",
                stored.len(),
                entry.plain_bytes
            )));
        }
    }
    Ok((offset, entry.plain_bytes))
}

/// The `BaseModel` view of one `ServingContract` record. Fields 4.. are the
/// served capacities; every numeric field at or above `max_context` is kept
/// in `extra` so a reader can still print an unknown declaration.
fn base_model(c: Msg<'_>) -> Result<BaseModel> {
    let plan = match c.msg(facts::contract::PLAN)? {
        Some(plan) => manifest::plan_of(plan)?,
        None => Plan::default(),
    };
    let mut extra = Vec::new();
    for field in c.fields()? {
        if let Some(value) = field.as_u64() {
            if field.num >= facts::contract::MAX_CONTEXT {
                extra.push((field.num as u64, value));
            }
        }
    }
    Ok(BaseModel {
        id: c.str_or(facts::contract::MODEL_ID, "")?,
        commit: c.str_or(facts::contract::COMMIT, "")?,
        plan,
        max_context: c.u64_or(facts::contract::MAX_CONTEXT, 0)?,
        prefill_chunk: c.u64_or(facts::contract::PREFILL_CHUNK, 0)?,
        pages: c.u64_or(facts::contract::PAGES, 0)?,
        spec: c.str_or(facts::contract::SPEC, "")?,
        arch: c.str_or(facts::contract::ARCH, "")?,
        extra,
        raw: c.0.to_vec(),
    })
}

/// The grammar claim is signed in either carrier (the format-6 metadata block
/// or the `ModelIndex`), but exactly one: two claims would be ambiguous.
fn grammar_carrier(
    metadata: Msg<'_>,
    index: Msg<'_>,
) -> Result<Option<manifest::GrammarCapability>> {
    let mut claim = None;
    for message in [
        metadata.msg(facts::index::GRAMMAR)?,
        index.msg(facts::index::GRAMMAR)?,
    ]
    .into_iter()
    .flatten()
    {
        if claim.is_some() {
            return Err(Error::Manifest(
                "grammar capability is declared in both signed metadata carriers".into(),
            ));
        }
        claim = Some(manifest::GrammarCapability::parse(message)?);
    }
    Ok(claim)
}

/// Decode exactly one zstd frame into `expected` bytes with the format's
/// fixed window bound. The frame's declared size is the catalog's plaintext
/// length; a frame that decodes to another length is refused, not truncated.
pub fn decompress_single_frame(stored: &[u8], expected: u64) -> Result<Vec<u8>> {
    use zstd::stream::raw::{DParameter, Decoder, InBuffer, Operation, OutBuffer};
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
    let mut plain = Vec::new();
    plain.try_reserve_exact(capacity).map_err(|e| {
        Error::Crypto(format!(
            "cannot allocate {capacity} B for a zstd frame: {e}"
        ))
    })?;

    thread_local! {
        static ZSTD_DECODER: RefCell<Option<Decoder<'static>>> = const { RefCell::new(None) };
    }

    ZSTD_DECODER.with(|cell| -> Result<()> {
        let mut slot = cell.borrow_mut();
        let decoder = match slot.as_mut() {
            Some(existing) => {
                existing
                    .reinit()
                    .map_err(|e| Error::Crypto(format!("zstd decoder failed to start: {e}")))?;
                existing
            }
            None => {
                let fresh = Decoder::new()
                    .map_err(|e| Error::Crypto(format!("zstd decoder failed to start: {e}")))?;
                slot.insert(fresh)
            }
        };
        decoder
            .set_parameter(DParameter::WindowLogMax(WINDOW_LOG))
            .map_err(|e| Error::Crypto(format!("zstd window rejected: {e}")))?;

        let mut inp = InBuffer::around(stored);
        let mut out = OutBuffer::around_pos(&mut plain, 0);
        loop {
            let remaining = decoder
                .run(&mut inp, &mut out)
                .map_err(|e| Error::Crypto(format!("zstd frame is corrupt: {e}")))?;
            if remaining == 0 {
                return Ok(());
            }
            if out.pos() == capacity {
                // Output filled the declared capacity, yet the frame has not
                // finished: probe for overflow bytes (or trailing checksum).
                let mut probe_buf = [0u8; 64];
                loop {
                    let prev_in = inp.pos();
                    let mut probe = OutBuffer::around(&mut probe_buf);
                    let rem = decoder
                        .run(&mut inp, &mut probe)
                        .map_err(|e| Error::Crypto(format!("zstd frame is corrupt: {e}")))?;
                    if probe.pos() > 0 {
                        return Err(Error::Crypto(format!(
                            "zstd frame decodes past the catalog's {expected} B"
                        )));
                    }
                    if rem == 0 {
                        return Ok(());
                    }
                    if inp.pos() == prev_in {
                        return Err(Error::Crypto(
                            "zstd frame is corrupt: unexpected EOF".into(),
                        ));
                    }
                }
            }
            if inp.pos() == stored.len() {
                return Err(Error::Crypto(
                    "zstd frame is corrupt: unexpected EOF".into(),
                ));
            }
        }
    })?;

    if plain.len() as u64 != expected {
        return Err(Error::Crypto(format!(
            "zstd frame decoded to {} B but the catalog declares {expected} B",
            plain.len()
        )));
    }
    Ok(plain)
}

#[cfg(test)]
#[rustfmt::skip]
pub(crate) mod tests;

#[cfg(test)]
mod decompress_fast_tests {
    use super::*;

    #[test]
    fn reused_zstd_decoder_enforces_single_frame_bounds_and_recovers() {
        let plain1 = b"first format6 executable payload bytes 0123456789".repeat(64);
        let plain2 = b"second frame that must not be concatenated".repeat(16);
        let comp1 = zstd::bulk::compress(&plain1, 3).unwrap();
        let comp2 = zstd::bulk::compress(&plain2, 3).unwrap();

        // Exact single frame succeeds.
        assert_eq!(
            decompress_single_frame(&comp1, plain1.len() as u64).unwrap(),
            plain1
        );

        // Overlong frame (declared smaller than decoded) is refused.
        let err = decompress_single_frame(&comp1, (plain1.len() - 1) as u64).unwrap_err();
        assert!(err.to_string().contains("decodes past"), "{err}");

        // Underlong frame (declared larger than decoded) is refused.
        let err = decompress_single_frame(&comp1, (plain1.len() + 1) as u64).unwrap_err();
        assert!(err.to_string().contains("decoded to"), "{err}");

        // Concatenated two-frame stream stops after frame 1 (refuses total len).
        let mut concat = comp1.clone();
        concat.extend_from_slice(&comp2);
        let err =
            decompress_single_frame(&concat, (plain1.len() + plain2.len()) as u64).unwrap_err();
        assert!(err.to_string().contains("decoded to"), "{err}");

        // Truncated frame is refused as corrupt/EOF.
        let err =
            decompress_single_frame(&comp1[..comp1.len() / 2], plain1.len() as u64).unwrap_err();
        assert!(err.to_string().contains("zstd"), "{err}");

        // Thread-local decoder recovers cleanly after errors.
        assert_eq!(
            decompress_single_frame(&comp1, plain1.len() as u64).unwrap(),
            plain1
        );
    }

    #[test]
    fn parallel_stored_data_and_resources_match_serial_and_preserve_error_order() {
        use sha2::Digest as _;

        let group_size = 64 * 1024usize;
        let mut payload = vec![0u8; 4 * group_size];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(37) ^ (i >> 5)) & 0xff) as u8;
        }
        let mut data = Vec::new();
        for g in 0..4usize {
            let off = (g * group_size) as u64;
            let sha: [u8; 32] =
                sha2::Sha256::digest(&payload[g * group_size..(g + 1) * group_size]).into();
            data.push(StoredData {
                nbytes: group_size as u64,
                sha256: sha,
                offset: off,
                parts: vec![Span {
                    offset: off,
                    nbytes: group_size as u64,
                    filename: String::new(),
                }],
            });
        }
        let mut resources = BTreeMap::new();
        let mut res_offsets = Vec::new();
        for r in 0..6usize {
            let plain = vec![(r as u8).wrapping_mul(19).wrapping_add(3); 4096 + r * 257];
            let compressed = r % 2 == 0;
            let stored = if compressed {
                zstd::bulk::compress(&plain, 1).unwrap()
            } else {
                plain.clone()
            };
            let off = payload.len() as u64;
            res_offsets.push(off);
            let digests: Vec<[u8; 32]> = if compressed {
                stored
                    .chunks(CHUNK as usize)
                    .map(|c| sha2::Sha256::digest(c).into())
                    .collect()
            } else {
                vec![sha2::Sha256::digest(&stored).into()]
            };
            payload.extend_from_slice(&stored);
            resources.insert(
                off,
                (
                    compressed,
                    ProtectedResource {
                        offset: off,
                        stored_bytes: stored.len() as u64,
                        plain_bytes: plain.len() as u64,
                        sha256: digests,
                    },
                ),
            );
        }
        let env = Format6 {
            raw: &[],
            package_id: [0u8; 32],
            signer: [0u8; 32],
            groups: Vec::new(),
            rank_groups: Vec::new(),
            namespace: String::new(),
            official_source: String::new(),
            development: true,
            declared_ranks: 4,
            index_version: 4,
            index: &[],
            ranks: Vec::new(),
            payload_len: payload.len() as u64,
            resources,
            data,
        };

        let read_slice = |buf: &[u8], off: u64, dst: &mut [u8]| -> Result<()> {
            let s = off as usize;
            let e = s + dst.len();
            if e > buf.len() {
                return Err(Error::Container("short read".into()));
            }
            dst.copy_from_slice(&buf[s..e]);
            Ok(())
        };
        let mut read_alloc = |off: u64, len: u64| -> Result<Vec<u8>> {
            let mut out = vec![0u8; len as usize];
            read_slice(&payload, off, &mut out)?;
            Ok(out)
        };

        env.verify_stored_data(&mut read_alloc).unwrap();
        env.verify_stored_data_into(&mut |o, d| read_slice(&payload, o, d))
            .unwrap();
        env.verify_stored_data_parallel(|o, d| read_slice(&payload, o, d))
            .unwrap();

        let serial_res = env.verify_resources(&mut read_alloc).unwrap();
        let into_res = env
            .verify_resources_into(&mut |o, d| read_slice(&payload, o, d))
            .unwrap();
        let par_res = env
            .verify_resources_parallel(|o, d| read_slice(&payload, o, d))
            .unwrap();
        assert_eq!(serial_res, into_res);
        assert_eq!(serial_res, par_res);

        // Deterministic lowest-index error precedence when two groups are tampered.
        let mut bad_groups = payload.clone();
        bad_groups[0] ^= 0xff; // group 0 ("shared")
        bad_groups[3 * group_size] ^= 0xff; // group 3 ("rank")
        let want_err = env
            .verify_stored_data(&mut |o, l| {
                let mut out = vec![0u8; l as usize];
                read_slice(&bad_groups, o, &mut out)?;
                Ok(out)
            })
            .unwrap_err()
            .to_string();
        for _ in 0..8 {
            let got_err = env
                .verify_stored_data_parallel(|o, d| read_slice(&bad_groups, o, d))
                .unwrap_err()
                .to_string();
            assert_eq!(got_err, want_err);
        }

        // Deterministic lowest-offset error precedence when two resources are tampered.
        let mut bad_res = payload.clone();
        bad_res[res_offsets[1] as usize] ^= 0xff;
        bad_res[res_offsets[4] as usize] ^= 0xff;
        let want_res_err = env
            .verify_resources(&mut |o, l| {
                let mut out = vec![0u8; l as usize];
                read_slice(&bad_res, o, &mut out)?;
                Ok(out)
            })
            .unwrap_err()
            .to_string();
        for _ in 0..8 {
            let got_res_err = env
                .verify_resources_parallel(|o, d| read_slice(&bad_res, o, d))
                .unwrap_err()
                .to_string();
            assert_eq!(got_res_err, want_res_err);
        }
    }

    #[test]
    fn read_resource_parallel_multi_chunk_verifies_and_reports_lowest_bad_chunk() {
        use sha2::Digest;

        // 13 MiB incompressible payload -> >= 3 stored 4 MiB chunks to exercise
        // parallel chunk SHA-256 verification and lowest-index error ordering.
        let mut x = 0x1234_5678_9abc_def0u64;
        let mut plain = vec![0u8; 13 * 1024 * 1024];
        for chunk in plain.chunks_exact_mut(8) {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            let v = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        let stored = zstd::bulk::compress(&plain, 1).unwrap();
        let chunk_count = stored.chunks(CHUNK as usize).count();
        assert!(chunk_count >= 3, "want >= 3 chunks, got {chunk_count}");
        let digests: Vec<[u8; 32]> = stored
            .chunks(CHUNK as usize)
            .map(|c| sha2::Sha256::digest(c).into())
            .collect();
        let mut resources = BTreeMap::new();
        resources.insert(
            0u64,
            (
                true,
                ProtectedResource {
                    offset: 0,
                    stored_bytes: stored.len() as u64,
                    plain_bytes: plain.len() as u64,
                    sha256: digests,
                },
            ),
        );
        let env = Format6 {
            raw: &[],
            package_id: [0u8; 32],
            signer: [0u8; 32],
            groups: Vec::new(),
            rank_groups: Vec::new(),
            namespace: String::new(),
            official_source: String::new(),
            development: true,
            declared_ranks: 1,
            index_version: 4,
            index: &[],
            ranks: Vec::new(),
            payload_len: stored.len() as u64,
            resources,
            data: Vec::new(),
        };
        let got = env
            .read_resource(0, &mut |off, len| {
                Ok(stored[off as usize..(off + len) as usize].to_vec())
            })
            .unwrap();
        assert_eq!(got, plain);

        // Tamper both chunk 1 and chunk 2: error must always report chunk 1.
        let mut bad = stored.clone();
        bad[CHUNK as usize] ^= 0xff;
        bad[2 * (CHUNK as usize)] ^= 0xff;
        for _ in 0..8 {
            let err = env
                .read_resource(0, &mut |off, len| {
                    Ok(bad[off as usize..(off + len) as usize].to_vec())
                })
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("stored chunk 1 digest mismatch"),
                "expected lowest bad chunk 1, got: {err}"
            );
        }
    }
}
