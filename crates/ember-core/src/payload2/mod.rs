//! Payload-format-2 packages (`flare.manifest` + `flare.locations`).
//!
//! This is the canonical ABI5 carrier: a `flare-payload` safetensors primary
//! holding three metadata tensors and one tensor per stored payload. The
//! envelope (`ProtectedPackage` version 2) signs a package body, one body per
//! prepared deployment and one body per native rank. Everything this module
//! parses is described in `flare-abi5/helios/proto/package.proto`.
//!
//! Ember's loader consumes a [`Directory`] plus a seekable payload image. Rather
//! than teach every consumer about payload slices, this module plans one
//! synthetic byte file containing exactly what the loader reads:
//!
//! * every allocation initializer's payload slice, grouped per allocation in
//!   destination order (one logical file per allocation),
//! * every decompressed executable resource (authenticated zstd chunks), and
//! * every frontend asset.
//!
//! `Directory.files` rows address that file by absolute offset, so
//! `Package::read_payload*` and `Package::read_file` work unchanged. The image
//! is materialized lazily per read range; the direct read path
//! ([`Payload2::read_direct_into`]) skips it entirely for stored slices.
//!
//! The image lives in `$TMPDIR/ember-payload2-<pid>-<n>`. It is removed by its
//! [`SyntheticPayload`] guard, by the process-exit cleanup
//! ([`cleanup_temp_payloads`], also called from the CLI's `main` guard) and by
//! the server's SIGTERM handler; [`sweep_stale_temp_payloads`] removes the
//! directories of the same uid that no live owner holds. The live-owner proof
//! is an exclusive `flock` on `payload.bin`, not the pid in the name: a boot
//! may reuse a dead boot's pid. An mmap of the
//! package cannot replace it: `Directory` offsets interleave per-allocation
//! raw slices with zstd-decompressed resources and frontend assets, so a
//! package mapping would push payload-slice translation and decompression into
//! every loader read instead of one lazily written image.
//!
//! Admission has two policies ([`AdmissionOptions`]):
//!
//! * [`AdmissionMode::Fast`] (the serving default) verifies every Ed25519 body,
//!   the ordered rank set and the signed schema, and checks that every stored
//!   span's descriptor, location, tensor and file length exist. It reads no
//!   weight byte. The byte-level pass then runs in the background (or is
//!   skipped when a matching persistent receipt proves a previous boot did it);
//!   a mismatch poisons the world with [`Error::Admission`].
//! * [`AdmissionMode::Paranoid`] is [`Payload2::authenticate`]: the complete
//!   streaming pass — every stored byte, executable chunk chain, asset,
//!   derivation and content-id digest — before admission.
//!
//! What is parsed but not executed is refused rather than guessed: see
//! [`Payload2::preflight`], which ports Flare's fail-closed tuned-binding
//! validation (the referenced startup tuning graphs are launched by `serve`).

use crate::container::{self, Layout};
use crate::crypto::sha256;
use crate::manifest::{
    Asset, Backing, CatalogRow, CudaContext, Device, Directory, ExecutionGraphRow, Extent, Facts,
    FileRow, Footer, Global, Info, InputBindingRow, Memory, ModuleResource, Reservation,
    SchedulerBuffer, SchedulerLayout, TunedBinding, TuningGraphRow,
};
use crate::pb::{put_bytes, put_str, put_u64, Msg};
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Once, OnceLock, Weak};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[rustfmt::skip]
mod admit;
#[rustfmt::skip]
mod content;
#[rustfmt::skip]
mod family;
#[rustfmt::skip]
mod facts;
#[rustfmt::skip]
mod image;
#[rustfmt::skip]
mod io;
#[rustfmt::skip]
mod package;
#[rustfmt::skip]
mod pacing;
#[rustfmt::skip]
mod parse;
#[rustfmt::skip]
mod rank;
#[rustfmt::skip]
mod read;
mod resource_cache;
#[rustfmt::skip]
mod schema;
mod signed_bodies;
#[rustfmt::skip]
mod sources;
#[rustfmt::skip]
mod validate;
#[rustfmt::skip]
mod validation;

use self::image::{temp_payload, NEXT_TEMP};
use self::parse::*;
use self::rank::*;
use self::sources::*;
use self::validate::*;

pub use self::image::build_container;
pub use self::image::cleanup_temp_payloads;
pub use self::image::cleanup_temp_payloads_signal_safe;
pub use self::image::sweep_stale_temp_payloads;
pub use self::image::wire;
pub(crate) use self::pacing::VerifyPacing;
pub(crate) use self::parse::parse_engram;
pub use self::read::DirectGraphRaw;
pub(crate) use self::schema::engram_encoding_geometry;
pub use self::validate::{
    cp4_terminal_prefill_capacity, is_cp_decode_graph_name, is_narrow_graph_name,
    is_served_graph_name, parse_coexec_packed_terminal_prefill, strip_cp_decode_graph_prefix,
    strip_logical_decode_graph_prefix, strip_narrow_graph_prefix, unserved_graphs, UnservedGraph,
    NARROW_GRAPH_PREFIX,
};

/// Payload carrier version this build reads.
pub const FORMAT_VERSION: u32 = 2;
/// Fixed compressed-chunk size for executable resources.
pub const MAX_CHUNK: usize = 4 << 20;
/// Bound on one compressed executable read into memory (cubins and graphs).
const MAX_RESOURCE_IN_MEMORY: u64 = 1 << 30;
/// Measured C1 verify graph: seven paid positions, at most six offered drafts.
pub const ONE_LANE_CALIBRATED_GRAPH: &str = "packed-speculative1x8-drafts7-tokens7";

/// How a payload-2 boot treats the signed bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AdmissionMode {
    /// Verify every signature and the signed structure now; re-derive the
    /// content identity and every stored byte hash in the background (or skip
    /// that pass when a matching receipt proves a previous boot did it).
    /// This is the default serving boot. Boot does not read weight bytes.
    #[default]
    Fast,
    /// Today's full streaming authentication: signature, schema, every stored
    /// byte, every executable chunk and the content identity, before the
    /// package is admitted. The explicit audit path.
    Paranoid,
}

/// Where a fast admission's byte-level proof comes from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReceiptStatus {
    /// No receipt cache is configured.
    Disabled,
    /// No usable receipt for this package: a background verification runs.
    Cold,
    /// Every expected span receipt matched this package and its files. No
    /// background verification is started.
    Warm,
    /// A warm receipt written by an install-time seal, after a full streaming
    /// pass on the installing host. The first serving boot skips the cold
    /// background pass exactly as it would for `Warm`.
    Sealed,
    /// No receipt matched when a synchronous read-only admission started; the
    /// complete streaming pass ran and wrote a warm receipt for the next
    /// reader. Unlike `Warm`, this admission paid the bytes. `invalidated`
    /// carries the reason a stale receipt was rejected first, so the caller
    /// still reports it.
    Written { invalidated: Option<String> },
    /// A receipt existed but did not match; it was dropped and the cache is
    /// cold for this package.
    Invalid(String),
}

impl ReceiptStatus {
    pub fn is_warm(&self) -> bool {
        matches!(self, Self::Warm | Self::Sealed)
    }
}

/// How one boot wants to admit a payload-2 package.
#[derive(Debug, Clone)]
pub struct AdmissionOptions {
    pub mode: AdmissionMode,
    /// Persistent receipt cache path. `None` disables the cache; fast admission
    /// still defers verification.
    pub receipts: Option<PathBuf>,
    /// When true, a cold byte pass runs in the background after admission
    /// returns (the serving boot). When false, a cold byte pass runs
    /// synchronously before admission returns: the process has no lifetime to
    /// defer it into.
    pub defer: bool,
}

impl Default for AdmissionOptions {
    fn default() -> Self {
        Self::fast()
    }
}

/// One foreground read's lifetime marker; dropping it releases the shared I/O
/// lease and lets the deferred pass take a chunk.
pub(crate) struct ForegroundRead<'a> {
    _io: Option<std::sync::RwLockReadGuard<'a, ()>>,
}

/// A boot upload or an in-flight request. While any hold is live the deferred
/// byte pass makes no I/O progress, so a first token never queues behind it.
pub struct ForegroundHold {
    pacing: Arc<VerifyPacing>,
}

impl Drop for ForegroundHold {
    fn drop(&mut self) {
        self.pacing.foreground.fetch_sub(1, Ordering::AcqRel);
    }
}

/// The state of the byte-level proof behind an admitted package.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerificationStatus {
    /// No admission has run.
    NotAdmitted,
    /// Admitted on signatures and structure; the background pass is running.
    Deferred,
    /// The full streaming pass completed this boot.
    Verified,
    /// A matching receipt proved the stored bytes on a previous boot; no hash
    /// was run this boot.
    Cached,
    /// The signed v2.1 per-slice digest table composed to the declared
    /// content id and every 4 KiB witness matched. The middle of a large
    /// slice is covered by the signed digest, not by a byte pass.
    Declared,
    /// A byte-level check failed. Every read and launch of this package must
    /// refuse; the world is poisoned.
    Poisoned { error: String },
}

impl VerificationStatus {
    pub fn is_poisoned(&self) -> bool {
        matches!(self, Self::Poisoned { .. })
    }
}

/// What one admission did, for a boot log or a test.
#[derive(Debug, Clone)]
pub struct AdmissionReport {
    pub bodies: usize,
    pub mode: AdmissionMode,
    pub receipts: ReceiptStatus,
    /// A background verification was started by this call.
    pub deferred: bool,
    /// The proof this admission's policy asked for is already in hand:
    /// paranoid/full, a warm receipt, or a v2.1 signed-table admission.
    pub verified: bool,
    /// Stored bytes this admission call requested: the complete streaming
    /// pass, or the v2.1 table and witness reads. Zero when a matching receipt
    /// proved the bytes, when the pass was deferred, or when the package was
    /// already admitted.
    pub bytes_hashed: u64,
}

const RECEIPT_VERSION: u32 = 1;
/// Environment override for the persistent receipt cache path.
pub const RECEIPT_CACHE_ENV: &str = "EMBER_RECEIPT_CACHE";

/// The default receipt cache: `$EMBER_RECEIPT_CACHE`, else
/// `$XDG_CACHE_HOME/ember/payload2-receipts.json`, else
/// `$HOME/.cache/ember/payload2-receipts.json`. `None` when no cache location
/// can be derived (the package still boots fast, with a background pass).
pub fn default_receipt_path() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os(RECEIPT_CACHE_ENV) {
        if !path.is_empty() {
            return Some(PathBuf::from(path));
        }
    }
    if let Some(cache) = std::env::var_os("XDG_CACHE_HOME").filter(|value| !value.is_empty()) {
        return Some(PathBuf::from(cache).join("ember/payload2-receipts.json"));
    }
    std::env::var_os("HOME")
        .filter(|value| !value.is_empty())
        .map(|home| PathBuf::from(home).join(".cache/ember/payload2-receipts.json"))
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct ReceiptBook {
    version: u32,
    packages: BTreeMap<String, PackageReceipt>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PackageReceipt {
    signer: String,
    content_id: Option<String>,
    content_version: Option<u64>,
    world: usize,
    spans: BTreeMap<String, SpanReceipt>,
    /// Unix seconds when the byte-level pass that wrote this receipt finished.
    #[serde(default)]
    verified_at: u64,
    /// True when the receipt came from an explicit install-time seal
    /// (`ember seal`) after a full pass, not from a deferred background pass.
    #[serde(default)]
    sealed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct SpanReceipt {
    size: u64,
    file: String,
    tensor: String,
    stamp: ReceiptStamp,
}

/// The file identity a payload receipt is keyed on: size, mtime, device and
/// inode. `ctime` is deliberately absent. Hard-linking a stored file — what
/// every `--reuse-weights` pack does — bumps the shared inode's ctime without
/// changing a byte, so a receipt keyed on ctime goes cold for every package
/// sharing those inodes. The bytes are proved by the verification pass; the
/// metadata only detects a file replaced or rewritten after that.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct ReceiptStamp {
    len: u64,
    mtime_s: i64,
    mtime_ns: i64,
    dev: u64,
    ino: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct FileStamp {
    len: u64,
    mtime_s: i64,
    mtime_ns: i64,
    ctime_s: i64,
    ctime_ns: i64,
    dev: u64,
    ino: u64,
}

impl FileStamp {
    /// The subset a payload receipt is keyed on; see [`ReceiptStamp`] for why
    /// `ctime` is excluded.
    fn receipt_stamp(&self) -> ReceiptStamp {
        ReceiptStamp {
            len: self.len,
            mtime_s: self.mtime_s,
            mtime_ns: self.mtime_ns,
            dev: self.dev,
            ino: self.ino,
        }
    }

    fn of(path: &Path) -> Result<Self> {
        let meta = std::fs::metadata(path)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            Ok(Self {
                len: meta.len(),
                mtime_s: meta.mtime(),
                mtime_ns: meta.mtime_nsec(),
                ctime_s: meta.ctime(),
                ctime_ns: meta.ctime_nsec(),
                dev: meta.dev(),
                ino: meta.ino(),
            })
        }
        #[cfg(not(unix))]
        {
            let modified = meta.modified().unwrap_or(UNIX_EPOCH);
            let since = modified.duration_since(UNIX_EPOCH).unwrap_or_default();
            Ok(Self {
                len: meta.len(),
                mtime_s: since.as_secs() as i64,
                mtime_ns: since.subsec_nanos() as i64,
                ctime_s: 0,
                ctime_ns: 0,
                dev: 0,
                ino: 0,
            })
        }
    }
}

/// One stored payload a full verification would hash, named by its signed
/// content id. Receipts are keyed by `(package id, span content id)`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SpanRef {
    id: [u8; 32],
    size: u64,
    file: String,
    tensor: String,
    stamp: FileStamp,
}

/// Which key a receipt entry belongs to. `package_id` is the signed package
/// identity; the signer fingerprint is included so a re-signed package with
/// the same id cannot inherit another publisher's proof.
fn receipt_package_key(package_id: &[u8; 32], signer: &[u8; 32]) -> String {
    format!("{}:{}", hex::encode(package_id), hex::encode(signer))
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|since| since.as_secs())
        .unwrap_or(0)
}

/// Read a receipt book. A missing file, an unknown schema version and a
/// corrupt document all mean "no receipt": the next boot is cold, never a
/// refusal and never a crash.
fn read_receipt_book(path: &Path) -> ReceiptBook {
    let Ok(bytes) = std::fs::read(path) else {
        return ReceiptBook::default();
    };
    let Ok(book) = serde_json::from_slice::<ReceiptBook>(&bytes) else {
        return ReceiptBook::default();
    };
    if book.version != RECEIPT_VERSION {
        return ReceiptBook::default();
    }
    book
}

/// Atomically replace the receipt book. The file is written in the same
/// directory and renamed, mode 0600 on Unix: receipts are a verification
/// proof, so they are private to the serving user.
fn write_receipt_book(path: &Path, book: &ReceiptBook) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let temp = path.with_extension(format!(
        "tmp-{}-{}",
        std::process::id(),
        NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
    ));
    let bytes = serde_json::to_vec(book)?;
    let mut options = OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&temp)?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    drop(file);
    match std::fs::rename(&temp, path) {
        Ok(()) => Ok(()),
        Err(error) => {
            let _ = std::fs::remove_file(&temp);
            Err(error.into())
        }
    }
}

/// Tensor names of the payload carrier.
pub const MANIFEST: &str = "flare.manifest";
pub const LOCATIONS: &str = "flare.locations";
pub const DERIVATIONS: &str = "flare.derivations";

const RESERVED_TRANSPORT: [&str; 6] = [
    "completion_records",
    "completion_logprobs",
    "prompt_logprobs",
    "proposal_confidence",
    "completion_speculative_survival",
    "readiness_timestamps",
];

/// `PublisherMetadata.f13`, inside the Ed25519-signed `PackageBody`. This is
/// the same additive field number format 6 uses for content-id v1; the nested
/// message is [`crate::ContentIdentity`].
pub const CONTENT_IDENTITY_FIELD: u32 = 13;
/// `PublisherMetadata.f14`, the composable v2.1 carrier.
pub const CONTENT_IDENTITY_V21_FIELD: u32 = crate::content::DECLARATION_V21_FIELD;

/// Parse `PackageBody.publisher.f13` or `.f14` from the signed package body.
///
/// The package body is a set of fields, and protobuf permits a repeated
/// singular field on the wire. This reader refuses more than one publisher
/// block or more than one declaration rather than choosing one: two signed
/// declarations would make "the" content id ambiguous. A v2.1 declaration is
/// valid only in field 14 and v1/v2 only in field 13; the producer's reader
/// applies the same rule.
fn read_content_identity(body: &Msg<'_>) -> Result<Option<crate::ContentIdentity>> {
    let mut publisher: Option<&[u8]> = None;
    for field in body.fields()? {
        if field.num != 5 {
            continue;
        }
        let crate::pb::Val::Bytes(bytes) = field.value else {
            return Err(Error::Manifest(
                "package publisher metadata is not a message".into(),
            ));
        };
        if publisher.is_some() {
            return Err(Error::Manifest(
                "package body carries more than one publisher metadata block".into(),
            ));
        }
        publisher = Some(bytes);
    }
    let Some(publisher) = publisher else {
        return Ok(None);
    };
    let mut found: Option<(u32, &[u8])> = None;
    for field in Msg::new(publisher).fields()? {
        if field.num != CONTENT_IDENTITY_FIELD && field.num != CONTENT_IDENTITY_V21_FIELD {
            continue;
        }
        let crate::pb::Val::Bytes(bytes) = field.value else {
            return Err(Error::Manifest(
                "content identity field is not a message".into(),
            ));
        };
        if found.is_some() {
            return Err(Error::Manifest(
                "content identity field occurs more than once".into(),
            ));
        }
        found = Some((field.num, bytes));
    }
    let Some((carrier, raw)) = found else {
        return Ok(None);
    };
    let declaration = crate::ContentIdentity::parse(raw)?;
    if carrier == CONTENT_IDENTITY_V21_FIELD && declaration.version != crate::content::VERSION_V21 {
        return Err(Error::Manifest(format!(
            "content identity v{} is carried in the v2.1 field",
            declaration.version
        )));
    }
    if carrier == CONTENT_IDENTITY_FIELD && declaration.version == crate::content::VERSION_V21 {
        return Err(Error::Manifest(
            "content identity v2.1 is carried in field 13".into(),
        ));
    }
    Ok(Some(declaration))
}

// ------------------------------------------------------------------ wire types

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PayloadSlice {
    pub payload_id: Vec<u8>,
    pub offset: u64,
    pub nbytes: u64,
}

/// One `PackageBody.deployments` commitment: the deployment id and the SHA-256
/// of the exact serialized `DeploymentBody` that must carry it.
#[derive(Debug, Clone)]
struct BodyCommitment {
    deployment_id: String,
    digest: [u8; 32],
}

/// One `DeploymentBody.ranks` commitment.
#[derive(Debug, Clone)]
struct RankCommitment {
    rank: u32,
    digest: [u8; 32],
}

/// One signed `DeploymentBody` and the commitment it must satisfy.
#[derive(Debug, Clone)]
struct SignedDeployment {
    index: usize,
    body: Vec<u8>,
    signature: Vec<u8>,
    rank_commitments: Vec<RankCommitment>,
}

/// One signed `RankBody` and its location in the envelope.
#[derive(Debug, Clone)]
struct SignedRank {
    deployment: usize,
    rank: u32,
    body: Vec<u8>,
    signature: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PayloadUse {
    pub(crate) slice: PayloadSlice,
    /// `PayloadUse.role`: Weights, TunedWeights, InitialState, Kernels,
    /// Graphs or Frontend. The role is an authenticated consumer class and
    /// part of the signed contract, not a comment on the bytes.
    pub(crate) role: u64,
}

/// One `DeploymentBody.engram` catalog, authenticated with the parent body and
/// staged before any consumer can read a row.
///
/// Geometry is signed (`package.proto`: `Engram`, `EngramTable`, `EngramHash`).
/// The selected rank's planes are the only ones this process maps, hashes and
/// stages. Every declared shard's signed descriptor, span and row-bytes
/// geometry is validated, so a package cannot hide an unbacked or misaligned
/// partition behind rank 0; that validation is not a claim that the other
/// ranks' bytes were hashed or authenticated.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Payload2Engram {
    /// Raw token ID -> compressed vocabulary ID. Empty means the table is
    /// indexed by the GPU's own EOS-XOR mailbox (`EOS_XOR_MODULO`).
    pub token_map: Vec<u32>,
    pub pad_token_id: u32,
    pub compressed_vocabulary: u32,
    pub tables: Vec<Payload2EngramTable>,
}

/// One validated `EngramTable` and the selected rank's staged planes.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Payload2EngramTable {
    pub layer: u32,
    pub rows: u64,
    pub embedding_width: u32,
    pub scale_block: u32,
    /// `EngramTable.Encoding`: 1 = FP8_E4M3_E8M0, 2 = NVFP4_E4M3_GLOBAL.
    pub encoding: u64,
    pub weight_buffer: String,
    pub scale_buffer: String,
    pub hash_buffer: String,
    pub ready_event: String,
    pub request_buffer: String,
    pub global_scale: f32,
    pub method: u64,
    pub orders: Vec<u32>,
    pub multipliers: Vec<u64>,
    pub primes: Vec<u64>,
    pub offsets: Vec<u64>,
    /// Rank whose partition this process stages (0 in this build).
    pub selected_rank: u32,
    /// First global row of the selected partition (0 for a shared table).
    pub selected_first_row: u64,
    /// Rows in the selected partition (the whole table when unsharded).
    pub selected_rows: u64,
    /// Synthetic-image offsets of the selected weights/scales planes.
    pub weights_offset: u64,
    pub scales_offset: u64,
    pub weights_bytes: u64,
    pub scales_bytes: u64,
    /// How the signed hash offsets address rows. Omitted from serialized
    /// plans for the span-local layout, so a shared or legacy partitioned
    /// table prints exactly what it printed before head partitions existed.
    #[serde(skip_serializing_if = "EngramRowLayout::is_span_local")]
    pub row_layout: EngramRowLayout,
    /// Rank-local compact staging: the hash-column width this rank's graph
    /// declares when the package stages `canonical / world` columns instead
    /// of all of them. `None` is the canonical (full) layout and is omitted
    /// from serialized plans, so a 24-head plan prints exactly what it
    /// printed before compact staging existed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub staged_heads: Option<usize>,
}

/// How a table's signed hash offsets address its stored rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EngramRowLayout {
    /// `offset + x` indexes the selected span directly. Every shared table
    /// is this shape, and so is a partitioned table whose heads all fit the
    /// smallest partition (the TP2 handoff fixture): each rank hashes every
    /// head into its own rows.
    #[default]
    SpanLocal,
    /// Offsets are rows of the whole partitioned table and every head's
    /// `[offset, offset + prime)` lies inside exactly one rank's partition
    /// (recipes `EmbeddingHeadPartition`, the Wave-6 gb202 TP4 export). The
    /// selected rank reads `offset - first_row + x` for the heads inside its
    /// span; every other head is DEAD (zero-filled) on this rank, which is
    /// what the device request remap publishes for a head it does not own.
    HeadPartitioned,
}

impl EngramRowLayout {
    /// Classify a signed table. Head-partitioned exactly when some head
    /// does not fit the smallest partition: a span-local table needs every
    /// head inside every rank's rows, and a head-partitioned one places at
    /// least one head past partition 0 (validation requires every partition
    /// to own a head), so the two shapes never overlap. This only names the
    /// layout; [`Payload2::validate_engram`] proves its geometry.
    pub(crate) fn classify(
        shard_rows: impl Iterator<Item = u64>,
        primes: &[u64],
        offsets: &[u64],
    ) -> Self {
        let Some(min_rows) = shard_rows.min() else {
            return EngramRowLayout::SpanLocal;
        };
        let fits = primes
            .iter()
            .zip(offsets)
            .all(|(&prime, &offset)| offset.checked_add(prime).is_some_and(|end| end <= min_rows));
        if fits {
            EngramRowLayout::SpanLocal
        } else {
            EngramRowLayout::HeadPartitioned
        }
    }

    pub(crate) fn is_span_local(&self) -> bool {
        *self == EngramRowLayout::SpanLocal
    }
}

/// One Engram plane's physical storage: an absolute offset inside one package
/// file. The lazy row source reads rows here directly, so the 196.6 GB weight
/// planes never enter a boot image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngramPlaneSpan {
    pub file: PathBuf,
    pub offset: u64,
    pub bytes: u64,
}

/// One declared rank-local shard span, without any claim that its bytes were
/// read or authenticated. Used to report plan evidence for packages this build
/// cannot authenticate (a multi-rank envelope) and by the non-authenticating
/// geometry path.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct Payload2EngramShard {
    pub layer: u32,
    pub rank: u32,
    pub first_row: u64,
    pub rows: u64,
}

/// One rank-local graph from the signed `RankBody.graphs` catalog.
///
/// `kind`, capacities and speculation fields are copied from the matching
/// signed `ExecutionGraph` when the rank declares one; a graph with no
/// execution descriptor keeps empty/zero values rather than borrowing another
/// rank's or the contract's. The name and resource id are the rank's own.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct RankGraphBinding {
    pub name: String,
    pub resource_id: u64,
    pub node_count: u64,
    pub edge_count: u64,
    pub kind: String,
    pub sampling_mode: String,
    pub batch_capacity: u64,
    pub token_capacity: u64,
    pub packed_token_capacity: u64,
    pub draft_tokens: Option<u64>,
    pub verify_tokens: Option<u64>,
    pub speculation_enabled: Option<bool>,
    /// `ExecutionGraph.draft_source`: 0 none, 1 MTP, 2 copy.
    pub draft_source: u64,
}

/// The deployment's speculative declaration, restricted to the graphs this
/// rank actually declares. This is not a TP flag: it is the per-rank view.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct RankSpeculationBinding {
    pub widths: Vec<u64>,
    pub fixed_width: Option<u64>,
    pub token_capacity: u64,
    pub proposal_source: String,
    pub graphs: Vec<String>,
}

/// One rank-local Engram shard as this rank stages it.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct RankPleBinding {
    pub layer: u32,
    pub first_row: u64,
    pub rows: u64,
    pub weight_bytes: u64,
    pub scale_bytes: u64,
    pub encoding: u64,
    pub weight_buffer: String,
    pub scale_buffer: String,
    pub hash_buffer: String,
    pub request_buffer: String,
    pub ready_event: String,
}

/// One allocation declared by a rank body and its effective extent.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct RankAllocationBinding {
    pub name: String,
    pub address: Option<u64>,
    pub extent: u64,
    /// 0 DEVICE, 1 MAPPED_HOST, 2 PEER.
    pub memory: u64,
    pub alignment: u64,
    /// True for a runtime-sized (`Sizing`) allocation.
    pub runtime_sized: bool,
}

/// One signed payload range this rank materializes. `name` is the synthetic
/// file row, so the evidence names the exact allocation/plane.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct RankStorageExtent {
    pub name: String,
    pub bytes: u64,
    pub source: String,
}

/// One fully planned rank of the selected ABI5 deployment.
///
/// The directory, descriptors, steps and Engram catalog are rank-local; they
/// are built from this rank's signed body (and the selected deployment for
/// deployment-scoped planes) before any payload byte is authenticated. The
/// record therefore answers "what does this rank own?" without assuming rank
/// 0.
#[derive(Debug, Clone)]
pub struct Payload2RankView {
    pub rank: u32,
    pub deployment_id: String,
    /// SHA-256 of the exact signed `RankBody` bytes this view was built from.
    pub body_sha256: [u8; 32],
    pub directory: Directory,
    pub engram: Option<Payload2Engram>,
    /// Graphs, prepared weights and payload planes this rank owns.
    pub tensors: Vec<crate::rank::plan::RankTensorView>,
    pub graphs: Vec<RankGraphBinding>,
    pub speculation: Option<RankSpeculationBinding>,
    pub ple: Vec<RankPleBinding>,
    pub allocations: Vec<RankAllocationBinding>,
    pub reservations: Vec<Reservation>,
    pub storage_extents: Vec<RankStorageExtent>,
    /// Package + selected deployment + this rank's signed payload descriptors.
    descriptors: BTreeMap<Vec<u8>, u64>,
    /// This rank's materialization steps, in execution order.
    steps: Vec<MaterializeStep>,
    /// The parsed signed body, retained for validation without re-parsing.
    body: Rank,
}

/// Test-only: a minimal rank view for same-process world-validation tests.
///
/// A real view comes from a signed payload-2 package and cannot be built from
/// another module's tests, but the world validator must be tested with hostile
/// rank *views* (a PEER row that aliases the viewer's own VA, a PEER with no
/// owner, overlapping reservations), not only with hand-written schedules.
/// This fills just what `RankSchedule::for_payload2_rank` reads: the rank id,
/// its allocations, its reservations and one tensor over the first non-PEER
/// allocation. It never authenticates anything and never touches a device.
#[cfg(test)]
pub(crate) fn test_rank_view(
    rank: u32,
    allocations: Vec<RankAllocationBinding>,
    reservations: Vec<Reservation>,
) -> Payload2RankView {
    let mut tensors = Vec::new();
    if let Some(allocation) = allocations.iter().find(|allocation| allocation.memory != 2) {
        tensors.push(crate::rank::plan::RankTensorView {
            name: format!("test-weight-{rank}"),
            group: "test".into(),
            dtype: "u8".into(),
            bytes: allocation.extent,
            storage: crate::rank::plan::TensorStorage::Allocation {
                allocation: allocation.name.clone(),
                offset: 0,
            },
            va: allocation
                .address
                .map(|address| crate::rank::plan::VaRange::new(address, allocation.extent)),
        });
    }
    let directory = Directory {
        magic: Vec::new(),
        reservations: reservations.clone(),
        scheduler: None,
        context: CudaContext::default(),
        devices: Vec::new(),
        modules: Vec::new(),
        catalog: Vec::new(),
        graphs: Vec::new(),
        files: Vec::new(),
        table3: Vec::new(),
        table4: Vec::new(),
        footer: Footer {
            total: 0,
            hash: [0u8; 32],
            external: 0,
        },
        reservations_sha: String::new(),
    };
    Payload2RankView {
        rank,
        deployment_id: "test-deployment".into(),
        body_sha256: [0u8; 32],
        directory,
        engram: None,
        tensors,
        graphs: Vec::new(),
        speculation: None,
        ple: Vec::new(),
        allocations,
        reservations,
        storage_extents: Vec::new(),
        descriptors: BTreeMap::new(),
        steps: Vec::new(),
        body: Rank {
            rank,
            deployment_id: "test-deployment".into(),
            context: CudaContext::default(),
            reservations: Vec::new(),
            allocations: Vec::new(),
            initializers: Vec::new(),
            resources: Vec::new(),
            modules: Vec::new(),
            functions: Vec::new(),
            graphs: Vec::new(),
            events: Vec::new(),
            prepared_weights: None,
            execution: None,
            body_sha256: [0u8; 32],
        },
    }
}

impl Payload2RankView {
    /// The rank id this view describes.
    pub fn rank(&self) -> u32 {
        self.rank
    }

    /// The graphs this rank declares, in signed order.
    pub fn graphs(&self) -> &[RankGraphBinding] {
        &self.graphs
    }

    /// The rank-local PLE shard for `layer`, if the deployment declares one.
    pub fn ple_for_layer(&self, layer: u32) -> Option<&RankPleBinding> {
        self.ple.iter().find(|plane| plane.layer == layer)
    }

    /// The rank-local tensor view named `name`, from a prepared catalog or a
    /// signed payload plane.
    pub fn tensor(&self, name: &str) -> Option<&crate::rank::plan::RankTensorView> {
        self.tensors.iter().find(|tensor| tensor.name == name)
    }

    /// Bytes this rank materializes from signed payload slices and decoded
    /// executables. Host accounting only; no device is mapped.
    pub fn storage_bytes(&self) -> u64 {
        self.storage_extents.iter().map(|extent| extent.bytes).sum()
    }

    /// Signed per-module cubin resource descriptors for this rank, built from
    /// the in-memory `RankBody` with zero payload I/O.
    pub fn module_summaries(&self) -> Vec<ModuleResourceSummary> {
        self.body
            .modules
            .iter()
            .filter_map(|module| {
                let idx = usize::try_from(module.cubin).ok()?;
                let resource = self.body.resources.get(idx)?;
                Some(ModuleResourceSummary {
                    name: module.name.clone(),
                    decoded_nbytes: resource.decoded_nbytes,
                    chunk_nbytes: resource.chunk_nbytes,
                    chunk_sha256: resource.chunk_sha256.clone(),
                    has_globals: !module.globals.is_empty(),
                })
            })
            .collect()
    }
}

/// Signed metadata describing one module's cubin resource in a Payload-2 rank.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModuleResourceSummary {
    /// Module name in the rank directory and kernel catalog.
    pub name: String,
    /// Decoded ELF64 cubin length in bytes.
    pub decoded_nbytes: u64,
    /// Compressed chunk stride used to produce `chunk_sha256`.
    pub chunk_nbytes: u32,
    /// Signed SHA-256 digest of each uncompressed cubin chunk.
    pub chunk_sha256: Vec<[u8; 32]>,
    /// True when the rank manifest declares initialized module globals.
    pub has_globals: bool,
}

impl Payload2EngramTable {
    /// Bytes per row in each plane, derived from the signed encoding. This is
    /// the same geometry upstream's `Engram` staging checks (`FP8` = 256/8,
    /// `NVFP4` = 80/10).
    pub fn row_geometry(&self) -> (u64, u64) {
        let weight = if self.encoding == 1 {
            u64::from(self.embedding_width)
        } else {
            u64::from(self.embedding_width) / 2
        };
        let scales = u64::from(self.embedding_width) / u64::from(self.scale_block.max(1));
        (weight, scales.max(1))
    }

    /// Number of lookup heads the signed hash declares (canonical, 24 for the
    /// DSV41 tables).
    pub fn heads(&self) -> usize {
        self.primes.len()
    }

    /// Lookup columns this rank stages: the compact width when the plan
    /// declares one, else the canonical head count.
    pub fn staged_heads(&self) -> usize {
        self.staged_heads.unwrap_or_else(|| self.heads())
    }

    /// Canonical hash columns whose `[offset, offset + prime)` lies inside
    /// this table's selected shard span, in ascending canonical order. Empty
    /// for the full layout. This is the ownership derivation both the plan
    /// and the catalog use; it needs no head-index table in the package.
    pub fn owned_columns(&self) -> Vec<u32> {
        engram_owned_columns(
            &self.primes,
            &self.offsets,
            self.selected_first_row,
            self.selected_rows,
        )
    }

    /// Diagnostic label for the signed `EngramTable.Encoding`. An unknown
    /// value must not be printed as if it were NVFP4: `inspect` can read a
    /// parsed plan before authentication, so the label carries the raw value.
    pub fn encoding_label(&self) -> String {
        match self.encoding {
            1 => "FP8_E4M3_E8M0".into(),
            2 => "NVFP4_E4M3_GLOBAL".into(),
            other => format!("UNSUPPORTED_ENCODING({other})"),
        }
    }
}

/// Canonical hash columns whose `[offset, offset + prime)` starts inside the
/// span `[first_row, first_row + rows)`, ascending. A validated
/// head-partitioned table places every head's whole prime range inside
/// exactly one such span (`validate_head_partitions`), so the start test is
/// the ownership test; the strided `range(rank, 24, world)` order the recipe
/// uses falls out of iterating the canonical columns in order.
pub(crate) fn engram_owned_columns(
    primes: &[u64],
    offsets: &[u64],
    first_row: u64,
    rows: u64,
) -> Vec<u32> {
    offsets
        .iter()
        .zip(primes)
        .enumerate()
        .filter(|(_, (&offset, _prime))| offset >= first_row && offset - first_row < rows)
        .map(|(column, _)| u32::try_from(column).expect("an Engram table has at most 24 columns"))
        .collect()
}

#[derive(Debug, Clone)]
pub(crate) struct EngramWire {
    pub(crate) token_map: Vec<u32>,
    pub(crate) pad_token_id: u32,
    pub(crate) compressed_vocabulary: u32,
    pub(crate) tables: Vec<EngramTableWire>,
}

#[derive(Debug, Clone)]
pub(crate) struct EngramTableWire {
    pub(crate) layer: u32,
    pub(crate) rows: u64,
    pub(crate) embedding_width: u32,
    pub(crate) scale_block: u32,
    pub(crate) weights: Option<PayloadUse>,
    pub(crate) scales: Option<PayloadUse>,
    pub(crate) method: u64,
    pub(crate) orders: Vec<u32>,
    pub(crate) multipliers: Vec<u64>,
    pub(crate) primes: Vec<u64>,
    pub(crate) offsets: Vec<u64>,
    pub(crate) weight_buffer: String,
    pub(crate) scale_buffer: String,
    pub(crate) hash_buffer: String,
    pub(crate) ready_event: String,
    pub(crate) encoding: u64,
    pub(crate) request_buffer: String,
    pub(crate) global_scale: f32,
    pub(crate) shards: Vec<EngramShardWire>,
    /// Upstream's advisory prefetch mailbox (field 16, hyperflare-inference
    /// #566); empty when the export carries none. Validated, never read.
    pub(crate) prefetch_buffer: String,
}

#[derive(Debug, Clone)]
pub(crate) struct EngramShardWire {
    pub(crate) rank: u32,
    pub(crate) first_row: u64,
    pub(crate) rows: u64,
    pub(crate) weights: Option<PayloadUse>,
    pub(crate) scales: Option<PayloadUse>,
}

/// One `runtime.Relocation`: an 8-byte pointer or 128-byte TMA descriptor the
/// runtime writes after the allocation is mapped. Parsed and validated here so
/// an authentic package that needs one is refused by name rather than having
/// its stored bytes silently copied without the fixup.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Relocation {
    offset: u64,
    kind: u64,
    target: Option<(String, u64)>,
}

impl Relocation {
    fn width(&self) -> Option<u64> {
        match self.kind {
            0 => Some(8),
            1 => Some(128),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
struct DerivationSet {
    version: u32,
    derivations: Vec<Derivation>,
}

#[derive(Debug, Clone)]
struct Derivation {
    target: Vec<u8>,
    operations: Vec<DerivationOp>,
}

#[derive(Debug, Clone)]
enum DerivationOp {
    Copy {
        source: Vec<u8>,
        source_offset: u64,
        destination_offset: u64,
        contiguous: u64,
        extents: Vec<u64>,
        source_strides: Vec<u64>,
        destination_strides: Vec<u64>,
    },
    Fill {
        destination_offset: u64,
        length: u64,
        pattern: Vec<u8>,
    },
}

/// One synthetic-file range and the authenticated source that fills it.
/// Which signed descriptor scope authorizes a materialization step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum StepScope {
    /// Package-scoped bytes (frontend assets).
    Package,
    /// One rank's own signed payload descriptors.
    Rank(u32),
}

#[derive(Debug, Clone)]
struct MaterializeStep {
    file: String,
    offset: u64,
    size: u64,
    op: MaterializeOp,
    scope: StepScope,
}

#[derive(Debug, Clone)]
enum MaterializeOp {
    /// An initializer slice or module-global contents slice.
    Slice(PayloadUse),
    /// `rank.resources[index]`.
    Resource(usize),
    /// `asset_plans[index]`.
    Asset(usize),
}

#[derive(Debug, Clone)]
struct AssetPlan {
    name: String,
    sha256: [u8; 32],
    source: PayloadUse,
}

/// The signed identity of one v2.1 slice record.
#[derive(Clone, Copy)]
struct RecordKey<'a> {
    section: &'a str,
    rank: u32,
    name: &'a str,
}

/// Emit one content-id section of small, already-materialized items in
/// `(name, data)` order — the framing `crate::content::put_section` uses.
fn emit_inline_section(
    stream: &mut crate::content::ContentIdStream,
    name: &str,
    mut items: Vec<(String, Vec<u8>)>,
) {
    items.sort_by(|a, b| {
        a.0.as_bytes()
            .cmp(b.0.as_bytes())
            .then_with(|| a.1.cmp(&b.1))
    });
    stream.begin_section(name, items.len());
    for (item, data) in &items {
        stream.begin_item(item, data.len() as u64);
        stream.update(data);
    }
}

/// One derived section's items and the exact digest-material bytes they
/// contribute.
type DerivedSection = (Vec<(String, Vec<u8>)>, u64);

/// Digest material for one signed executable resource. Every field is signed
/// metadata: the stored payload descriptor id (the SHA-256 of the stored
/// bytes), the signed extent, the decoded length and the signed per-chunk
/// digests. The plaintext is a deterministic function of the stored chunk
/// chain, so no byte of it needs hashing.
fn derived_resource_item(resource: &Resource) -> Vec<u8> {
    let resource_id = resource.resource_id.to_le_bytes();
    let kind = resource.kind.to_le_bytes();
    let offset = resource.stored.offset.to_le_bytes();
    let nbytes = resource.stored.nbytes.to_le_bytes();
    let decoded = resource.decoded_nbytes.to_le_bytes();
    let chunk_nbytes = u64::from(resource.chunk_nbytes).to_le_bytes();
    let chunk_count = (resource.chunk_sha256.len() as u64).to_le_bytes();
    let mut fields: Vec<&[u8]> = vec![
        resource.stored.payload_id.as_slice(),
        &resource_id,
        &kind,
        &offset,
        &nbytes,
        &decoded,
        &chunk_nbytes,
        &chunk_count,
    ];
    fields.extend(resource.chunk_sha256.iter().map(|digest| digest.as_slice()));
    crate::content::derived_item("payload2.resource", &fields)
}

/// Digest material for one signed stored-payload extent: the descriptor id
/// (SHA-256 of the whole stored payload), the extent and the authenticated
/// consumer role. A slice's bytes are `payload[offset..offset+nbytes]`, so the
/// descriptor digest commits them without re-reading them.
fn derived_extent_item(
    source: &PayloadUse,
    descriptors: &BTreeMap<Vec<u8>, u64>,
) -> Result<Vec<u8>> {
    let slice = &source.slice;
    let described = descriptors.get(&slice.payload_id).copied().ok_or_else(|| {
        Error::Manifest(format!(
            "content identity: extent {} at {} (+{} B) names a payload no descriptor describes",
            hex::encode(&slice.payload_id),
            slice.offset,
            slice.nbytes
        ))
    })?;
    let role = source.role.to_le_bytes();
    Ok(crate::content::derived_item(
        "payload2.extent",
        &[
            slice.payload_id.as_slice(),
            &slice.offset.to_le_bytes(),
            &slice.nbytes.to_le_bytes(),
            &described.to_le_bytes(),
            &role,
        ],
    ))
}

#[derive(Debug, Clone)]
struct Location {
    id: Vec<u8>,
    file: String,
    tensor: String,
}

#[derive(Debug, Clone)]
struct Allocation {
    name: String,
    nbytes: u64,
    alignment: u64,
    address: Option<u64>,
    memory: Memory,
    sizing: Option<Sizing>,
    relocations: Vec<Relocation>,
}

#[derive(Debug, Clone, Copy)]
struct Sizing {
    /// `Capacity`: 0 = state rows, 1 = KV pages.
    capacity: u64,
    unit_bytes: u64,
    maximum: u64,
}

#[derive(Debug, Clone)]
struct Initializer {
    allocation: String,
    destination_offset: u64,
    source: PayloadUse,
}

#[derive(Debug, Clone)]
struct Resource {
    resource_id: u64,
    kind: u64,
    stored: PayloadSlice,
    decoded_nbytes: u64,
    chunk_nbytes: u32,
    chunk_sha256: Vec<[u8; 32]>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ModuleGlobal {
    symbol: String,
    nbytes: u64,
    contents: PayloadUse,
    relocations: Vec<Relocation>,
}

#[derive(Debug, Clone)]
struct Module {
    name: String,
    cubin: u64,
    globals: Vec<ModuleGlobal>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Function {
    module: String,
    symbol: String,
    parameter_sizes: Vec<u64>,
    attributes: Vec<(u32, i32)>,
}

#[derive(Debug, Clone)]
struct Graph {
    name: String,
    /// `GraphIndex.flags` (field 2): the bits passed verbatim to
    /// `cuGraphInstantiateWithFlags`. Official validation accepts only bits
    /// 0x1 and 0x8 (`format.rs:494-495`).
    flags: u64,
    resource: u64,
    node_count: u64,
    edge_count: u64,
}

#[derive(Debug, Clone)]
struct Buffer {
    name: String,
    nbytes: u64,
    dtype: String,
    shape: Vec<u64>,
    strides: Vec<u64>,
    reference: Option<BufferReference>,
}

/// A scheduler binding's `Reference{allocation, offset}` as it appeared on the
/// wire.
///
/// `offset` is `None` when field 2 was absent, not zero: protobuf omits a zero
/// scalar, and that absence is what distinguishes a runtime-sized `kv-*`
/// selector from an explicit device offset. `Reference` declares only the
/// allocation name and the offset, so there is no sibling field to carry.
#[derive(Debug, Clone)]
struct BufferReference {
    allocation: String,
    offset: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct GraphExecution {
    name: String,
    kind: String,
    sampling_mode: String,
    batch_capacity: u64,
    token_capacity: u64,
    packed_token_capacity: u64,
    prefill_capacity: u64,
    draft_tokens: Option<u64>,
    verify_tokens: Option<u64>,
    /// `ExecutionGraph.speculation_enabled` (field 10).
    speculation_enabled: Option<bool>,
    /// `ExecutionGraph.draft_source` (field 9): 0 none, 1 MTP, 2 copy.
    draft_source: u64,
    confidence_width: u64,
    estimated_duration_ns: u64,
    input_bindings: Vec<InputBindingRow>,
    tuned_bindings: Vec<TunedBinding>,
}

#[derive(Debug, Clone)]
struct TuningGraph {
    name: String,
    outputs: Vec<String>,
    status_buffer: String,
}

#[derive(Debug, Clone)]
struct Execution {
    abi_version: u32,
    max_active: u64,
    input_frame_bytes: u64,
    buffers: Vec<Buffer>,
    graphs: Vec<GraphExecution>,
    tuning_graphs: Vec<TuningGraph>,
    /// `Execution.completion_token_capacity` (field 7). ABI 6 sizes the
    /// completion table from it; ABI 5 packages omit it and mean 8.
    completion_token_capacity: u64,
}

/// One `RankBody.prepared_weights` catalog view. The catalog's `sources` and
/// `padding` are parsed enough to validate their extents; they are provenance,
/// not additional bytes this reader materializes.
#[derive(Debug, Clone)]
struct PreparedWeightView {
    name: String,
    group: String,
    dtype: String,
    element_bytes: u32,
    shape: Vec<u64>,
    stride: Vec<u64>,
    layout_type: String,
    /// Index into `RankBody.allocations`, not an allocation name.
    allocation: usize,
    offset: u64,
    nbytes: u64,
    sources: Vec<PreparedWeightSource>,
}

#[derive(Debug, Clone)]
struct PreparedWeightSource {
    tensor: String,
    ranges: Vec<(u64, u64)>,
    concatenation_axis: u64,
    pieces: Vec<PreparedWeightPiece>,
}

#[derive(Debug, Clone)]
struct PreparedWeightPiece {
    source_offset: u64,
    destination_offset: u64,
    contiguous_bytes: u64,
    extents: Vec<u64>,
    source_strides: Vec<u64>,
    destination_strides: Vec<u64>,
}

#[derive(Debug, Clone)]
struct PreparedWeightCatalog {
    version: u32,
    views: Vec<PreparedWeightView>,
    unavailable: Vec<String>,
}

#[derive(Debug, Clone)]
struct Rank {
    rank: u32,
    deployment_id: String,
    /// `RankBody.context` (field 3): signed CUDA context flags, cache config,
    /// and limits (`CU_LIMIT_STACK_SIZE`, etc.). Defaults to an empty context
    /// when field 3 is omitted by legacy synthetic fixtures.
    context: CudaContext,
    reservations: Vec<Reservation>,
    allocations: Vec<Allocation>,
    initializers: Vec<Initializer>,
    resources: Vec<Resource>,
    modules: Vec<Module>,
    functions: Vec<Function>,
    graphs: Vec<Graph>,
    /// `RankBody.events` (field 12): readiness events referenced by tables.
    events: Vec<String>,
    /// `RankBody.prepared_weights` (field 16).
    prepared_weights: Option<PreparedWeightCatalog>,
    execution: Option<Execution>,
    /// SHA-256 of the exact serialized `RankBody` this was parsed from.
    body_sha256: [u8; 32],
}

#[derive(Debug, Clone)]
struct Deployment {
    deployment_id: String,
    architecture: Vec<i32>,
    tensor_parallel: u32,
    /// `DeploymentBody.cluster.world` (field 5.1). `None` when the deployment
    /// carries no cluster block; single-host TP relies on `tensor_parallel`
    /// and the ordered rank commitments instead.
    cluster_world: Option<u32>,
    contract: SemanticContract,
    /// The exact serialized `ServingContract.model_contract` bytes.
    contract_raw: Vec<u8>,
    model_id: String,
    identity: String,
    max_sequence_tokens: u64,
    prefill_chunk_size: u64,
    /// `ServingContract.pages`: KV pages the runtime sizes its planes for.
    pages: u64,
    /// `ServingContract.state_rows`: continuation rows the runtime allocates.
    state_rows: u64,
    /// `ServingContract.snapshots`: prefix checkpoints the package prepares.
    snapshots: u64,
    /// `ServingContract.page_tokens`: tokens one KV page holds.
    page_tokens: u64,
    served_names: Vec<String>,
    max_active: Option<u64>,
    speculative_widths: Vec<u64>,
    speculative_fixed_width: Option<u64>,
    history_drafts: bool,
    speculative_proposal_source: String,
    speculative_token_capacity: u64,
    /// Parsed but not yet authenticated `DeploymentBody.engram`. The planes
    /// are validated against the signed descriptors before materialization.
    engram: Option<EngramWire>,
    /// Signed parallelism topology from `DeploymentBody.preparation` (field 10).
    parallelism: crate::ParallelismContract,
    ranks: Vec<Rank>,
}

/// The parts of the prepared model contract the fail-closed checks read.
///
/// `ModelContract.GraphContract.tuned_bindings` is field 9; ember parses it
/// exactly so the semantic/physical equality check is real rather than a
/// comparison of two empty vectors.
#[derive(Debug, Clone, Default)]
pub struct SemanticContract {
    pub version: u32,
    /// `ModelContract.vocabulary` (field 2).
    pub vocab: u64,
    /// `ModelContract.cache.page_tokens` (field 5, subfield 1).
    pub page_tokens: u64,
    pub graphs: Vec<SemanticGraph>,
    pub cache_regions: Vec<String>,
    pub page_tables: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SemanticGraph {
    pub name: String,
    pub kind: u64,
    pub inputs: Vec<String>,
    pub state: Vec<String>,
    pub pending_token: Option<String>,
    pub draft_cursor: Option<String>,
    /// `GraphContract.embedding_tables` (field 6): signed indices into the
    /// deployment's Engram catalog.
    pub embedding_tables: Vec<u32>,
    pub tuned_bindings: Vec<TunedBinding>,
    /// `GraphContract.terminal_prefill_min_tokens` (field 10), 0 when absent.
    /// Upstream declares it only in prepared contract 4; admission refuses a
    /// nonzero value (`validate_execution_shape`).
    pub terminal_prefill_min_tokens: u64,
}

// -------------------------------------------------------------- stored reads

/// One destination piece of a coalesced stored run.
///
/// `run_offset` is relative to the run's first stored byte. A piece is copied
/// from that byte range to `destination` on the device. Pieces in one run share
/// one physical read even when they belong to different allocations.
#[derive(Debug, Clone, Serialize)]
pub struct StoredPiece {
    pub run_offset: u64,
    pub destination: u64,
    pub bytes: u64,
}

/// One physically contiguous stored span that the loader reads exactly once.
#[derive(Debug, Clone, Serialize)]
pub struct StoredRun {
    /// Source file name from the signed location table (`""` = primary).
    pub source: String,
    /// Absolute byte offset in that source.
    pub offset: u64,
    pub bytes: u64,
    /// Destination pieces, ordered by `run_offset`.
    pub pieces: Vec<StoredPiece>,
}

/// A rank's weight upload rewritten from the synthetic-image order into the
/// stored-span layout: physically ordered, coalesced, one sequential pass.
#[derive(Debug, Clone, Default, Serialize)]
pub struct StoredReadPlan {
    pub runs: Vec<StoredRun>,
    /// Upload bytes the schedule asks for.
    pub logical_bytes: u64,
    /// Bytes the runs read, including gaps merged as a coalescing policy.
    pub stored_bytes: u64,
}

impl StoredReadPlan {
    /// `stored_bytes / logical_bytes`; `1.0` for an empty plan.
    pub fn amplification(&self) -> f64 {
        if self.logical_bytes == 0 {
            1.0
        } else {
            self.stored_bytes as f64 / self.logical_bytes as f64
        }
    }

    pub fn pieces(&self) -> usize {
        self.runs.iter().map(|run| run.pieces.len()).sum()
    }
}

/// Coalescing policy for [`Payload2::stored_read_plan`].
#[derive(Debug, Clone, Copy)]
pub struct StoredReadPlanOptions {
    /// Merge two runs in the same source when the gap between them is at most
    /// this many bytes. The default is one 512 KiB array stripe, so a read is
    /// not issued below the stripe size unless no neighbour is that close.
    pub merge_gap: u64,
    /// Never let gap-merging add more than this percentage of the logical
    /// bytes. Exact adjacency is always merged and costs nothing.
    pub max_extra_percent: u64,
}

impl Default for StoredReadPlanOptions {
    fn default() -> Self {
        Self {
            merge_gap: 512 << 10,
            max_extra_percent: 15,
        }
    }
}

/// I/O accounting for one boot: logical bytes the schedule asked for, bytes
/// the coalesced plan covers, and bytes the direct reader actually fetched
/// (including O_DIRECT block rounding).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct LoadIoStats {
    pub logical_bytes: u64,
    pub stored_bytes: u64,
    pub requested_bytes: u64,
    pub fetched_bytes: u64,
    pub runs: usize,
    pub pieces: usize,
}

impl LoadIoStats {
    /// `fetched_bytes / logical_bytes` when a read happened, else `1.0`.
    pub fn amplification(&self) -> f64 {
        let denominator = if self.logical_bytes != 0 {
            self.logical_bytes
        } else {
            self.stored_bytes
        };
        if denominator == 0 {
            1.0
        } else {
            self.fetched_bytes as f64 / denominator as f64
        }
    }
}

// ------------------------------------------------------------------- package

/// One same-process boot's proof of the signed envelope, not of any stored
/// bytes or selected rank. Holding the exact parsed view prevents even a
/// unique-Arc caller from mutating its public fields while this proof lives.
pub(crate) struct ServingEnvelope {
    _view: Arc<Payload2>,
    publisher: OnceLock<[u8; 32]>,
}

/// A parsed payload-format-2 package. Its synthetic payload image stays empty
/// until [`Payload2::authenticate`] verifies every required signature,
/// descriptor, executable chunk, asset, derivation and relocation.
#[derive(Debug)]
pub struct Payload2 {
    pub raw: Vec<u8>,
    pub package_id: [u8; 32],
    pub signer: [u8; 32],
    /// Ed25519 signature over the exact `PackageBody` bytes.
    package_signature: Vec<u8>,
    /// `PackageBody.deployments`, in commitment order.
    package_commitments: Vec<BodyCommitment>,
    signed_deployments: Vec<SignedDeployment>,
    signed_ranks: Vec<SignedRank>,
    /// Weak so the proof expires before this view can be exclusively owned.
    serving_envelope: Mutex<Weak<ServingEnvelope>>,
    /// Ranks the selected deployment signs.
    pub rank_ids: Vec<u32>,
    pub format_version: u32,
    pub model_identity: String,
    pub hardware_identity: String,
    pub namespace: String,
    pub official_source: String,
    pub development: bool,
    pub assets: Vec<Asset>,
    pub deployments: usize,
    pub ranks: usize,
    pub directory: Directory,
    /// The selected deployment's world size: the number of ordered rank
    /// commitments in its signed body. Rank 0 is `rank_views[0]`.
    world: usize,
    /// `DeploymentBody.cluster.world`, when the deployment declares a cluster.
    /// This is the signed world-size declaration a multi-rank package must
    /// match; `tensor_parallel` is the graph-width declaration.
    cluster_world: Option<u32>,
    /// Every planned rank of the selected deployment, ordered by rank id.
    rank_views: Vec<Payload2RankView>,
    /// The selected deployment's prepared contract.
    pub contract: SemanticContract,
    /// The exact serialized prepared model contract of the selected deployment.
    pub contract_raw: Vec<u8>,
    pub contract_version: u32,
    pub execution_abi: u32,
    pub model_id: String,
    /// `ServingContract.identity`: the prepared-checkpoint digest. Payload-2
    /// has no `BaseModel.commit`, so this is the signed parent/base identity.
    pub serving_identity: String,
    pub max_sequence_tokens: u64,
    pub prefill_chunk_size: u64,
    /// KV pages the serving contract sizes its planes for.
    pub pages: u64,
    /// Continuation rows the serving contract sizes its state pool for.
    pub state_rows: u64,
    /// Prefix checkpoints the package prepares.
    pub snapshots: u64,
    /// Tokens one KV page holds.
    pub page_tokens: u64,
    pub served_names: Vec<String>,
    pub max_active: u64,
    /// Signed speculative serving declarations (`ServingContract` fields
    /// 11–14 and 24). Empty widths mean the package declares no speculation.
    pub speculative_widths: Vec<u64>,
    pub speculative_fixed_width: Option<u64>,
    pub history_drafts: bool,
    pub speculative_proposal_source: String,
    pub speculative_token_capacity: u64,
    /// `Execution.completion_token_capacity` (field 7): the completion record
    /// width ABI 6 sizes its table from (8 when the package omits the field).
    pub completion_token_capacity: u64,
    /// `DeploymentBody.engram` as rank 0 stages it, when the package carries
    /// offloaded n-gram tables. `None` means the package declares none; a
    /// graph that names an embedding table then fails by name rather than
    /// reading zeros. Another rank's staging is its
    /// [`Payload2RankView::engram`].
    pub engram: Option<Payload2Engram>,
    /// The signed catalog bytes this package planned [`Payload2::engram`]
    /// from. Kept for authentication: the planned view carries synthetic
    /// offsets, while the wire view still names the slices that must be
    /// hashed and the shard coverage that must be complete.
    engram_wire: Option<EngramWire>,
    /// Signed parallelism topology from `DeploymentBody.preparation` (field 10).
    pub parallelism: crate::ParallelismContract,
    /// Host input frame size (`Execution.input_frame_bytes`). This is not the
    /// continuation pool; the pool is a state-row-sized allocation.
    pub input_frame_bytes: u64,
    pub deployment_id: String,
    pub tensor_parallel: u32,
    pub payload_len: u64,
    pub synthetic: SyntheticPayload,
    /// Lazy materialization state for the synthetic image. Authentication
    /// writes nothing; steps are published per read range
    /// ([`Payload2::ensure_range`]) so the image stays bounded to what a
    /// consumer actually reads.
    image: Mutex<ImageState>,
    /// Idle direct-read handle sets for the request/lazy paths. A handle set
    /// is taken out for one call and returned when it drops, so two readers
    /// never serialize their `pread`s behind one mutex. A boot rank owns a
    /// dedicated [`PayloadReader`] instead. The background verifier opens its
    /// own set, so a deferred pass can never hold a foreground handle.
    direct_sources: Mutex<Vec<Sources>>,
    /// Whole-payload digest results, shared by every handle set this package
    /// opens (boot ranks, pooled request readers, the deferred pass). The
    /// official loader hashes each signed payload once before serving and then
    /// accepts resources by their own compressed chunk chains; a boot that
    /// reads thousands of partial executable spans out of one payload must do
    /// the same or it re-reads that payload once per span.
    payload_digests: Arc<PayloadDigests>,
    /// Bounded single-flight cache of authenticated, decoded executable
    /// resources shared across ranks in the same process so multi-rank boots
    /// hash and zstd-decompress shared cubins once instead of `degree` times.
    resource_cache: Arc<resource_cache::ResourceDecodeCache>,
    /// Worker count for the whole-payload hash phase of a foreground pass.
    /// `0` uses [`std::thread::available_parallelism`]. This is a property of
    /// one audit run, not a serving policy: a paced (deferred) pass keeps one
    /// reader so it never competes with a boot or request.
    hash_workers: AtomicUsize,
    /// Foreground/background read coordination for the deferred byte pass.
    pacing: Arc<VerifyPacing>,
    /// `flare.derivations` was present (acquisition hints; verified, never
    /// installed by this build).
    pub has_derivations: bool,
    /// The primary this package was opened from, used to re-open sources while
    /// authenticating the synthetic image.
    primary: PathBuf,
    /// Pre-parsed container header layout of [`Self::primary`], shared across
    /// every [`Sources`] handle set so opening a reader does not re-read and
    /// re-parse the safetensors JSON header.
    primary_layout: Arc<Layout>,
    /// The selected rank's parsed body (rank 0 of deployment 0).
    selected_rank: Rank,
    /// The package + selected deployment + selected rank payload catalog. A
    /// slice is only authorised by a descriptor in this scope.
    descriptors: BTreeMap<Vec<u8>, u64>,
    /// The package + every signed deployment and rank descriptor. Engram
    /// shards belong to individual TP ranks, so validating all shards needs
    /// the package-wide signed catalog without widening the selected-rank
    /// read scope above.
    engram_descriptors: BTreeMap<Vec<u8>, u64>,
    /// Parsed `flare.derivations`, if present.
    derivations: Option<DerivationSet>,
    /// Unsigned physical placement set (`flare.locations`), validated before
    /// any descriptor is resolved through it.
    locations: Vec<Location>,
    /// Index from 32-byte payload id to its position in [`Self::locations`],
    /// shared with every [`Sources`] handle set this package opens.
    location_index: Arc<HashMap<Vec<u8>, usize>>,
    /// Exact synthetic-file layout, planned without reading payload bytes.
    steps: Vec<MaterializeStep>,
    asset_plans: Vec<AssetPlan>,
    /// Set only after every signature, descriptor, chunk, asset, derivation and
    /// relocation check has run and the synthetic image is complete.
    authenticated: AtomicBool,
    /// Set only after the full streaming pass completed (or a matching receipt
    /// proved an earlier pass). Fast admission sets `authenticated` from
    /// signatures and structure while this stays false until the proof lands.
    fully_verified: AtomicBool,
    /// Lock-free mirror of `matches!(verification, VerificationStatus::Poisoned { .. })`,
    /// updated under [`Self::verification`] so per-request and per-read poison
    /// checks avoid taking the mutex on the healthy path.
    poisoned: AtomicBool,
    /// Lock-free mirror of `matches!(verification, VerificationStatus::Cached)`.
    /// Updated under `self.verification` in `set_verification` so concurrent
    /// resource readers avoid locking `self.verification` on every span.
    receipt_cached: AtomicBool,
    /// Stored bytes requested by the last complete streaming pass that reached
    /// the content check. Zero until such a pass runs.
    full_pass_bytes: AtomicU64,
    /// Serializes concurrent authentication attempts on a shared `Payload2`.
    auth: Mutex<()>,
    /// Serializes fast admissions without waiting for a running background
    /// byte pass: the second rank of a same-process world must not block
    /// behind the first rank's 526 GB verification.
    admission: Mutex<()>,
    /// Deferred/complete byte-level verification state, paired with the
    /// condition variable a boot or test waits on.
    verification: Mutex<VerificationStatus>,
    verification_ready: Condvar,
    /// Receipt outcome of the last admission.
    receipt_status: Mutex<ReceiptStatus>,
    /// The background verification thread, when one was started.
    deferred: Mutex<Option<std::thread::JoinHandle<()>>>,
    /// File stamps taken when this package was admitted. A read re-stats only
    /// the files its range touches; a change poisons the world, which is the
    /// on-fault half of deferred verification.
    admission_stamps: Mutex<BTreeMap<String, FileStamp>>,
    /// `(rank, publisher_public_key)` pairs that have already passed rank
    /// signature verification and [`Payload2::preflight_for_rank`] on this
    /// authenticated package. Guarded by [`Payload2::require_authenticated`] on
    /// every lookup so a later background poison invalidates immediately.
    verified_ranks: Mutex<HashSet<(u32, [u8; 32])>>,
    /// The signed content identity declaration (`PackageBody.publisher.f13`),
    /// parsed at open and validated by [`Payload2::authenticate`].
    content: Option<crate::ContentIdentity>,
    /// The digest comparison computed by authentication. `None` until
    /// authentication succeeds; then it is always present, including the
    /// truthful `declared: None` result for an unextended package.
    content_check: Mutex<Option<crate::ContentVerification>>,
    /// A derived identity for an undeclared package, computed on first use and
    /// shared by every rank thread of a same-process world so a four-rank boot
    /// pays the streaming pass once, not once per rank.
    derived_content: Mutex<Option<crate::DerivedContentIdentity>>,
    /// `FrontendSettings.eos_token_ids` (field 3), widened from the wire.
    pub frontend_eos: Vec<u64>,
    /// `FrontendSettings.image`, when the package declares an image profile.
    pub frontend_image: Option<crate::contract::ImageSettings>,
    /// `FrontendSettings.image_placeholder_token_id` (field 6), the atomic
    /// prompt token a native frontend expands into an image span.
    pub frontend_placeholder: Option<u32>,
    sampling: Option<crate::manifest::Sampling>,
    tokens_eos: String,
}

/// The temp file materialized from payload slices, removed on drop.
#[derive(Debug)]
pub struct SyntheticPayload {
    dir: PathBuf,
    file: PathBuf,
    /// The process-exit registry slot, when one was free at creation.
    slot: Option<usize>,
    /// An open `payload.bin` descriptor holding an exclusive `flock` for this
    /// image's lifetime. The stale sweep treats a held lock as the live-owner
    /// proof, so a pid reused by a later boot cannot make a dead directory look
    /// live.
    #[cfg(unix)]
    _lock: Option<File>,
}

/// Incremental state of the lazily materialized synthetic image: one
/// completion bit per planned step (set only after that step's bytes are
/// fully written), the single writer handle, and the first failure.
#[derive(Debug, Default)]
struct ImageState {
    done: Vec<bool>,
    writer: Option<File>,
    failure: Option<String>,
}

/// Upper bound on idle handle sets in the per-call pool. A same-process rank
/// world plus request threads stays well below it; past the cap a returned set
/// is closed rather than kept forever.
const MAX_IDLE_SOURCE_SETS: usize = 16;

/// One borrowed handle set from [`Payload2::direct_sources`]. The lock is held
/// only to take or return the set, never across a read, so callers never
/// serialize each other's `pread`s.
struct SourcesLease<'a> {
    owner: &'a Payload2,
    sources: Option<Sources>,
}

impl std::ops::Deref for SourcesLease<'_> {
    type Target = Sources;
    fn deref(&self) -> &Sources {
        self.sources.as_ref().expect("lease holds a source set")
    }
}

impl std::ops::DerefMut for SourcesLease<'_> {
    fn deref_mut(&mut self) -> &mut Sources {
        self.sources.as_mut().expect("lease holds a source set")
    }
}

impl Drop for SourcesLease<'_> {
    fn drop(&mut self) {
        let Some(mut sources) = self.sources.take() else {
            return;
        };
        // Only a set that stayed on the primary file is pooled. A set that
        // opened companion files holds their handles and scratch for the life
        // of the pool slot; keeping many such sets would multiply fds and
        // pinned scratch across request threads. Primary-only sets are cheap
        // to keep and are what a weight/request read usually needs.
        if sources.files.len() > 1 {
            return;
        }
        sources.trim_idle_buffers();
        let mut pool = self
            .owner
            .direct_sources
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if pool.len() < MAX_IDLE_SOURCE_SETS {
            pool.push(sources);
        }
    }
}

/// A boot rank's own reader set. Every rank of a same-process world opens one,
/// so four rank threads read concurrently instead of queueing on one shared
/// mutex. It also carries the byte counters the `Load.` receipt reports.
pub struct PayloadReader {
    owner: Arc<Payload2>,
    sources: Sources,
    base_fetched: u64,
    requested_bytes: u64,
}

impl PayloadReader {
    /// Read a stored physical span. The source file's admission stamp is
    /// checked before the bytes are served, exactly like a synthetic-image
    /// read, so a changed file poisons the world instead of serving bytes no
    /// proof covers. The span itself is trusted: callers pass a run resolved
    /// from [`StoredReadPlan`], not an arbitrary offset.
    pub fn read_stored(&mut self, source: &str, offset: u64, buf: &mut [u8]) -> Result<()> {
        self.owner.require_authenticated()?;
        // Boot weight reads are foreground I/O; the deferred pass must not
        // overlap one with its exclusive chunk even outside the boot hold.
        let before;
        {
            let _foreground = self.owner.pacing.enter();
            self.owner.check_file_stamp(source)?;
            before = self.sources.io_stats();
            self.sources.read_raw(source, offset, buf)?;
        }
        self.note(before);
        Ok(())
    }

    /// Decode one executable resource from this reader's handles, verifying
    /// every stored chunk digest and the signed payload descriptor before the
    /// bytes are decoded.
    ///
    /// The official reader hashes each compressed chunk before zstd consumes
    /// it (`helios/src/package/protection.rs:1045-1066`); a resource whose
    /// bytes changed is refused before any consumer sees them. The deferral
    /// that used to skip this for module cubins traded that refusal for boot
    /// CPU, and left a tampered cubin to the driver. The signed payload
    /// descriptor behind a partial span is proved once per package
    /// ([`PayloadDigests`]), so N modules out of one `kernels` payload cost
    /// N chunk chains and one payload hash, not N payload hashes.
    pub fn read_resource(&mut self, offset: u64, nbytes: u64) -> Result<Vec<u8>> {
        self.owner.require_authenticated()?;
        let (resource, scope) = self.owner.planned_resource(offset, nbytes)?;
        self.owner
            .check_file_stamp(self.owner.resource_file(resource)?)?;
        let descriptors = self.owner.descriptors_for_scope(scope)?;
        let before;
        let plain;
        let verify_whole = !self.owner.trusts_receipt_whole_payload();
        {
            let _foreground = self.owner.pacing.enter();
            before = self.sources.io_stats();
            plain = self.sources.decompress_resource_checked(
                resource,
                descriptors,
                &self.owner.locations,
                verify_whole,
            )?;
        }
        self.note(before);
        Ok(plain)
    }

    /// Decode one executable resource, sharing the authenticated plaintext
    /// across `expected_readers` concurrent rank threads reading the same
    /// [`Payload2`] instance.
    ///
    /// Every caller still authenticates its own `planned_resource`, backing
    /// file stamp, and rank-scoped payload descriptor before consulting the
    /// shared cache; the cache key includes the full stored slice and signed
    /// `chunk_sha256` list, and each entry evicts immediately once the final
    /// expected reader consumes it. Single-rank callers (`expected_readers <= 1`)
    /// bypass the cache completely.
    pub fn read_resource_shared(
        &mut self,
        offset: u64,
        nbytes: u64,
        expected_readers: usize,
    ) -> Result<Arc<Vec<u8>>> {
        if expected_readers <= 1 {
            return self.read_resource(offset, nbytes).map(Arc::new);
        }
        self.owner.require_authenticated()?;
        let (resource, scope) = self.owner.planned_resource(offset, nbytes)?;
        self.owner
            .check_file_stamp(self.owner.resource_file(resource)?)?;
        let descriptors = self.owner.descriptors_for_scope(scope)?;
        let desc_size = descriptors
            .get(&resource.stored.payload_id)
            .ok_or_else(|| {
                Error::Manifest(format!(
                    "payload slice names {} which no descriptor describes",
                    hex::encode(&resource.stored.payload_id)
                ))
            })?;
        let slice_end = resource
            .stored
            .offset
            .checked_add(resource.stored.nbytes)
            .ok_or_else(|| Error::Manifest("payload slice range overflows u64".into()))?;
        if slice_end > *desc_size {
            return Err(Error::Manifest(format!(
                "payload slice {} +{} (+{} B) exceeds the described {desc_size} B",
                hex::encode(&resource.stored.payload_id),
                resource.stored.offset,
                resource.stored.nbytes
            )));
        }
        if resource.decoded_nbytes > resource_cache::MAX_ENTRY_BYTES as u64 {
            return self.read_resource(offset, nbytes).map(Arc::new);
        }
        let key = resource_cache::SharedResourceKey::from_resource(resource);
        let readers =
            self.owner
                .resource_cache
                .readers_for(&self.owner.rank_views, key, expected_readers);
        if readers <= 1 {
            return self.read_resource(offset, nbytes).map(Arc::new);
        }
        let verify_whole = !self.owner.trusts_receipt_whole_payload();
        let owner = &self.owner;
        let sources = &mut self.sources;
        let mut decoded_io: Option<crate::direct_io::IoStats> = None;
        let bytes = owner.resource_cache.get_or_decode(key, readers, || {
            let _foreground = owner.pacing.enter();
            let before = sources.io_stats();
            let plain = sources.decompress_resource_checked(
                resource,
                descriptors,
                &owner.locations,
                verify_whole,
            )?;
            decoded_io = Some(before);
            Ok(plain)
        })?;
        if let Some(before) = decoded_io {
            self.note(before);
        }
        Ok(bytes)
    }

    #[cfg(test)]
    pub(crate) fn resource_cache_stats(&self) -> (usize, usize, usize) {
        self.owner.resource_cache.stats()
    }

    /// Read a named logical file when every planned step it covers is a raw
    /// stored slice (module globals). Returns `None` for a resource or asset,
    /// so the caller can keep the image/asset path that verifies its own
    /// invariants.
    pub fn try_read_slice(&mut self, offset: u64, nbytes: u64) -> Result<Option<Vec<u8>>> {
        self.owner.require_authenticated()?;
        let end = offset
            .checked_add(nbytes)
            .ok_or_else(|| Error::Container("file read range overflows u64".into()))?;
        // Only a raw stored slice can skip the image. A resource needs its
        // chunk chain decoded; an asset has a second signed digest that only
        // the image path checks. Return `None` for both so the caller keeps
        // that verified path.
        let covering = self.owner.planned_covering(offset, end)?;
        if covering
            .iter()
            .any(|&index| !matches!(self.owner.steps[index].op, MaterializeOp::Slice(_)))
        {
            return Ok(None);
        }
        let nbytes = usize::try_from(nbytes)
            .map_err(|_| Error::Container("file read is wider than the host".into()))?;
        let mut out = Vec::new();
        out.try_reserve_exact(nbytes)
            .map_err(|e| Error::Container(format!("cannot allocate {nbytes} B: {e}")))?;
        out.resize(nbytes, 0);
        let before = self.sources.io_stats();
        let direct = self
            .owner
            .read_direct_into_with(&mut self.sources, offset, &mut out)?;
        self.note(before);
        Ok(direct.then_some(out))
    }

    /// Bytes this reader asked the device for and actually fetched (including
    /// O_DIRECT block rounding). `logical_bytes`/`stored_bytes` are filled by
    /// the caller from the [`StoredReadPlan`].
    pub fn io_stats(&self) -> LoadIoStats {
        let now = self.sources.io_stats();
        LoadIoStats {
            requested_bytes: self.requested_bytes,
            fetched_bytes: now.fetched.saturating_sub(self.base_fetched),
            ..LoadIoStats::default()
        }
    }

    fn note(&mut self, before: crate::direct_io::IoStats) {
        let now = self.sources.io_stats();
        self.requested_bytes += now.requested - before.requested;
    }
}

#[rustfmt::skip]
#[cfg(test)]
mod tests;
