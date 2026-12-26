//! Tier-3 NVMe KV Vault for [`super::HostTier`] (500M–1.0B live
//! resumable KV tokens on a single workstation).
//!
//! When a rank's host-RAM tier ([`super::HostTier`]) reaches its memory bound
//! and evicts an idle standalone (`RecordPages::Full`) checkpoint, instead of
//! discarding that KV state forever, [`NvmeVault`] spills the immutable packed
//! [`HostImage`] asynchronously onto local NVMe in a crash-safe, checksummed
//! binary envelope (`EMBERNV1`) while keeping only its compact metadata in a
//! [`BlockChainRadixIndex`] (~4 KiB RAM per 128k-token checkpoint).
//!
//! Safety & isolation guarantees (single isolated `unsafe` Linux `posix_fadvise`
//! helper to drop clean page-cache pages):
//! - **Atomic commit & page-cache hygiene:** spills write `<origin>-<seq>.tmp`,
//!   flush user buffers, write back data (`sync_data`, or `sync_all` when
//!   `ephemeral: false`), advise `POSIX_FADV_DONTNEED` so evicted KV bytes never
//!   bloat host cgroup `file=` memory, and atomically `rename` to
//!   `<origin>-<seq>.kv`. Interrupted writers never expose torn files; full
//!   power-loss durability requires `ephemeral: false`.
//! - **Fail-closed integrity:** every `.kv` carries an XXH3-128 header digest,
//!   an XXH3-128 full-payload digest, the checkpoint's rank-neutral `origin`,
//!   exact KV plane geometry, and the canonical 98-byte [`BackingStoreKey`]
//!   (`world_domain || deployment_config || user_group`). Any mismatch, bitflip,
//!   truncation, or cross-tenant/cross-package conflict rejects the entry,
//!   unlinks the corrupt file, and falls back cleanly to cold prefill.
//! - **Non-blocking hot path:** spill writes and NVMe->RAM prefetches run
//!   strictly on a lazy-started background worker thread with strict queue &
//!   byte bounds. The live GPU rank scheduler ONLY claims already-prefetched
//!   verified RAM buffers (`take_prefetched`) and triggers non-blocking
//!   background prefetch on cold vault matches, so decode waves never block on
//!   disk I/O or full-payload hashing.
//! - **Strict disk budget & clean teardown:** enforces `max_bytes` via FIFO/LRU
//!   eviction before committing new files, supports `DELETE /v1/sessions/{id}`
//!   immediate purge + in-flight spill cancellation (preserving shared/forked
//!   and pinned continuation anchors), and cleans up ephemeral boot directories
//!   on [`Drop`].

use std::collections::{HashSet, VecDeque};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use anyhow::{bail, Context, Result};

use super::policy::{BackingStoreKey, RecordPages};
use super::record_index::BlockChainRadixIndex;
use super::shared::{Digest32Map, FastU64Map, PEER_CANDIDATE_ID_BIT};
use super::{
    elapsed_us, origin_hex, prefix_eligible_with_tokens, state_row_stride, stripped_meta,
    HostRecord, HostTier, PrefixExact, RestoreJournal, Serving,
};
use crate::prefix_cache::StateArm;
use crate::serve::cache::{CachedPrefix, EvictionContext};
use crate::serve::continuations::AnchorPinKey;
use crate::serve::session_reclaim::{session_key_matches_delete_target, SessionKey};
use crate::session::host_transfer::HostImage;

/// High-bit tag reserving candidate IDs with bit 62 set (and bit 63 clear) for
/// Tier-3 NVMe KV vault entries, disjoint from local RAM IDs (`< 2^62`) and
/// DP-EP peer IDs ([`PEER_CANDIDATE_ID_BIT`] = `1 << 63`).
pub(super) const VAULT_CANDIDATE_ID_BIT: u64 = 1u64 << 62;

/// Binary magic bytes identifying an Ember Tier-3 NVMe KV vault record.
const VAULT_MAGIC: [u8; 8] = *b"EMBERNV1";
const VAULT_FORMAT_VERSION: u32 = 1;
/// Defensive upper bound on serialized KV plane count to reject corrupt headers
/// before allocating `plane_widths`.
const MAX_VAULT_PLANES: usize = 4096;

/// Default maximum in-flight background spill jobs queued behind the writer.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const DEFAULT_MAX_INFLIGHT_SPILLS: usize = 16;
/// Default maximum transient payload bytes held in the spill queue (`512 MiB`).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const DEFAULT_MAX_INFLIGHT_BYTES: u64 = 512 << 20;
/// Default maximum prefetched images retained in RAM awaiting imminent restore.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const DEFAULT_MAX_PREFETCH_ENTRIES: usize = 4;
/// Default maximum prefetched RAM bytes retained (`256 MiB`).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const DEFAULT_MAX_PREFETCH_BYTES: u64 = 256 << 20;

/// Configuration for a rank-local [`NvmeVault`].
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NvmeVaultConfig {
    /// Directory storing `.kv` slab files for this rank.
    pub(crate) dir: PathBuf,
    /// Strict maximum on-disk payload bytes across all live vaulted records.
    pub(crate) max_bytes: u64,
    /// Maximum concurrent spill jobs queued for the background writer.
    pub(crate) max_inflight_spills: usize,
    /// Maximum transient RAM bytes across queued/active spill jobs.
    pub(crate) max_inflight_bytes: u64,
    /// Maximum prefetched records kept hot in RAM.
    pub(crate) max_prefetch_entries: usize,
    /// Maximum RAM bytes across prefetched records.
    pub(crate) max_prefetch_bytes: u64,
    /// When `true`, remove tracked files and `dir` on [`Drop`].
    pub(crate) ephemeral: bool,
}

#[cfg_attr(not(test), allow(dead_code))]
impl NvmeVaultConfig {
    pub(crate) fn new(dir: PathBuf, max_bytes: u64) -> Self {
        Self {
            dir,
            max_bytes,
            max_inflight_spills: DEFAULT_MAX_INFLIGHT_SPILLS,
            max_inflight_bytes: DEFAULT_MAX_INFLIGHT_BYTES,
            max_prefetch_entries: DEFAULT_MAX_PREFETCH_ENTRIES,
            max_prefetch_bytes: DEFAULT_MAX_PREFETCH_BYTES,
            ephemeral: true,
        }
    }
}

/// Consistent point-in-time telemetry snapshot for [`NvmeVault`].
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct NvmeVaultMetricsSnapshot {
    pub(crate) records: u64,
    pub(crate) bytes: u64,
    pub(crate) bound_bytes: u64,
    pub(crate) spills_total: u64,
    pub(crate) spill_bytes_total: u64,
    pub(crate) spill_drops_total: u64,
    pub(crate) spill_errors_total: u64,
    pub(crate) restores_total: u64,
    pub(crate) restore_bytes_total: u64,
    pub(crate) evictions_total: u64,
    pub(crate) corrupt_rejects_total: u64,
    pub(crate) prefetch_hits_total: u64,
    pub(crate) prefetch_bytes: u64,
    pub(crate) session_purges_total: u64,
}

/// Lock-free atomic metrics backing `/metrics` inspection of [`NvmeVault`].
#[derive(Debug, Default)]
pub(crate) struct NvmeVaultMetrics {
    records: AtomicU64,
    bytes: AtomicU64,
    bound_bytes: AtomicU64,
    spills_total: AtomicU64,
    spill_bytes_total: AtomicU64,
    spill_drops_total: AtomicU64,
    spill_errors_total: AtomicU64,
    restores_total: AtomicU64,
    restore_bytes_total: AtomicU64,
    evictions_total: AtomicU64,
    corrupt_rejects_total: AtomicU64,
    prefetch_hits_total: AtomicU64,
    prefetch_bytes: AtomicU64,
    session_purges_total: AtomicU64,
}

#[cfg_attr(not(test), allow(dead_code))]
impl NvmeVaultMetrics {
    #[must_use]
    pub(crate) fn snapshot(&self) -> NvmeVaultMetricsSnapshot {
        NvmeVaultMetricsSnapshot {
            records: self.records.load(Ordering::Relaxed),
            bytes: self.bytes.load(Ordering::Relaxed),
            bound_bytes: self.bound_bytes.load(Ordering::Relaxed),
            spills_total: self.spills_total.load(Ordering::Relaxed),
            spill_bytes_total: self.spill_bytes_total.load(Ordering::Relaxed),
            spill_drops_total: self.spill_drops_total.load(Ordering::Relaxed),
            spill_errors_total: self.spill_errors_total.load(Ordering::Relaxed),
            restores_total: self.restores_total.load(Ordering::Relaxed),
            restore_bytes_total: self.restore_bytes_total.load(Ordering::Relaxed),
            evictions_total: self.evictions_total.load(Ordering::Relaxed),
            corrupt_rejects_total: self.corrupt_rejects_total.load(Ordering::Relaxed),
            prefetch_hits_total: self.prefetch_hits_total.load(Ordering::Relaxed),
            prefetch_bytes: self.prefetch_bytes.load(Ordering::Relaxed),
            session_purges_total: self.session_purges_total.load(Ordering::Relaxed),
        }
    }
}

/// Compact in-RAM index metadata for one vaulted checkpoint file on NVMe.
struct VaultEntry {
    id: u64,
    origin: [u8; 32],
    meta: CachedPrefix,
    backing_key: Option<BackingStoreKey>,
    session: Option<SessionKey>,
    path: PathBuf,
    payload_bytes: u64,
    pages: usize,
    page_tokens: u32,
    row_bytes: usize,
    plane_widths: Vec<u64>,
    digest: [u8; 16],
}

/// Background write request queued when `HostTier` evicts a `Full` record.
struct SpillJob {
    seq: u64,
    origin: [u8; 32],
    meta: CachedPrefix,
    backing_key: Option<BackingStoreKey>,
    session: Option<SessionKey>,
    image: Arc<HostImage>,
    payload_bytes: u64,
    path: PathBuf,
    tmp_path: PathBuf,
    sync_all: bool,
}

/// Metadata for the currently writing spill job so `DELETE /v1/sessions/{id}`
/// cancels private unpinned writes while preserving shared/forked and pinned
/// continuation anchors consistently with queued and committed entries.
struct ActiveSpillMeta {
    origin: [u8; 32],
    session: Option<SessionKey>,
    shared_or_forked: bool,
    pin_key: Option<AnchorPinKey>,
}

fn meta_anchor_pin_key(meta: &CachedPrefix) -> Option<AnchorPinKey> {
    meta.chain
        .as_ref()
        .and_then(|chain| chain.hashes().last().map(|&tip| (chain.domain(), tip)))
}

/// Completed spill waiting for [`NvmeVault::poll_completions`] to publish into
/// the radix index.
struct CompletedSpill {
    entry: VaultEntry,
}

/// Background read request queued by speculative session/origin prefetch.
struct PrefetchJob {
    id: u64,
    origin: [u8; 32],
    backing_key: Option<BackingStoreKey>,
    path: PathBuf,
    payload_bytes: u64,
    pages: usize,
    page_tokens: u32,
    row_bytes: usize,
    plane_widths: Vec<u64>,
    digest: [u8; 16],
}

/// Ready-to-claim prefetched [`HostImage`] buffered in RAM.
struct PrefetchedEntry {
    id: u64,
    origin: [u8; 32],
    image: HostImage,
    bytes: u64,
}

#[derive(Default)]
struct WorkerState {
    shutdown: bool,
    spill_queue: VecDeque<SpillJob>,
    /// Currently executing spill metadata so a concurrent
    /// `DELETE /v1/sessions/{id}` cancels unpinned private mid-write jobs
    /// while preserving shared/forked and pinned anchors.
    active_spill: Option<ActiveSpillMeta>,
    inflight_spill_count: usize,
    inflight_spill_bytes: u64,
    inflight_origins: HashSet<[u8; 32]>,
    cancelled_origins: HashSet<[u8; 32]>,
    completed_spills: VecDeque<CompletedSpill>,
    /// Vault entry IDs whose `.kv` files failed verification during background
    /// prefetch and were already unlinked; drained by `poll_completions`.
    corrupt_ids: VecDeque<u64>,
    prefetch_queue: VecDeque<PrefetchJob>,
    inflight_prefetch_count: usize,
    inflight_prefetch_ids: super::shared::FastU64Set,
    cancelled_prefetch_ids: super::shared::FastU64Set,
    prefetched: VecDeque<PrefetchedEntry>,
    prefetched_bytes: u64,
}

struct WorkerShared {
    state: Mutex<WorkerState>,
    wake: Condvar,
    idle: Condvar,
    completed_gen: AtomicU64,
    prefetched_count: AtomicU64,
    metrics: Arc<NvmeVaultMetrics>,
    max_prefetch_entries: usize,
    max_prefetch_bytes: u64,
}

/// Parsed binary header of an `EMBERNV1` vault file.
struct VaultHeader {
    origin: [u8; 32],
    backing_key: Option<[u8; 98]>,
    payload_digest: [u8; 16],
    page_tokens: u32,
    pages: u64,
    row_bytes: u64,
    plane_widths: Vec<u64>,
    payload_len: u64,
}

fn encode_header(
    origin: &[u8; 32],
    backing_key: Option<&BackingStoreKey>,
    payload_digest: &[u8; 16],
    page_tokens: u32,
    pages: u64,
    row_bytes: u64,
    plane_widths: &[u64],
    payload_len: u64,
) -> Result<Vec<u8>> {
    if plane_widths.len() > MAX_VAULT_PLANES {
        bail!(
            "vault header plane count {} exceeds cap {}",
            plane_widths.len(),
            MAX_VAULT_PLANES
        );
    }
    let plane_count = u32::try_from(plane_widths.len()).context("plane_count overflow")?;
    let body_len = 8 + 4 + 32 + 1 + 98 + 16 + 4 + 8 + 8 + 4 + plane_widths.len() * 8 + 8;
    let mut buf = Vec::with_capacity(body_len + 16);
    buf.extend_from_slice(&VAULT_MAGIC);
    buf.extend_from_slice(&VAULT_FORMAT_VERSION.to_le_bytes());
    buf.extend_from_slice(origin);
    match backing_key {
        Some(key) => {
            buf.push(1);
            buf.extend_from_slice(&key.encoded_bytes());
        }
        None => {
            buf.push(0);
            buf.extend_from_slice(&[0u8; 98]);
        }
    }
    buf.extend_from_slice(payload_digest);
    buf.extend_from_slice(&page_tokens.to_le_bytes());
    buf.extend_from_slice(&pages.to_le_bytes());
    buf.extend_from_slice(&row_bytes.to_le_bytes());
    buf.extend_from_slice(&plane_count.to_le_bytes());
    for &w in plane_widths {
        buf.extend_from_slice(&w.to_le_bytes());
    }
    buf.extend_from_slice(&payload_len.to_le_bytes());
    let header_digest = xxhash_rust::xxh3::xxh3_128(&buf).to_le_bytes();
    buf.extend_from_slice(&header_digest);
    Ok(buf)
}

fn read_header(file: &mut File) -> Result<(VaultHeader, u64)> {
    const FIXED_PREFIX_LEN: usize = 8 + 4 + 32 + 1 + 98 + 16 + 4 + 8 + 8 + 4;
    let mut prefix = [0u8; FIXED_PREFIX_LEN];
    file.read_exact(&mut prefix)
        .context("reading vault header prefix")?;
    if prefix[0..8] != VAULT_MAGIC {
        bail!("invalid vault file magic");
    }
    let version = u32::from_le_bytes([prefix[8], prefix[9], prefix[10], prefix[11]]);
    if version != VAULT_FORMAT_VERSION {
        bail!("unsupported vault format version {version}");
    }
    let mut origin = [0u8; 32];
    origin.copy_from_slice(&prefix[12..44]);
    let has_bk = prefix[44];
    let backing_key = match has_bk {
        0 => None,
        1 => {
            let mut bk = [0u8; 98];
            bk.copy_from_slice(&prefix[45..143]);
            Some(bk)
        }
        other => bail!("invalid vault backing_key flag {other}"),
    };
    let mut payload_digest = [0u8; 16];
    payload_digest.copy_from_slice(&prefix[143..159]);
    let page_tokens = u32::from_le_bytes([prefix[159], prefix[160], prefix[161], prefix[162]]);
    let pages = u64::from_le_bytes(prefix[163..171].try_into().expect("8 bytes"));
    let row_bytes = u64::from_le_bytes(prefix[171..179].try_into().expect("8 bytes"));
    let plane_count = u32::from_le_bytes(prefix[179..183].try_into().expect("4 bytes")) as usize;
    if plane_count > MAX_VAULT_PLANES {
        bail!("vault header plane_count {plane_count} exceeds cap {MAX_VAULT_PLANES}");
    }

    let tail_len = plane_count
        .checked_mul(8)
        .and_then(|n| n.checked_add(8 + 16))
        .context("vault header tail overflow")?;
    let mut tail = vec![0u8; tail_len];
    file.read_exact(&mut tail)
        .context("reading vault header tail")?;

    let digest_off = tail_len - 16;
    let mut hasher = xxhash_rust::xxh3::Xxh3::new();
    hasher.update(&prefix);
    hasher.update(&tail[..digest_off]);
    let computed_hdr = hasher.digest128().to_le_bytes();
    if computed_hdr != tail[digest_off..] {
        bail!("vault header XXH3-128 checksum mismatch");
    }

    let mut plane_widths = Vec::with_capacity(plane_count);
    for idx in 0..plane_count {
        let off = idx * 8;
        plane_widths.push(u64::from_le_bytes(
            tail[off..off + 8].try_into().expect("8 bytes"),
        ));
    }
    let payload_off = plane_count * 8;
    let payload_len = u64::from_le_bytes(
        tail[payload_off..payload_off + 8]
            .try_into()
            .expect("8 bytes"),
    );
    let header_bytes = (FIXED_PREFIX_LEN + tail_len) as u64;
    Ok((
        VaultHeader {
            origin,
            backing_key,
            payload_digest,
            page_tokens,
            pages,
            row_bytes,
            plane_widths,
            payload_len,
        },
        header_bytes,
    ))
}

/// Advise the Linux kernel to evict clean page-cache pages backing `file` so
/// spilled and restored NVMe vault files never inflate host cgroup `file=` RAM
/// or double-buffer in-memory `HostImage` payloads.
#[cfg(target_os = "linux")]
fn drop_file_page_cache(file: &File) {
    use std::os::unix::io::AsRawFd;
    let fd = file.as_raw_fd();
    // SAFETY: `posix_fadvise` only reads its integer arguments and the live
    // file descriptor owned by `file` for the duration of this call; it touches
    // no process memory and its advisory return status is non-fatal.
    let _ = unsafe { libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_DONTNEED) };
}

#[cfg(not(target_os = "linux"))]
fn drop_file_page_cache(_file: &File) {}

/// Write an `EMBERNV1` temp file, flush & clean dirty pages (`sync_all` when
/// `sync_all == true` for persistent vaults, `sync_data` otherwise so Linux
/// `POSIX_FADV_DONTNEED` actually reclaims page-cache memory), drop page-cache
/// residency, and atomically `rename` to `final_path`.
fn write_vault_file(
    tmp_path: &Path,
    final_path: &Path,
    origin: &[u8; 32],
    backing_key: Option<&BackingStoreKey>,
    image: &HostImage,
    sync_all: bool,
) -> Result<()> {
    let payload = image.payload_slice();
    let header = encode_header(
        origin,
        backing_key,
        &image.digest(),
        image.page_tokens(),
        image.pages() as u64,
        image.row_bytes() as u64,
        image.plane_widths(),
        payload.len() as u64,
    )?;
    let write_res = (|| -> Result<()> {
        let file = File::create(tmp_path)
            .with_context(|| format!("creating vault temp file {}", tmp_path.display()))?;
        let mut writer = BufWriter::with_capacity(1 << 20, file);
        writer
            .write_all(&header)
            .context("writing vault header bytes")?;
        writer
            .write_all(payload)
            .context("writing vault payload bytes")?;
        writer.flush().context("flushing vault temp file")?;
        let file = writer
            .into_inner()
            .map_err(|err| err.into_error())
            .context("unwrapping vault temp file writer")?;
        if sync_all {
            file.sync_all().context("syncing persistent vault file")?;
        } else {
            file.sync_data()
                .context("writing back ephemeral vault data before page-cache drop")?;
        }
        drop_file_page_cache(&file);
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(tmp_path);
        return Err(err);
    }
    if let Err(err) = fs::rename(tmp_path, final_path) {
        let _ = fs::remove_file(tmp_path);
        return Err(err).with_context(|| {
            format!(
                "committing vault file {} -> {}",
                tmp_path.display(),
                final_path.display()
            )
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn read_and_verify_vault_file(
    path: &Path,
    expected_origin: &[u8; 32],
    expected_backing_key: Option<&BackingStoreKey>,
    expected_pages: usize,
    expected_page_tokens: u32,
    expected_row_bytes: usize,
    expected_plane_widths: &[u64],
    expected_digest: [u8; 16],
    expected_payload_bytes: u64,
) -> Result<HostImage> {
    let mut file =
        File::open(path).with_context(|| format!("opening vault file {}", path.display()))?;
    let file_len = file
        .metadata()
        .with_context(|| format!("stat vault file {}", path.display()))?
        .len();
    let (hdr, header_bytes) = read_header(&mut file)?;
    if &hdr.origin != expected_origin {
        bail!("vault file origin mismatch");
    }
    let expected_bk_bytes = expected_backing_key.map(BackingStoreKey::encoded_bytes);
    if hdr.backing_key != expected_bk_bytes {
        bail!("vault file BackingStoreKey mismatch");
    }
    if hdr.page_tokens != expected_page_tokens
        || hdr.pages != expected_pages as u64
        || hdr.row_bytes != expected_row_bytes as u64
        || hdr.plane_widths != expected_plane_widths
        || hdr.payload_digest != expected_digest
        || hdr.payload_len != expected_payload_bytes
    {
        bail!("vault file geometry or digest metadata mismatch");
    }
    let expected_total = header_bytes
        .checked_add(hdr.payload_len)
        .context("vault file total length overflow")?;
    if file_len != expected_total {
        bail!(
            "vault file length {} disagrees with expected {}",
            file_len,
            expected_total
        );
    }
    let payload_len =
        usize::try_from(hdr.payload_len).context("vault payload exceeds host address space")?;
    let mut payload = Vec::new();
    payload
        .try_reserve_exact(payload_len)
        .context("allocating vault restore buffer")?;
    payload.resize(payload_len, 0);
    let read_res = file
        .read_exact(&mut payload)
        .context("reading vault payload bytes");
    drop_file_page_cache(&file);
    read_res?;
    HostImage::from_sealed_parts(
        payload,
        hdr.plane_widths,
        hdr.page_tokens,
        expected_row_bytes,
        expected_digest,
    )
}

fn worker_loop(shared: Arc<WorkerShared>) {
    loop {
        enum Task {
            Spill(SpillJob),
            Prefetch(PrefetchJob),
        }
        let task = {
            let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(job) = state.spill_queue.pop_front() {
                    state.active_spill = Some(ActiveSpillMeta {
                        origin: job.origin,
                        session: job.session.clone(),
                        shared_or_forked: job.meta.is_shared_or_forked(),
                        pin_key: meta_anchor_pin_key(&job.meta),
                    });
                    break Some(Task::Spill(job));
                }
                if let Some(job) = state.prefetch_queue.pop_front() {
                    break Some(Task::Prefetch(job));
                }
                if state.shutdown {
                    break None;
                }
                state = shared.wake.wait(state).unwrap_or_else(|e| e.into_inner());
            }
        };
        let Some(task) = task else {
            break;
        };
        match task {
            Task::Spill(job) => {
                let pre_cancelled = {
                    let state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                    state.cancelled_origins.contains(&job.origin)
                };
                let write_res = if pre_cancelled {
                    Ok(false)
                } else {
                    write_vault_file(
                        &job.tmp_path,
                        &job.path,
                        &job.origin,
                        job.backing_key.as_ref(),
                        &job.image,
                        job.sync_all,
                    )
                    .map(|()| true)
                };
                let pages = job.image.pages();
                let page_tokens = job.image.page_tokens();
                let row_bytes = job.image.row_bytes();
                let plane_widths = job.image.plane_widths().to_vec();
                let digest = job.image.digest();
                // Release the `Arc<HostImage>` payload BEFORE taking the lock so
                // freed RAM returns promptly even under lock contention.
                drop(job.image);

                let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                state.active_spill = None;
                state.inflight_spill_count = state.inflight_spill_count.saturating_sub(1);
                state.inflight_spill_bytes =
                    state.inflight_spill_bytes.saturating_sub(job.payload_bytes);
                state.inflight_origins.remove(&job.origin);
                let cancelled = state.cancelled_origins.remove(&job.origin);

                match write_res {
                    Ok(true) if !cancelled => {
                        let id = VAULT_CANDIDATE_ID_BIT | job.seq;
                        state.completed_spills.push_back(CompletedSpill {
                            entry: VaultEntry {
                                id,
                                origin: job.origin,
                                meta: job.meta,
                                backing_key: job.backing_key,
                                session: job.session,
                                path: job.path,
                                payload_bytes: job.payload_bytes,
                                pages,
                                page_tokens,
                                row_bytes,
                                plane_widths,
                                digest,
                            },
                        });
                        shared.metrics.spills_total.fetch_add(1, Ordering::Relaxed);
                        shared
                            .metrics
                            .spill_bytes_total
                            .fetch_add(job.payload_bytes, Ordering::Relaxed);
                        shared.completed_gen.fetch_add(1, Ordering::Release);
                    }
                    Ok(true) => {
                        let _ = fs::remove_file(&job.path);
                    }
                    Ok(false) => {}
                    Err(_) => {
                        shared
                            .metrics
                            .spill_errors_total
                            .fetch_add(1, Ordering::Relaxed);
                    }
                }
                if state.inflight_spill_count == 0 && state.inflight_prefetch_count == 0 {
                    shared.idle.notify_all();
                }
            }
            Task::Prefetch(job) => {
                let pre_cancelled = {
                    let state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                    state.cancelled_prefetch_ids.contains(&job.id)
                };
                let loaded = if pre_cancelled {
                    Ok(None)
                } else {
                    read_and_verify_vault_file(
                        &job.path,
                        &job.origin,
                        job.backing_key.as_ref(),
                        job.pages,
                        job.page_tokens,
                        job.row_bytes,
                        &job.plane_widths,
                        job.digest,
                        job.payload_bytes,
                    )
                    .map(Some)
                };
                let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                state.inflight_prefetch_count = state.inflight_prefetch_count.saturating_sub(1);
                state.inflight_prefetch_ids.remove(&job.id);
                let cancelled = state.cancelled_prefetch_ids.remove(&job.id);
                match loaded {
                    Ok(Some(image)) if !cancelled => {
                        let bytes = image.bytes() as u64;
                        if bytes <= shared.max_prefetch_bytes && shared.max_prefetch_entries > 0 {
                            while state.prefetched.len() >= shared.max_prefetch_entries
                                || state.prefetched_bytes.saturating_add(bytes)
                                    > shared.max_prefetch_bytes
                            {
                                let Some(evicted) = state.prefetched.pop_front() else {
                                    break;
                                };
                                state.prefetched_bytes =
                                    state.prefetched_bytes.saturating_sub(evicted.bytes);
                            }
                            if state.prefetched.len() < shared.max_prefetch_entries
                                && state.prefetched_bytes.saturating_add(bytes)
                                    <= shared.max_prefetch_bytes
                            {
                                state.prefetched.push_back(PrefetchedEntry {
                                    id: job.id,
                                    origin: job.origin,
                                    image,
                                    bytes,
                                });
                                state.prefetched_bytes =
                                    state.prefetched_bytes.saturating_add(bytes);
                            }
                            shared
                                .prefetched_count
                                .store(state.prefetched.len() as u64, Ordering::Release);
                            shared
                                .metrics
                                .prefetch_bytes
                                .store(state.prefetched_bytes, Ordering::Relaxed);
                        }
                    }
                    Err(_) if !cancelled => {
                        // Fail closed on background prefetch integrity failure:
                        // unlink the corrupt `.kv` file immediately and ask
                        // `poll_completions` to drop its stale index entry.
                        let _ = fs::remove_file(&job.path);
                        shared
                            .metrics
                            .corrupt_rejects_total
                            .fetch_add(1, Ordering::Relaxed);
                        state.corrupt_ids.push_back(job.id);
                        shared.completed_gen.fetch_add(1, Ordering::Release);
                    }
                    _ => {}
                }
                if state.inflight_spill_count == 0 && state.inflight_prefetch_count == 0 {
                    shared.idle.notify_all();
                }
            }
        }
    }
}

/// Rank-local Tier-3 NVMe KV Vault attached to [`HostTier`].
pub(crate) struct NvmeVault {
    config: NvmeVaultConfig,
    next_seq: u64,
    entries: FastU64Map<VaultEntry>,
    lru: VecDeque<u64>,
    origin_to_id: Digest32Map<u64>,
    endpoints: BlockChainRadixIndex,
    live_bytes: u64,
    synced_gen: u64,
    shared: Arc<WorkerShared>,
    worker: Option<JoinHandle<()>>,
}

impl Drop for NvmeVault {
    fn drop(&mut self) {
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.shutdown = true;
            // Cancel any queued spills so teardown exits quickly instead of
            // writing gigabytes to an ephemeral directory about to be deleted.
            while let Some(job) = state.spill_queue.pop_front() {
                state.inflight_spill_count = state.inflight_spill_count.saturating_sub(1);
                state.inflight_spill_bytes =
                    state.inflight_spill_bytes.saturating_sub(job.payload_bytes);
                state.inflight_origins.remove(&job.origin);
            }
            while let Some(job) = state.prefetch_queue.pop_front() {
                state.inflight_prefetch_count = state.inflight_prefetch_count.saturating_sub(1);
                state.inflight_prefetch_ids.remove(&job.id);
            }
            state.prefetched.clear();
            state.prefetched_bytes = 0;
            self.shared.prefetched_count.store(0, Ordering::Release);
            self.shared.wake.notify_all();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        self.drain_completed_unchecked();
        if self.config.ephemeral {
            for entry in self.entries.values() {
                let _ = fs::remove_file(&entry.path);
            }
            let _ = fs::remove_dir(&self.config.dir);
        }
    }
}

impl NvmeVault {
    /// Create a Tier-3 NVMe KV vault backed by `config.dir` (creating the
    /// directory if missing). Refuses `max_bytes == 0`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn new(config: NvmeVaultConfig) -> Result<Self> {
        if config.max_bytes == 0 {
            bail!("NVMe KV vault max_bytes must be nonzero");
        }
        fs::create_dir_all(&config.dir).with_context(|| {
            format!("creating NVMe KV vault directory {}", config.dir.display())
        })?;
        let metrics = Arc::new(NvmeVaultMetrics::default());
        metrics
            .bound_bytes
            .store(config.max_bytes, Ordering::Relaxed);
        let shared = Arc::new(WorkerShared {
            state: Mutex::new(WorkerState::default()),
            wake: Condvar::new(),
            idle: Condvar::new(),
            completed_gen: AtomicU64::new(0),
            prefetched_count: AtomicU64::new(0),
            metrics,
            max_prefetch_entries: config.max_prefetch_entries,
            max_prefetch_bytes: config.max_prefetch_bytes,
        });
        Ok(Self {
            config,
            next_seq: 0,
            entries: FastU64Map::default(),
            lru: VecDeque::new(),
            origin_to_id: Digest32Map::default(),
            endpoints: BlockChainRadixIndex::new(),
            live_bytes: 0,
            synced_gen: 0,
            shared,
            worker: None,
        })
    }

    /// Lock-free metrics handle for `/metrics` inspection.
    #[allow(dead_code)]
    pub(crate) fn metrics(&self) -> Arc<NvmeVaultMetrics> {
        Arc::clone(&self.shared.metrics)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn metrics_snapshot(&self) -> NvmeVaultMetricsSnapshot {
        self.shared.metrics.snapshot()
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(crate) fn live_bytes(&self) -> u64 {
        self.live_bytes
    }

    fn ensure_worker(&mut self) -> bool {
        if self.worker.is_some() {
            return true;
        }
        let shared = Arc::clone(&self.shared);
        match thread::Builder::new()
            .name("ember-nvme-vault".to_string())
            .spawn(move || worker_loop(shared))
        {
            Ok(handle) => {
                self.worker = Some(handle);
                true
            }
            Err(_) => false,
        }
    }

    fn sync_gauges(&self) {
        self.shared
            .metrics
            .records
            .store(self.entries.len() as u64, Ordering::Relaxed);
        self.shared
            .metrics
            .bytes
            .store(self.live_bytes, Ordering::Relaxed);
    }

    /// Non-blocking O(1) fast-path check to fold newly finished background
    /// spills into the in-RAM radix index while enforcing `config.max_bytes`.
    pub(crate) fn poll_completions(&mut self) {
        let gen = self.shared.completed_gen.load(Ordering::Acquire);
        if gen == self.synced_gen {
            return;
        }
        self.drain_completed_unchecked();
        self.synced_gen = gen;
    }

    fn drain_completed_unchecked(&mut self) {
        let mut drained = VecDeque::new();
        let mut corrupt = VecDeque::new();
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::swap(&mut drained, &mut state.completed_spills);
            std::mem::swap(&mut corrupt, &mut state.corrupt_ids);
        }
        while let Some(done) = drained.pop_front() {
            self.commit_completed_entry(done.entry);
        }
        while let Some(corrupt_id) = corrupt.pop_front() {
            let _ = self.remove_entry(corrupt_id, true);
        }
        self.sync_gauges();
    }

    fn commit_completed_entry(&mut self, entry: VaultEntry) {
        if entry.payload_bytes > self.config.max_bytes {
            let _ = fs::remove_file(&entry.path);
            return;
        }
        // Replace any older vaulted copy of the same origin cleanly.
        if let Some(old_id) = self.origin_to_id.get(&entry.origin).copied() {
            self.remove_entry(old_id, true);
        }
        while self.live_bytes.saturating_add(entry.payload_bytes) > self.config.max_bytes {
            let Some(oldest_id) = self.pop_oldest_live_id() else {
                break;
            };
            self.remove_entry(oldest_id, true);
            self.shared
                .metrics
                .evictions_total
                .fetch_add(1, Ordering::Relaxed);
        }
        if self.live_bytes.saturating_add(entry.payload_bytes) > self.config.max_bytes {
            let _ = fs::remove_file(&entry.path);
            return;
        }
        let id = entry.id;
        let origin = entry.origin;
        let bytes = entry.payload_bytes;
        self.endpoints.insert(id, &entry.meta);
        self.origin_to_id.insert(origin, id);
        self.lru.push_back(id);
        self.entries.insert(id, entry);
        self.live_bytes = self.live_bytes.saturating_add(bytes);
        self.compact_lru_if_needed();
    }

    fn compact_lru_if_needed(&mut self) {
        let threshold = self.entries.len().saturating_mul(2).saturating_add(64);
        if self.lru.len() > threshold {
            self.lru.retain(|id| self.entries.contains_key(id));
        }
    }

    fn pop_oldest_live_id(&mut self) -> Option<u64> {
        while let Some(id) = self.lru.pop_front() {
            if self.entries.contains_key(&id) {
                return Some(id);
            }
        }
        None
    }

    fn remove_entry(&mut self, id: u64, unlink_file: bool) -> Option<VaultEntry> {
        let entry = self.entries.remove(&id)?;
        if self.origin_to_id.get(&entry.origin).copied() == Some(id) {
            self.origin_to_id.remove(&entry.origin);
        }
        self.endpoints.remove(id, &entry.meta);
        self.live_bytes = self.live_bytes.saturating_sub(entry.payload_bytes);
        if unlink_file {
            let _ = fs::remove_file(&entry.path);
        }
        self.drop_prefetched_id(id);
        self.compact_lru_if_needed();
        Some(entry)
    }

    fn drop_prefetched_id(&self, id: u64) {
        let mut dropped_entries = Vec::new();
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            let mut removed_queued = false;
            let mut qidx = 0usize;
            while qidx < state.prefetch_queue.len() {
                if state.prefetch_queue[qidx].id == id {
                    let _ = state.prefetch_queue.remove(qidx);
                    state.inflight_prefetch_count = state.inflight_prefetch_count.saturating_sub(1);
                    state.inflight_prefetch_ids.remove(&id);
                    state.cancelled_prefetch_ids.remove(&id);
                    removed_queued = true;
                } else {
                    qidx += 1;
                }
            }
            if state.inflight_prefetch_ids.contains(&id) {
                state.cancelled_prefetch_ids.insert(id);
            }
            let mut idx = 0usize;
            while idx < state.prefetched.len() {
                if state.prefetched[idx].id == id {
                    if let Some(removed) = state.prefetched.remove(idx) {
                        state.prefetched_bytes =
                            state.prefetched_bytes.saturating_sub(removed.bytes);
                        dropped_entries.push(removed);
                    }
                } else {
                    idx += 1;
                }
            }
            self.shared
                .prefetched_count
                .store(state.prefetched.len() as u64, Ordering::Release);
            self.shared
                .metrics
                .prefetch_bytes
                .store(state.prefetched_bytes, Ordering::Relaxed);
            if removed_queued
                && state.inflight_spill_count == 0
                && state.inflight_prefetch_count == 0
            {
                self.shared.idle.notify_all();
            }
        }
        drop(dropped_entries);
    }

    fn take_prefetched_id(&self, id: u64, expected_origin: &[u8; 32]) -> Option<HostImage> {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        let pos = state
            .prefetched
            .iter()
            .position(|entry| entry.id == id && &entry.origin == expected_origin)?;
        let entry = state.prefetched.remove(pos)?;
        state.prefetched_bytes = state.prefetched_bytes.saturating_sub(entry.bytes);
        self.shared
            .prefetched_count
            .store(state.prefetched.len() as u64, Ordering::Release);
        self.shared
            .metrics
            .prefetch_bytes
            .store(state.prefetched_bytes, Ordering::Relaxed);
        Some(entry.image)
    }

    /// Snapshot the small set (`<= max_prefetch_entries`) of vault entry IDs
    /// whose verified [`HostImage`] payloads are already buffered in RAM.
    /// Lock-free zero-allocation fast path when no prefetched entries exist.
    fn prefetched_ids_snapshot(&self) -> Vec<u64> {
        if self.shared.prefetched_count.load(Ordering::Acquire) == 0 {
            return Vec::new();
        }
        let state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.prefetched.iter().map(|entry| entry.id).collect()
    }

    /// Non-blocking enqueue of an evicted `RecordPages::Full` checkpoint to
    /// spill asynchronously onto NVMe. Returns `true` if accepted by the writer.
    pub(super) fn enqueue_spill(&mut self, record: &HostRecord) -> bool {
        self.poll_completions();
        if record.pages_kind != RecordPages::Full || record.peer_sourced {
            return false;
        }
        let payload_bytes = record.image_bytes();
        if payload_bytes == 0 || payload_bytes > self.config.max_bytes {
            return false;
        }
        if self.origin_to_id.contains_key(&record.origin) {
            return false;
        }
        if !self.ensure_worker() {
            self.shared
                .metrics
                .spill_drops_total
                .fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let next_seq = self.next_seq.saturating_add(1);
        if (next_seq & (VAULT_CANDIDATE_ID_BIT | PEER_CANDIDATE_ID_BIT)) != 0 {
            return false;
        }
        let stem = format!("{}-{:016x}", origin_hex(record.origin), next_seq);
        let path = self.config.dir.join(format!("{stem}.kv"));
        let tmp_path = self.config.dir.join(format!("{stem}.tmp"));

        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.shutdown
            || state.inflight_origins.contains(&record.origin)
            || state.inflight_spill_count >= self.config.max_inflight_spills
            || state.inflight_spill_bytes.saturating_add(payload_bytes)
                > self.config.max_inflight_bytes
        {
            self.shared
                .metrics
                .spill_drops_total
                .fetch_add(1, Ordering::Relaxed);
            return false;
        }
        self.next_seq = next_seq;
        state.cancelled_origins.remove(&record.origin);
        state.inflight_origins.insert(record.origin);
        state.inflight_spill_count = state.inflight_spill_count.saturating_add(1);
        state.inflight_spill_bytes = state.inflight_spill_bytes.saturating_add(payload_bytes);
        state.spill_queue.push_back(SpillJob {
            seq: next_seq,
            origin: record.origin,
            meta: stripped_meta(&record.meta, record.origin),
            backing_key: record.backing_key,
            session: record.session.clone(),
            image: Arc::clone(&record.image),
            payload_bytes,
            path,
            tmp_path,
            sync_all: !self.config.ephemeral,
        });
        self.shared.wake.notify_one();
        true
    }

    /// Cancel any pending spill and unlink any vaulted copy of `origin` (used
    /// when a fresher copy of `origin` re-enters RAM or commits back to GPU).
    pub(super) fn remove_origin(&mut self, origin: [u8; 32]) {
        self.poll_completions();
        let mut dropped_spills = Vec::new();
        let mut unlink_paths = Vec::new();
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            let active_same_origin = state
                .active_spill
                .as_ref()
                .is_some_and(|active| active.origin == origin);
            let mut removed_queued = false;
            let mut qidx = 0usize;
            while qidx < state.spill_queue.len() {
                if state.spill_queue[qidx].origin == origin {
                    if let Some(removed) = state.spill_queue.remove(qidx) {
                        state.inflight_spill_count = state.inflight_spill_count.saturating_sub(1);
                        state.inflight_spill_bytes = state
                            .inflight_spill_bytes
                            .saturating_sub(removed.payload_bytes);
                        if !active_same_origin {
                            state.inflight_origins.remove(&removed.origin);
                            state.cancelled_origins.remove(&removed.origin);
                        }
                        dropped_spills.push(removed);
                        removed_queued = true;
                    }
                } else {
                    qidx += 1;
                }
            }
            if state.inflight_origins.contains(&origin) {
                state.cancelled_origins.insert(origin);
            }
            let mut idx = 0usize;
            while idx < state.completed_spills.len() {
                if state.completed_spills[idx].entry.origin == origin {
                    if let Some(done) = state.completed_spills.remove(idx) {
                        unlink_paths.push(done.entry.path);
                    }
                } else {
                    idx += 1;
                }
            }
            if removed_queued
                && state.inflight_spill_count == 0
                && state.inflight_prefetch_count == 0
            {
                self.shared.idle.notify_all();
            }
        }
        drop(dropped_spills);
        for path in unlink_paths {
            let _ = fs::remove_file(&path);
        }
        if let Some(id) = self.origin_to_id.get(&origin).copied() {
            let _ = self.remove_entry(id, true);
            self.sync_gauges();
        }
    }

    /// Enqueue a non-blocking background NVMe->RAM prefetch for `origin`, if
    /// present in this vault. Returns `true` when queued or already buffered.
    #[allow(dead_code)]
    pub(crate) fn request_prefetch_origin(&mut self, origin: [u8; 32]) -> bool {
        self.poll_completions();
        let Some(id) = self.origin_to_id.get(&origin).copied() else {
            return false;
        };
        self.request_prefetch_id(id)
    }

    /// Enqueue non-blocking background prefetches for vaulted checkpoints owned
    /// by `session` (most-recently vaulted first, up to `max_prefetch_entries`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn request_prefetch_session(&mut self, session: &SessionKey) -> usize {
        self.poll_completions();
        let matching_ids: Vec<u64> = self
            .lru
            .iter()
            .rev()
            .copied()
            .filter(|id| {
                self.entries.get(id).is_some_and(|e| {
                    e.session
                        .as_ref()
                        .is_some_and(|s| session_key_matches_delete_target(s, session))
                })
            })
            .take(self.config.max_prefetch_entries)
            .collect();
        let mut queued = 0usize;
        for id in matching_ids {
            if self.request_prefetch_id(id) {
                queued += 1;
            }
        }
        queued
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn request_prefetch_id(&mut self, id: u64) -> bool {
        if !self.entries.contains_key(&id) || !self.ensure_worker() {
            return false;
        }
        self.enqueue_prefetch_job_if_worker_alive(id)
    }

    /// Non-blocking background prefetch trigger callable from read-only lookup
    /// paths (`&self`). Every indexed entry was written by the background
    /// worker, so `self.worker` is already running whenever entries exist.
    fn enqueue_prefetch_job_if_worker_alive(&self, id: u64) -> bool {
        if self.worker.is_none() {
            return false;
        }
        let Some(entry) = self.entries.get(&id) else {
            return false;
        };
        if self.config.max_prefetch_entries == 0
            || entry.payload_bytes > self.config.max_prefetch_bytes
        {
            return false;
        }
        let job = PrefetchJob {
            id,
            origin: entry.origin,
            backing_key: entry.backing_key,
            path: entry.path.clone(),
            payload_bytes: entry.payload_bytes,
            pages: entry.pages,
            page_tokens: entry.page_tokens,
            row_bytes: entry.row_bytes,
            plane_widths: entry.plane_widths.clone(),
            digest: entry.digest,
        };
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.shutdown {
            return false;
        }
        if state.prefetched.iter().any(|p| p.id == id) {
            return true;
        }
        if state.inflight_prefetch_ids.contains(&id)
            || state.inflight_prefetch_count >= self.config.max_prefetch_entries
        {
            return false;
        }
        state.cancelled_prefetch_ids.remove(&id);
        state.inflight_prefetch_ids.insert(id);
        state.inflight_prefetch_count = state.inflight_prefetch_count.saturating_add(1);
        state.prefetch_queue.push_back(job);
        self.shared.wake.notify_one();
        true
    }

    /// Block until all currently queued/active spills and prefetches finish,
    /// then fold completed spills into the live index. Primarily used for
    /// deterministic CPU tests and clean flush barriers.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn flush_background(&mut self) {
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            while state.inflight_spill_count > 0 || state.inflight_prefetch_count > 0 {
                state = self
                    .shared
                    .idle
                    .wait(state)
                    .unwrap_or_else(|e| e.into_inner());
            }
        }
        self.poll_completions();
    }

    /// Reclaim every vaulted checkpoint owned by explicit `session` (`DELETE
    /// /v1/sessions/{id}`), cancelling matching in-flight spills and unlinking
    /// committed `.kv` files while preserving shared/forked or pinned anchors.
    pub(super) fn purge_session(
        &mut self,
        key: &SessionKey,
        ctx: &EvictionContext<'_>,
    ) -> (usize, u64) {
        self.poll_completions();
        let mut purged_entries = 0usize;
        let mut purged_pages = 0u64;
        let mut dropped_spills = Vec::new();
        let mut unlink_paths = Vec::new();
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            let active_origin = state.active_spill.as_ref().map(|a| a.origin);
            let mut removed_queued = false;
            // Cancel queued spills owned by this session immediately.
            let mut idx = 0usize;
            while idx < state.spill_queue.len() {
                let job = &state.spill_queue[idx];
                let matches = job
                    .session
                    .as_ref()
                    .is_some_and(|s| session_key_matches_delete_target(s, key))
                    && !job.meta.is_shared_or_forked()
                    && !ctx.is_pinned(&job.meta);
                if matches {
                    if let Some(removed) = state.spill_queue.remove(idx) {
                        state.inflight_spill_count = state.inflight_spill_count.saturating_sub(1);
                        state.inflight_spill_bytes = state
                            .inflight_spill_bytes
                            .saturating_sub(removed.payload_bytes);
                        if active_origin != Some(removed.origin) {
                            state.inflight_origins.remove(&removed.origin);
                            state.cancelled_origins.remove(&removed.origin);
                        }
                        purged_entries += 1;
                        purged_pages = purged_pages.saturating_add(removed.image.pages() as u64);
                        dropped_spills.push(removed);
                        removed_queued = true;
                    }
                } else {
                    idx += 1;
                }
            }
            // Mark any already-writing spill for matching origins cancelled so
            // the writer unlinks the file immediately on completion, preserving
            // shared/forked and pinned continuation anchors consistently.
            let cancel_active_origin = state.active_spill.as_ref().and_then(|active| {
                let is_pinned = active.pin_key.is_some_and(|pin| ctx.is_pin_key_pinned(pin));
                (!active.shared_or_forked
                    && !is_pinned
                    && active
                        .session
                        .as_ref()
                        .is_some_and(|s| session_key_matches_delete_target(s, key)))
                .then_some(active.origin)
            });
            if let Some(origin) = cancel_active_origin {
                state.cancelled_origins.insert(origin);
            }
            // Drain any matching completed_spills before indexing.
            let mut cidx = 0usize;
            while cidx < state.completed_spills.len() {
                let e = &state.completed_spills[cidx].entry;
                let matches = e
                    .session
                    .as_ref()
                    .is_some_and(|s| session_key_matches_delete_target(s, key))
                    && !e.meta.is_shared_or_forked()
                    && !ctx.is_pinned(&e.meta);
                if matches {
                    if let Some(done) = state.completed_spills.remove(cidx) {
                        purged_entries += 1;
                        purged_pages = purged_pages.saturating_add(done.entry.pages as u64);
                        unlink_paths.push(done.entry.path);
                    }
                } else {
                    cidx += 1;
                }
            }
            if removed_queued
                && state.inflight_spill_count == 0
                && state.inflight_prefetch_count == 0
            {
                self.shared.idle.notify_all();
            }
        }
        drop(dropped_spills);
        for path in unlink_paths {
            let _ = fs::remove_file(&path);
        }
        let matching_ids: Vec<u64> = self
            .entries
            .values()
            .filter_map(|entry| {
                let matches = entry
                    .session
                    .as_ref()
                    .is_some_and(|s| session_key_matches_delete_target(s, key))
                    && !entry.meta.is_shared_or_forked()
                    && !ctx.is_pinned(&entry.meta);
                matches.then_some(entry.id)
            })
            .collect();
        for id in matching_ids {
            if let Some(entry) = self.remove_entry(id, true) {
                purged_entries += 1;
                purged_pages = purged_pages.saturating_add(entry.pages as u64);
            }
        }
        if purged_entries > 0 {
            self.shared
                .metrics
                .session_purges_total
                .fetch_add(purged_entries as u64, Ordering::Relaxed);
            self.sync_gauges();
        }
        (purged_entries, purged_pages)
    }

    #[inline]
    pub(super) fn candidate_bytes(&self, id: u64) -> Option<u64> {
        self.entries.get(&id).map(|entry| entry.payload_bytes)
    }

    /// Strictly non-blocking live restore path: claims an already-prefetched,
    /// integrity-verified [`HostImage`] from RAM, removes the vault index
    /// entry, and unlinks its backing `.kv` file.
    ///
    /// If `id` is not currently buffered in RAM (for instance evicted from the
    /// bounded prefetch queue between lookup and claim), returns `None`
    /// immediately without blocking on disk I/O or unlinking the `.kv` file,
    /// and re-enqueues a non-blocking background prefetch.
    pub(super) fn take_prefetched(&mut self, id: u64, fresh_local_id: u64) -> Option<HostRecord> {
        self.poll_completions();
        let origin = self.entries.get(&id)?.origin;
        let Some(image) = self.take_prefetched_id(id, &origin) else {
            let _ = self.enqueue_prefetch_job_if_worker_alive(id);
            return None;
        };
        let entry = self.remove_entry(id, true)?;
        self.sync_gauges();
        self.shared
            .metrics
            .prefetch_hits_total
            .fetch_add(1, Ordering::Relaxed);
        self.shared
            .metrics
            .restores_total
            .fetch_add(1, Ordering::Relaxed);
        self.shared
            .metrics
            .restore_bytes_total
            .fetch_add(entry.payload_bytes, Ordering::Relaxed);
        Some(HostRecord {
            id: fresh_local_id,
            origin: entry.origin,
            meta: stripped_meta(&entry.meta, entry.origin),
            image: Arc::new(image),
            pages_kind: RecordPages::Full,
            backing_key: entry.backing_key,
            peer_sourced: false,
            session: entry.session,
        })
    }

    /// Take and materialize one vaulted checkpoint from prefetch cache or
    /// synchronously from disk, verifying header + geometry + XXH3-128 payload
    /// integrity fail-closed. Removes the entry and unlinks its backing `.kv`
    /// file on both success and integrity failure so corrupt files are never
    /// retried.
    ///
    /// Intended for offline/test synchronous inspection; the live GPU rank
    /// scheduler uses [`Self::take_prefetched`] so decode waves never stall on
    /// disk I/O.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn take_and_load(
        &mut self,
        id: u64,
        fresh_local_id: u64,
    ) -> Result<Option<HostRecord>> {
        self.poll_completions();
        let Some(entry) = self.entries.get(&id) else {
            return Ok(None);
        };
        let origin = entry.origin;
        let prefetched = self.take_prefetched_id(id, &origin);
        let Some(entry) = self.remove_entry(id, false) else {
            return Ok(None);
        };
        self.sync_gauges();

        let loaded = if let Some(image) = prefetched {
            self.shared
                .metrics
                .prefetch_hits_total
                .fetch_add(1, Ordering::Relaxed);
            Ok(image)
        } else {
            read_and_verify_vault_file(
                &entry.path,
                &entry.origin,
                entry.backing_key.as_ref(),
                entry.pages,
                entry.page_tokens,
                entry.row_bytes,
                &entry.plane_widths,
                entry.digest,
                entry.payload_bytes,
            )
        };
        let _ = fs::remove_file(&entry.path);
        match loaded {
            Ok(image) => {
                self.shared
                    .metrics
                    .restores_total
                    .fetch_add(1, Ordering::Relaxed);
                self.shared
                    .metrics
                    .restore_bytes_total
                    .fetch_add(entry.payload_bytes, Ordering::Relaxed);
                Ok(Some(HostRecord {
                    id: fresh_local_id,
                    origin: entry.origin,
                    meta: stripped_meta(&entry.meta, entry.origin),
                    image: Arc::new(image),
                    pages_kind: RecordPages::Full,
                    backing_key: entry.backing_key,
                    peer_sourced: false,
                    session: entry.session,
                }))
            }
            Err(err) => {
                self.shared
                    .metrics
                    .corrupt_rejects_total
                    .fetch_add(1, Ordering::Relaxed);
                Err(err)
            }
        }
    }
}

impl HostTier {
    /// Attach a Tier-3 NVMe KV vault to this rank's host tier. Evicted
    /// standalone (`Full`) checkpoints will spill asynchronously to NVMe
    /// instead of being dropped.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn attach_nvme_vault(&mut self, config: NvmeVaultConfig) -> Result<()> {
        self.nvme_vault = Some(NvmeVault::new(config)?);
        Ok(())
    }

    /// Lock-free metrics handle for the attached NVMe KV vault, if configured.
    #[allow(dead_code)]
    pub(crate) fn nvme_vault_metrics(&self) -> Option<Arc<NvmeVaultMetrics>> {
        self.nvme_vault.as_ref().map(NvmeVault::metrics)
    }

    /// Non-blocking poll draining completed NVMe spills into the live index.
    #[inline]
    pub(crate) fn poll_nvme_vault(&mut self) {
        if let Some(vault) = self.nvme_vault.as_mut() {
            vault.poll_completions();
        }
    }

    /// Enqueue non-blocking NVMe->RAM prefetch for an arriving session's
    /// vaulted checkpoints.
    #[allow(dead_code)]
    pub(crate) fn prefetch_vault_session(&mut self, session: &SessionKey) -> usize {
        self.nvme_vault
            .as_mut()
            .map_or(0, |vault| vault.request_prefetch_session(session))
    }

    /// Enqueue non-blocking NVMe->RAM prefetch for a specific origin digest.
    #[allow(dead_code)]
    pub(crate) fn prefetch_vault_origin(&mut self, origin: [u8; 32]) -> bool {
        self.nvme_vault
            .as_mut()
            .is_some_and(|vault| vault.request_prefetch_origin(origin))
    }

    /// Spill an evicted `Full` checkpoint to the attached NVMe vault (skipped
    /// during active OS headroom trimming so RAM returns immediately).
    #[inline]
    pub(super) fn maybe_spill_evicted_record(&mut self, record: &HostRecord) {
        if self.is_headroom_constrained() {
            return;
        }
        if let Some(vault) = self.nvme_vault.as_mut() {
            let _ = vault.enqueue_spill(record);
        }
    }

    /// Remove any stale vaulted copy of `origin` when a fresher copy enters RAM
    /// or restores back to GPU.
    #[inline]
    pub(super) fn remove_vault_origin(&mut self, origin: [u8; 32]) {
        if let Some(vault) = self.nvme_vault.as_mut() {
            vault.remove_origin(origin);
        }
    }

    #[inline]
    pub(super) fn purge_vault_session(
        &mut self,
        key: &SessionKey,
        ctx: &EvictionContext<'_>,
    ) -> (usize, u64) {
        self.nvme_vault
            .as_mut()
            .map_or((0, 0), |vault| vault.purge_session(key, ctx))
    }

    #[inline]
    pub(super) fn vault_candidate_bytes(&self, id: u64) -> Option<u64> {
        self.nvme_vault
            .as_ref()
            .and_then(|vault| vault.candidate_bytes(id))
    }

    #[inline]
    pub(super) fn has_vault_candidates(&self) -> bool {
        self.nvme_vault
            .as_ref()
            .is_some_and(|vault| !vault.is_empty())
    }

    #[cfg(test)]
    pub(crate) fn vault_iter(&self) -> impl Iterator<Item = (u64, &CachedPrefix)> {
        self.nvme_vault
            .iter()
            .flat_map(|vault| vault.entries.values().map(|e| (e.id, &e.meta)))
    }
}

impl Serving {
    /// Scan the attached Tier-3 NVMe KV vault radix index for prefix matches.
    ///
    /// Non-blocking decode invariant:
    /// - **Already-prefetched entries** (verified in RAM on the background
    ///   worker) are immediately eligible for selection under RAM H2D cost
    ///   (`worth_host_restore`), ranked strictly below equal-span RAM/peer
    ///   candidates (`tier = 0`).
    /// - **Cold on-disk entries** are NEVER advertised as immediate blocking
    ///   restores. If a cold entry strictly beats the current best span and
    ///   passes the stricter NVMe read + XXH3-128 verify + H2D cost gate
    ///   (`worth_nvme_restore`), we kick off a single non-blocking background
    ///   prefetch so subsequent turns can claim it from RAM with zero disk
    ///   stall.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn consider_vault_candidates(
        &self,
        live: &crate::prefix_cache::PackageIdentity,
        ids: &[u32],
        live_hashes: &[crate::session_cache::BlockDigest],
        floor: usize,
        mode: crate::prefix_cache::ContinuationMode,
        dense_reader: bool,
        exact: PrefixExact,
        best: &mut Option<(usize, (u8, u64), u64, [u8; 32], StateArm)>,
    ) {
        let Some(vault) = self.host_tier.nvme_vault.as_ref() else {
            return;
        };
        if vault.is_empty() {
            return;
        }
        let prefetched_ids = vault.prefetched_ids_snapshot();
        let mut best_cold: Option<(usize, u64)> = None;
        vault.endpoints.for_each_matching(live_hashes, |id| {
            let Some(entry) = vault.entries.get(&id) else {
                return;
            };
            let span = entry.meta.key.span();
            if span <= floor || span > ids.len() {
                return;
            }
            // Tier rank `0` strictly below local `(1, ...)` and peer `(2, ...)`
            // so equal-span RAM hits always beat NVMe vault hits.
            let ord = (0u8, id & !VAULT_CANDIDATE_ID_BIT);
            if best.is_some_and(|(b_span, b_ord, _, _, _)| (span, ord) <= (b_span, b_ord)) {
                return;
            }
            let is_prefetched = prefetched_ids.contains(&id);
            if !is_prefetched && best_cold.is_some_and(|(cold_span, _)| span <= cold_span) {
                return;
            }
            if entry.meta.chain.as_ref().is_some_and(|stored| {
                let blocks = stored.hashes();
                !blocks.is_empty() && live_hashes.get(blocks.len() - 1) != blocks.last()
            }) {
                return;
            }
            if self.host_tier.has_local_origin(entry.origin)
                || self.host_tier.has_pending_origin(entry.origin)
            {
                return;
            }
            if let Ok(matched_span) = prefix_eligible_with_tokens(
                &entry.meta,
                live,
                ids,
                ids.len(),
                self.page_tokens,
                mode,
                dense_reader,
                exact,
            ) {
                if let Some(origin) = entry.meta.host_origin {
                    if is_prefetched {
                        if !self.host_tier.active_rate.worth_host_restore(
                            matched_span,
                            floor,
                            ids.len(),
                            entry.payload_bytes,
                            false,
                        ) {
                            self.host_tier.active_rate.note_cost_rejected();
                            return;
                        }
                        if best.is_none_or(|(b_span, b_ord, _, _, _)| {
                            (matched_span, ord) >= (b_span, b_ord)
                        }) {
                            *best = Some((matched_span, ord, entry.id, origin, entry.meta.arm));
                        }
                    } else if !self.host_tier.active_rate.worth_nvme_restore(
                        matched_span,
                        floor,
                        ids.len(),
                        entry.payload_bytes,
                    ) {
                        self.host_tier.active_rate.note_cost_rejected();
                    } else if best_cold.is_none_or(|(cold_span, _)| matched_span > cold_span) {
                        best_cold = Some((matched_span, entry.id));
                    }
                }
            }
        });
        if let Some((cold_span, cold_id)) = best_cold {
            if best.is_none_or(|(b_span, _, _, _, _)| cold_span > b_span) {
                let _ = vault.enqueue_prefetch_job_if_worker_alive(cold_id);
            }
        }
    }

    /// Validate boot readiness, `BackingStoreKey`, geometry, and capacity for a
    /// Tier-3 NVMe KV vault candidate and claim its already-prefetched verified
    /// RAM buffer without blocking the GPU rank scheduler on disk I/O.
    pub(super) fn validate_and_take_vault_record(
        &mut self,
        id: u64,
        lane_slot: Option<i64>,
        started: Instant,
    ) -> Option<(HostRecord, usize, u64, Option<RestoreJournal>)> {
        if lane_slot.is_some_and(|slot| self.host_tier.has_failed_lane(slot))
            || !self.host_tier_ready()
        {
            return None;
        }
        let row_bytes = state_row_stride(&self.s.plan)?;
        let page_tokens = self.page_tokens.max(1);
        let (valid, over_capacity) = {
            let vault = self.host_tier.nvme_vault.as_ref()?;
            let entry = vault.entries.get(&id)?;
            let total_pages = entry.meta.key.span() / page_tokens;
            let widths_match = entry.plane_widths.len() == self.kv_planes.len()
                && entry
                    .plane_widths
                    .iter()
                    .zip(&self.kv_planes)
                    .all(|(width, plane)| *width == plane.page_bytes);
            let backing_ok = match entry.backing_key {
                Some(saved) => self
                    .entry_backing_key(&entry.meta, row_bytes)
                    .is_some_and(|expected| saved.matches(&expected)),
                None => true,
            };
            let boot_ok = self.prefix_boot.as_ref().is_some_and(|boot| {
                boot.unknown_reason().is_none()
                    && boot
                        .domain_key_for_namespace(
                            entry.meta.key.prefix.render,
                            entry.meta.key.namespace.as_ref(),
                        )
                        .is_some_and(|expected| expected.same_domain(&entry.meta.key))
            });
            let valid = entry.page_tokens as usize == page_tokens
                && entry.row_bytes == row_bytes
                && widths_match
                && entry.pages == total_pages
                && entry.meta.page_count >= total_pages
                && backing_ok
                && boot_ok;
            let over_capacity = self
                .prefix_boot
                .as_ref()
                .and_then(|boot| boot.capacity_pages)
                .is_some_and(|capacity| entry.pages as u64 > capacity);
            (valid, over_capacity)
        };
        if !valid || over_capacity {
            if let Some(vault) = self.host_tier.nvme_vault.as_mut() {
                let _ = vault.remove_entry(id, true);
                vault.sync_gauges();
            }
            serve_err!(
                "[  warn  ] Host tier. vaulted image {} does not match this boot's geometry or key",
                id
            );
            return None;
        }
        let fresh_id = self.host_tier.next_id.saturating_add(1);
        self.host_tier.next_id = fresh_id;
        let record = self
            .host_tier
            .nvme_vault
            .as_mut()?
            .take_prefetched(id, fresh_id)?;
        let note = self
            .cache_events
            .enabled()
            .then(|| RestoreJournal::begin(&record, &self.cache_events));
        self.host_tier.inflight_bytes =
            self.host_tier.inflight_bytes.saturating_add(record.bytes());
        self.host_tier.sync_metrics();
        let lookup_us = elapsed_us(started, Instant::now());
        Some((record, row_bytes, lookup_us, note))
    }
}

#[cfg(test)]
mod tests;
