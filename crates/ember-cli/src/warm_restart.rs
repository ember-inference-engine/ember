//! A cache-preserving restart: park resident idle sessions on SIGINT, restore
//! them on the next boot of the same package and binary.
//!
//! This is the first slice of `docs/361`/`docs/360` §2. It stores one record per
//! resident idle session in a single file under the operator's cache directory:
//!
//! ```text
//! header (256 B)  magic, version, content id + kind, package domain,
//!                 binary digest, layout digest, page/row geometry, rank/world
//! record*         u64 length, xxh3-128 of the encoded record, encoded record
//! ```
//!
//! One encoded record holds the session-cache metadata (tokens, render style,
//! image identity, page count, last-use), every KV plane's page bytes in token
//! order, and the whole state row. Physical page ids and state-row slots are
//! deliberately absent: the bytes contain no placement, so a restore writes
//! them into any free lease and any free ring row. The header is checked
//! against the package content id, the binary, the mapped plane layout and the
//! page/state geometry; a mismatch refuses the whole store and the boot falls
//! back cold. A single record whose digest does not match refuses the store
//! too: a partial restore is never attempted.
//!
//! The record digest is **xxh3-128**, not SHA-256: the park runs inside the
//! SIGINT watchdog's 10 s bound, and a hash over the 5.4 GB store must not be
//! the stop path's long pole (`docs/361` §5.1 chose the same family for the
//! payload). The identity digests (package domain, binary, layout) stay
//! SHA-256 because they are computed once.
//!
//! The module is pure host code. The device is behind [`ParkIo`], so the record
//! round trip, the identity refusals and the size bound run on the CPU. The
//! serving module implements [`ParkIo`] with synchronous D2H/H2D copies.

pub(crate) mod transfer;

use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use sha2::{Digest, Sha256};
use xxhash_rust::xxh3::Xxh3;

/// File name under the cache directory.
pub(crate) const FILE_NAME: &str = "warm-restart.bin";

/// The temporary file the park writes before the atomic rename. It is a fixed
/// name, not `tmp-<pid>`: a watchdog `_exit` skips every destructor, so a
/// killed park would otherwise leave one orphaned temp per attempt. The next
/// park truncates this name, and the writer holds an exclusive `flock` on it so
/// two live parks cannot share a directory.
pub(crate) const TEMP_NAME: &str = "warm-restart.tmp";

/// The current record/store version. A reader refuses any other version. The
/// frame digest changed width in version 2, so a version-1 store is refused
/// rather than mis-framed.
pub(crate) const VERSION: u32 = 2;

/// Sixteen-byte magic. The version is the field below, not part of the name, so
/// a future version still reads as [`Refusal::Version`] instead of corruption.
const MAGIC: &[u8; 16] = b"EMBER-WARM\0\0\0\0\0\0";

/// The fixed header size. Every field below fits with reserved zero padding.
const HEADER_BYTES: usize = 256;

/// The per-record digest width (an xxh3-128 value).
const DIGEST_BYTES: usize = 16;

/// The frame overhead around one encoded record: its length and its digest.
const FRAME_OVERHEAD: u64 = 8 + DIGEST_BYTES as u64;

/// The dense decode state-row stride. The store is enabled
/// only when the mapped `state_pool.shape[1]` equals this value; see
/// [`store_row_bytes`].
pub(crate) const STATE_ROW_BYTES: u64 = 0x2e7200;

/// Default store bound: 6 GiB. The ticket's 36 x 164.5k fleet is
/// 36 x (1,286 pages x 113,920 B + 3,043,840 B) = 5,383,618,560 B, so the
/// default leaves ~16 % headroom without asking the operator for a number.
pub(crate) const DEFAULT_LIMIT_BYTES: u64 = 6 * 1024 * 1024 * 1024;

/// The park stops starting I/O this long before the SIGINT watchdog fires.
/// The margin pays for the last chunk in flight, one record's `sync_data` and
/// the final `sync_all`/rename. It is sized for this slice's record
/// (5,383,618,560 B / 36 = 149,544,960 B payload, 150,203,617 B framed): at the
/// 607 MB/s device measured on this cell that is 0.25 s, and at the target NVMe
/// (docs/148, 4.3 GB/s) it is 0.035 s. A record larger than the margin covers
/// on the running device is still bounded by the watchdog, which never renames
/// the temp (docs section 2).
pub(crate) const PARK_MARGIN: std::time::Duration = std::time::Duration::from_secs(2);

/// How many bytes one `write(2)` may cover before the next deadline check.
/// The frame is streamed through this many bytes at a time, so a record can
/// pass the cutoff by at most one buffered write, never by a whole record.
const DEADLINE_CHUNK_BYTES: usize = 1 << 20;

/// A sanity bound on one decoded record. A 500k-token conversation is ~450 MB
/// per rank, so 2 GiB leaves room for the next context class without letting a
/// malicious length drive a multi-terabyte allocation.
const MAX_RECORD_BYTES: u64 = 2 << 30;

/// The instant a park must stop starting I/O: the SIGINT watchdog deadline
/// minus [`PARK_MARGIN`]. `None` when no SIGINT has armed the bound.
///
/// A deadline already closer than the margin (not reachable on a normal
/// `Instant` epoch, but a stop path must not panic) maps to `now`, so the park
/// expires instead of running without a margin.
pub(crate) fn park_cutoff(deadline: Option<std::time::Instant>) -> Option<std::time::Instant> {
    deadline.map(|deadline| {
        deadline
            .checked_sub(PARK_MARGIN)
            .unwrap_or_else(std::time::Instant::now)
    })
}

/// Whether `cutoff` has passed at `now`. Split out of the writer so the
/// predicate has a fixed-clock test: the stop path otherwise needs a real
/// 10 s watchdog to exercise it.
fn at_or_past(cutoff: Option<std::time::Instant>, now: std::time::Instant) -> bool {
    cutoff.is_some_and(|cutoff| now >= cutoff)
}

/// Whether the park's cutoff has passed. The park loop and the writer both
/// ask this before starting I/O.
pub(crate) fn park_expired(cutoff: Option<std::time::Instant>) -> bool {
    at_or_past(cutoff, std::time::Instant::now())
}

/// A record's plane and image counts are package geometry, not payload; a
/// corrupted length must not make the decoder loop millions of times.
const MAX_PLANES: usize = 64;
const MAX_IMAGES: usize = 4096;

/// Stable refusal classes. The boot logs the code; none of them is an error
/// that stops serving.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// The store was written by another record version.
    Version,
    /// The signed package content id (or its kind) differs.
    PackageMismatch,
    /// The `ember` binary differs.
    BinaryMismatch,
    /// Weights/tokenizer/namespace/context/adapter/Engram differ.
    PackageDomainMismatch,
    /// Plane order/widths, page width, state-row stride, capacity, rank or
    /// world size differ.
    LayoutMismatch,
    /// The file or one record is unreadable, truncated, or its digest differs.
    Corrupt,
    /// The store could not be opened or read for an I/O reason.
    Io,
}

impl Refusal {
    /// The operator-facing code, stable across releases.
    pub(crate) fn code(self) -> &'static str {
        match self {
            Self::Version => "format_version",
            Self::PackageMismatch => "package_mismatch",
            Self::BinaryMismatch => "binary_mismatch",
            Self::PackageDomainMismatch => "package_domain_mismatch",
            Self::LayoutMismatch => "layout_mismatch",
            Self::Corrupt => "corrupt",
            Self::Io => "io",
        }
    }
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.code())
    }
}

impl std::error::Error for Refusal {}

/// Everything that must agree before a record may be read.
///
/// `package_domain` is the package/weights/tokenizer/namespace/context/adapter/
/// Engram domain of a token-free key; `layout_digest` adds the mapped plane
/// order and widths, the page width, the state-row stride, and the rank/world
/// the record came from. `binary_digest` is the SHA-256 of the executable, so a
/// different build with the same package cannot restore bytes its kernels did
/// not write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StoreIdentity {
    pub content_id: [u8; 32],
    pub content_kind: u8,
    pub package_domain: [u8; 32],
    pub binary_digest: [u8; 32],
    pub layout_digest: [u8; 32],
    pub page_tokens: u32,
    pub state_row_bytes: u32,
    pub rank: u16,
    pub world: u16,
}

impl StoreIdentity {
    /// Refuse a store written by another package, binary or layout.
    ///
    /// The order names the strongest differing fact first: package, then
    /// binary, then the package-wide KV domain, then the mapped layout.
    pub(crate) fn check(&self, required: &StoreIdentity) -> std::result::Result<(), Refusal> {
        if self.content_id != required.content_id || self.content_kind != required.content_kind {
            return Err(Refusal::PackageMismatch);
        }
        if self.binary_digest != required.binary_digest {
            return Err(Refusal::BinaryMismatch);
        }
        if self.package_domain != required.package_domain {
            return Err(Refusal::PackageDomainMismatch);
        }
        if self.layout_digest != required.layout_digest
            || self.page_tokens != required.page_tokens
            || self.state_row_bytes != required.state_row_bytes
            || self.rank != required.rank
            || self.world != required.world
        {
            return Err(Refusal::LayoutMismatch);
        }
        Ok(())
    }
}

/// The layout digest's input. Order is significant: the plane index is the
/// record's payload order.
pub(crate) fn layout_digest(
    page_tokens: u32,
    state_row_bytes: u64,
    rank: u16,
    world: u16,
    plane_widths: &[u64],
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"ember-warm-restart-layout-v1");
    hasher.update(page_tokens.to_le_bytes());
    hasher.update(state_row_bytes.to_le_bytes());
    hasher.update(rank.to_le_bytes());
    hasher.update(world.to_le_bytes());
    hasher.update((plane_widths.len() as u64).to_le_bytes());
    for width in plane_widths {
        hasher.update(width.to_le_bytes());
    }
    hasher.finalize().into()
}

/// The SHA-256 of the running executable.
///
/// Called only when the operator enabled the store; a normal boot never reads
/// its own binary. A failure is a structured error the caller logs as a
/// cold-fallback note.
pub(crate) fn binary_digest() -> Result<[u8; 32]> {
    let path = std::env::current_exe().context("locating the running binary")?;
    let mut file = File::open(&path)
        .with_context(|| format!("opening the running binary {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 1 << 20];
    loop {
        let read = file
            .read(&mut buffer)
            .with_context(|| format!("reading the running binary {}", path.display()))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hasher.finalize().into())
}

/// The operator's store configuration.
#[derive(Debug, Clone)]
pub(crate) struct Config {
    /// Directory that holds `warm-restart.bin` (created if missing).
    pub dir: PathBuf,
    /// Total bytes of record frames the store may hold.
    pub limit_bytes: u64,
}

/// Build the store config from the two CLI flags.
///
/// `--warm-restart-bytes 0` is refused only when the store is enabled: the
/// flag has a default, so an unrelated `--warm-restart-bytes 0` on a boot with
/// no `--warm-restart-dir` must stay a no-op.
pub(crate) fn config(dir: Option<PathBuf>, limit_bytes: u64) -> Result<Option<Config>> {
    let Some(dir) = dir else {
        return Ok(None);
    };
    if limit_bytes == 0 {
        anyhow::bail!("--warm-restart-bytes must be positive");
    }
    Ok(Some(Config { dir, limit_bytes }))
}

/// Whether the mapped `state_pool.shape[1]` is the stride this store writes.
///
/// The record and everything that addresses a row use [`STATE_ROW_BYTES`]. The
/// snapshot ring, by contrast, strides rows by the mapped `shape[1]`
/// (`session.rs`), and the two are not universally equal: the DSV41 package
/// maps `[rows, 3,043,840]`, while the 5090/format-6 export maps
/// `[135, 122,023,177]`. A store enabled on the latter would read and write a
/// 3 MB window inside row 1 instead of the row itself, and its header could not
/// refuse the bytes because it hashes the constant. Fail closed at the one
/// place the identity is built, so both park and restore stay off.
pub(crate) fn store_row_bytes(mapped: Option<u64>) -> Result<u64> {
    let mapped = mapped.ok_or_else(|| {
        anyhow::anyhow!("the package declares no two-dimensional state_pool buffer")
    })?;
    if mapped != STATE_ROW_BYTES {
        anyhow::bail!(
            "the mapped state_pool row stride {mapped} B is not the store's {STATE_ROW_BYTES} B"
        );
    }
    Ok(mapped)
}

/// The plan's `state_pool` buffer and the allocation it lives in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StatePool {
    pub base: u64,
    pub bytes: u64,
}

/// The plan's `state_pool` buffer and the allocation it lives in.
///
/// The package declares the buffer; the allocation table is the only place its
/// base address is recorded. A package without a state pool has nothing this
/// store can park.
pub(crate) fn state_pool(plan: &ember_core::LoadPlan) -> Option<StatePool> {
    let buffer = plan.buffers.iter().find(|b| b.name == "state_pool")?;
    let device = buffer.device.as_deref()?;
    let allocation = plan.allocations.iter().find(|a| a.name == device)?;
    let base = allocation.va.checked_add(buffer.offset.unwrap_or(0))?;
    Some(StatePool {
        base,
        bytes: buffer.capacity.max(plan.state_pool_bytes),
    })
}

/// One image span in a record. Mirrors `prefix_cache::ImageSpan`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ImageRecord {
    pub start: u64,
    pub len: u64,
    pub patches: u32,
    pub digest: [u8; 16],
}

/// The serving-side input to [`capture`]: the entry's metadata and the
/// physical ids its bytes currently occupy.
#[derive(Debug, Clone)]
pub(crate) struct SessionSpec {
    pub tokens: Vec<u32>,
    pub page_tokens: u32,
    pub render_style: u32,
    pub thinking: bool,
    pub images: Vec<ImageRecord>,
    pub page_count: u32,
    pub last_used: u64,
    pub domain_digest: [u8; 32],
    /// The physical KV ids, in token order. Not stored in the record.
    pub page_ids: Vec<u32>,
}

/// The device operations a park/restore needs. Implemented with synchronous
/// CUDA copies in `serve.rs`; the CPU tests use an in-memory map.
pub(crate) trait ParkIo {
    /// Read one page of one plane.
    fn read_plane_page(&self, plane: usize, page: u32, out: &mut [u8]) -> Result<()>;
    /// Write one page of one plane.
    fn write_plane_page(&self, plane: usize, page: u32, src: &[u8]) -> Result<()>;
    /// Read a contiguous run of pages. The default loops over
    /// [`read_plane_page`](Self::read_plane_page); a device implementation
    /// overrides this with one copy, because 36 sessions x 1,281 pages x 8
    /// planes is 368,000 synchronous copies otherwise.
    fn read_plane_run(
        &self,
        plane: usize,
        first_page: u32,
        page_bytes: usize,
        out: &mut [u8],
    ) -> Result<()> {
        if page_bytes == 0 {
            anyhow::bail!("a plane run has zero page width");
        }
        for (index, chunk) in out.chunks_mut(page_bytes).enumerate() {
            let page = first_page
                .checked_add(index as u32)
                .ok_or_else(|| anyhow::anyhow!("a plane run's page id overflows"))?;
            self.read_plane_page(plane, page, chunk)?;
        }
        Ok(())
    }
    /// Write a contiguous run of pages. The default is the page loop; the
    /// device implementation uses one copy for the whole run.
    fn write_plane_run(
        &self,
        plane: usize,
        first_page: u32,
        page_bytes: usize,
        src: &[u8],
    ) -> Result<()> {
        if page_bytes == 0 {
            anyhow::bail!("a plane run has zero page width");
        }
        for (index, chunk) in src.chunks(page_bytes).enumerate() {
            let page = first_page
                .checked_add(index as u32)
                .ok_or_else(|| anyhow::anyhow!("a plane run's page id overflows"))?;
            self.write_plane_page(plane, page, chunk)?;
        }
        Ok(())
    }
    /// Read one whole state row.
    fn read_state_row(&self, slot: i64, out: &mut [u8]) -> Result<()>;
    /// Write one whole state row.
    fn write_state_row(&self, slot: i64, src: &[u8]) -> Result<()>;

    /// Read all planes' pages and the state row for one record. The default
    /// loops per plane run and state row; CUDA staging overrides this with
    /// double-buffered pinned async D2H batching.
    fn read_record_planes_and_row(
        &self,
        page_ids: &[u32],
        plane_widths: &[u64],
        row_slot: i64,
        row_bytes: usize,
        planes: &mut Vec<Vec<u8>>,
        row: &mut Vec<u8>,
    ) -> Result<()> {
        default_read_record_planes_and_row(
            self,
            page_ids,
            plane_widths,
            row_slot,
            row_bytes,
            planes,
            row,
        )
    }

    /// Write all planes' pages and the state row for one record. The default
    /// loops per plane run and state row; CUDA staging overrides this with
    /// double-buffered pinned async H2D batching.
    fn write_record_planes_and_row(
        &self,
        page_ids: &[u32],
        plane_widths: &[u64],
        row_slot: i64,
        planes: &[Vec<u8>],
        row: &[u8],
    ) -> Result<()> {
        default_write_record_planes_and_row(self, page_ids, plane_widths, row_slot, planes, row)
    }
}

/// Legacy per-plane-run synchronous read loop shared by default [`ParkIo`]
/// implementations and the unpinned fallback path.
pub(crate) fn default_read_record_planes_and_row<D: ParkIo + ?Sized>(
    io: &D,
    page_ids: &[u32],
    plane_widths: &[u64],
    row_slot: i64,
    row_bytes: usize,
    planes: &mut Vec<Vec<u8>>,
    row: &mut Vec<u8>,
) -> Result<()> {
    planes.clear();
    planes.reserve(plane_widths.len());
    for (plane, width) in plane_widths.iter().copied().enumerate() {
        let width = usize::try_from(width).context("plane page width does not fit usize")?;
        let mut bytes = vec![
            0u8;
            width
                .checked_mul(page_ids.len())
                .context("plane length overflows")?
        ];
        for_each_page_run(page_ids, |start, first, len| {
            let dst = &mut bytes[start * width..(start + len) * width];
            if len > 1 {
                io.read_plane_run(plane, first, width, dst)
            } else {
                io.read_plane_page(plane, first, dst)
            }
        })?;
        planes.push(bytes);
    }
    row.resize(row_bytes, 0);
    io.read_state_row(row_slot, row)
}

/// Legacy per-plane-run synchronous write loop shared by default [`ParkIo`]
/// implementations and the unpinned fallback path.
pub(crate) fn default_write_record_planes_and_row<D: ParkIo + ?Sized>(
    io: &D,
    page_ids: &[u32],
    plane_widths: &[u64],
    row_slot: i64,
    planes: &[Vec<u8>],
    row: &[u8],
) -> Result<()> {
    for (plane, (width, bytes)) in plane_widths.iter().copied().zip(planes.iter()).enumerate() {
        let width = usize::try_from(width).context("plane page width does not fit usize")?;
        for_each_page_run(page_ids, |start, first, len| {
            let src = &bytes[start * width..(start + len) * width];
            if len > 1 {
                io.write_plane_run(plane, first, width, src)
            } else {
                io.write_plane_page(plane, first, src)
            }
        })?;
    }
    io.write_state_row(row_slot, row)
}

/// Invoke `f(start_index, first_page, run_len)` for each maximal ascending
/// contiguous run (`ids[i + 1] == ids[i] + 1`) in `ids`.
fn for_each_page_run(
    ids: &[u32],
    mut f: impl FnMut(usize, u32, usize) -> Result<()>,
) -> Result<()> {
    let mut start = 0usize;
    while start < ids.len() {
        let first = ids[start];
        let mut len = 1usize;
        while start + len < ids.len()
            && ids[start + len - 1].checked_add(1) == Some(ids[start + len])
        {
            len += 1;
        }
        f(start, first, len)?;
        start += len;
    }
    Ok(())
}

/// One parked session: metadata, every KV plane's pages in token order, and the
/// complete state row. Physical ids are not part of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SessionRecord {
    pub tokens: Vec<u32>,
    pub page_tokens: u32,
    pub render_style: u32,
    pub thinking: bool,
    pub images: Vec<ImageRecord>,
    pub page_count: u32,
    pub last_used: u64,
    pub domain_digest: [u8; 32],
    /// Bytes per page for each plane; the vector index is the plane order.
    pub plane_widths: Vec<u64>,
    /// Plane-major page bytes: `plane_widths[i] * pages` bytes per plane.
    pub planes: Vec<Vec<u8>>,
    /// The whole state row at the session's checkpoint.
    pub row: Vec<u8>,
}

impl SessionRecord {
    /// Whole KV pages this record holds.
    pub(crate) fn pages(&self) -> usize {
        let page = self.page_tokens.max(1) as usize;
        self.tokens.len().div_ceil(page)
    }

    /// Validate the internal geometry. A record that fails this is corrupt,
    /// never partially usable.
    pub(crate) fn validate(&self) -> Result<()> {
        if self.page_tokens == 0 {
            anyhow::bail!("record page width is zero");
        }
        if self.tokens.is_empty() {
            anyhow::bail!("record holds no tokens");
        }
        let page = self.page_tokens as usize;
        if !self.tokens.len().is_multiple_of(page) {
            anyhow::bail!(
                "record token span {} is not a whole number of {page}-token pages",
                self.tokens.len()
            );
        }
        let pages = self.pages();
        if pages == 0 {
            anyhow::bail!("record holds no pages");
        }
        if self.plane_widths.is_empty() || self.plane_widths.len() != self.planes.len() {
            anyhow::bail!(
                "record carries {} plane width(s) for {} plane payload(s)",
                self.plane_widths.len(),
                self.planes.len()
            );
        }
        for (index, (width, bytes)) in self.plane_widths.iter().zip(self.planes.iter()).enumerate()
        {
            if *width == 0 {
                anyhow::bail!("record plane {index} has zero page width");
            }
            let want = width
                .checked_mul(pages as u64)
                .ok_or_else(|| anyhow::anyhow!("record plane {index} length overflows"))?;
            if want != bytes.len() as u64 {
                anyhow::bail!(
                    "record plane {index} holds {} byte(s), geometry says {want}",
                    bytes.len()
                );
            }
        }
        if self.row.len() as u64 != STATE_ROW_BYTES {
            anyhow::bail!(
                "record state row holds {} byte(s), stride is {STATE_ROW_BYTES}",
                self.row.len()
            );
        }
        if (self.page_count as usize) < pages {
            anyhow::bail!(
                "record page_count {} is below its {pages} stored page(s)",
                self.page_count
            );
        }
        Ok(())
    }

    /// The encoded length, before the frame's length and digest.
    ///
    /// The writer uses this as the frame length, so it must equal exactly what
    /// [`encode_into`](Self::encode_into) writes; the unit test
    /// `a_records_encoded_len_is_its_real_length` pins it.
    pub(crate) fn encoded_len(&self) -> u64 {
        let fixed = 4 + 4 + 4 + 1 + 32 + 4 + 4 + 8 + 4;
        let tokens = self.tokens.len() as u64 * 4;
        let images = self.images.len() as u64 * (8 + 8 + 4 + 16);
        let widths = self.plane_widths.len() as u64 * 8;
        let planes: u64 = self.planes.iter().map(|plane| 8 + plane.len() as u64).sum();
        fixed + tokens + images + widths + planes + 8 + self.row.len() as u64
    }

    /// Serialize into a fresh buffer. Test-only: the park streams through
    /// [`encode_into`](Self::encode_into) so it never materialises a second
    /// copy.
    #[cfg(test)]
    pub(crate) fn encode(&self) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(usize::try_from(self.encoded_len()).unwrap_or(0));
        self.encode_into(&mut out)?;
        Ok(out)
    }

    /// Serialize into a sink. The park hashes while it writes, so the encoded
    /// record is never materialised a second time in host memory.
    pub(crate) fn encode_into<W: Write>(&self, out: &mut W) -> Result<()> {
        self.validate()?;
        write_u32(out, self.page_tokens)?;
        write_u32(out, u32::try_from(self.tokens.len())?)?;
        // Batch token u32s into 4 KiB chunks so a 164k-token session makes
        // ~160 `Write::write` calls instead of 164,000 (each of which checks
        // the park deadline clock and feeds `Xxh3`).
        let mut tok_buf = [0u8; 4096];
        for chunk in self.tokens.chunks(1024) {
            let mut pos = 0usize;
            for &token in chunk {
                tok_buf[pos..pos + 4].copy_from_slice(&token.to_le_bytes());
                pos += 4;
            }
            out.write_all(&tok_buf[..pos])?;
        }
        let mut meta = [0u8; 41];
        meta[0..4].copy_from_slice(&self.render_style.to_le_bytes());
        meta[4] = u8::from(self.thinking);
        meta[5..37].copy_from_slice(&self.domain_digest);
        meta[37..41].copy_from_slice(&u32::try_from(self.images.len())?.to_le_bytes());
        out.write_all(&meta)?;
        let mut img_buf = [0u8; 36];
        for image in &self.images {
            img_buf[0..8].copy_from_slice(&image.start.to_le_bytes());
            img_buf[8..16].copy_from_slice(&image.len.to_le_bytes());
            img_buf[16..20].copy_from_slice(&image.patches.to_le_bytes());
            img_buf[20..36].copy_from_slice(&image.digest);
            out.write_all(&img_buf)?;
        }
        let mut tail_meta = [0u8; 16];
        tail_meta[0..4].copy_from_slice(&self.page_count.to_le_bytes());
        tail_meta[4..12].copy_from_slice(&self.last_used.to_le_bytes());
        tail_meta[12..16].copy_from_slice(&u32::try_from(self.plane_widths.len())?.to_le_bytes());
        out.write_all(&tail_meta)?;
        let mut width_buf = [0u8; 512];
        for chunk in self.plane_widths.chunks(64) {
            let mut pos = 0usize;
            for &width in chunk {
                width_buf[pos..pos + 8].copy_from_slice(&width.to_le_bytes());
                pos += 8;
            }
            out.write_all(&width_buf[..pos])?;
        }
        for plane in &self.planes {
            out.write_all(&(plane.len() as u64).to_le_bytes())?;
            out.write_all(plane)?;
        }
        out.write_all(&(self.row.len() as u64).to_le_bytes())?;
        out.write_all(&self.row)?;
        Ok(())
    }

    /// Parse one encoded record. Trailing bytes are a corruption, not slack.
    #[cfg(test)]
    pub(crate) fn decode(bytes: &[u8]) -> Result<Self> {
        let mut reader = ByteReader::new(bytes);
        let page_tokens = reader.u32()?;
        let token_count = reader.u32()? as usize;
        let tokens = reader.u32_vec(token_count)?;
        let render_style = reader.u32()?;
        let thinking = reader.u8()? != 0;
        let domain_digest = reader.array32()?;
        let image_count = reader.u32()? as usize;
        if image_count > MAX_IMAGES {
            anyhow::bail!("record image count {image_count} is past the sanity bound");
        }
        let mut images = Vec::with_capacity(image_count);
        for _ in 0..image_count {
            images.push(ImageRecord {
                start: reader.u64()?,
                len: reader.u64()?,
                patches: reader.u32()?,
                digest: reader.array16()?,
            });
        }
        let page_count = reader.u32()?;
        let last_used = reader.u64()?;
        let plane_count = reader.u32()? as usize;
        if plane_count > MAX_PLANES {
            anyhow::bail!("record plane count {plane_count} is past the sanity bound");
        }
        let mut plane_widths = Vec::with_capacity(plane_count);
        for _ in 0..plane_count {
            plane_widths.push(reader.u64()?);
        }
        let mut planes = Vec::with_capacity(plane_count.min(64));
        for _ in 0..plane_count {
            let len = reader.u64()?;
            planes.push(reader.bytes(len)?);
        }
        let row_len = reader.u64()?;
        let row = reader.bytes(row_len)?;
        if !reader.remaining().is_empty() {
            anyhow::bail!("record has {} trailing byte(s)", reader.remaining().len());
        }
        let record = Self {
            tokens,
            page_tokens,
            render_style,
            thinking,
            images,
            page_count,
            last_used,
            domain_digest,
            plane_widths,
            planes,
            row,
        };
        record.validate()?;
        Ok(record)
    }
}

/// Read one record's metadata and bytes from a [`ParkIo`] device.
pub(crate) fn capture<D: ParkIo + ?Sized>(
    io: &D,
    spec: &SessionSpec,
    plane_widths: &[u64],
    row_slot: i64,
) -> Result<SessionRecord> {
    let pages = if spec.page_tokens == 0 {
        anyhow::bail!("park spec page width is zero");
    } else {
        spec.tokens.len().div_ceil(spec.page_tokens as usize)
    };
    if pages == 0 {
        anyhow::bail!("park spec holds no whole pages");
    }
    if spec.page_ids.len() != pages {
        anyhow::bail!(
            "park spec names {} page id(s) for {pages} page(s)",
            spec.page_ids.len()
        );
    }
    let row_bytes = usize::try_from(STATE_ROW_BYTES)?;
    let mut planes = Vec::new();
    let mut row = Vec::new();
    io.read_record_planes_and_row(
        &spec.page_ids,
        plane_widths,
        row_slot,
        row_bytes,
        &mut planes,
        &mut row,
    )?;
    let record = SessionRecord {
        tokens: spec.tokens.clone(),
        page_tokens: spec.page_tokens,
        render_style: spec.render_style,
        thinking: spec.thinking,
        images: spec.images.clone(),
        page_count: spec.page_count,
        last_used: spec.last_used,
        domain_digest: spec.domain_digest,
        plane_widths: plane_widths.to_vec(),
        planes,
        row,
    };
    record.validate()?;
    Ok(record)
}

/// Write a record's bytes into `page_ids` and `row_slot`. The ids and slot are
/// the caller's fresh placement; the record itself contains none.
pub(crate) fn write_to<D: ParkIo + ?Sized>(
    io: &D,
    record: &SessionRecord,
    page_ids: &[u32],
    row_slot: i64,
) -> Result<()> {
    record.validate()?;
    let pages = record.pages();
    if page_ids.len() != pages {
        anyhow::bail!(
            "restore names {} page id(s) for {pages} record page(s)",
            page_ids.len()
        );
    }
    io.write_record_planes_and_row(
        page_ids,
        &record.plane_widths,
        row_slot,
        &record.planes,
        &record.row,
    )
}

/// The store's byte bound was reached. The caller keeps the records already
/// written and stops; this is not an I/O failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StoreFull;

impl std::fmt::Display for StoreFull {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("warm-restart store bound reached")
    }
}

impl std::error::Error for StoreFull {}

/// A park that wrote no record. Publishing it would replace the previous warm
/// set with a header-only store, so `finish` refuses instead.
#[derive(Debug)]
pub(crate) struct NothingParked;

impl std::fmt::Display for NothingParked {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("no session was parked")
    }
}

impl std::error::Error for NothingParked {}

/// What one `park` wrote.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ParkReport {
    pub records: usize,
    pub bytes: u64,
}

/// A record whose encoded frame is past [`MAX_RECORD_BYTES`]. Publishing it
/// would write a store the next boot refuses as corrupt, so the writer refuses
/// the record instead and the park keeps the previous store.
#[derive(Debug)]
pub(crate) struct RecordTooLarge;

impl std::fmt::Display for RecordTooLarge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("warm-restart record is past the 2 GiB frame bound")
    }
}

impl std::error::Error for RecordTooLarge {}

/// The park's cutoff passed while a record was in flight. The writer truncated
/// that record's bytes, so the records finished before it are still exactly
/// what the file holds and remain publishable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DeadlineReached;

impl std::fmt::Display for DeadlineReached {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("warm-restart park cutoff reached")
    }
}

impl std::error::Error for DeadlineReached {}

/// A streaming store writer. One record is written at a time, so a 5.36 GB park
/// never holds its whole payload in host memory. The frame's digest is computed
/// while the bytes go out, so the record is hashed exactly once. Records are
/// written to `<dir>/warm-restart.tmp` and the file is renamed after `fsync`,
/// so a crash leaves the previous store intact.
///
/// A writer given a cutoff ([`StoreWriter::with_stop_at`]) cannot start a
/// record or a chunk after it, and aborts a record that is in flight at the
/// next chunk boundary. The aborted record's bytes are truncated away instead
/// of published.
pub(crate) struct StoreWriter {
    inner: Option<WriterInner>,
}

const STORE_IO_BUF_BYTES: usize = 1 << 20;

struct WriterInner {
    file: File,
    write_buf: Vec<u8>,
    pos: u64,
    temp: PathBuf,
    final_path: PathBuf,
    identity: StoreIdentity,
    limit: u64,
    count: u32,
    bytes: u64,
    stop_at: Option<std::time::Instant>,
    /// A deterministic test seam: abort the frame after this many encoded
    /// bytes, as if the wall clock had crossed `stop_at` mid-record. Never set
    /// outside tests (there is no way to move `Instant` forward on demand).
    #[cfg(test)]
    abort_after_bytes: Option<u64>,
    /// A deterministic test seam for the pre-`sync_data` cutoff check.
    #[cfg(test)]
    expire_before_sync: bool,
}

impl StoreWriter {
    /// Create a writer. The tenant directory is created if missing.
    ///
    /// The temp name is fixed, so a watchdog `_exit` can leave at most one
    /// orphan; this call truncates it. `O_NOFOLLOW` refuses a pre-existing
    /// symlink in the operator-owned directory, and the exclusive `flock` turns
    /// two live parks of one directory into a typed error instead of a race.
    /// The temp (and therefore the renamed store) is mode 0600: the record
    /// digest is a corruption check, not a security boundary, so a
    /// group-writable store must not be readable or forgeable by other users.
    /// `OpenOptions::mode` applies only when `open` creates the file, and this
    /// name is reused, so the mode is also forced on the open descriptor after
    /// the lock.
    pub(crate) fn create(dir: &Path, identity: StoreIdentity, limit: u64) -> Result<Self> {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("creating the warm-restart directory {}", dir.display()))?;
        let temp = dir.join(TEMP_NAME);
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&temp)
            .with_context(|| format!("creating {}", temp.display()))?;
        // SAFETY: `file` is a live `File`; `as_raw_fd` returns its open
        // descriptor for the duration of the call, and `flock` only reads it.
        // The lock is released when `file` closes, which `WriterInner` owns.
        let locked = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if locked != 0 {
            anyhow::bail!(
                "another park holds {} ({})",
                temp.display(),
                std::io::Error::last_os_error()
            );
        }
        // The lock owner also owns the mode: a temp orphaned by a killed park
        // was created by us, but may have been chmod'ed by anything with
        // directory access, so do not trust the name's existing mode.
        file.set_permissions(std::fs::Permissions::from_mode(0o600))
            .with_context(|| format!("setting {} mode 0600", temp.display()))?;
        // Only the lock owner truncates. A second writer that lost the race
        // must leave the live temp untouched.
        file.set_len(0)?;
        file.seek(SeekFrom::Start(0))?;
        let mut inner = WriterInner {
            file,
            write_buf: Vec::with_capacity(STORE_IO_BUF_BYTES),
            pos: HEADER_BYTES as u64,
            temp,
            final_path: dir.join(FILE_NAME),
            identity,
            limit,
            count: 0,
            bytes: 0,
            stop_at: None,
            #[cfg(test)]
            abort_after_bytes: None,
            #[cfg(test)]
            expire_before_sync: false,
        };
        inner.write_header()?;
        Ok(Self { inner: Some(inner) })
    }

    /// Bound every following [`StoreWriter::write`] by `stop_at`: the writer
    /// starts no chunk at or after it, and a record in flight at the cutoff is
    /// aborted and truncated. A writer without one is unbounded, which is what
    /// the tests and any non-stop caller use.
    pub(crate) fn with_stop_at(mut self, stop_at: Option<std::time::Instant>) -> Self {
        if let Some(inner) = self.inner.as_mut() {
            inner.stop_at = stop_at;
        }
        self
    }

    /// Test seam: pretend the clock crossed `stop_at` after this many encoded
    /// bytes, so the mid-frame abort and truncate path is deterministic.
    #[cfg(test)]
    fn abort_after_bytes(mut self, at: u64) -> Self {
        if let Some(inner) = self.inner.as_mut() {
            inner.abort_after_bytes = Some(at);
        }
        self
    }

    /// Test seam: pretend the clock crossed `stop_at` after the frame was
    /// encoded, so the pre-`sync_data` discard path is deterministic.
    #[cfg(test)]
    fn expire_before_sync(mut self) -> Self {
        if let Some(inner) = self.inner.as_mut() {
            inner.expire_before_sync = true;
        }
        self
    }

    /// Write one record. A `warm-restart store bound reached` error means the
    /// caller stops parking and keeps the records already written. A
    /// [`DeadlineReached`] error means the park cutoff passed: the record's
    /// bytes were truncated away and the writer still holds exactly the
    /// records finished before it.
    pub(crate) fn write(&mut self, record: &SessionRecord) -> Result<()> {
        let inner = self
            .inner
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("warm-restart writer is already closed"))?;
        // `validate` is called by `encode_into`; this pass rejects an encoded
        // record the reader would refuse before any byte of the frame is
        // written.
        let len = record.encoded_len();
        if len == 0 || len > MAX_RECORD_BYTES {
            return Err(anyhow::Error::new(RecordTooLarge));
        }
        let framed = len + FRAME_OVERHEAD;
        if inner.bytes.saturating_add(framed) > inner.limit {
            return Err(anyhow::Error::new(StoreFull));
        }
        // A record started after the cutoff can never be finished inside the
        // bound, so do not start one.
        if at_or_past(inner.stop_at, std::time::Instant::now()) {
            return Err(anyhow::Error::new(DeadlineReached));
        }
        // The frame is written through one persistent 1 MiB buffer owned by
        // `WriterInner` so neither token metadata (4 B each) nor repeated
        // records incur per-record 1 MiB allocations/page-faults. The hash
        // still sees every byte.
        let start = inner.pos;
        inner.write_buf.clear();
        let mut deadline_hit = false;
        let (outcome, digest, written, flushed_any) = {
            let mut buffered = ReusableBufWriter {
                file: &mut inner.file,
                buf: &mut inner.write_buf,
                cap: STORE_IO_BUF_BYTES,
                flushed_any: false,
            };
            buffered.write_all(&len.to_le_bytes())?;
            buffered.write_all(&[0u8; DIGEST_BYTES])?;
            let mut framed_writer = HashingWriter {
                sink: &mut buffered,
                hasher: Xxh3::new(),
                written: 0,
                stop_at: inner.stop_at,
                deadline_hit: &mut deadline_hit,
                #[cfg(test)]
                abort_after_bytes: inner.abort_after_bytes,
            };
            let outcome = record.encode_into(&mut framed_writer);
            let digest = framed_writer.hasher.digest128();
            let written = framed_writer.written;
            (outcome, digest, written, buffered.flushed_any)
        };
        // Check the cutoff once more before the buffer flush. The chunk writer
        // has already checked every chunk it emitted, but the buffered tail
        // (metadata, at most one buffer) has not been written yet. If the
        // cutoff passed, discard that tail instead of flushing it: nothing this
        // record wrote survives the truncate.
        if !deadline_hit && at_or_past(inner.stop_at, std::time::Instant::now()) {
            deadline_hit = true;
        }
        if deadline_hit {
            // The record is abandoned. Drop the buffered bytes without writing
            // them, then truncate any already-flushed prefix so the file ends
            // at the last complete record; the caller publishes those.
            inner.write_buf.clear();
            if flushed_any {
                truncate_record(inner, start)?;
            }
            return Err(anyhow::Error::new(DeadlineReached));
        }
        if let Err(error) = outcome {
            // A partially written frame must not make the next record start
            // mid-frame. Discard it and leave the writer as it was; the caller
            // still decides whether to publish or drop the store.
            inner.write_buf.clear();
            if flushed_any {
                truncate_record(inner, start)?;
            }
            return Err(error);
        }
        if written != len {
            inner.write_buf.clear();
            if flushed_any {
                truncate_record(inner, start)?;
            }
            anyhow::bail!("record frame length {len} disagrees with the {written} encoded byte(s)");
        }
        let digest_bytes = digest.to_le_bytes();
        if !flushed_any {
            // The entire frame still resides in `write_buf`: patch the digest
            // in memory and issue one single write syscall with zero seeks.
            inner.write_buf[8..8 + DIGEST_BYTES].copy_from_slice(&digest_bytes);
            inner.file.write_all(&inner.write_buf)?;
            inner.write_buf.clear();
        } else {
            if !inner.write_buf.is_empty() {
                inner.file.write_all(&inner.write_buf)?;
                inner.write_buf.clear();
            }
            // Patch the digest at `start + 8` via `pwrite(2)` so the file
            // cursor stays at `start + FRAME_OVERHEAD + len` with zero seeks.
            inner.file.write_all_at(&digest_bytes, start + 8)?;
        }
        inner.pos = start + framed;
        // `sync_data` is the one call that can outlast the cutoff: start it
        // only while the margin is still ahead, otherwise discard the record
        // and let the truncate drop its dirty pages instead of waiting on them.
        #[cfg(test)]
        if inner.expire_before_sync {
            truncate_record(inner, start)?;
            return Err(anyhow::Error::new(DeadlineReached));
        }
        if at_or_past(inner.stop_at, std::time::Instant::now()) {
            truncate_record(inner, start)?;
            return Err(anyhow::Error::new(DeadlineReached));
        }
        // Flush each record as it is written. The final `sync_all` then has no
        // dirty megabytes left to stall the stop bound on.
        inner.file.sync_data()?;
        inner.count = inner.count.saturating_add(1);
        inner.bytes = inner.bytes.saturating_add(framed);
        Ok(())
    }

    /// Finish the file atomically and report what it holds. A writer that
    /// wrote no record refuses to publish, so an all-skipped park leaves the
    /// previous store and drops its temp.
    pub(crate) fn finish(mut self) -> Result<ParkReport> {
        let mut inner = self
            .inner
            .take()
            .ok_or_else(|| anyhow::anyhow!("warm-restart writer is already closed"))?;
        if inner.count == 0 {
            return Err(anyhow::Error::new(NothingParked));
        }
        inner.write_header()?;
        inner.file.sync_all()?;
        std::fs::rename(&inner.temp, &inner.final_path).with_context(|| {
            format!(
                "renaming {} to {}",
                inner.temp.display(),
                inner.final_path.display()
            )
        })?;
        Ok(ParkReport {
            records: inner.count as usize,
            bytes: inner.bytes,
        })
    }
}

/// A writer that feeds every byte to the frame digest. `write` is the single
/// syscall half; the `Write::write_all` default loops it, so a short write is
/// hashed exactly once. It also owns the deadline check: no chunk is started
/// at or past `stop_at`, and one call covers at most [`DEADLINE_CHUNK_BYTES`],
/// so the cutoff is observed within one buffered write of the frame.
struct HashingWriter<'a, W: Write> {
    sink: &'a mut W,
    hasher: Xxh3,
    written: u64,
    stop_at: Option<std::time::Instant>,
    deadline_hit: &'a mut bool,
    /// See `WriterInner::abort_after_bytes`.
    #[cfg(test)]
    abort_after_bytes: Option<u64>,
}

impl<W: Write> HashingWriter<'_, W> {
    /// Whether the park cutoff has passed, including the deterministic test
    /// seam that pretends it passed after a fixed number of encoded bytes.
    fn expired(&self) -> bool {
        if let Some(stop_at) = self.stop_at {
            if at_or_past(Some(stop_at), std::time::Instant::now()) {
                return true;
            }
        }
        #[cfg(test)]
        if self.abort_after_bytes.is_some_and(|at| self.written >= at) {
            return true;
        }
        false
    }
}

impl<W: Write> Write for HashingWriter<'_, W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if self.expired() {
            *self.deadline_hit = true;
            return Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "warm-restart park cutoff reached",
            ));
        }
        let take = buf.len().min(DEADLINE_CHUNK_BYTES);
        let written = self.sink.write(&buf[..take])?;
        self.hasher.update(&buf[..written]);
        self.written = self.written.saturating_add(written as u64);
        Ok(written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.sink.flush()
    }
}

/// Buffered writer over a caller-owned reusable `Vec<u8>`, matching
/// `std::io::BufWriter` flushing behaviour without allocating 1 MiB per record.
struct ReusableBufWriter<'a> {
    file: &'a mut File,
    buf: &'a mut Vec<u8>,
    cap: usize,
    flushed_any: bool,
}

impl Write for ReusableBufWriter<'_> {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        if self.buf.len() + data.len() > self.cap {
            if !self.buf.is_empty() {
                self.file.write_all(self.buf)?;
                self.buf.clear();
                self.flushed_any = true;
            }
            if data.len() >= self.cap {
                self.flushed_any = true;
                return self.file.write(data);
            }
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        if !self.buf.is_empty() {
            self.file.write_all(self.buf)?;
            self.buf.clear();
            self.flushed_any = true;
        }
        Ok(())
    }
}

/// Truncate a record's partial frame so the temp file ends at the previous
/// complete record.
fn truncate_record(inner: &mut WriterInner, start: u64) -> Result<()> {
    inner.file.set_len(start)?;
    inner.file.seek(SeekFrom::Start(start))?;
    inner.pos = start;
    Ok(())
}

impl WriterInner {
    fn write_header(&mut self) -> Result<()> {
        let mut header = [0u8; HEADER_BYTES];
        header[0..16].copy_from_slice(MAGIC);
        header[16..20].copy_from_slice(&VERSION.to_le_bytes());
        header[20..24].copy_from_slice(&(HEADER_BYTES as u32).to_le_bytes());
        header[24] = self.identity.content_kind;
        header[32..64].copy_from_slice(&self.identity.content_id);
        header[64..96].copy_from_slice(&self.identity.package_domain);
        header[96..128].copy_from_slice(&self.identity.binary_digest);
        header[128..160].copy_from_slice(&self.identity.layout_digest);
        header[160..164].copy_from_slice(&self.identity.page_tokens.to_le_bytes());
        header[164..168].copy_from_slice(&self.identity.state_row_bytes.to_le_bytes());
        header[168..170].copy_from_slice(&self.identity.rank.to_le_bytes());
        header[170..172].copy_from_slice(&self.identity.world.to_le_bytes());
        header[172..176].copy_from_slice(&self.count.to_le_bytes());
        header[176..184].copy_from_slice(&self.bytes.to_le_bytes());
        self.file.seek(SeekFrom::Start(0))?;
        self.file.write_all(&header)?;
        self.file.seek(SeekFrom::End(0))?;
        Ok(())
    }
}

impl Drop for StoreWriter {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.take() {
            let _ = std::fs::remove_file(&inner.temp);
        }
    }
}

impl Drop for WriterInner {
    fn drop(&mut self) {
        // The normal `finish` renames the temp away. A failed finish (a write
        // error, a full disk, a failed `write_header`) must not leave the
        // hidden temp file behind.
        let _ = std::fs::remove_file(&self.temp);
    }
}

/// The stored header, as read back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StoreHeader {
    identity: StoreIdentity,
    record_count: u32,
}

impl StoreHeader {
    fn parse(bytes: &[u8]) -> std::result::Result<Self, Refusal> {
        if bytes.len() < HEADER_BYTES || &bytes[0..16] != MAGIC {
            return Err(Refusal::Corrupt);
        }
        let version = u32::from_le_bytes(bytes[16..20].try_into().expect("four bytes"));
        if version != VERSION {
            return Err(Refusal::Version);
        }
        let header_len = u32::from_le_bytes(bytes[20..24].try_into().expect("four bytes")) as usize;
        if header_len != HEADER_BYTES {
            return Err(Refusal::Corrupt);
        }
        let mut content_id = [0u8; 32];
        content_id.copy_from_slice(&bytes[32..64]);
        let mut package_domain = [0u8; 32];
        package_domain.copy_from_slice(&bytes[64..96]);
        let mut binary_digest = [0u8; 32];
        binary_digest.copy_from_slice(&bytes[96..128]);
        let mut layout = [0u8; 32];
        layout.copy_from_slice(&bytes[128..160]);
        let identity = StoreIdentity {
            content_id,
            content_kind: bytes[24],
            package_domain,
            binary_digest,
            layout_digest: layout,
            page_tokens: u32::from_le_bytes(bytes[160..164].try_into().expect("four bytes")),
            state_row_bytes: u32::from_le_bytes(bytes[164..168].try_into().expect("four bytes")),
            rank: u16::from_le_bytes(bytes[168..170].try_into().expect("two bytes")),
            world: u16::from_le_bytes(bytes[170..172].try_into().expect("two bytes")),
        };
        let record_count = u32::from_le_bytes(bytes[172..176].try_into().expect("four bytes"));
        Ok(Self {
            identity,
            record_count,
        })
    }
}

/// A streaming reader. The header's identity is checked once; each record's
/// digest is checked before it is handed back.
#[derive(Debug)]
pub(crate) struct StoreReader {
    file: BufReader<File>,
    expected: StoreIdentity,
    header_count: u32,
    seen: u32,
    position: u64,
    file_len: u64,
    /// Exact `(data_offset, len, digest)` of every record, populated by
    /// [`Self::validate_all`] so the subsequent restore pass can prefetch and
    /// verify upcoming records in parallel via lock-free `pread`.
    frame_index: Option<Vec<FrameSpan>>,
}

#[derive(Debug, Clone, Copy)]
struct FrameSpan {
    data_offset: u64,
    len: u64,
    digest: [u8; DIGEST_BYTES],
}

/// Minimum aggregate frame bytes before fanning `validate_all` or Pass-2
/// restore prefetch across worker threads.
const PARALLEL_STORE_MIN_BYTES: u64 = 256 << 10;

/// Maximum worker threads for multi-core Pass-1 `validate_all`.
const PARALLEL_VALIDATE_MAX_WORKERS: usize = 16;

/// Reusable per-worker scratch buffer for positioned `pread` frame streaming.
const PREAD_SCRATCH_BYTES: usize = 256 << 10;

/// Soft host-RAM budget for Pass-2 prefetched records buffered ahead of GPU
/// H2D uploads (keeps 150 MiB DSV41 records to 2 in flight and smaller records
/// up to 4 in flight).
const PIPELINE_RESTORE_RAM_BUDGET: u64 = 384 << 20;

/// Why [`park_pipelined`] stopped before exhausting every entry.
pub(crate) enum ParkStopReason {
    Completed,
    CutoffBeforeCapture,
    StoreFull,
    RecordTooLarge,
    DeadlineReached,
    WriteFailed(anyhow::Error),
}

/// Summary returned by [`park_pipelined`].
pub(crate) struct ParkLoopOutcome {
    pub parked: usize,
    pub skipped: usize,
    pub stop: ParkStopReason,
}

/// Overlap GPU/device session capture on the calling thread with disk encoding,
/// `Xxh3` hashing, writing, and `sync_data` on one bounded background writer
/// thread (at most 1 record queued in flight).
///
/// Stops starting new captures as soon as `cutoff` expires or the writer hits
/// `StoreFull`, `RecordTooLarge`, `DeadlineReached`, or an I/O error.
pub(crate) fn park_pipelined<I, T, F>(
    writer: &mut StoreWriter,
    cutoff: Option<std::time::Instant>,
    items: I,
    mut capture_one: F,
) -> ParkLoopOutcome
where
    I: IntoIterator<Item = T>,
    F: FnMut(T) -> Option<SessionRecord>,
{
    let classify_write_err = |error: anyhow::Error| -> ParkStopReason {
        if error.downcast_ref::<StoreFull>().is_some() {
            ParkStopReason::StoreFull
        } else if error.downcast_ref::<RecordTooLarge>().is_some() {
            ParkStopReason::RecordTooLarge
        } else if error.downcast_ref::<DeadlineReached>().is_some() {
            ParkStopReason::DeadlineReached
        } else {
            ParkStopReason::WriteFailed(error)
        }
    };

    let mut iter = items.into_iter();
    let Some(first) = iter.next() else {
        return ParkLoopOutcome {
            parked: 0,
            skipped: 0,
            stop: ParkStopReason::Completed,
        };
    };
    let Some(second) = iter.next() else {
        if park_expired(cutoff) {
            return ParkLoopOutcome {
                parked: 0,
                skipped: 0,
                stop: ParkStopReason::CutoffBeforeCapture,
            };
        }
        let Some(record) = capture_one(first) else {
            return ParkLoopOutcome {
                parked: 0,
                skipped: 1,
                stop: ParkStopReason::Completed,
            };
        };
        return match writer.write(&record) {
            Ok(()) => ParkLoopOutcome {
                parked: 1,
                skipped: 0,
                stop: ParkStopReason::Completed,
            },
            Err(error) => ParkLoopOutcome {
                parked: 0,
                skipped: 0,
                stop: classify_write_err(error),
            },
        };
    };

    use std::sync::atomic::{AtomicBool, Ordering};
    let writer_stopped = AtomicBool::new(false);
    let (tx, rx) = std::sync::mpsc::sync_channel::<SessionRecord>(1);
    let mut skipped = 0usize;
    let mut hit_cutoff = false;

    let (parked, writer_stop) = std::thread::scope(|scope| {
        let stopped_ref = &writer_stopped;
        let writer_handle = scope.spawn(move || -> (usize, ParkStopReason) {
            let mut parked = 0usize;
            while let Ok(record) = rx.recv() {
                if let Err(error) = writer.write(&record) {
                    stopped_ref.store(true, Ordering::Release);
                    drop(rx);
                    return (parked, classify_write_err(error));
                }
                parked += 1;
            }
            (parked, ParkStopReason::Completed)
        });

        for item in [first, second].into_iter().chain(iter) {
            if writer_stopped.load(Ordering::Acquire) {
                break;
            }
            if park_expired(cutoff) {
                hit_cutoff = true;
                break;
            }
            match capture_one(item) {
                Some(record) => {
                    if tx.send(record).is_err() {
                        break;
                    }
                }
                None => {
                    skipped += 1;
                }
            }
        }
        drop(tx);
        writer_handle.join().unwrap_or_else(|_| {
            (
                0,
                ParkStopReason::WriteFailed(anyhow::anyhow!("warm-restart writer thread panicked")),
            )
        })
    });

    let stop = match writer_stop {
        ParkStopReason::Completed if hit_cutoff => ParkStopReason::CutoffBeforeCapture,
        other => other,
    };
    ParkLoopOutcome {
        parked,
        skipped,
        stop,
    }
}

impl StoreReader {
    /// Open the store. A missing file is `None` (cold boot), not a refusal.
    pub(crate) fn open(
        dir: &Path,
        expected: StoreIdentity,
    ) -> std::result::Result<Option<Self>, Refusal> {
        let path = dir.join(FILE_NAME);
        let mut file = match File::open(&path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(_) => return Err(Refusal::Io),
        };
        let mut header = [0u8; HEADER_BYTES];
        if file.read_exact(&mut header).is_err() {
            return Err(Refusal::Corrupt);
        }
        let header = StoreHeader::parse(&header)?;
        header.identity.check(&expected)?;
        let file_len = file.metadata().map_err(|_| Refusal::Io)?.len();
        Ok(Some(Self {
            file: BufReader::with_capacity(STORE_IO_BUF_BYTES, file),
            expected,
            header_count: header.record_count,
            seen: 0,
            position: HEADER_BYTES as u64,
            file_len,
            frame_index: None,
        }))
    }

    /// Seek back to the first record and forget the count. The boot uses one
    /// validating pass before it admits anything, so a corrupt later frame
    /// cannot leave earlier records resident.
    pub(crate) fn rewind(&mut self) -> std::result::Result<(), Refusal> {
        self.file
            .seek(SeekFrom::Start(HEADER_BYTES as u64))
            .map_err(|_| Refusal::Io)?;
        self.position = HEADER_BYTES as u64;
        self.seen = 0;
        Ok(())
    }

    /// Read the next frame header `(len, digest)`, returning `Ok(None)` at
    /// clean EOF after `header_count` records.
    fn next_frame_header(
        &mut self,
    ) -> std::result::Result<Option<(u64, [u8; DIGEST_BYTES])>, Refusal> {
        if self.seen >= self.header_count {
            let mut extra = [0u8; 1];
            return match self.file.read(&mut extra) {
                Ok(0) => Ok(None),
                _ => Err(Refusal::Corrupt),
            };
        }
        let mut len_bytes = [0u8; 8];
        match self.file.read(&mut len_bytes[..1]) {
            Ok(0) => {
                if self.seen != self.header_count {
                    return Err(Refusal::Corrupt);
                }
                return Ok(None);
            }
            Ok(1) => {
                if self.file.read_exact(&mut len_bytes[1..]).is_err() {
                    return Err(Refusal::Corrupt);
                }
                self.position = self.position.saturating_add(8);
            }
            Ok(_) | Err(_) => return Err(Refusal::Corrupt),
        }
        let len = u64::from_le_bytes(len_bytes);
        if len == 0 || len > MAX_RECORD_BYTES {
            return Err(Refusal::Corrupt);
        }
        let mut digest = [0u8; DIGEST_BYTES];
        if self.file.read_exact(&mut digest).is_err() {
            return Err(Refusal::Corrupt);
        }
        self.position = self.position.saturating_add(DIGEST_BYTES as u64);
        // Bound every read by the bytes actually left in the file. A forged
        // length in a 32-byte frame must not ask for 2 GiB.
        if len > self.file_len.saturating_sub(self.position) {
            return Err(Refusal::Corrupt);
        }
        Ok(Some((len, digest)))
    }

    /// Scan frame headers via O(records) positioned reads without reading frame
    /// payloads. Collects every valid frame span up to the first framing or
    /// trailing-byte error (`tail_err`) so callers can validate preceding frames
    /// first and preserve exact sequential refusal precedence.
    fn index_frames_from_start(&self) -> (Vec<FrameSpan>, Option<Refusal>, u64) {
        let file = self.file.get_ref();
        let mut spans = Vec::with_capacity(self.header_count as usize);
        let mut pos = HEADER_BYTES as u64;
        let mut total_bytes = 0u64;
        for _ in 0..self.header_count {
            let mut hdr = [0u8; 8 + DIGEST_BYTES];
            if file.read_exact_at(&mut hdr, pos).is_err() {
                return (spans, Some(Refusal::Corrupt), total_bytes);
            }
            let len = u64::from_le_bytes(hdr[0..8].try_into().expect("eight bytes"));
            if len == 0 || len > MAX_RECORD_BYTES {
                return (spans, Some(Refusal::Corrupt), total_bytes);
            }
            let data_offset = pos.saturating_add(FRAME_OVERHEAD);
            if len > self.file_len.saturating_sub(data_offset) {
                return (spans, Some(Refusal::Corrupt), total_bytes);
            }
            let digest: [u8; DIGEST_BYTES] =
                hdr[8..8 + DIGEST_BYTES].try_into().expect("sixteen bytes");
            spans.push(FrameSpan {
                data_offset,
                len,
                digest,
            });
            total_bytes = total_bytes.saturating_add(len);
            pos = data_offset.saturating_add(len);
        }
        // Refuse any trailing byte past `header_count` frames, matching
        // `next_frame_header`.
        if pos != self.file_len {
            return (spans, Some(Refusal::Corrupt), total_bytes);
        }
        let mut extra = [0u8; 1];
        if !matches!(file.read_at(&mut extra, pos), Ok(0)) {
            return (spans, Some(Refusal::Corrupt), total_bytes);
        }
        (spans, None, total_bytes)
    }

    /// Stream-validate every remaining frame in the store directly out of
    /// bounded scratch buffers without allocating plane, token, or whole-frame
    /// payloads. Multi-record stores (`>= 256 KiB`) validate frames in parallel
    /// across CPU cores via lock-free `pread` while preserving exact sequential
    /// refusal precedence. Returns the number of validated records or the exact
    /// same [`Refusal`] that reading every frame with [`Self::next_record`]
    /// would return.
    pub(crate) fn validate_all(&mut self) -> std::result::Result<usize, Refusal> {
        if self.seen == 0 && self.position == HEADER_BYTES as u64 && self.header_count >= 2 {
            let (spans, tail_err, total_bytes) = self.index_frames_from_start();
            let workers = if spans.len() >= 2 && total_bytes >= PARALLEL_STORE_MIN_BYTES {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
                    .min(PARALLEL_VALIDATE_MAX_WORKERS)
                    .min(spans.len())
            } else {
                1
            };
            if workers > 1 {
                use std::sync::atomic::{AtomicUsize, Ordering};
                use std::sync::Mutex;

                let file = self.file.get_ref();
                let expected_page_tokens = self.expected.page_tokens;
                let spans_ref = spans.as_slice();
                let next = AtomicUsize::new(0);
                let lowest_err = AtomicUsize::new(spans.len());
                let first_refusal: Mutex<Option<(usize, Refusal)>> = Mutex::new(None);

                std::thread::scope(|scope| {
                    for _ in 0..workers {
                        let next_ref = &next;
                        let lowest_ref = &lowest_err;
                        let err_ref = &first_refusal;
                        scope.spawn(move || {
                            let mut scratch = vec![0u8; PREAD_SCRATCH_BYTES];
                            loop {
                                let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                                if idx >= spans_ref.len()
                                    || idx >= lowest_ref.load(Ordering::Acquire)
                                {
                                    break;
                                }
                                if let Err(refusal) = validate_frame_at(
                                    file,
                                    spans_ref[idx],
                                    expected_page_tokens,
                                    &mut scratch,
                                ) {
                                    lowest_ref.fetch_min(idx, Ordering::AcqRel);
                                    let mut guard = err_ref
                                        .lock()
                                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                                    if guard.is_none_or(|(best, _)| idx < best) {
                                        *guard = Some((idx, refusal));
                                    }
                                }
                            }
                        });
                    }
                });

                if let Some((_, refusal)) = *first_refusal
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                {
                    return Err(refusal);
                }
                if let Some(refusal) = tail_err {
                    return Err(refusal);
                }
                self.frame_index = Some(spans);
                self.seen = self.header_count;
                self.position = self.file_len;
                self.file
                    .seek(SeekFrom::Start(self.file_len))
                    .map_err(|_| Refusal::Io)?;
                return Ok(self.header_count as usize);
            }
        }

        let mut validated = 0usize;
        while let Some((len, digest)) = self.next_frame_header()? {
            let mut frame = FrameStream::new(&mut self.file, &mut self.position, len);
            let page_tokens = frame.u32()?;
            let layout_mismatch = page_tokens != self.expected.page_tokens;
            let token_count = frame.u32()? as usize;
            if page_tokens == 0
                || token_count == 0
                || token_count > MAX_RECORD_BYTES as usize / 4
                || !token_count.is_multiple_of(page_tokens as usize)
            {
                return Err(Refusal::Corrupt);
            }
            let pages = token_count.div_ceil(page_tokens as usize);
            if pages == 0 {
                return Err(Refusal::Corrupt);
            }
            frame.skip(token_count as u64 * 4)?;
            // render_style (4) + thinking (1) + domain_digest (32)
            let mut meta = [0u8; 37];
            frame.read_exact(&mut meta)?;
            let image_count = frame.u32()? as usize;
            if image_count > MAX_IMAGES {
                return Err(Refusal::Corrupt);
            }
            frame.skip(image_count as u64 * 36)?;
            let page_count = frame.u32()?;
            if (page_count as usize) < pages {
                return Err(Refusal::Corrupt);
            }
            let _last_used = frame.u64()?;
            let plane_count = frame.u32()? as usize;
            if plane_count == 0 || plane_count > MAX_PLANES {
                return Err(Refusal::Corrupt);
            }
            let mut plane_widths = Vec::with_capacity(plane_count);
            for _ in 0..plane_count {
                let width = frame.u64()?;
                if width == 0 {
                    return Err(Refusal::Corrupt);
                }
                let want = width.checked_mul(pages as u64).ok_or(Refusal::Corrupt)?;
                plane_widths.push(want);
            }
            for want in plane_widths {
                let plane_len = frame.u64()?;
                if plane_len > MAX_RECORD_BYTES || plane_len != want {
                    return Err(Refusal::Corrupt);
                }
                frame.skip(plane_len)?;
            }
            let row_len = frame.u64()?;
            if row_len > MAX_RECORD_BYTES || row_len != STATE_ROW_BYTES {
                return Err(Refusal::Corrupt);
            }
            frame.skip(row_len)?;
            if frame.remaining != 0 || frame.digest() != digest {
                return Err(Refusal::Corrupt);
            }
            // Check layout mismatch only after digest verification succeeds so
            // a corrupted frame retains `Refusal::Corrupt` precedence.
            if layout_mismatch {
                return Err(Refusal::LayoutMismatch);
            }
            self.seen = self.seen.saturating_add(1);
            validated += 1;
        }
        Ok(validated)
    }

    /// Stream every remaining record in exact file order to `on_record`.
    /// When [`Self::validate_all`] has indexed a multi-record store, prefetches
    /// and verifies upcoming records across a bounded worker pool via lock-free
    /// `pread` concurrently with `on_record` (e.g. GPU H2D uploads), keeping
    /// in-flight host memory bounded to [`PIPELINE_RESTORE_RAM_BUDGET`].
    pub(crate) fn for_each_record_pipelined<F>(
        &mut self,
        mut on_record: F,
    ) -> std::result::Result<(), Refusal>
    where
        F: FnMut(SessionRecord),
    {
        if self.seen == 0 && self.position == HEADER_BYTES as u64 {
            if let Some(spans) = self.frame_index.as_deref() {
                let total_bytes: u64 = spans.iter().fold(0u64, |acc, s| acc.saturating_add(s.len));
                if spans.len() >= 2 && total_bytes >= PARALLEL_STORE_MIN_BYTES {
                    let avg_bytes = (total_bytes / spans.len() as u64).max(1);
                    let window = ((PIPELINE_RESTORE_RAM_BUDGET / avg_bytes) as usize)
                        .clamp(2, 4)
                        .min(spans.len());
                    let workers = std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(1)
                        .min(window)
                        .min(4);
                    if workers >= 2 {
                        let file = self.file.get_ref();
                        let expected_page_tokens = self.expected.page_tokens;
                        let n = spans.len();

                        struct Ring {
                            slots: Vec<Option<std::result::Result<SessionRecord, Refusal>>>,
                            head: usize,
                            claimed: usize,
                            lowest_err: usize,
                            cancelled: bool,
                            live_workers: usize,
                        }
                        let shared = std::sync::Mutex::new(Ring {
                            slots: (0..window).map(|_| None).collect(),
                            head: 0,
                            claimed: 0,
                            lowest_err: usize::MAX,
                            cancelled: false,
                            live_workers: workers,
                        });
                        let can_produce = std::sync::Condvar::new();
                        let can_consume = std::sync::Condvar::new();

                        struct WorkerExit<'a> {
                            shared: &'a std::sync::Mutex<Ring>,
                            can_consume: &'a std::sync::Condvar,
                        }
                        impl Drop for WorkerExit<'_> {
                            fn drop(&mut self) {
                                let mut st = self
                                    .shared
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                st.live_workers = st.live_workers.saturating_sub(1);
                                if st.live_workers == 0 {
                                    self.can_consume.notify_all();
                                }
                            }
                        }

                        let mut consumed = 0usize;
                        let outcome: std::result::Result<(), Refusal> =
                            std::thread::scope(|scope| {
                                for _ in 0..workers {
                                    let shared_ref = &shared;
                                    let prod_cv = &can_produce;
                                    let cons_cv = &can_consume;
                                    scope.spawn(move || {
                                        let _exit = WorkerExit {
                                            shared: shared_ref,
                                            can_consume: cons_cv,
                                        };
                                        let mut scratch = vec![0u8; PREAD_SCRATCH_BYTES];
                                        loop {
                                            let pos = {
                                                let mut st = shared_ref.lock().unwrap_or_else(
                                                    std::sync::PoisonError::into_inner,
                                                );
                                                loop {
                                                    if st.cancelled
                                                        || st.claimed >= n
                                                        || st.claimed >= st.lowest_err
                                                    {
                                                        return;
                                                    }
                                                    if st.claimed - st.head < window {
                                                        let p = st.claimed;
                                                        st.claimed += 1;
                                                        break p;
                                                    }
                                                    st = prod_cv.wait(st).unwrap_or_else(
                                                        std::sync::PoisonError::into_inner,
                                                    );
                                                }
                                            };
                                            let res = read_record_at(
                                                file,
                                                spans[pos],
                                                expected_page_tokens,
                                                &mut scratch,
                                            );
                                            let mut st = shared_ref
                                                .lock()
                                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                                            if res.is_err() && pos < st.lowest_err {
                                                st.lowest_err = pos;
                                                prod_cv.notify_all();
                                            }
                                            st.slots[pos % window] = Some(res);
                                            if pos == st.head {
                                                cons_cv.notify_one();
                                            }
                                        }
                                    });
                                }

                                for pos in 0..n {
                                    let res = {
                                        let mut st = shared
                                            .lock()
                                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                                        loop {
                                            if let Some(val) = st.slots[pos % window].take() {
                                                st.head = pos + 1;
                                                can_produce.notify_one();
                                                break val;
                                            }
                                            if st.live_workers == 0 {
                                                break Err(Refusal::Io);
                                            }
                                            st = can_consume
                                                .wait(st)
                                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                                        }
                                    };
                                    match res {
                                        Ok(record) => {
                                            consumed += 1;
                                            on_record(record);
                                        }
                                        Err(refusal) => {
                                            let mut st = shared
                                                .lock()
                                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                                            st.cancelled = true;
                                            can_produce.notify_all();
                                            return Err(refusal);
                                        }
                                    }
                                }
                                Ok(())
                            });

                        self.seen = consumed as u32;
                        if consumed == n {
                            self.position = self.file_len;
                            let _ = self.file.seek(SeekFrom::Start(self.file_len));
                        }
                        return outcome;
                    }
                }
            }
        }
        while let Some(record) = self.next_record()? {
            on_record(record);
        }
        Ok(())
    }

    /// The next record, or `None` at the end. Streams directly into the final
    /// `SessionRecord` allocations while hashing with `Xxh3`, avoiding the
    /// intermediate whole-frame buffer and second payload copy.
    pub(crate) fn next_record(&mut self) -> std::result::Result<Option<SessionRecord>, Refusal> {
        let Some((len, digest)) = self.next_frame_header()? else {
            return Ok(None);
        };
        let mut frame = FrameStream::new(&mut self.file, &mut self.position, len);
        let page_tokens = frame.u32()?;
        let token_count = frame.u32()? as usize;
        if token_count > MAX_RECORD_BYTES as usize / 4 {
            return Err(Refusal::Corrupt);
        }
        let token_bytes = (token_count as u64)
            .checked_mul(4)
            .ok_or(Refusal::Corrupt)?;
        if token_bytes > frame.remaining {
            return Err(Refusal::Corrupt);
        }
        let mut tokens = Vec::with_capacity(token_count);
        let mut tok_buf = [0u8; 4096];
        let mut left = token_count;
        while left > 0 {
            let batch = left.min(1024);
            frame.read_exact(&mut tok_buf[..batch * 4])?;
            for chunk in tok_buf[..batch * 4].chunks_exact(4) {
                tokens.push(u32::from_le_bytes(chunk.try_into().expect("four bytes")));
            }
            left -= batch;
        }
        let render_style = frame.u32()?;
        let mut thinking_byte = [0u8; 1];
        frame.read_exact(&mut thinking_byte)?;
        let thinking = thinking_byte[0] != 0;
        let mut domain_digest = [0u8; 32];
        frame.read_exact(&mut domain_digest)?;
        let image_count = frame.u32()? as usize;
        if image_count > MAX_IMAGES || (image_count as u64) * 36 > frame.remaining {
            return Err(Refusal::Corrupt);
        }
        let mut images = Vec::with_capacity(image_count);
        let mut img_buf = [0u8; 36];
        for _ in 0..image_count {
            frame.read_exact(&mut img_buf)?;
            images.push(ImageRecord {
                start: u64::from_le_bytes(img_buf[0..8].try_into().expect("eight bytes")),
                len: u64::from_le_bytes(img_buf[8..16].try_into().expect("eight bytes")),
                patches: u32::from_le_bytes(img_buf[16..20].try_into().expect("four bytes")),
                digest: img_buf[20..36].try_into().expect("sixteen bytes"),
            });
        }
        let page_count = frame.u32()?;
        let last_used = frame.u64()?;
        let plane_count = frame.u32()? as usize;
        if plane_count > MAX_PLANES || (plane_count as u64) * 8 > frame.remaining {
            return Err(Refusal::Corrupt);
        }
        let mut plane_widths = Vec::with_capacity(plane_count);
        for _ in 0..plane_count {
            plane_widths.push(frame.u64()?);
        }
        let mut planes = Vec::with_capacity(plane_count.min(64));
        for _ in 0..plane_count {
            let plane_len = frame.u64()?;
            if plane_len > MAX_RECORD_BYTES || plane_len > frame.remaining {
                return Err(Refusal::Corrupt);
            }
            let plane_len = usize::try_from(plane_len).map_err(|_| Refusal::Corrupt)?;
            let mut bytes = vec![0u8; plane_len];
            frame.read_exact(&mut bytes)?;
            planes.push(bytes);
        }
        let row_len = frame.u64()?;
        if row_len > MAX_RECORD_BYTES || row_len > frame.remaining {
            return Err(Refusal::Corrupt);
        }
        let row_len = usize::try_from(row_len).map_err(|_| Refusal::Corrupt)?;
        let mut row = vec![0u8; row_len];
        frame.read_exact(&mut row)?;
        if frame.remaining != 0 || frame.digest() != digest {
            return Err(Refusal::Corrupt);
        }
        let record = SessionRecord {
            tokens,
            page_tokens,
            render_style,
            thinking,
            images,
            page_count,
            last_used,
            domain_digest,
            plane_widths,
            planes,
            row,
        };
        record.validate().map_err(|_| Refusal::Corrupt)?;
        if record.page_tokens != self.expected.page_tokens {
            return Err(Refusal::LayoutMismatch);
        }
        self.seen = self.seen.saturating_add(1);
        Ok(Some(record))
    }
}

/// Bounded streaming frame reader that feeds every consumed byte to `Xxh3`
/// without buffering the whole frame in RAM.
struct FrameStream<'a> {
    file: &'a mut BufReader<File>,
    position: &'a mut u64,
    hasher: Xxh3,
    remaining: u64,
}

impl<'a> FrameStream<'a> {
    fn new(file: &'a mut BufReader<File>, position: &'a mut u64, remaining: u64) -> Self {
        Self {
            file,
            position,
            hasher: Xxh3::new(),
            remaining,
        }
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> std::result::Result<(), Refusal> {
        let len = buf.len() as u64;
        if len > self.remaining {
            return Err(Refusal::Corrupt);
        }
        self.file.read_exact(buf).map_err(|_| Refusal::Corrupt)?;
        self.hasher.update(buf);
        *self.position = self.position.saturating_add(len);
        self.remaining -= len;
        Ok(())
    }

    fn u32(&mut self) -> std::result::Result<u32, Refusal> {
        let mut buf = [0u8; 4];
        self.read_exact(&mut buf)?;
        Ok(u32::from_le_bytes(buf))
    }

    fn u64(&mut self) -> std::result::Result<u64, Refusal> {
        let mut buf = [0u8; 8];
        self.read_exact(&mut buf)?;
        Ok(u64::from_le_bytes(buf))
    }

    fn skip(&mut self, mut n: u64) -> std::result::Result<(), Refusal> {
        if n > self.remaining {
            return Err(Refusal::Corrupt);
        }
        while n > 0 {
            let buf = self.file.fill_buf().map_err(|_| Refusal::Corrupt)?;
            if buf.is_empty() {
                return Err(Refusal::Corrupt);
            }
            let take = (n as usize).min(buf.len());
            self.hasher.update(&buf[..take]);
            self.file.consume(take);
            let take_u64 = take as u64;
            *self.position = self.position.saturating_add(take_u64);
            self.remaining -= take_u64;
            n -= take_u64;
        }
        Ok(())
    }

    fn digest(&self) -> [u8; DIGEST_BYTES] {
        self.hasher.digest128().to_le_bytes()
    }
}

/// Lock-free positioned (`pread`) frame reader backed by a caller-owned scratch
/// buffer, feeding every consumed byte to `Xxh3`. Small header reads serve from
/// the scratch buffer; large plane/row reads `pread` directly into the caller's
/// destination slice with no second copy.
struct PreadFrame<'a> {
    file: &'a File,
    file_pos: u64,
    remaining: u64,
    hasher: Xxh3,
    buf: &'a mut [u8],
    buf_pos: usize,
    buf_len: usize,
}

impl<'a> PreadFrame<'a> {
    fn new(file: &'a File, offset: u64, remaining: u64, buf: &'a mut [u8]) -> Self {
        Self {
            file,
            file_pos: offset,
            remaining,
            hasher: Xxh3::new(),
            buf,
            buf_pos: 0,
            buf_len: 0,
        }
    }

    fn read_exact(&mut self, mut dst: &mut [u8]) -> std::result::Result<(), Refusal> {
        let len = dst.len() as u64;
        if len > self.remaining {
            return Err(Refusal::Corrupt);
        }
        let avail = self.buf_len - self.buf_pos;
        if avail > 0 {
            let take = avail.min(dst.len());
            let src = &self.buf[self.buf_pos..self.buf_pos + take];
            dst[..take].copy_from_slice(src);
            self.hasher.update(src);
            self.buf_pos += take;
            self.remaining -= take as u64;
            dst = &mut dst[take..];
            if dst.is_empty() {
                return Ok(());
            }
        }
        if dst.len() >= self.buf.len() {
            self.file
                .read_exact_at(dst, self.file_pos)
                .map_err(|_| Refusal::Corrupt)?;
            self.hasher.update(dst);
            let n = dst.len() as u64;
            self.file_pos = self.file_pos.saturating_add(n);
            self.remaining -= n;
            return Ok(());
        }
        let refill = (self.buf.len() as u64).min(self.remaining) as usize;
        self.file
            .read_exact_at(&mut self.buf[..refill], self.file_pos)
            .map_err(|_| Refusal::Corrupt)?;
        self.file_pos = self.file_pos.saturating_add(refill as u64);
        self.buf_pos = 0;
        self.buf_len = refill;
        let take = dst.len();
        let src = &self.buf[..take];
        dst.copy_from_slice(src);
        self.hasher.update(src);
        self.buf_pos = take;
        self.remaining -= take as u64;
        Ok(())
    }

    fn u32(&mut self) -> std::result::Result<u32, Refusal> {
        let mut buf = [0u8; 4];
        self.read_exact(&mut buf)?;
        Ok(u32::from_le_bytes(buf))
    }

    fn u64(&mut self) -> std::result::Result<u64, Refusal> {
        let mut buf = [0u8; 8];
        self.read_exact(&mut buf)?;
        Ok(u64::from_le_bytes(buf))
    }

    fn skip(&mut self, mut n: u64) -> std::result::Result<(), Refusal> {
        if n > self.remaining {
            return Err(Refusal::Corrupt);
        }
        let avail = self.buf_len - self.buf_pos;
        if avail > 0 {
            let take = (n as usize).min(avail);
            self.hasher
                .update(&self.buf[self.buf_pos..self.buf_pos + take]);
            self.buf_pos += take;
            let take_u64 = take as u64;
            self.remaining -= take_u64;
            n -= take_u64;
        }
        while n > 0 {
            let chunk = (self.buf.len() as u64).min(n) as usize;
            self.file
                .read_exact_at(&mut self.buf[..chunk], self.file_pos)
                .map_err(|_| Refusal::Corrupt)?;
            self.hasher.update(&self.buf[..chunk]);
            let chunk_u64 = chunk as u64;
            self.file_pos = self.file_pos.saturating_add(chunk_u64);
            self.remaining -= chunk_u64;
            n -= chunk_u64;
        }
        Ok(())
    }

    fn digest(&self) -> [u8; DIGEST_BYTES] {
        self.hasher.digest128().to_le_bytes()
    }
}

fn validate_frame_at(
    file: &File,
    span: FrameSpan,
    expected_page_tokens: u32,
    scratch: &mut [u8],
) -> std::result::Result<(), Refusal> {
    let mut frame = PreadFrame::new(file, span.data_offset, span.len, scratch);
    let page_tokens = frame.u32()?;
    let layout_mismatch = page_tokens != expected_page_tokens;
    let token_count = frame.u32()? as usize;
    if page_tokens == 0
        || token_count == 0
        || token_count > MAX_RECORD_BYTES as usize / 4
        || !token_count.is_multiple_of(page_tokens as usize)
    {
        return Err(Refusal::Corrupt);
    }
    let pages = token_count.div_ceil(page_tokens as usize);
    if pages == 0 {
        return Err(Refusal::Corrupt);
    }
    frame.skip(token_count as u64 * 4)?;
    let mut meta = [0u8; 37];
    frame.read_exact(&mut meta)?;
    let image_count = frame.u32()? as usize;
    if image_count > MAX_IMAGES {
        return Err(Refusal::Corrupt);
    }
    frame.skip(image_count as u64 * 36)?;
    let page_count = frame.u32()?;
    if (page_count as usize) < pages {
        return Err(Refusal::Corrupt);
    }
    let _last_used = frame.u64()?;
    let plane_count = frame.u32()? as usize;
    if plane_count == 0 || plane_count > MAX_PLANES {
        return Err(Refusal::Corrupt);
    }
    let mut plane_widths = Vec::with_capacity(plane_count);
    for _ in 0..plane_count {
        let width = frame.u64()?;
        if width == 0 {
            return Err(Refusal::Corrupt);
        }
        let want = width.checked_mul(pages as u64).ok_or(Refusal::Corrupt)?;
        plane_widths.push(want);
    }
    for want in plane_widths {
        let plane_len = frame.u64()?;
        if plane_len > MAX_RECORD_BYTES || plane_len != want {
            return Err(Refusal::Corrupt);
        }
        frame.skip(plane_len)?;
    }
    let row_len = frame.u64()?;
    if row_len > MAX_RECORD_BYTES || row_len != STATE_ROW_BYTES {
        return Err(Refusal::Corrupt);
    }
    frame.skip(row_len)?;
    if frame.remaining != 0 || frame.digest() != span.digest {
        return Err(Refusal::Corrupt);
    }
    if layout_mismatch {
        return Err(Refusal::LayoutMismatch);
    }
    Ok(())
}

fn read_record_at(
    file: &File,
    span: FrameSpan,
    expected_page_tokens: u32,
    scratch: &mut [u8],
) -> std::result::Result<SessionRecord, Refusal> {
    let mut frame = PreadFrame::new(file, span.data_offset, span.len, scratch);
    let page_tokens = frame.u32()?;
    let token_count = frame.u32()? as usize;
    if token_count > MAX_RECORD_BYTES as usize / 4 {
        return Err(Refusal::Corrupt);
    }
    let token_bytes = (token_count as u64)
        .checked_mul(4)
        .ok_or(Refusal::Corrupt)?;
    if token_bytes > frame.remaining {
        return Err(Refusal::Corrupt);
    }
    let mut tokens = Vec::with_capacity(token_count);
    let mut tok_buf = [0u8; 4096];
    let mut left = token_count;
    while left > 0 {
        let batch = left.min(1024);
        frame.read_exact(&mut tok_buf[..batch * 4])?;
        for chunk in tok_buf[..batch * 4].chunks_exact(4) {
            tokens.push(u32::from_le_bytes(chunk.try_into().expect("four bytes")));
        }
        left -= batch;
    }
    let render_style = frame.u32()?;
    let mut thinking_byte = [0u8; 1];
    frame.read_exact(&mut thinking_byte)?;
    let thinking = thinking_byte[0] != 0;
    let mut domain_digest = [0u8; 32];
    frame.read_exact(&mut domain_digest)?;
    let image_count = frame.u32()? as usize;
    if image_count > MAX_IMAGES || (image_count as u64) * 36 > frame.remaining {
        return Err(Refusal::Corrupt);
    }
    let mut images = Vec::with_capacity(image_count);
    let mut img_buf = [0u8; 36];
    for _ in 0..image_count {
        frame.read_exact(&mut img_buf)?;
        images.push(ImageRecord {
            start: u64::from_le_bytes(img_buf[0..8].try_into().expect("eight bytes")),
            len: u64::from_le_bytes(img_buf[8..16].try_into().expect("eight bytes")),
            patches: u32::from_le_bytes(img_buf[16..20].try_into().expect("four bytes")),
            digest: img_buf[20..36].try_into().expect("sixteen bytes"),
        });
    }
    let page_count = frame.u32()?;
    let last_used = frame.u64()?;
    let plane_count = frame.u32()? as usize;
    if plane_count > MAX_PLANES || (plane_count as u64) * 8 > frame.remaining {
        return Err(Refusal::Corrupt);
    }
    let mut plane_widths = Vec::with_capacity(plane_count);
    for _ in 0..plane_count {
        plane_widths.push(frame.u64()?);
    }
    let mut planes = Vec::with_capacity(plane_count.min(64));
    for _ in 0..plane_count {
        let plane_len = frame.u64()?;
        if plane_len > MAX_RECORD_BYTES || plane_len > frame.remaining {
            return Err(Refusal::Corrupt);
        }
        let plane_len = usize::try_from(plane_len).map_err(|_| Refusal::Corrupt)?;
        let mut bytes = vec![0u8; plane_len];
        frame.read_exact(&mut bytes)?;
        planes.push(bytes);
    }
    let row_len = frame.u64()?;
    if row_len > MAX_RECORD_BYTES || row_len > frame.remaining {
        return Err(Refusal::Corrupt);
    }
    let row_len = usize::try_from(row_len).map_err(|_| Refusal::Corrupt)?;
    let mut row = vec![0u8; row_len];
    frame.read_exact(&mut row)?;
    if frame.remaining != 0 || frame.digest() != span.digest {
        return Err(Refusal::Corrupt);
    }
    let record = SessionRecord {
        tokens,
        page_tokens,
        render_style,
        thinking,
        images,
        page_count,
        last_used,
        domain_digest,
        plane_widths,
        planes,
        row,
    };
    record.validate().map_err(|_| Refusal::Corrupt)?;
    if record.page_tokens != expected_page_tokens {
        return Err(Refusal::LayoutMismatch);
    }
    Ok(record)
}

fn write_u32(out: &mut impl Write, value: u32) -> std::io::Result<()> {
    out.write_all(&value.to_le_bytes())
}

/// A bounds-checked little-endian reader.
#[cfg(test)]
struct ByteReader<'a> {
    bytes: &'a [u8],
}

#[cfg(test)]
impl<'a> ByteReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes }
    }

    fn remaining(&self) -> &'a [u8] {
        self.bytes
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        if self.bytes.len() < len {
            anyhow::bail!(
                "record needs {len} more byte(s), only {} remain",
                self.bytes.len()
            );
        }
        let (head, tail) = self.bytes.split_at(len);
        self.bytes = tail;
        Ok(head)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("four bytes"),
        ))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("eight bytes"),
        ))
    }

    fn array16(&mut self) -> Result<[u8; 16]> {
        Ok(self.take(16)?.try_into().expect("sixteen bytes"))
    }

    fn array32(&mut self) -> Result<[u8; 32]> {
        Ok(self.take(32)?.try_into().expect("32 bytes"))
    }

    fn u32_vec(&mut self, len: usize) -> Result<Vec<u32>> {
        if len > MAX_RECORD_BYTES as usize / 4 {
            anyhow::bail!("record token count {len} is past the sanity bound");
        }
        let mut out = Vec::with_capacity(len.min(1 << 20));
        for _ in 0..len {
            out.push(self.u32()?);
        }
        Ok(out)
    }

    fn bytes(&mut self, len: u64) -> Result<Vec<u8>> {
        if len > MAX_RECORD_BYTES {
            anyhow::bail!("record payload length {len} is past the sanity bound");
        }
        let len = usize::try_from(len).context("record payload length does not fit usize")?;
        Ok(self.take(len)?.to_vec())
    }
}

#[cfg(test)]
#[rustfmt::skip]
mod tests;
