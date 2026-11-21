//! A cache-preserving restart: park resident idle sessions on SIGINT, restore
//! them on the next boot of the same package and binary.
//!
//! This is the first slice / It stores one record per
//! resident idle session in a single file under the operator's cache directory:
//!
//! ```text
//! header (256 B) magic, version, content id + kind, package domain,
//!                 binary digest, layout digest, page/row geometry, rank/world
//! record* u64 length, xxh3-128 of the encoded record, encoded record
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
//! the stop path's long pole chose the same family for the
//! payload). The identity digests (package domain, binary, layout) stay
//! SHA-256 because they are computed once.
//!
//! The module is pure host code. The device is behind [`ParkIo`], so the record
//! round trip, the identity refusals and the size bound run on the CPU. The
//! serving module implements [`ParkIo`] with synchronous D2H/H2D copies.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use sha2::{Digest, Sha256};
use xxhash_rust::xxh3::{xxh3_128, Xxh3};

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

/// The dense decode state-row stride (`STATE_ROW_STRIDE`). The store is enabled
/// only when the mapped `state_pool.shape[1]` equals this value; see
/// [`store_row_bytes`].
pub(crate) const STATE_ROW_BYTES: u64 = 0x2e7200;

/// Default store bound: 6 GiB. The ticket's 36 x 164.5k deployment is
/// 36 x (1,286 pages x 113,920 B + 3,043,840 B) = 5,383,618,560 B, so the
/// default leaves ~16 % headroom without asking the operator for a number.
pub(crate) const DEFAULT_LIMIT_BYTES: u64 = 6 * 1024 * 1024 * 1024;

/// The park stops starting I/O this long before the SIGINT watchdog fires.
/// The margin pays for the last chunk in flight, one record's `sync_data` and
/// the final `sync_all`/rename. It is sized for this slice's record
/// (5,383,618,560 B / 36 = 149,544,960 B payload, 150,203,617 B framed): at the
/// 607 MB/s device measured on this cell that is 0.25 s, and at the target NVMe
///  it is 0.035 s. A record larger than the margin covers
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
}

/// Whether the ids name one ascending run. A run can be copied with one device
/// operation; a fragmented list falls back to the page loop.
fn is_contiguous(ids: &[u32]) -> bool {
    ids.windows(2)
        .all(|pair| pair[1] == pair[0].saturating_add(1))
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
        for token in &self.tokens {
            write_u32(out, *token)?;
        }
        write_u32(out, self.render_style)?;
        out.write_all(&[u8::from(self.thinking)])?;
        out.write_all(&self.domain_digest)?;
        write_u32(out, u32::try_from(self.images.len())?)?;
        for image in &self.images {
            out.write_all(&image.start.to_le_bytes())?;
            out.write_all(&image.len.to_le_bytes())?;
            write_u32(out, image.patches)?;
            out.write_all(&image.digest)?;
        }
        write_u32(out, self.page_count)?;
        out.write_all(&self.last_used.to_le_bytes())?;
        write_u32(out, u32::try_from(self.plane_widths.len())?)?;
        for width in &self.plane_widths {
            out.write_all(&width.to_le_bytes())?;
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
    let mut planes = Vec::with_capacity(plane_widths.len());
    for (plane, width) in plane_widths.iter().copied().enumerate() {
        let width = usize::try_from(width).context("plane page width does not fit usize")?;
        let mut bytes = vec![0u8; width.checked_mul(pages).context("plane length overflows")?];
        if is_contiguous(&spec.page_ids) {
            io.read_plane_run(plane, spec.page_ids[0], width, &mut bytes)?;
        } else {
            for (index, page) in spec.page_ids.iter().copied().enumerate() {
                let at = index * width;
                io.read_plane_page(plane, page, &mut bytes[at..at + width])?;
            }
        }
        planes.push(bytes);
    }
    let mut row = vec![0u8; usize::try_from(STATE_ROW_BYTES)?];
    io.read_state_row(row_slot, &mut row)?;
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
    for (plane, width) in record.plane_widths.iter().copied().enumerate() {
        let width = usize::try_from(width).context("plane page width does not fit usize")?;
        let bytes = &record.planes[plane];
        if is_contiguous(page_ids) {
            io.write_plane_run(plane, page_ids[0], width, bytes)?;
        } else {
            for (index, page) in page_ids.iter().copied().enumerate() {
                let at = index * width;
                io.write_plane_page(plane, page, &bytes[at..at + width])?;
            }
        }
    }
    io.write_state_row(row_slot, &record.row)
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

struct WriterInner {
    file: File,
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
        // The frame is written through a one-megabyte buffer: the metadata
        // (token ids are 4 B each) must not turn into 160,000 syscalls per
        // record. The hash still sees every byte.
        let start = inner.file.stream_position()?;
        let mut buffered = std::io::BufWriter::with_capacity(1 << 20, &mut inner.file);
        buffered.write_all(&len.to_le_bytes())?;
        buffered.write_all(&[0u8; DIGEST_BYTES])?;
        let mut deadline_hit = false;
        let (outcome, digest, written) = {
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
            (
                outcome,
                framed_writer.hasher.digest128(),
                framed_writer.written,
            )
        };
        // Check the cutoff once more before the buffer flush. The chunk writer
        // has already checked every chunk it emitted, but the buffered tail
        // (metadata, at most one buffer) has not been written yet. If the
        // cutoff passed, discard that tail with `into_parts` instead of
        // flushing it: nothing this record wrote survives the truncate.
        if !deadline_hit && at_or_past(inner.stop_at, std::time::Instant::now()) {
            deadline_hit = true;
        }
        if deadline_hit {
            // The record is abandoned. Drop the buffered bytes without writing
            // them, then truncate the partial frame so the file ends at the
            // last complete record; the caller publishes those.
            let (_, pending) = buffered.into_parts();
            drop(pending);
            truncate_record(inner, start)?;
            return Err(anyhow::Error::new(DeadlineReached));
        }
        buffered.flush()?;
        drop(buffered);
        if let Err(error) = outcome {
            // A partially written frame must not make the next record start
            // mid-frame. Discard it and leave the writer as it was; the caller
            // still decides whether to publish or drop the store.
            truncate_record(inner, start)?;
            return Err(error);
        }
        if written != len {
            truncate_record(inner, start)?;
            anyhow::bail!("record frame length {len} disagrees with the {written} encoded byte(s)");
        }
        // The digest covers the encoded bytes; patch it into the reserved slot.
        // A failure here leaves a temp file the caller drops, never a store.
        inner.file.seek(SeekFrom::Start(start + 8))?;
        inner.file.write_all(&digest.to_le_bytes())?;
        inner
            .file
            .seek(SeekFrom::Start(start + FRAME_OVERHEAD + len))?;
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
        if at_or_past(self.stop_at, std::time::Instant::now()) {
            return true;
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

/// Truncate a record's partial frame so the temp file ends at the previous
/// complete record.
fn truncate_record(inner: &mut WriterInner, start: u64) -> Result<()> {
    inner.file.set_len(start)?;
    inner.file.seek(SeekFrom::Start(start))?;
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
    file: File,
    expected: StoreIdentity,
    header_count: u32,
    seen: u32,
    file_len: u64,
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
            file,
            expected,
            header_count: header.record_count,
            seen: 0,
            file_len,
        }))
    }

    /// Seek back to the first record and forget the count. The boot uses one
    /// validating pass before it admits anything, so a corrupt later frame
    /// cannot leave earlier records resident.
    pub(crate) fn rewind(&mut self) -> std::result::Result<(), Refusal> {
        self.file
            .seek(SeekFrom::Start(HEADER_BYTES as u64))
            .map_err(|_| Refusal::Io)?;
        self.seen = 0;
        Ok(())
    }

    /// The next record, or `None` at the end. Every record is fully validated;
    /// a truncated frame, a digest mismatch or a decode failure refuses the
    /// whole store.
    pub(crate) fn next_record(&mut self) -> std::result::Result<Option<SessionRecord>, Refusal> {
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
        // Bound the allocation by the bytes actually left in the file. A
        // forged length in a 32-byte frame must not ask for 2 GiB.
        let position = self.file.stream_position().map_err(|_| Refusal::Io)?;
        if len > self.file_len.saturating_sub(position) {
            return Err(Refusal::Corrupt);
        }
        let mut encoded = vec![0u8; usize::try_from(len).map_err(|_| Refusal::Corrupt)?];
        if self.file.read_exact(&mut encoded).is_err() {
            return Err(Refusal::Corrupt);
        }
        if xxh3_128(&encoded).to_le_bytes() != digest {
            return Err(Refusal::Corrupt);
        }
        let record = SessionRecord::decode(&encoded).map_err(|_| Refusal::Corrupt)?;
        if record.page_tokens != self.expected.page_tokens {
            return Err(Refusal::LayoutMismatch);
        }
        self.seen = self.seen.saturating_add(1);
        Ok(Some(record))
    }
}

fn write_u32(out: &mut impl Write, value: u32) -> std::io::Result<()> {
    out.write_all(&value.to_le_bytes())
}

/// A bounds-checked little-endian reader.
struct ByteReader<'a> {
    bytes: &'a [u8],
}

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
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU64, Ordering};

    const PAGE_TOKENS: u32 = 128;
    const TOKENS: usize = 256;
    const WIDTHS: [u64; 2] = [32, 16];

    /// An in-memory device: plane pages and state rows keyed by placement.
    #[derive(Default)]
    struct FakeIo {
        pages: std::sync::Mutex<BTreeMap<(usize, u32), Vec<u8>>>,
        rows: std::sync::Mutex<BTreeMap<i64, Vec<u8>>>,
    }

    impl FakeIo {
        fn fill(&self, page_ids: &[u32], row_slot: i64) {
            for (plane, width) in WIDTHS.iter().copied().enumerate() {
                for (index, page) in page_ids.iter().copied().enumerate() {
                    let byte = (plane as u8 + 1) * 10 + index as u8;
                    self.pages
                        .lock()
                        .unwrap()
                        .insert((plane, page), vec![byte; width as usize]);
                }
            }
            self.rows
                .lock()
                .unwrap()
                .insert(row_slot, vec![0x5a; STATE_ROW_BYTES as usize]);
        }
    }

    impl ParkIo for FakeIo {
        fn read_plane_page(&self, plane: usize, page: u32, out: &mut [u8]) -> Result<()> {
            let pages = self.pages.lock().unwrap();
            let bytes = pages
                .get(&(plane, page))
                .ok_or_else(|| anyhow::anyhow!("missing plane {plane} page {page}"))?;
            out.copy_from_slice(bytes);
            Ok(())
        }

        fn write_plane_page(&self, plane: usize, page: u32, src: &[u8]) -> Result<()> {
            self.pages
                .lock()
                .unwrap()
                .insert((plane, page), src.to_vec());
            Ok(())
        }

        fn read_state_row(&self, slot: i64, out: &mut [u8]) -> Result<()> {
            let rows = self.rows.lock().unwrap();
            let bytes = rows
                .get(&slot)
                .ok_or_else(|| anyhow::anyhow!("missing state row {slot}"))?;
            out.copy_from_slice(bytes);
            Ok(())
        }

        fn write_state_row(&self, slot: i64, src: &[u8]) -> Result<()> {
            self.rows.lock().unwrap().insert(slot, src.to_vec());
            Ok(())
        }
    }

    fn spec() -> SessionSpec {
        SessionSpec {
            tokens: (0..TOKENS as u32).collect(),
            page_tokens: PAGE_TOKENS,
            render_style: 3,
            thinking: true,
            images: vec![ImageRecord {
                start: 4,
                len: 16,
                patches: 64,
                digest: [7; 16],
            }],
            page_count: 4,
            last_used: 99,
            domain_digest: [0x33; 32],
            page_ids: vec![7, 3],
        }
    }

    fn record() -> SessionRecord {
        let io = FakeIo::default();
        io.fill(&[7, 3], 11);
        capture(&io, &spec(), &WIDTHS, 11).expect("capture")
    }

    fn identity(seed: u8) -> StoreIdentity {
        StoreIdentity {
            content_id: [seed; 32],
            content_kind: 1,
            package_domain: [seed.wrapping_add(1); 32],
            binary_digest: [seed.wrapping_add(2); 32],
            layout_digest: [seed.wrapping_add(3); 32],
            page_tokens: PAGE_TOKENS,
            state_row_bytes: STATE_ROW_BYTES as u32,
            rank: 0,
            world: 1,
        }
    }

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "ember-warm-restart-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&path).expect("temp dir");
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn a_parked_record_round_trips_through_every_placement() {
        let record = record();
        let encoded = record.encode().expect("encode");
        let decoded = SessionRecord::decode(&encoded).expect("decode");
        assert_eq!(decoded, record);
        assert_eq!(decoded.tokens, (0..TOKENS as u32).collect::<Vec<_>>());
        assert_eq!(decoded.pages(), 2);

        // A restore into different physical ids and a different state row must
        // reproduce the exact plane bytes and row.
        let target = FakeIo::default();
        write_to(&target, &decoded, &[12, 4], 5).expect("restore");
        for (plane, width) in WIDTHS.iter().copied().enumerate() {
            for (index, page) in [12u32, 4].into_iter().enumerate() {
                let got = target
                    .pages
                    .lock()
                    .unwrap()
                    .get(&(plane, page))
                    .cloned()
                    .expect("restored page");
                let source = decoded.planes[plane]
                    [index * width as usize..(index + 1) * width as usize]
                    .to_vec();
                assert_eq!(got, source, "plane {plane} page {page}");
            }
        }
        assert_eq!(
            target.rows.lock().unwrap().get(&5).cloned().expect("row"),
            decoded.row
        );

        // One flipped byte in the framed file is refused by the record digest,
        // never decoded into a partial restore.
        let dir = TempDir::new();
        let mut writer =
            StoreWriter::create(&dir.0, identity(5), 1 << 30).expect("corrupt-store writer");
        writer.write(&record).expect("corrupt-store write");
        writer.finish().expect("corrupt-store finish");
        let path = dir.0.join(FILE_NAME);
        let mut bytes = std::fs::read(&path).expect("read store");
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        std::fs::write(&path, bytes).expect("write corrupt store");
        let mut reader = StoreReader::open(&dir.0, identity(5))
            .expect("open corrupt store")
            .expect("store exists");
        assert_eq!(
            reader
                .next_record()
                .expect_err("corrupt record must refuse"),
            Refusal::Corrupt
        );
    }

    #[test]
    fn a_store_refuses_another_package_or_binary() {
        let dir = TempDir::new();
        let writer_identity = identity(7);
        let mut writer = StoreWriter::create(&dir.0, writer_identity, 1 << 30).expect("writer");
        writer.write(&record()).expect("write");
        let report = writer.finish().expect("finish");
        assert_eq!(report.records, 1);

        let reader = StoreReader::open(&dir.0, writer_identity).expect("same identity");
        let mut reader = reader.expect("store exists");
        assert!(reader.next_record().expect("record").is_some());
        assert!(reader.next_record().expect("end").is_none());

        let mut other_package = writer_identity;
        other_package.content_id[0] ^= 1;
        assert_eq!(
            StoreReader::open(&dir.0, other_package).expect_err("package refusal"),
            Refusal::PackageMismatch
        );

        let mut other_binary = writer_identity;
        other_binary.binary_digest[0] ^= 1;
        assert_eq!(
            StoreReader::open(&dir.0, other_binary).expect_err("binary refusal"),
            Refusal::BinaryMismatch
        );

        let mut other_layout = writer_identity;
        other_layout.layout_digest[0] ^= 1;
        assert_eq!(
            StoreReader::open(&dir.0, other_layout).expect_err("layout refusal"),
            Refusal::LayoutMismatch
        );
    }

    #[test]
    fn a_forged_frame_length_is_refused_without_reading_past_the_file() {
        let dir = TempDir::new();
        let mut writer = StoreWriter::create(&dir.0, identity(11), 1 << 30).expect("writer");
        writer.write(&record()).expect("write");
        writer.finish().expect("finish");
        let path = dir.0.join(FILE_NAME);
        let mut bytes = std::fs::read(&path).expect("read store");
        // Claim a second record in the header, then append eight length bytes
        // and a zero digest: the length is far larger than the file remainder.
        bytes[172..176].copy_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&(64u64 << 20).to_le_bytes());
        bytes.extend_from_slice(&[0u8; DIGEST_BYTES]);
        std::fs::write(&path, bytes).expect("write forged store");
        let mut reader = StoreReader::open(&dir.0, identity(11))
            .expect("open forged store")
            .expect("store exists");
        assert!(reader.next_record().expect("first").is_some());
        assert_eq!(
            reader.next_record().expect_err("forged length must refuse"),
            Refusal::Corrupt
        );
    }

    #[test]
    fn the_store_bound_never_writes_past_its_limit() {
        let dir = TempDir::new();
        let sample = record();
        let one = sample.encoded_len() + FRAME_OVERHEAD;
        let mut writer = StoreWriter::create(&dir.0, identity(9), one * 2).expect("writer");
        writer.write(&sample).expect("first record");
        writer.write(&sample).expect("second record");
        assert!(writer.write(&sample).is_err(), "third record must refuse");
        drop(writer);

        // Dropping an unfininished writer leaves no visible store.
        assert!(StoreReader::open(&dir.0, identity(9))
            .expect("open")
            .is_none());

        let mut writer = StoreWriter::create(&dir.0, identity(9), one * 2).expect("writer");
        writer.write(&sample).expect("first record");
        writer.write(&sample).expect("second record");
        let report = writer.finish().expect("finish");
        assert_eq!(report.records, 2);
        assert!(report.bytes <= one * 2);

        let mut reader = StoreReader::open(&dir.0, identity(9))
            .expect("open")
            .expect("store");
        assert!(reader.next_record().expect("one").is_some());
        assert!(reader.next_record().expect("two").is_some());
        assert!(reader.next_record().expect("end").is_none());
    }

    #[test]
    fn the_park_cutoff_is_the_watchdog_deadline_minus_the_margin() {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let cutoff = park_cutoff(Some(deadline)).expect("cutoff");
        assert_eq!(deadline - cutoff, PARK_MARGIN);
        assert_eq!(park_cutoff(None), None);

        // The predicate is inclusive and is the one the writer and the park
        // loop both use; a fixed clock pins it without a stop.
        let base = std::time::Instant::now();
        assert!(!at_or_past(None, base));
        assert!(!at_or_past(
            Some(base),
            base - std::time::Duration::from_millis(1)
        ));
        assert!(at_or_past(Some(base), base));
        assert!(at_or_past(
            Some(base),
            base + std::time::Duration::from_millis(1)
        ));
    }

    #[test]
    fn a_writer_past_its_cutoff_starts_no_record() {
        let dir = TempDir::new();
        let sample = record();
        let past = std::time::Instant::now() - std::time::Duration::from_secs(1);
        let mut writer = StoreWriter::create(&dir.0, identity(17), 1 << 30)
            .expect("writer")
            .with_stop_at(Some(past));
        let error = writer
            .write(&sample)
            .expect_err("a record past the cutoff must be refused");
        assert!(
            error.downcast_ref::<DeadlineReached>().is_some(),
            "expected DeadlineReached, got {error:#}"
        );
        // The refused record wrote nothing, so there is nothing to publish.
        let error = writer
            .finish()
            .expect_err("a park that wrote no record must refuse to publish");
        assert!(error.downcast_ref::<NothingParked>().is_some());
        assert!(StoreReader::open(&dir.0, identity(17))
            .expect("open")
            .is_none());
    }

    #[test]
    fn a_record_that_reaches_the_cutoff_before_its_sync_is_truncated() {
        let dir = TempDir::new();
        let sample = record();
        let mut writer = StoreWriter::create(&dir.0, identity(21), 1 << 30).expect("writer");
        writer.write(&sample).expect("first record");
        // The seam crosses the cutoff after the frame is encoded: the record
        // must be discarded before `sync_data`, not flushed and published.
        let mut writer = writer.expire_before_sync();
        let error = writer
            .write(&sample)
            .expect_err("the cutoff must discard the second record");
        assert!(
            error.downcast_ref::<DeadlineReached>().is_some(),
            "expected DeadlineReached, got {error:#}"
        );
        let report = writer.finish().expect("finish");
        assert_eq!(report.records, 1);
        assert_eq!(report.bytes, sample.encoded_len() + FRAME_OVERHEAD);

        let mut reader = StoreReader::open(&dir.0, identity(21))
            .expect("open")
            .expect("store");
        assert_eq!(
            reader.next_record().expect("first").expect("record"),
            sample
        );
        assert!(reader.next_record().expect("end").is_none());
    }

    #[test]
    fn a_reused_temp_is_tightened_to_0600() {
        use std::os::unix::fs::PermissionsExt;
        let dir = TempDir::new();
        let temp = dir.0.join(TEMP_NAME);
        std::fs::write(&temp, b"stale").expect("stale temp");
        std::fs::set_permissions(&temp, std::fs::Permissions::from_mode(0o644))
            .expect("chmod the stale temp");
        let sample = record();
        let mut writer = StoreWriter::create(&dir.0, identity(23), 1 << 30).expect("writer");
        writer.write(&sample).expect("write");
        writer.finish().expect("finish");
        let mode = std::fs::metadata(dir.0.join(FILE_NAME))
            .expect("metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(
            mode, 0o600,
            "a reused temp must be tightened before the rename"
        );
    }

    #[test]
    fn a_record_aborted_at_the_cutoff_is_truncated_and_not_published() {
        let dir = TempDir::new();
        let sample = record();
        let mut writer = StoreWriter::create(&dir.0, identity(19), 1 << 30).expect("writer");
        writer.write(&sample).expect("first record");
        // The seam crosses the cutoff after the first encoded field, i.e.
        // mid-frame: the writer must truncate that frame instead of leaving a
        // partial record the reader would refuse as corrupt.
        let mut writer = writer.abort_after_bytes(1);
        let error = writer
            .write(&sample)
            .expect_err("the cutoff must abort the second record");
        assert!(
            error.downcast_ref::<DeadlineReached>().is_some(),
            "expected DeadlineReached, got {error:#}"
        );
        let report = writer.finish().expect("finish");
        assert_eq!(report.records, 1);
        assert_eq!(report.bytes, sample.encoded_len() + FRAME_OVERHEAD);

        let mut reader = StoreReader::open(&dir.0, identity(19))
            .expect("open")
            .expect("store");
        assert_eq!(
            reader.next_record().expect("first").expect("record"),
            sample
        );
        assert!(reader.next_record().expect("end").is_none());

        // The rename keeps the temp's mode: the record digest is a corruption
        // check, not a security boundary.
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(dir.0.join(FILE_NAME))
            .expect("metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);
    }

    #[test]
    fn an_all_skipped_park_leaves_the_previous_store() {
        let dir = TempDir::new();
        let sample = record();
        let mut writer = StoreWriter::create(&dir.0, identity(13), 1 << 30).expect("writer");
        writer.write(&sample).expect("one record");
        assert_eq!(writer.finish().expect("finish").records, 1);

        // A park that skipped every resident session writes nothing; finishing
        // it must refuse rather than publish a header-only store.
        let writer = StoreWriter::create(&dir.0, identity(13), 1 << 30).expect("writer");
        let error = writer
            .finish()
            .expect_err("finish must refuse an empty park");
        assert!(
            error.downcast_ref::<NothingParked>().is_some(),
            "expected NothingParked, got {error:#}"
        );

        // The previous store survives untouched.
        let mut reader = StoreReader::open(&dir.0, identity(13))
            .expect("open")
            .expect("store");
        let first = reader.next_record().expect("first").expect("record");
        assert_eq!(first, sample);
        assert!(reader.next_record().expect("end").is_none());

        let temp_left = dir.0.join(TEMP_NAME).exists();
        assert!(!temp_left, "a refused park must remove its temp file");

        // A refusal in a directory with no previous store must not create one.
        let fresh = TempDir::new();
        let writer = StoreWriter::create(&fresh.0, identity(13), 1 << 30).expect("writer");
        assert!(
            writer.finish().is_err(),
            "an empty park must refuse with no previous store too"
        );
        assert!(StoreReader::open(&fresh.0, identity(13))
            .expect("open")
            .is_none());
    }

    #[test]
    fn the_default_bound_covers_the_ticket_deployment() {
        // 36 x 164.5k: 1,286 whole 128-token pages of 113,920 B plus one row.
        // (1,281 pages would be 163,968 tokens, not 164,500.)
        let page_bytes = 113_920u64;
        let row = STATE_ROW_BYTES;
        let per_session = 1_286 * page_bytes + row;
        let deployment = 36 * per_session;
        assert_eq!(per_session, 149_544_960);
        assert_eq!(deployment, 5_383_618_560);
        // The ticket's 890 B/token arithmetic is the same payload without the
        // page rounding and without the state rows. The difference is exactly
        // those two terms, not an approximation.
        let ticket = 36 * 164_500 * 890;
        let rows = 36 * row;
        let padding = 36 * (1_286 * 128 - 164_500) * 890;
        assert_eq!(deployment - ticket, rows + padding);
        // The store bound counts framed bytes: the payload plus token ids,
        // plane widths/prefixes, the 65 B fixed part and the 24 B frame.
        let tokens = 1_286 * 128 * 4;
        let framed = 36 * (per_session + tokens + 64 + 64 + 65 + 8 + FRAME_OVERHEAD);
        assert_eq!(framed, 5_407_330_212);
        assert!(framed < DEFAULT_LIMIT_BYTES);
    }

    /// The ticket store's real shape: 8 planes totalling 113,920 B per
    /// 128-token page, 1,286 pages (164,608 tokens), plus the 3,043,840 B row.
    const REAL_WIDTHS: [u64; 8] = [14_240; 8];

    /// A device-free `ParkIo` that generates and verifies bytes from
    /// `(plane, page, offset)` and `(slot, offset)`, so the realistic store does
    /// not need 5.38 GB of host RAM to hold the source.
    struct PatternIo;

    impl PatternIo {
        fn byte(plane: usize, page: u32, offset: usize) -> u8 {
            (plane as u32)
                .wrapping_mul(31)
                .wrapping_add(page.wrapping_mul(7))
                .wrapping_add(offset as u32) as u8
        }

        fn row_byte(slot: i64, offset: usize) -> u8 {
            (slot as u8).wrapping_add(offset as u8)
        }
    }

    impl ParkIo for PatternIo {
        fn read_plane_page(&self, plane: usize, page: u32, out: &mut [u8]) -> Result<()> {
            for (offset, byte) in out.iter_mut().enumerate() {
                *byte = Self::byte(plane, page, offset);
            }
            Ok(())
        }

        fn write_plane_page(&self, plane: usize, page: u32, src: &[u8]) -> Result<()> {
            for (offset, byte) in src.iter().enumerate() {
                anyhow::ensure!(
                    *byte == Self::byte(plane, page, offset),
                    "plane {plane} page {page} offset {offset} differs"
                );
            }
            Ok(())
        }

        fn read_state_row(&self, slot: i64, out: &mut [u8]) -> Result<()> {
            for (offset, byte) in out.iter_mut().enumerate() {
                *byte = Self::row_byte(slot, offset);
            }
            Ok(())
        }

        fn write_state_row(&self, slot: i64, src: &[u8]) -> Result<()> {
            for (offset, byte) in src.iter().enumerate() {
                anyhow::ensure!(
                    *byte == Self::row_byte(slot, offset),
                    "state row {slot} offset {offset} differs"
                );
            }
            Ok(())
        }
    }

    /// The CPU size/timing harness for the ticket's 36-session store. It is
    /// ignored by default because it writes 5.38 GB; run it to re-measure the
    /// park/restore wall clock on the host in question. It does not need CUDA
    /// and it is not a hit-rate claim.
    #[test]
    #[ignore = "writes the 5.41 GB ticket store; run manually"]
    fn the_ticket_store_round_trips_at_a_realistic_size() {
        const PAGES: u32 = 1_286;
        let dir = TempDir::new();
        let io = PatternIo;
        let spec = SessionSpec {
            tokens: (0..PAGES * PAGE_TOKENS).collect(),
            page_tokens: PAGE_TOKENS,
            render_style: 1,
            thinking: false,
            images: Vec::new(),
            page_count: PAGES,
            last_used: 7,
            domain_digest: [0x44; 32],
            page_ids: (0..PAGES).collect(),
        };
        let sample = capture(&io, &spec, &REAL_WIDTHS, 11).expect("capture");
        // Payload (planes + row) is 149,544,960 B; the encoded record adds the
        // 658,432 B token ids, the plane-width/prefix metadata and the 65 B
        // fixed part.
        assert_eq!(sample.encoded_len(), 150_203_593);
        let park_started = std::time::Instant::now();
        let mut writer =
            StoreWriter::create(&dir.0, identity(23), DEFAULT_LIMIT_BYTES).expect("writer");
        for _ in 0..36 {
            writer.write(&sample).expect("write");
        }
        let report = writer.finish().expect("finish");
        let park = park_started.elapsed();
        assert_eq!(report.records, 36);
        assert_eq!(report.bytes, 36 * (sample.encoded_len() + FRAME_OVERHEAD));

        let restore_started = std::time::Instant::now();
        let mut reader = StoreReader::open(&dir.0, identity(23))
            .expect("open")
            .expect("store");
        let mut restored = 0usize;
        while let Some(record) = reader.next_record().expect("record") {
            write_to(&io, &record, &(0..PAGES).collect::<Vec<_>>(), 11).expect("restore");
            restored += 1;
        }
        let restore = restore_started.elapsed();
        assert_eq!(restored, 36);
        println!(
            "ticket store: park {:.2} s, restore {:.2} s, {} B",
            park.as_secs_f64(),
            restore.as_secs_f64(),
            report.bytes
        );
    }

    #[test]
    fn a_records_encoded_len_is_its_real_length() {
        let sample = record();
        let encoded = sample.encode().expect("encode");
        assert_eq!(sample.encoded_len(), encoded.len() as u64);
        // Two pages per plane in this fixture: 256 tokens / 128 per page.
        let pages = TOKENS as u64 / PAGE_TOKENS as u64;
        let mut bare = sample.clone();
        bare.images.clear();
        let encoded = bare.encode().expect("encode bare");
        assert_eq!(bare.encoded_len(), encoded.len() as u64);
        let expected = 65
            + 4 * TOKENS as u64
            + 2 * 8
            + (8 + WIDTHS[0] * pages)
            + (8 + WIDTHS[1] * pages)
            + 8
            + STATE_ROW_BYTES;
        assert_eq!(
            bare.encoded_len(),
            expected,
            "the fixed part is 65 B: a 4-byte token count, not 8"
        );
    }

    #[test]
    fn a_stale_temp_is_replaced_and_never_published() {
        let dir = TempDir::new();
        // A watchdog `_exit` leaves the fixed temp behind; the next park
        // truncates it and publishes only after the rename.
        std::fs::write(dir.0.join(TEMP_NAME), b"orphaned park").expect("stale temp");
        let mut writer = StoreWriter::create(&dir.0, identity(17), 1 << 30).expect("writer");
        writer.write(&record()).expect("write");
        let report = writer.finish().expect("finish");
        assert_eq!(report.records, 1);
        assert!(
            !dir.0.join(TEMP_NAME).exists(),
            "the rename must consume the temp"
        );
        let mut reader = StoreReader::open(&dir.0, identity(17))
            .expect("open")
            .expect("store");
        assert!(reader.next_record().expect("record").is_some());
    }

    #[test]
    fn a_symlink_at_the_temp_name_is_refused() {
        let dir = TempDir::new();
        let victim = dir.0.join("victim");
        std::fs::write(&victim, b"do not touch").expect("victim");
        std::os::unix::fs::symlink(&victim, dir.0.join(TEMP_NAME)).expect("symlink");
        let error = StoreWriter::create(&dir.0, identity(19), 1 << 30)
            .err()
            .expect("a symlink at the temp name must refuse");
        assert!(
            format!("{error:#}").contains("warm-restart.tmp"),
            "the refusal names the temp: {error:#}"
        );
        assert_eq!(
            std::fs::read(&victim).expect("victim reads"),
            b"do not touch",
            "O_NOFOLLOW must not write through the link"
        );
        assert!(!dir.0.join(FILE_NAME).exists());
    }

    #[test]
    fn a_second_live_park_cannot_share_the_directory() {
        let dir = TempDir::new();
        let first = StoreWriter::create(&dir.0, identity(21), 1 << 30).expect("first writer");
        let error = StoreWriter::create(&dir.0, identity(21), 1 << 30)
            .err()
            .expect("a second live writer must refuse");
        assert!(
            format!("{error:#}").contains("another park holds"),
            "the refusal names the lock: {error:#}"
        );
        drop(first);
        // The same directory is usable once the first writer is gone.
        let second = StoreWriter::create(&dir.0, identity(21), 1 << 30).expect("second writer");
        drop(second);
    }

    #[test]
    fn the_store_config_ignores_the_bound_without_a_directory() {
        assert!(config(None, 0).expect("no directory").is_none());
        assert!(config(None, 1234).expect("no directory").is_none());
        assert!(
            config(Some(PathBuf::from("/tmp/ember-warm")), 0).is_err(),
            "an enabled store must refuse a zero bound"
        );
        let config = config(Some(PathBuf::from("/tmp/ember-warm")), 1234)
            .expect("enabled store")
            .expect("config");
        assert_eq!(config.limit_bytes, 1234);
    }

    #[test]
    fn the_store_refuses_a_different_mapped_row_stride() {
        assert_eq!(
            store_row_bytes(Some(STATE_ROW_BYTES)).expect("DSV41"),
            STATE_ROW_BYTES
        );
        for wrong in [0, 122_023_177, STATE_ROW_BYTES + 1] {
            assert!(
                store_row_bytes(Some(wrong)).is_err(),
                "row stride {wrong} must disable the store"
            );
        }
        assert!(store_row_bytes(None).is_err(), "no state pool must refuse");
    }
}
