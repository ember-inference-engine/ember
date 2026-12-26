//! Rank-local logical gather/scatter for the host session tier.
//!
//! A checkpoint is *logical* bytes: every KV plane's pages in token order,
//! then the whole opaque continuation row. This module packs those bytes out
//! of a live placement into a [`HostImage`] and writes a [`HostImage`] back
//! into a different placement. Physical page ids never enter the image, so a
//! fragmented source may be restored into a differently fragmented set of
//! fresh pages; page ids are coalesced into physical runs independently on
//! each side and every run is split at a fixed staging bound.
//!
//! The row is addressed by an explicit device VA ([`HostTransfer::gather`]'s
//! `row_va` and [`HostTransfer::scatter`]'s `row_va`), never by a slot number
//! or a pool-relative offset. That is what lets a demoted checkpoint's row
//! live in the `--snapshot-overflow` allocation instead of the package state
//! pool: the caller resolves the VA, and this module copies exactly its
//! `row_bytes`.
//!
//! There is **one** page-locked staging allocation per rank, reused by every
//! park and return. Its two halves are the D2H settle buffers (the same
//! sentinel/recopy rule as [`super::readback`]) and, in the other direction,
//! the two H2D staging slots; no image-sized allocation is ever made. The
//! payload itself is the one allocation the caller keeps: [`HostImage`] is
//! exactly the packed logical bytes plus their xxh3-128 digest.
//!
//! Validation runs before any device I/O: duplicate or out-of-plane page ids,
//! a malformed image, a row/plane geometry mismatch, a payload whose digest
//! does not match, and a zero or oversized staging request are all typed
//! refusals. Every copy fence is waited before the operation returns:
//! [`HostTransfer::gather`] waits every D2H piece (and, when given
//! `source_stream`, stream-orders behind that stream without a device-wide
//! sync), and [`HostTransfer::scatter`] waits every H2D copy. A slow return may
//! instead use [`HostTransfer::upload_begin`] once and then
//! [`HostTransfer::upload_advance`] for bounded, resumable slices: each slice
//! is split at a caller byte budget but reads the one [`HostImage`] in place,
//! and every returned slice has already waited its own H2D copies so a victim
//! park may reuse the shared pinned staging between decode rounds. A failed
//! upload drains the copies it already enqueued; the destination may then be a
//! mixture of old and new bytes, so the caller must discard that fresh
//! lease/row and never install it. If that drain itself fails, the DMA may
//! still target a row or page id the caller is about to return to the pool:
//! the window is poisoned and the serving fault stop is requested, so the
//! process exits nonzero instead of retrying as a miss over stale DMA.
//!
//! The image is private to one rank of one boot. Across TP ranks the bytes
//! differ by construction, so the comparable facts are the geometry
//! ([`HostImage::pages`], [`HostImage::plane_widths`], and the row/token
//! widths) and caller-owned endpoint/generation metadata; this module neither
//! collects ranks nor parses the opaque row.

use anyhow::{bail, Context, Result};
use ember_cuda::{Cuda, Pinned};
use std::collections::BTreeSet;
use std::mem::ManuallyDrop;
use std::sync::Arc;

use super::KvPlane;

/// The largest staging allocation a caller may ask for. The probe capped its
/// window at 256 MiB; a larger request is an operator error, not something to
/// satisfy with pinned memory.
pub(crate) const MAX_STAGING_BYTES: usize = 256 << 20;

/// A staging window must hold at least one two-word settled piece.
const MIN_STAGING_BYTES: usize = 8;

/// The logical geometry of one rank's image: the mapped planes, the token
/// width of a page, and the whole continuation row's bytes.
struct Geometry {
    planes: Vec<KvPlane>,
    page_tokens: u32,
    row_bytes: usize,
}

impl Geometry {
    fn new(planes: &[KvPlane], page_tokens: u32, row_bytes: usize) -> Result<Self> {
        if page_tokens == 0 {
            bail!("a host-transfer image needs a nonzero page token width");
        }
        if row_bytes == 0 {
            bail!("a host-transfer image needs a nonempty continuation row");
        }
        for (index, plane) in planes.iter().enumerate() {
            if plane.page_bytes == 0 {
                bail!("host-transfer plane {index} has zero page bytes");
            }
        }
        Ok(Self {
            planes: planes.to_vec(),
            page_tokens,
            row_bytes,
        })
    }

    /// Validate every id against every mapped plane and coalesce it into
    /// physical runs in logical token order. A duplicate id has no single
    /// logical payload and is refused; an id past any plane addresses memory
    /// nobody mapped and is refused.
    fn checked_runs(&self, ids: &[u32], side: &str) -> Result<Vec<PageRun>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        if self.planes.is_empty() {
            bail!("host-transfer {side} names pages but no KV plane is mapped");
        }
        let runs = page_runs(ids)?;
        let min_pages = self
            .planes
            .iter()
            .map(|mapped| mapped.pages)
            .min()
            .unwrap_or(0);
        for (index, id) in ids.iter().copied().enumerate() {
            if u64::from(id) >= min_pages {
                for (plane, mapped) in self.planes.iter().enumerate() {
                    if u64::from(id) >= mapped.pages {
                        bail!(
                            "host-transfer {side} logical page {index} id {id} is past plane \
                             {plane}'s {} page(s)",
                            mapped.pages
                        );
                    }
                }
            }
        }
        Ok(runs)
    }

    fn shape(&self, pages: usize) -> Result<ImageShape> {
        ImageShape::new(&self.planes, self.page_tokens, pages, self.row_bytes)
    }

    /// Coalesce `runs` into the copy plan for one placement. Logical offsets
    /// are plane-major: plane 0's pages in logical token order, then plane
    /// 1's, ..., then (when `row_va` is `Some`) the row. Each physical run
    /// crosses no plane boundary, and a run (or the row) longer than `chunk`
    /// is split rather than allocated around.
    fn plan(
        &self,
        runs: &[PageRun],
        shape: &ImageShape,
        row_va: u64,
        chunk: usize,
    ) -> Result<Vec<Piece>> {
        self.plan_with_optional_row(runs, shape, Some(row_va), chunk)
    }

    /// Like [`Self::plan`], but omits [`CopySite::Row`] pieces when `row_va` is
    /// `None` (used when the continuation row already lives in pinned host RAM
    /// and is copied directly by the CPU after synchronizing the source stream).
    fn plan_with_optional_row(
        &self,
        runs: &[PageRun],
        shape: &ImageShape,
        row_va: Option<u64>,
        chunk: usize,
    ) -> Result<Vec<Piece>> {
        if chunk == 0 {
            bail!("a host-transfer copy chunk must be nonzero");
        }
        let pages = u64::try_from(shape.whole_pages)
            .context("a host-transfer page count does not fit u64")?;
        let row_pieces = if row_va.is_some() {
            self.row_bytes.div_ceil(chunk)
        } else {
            0
        };
        let mut pieces = Vec::with_capacity(
            self.planes
                .len()
                .saturating_mul(runs.len())
                .saturating_add(row_pieces),
        );
        let mut base = 0usize;
        for (site, plane) in self.planes.iter().enumerate() {
            let plane_bytes = usize::try_from(plane.page_bytes)
                .context("a host-transfer plane width does not fit usize")?;
            let plane_total =
                usize::try_from(plane.page_bytes.checked_mul(pages).with_context(|| {
                    format!("host-transfer plane {site}'s image length overflows")
                })?)
                .context("a host-transfer plane's image length does not fit usize")?;
            for run in runs {
                let run_pages = u64::try_from(run.pages).context("a page run does not fit u64")?;
                let mut left = usize::try_from(
                    plane
                        .page_bytes
                        .checked_mul(run_pages)
                        .context("a page run's byte length overflows")?,
                )
                .context("a page run does not fit usize")?;
                let mut logical = base
                    .checked_add(
                        run.first_page
                            .checked_mul(plane_bytes)
                            .context("a page run's logical offset overflows")?,
                    )
                    .context("a page run's logical offset overflows")?;
                let mut va = plane
                    .va
                    .checked_add(
                        u64::from(run.first_id)
                            .checked_mul(plane.page_bytes)
                            .context("a page run's device offset overflows")?,
                    )
                    .context("a page run's device address overflows")?;
                while left > 0 {
                    let seg_rem = usize::try_from(plane.segment_remaining_bytes(va))
                        .unwrap_or(usize::MAX)
                        .max(1);
                    let len = left.min(chunk).min(seg_rem);
                    pieces.push(Piece {
                        logical,
                        va,
                        len,
                        site: CopySite::Plane,
                    });
                    left -= len;
                    logical = logical
                        .checked_add(len)
                        .context("a page run's logical offset overflows")?;
                    va = va
                        .checked_add(len as u64)
                        .context("a page run's device address overflows")?;
                }
            }
            base = base
                .checked_add(plane_total)
                .context("the image's plane offsets overflow")?;
        }
        if let Some(row_va) = row_va {
            let row_offset = base;
            // The last chunk's *start* can be representable while its end wraps.
            // Check the whole row's end once, before splitting it.
            let row_bytes = u64::try_from(self.row_bytes).context("a row does not fit u64")?;
            row_va
                .checked_add(row_bytes)
                .context("a row's end device address overflows")?;
            let mut done = 0usize;
            while done < self.row_bytes {
                let len = (self.row_bytes - done).min(chunk);
                pieces.push(Piece {
                    logical: row_offset
                        .checked_add(done)
                        .context("a row's logical offset overflows")?,
                    va: row_va
                        .checked_add(done as u64)
                        .context("a row's device address overflows")?,
                    len,
                    site: CopySite::Row,
                });
                done += len;
            }
        }
        Ok(pieces)
    }
}

/// One physical run of consecutive page ids: `pages` logical pages starting at
/// `first_page`, whose first physical id is `first_id`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PageRun {
    first_page: usize,
    pages: usize,
    first_id: u32,
}

/// Why a staged D2H read is taken: a KV page may be settled with one landed
/// copy, while the opaque row needs two consecutive copies to agree because
/// nothing in the row witnesses a torn image by itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CopySite {
    Plane,
    Row,
}

/// One copied piece: `len` bytes at host-payload offset `logical` and device
/// address `va`, belonging to a plane or the row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Piece {
    logical: usize,
    va: u64,
    len: usize,
    site: CopySite,
}

/// Maximum page id handled by the flat single-allocation bitset in [`page_runs`]
/// (256K pages = 32 KiB bitset, covering >33M tokens at 128 tok/page). Sparse
/// synthetic test ids above this cap fall back to `BTreeSet`.
const PAGE_RUNS_BITSET_MAX_ID: u32 = 1 << 18;

/// Coalesce logical page ids into physical runs. Adjacent logical pages whose
/// ids also ascend by one share a run; everything else starts a new run.
fn page_runs(ids: &[u32]) -> Result<Vec<PageRun>> {
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    let max_id = ids.iter().copied().max().unwrap_or(0);
    let mut runs: Vec<PageRun> = Vec::new();
    if max_id < PAGE_RUNS_BITSET_MAX_ID {
        let mut seen = vec![0u64; (max_id as usize >> 6) + 1];
        for (index, id) in ids.iter().copied().enumerate() {
            let word = (id as usize) >> 6;
            let mask = 1u64 << (id & 63);
            if (seen[word] & mask) != 0 {
                bail!("host-transfer page id {id} appears twice in one logical list");
            }
            seen[word] |= mask;
            push_page_run(&mut runs, index, id);
        }
    } else {
        let mut seen = BTreeSet::new();
        for (index, id) in ids.iter().copied().enumerate() {
            if !seen.insert(id) {
                bail!("host-transfer page id {id} appears twice in one logical list");
            }
            push_page_run(&mut runs, index, id);
        }
    }
    Ok(runs)
}

#[inline]
fn push_page_run(runs: &mut Vec<PageRun>, index: usize, id: u32) {
    match runs.last_mut() {
        Some(run)
            if index == run.first_page + run.pages
                && u32::try_from(run.pages)
                    .ok()
                    .and_then(|pages| run.first_id.checked_add(pages))
                    == Some(id) =>
        {
            run.pages += 1;
        }
        _ => runs.push(PageRun {
            first_page: index,
            pages: 1,
            first_id: id,
        }),
    }
}

/// The exact bytes one rank's image occupies for `pages` whole pages: every
/// plane's width times the page count, then the continuation row.
pub(crate) fn image_bytes(planes: &[KvPlane], pages: usize, row_bytes: usize) -> Result<u64> {
    if row_bytes == 0 {
        bail!("a host-transfer image needs a nonempty continuation row");
    }
    if pages > 0 && planes.is_empty() {
        bail!("a host-transfer image names {pages} page(s) but no plane is mapped");
    }
    let pages = u64::try_from(pages).context("a host-transfer page count does not fit u64")?;
    let mut total = u64::try_from(row_bytes).context("a row does not fit u64")?;
    for (index, plane) in planes.iter().enumerate() {
        if plane.page_bytes == 0 {
            bail!("host-transfer plane {index} has zero page bytes");
        }
        let plane_bytes = plane
            .page_bytes
            .checked_mul(pages)
            .with_context(|| format!("host-transfer plane {index}'s image length overflows"))?;
        total = total
            .checked_add(plane_bytes)
            .context("the host-transfer image length overflows")?;
    }
    Ok(total)
}

/// The shape a rank image must share with its siblings: geometry only, never
/// the rank's bytes. Across TP ranks the shards differ by construction.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ImageShape {
    page_tokens: u32,
    whole_pages: usize,
    row_bytes: usize,
    plane_widths: Vec<u64>,
}

impl ImageShape {
    fn new(
        planes: &[KvPlane],
        page_tokens: u32,
        whole_pages: usize,
        row_bytes: usize,
    ) -> Result<Self> {
        if page_tokens == 0 {
            bail!("a host-transfer image needs a nonzero page token width");
        }
        if row_bytes == 0 {
            bail!("a host-transfer image needs a nonempty continuation row");
        }
        if whole_pages > 0 && planes.is_empty() {
            bail!("a host-transfer image names {whole_pages} page(s) but no plane is mapped");
        }
        for (index, plane) in planes.iter().enumerate() {
            if plane.page_bytes == 0 {
                bail!("host-transfer plane {index} has zero page bytes");
            }
        }
        let shape = Self {
            page_tokens,
            whole_pages,
            row_bytes,
            plane_widths: planes.iter().map(|plane| plane.page_bytes).collect(),
        };
        shape.bytes()?;
        Ok(shape)
    }

    fn bytes(&self) -> Result<u64> {
        let pages = u64::try_from(self.whole_pages)
            .context("a host-transfer page count does not fit u64")?;
        let mut total = u64::try_from(self.row_bytes).context("a row does not fit u64")?;
        for (index, width) in self.plane_widths.iter().copied().enumerate() {
            let plane_bytes = width
                .checked_mul(pages)
                .with_context(|| format!("host-transfer plane {index}'s image length overflows"))?;
            total = total
                .checked_add(plane_bytes)
                .context("the host-transfer image length overflows")?;
        }
        Ok(total)
    }

    fn same_shape(&self, other: &Self) -> bool {
        self.page_tokens == other.page_tokens
            && self.whole_pages == other.whole_pages
            && self.row_bytes == other.row_bytes
            && self.plane_widths == other.plane_widths
    }
}

/// Maximum byte count submitted in one native direct-pinned H2D batch call,
/// matching `ember_cuda::htod_batch::MAX_BYTES` (`16 MiB`).
const DIRECT_H2D_BATCH_MAX_BYTES: usize = 16 << 20;

mod pinned_pool;
use pinned_pool::{
    default_pinned_image_pool_bytes, PinnedPayload, PinnedSlabPool, PinnedSlotLease,
    PINNED_IMAGE_SLAB_BYTES,
};
#[cfg(test)]
use pinned_pool::{
    PinnedSlabChunk, DEFAULT_PINNED_IMAGE_POOL_BYTES, PINNED_IMAGE_POOL_MIN_STAGING_BYTES,
    PINNED_SLOT_ALIGN, STAGING_TARGET_BYTES_FOR_POOL,
};

/// Backing storage for one [`HostImage`]: either an ordinary THP-advised heap
/// `Vec<u8>` or an exclusively leased slice of a rank-local page-locked slab.
enum ImagePayload {
    Heap(Vec<u8>),
    Pinned(PinnedPayload),
}

impl ImagePayload {
    fn len(&self) -> usize {
        match self {
            Self::Heap(v) => v.len(),
            Self::Pinned(p) => p.len(),
        }
    }

    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn capacity(&self) -> usize {
        match self {
            Self::Heap(v) => v.capacity(),
            Self::Pinned(p) => p.capacity(),
        }
    }

    fn as_ptr(&self) -> *const u8 {
        match self {
            Self::Heap(v) => v.as_ptr(),
            Self::Pinned(p) => p.as_ptr(),
        }
    }

    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Heap(v) => v.as_slice(),
            Self::Pinned(p) => p.as_slice(),
        }
    }

    fn extend_from_slice(&mut self, src: &[u8]) {
        match self {
            Self::Heap(v) => v.extend_from_slice(src),
            Self::Pinned(p) => p.extend_from_slice(src),
        }
    }

    fn truncate(&mut self, len: usize) {
        match self {
            Self::Heap(v) => v.truncate(len),
            Self::Pinned(p) => p.truncate(len),
        }
    }

    fn into_heap_vec(self) -> Vec<u8> {
        match self {
            Self::Heap(v) => v,
            // Dropping `PinnedPayload` releases its `PinnedSlotLease` back to
            // the rank-local `PinnedSlabPool` immediately (zero `cuMemFreeHost`
            // on the hot path); returning an empty `Vec` tells `HostTier` not
            // to retain a separate heap spare for a pinned-pooled image.
            Self::Pinned(_p) => Vec::new(),
        }
    }

    #[cfg(test)]
    fn clear(&mut self) {
        match self {
            Self::Heap(v) => v.clear(),
            Self::Pinned(p) => p.clear(),
        }
    }

    #[cfg(test)]
    fn resize(&mut self, new_len: usize, value: u8) {
        match self {
            Self::Heap(v) => v.resize(new_len, value),
            Self::Pinned(p) => {
                if new_len <= p.len() {
                    p.truncate(new_len);
                } else {
                    let add = new_len - p.len();
                    p.extend_from_slice(&vec![value; add]);
                }
            }
        }
    }

    #[cfg(test)]
    fn pop(&mut self) -> Option<u8> {
        match self {
            Self::Heap(v) => v.pop(),
            Self::Pinned(p) => p.pop(),
        }
    }
}

impl std::ops::Deref for ImagePayload {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl std::ops::DerefMut for ImagePayload {
    fn deref_mut(&mut self) -> &mut [u8] {
        match self {
            Self::Heap(v) => v.as_mut_slice(),
            Self::Pinned(p) => p.as_mut_slice(),
        }
    }
}

impl PartialEq for ImagePayload {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl PartialEq<Vec<u8>> for ImagePayload {
    fn eq(&self, other: &Vec<u8>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl PartialEq<&[u8]> for ImagePayload {
    fn eq(&self, other: &&[u8]) -> bool {
        self.as_slice() == *other
    }
}

impl PartialEq<ImagePayload> for Vec<u8> {
    fn eq(&self, other: &ImagePayload) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl std::fmt::Debug for ImagePayload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImagePayload")
            .field("pinned", &matches!(self, Self::Pinned(_)))
            .field("len", &self.len())
            .field("cap", &self.capacity())
            .finish()
    }
}

/// One rank's packed logical image: plane-major page bytes in token order,
/// then the whole continuation row.
///
/// The image holds no physical placement and no endpoint. It is private to one
/// rank of one boot; the cache owns the key, origin and generation that let a
/// later admission use it.
pub(crate) struct HostImage {
    shape: ImageShape,
    payload: ImagePayload,
    digest: [u8; 16],
}

impl std::fmt::Debug for HostImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostImage")
            .field("shape", &self.shape)
            .field("bytes", &self.payload.len())
            .field("digest", &self.digest)
            .finish()
    }
}

/// Minimum fresh payload allocation size that requests transparent huge pages
/// (`MADV_HUGEPAGE`) on Linux. Below 2 MiB a single huge page cannot cover the
/// allocation; at 2 MiB and above (every real parked checkpoint is >= 3 MiB),
/// huge-page backing cuts 4 KiB first-touch minor faults and teardown TLB
/// shootdowns on `THP=madvise` hosts.
#[cfg(target_os = "linux")]
const HOST_IMAGE_THP_MIN_BYTES: usize = 2 << 20;

/// Best-effort `MADV_HUGEPAGE` on the page-aligned interior of a freshly
/// reserved `Vec<u8>`. Touches only whole OS pages strictly inside
/// `[ptr, ptr + cap)`, never neighboring heap metadata.
#[cfg(target_os = "linux")]
fn advise_hugepage_for_vec(buf: &mut Vec<u8>) {
    let cap = buf.capacity();
    if cap < HOST_IMAGE_THP_MIN_BYTES {
        return;
    }
    // SAFETY: `sysconf(_SC_PAGESIZE)` is a read-only POSIX query.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if page <= 0 {
        return;
    }
    let page = page as usize;
    let start = buf.as_mut_ptr() as usize;
    let end = start.saturating_add(cap);
    let aligned_start = start.saturating_add(page - 1) & !(page - 1);
    let aligned_end = end & !(page - 1);
    if aligned_end > aligned_start {
        let len = aligned_end - aligned_start;
        // SAFETY: `aligned_start..aligned_end` is page-aligned and strictly
        // inside `buf`'s live allocation; `MADV_HUGEPAGE` advises backing page
        // size only and never reads or mutates payload bytes.
        let _ =
            unsafe { libc::madvise(aligned_start as *mut libc::c_void, len, libc::MADV_HUGEPAGE) };
    }
}

impl HostImage {
    /// Reserve the image's exact payload without zeroing it. `gather_plan`
    /// appends each copy window in logical order, so the bytes are written
    /// exactly once instead of being zeroed and overwritten.
    ///
    /// A `spare` payload from an earlier image whose capacity covers the shape
    /// is cleared and appended into instead: its pages are already faulted, so
    /// the gather does not pay first-touch faults. A smaller spare is freed.
    #[cfg(test)]
    fn empty(shape: ImageShape, spare: Option<Vec<u8>>) -> Result<Self> {
        Self::empty_with_pool(shape, spare, None)
    }

    /// Reserve the image's exact payload without zeroing it, preferring an
    /// exclusively leased slot from `pool` when available so subsequent H2D
    /// restores read directly from pinned host memory without copying through
    /// the staging window.
    fn empty_with_pool(
        shape: ImageShape,
        spare: Option<Vec<u8>>,
        pool: Option<&PinnedSlabPool>,
    ) -> Result<Self> {
        let bytes = usize::try_from(shape.bytes()?)
            .context("a host-transfer image does not fit the host address space")?;
        if let Some(pinned) = pool.and_then(|pool| pool.allocate(bytes)) {
            drop(spare);
            return Ok(Self {
                shape,
                payload: ImagePayload::Pinned(pinned),
                digest: [0; 16],
            });
        }
        let payload = match spare {
            Some(mut payload) if payload.capacity() >= bytes => {
                payload.clear();
                payload
            }
            _ => {
                let mut payload = Vec::new();
                payload
                    .try_reserve_exact(bytes)
                    .context("allocating a host-transfer image")?;
                #[cfg(target_os = "linux")]
                advise_hugepage_for_vec(&mut payload);
                payload
            }
        };
        Ok(Self {
            shape,
            payload: ImagePayload::Heap(payload),
            digest: [0; 16],
        })
    }

    /// A zeroed image for CPU tests that need to corrupt or truncate a valid
    /// shape; production gather uses [`HostImage::empty`] and appends.
    #[cfg(test)]
    fn allocate(shape: ImageShape) -> Result<Self> {
        let bytes = usize::try_from(shape.bytes()?)
            .context("a host-transfer image does not fit the host address space")?;
        let mut image = Self::empty(shape, None)?;
        image.payload.resize(bytes, 0);
        Ok(image)
    }

    /// Build an arbitrary, sealed image for CPU tests that need a real
    /// [`HostImage`] without a card. `plane_widths` is the boot's per-plane
    /// page geometry; the page count is derived from the payload length so a
    /// test cannot silently disagree with the shape it hands to scatter.
    #[cfg(test)]
    pub(crate) fn test_payload(
        payload: Vec<u8>,
        plane_widths: Vec<u64>,
        page_tokens: u32,
        row_bytes: usize,
    ) -> Result<Self> {
        if page_tokens == 0 {
            bail!("a host-transfer image needs a nonzero page token width");
        }
        if row_bytes == 0 {
            bail!("a host-transfer image needs a nonempty continuation row");
        }
        let plain = payload
            .len()
            .checked_sub(row_bytes)
            .context("a host-transfer test payload is shorter than its row")?;
        let mut per_page = 0u64;
        for (index, width) in plane_widths.iter().copied().enumerate() {
            if width == 0 {
                bail!("host-transfer plane {index} has zero page bytes");
            }
            per_page = per_page
                .checked_add(width)
                .context("the host-transfer page geometry overflows")?;
        }
        let whole_pages = if per_page == 0 {
            if plain != 0 {
                bail!("a host-transfer test payload names pages but no plane is mapped");
            }
            0
        } else {
            if !(plain as u64).is_multiple_of(per_page) {
                bail!(
                    "a host-transfer test payload has {plain} page byte(s), not a multiple \
                     of the {per_page} B page"
                );
            }
            usize::try_from(plain as u64 / per_page)
                .context("a host-transfer test payload names too many pages")?
        };
        let shape = ImageShape {
            page_tokens,
            whole_pages,
            row_bytes,
            plane_widths,
        };
        if shape.bytes()? != payload.len() as u64 {
            bail!(
                "a host-transfer test payload holds {} B, its shape needs {}",
                payload.len(),
                shape.bytes()?
            );
        }
        let mut image = Self {
            shape,
            payload: ImagePayload::Heap(payload),
            digest: [0; 16],
        };
        image.seal()?;
        Ok(image)
    }

    /// Seal a gathered image: the plan must have appended exactly the shape's
    /// bytes, and the digest covers the packed logical payload.
    #[cfg(test)]
    fn seal(&mut self) -> Result<()> {
        let digest = xxhash_rust::xxh3::xxh3_128(&self.payload).to_le_bytes();
        self.seal_with_digest(digest)
    }

    /// Seal a gathered image with a streaming XXH3-128 digest already computed
    /// while each gathered piece was hot in L1/L2 cache.
    fn seal_with_digest(&mut self, digest: [u8; 16]) -> Result<()> {
        let expected = usize::try_from(self.shape.bytes()?)
            .context("a host-transfer image does not fit the host address space")?;
        if self.payload.len() != expected {
            bail!(
                "host-transfer gather covered {} byte(s), the image shape needs {expected}",
                self.payload.len()
            );
        }
        self.digest = digest;
        Ok(())
    }

    /// The exact packed payload length.
    pub(crate) fn bytes(&self) -> usize {
        self.payload.len()
    }

    /// Borrow the raw packed logical payload bytes (plane-major KV pages
    /// followed by the continuation row) for checksummed Tier-3 NVMe vault
    /// spillover without copying.
    pub(crate) fn payload_slice(&self) -> &[u8] {
        self.payload.as_slice()
    }

    /// The sealed XXH3-128 integrity digest of [`Self::payload_slice`].
    pub(crate) fn digest(&self) -> [u8; 16] {
        self.digest
    }

    /// Reconstruct a sealed [`HostImage`] from a verified byte buffer (e.g.
    /// read back from the Tier-3 NVMe KV vault), checking shape geometry, exact
    /// byte length, and full-payload XXH3-128 integrity fail-closed.
    pub(crate) fn from_sealed_parts(
        mut payload: Vec<u8>,
        plane_widths: Vec<u64>,
        page_tokens: u32,
        row_bytes: usize,
        expected_digest: [u8; 16],
    ) -> Result<Self> {
        if page_tokens == 0 {
            bail!("a host-transfer image needs a nonzero page token width");
        }
        if row_bytes == 0 {
            bail!("a host-transfer image needs a nonempty continuation row");
        }
        let plain = payload
            .len()
            .checked_sub(row_bytes)
            .context("a host-transfer payload is shorter than its continuation row")?;
        let mut per_page = 0u64;
        for (index, width) in plane_widths.iter().copied().enumerate() {
            if width == 0 {
                bail!("host-transfer plane {index} has zero page bytes");
            }
            per_page = per_page
                .checked_add(width)
                .context("the host-transfer page geometry overflows")?;
        }
        let whole_pages = if per_page == 0 {
            if plain != 0 {
                bail!("a host-transfer payload names pages but no plane is mapped");
            }
            0
        } else {
            if !(plain as u64).is_multiple_of(per_page) {
                bail!(
                    "a host-transfer payload has {plain} page byte(s), not a multiple \
                     of the {per_page} B page"
                );
            }
            usize::try_from(plain as u64 / per_page)
                .context("a host-transfer payload names too many pages")?
        };
        let shape = ImageShape {
            page_tokens,
            whole_pages,
            row_bytes,
            plane_widths,
        };
        if shape.bytes()? != payload.len() as u64 {
            bail!(
                "a host-transfer payload holds {} B, its shape needs {}",
                payload.len(),
                shape.bytes()?
            );
        }
        let actual_digest = xxhash_rust::xxh3::xxh3_128(&payload).to_le_bytes();
        if actual_digest != expected_digest {
            bail!("host-transfer payload digest does not match expected vault digest");
        }
        #[cfg(target_os = "linux")]
        advise_hugepage_for_vec(&mut payload);
        Ok(Self {
            shape,
            payload: ImagePayload::Heap(payload),
            digest: expected_digest,
        })
    }

    /// Host bytes the payload allocation occupies: its capacity, which a
    /// recycled buffer may hold above the packed length.
    pub(crate) fn footprint(&self) -> usize {
        self.payload.capacity()
    }

    /// Give up the image and keep its payload allocation for a later gather.
    pub(crate) fn into_payload(self) -> Vec<u8> {
        self.payload.into_heap_vec()
    }

    /// Whether this image's payload resides in a page-locked host slab capable
    /// of direct-pinned H2D without copying through the staging window.
    #[cfg(test)]
    fn is_pinned(&self) -> bool {
        matches!(self.payload, ImagePayload::Pinned(_))
    }

    /// Whole KV pages this image carries.
    pub(crate) fn pages(&self) -> usize {
        self.shape.whole_pages
    }

    /// The boot's page token width.
    pub(crate) fn page_tokens(&self) -> u32 {
        self.shape.page_tokens
    }

    /// Bytes in the continuation row.
    pub(crate) fn row_bytes(&self) -> usize {
        self.shape.row_bytes
    }

    /// Each plane's page width, in plane order.
    pub(crate) fn plane_widths(&self) -> &[u64] {
        &self.shape.plane_widths
    }

    /// Check the image's structural layout without scanning its payload: its
    /// byte length matches the shape's exact packed size.
    fn validate_layout(&self) -> Result<()> {
        let bytes = usize::try_from(self.shape.bytes()?)
            .context("a host-transfer image does not fit the host address space")?;
        if self.payload.len() != bytes {
            bail!(
                "host-transfer image holds {} byte(s), its shape needs {bytes}",
                self.payload.len()
            );
        }
        Ok(())
    }

    /// Re-check the image: its payload is exactly the shape's byte count and
    /// still hashes to its recorded digest.
    #[cfg(test)]
    fn validate(&self) -> Result<()> {
        self.validate_layout()?;
        if xxhash_rust::xxh3::xxh3_128(&self.payload).to_le_bytes() != self.digest {
            bail!("host-transfer image digest does not match its payload");
        }
        Ok(())
    }
}

/// The result of one bounded [`UploadCursor`] step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct UploadSlice {
    /// Host payload bytes covered by this slice: never more than the caller's
    /// byte budget.
    pub bytes: usize,
    /// Physical H2D copies this slice enqueued. A slice whose budget ends in
    /// the middle of a planned run counts the split piece, not the run.
    pub pieces: usize,
    /// Whether this slice consumed the last planned byte.
    pub done: bool,
}

/// A validated scatter that resumes at the next unsent byte instead of
/// restarting.
///
/// The cursor owns the copy plan and its progress, never the image bytes:
/// each step reads the caller's existing [`HostImage`] payload in place. A
/// [`HostTransfer::upload_begin`] validates the image shape, payload length,
/// destination ids and ranges once without scanning the cold payload;
/// [`HostTransfer::upload_advance`] then checks only the recorded
/// pointer/length/digest identity of that same image and streams an XXH3-128
/// hash over the exact bytes staged into pinned H2D memory, verifying the
/// full-payload digest on the final slice after its H2D fence completes and
/// before marking the cursor done.
///
/// Every successful advance waits all the H2D copies it enqueued before
/// returning, so the one pinned staging window is safe to reuse for a victim
/// park between slices and no DMA outlives the call that started it. A failure
/// while enqueueing drains exactly as [`HostTransfer::scatter`] does; a digest
/// mismatch on the final slice fails closed after the slice's fence has
/// drained; in either case the destination is a mixture of old and new bytes
/// and must be discarded. A failed cursor never resumes: later advances and
/// finishes are refused, so a consumed piece cannot be copied twice and an
/// unverified or corrupt image can never publish.
/// One slice whose H2D copies have been enqueued onto the upload stream and
/// recorded on an event, awaiting its terminal fence + commit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingSlice {
    next_piece: usize,
    next_offset: usize,
    expected_uploaded: usize,
    bytes: usize,
    pieces: usize,
}

pub(crate) struct UploadCursor {
    plan: Vec<Piece>,
    /// The next planned piece and the byte offset already sent inside it.
    /// `next_piece == plan.len()` is the only done state.
    next_piece: usize,
    next_offset: usize,
    total_bytes: usize,
    uploaded_bytes: usize,
    pieces_sent: usize,
    slices: usize,
    worst_slice_bytes: usize,
    /// Cheap identity of the image the plan was validated against. A moved
    /// `HostImage` keeps its payload allocation, so this survives the record
    /// moving into a restore ticket.
    image_ptr: usize,
    image_len: usize,
    /// Expected full-payload XXH3-128 digest. Checked cheaply on each slice as
    /// part of the image identity guard, and verified against the streaming
    /// [`Self::hasher`] once the final slice finishes copying.
    image_digest: [u8; 16],
    /// Streaming XXH3-128 state fed in logical byte order while each piece is
    /// hot in L1/L2 during H2D staging, eliminating the redundant cold-DRAM
    /// full-payload pass at `upload_begin`.
    hasher: xxhash_rust::xxh3::Xxh3,
    /// Set only after `hasher` has consumed every planned byte and matched
    /// `image_digest`. [`Self::finish_with`] refuses any unverified cursor.
    digest_verified: bool,
    failed: bool,
    finished: bool,
    /// Every copy this cursor enqueued has been fenced. It is set only after
    /// an advance's terminal fence succeeds.
    fenced: bool,
    /// Present between [`Self::enqueue_with`] and [`Self::complete_enqueued_with`]
    /// while an overlapped H2D slice is in flight on `write_stream`.
    pending_slice: Option<PendingSlice>,
    /// Reused list of split physical pieces for one slice. It holds no image
    /// bytes, only addresses and lengths.
    scratch: Vec<Piece>,
}

impl std::fmt::Debug for UploadCursor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UploadCursor")
            .field("plan_len", &self.plan.len())
            .field("next_piece", &self.next_piece)
            .field("next_offset", &self.next_offset)
            .field("total_bytes", &self.total_bytes)
            .field("uploaded_bytes", &self.uploaded_bytes)
            .field("pieces_sent", &self.pieces_sent)
            .field("slices", &self.slices)
            .field("worst_slice_bytes", &self.worst_slice_bytes)
            .field("digest_verified", &self.digest_verified)
            .field("failed", &self.failed)
            .field("finished", &self.finished)
            .field("fenced", &self.fenced)
            .field("pending_slice", &self.pending_slice.is_some())
            .finish()
    }
}

impl UploadCursor {
    fn prepare(
        geometry: &Geometry,
        pages: &[u32],
        row_va: u64,
        image: &HostImage,
        chunk: usize,
    ) -> Result<Self> {
        if chunk == 0 {
            bail!("a host-transfer upload needs a nonzero staging write bound");
        }
        let plan = prepare_scatter(geometry, pages, row_va, image, chunk)?;
        let mut total_bytes = 0usize;
        for piece in &plan {
            total_bytes = total_bytes
                .checked_add(piece.len)
                .context("a host-transfer upload plan's byte count overflows")?;
        }
        if total_bytes != image.bytes() {
            bail!(
                "a host-transfer upload plan covers {total_bytes} byte(s), the image holds {}",
                image.bytes()
            );
        }
        let hasher = xxhash_rust::xxh3::Xxh3::new();
        let digest_verified = if total_bytes == 0 {
            if hasher.digest128().to_le_bytes() != image.digest {
                bail!("host-transfer image digest does not match its payload");
            }
            true
        } else {
            false
        };
        Ok(Self {
            plan,
            next_piece: 0,
            next_offset: 0,
            total_bytes,
            uploaded_bytes: 0,
            pieces_sent: 0,
            slices: 0,
            worst_slice_bytes: 0,
            image_ptr: image.payload.as_ptr() as usize,
            image_len: image.payload.len(),
            image_digest: image.digest,
            hasher,
            digest_verified,
            failed: false,
            finished: false,
            fenced: true,
            pending_slice: None,
            scratch: Vec::new(),
        })
    }

    /// The planned payload bytes this cursor will send.
    pub(crate) fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// A CPU-only cursor fixture for serving-level restore transitions: `done`
    /// selects a completed cursor (`is_done() == true`), otherwise one pending
    /// piece remains.
    #[cfg(test)]
    pub(crate) fn test_cursor(image: &HostImage, done: bool) -> Self {
        let total_bytes = image.bytes();
        let plan = if done {
            Vec::new()
        } else {
            vec![Piece {
                logical: 0,
                va: 0,
                len: total_bytes,
                site: CopySite::Row,
            }]
        };
        Self {
            plan,
            next_piece: 0,
            next_offset: 0,
            total_bytes,
            uploaded_bytes: if done { total_bytes } else { 0 },
            pieces_sent: 0,
            slices: 0,
            worst_slice_bytes: 0,
            image_ptr: image.payload.as_ptr() as usize,
            image_len: image.payload.len(),
            image_digest: image.digest,
            hasher: xxhash_rust::xxh3::Xxh3::new(),
            digest_verified: done,
            failed: false,
            finished: false,
            fenced: true,
            pending_slice: None,
            scratch: Vec::new(),
        }
    }

    /// Bytes whose physical copies have been enqueued and fenced.
    pub(crate) fn uploaded_bytes(&self) -> usize {
        self.uploaded_bytes
    }

    /// Bytes still to be sent.
    pub(crate) fn remaining_bytes(&self) -> usize {
        self.total_bytes - self.uploaded_bytes
    }

    /// Whether every planned byte has been copied.
    pub(crate) fn is_done(&self) -> bool {
        self.next_piece == self.plan.len()
    }

    /// Whether an I/O error made this cursor terminal. A failed cursor never
    /// resumes and its destination must be discarded.
    #[cfg_attr(not(test), allow(dead_code))] // rollback hook for the ticket owner
    pub(crate) fn is_failed(&self) -> bool {
        self.failed
    }

    /// Whether [`HostTransfer::upload_finish`] accepted the completed upload.
    #[cfg_attr(not(test), allow(dead_code))] // receipt/test hook
    pub(crate) fn is_finished(&self) -> bool {
        self.finished
    }

    /// Physical pieces in the one-time plan before any budget split.
    #[cfg_attr(not(test), allow(dead_code))] // receipt/test hook
    pub(crate) fn planned_pieces(&self) -> usize {
        self.plan.len()
    }

    /// Physical H2D copies sent across all slices.
    #[cfg_attr(not(test), allow(dead_code))] // receipt/test hook
    pub(crate) fn pieces_sent(&self) -> usize {
        self.pieces_sent
    }

    /// Nonempty bounded slices sent.
    #[cfg_attr(not(test), allow(dead_code))] // receipt/test hook
    pub(crate) fn slices(&self) -> usize {
        self.slices
    }

    /// Largest byte count one slice covered.
    #[cfg_attr(not(test), allow(dead_code))] // receipt/test hook
    pub(crate) fn worst_slice_bytes(&self) -> usize {
        self.worst_slice_bytes
    }

    fn check_resumable(&self) -> Result<()> {
        if self.failed {
            bail!("a host-transfer upload is failed and cannot resume");
        }
        if self.finished {
            bail!("a host-transfer upload is already finished");
        }
        if self.pending_slice.is_some() {
            bail!("a host-transfer upload already has an unfenced slice in flight");
        }
        Ok(())
    }

    fn check_image(&self, image: &HostImage) -> Result<()> {
        if self.image_ptr != image.payload.as_ptr() as usize
            || self.image_len != image.payload.len()
            || self.image_digest != image.digest
        {
            bail!("a host-transfer upload was prepared for a different image");
        }
        Ok(())
    }

    /// Stage, hash, and submit the next `budget_bytes` onto the upload stream
    /// without waiting for the H2D event (`cuEventSynchronize`). The caller
    /// MUST pair every `Ok(())` with [`Self::complete_enqueued_with`] before
    /// reusing the shared staging window or publishing the destination.
    fn enqueue_with<D: CopyDevice + ?Sized>(
        &mut self,
        copy: &mut D,
        image: &HostImage,
        budget_bytes: usize,
    ) -> Result<()> {
        self.check_resumable()?;
        self.check_image(image)?;
        if budget_bytes == 0 {
            bail!("a host-transfer upload slice needs a nonzero byte budget");
        }
        if self.is_done() {
            bail!(
                "a host-transfer upload already consumed all {} byte(s)",
                self.total_bytes
            );
        }
        if self.next_piece >= self.plan.len() {
            self.failed = true;
            bail!("a host-transfer upload plan ended before its declared bytes");
        }
        self.scratch.clear();
        // Compute the resume point locally and commit it only after the last
        // copy is fenced: a failed slice must not look partly consumed even
        // though its cursor is terminal.
        let mut next_piece = self.next_piece;
        let mut next_offset = self.next_offset;
        let mut left = budget_bytes;
        let mut bytes = 0usize;
        while left > 0 && next_piece < self.plan.len() {
            let piece = self.plan[next_piece];
            let offset = next_offset;
            if offset >= piece.len {
                self.failed = true;
                bail!("a host-transfer upload resumed past the end of a physical piece");
            }
            let take = (piece.len - offset).min(left);
            self.scratch.push(Piece {
                logical: piece.logical + offset,
                va: piece.va + offset as u64,
                len: take,
                site: piece.site,
            });
            bytes += take;
            left -= take;
            if offset + take == piece.len {
                next_piece += 1;
                next_offset = 0;
            } else {
                next_offset = offset + take;
                debug_assert_eq!(left, 0);
            }
        }
        if bytes == 0 {
            self.failed = true;
            bail!("a host-transfer upload slice made no progress");
        }
        // A slice must begin at exactly the payload byte after the previous
        // one. A cursor that restarted or skipped would copy the wrong image
        // bytes even though every destination address was valid.
        let mut expected = self.uploaded_bytes;
        for piece in self.scratch.iter().copied() {
            if piece.logical != expected {
                self.failed = true;
                bail!(
                    "a host-transfer upload slice starts at payload byte {}, \
                     not the resumed byte {expected}",
                    piece.logical
                );
            }
            expected += piece.len;
        }
        let pieces = match enqueue_plan_hashing(copy, &self.scratch, image, &mut self.hasher) {
            Ok(pieces) => pieces,
            Err(error) => {
                self.failed = true;
                self.fenced = false;
                return Err(error);
            }
        };
        self.fenced = false;
        self.pending_slice = Some(PendingSlice {
            next_piece,
            next_offset,
            expected_uploaded: expected,
            bytes,
            pieces,
        });
        Ok(())
    }

    /// Wait for the slice previously submitted by [`Self::enqueue_with`],
    /// verify the streaming XXH3-128 digest on the final slice, and commit
    /// cursor progress.
    fn complete_enqueued_with<D: CopyDevice + ?Sized>(
        &mut self,
        copy: &mut D,
    ) -> Result<UploadSlice> {
        let Some(pending) = self.pending_slice.take() else {
            bail!("a host-transfer upload has no in-flight slice to complete");
        };
        if let Err(error) = copy.fence() {
            self.failed = true;
            self.fenced = false;
            return Err(error);
        }
        if pending.next_piece == self.plan.len() {
            // Every byte of the image has been staged and fenced in strict
            // logical order; verify the streaming XXH3-128 digest before
            // marking the cursor done so a corrupt image can never finish or
            // publish.
            if self.hasher.digest128().to_le_bytes() != self.image_digest {
                self.failed = true;
                self.fenced = true;
                bail!("host-transfer image digest does not match its payload");
            }
            self.digest_verified = true;
        }
        self.next_piece = pending.next_piece;
        self.next_offset = pending.next_offset;
        self.uploaded_bytes = pending.expected_uploaded;
        self.pieces_sent += pending.pieces;
        self.slices += 1;
        self.worst_slice_bytes = self.worst_slice_bytes.max(pending.bytes);
        self.fenced = true;
        Ok(UploadSlice {
            bytes: pending.bytes,
            pieces: pending.pieces,
            done: self.is_done(),
        })
    }

    /// Send the next `budget_bytes` bytes, split at the physical-copy
    /// boundaries the one-time plan recorded, and wait every enqueued H2D
    /// copy before returning.
    fn advance_with<D: CopyDevice + ?Sized>(
        &mut self,
        copy: &mut D,
        image: &HostImage,
        budget_bytes: usize,
    ) -> Result<UploadSlice> {
        self.enqueue_with(copy, image, budget_bytes)?;
        self.complete_enqueued_with(copy)
    }

    fn finish_with<D: CopyDevice + ?Sized>(&mut self, copy: &mut D) -> Result<()> {
        if self.failed {
            bail!("a failed host-transfer upload cannot finish");
        }
        if self.pending_slice.is_some() {
            bail!("a host-transfer upload cannot finish while a slice is still in flight");
        }
        if self.finished {
            return Ok(());
        }
        if !self.is_done() {
            bail!(
                "a host-transfer upload still has {} of {} byte(s) to send",
                self.remaining_bytes(),
                self.total_bytes
            );
        }
        if !self.digest_verified {
            self.failed = true;
            bail!("host-transfer image digest was not verified");
        }
        if !self.fenced {
            if let Err(error) = copy.fence() {
                self.failed = true;
                return Err(error.context("waiting for the final host-transfer upload"));
            }
            self.fenced = true;
        }
        self.finished = true;
        Ok(())
    }
}

/// The two device directions the planner needs. The production implementation
/// is [`CudaCopy`]; CPU tests use an in-memory stand-in so the logical-order,
/// range and digest logic runs without cards.
trait CopyDevice {
    /// Read `len` bytes at `va` into the staging window and wait for them.
    #[cfg_attr(not(test), allow(dead_code))]
    fn read(&mut self, len: usize, va: u64, site: CopySite) -> Result<&[u8]>;

    /// Gather the whole copy plan into `image`, returning the streaming
    /// XXH3-128 digest of the logical payload. Production CUDA staging
    /// overrides this with double-buffered batched D2H packing; CPU stand-ins
    /// inherit the per-piece `read` loop.
    #[cfg(test)]
    fn gather_plan(&mut self, plan: &[Piece], image: &mut HostImage) -> Result<[u8; 16]> {
        gather_plan_unbatched(self, plan, image)
    }

    /// Stage `src` into a bounded slot and enqueue its H2D copy to `va`.
    fn write(&mut self, src: &[u8], va: u64) -> Result<()>;

    /// Stage `src` into a bounded slot, feed `hasher` with the exact staged
    /// bytes, and enqueue its H2D copy to `va`. Returns the number of physical
    /// H2D piece/stripe submissions enqueued. Production CUDA staging overrides
    /// this to copy and hash in L1/L2-hot stripes so each cold-DRAM cache line
    /// is loaded once; CPU stand-ins inherit the sequential default.
    fn write_hashing(
        &mut self,
        src: &[u8],
        va: u64,
        hasher: &mut xxhash_rust::xxh3::Xxh3,
    ) -> Result<usize> {
        hasher.update(src);
        self.write(src, va)?;
        Ok(usize::from(!src.is_empty()))
    }

    /// Attempt to enqueue `plan` directly from a page-locked [`HostImage`]
    /// without copying bytes into the staging window, returning
    /// `Ok(Some(physical_pieces))` when handled directly or `Ok(None)` to fall
    /// back to the double-buffered staging path.
    fn enqueue_pinned_hashing(
        &mut self,
        _plan: &[Piece],
        _image: &HostImage,
        _hasher: &mut xxhash_rust::xxh3::Xxh3,
    ) -> Result<Option<usize>> {
        Ok(None)
    }

    /// Flush any buffered H2D pieces onto the upload stream and record their
    /// completion event without calling `cuEventSynchronize`. Returns the exact
    /// number of post-coalesce physical H2D descriptors submitted by the flush.
    fn flush_writes(&mut self) -> Result<usize> {
        Ok(0)
    }

    /// Wait for every copy this device has enqueued.
    fn fence(&mut self) -> Result<()>;

    /// The largest read one `read` accepts.
    #[cfg(test)]
    fn read_chunk(&self) -> usize;

    /// The largest staged write one `write` accepts.
    #[cfg(test)]
    fn write_chunk(&self) -> usize;
}

// CPU tests observe the fault-stop call site without arming the process-wide
// shutdown used by a real serving run.
#[cfg(test)]
std::thread_local! {
    static FAULT_STOPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static LAST_FAULT_STOP: std::cell::RefCell<Option<String>> =
        const { std::cell::RefCell::new(None) };
}

/// A DMA that could not be drained is a process-level fault: the copy may
/// still target device bytes the cache is about to hand back to its pool, and
/// a retry-as-miss would install stale bytes or let a reused lease be written
/// by the old copy. Ask the serving shutdown path for its fault stop; it exits
/// nonzero for the supervisor instead of continuing with stale DMA.
fn fault_stop(origin: &str) {
    #[cfg(test)]
    {
        FAULT_STOPS.with(|count| count.set(count.get() + 1));
        LAST_FAULT_STOP.with(|last| *last.borrow_mut() = Some(origin.to_string()));
    }
    #[cfg(not(test))]
    let _ = crate::serve::shutdown::request_fault(origin);
}

/// Target byte budget per batched H2D submission inside a staging half (4 MiB).
///
/// Mirrors [`READ_BATCH_TARGET`] on the D2H side: flushing one native
/// `cuMemcpyBatchAsync_v2` every 4 MiB keeps each packed batch hot in CPU
/// L3/DDIO during the host copy and kicks off PCIe H2D DMA after ~1/8 of a
/// 32 MiB staging half, overlapping DMA with the remaining CPU copies into
/// disjoint offsets of the same half without adding any `cuEventSynchronize`
/// barrier.
const WRITE_BATCH_TARGET: usize = 4 << 20;

/// Maximum pieces buffered before flushing one batched H2D submission, aligned
/// with [`ember_cuda::BATCH_COPY_MAX_ENTRIES`].
const WRITE_BATCH_MAX_ENTRIES: usize = ember_cuda::BATCH_COPY_MAX_ENTRIES;

/// Stripe size for fused copy-and-hash staging (64 KiB = 64 full XXH3-128
/// 1 KiB blocks). Keeping `src` + `dst` inside a 128 KiB L2-hot working set
/// loads each cold-DRAM cache line once during large contiguous KV uploads.
const COPY_HASH_STRIPE_BYTES: usize = 64 << 10;

/// Copy `src` into `dst` while feeding `hasher` in L1/L2-hot stripes.
fn copy_and_hash(dst: &mut [u8], src: &[u8], hasher: &mut xxhash_rust::xxh3::Xxh3) {
    debug_assert_eq!(dst.len(), src.len());
    if src.len() <= COPY_HASH_STRIPE_BYTES {
        dst.copy_from_slice(src);
        hasher.update(src);
        return;
    }
    for (dst_stripe, src_stripe) in dst
        .chunks_mut(COPY_HASH_STRIPE_BYTES)
        .zip(src.chunks(COPY_HASH_STRIPE_BYTES))
    {
        dst_stripe.copy_from_slice(src_stripe);
        hasher.update(src_stripe);
    }
}

/// Low-level asynchronous H2D stream/event operations for [`Staging`] so both
/// production [`CudaCopy`] and CPU tests share the exact same double-buffered
/// batching, sorting, driver-safe fallback, and stream-drain logic.
trait PinnedH2dOps {
    fn copy_htod_async(&mut self, stream: u64, dst: u64, src: &[u8]) -> Result<()>;
    fn copy_htod_batch_async(
        &mut self,
        stream: u64,
        src: &[u8],
        copies: &[(u64, usize, usize)],
    ) -> Result<()>;
    fn event_record(&mut self, event: u64, stream: u64) -> Result<()>;
    fn stream_wait_event(&mut self, stream: u64, event: u64) -> Result<()>;
    fn event_sync(&mut self, event: u64) -> Result<()>;
    fn stream_sync(&mut self, stream: u64) -> Result<()>;
}

impl PinnedH2dOps for &Cuda {
    fn copy_htod_async(&mut self, stream: u64, dst: u64, src: &[u8]) -> Result<()> {
        Cuda::copy_htod_async(self, stream, dst, src)
    }

    fn copy_htod_batch_async(
        &mut self,
        stream: u64,
        src: &[u8],
        copies: &[(u64, usize, usize)],
    ) -> Result<()> {
        Cuda::copy_htod_batch_async(self, stream, src, copies)
    }

    fn event_record(&mut self, event: u64, stream: u64) -> Result<()> {
        Cuda::event_record(self, event, stream)
    }

    fn stream_wait_event(&mut self, stream: u64, event: u64) -> Result<()> {
        Cuda::stream_wait_event(self, stream, event)
    }

    fn event_sync(&mut self, event: u64) -> Result<()> {
        Cuda::event_sync(self, event)
    }

    fn stream_sync(&mut self, stream: u64) -> Result<()> {
        Cuda::stream_sync(self, stream)
    }
}

/// Whether a [`Cuda::copy_htod_batch_async`] error indicates that the active
/// CUDA driver rejects `cuMemcpyBatchAsync_v2` on host-to-device transfers
/// (cf. DeepInfer `csrc/cuda_utils.cpp:109-121`), warranting a latched scalar
/// `cuMemcpyHtoDAsync` fallback when the batch is guaranteed atomic.
fn is_htod_batch_unsupported_error(error: &anyhow::Error) -> bool {
    let text = format!("{error:#}");
    text.contains("cuMemcpyBatchAsync")
        && (text.contains("NOT_SUPPORTED")
            || text.contains("INVALID_VALUE")
            || text.contains("NOT_FOUND")
            || text.contains("OPERATING_SYSTEM"))
}

/// Whether `copies` executes as one atomic native `cuMemcpyBatchAsync_v2` run
/// inside `ember_cuda::htod_batch::submit_runs` (strictly ascending disjoint
/// destinations, `<= WRITE_BATCH_MAX_ENTRIES`, total `<= DIRECT_H2D_BATCH_MAX_BYTES`),
/// so a rejected batch call submitted zero earlier sub-runs and is safe to
/// replay via scalar `copy_htod_async`.
fn is_single_atomic_htod_batch(copies: &[(u64, usize, usize)]) -> bool {
    if copies.is_empty() || copies.len() > WRITE_BATCH_MAX_ENTRIES {
        return false;
    }
    let mut prev_end = 0u64;
    let mut total_bytes = 0usize;
    for &(dst, _, len) in copies {
        if len == 0 {
            return false;
        }
        let Some(end) = dst.checked_add(len as u64) else {
            return false;
        };
        if dst < prev_end {
            return false;
        }
        let Some(next_total) = total_bytes.checked_add(len) else {
            return false;
        };
        if next_total > DIRECT_H2D_BATCH_MAX_BYTES {
            return false;
        }
        prev_end = end;
        total_bytes = next_total;
    }
    true
}

/// Driver-safe wrapper around [`PinnedH2dOps`]: routes single-entry batches
/// directly to `copy_htod_async` (bypassing `cuMemcpyBatchAsync_v2`) and
/// latches scalar `copy_htod_async` fallback if the CUDA driver rejects an
/// atomic multi-entry H2D batch call.
struct GuardedH2dOps<'a, O: PinnedH2dOps> {
    inner: &'a mut O,
    batch_fallback: &'a mut bool,
}

impl<O: PinnedH2dOps> PinnedH2dOps for GuardedH2dOps<'_, O> {
    fn copy_htod_async(&mut self, stream: u64, dst: u64, src: &[u8]) -> Result<()> {
        self.inner.copy_htod_async(stream, dst, src)
    }

    fn copy_htod_batch_async(
        &mut self,
        stream: u64,
        src: &[u8],
        copies: &[(u64, usize, usize)],
    ) -> Result<()> {
        if copies.is_empty() {
            return Ok(());
        }
        if copies.len() == 1 || *self.batch_fallback {
            for &(dst, offset, len) in copies {
                if len == 0 {
                    continue;
                }
                let end = offset
                    .checked_add(len)
                    .filter(|&e| e <= src.len())
                    .context("HtoD source slice exceeds pinned buffer bounds")?;
                self.inner.copy_htod_async(stream, dst, &src[offset..end])?;
            }
            return Ok(());
        }
        match self.inner.copy_htod_batch_async(stream, src, copies) {
            Ok(()) => Ok(()),
            Err(error)
                if is_htod_batch_unsupported_error(&error)
                    && is_single_atomic_htod_batch(copies) =>
            {
                let total_bytes: usize = copies.iter().map(|&(_, _, len)| len).sum();
                eprintln!(
                    "[ warn ] host_transfer: cuMemcpyBatchAsync_v2 refused atomic H2D batch \
                     ({} entries, {total_bytes} B: {error:#}); latching scalar \
                     cuMemcpyHtoDAsync fallback",
                    copies.len(),
                );
                *self.batch_fallback = true;
                for &(dst, offset, len) in copies {
                    let end = offset
                        .checked_add(len)
                        .filter(|&e| e <= src.len())
                        .context("HtoD source slice exceeds pinned buffer bounds")?;
                    self.inner.copy_htod_async(stream, dst, &src[offset..end])?;
                }
                Ok(())
            }
            Err(error) => Err(error),
        }
    }

    fn event_record(&mut self, event: u64, stream: u64) -> Result<()> {
        self.inner.event_record(event, stream)
    }

    fn stream_wait_event(&mut self, stream: u64, event: u64) -> Result<()> {
        self.inner.stream_wait_event(stream, event)
    }

    fn event_sync(&mut self, event: u64) -> Result<()> {
        self.inner.event_sync(event)
    }

    fn stream_sync(&mut self, stream: u64) -> Result<()> {
        self.inner.stream_sync(stream)
    }
}

/// Order every subsequent operation on `target_stream` behind all work already
/// enqueued on `source_stream` using a GPU-side event dependency instead of a
/// host-blocking `cuStreamSynchronize`.
fn fence_stream_behind_with<O: PinnedH2dOps>(
    ops: &mut O,
    source_stream: u64,
    target_stream: u64,
    event: u64,
) -> Result<()> {
    ops.event_record(event, source_stream)
        .context("recording the host-transfer producer fence event")?;
    ops.stream_wait_event(target_stream, event)
        .context("ordering the host-transfer H2D stream behind the serving stream")?;
    Ok(())
}

/// Order a batch of `(dst_va, src_offset, len)` writes ascending by `dst_va`
/// when every destination range `[dst_va, dst_va + len)` is strictly disjoint.
///
/// Fragmented KV restores allocate physical page runs in arbitrary order;
/// sorting disjoint destinations lets `cuMemcpyBatchAsync_v2` pack the entire
/// batch into one native submission instead of splitting at every descending
/// physical page id. If any two entries overlap (or overflow `u64`), the
/// original input order is preserved so last-writer-wins semantics never change.
fn sort_disjoint_htod_batch(
    batch: &mut [(u64, usize, usize)],
    scratch: &mut Vec<(u64, usize, usize)>,
) {
    if batch.len() <= 1 {
        return;
    }
    let mut prev_end = 0u64;
    let mut ascending_disjoint = true;
    for &(dst, _, len) in batch.iter() {
        let Some(end) = dst.checked_add(len as u64) else {
            return;
        };
        if dst < prev_end {
            ascending_disjoint = false;
            break;
        }
        prev_end = end;
    }
    if ascending_disjoint {
        return;
    }
    scratch.clear();
    scratch.extend_from_slice(batch);
    scratch.sort_unstable_by_key(|&(dst, _, _)| dst);
    let mut end = 0u64;
    for &(dst, _, len) in scratch.iter() {
        let Some(next_end) = dst.checked_add(len as u64) else {
            return;
        };
        if dst < end {
            return;
        }
        end = next_end;
    }
    batch.copy_from_slice(scratch);
}

/// Coalesce adjacent sorted `(dst_va, src_offset, len)` entries whose device
/// destinations and staged host offsets are both contiguous, shrinking the
/// `cuMemcpyBatchAsync_v2` descriptor count without changing byte order.
fn coalesce_adjacent_htod_batch(batch: &mut Vec<(u64, usize, usize)>) {
    if batch.len() <= 1 {
        return;
    }
    let mut write = 0usize;
    for read in 1..batch.len() {
        let (prev_dst, prev_src, prev_len) = batch[write];
        let (dst, src, len) = batch[read];
        if prev_dst.checked_add(prev_len as u64) == Some(dst)
            && prev_src.checked_add(prev_len) == Some(src)
        {
            if let Some(merged) = prev_len.checked_add(len) {
                batch[write].2 = merged;
                continue;
            }
        }
        write += 1;
        if write != read {
            batch[write] = (dst, src, len);
        }
    }
    batch.truncate(write + 1);
}

/// The production staging: one pinned allocation, two D2H settle halves, and
/// the same two halves as H2D slots.
///
/// The two streams and four events are created once per rank and live with
/// the CUDA context, like the session's other auxiliary streams; construction
/// failure destroys exactly the handles it made. If a failed event wait cannot
/// be drained, [`Staging::faulted`] poisons the window so no later copy can
/// overwrite memory an old DMA may still touch.
struct Staging<Buffer = Pinned> {
    /// The one allocation. `ManuallyDrop` lets a faulted engine whose drain
    /// failed leak it instead of freeing host memory a device DMA may still
    /// read or write; a healthy engine frees it normally in `Drop`.
    pinned: ManuallyDrop<Buffer>,
    read_stream: u64,
    read_events: [u64; 2],
    read_pending: [bool; 2],
    source_event: u64,
    write_source_event: u64,
    write_stream: u64,
    write_events: [u64; 2],
    write_pending: [bool; 2],
    /// Bytes packed into each H2D half since its last fence/sync. Consecutive
    /// pieces pack into one 32 MiB half until the next piece would overflow
    /// it, avoiding a `cuEventSynchronize` every two fragmented pieces.
    write_used: [usize; 2],
    write_cursor: usize,
    /// Staged H2D pieces packed into the active half (`write_cursor`) awaiting
    /// batched submission as `(dst_va, half_relative_offset, len)`.
    write_batch: Vec<(u64, usize, usize)>,
    write_batch_bytes: usize,
    /// Reusable scratch buffer for [`sort_disjoint_htod_batch`].
    write_sort_scratch: Vec<(u64, usize, usize)>,
    /// Pinned [`HostImage`] slab leases pinned for the lifetime of an in-flight
    /// direct-pinned H2D slice. Cleared on successful `fence()` or clean stream
    /// drain; leaked via `std::mem::forget` if a drain fails so a wedged DMA
    /// can never reuse or unmap its source slab.
    in_flight_leases: Vec<Arc<PinnedSlotLease>>,
    /// Latched scalar `cuMemcpyHtoDAsync` fallback when the CUDA driver rejects
    /// `cuMemcpyBatchAsync_v2` on host-to-device transfers.
    h2d_batch_fallback: bool,
    /// A failed stream drain left a copy that may still touch `pinned`. The
    /// window is never reused; every later operation refuses until the engine
    /// is recreated.
    faulted: bool,
}

/// Pure half-packing transition for one H2D piece inside `Staging`'s two
/// `chunk`-byte halves. Split out so CPU tests can verify exact event/sync
/// counts and offset bounds without a CUDA driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WriteHalfStep {
    flush_half: Option<usize>,
    sync_half: Option<usize>,
    target_half: usize,
    offset: usize,
}

fn plan_write_half_step(
    write_used: &[usize; 2],
    write_pending: &[bool; 2],
    cursor: usize,
    len: usize,
    chunk: usize,
) -> WriteHalfStep {
    let mut half = cursor;
    let flush_half = if write_used[half] > 0 && write_used[half] + len > chunk {
        let old = half;
        half = 1 - half;
        Some(old)
    } else {
        None
    };
    let sync_half = write_pending[half].then_some(half);
    let offset = if sync_half.is_some() {
        0
    } else {
        write_used[half]
    };
    WriteHalfStep {
        flush_half,
        sync_half,
        target_half: half,
        offset,
    }
}

impl Staging {
    fn read_chunk(&self) -> usize {
        // `readback::settle` needs two `len`-byte halves.
        self.pinned.len() / 2
    }

    fn write_chunk(&self) -> usize {
        // Two H2D slots share the one allocation.
        self.pinned.len() / 2
    }
}

impl<Buffer> Staging<Buffer> {
    fn ensure_live(&self) -> Result<()> {
        if self.faulted {
            bail!(
                "the host-transfer staging is unusable after a failed CUDA drain; \
                 recreate the transfer engine"
            );
        }
        Ok(())
    }

    fn ensure_idle_for_gather(&self) -> Result<()> {
        self.ensure_live()?;
        if self.write_pending.iter().any(|p| *p)
            || self.write_used.iter().any(|u| *u > 0)
            || !self.write_batch.is_empty()
            || !self.in_flight_leases.is_empty()
        {
            bail!("the host-transfer staging has an unfenced H2D upload in flight");
        }
        if self.read_pending.iter().any(|p| *p) {
            bail!("the host-transfer staging has an unfenced D2H gather in flight");
        }
        Ok(())
    }

    fn ensure_idle_for_write(&self) -> Result<()> {
        self.ensure_live()?;
        if self.read_pending.iter().any(|p| *p) {
            bail!("the host-transfer staging has an unfenced D2H gather in flight");
        }
        Ok(())
    }
}

impl<Buffer> Drop for Staging<Buffer> {
    fn drop(&mut self) {
        // A faulted window, or one with a copy still pending, may still be
        // read or written by DMA whose event wait did not run. Freeing it
        // would hand the driver memory that can be reused under an in-flight
        // copy. Leak this one bounded allocation instead.
        let h2d_pending = self.write_pending.iter().any(|pending| *pending)
            || self.write_used.iter().any(|used| *used > 0)
            || !self.write_batch.is_empty()
            || !self.in_flight_leases.is_empty();
        let d2h_pending = self.read_pending.iter().any(|pending| *pending);
        let pending = h2d_pending || d2h_pending;
        let in_flight = self.faulted || pending;
        if pending && !self.faulted {
            let origin = if h2d_pending {
                "host-transfer staging dropped with H2D in flight"
            } else {
                "host-transfer staging dropped with D2H in flight"
            };
            fault_stop(origin);
        }
        if in_flight {
            // Leak any pinned image slab leases whose H2D DMA may still be in
            // flight so neither the slot interval nor its pinned backing slab
            // can be reused or unmapped before process exit.
            std::mem::forget(std::mem::take(&mut self.in_flight_leases));
        } else {
            // SAFETY: `pinned` is initialized in every constructor and `Drop`
            // runs once; the ManuallyDrop wrapper never dropped it before.
            unsafe { ManuallyDrop::drop(&mut self.pinned) };
        }
    }
}

/// Target byte budget per double-buffered D2H plane batch (4 MiB).
///
/// Caps multi-piece and Buddy-coalesced contiguous batches at 4 MiB so:
/// - a 16-32 MiB park splits into 4-8 double-buffered batches (75-87.5% DMA/CPU
///   overlap instead of 0% on large contiguous runs) while still collapsing
///   fragmented pieces into at most [`READ_BATCH_MAX_ENTRIES`] per sync;
/// - each batch stays within CPU L3/DDIO cache capacity during host-side
///   sentinel verification, hashing and payload copy.
const READ_BATCH_TARGET: usize = 4 << 20;

/// Maximum D2H pieces packed into one double-buffered plane batch, aligned with
/// [`ember_cuda::BATCH_COPY_MAX_ENTRIES`] so each batch maps to one native
/// `cuMemcpyBatchAsync_v2` submission.
const READ_BATCH_MAX_ENTRIES: usize = ember_cuda::BATCH_COPY_MAX_ENTRIES;

/// Partition a contiguous slice of [`CopySite::Plane`] pieces into batches
/// targeting [`READ_BATCH_TARGET`] bytes (capped at `chunk`) and at most
/// [`READ_BATCH_MAX_ENTRIES`] entries per batch. Large contiguous runs above
/// `batch_cap` are striped into `batch_cap`-sized sub-pieces so double-buffered
/// D2H/CPU overlap stays active on Buddy-coalesced KV runs.
fn pack_plane_read_batches(
    planes: &[Piece],
    chunk: usize,
    out_pieces: &mut Vec<super::readback::D2hBatchPiece>,
    out_ranges: &mut Vec<(std::ops::Range<usize>, usize)>,
) -> Result<()> {
    out_pieces.clear();
    out_ranges.clear();
    if planes.is_empty() {
        return Ok(());
    }
    if chunk == 0 {
        bail!("a host-transfer read batch needs a nonzero staging half");
    }
    let batch_cap = chunk.min(READ_BATCH_TARGET);
    let mut batch_start = 0usize;
    let mut batch_logical = planes[0].logical;
    let mut offset = 0usize;
    for piece in planes {
        if piece.len > chunk {
            bail!(
                "a {} B host-transfer read exceeds the {chunk} B staging half",
                piece.len
            );
        }
        if piece.len == 0 {
            if out_pieces.len() > batch_start
                && out_pieces.len() - batch_start >= READ_BATCH_MAX_ENTRIES
            {
                out_ranges.push((batch_start..out_pieces.len(), batch_logical));
                batch_start = out_pieces.len();
                batch_logical = piece.logical;
                offset = 0;
            }
            if out_pieces.len() == batch_start {
                batch_logical = piece.logical;
            }
            out_pieces.push(super::readback::D2hBatchPiece {
                va: piece.va,
                offset,
                len: 0,
            });
            continue;
        }
        let mut done = 0usize;
        while done < piece.len {
            let sub_len = (piece.len - done).min(batch_cap);
            let sub_logical = piece.logical + done;
            let sub_va = piece.va + done as u64;
            if out_pieces.len() > batch_start
                && (offset + sub_len > batch_cap
                    || out_pieces.len() - batch_start >= READ_BATCH_MAX_ENTRIES)
            {
                out_ranges.push((batch_start..out_pieces.len(), batch_logical));
                batch_start = out_pieces.len();
                batch_logical = sub_logical;
                offset = 0;
            }
            if out_pieces.len() == batch_start {
                batch_logical = sub_logical;
            }
            out_pieces.push(super::readback::D2hBatchPiece {
                va: sub_va,
                offset,
                len: sub_len,
            });
            offset += sub_len;
            done += sub_len;
        }
    }
    if out_pieces.len() > batch_start {
        out_ranges.push((batch_start..out_pieces.len(), batch_logical));
    }
    Ok(())
}

/// Append a host-resident continuation row directly into `image` while feeding
/// `hasher` in L1/L2-hot [`COPY_HASH_STRIPE_BYTES`] stripes, bypassing both
/// PCIe `ParkStateRow` D2H round-trips and the redundant `memcmp` witness.
fn append_direct_host_row(
    host_row: &[u8],
    image: &mut HostImage,
    hasher: &mut xxhash_rust::xxh3::Xxh3,
) -> Result<()> {
    let expected = usize::try_from(image.shape.bytes()?)
        .context("a host-transfer image does not fit the host address space")?;
    if host_row.len() != image.shape.row_bytes {
        bail!(
            "host-transfer direct row holds {} byte(s), the geometry expects {}",
            host_row.len(),
            image.shape.row_bytes
        );
    }
    if image.payload.len().checked_add(host_row.len()) != Some(expected) {
        bail!(
            "host-transfer direct row places {} byte(s) after {} packed byte(s), expected total {expected}",
            host_row.len(),
            image.payload.len()
        );
    }
    for stripe in host_row.chunks(COPY_HASH_STRIPE_BYTES) {
        hasher.update(stripe);
        image.payload.extend_from_slice(stripe);
    }
    Ok(())
}

/// Gather a full host-transfer copy plan through a pinned staging buffer using
/// double-buffered batched D2H transfers for [`CopySite::Plane`] segments (and
/// for stream-fenced [`CopySite::Row`] pieces when `row_stream_fenced` is
/// `true`), falling back to single-fence double-copy [`Site::ParkStateRow`]
/// settlement for unfenced device row pieces, and optionally appending a
/// host-resident overflow row directly on CPU after `before_host_row` completes.
///
/// When `row_stream_fenced` is `true`, `read_stream` has already been ordered
/// behind the producer serving stream via a GPU-side event (`source_event`),
/// and the parked checkpoint's state row slot stays immutable until gather
/// returns — giving the row the exact same immutability contract as parked KV
/// planes so a single sentinel-checked [`Site::ParkPlane`] (`Witness::Landed`)
/// transfer suffices without the `2x` `5.8 MiB` `Site::ParkStateRow` recopy
/// and `memcmp`.
#[allow(clippy::too_many_arguments)]
fn gather_plan_batched_with_host_row<D: super::readback::PinnedD2hOps>(
    ops: &mut D,
    read_stream: u64,
    read_events: [u64; 2],
    read_pending: &mut [bool; 2],
    buf: &mut [u8],
    chunk: usize,
    plan: &[Piece],
    image: &mut HostImage,
    quiesced: &mut bool,
    row_stream_fenced: bool,
    host_row: Option<&[u8]>,
    before_host_row: impl FnOnce() -> Result<()>,
) -> Result<[u8; 16]> {
    *quiesced = true;
    let mut hasher = xxhash_rust::xxh3::Xxh3::new();
    let mut packed_pieces: Vec<super::readback::D2hBatchPiece> = Vec::new();
    let mut batch_ranges: Vec<(std::ops::Range<usize>, usize)> = Vec::new();
    let is_landed_batched =
        |site: CopySite| site == CopySite::Plane || (row_stream_fenced && site == CopySite::Row);
    let mut i = 0usize;
    while i < plan.len() {
        if is_landed_batched(plan[i].site) {
            let mut j = i + 1;
            while j < plan.len() && is_landed_batched(plan[j].site) {
                j += 1;
            }
            pack_plane_read_batches(&plan[i..j], chunk, &mut packed_pieces, &mut batch_ranges)?;
            let batch_slices: Vec<&[super::readback::D2hBatchPiece]> = batch_ranges
                .iter()
                .map(|(range, _)| &packed_pieces[range.clone()])
                .collect();
            let mut saved_len = image.payload.len();
            let mut saved_hasher = hasher.clone();
            super::readback::gather_plane_batches_pinned(
                ops,
                read_stream,
                read_events,
                buf,
                chunk,
                &batch_slices,
                read_pending,
                quiesced,
                |ev| match ev {
                    super::readback::BatchConsumerEvent::Begin(batch_idx) => {
                        let expected_logical = batch_ranges[batch_idx].1;
                        if expected_logical != image.payload.len() {
                            bail!(
                                "host-transfer gather plan places byte {expected_logical} after {} packed byte(s)",
                                image.payload.len()
                            );
                        }
                        saved_len = image.payload.len();
                        saved_hasher = hasher.clone();
                        Ok(())
                    }
                    super::readback::BatchConsumerEvent::Chunk(tile) => {
                        hasher.update(tile);
                        image.payload.extend_from_slice(tile);
                        Ok(())
                    }
                    super::readback::BatchConsumerEvent::Rollback => {
                        image.payload.truncate(saved_len);
                        hasher = saved_hasher.clone();
                        Ok(())
                    }
                },
            )?;
            i = j;
        } else {
            let piece = plan[i];
            if piece.len > chunk {
                bail!(
                    "a {} B host-transfer read exceeds the {chunk} B staging half",
                    piece.len
                );
            }
            let observed = super::readback::settle_pinned_with(
                ops,
                super::readback::Site::ParkStateRow,
                read_stream,
                read_events[0],
                buf,
                piece.len,
                piece.va,
                quiesced,
            )?;
            if piece.logical != image.payload.len() {
                bail!(
                    "host-transfer gather plan places byte {} after {} packed byte(s)",
                    piece.logical,
                    image.payload.len()
                );
            }
            // The settled opaque row can be several MiB. Copy each stripe
            // while the hash's source lines are hot, rather than walking the
            // whole row again. The two-copy witness above still covers it all.
            for stripe in observed.chunks(COPY_HASH_STRIPE_BYTES) {
                hasher.update(stripe);
                image.payload.extend_from_slice(stripe);
            }
            i += 1;
        }
    }
    if let Some(row) = host_row {
        before_host_row()?;
        append_direct_host_row(row, image, &mut hasher)?;
    }
    Ok(hasher.digest128().to_le_bytes())
}

/// Gather a full host-transfer copy plan through a pinned staging buffer using
/// double-buffered batched D2H transfers for [`CopySite::Plane`] segments and
/// single-fence double-copy [`Site::ParkStateRow`] settlement for row pieces.
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
fn gather_plan_batched_with<D: super::readback::PinnedD2hOps>(
    ops: &mut D,
    read_stream: u64,
    read_events: [u64; 2],
    read_pending: &mut [bool; 2],
    buf: &mut [u8],
    chunk: usize,
    plan: &[Piece],
    image: &mut HostImage,
    quiesced: &mut bool,
) -> Result<[u8; 16]> {
    gather_plan_batched_with_host_row(
        ops,
        read_stream,
        read_events,
        read_pending,
        buf,
        chunk,
        plan,
        image,
        quiesced,
        false,
        None,
        || Ok(()),
    )
}

/// Target per-round byte budget for shadow-overlapped D2H pre-parking
/// (`GatherCursor`, 4 MiB). Matches [`READ_BATCH_TARGET`] so each shadow round
/// issues one batched D2H DMA while the GPU executes decode and keeps post-sync
/// CPU sentinel verification, XXH3-128 hashing and payload copy inside L3/DDIO
/// without stalling peer decode boundaries.
pub(crate) const SHADOW_GATHER_SLICE_BYTES: usize = READ_BATCH_TARGET;

/// The result of completing one shadow-overlapped [`GatherCursor`] slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GatherSlice {
    /// Logical image bytes verified, hashed, and appended by this slice.
    #[cfg_attr(not(test), allow(dead_code))]
    pub bytes: usize,
    /// Whether every planned device step has finished. When `device_done` is
    /// `true` and [`GatherCursor::needs_host_row`] is `false`, the image is
    /// already sealed and ready via [`GatherCursor::into_image`].
    pub device_done: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum GatherStep {
    PlaneBatch {
        range: std::ops::Range<usize>,
        expected_logical: usize,
    },
    DeviceRow {
        logical: usize,
        va: u64,
        len: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingGatherStep {
    step_index: usize,
    total_len: usize,
}

/// A resumable D2H gather cursor that packs one checkpoint into a
/// [`HostImage`] across bounded shadow slices overlapped behind GPU decode
/// waves.
///
/// Produces bit-for-bit identical payload bytes and XXH3-128 digest as
/// synchronous [`HostTransfer::gather_with_row`], preserving the exact
/// [`super::readback::Site::ParkPlane`] sentinel verification / recopy path
/// and [`super::readback::Site::ParkStateRow`] double-copy witness path.
pub(crate) struct GatherCursor {
    packed_pieces: Vec<super::readback::D2hBatchPiece>,
    steps: Vec<GatherStep>,
    next_step: usize,
    needs_host_row: bool,
    image: Option<HostImage>,
    hasher: xxhash_rust::xxh3::Xxh3,
    pending: Option<PendingGatherStep>,
    sealed: bool,
    failed: bool,
}

impl std::fmt::Debug for GatherCursor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GatherCursor")
            .field("steps", &self.steps.len())
            .field("next_step", &self.next_step)
            .field("needs_host_row", &self.needs_host_row)
            .field("pending", &self.pending.is_some())
            .field("sealed", &self.sealed)
            .field("failed", &self.failed)
            .finish()
    }
}

impl GatherCursor {
    #[cfg(test)]
    fn prepare(
        geometry: &Geometry,
        pages: &[u32],
        row_va: Option<u64>,
        chunk: usize,
        spare: Option<Vec<u8>>,
    ) -> Result<Self> {
        Self::prepare_with_pool(geometry, pages, row_va, chunk, spare, None)
    }

    fn prepare_with_pool(
        geometry: &Geometry,
        pages: &[u32],
        row_va: Option<u64>,
        chunk: usize,
        spare: Option<Vec<u8>>,
        pool: Option<&PinnedSlabPool>,
    ) -> Result<Self> {
        if chunk == 0 {
            bail!("a host-transfer gather needs a nonzero staging read bound");
        }
        let slice_chunk = chunk.clamp(1, SHADOW_GATHER_SLICE_BYTES);
        let shape = geometry.shape(pages.len())?;
        let runs = geometry.checked_runs(pages, "source")?;
        let plan = geometry.plan_with_optional_row(&runs, &shape, row_va, slice_chunk)?;

        let mut packed_pieces: Vec<super::readback::D2hBatchPiece> = Vec::new();
        let mut steps: Vec<GatherStep> = Vec::new();
        let mut seg_pieces: Vec<super::readback::D2hBatchPiece> = Vec::new();
        let mut seg_ranges: Vec<(std::ops::Range<usize>, usize)> = Vec::new();
        let mut i = 0usize;
        while i < plan.len() {
            if plan[i].site == CopySite::Plane {
                let mut j = i + 1;
                while j < plan.len() && plan[j].site == CopySite::Plane {
                    j += 1;
                }
                pack_plane_read_batches(
                    &plan[i..j],
                    slice_chunk,
                    &mut seg_pieces,
                    &mut seg_ranges,
                )?;
                let base = packed_pieces.len();
                packed_pieces.extend(seg_pieces.iter().copied());
                for (range, expected_logical) in seg_ranges.drain(..) {
                    steps.push(GatherStep::PlaneBatch {
                        range: (base + range.start)..(base + range.end),
                        expected_logical,
                    });
                }
                i = j;
            } else {
                let piece = plan[i];
                steps.push(GatherStep::DeviceRow {
                    logical: piece.logical,
                    va: piece.va,
                    len: piece.len,
                });
                i += 1;
            }
        }
        let image = HostImage::empty_with_pool(shape, spare, pool)?;
        Ok(Self {
            packed_pieces,
            steps,
            next_step: 0,
            needs_host_row: row_va.is_none(),
            image: Some(image),
            hasher: xxhash_rust::xxh3::Xxh3::new(),
            pending: None,
            sealed: false,
            failed: false,
        })
    }

    /// Whether every planned device step has finished.
    pub(crate) fn is_device_done(&self) -> bool {
        self.next_step == self.steps.len()
    }

    /// Whether this cursor still expects a host-resident continuation row via
    /// [`Self::finish_host_row`] after its device steps finish.
    pub(crate) fn needs_host_row(&self) -> bool {
        self.needs_host_row
    }

    /// Whether the gathered [`HostImage`] is sealed and ready for
    /// [`Self::into_image`].
    pub(crate) fn is_complete(&self) -> bool {
        self.sealed && !self.failed && self.pending.is_none()
    }

    /// Whether a D2H slice is currently in flight between enqueue and complete.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn has_pending(&self) -> bool {
        self.pending.is_some()
    }

    /// Host bytes currently occupied by the cursor's destination payload buffer.
    pub(crate) fn footprint(&self) -> usize {
        self.image.as_ref().map_or(0, HostImage::footprint)
    }

    /// Number of planned D2H steps (plane batches + device row pieces).
    #[cfg(test)]
    pub(crate) fn total_steps(&self) -> usize {
        self.steps.len()
    }

    /// Consume a sealed cursor and return its finished [`HostImage`].
    pub(crate) fn into_image(mut self) -> Result<HostImage> {
        if self.failed {
            bail!("a failed host-transfer gather cursor cannot yield an image");
        }
        if self.pending.is_some() {
            bail!("a host-transfer gather cursor still has a slice in flight");
        }
        if !self.sealed {
            bail!("a host-transfer gather cursor is not complete");
        }
        self.image
            .take()
            .context("a host-transfer gather cursor already yielded its image")
    }

    /// Abandon an incomplete cursor and return its payload allocation for
    /// recycling into `spares`.
    pub(crate) fn into_payload(mut self) -> Option<Vec<u8>> {
        self.image.take().map(HostImage::into_payload)
    }

    /// Submit the next bounded D2H step onto `read_stream` and record
    /// `read_event` without waiting. Returns `Ok(true)` if device work was
    /// submitted (caller MUST pair with [`Self::complete_shadow_with`]), or
    /// `Ok(false)` when all device steps are already done.
    #[allow(clippy::too_many_arguments)]
    fn enqueue_shadow_with<D: super::readback::PinnedD2hOps>(
        &mut self,
        ops: &mut D,
        read_stream: u64,
        read_event: u64,
        read_pending: &mut [bool; 2],
        buf: &mut [u8],
        chunk: usize,
        quiesced: &mut bool,
    ) -> Result<bool> {
        *quiesced = true;
        if self.failed {
            bail!("a failed host-transfer gather cursor cannot resume");
        }
        if self.sealed {
            bail!("a host-transfer gather cursor is already complete");
        }
        if self.pending.is_some() {
            bail!("a host-transfer gather cursor already has a slice in flight");
        }
        let step_index = self.next_step;
        let Some(step) = self.steps.get(step_index) else {
            return Ok(false);
        };
        match step {
            GatherStep::PlaneBatch { range, .. } => {
                let batch = &self.packed_pieces[range.clone()];
                match super::readback::enqueue_plane_batch_pinned(
                    ops,
                    read_stream,
                    read_event,
                    buf,
                    chunk,
                    batch,
                    &mut read_pending[0],
                    quiesced,
                ) {
                    Ok(total_len) => {
                        self.pending = Some(PendingGatherStep {
                            step_index,
                            total_len,
                        });
                        Ok(true)
                    }
                    Err(error) => {
                        self.failed = true;
                        Err(error)
                    }
                }
            }
            GatherStep::DeviceRow { va, len, .. } => {
                if *len > chunk {
                    self.failed = true;
                    bail!(
                        "a {} B host-transfer read exceeds the {chunk} B staging half",
                        *len
                    );
                }
                match super::readback::enqueue_settled_pinned_with(
                    ops,
                    super::readback::Site::ParkStateRow,
                    read_stream,
                    read_event,
                    buf,
                    *len,
                    *va,
                    read_pending,
                    quiesced,
                ) {
                    Ok(()) => {
                        self.pending = Some(PendingGatherStep {
                            step_index,
                            total_len: *len,
                        });
                        Ok(true)
                    }
                    Err(error) => {
                        self.failed = true;
                        Err(error)
                    }
                }
            }
        }
    }

    /// Synchronize, verify, hash, and append the D2H step previously submitted
    /// by [`Self::enqueue_shadow_with`].
    #[allow(clippy::too_many_arguments)]
    fn complete_shadow_with<D: super::readback::PinnedD2hOps>(
        &mut self,
        ops: &mut D,
        read_stream: u64,
        read_event: u64,
        read_pending: &mut [bool; 2],
        buf: &mut [u8],
        chunk: usize,
        quiesced: &mut bool,
    ) -> Result<GatherSlice> {
        *quiesced = true;
        let Some(pending) = self.pending.take() else {
            bail!("a host-transfer gather cursor has no in-flight slice to complete");
        };
        let Some(image) = self.image.as_mut() else {
            self.failed = true;
            bail!("a host-transfer gather cursor lost its destination image");
        };
        let bytes = match &self.steps[pending.step_index] {
            GatherStep::PlaneBatch {
                range,
                expected_logical,
            } => {
                let expected_logical = *expected_logical;
                let batch = &self.packed_pieces[range.clone()];
                let before_len = image.payload.len();
                let mut saved_len = before_len;
                let mut saved_hasher = self.hasher.clone();
                let hasher = &mut self.hasher;
                let res = super::readback::complete_plane_batch_pinned(
                    ops,
                    read_stream,
                    read_event,
                    buf,
                    chunk,
                    batch,
                    pending.total_len,
                    read_pending,
                    quiesced,
                    |ev| match ev {
                        super::readback::BatchConsumerEvent::Begin(_) => {
                            if expected_logical != image.payload.len() {
                                bail!(
                                    "host-transfer gather plan places byte {expected_logical} \
                                     after {} packed byte(s)",
                                    image.payload.len()
                                );
                            }
                            saved_len = image.payload.len();
                            saved_hasher = hasher.clone();
                            Ok(())
                        }
                        super::readback::BatchConsumerEvent::Chunk(tile) => {
                            hasher.update(tile);
                            image.payload.extend_from_slice(tile);
                            Ok(())
                        }
                        super::readback::BatchConsumerEvent::Rollback => {
                            image.payload.truncate(saved_len);
                            *hasher = saved_hasher.clone();
                            Ok(())
                        }
                    },
                );
                if let Err(error) = res {
                    self.failed = true;
                    return Err(error);
                }
                image.payload.len().saturating_sub(before_len)
            }
            GatherStep::DeviceRow { logical, va, len } => {
                let (logical, va, len) = (*logical, *va, *len);
                let observed = match super::readback::complete_settled_pinned_with(
                    ops,
                    super::readback::Site::ParkStateRow,
                    read_stream,
                    read_event,
                    buf,
                    len,
                    va,
                    read_pending,
                    quiesced,
                ) {
                    Ok(bytes) => bytes,
                    Err(error) => {
                        self.failed = true;
                        return Err(error);
                    }
                };
                if logical != image.payload.len() {
                    self.failed = true;
                    bail!(
                        "host-transfer gather plan places byte {logical} after {} packed byte(s)",
                        image.payload.len()
                    );
                }
                for stripe in observed.chunks(COPY_HASH_STRIPE_BYTES) {
                    self.hasher.update(stripe);
                    image.payload.extend_from_slice(stripe);
                }
                len
            }
        };
        self.next_step += 1;
        let device_done = self.next_step == self.steps.len();
        if device_done && !self.needs_host_row {
            let digest = self.hasher.digest128().to_le_bytes();
            if let Err(error) = image.seal_with_digest(digest) {
                self.failed = true;
                return Err(error);
            }
            self.sealed = true;
        }
        Ok(GatherSlice { bytes, device_done })
    }

    /// Append a host-resident overflow continuation row directly on CPU after
    /// all device steps have completed, and seal the [`HostImage`].
    pub(crate) fn finish_host_row(&mut self, host_row: &[u8]) -> Result<()> {
        if self.failed {
            bail!("a failed host-transfer gather cursor cannot finish a host row");
        }
        if self.sealed {
            bail!("a host-transfer gather cursor is already complete");
        }
        if self.pending.is_some() {
            bail!("a host-transfer gather cursor still has a slice in flight");
        }
        if !self.is_device_done() {
            bail!("a host-transfer gather cursor still has unfinished device steps");
        }
        if !self.needs_host_row {
            bail!("a host-transfer gather cursor already gathered a device row");
        }
        let Some(image) = self.image.as_mut() else {
            self.failed = true;
            bail!("a host-transfer gather cursor lost its destination image");
        };
        if let Err(error) = append_direct_host_row(host_row, image, &mut self.hasher) {
            self.failed = true;
            return Err(error);
        }
        let digest = self.hasher.digest128().to_le_bytes();
        if let Err(error) = image.seal_with_digest(digest) {
            self.failed = true;
            return Err(error);
        }
        self.needs_host_row = false;
        self.sealed = true;
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn flush_write_batch_with<O: PinnedH2dOps>(
    ops: &mut O,
    write_stream: u64,
    buf: &[u8],
    chunk: usize,
    half: usize,
    write_batch: &mut Vec<(u64, usize, usize)>,
    write_batch_bytes: &mut usize,
    write_sort_scratch: &mut Vec<(u64, usize, usize)>,
    write_pending: &mut [bool; 2],
    write_used: &mut [usize; 2],
    faulted: &mut bool,
) -> Result<usize> {
    if write_batch.is_empty() {
        return Ok(0);
    }
    sort_disjoint_htod_batch(write_batch, write_sort_scratch);
    coalesce_adjacent_htod_batch(write_batch);
    let physical_descriptors = write_batch.len();
    let base = if half == 0 { 0 } else { chunk };
    let half_slice = &buf[base..base + write_used[half]];
    let result = ops.copy_htod_batch_async(write_stream, half_slice, write_batch);
    write_batch.clear();
    *write_batch_bytes = 0;
    if let Err(error) = result {
        // Treat the batch enqueue as possibly half-done: drain this stream.
        // If that fails, an unknown copy may still be in flight.
        if ops.stream_sync(write_stream).is_ok() {
            write_pending.fill(false);
            write_used.fill(0);
        } else {
            *faulted = true;
            fault_stop("host-transfer H2D enqueue drain");
        }
        return Err(error.context("enqueueing a host-transfer H2D copy"));
    }
    Ok(physical_descriptors)
}

#[allow(clippy::too_many_arguments)]
fn staging_write_with<O: PinnedH2dOps>(
    ops: &mut O,
    buf: &mut [u8],
    chunk: usize,
    write_stream: u64,
    write_events: [u64; 2],
    write_pending: &mut [bool; 2],
    write_used: &mut [usize; 2],
    write_cursor: &mut usize,
    write_batch: &mut Vec<(u64, usize, usize)>,
    write_batch_bytes: &mut usize,
    write_sort_scratch: &mut Vec<(u64, usize, usize)>,
    faulted: &mut bool,
    src: &[u8],
    va: u64,
) -> Result<()> {
    let _ = staging_write_hashing_with(
        ops,
        buf,
        chunk,
        write_stream,
        write_events,
        write_pending,
        write_used,
        write_cursor,
        write_batch,
        write_batch_bytes,
        write_sort_scratch,
        faulted,
        src,
        va,
        None,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn staging_write_hashing_with<O: PinnedH2dOps>(
    ops: &mut O,
    buf: &mut [u8],
    chunk: usize,
    write_stream: u64,
    write_events: [u64; 2],
    write_pending: &mut [bool; 2],
    write_used: &mut [usize; 2],
    write_cursor: &mut usize,
    write_batch: &mut Vec<(u64, usize, usize)>,
    write_batch_bytes: &mut usize,
    write_sort_scratch: &mut Vec<(u64, usize, usize)>,
    faulted: &mut bool,
    src: &[u8],
    va: u64,
    mut hasher: Option<&mut xxhash_rust::xxh3::Xxh3>,
) -> Result<usize> {
    if src.len() > chunk {
        bail!(
            "a {} B host-transfer write exceeds the {chunk} B staging half",
            src.len()
        );
    }
    if src.is_empty() {
        return Ok(0);
    }
    if src.len() <= WRITE_BATCH_TARGET {
        return staging_write_single_hashing_with(
            ops,
            buf,
            chunk,
            write_stream,
            write_events,
            write_pending,
            write_used,
            write_cursor,
            write_batch,
            write_batch_bytes,
            write_sort_scratch,
            faulted,
            src,
            va,
            hasher,
        );
    }
    // Stripe large Buddy-coalesced contiguous runs (> WRITE_BATCH_TARGET) into
    // 4 MiB H2D submissions (filling any partial active half tail cleanly first)
    // so PCIe H2D DMA launches after the first 4 MiB while the CPU stages and
    // hashes the remaining stripes into disjoint offsets of the same half with
    // zero extra `cuEventSynchronize` barriers.
    //
    // Invariant: if `write_pending[cur]` is true (e.g. after `flush_writes`
    // without an intervening `fence`), `plan_write_half_step` will sync half
    // `cur` and reset its offset to 0, so the entire `chunk` is free rather
    // than `chunk - write_used[cur]`.
    let mut done = 0usize;
    let mut flushed_descriptors = 0usize;
    while done < src.len() {
        let remaining = src.len() - done;
        let cur = *write_cursor;
        let effective_used = if write_pending[cur] {
            0
        } else {
            write_used[cur]
        };
        let rem_half = chunk.saturating_sub(effective_used);
        let take = if rem_half > 0 && rem_half < WRITE_BATCH_TARGET && remaining > rem_half {
            rem_half
        } else {
            remaining.min(WRITE_BATCH_TARGET)
        };
        flushed_descriptors += staging_write_single_hashing_with(
            ops,
            buf,
            chunk,
            write_stream,
            write_events,
            write_pending,
            write_used,
            write_cursor,
            write_batch,
            write_batch_bytes,
            write_sort_scratch,
            faulted,
            &src[done..done + take],
            va + done as u64,
            hasher.as_deref_mut(),
        )?;
        done += take;
    }
    Ok(flushed_descriptors)
}

/// Submit `plan` directly from a page-locked [`PinnedPayload`] onto
/// `write_stream` without copying any bytes into the staging window, pin the
/// slot lease until `fence()` drains, record `write_events[0]`, and then stream
/// read-only XXH3-128 verification on CPU while PCIe H2D DMA runs in parallel.
///
/// Returns `Ok(None)` when either staging half still holds unfenced bytes so
/// the caller falls back cleanly to the staged double-buffered path instead of
/// failing the restore; otherwise returns `Ok(Some(physical_pieces))` counting
/// the exact post-coalesce physical H2D descriptors submitted.
#[allow(clippy::too_many_arguments)]
fn enqueue_direct_pinned_hashing_with<O: PinnedH2dOps>(
    ops: &mut O,
    write_stream: u64,
    write_events: [u64; 2],
    write_pending: &mut [bool; 2],
    write_used: &mut [usize; 2],
    write_batch: &mut Vec<(u64, usize, usize)>,
    write_batch_bytes: &mut usize,
    write_sort_scratch: &mut Vec<(u64, usize, usize)>,
    in_flight_leases: &mut Vec<Arc<PinnedSlotLease>>,
    faulted: &mut bool,
    plan: &[Piece],
    pinned: &PinnedPayload,
    hasher: &mut xxhash_rust::xxh3::Xxh3,
) -> Result<Option<usize>> {
    if !write_batch.is_empty() || write_used.iter().any(|&u| u > 0) {
        return Ok(None);
    }
    let payload = pinned.as_slice();
    // Validate every logical slice up front before touching CUDA or pinning.
    for piece in plan {
        let end = piece
            .logical
            .checked_add(piece.len)
            .context("direct pinned H2D piece logical offset overflows")?;
        if end > payload.len() {
            bail!(
                "direct pinned H2D piece {:#x}..{:#x} exceeds payload length {}",
                piece.logical,
                end,
                payload.len()
            );
        }
    }
    // Pin the slab lease BEFORE the first DMA call so even a failed drain
    // leaks the lease via `std::mem::forget` instead of allowing slot reuse or
    // unmapping under an in-flight copy.
    in_flight_leases.push(Arc::clone(&pinned.lease));

    let drain_on_err = |ops: &mut O,
                        write_pending: &mut [bool; 2],
                        write_used: &mut [usize; 2],
                        write_batch: &mut Vec<(u64, usize, usize)>,
                        write_batch_bytes: &mut usize,
                        in_flight_leases: &mut Vec<Arc<PinnedSlotLease>>,
                        faulted: &mut bool,
                        origin: &str| {
        write_batch.clear();
        *write_batch_bytes = 0;
        if ops.stream_sync(write_stream).is_ok() {
            write_pending.fill(false);
            write_used.fill(0);
            in_flight_leases.clear();
        } else {
            *faulted = true;
            std::mem::forget(std::mem::take(in_flight_leases));
            fault_stop(origin);
        }
    };

    let mut physical_pieces = 0usize;
    let flush_direct = |ops: &mut O,
                        write_batch: &mut Vec<(u64, usize, usize)>,
                        write_batch_bytes: &mut usize,
                        write_sort_scratch: &mut Vec<(u64, usize, usize)>,
                        physical_pieces: &mut usize|
     -> Result<()> {
        if write_batch.is_empty() {
            return Ok(());
        }
        sort_disjoint_htod_batch(write_batch, write_sort_scratch);
        coalesce_adjacent_htod_batch(write_batch);
        let count = write_batch.len();
        let res = ops.copy_htod_batch_async(write_stream, payload, write_batch);
        write_batch.clear();
        *write_batch_bytes = 0;
        res?;
        *physical_pieces += count;
        Ok(())
    };

    write_batch.clear();
    *write_batch_bytes = 0;
    for piece in plan {
        if piece.len == 0 {
            continue;
        }
        let need_flush = !write_batch.is_empty()
            && (write_batch.len() >= WRITE_BATCH_MAX_ENTRIES
                || *write_batch_bytes + piece.len > DIRECT_H2D_BATCH_MAX_BYTES);
        if need_flush {
            if let Err(error) = flush_direct(
                ops,
                write_batch,
                write_batch_bytes,
                write_sort_scratch,
                &mut physical_pieces,
            ) {
                drain_on_err(
                    ops,
                    write_pending,
                    write_used,
                    write_batch,
                    write_batch_bytes,
                    in_flight_leases,
                    faulted,
                    "host-transfer direct H2D enqueue drain",
                );
                return Err(error.context("enqueueing a direct pinned host-transfer H2D copy"));
            }
        }
        if piece.len > DIRECT_H2D_BATCH_MAX_BYTES {
            // Single large contiguous run (> 16 MiB): submit directly via
            // scalar `copy_htod_async` (zero splitting, zero staging bounce).
            if let Err(error) = ops.copy_htod_async(
                write_stream,
                piece.va,
                &payload[piece.logical..piece.logical + piece.len],
            ) {
                drain_on_err(
                    ops,
                    write_pending,
                    write_used,
                    write_batch,
                    write_batch_bytes,
                    in_flight_leases,
                    faulted,
                    "host-transfer direct H2D enqueue drain",
                );
                return Err(error.context("enqueueing a direct pinned host-transfer H2D copy"));
            }
            physical_pieces += 1;
        } else {
            write_batch.push((piece.va, piece.logical, piece.len));
            *write_batch_bytes += piece.len;
        }
    }
    if let Err(error) = flush_direct(
        ops,
        write_batch,
        write_batch_bytes,
        write_sort_scratch,
        &mut physical_pieces,
    ) {
        drain_on_err(
            ops,
            write_pending,
            write_used,
            write_batch,
            write_batch_bytes,
            in_flight_leases,
            faulted,
            "host-transfer direct H2D enqueue drain",
        );
        return Err(error.context("enqueueing a direct pinned host-transfer H2D copy"));
    }

    // Mark event 0 pending before recording so any error drains cleanly.
    write_pending[0] = true;
    if let Err(error) = ops.event_record(write_events[0], write_stream) {
        drain_on_err(
            ops,
            write_pending,
            write_used,
            write_batch,
            write_batch_bytes,
            in_flight_leases,
            faulted,
            "host-transfer direct H2D record drain",
        );
        return Err(error.context("recording a direct pinned host-transfer H2D fence event"));
    }

    // PCIe H2D DMA is now running asynchronously on `write_stream`; stream the
    // read-only XXH3-128 verification in strict logical order in parallel on CPU.
    for piece in plan {
        if piece.len > 0 {
            hasher.update(&payload[piece.logical..piece.logical + piece.len]);
        }
    }
    Ok(Some(physical_pieces))
}

#[allow(clippy::too_many_arguments)]
fn staging_write_single_hashing_with<O: PinnedH2dOps>(
    ops: &mut O,
    buf: &mut [u8],
    chunk: usize,
    write_stream: u64,
    write_events: [u64; 2],
    write_pending: &mut [bool; 2],
    write_used: &mut [usize; 2],
    write_cursor: &mut usize,
    write_batch: &mut Vec<(u64, usize, usize)>,
    write_batch_bytes: &mut usize,
    write_sort_scratch: &mut Vec<(u64, usize, usize)>,
    faulted: &mut bool,
    src: &[u8],
    va: u64,
    hasher: Option<&mut xxhash_rust::xxh3::Xxh3>,
) -> Result<usize> {
    if src.len() > chunk {
        bail!(
            "a {} B host-transfer write exceeds the {chunk} B staging half",
            src.len()
        );
    }
    if src.is_empty() {
        return Ok(0);
    }
    let mut flushed_descriptors = 0usize;
    let step = plan_write_half_step(write_used, write_pending, *write_cursor, src.len(), chunk);
    if let Some(old_half) = step.flush_half {
        flushed_descriptors += flush_write_batch_with(
            ops,
            write_stream,
            buf,
            chunk,
            old_half,
            write_batch,
            write_batch_bytes,
            write_sort_scratch,
            write_pending,
            write_used,
            faulted,
        )?;
        // Mark the full half pending before recording its event: if the
        // record fails, copies packed into it may already be in flight.
        write_pending[old_half] = true;
        if let Err(error) = ops.event_record(write_events[old_half], write_stream) {
            if ops.stream_sync(write_stream).is_ok() {
                write_pending.fill(false);
                write_used.fill(0);
            } else {
                *faulted = true;
                fault_stop("host-transfer H2D record drain");
            }
            return Err(error.context("recording a host-transfer H2D event"));
        }
        *write_cursor = step.target_half;
    }
    if let Some(wait_half) = step.sync_half {
        if let Err(error) = ops.event_sync(write_events[wait_half]) {
            *faulted = true;
            fault_stop("host-transfer H2D slot");
            return Err(error.context("waiting for a host-transfer H2D slot"));
        }
        write_pending[wait_half] = false;
        write_used[wait_half] = 0;
    }
    let half = step.target_half;
    let offset = step.offset;
    let at = (if half == 0 { 0 } else { chunk }) + offset;
    let dst = &mut buf[at..at + src.len()];
    if let Some(hasher) = hasher {
        copy_and_hash(dst, src, hasher);
    } else {
        dst.copy_from_slice(src);
    }
    write_used[half] = offset + src.len();
    write_batch.push((va, offset, src.len()));
    *write_batch_bytes += src.len();
    if *write_batch_bytes >= WRITE_BATCH_TARGET || write_batch.len() >= WRITE_BATCH_MAX_ENTRIES {
        flushed_descriptors += flush_write_batch_with(
            ops,
            write_stream,
            buf,
            chunk,
            half,
            write_batch,
            write_batch_bytes,
            write_sort_scratch,
            write_pending,
            write_used,
            faulted,
        )?;
    }
    Ok(flushed_descriptors)
}

#[allow(clippy::too_many_arguments)]
fn staging_flush_writes_with<O: PinnedH2dOps>(
    ops: &mut O,
    buf: &[u8],
    chunk: usize,
    write_stream: u64,
    write_events: [u64; 2],
    write_pending: &mut [bool; 2],
    write_used: &mut [usize; 2],
    write_cursor: usize,
    write_batch: &mut Vec<(u64, usize, usize)>,
    write_batch_bytes: &mut usize,
    write_sort_scratch: &mut Vec<(u64, usize, usize)>,
    faulted: &mut bool,
) -> Result<usize> {
    let flushed_descriptors = flush_write_batch_with(
        ops,
        write_stream,
        buf,
        chunk,
        write_cursor,
        write_batch,
        write_batch_bytes,
        write_sort_scratch,
        write_pending,
        write_used,
        faulted,
    )?;
    if write_used[write_cursor] > 0 && !write_pending[write_cursor] {
        write_pending[write_cursor] = true;
        if let Err(error) = ops.event_record(write_events[write_cursor], write_stream) {
            if ops.stream_sync(write_stream).is_ok() {
                write_pending.fill(false);
                write_used.fill(0);
            } else {
                *faulted = true;
                fault_stop("host-transfer H2D fence record drain");
            }
            return Err(error.context("recording a host-transfer H2D fence event"));
        }
    }
    Ok(flushed_descriptors)
}

#[allow(clippy::too_many_arguments)]
fn staging_fence_with<O: PinnedH2dOps>(
    ops: &mut O,
    buf: &[u8],
    chunk: usize,
    write_stream: u64,
    write_events: [u64; 2],
    write_pending: &mut [bool; 2],
    write_used: &mut [usize; 2],
    write_cursor: usize,
    write_batch: &mut Vec<(u64, usize, usize)>,
    write_batch_bytes: &mut usize,
    write_sort_scratch: &mut Vec<(u64, usize, usize)>,
    faulted: &mut bool,
) -> Result<()> {
    staging_flush_writes_with(
        ops,
        buf,
        chunk,
        write_stream,
        write_events,
        write_pending,
        write_used,
        write_cursor,
        write_batch,
        write_batch_bytes,
        write_sort_scratch,
        faulted,
    )?;
    for half in 0..2 {
        if write_pending[half] {
            if let Err(error) = ops.event_sync(write_events[half]) {
                // A failed wait may leave this half's copy writing the
                // device destination. Never report the upload as fenced.
                *faulted = true;
                fault_stop("host-transfer H2D fence");
                return Err(error.context("waiting for a host-transfer H2D copy"));
            }
            write_pending[half] = false;
            write_used[half] = 0;
        }
    }
    write_used.fill(0);
    Ok(())
}

struct CudaCopy<'a> {
    cuda: &'a Cuda,
    staging: &'a mut Staging,
}

impl CopyDevice for CudaCopy<'_> {
    fn read(&mut self, len: usize, va: u64, site: CopySite) -> Result<&[u8]> {
        let cuda = self.cuda;
        let staging = &mut *self.staging;
        staging.ensure_live()?;
        let chunk = staging.read_chunk();
        if len > chunk {
            bail!("a {len} B host-transfer read exceeds the {chunk} B staging half");
        }
        let stage = match site {
            CopySite::Plane => super::readback::Site::ParkPlane,
            CopySite::Row => super::readback::Site::ParkStateRow,
        };
        let Staging {
            pinned,
            read_stream,
            read_events,
            faulted,
            ..
        } = staging;
        let read_stream = *read_stream;
        let read_event = read_events[0];
        let mut quiesced = true;
        match super::readback::settle_pinned(
            cuda,
            stage,
            read_stream,
            read_event,
            pinned,
            len,
            va,
            &mut quiesced,
        ) {
            Ok(bytes) => Ok(bytes),
            Err(error) => {
                if !quiesced {
                    *faulted = true;
                    fault_stop("host-transfer D2H drain");
                }
                Err(error)
            }
        }
    }

    #[cfg(test)]
    fn gather_plan(&mut self, plan: &[Piece], image: &mut HostImage) -> Result<[u8; 16]> {
        let cuda = self.cuda;
        let staging = &mut *self.staging;
        staging.ensure_live()?;
        let chunk = staging.read_chunk();
        let Staging {
            pinned,
            read_stream,
            read_events,
            read_pending,
            faulted,
            ..
        } = staging;
        let mut ops = cuda;
        let mut quiesced = true;
        match gather_plan_batched_with(
            &mut ops,
            *read_stream,
            *read_events,
            read_pending,
            pinned.as_mut_slice(),
            chunk,
            plan,
            image,
            &mut quiesced,
        ) {
            Ok(digest) => Ok(digest),
            Err(error) => {
                if !quiesced {
                    *faulted = true;
                    fault_stop("host-transfer D2H drain");
                }
                Err(error)
            }
        }
    }

    fn write(&mut self, src: &[u8], va: u64) -> Result<()> {
        let mut raw_ops = self.cuda;
        let staging = &mut *self.staging;
        staging.ensure_live()?;
        let chunk = staging.write_chunk();
        let Staging {
            pinned,
            write_stream,
            write_events,
            write_pending,
            write_used,
            write_cursor,
            write_batch,
            write_batch_bytes,
            write_sort_scratch,
            h2d_batch_fallback,
            faulted,
            ..
        } = staging;
        let mut ops = GuardedH2dOps {
            inner: &mut raw_ops,
            batch_fallback: h2d_batch_fallback,
        };
        staging_write_with(
            &mut ops,
            pinned.as_mut_slice(),
            chunk,
            *write_stream,
            *write_events,
            write_pending,
            write_used,
            write_cursor,
            write_batch,
            write_batch_bytes,
            write_sort_scratch,
            faulted,
            src,
            va,
        )
    }

    fn write_hashing(
        &mut self,
        src: &[u8],
        va: u64,
        hasher: &mut xxhash_rust::xxh3::Xxh3,
    ) -> Result<usize> {
        let mut raw_ops = self.cuda;
        let staging = &mut *self.staging;
        staging.ensure_live()?;
        let chunk = staging.write_chunk();
        let Staging {
            pinned,
            write_stream,
            write_events,
            write_pending,
            write_used,
            write_cursor,
            write_batch,
            write_batch_bytes,
            write_sort_scratch,
            h2d_batch_fallback,
            faulted,
            ..
        } = staging;
        let mut ops = GuardedH2dOps {
            inner: &mut raw_ops,
            batch_fallback: h2d_batch_fallback,
        };
        staging_write_hashing_with(
            &mut ops,
            pinned.as_mut_slice(),
            chunk,
            *write_stream,
            *write_events,
            write_pending,
            write_used,
            write_cursor,
            write_batch,
            write_batch_bytes,
            write_sort_scratch,
            faulted,
            src,
            va,
            Some(hasher),
        )
    }

    fn enqueue_pinned_hashing(
        &mut self,
        plan: &[Piece],
        image: &HostImage,
        hasher: &mut xxhash_rust::xxh3::Xxh3,
    ) -> Result<Option<usize>> {
        let ImagePayload::Pinned(ref pinned_payload) = image.payload else {
            return Ok(None);
        };
        let mut raw_ops = self.cuda;
        let staging = &mut *self.staging;
        staging.ensure_idle_for_write()?;
        let Staging {
            write_stream,
            write_events,
            write_pending,
            write_used,
            write_batch,
            write_batch_bytes,
            write_sort_scratch,
            in_flight_leases,
            h2d_batch_fallback,
            faulted,
            ..
        } = staging;
        let mut ops = GuardedH2dOps {
            inner: &mut raw_ops,
            batch_fallback: h2d_batch_fallback,
        };
        enqueue_direct_pinned_hashing_with(
            &mut ops,
            *write_stream,
            *write_events,
            write_pending,
            write_used,
            write_batch,
            write_batch_bytes,
            write_sort_scratch,
            in_flight_leases,
            faulted,
            plan,
            pinned_payload,
            hasher,
        )
    }

    fn flush_writes(&mut self) -> Result<usize> {
        let mut raw_ops = self.cuda;
        let staging = &mut *self.staging;
        staging.ensure_live()?;
        let chunk = staging.write_chunk();
        let Staging {
            pinned,
            write_stream,
            write_events,
            write_pending,
            write_used,
            write_cursor,
            write_batch,
            write_batch_bytes,
            write_sort_scratch,
            h2d_batch_fallback,
            faulted,
            ..
        } = staging;
        let mut ops = GuardedH2dOps {
            inner: &mut raw_ops,
            batch_fallback: h2d_batch_fallback,
        };
        staging_flush_writes_with(
            &mut ops,
            pinned.as_slice(),
            chunk,
            *write_stream,
            *write_events,
            write_pending,
            write_used,
            *write_cursor,
            write_batch,
            write_batch_bytes,
            write_sort_scratch,
            faulted,
        )
    }

    fn fence(&mut self) -> Result<()> {
        let mut raw_ops = self.cuda;
        let staging = &mut *self.staging;
        staging.ensure_live()?;
        let chunk = staging.write_chunk();
        let Staging {
            pinned,
            write_stream,
            write_events,
            write_pending,
            write_used,
            write_cursor,
            write_batch,
            write_batch_bytes,
            write_sort_scratch,
            in_flight_leases,
            h2d_batch_fallback,
            faulted,
            ..
        } = staging;
        let mut ops = GuardedH2dOps {
            inner: &mut raw_ops,
            batch_fallback: h2d_batch_fallback,
        };
        let res = staging_fence_with(
            &mut ops,
            pinned.as_slice(),
            chunk,
            *write_stream,
            *write_events,
            write_pending,
            write_used,
            *write_cursor,
            write_batch,
            write_batch_bytes,
            write_sort_scratch,
            faulted,
        );
        match res {
            Ok(()) => {
                in_flight_leases.clear();
                Ok(())
            }
            Err(error) => {
                if *faulted {
                    std::mem::forget(std::mem::take(in_flight_leases));
                } else {
                    in_flight_leases.clear();
                }
                Err(error)
            }
        }
    }

    #[cfg(test)]
    fn read_chunk(&self) -> usize {
        self.staging.read_chunk()
    }

    #[cfg(test)]
    fn write_chunk(&self) -> usize {
        self.staging.write_chunk()
    }
}

/// Where the continuation row lives during [`HostTransfer::gather_with_row`].
#[derive(Clone, Copy, Debug)]
pub(crate) enum RowSource<'a> {
    /// A device VA (package state pool or device-tier overflow row), gathered
    /// via settled D2H readback.
    Device(u64),
    /// A host-resident pinned overflow row slice, copied and hashed directly
    /// on CPU once the producer stream event is host-synchronized.
    Host(&'a [u8]),
}

/// How [`HostTransfer::gather_with_row`] synchronizes against the producer
/// serving stream.
///
/// # Row immutability contract
/// Under [`Self::Stream`] and [`Self::Burst`], a [`RowSource::Device`] row piece
/// is packed alongside [`CopySite::Plane`] pieces via single-read
/// [`super::readback::Site::ParkPlane`] (`Witness::Landed`) instead of the `2x`
/// `Witness::Agree` recopy. Callers passing [`Self::Stream`] or [`Self::Burst`]
/// MUST guarantee that the parked checkpoint's state row slot stays immutable
/// until [`HostTransfer::gather_with_row`] returns (no graph launch or slot
/// reuse may overwrite that row while D2H is in flight). [`Self::None`] and
/// shadow [`GatherCursor`] keep `Witness::Agree`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GatherSourceFence {
    /// Caller already quiesced the source on the host; device rows use
    /// double-copy `Witness::Agree` settlement.
    #[allow(dead_code)] // single-victim compatibility entry point (`gather`)
    None,
    /// Record `source_event` on this stream before starting this gather; caller
    /// guarantees the parked device row remains immutable until gather returns.
    #[allow(dead_code)] // single-victim compatibility entry point (`gather`)
    Stream(u64),
    /// [`HostTransfer::fence_read_behind_stream`] already recorded
    /// `source_event` and ordered `read_stream` behind it for this burst;
    /// `host_synced` records whether the host has already synchronized
    /// `source_event` (required once before reading a [`RowSource::Host`]).
    /// Caller guarantees every parked device row in the burst remains immutable
    /// until its gather returns.
    Burst { host_synced: bool },
}

/// Boot-allocated CUDA streams and events owned by [`HostTransfer`].
///
/// Pre-creating these handles at boot before `kv_pool_boot` claims remaining
/// VRAM down to `POST_GRAPH_FREE_MARGIN` ensures the first host-tier park under
/// cold high-concurrency bursts never calls `cuStreamCreate` or `cuEventCreate`
/// under tight device memory, while deferring host-RAM pinned
/// staging allocation until first pressure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HostTransferHandles {
    pub(crate) read_stream: u64,
    pub(crate) read_events: [u64; 2],
    pub(crate) source_event: u64,
    pub(crate) write_source_event: u64,
    pub(crate) write_stream: u64,
    pub(crate) write_events: [u64; 2],
}

trait HandleFactory {
    fn stream_create(&mut self) -> Result<u64>;
    fn event_create_disable_timing(&mut self) -> Result<u64>;
    fn stream_destroy(&mut self, stream: u64);
    fn event_destroy(&mut self, event: u64);
}

struct CudaHandleFactory<'a>(&'a Cuda);

impl HandleFactory for CudaHandleFactory<'_> {
    fn stream_create(&mut self) -> Result<u64> {
        self.0.stream_create()
    }

    fn event_create_disable_timing(&mut self) -> Result<u64> {
        self.0.event_create_disable_timing()
    }

    fn stream_destroy(&mut self, stream: u64) {
        let _ = self.0.stream_destroy(stream);
    }

    fn event_destroy(&mut self, event: u64) {
        let _ = self.0.event_destroy(event);
    }
}

impl HostTransferHandles {
    /// Create the two async transfer streams (D2H + H2D) and six timing-disabled
    /// fence events on `cuda`, destroying any partial set on error.
    pub(crate) fn create(cuda: &Cuda) -> Result<Self> {
        Self::create_with(&mut CudaHandleFactory(cuda))
    }

    fn create_with(factory: &mut impl HandleFactory) -> Result<Self> {
        let mut streams: Vec<u64> = Vec::with_capacity(2);
        let mut events: Vec<u64> = Vec::with_capacity(6);
        let built = (|| -> Result<Self> {
            let read_stream = factory
                .stream_create()
                .context("creating the host-transfer D2H stream")?;
            streams.push(read_stream);
            let read_event0 = factory
                .event_create_disable_timing()
                .context("creating the host-transfer D2H event")?;
            events.push(read_event0);
            let read_event1 = factory
                .event_create_disable_timing()
                .context("creating the host-transfer D2H event")?;
            events.push(read_event1);
            let source_event = factory
                .event_create_disable_timing()
                .context("creating the host-transfer source event")?;
            events.push(source_event);
            let write_source_event = factory
                .event_create_disable_timing()
                .context("creating the host-transfer write source event")?;
            events.push(write_source_event);
            let write_stream = factory
                .stream_create()
                .context("creating the host-transfer H2D stream")?;
            streams.push(write_stream);
            let write_event0 = factory
                .event_create_disable_timing()
                .context("creating a host-transfer H2D event")?;
            events.push(write_event0);
            let write_event1 = factory
                .event_create_disable_timing()
                .context("creating a host-transfer H2D event")?;
            events.push(write_event1);
            Ok(Self {
                read_stream,
                read_events: [read_event0, read_event1],
                source_event,
                write_source_event,
                write_stream,
                write_events: [write_event0, write_event1],
            })
        })();
        match built {
            Ok(handles) => Ok(handles),
            Err(error) => {
                for event in events {
                    factory.event_destroy(event);
                }
                for stream in streams {
                    factory.stream_destroy(stream);
                }
                Err(error)
            }
        }
    }
}

/// A rank's reusable transfer engine: one bounded pinned allocation, its
/// streams and events, an optional lazy recyclable pinned slab pool for hot
/// [`HostImage`] payloads, and the geometry every image on this rank uses.
pub(crate) struct HostTransfer {
    geometry: Geometry,
    staging: Staging,
    pinned_pool: Option<PinnedSlabPool>,
}

impl HostTransfer {
    /// Allocate the one staging window this rank reuses for every park and
    /// return. `staging_bytes` is the total pinned allocation (two halves per
    /// direction), refused when zero, tiny or above [`MAX_STAGING_BYTES`].
    #[allow(dead_code)]
    pub(crate) fn new(
        cuda: &Cuda,
        planes: &[KvPlane],
        page_tokens: u32,
        row_bytes: usize,
        staging_bytes: usize,
    ) -> Result<Self> {
        Self::new_with_handles(cuda, planes, page_tokens, row_bytes, staging_bytes, None)
    }

    /// Like [`Self::new`], reusing boot-created CUDA streams and events when
    /// `precreated_handles` is `Some` so mid-serve initialization performs zero
    /// `cuStreamCreate` or `cuEventCreate` calls.
    pub(crate) fn new_with_handles(
        cuda: &Cuda,
        planes: &[KvPlane],
        page_tokens: u32,
        row_bytes: usize,
        staging_bytes: usize,
        precreated_handles: Option<HostTransferHandles>,
    ) -> Result<Self> {
        let staging_bytes = checked_staging_bytes(staging_bytes)?;
        let geometry = Geometry::new(planes, page_tokens, row_bytes)?;
        geometry.shape(0)?;
        // Large staging windows (default 64 MiB == LARGE_MAPPED_PIN_THRESHOLD)
        // use 2 MiB THP mmap + cuMemHostRegister_v2 via `Pinned::new_mapped`
        // (with automatic cuMemHostAlloc fallback), mapping 512x fewer OS/IOMMU
        // pages on the first pressure eviction instead of faulting 16,384 4 KiB
        // pages mid-serve.
        let pinned = if staging_bytes >= ember_cuda::LARGE_MAPPED_PIN_THRESHOLD {
            Pinned::new_mapped(staging_bytes)
        } else {
            Pinned::new(staging_bytes)
        }
        .context("allocating the host-transfer staging")?;
        let handles = match precreated_handles {
            Some(handles) => handles,
            None => HostTransferHandles::create(cuda)?,
        };
        let pool_max_bytes = default_pinned_image_pool_bytes(staging_bytes);
        let pinned_pool = (pool_max_bytes >= PINNED_IMAGE_SLAB_BYTES)
            .then(|| PinnedSlabPool::new_cuda(PINNED_IMAGE_SLAB_BYTES, pool_max_bytes));
        Ok(Self {
            geometry,
            staging: Self::staging_from_handles(pinned, handles),
            pinned_pool,
        })
    }

    fn staging_from_handles<B>(pinned: B, handles: HostTransferHandles) -> Staging<B> {
        Staging {
            pinned: ManuallyDrop::new(pinned),
            read_stream: handles.read_stream,
            read_events: handles.read_events,
            read_pending: [false; 2],
            source_event: handles.source_event,
            write_source_event: handles.write_source_event,
            write_stream: handles.write_stream,
            write_events: handles.write_events,
            write_pending: [false; 2],
            write_used: [0; 2],
            write_cursor: 0,
            write_batch: Vec::new(),
            write_batch_bytes: 0,
            write_sort_scratch: Vec::new(),
            in_flight_leases: Vec::new(),
            h2d_batch_fallback: false,
            faulted: false,
        }
    }

    /// The exact pinned staging window bytes this rank holds.
    ///
    /// Kept strictly equal to `staging.pinned.len()` because `HostTier` also
    /// derives `upload_quantum_bytes` and `shadow_upload_quantum_bytes` from
    /// this value; callers accounting for total rank pinned host memory should
    /// combine this with [`Self::pinned_pool_allocated_bytes`] or
    /// [`Self::pinned_pool_unleased_bytes`] (or call [`Self::total_pinned_bytes`]).
    pub(crate) fn bounded_pinned_bytes(&self) -> usize {
        self.staging.pinned.len()
    }

    /// Configured ceiling (`max_bytes`) of the lazy pinned [`HostImage`] slab pool
    /// (`0` when disabled for tiny `< 128 MiB` tier bounds).
    #[allow(dead_code)] // wired into slab-reuse-aware HostTier budgeting post-#2215
    pub(crate) fn pinned_pool_cap_bytes(&self) -> usize {
        self.pinned_pool
            .as_ref()
            .map_or(0, PinnedSlabPool::cap_bytes)
    }

    /// Total page-locked slab bytes currently allocated by the lazy pinned
    /// [`HostImage`] slab pool (`0` until the first pinned park or when disabled).
    #[allow(dead_code)] // wired into slab-reuse-aware HostTier budgeting post-#2215
    pub(crate) fn pinned_pool_allocated_bytes(&self) -> usize {
        self.pinned_pool
            .as_ref()
            .map_or(0, PinnedSlabPool::total_allocated)
    }

    /// Exact leased [`HostImage::footprint`] bytes currently held in pinned slabs.
    pub(crate) fn pinned_pool_leased_bytes(&self) -> usize {
        self.pinned_pool
            .as_ref()
            .map_or(0, PinnedSlabPool::leased_bytes)
    }

    /// Page-locked slab bytes currently unleased (free extents plus alignment
    /// slack not already billed in live [`HostImage::footprint`] records).
    pub(crate) fn pinned_pool_unleased_bytes(&self) -> usize {
        self.pinned_pool
            .as_ref()
            .map_or(0, PinnedSlabPool::unleased_bytes)
    }

    /// Bytes held by completely idle pinned slabs (zero live leases and zero
    /// in-flight DMA clones) that [`Self::trim_idle_pinned_slabs`] can return
    /// to the OS when host-tier eviction needs to shrink `total_pinned_bytes()`.
    pub(crate) fn pinned_pool_reclaimable_bytes(&self) -> usize {
        self.pinned_pool
            .as_ref()
            .map_or(0, PinnedSlabPool::reclaimable_idle_bytes)
    }

    /// Releases completely idle pinned slabs until at least `target_reclaim_bytes`
    /// are returned to the OS (unmapping outside the pool mutex). Returns the
    /// exact bytes reclaimed.
    pub(crate) fn trim_idle_pinned_slabs(&self, target_reclaim_bytes: usize) -> usize {
        self.pinned_pool
            .as_ref()
            .map_or(0, |pool| pool.trim_idle_slabs(target_reclaim_bytes))
    }

    /// Total page-locked host bytes held by this rank's transfer engine
    /// (`staging` window plus all allocated pinned image slabs).
    pub(crate) fn total_pinned_bytes(&self) -> usize {
        self.bounded_pinned_bytes()
            .saturating_add(self.pinned_pool_allocated_bytes())
    }

    #[cfg(test)]
    pub(crate) fn test_with_pinned_pool(
        planes: &[KvPlane],
        page_tokens: u32,
        row_bytes: usize,
        staging_bytes: usize,
        slab_bytes: usize,
        max_bytes: usize,
    ) -> Result<Self> {
        let staging_bytes = checked_staging_bytes(staging_bytes)?;
        let geometry = Geometry::new(planes, page_tokens, row_bytes)?;
        let pinned = Pinned::new(staging_bytes)?;
        Ok(Self {
            geometry,
            staging: Staging {
                pinned: ManuallyDrop::new(pinned),
                read_stream: 0,
                read_events: [0; 2],
                read_pending: [false; 2],
                source_event: 0,
                write_source_event: 0,
                write_stream: 0,
                write_events: [0; 2],
                write_pending: [false; 2],
                write_used: [0; 2],
                write_cursor: 0,
                write_batch: Vec::new(),
                write_batch_bytes: 0,
                write_sort_scratch: Vec::new(),
                in_flight_leases: Vec::new(),
                h2d_batch_fallback: false,
                faulted: false,
            },
            pinned_pool: Some(PinnedSlabPool::new_test(slab_bytes, max_bytes)),
        })
    }

    #[cfg(test)]
    pub(crate) fn test_alloc_pooled_image(&self, pages: usize) -> Result<HostImage> {
        let shape = ImageShape::new(
            &self.geometry.planes,
            self.geometry.page_tokens,
            pages,
            self.geometry.row_bytes,
        )?;
        HostImage::empty_with_pool(shape, None, self.pinned_pool.as_ref())
    }

    /// Exact image bytes for `pages` whole pages at this rank's geometry.
    pub(crate) fn payload_bytes(&self, pages: usize) -> Result<u64> {
        image_bytes(&self.geometry.planes, pages, self.geometry.row_bytes)
    }

    /// Order every subsequent D2H read on `read_stream` behind work already
    /// enqueued on `source_stream` using a single GPU-side event dependency
    /// shared across a burst of victims in [`Serving::park_policy_victims`].
    pub(crate) fn fence_read_behind_stream(&self, cuda: &Cuda, source_stream: u64) -> Result<()> {
        self.staging.ensure_idle_for_gather()?;
        let mut ops = cuda;
        fence_stream_behind_with(
            &mut ops,
            source_stream,
            self.staging.read_stream,
            self.staging.source_event,
        )
    }

    /// Read one logical placement's pages and whole row into a host image.
    ///
    /// `row_va` is the resolved device address of the row, so a package state
    /// pool row and a `--snapshot-overflow` virtual row are both accepted.
    /// `source_stream` is a stream whose earlier work must finish before the
    /// first D2H copy: it is joined with one event, not a device-wide sync. The
    /// caller must still keep the source placement live until this returns;
    /// every D2H piece is waited and compared before then. `spare` is an
    /// earlier image's payload to gather into when it is large enough; it is
    /// consumed either way, and freed on an error.
    #[allow(dead_code)] // single-victim compatibility entry point; serving uses `gather_with_row`
    pub(crate) fn gather(
        &mut self,
        cuda: &Cuda,
        pages: &[u32],
        row_va: u64,
        source_stream: Option<u64>,
        spare: Option<Vec<u8>>,
    ) -> Result<HostImage> {
        let fence = match source_stream {
            Some(stream) => GatherSourceFence::Stream(stream),
            None => GatherSourceFence::None,
        };
        let (image, _) =
            self.gather_with_row(cuda, pages, RowSource::Device(row_va), fence, spare)?;
        Ok(image)
    }

    /// Gather one logical placement whose continuation row lives either on
    /// device (`RowSource::Device`) or already in pinned host RAM
    /// (`RowSource::Host`, bypassing both PCIe `ParkStateRow` round-trips).
    ///
    /// Returns `(image, host_synced)` where `host_synced` is `true` if
    /// `source_event` has been host-synchronized during or before this call.
    pub(crate) fn gather_with_row(
        &mut self,
        cuda: &Cuda,
        pages: &[u32],
        row: RowSource<'_>,
        fence: GatherSourceFence,
        spare: Option<Vec<u8>>,
    ) -> Result<(HostImage, bool)> {
        self.staging.ensure_idle_for_gather()?;
        let chunk = self.staging.read_chunk();
        let (shape, plan, host_row) = match row {
            RowSource::Device(row_va) => {
                let (shape, plan) = prepare_gather(&self.geometry, pages, row_va, chunk)?;
                (shape, plan, None)
            }
            RowSource::Host(slice) => {
                if slice.len() != self.geometry.row_bytes {
                    bail!(
                        "host-transfer direct row holds {} byte(s), the geometry expects {}",
                        slice.len(),
                        self.geometry.row_bytes
                    );
                }
                let shape = self.geometry.shape(pages.len())?;
                let runs = self.geometry.checked_runs(pages, "source")?;
                let plan = self
                    .geometry
                    .plan_with_optional_row(&runs, &shape, None, chunk)?;
                (shape, plan, Some(slice))
            }
        };
        let mut image = HostImage::empty_with_pool(shape, spare, self.pinned_pool.as_ref())?;
        let row_stream_fenced = matches!(
            fence,
            GatherSourceFence::Stream(_) | GatherSourceFence::Burst { .. }
        );
        let (need_host_sync, mut host_synced) = match fence {
            GatherSourceFence::None => (false, false),
            GatherSourceFence::Stream(stream) => {
                // Record once on the producer stream; `read_stream` only needs
                // a GPU-side wait when device pieces will run on it.
                cuda.event_record(self.staging.source_event, stream)?;
                if !plan.is_empty() {
                    cuda.stream_wait_event(self.staging.read_stream, self.staging.source_event)?;
                }
                (host_row.is_some(), false)
            }
            GatherSourceFence::Burst { host_synced } => {
                (host_row.is_some() && !host_synced, host_synced)
            }
        };
        let digest = {
            let Staging {
                pinned,
                read_stream,
                read_events,
                read_pending,
                source_event,
                faulted,
                ..
            } = &mut self.staging;
            let mut ops = cuda;
            let mut quiesced = true;
            let source_event = *source_event;
            match gather_plan_batched_with_host_row(
                &mut ops,
                *read_stream,
                *read_events,
                read_pending,
                pinned.as_mut_slice(),
                chunk,
                &plan,
                &mut image,
                &mut quiesced,
                row_stream_fenced,
                host_row,
                || {
                    if need_host_sync {
                        // Every KV plane batch on `read_stream` (ordered after
                        // `source_event`) has already completed, so this sync
                        // is normally an immediate no-op while establishing
                        // CUDA host memory visibility for any prior D2H copy
                        // into the host overflow row (and handling 0-page
                        // checkpoints where no plane batch ran).
                        cuda.event_sync(source_event)
                            .context("waiting for source stream before direct host-row copy")?;
                        host_synced = true;
                    }
                    Ok(())
                },
            ) {
                Ok(digest) => digest,
                Err(error) => {
                    if !quiesced {
                        *faulted = true;
                        fault_stop("host-transfer D2H drain");
                    }
                    return Err(error);
                }
            }
        };
        image.seal_with_digest(digest)?;
        Ok((image, host_synced))
    }

    /// Validate one source placement and prepare a resumable [`GatherCursor`]
    /// for shadow-overlapped D2H pre-parking across decode waves.
    ///
    /// Pass `row_va = Some(va)` for a device-resident state row, or `None` for
    /// a host-resident overflow row appended via
    /// [`GatherCursor::finish_host_row`] once all device steps finish.
    pub(crate) fn gather_begin(
        &self,
        pages: &[u32],
        row_va: Option<u64>,
        spare: Option<Vec<u8>>,
    ) -> Result<GatherCursor> {
        self.staging.ensure_live()?;
        GatherCursor::prepare_with_pool(
            &self.geometry,
            pages,
            row_va,
            self.staging.read_chunk(),
            spare,
            self.pinned_pool.as_ref(),
        )
    }

    /// Submit one bounded D2H slice of `cursor` onto `read_stream` and record
    /// `read_events[0]` without waiting, letting PCIe D2H DMA overlap with GPU
    /// decode on `Serving::stream`.
    ///
    /// Every `Ok(true)` MUST be paired with [`Self::gather_complete_shadow`]
    /// before the shared pinned staging window is reused for a synchronous
    /// park, an H2D restore, or teardown.
    pub(crate) fn gather_enqueue_shadow(
        &mut self,
        cuda: &Cuda,
        cursor: &mut GatherCursor,
    ) -> Result<bool> {
        self.staging.ensure_idle_for_gather()?;
        let chunk = self.staging.read_chunk();
        let Staging {
            pinned,
            read_stream,
            read_events,
            read_pending,
            faulted,
            ..
        } = &mut self.staging;
        let mut ops = cuda;
        let mut quiesced = true;
        match cursor.enqueue_shadow_with(
            &mut ops,
            *read_stream,
            read_events[0],
            read_pending,
            pinned.as_mut_slice(),
            chunk,
            &mut quiesced,
        ) {
            Ok(submitted) => Ok(submitted),
            Err(error) => {
                if !quiesced {
                    *faulted = true;
                    fault_stop("host-transfer D2H drain");
                }
                Err(error)
            }
        }
    }

    /// Synchronize, verify, hash, and append the shadow D2H slice submitted by
    /// [`Self::gather_enqueue_shadow`].
    pub(crate) fn gather_complete_shadow(
        &mut self,
        cuda: &Cuda,
        cursor: &mut GatherCursor,
    ) -> Result<GatherSlice> {
        self.staging.ensure_live()?;
        let chunk = self.staging.read_chunk();
        let Staging {
            pinned,
            read_stream,
            read_events,
            read_pending,
            faulted,
            ..
        } = &mut self.staging;
        let mut ops = cuda;
        let mut quiesced = true;
        match cursor.complete_shadow_with(
            &mut ops,
            *read_stream,
            read_events[0],
            read_pending,
            pinned.as_mut_slice(),
            chunk,
            &mut quiesced,
        ) {
            Ok(slice) => Ok(slice),
            Err(error) => {
                if !quiesced {
                    *faulted = true;
                    fault_stop("host-transfer D2H drain");
                }
                Err(error)
            }
        }
    }

    /// Order every subsequent H2D write on `write_stream` behind work already
    /// enqueued on `source_stream` (such as a demotion D2D copy or lease
    /// clear) using a GPU-side event wait rather than a host-blocking
    /// `cuStreamSynchronize`.
    pub(crate) fn fence_write_behind_stream(&self, cuda: &Cuda, source_stream: u64) -> Result<()> {
        self.staging.ensure_live()?;
        let mut ops = cuda;
        fence_stream_behind_with(
            &mut ops,
            source_stream,
            self.staging.write_stream,
            self.staging.write_source_event,
        )
    }

    /// Validate one host image and destination placement once and build a
    /// resumable upload cursor over this rank's staging geometry.
    ///
    /// This runs the same shape, payload-length, duplicate-id and range checks
    /// as [`HostTransfer::scatter`] and allocates only the piece plan. It moves
    /// no image bytes, skips scanning the cold payload, and issues no device
    /// I/O; the streaming XXH3-128 digest is verified as slices stage through
    /// [`HostTransfer::upload_advance`] before the cursor can mark itself done
    /// or finish. The caller keeps the image and the destination placement
    /// exclusive for the cursor's lifetime.
    pub(crate) fn upload_begin(
        &self,
        pages: &[u32],
        row_va: u64,
        image: &HostImage,
    ) -> Result<UploadCursor> {
        self.staging.ensure_live()?;
        UploadCursor::prepare(
            &self.geometry,
            pages,
            row_va,
            image,
            self.staging.write_chunk(),
        )
    }

    /// Stage, hash, and submit at most `budget_bytes` onto `write_stream`
    /// without calling `cuEventSynchronize`, letting PCIe H2D DMA overlap with
    /// compute running on the serving stream.
    ///
    /// Every `Ok(())` MUST be paired with [`Self::upload_complete_slice`]
    /// before the shared pinned staging window is reused for a park, another
    /// upload, or teardown.
    pub(crate) fn upload_enqueue(
        &mut self,
        cuda: &Cuda,
        cursor: &mut UploadCursor,
        image: &HostImage,
        budget_bytes: usize,
    ) -> Result<()> {
        self.staging.ensure_idle_for_write()?;
        let mut copy = CudaCopy {
            cuda,
            staging: &mut self.staging,
        };
        cursor.enqueue_with(&mut copy, image, budget_bytes)
    }

    /// Wait for the in-flight H2D slice submitted by [`Self::upload_enqueue`],
    /// verify the streaming XXH3-128 digest on the final slice, and commit
    /// cursor progress.
    pub(crate) fn upload_complete_slice(
        &mut self,
        cuda: &Cuda,
        cursor: &mut UploadCursor,
    ) -> Result<UploadSlice> {
        self.staging.ensure_idle_for_write()?;
        let mut copy = CudaCopy {
            cuda,
            staging: &mut self.staging,
        };
        cursor.complete_enqueued_with(&mut copy)
    }

    /// Send at most `budget_bytes` more of a prepared image, resuming exactly
    /// where the previous call stopped, and fence every H2D copy before
    /// returning.
    ///
    /// The budget splits the next physical piece if it ends inside one, so a
    /// slice never exceeds the request. Every successful return leaves no
    /// upload DMA outstanding: the shared pinned staging is safe for a victim
    /// park, and a caller may interleave real decode rounds between slices.
    /// An enqueue or fence error keeps [`HostTransfer::scatter`]'s drain
    /// semantics and marks the cursor terminal; the destination may hold a
    /// partial image and must be discarded.
    pub(crate) fn upload_advance(
        &mut self,
        cuda: &Cuda,
        cursor: &mut UploadCursor,
        image: &HostImage,
        budget_bytes: usize,
    ) -> Result<UploadSlice> {
        self.staging.ensure_idle_for_write()?;
        let mut copy = CudaCopy {
            cuda,
            staging: &mut self.staging,
        };
        cursor.advance_with(&mut copy, image, budget_bytes)
    }

    /// Accept a completed upload after its last slice was fenced.
    ///
    /// Refuses without I/O when the cursor failed or still has bytes to send,
    /// so publication cannot observe a partial image. A cursor that already
    /// finished is accepted again without another wait.
    pub(crate) fn upload_finish(&mut self, cuda: &Cuda, cursor: &mut UploadCursor) -> Result<()> {
        self.staging.ensure_idle_for_write()?;
        let mut copy = CudaCopy {
            cuda,
            staging: &mut self.staging,
        };
        cursor.finish_with(&mut copy)
    }

    /// Write one host image into a fresh logical placement: every plane's
    /// pages in logical token order, then the row at `row_va`.
    ///
    /// This is the synchronous caller's path over the same begin/advance/
    /// finish primitives: one full-plan slice, then its terminal fence. The
    /// image's shape and payload length are validated against this rank's
    /// geometry before the first write, and its streaming XXH3-128 digest is
    /// verified across the staged bytes before the upload completes. On an
    /// error the upload is drained, but the destination may already hold part
    /// of the image: it is not installable and the caller must discard it.
    #[allow(dead_code)] // synchronous compatibility entry point; serving uses the ticket
    pub(crate) fn scatter(
        &mut self,
        cuda: &Cuda,
        pages: &[u32],
        row_va: u64,
        image: &HostImage,
    ) -> Result<()> {
        let mut cursor = self.upload_begin(pages, row_va, image)?;
        let slice = self.upload_advance(cuda, &mut cursor, image, usize::MAX)?;
        debug_assert!(slice.done, "an unbounded upload must consume the plan");
        self.upload_finish(cuda, &mut cursor)
    }
}

/// Refuse a staging request before allocating it.
fn checked_staging_bytes(requested: usize) -> Result<usize> {
    if requested < MIN_STAGING_BYTES {
        bail!(
            "the host-transfer staging window must be at least {MIN_STAGING_BYTES} B, \
             not {requested} B"
        );
    }
    if requested > MAX_STAGING_BYTES {
        bail!(
            "the host-transfer staging window {requested} B exceeds the {} B bound",
            MAX_STAGING_BYTES
        );
    }
    Ok(requested)
}

/// Validate a source placement and build its exact image shape and copy plan.
fn prepare_gather(
    geometry: &Geometry,
    pages: &[u32],
    row_va: u64,
    chunk: usize,
) -> Result<(ImageShape, Vec<Piece>)> {
    let shape = geometry.shape(pages.len())?;
    let runs = geometry.checked_runs(pages, "source")?;
    let plan = geometry.plan(&runs, &shape, row_va, chunk)?;
    Ok((shape, plan))
}

/// Validate a destination placement and image, then build the write plan.
fn prepare_scatter(
    geometry: &Geometry,
    pages: &[u32],
    row_va: u64,
    image: &HostImage,
    chunk: usize,
) -> Result<Vec<Piece>> {
    let expected = geometry.shape(pages.len())?;
    if !expected.same_shape(&image.shape) {
        bail!(
            "host-transfer image shape {:?} does not match this rank's {:?}",
            image.shape,
            expected
        );
    }
    image.validate_layout()?;
    let runs = geometry.checked_runs(pages, "destination")?;
    geometry.plan(&runs, &image.shape, row_va, chunk)
}

/// The CPU-test entry point: validate, allocate and fill exactly as the
/// production gather does, over any [`CopyDevice`].
#[cfg(test)]
fn gather_image<D: CopyDevice + ?Sized>(
    copy: &mut D,
    geometry: &Geometry,
    pages: &[u32],
    row_va: u64,
    spare: Option<Vec<u8>>,
) -> Result<HostImage> {
    let (shape, plan) = prepare_gather(geometry, pages, row_va, copy.read_chunk())?;
    let mut image = HostImage::empty(shape, spare)?;
    let digest = gather_plan(copy, &plan, &mut image)?;
    image.seal_with_digest(digest)?;
    Ok(image)
}

/// The CPU-test entry point: validate and plan exactly as
/// [`HostTransfer::upload_begin`] does, over any [`CopyDevice`].
#[cfg(test)]
fn upload_cursor_image(
    geometry: &Geometry,
    pages: &[u32],
    row_va: u64,
    image: &HostImage,
    write_chunk: usize,
) -> Result<UploadCursor> {
    UploadCursor::prepare(geometry, pages, row_va, image, write_chunk)
}

/// The CPU-test entry point: validate, plan and write exactly as the
/// production scatter does, over any [`CopyDevice`].
#[cfg(test)]
fn scatter_image<D: CopyDevice + ?Sized>(
    copy: &mut D,
    geometry: &Geometry,
    pages: &[u32],
    row_va: u64,
    image: &HostImage,
) -> Result<()> {
    let mut cursor = UploadCursor::prepare(geometry, pages, row_va, image, copy.write_chunk())?;
    let slice = cursor.advance_with(copy, image, usize::MAX)?;
    debug_assert!(slice.done);
    cursor.finish_with(copy)
}

#[cfg(test)]
fn gather_plan<D: CopyDevice + ?Sized>(
    copy: &mut D,
    plan: &[Piece],
    image: &mut HostImage,
) -> Result<[u8; 16]> {
    copy.gather_plan(plan, image)
}

#[cfg(test)]
fn gather_plan_unbatched<D: CopyDevice + ?Sized>(
    copy: &mut D,
    plan: &[Piece],
    image: &mut HostImage,
) -> Result<[u8; 16]> {
    let mut hasher = xxhash_rust::xxh3::Xxh3::new();
    for piece in plan {
        let observed = copy.read(piece.len, piece.va, piece.site)?;
        // The plan is built plane-major then row, with each placement's runs
        // in logical order. Appending must continue at exactly the byte the
        // previous piece ended; anything else is a planner bug, not a copy to
        // paper over.
        if piece.logical != image.payload.len() {
            bail!(
                "host-transfer gather plan places byte {} after {} packed byte(s)",
                piece.logical,
                image.payload.len()
            );
        }
        // Feed the streaming XXH3 hasher while `observed` is hot in L1/L2
        // instead of re-reading the cold multi-hundred-MiB payload in `seal`.
        hasher.update(observed);
        image.payload.extend_from_slice(observed);
    }
    Ok(hasher.digest128().to_le_bytes())
}

fn enqueue_plan_hashing<D: CopyDevice + ?Sized>(
    copy: &mut D,
    plan: &[Piece],
    image: &HostImage,
    hasher: &mut xxhash_rust::xxh3::Xxh3,
) -> Result<usize> {
    if let Some(physical_pieces) = copy.enqueue_pinned_hashing(plan, image, hasher)? {
        return Ok(physical_pieces);
    }
    let mut physical_pieces = 0usize;
    for piece in plan {
        let src = &image.payload[piece.logical..piece.logical + piece.len];
        match copy.write_hashing(src, piece.va, hasher) {
            Ok(stripes) => {
                physical_pieces += stripes;
            }
            Err(error) => {
                // A write can fail after an earlier piece was enqueued. Drain
                // those copies before returning, so the caller can discard the
                // destination without DMA still landing in it. A failed drain is
                // reported with the original error, and the staging is poisoned
                // by `fence`; never ignore it and reuse the slots.
                return Err(match copy.fence() {
                    Ok(()) => error,
                    Err(drain) => error.context(format!(
                        "draining the partial host-transfer upload also failed: {drain:#}"
                    )),
                });
            }
        }
    }
    match copy.flush_writes() {
        Ok(flushed) => {
            physical_pieces += flushed;
        }
        Err(error) => {
            return Err(match copy.fence() {
                Ok(()) => error,
                Err(drain) => error.context(format!(
                    "draining the partial host-transfer upload also failed: {drain:#}"
                )),
            });
        }
    }
    Ok(physical_pieces)
}

#[cfg(test)]
mod precreated_handles_tests {
    use super::*;

    struct FakeHandleFactory {
        next_stream: u64,
        next_event: u64,
        calls: usize,
        fail_at: Option<usize>,
        created_streams: Vec<u64>,
        created_events: Vec<u64>,
        destroyed_streams: Vec<u64>,
        destroyed_events: Vec<u64>,
    }

    impl FakeHandleFactory {
        fn new(fail_at: Option<usize>) -> Self {
            Self {
                next_stream: 0x100,
                next_event: 0x200,
                calls: 0,
                fail_at,
                created_streams: Vec::new(),
                created_events: Vec::new(),
                destroyed_streams: Vec::new(),
                destroyed_events: Vec::new(),
            }
        }
    }

    impl HandleFactory for FakeHandleFactory {
        fn stream_create(&mut self) -> Result<u64> {
            let step = self.calls;
            self.calls += 1;
            if self.fail_at == Some(step) {
                anyhow::bail!("cuStreamCreate: out of memory (step {step})");
            }
            let h = self.next_stream;
            self.next_stream += 1;
            self.created_streams.push(h);
            Ok(h)
        }

        fn event_create_disable_timing(&mut self) -> Result<u64> {
            let step = self.calls;
            self.calls += 1;
            if self.fail_at == Some(step) {
                anyhow::bail!("cuEventCreate: out of memory (step {step})");
            }
            let h = self.next_event;
            self.next_event += 1;
            self.created_events.push(h);
            Ok(h)
        }

        fn stream_destroy(&mut self, stream: u64) {
            self.destroyed_streams.push(stream);
        }

        fn event_destroy(&mut self, event: u64) {
            self.destroyed_events.push(event);
        }
    }

    #[test]
    fn host_transfer_handles_create_and_rollback_every_partial_failure() {
        let mut ok_factory = FakeHandleFactory::new(None);
        let handles = HostTransferHandles::create_with(&mut ok_factory).expect("handles created");
        assert_eq!(ok_factory.calls, 8);
        assert_eq!(ok_factory.created_streams, vec![0x100, 0x101]);
        assert_eq!(
            ok_factory.created_events,
            vec![0x200, 0x201, 0x202, 0x203, 0x204, 0x205]
        );
        assert!(ok_factory.destroyed_streams.is_empty());
        assert!(ok_factory.destroyed_events.is_empty());
        assert_eq!(handles.read_stream, 0x100);
        assert_eq!(handles.read_events, [0x200, 0x201]);
        assert_eq!(handles.source_event, 0x202);
        assert_eq!(handles.write_source_event, 0x203);
        assert_eq!(handles.write_stream, 0x101);
        assert_eq!(handles.write_events, [0x204, 0x205]);

        let staging = HostTransfer::staging_from_handles(vec![0u8; 64], handles);
        assert_eq!(staging.read_stream, handles.read_stream);
        assert_eq!(staging.read_events, handles.read_events);
        assert_eq!(staging.source_event, handles.source_event);
        assert_eq!(staging.write_source_event, handles.write_source_event);
        assert_eq!(staging.write_stream, handles.write_stream);
        assert_eq!(staging.write_events, handles.write_events);

        for fail_step in 0..8usize {
            let mut factory = FakeHandleFactory::new(Some(fail_step));
            let err =
                HostTransferHandles::create_with(&mut factory).expect_err("injected OOM must fail");
            assert!(
                err.to_string().contains("host-transfer"),
                "step {fail_step}: {err:#}"
            );
            assert_eq!(
                factory.destroyed_streams, factory.created_streams,
                "step {fail_step}: every created stream must be destroyed on error"
            );
            assert_eq!(
                factory.destroyed_events, factory.created_events,
                "step {fail_step}: every created event must be destroyed on error"
            );
        }
    }
}

#[cfg(test)]
mod pool_tests;
#[cfg(test)]
mod tests;
