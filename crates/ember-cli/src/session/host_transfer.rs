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
    /// 1's, ..., then the row. Each physical run crosses no plane boundary,
    /// and a run (or the row) longer than `chunk` is split rather than
    /// allocated around.
    fn plan(
        &self,
        runs: &[PageRun],
        shape: &ImageShape,
        row_va: u64,
        chunk: usize,
    ) -> Result<Vec<Piece>> {
        if chunk == 0 {
            bail!("a host-transfer copy chunk must be nonzero");
        }
        let pages = u64::try_from(shape.whole_pages)
            .context("a host-transfer page count does not fit u64")?;
        let mut pieces = Vec::with_capacity(
            self.planes
                .len()
                .saturating_mul(runs.len())
                .saturating_add(self.row_bytes.div_ceil(chunk)),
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
                    let len = left.min(chunk);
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

/// One rank's packed logical image: plane-major page bytes in token order,
/// then the whole continuation row.
///
/// The image holds no physical placement and no endpoint. It is private to one
/// rank of one boot; the cache owns the key, origin and generation that let a
/// later admission use it.
pub(crate) struct HostImage {
    shape: ImageShape,
    payload: Vec<u8>,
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
    fn empty(shape: ImageShape, spare: Option<Vec<u8>>) -> Result<Self> {
        let bytes = usize::try_from(shape.bytes()?)
            .context("a host-transfer image does not fit the host address space")?;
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
            payload,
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
            payload,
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

    /// Host bytes the payload allocation occupies: its capacity, which a
    /// recycled buffer may hold above the packed length.
    pub(crate) fn footprint(&self) -> usize {
        self.payload.capacity()
    }

    /// Give up the image and keep its payload allocation for a later gather.
    pub(crate) fn into_payload(self) -> Vec<u8> {
        self.payload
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

    /// Re-check the image before it is written anywhere: its payload is
    /// exactly the shape's byte count and still hashes to its recorded digest.
    fn validate(&self) -> Result<()> {
        let bytes = usize::try_from(self.shape.bytes()?)
            .context("a host-transfer image does not fit the host address space")?;
        if self.payload.len() != bytes {
            bail!(
                "host-transfer image holds {} byte(s), its shape needs {bytes}",
                self.payload.len()
            );
        }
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
/// [`HostTransfer::upload_begin`] validates the image shape, payload digest,
/// destination ids and ranges once; [`HostTransfer::upload_advance`] then
/// checks only the recorded pointer/length/digest identity of that same image
/// and the cursor state, so no digest is rehashed and no payload is copied per
/// slice.
///
/// Every successful advance waits all the H2D copies it enqueued before
/// returning, so the one pinned staging window is safe to reuse for a victim
/// park between slices and no DMA outlives the call that started it. A failure
/// while enqueueing drains exactly as [`HostTransfer::scatter`] does; the
/// destination is then a mixture of old and new bytes and must be discarded.
/// A failed cursor never resumes: later advances and finishes are refused, so
/// a consumed piece cannot be copied twice.
#[derive(Debug)]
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
    image_ptr: usize,
    image_len: usize,
    /// The digest validated at preparation is a second, cheap identity check:
    /// it catches a different image that happens to reuse the payload
    /// allocation, without rehashing the payload on every slice.
    image_digest: [u8; 16],
    failed: bool,
    finished: bool,
    /// Every copy this cursor enqueued has been fenced. It is set only after
    /// an advance's terminal fence succeeds.
    fenced: bool,
    /// Reused list of split physical pieces for one slice. It holds no image
    /// bytes, only addresses and lengths.
    scratch: Vec<Piece>,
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
            failed: false,
            finished: false,
            fenced: true,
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
            failed: false,
            finished: false,
            fenced: true,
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
    #[cfg_attr(not(test), allow(dead_code))]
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

    /// Send the next `budget_bytes` bytes, split at the physical-copy
    /// boundaries the one-time plan recorded, and wait every enqueued H2D
    /// copy before returning.
    fn advance_with<D: CopyDevice + ?Sized>(
        &mut self,
        copy: &mut D,
        image: &HostImage,
        budget_bytes: usize,
    ) -> Result<UploadSlice> {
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
        if let Err(error) = write_plan(copy, &self.scratch, image) {
            self.failed = true;
            self.fenced = false;
            return Err(error);
        }
        self.next_piece = next_piece;
        self.next_offset = next_offset;
        self.uploaded_bytes = expected;
        self.pieces_sent += self.scratch.len();
        self.slices += 1;
        self.worst_slice_bytes = self.worst_slice_bytes.max(bytes);
        self.fenced = true;
        Ok(UploadSlice {
            bytes,
            pieces: self.scratch.len(),
            done: self.is_done(),
        })
    }

    fn finish_with<D: CopyDevice + ?Sized>(&mut self, copy: &mut D) -> Result<()> {
        if self.failed {
            bail!("a failed host-transfer upload cannot finish");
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
    fn read(&mut self, len: usize, va: u64, site: CopySite) -> Result<&[u8]>;

    /// Gather the whole copy plan into `image`, returning the streaming
    /// XXH3-128 digest of the logical payload. Production CUDA staging
    /// overrides this with double-buffered batched D2H packing; CPU stand-ins
    /// inherit the per-piece `read` loop.
    fn gather_plan(&mut self, plan: &[Piece], image: &mut HostImage) -> Result<[u8; 16]> {
        gather_plan_unbatched(self, plan, image)
    }

    /// Stage `src` into a bounded slot and enqueue its H2D copy to `va`.
    fn write(&mut self, src: &[u8], va: u64) -> Result<()>;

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
    write_stream: u64,
    write_events: [u64; 2],
    write_pending: [bool; 2],
    /// Bytes packed into each H2D half since its last fence/sync. Consecutive
    /// pieces pack into one 32 MiB half until the next piece would overflow
    /// it, avoiding a `cuEventSynchronize` every two fragmented pieces.
    write_used: [usize; 2],
    write_cursor: usize,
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
}

impl<Buffer> Drop for Staging<Buffer> {
    fn drop(&mut self) {
        // A faulted window, or one with a copy still pending, may still be
        // read or written by DMA whose event wait did not run. Freeing it
        // would hand the driver memory that can be reused under an in-flight
        // copy. Leak this one bounded allocation instead.
        let h2d_pending = self.write_pending.iter().any(|pending| *pending)
            || self.write_used.iter().any(|used| *used > 0);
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
        if !in_flight {
            // SAFETY: `pinned` is initialized in every constructor and `Drop`
            // runs once; the ManuallyDrop wrapper never dropped it before.
            unsafe { ManuallyDrop::drop(&mut self.pinned) };
        }
    }
}

/// Target byte budget per double-buffered D2H plane batch (4 MiB).
///
/// Caps multi-piece batches below a full 32 MiB staging half so:
/// - a 32 MiB park splits into 8 double-buffered batches (87.5% DMA/CPU overlap
///   instead of 0%) while still collapsing 512 fragmented pieces to 8 syncs
///   (64x fewer `cuEventSynchronize` stalls);
/// - each batch stays within CPU L3/DDIO cache capacity during host-side
///   sentinel verification, hashing and payload copy;
/// - single contiguous runs larger than 4 MiB still pass through in one piece
///   up to `chunk` bytes.
const READ_BATCH_TARGET: usize = 4 << 20;

/// Partition a contiguous slice of [`CopySite::Plane`] pieces into batches
/// targeting [`READ_BATCH_TARGET`] bytes (capped at `chunk`). Each returned
/// range names a non-empty batch whose total byte length is `<= chunk`, packed
/// into `out_pieces` with half-relative offsets starting at 0 for each batch.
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
        if offset > 0 && offset + piece.len > batch_cap {
            out_ranges.push((batch_start..out_pieces.len(), batch_logical));
            batch_start = out_pieces.len();
            batch_logical = piece.logical;
            offset = 0;
        }
        out_pieces.push(super::readback::D2hBatchPiece {
            va: piece.va,
            offset,
            len: piece.len,
        });
        offset += piece.len;
    }
    if out_pieces.len() > batch_start {
        out_ranges.push((batch_start..out_pieces.len(), batch_logical));
    }
    Ok(())
}

/// Gather a full host-transfer copy plan through a pinned staging buffer using
/// double-buffered batched D2H transfers for [`CopySite::Plane`] segments and
/// single-fence double-copy [`Site::ParkStateRow`] settlement for row pieces.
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
    *quiesced = true;
    let mut hasher = xxhash_rust::xxh3::Xxh3::new();
    let mut packed_pieces: Vec<super::readback::D2hBatchPiece> = Vec::new();
    let mut batch_ranges: Vec<(std::ops::Range<usize>, usize)> = Vec::new();
    let mut i = 0usize;
    while i < plan.len() {
        if plan[i].site == CopySite::Plane {
            let mut j = i + 1;
            while j < plan.len() && plan[j].site == CopySite::Plane {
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
            hasher.update(observed);
            image.payload.extend_from_slice(observed);
            i += 1;
        }
    }
    Ok(hasher.digest128().to_le_bytes())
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
        let cuda = self.cuda;
        let staging = &mut *self.staging;
        staging.ensure_live()?;
        let chunk = staging.write_chunk();
        if src.len() > chunk {
            bail!(
                "a {} B host-transfer write exceeds the {chunk} B staging half",
                src.len()
            );
        }
        if src.is_empty() {
            return Ok(());
        }
        let Staging {
            pinned,
            write_stream,
            write_events,
            write_pending,
            write_used,
            write_cursor,
            faulted,
            ..
        } = staging;
        let write_stream = *write_stream;
        let step = plan_write_half_step(write_used, write_pending, *write_cursor, src.len(), chunk);
        if let Some(old_half) = step.flush_half {
            // Mark the full half pending before recording its event: if the
            // record fails, copies packed into it may already be in flight.
            write_pending[old_half] = true;
            if let Err(error) = cuda.event_record(write_events[old_half], write_stream) {
                if cuda.stream_sync(write_stream).is_ok() {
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
            if let Err(error) = cuda.event_sync(write_events[wait_half]) {
                *faulted = true;
                fault_stop("host-transfer H2D slot");
                return Err(error.context("waiting for a host-transfer H2D slot"));
            }
            write_pending[wait_half] = false;
            write_used[wait_half] = 0;
        }
        let half = step.target_half;
        let offset = step.offset;
        {
            let at = (if half == 0 { 0 } else { chunk }) + offset;
            // SAFETY: chunk is half the pinned extent; offset + src.len() <= chunk,
            // so `at..at + src.len()` lies inside `half`, disjoint from earlier
            // packed pieces (`base..base + offset`) and from the other half, and
            // `step.sync_half` fenced any prior DMA on `half` before `offset`
            // reset to 0.
            let slot =
                unsafe { std::slice::from_raw_parts_mut(pinned.as_mut_ptr().add(at), src.len()) };
            slot.copy_from_slice(src);
            if let Err(error) = cuda.copy_htod_async(write_stream, va, slot) {
                // Treat the enqueue as possibly half-done: drain this stream.
                // If that fails, an unknown copy may still be in flight.
                if cuda.stream_sync(write_stream).is_ok() {
                    write_pending.fill(false);
                    write_used.fill(0);
                } else {
                    *faulted = true;
                    fault_stop("host-transfer H2D enqueue drain");
                }
                return Err(error.context("enqueueing a host-transfer H2D copy"));
            }
        }
        write_used[half] = offset + src.len();
        Ok(())
    }

    fn fence(&mut self) -> Result<()> {
        let cuda = self.cuda;
        let staging = &mut *self.staging;
        staging.ensure_live()?;
        let Staging {
            write_stream,
            write_events,
            write_pending,
            write_used,
            write_cursor,
            faulted,
            ..
        } = staging;
        let write_stream = *write_stream;
        let active = *write_cursor;
        if write_used[active] > 0 && !write_pending[active] {
            write_pending[active] = true;
            if let Err(error) = cuda.event_record(write_events[active], write_stream) {
                if cuda.stream_sync(write_stream).is_ok() {
                    write_pending.fill(false);
                    write_used.fill(0);
                } else {
                    *faulted = true;
                    fault_stop("host-transfer H2D fence record drain");
                }
                return Err(error.context("recording a host-transfer H2D fence event"));
            }
        }
        for half in 0..2 {
            if write_pending[half] {
                if let Err(error) = cuda.event_sync(write_events[half]) {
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

    #[cfg(test)]
    fn read_chunk(&self) -> usize {
        self.staging.read_chunk()
    }

    #[cfg(test)]
    fn write_chunk(&self) -> usize {
        self.staging.write_chunk()
    }
}

/// A rank's reusable transfer engine: one bounded pinned allocation, its
/// streams and events, and the geometry every image on this rank uses.
pub(crate) struct HostTransfer {
    geometry: Geometry,
    staging: Staging,
}

impl HostTransfer {
    /// Allocate the one staging window this rank reuses for every park and
    /// return. `staging_bytes` is the total pinned allocation (two halves per
    /// direction), refused when zero, tiny or above [`MAX_STAGING_BYTES`].
    pub(crate) fn new(
        cuda: &Cuda,
        planes: &[KvPlane],
        page_tokens: u32,
        row_bytes: usize,
        staging_bytes: usize,
    ) -> Result<Self> {
        let staging_bytes = checked_staging_bytes(staging_bytes)?;
        let geometry = Geometry::new(planes, page_tokens, row_bytes)?;
        geometry.shape(0)?;
        let pinned = Pinned::new(staging_bytes).context("allocating the host-transfer staging")?;
        let mut streams: Vec<u64> = Vec::new();
        let mut events: Vec<u64> = Vec::new();
        // `?` before this closure's `Ok` would otherwise drop handles the
        // driver still owns. Track every handle made so a failed construction
        // releases exactly the set it created.
        let built = (|| -> Result<Self> {
            let read_stream = cuda
                .stream_create()
                .context("creating the host-transfer D2H stream")?;
            streams.push(read_stream);
            let read_event0 = cuda
                .event_create_disable_timing()
                .context("creating the host-transfer D2H event")?;
            events.push(read_event0);
            let read_event1 = cuda
                .event_create_disable_timing()
                .context("creating the host-transfer D2H event")?;
            events.push(read_event1);
            let source_event = cuda
                .event_create_disable_timing()
                .context("creating the host-transfer source event")?;
            events.push(source_event);
            let write_stream = cuda
                .stream_create()
                .context("creating the host-transfer H2D stream")?;
            streams.push(write_stream);
            let write_event0 = cuda
                .event_create_disable_timing()
                .context("creating a host-transfer H2D event")?;
            events.push(write_event0);
            let write_event1 = cuda
                .event_create_disable_timing()
                .context("creating a host-transfer H2D event")?;
            events.push(write_event1);
            Ok(Self {
                geometry,
                staging: Staging {
                    pinned: ManuallyDrop::new(pinned),
                    read_stream,
                    read_events: [read_event0, read_event1],
                    read_pending: [false; 2],
                    source_event,
                    write_stream,
                    write_events: [write_event0, write_event1],
                    write_pending: [false; 2],
                    write_used: [0; 2],
                    write_cursor: 0,
                    faulted: false,
                },
            })
        })();
        match built {
            Ok(engine) => Ok(engine),
            Err(error) => {
                for event in events {
                    let _ = cuda.event_destroy(event);
                }
                for stream in streams {
                    let _ = cuda.stream_destroy(stream);
                }
                Err(error)
            }
        }
    }

    /// The exact pinned bytes this rank holds: the one staging allocation.
    pub(crate) fn bounded_pinned_bytes(&self) -> usize {
        self.staging.pinned.len()
    }

    /// Exact image bytes for `pages` whole pages at this rank's geometry.
    pub(crate) fn payload_bytes(&self, pages: usize) -> Result<u64> {
        image_bytes(&self.geometry.planes, pages, self.geometry.row_bytes)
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
    pub(crate) fn gather(
        &mut self,
        cuda: &Cuda,
        pages: &[u32],
        row_va: u64,
        source_stream: Option<u64>,
        spare: Option<Vec<u8>>,
    ) -> Result<HostImage> {
        self.staging.ensure_live()?;
        let chunk = self.staging.read_chunk();
        let (shape, plan) = prepare_gather(&self.geometry, pages, row_va, chunk)?;
        let mut image = HostImage::empty(shape, spare)?;
        if let Some(stream) = source_stream {
            // The D2H stream waits for exactly the caller-named stream's
            // earlier work. The event is recorded once and consumed by that
            // wait, so the D2H event below is never re-recorded while a wait
            // on it is outstanding.
            cuda.event_record(self.staging.source_event, stream)?;
            cuda.stream_wait_event(self.staging.read_stream, self.staging.source_event)?;
        }
        let digest = {
            let mut copy = CudaCopy {
                cuda,
                staging: &mut self.staging,
            };
            gather_plan(&mut copy, &plan, &mut image)?
        };
        image.seal_with_digest(digest)?;
        Ok(image)
    }

    /// Validate one host image and destination placement once and build a
    /// resumable upload cursor over this rank's staging geometry.
    ///
    /// This runs the same shape, digest, duplicate-id and range checks as
    /// [`HostTransfer::scatter`] and allocates only the piece plan. It moves no
    /// image bytes and issues no device I/O. The caller keeps the image and the
    /// destination placement exclusive for the cursor's lifetime.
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
        self.staging.ensure_live()?;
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
        self.staging.ensure_live()?;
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
    /// image's shape and digest are validated against this rank's geometry
    /// before the first write. On an error the upload is drained, but the
    /// destination may already hold part of the image: it is not installable
    /// and the caller must discard it.
    #[allow(dead_code)]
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
    image.validate()?;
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

fn gather_plan<D: CopyDevice + ?Sized>(
    copy: &mut D,
    plan: &[Piece],
    image: &mut HostImage,
) -> Result<[u8; 16]> {
    copy.gather_plan(plan, image)
}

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

fn write_plan<D: CopyDevice + ?Sized>(
    copy: &mut D,
    plan: &[Piece],
    image: &HostImage,
) -> Result<()> {
    for piece in plan {
        let src = &image.payload[piece.logical..piece.logical + piece.len];
        if let Err(error) = copy.write(src, piece.va) {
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
    copy.fence()
}

#[cfg(test)]
mod tests;
