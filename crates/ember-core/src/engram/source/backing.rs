//! Row-source backing: the weight-plane mapping, hugetlb plane and
use super::*;
/// A read-only memory mapping of one plane.
///
/// `ptr..ptr+len` is the whole mapping and `map_start` is the file offset it
/// begins at (page aligned). The mapping is `PROT_READ | MAP_PRIVATE`, so rows
/// are served by page-cache faults instead of `pread`s. `len` is the mapped
/// length, not the plane length: it covers the plane's `base..base+len` plus
/// the partial pages on either side. The file descriptor is not held: on POSIX
/// a mapping outlives the descriptor it was created from.
#[derive(Debug)]
pub(super) struct MappedPlane {
    ptr: *mut libc::c_void,
    len: usize,
    pub(super) map_start: u64,
    /// The mapped file's `(st_dev, st_ino)`: the identity of the page-cache
    /// pages behind the mapping, shared by every `mmap` of the same file.
    file: (u64, u64),
    /// Whether the boot's resident pass read every byte of this mapping.
    ///
    /// A request then reads rows through populated page tables, so the row
    /// cache would only add a second copy and a first-use insert of its own.
    /// The pass sets this after its last chunk; a mapping it did not finish
    /// (skipped, cancelled, failed) stays false and the cache is unchanged.
    populated: AtomicBool,
    /// Whether this mapping itself was `mlock`ed over its entire plane extent.
    locked: AtomicBool,
    /// Shared lock-completion flag from an owner rank's `LockHold` when this
    /// mapping shares page-cache pages pinned by another rank (`PageLock::Shared`).
    /// The owner sets it only after locking 100% of every plane and clears it in
    /// `LockHold::drop` before its owner mappings unmap.
    shared_locked: std::sync::OnceLock<std::sync::Arc<AtomicBool>>,
}

// SAFETY: `MappedPlane` owns a read-only `MAP_PRIVATE` mapping. Moving it to
// another thread moves only the base pointer, length, and file offset; the
// mapping is process-wide and `munmap` runs once, in `Drop`, on whichever
// thread drops the last `Arc`. No thread can write through it or alias it
// mutably.
unsafe impl Send for MappedPlane {}
// SAFETY: `&MappedPlane` exposes only `copy` (reads the mapping into a fresh
// `Vec`) and the residency/lock helpers on `MappedWeights`, which read page
// state and take locks on the mapping; all are safe to run concurrently with
// each other and with the owner's `Drop` absent the `Arc` invariant that keeps
// the last reader alive. The bytes are immutable for the mapping's life.
unsafe impl Sync for MappedPlane {}

impl Drop for MappedPlane {
    fn drop(&mut self) {
        // SAFETY: `ptr` and `len` are exactly the values `mmap` returned.
        unsafe {
            libc::munmap(self.ptr, self.len);
        }
    }
}

impl MappedPlane {
    /// Whether the resident pass finished this mapping.
    fn is_populated(&self) -> bool {
        self.populated.load(Ordering::Acquire)
    }

    /// Publish that the resident pass read every byte of this mapping.
    fn mark_populated(&self) {
        self.populated.store(true, Ordering::Release);
    }

    /// Whether every page of this mapping is pinned in RAM by `mlock(2)` (either
    /// directly on this mapping or via a live owner rank's `LockHold`), so a
    /// gather over it cannot take a major page fault.
    fn is_locked(&self) -> bool {
        self.locked.load(Ordering::Acquire)
            || self
                .shared_locked
                .get()
                .is_some_and(|flag| flag.load(Ordering::Acquire))
    }

    /// Publish that this mapping itself has been `mlock`ed in full.
    fn mark_locked(&self) {
        self.locked.store(true, Ordering::Release);
    }

    /// Attach a live owner rank's lock-completion flag for a `PageLock::Shared`
    /// mapping covering the same file extent.
    fn attach_shared_lock(&self, flag: std::sync::Arc<AtomicBool>) {
        let _ = self.shared_locked.set(flag);
    }

    /// Copy plane bytes `offset..offset+len` (plane-relative, where the plane
    /// starts at `base`) out of the mapping. `Backing::read` has already
    /// checked that the range is inside the plane; this checks it again against
    /// the *mapping* extent, with checked arithmetic, because a release build
    /// must not turn a bad offset into a slice past the `mmap`.
    /// The mapped byte range for `offset..offset+len` of a plane at `base`.
    ///
    /// Checked against the mapping's own extent, not the plane's: `mmap`
    /// rounds out to whole pages, and a release build must not turn a bad
    /// plane offset into a slice past the allocation.
    fn span(&self, base: u64, offset: u64, len: u64) -> Result<(usize, usize)> {
        let start = base
            .checked_sub(self.map_start)
            .and_then(|lead| lead.checked_add(offset))
            .and_then(|start| usize::try_from(start).ok())
            .ok_or_else(|| {
                Error::Container(format!(
                    "engram plane read at plane offset {offset} does not fit the mapping"
                ))
            })?;
        let len = usize::try_from(len).map_err(|_| {
            Error::Container(format!("engram plane read length {len} does not fit usize"))
        })?;
        let end = start.checked_add(len).ok_or_else(|| {
            Error::Container("engram plane read range overflows usize".to_string())
        })?;
        if end > self.len {
            return Err(Error::Container(format!(
                "engram plane read [{start}, {end}) exceeds its {} B mapping",
                self.len
            )));
        }
        Ok((start, len))
    }

    fn copy(&self, base: u64, offset: u64, len: u64) -> Result<Vec<u8>> {
        let (start, len) = self.span(base, offset, len)?;
        // SAFETY: `start..start+len` is inside the mapping `mmap` returned and
        // which lives until `MappedPlane::drop`; `self.ptr` is that mapping's
        // base and the mapping is read-only for its whole life.
        let bytes = unsafe { std::slice::from_raw_parts((self.ptr as *const u8).add(start), len) };
        Ok(bytes.to_vec())
    }

    /// Copy one plane range straight into `dst`, with no intermediate `Vec`.
    fn copy_into(&self, base: u64, offset: u64, dst: &mut [u8]) -> Result<()> {
        let (start, len) = self.span(base, offset, dst.len() as u64)?;
        debug_assert_eq!(len, dst.len());
        // SAFETY: `start..start+len` is inside the mapping `mmap` returned and
        // which lives until `MappedPlane::drop`; `self.ptr` is that mapping's
        // base, `dst` is a distinct live slice, and the mapping is read-only
        // for its whole life.
        let bytes = unsafe { std::slice::from_raw_parts((self.ptr as *const u8).add(start), len) };
        dst.copy_from_slice(bytes);
        Ok(())
    }

    /// Borrow the entire mapped plane `[base, base+len)` as one read-only byte
    /// slice after validating its bounds once against the `mmap` extent.
    pub(super) fn plane_slice(&self, base: u64, len: u64) -> Option<&[u8]> {
        let (start, len) = self.span(base, 0, len).ok()?;
        // SAFETY: `span` validated `start + len <= self.len`, so the byte
        // range lies entirely inside the live read-only `mmap` backing `self`.
        Some(unsafe { std::slice::from_raw_parts((self.ptr as *const u8).add(start), len) })
    }
}

/// Bytes per hugetlb page the resident scales plane asks for.
/// `MAP_HUGE_2MB` selects this size from the host pool; a host that reserves
/// only 1 GiB pages refuses the mapping and takes the heap fallback. 1 GiB
/// pages would need a different `MAP_HUGE_*` flag and alignment, and are not
/// this switch.
const HUGE_PAGE_BYTES: usize = 2 << 20;

/// `MAP_HUGE_2MB`, the `(page size << MAP_HUGE_SHIFT)` half of the
/// `MAP_HUGETLB` flag pair. Spelled here so the mapping does not depend on
/// the libc crate naming it.
const MAP_HUGE_2MB: libc::c_int = 21 << 26;

/// A whole plane in 2 MiB hugetlb pages.
///
/// The scales plane is anonymous RAM, so `MAP_HUGETLB` can back its copy; the
/// weight plane is a file mapping and cannot. `len` is the plane length and
/// `map_len` its length rounded up to whole huge pages: the tail of the last
/// page is outside the plane and no reader addresses it.
pub(super) struct HugePlane {
    ptr: *mut libc::c_void,
    len: usize,
    map_len: usize,
}

// SAFETY: `HugePlane` owns one anonymous mapping. Moving it to another thread
// moves the base pointer and lengths; `Drop` unmaps it once, on whichever
// thread drops the last `Arc`. After `make_scales_resident` fills it, the type
// is only ever shared behind `Arc`, and `as_mut_slice` needs `&mut self`,
// which no `Arc` hands out.
unsafe impl Send for HugePlane {}
// SAFETY: `&HugePlane` exposes only `Deref` reads of bytes already written by
// `make_scales_resident`; no method mutates through `&self`.
unsafe impl Sync for HugePlane {}

impl std::fmt::Debug for HugePlane {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HugePlane")
            .field("len", &self.len)
            .field("map_len", &self.map_len)
            .finish()
    }
}

impl Drop for HugePlane {
    fn drop(&mut self) {
        // SAFETY: `ptr` and `map_len` are exactly the values `mmap` returned
        // in `with_flags`, which checked `ptr != MAP_FAILED`.
        unsafe {
            libc::munmap(self.ptr, self.map_len);
        }
    }
}

impl HugePlane {
    /// Reserve `len` bytes in 2 MiB pages, or `None` when the pool cannot
    /// serve it. `None` covers every refusal — no free pages, a kernel or
    /// seccomp policy without `MAP_HUGETLB`, or a length that cannot be
    /// rounded up without overflowing — because the caller has the heap copy
    /// to fall back on and a short pool must not fail a boot.
    pub(super) fn new(len: usize) -> Option<Self> {
        #[cfg(target_os = "linux")]
        {
            Self::with_flags(
                len,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_HUGETLB | MAP_HUGE_2MB,
            )
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = len;
            None
        }
    }

    /// The mapping constructor with the mapping flags supplied. Production
    /// always asks for 2 MiB pages ([`Self::new`]); the test on a host with
    /// no hugepage pool passes plain anonymous flags to exercise the
    /// page-rounding, fill and read-back path itself.
    pub(super) fn with_flags(len: usize, flags: libc::c_int) -> Option<Self> {
        if len == 0 {
            return None;
        }
        let map_len = len.checked_add(HUGE_PAGE_BYTES - 1)? / HUGE_PAGE_BYTES * HUGE_PAGE_BYTES;
        // SAFETY: a null hint lets the kernel place a mapping of `map_len`
        // bytes, a whole number of 2 MiB pages; `MAP_ANONYMOUS` takes no
        // descriptor. The result is checked before use.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                map_len,
                libc::PROT_READ | libc::PROT_WRITE,
                flags,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return None;
        }
        Some(Self { ptr, len, map_len })
    }

    /// The plane's bytes, for the one copy that fills it.
    ///
    /// `&mut self` is the only way to reach them while the plane is private:
    /// `make_scales_resident` fills the mapping and only then wraps it in an
    /// `Arc`, after which every reader sees a frozen plane.
    pub(super) fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `ptr` is the base of a live `map_len`-byte mapping and
        // `len <= map_len`; `&mut self` excludes every other reference to
        // these bytes, and the mapping is writable for its whole life.
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.len) }
    }
}

impl std::ops::Deref for HugePlane {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // SAFETY: as `as_mut_slice`: `len <= map_len` bytes of the live
        // mapping, whose bytes `make_scales_resident` filled before the plane
        // was published.
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }
}

#[derive(Debug)]
pub(super) enum Backing {
    /// The whole plane in memory. Shared so a read-ahead fork does not copy
    /// the resident scales plane (2.9 GiB per table on the DSV41 package).
    Ram(std::sync::Arc<Vec<u8>>),
    /// The whole plane in 2 MiB hugetlb pages. Only the scales plane takes
    /// this arm (`EMBER_ENGRAM_SCALES_HUGETLB`): the weight plane is a file
    /// mapping, which `MAP_HUGETLB` cannot back. Shared across forks.
    Huge(std::sync::Arc<HugePlane>),
    /// The plane is `base..base+len` inside one open file, read positionally.
    Disk { file: File, base: u64, len: u64 },
    /// The plane is `base..base+len` inside a read-only mapping of its file.
    /// Rows are copied out of page cache; no file read is issued.
    Mapped {
        map: std::sync::Arc<MappedPlane>,
        base: u64,
        len: u64,
    },
    /// The plane is read through an unbuffered positional handle. Payload-2
    /// Engram planes use this so the 196.6 GB weight table never enters a boot
    /// image and never evicts the weight-upload page cache.
    Direct {
        reader: crate::direct_io::DirectReader,
        base: u64,
        len: u64,
    },
}

impl Backing {
    /// Map `base..base+len` of `file` read-only. The mapping is page aligned,
    /// so an unaligned plane offset maps the bytes before it too. An empty
    /// plane needs no mapping and becomes an empty RAM plane (`mmap` refuses a
    /// zero length).
    pub(super) fn map_plane(file: &File, base: u64, len: u64) -> Result<Self> {
        if len == 0 {
            return Ok(Backing::Ram(std::sync::Arc::new(Vec::new())));
        }
        let page = page_size();
        let map_start = base & !(page - 1);
        let map_len = (base - map_start)
            .checked_add(len)
            .ok_or_else(|| Error::Container("engram plane mapping overflows u64".to_string()))?;
        let map_len = usize::try_from(map_len).map_err(|_| {
            Error::Container(format!(
                "engram plane mapping of {map_len} B does not fit the host address space"
            ))
        })?;
        let file_offset = libc::off_t::try_from(map_start).map_err(|_| {
            Error::Container(format!(
                "engram plane file offset {map_start} does not fit off_t"
            ))
        })?;
        let identity = file
            .metadata()
            .map_err(|error| Error::Container(format!("engram plane fstat failed: {error}")))?;
        // SAFETY: `file` is open read-only, the offset is page aligned and the
        // length is within `off_t`/`usize`; the result is checked below.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                map_len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                std::os::unix::io::AsRawFd::as_raw_fd(file),
                file_offset,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(Error::Container(format!(
                "engram plane mmap [{map_start}, +{map_len}) failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        Ok(Backing::Mapped {
            map: std::sync::Arc::new(MappedPlane {
                ptr,
                len: map_len,
                map_start,
                file: (
                    std::os::unix::fs::MetadataExt::dev(&identity),
                    std::os::unix::fs::MetadataExt::ino(&identity),
                ),
                populated: AtomicBool::new(false),
                locked: AtomicBool::new(false),
                shared_locked: std::sync::OnceLock::new(),
            }),
            base,
            len,
        })
    }

    pub(super) fn len(&self) -> u64 {
        match self {
            Backing::Ram(bytes) => bytes.len() as u64,
            Backing::Huge(bytes) => bytes.len() as u64,
            Backing::Disk { len, .. } => *len,
            Backing::Mapped { len, .. } => *len,
            Backing::Direct { len, .. } => *len,
        }
    }

    /// Read `len` bytes at `offset` inside the plane, refusing a short read.
    pub(super) fn read(&mut self, offset: u64, len: u64, plane: &str, layer: u32) -> Result<Vec<u8>> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| Error::Container("engram plane read overflows u64".to_string()))?;
        if end > self.len() {
            return Err(Error::Container(format!(
                "engram table {layer} {plane} read [{offset}, {end}) exceeds its {} B",
                self.len()
            )));
        }
        match self {
            Backing::Ram(bytes) => Ok(bytes[offset as usize..end as usize].to_vec()),
            Backing::Huge(bytes) => Ok(bytes[offset as usize..end as usize].to_vec()),
            Backing::Mapped { map, base, .. } => map.copy(*base, offset, len),
            Backing::Disk { file, base, .. } => {
                let mut buf = vec![0u8; len as usize];
                let got = file
                    .read_at(&mut buf, *base + offset)
                    .map_err(|e| Error::Container(format!("engram plane pread: {e}")))?;
                if got as u64 != len {
                    return Err(Error::Container(format!(
                        "engram table {layer} {plane} short read at plane offset {offset}: \
                         {got} of {len} B"
                    )));
                }
                Ok(buf)
            }
            Backing::Direct { reader, base, .. } => {
                let mut buf = vec![0u8; len as usize];
                reader
                    .read_exact_at(*base + offset, &mut buf)
                    .map_err(|e| Error::Container(format!("engram plane pread: {e}")))?;
                Ok(buf)
            }
        }
    }

    /// Read `len` bytes at plane offset `offset` straight into `dst`.
    ///
    /// This is the staging loop's copy form: the caller owns one compact
    /// position of output, so a per-row `Vec` would allocate once per row and
    /// then copy the bytes a second time. Every backing refuses a range that
    /// is not exactly `dst.len()`, so a short read cannot fill a frame with
    /// bytes a previous launch left there.
    pub(super) fn copy_into(&mut self, offset: u64, dst: &mut [u8], plane: &str, layer: u32) -> Result<()> {
        let len = dst.len() as u64;
        let end = offset
            .checked_add(len)
            .ok_or_else(|| Error::Container("engram plane read overflows u64".to_string()))?;
        if end > self.len() {
            return Err(Error::Container(format!(
                "engram table {layer} {plane} read [{offset}, {end}) exceeds its {} B",
                self.len()
            )));
        }
        match self {
            Backing::Ram(bytes) => dst.copy_from_slice(&bytes[offset as usize..end as usize]),
            Backing::Huge(bytes) => dst.copy_from_slice(&bytes[offset as usize..end as usize]),
            Backing::Mapped { map, base, .. } => map.copy_into(*base, offset, dst)?,
            Backing::Disk { file, base, .. } => {
                let got = file
                    .read_at(dst, *base + offset)
                    .map_err(|e| Error::Container(format!("engram plane pread: {e}")))?;
                if got as u64 != len {
                    return Err(Error::Container(format!(
                        "engram table {layer} {plane} short read at plane offset {offset}: \
                         {got} of {len} B"
                    )));
                }
            }
            Backing::Direct { reader, base, .. } => {
                reader
                    .read_exact_at(*base + offset, dst)
                    .map_err(|e| Error::Container(format!("engram plane pread: {e}")))?;
            }
        }
        Ok(())
    }

    /// Borrow the full in-memory/mapped plane as a contiguous slice when this
    /// backing supports direct slice indexing (RAM, hugetlb, or validated
    /// `mmap`). Disk and `O_DIRECT` backings return `None`.
    pub(super) fn as_slice(&self) -> Option<&[u8]> {
        match self {
            Backing::Ram(bytes) => Some(bytes.as_slice()),
            Backing::Huge(bytes) => Some(bytes),
            Backing::Mapped { map, base, len } => map.plane_slice(*base, *len),
            Backing::Disk { .. } | Backing::Direct { .. } => None,
        }
    }

    /// Whether reads hit a file (a RAM plane — resident scales — reads no
    /// file, and `SourceStats::reads` counts only file reads).
    pub(super) fn is_disk(&self) -> bool {
        matches!(self, Backing::Disk { .. } | Backing::Direct { .. })
    }

    /// Whether this plane is a mapping whose page tables the boot's resident
    /// pass has populated. Only then can the row cache be skipped.
    pub(super) fn mapped_populated(&self) -> bool {
        matches!(self, Backing::Mapped { map, .. } if map.is_populated())
    }

    /// Whether this plane is a mapping whose entire extent is currently pinned
    /// in RAM by `mlock(2)` (directly or via a live shared owner).
    pub(super) fn mapped_locked(&self) -> bool {
        matches!(self, Backing::Mapped { map, .. } if map.is_locked())
    }

    /// Whether reads from this plane cannot take file major page faults (either
    /// anonymous/hugetlb RAM or an `mlock`ed mapping).
    pub(super) fn no_file_faults(&self) -> bool {
        match self {
            Backing::Ram(_) | Backing::Huge(_) => true,
            Backing::Mapped { map, .. } => map.is_locked(),
            Backing::Disk { .. } | Backing::Direct { .. } => false,
        }
    }

    /// Bytes served from a mapping (0 for every other backing).
    pub(super) fn mapped_bytes(&self) -> u64 {
        match self {
            Backing::Mapped { len, .. } => *len,
            _ => 0,
        }
    }

    /// A second handle over the same plane. RAM planes share their `Arc`;
    /// file planes duplicate the descriptor so a read-ahead worker has its own
    /// mutable scratch and can read while the foreground stages.
    pub(super) fn fork(&self) -> Result<Self> {
        match self {
            Backing::Ram(bytes) => Ok(Backing::Ram(std::sync::Arc::clone(bytes))),
            Backing::Huge(bytes) => Ok(Backing::Huge(std::sync::Arc::clone(bytes))),
            Backing::Disk { file, base, len } => Ok(Backing::Disk {
                file: file.try_clone()?,
                base: *base,
                len: *len,
            }),
            Backing::Mapped { map, base, len } => Ok(Backing::Mapped {
                map: std::sync::Arc::clone(map),
                base: *base,
                len: *len,
            }),
            Backing::Direct { reader, base, len } => Ok(Backing::Direct {
                reader: reader.reopen()?,
                base: *base,
                len: *len,
            }),
        }
    }
}

/// Page probes per residency sample of a mapped plane, and the pages each
/// probe covers. A 196.6 GB plane (48 M pages) is sampled at 4 GiB of them
/// (2.1 %) — 4,096 `mincore` calls of 1 MiB each, cheap enough for a
/// `/metrics` scrape (the call walks page tables, not bytes), and exact for a
/// plane of up to 4 GiB.
const RESIDENT_PROBES: u64 = 4096;
const RESIDENT_WINDOW_PAGES: u64 = 256;

/// Maximum pages queried per batched `mincore` syscall (256 MiB at 4 KiB pages,
/// using a single 64 KiB status buffer). Batching collapses 201k per-window
/// syscalls on a 196.6 GiB plane into 768.
const MINCORE_SLAB_PAGES: usize = 65_536;

/// Whether any `mincore` status byte has bit 0 cleared (non-resident),
/// scanning 8 bytes per word via SWAR.
#[inline]
pub(super) fn has_evicted_page(states: &[u8]) -> bool {
    const LSB_MASK: u64 = 0x0101_0101_0101_0101;
    let mut chunks = states.chunks_exact(8);
    for chunk in &mut chunks {
        let word = u64::from_ne_bytes(chunk.try_into().unwrap());
        if (word & LSB_MASK) != LSB_MASK {
            return true;
        }
    }
    chunks.remainder().iter().any(|&state| state & 1 == 0)
}

/// Count `mincore` status bytes with bit 0 set (resident), summing 8 bytes per
/// word via SWAR popcount.
#[inline]
pub(super) fn count_resident_pages(states: &[u8]) -> u64 {
    const LSB_MASK: u64 = 0x0101_0101_0101_0101;
    let mut count = 0u64;
    let mut chunks = states.chunks_exact(8);
    for chunk in &mut chunks {
        let word = u64::from_ne_bytes(chunk.try_into().unwrap());
        count += u64::from((word & LSB_MASK).count_ones());
    }
    for &state in chunks.remainder() {
        count += u64::from(state & 1);
    }
    count
}

/// A byte extent of one file, named by the file's identity rather than its
/// path: every mapping of the same extent maps the same page-cache pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FileExtent {
    /// `st_dev` of the mapped file.
    pub device: u64,
    /// `st_ino` of the mapped file.
    pub inode: u64,
    /// Extent start, absolute in the file.
    pub offset: u64,
    /// Extent length.
    pub bytes: u64,
}

/// A read-only mapping of a plane and the plane's extent inside it: what a
/// resident row source reads rows through, and what a boot-time page-cache
/// warm has to make resident.
///
/// The mapping is shared with every fork of the source (`Arc`), so the warm's
/// residency probe and its `mlock` act on exactly the pages a request reads.
#[derive(Debug, Clone)]
pub struct MappedWeights {
    pub(super) map: std::sync::Arc<MappedPlane>,
    pub(super) base: u64,
    pub(super) len: u64,
}

impl MappedWeights {
    /// Plane bytes the mapping covers.
    #[must_use]
    pub fn len(&self) -> u64 {
        self.len
    }

    /// Whether the plane is empty (an empty plane maps no bytes).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Whether both handles name the same `mmap`.
    ///
    /// A page-table entry belongs to the mapping, not the file: two `mmap`s of
    /// one file extent have independent entries, so populating one leaves the
    /// other's cold. The boot's pass deduplication keys on this identity.
    #[must_use]
    pub fn same_mapping(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.map, &other.map)
    }

    /// The file pages this mapping reads: its file's identity and the plane's
    /// extent in it.
    ///
    /// Two `mmap`s of one extent map the same page-cache pages, so a page
    /// `mlock`ed through either stays resident for both; the boot's lock
    /// admission keys on this identity, the pass deduplication on
    /// [`Self::same_mapping`].
    #[must_use]
    pub fn file_extent(&self) -> FileExtent {
        FileExtent {
            device: self.map.file.0,
            inode: self.map.file.1,
            offset: self.base,
            bytes: self.len,
        }
    }

    /// Publish that the resident pass read every byte of this mapping.
    ///
    /// The row source reads this flag before it consults its row cache: a
    /// populated mapping serves a scattered row without a page fault, so the
    /// cache can only add a copy and the first request's insert cost. The
    /// serving path publishes it only from `resident`, after its pass covered
    /// the whole extent; the `engram_gather_bench` example calls it to model
    /// that boot-warmed mapping, so it is public.
    pub fn mark_populated(&self) {
        self.map.mark_populated();
    }

    /// Whether the resident pass finished this mapping.
    #[must_use]
    pub fn is_populated(&self) -> bool {
        self.map.is_populated()
    }

    /// Publish that `mlock(2)` pinned every byte of this mapping in RAM.
    pub fn mark_locked(&self) {
        self.map.mark_locked();
    }

    /// Attach a shared owner rank's lock-completion flag (`PageLock::Shared`).
    pub(crate) fn attach_shared_lock(&self, flag: std::sync::Arc<AtomicBool>) {
        self.map.attach_shared_lock(flag);
    }

    /// Whether every byte of this mapping is pinned in RAM by `mlock(2)`.
    #[must_use]
    pub fn is_locked(&self) -> bool {
        self.map.is_locked()
    }

    /// Bytes of this plane the page cache holds, sampled at
    /// [`RESIDENT_PROBES`] windows of [`RESIDENT_WINDOW_PAGES`] pages so a
    /// scrape stays cheap. A page-aligned plane no larger than the sample is
    /// counted exactly; an unaligned plane is sampled over the pages that
    /// cover it (its first and last page include bytes outside the plane but
    /// inside the mapping).
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        if self.len == 0 {
            return 0;
        }
        let page = page_size();
        let (first, last) = self.page_span(0, self.len);
        let pages = (last - first) / page;
        if pages == 0 {
            return 0;
        }
        let window_pages = RESIDENT_WINDOW_PAGES.min(pages);
        let probes = RESIDENT_PROBES.min(pages.div_ceil(window_pages)).max(1);
        let stride = (pages / probes).max(window_pages);
        let mut sampled_pages = 0u64;
        let mut resident_pages = 0u64;
        if stride == window_pages {
            // Contiguous full-plane walk (every plane up to 4 GiB): batch
            // `mincore` calls in up to `MINCORE_SLAB_PAGES` slabs instead of
            // issuing up to 4,096 separate 1 MiB syscalls.
            let slab_pages = (MINCORE_SLAB_PAGES as u64).min(pages);
            let mut slab = vec![0u8; slab_pages as usize];
            let mut start = 0u64;
            while start < pages {
                let count = slab_pages.min(pages - start);
                // SAFETY: `at_mapping(first + start * page)` is page aligned
                // and spans `count * page` bytes with
                // `first <= last <= page_rounded(map.len)` (from `page_span`
                // and `pages`); `slab` is a live `Vec<u8>` of
                // `slab_pages >= count` bytes for `mincore` to fill.
                let status = unsafe {
                    libc::mincore(
                        self.at_mapping(first + start * page) as *mut libc::c_void,
                        (count * page) as usize,
                        slab.as_mut_ptr(),
                    )
                };
                if status == 0 {
                    sampled_pages += count;
                    resident_pages += count_resident_pages(&slab[..count as usize]);
                    start += count;
                    continue;
                }
                // Preserve exact per-window partial-error behavior on failure.
                while start < pages {
                    let wcount = window_pages.min(pages - start);
                    // SAFETY: same alignment and `first + (start + wcount) * page <= last`
                    // bounds as above; `slab.len() >= window_pages >= wcount`.
                    let wstatus = unsafe {
                        libc::mincore(
                            self.at_mapping(first + start * page) as *mut libc::c_void,
                            (wcount * page) as usize,
                            slab.as_mut_ptr(),
                        )
                    };
                    if wstatus != 0 {
                        break;
                    }
                    sampled_pages += wcount;
                    resident_pages += count_resident_pages(&slab[..wcount as usize]);
                    start += window_pages;
                }
                break;
            }
        } else {
            // Strided sampling (> 4 GiB plane): use a 256-byte stack buffer
            // (zero heap allocation per scrape) and SWAR popcount.
            let mut window = [0u8; RESIDENT_WINDOW_PAGES as usize];
            let mut start = 0u64;
            while start < pages {
                let count = window_pages.min(pages - start);
                // SAFETY: `at_mapping(first + start * page)` is page aligned
                // and spans `count * page` bytes with
                // `first <= last <= page_rounded(map.len)` (from `page_span`
                // and `pages`); `window` is a live stack array of
                // `RESIDENT_WINDOW_PAGES >= window_pages >= count` bytes.
                let status = unsafe {
                    libc::mincore(
                        self.at_mapping(first + start * page) as *mut libc::c_void,
                        (count * page) as usize,
                        window.as_mut_ptr(),
                    )
                };
                if status != 0 {
                    break;
                }
                sampled_pages += count;
                resident_pages += count_resident_pages(&window[..count as usize]);
                start += stride;
            }
        }
        if sampled_pages == 0 {
            return 0;
        }
        // Scale the sample to the plane. `u128` keeps a 196.6 GB plane from
        // overflowing the multiplication.
        (u128::from(resident_pages) * u128::from(self.len) / u128::from(sampled_pages)) as u64
    }

    /// Fault `offset..offset+len` of the plane into the mapping, installing
    /// the page-table entries a row read will find.
    ///
    /// `MADV_POPULATE_READ` does both in one call (Linux 5.14+): it reads the
    /// pages and maps them in this mapping, so the next access is a hit, not
    /// a fault. A kernel that refuses the advice (`EINVAL`/`ENOSYS`) falls
    /// back to touching one byte per page, which installs the same entries.
    /// A plane mapped by the request path is the mapping this runs on, so the
    /// work is visible to the row reads the boot later serves.
    pub fn populate(&self, offset: u64, len: u64) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let end = offset.checked_add(len).ok_or_else(|| {
            Error::Container("Engram resident: populate range overflows u64".to_string())
        })?;
        if end > self.len {
            return Err(Error::Container(format!(
                "Engram resident: populate [{offset}, {end}) exceeds the {} B plane",
                self.len
            )));
        }
        let (first, last) = self.page_span(offset, end - offset);
        if first >= last {
            return Ok(());
        }
        #[cfg(target_os = "linux")]
        {
            let bytes = usize::try_from(last - first).map_err(|_| {
                Error::Container("Engram resident: populate range does not fit usize".to_string())
            })?;
            // SAFETY: `first..last` is inside the page-rounded mapping (from
            // `page_span`), and `madvise` only reads page state for the range.
            let status = unsafe {
                libc::madvise(
                    self.at_mapping(first) as *mut libc::c_void,
                    bytes,
                    libc::MADV_POPULATE_READ,
                )
            };
            if status == 0 {
                return Ok(());
            }
            let error = std::io::Error::last_os_error();
            if !matches!(
                error.raw_os_error(),
                Some(libc::EINVAL) | Some(libc::ENOSYS)
            ) {
                return Err(Error::Container(format!(
                    "Engram resident: populate [{first}, +{bytes}) failed: {error}"
                )));
            }
        }
        self.touch(first, last);
        Ok(())
    }

    /// Install every page's entry by reading one byte of it. The fallback for
    /// a kernel without `MADV_POPULATE_READ`, and the same page-table work the
    /// row reads would otherwise pay one scattered row at a time.
    fn touch(&self, first: u64, last: u64) {
        let page = page_size();
        let mut at = first;
        while at < last {
            // SAFETY: `at..at+1` is inside the page-rounded mapping by
            // `page_span`; the mapping is read-only and lives with `self`.
            let byte = unsafe { std::ptr::read_volatile(self.at_mapping(at)) };
            std::hint::black_box(byte);
            at += page;
        }
    }

    /// Best-effort `MADV_HUGEPAGE` over the plane's pages, so a filesystem and
    /// kernel that can back a file mapping with 2 MiB pages installs one entry
    /// per 2 MiB instead of 512. File-backed huge pages need
    /// `CONFIG_READ_ONLY_THP_FOR_FS` and a large-folio page cache; where they
    /// are unavailable the advice is ignored and the 4 KiB walk is unchanged.
    /// A refusal is not an error: this is a hint, not a correctness step.
    pub fn advise_hugepage(&self) {
        #[cfg(target_os = "linux")]
        {
            let (first, last) = self.page_span(0, self.len);
            if first >= last {
                return;
            }
            let bytes = (last - first) as usize;
            // SAFETY: `first..last` is inside the mapping and page aligned;
            // `madvise` only changes the range's page-size advice.
            unsafe {
                libc::madvise(
                    self.at_mapping(first) as *mut libc::c_void,
                    bytes,
                    libc::MADV_HUGEPAGE,
                );
            }
        }
    }

    /// The mapping's address and length, for the residency test that reads
    /// the mapped page count from `/proc/self/smaps`.
    #[cfg(test)]
    pub(crate) fn mapping_extent(&self) -> (usize, usize) {
        (self.map.ptr as usize, self.map.len)
    }

    /// Lock `offset..offset+len` of the plane into RAM. The range must be
    /// inside the plane; a short locked-memory limit fails here and the caller
    /// reports it rather than failing the boot.
    pub fn lock(&self, offset: u64, len: u64) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let end = offset.checked_add(len).ok_or_else(|| {
            Error::Container("Engram resident: lock range overflows u64".to_string())
        })?;
        if end > self.len {
            return Err(Error::Container(format!(
                "Engram resident: lock [{offset}, {end}) exceeds the {} B plane",
                self.len
            )));
        }
        // `mlock` requires a page-aligned address and length. The plane may
        // start mid-page, so lock the pages that cover the requested range;
        // they are inside the mapping even when they include bytes outside the
        // plane.
        let (first, last) = self.page_span(offset, end - offset);
        if first >= last {
            return Ok(());
        }
        let count = (last - first) as usize;
        // SAFETY: the range is inside the mapping and page aligned.
        let status = unsafe { libc::mlock(self.at_mapping(first) as *const libc::c_void, count) };
        if status != 0 {
            return Err(Error::Container(format!(
                "Engram resident: mlock of {count} B at mapping offset {first} \
                 (plane [{offset}, {end})): {}",
                std::io::Error::last_os_error()
            )));
        }
        Ok(())
    }

    /// The bytes `mlock` may pin in this process: the soft `RLIMIT_MEMLOCK`,
    /// or unlimited when the process holds `CAP_IPC_LOCK` (the kernel skips
    /// the limit then). `None` where neither can be read.
    #[must_use]
    pub fn lock_limit_bytes() -> Option<u64> {
        #[cfg(target_os = "linux")]
        {
            if has_ipc_lock_capability() {
                return Some(u64::MAX);
            }
            let mut limit = libc::rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            };
            // SAFETY: `limit` is a live `rlimit`; RLIMIT_MEMLOCK is a valid
            // resource on Linux.
            let status = unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut limit) };
            if status != 0 {
                return None;
            }
            // `RLIM_INFINITY` is `!0`, which reads as "no limit".
            Some(limit.rlim_cur)
        }
        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }

    /// The plane windows of `window_bytes` (the last one shorter) that hold
    /// at least one page the page cache does not, as `(plane offset, len)`.
    ///
    /// Unlike [`Self::resident_bytes`] this reads every page's `mincore` bit,
    /// not a sample: the boot's settle gate re-populates exactly these
    /// windows, so a sampled miss would leave an evicted page for the first
    /// request to fault on. A window whose `mincore` call fails is reported
    /// as evicted; re-populating a resident window costs a page-table walk.
    #[must_use]
    pub fn evicted_windows(&self, window_bytes: u64) -> Vec<(u64, u64)> {
        self.evicted_windows_range(0, self.len, window_bytes)
    }

    /// Page-aligned window size [`Self::evicted_windows`] steps in.
    #[must_use]
    pub(crate) fn evict_window_bytes(window_bytes: u64) -> u64 {
        let page = page_size();
        (window_bytes.max(page) / page) * page
    }

    /// [`Self::evicted_windows`] restricted to plane byte range
    /// `[range_start, range_end)`, stepping in page-aligned `window_bytes`
    /// windows from `range_start`.
    #[must_use]
    pub(crate) fn evicted_windows_range(
        &self,
        range_start: u64,
        range_end: u64,
        window_bytes: u64,
    ) -> Vec<(u64, u64)> {
        let mut evicted = Vec::new();
        let start = range_start.min(self.len);
        let end = range_end.min(self.len);
        if start >= end {
            return evicted;
        }
        let page = page_size();
        let window = (window_bytes.max(page) / page) * page;
        let (plane_first, plane_last) = self.page_span(start, end - start);
        if plane_first >= plane_last {
            return evicted;
        }
        let total_pages = ((plane_last - plane_first) / page) as usize;
        let slab_cap = MINCORE_SLAB_PAGES.min(total_pages.max(1));
        let mut status = vec![0u8; slab_cap];
        let mut slab_first = 0u64;
        let mut slab_last = 0u64;
        let mut slab_ok = false;

        let mut offset = start;
        while offset < end {
            let len = window.min(end - offset);
            let (first, last) = self.page_span(offset, len);
            if first < last {
                let pages = ((last - first) / page) as usize;
                if pages <= slab_cap {
                    if !(slab_ok && first >= slab_first && last <= slab_last) {
                        let new_last = plane_last
                            .min(first.saturating_add((slab_cap as u64).saturating_mul(page)));
                        // SAFETY: `first..new_last` is page aligned and inside
                        // `[plane_first, plane_last]` which is inside the
                        // page-rounded mapping (`page_span`); `status` has
                        // `slab_cap >= (new_last - first) / page` bytes.
                        let code = unsafe {
                            libc::mincore(
                                self.at_mapping(first) as *mut libc::c_void,
                                (new_last - first) as usize,
                                status.as_mut_ptr(),
                            )
                        };
                        if code == 0 {
                            slab_first = first;
                            slab_last = new_last;
                            slab_ok = true;
                        } else {
                            slab_ok = false;
                            // Fall back to a per-window probe so a fault on a
                            // later page in the slab never marks earlier
                            // healthy windows as evicted.
                            // SAFETY: `first..last` is page aligned and inside
                            // the page-rounded mapping (`page_span`); `status`
                            // has `slab_cap >= pages` bytes.
                            let wcode = unsafe {
                                libc::mincore(
                                    self.at_mapping(first) as *mut libc::c_void,
                                    (last - first) as usize,
                                    status.as_mut_ptr(),
                                )
                            };
                            if wcode != 0 || has_evicted_page(&status[..pages]) {
                                evicted.push((offset, len));
                            }
                            offset += len;
                            continue;
                        }
                    }
                    let idx = ((first - slab_first) / page) as usize;
                    if has_evicted_page(&status[idx..idx + pages]) {
                        evicted.push((offset, len));
                    }
                } else {
                    slab_ok = false;
                    if status.len() < pages {
                        status.resize(pages, 0);
                    }
                    // SAFETY: `first..last` is page aligned and inside the
                    // page-rounded mapping (`page_span`); `status` is a live
                    // buffer of at least `(last - first) / page` bytes.
                    let code = unsafe {
                        libc::mincore(
                            self.at_mapping(first) as *mut libc::c_void,
                            (last - first) as usize,
                            status.as_mut_ptr(),
                        )
                    };
                    if code != 0 || has_evicted_page(&status[..pages]) {
                        evicted.push((offset, len));
                    }
                }
            }
            offset += len;
        }
        evicted
    }

    /// Drop this plane's pages: the mapping's page-table entries
    /// (`MADV_DONTNEED`) and then the page cache's clean copies
    /// (`POSIX_FADV_DONTNEED` on `file`, which must be the file the plane
    /// was mapped from). `fadvise` alone skips a page another mapping still
    /// maps, so the entries go first.
    ///
    /// This is what memory pressure does to an unlocked plane after the
    /// boot's warm; the settle-gate test and `engram_gather_bench` call it to
    /// reproduce that state. A locked page stays resident. The serving path
    /// never calls it.
    pub fn evict(&self, file: &std::fs::File) -> Result<()> {
        let (first, last) = self.page_span(0, self.len);
        if first >= last {
            return Ok(());
        }
        #[cfg(target_os = "linux")]
        {
            // SAFETY: `first..last` is page aligned and inside the mapping
            // (`page_span`). The mapping is a read-only `MAP_PRIVATE` file
            // mapping with no private copies, so dropping its entries loses no
            // data: the next access refaults the file's bytes.
            let status = unsafe {
                libc::madvise(
                    self.at_mapping(first) as *mut libc::c_void,
                    (last - first) as usize,
                    libc::MADV_DONTNEED,
                )
            };
            if status != 0 {
                return Err(Error::Container(format!(
                    "Engram resident: madvise(DONTNEED) failed: {}",
                    std::io::Error::last_os_error()
                )));
            }
            let offset = libc::off_t::try_from(self.map.map_start + first).map_err(|_| {
                Error::Container("Engram resident: evict offset does not fit off_t".to_string())
            })?;
            let len = libc::off_t::try_from(last - first).map_err(|_| {
                Error::Container("Engram resident: evict length does not fit off_t".to_string())
            })?;
            // SAFETY: `posix_fadvise` only reads its integer arguments and the
            // descriptor `file` owns for the duration of the call.
            let code = unsafe {
                libc::posix_fadvise(
                    std::os::unix::io::AsRawFd::as_raw_fd(file),
                    offset,
                    len,
                    libc::POSIX_FADV_DONTNEED,
                )
            };
            if code != 0 {
                return Err(Error::Container(format!(
                    "Engram resident: posix_fadvise(DONTNEED) failed: {}",
                    std::io::Error::from_raw_os_error(code)
                )));
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = file;
        Ok(())
    }

    /// The page-aligned mapping offsets that cover plane bytes
    /// `plane_offset..plane_offset+len`: the page at or before the start, and
    /// the page-aligned end. The mapping starts at `map_start`, so an
    /// unaligned plane's first/last covering page includes bytes outside the
    /// plane but inside the mapping.
    fn page_span(&self, plane_offset: u64, len: u64) -> (u64, u64) {
        let page = page_size();
        let skew = self.base - self.map.map_start;
        let first = (skew + plane_offset) / page * page;
        let map_end = (self.map.len as u64).div_ceil(page) * page;
        let last = ((skew + plane_offset + len).div_ceil(page) * page).min(map_end);
        (first, last)
    }

    /// The address of a page-aligned offset inside the mapping.
    fn at_mapping(&self, offset: u64) -> *const u8 {
        // SAFETY: every caller passes an offset from `page_span`:
        // `resident_bytes` keeps `first + start*page + count*page <= last <=
        // map_end`, and `lock`, `evicted_windows` and `evict` keep
        // `first < last <= map_end`, so the offset is inside the page-rounded
        // mapping.
        unsafe { (self.map.ptr as *const u8).add(offset as usize) }
    }
}
