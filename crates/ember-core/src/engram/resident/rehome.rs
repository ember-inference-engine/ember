//! Re-homing the Engram planes' page cache onto the cards' NUMA node.
//! [`EngramResidentWarm::rehome`] is that drop. It runs on the warm thread,
//! already pinned to the target node, before the walk; the walk then re-reads
//! the dropped windows on the target node. Per 64 MiB window it learns the
//! cached bytes (`mincore`) and the nodes of a sample of the cached pages
//! (one page in [`SAMPLE_STRIDE_PAGES`] gets a page-table entry in a
//! throwaway mapping, and `/proc/self/numa_maps` reports the node of every
//! mapped page per mapping). It drops the windows with the most off-node bytes
//! first, until their off-node bytes reach the node's budget.
//!
//! It never reads an uncached page (that would be the disk read the walk is
//! for, on whichever node) and never keeps an entry it installed: each batch
//! of windows is unmapped before the next, so the sample pins nothing and
//! `POSIX_FADV_DONTNEED` (which skips mapped pages) can drop every page.

use super::{EngramResidentWarm, PageLock};
use std::path::Path;
use std::time::{Duration, Instant};

pub const REHOME_RESERVE_BYTES: u64 = 16 << 30;

/// The unit a re-home classifies and drops: the probe's window, small
/// enough that a mixed window does not hide a mostly-on-node neighbour.
const WINDOW_BYTES: u64 = 64 << 20;

/// Windows mapped at once (2 GiB of address space). Bounds the extra VMAs a
/// batch adds against `vm.max_map_count` and the bytes of entries a batch
/// holds before its unmap.
const BATCH_WINDOWS: usize = 32;

/// One cached page in this many gets a sample entry: 256 samples per fully
/// cached 64 MiB window of 4 KiB pages.
const SAMPLE_STRIDE_PAGES: usize = 64;

/// One node's memory as the kernel reports it (sysfs node meminfo plus
/// `/proc/sys/vm/zone_reclaim_mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NodeMemory {
    /// The NUMA node.
    pub node: u32,
    /// The node's `MemFree`, bytes.
    pub mem_free: u64,
    /// The node's file cache, `Active(file) + Inactive(file)`, bytes.
    pub file_pages: u64,
    /// `/proc/sys/vm/zone_reclaim_mode`; bit 0 turns node-local reclaim on.
    pub zone_reclaim_mode: u32,
}

impl NodeMemory {
    /// `node`'s memory from the real `/sys` and `/proc`.
    ///
    /// # Errors
    ///
    /// When the kernel has no such node (or no NUMA support) or a file does
    /// not parse.
    pub fn read(node: u32) -> std::result::Result<Self, String> {
        Self::read_at(
            Path::new("/sys"),
            Path::new("/proc/sys/vm/zone_reclaim_mode"),
            node,
        )
    }

    /// `node`'s memory from `sysfs` (the `/sys` root; the meminfo is
    /// `<sysfs>/devices/system/node/node<N>/meminfo`) and the
    /// `zone_reclaim_mode` file at `zone_reclaim`.
    ///
    /// # Errors
    ///
    /// When a file cannot be read or lacks `MemFree`, `Active(file)` or
    /// `Inactive(file)` for `node`.
    pub fn read_at(
        sysfs: &Path,
        zone_reclaim: &Path,
        node: u32,
    ) -> std::result::Result<Self, String> {
        let path = sysfs.join(format!("devices/system/node/node{node}/meminfo"));
        let meminfo = std::fs::read_to_string(&path)
            .map_err(|error| format!("read {}: {error}", path.display()))?;
        let (mem_free, file_pages) = parse_node_meminfo(&meminfo, node)
            .map_err(|missing| format!("{}: no {missing} line for node {node}", path.display()))?;
        let mode = std::fs::read_to_string(zone_reclaim)
            .map_err(|error| format!("read {}: {error}", zone_reclaim.display()))?;
        let zone_reclaim_mode = mode.trim().parse().map_err(|error| {
            format!(
                "{}: {:?} is not a mode: {error}",
                zone_reclaim.display(),
                mode.trim()
            )
        })?;
        Ok(Self {
            node,
            mem_free,
            file_pages,
            zone_reclaim_mode,
        })
    }

    /// Bytes the warm may re-home onto this node: `mem_free` less
    /// [`REHOME_RESERVE_BYTES`], plus the node's file pages other than the
    /// planes' own `on_node_plane_bytes` when `zone_reclaim_mode` has bit 0
    /// set, saturating at 0.
    ///
    /// With zone reclaim on, an allocation on this node reclaims the node's
    /// own clean cache before it falls back to the far node, so that cache is
    /// room too. The planes' pages already on the node are counted in its
    /// file pages but are what the re-home keeps, not room. With zone reclaim
    /// off the kernel falls back to the far node first, so only free memory
    /// is room: a re-read beyond it lands off-node again.
    #[must_use]
    pub fn rehome_budget(&self, on_node_plane_bytes: u64) -> u64 {
        let free = self.mem_free.saturating_sub(REHOME_RESERVE_BYTES);
        let reclaimable = if self.zone_reclaim_mode & 1 != 0 {
            self.file_pages.saturating_sub(on_node_plane_bytes)
        } else {
            0
        };
        free.saturating_add(reclaimable)
    }
}

/// The one re-home budget every warm pass of a process draws from.
///
/// A `--gpus` boot runs one pass per rank, each on its own thread, all onto
/// the same node. Each reading the node on its own would believe it owns the
/// node's whole room, so N passes would drop N times what the node can take
/// back and the re-reads would spill to the far node again. A pass's own drops
/// also free node pages (a mixed window's on-node share), which a later
/// reading would count as room a second time. The ledger holds one reading,
/// the planes' on-node bytes over the passes classified so far, and the
/// off-node bytes already charged.
#[derive(Debug)]
pub struct RehomeLedger {
    memory: NodeMemory,
    state: std::sync::Mutex<LedgerState>,
}

/// What a [`RehomeLedger`] has accumulated.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct LedgerState {
    /// Classified plane bytes already on the node, summed over passes.
    on_node_bytes: u64,
    /// Off-node bytes charged to selected windows, summed over passes.
    spent_bytes: u64,
}

impl LedgerState {
    /// Add a pass's `on_node_bytes` and return the room left for it: the
    /// budget over every pass's on-node bytes so far, less what earlier
    /// passes spent.
    fn admit(&mut self, memory: &NodeMemory, on_node_bytes: u64) -> u64 {
        self.on_node_bytes = self.on_node_bytes.saturating_add(on_node_bytes);
        memory
            .rehome_budget(self.on_node_bytes)
            .saturating_sub(self.spent_bytes)
    }
}

impl RehomeLedger {
    /// A ledger over one reading of the target node.
    #[must_use]
    pub fn new(memory: NodeMemory) -> Self {
        Self {
            memory,
            state: std::sync::Mutex::new(LedgerState::default()),
        }
    }

    /// The reading every pass budgets against.
    #[must_use]
    pub fn memory(&self) -> &NodeMemory {
        &self.memory
    }

    /// Off-node bytes charged so far, over every pass.
    #[must_use]
    pub fn spent_bytes(&self) -> u64 {
        self.lock().spent_bytes
    }

    /// The total room: the budget over every pass's on-node bytes so far.
    #[must_use]
    pub fn budget_bytes(&self) -> u64 {
        self.memory.rehome_budget(self.lock().on_node_bytes)
    }

    /// Admit a pass with `on_node_bytes` already on the node, let `select`
    /// choose within the room left (it returns its choice and the off-node
    /// bytes it costs), and charge that cost. One lock covers the three, so
    /// two passes never select against the same remainder. Returns the
    /// choice, the room the pass saw, and the ledger's spent bytes after it.
    fn charge<T>(&self, on_node_bytes: u64, select: impl FnOnce(u64) -> (T, u64)) -> (T, u64, u64) {
        let mut state = self.lock();
        let remaining = state.admit(&self.memory, on_node_bytes);
        let (choice, cost) = select(remaining);
        state.spent_bytes = state.spent_bytes.saturating_add(cost);
        (choice, remaining, state.spent_bytes)
    }

    /// The state; a pass that panicked holding it left consistent numbers.
    fn lock(&self) -> std::sync::MutexGuard<'_, LedgerState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// `(MemFree, Active(file) + Inactive(file))` in bytes from a sysfs node
/// meminfo (`Node 1 MemFree:  123 kB`), or the name of the missing line.
fn parse_node_meminfo(text: &str, node: u32) -> std::result::Result<(u64, u64), &'static str> {
    let (mut free, mut active, mut inactive) = (None, None, None);
    for line in text.lines() {
        let mut words = line.split_whitespace();
        if words.next() != Some("Node") || words.next().and_then(|n| n.parse().ok()) != Some(node) {
            continue;
        }
        let (Some(key), Some(value)) = (words.next(), words.next()) else {
            continue;
        };
        let Ok(kib) = value.parse::<u64>() else {
            continue;
        };
        let bytes = kib.saturating_mul(1024);
        match key {
            "MemFree:" => free = Some(bytes),
            "Active(file):" => active = Some(bytes),
            "Inactive(file):" => inactive = Some(bytes),
            _ => {}
        }
    }
    let free = free.ok_or("MemFree")?;
    let active = active.ok_or("Active(file)")?;
    let inactive = inactive.ok_or("Inactive(file)")?;
    Ok((free, active.saturating_add(inactive)))
}

/// What one [`EngramResidentWarm::rehome`] found and dropped. The node split
/// is estimated from sampled pages; `dropped_bytes` is measured.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RehomeReport {
    /// The target node.
    pub node: u32,
    /// The node's `MemFree` the budget was computed from.
    pub mem_free: u64,
    /// The node's file pages the budget was computed from.
    pub file_pages: u64,
    /// The `zone_reclaim_mode` the budget was computed from.
    pub zone_reclaim_mode: u32,
    /// Off-node bytes this pass was allowed to drop: the ledger's
    /// [`NodeMemory::rehome_budget`] over every pass's on-node bytes so far,
    /// less what earlier passes spent.
    pub budget_bytes: u64,
    /// The ledger's spent bytes after this pass's charge, over every pass.
    pub ledger_spent_bytes: u64,
    /// Plane bytes in the page cache, over every classified window.
    pub cached_bytes: u64,
    /// Estimated cached plane bytes on the target node.
    pub on_node_bytes: u64,
    /// Estimated cached plane bytes on any other node.
    pub off_node_bytes: u64,
    /// Windows classified.
    pub windows: usize,
    /// Windows chosen for a drop.
    pub selected_windows: usize,
    /// Estimated off-node bytes of the chosen windows.
    pub selected_off_node_bytes: u64,
    /// Cached bytes the drops removed (`mincore` before minus after).
    pub dropped_bytes: u64,
    /// Wall time of the re-home.
    pub elapsed: Duration,
}

/// One classified window of one plane extent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WindowEstimate {
    /// Index of the extent (and its open file) the window belongs to.
    extent: usize,
    /// Page-aligned file offset.
    offset: u64,
    /// Page-aligned length, at most [`WINDOW_BYTES`].
    len: u64,
    /// Cached bytes (`mincore`).
    cached_bytes: u64,
    /// Estimated cached bytes on the target node.
    on_node_bytes: u64,
    /// Estimated cached bytes elsewhere.
    off_node_bytes: u64,
}

/// A `/proc/self/numa_maps` line's mapping start address and its
/// `N<node>=<pages>` counts. `None` for a line that does not start with a hex
/// address; a mapping with no mapped pages has no counts.
fn parse_numa_maps_line(line: &str) -> Option<(usize, Vec<(u32, u64)>)> {
    let mut words = line.split_whitespace();
    let addr = usize::from_str_radix(words.next()?, 16).ok()?;
    let counts = words
        .filter_map(|word| {
            let (node, pages) = word.strip_prefix('N')?.split_once('=')?;
            Some((node.parse().ok()?, pages.parse().ok()?))
        })
        .collect();
    Some((addr, counts))
}

/// `(on, off)` page counts of `counts` relative to `node`.
fn split_on_node(counts: &[(u32, u64)], node: u32) -> (u64, u64) {
    counts.iter().fold((0, 0), |(on, off), &(at, pages)| {
        if at == node {
            (on + pages, off)
        } else {
            (on, off + pages)
        }
    })
}

/// Scale a window's cached bytes by its sampled `(on, off)` pages into
/// estimated `(on_node, off_node)` bytes. A window with no sample (nothing
/// cached, or no entry survived) has no estimate and is never dropped.
fn estimate(cached_bytes: u64, on_pages: u64, off_pages: u64) -> (u64, u64) {
    let sampled = u128::from(on_pages) + u128::from(off_pages);
    if sampled == 0 {
        return (0, 0);
    }
    let off = (u128::from(cached_bytes) * u128::from(off_pages) / sampled) as u64;
    (cached_bytes - off, off)
}

/// Indices of the windows to drop: the most off-node first (ties keep the
/// file/offset order), while the running sum of their off-node bytes stays
/// within `budget`. A window with nothing off-node is never chosen.
fn select_windows(windows: &[WindowEstimate], budget: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..windows.len())
        .filter(|&index| windows[index].off_node_bytes > 0)
        .collect();
    order.sort_by_key(|&index| std::cmp::Reverse(windows[index].off_node_bytes));
    let mut spent = 0u64;
    let mut chosen = Vec::new();
    for index in order {
        let Some(next) = spent.checked_add(windows[index].off_node_bytes) else {
            break;
        };
        if next > budget {
            break;
        }
        spent = next;
        chosen.push(index);
    }
    chosen
}

/// The page-aligned windows of the extent `offset..offset+bytes`, cut at
/// file offsets that are multiples of [`WINDOW_BYTES`] (so the first and last
/// may be partial).
fn windows_of(extent: usize, offset: u64, bytes: u64, page: u64) -> Vec<WindowEstimate> {
    let mut windows = Vec::new();
    let Some(end) = offset.checked_add(bytes) else {
        return windows;
    };
    let mut at = offset / page * page;
    let hi = end.div_ceil(page) * page;
    while at < hi {
        let next = ((at / WINDOW_BYTES + 1) * WINDOW_BYTES).min(hi);
        windows.push(WindowEstimate {
            extent,
            offset: at,
            len: next - at,
            cached_bytes: 0,
            on_node_bytes: 0,
            off_node_bytes: 0,
        });
        at = next;
    }
    windows
}

impl EngramResidentWarm {
    /// Drop the cached plane windows that sit (partly) off the ledger's node,
    /// most off-node first, until their off-node bytes reach the room the
    /// [`RehomeLedger`] has left; the walk then re-reads them on the node.
    ///
    /// Classification runs without the ledger's lock, so passes classify
    /// concurrently; only the select-and-charge step is serialised.
    ///
    /// Must run on the warm's thread, pinned to the node, before
    /// [`Self::run`]. A [`PageLock::Shared`] pass returns an empty report: its
    /// planes are extents its lock owner's pass re-homes, and a second
    /// re-home would spend the same node's room twice. A cancel stops it
    /// between batches with the windows classified so far, nothing charged
    /// and nothing dropped.
    ///
    /// # Errors
    ///
    /// Once `run` started (a drop then would drop pages the walk installed),
    /// when a plane's file cannot be opened (the path is named), on a failed
    /// `mmap`/`mincore`, without `/proc/self/numa_maps`, or off Linux.
    pub fn rehome(&self, ledger: &RehomeLedger) -> std::result::Result<RehomeReport, String> {
        let start = Instant::now();
        if self.started.get().is_some() {
            return Err("the warm has started; a re-home now would drop the walk's pages".into());
        }
        let memory = ledger.memory();
        let mut report = RehomeReport {
            node: memory.node,
            mem_free: memory.mem_free,
            file_pages: memory.file_pages,
            zone_reclaim_mode: memory.zone_reclaim_mode,
            ..RehomeReport::default()
        };
        if matches!(self.policy.page_lock, PageLock::Shared { .. }) {
            report.ledger_spent_bytes = ledger.spent_bytes();
            report.elapsed = start.elapsed();
            return Ok(report);
        }
        self.rehome_linux(ledger, &mut report)?;
        report.elapsed = start.elapsed();
        Ok(report)
    }

    /// The Linux half of [`Self::rehome`]: classify, select, drop.
    #[cfg(target_os = "linux")]
    fn rehome_linux(
        &self,
        ledger: &RehomeLedger,
        report: &mut RehomeReport,
    ) -> std::result::Result<(), String> {
        use std::sync::atomic::Ordering;
        let page = sys::page_size();
        let mut extents: Vec<(&Path, u64, u64)> = self
            .planes
            .iter()
            .filter(|plane| plane.bytes > 0)
            .map(|plane| (plane.file.as_path(), plane.offset, plane.bytes))
            .collect();
        extents.sort_unstable();
        extents.dedup();
        let mut files = Vec::with_capacity(extents.len());
        for (path, _, _) in &extents {
            let file = std::fs::File::open(path)
                .map_err(|error| format!("open {}: {error}", path.display()))?;
            files.push(file);
        }
        let mut windows = Vec::new();
        for (extent, &(_, offset, bytes)) in extents.iter().enumerate() {
            let mut planned = windows_of(extent, offset, bytes, page);
            for batch in planned.chunks_mut(BATCH_WINDOWS) {
                if self.cancel.load(Ordering::Acquire) {
                    tally(report, &windows);
                    return Ok(());
                }
                sys::classify_batch(&files[extent], batch, ledger.memory().node, page).map_err(
                    |error| format!("classify {}: {error}", extents[extent].0.display()),
                )?;
            }
            windows.append(&mut planned);
        }
        tally(report, &windows);
        let (chosen, remaining, spent) = ledger.charge(report.on_node_bytes, |remaining| {
            let chosen = select_windows(&windows, remaining);
            let cost = chosen.iter().map(|&i| windows[i].off_node_bytes).sum();
            (chosen, cost)
        });
        report.budget_bytes = remaining;
        report.ledger_spent_bytes = spent;
        report.selected_windows = chosen.len();
        report.selected_off_node_bytes = chosen.iter().map(|&i| windows[i].off_node_bytes).sum();
        for index in chosen {
            if self.cancel.load(Ordering::Acquire) {
                break;
            }
            let window = &windows[index];
            let file = &files[window.extent];
            let dropped = sys::drop_window(file, window.offset, window.len, page)
                .map_err(|error| format!("drop {}: {error}", extents[window.extent].0.display()))?;
            report.dropped_bytes += dropped;
        }
        Ok(())
    }

    /// Off Linux there is no `mincore`/`numa_maps` split to act on.
    #[cfg(not(target_os = "linux"))]
    fn rehome_linux(
        &self,
        _ledger: &RehomeLedger,
        _report: &mut RehomeReport,
    ) -> std::result::Result<(), String> {
        Err("an Engram re-home needs Linux (mincore, numa_maps, fadvise)".into())
    }
}

/// Sum the classified windows into `report`.
fn tally(report: &mut RehomeReport, windows: &[WindowEstimate]) {
    report.windows = windows.len();
    for window in windows {
        report.cached_bytes += window.cached_bytes;
        report.on_node_bytes += window.on_node_bytes;
        report.off_node_bytes += window.off_node_bytes;
    }
}

/// The syscalls: throwaway window mappings, `mincore`, `numa_maps`, `fadvise`.
#[cfg(target_os = "linux")]
mod sys {
    use super::{estimate, parse_numa_maps_line, split_on_node, WindowEstimate};
    use super::{SAMPLE_STRIDE_PAGES, WINDOW_BYTES};
    use std::collections::HashMap;
    use std::fs::File;
    use std::os::fd::AsRawFd;

    /// The base page size.
    pub(super) fn page_size() -> u64 {
        // SAFETY: `sysconf` reads a process constant.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        u64::try_from(page).unwrap_or(4096).max(1)
    }

    /// `mmap(addr, len, prot, flags, fd, offset)`; the mapped address.
    ///
    /// # Safety
    ///
    /// With `MAP_FIXED` in `flags`, `addr..addr+len` must lie inside a
    /// reservation the caller owns: the new mapping replaces whatever is
    /// there.
    unsafe fn map(
        addr: usize,
        len: usize,
        prot: libc::c_int,
        flags: libc::c_int,
        fd: libc::c_int,
        offset: u64,
    ) -> std::result::Result<usize, String> {
        let at = libc::off_t::try_from(offset)
            .map_err(|_| format!("offset {offset} does not fit off_t"))?;
        // SAFETY: the caller's contract covers `MAP_FIXED`; without it the
        // kernel picks an address no one else uses.
        let mapped = unsafe { libc::mmap(addr as *mut libc::c_void, len, prot, flags, fd, at) };
        if mapped == libc::MAP_FAILED {
            return Err(format!(
                "mmap {len} B at {offset}: {}",
                std::io::Error::last_os_error()
            ));
        }
        Ok(mapped as usize)
    }

    /// An `mmap`ed range unmapped on drop, so every return path leaves no
    /// entry behind.
    struct Mapping {
        base: usize,
        len: usize,
    }

    impl Mapping {
        /// A new mapping at a kernel-chosen address.
        fn new(
            len: usize,
            prot: libc::c_int,
            flags: libc::c_int,
            fd: libc::c_int,
            offset: u64,
        ) -> std::result::Result<Self, String> {
            // SAFETY: no `MAP_FIXED` here: the kernel picks a free address.
            let base = unsafe { map(0, len, prot, flags & !libc::MAP_FIXED, fd, offset)? };
            Ok(Self { base, len })
        }
    }

    impl Drop for Mapping {
        fn drop(&mut self) {
            // SAFETY: `base..base+len` is the mapping `new` made (a
            // reservation includes the windows mapped over it), and no
            // reference into it outlives this guard.
            unsafe { libc::munmap(self.base as *mut libc::c_void, self.len) };
        }
    }

    /// `mincore` over the page-aligned live mapping `addr..addr+len` into
    /// `vec`; the indices of its cached pages.
    fn resident_pages(
        addr: usize,
        len: u64,
        page: u64,
        vec: &mut Vec<u8>,
    ) -> std::result::Result<Vec<usize>, String> {
        let pages = len.div_ceil(page) as usize;
        vec.resize(pages, 0);
        // SAFETY: `addr..addr+len` is a live page-aligned mapping and `vec`
        // holds one byte per page of it.
        let status =
            unsafe { libc::mincore(addr as *mut libc::c_void, len as usize, vec.as_mut_ptr()) };
        if status != 0 {
            return Err(format!("mincore: {}", std::io::Error::last_os_error()));
        }
        Ok((0..pages).filter(|&p| vec[p] & 1 != 0).collect())
    }

    /// Classify `windows` (consecutive windows of `file`): map each as its
    /// own VMA inside one reservation, count its cached pages, give a sample
    /// of them an entry, read their nodes from `numa_maps`, and unmap.
    pub(super) fn classify_batch(
        file: &File,
        windows: &mut [WindowEstimate],
        node: u32,
        page: u64,
    ) -> std::result::Result<(), String> {
        // A guard page between windows keeps the kernel from merging two
        // file-contiguous windows into one VMA, so each window is its own
        // `numa_maps` line.
        let stride = WINDOW_BYTES + page;
        let reserve = windows.len() as u64 * stride + page;
        let reservation = Mapping::new(
            reserve as usize,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
            -1,
            0,
        )?;
        let mut by_addr = HashMap::with_capacity(windows.len());
        let mut vec = Vec::new();
        for (index, window) in windows.iter_mut().enumerate() {
            let addr = reservation.base + (page + index as u64 * stride) as usize;
            // SAFETY: `addr..addr+len` lies inside the reservation
            // (`page + index*stride + len <= reserve`), which this function
            // owns; the window replaces part of it and the reservation's
            // unmap removes it with the rest.
            unsafe {
                map(
                    addr,
                    window.len as usize,
                    libc::PROT_READ,
                    libc::MAP_PRIVATE | libc::MAP_FIXED,
                    file.as_raw_fd(),
                    window.offset,
                )?;
            }
            // SAFETY: `addr..addr+len` is the window mapped above. Random
            // advice turns off readahead, so a sample fault never reads an
            // uncached neighbour from disk.
            unsafe {
                libc::madvise(
                    addr as *mut libc::c_void,
                    window.len as usize,
                    libc::MADV_RANDOM,
                )
            };
            let cached = resident_pages(addr, window.len, page, &mut vec)?;
            window.cached_bytes = (cached.len() as u64 * page).min(window.len);
            for &p in cached.iter().step_by(SAMPLE_STRIDE_PAGES) {
                sample(addr + p * page as usize, page);
            }
            by_addr.insert(addr, index);
        }
        let maps = std::fs::read_to_string("/proc/self/numa_maps")
            .map_err(|error| format!("read /proc/self/numa_maps: {error}"))?;
        let mut split = vec![(0u64, 0u64); windows.len()];
        for line in maps.lines() {
            let Some((addr, counts)) = parse_numa_maps_line(line) else {
                continue;
            };
            if let Some(&index) = by_addr.get(&addr) {
                let (on, off) = split_on_node(&counts, node);
                split[index].0 += on;
                split[index].1 += off;
            }
        }
        for (window, (on, off)) in windows.iter_mut().zip(split) {
            (window.on_node_bytes, window.off_node_bytes) = estimate(window.cached_bytes, on, off);
        }
        drop(reservation);
        Ok(())
    }

    /// Install an entry for the cached page at `addr` so `numa_maps` reports
    /// its node. `MADV_POPULATE_READ` (Linux 5.14+) returns an error instead
    /// of faulting; an older kernel gets a one-byte read. The page was cached
    /// at `mincore`; one evicted since costs one page read (readahead is off).
    fn sample(addr: usize, page: u64) {
        // SAFETY: `addr` is a page inside a live readable window mapping;
        // `madvise` only populates that one page's entry.
        let status = unsafe {
            libc::madvise(
                addr as *mut libc::c_void,
                page as usize,
                libc::MADV_POPULATE_READ,
            )
        };
        if status != 0
            && matches!(
                std::io::Error::last_os_error().raw_os_error(),
                Some(libc::EINVAL) | Some(libc::ENOSYS)
            )
        {
            // SAFETY: as above; the byte is inside the readable window and
            // the plane file is an immutable package file, so it is in bounds.
            let byte = unsafe { std::ptr::read_volatile(addr as *const u8) };
            std::hint::black_box(byte);
        }
    }

    /// Cached bytes of `file`'s `offset..offset+len`, through a mapping that
    /// installs no entry (so it pins nothing).
    pub(super) fn cached_bytes(
        file: &File,
        offset: u64,
        len: u64,
        page: u64,
    ) -> std::result::Result<u64, String> {
        let mapping = Mapping::new(
            len as usize,
            libc::PROT_READ,
            libc::MAP_PRIVATE,
            file.as_raw_fd(),
            offset,
        )?;
        let pages = resident_pages(mapping.base, len, page, &mut Vec::new())?;
        Ok((pages.len() as u64 * page).min(len))
    }

    /// `POSIX_FADV_DONTNEED` over one window; the cached bytes it removed.
    /// The kernel skips pages that are mapped, locked or dirty, so the
    /// measured drop can be short of the window's cached bytes.
    pub(super) fn drop_window(
        file: &File,
        offset: u64,
        len: u64,
        page: u64,
    ) -> std::result::Result<u64, String> {
        let before = cached_bytes(file, offset, len, page)?;
        let (Ok(at), Ok(span)) = (libc::off_t::try_from(offset), libc::off_t::try_from(len)) else {
            return Err(format!("window {offset}+{len} does not fit off_t"));
        };
        // SAFETY: `fadvise` reads the descriptor and the range; it touches no
        // memory of this process.
        let status =
            unsafe { libc::posix_fadvise(file.as_raw_fd(), at, span, libc::POSIX_FADV_DONTNEED) };
        if status != 0 {
            return Err(format!(
                "fadvise DONTNEED {offset}+{len}: {}",
                std::io::Error::from_raw_os_error(status)
            ));
        }
        let after = cached_bytes(file, offset, len, page)?;
        Ok(before.saturating_sub(after))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engram::resident::{WarmPlane, WarmPolicy, WARM_CHUNK_BYTES};
    use crate::engram::{PlaneRef, RowSource};

    /// A node no host has: every sampled page is off it.
    const ABSENT_NODE: u32 = 4095;

    fn window(extent: usize, offset: u64, off_node_bytes: u64) -> WindowEstimate {
        WindowEstimate {
            extent,
            offset,
            len: WINDOW_BYTES,
            cached_bytes: off_node_bytes,
            on_node_bytes: 0,
            off_node_bytes,
        }
    }

    fn memory(mem_free: u64, file_pages: u64, zone_reclaim_mode: u32) -> NodeMemory {
        NodeMemory {
            node: ABSENT_NODE,
            mem_free,
            file_pages,
            zone_reclaim_mode,
        }
    }

    #[test]
    fn numa_maps_lines_give_their_address_and_node_pages() {
        let (addr, counts) = parse_numa_maps_line(
            "7f3a2c000000 default file=/x/planes.bin mapped=16 N0=12 N1=4 kernelpagesize_kB=4",
        )
        .expect("file line");
        assert_eq!(addr, 0x7f3a_2c00_0000);
        assert_eq!(counts, vec![(0, 12), (1, 4)]);
        assert_eq!(split_on_node(&counts, 1), (4, 12));
        assert_eq!(split_on_node(&counts, 0), (12, 4));
        // A mapping without a mapped page has no node fields.
        let (_, counts) =
            parse_numa_maps_line("7f3a30000000 default file=/x/planes.bin").expect("cold line");
        assert!(counts.is_empty());
        let (addr, counts) = parse_numa_maps_line(
            "55d0e4a00000 default heap anon=33 dirty=33 N1=33 kernelpagesize_kB=4",
        )
        .expect("anon line");
        assert_eq!(addr, 0x55d0_e4a0_0000);
        assert_eq!(counts, vec![(1, 33)]);
        assert!(parse_numa_maps_line("").is_none());
        assert!(parse_numa_maps_line("not-hex default").is_none());
    }

    #[test]
    fn a_window_estimate_scales_its_cached_bytes_by_the_sample() {
        assert_eq!(estimate(64 << 20, 12, 4), (48 << 20, 16 << 20));
        assert_eq!(estimate(64 << 20, 0, 9), (0, 64 << 20));
        assert_eq!(estimate(64 << 20, 0, 0), (0, 0), "no sample, no estimate");
    }

    #[test]
    fn windows_are_cut_at_window_multiples_of_the_file() {
        let page = 4096;
        let windows = windows_of(3, 100, 130 << 20, page);
        let cuts: Vec<(u64, u64)> = windows.iter().map(|w| (w.offset, w.len)).collect();
        assert_eq!(
            cuts,
            vec![
                (0, 64 << 20),
                (64 << 20, 64 << 20),
                (
                    128 << 20,
                    ((130 << 20) + 100u64).div_ceil(page) * page - (128 << 20)
                ),
            ]
        );
        assert!(windows.iter().all(|w| w.extent == 3));
        assert!(windows_of(0, 0, 0, page).is_empty());
    }

    fn write_sysfs(
        root: &Path,
        node: u32,
        free_kb: u64,
        active_kb: u64,
        inactive_kb: u64,
        zone: &str,
    ) {
        let dir = root.join(format!("devices/system/node/node{node}"));
        std::fs::create_dir_all(&dir).expect("node dir");
        std::fs::write(
            dir.join("meminfo"),
            format!(
                "Node {node} MemTotal:       263921172 kB\n\
                 Node {node} MemFree:        {free_kb} kB\n\
                 Node {node} MemUsed:        1000 kB\n\
                 Node {node} Active(anon):   5 kB\n\
                 Node {node} Active(file):   {active_kb} kB\n\
                 Node {node} Inactive(file): {inactive_kb} kB\n\
                 Node {node} HugePages_Total:     0\n"
            ),
        )
        .expect("meminfo");
        std::fs::write(root.join("zone_reclaim_mode"), zone).expect("zone");
    }

    #[test]
    fn node_memory_reads_sysfs_and_budgets_the_room_above_the_reserve() {
        let root = std::env::temp_dir().join(format!("engram-rehome-sysfs-{}", std::process::id()));
        let zone = root.join("zone_reclaim_mode");
        let gib_kb = 1 << 20;
        write_sysfs(&root, 1, 70 * gib_kb, 100 * gib_kb, 54 * gib_kb, "0\n");
        let node = NodeMemory::read_at(&root, &zone, 1).expect("node 1");
        assert_eq!(
            node,
            NodeMemory {
                node: 1,
                mem_free: 70 << 30,
                file_pages: 154 << 30,
                zone_reclaim_mode: 0,
            }
        );
        // Zone reclaim off: the far node takes what free memory cannot.
        assert_eq!(node.rehome_budget(0), (70 << 30) - REHOME_RESERVE_BYTES);
        assert_eq!(
            node.rehome_budget(60 << 30),
            (70 << 30) - REHOME_RESERVE_BYTES
        );
        // Zone reclaim on: the node's other file cache is room too, its plane
        // pages are not.
        write_sysfs(&root, 1, 70 * gib_kb, 100 * gib_kb, 54 * gib_kb, "1\n");
        let node = NodeMemory::read_at(&root, &zone, 1).expect("node 1");
        assert_eq!(node.zone_reclaim_mode, 1);
        assert_eq!(
            node.rehome_budget(60 << 30),
            (54 << 30) + (154 << 30) - (60 << 30)
        );
        assert_eq!(
            node.rehome_budget(u64::MAX),
            (70 << 30) - REHOME_RESERVE_BYTES
        );
        // Free memory under the reserve leaves no room.
        assert_eq!(
            memory(REHOME_RESERVE_BYTES - 1, 1 << 40, 0).rehome_budget(0),
            0
        );
        assert_eq!(
            memory(REHOME_RESERVE_BYTES - 1, 1 << 40, 4).rehome_budget(0),
            0
        );
        // Another node's meminfo, or a missing line, is refused.
        assert!(NodeMemory::read_at(&root, &zone, 0).is_err());
        std::fs::write(
            root.join("devices/system/node/node1/meminfo"),
            "Node 1 MemFree: 5 kB\nNode 1 Active(file): 5 kB\n",
        )
        .expect("short meminfo");
        let error = NodeMemory::read_at(&root, &zone, 1).expect_err("no Inactive(file)");
        assert!(error.contains("Inactive(file)"), "{error}");
        std::fs::write(&zone, "x").expect("zone");
        assert!(NodeMemory::read_at(&root, &zone, 1).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn passes_sharing_a_ledger_split_one_budget() {
        let free = REHOME_RESERVE_BYTES + (100 << 30);
        // Zone reclaim off: the room is free memory alone; the second pass
        // only gets what the first left, and a third none.
        let ledger = RehomeLedger::new(memory(free, 500 << 30, 0));
        let (_, room, spent) = ledger.charge(10 << 30, |room| ((), room.min(70 << 30)));
        assert_eq!((room, spent), (100 << 30, 70 << 30));
        let (_, room, spent) = ledger.charge(10 << 30, |room| ((), room));
        assert_eq!((room, spent), (30 << 30, 100 << 30));
        let (_, room, spent) = ledger.charge(0, |room| ((), room));
        assert_eq!((room, spent), (0, 100 << 30));
        assert_eq!(ledger.spent_bytes(), 100 << 30);
        // Zone reclaim on: every pass's on-node plane bytes so far leave the
        // node's reclaimable cache, on top of what earlier passes spent.
        let ledger = RehomeLedger::new(memory(free, 50 << 30, 1));
        let (_, room, spent) = ledger.charge(20 << 30, |_| ((), 40 << 30));
        assert_eq!(room, (100 << 30) + (30 << 30));
        assert_eq!(spent, 40 << 30);
        let (_, room, _) = ledger.charge(20 << 30, |_| ((), 0));
        assert_eq!(room, (100 << 30) + (10 << 30) - (40 << 30));
        assert_eq!(ledger.budget_bytes(), (100 << 30) + (10 << 30));
        // On-node bytes beyond the node's file pages leave free memory only.
        let (_, room, _) = ledger.charge(100 << 30, |_| ((), 0));
        assert_eq!(room, (100 << 30) - (40 << 30));
    }

    #[test]
    fn selection_takes_the_most_off_node_windows_within_the_budget() {
        let windows = [
            window(0, 0, 10),
            window(0, WINDOW_BYTES, 0),
            window(0, 2 * WINDOW_BYTES, 40),
            window(1, 0, 25),
            window(1, WINDOW_BYTES, 25),
        ];
        // Ties keep file/offset order; a zero-off window is never chosen.
        assert_eq!(select_windows(&windows, u64::MAX), vec![2, 3, 4, 0]);
        assert_eq!(select_windows(&windows, 100), vec![2, 3, 4, 0]);
        // The budget stops the walk at the first window it cannot afford.
        assert_eq!(select_windows(&windows, 90), vec![2, 3, 4]);
        assert_eq!(select_windows(&windows, 64), vec![2]);
        assert_eq!(select_windows(&windows, 39), Vec::<usize>::new());
        assert_eq!(select_windows(&windows, 0), Vec::<usize>::new());
    }

    /// A cached plane file of `bytes` weight bytes (16 B rows, 2 B scales)
    /// on a disk-backed directory, and a warm over its mapped weight plane.
    fn cached_plane(
        name: &str,
        bytes: u64,
        page_lock: PageLock,
    ) -> (EngramResidentWarm, PathBufGuard) {
        use std::io::{Read, Write};
        let dir = std::env::temp_dir().join(format!("engram-rehome-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("planes.bin");
        let (weight_row, scale_row) = (16u64, 2u64);
        let rows = bytes.div_ceil(weight_row);
        let mut file = std::fs::File::create(&path).expect("create");
        let weights: Vec<u8> = (0..rows * weight_row).map(|i| i as u8).collect();
        file.write_all(&weights).expect("weights");
        file.write_all(&vec![7u8; (rows * scale_row) as usize])
            .expect("scales");
        // Dirty pages are never dropped: write them back first.
        file.sync_all().expect("sync");
        drop(file);
        let mut sink = Vec::new();
        std::fs::File::open(&path)
            .expect("open")
            .read_to_end(&mut sink)
            .expect("read into the page cache");
        let weights_span = PlaneRef {
            offset: 0,
            bytes: rows * weight_row,
        };
        let scales_span = PlaneRef {
            offset: weights_span.bytes,
            bytes: rows * scale_row,
        };
        let source = RowSource::mapped(
            1,
            rows,
            weight_row,
            scale_row,
            weights_span,
            scales_span,
            std::fs::File::open(&path).expect("open"),
        )
        .expect("mapped source");
        let plane = WarmPlane {
            file: path.clone(),
            offset: 0,
            bytes: weights_span.bytes,
            mapped: source.mapped_weights().expect("mapped weights"),
        };
        let policy = WarmPolicy {
            bytes_per_second: 0,
            chunk_bytes: WARM_CHUNK_BYTES,
            page_lock,
        };
        (
            EngramResidentWarm::new(vec![plane], policy),
            PathBufGuard(dir),
        )
    }

    /// Removes a test's directory when dropped.
    struct PathBufGuard(std::path::PathBuf);

    impl Drop for PathBufGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Whether `DONTNEED` drops clean cached pages in `dir` (it does not on
    /// tmpfs, whose pages are the file).
    #[cfg(target_os = "linux")]
    fn fadvise_drops(dir: &Path) -> bool {
        use std::io::Write;
        let path = dir.join("probe.bin");
        let len = 1u64 << 20;
        let mut file = std::fs::File::create(&path).expect("probe");
        file.write_all(&vec![1u8; len as usize])
            .expect("probe write");
        file.sync_all().expect("probe sync");
        let file = std::fs::File::open(&path).expect("probe open");
        sys::drop_window(&file, 0, len, sys::page_size()).expect("probe drop") > 0
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn a_rehome_drops_the_off_node_windows_within_its_budget() {
        if !Path::new("/proc/self/numa_maps").exists() {
            eprintln!("skipped: this kernel has no /proc/self/numa_maps");
            return;
        }
        let bytes = 70 << 20;
        let (warm, dir) = cached_plane("drop", bytes, PageLock::Off);
        // No room: everything cached is classified off the absent node and
        // nothing is dropped.
        let report = warm
            .rehome(&RehomeLedger::new(memory(0, 0, 0)))
            .expect("re-home");
        assert_eq!(report.windows, 2);
        assert_eq!(report.budget_bytes, 0);
        assert!(report.cached_bytes > 0, "{report:?}");
        assert_eq!(report.off_node_bytes, report.cached_bytes, "{report:?}");
        assert_eq!(report.on_node_bytes, 0);
        assert_eq!(report.selected_windows, 0);
        assert_eq!(report.dropped_bytes, 0);
        // Room for everything: both windows are chosen and dropped.
        let report = warm
            .rehome(&RehomeLedger::new(memory(u64::MAX / 2, 0, 1)))
            .expect("re-home");
        assert_eq!(report.windows, 2);
        assert_eq!(report.selected_windows, 2, "{report:?}");
        assert_eq!(report.selected_off_node_bytes, report.off_node_bytes);
        assert_eq!(report.mem_free, u64::MAX / 2);
        assert_eq!(report.zone_reclaim_mode, 1);
        if fadvise_drops(&dir.0) {
            assert!(report.dropped_bytes > 0, "{report:?}");
            assert!(report.dropped_bytes <= report.cached_bytes, "{report:?}");
        } else {
            eprintln!("skipped the drop assertion: this filesystem ignores DONTNEED");
        }
    }

    #[test]
    fn a_rehome_is_refused_once_the_walk_started() {
        let (warm, _dir) = cached_plane("started", 1 << 20, PageLock::Off);
        let _ = warm.run(|_| {});
        let error = warm
            .rehome(&RehomeLedger::new(memory(u64::MAX / 2, 0, 0)))
            .expect_err("started");
        assert!(error.contains("started"), "{error}");
    }

    #[test]
    fn a_shared_pass_leaves_the_re_home_to_its_lock_owner() {
        let (warm, _dir) = cached_plane("shared", 1 << 20, PageLock::Shared { rank: 0 });
        let report = warm
            .rehome(&RehomeLedger::new(memory(u64::MAX / 2, 0, 0)))
            .expect("shared");
        assert_eq!(report.windows, 0);
        assert_eq!(report.selected_windows, 0);
        assert_eq!(report.dropped_bytes, 0);
        assert_eq!(report.node, ABSENT_NODE);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn a_missing_plane_file_is_named() {
        let (warm, dir) = cached_plane("missing", 1 << 20, PageLock::Off);
        let path = dir.0.join("planes.bin");
        std::fs::remove_file(&path).expect("remove");
        let error = warm
            .rehome(&RehomeLedger::new(memory(u64::MAX / 2, 0, 0)))
            .expect_err("missing");
        assert!(error.contains(&path.display().to_string()), "{error}");
    }
}
