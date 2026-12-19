//! Re-homing the Engram planes' page cache onto the cards' NUMA node (#998).
//!
//! The warm only installs page-table entries and locks pages where the page
//! cache already holds them. On the #998 host the 183 GiB of planes were
//! cached at boot, two thirds of them on node 0, while every card sits on
//! node 1: a gather of 192 rows then costs 2.86x what it costs from node 1.
//! Moving a page needs `mbind`/`move_pages`, which the container's seccomp
//! profile refuses. The one unprivileged move of a clean page-cache page is to
//! drop it (`posix_fadvise(POSIX_FADV_DONTNEED)`) and let a thread running on
//! the target node read it again: the kernel allocates a page-cache page on
//! the node of the CPU that first touches it.
//!
//! [`EngramResidentWarm::rehome`] is that drop. It runs on the warm thread,
//! already pinned to the target node, before the walk; the walk then re-reads
//! the dropped windows on the target node. Per 64 MiB window it learns the
//! cached bytes (`mincore`) and the nodes of a sample of the cached pages
//! (one page in [`SAMPLE_STRIDE_PAGES`] gets a page-table entry in a
//! throwaway mapping, and `/proc/self/numa_maps` reports the node of every
//! mapped page per mapping). By default it selects every window with any
//! estimated off-node bytes; node-room budgeting is an operator override.
//!
//! It never reads an uncached page (that would be the disk read the walk is
//! for, on whichever node) and never keeps an entry it installed: each batch
//! of windows is unmapped before the next, so the sample pins nothing and
//! `POSIX_FADV_DONTNEED` (which skips mapped pages) can drop every page.

use super::{EngramResidentWarm, PageLock};
use std::path::Path;
use std::time::{Duration, Instant};

/// Bytes a re-home leaves free on the target node. The node must keep room
/// for the ranks' later anonymous and pinned host allocations (the overflow
/// host rows alone were 29.95 GiB on #998); planes re-read into that room
/// would push those allocations to the far node instead.
pub const REHOME_RESERVE_BYTES: u64 = 16 << 30;

/// The unit a re-home classifies and drops: the probe's (#998) window, small
/// enough that a mixed window does not hide a mostly-on-node neighbour.
const WINDOW_BYTES: u64 = 64 << 20;

/// Target windows mapped at once (16 GiB of address space). Larger batches cut
/// full-process `/proc/self/numa_maps` scans and batch `munmap` TLB shootdowns
/// 8x vs 32 windows while remaining well below default `vm.max_map_count`; if
/// `mmap` returns `ENOMEM`, the caller halves the batch size down to 1.
const BATCH_WINDOWS: usize = 256;

/// Maximum contiguous byte span dropped in one `mincore` + `fadvise` +
/// `mincore` pass (1 GiB = 16 windows). Coalescing cuts `mmap`/`munmap` TLB
/// shootdowns and `posix_fadvise` syscalls 16x while keeping cancellation
/// responsive between spans.
#[cfg(any(target_os = "linux", test))]
const MAX_DROP_SPAN_BYTES: u64 = 1 << 30;

/// Maximum worker threads used to run `mincore`, `MADV_POPULATE_READ`
/// sampling, and batched `POSIX_FADV_DONTNEED` drops concurrently.
#[cfg(target_os = "linux")]
const CLASSIFY_MAX_WORKERS: usize = 8;

/// Target spans mapped together in one drop batch (up to 16 GiB of VA space,
/// matching `BATCH_WINDOWS * WINDOW_BYTES`). Halves on `ENOMEM` down to 1.
#[cfg(target_os = "linux")]
const DROP_BATCH_SPANS: usize = 16;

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

/// Which cached plane windows the warm may ask the kernel to drop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RehomeBudget {
    /// Every window with sampled off-node pages, regardless of current node room.
    ResidentSet,
    /// Most off-node first, within the node's free and locally reclaimable room.
    NodeRoom,
}

/// One node reading and charge ledger for all rank passes. A fresh reading
/// per rank would count the same free memory more than once in node-room mode.
#[derive(Debug)]
pub struct RehomeLedger {
    memory: NodeMemory,
    budget: RehomeBudget,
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

impl RehomeLedger {
    /// A process-wide ledger for the selected policy and target node.
    #[must_use]
    pub fn new(memory: NodeMemory, budget: RehomeBudget) -> Self {
        Self {
            memory,
            budget,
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

    /// Keep the windows this pass may drop. Only the node-room policy
    /// competes for bytes with other passes; classify and sort outside the lock.
    fn select(&self, windows: &mut Vec<WindowEstimate>, report: &mut RehomeReport) {
        windows.retain(|w| w.off_node_bytes != 0);
        let budgeted = self.budget == RehomeBudget::NodeRoom;
        if budgeted {
            windows.sort_by_key(|w| std::cmp::Reverse(w.off_node_bytes));
        }
        let mut state = self.lock();
        let (allowance, selected) = if budgeted {
            state.on_node_bytes = state.on_node_bytes.saturating_add(report.on_node_bytes);
            let room = self
                .memory
                .rehome_budget(state.on_node_bytes)
                .saturating_sub(state.spent_bytes);
            let mut left = room;
            let count = windows
                .iter()
                .take_while(|w| {
                    let Some(next) = left.checked_sub(w.off_node_bytes) else {
                        return false;
                    };
                    left = next;
                    true
                })
                .count();
            windows.truncate(count);
            (room, room - left)
        } else {
            // Earlier ranks cannot exhaust this rank's eligible resident set.
            (report.off_node_bytes, report.off_node_bytes)
        };
        state.spent_bytes = state.spent_bytes.saturating_add(selected);
        report.budget_bytes = allowance;
        report.ledger_spent_bytes = state.spent_bytes;
        report.selected_off_node_bytes = selected;
        report.selected_windows = windows.len();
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
    /// Allowance before selection: this pass's estimated off-node bytes in
    /// resident-set mode, or the node-room ledger's remaining bytes.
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
#[cfg(test)]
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
#[cfg(test)]
fn split_on_node(counts: &[(u32, u64)], node: u32) -> (u64, u64) {
    counts.iter().fold((0, 0), |(on, off), &(at, pages)| {
        if at == node {
            (on + pages, off)
        } else {
            (on, off + pages)
        }
    })
}

/// Parse the leading hex start address of a `/proc/self/numa_maps` line and
/// return `(addr, remainder)` without allocating.
#[cfg(any(target_os = "linux", test))]
fn parse_numa_maps_addr(line: &str) -> Option<(usize, &str)> {
    let trimmed = line.trim_start();
    let end = trimmed.find(char::is_whitespace).unwrap_or(trimmed.len());
    let addr = usize::from_str_radix(&trimmed[..end], 16).ok()?;
    Some((addr, &trimmed[end..]))
}

/// Accumulate `(on, off)` page counts relative to `node` from the fields
/// following the address on a `/proc/self/numa_maps` line without allocating.
#[cfg(any(target_os = "linux", test))]
fn parse_numa_maps_on_off(rest: &str, node: u32) -> (u64, u64) {
    let mut on = 0u64;
    let mut off = 0u64;
    for word in rest.split_whitespace() {
        let Some(tail) = word.strip_prefix('N') else {
            continue;
        };
        let Some((at, pages)) = tail.split_once('=') else {
            continue;
        };
        let (Ok(at), Ok(pages)) = (at.parse::<u32>(), pages.parse::<u64>()) else {
            continue;
        };
        if at == node {
            on += pages;
        } else {
            off += pages;
        }
    }
    (on, off)
}

/// Stream `/proc/self/numa_maps` lines from `reader` and accumulate `(on, off)`
/// sampled page counts into `split` for windows mapped at
/// `first_addr + i * stride` (`0 <= i < split.len()`).
///
/// Linux emits `/proc/self/numa_maps` in ascending `vm_start` order; once a
/// line reaches or passes `first_addr + split.len() * stride`, no later VMA can
/// match and scanning stops early so the kernel does not walk PTEs of higher
/// VMAs.
#[cfg(any(target_os = "linux", test))]
fn scan_numa_maps<R: std::io::BufRead>(
    mut reader: R,
    first_addr: usize,
    stride: usize,
    node: u32,
    split: &mut [(u64, u64)],
) -> std::io::Result<()> {
    if split.is_empty() || stride == 0 {
        return Ok(());
    }
    let span = split.len().saturating_mul(stride);
    let end_addr = first_addr.saturating_add(span);
    let mut line = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let Some((addr, rest)) = parse_numa_maps_addr(&line) else {
            continue;
        };
        if addr >= end_addr {
            break;
        }
        if addr < first_addr {
            continue;
        }
        let rel = addr - first_addr;
        if !rel.is_multiple_of(stride) {
            continue;
        }
        let index = rel / stride;
        if index < split.len() {
            let (on, off) = parse_numa_maps_on_off(rest, node);
            split[index].0 += on;
            split[index].1 += off;
        }
    }
    Ok(())
}

/// Count resident pages (`state & 1 != 0`) reported by `mincore`.
#[cfg(any(target_os = "linux", test))]
fn count_resident_pages(mincore: &[u8]) -> usize {
    mincore.iter().map(|&state| usize::from(state & 1)).sum()
}

/// Count resident pages reported by `mincore` and write every `stride`-th
/// resident page index into `samples`, matching
/// `resident_indices.iter().step_by(stride)` without allocating all indices.
#[cfg(any(target_os = "linux", test))]
fn collect_sampled_resident_pages(
    mincore: &[u8],
    stride: usize,
    samples: &mut Vec<usize>,
) -> usize {
    samples.clear();
    let stride = stride.max(1);
    let mut cached = 0usize;
    for (page_index, &state) in mincore.iter().enumerate() {
        if state & 1 != 0 {
            if cached.is_multiple_of(stride) {
                samples.push(page_index);
            }
            cached += 1;
        }
    }
    cached
}

/// Sort selected windows by `(extent, offset)` and coalesce contiguous windows
/// of the same extent into drop spans of at most `max_span_bytes`.
#[cfg(any(target_os = "linux", test))]
fn coalesce_drop_spans(
    windows: &mut [WindowEstimate],
    max_span_bytes: u64,
) -> Vec<(usize, u64, u64)> {
    if windows.is_empty() {
        return Vec::new();
    }
    windows.sort_unstable_by_key(|w| (w.extent, w.offset));
    let mut spans: Vec<(usize, u64, u64)> = Vec::new();
    for window in windows.iter() {
        if window.len == 0 {
            continue;
        }
        if let Some((extent, offset, len)) = spans.last_mut() {
            let contiguous =
                *extent == window.extent && offset.checked_add(*len) == Some(window.offset);
            let within_cap = len
                .checked_add(window.len)
                .is_some_and(|next| next <= max_span_bytes);
            if contiguous && within_cap {
                *len += window.len;
                continue;
            }
        }
        spans.push((window.extent, window.offset, window.len));
    }
    spans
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
    /// Drop cached plane windows with off-node pages under the ledger's
    /// policy; the pinned walk then re-reads the dropped pages.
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
        let mut windows = Vec::new();
        for (extent, &(path, offset, bytes)) in extents.iter().enumerate() {
            let file = std::fs::File::open(path)
                .map_err(|error| format!("open {}: {error}", path.display()))?;
            files.push(file);
            windows.extend(windows_of(extent, offset, bytes, page));
        }
        let mut batch_size = BATCH_WINDOWS;
        let mut classified = 0usize;
        while classified < windows.len() {
            if self.cancel.load(Ordering::Acquire) {
                tally(report, &windows[..classified]);
                return Ok(());
            }
            let end = (classified + batch_size).min(windows.len());
            match sys::classify_batch(
                &files,
                &mut windows[classified..end],
                ledger.memory().node,
                page,
            ) {
                Ok(()) => {
                    classified = end;
                }
                Err(sys::ClassifyError::NoMem { .. }) if end - classified > 1 => {
                    batch_size = ((end - classified) / 2).max(1);
                }
                Err(error) => {
                    let (extent, message) = error.into_parts();
                    return Err(match extent {
                        Some(index) => {
                            format!("classify {}: {message}", extents[index].0.display())
                        }
                        None => format!("classify: {message}"),
                    });
                }
            }
        }
        tally(report, &windows);
        ledger.select(&mut windows, report);
        let spans = coalesce_drop_spans(&mut windows, MAX_DROP_SPAN_BYTES);
        let mut drop_batch = DROP_BATCH_SPANS;
        let mut dropped_spans = 0usize;
        while dropped_spans < spans.len() {
            if self.cancel.load(Ordering::Acquire) {
                break;
            }
            let end = (dropped_spans + drop_batch).min(spans.len());
            match sys::drop_spans_batch(&files, &spans[dropped_spans..end], page, &self.cancel) {
                Ok(dropped) => {
                    report.dropped_bytes += dropped;
                    dropped_spans = end;
                }
                Err(sys::ClassifyError::NoMem { .. }) if end - dropped_spans > 1 => {
                    drop_batch = ((end - dropped_spans) / 2).max(1);
                }
                Err(sys::ClassifyError::NoMem { .. }) => {
                    // Single span exceeded available VA space: fall back to
                    // `drop_span_into` which recursively splits down to `WINDOW_BYTES`.
                    let (extent, offset, len) = spans[dropped_spans];
                    let dropped =
                        sys::drop_span_into(&files[extent], offset, len, page, &mut Vec::new())
                            .map_err(|error| {
                                format!("drop {}: {error}", extents[extent].0.display())
                            })?;
                    report.dropped_bytes += dropped;
                    dropped_spans += 1;
                }
                Err(error) => {
                    let (extent, message) = error.into_parts();
                    return Err(match extent {
                        Some(index) => {
                            format!("drop {}: {message}", extents[index].0.display())
                        }
                        None => format!("drop: {message}"),
                    });
                }
            }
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
    use super::{
        collect_sampled_resident_pages, count_resident_pages, estimate, scan_numa_maps,
        WindowEstimate, CLASSIFY_MAX_WORKERS, SAMPLE_STRIDE_PAGES, WINDOW_BYTES,
    };
    use std::fs::File;
    use std::io::BufReader;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Mutex, OnceLock};

    /// Classification failure, distinguishing `ENOMEM` so callers can retry
    /// with a smaller batch reservation.
    pub(super) enum ClassifyError {
        NoMem {
            extent: Option<usize>,
            message: String,
        },
        Other {
            extent: Option<usize>,
            message: String,
        },
    }

    impl ClassifyError {
        fn from_map(extent: Option<usize>, raw_os_error: Option<i32>, message: String) -> Self {
            if raw_os_error == Some(libc::ENOMEM) {
                Self::NoMem { extent, message }
            } else {
                Self::Other { extent, message }
            }
        }

        pub(super) fn into_parts(self) -> (Option<usize>, String) {
            match self {
                Self::NoMem { extent, message } | Self::Other { extent, message } => {
                    (extent, message)
                }
            }
        }
    }

    /// The base page size.
    pub(super) fn page_size() -> u64 {
        // SAFETY: `sysconf` reads a process constant.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        u64::try_from(page).unwrap_or(4096).max(1)
    }

    /// `mmap(addr, len, prot, flags, fd, offset)`; the mapped address, or
    /// `(raw_os_error, message)`.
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
    ) -> std::result::Result<usize, (Option<i32>, String)> {
        let at = libc::off_t::try_from(offset)
            .map_err(|_| (None, format!("offset {offset} does not fit off_t")))?;
        // SAFETY: the caller's contract covers `MAP_FIXED`; without it the
        // kernel picks an address no one else uses.
        let mapped = unsafe { libc::mmap(addr as *mut libc::c_void, len, prot, flags, fd, at) };
        if mapped == libc::MAP_FAILED {
            let error = std::io::Error::last_os_error();
            return Err((
                error.raw_os_error(),
                format!("mmap {len} B at {offset}: {error}"),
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
        ) -> std::result::Result<Self, (Option<i32>, String)> {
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

    /// Run `mincore` over the page-aligned live mapping `addr..addr+len`,
    /// writing one status byte per page into `buf[..pages]` without zeroing
    /// already-allocated capacity.
    fn mincore_into(
        addr: usize,
        len: u64,
        page: u64,
        buf: &mut Vec<u8>,
    ) -> std::result::Result<&[u8], String> {
        let pages = len.div_ceil(page) as usize;
        if buf.len() < pages {
            buf.resize(pages, 0);
        }
        // SAFETY: `addr..addr+len` is a live page-aligned mapping and `buf`
        // holds at least `pages` writable bytes (`buf.len() >= pages`).
        let status =
            unsafe { libc::mincore(addr as *mut libc::c_void, len as usize, buf.as_mut_ptr()) };
        if status != 0 {
            return Err(format!("mincore: {}", std::io::Error::last_os_error()));
        }
        Ok(&buf[..pages])
    }

    /// Classify `windows` across `files`: map each as its own VMA inside one
    /// reservation, count its cached pages and install sample entries in
    /// parallel, stream their nodes from `/proc/self/numa_maps`, and unmap.
    pub(super) fn classify_batch(
        files: &[File],
        windows: &mut [WindowEstimate],
        node: u32,
        page: u64,
    ) -> std::result::Result<(), ClassifyError> {
        if windows.is_empty() {
            return Ok(());
        }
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
        )
        .map_err(|(errno, msg)| ClassifyError::from_map(None, errno, msg))?;
        let base = reservation.base;
        // Phase 1 (sequential): install each window VMA and disable readahead.
        // Keeping VMA mutations on one thread avoids `mmap_lock` write bounces.
        for (index, window) in windows.iter().enumerate() {
            let addr = base + (page + index as u64 * stride) as usize;
            let file = &files[window.extent];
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
                )
                .map_err(|(errno, msg)| ClassifyError::from_map(Some(window.extent), errno, msg))?;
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
        }
        // Phase 2 (parallel): `mincore` and `MADV_POPULATE_READ` take
        // `mmap_lock` in shared read mode and touch disjoint 64 MiB page-table
        // regions; scoped threads inherit the caller's NUMA CPU affinity mask.
        let workers = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .clamp(1, CLASSIFY_MAX_WORKERS)
            .min(windows.len());
        let sample_one = |index: usize,
                          window: &WindowEstimate,
                          mincore_buf: &mut Vec<u8>,
                          samples: &mut Vec<usize>,
                          iov_buf: &mut Vec<libc::iovec>|
         -> std::result::Result<u64, String> {
            let addr = base + (page + index as u64 * stride) as usize;
            let state = mincore_into(addr, window.len, page, mincore_buf)?;
            let cached_pages = collect_sampled_resident_pages(state, SAMPLE_STRIDE_PAGES, samples);
            sample_pages(addr, page, samples, iov_buf);
            Ok((cached_pages as u64 * page).min(window.len))
        };
        if workers <= 1 {
            let mut mincore_buf = Vec::new();
            let mut samples = Vec::new();
            let mut iov_buf = Vec::new();
            for (index, window) in windows.iter_mut().enumerate() {
                window.cached_bytes =
                    sample_one(index, window, &mut mincore_buf, &mut samples, &mut iov_buf)
                        .map_err(|message| ClassifyError::Other {
                            extent: Some(window.extent),
                            message,
                        })?;
            }
        } else {
            let windows_ro: &[WindowEstimate] = windows;
            let cached_bytes: Vec<AtomicU64> =
                (0..windows_ro.len()).map(|_| AtomicU64::new(0)).collect();
            let next_index = AtomicUsize::new(0);
            let has_error = AtomicBool::new(false);
            let first_error: Mutex<Option<(usize, String)>> = Mutex::new(None);
            let run_worker = || {
                let mut mincore_buf = Vec::new();
                let mut samples = Vec::new();
                let mut iov_buf = Vec::new();
                loop {
                    if has_error.load(Ordering::Relaxed) {
                        break;
                    }
                    let index = next_index.fetch_add(1, Ordering::Relaxed);
                    if index >= windows_ro.len() {
                        break;
                    }
                    let window = &windows_ro[index];
                    match sample_one(index, window, &mut mincore_buf, &mut samples, &mut iov_buf) {
                        Ok(bytes) => cached_bytes[index].store(bytes, Ordering::Relaxed),
                        Err(message) => {
                            has_error.store(true, Ordering::Relaxed);
                            let mut guard = first_error
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            if guard.is_none() {
                                *guard = Some((window.extent, message));
                            }
                            break;
                        }
                    }
                }
            };
            std::thread::scope(|scope| {
                for _ in 1..workers {
                    scope.spawn(run_worker);
                }
                run_worker();
            });
            if let Some((extent, message)) = first_error
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
            {
                return Err(ClassifyError::Other {
                    extent: Some(extent),
                    message,
                });
            }
            for (window, cached) in windows.iter_mut().zip(cached_bytes) {
                window.cached_bytes = cached.into_inner();
            }
        }
        // Phase 3: stream `/proc/self/numa_maps`, match windows in O(1) by
        // stride arithmetic, and close as soon as VMA addresses pass our batch.
        let maps = File::open("/proc/self/numa_maps").map_err(|error| ClassifyError::Other {
            extent: None,
            message: format!("read /proc/self/numa_maps: {error}"),
        })?;
        let mut split = vec![(0u64, 0u64); windows.len()];
        let first_addr = base + page as usize;
        scan_numa_maps(
            BufReader::with_capacity(8192, maps),
            first_addr,
            stride as usize,
            node,
            &mut split,
        )
        .map_err(|error| ClassifyError::Other {
            extent: None,
            message: format!("read /proc/self/numa_maps: {error}"),
        })?;
        for (window, (on, off)) in windows.iter_mut().zip(split) {
            (window.on_node_bytes, window.off_node_bytes) = estimate(window.cached_bytes, on, off);
        }
        drop(reservation);
        Ok(())
    }

    /// Process-local `pidfd` for self so `process_madvise` can batch all
    /// sampled `MADV_POPULATE_READ` pages of a 64 MiB window into one syscall.
    fn self_pidfd() -> Option<libc::c_int> {
        static SELF_PIDFD: OnceLock<Option<OwnedFd>> = OnceLock::new();
        SELF_PIDFD
            .get_or_init(|| {
                // SAFETY: `getpid` and `SYS_pidfd_open(pid, 0)` take only
                // integer arguments and return a new owned file descriptor or -1.
                let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, libc::getpid(), 0u32) };
                if fd >= 0 {
                    // SAFETY: `SYS_pidfd_open` returned a fresh non-negative fd
                    // owned exclusively by this `OnceLock`.
                    Some(unsafe { OwnedFd::from_raw_fd(fd as libc::c_int) })
                } else {
                    None
                }
            })
            .as_ref()
            .map(AsRawFd::as_raw_fd)
    }

    static PROCESS_MADVISE_POPULATE_OK: AtomicBool = AtomicBool::new(true);

    /// Install page-table entries for every sampled cached page in `samples`,
    /// batching into one `process_madvise(MADV_POPULATE_READ)` syscall per
    /// window when supported by the kernel and falling back cleanly to
    /// per-page [`sample`] otherwise.
    fn sample_pages(addr: usize, page: u64, samples: &[usize], iov_buf: &mut Vec<libc::iovec>) {
        if samples.is_empty() {
            return;
        }
        if samples.len() >= 2 && PROCESS_MADVISE_POPULATE_OK.load(Ordering::Relaxed) {
            if let Some(pidfd) = self_pidfd() {
                let page_usize = page as usize;
                let mut offset = 0usize;
                while offset < samples.len() {
                    // `UIO_MAXIOV` is 1024 on Linux; chunks of 256 cover an
                    // entire 64 MiB window in a single syscall.
                    let chunk_end = (offset + 256).min(samples.len());
                    let chunk = &samples[offset..chunk_end];
                    iov_buf.clear();
                    for &p in chunk {
                        iov_buf.push(libc::iovec {
                            iov_base: (addr + p * page_usize) as *mut libc::c_void,
                            iov_len: page_usize,
                        });
                    }
                    let expected = chunk.len() * page_usize;
                    // SAFETY: `pidfd` is a valid self pidfd and every `iovec`
                    // names one page inside the live readable window mapping.
                    let ret = unsafe {
                        libc::syscall(
                            libc::SYS_process_madvise,
                            pidfd,
                            iov_buf.as_ptr(),
                            iov_buf.len(),
                            libc::MADV_POPULATE_READ,
                            0u32,
                        )
                    };
                    if ret == expected as libc::c_long {
                        offset = chunk_end;
                        continue;
                    }
                    if ret > 0 {
                        let done_pages = (ret as usize) / page_usize;
                        for &p in &chunk[done_pages..] {
                            sample(addr + p * page_usize, page);
                        }
                        offset = chunk_end;
                        continue;
                    }
                    if matches!(
                        std::io::Error::last_os_error().raw_os_error(),
                        Some(libc::ENOSYS)
                            | Some(libc::EPERM)
                            | Some(libc::EACCES)
                            | Some(libc::EINVAL)
                    ) {
                        PROCESS_MADVISE_POPULATE_OK.store(false, Ordering::Relaxed);
                    }
                    for &p in &samples[offset..] {
                        sample(addr + p * page_usize, page);
                    }
                    return;
                }
                return;
            }
        }
        let page_usize = page as usize;
        for &p in samples {
            sample(addr + p * page_usize, page);
        }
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
    /// installs no entry (so it pins nothing), reusing `mincore_buf`.
    fn cached_bytes_into(
        file: &File,
        offset: u64,
        len: u64,
        page: u64,
        mincore_buf: &mut Vec<u8>,
    ) -> std::result::Result<u64, (Option<i32>, String)> {
        let mapping = Mapping::new(
            len as usize,
            libc::PROT_READ,
            libc::MAP_PRIVATE,
            file.as_raw_fd(),
            offset,
        )?;
        let state =
            mincore_into(mapping.base, len, page, mincore_buf).map_err(|error| (None, error))?;
        let pages = count_resident_pages(state);
        Ok((pages as u64 * page).min(len))
    }

    /// Drop a batch of coalesced `(extent, offset, len)` spans in parallel
    /// inside a single `PROT_NONE` reservation so all `before` `mincore`,
    /// `POSIX_FADV_DONTNEED`, and `after` `mincore` work executes concurrently
    /// across up to [`CLASSIFY_MAX_WORKERS`] threads with only ONE `munmap`
    /// TLB shootdown per batch.
    ///
    /// Untouched `MAP_PRIVATE` mappings examined solely by `mincore` install no
    /// page-table entries (`folio->_mapcount` is unchanged), so
    /// `POSIX_FADV_DONTNEED` drops clean page-cache pages identically while
    /// avoiding a second `mmap`/`munmap` round-trip.
    pub(super) fn drop_spans_batch(
        files: &[File],
        spans: &[(usize, u64, u64)],
        page: u64,
        cancel: &AtomicBool,
    ) -> std::result::Result<u64, ClassifyError> {
        let mut active: Vec<(usize, u64, u64, usize)> = Vec::with_capacity(spans.len());
        let mut total_va = 0u64;
        for &(extent, offset, len) in spans {
            if len == 0 {
                continue;
            }
            if libc::off_t::try_from(offset).is_err() || libc::off_t::try_from(len).is_err() {
                return Err(ClassifyError::Other {
                    extent: Some(extent),
                    message: format!("window {offset}+{len} does not fit off_t"),
                });
            }
            let mapped_len =
                len.div_ceil(page)
                    .checked_mul(page)
                    .ok_or_else(|| ClassifyError::Other {
                        extent: Some(extent),
                        message: format!("span length {len} overflows"),
                    })?;
            let rel = usize::try_from(total_va).map_err(|_| ClassifyError::NoMem {
                extent: None,
                message: "drop batch reservation overflows address space".into(),
            })?;
            total_va = total_va
                .checked_add(mapped_len)
                .ok_or_else(|| ClassifyError::NoMem {
                    extent: None,
                    message: "drop batch reservation overflows address space".into(),
                })?;
            active.push((extent, offset, len, rel));
        }
        if active.is_empty() {
            return Ok(0);
        }
        let reserve = usize::try_from(total_va).map_err(|_| ClassifyError::NoMem {
            extent: None,
            message: "drop batch reservation overflows address space".into(),
        })?;
        let reservation = Mapping::new(
            reserve,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
            -1,
            0,
        )
        .map_err(|(errno, msg)| ClassifyError::from_map(None, errno, msg))?;
        let base = reservation.base;

        // Phase 1 (sequential): attach each span VMA inside the reservation
        // without installing any PTEs (`mmap_lock` write on one thread only).
        for &(extent, offset, len, rel) in &active {
            let addr = base + rel;
            let file = &files[extent];
            // SAFETY: `addr..addr+len` lies inside `reservation`, which this
            // function owns exclusively; dropping `reservation` unmaps all spans.
            unsafe {
                map(
                    addr,
                    len as usize,
                    libc::PROT_READ,
                    libc::MAP_PRIVATE | libc::MAP_FIXED,
                    file.as_raw_fd(),
                    offset,
                )
                .map_err(|(errno, msg)| ClassifyError::from_map(Some(extent), errno, msg))?;
            }
        }

        // Phase 2 (parallel): for each span independently, measure pre-drop
        // residency (`mincore`), evict via `posix_fadvise(POSIX_FADV_DONTNEED)`,
        // and measure post-drop residency (`mincore`) over the same untouched
        // VMA. Every span touches disjoint file offsets and disjoint VA pages.
        let drop_one = |extent: usize,
                        offset: u64,
                        len: u64,
                        rel: usize,
                        mincore_buf: &mut Vec<u8>|
         -> std::result::Result<u64, String> {
            let addr = base + rel;
            let before_state = mincore_into(addr, len, page, mincore_buf)?;
            let before = (count_resident_pages(before_state) as u64 * page).min(len);
            if before == 0 {
                return Ok(0);
            }
            let at = offset as libc::off_t;
            let span = len as libc::off_t;
            // SAFETY: `fadvise` reads the descriptor and range; the VMA over
            // `addr..addr+len` has never been touched, so it installs no PTEs.
            let status = unsafe {
                libc::posix_fadvise(
                    files[extent].as_raw_fd(),
                    at,
                    span,
                    libc::POSIX_FADV_DONTNEED,
                )
            };
            if status != 0 {
                return Err(format!(
                    "fadvise DONTNEED {offset}+{len}: {}",
                    std::io::Error::from_raw_os_error(status)
                ));
            }
            let after_state = mincore_into(addr, len, page, mincore_buf)?;
            let after = (count_resident_pages(after_state) as u64 * page).min(len);
            Ok(before.saturating_sub(after))
        };

        let workers = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .clamp(1, CLASSIFY_MAX_WORKERS)
            .min(active.len());
        let total_dropped = if workers <= 1 {
            let mut mincore_buf = Vec::new();
            let mut sum = 0u64;
            for &(extent, offset, len, rel) in &active {
                if cancel.load(Ordering::Acquire) {
                    break;
                }
                sum += drop_one(extent, offset, len, rel, &mut mincore_buf).map_err(|message| {
                    ClassifyError::Other {
                        extent: Some(extent),
                        message,
                    }
                })?;
            }
            sum
        } else {
            let active_ro: &[(usize, u64, u64, usize)] = &active;
            let next_index = AtomicUsize::new(0);
            let dropped_sum = AtomicU64::new(0);
            let has_error = AtomicBool::new(false);
            let first_error: Mutex<Option<(usize, String)>> = Mutex::new(None);
            let run_worker = || {
                let mut mincore_buf = Vec::new();
                let mut local_sum = 0u64;
                loop {
                    if has_error.load(Ordering::Relaxed) || cancel.load(Ordering::Acquire) {
                        break;
                    }
                    let index = next_index.fetch_add(1, Ordering::Relaxed);
                    if index >= active_ro.len() {
                        break;
                    }
                    let (extent, offset, len, rel) = active_ro[index];
                    match drop_one(extent, offset, len, rel, &mut mincore_buf) {
                        Ok(bytes) => local_sum += bytes,
                        Err(message) => {
                            has_error.store(true, Ordering::Relaxed);
                            let mut guard = first_error
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            if guard.is_none() {
                                *guard = Some((extent, message));
                            }
                            break;
                        }
                    }
                }
                if local_sum > 0 {
                    dropped_sum.fetch_add(local_sum, Ordering::Relaxed);
                }
            };
            std::thread::scope(|scope| {
                for _ in 1..workers {
                    scope.spawn(run_worker);
                }
                run_worker();
            });
            if let Some((extent, message)) = first_error
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
            {
                return Err(ClassifyError::Other {
                    extent: Some(extent),
                    message,
                });
            }
            dropped_sum.into_inner()
        };
        drop(reservation);
        Ok(total_dropped)
    }

    /// `POSIX_FADV_DONTNEED` over one contiguous span; the cached bytes it
    /// removed, reusing `mincore_buf`. Splits on `ENOMEM` when VA space is
    /// tight. The kernel skips pages that are mapped, locked or dirty, so the
    /// measured drop can be short of the span's cached bytes.
    pub(super) fn drop_span_into(
        file: &File,
        offset: u64,
        len: u64,
        page: u64,
        mincore_buf: &mut Vec<u8>,
    ) -> std::result::Result<u64, String> {
        if len == 0 {
            return Ok(0);
        }
        let before = match cached_bytes_into(file, offset, len, page, mincore_buf) {
            Ok(bytes) => bytes,
            Err((Some(libc::ENOMEM), _)) if len > WINDOW_BYTES => {
                let half = (len / 2 / page).max(1) * page;
                let left = drop_span_into(file, offset, half, page, mincore_buf)?;
                let right = drop_span_into(file, offset + half, len - half, page, mincore_buf)?;
                return Ok(left + right);
            }
            Err((_, error)) => return Err(error),
        };
        if before == 0 {
            return Ok(0);
        }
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
        let after =
            cached_bytes_into(file, offset, len, page, mincore_buf).map_err(|(_, error)| error)?;
        Ok(before.saturating_sub(after))
    }

    /// Single-window helper retained for unit tests.
    #[cfg(test)]
    pub(super) fn drop_window(
        file: &File,
        offset: u64,
        len: u64,
        page: u64,
    ) -> std::result::Result<u64, String> {
        drop_span_into(file, offset, len, page, &mut Vec::new())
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

    fn select(ledger: &RehomeLedger, windows: &mut Vec<WindowEstimate>) -> RehomeReport {
        let mut report = RehomeReport::default();
        tally(&mut report, windows);
        ledger.select(windows, &mut report);
        report
    }

    #[test]
    fn budgeted_passes_share_one_node_reading_and_spend_off_node_bytes() {
        let ledger = RehomeLedger::new(
            memory(REHOME_RESERVE_BYTES + 100, 50, 1),
            RehomeBudget::NodeRoom,
        );
        for (room, cost, spent) in [(130, 70, 70), (40, 40, 110), (0, 0, 110)] {
            let mut windows = vec![window(0, 0, 40), window(1, 0, 30)];
            windows[0].on_node_bytes = 20;
            windows[0].cached_bytes += 20;
            let report = select(&ledger, &mut windows);
            assert_eq!(report.budget_bytes, room);
            assert_eq!(report.selected_off_node_bytes, cost);
            assert_eq!(report.ledger_spent_bytes, spent);
        }
    }

    #[test]
    fn full_passes_select_every_eligible_window_even_after_node_room_is_spent() {
        let ledger = RehomeLedger::new(memory(0, 0, 0), RehomeBudget::ResidentSet);
        for spent in [100, 200] {
            let mut windows = vec![window(0, 0, 10), window(0, 1, 0), window(1, 0, 90)];
            windows[0].cached_bytes += 5;
            windows[0].on_node_bytes = 5;
            let report = select(&ledger, &mut windows);
            assert_eq!(report.budget_bytes, 100);
            assert_eq!(report.selected_off_node_bytes, 100);
            assert_eq!(report.ledger_spent_bytes, spent);
            assert_eq!(report.selected_windows, 2);
            assert!(windows.iter().all(|w| w.off_node_bytes != 0));
        }
    }

    #[test]
    fn budgeted_selection_takes_the_most_off_node_windows_within_the_budget() {
        let cases: &[(u64, &[usize])] = &[
            (100, &[2, 3, 4, 0]),
            (90, &[2, 3, 4]),
            (64, &[2]),
            (39, &[]),
            (0, &[]),
        ];
        for &(budget, expected) in cases {
            let ledger = RehomeLedger::new(
                memory(REHOME_RESERVE_BYTES + budget, 500, 0),
                RehomeBudget::NodeRoom,
            );
            let mut windows = [10, 0, 40, 25, 25]
                .into_iter()
                .enumerate()
                .map(|(i, off)| window(i, 0, off))
                .collect();
            select(&ledger, &mut windows);
            assert_eq!(
                windows.iter().map(|w| w.extent).collect::<Vec<_>>(),
                expected
            );
        }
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
            .rehome(&RehomeLedger::new(memory(0, 0, 0), RehomeBudget::NodeRoom))
            .expect("re-home");
        assert_eq!(report.windows, 2);
        assert_eq!(report.budget_bytes, 0);
        assert!(report.cached_bytes > 0, "{report:?}");
        assert_eq!(report.off_node_bytes, report.cached_bytes, "{report:?}");
        assert_eq!(report.on_node_bytes, 0);
        assert_eq!(report.selected_windows, 0);
        assert_eq!(report.dropped_bytes, 0);
        // Same target and zero room: full mode selects both resident windows.
        let report = warm
            .rehome(&RehomeLedger::new(
                memory(0, 0, 0),
                RehomeBudget::ResidentSet,
            ))
            .expect("re-home");
        assert_eq!(report.windows, 2);
        assert_eq!(report.selected_windows, 2, "{report:?}");
        assert_eq!(report.selected_off_node_bytes, report.off_node_bytes);
        assert_eq!(report.budget_bytes, report.off_node_bytes);
        assert_eq!(report.ledger_spent_bytes, report.off_node_bytes);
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
            .rehome(&RehomeLedger::new(
                memory(0, 0, 0),
                RehomeBudget::ResidentSet,
            ))
            .expect_err("started");
        assert!(error.contains("started"), "{error}");
    }

    #[test]
    fn a_shared_pass_leaves_the_re_home_to_its_lock_owner() {
        let (warm, _dir) = cached_plane("shared", 1 << 20, PageLock::Shared { rank: 0 });
        let report = warm
            .rehome(&RehomeLedger::new(
                memory(0, 0, 0),
                RehomeBudget::ResidentSet,
            ))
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
            .rehome(&RehomeLedger::new(
                memory(0, 0, 0),
                RehomeBudget::ResidentSet,
            ))
            .expect_err("missing");
        assert!(error.contains(&path.display().to_string()), "{error}");
    }

    #[test]
    fn streaming_numa_maps_matches_allocating_parser_and_stops_past_batch() {
        let lines = [
            "55d0e4a00000 default heap anon=33 dirty=33 N1=33 kernelpagesize_kB=4",
            "7f3a2c000000 default file=/x/planes.bin mapped=16 N0=12 N1=4 kernelpagesize_kB=4",
            "7f3a30001000 default file=/x/planes.bin",
            "7f3a34002000 default file=/x/planes.bin mapped=20 N0=7 N1=9 N2=4",
            "not-hex default N0=5",
            "",
        ];
        for line in lines {
            let ref_parsed = parse_numa_maps_line(line);
            let fast_parsed = parse_numa_maps_addr(line);
            match (ref_parsed, fast_parsed) {
                (Some((ref_addr, ref_counts)), Some((fast_addr, rest))) => {
                    assert_eq!(fast_addr, ref_addr, "line={line:?}");
                    for node in 0..=3 {
                        assert_eq!(
                            parse_numa_maps_on_off(rest, node),
                            split_on_node(&ref_counts, node),
                            "line={line:?} node={node}"
                        );
                    }
                }
                (None, None) => {}
                (r, f) => panic!("parser mismatch on {line:?}: ref={r:?} fast={f:?}"),
            }
        }

        // Verify O(1) stride matching and early stop once past the batch's VA range.
        struct CountingReader<'a> {
            lines: &'a [&'a str],
            pos: usize,
        }
        impl std::io::Read for CountingReader<'_> {
            fn read(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
                unreachable!("scan_numa_maps uses read_line")
            }
        }
        impl std::io::BufRead for CountingReader<'_> {
            fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
                Ok(&[])
            }
            fn consume(&mut self, _amt: usize) {}
            fn read_line(&mut self, buf: &mut String) -> std::io::Result<usize> {
                let Some(next) = self.lines.get(self.pos) else {
                    return Ok(0);
                };
                self.pos += 1;
                buf.push_str(next);
                buf.push('\n');
                Ok(next.len() + 1)
            }
        }

        let stride = (WINDOW_BYTES + 4096) as usize;
        let first_addr = 0x7000_0000_1000usize;
        let addr0 = first_addr;
        let addr1 = first_addr + stride;
        let addr2 = first_addr + 2 * stride;
        let unaligned = first_addr + 4096;
        let past_end = first_addr + 3 * stride;
        let trailing = past_end + stride;
        let owned = [
            format!("{:x} default heap N0=99", first_addr - 0x10000),
            format!("{addr0:x} default file=/p mapped=16 N0=12 N1=4"),
            format!("{unaligned:x} default file=/other N0=50"),
            format!("{addr1:x} default file=/p"),
            format!("{addr2:x} default file=/p mapped=9 N0=2 N1=5 N2=2"),
            format!("{past_end:x} default file=/high N0=1000"),
            format!("{trailing:x} default file=/unreachable N1=2000"),
        ];
        let refs: Vec<&str> = owned.iter().map(String::as_str).collect();
        let mut reader = CountingReader {
            lines: &refs,
            pos: 0,
        };
        let mut split = vec![(0u64, 0u64); 3];
        scan_numa_maps(&mut reader, first_addr, stride, 1, &mut split).expect("scan");
        assert_eq!(split, vec![(4, 12), (0, 0), (5, 4)]);
        assert_eq!(
            reader.pos, 6,
            "must stop at the first VMA at/past end_addr without reading trailing VMAs"
        );
    }

    #[test]
    fn sampled_resident_pages_and_count_match_reference_filter_step_by() {
        let mut samples = vec![999, 888];
        let patterns: Vec<Vec<u8>> = vec![
            vec![],
            vec![0; 257],
            vec![1; 512],
            (0..1025)
                .map(|i| u8::from(i % 3 == 0 || i % 17 == 0))
                .collect(),
            (0..2048)
                .map(|i| if i % 5 == 0 { 0xfe } else { 0xff })
                .collect(),
        ];
        for mincore in &patterns {
            let ref_indices: Vec<usize> = (0..mincore.len())
                .filter(|&p| mincore[p] & 1 != 0)
                .collect();
            let ref_samples: Vec<usize> = ref_indices
                .iter()
                .copied()
                .step_by(SAMPLE_STRIDE_PAGES)
                .collect();
            assert_eq!(count_resident_pages(mincore), ref_indices.len());
            let count = collect_sampled_resident_pages(mincore, SAMPLE_STRIDE_PAGES, &mut samples);
            assert_eq!(count, ref_indices.len());
            assert_eq!(samples, ref_samples);
        }
    }

    #[test]
    fn coalesce_drop_spans_sorts_merges_contiguous_and_respects_extents_gaps_and_cap() {
        assert!(coalesce_drop_spans(&mut [], MAX_DROP_SPAN_BYTES).is_empty());
        let w = WINDOW_BYTES;
        // Out-of-order (as produced by NodeRoom sorting) across two extents,
        // with a gap on extent 0 and a run exceeding max_span_bytes = 2 * w.
        let mut windows = vec![
            window(1, w, 10),
            window(0, 2 * w, 40),
            window(0, 0, 30),
            window(1, 0, 20),
            window(0, w, 50),
            window(0, 4 * w, 15), // gap at 3*w
            WindowEstimate {
                extent: 0,
                offset: 5 * w,
                len: 8 << 20,
                cached_bytes: 8 << 20,
                on_node_bytes: 0,
                off_node_bytes: 8 << 20,
            },
        ];
        let spans = coalesce_drop_spans(&mut windows, 2 * w);
        assert_eq!(
            spans,
            vec![
                (0, 0, 2 * w),             // windows 0 and 1 merged up to cap 2*w
                (0, 2 * w, w),             // window 2 split by cap
                (0, 4 * w, w + (8 << 20)), // window 4 + trailing partial merged after gap
                (1, 0, 2 * w),             // extent 1 windows 0 and 1 merged
            ]
        );
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn rehome_multi_extent_parallel_classify_and_coalesced_drop() {
        if !Path::new("/proc/self/numa_maps").exists() {
            eprintln!("skipped: this kernel has no /proc/self/numa_maps");
            return;
        }
        use std::io::{Read, Write};
        let dir =
            std::env::temp_dir().join(format!("engram-rehome-multi-extent-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let guard = PathBufGuard(dir.clone());
        let (weight_row, scale_row) = (16u64, 2u64);
        let mut planes = Vec::new();
        for idx in 0..2 {
            let path = dir.join(format!("plane-{idx}.bin"));
            let bytes = 66u64 << 20; // 2 windows per extent -> 4 windows total
            let rows = bytes / weight_row;
            let mut file = std::fs::File::create(&path).expect("create");
            let chunk = vec![0x5au8; 1 << 20];
            let total = rows * (weight_row + scale_row);
            let mut rem = total;
            while rem > 0 {
                let n = rem.min(chunk.len() as u64) as usize;
                file.write_all(&chunk[..n]).expect("write");
                rem -= n as u64;
            }
            file.sync_all().expect("sync");
            drop(file);
            let mut sink = Vec::new();
            std::fs::File::open(&path)
                .expect("open")
                .read_to_end(&mut sink)
                .expect("read");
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
            planes.push(WarmPlane {
                file: path,
                offset: 0,
                bytes: weights_span.bytes,
                mapped: source.mapped_weights().expect("mapped weights"),
            });
        }
        let policy = WarmPolicy {
            bytes_per_second: 0,
            chunk_bytes: WARM_CHUNK_BYTES,
            page_lock: PageLock::Off,
        };
        let warm = EngramResidentWarm::new(planes, policy);
        let report = warm
            .rehome(&RehomeLedger::new(
                memory(0, 0, 0),
                RehomeBudget::ResidentSet,
            ))
            .expect("multi-extent rehome");
        assert_eq!(report.windows, 4, "{report:?}");
        assert_eq!(report.selected_windows, 4, "{report:?}");
        assert!(report.cached_bytes > (128 << 20), "{report:?}");
        assert_eq!(report.off_node_bytes, report.cached_bytes, "{report:?}");
        assert_eq!(report.on_node_bytes, 0);
        if fadvise_drops(&guard.0) {
            assert!(report.dropped_bytes > (128 << 20), "{report:?}");
            assert!(report.dropped_bytes <= report.cached_bytes, "{report:?}");
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn drop_spans_batch_matches_serial_drop_and_respects_cancel() {
        use std::io::{Read, Write};
        use std::sync::atomic::AtomicBool;
        let dir =
            std::env::temp_dir().join(format!("engram-rehome-drop-batch-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let guard = PathBufGuard(dir.clone());
        let page = sys::page_size();
        let span_bytes = 8u64 << 20;
        let mut files = Vec::new();
        for idx in 0..4 {
            let path = dir.join(format!("span-{idx}.bin"));
            let mut f = std::fs::File::create(&path).expect("create");
            let buf = vec![0x3cu8; 1 << 20];
            for _ in 0..8 {
                f.write_all(&buf).expect("write");
            }
            f.sync_all().expect("sync");
            drop(f);
            let mut sink = Vec::new();
            std::fs::File::open(&path)
                .expect("open")
                .read_to_end(&mut sink)
                .expect("read");
            files.push(std::fs::File::open(&path).expect("open ro"));
        }
        let spans: Vec<(usize, u64, u64)> = vec![
            (0, 0, span_bytes),
            (1, 0, span_bytes),
            (2, 0, 0), // zero-length span skipped cleanly
            (2, 0, span_bytes),
            (3, 0, span_bytes),
        ];

        // 1. Pre-cancelled batch drops 0 bytes without error.
        let cancelled = AtomicBool::new(true);
        let zero = sys::drop_spans_batch(&files, &spans, page, &cancelled)
            .map_err(|e| e.into_parts().1)
            .expect("cancelled batch");
        assert_eq!(zero, 0);

        // 2. Live batched drop evicts all 4 cached spans (32 MiB) in parallel.
        let live = AtomicBool::new(false);
        let dropped = sys::drop_spans_batch(&files, &spans, page, &live)
            .map_err(|e| e.into_parts().1)
            .expect("live batch drop");
        if fadvise_drops(&guard.0) {
            assert_eq!(dropped, 4 * span_bytes);
            // Second pass over already-dropped spans sees before == 0 and drops 0.
            let second = sys::drop_spans_batch(&files, &spans, page, &live)
                .map_err(|e| e.into_parts().1)
                .expect("second drop");
            assert_eq!(second, 0);
        }
    }
}
