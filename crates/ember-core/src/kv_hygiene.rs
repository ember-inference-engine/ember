//! KV/state memory hygiene policy and its allocator bookkeeping.
//!
//! The driver does not promise that `cuMemCreate` pages start zeroed, and a
//! released KV page keeps whatever the previous owner wrote. This module owns the
//! policy (`off`, `boot`, `reuse-async`, `strict`) and the CPU-only half of the
//! enforcement: which pages a lease has to clear, whether physical page 0 is
//! reserved, and the counters a boot log or a metrics surface reports. Device
//! memsets live in the CLI, which also guards every call, so the bookkeeping
//! here is testable without a GPU.

use std::collections::BTreeSet;

/// What a boot does about stale KV/state bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum KvHygiene {
    /// No hygiene pass. Mapped pages keep whatever the driver handed us.
    #[default]
    Off,
    /// Zero every KV plane, state pool, snapshot pool and scratch allocation
    /// once after mapping, then fence before the first launch.
    Boot,
    /// `Boot`, plus track released KV pages and zero dirty reused pages
    /// asynchronously on the serving stream (`cuMemsetD8Async`, zero
    /// `cuStreamSynchronize`) before a new owner's first launch. Shields
    /// partially filled final KV pages (e.g. DSA supertiles on reclaimed pages)
    /// at near-zero overhead without withholding physical page 0 or fencing on
    /// release.
    ReuseAsync,
    /// `Boot`, plus fenced clear-on-reuse, fenced clear-on-release, clear of
    /// released snapshot aliases, and withholding physical page 0 of every KV
    /// plane from every request lease.
    Strict,
}

impl KvHygiene {
    /// The spelling used by the CLI, logs and documents.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Boot => "boot",
            Self::ReuseAsync => "reuse-async",
            Self::Strict => "strict",
        }
    }

    /// Whether mapping performs the one-time zero pass.
    #[must_use]
    pub fn zeroes_at_boot(self) -> bool {
        matches!(self, Self::Boot | Self::ReuseAsync | Self::Strict)
    }

    /// Whether a page reused by a later owner is cleared before first use.
    #[must_use]
    pub fn clears_on_reuse(self) -> bool {
        matches!(self, Self::ReuseAsync | Self::Strict)
    }

    /// Whether releasing a lane, evicted prefix, snapshot alias, or rolled-back
    /// restore clears its pages immediately with a stream fence.
    #[must_use]
    pub fn clears_on_release(self) -> bool {
        matches!(self, Self::Strict)
    }

    /// Whether a clear-on-reuse pass fences the serving stream with a host
    /// `cuStreamSynchronize` after enqueuing the memsets.
    ///
    /// `ReuseAsync` relies on CUDA FIFO ordering on the serving stream (and the
    /// GPU event wait before host-tier H2D uploads), paying zero host syncs.
    #[must_use]
    pub fn fences_reuse_clear(self) -> bool {
        matches!(self, Self::Strict)
    }

    /// Whether page 0 is withheld from request leases.
    #[must_use]
    pub fn reserves_page_zero(self) -> bool {
        matches!(self, Self::Strict)
    }
}

impl std::fmt::Display for KvHygiene {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for KvHygiene {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "off" => Ok(Self::Off),
            "boot" => Ok(Self::Boot),
            "reuse-async" => Ok(Self::ReuseAsync),
            "strict" => Ok(Self::Strict),
            other => Err(format!(
                "unknown kv hygiene mode {other:?}; expected off, boot, reuse-async or strict"
            )),
        }
    }
}

/// Allocator counters the metrics surface reports. The boot pass's bytes and
/// wall time are logged by the CLI's `BootClear`, which owns the device calls.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HygieneStats {
    /// Pages cleared before a new owner's first use (`strict`).
    pub pages_cleared_on_reuse: u64,
    /// Pages cleared because a snapshot alias was released (`strict`).
    pub alias_pages_cleared: u64,
    /// One physical page withheld from leases (`strict`, capacity permitting).
    pub reserved_pages: u64,
}

/// The allocator's hygiene state.
///
/// `strict` reserves physical page 0 and remembers which pages still hold a
/// previous owner's bytes. A lease asks [`PageHygiene::lease`] for the pages that
/// need clearing; the caller clears them and reports back with
/// [`PageHygiene::cleared`]. If a caller forgets, the pages stay marked and the
/// next lease clears them again: the bookkeeping fails closed.
#[derive(Debug, Clone)]
pub struct PageHygiene {
    mode: KvHygiene,
    reserved: Option<u64>,
    /// Dense bitset of dirty page ids `< dirty_capacity` (`Strict` mode only).
    /// Empty for `Off` and `Boot`, which track no clear-on-reuse state.
    dirty_bits: Vec<u64>,
    dirty_capacity: usize,
    /// Overflow set for any page id `>= dirty_capacity` (unreachable from a
    /// bounded `PagePool`, kept so standalone `PageHygiene` calls accept any id).
    dirty_overflow: BTreeSet<u64>,
    dirty_count: usize,
    stats: HygieneStats,
}

impl PageHygiene {
    /// The hygiene state for a pool of `capacity` page ids (`0..capacity`).
    ///
    /// In `strict`, page 0 is withheld whenever the pool has at least one page,
    /// so a request cannot gather physical record 0 through the package's `-1`
    /// padding sentinel. The cost is one usable page per plane.
    #[must_use]
    pub fn new(mode: KvHygiene, capacity: usize) -> Self {
        let reserved = (mode.reserves_page_zero() && capacity > 0).then_some(0u64);
        let (dirty_bits, dirty_capacity) = if mode.clears_on_reuse() {
            (vec![0u64; capacity.div_ceil(64)], capacity)
        } else {
            (Vec::new(), 0)
        };
        Self {
            mode,
            reserved,
            dirty_bits,
            dirty_capacity,
            dirty_overflow: BTreeSet::new(),
            dirty_count: 0,
            stats: HygieneStats {
                reserved_pages: u64::from(reserved.is_some()),
                ..HygieneStats::default()
            },
        }
    }

    #[inline]
    fn contains_dirty(&self, id: u64) -> bool {
        if id < self.dirty_capacity as u64 {
            let idx = id as usize;
            (self.dirty_bits[idx >> 6] & (1u64 << (idx & 63))) != 0
        } else {
            self.dirty_overflow.contains(&id)
        }
    }

    #[inline]
    fn insert_dirty(&mut self, id: u64) {
        if id < self.dirty_capacity as u64 {
            let idx = id as usize;
            let mask = 1u64 << (idx & 63);
            let slot = &mut self.dirty_bits[idx >> 6];
            if (*slot & mask) == 0 {
                *slot |= mask;
                self.dirty_count += 1;
            }
        } else if self.dirty_overflow.insert(id) {
            self.dirty_count += 1;
        }
    }

    #[inline]
    fn remove_dirty(&mut self, id: u64) -> bool {
        if id < self.dirty_capacity as u64 {
            let idx = id as usize;
            let mask = 1u64 << (idx & 63);
            let slot = &mut self.dirty_bits[idx >> 6];
            if (*slot & mask) != 0 {
                *slot &= !mask;
                self.dirty_count -= 1;
                return true;
            }
            false
        } else if self.dirty_overflow.remove(&id) {
            self.dirty_count -= 1;
            true
        } else {
            false
        }
    }

    /// The policy this bookkeeping enforces.
    #[must_use]
    pub fn mode(&self) -> KvHygiene {
        self.mode
    }

    /// The page id withheld from leases, if any.
    #[must_use]
    pub fn reserved_page(&self) -> Option<u64> {
        self.reserved
    }

    /// The free ids a fresh pool starts with.
    #[must_use]
    pub fn initial_free(&self, capacity: usize) -> BTreeSet<u64> {
        let first = self.reserved.map_or(0, |_| 1);
        (first..capacity as u64).collect()
    }

    /// Pages in `ids` that hold a previous owner's bytes and must be cleared
    /// before this lease can use them.
    #[must_use]
    pub fn lease(&self, ids: &[u64]) -> Vec<u64> {
        if self.dirty_count == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for &id in ids {
            if self.contains_dirty(id) {
                out.push(id);
            }
        }
        out
    }

    /// Record that `ids` were cleared. Only the pages that were dirty count as
    /// clear-on-reuse; a first-use page was never dirty and costs nothing.
    pub fn cleared(&mut self, ids: &[u64]) {
        if self.dirty_count == 0 {
            return;
        }
        for &id in ids {
            if self.remove_dirty(id) {
                self.stats.pages_cleared_on_reuse =
                    self.stats.pages_cleared_on_reuse.saturating_add(1);
            }
        }
    }

    /// Record that a lease returned `ids`. `strict` marks them dirty for the
    /// next owner; `boot` and `off` keep no reuse bookkeeping.
    pub fn released(&mut self, ids: &[u64]) {
        if !self.mode.clears_on_reuse() {
            return;
        }
        for &id in ids {
            self.insert_dirty(id);
        }
    }

    /// Release a snapshot alias over `ids`. `strict` returns the pages the
    /// caller should clear now; they are left marked so a caller that cannot
    /// clear immediately still fails closed on the next lease.
    pub fn release_alias(&mut self, ids: &[u64]) -> Vec<u64> {
        if !self.mode.clears_on_reuse() || ids.is_empty() {
            return Vec::new();
        }
        for &id in ids {
            self.insert_dirty(id);
        }
        ids.to_vec()
    }

    /// Record that the pages returned by [`PageHygiene::release_alias`] were
    /// cleared.
    pub fn alias_cleared(&mut self, ids: &[u64]) {
        let before = self.stats.pages_cleared_on_reuse;
        self.cleared(ids);
        let cleared = self.stats.pages_cleared_on_reuse.saturating_sub(before);
        self.stats.alias_pages_cleared = self.stats.alias_pages_cleared.saturating_add(cleared);
    }

    /// Pages currently marked as holding a previous owner's bytes.
    #[must_use]
    pub fn dirty_pages(&self) -> usize {
        self.dirty_count
    }

    /// Current allocator counters.
    #[must_use]
    pub fn stats(&self) -> HygieneStats {
        self.stats
    }

    /// Restore the accounting window without changing which pages need clearing.
    pub(crate) fn restore_clear_counts(
        &mut self,
        pages_cleared_on_reuse: u64,
        alias_pages_cleared: u64,
    ) {
        self.stats.pages_cleared_on_reuse = pages_cleared_on_reuse;
        self.stats.alias_pages_cleared = alias_pages_cleared;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_and_boot_reserve_no_page_and_track_no_reuse() {
        for mode in [KvHygiene::Off, KvHygiene::Boot] {
            let mut hygiene = PageHygiene::new(mode, 8);
            assert_eq!(hygiene.reserved_page(), None);
            assert_eq!(hygiene.initial_free(8).len(), 8);
            assert!(hygiene.lease(&[0]).is_empty());
            hygiene.released(&[3, 4]);
            assert_eq!(hygiene.dirty_pages(), 0);
            assert_eq!(hygiene.stats().pages_cleared_on_reuse, 0);
        }
    }

    #[test]
    fn strict_withholds_page_zero_and_reports_its_cost() {
        let hygiene = PageHygiene::new(KvHygiene::Strict, 4);
        assert_eq!(hygiene.reserved_page(), Some(0));
        let free = hygiene.initial_free(4);
        assert!(!free.contains(&0), "physical record 0 stays unavailable");
        assert_eq!(free.iter().copied().collect::<Vec<_>>(), vec![1, 2, 3]);
        assert_eq!(hygiene.stats().reserved_pages, 1);
        assert_eq!(PageHygiene::new(KvHygiene::Strict, 0).reserved_page(), None);
    }

    #[test]
    fn strict_clears_a_page_before_its_second_owner() {
        let mut hygiene = PageHygiene::new(KvHygiene::Strict, 8);
        assert!(hygiene.lease(&[2, 3]).is_empty(), "first use is clean");
        hygiene.released(&[2, 3]);
        assert_eq!(hygiene.lease(&[2, 3]), vec![2, 3], "reuse must clear");
        // A lease that is never reported clear stays dirty and is listed again.
        assert_eq!(hygiene.lease(&[2, 3]), vec![2, 3]);
        hygiene.cleared(&[2, 3]);
        assert!(hygiene.lease(&[2, 3]).is_empty());
        assert_eq!(hygiene.stats().pages_cleared_on_reuse, 2);
        assert_eq!(hygiene.dirty_pages(), 0);
    }

    #[test]
    fn a_released_alias_returns_its_pages_for_an_immediate_clear() {
        let mut hygiene = PageHygiene::new(KvHygiene::Strict, 8);
        assert_eq!(hygiene.release_alias(&[5, 6]), vec![5, 6]);
        assert_eq!(hygiene.lease(&[5, 6]), vec![5, 6], "fails closed");
        hygiene.alias_cleared(&[5, 6]);
        assert!(hygiene.lease(&[5, 6]).is_empty());
        let stats = hygiene.stats();
        assert_eq!(stats.alias_pages_cleared, 2);
        assert_eq!(stats.pages_cleared_on_reuse, 2);
        assert!(!hygiene.release_alias(&[5]).is_empty());
    }

    #[test]
    fn off_and_boot_do_not_clear_on_alias_release() {
        for mode in [KvHygiene::Off, KvHygiene::Boot] {
            let mut hygiene = PageHygiene::new(mode, 8);
            assert!(hygiene.release_alias(&[1]).is_empty());
            assert_eq!(hygiene.stats().alias_pages_cleared, 0);
        }
    }

    #[test]
    fn hygiene_mode_parses_and_renders_the_cli_spelling() {
        for mode in [
            KvHygiene::Off,
            KvHygiene::Boot,
            KvHygiene::ReuseAsync,
            KvHygiene::Strict,
        ] {
            assert_eq!(mode.as_str().parse::<KvHygiene>(), Ok(mode));
            assert_eq!(mode.to_string(), mode.as_str());
        }
        assert!("sometimes".parse::<KvHygiene>().is_err());
        assert_eq!(KvHygiene::default(), KvHygiene::Off);
    }

    #[test]
    fn reuse_async_tracks_dirty_pages_without_reserving_page_zero_or_fencing() {
        assert!(KvHygiene::ReuseAsync.zeroes_at_boot());
        assert!(KvHygiene::ReuseAsync.clears_on_reuse());
        assert!(!KvHygiene::ReuseAsync.clears_on_release());
        assert!(!KvHygiene::ReuseAsync.fences_reuse_clear());
        assert!(!KvHygiene::ReuseAsync.reserves_page_zero());

        assert!(KvHygiene::Strict.clears_on_release());
        assert!(KvHygiene::Strict.fences_reuse_clear());

        let mut hygiene = PageHygiene::new(KvHygiene::ReuseAsync, 4);
        assert_eq!(hygiene.reserved_page(), None);
        assert_eq!(
            hygiene.initial_free(4).iter().copied().collect::<Vec<_>>(),
            vec![0, 1, 2, 3]
        );
        assert!(hygiene.lease(&[0, 1]).is_empty(), "first use is clean");
        hygiene.released(&[0, 1]);
        assert_eq!(hygiene.dirty_pages(), 2);
        assert_eq!(hygiene.lease(&[0, 1, 2]), vec![0, 1]);
        hygiene.cleared(&[0, 1]);
        assert_eq!(hygiene.dirty_pages(), 0);
        assert!(hygiene.lease(&[0, 1]).is_empty());
        assert_eq!(hygiene.stats().pages_cleared_on_reuse, 2);
    }
}
