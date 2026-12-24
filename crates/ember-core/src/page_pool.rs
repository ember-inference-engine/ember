//! A fixed-capacity KV page allocator.
//!
//! The cache planes are mapped once at boot; a request is a *lease* over page ids
//! inside them. Before this module a request's pages were a static slice
//! (`slot * pages_per_request`), so every lane was charged for the whole context
//! up front and a finished request's pages could not serve the next one. The pool
//! makes the mapping explicit: capacity is fixed, leases are taken per request,
//! and freeing a lease returns its exact ids to the configured deterministic
//! free-list policy ([`PageAllocPolicy::FirstFit`] or [`PageAllocPolicy::Buddy`]).
//!
//! The allocator is deliberately boring and CPU-only:
//!
//! * **deterministic allocation policy** — [`PageAllocPolicy::FirstFit`] (used
//!   by [`PagePool::new`], [`PagePool::with_hygiene`], and `--deterministic`
//!   boots) draws lowest-first from an ordered set; [`PageAllocPolicy::Buddy`]
//!   (used by default non-deterministic serving boots) prefers contiguous
//!   buddy runs and adjacent growth via [`PagePool::lease_after`] while
//!   staying deterministic for any fixed request order.
//! * **all or nothing** — a lease either owns every page it asked for or returns
//!   [`KvPoolExhausted`]; there is no silent short allocation, which would make a
//!   page table describe pages the request does not own.
//! * **leak-proof** — [`PageLease`] frees itself on drop. A request that is
//!   cancelled, fails staging or leaves early leaks nothing; an explicit
//!   [`PageLease::free`] is also available and a second free is a typed error.
//! * **watermark** — `watermark()` is the peak in-use count for this pool's life.
//!   It is monotonic; `free_pages()` and `in_use()` describe the current state.
//!
//! Page ids are physical: a kernel indexes a page table entry into the mapped KV
//! planes. Nothing here zeroes a page. A request overwrites every slot it can see
//! before reading it, so stale KV past the request's visible length is not
//! observed (the same rule the static slice relied on).

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, MutexGuard};

use crate::kv_hygiene::{KvHygiene, PageHygiene};

/// Why a lease could not be granted.
///
/// `available` is the number of free pages at the moment of the refusal and
/// `wanted` is the request's whole need, so the shortfall is
/// `wanted - available` even when the pool is fragmented (it cannot be: free
/// pages are individual ids). The refusal never grants a partial lease.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvPoolExhausted {
    pub wanted: usize,
    pub available: usize,
}

impl KvPoolExhausted {
    /// Pages the request is short by. Saturating because `wanted <= available`
    /// is not an error the type can express.
    #[must_use]
    pub fn shortfall(&self) -> usize {
        self.wanted.saturating_sub(self.available)
    }
}

impl std::fmt::Display for KvPoolExhausted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "kv pool exhausted: the request needs {} KV page(s), {} are free \
             (short by {}); wait for in-flight requests to finish, lower \
             max_tokens, or raise the pool capacity",
            self.wanted,
            self.available,
            self.shortfall()
        )
    }
}

impl std::error::Error for KvPoolExhausted {}

/// A failure to return a lease's pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PagePoolError {
    /// The same lease was freed twice. The pages were returned once; this call
    /// changed nothing.
    AlreadyFreed,
    /// A page id in the lease is outside the pool's capacity. This is an
    /// internal invariant break, not a request error.
    PageOutOfRange { page: u64, capacity: usize },
    /// The lease names the same page twice. An internal invariant break.
    DuplicatePage { page: u64 },
    /// A split asked for more leading pages than the lease holds. The lease is
    /// unchanged; a request whose window is shorter than its stored prefix is
    /// refused before any page moves.
    SplitOutOfRange { wanted: usize, len: usize },
    /// An append named a lease from a different pool. Page ids are pool-local,
    /// so merging them would alias unrelated bytes. Neither lease is changed.
    ForeignLease,
    /// A re-stamp named tag zero, which every surface reserves for "free".
    /// The lease is unchanged.
    InvalidTag,
    /// A tier-migration swap supplied a destination lease whose page count did
    /// not match the number of positions being migrated. Both leases are
    /// unchanged.
    InvalidMigration { expected: usize, got: usize },
    /// A tier-migration swap named a page position outside the source lease.
    /// Both leases are unchanged.
    MigrationIndexOutOfRange { index: usize, len: usize },
    /// A tier-migration swap named the same page position twice. Both leases
    /// are unchanged.
    DuplicateMigrationIndex { index: usize },
}

impl std::fmt::Display for PagePoolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AlreadyFreed => f.write_str("page lease already freed"),
            Self::PageOutOfRange { page, capacity } => write!(
                f,
                "page {page} is outside the pool's {capacity}-page capacity"
            ),
            Self::DuplicatePage { page } => write!(f, "page {page} appears twice in one lease"),
            Self::SplitOutOfRange { wanted, len } => write!(
                f,
                "cannot split {wanted} page(s) from a lease of {len}; the lease is unchanged"
            ),
            Self::ForeignLease => {
                f.write_str("cannot append a lease from another page pool; page ids are pool-local")
            }
            Self::InvalidTag => f.write_str("cannot re-stamp a lease with tag zero"),
            Self::InvalidMigration { expected, got } => write!(
                f,
                "tier migration expected {expected} destination page(s), got {got}"
            ),
            Self::MigrationIndexOutOfRange { index, len } => write!(
                f,
                "tier migration position {index} is outside the {len}-page source lease"
            ),
            Self::DuplicateMigrationIndex { index } => {
                write!(f, "tier migration position {index} appears more than once")
            }
        }
    }
}

impl std::error::Error for PagePoolError {}

/// A snapshot of the pool for status surfaces.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PagePoolStats {
    pub capacity: usize,
    pub in_use: usize,
    pub free: usize,
    /// Peak in-use pages since this pool was created. Monotonic.
    pub watermark: usize,
    /// Leases granted, including zero-page leases.
    pub leases: u64,
    /// Pages ever granted over all leases.
    pub pages_leased: u64,
    /// Leases refused for want of pages.
    pub refusals: u64,
    /// Page count of the most recent lease.
    pub last_lease_pages: usize,
    /// Largest page count ever leased.
    pub max_lease_pages: usize,
    /// Physical pages withheld from every lease (page 0 under `strict`).
    pub reserved_pages: usize,
    /// Pages cleared before a later owner's first use (`strict`).
    pub pages_cleared_on_reuse: u64,
    /// Pages cleared when a snapshot alias was released (`strict`).
    pub alias_pages_cleared: u64,
}

/// Physical memory tier backing a page inside a two-tier [`PagePool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PageTier {
    /// Device GDDR7 VRAM (`page_id < vram_boundary`).
    Vram,
    /// Host-NUMA CUDA VMM (`vram_boundary <= page_id < capacity`).
    HostVmm,
}

/// Per-tier breakdown for a two-tier VRAM + Host-NUMA VMM [`PagePool`].
///
/// On pure-VRAM single-tier pools (`host_vmm_capacity == 0`), `vram_capacity`
/// equals `capacity` and all `host_vmm_*` counters are zero. For every
/// [`KvHygiene`] mode (including `Strict`, which reserves page 0):
/// - `vram_in_use + vram_free + vram_reserved == vram_capacity`
/// - `host_vmm_in_use + host_vmm_free + host_vmm_reserved == host_vmm_capacity`
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PagePoolTierStats {
    pub vram_capacity: usize,
    pub vram_in_use: usize,
    pub vram_free: usize,
    pub vram_reserved: usize,
    pub host_vmm_capacity: usize,
    pub host_vmm_in_use: usize,
    pub host_vmm_free: usize,
    pub host_vmm_reserved: usize,
}

/// One page tag to check against the pool's current tags.
///
/// `row` and `slot` are caller bookkeeping echoed into a
/// [`PageTagMismatch`]; only `page` and `expected` are read from the pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageTagCheck {
    pub row: usize,
    pub slot: i64,
    pub page: u64,
    pub expected: u64,
}

/// A page whose live tag is not the tag the caller expected.
///
/// `found` is the page's current tag (`0` for a free page) or `u64::MAX` when
/// the page is outside the pool's capacity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageTagMismatch {
    pub row: usize,
    pub slot: i64,
    pub page: u64,
    pub expected: u64,
    pub found: u64,
}

impl std::fmt::Display for PageTagMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "page tag mismatch at row {} slot {}: page {} expected tag {}, found {}",
            self.row, self.slot, self.page, self.expected, self.found
        )
    }
}

impl std::error::Error for PageTagMismatch {}

/// Allocation policy for physical page ids inside a [`PagePool`].
///
/// - [`PageAllocPolicy::FirstFit`] takes the lowest free page ids on every
///   lease. It is the historical default of [`PagePool::new`] and deterministic
///   unit/replay tests.
/// - [`PageAllocPolicy::Buddy`] maintains power-of-2 aligned buddy free lists
///   and extends contiguous runs via [`PagePool::lease_after`] (inspired by
///   DeepInfer's `BuddyBlockAllocator`), collapsing `PageRun` fragmentation
///   under multi-turn churn while staying 100% deterministic.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PageAllocPolicy {
    #[default]
    FirstFit,
    Buddy,
}

/// Two-level hierarchical bitset for one buddy order.
///
/// Bit `idx` in `bits` is `1` iff aligned block `idx << order` is currently
/// free at this order. `summary` has bit `w` set iff `bits[w] != 0`, and
/// `min_summary` is a lower bound on the first nonzero word in `summary`,
/// giving O(1) insert, O(1) buddy-coalesce/claim removal, and amortized O(1)
/// lowest-block pop (scanning zero summary words lazily when `min_summary`
/// trails past removed blocks) matching `BTreeSet::pop_first` bit-for-bit
/// without heap tree nodes.
#[derive(Debug)]
struct OrderBitset {
    bits: Vec<u64>,
    summary: Vec<u64>,
    min_summary: usize,
    len: usize,
}

impl OrderBitset {
    fn with_blocks(num_blocks: usize) -> Self {
        let words = num_blocks.div_ceil(64);
        let summary_words = words.div_ceil(64);
        Self {
            bits: vec![0u64; words],
            summary: vec![0u64; summary_words],
            min_summary: summary_words,
            len: 0,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[cfg(test)]
    #[inline]
    fn contains(&self, block_idx: usize) -> bool {
        let w = block_idx >> 6;
        self.bits
            .get(w)
            .is_some_and(|&word| (word & (1u64 << (block_idx & 63))) != 0)
    }

    #[inline]
    fn insert(&mut self, block_idx: usize) {
        let w = block_idx >> 6;
        debug_assert!(
            w < self.bits.len(),
            "OrderBitset::insert block_idx={block_idx} (word {w}) out of bounds (words={})",
            self.bits.len()
        );
        let mask = 1u64 << (block_idx & 63);
        let word = &mut self.bits[w];
        if (*word & mask) == 0 {
            let was_zero = *word == 0;
            *word |= mask;
            self.len += 1;
            if was_zero {
                let sw = w >> 6;
                self.summary[sw] |= 1u64 << (w & 63);
                if sw < self.min_summary {
                    self.min_summary = sw;
                }
            }
        }
    }

    #[inline]
    fn remove(&mut self, block_idx: usize) -> bool {
        let w = block_idx >> 6;
        let Some(word) = self.bits.get_mut(w) else {
            return false;
        };
        let mask = 1u64 << (block_idx & 63);
        if (*word & mask) == 0 {
            return false;
        }
        *word &= !mask;
        self.len -= 1;
        if *word == 0 {
            let sw = w >> 6;
            self.summary[sw] &= !(1u64 << (w & 63));
            if self.len == 0 {
                self.min_summary = self.summary.len();
            }
        }
        true
    }

    #[inline]
    fn pop_lowest(&mut self) -> Option<usize> {
        if self.len == 0 {
            return None;
        }
        let mut sw = self.min_summary;
        while self.summary[sw] == 0 {
            sw += 1;
        }
        self.min_summary = sw;
        let w = (sw << 6) + self.summary[sw].trailing_zeros() as usize;
        let word = &mut self.bits[w];
        let bit = word.trailing_zeros() as usize;
        *word &= *word - 1;
        self.len -= 1;
        if *word == 0 {
            self.summary[sw] &= !(1u64 << (w & 63));
            if self.len == 0 {
                self.min_summary = self.summary.len();
            } else if self.summary[sw] == 0 {
                self.min_summary = sw + 1;
            }
        }
        Some((w << 6) + bit)
    }

    #[cfg(test)]
    fn iter_starts(&self, order: usize) -> Vec<u64> {
        let mut out = Vec::with_capacity(self.len);
        for (w, &bits) in self.bits.iter().enumerate() {
            let mut word = bits;
            let base = (w as u64) << 6;
            while word != 0 {
                let tz = word.trailing_zeros() as u64;
                out.push((base + tz) << order);
                word &= word - 1;
            }
        }
        out
    }
}

/// Deterministic power-of-2 buddy free lists mirroring `Inner::free_bits`.
///
/// Invariant: every free page id in `Inner::free_bits` is covered by exactly
/// one aligned `[start, start + 2^order)` entry across `orders`, and no two
/// sibling buddy blocks coexist unmerged.
#[derive(Debug, Default)]
struct BuddyFreeLists {
    orders: Vec<OrderBitset>,
    non_empty_mask: u64,
}

impl BuddyFreeLists {
    fn new(capacity: usize) -> Self {
        if capacity == 0 {
            return Self::default();
        }
        let max_order = capacity.next_power_of_two().trailing_zeros().min(62) as usize;
        let mut orders = Vec::with_capacity(max_order + 1);
        for order in 0..=max_order {
            let num_blocks = if order >= usize::BITS as usize {
                1
            } else {
                ((capacity - 1) >> order) + 1
            };
            orders.push(OrderBitset::with_blocks(num_blocks));
        }
        Self {
            orders,
            non_empty_mask: 0,
        }
    }

    fn max_order(&self) -> usize {
        self.orders.len().saturating_sub(1)
    }

    fn insert_block(&mut self, mut start: u64, mut order: usize) {
        let max_order = self.max_order();
        while order < max_order {
            let block_idx = (start >> order) as usize;
            let buddy_idx = block_idx ^ 1;
            if self.orders[order].remove(buddy_idx) {
                if self.orders[order].is_empty() {
                    self.non_empty_mask &= !(1u64 << order);
                }
                start &= !(1u64 << order);
                order += 1;
            } else {
                break;
            }
        }
        self.orders[order].insert((start >> order) as usize);
        self.non_empty_mask |= 1u64 << order;
    }

    fn insert_range(&mut self, mut start: u64, mut len: u64) {
        let max_order = self.max_order();
        while len > 0 {
            let align_order = if start == 0 {
                max_order
            } else {
                (start.trailing_zeros() as usize).min(max_order)
            };
            let len_order = (63 - len.leading_zeros()) as usize;
            let order = align_order.min(len_order).min(max_order);
            let block_len = 1u64 << order;
            self.insert_block(start, order);
            start += block_len;
            len -= block_len;
        }
    }

    fn pop_lowest(&mut self, order: usize) -> Option<u64> {
        let block_idx = self.orders[order].pop_lowest()?;
        if self.orders[order].is_empty() {
            self.non_empty_mask &= !(1u64 << order);
        }
        Some((block_idx as u64) << order)
    }

    /// Claim every page in `[cur, end)` from the buddy free lists, splitting
    /// any covering blocks and returning unused prefix/suffix remainders.
    fn claim_contiguous_run(&mut self, mut cur: u64, end: u64) {
        while cur < end {
            let mut mask = self.non_empty_mask;
            let mut found = false;
            while mask != 0 {
                let order = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let block_idx = (cur >> order) as usize;
                if self.orders[order].remove(block_idx) {
                    if self.orders[order].is_empty() {
                        self.non_empty_mask &= !(1u64 << order);
                    }
                    let block_len = 1u64 << order;
                    let base = (block_idx as u64) << order;
                    let block_end = base + block_len;
                    let take_end = end.min(block_end);
                    if cur > base {
                        self.insert_range(base, cur - base);
                    }
                    if take_end < block_end {
                        self.insert_range(take_end, block_end - take_end);
                    }
                    cur = take_end;
                    found = true;
                    break;
                }
            }
            debug_assert!(found, "free page {cur} missing from buddy free lists");
            if !found {
                break;
            }
        }
    }

    fn insert_pages(&mut self, pages: &[u64]) {
        self.insert_pages_shifted(pages, 0);
    }

    /// Return `pages` (each shifted down by `offset`) into the buddy free lists
    /// with zero heap allocations and zero sorting. Because [`Self::insert_block`]
    /// eagerly merges every pair of free sibling buddies up to `max_order`,
    /// buddy coalescing is strictly commutative and produces the exact same
    /// canonical free-block set in any input order; streaming ascending runs
    /// directly handles both sorted leases and multi-run continuations in O(N).
    fn insert_pages_shifted(&mut self, pages: &[u64], offset: u64) {
        if pages.is_empty() {
            return;
        }
        let mut run_start = pages[0] - offset;
        let mut run_len = 1u64;
        for &raw_p in &pages[1..] {
            let p = raw_p - offset;
            if p == run_start + run_len {
                run_len += 1;
            } else {
                self.insert_range(run_start, run_len);
                run_start = p;
                run_len = 1;
            }
        }
        self.insert_range(run_start, run_len);
    }
}

#[derive(Debug)]
struct Inner {
    capacity: usize,
    /// First physical page id backed by Host-NUMA VMM instead of device VRAM.
    /// Pages `0..vram_boundary` live in VRAM; pages `vram_boundary..capacity`
    /// live in Host-NUMA VMM. Equals `capacity` for pure-VRAM single-tier pools.
    vram_boundary: usize,
    /// Dense bitset of free physical page ids: bit `i` is `1` iff page `i` is
    /// currently free. Bits `>= capacity` are always `0`.
    free_bits: Vec<u64>,
    free_count: usize,
    /// Free page count strictly below `vram_boundary` (O(1) VRAM-first gating).
    vram_free_count: usize,
    /// Lower bound on the first word index in `free_bits` containing a set bit.
    min_free_word: usize,
    /// Active allocation policy (`FirstFit` or `Buddy`).
    policy: PageAllocPolicy,
    /// Buddy free lists covering `[0, vram_boundary)` when
    /// `policy == PageAllocPolicy::Buddy`.
    buddy: Option<BuddyFreeLists>,
    /// Buddy free lists covering `[vram_boundary, capacity)` (indexed relative
    /// to `vram_boundary`) when `policy == PageAllocPolicy::Buddy` and
    /// `vram_boundary < capacity`.
    host_buddy: Option<BuddyFreeLists>,
    /// The live tag of each page id, indexed by id. Zero means free/never
    /// owned.
    tags: Vec<u64>,
    /// The next tag to hand out. Tag zero is reserved for "no owner".
    next_tag: u64,
    watermark: usize,
    leases: u64,
    pages_leased: u64,
    refusals: u64,
    last_lease_pages: usize,
    max_lease_pages: usize,
    hygiene: PageHygiene,
    /// Whether returns are ignored (`PagePool::freeze`). A frozen pool keeps
    /// every id its leases still name, because the process is exiting and a
    /// launch it could not prove complete may still write them.
    frozen: bool,
}

fn clear_free_range_in(free_bits: &mut [u64], min_free_word: &mut usize, start: u64, len: usize) {
    if len == 0 {
        return;
    }
    let mut p = start as usize;
    let end = p + len;
    while p < end {
        let w = p >> 6;
        let bit = p & 63;
        let take = (64 - bit).min(end - p);
        let mask = if take == 64 {
            u64::MAX
        } else {
            ((1u64 << take) - 1) << bit
        };
        free_bits[w] &= !mask;
        p += take;
    }
    while *min_free_word < free_bits.len() && free_bits[*min_free_word] == 0 {
        *min_free_word += 1;
    }
}

fn contiguous_free_bounded(
    free_bits: &[u64],
    start: u64,
    limit: usize,
    region_end: usize,
) -> usize {
    if limit == 0 || start >= region_end as u64 {
        return 0;
    }
    let max_len = limit.min(region_end - start as usize);
    let mut taken = 0usize;
    let mut p = start as usize;
    while taken < max_len {
        let w = p >> 6;
        let bit = p & 63;
        let word = free_bits[w] >> bit;
        let avail = (64 - bit).min(max_len - taken);
        let ones = word.trailing_ones() as usize;
        let step = ones.min(avail);
        taken += step;
        p += step;
        if step < avail {
            break;
        }
    }
    taken
}

/// Pop `count` free pages strictly from `[region_start, region_end)` using
/// `buddy` (whose coordinates are relative to `region_start`).
#[allow(clippy::too_many_arguments)]
fn take_buddy_region(
    buddy: &mut BuddyFreeLists,
    free_bits: &mut [u64],
    min_free_word: &mut usize,
    region_start: usize,
    region_end: usize,
    after_page: Option<u64>,
    count: usize,
    dst: &mut Vec<u64>,
) {
    if count == 0 {
        return;
    }
    let base_u64 = region_start as u64;
    let mut remaining = count;
    if let Some(last) = after_page {
        if let Some(next) = last.checked_add(1) {
            if next >= base_u64 && next < region_end as u64 {
                let contig = contiguous_free_bounded(free_bits, next, remaining, region_end);
                if contig > 0 {
                    let local_next = next - base_u64;
                    buddy.claim_contiguous_run(local_next, local_next + contig as u64);
                    clear_free_range_in(free_bits, min_free_word, next, contig);
                    dst.extend(next..next + contig as u64);
                    remaining -= contig;
                }
            }
        }
    }
    if remaining > 0 {
        let mut inline_runs = [(0u64, 0usize); 16];
        let mut inline_len = 0usize;
        let mut overflow_runs: Vec<(u64, usize)> = Vec::new();
        while remaining > 0 {
            let max_order = buddy.max_order();
            let target_k = (remaining.next_power_of_two().trailing_zeros() as usize).min(max_order);
            let ge_mask = buddy.non_empty_mask & (!0u64 << target_k);
            let (local_base, take) = if ge_mask != 0 {
                let k = ge_mask.trailing_zeros() as usize;
                let local_base = buddy
                    .pop_lowest(k)
                    .expect("non-empty order bit implies at least one block");
                let block_len = 1usize << k;
                let take = remaining.min(block_len);
                if take < block_len {
                    buddy.insert_range(local_base + take as u64, (block_len - take) as u64);
                }
                (local_base, take)
            } else {
                debug_assert_ne!(
                    buddy.non_empty_mask, 0,
                    "free_count={remaining} remaining with empty buddy lists"
                );
                let k = (63 - buddy.non_empty_mask.leading_zeros()) as usize;
                let local_base = buddy
                    .pop_lowest(k)
                    .expect("non-empty order bit implies at least one block");
                (local_base, 1usize << k)
            };
            let phys_base = base_u64 + local_base;
            clear_free_range_in(free_bits, min_free_word, phys_base, take);
            let mut run_len = take;
            remaining -= take;
            // Extend immediately into any contiguous free suffix inside the same
            // tier so non-power-of-two prompts re-absorb their own exact tail
            // without crossing `region_end`.
            if remaining > 0 {
                let after = phys_base + run_len as u64;
                let extra = contiguous_free_bounded(free_bits, after, remaining, region_end);
                if extra > 0 {
                    let local_after = after - base_u64;
                    buddy.claim_contiguous_run(local_after, local_after + extra as u64);
                    clear_free_range_in(free_bits, min_free_word, after, extra);
                    run_len += extra;
                    remaining -= extra;
                }
            }
            if inline_len < inline_runs.len() && overflow_runs.is_empty() {
                inline_runs[inline_len] = (phys_base, run_len);
                inline_len += 1;
            } else {
                if overflow_runs.is_empty() {
                    overflow_runs.reserve(inline_len + 8);
                    overflow_runs.extend_from_slice(&inline_runs[..inline_len]);
                }
                overflow_runs.push((phys_base, run_len));
            }
        }
        let runs = if overflow_runs.is_empty() {
            &mut inline_runs[..inline_len]
        } else {
            overflow_runs.as_mut_slice()
        };
        if runs.len() > 1 {
            runs.sort_unstable_by_key(|&(base, _)| base);
        }
        for &(base, take) in runs.iter() {
            dst.extend(base..base + take as u64);
        }
    }
}

impl Inner {
    fn in_use(&self) -> usize {
        // Page 0 withheld by `strict` is not leased by a request, so it must
        // not look like one in the watermark or in `ember_kv_pool_used_pages`.
        self.capacity
            .saturating_sub(self.free_count)
            .saturating_sub(usize::from(self.hygiene.reserved_page().is_some()))
    }

    fn tier_stats(&self) -> PagePoolTierStats {
        let reserved = self.hygiene.reserved_page().map(|r| r as usize);
        let vram_reserved = usize::from(reserved.is_some_and(|r| r < self.vram_boundary));
        let host_reserved =
            usize::from(reserved.is_some_and(|r| r >= self.vram_boundary && r < self.capacity));
        let host_vmm_capacity = self.capacity.saturating_sub(self.vram_boundary);
        let host_vmm_free = self.free_count.saturating_sub(self.vram_free_count);
        PagePoolTierStats {
            vram_capacity: self.vram_boundary,
            vram_in_use: self
                .vram_boundary
                .saturating_sub(self.vram_free_count)
                .saturating_sub(vram_reserved),
            vram_free: self.vram_free_count,
            vram_reserved,
            host_vmm_capacity,
            host_vmm_in_use: host_vmm_capacity
                .saturating_sub(host_vmm_free)
                .saturating_sub(host_reserved),
            host_vmm_free,
            host_vmm_reserved: host_reserved,
        }
    }

    /// Issue a fresh tag. Zero means "free" and `u64::MAX` means "page outside
    /// the pool" in [`PageTagMismatch`]'s diagnostics, so neither is issued.
    fn fresh_tag(&mut self) -> u64 {
        let tag = self.next_tag.max(1);
        self.next_tag = tag.checked_add(1).unwrap_or(1);
        if self.next_tag == u64::MAX {
            self.next_tag = 1;
        }
        tag
    }

    /// Pop the `count` lowest free page ids into `dst` in strictly ascending
    /// order. Caller must verify `count <= self.free_count`.
    fn take_lowest(&mut self, count: usize, dst: &mut Vec<u64>) {
        if count == 0 {
            return;
        }
        let start_len = dst.len();
        let mut remaining = count;
        let mut w = self.min_free_word;
        while remaining > 0 {
            while self.free_bits[w] == 0 {
                w += 1;
            }
            let mut word = self.free_bits[w];
            let base = (w as u64) << 6;
            if word == u64::MAX && remaining >= 64 {
                for bit in 0..64u64 {
                    dst.push(base + bit);
                }
                self.free_bits[w] = 0;
                remaining -= 64;
                w += 1;
                continue;
            }
            while word != 0 && remaining > 0 {
                let tz = word.trailing_zeros() as u64;
                dst.push(base + tz);
                word &= word - 1;
                remaining -= 1;
            }
            self.free_bits[w] = word;
            if word == 0 {
                w += 1;
            }
        }
        self.min_free_word = w;
        self.free_count -= count;
        let vram_taken = count.min(self.vram_free_count);
        debug_assert_eq!(
            dst[start_len..]
                .iter()
                .filter(|&&p| (p as usize) < self.vram_boundary)
                .count(),
            vram_taken
        );
        self.vram_free_count -= vram_taken;
    }

    /// Pop `count` free page ids using the buddy allocator, strictly draining
    /// VRAM pages `< vram_boundary` before touching Host-VMM pages
    /// `>= vram_boundary`. Caller must verify `count <= self.free_count`.
    fn take_buddy(&mut self, after_page: Option<u64>, count: usize, dst: &mut Vec<u64>) {
        if count == 0 {
            return;
        }
        let vram_take = count.min(self.vram_free_count);
        if vram_take > 0 {
            let buddy = self
                .buddy
                .as_mut()
                .expect("VRAM buddy free lists present under Buddy policy");
            take_buddy_region(
                buddy,
                &mut self.free_bits,
                &mut self.min_free_word,
                0,
                self.vram_boundary,
                after_page,
                vram_take,
                dst,
            );
            self.vram_free_count -= vram_take;
        }
        let host_take = count - vram_take;
        if host_take > 0 {
            debug_assert_eq!(
                self.vram_free_count, 0,
                "Host-VMM pages must never be allocated while VRAM pages remain free"
            );
            let host_buddy = self
                .host_buddy
                .as_mut()
                .expect("Host-VMM buddy free lists present when host tier has pages");
            take_buddy_region(
                host_buddy,
                &mut self.free_bits,
                &mut self.min_free_word,
                self.vram_boundary,
                self.capacity,
                after_page,
                host_take,
                dst,
            );
        }
        self.free_count -= count;
    }

    fn take_pages(&mut self, after_page: Option<u64>, count: usize, dst: &mut Vec<u64>) {
        match self.policy {
            PageAllocPolicy::FirstFit => self.take_lowest(count, dst),
            PageAllocPolicy::Buddy => self.take_buddy(after_page, count, dst),
        }
    }

    fn tier_free_count(&self, tier: PageTier) -> usize {
        match tier {
            PageTier::Vram => self.vram_free_count,
            PageTier::HostVmm => self.free_count.saturating_sub(self.vram_free_count),
        }
    }

    /// Pop `count` lowest free page ids strictly within `[range_start, range_end)`.
    /// Caller must verify `count <= available` inside that range.
    fn take_lowest_in_range(
        &mut self,
        range_start: usize,
        range_end: usize,
        tier: PageTier,
        count: usize,
        dst: &mut Vec<u64>,
    ) {
        if count == 0 {
            return;
        }
        let mut remaining = count;
        let first_word = range_start >> 6;
        let last_word = (range_end - 1) >> 6;
        let start_bit = range_start & 63;
        let end_rem = range_end & 63;
        let end_mask = if end_rem == 0 {
            u64::MAX
        } else {
            (1u64 << end_rem) - 1
        };

        let mut w = if range_start == 0 {
            self.min_free_word
        } else {
            first_word.max(self.min_free_word)
        };
        while remaining > 0 && w <= last_word {
            let mut allowed = u64::MAX;
            if w == first_word && start_bit != 0 {
                allowed &= u64::MAX << start_bit;
            }
            if w == last_word {
                allowed &= end_mask;
            }
            let mut word = self.free_bits[w] & allowed;
            if word == 0 {
                w += 1;
                continue;
            }
            let base = (w as u64) << 6;
            if word == u64::MAX && remaining >= 64 {
                for bit in 0..64u64 {
                    dst.push(base + bit);
                }
                self.free_bits[w] = 0;
                remaining -= 64;
                w += 1;
                continue;
            }
            let mut taken_mask = 0u64;
            while word != 0 && remaining > 0 {
                let tz = word.trailing_zeros() as u64;
                dst.push(base + tz);
                taken_mask |= 1u64 << tz;
                word &= word - 1;
                remaining -= 1;
            }
            self.free_bits[w] &= !taken_mask;
            w += 1;
        }
        debug_assert_eq!(remaining, 0, "tier range must satisfy verified free count");
        while self.min_free_word < self.free_bits.len() && self.free_bits[self.min_free_word] == 0 {
            self.min_free_word += 1;
        }
        self.free_count -= count;
        if tier == PageTier::Vram {
            self.vram_free_count -= count;
        }
    }

    fn take_pages_in_tier(&mut self, tier: PageTier, count: usize, dst: &mut Vec<u64>) {
        if count == 0 {
            return;
        }
        match (self.policy, tier) {
            (PageAllocPolicy::FirstFit, PageTier::Vram) => {
                self.take_lowest_in_range(0, self.vram_boundary, PageTier::Vram, count, dst);
            }
            (PageAllocPolicy::FirstFit, PageTier::HostVmm) => {
                self.take_lowest_in_range(
                    self.vram_boundary,
                    self.capacity,
                    PageTier::HostVmm,
                    count,
                    dst,
                );
            }
            (PageAllocPolicy::Buddy, PageTier::Vram) => {
                let buddy = self
                    .buddy
                    .as_mut()
                    .expect("VRAM buddy free lists present under Buddy policy");
                take_buddy_region(
                    buddy,
                    &mut self.free_bits,
                    &mut self.min_free_word,
                    0,
                    self.vram_boundary,
                    None,
                    count,
                    dst,
                );
                self.vram_free_count -= count;
                self.free_count -= count;
            }
            (PageAllocPolicy::Buddy, PageTier::HostVmm) => {
                let host_buddy = self
                    .host_buddy
                    .as_mut()
                    .expect("Host-VMM buddy free lists present when host tier has pages");
                take_buddy_region(
                    host_buddy,
                    &mut self.free_bits,
                    &mut self.min_free_word,
                    self.vram_boundary,
                    self.capacity,
                    None,
                    count,
                    dst,
                );
                self.free_count -= count;
            }
        }
    }

    fn return_pages(&mut self, pages: &[u64]) -> Result<(), PagePoolError> {
        // A frozen pool is the stop disposition of a rank that abandoned a
        // launch it cannot prove complete (#563): the pages may still be
        // written by that launch, so they are never re-leased. The process is
        // exiting, so the ids and their tags are simply retained.
        if self.frozen {
            return Ok(());
        }
        // Validate and mark each bit in one zero-allocation pass, rolling back
        // any bits already set if a corrupt lease names an out-of-range,
        // duplicate, or already-free page.
        let mut min_w = self.min_free_word;
        let mut applied = 0usize;
        let mut vram_returned = 0usize;
        for &page in pages {
            if page >= self.capacity as u64 {
                for &prev in &pages[..applied] {
                    let p = prev as usize;
                    self.free_bits[p >> 6] &= !(1u64 << (p & 63));
                }
                return Err(PagePoolError::PageOutOfRange {
                    page,
                    capacity: self.capacity,
                });
            }
            let p = page as usize;
            let w = p >> 6;
            let mask = 1u64 << (p & 63);
            if (self.free_bits[w] & mask) != 0 {
                for &prev in &pages[..applied] {
                    let pp = prev as usize;
                    self.free_bits[pp >> 6] &= !(1u64 << (pp & 63));
                }
                return Err(PagePoolError::DuplicatePage { page });
            }
            self.free_bits[w] |= mask;
            if w < min_w {
                min_w = w;
            }
            if p < self.vram_boundary {
                vram_returned += 1;
            }
            applied += 1;
        }
        self.min_free_word = min_w;
        self.free_count += applied;
        self.vram_free_count += vram_returned;
        if self.policy == PageAllocPolicy::Buddy {
            if self.host_buddy.is_none() || vram_returned == pages.len() {
                if let Some(buddy) = self.buddy.as_mut() {
                    buddy.insert_pages(pages);
                }
            } else if vram_returned == 0 {
                let boundary = self.vram_boundary as u64;
                if let Some(host_buddy) = self.host_buddy.as_mut() {
                    host_buddy.insert_pages_shifted(pages, boundary);
                }
            } else {
                // Single-pass zero-allocation split across VRAM and Host-NUMA VMM
                // buddy lists, streaming contiguous ascending runs per tier.
                let boundary = self.vram_boundary as u64;
                let mut vram_run: Option<(u64, u64)> = None;
                let mut host_run: Option<(u64, u64)> = None;
                for &p in pages {
                    if p < boundary {
                        match &mut vram_run {
                            Some((start, len)) if p == *start + *len => *len += 1,
                            Some((start, len)) => {
                                if let Some(buddy) = self.buddy.as_mut() {
                                    buddy.insert_range(*start, *len);
                                }
                                *start = p;
                                *len = 1;
                            }
                            None => vram_run = Some((p, 1)),
                        }
                    } else {
                        let lp = p - boundary;
                        match &mut host_run {
                            Some((start, len)) if lp == *start + *len => *len += 1,
                            Some((start, len)) => {
                                if let Some(host_buddy) = self.host_buddy.as_mut() {
                                    host_buddy.insert_range(*start, *len);
                                }
                                *start = lp;
                                *len = 1;
                            }
                            None => host_run = Some((lp, 1)),
                        }
                    }
                }
                if let (Some((start, len)), Some(buddy)) = (vram_run, self.buddy.as_mut()) {
                    buddy.insert_range(start, len);
                }
                if let (Some((start, len)), Some(host_buddy)) = (host_run, self.host_buddy.as_mut())
                {
                    host_buddy.insert_range(start, len);
                }
            }
        }
        for &page in pages {
            self.tags[page as usize] = 0;
        }
        self.hygiene.released(pages);
        Ok(())
    }
}

/// A fixed set of KV page ids with configurable deterministic allocation
/// ([`PageAllocPolicy::FirstFit`] or [`PageAllocPolicy::Buddy`]).
#[derive(Debug, Clone)]
pub struct PagePool {
    inner: Arc<Mutex<Inner>>,
    /// Immutable pool geometry/config cached lock-free on the handle so
    /// hot-path tier/bounds/policy/hygiene queries never acquire `inner`.
    capacity: usize,
    vram_boundary: usize,
    policy: PageAllocPolicy,
    hygiene: KvHygiene,
}

impl PagePool {
    /// A pool over page ids `0..capacity_pages`, all free.
    #[must_use]
    pub fn new(capacity_pages: usize) -> Self {
        Self::with_hygiene(capacity_pages, KvHygiene::Off)
    }

    /// A pool over page ids `0..capacity_pages` with an explicit hygiene policy.
    ///
    /// `strict` withholds page 0 from the free set: a package's `-1` padding
    /// entry is documented by the upstream kernels to gather physical record 0,
    /// so keeping that record at zero and out of every request is the only way
    /// the padding path can be harmless. The cost is one usable page per plane;
    /// [`PagePool::stats`] reports it as `reserved_pages`.
    #[must_use]
    pub fn with_hygiene(capacity_pages: usize, hygiene: KvHygiene) -> Self {
        Self::with_hygiene_and_policy(capacity_pages, hygiene, PageAllocPolicy::FirstFit)
    }

    /// A pool over page ids `0..capacity_pages` with explicit hygiene and
    /// allocation policy ([`PageAllocPolicy::FirstFit`] or
    /// [`PageAllocPolicy::Buddy`]).
    #[must_use]
    pub fn with_hygiene_and_policy(
        capacity_pages: usize,
        hygiene: KvHygiene,
        policy: PageAllocPolicy,
    ) -> Self {
        Self::with_tiers(capacity_pages, 0, hygiene, policy)
    }

    /// A two-tier VRAM + Host-NUMA VMM pool over contiguous physical page ids:
    /// - `0..vram_pages` live in device VRAM and are strictly preferred by both
    ///   [`PageAllocPolicy::FirstFit`] and [`PageAllocPolicy::Buddy`].
    /// - `vram_pages..vram_pages + host_vmm_pages` live in Host-NUMA CUDA VMM
    ///   and are leased only once all VRAM pages are exhausted.
    #[must_use]
    pub fn with_tiers(
        vram_pages: usize,
        host_vmm_pages: usize,
        hygiene: KvHygiene,
        policy: PageAllocPolicy,
    ) -> Self {
        let capacity_pages = vram_pages.saturating_add(host_vmm_pages);
        let hygiene = PageHygiene::new(hygiene, capacity_pages);
        let words = capacity_pages.div_ceil(64);
        let mut free_bits = vec![u64::MAX; words];
        let rem = capacity_pages & 63;
        if rem != 0 {
            free_bits[words - 1] = (1u64 << rem) - 1;
        }
        let mut free_count = capacity_pages;
        let mut vram_free_count = vram_pages;
        let reserved = hygiene.reserved_page();
        if let Some(reserved) = reserved {
            let idx = reserved as usize;
            if idx < capacity_pages {
                free_bits[idx >> 6] &= !(1u64 << (idx & 63));
                free_count -= 1;
                if idx < vram_pages {
                    vram_free_count -= 1;
                }
            }
        }
        let (buddy, host_buddy) = match policy {
            PageAllocPolicy::FirstFit => (None, None),
            PageAllocPolicy::Buddy => {
                let mut vram_lists = BuddyFreeLists::new(vram_pages);
                if vram_pages > 0 {
                    match reserved {
                        Some(r) if (r as usize) < vram_pages => {
                            if r > 0 {
                                vram_lists.insert_range(0, r);
                            }
                            let after = r + 1;
                            if (after as usize) < vram_pages {
                                vram_lists.insert_range(after, vram_pages as u64 - after);
                            }
                        }
                        _ => vram_lists.insert_range(0, vram_pages as u64),
                    }
                }
                let host_lists = if host_vmm_pages > 0 {
                    let mut lists = BuddyFreeLists::new(host_vmm_pages);
                    match reserved {
                        Some(r) if (r as usize) >= vram_pages && (r as usize) < capacity_pages => {
                            let local_r = r - vram_pages as u64;
                            if local_r > 0 {
                                lists.insert_range(0, local_r);
                            }
                            let after = local_r + 1;
                            if (after as usize) < host_vmm_pages {
                                lists.insert_range(after, host_vmm_pages as u64 - after);
                            }
                        }
                        _ => lists.insert_range(0, host_vmm_pages as u64),
                    }
                    Some(lists)
                } else {
                    None
                };
                (Some(vram_lists), host_lists)
            }
        };
        let hygiene_mode = hygiene.mode();
        Self {
            inner: Arc::new(Mutex::new(Inner {
                capacity: capacity_pages,
                vram_boundary: vram_pages,
                free_bits,
                free_count,
                vram_free_count,
                min_free_word: 0,
                policy,
                buddy,
                host_buddy,
                tags: vec![0; capacity_pages],
                next_tag: 1,
                watermark: 0,
                leases: 0,
                pages_leased: 0,
                refusals: 0,
                last_lease_pages: 0,
                max_lease_pages: 0,
                hygiene,
                frozen: false,
            })),
            capacity: capacity_pages,
            vram_boundary: vram_pages,
            policy,
            hygiene: hygiene_mode,
        }
    }

    /// Physical page id boundary separating VRAM (`< vram_boundary`) from
    /// Host-NUMA VMM (`>= vram_boundary`). Equals `capacity()` on pure-VRAM pools.
    #[inline]
    #[must_use]
    pub fn vram_boundary(&self) -> usize {
        self.vram_boundary
    }

    /// Whether `page_id` belongs to the Host-NUMA VMM tier (`>= vram_boundary`).
    #[inline]
    #[must_use]
    pub fn is_host_vmm_page(&self, page_id: u64) -> bool {
        page_id >= self.vram_boundary as u64 && page_id < self.capacity as u64
    }

    /// Physical memory tier holding `page_id`, or `None` when out of range.
    #[inline]
    #[must_use]
    pub fn page_tier(&self, page_id: u64) -> Option<PageTier> {
        if page_id >= self.capacity as u64 {
            None
        } else if (page_id as usize) < self.vram_boundary {
            Some(PageTier::Vram)
        } else {
            Some(PageTier::HostVmm)
        }
    }

    /// Whether this pool has any Host-NUMA CUDA VMM spillover pages configured.
    #[inline]
    #[must_use]
    pub fn has_host_vmm_tier(&self) -> bool {
        self.capacity > self.vram_boundary
    }

    /// Lease exactly `pages` ids strictly from `tier` (`PageTier::Vram` or
    /// `PageTier::HostVmm`).
    ///
    /// Unlike [`Self::lease`], this never spills across tiers: demoting cold
    /// prefixes to Host-NUMA VMM requests `PageTier::HostVmm` even while VRAM
    /// still has free headroom, and promoting hot pages back to GDDR7 requests
    /// `PageTier::Vram` and fails closed with [`KvPoolExhausted`] if VRAM is
    /// full.
    ///
    /// # Errors
    /// [`KvPoolExhausted`] when fewer than `pages` are free in `tier`. No page
    /// is taken in that case.
    pub fn lease_in_tier(
        &self,
        tier: PageTier,
        pages: usize,
    ) -> Result<PageLease, KvPoolExhausted> {
        let mut inner = self.lock();
        let available = inner.tier_free_count(tier);
        if pages > available {
            inner.refusals += 1;
            return Err(KvPoolExhausted {
                wanted: pages,
                available,
            });
        }
        let mut ids = Vec::with_capacity(pages);
        inner.take_pages_in_tier(tier, pages, &mut ids);
        let tag = inner.fresh_tag();
        let vram_boundary = inner.vram_boundary as u64;
        let capacity = inner.capacity as u64;
        let vram_pages = if tier == PageTier::Vram { pages } else { 0 };
        for &id in &ids {
            inner.tags[id as usize] = tag;
        }
        let in_use = inner.in_use();
        inner.watermark = inner.watermark.max(in_use);
        inner.leases += 1;
        inner.pages_leased += pages as u64;
        inner.last_lease_pages = pages;
        inner.max_lease_pages = inner.max_lease_pages.max(pages);
        let to_clear = inner.hygiene.lease(&ids);
        Ok(PageLease {
            pool: Arc::clone(&self.inner),
            pages: Some(ids),
            tag,
            to_clear,
            vram_boundary,
            capacity,
            vram_pages,
        })
    }

    /// Per-tier capacity, in-use, and free counts for VRAM and Host-NUMA VMM.
    #[must_use]
    pub fn tier_stats(&self) -> PagePoolTierStats {
        self.lock().tier_stats()
    }

    /// The allocation policy this pool uses.
    #[inline]
    #[must_use]
    pub fn policy(&self) -> PageAllocPolicy {
        self.policy
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        // A panic while holding this lock can only come from a bug in this
        // module; recover instead of turning every later request into a panic.
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[must_use]
    pub fn free_pages(&self) -> usize {
        self.lock().free_count
    }

    #[must_use]
    pub fn in_use(&self) -> usize {
        self.lock().in_use()
    }

    /// The free page ids, ascending.
    ///
    /// A read-only ownership surface: a caller that must compare the exact
    /// pages a world owns across a failed-and-retried wave (the launch-gate
    /// survivability test) needs the id set, not only its count. It takes the
    /// same lock as the other accessors and changes no state.
    #[must_use]
    pub fn free_ids(&self) -> Vec<u64> {
        let inner = self.lock();
        let mut out = Vec::with_capacity(inner.free_count);
        for (offset, &bits) in inner.free_bits[inner.min_free_word..].iter().enumerate() {
            let mut word = bits;
            if word == 0 {
                continue;
            }
            let base = ((inner.min_free_word + offset) as u64) << 6;
            while word != 0 {
                let tz = word.trailing_zeros() as u64;
                out.push(base + tz);
                word &= word - 1;
            }
        }
        out
    }

    /// Peak in-use pages since this pool was created. Never decreases.
    #[must_use]
    pub fn watermark(&self) -> usize {
        self.lock().watermark
    }

    /// Stop recycling pages: every lease that is live now keeps its ids for the
    /// rest of the process, and dropping it returns nothing.
    ///
    /// This is the dispose-at-exit half of #563's rule: a launch this rank could
    /// not prove complete may still write the pages of its rows, so no page it
    /// names may reach another owner. A frozen pool therefore ignores returns
    /// (and their tags stay live, so a later `verify_all` still names the owner)
    /// and grants nothing the frozen leases held. It is called only on a stop
    /// that abandoned such a launch; the process is exiting, so the retained
    /// ids are not a leak that matters.
    pub fn freeze(&self) {
        self.lock().frozen = true;
    }

    /// Whether returns are ignored because the pool was frozen.
    #[must_use]
    pub fn frozen(&self) -> bool {
        self.lock().frozen
    }

    /// Lease exactly `pages` ids according to the pool's [`PageAllocPolicy`].
    ///
    /// # Errors
    /// [`KvPoolExhausted`] when fewer than `pages` are free. No page is taken in
    /// that case.
    pub fn lease(&self, pages: usize) -> Result<PageLease, KvPoolExhausted> {
        self.lease_after(None, pages)
    }

    /// Lease exactly `pages` ids, preferring physical pages immediately
    /// following `after_page` when the pool uses [`PageAllocPolicy::Buddy`] so
    /// decode growth and multi-turn continuations stay in one contiguous
    /// physical run. Falls back identically to [`Self::lease`] under
    /// [`PageAllocPolicy::FirstFit`].
    ///
    /// # Errors
    /// [`KvPoolExhausted`] when fewer than `pages` are free. No page is taken in
    /// that case.
    pub fn lease_after(
        &self,
        after_page: Option<u64>,
        pages: usize,
    ) -> Result<PageLease, KvPoolExhausted> {
        let mut inner = self.lock();
        if pages > inner.free_count {
            inner.refusals += 1;
            return Err(KvPoolExhausted {
                wanted: pages,
                available: inner.free_count,
            });
        }
        let mut ids = Vec::with_capacity(pages);
        inner.take_pages(after_page, pages, &mut ids);
        let tag = inner.fresh_tag();
        let vram_boundary = inner.vram_boundary as u64;
        let capacity = inner.capacity as u64;
        let mut vram_pages = 0usize;
        for &id in &ids {
            inner.tags[id as usize] = tag;
            vram_pages += usize::from(id < vram_boundary);
        }
        let in_use = inner.in_use();
        inner.watermark = inner.watermark.max(in_use);
        inner.leases += 1;
        inner.pages_leased += pages as u64;
        inner.last_lease_pages = pages;
        inner.max_lease_pages = inner.max_lease_pages.max(pages);
        let to_clear = inner.hygiene.lease(&ids);
        Ok(PageLease {
            pool: Arc::clone(&self.inner),
            pages: Some(ids),
            tag,
            to_clear,
            vram_boundary,
            capacity,
            vram_pages,
        })
    }

    /// Lease one page group per entry in `pages`, all under a single lock.
    ///
    /// This is the admission primitive for a wave of lanes: the whole sum must
    /// fit before any id moves, so a wave either owns every page it asked for or
    /// holds nothing. Group `i` receives `pages[i]` free ids according to the
    /// pool's configured [`PageAllocPolicy`] (lowest-first under `FirstFit`, or
    /// contiguous buddy runs under `Buddy`), in input order, which is exactly
    /// what the same sequence of [`Self::lease`] calls would have returned.
    ///
    /// An empty `pages` returns an empty vector and changes no counter.
    ///
    /// # Errors
    /// [`KvPoolExhausted`] when the sum of `pages` (saturating) exceeds the free
    /// count. No page is taken and no lease is created in that case.
    pub fn lease_wave(&self, pages: &[usize]) -> Result<Vec<PageLease>, KvPoolExhausted> {
        let mut inner = self.lock();
        if pages.is_empty() {
            return Ok(Vec::new());
        }
        let wanted = pages.iter().fold(0usize, |sum, &n| sum.saturating_add(n));
        if wanted > inner.free_count {
            inner.refusals += 1;
            return Err(KvPoolExhausted {
                wanted,
                available: inner.free_count,
            });
        }
        // The sum fits, so pop each lane directly from the lowest free ids;
        // the wave is all-or-nothing and avoids an intermediate flat copy.
        let mut leases = Vec::with_capacity(pages.len());
        let mut largest = 0usize;
        let vram_boundary = inner.vram_boundary as u64;
        let capacity = inner.capacity as u64;
        for &count in pages {
            let mut lane = Vec::with_capacity(count);
            inner.take_pages(None, count, &mut lane);
            let tag = inner.fresh_tag();
            let mut vram_pages = 0usize;
            for &id in &lane {
                inner.tags[id as usize] = tag;
                vram_pages += usize::from(id < vram_boundary);
            }
            let to_clear = inner.hygiene.lease(&lane);
            leases.push(PageLease {
                pool: Arc::clone(&self.inner),
                pages: Some(lane),
                tag,
                to_clear,
                vram_boundary,
                capacity,
                vram_pages,
            });
            largest = largest.max(count);
        }
        let in_use = inner.in_use();
        inner.watermark = inner.watermark.max(in_use);
        inner.leases += pages.len() as u64;
        inner.pages_leased += wanted as u64;
        let last = pages.last().copied().unwrap_or(0);
        inner.last_lease_pages = last;
        inner.max_lease_pages = inner.max_lease_pages.max(largest);
        Ok(leases)
    }

    #[must_use]
    pub fn stats(&self) -> PagePoolStats {
        let inner = self.lock();
        PagePoolStats {
            capacity: inner.capacity,
            in_use: inner.in_use(),
            free: inner.free_count,
            watermark: inner.watermark,
            leases: inner.leases,
            pages_leased: inner.pages_leased,
            refusals: inner.refusals,
            last_lease_pages: inner.last_lease_pages,
            max_lease_pages: inner.max_lease_pages,
            reserved_pages: usize::from(inner.hygiene.reserved_page().is_some()),
            pages_cleared_on_reuse: inner.hygiene.stats().pages_cleared_on_reuse,
            alias_pages_cleared: inner.hygiene.stats().alias_pages_cleared,
        }
    }

    /// Restore the monotonic counters a [`PagePoolStats`] snapshot recorded.
    ///
    /// The boot self-test runs before any client is served and restores the
    /// rank to its pre-window counters afterwards, so a scrape cannot see the
    /// test's leases. Live state (the free set, tags and `in_use`) is not
    /// touched: the window's requests have already returned their leases.
    pub fn restore_statistics(&self, baseline: &PagePoolStats) {
        let mut inner = self.lock();
        inner.watermark = baseline.watermark;
        inner.leases = baseline.leases;
        inner.pages_leased = baseline.pages_leased;
        inner.refusals = baseline.refusals;
        inner.last_lease_pages = baseline.last_lease_pages;
        inner.max_lease_pages = baseline.max_lease_pages;
        inner.hygiene.restore_clear_counts(
            baseline.pages_cleared_on_reuse,
            baseline.alias_pages_cleared,
        );
    }

    /// The hygiene policy this pool was built with.
    #[inline]
    #[must_use]
    pub fn hygiene(&self) -> KvHygiene {
        self.hygiene
    }

    /// Release a snapshot alias: `strict` returns the page ids the caller must
    /// clear now and leaves them marked so a missed clear still fails closed.
    #[must_use]
    pub fn release_alias(&self, pages: &[u64]) -> Vec<u64> {
        self.lock().hygiene.release_alias(pages)
    }

    /// Record that the pages [`PagePool::release_alias`] returned were cleared.
    pub fn alias_cleared(&self, pages: &[u64]) {
        self.lock().hygiene.alias_cleared(pages);
    }

    /// Record that `pages` were cleared after a lease returned them. This
    /// consumes the dirty set without attributing the work to an alias; a
    /// release-time clear uses it after the lease is dropped.
    pub fn note_cleared(&self, pages: &[u64]) {
        self.lock().hygiene.cleared(pages);
    }

    /// Verify every `(page, expected tag)` pair under one lock.
    ///
    /// An empty result means every check matched. Pages outside the pool's
    /// capacity report `found = u64::MAX`; a free page reports `found = 0`.
    /// This is a read-time consistency check: it never allocates a lease and
    /// never changes the pool's state.
    /// The iterator runs under the pool lock and must not re-enter this pool.
    #[must_use]
    pub fn verify_all<T: std::borrow::Borrow<PageTagCheck>>(
        &self,
        checks: impl IntoIterator<Item = T>,
    ) -> Vec<PageTagMismatch> {
        let inner = self.lock();
        let mut mismatches = Vec::new();
        for check in checks {
            let check = check.borrow();
            let found = inner
                .tags
                .get(check.page as usize)
                .copied()
                .unwrap_or(u64::MAX);
            if found != check.expected {
                mismatches.push(PageTagMismatch {
                    row: check.row,
                    slot: check.slot,
                    page: check.page,
                    expected: check.expected,
                    found,
                });
            }
        }
        mismatches
    }
}

/// The pages one request owns until it completes or is cancelled.
///
/// Dropping the lease returns its pages. Call [`PageLease::free`] to observe the
/// result; a second call is [`PagePoolError::AlreadyFreed`].
#[derive(Debug)]
pub struct PageLease {
    pool: Arc<Mutex<Inner>>,
    pages: Option<Vec<u64>>,
    /// The tag stamped on every page this lease owns. Nonzero while live.
    tag: u64,
    /// Pages that held a previous owner's bytes when this lease was granted.
    /// Empty until [`PageLease::mark_cleared`] reports the device memsets.
    to_clear: Vec<u64>,
    /// Immutable pool geometry cached at grant: ids below `vram_boundary` are
    /// owning-GPU VRAM pages and the rest are Host-NUMA VMM pages.
    vram_boundary: u64,
    /// Pool capacity cached for the exact-range fallback in
    /// [`PageLease::host_vmm_pages_in_range`].
    capacity: u64,
    /// Cached count of `pages` ids below `vram_boundary`, maintained by every
    /// page-list mutation so [`PageLease::tier_counts`] and the wave-boundary
    /// idle Host-VMM selector avoid scanning every page id per lease.
    vram_pages: usize,
}

impl PageLease {
    /// Whether this lease originated in `pool` or one of its cloned handles.
    /// Page IDs and tags alone are not unique across independent pools.
    #[must_use]
    pub fn belongs_to(&self, pool: &PagePool) -> bool {
        Arc::ptr_eq(&self.pool, &pool.inner)
    }

    /// The tag this lease was granted. Nonzero for a live lease.
    #[must_use]
    pub fn tag(&self) -> u64 {
        self.tag
    }

    /// The leased page ids, in allocation order (ascending for a fresh lease).
    #[must_use]
    pub fn pages(&self) -> &[u64] {
        self.pages.as_deref().unwrap_or(&[])
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.pages().len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pages().is_empty()
    }

    /// Pages that must be cleared before this lease's owner writes KV.
    ///
    /// `strict` populates this from the pool's dirty set; `off` and `boot`
    /// leave it empty because they promise no clear-on-reuse. Clear the bytes
    /// through every KV plane, then call [`PageLease::mark_cleared`] so the pool
    /// can count the reuse and stop reporting them.
    #[must_use]
    pub fn clear_list(&self) -> &[u64] {
        &self.to_clear
    }

    /// Report that [`PageLease::clear_list`] was cleared on the device.
    ///
    /// A caller that skips this leaves the pages marked; the next lease lists
    /// them again, so a lost device call is a repeated clear, never stale KV.
    pub fn mark_cleared(&mut self) {
        if self.to_clear.is_empty() {
            return;
        }
        let mut inner = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        inner.hygiene.cleared(&self.to_clear);
        self.to_clear.clear();
    }

    /// Move the first `pages` ids into a new lease and keep the rest here.
    ///
    /// This is how a completed request hands its stored prefix to the cache and
    /// returns the answer tail in the same operation: both leases keep pointing
    /// at the same pool, the pool's free set is untouched, and the ids never
    /// become briefly free (which would let another request lease them while a
    /// cache entry still reads them). `pages == 0` yields an empty lease and
    /// leaves this lease unchanged; `pages == len` moves every id.
    ///
    /// # Errors
    /// [`PagePoolError::AlreadyFreed`] if this lease was already returned, or
    /// [`PagePoolError::SplitOutOfRange`] if `pages` exceeds its length. In both
    /// cases the lease is unchanged (for `AlreadyFreed`, still freed).
    pub fn split_prefix(&mut self, pages: usize) -> Result<PageLease, PagePoolError> {
        let Some(mut ids) = self.pages.take() else {
            return Err(PagePoolError::AlreadyFreed);
        };
        if pages > ids.len() {
            let len = ids.len();
            self.pages = Some(ids);
            return Err(PagePoolError::SplitOutOfRange { wanted: pages, len });
        }
        let tail = ids.split_off(pages);
        let boundary = self.vram_boundary;
        // Splitting a long checkpoint near its end must not rescan the
        // retained prefix. Homogeneous leases need no page inspection.
        let prefix_vram_pages = if self.vram_pages == 0 {
            0
        } else if self.vram_pages == ids.len() + tail.len() {
            ids.len()
        } else if ids.len() <= tail.len() {
            ids.iter().filter(|&&id| id < boundary).count()
        } else {
            self.vram_pages - tail.iter().filter(|&&id| id < boundary).count()
        };
        let tail_vram_pages = self.vram_pages - prefix_vram_pages;
        let prefix_clear = if self.to_clear.is_empty() {
            Vec::new()
        } else if ids.windows(2).all(|w| w[0] < w[1]) {
            let mut prefix_clear = Vec::new();
            let mut tail_clear = Vec::new();
            if self.to_clear.windows(2).all(|w| w[0] < w[1]) {
                // Both slices are strictly ascending: two-pointer linear merge.
                let mut i = 0usize;
                for page in self.to_clear.drain(..) {
                    while i < ids.len() && ids[i] < page {
                        i += 1;
                    }
                    if i < ids.len() && ids[i] == page {
                        prefix_clear.push(page);
                    } else {
                        tail_clear.push(page);
                    }
                }
            } else {
                for page in self.to_clear.drain(..) {
                    if ids.binary_search(&page).is_ok() {
                        prefix_clear.push(page);
                    } else {
                        tail_clear.push(page);
                    }
                }
            }
            self.to_clear = tail_clear;
            prefix_clear
        } else {
            let moved: BTreeSet<u64> = ids.iter().copied().collect();
            let (prefix_clear, tail_clear): (Vec<u64>, Vec<u64>) = self
                .to_clear
                .drain(..)
                .partition(|page| moved.contains(page));
            self.to_clear = tail_clear;
            prefix_clear
        };
        self.pages = Some(tail);
        self.vram_pages = tail_vram_pages;
        Ok(PageLease {
            pool: Arc::clone(&self.pool),
            pages: Some(ids),
            tag: self.tag,
            to_clear: prefix_clear,
            vram_boundary: boundary,
            capacity: self.capacity,
            vram_pages: prefix_vram_pages,
        })
    }

    /// Move every page of `tail` into this lease.
    ///
    /// This is the grow-in-place primitive: a continuation's freshly written
    /// suffix lease is appended to the resident entry's prefix lease, so the
    /// entry owns one longer page list without freeing or reallocating either
    /// half. The moved ids keep the pool's free set untouched and are re-tagged
    /// to this lease's ownership epoch, because every page of a restored
    /// prefix is checked against the entry's one tag at the next launch. Only a
    /// lease whose last launch has been read back may be appended: retagging
    /// makes an older in-flight check fail closed.
    ///
    /// `tail` is left empty but live; dropping it is a no-op. Both leases must
    /// come from the same [`PagePool`].
    ///
    /// # Errors
    /// [`PagePoolError::AlreadyFreed`] if either lease was already returned, or
    /// [`PagePoolError::ForeignLease`] when the ids belong to another pool. In
    /// both cases neither lease's page list changes.
    pub fn append(&mut self, tail: &mut PageLease) -> Result<(), PagePoolError> {
        if !Arc::ptr_eq(&self.pool, &tail.pool) {
            return Err(PagePoolError::ForeignLease);
        }
        if self.pages.is_none() {
            return Err(PagePoolError::AlreadyFreed);
        }
        let Some(tail_pages) = tail.pages.take() else {
            return Err(PagePoolError::AlreadyFreed);
        };
        let tail_vram_pages = tail.vram_pages;
        {
            let mut inner = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            for page in &tail_pages {
                inner.tags[*page as usize] = self.tag;
            }
        }
        self.pages
            .as_mut()
            .expect("checked live above")
            .extend(tail_pages);
        self.vram_pages = self.vram_pages.saturating_add(tail_vram_pages);
        tail.vram_pages = 0;
        self.to_clear.append(&mut tail.to_clear);
        Ok(())
    }

    /// Take every page owned by `head` and place them before this lease's own
    /// pages in token order without returning a single id to the pool.
    ///
    /// This is the interior-merge counterpart of [`Self::append`]: when a
    /// parent checkpoint is folded into its only child, the parent's pages
    /// precede the child's pages in the child's advertised `pages` list, so
    /// prepending keeps `lease.pages()` aligned 1:1 with the tail of
    /// `entry.pages` (required by live VMM tier migration and hit promotion).
    /// Moved ids are re-tagged to this lease's ownership epoch and `head` is
    /// left freed so dropping it is a no-op.
    ///
    /// # Errors
    /// [`PagePoolError::AlreadyFreed`] if either lease was already returned, or
    /// [`PagePoolError::ForeignLease`] when the ids belong to another pool. In
    /// both cases neither lease's page list changes.
    pub fn prepend(&mut self, head: &mut PageLease) -> Result<(), PagePoolError> {
        if !Arc::ptr_eq(&self.pool, &head.pool) {
            return Err(PagePoolError::ForeignLease);
        }
        if self.pages.is_none() {
            return Err(PagePoolError::AlreadyFreed);
        }
        let Some(mut head_pages) = head.pages.take() else {
            return Err(PagePoolError::AlreadyFreed);
        };
        let head_vram_pages = head.vram_pages;
        {
            let mut inner = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            for page in &head_pages {
                inner.tags[*page as usize] = self.tag;
            }
        }
        let tail_pages = self.pages.take().expect("checked live above");
        head_pages.extend(tail_pages);
        self.pages = Some(head_pages);
        self.vram_pages = self.vram_pages.saturating_add(head_vram_pages);
        head.vram_pages = 0;
        let mut merged_clear = std::mem::take(&mut head.to_clear);
        merged_clear.append(&mut self.to_clear);
        self.to_clear = merged_clear;
        Ok(())
    }

    /// Re-stamp every page of this lease under `tag` and adopt it.
    ///
    /// A parent-linked checkpoint chain shares one ownership epoch: the head's
    /// tag. A child's tail is leased fresh (its own tag), then handed to the
    /// child entry whose advertised span also names its ancestors' pages; one
    /// restore tag-checks the whole span with the chain's single epoch, so the
    /// tail must carry the lineage tag before the entry is advertised. Pages
    /// are never re-leased while any lease names them (`return_pages` clears
    /// the tag only when the last owner returns), so adopting a live ancestor's
    /// tag cannot collide with a different owner.
    ///
    /// # Errors
    /// [`PagePoolError::AlreadyFreed`] if this lease was already returned, or
    /// [`PagePoolError::InvalidTag`] for tag zero. In both cases the lease and
    /// every page tag are unchanged.
    pub fn adopt_tag(&mut self, tag: u64) -> Result<(), PagePoolError> {
        if tag == 0 {
            return Err(PagePoolError::InvalidTag);
        }
        let Some(pages) = self.pages.as_ref() else {
            return Err(PagePoolError::AlreadyFreed);
        };
        {
            let mut inner = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            for page in pages {
                inner.tags[*page as usize] = tag;
            }
        }
        self.tag = tag;
        Ok(())
    }

    /// Cached O(1) count `(vram_pages, host_vmm_pages)` currently held by
    /// this lease.
    #[must_use]
    pub fn tier_counts(&self) -> (usize, usize) {
        let Some(pages) = self.pages.as_ref() else {
            return (0, 0);
        };
        debug_assert!(self.vram_pages <= pages.len());
        let vram = self.vram_pages;
        let host = pages.len().saturating_sub(vram);
        (vram, host)
    }

    /// Count pages below the physical VRAM limit supplied by the consumer.
    /// A different pool geometry still uses the caller's exact cutoff.
    #[must_use]
    pub fn pages_below(&self, limit: u64) -> usize {
        if limit == self.vram_boundary {
            self.vram_pages
        } else {
            self.pages().iter().filter(|&&id| id < limit).count()
        }
    }

    /// Count pages owned by this lease in `[vram_boundary, total_capacity)`.
    ///
    /// The cached Host-NUMA VMM count is returned in O(1) when the supplied
    /// bounds match this lease's pool geometry; mismatched synthetic bounds
    /// preserve the exact page-id scan. The wave-boundary idle Host-VMM victim
    /// selector calls this for every resident cached prefix on every
    /// maintenance/reclaim pass.
    #[must_use]
    pub fn host_vmm_pages_in_range(&self, vram_boundary: u64, total_capacity: u64) -> usize {
        let Some(pages) = self.pages.as_ref() else {
            return 0;
        };
        if vram_boundary == self.vram_boundary && total_capacity == self.capacity {
            return pages.len().saturating_sub(self.vram_pages);
        }
        pages
            .iter()
            .filter(|&&pid| pid >= vram_boundary && pid < total_capacity)
            .count()
    }

    /// Atomically commit a physical page tier migration on this lease.
    ///
    /// Replaces `self.pages()[positions[i]]` with `dst.pages()[i]` for every
    /// `i`, re-stamping the newly adopted destination pages under `self.tag()`
    /// so [`PagePool::verify_all`] keeps validating this lease under one epoch,
    /// and returns a live [`PageLease`] owning the displaced old source pages
    /// (dropping it returns those pages cleanly to their source tier).
    ///
    /// If validation fails for any reason, neither lease nor any page tag is
    /// modified (callers simply drop `dst` to roll back leak-free).
    ///
    /// # Errors
    /// - [`PagePoolError::ForeignLease`] if `dst` belongs to a different pool.
    /// - [`PagePoolError::AlreadyFreed`] if either lease was already freed.
    /// - [`PagePoolError::InvalidMigration`] if `positions.len() != dst.len()`.
    /// - [`PagePoolError::MigrationIndexOutOfRange`] if any position `>= self.len()`.
    /// - [`PagePoolError::DuplicateMigrationIndex`] if any position appears twice.
    pub fn swap_migrated_pages(
        &mut self,
        positions: &[usize],
        mut dst: PageLease,
    ) -> Result<PageLease, PagePoolError> {
        if !Arc::ptr_eq(&self.pool, &dst.pool) {
            return Err(PagePoolError::ForeignLease);
        }
        let Some(self_pages) = self.pages.as_ref() else {
            return Err(PagePoolError::AlreadyFreed);
        };
        let Some(dst_pages) = dst.pages.as_ref() else {
            return Err(PagePoolError::AlreadyFreed);
        };
        if positions.len() != dst_pages.len() {
            return Err(PagePoolError::InvalidMigration {
                expected: positions.len(),
                got: dst_pages.len(),
            });
        }
        // Live migration selects strictly increasing positions. In that case
        // the final index bounds the entire batch. Replay arbitrary or invalid
        // inputs in caller order to report the first error as before.
        if positions.last().is_some_and(|&pos| pos >= self_pages.len())
            || !positions.windows(2).all(|pair| pair[0] < pair[1])
        {
            let mut seen = BTreeSet::new();
            for &pos in positions {
                if pos >= self_pages.len() {
                    return Err(PagePoolError::MigrationIndexOutOfRange {
                        index: pos,
                        len: self_pages.len(),
                    });
                }
                if !seen.insert(pos) {
                    return Err(PagePoolError::DuplicateMigrationIndex { index: pos });
                }
            }
        }

        // The destination lease already has the right length, pool and tag
        // to carry the displaced pages back in migration order.
        let boundary = self.vram_boundary;
        let mut self_vram_pages = self.vram_pages;
        let mut dst_vram_pages = dst.vram_pages;
        let old_pages = dst.pages.as_mut().expect("checked live above");
        let self_pages = self.pages.as_mut().expect("checked live above");
        {
            let mut inner = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            for (&pos, page) in positions.iter().zip(old_pages.iter_mut()) {
                let old_page = self_pages[pos];
                let new_page = *page;
                if old_page < boundary {
                    self_vram_pages = self_vram_pages.saturating_sub(1);
                    dst_vram_pages += 1;
                }
                if new_page < boundary {
                    self_vram_pages += 1;
                    dst_vram_pages = dst_vram_pages.saturating_sub(1);
                }
                std::mem::swap(&mut self_pages[pos], page);
                inner.tags[self_pages[pos] as usize] = self.tag;
                inner.tags[*page as usize] = dst.tag;
            }
        }
        let displaced_to_clear = if !self.to_clear.is_empty() && !old_pages.is_empty() {
            let replaced: BTreeSet<u64> = old_pages.iter().copied().collect();
            let (displaced_clear, kept_clear): (Vec<u64>, Vec<u64>) =
                self.to_clear.drain(..).partition(|p| replaced.contains(p));
            self.to_clear = kept_clear;
            displaced_clear
        } else {
            Vec::new()
        };
        self.to_clear.append(&mut dst.to_clear);
        dst.to_clear = displaced_to_clear;
        self.vram_pages = self_vram_pages;
        dst.vram_pages = dst_vram_pages;
        Ok(dst)
    }

    /// Partition this lease in place according to `keep(index, page_id)`:
    /// entries where `keep` returns `true` remain in `self` (preserving order),
    /// and entries where `keep` returns `false` move atomically into the
    /// returned [`PageLease`] without briefly freeing any page or disturbing
    /// ownership tags.
    ///
    /// Used by CP sharded-KV decode to drop the `(W - 1) / W` non-owned pages
    /// back to [`PagePool`] in `0 ms` while retaining the `1 / W` rank-owned
    /// pages under the lane's existing ownership tag.
    ///
    /// # Errors
    /// [`PagePoolError::AlreadyFreed`] if this lease was already returned.
    pub fn partition_by_index(
        &mut self,
        mut keep: impl FnMut(usize, u64) -> bool,
    ) -> Result<PageLease, PagePoolError> {
        let Some(ids) = self.pages.take() else {
            return Err(PagePoolError::AlreadyFreed);
        };
        let boundary = self.vram_boundary;
        let capacity = self.capacity;
        let mut kept = Vec::with_capacity(ids.len());
        let mut dropped = Vec::new();
        let mut kept_vram_pages = 0usize;
        let mut dropped_vram_pages = 0usize;
        for (idx, id) in ids.into_iter().enumerate() {
            if keep(idx, id) {
                if id < boundary {
                    kept_vram_pages += 1;
                }
                kept.push(id);
            } else {
                if id < boundary {
                    dropped_vram_pages += 1;
                }
                dropped.push(id);
            }
        }
        let dropped_clear = if self.to_clear.is_empty() || dropped.is_empty() {
            Vec::new()
        } else {
            let dropped_set: BTreeSet<u64> = dropped.iter().copied().collect();
            let (drop_c, keep_c): (Vec<u64>, Vec<u64>) = self
                .to_clear
                .drain(..)
                .partition(|page| dropped_set.contains(page));
            self.to_clear = keep_c;
            drop_c
        };
        self.pages = Some(kept);
        self.vram_pages = kept_vram_pages;
        Ok(PageLease {
            pool: Arc::clone(&self.pool),
            pages: Some(dropped),
            tag: self.tag,
            to_clear: dropped_clear,
            vram_boundary: boundary,
            capacity,
            vram_pages: dropped_vram_pages,
        })
    }

    /// Append `tail` into `self` (re-tagging `tail`'s pages to `self.tag()`)
    /// and place the combined page list in exact `canonical_order`.
    ///
    /// Fails closed without mutating either lease if `canonical_order` is not
    /// an exact permutation of `self.pages() ∪ tail.pages()`. Used when
    /// reassembling sharded-KV pages (`owner(g) = g % W`) back into canonical
    /// logical page order `[0..P)` so downstream `split_prefix` / `SessionCache`
    /// invariants stay exact.
    pub fn append_ordered(
        &mut self,
        tail: &mut PageLease,
        canonical_order: &[u64],
    ) -> Result<(), PagePoolError> {
        if !Arc::ptr_eq(&self.pool, &tail.pool) {
            return Err(PagePoolError::ForeignLease);
        }
        let Some(self_pages) = self.pages.as_ref() else {
            return Err(PagePoolError::AlreadyFreed);
        };
        let Some(tail_pages) = tail.pages.as_ref() else {
            return Err(PagePoolError::AlreadyFreed);
        };
        let expected_len = self_pages.len().saturating_add(tail_pages.len());
        if canonical_order.len() != expected_len {
            return Err(PagePoolError::InvalidMigration {
                expected: expected_len,
                got: canonical_order.len(),
            });
        }
        let mut combined = Vec::with_capacity(expected_len);
        combined.extend_from_slice(self_pages);
        combined.extend_from_slice(tail_pages);
        combined.sort_unstable();
        let mut wanted = canonical_order.to_vec();
        wanted.sort_unstable();
        if combined != wanted {
            return Err(PagePoolError::InvalidMigration {
                expected: expected_len,
                got: canonical_order.len(),
            });
        }
        let tail_vram_pages = tail.vram_pages;
        let tail_taken = tail.pages.take().expect("checked live above");
        {
            let mut inner = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            for page in &tail_taken {
                inner.tags[*page as usize] = self.tag;
            }
        }
        self.pages = Some(canonical_order.to_vec());
        self.vram_pages = self.vram_pages.saturating_add(tail_vram_pages);
        tail.vram_pages = 0;
        self.to_clear.append(&mut tail.to_clear);
        Ok(())
    }

    /// Return the pages now. Dropping the lease does the same and ignores the
    /// result; this method exists so a caller can distinguish a successful return
    /// from a double free.
    ///
    /// # Errors
    /// [`PagePoolError::AlreadyFreed`] if this lease was already freed, or
    /// [`PagePoolError::PageOutOfRange`] if an id is not in the pool (an internal
    /// invariant break). In both error cases no page is returned twice.
    pub fn free(&mut self) -> Result<(), PagePoolError> {
        let Some(pages) = self.pages.take() else {
            return Err(PagePoolError::AlreadyFreed);
        };
        self.vram_pages = 0;
        // A returned lease can no longer acknowledge clears for these ids.
        self.to_clear.clear();
        let mut inner = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        inner.return_pages(&pages)
    }
}

impl Drop for PageLease {
    fn drop(&mut self) {
        let Some(pages) = self.pages.take() else {
            return;
        };
        let mut inner = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        // Drop cannot report; the ids came from this pool, so the only failure
        // would be the invariant break `return_pages` names for `free`.
        let _ = inner.return_pages(&pages);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lease_owns_exactly_the_pages_it_asked_for_and_returns_them() {
        let pool = PagePool::new(8);
        let mut lease = pool.lease(3).expect("three of eight pages");
        assert_eq!(lease.pages(), &[0, 1, 2], "first-fit takes the lowest ids");
        assert_eq!(pool.in_use(), 3);
        assert_eq!(pool.free_pages(), 5);
        assert_eq!(pool.watermark(), 3);
        lease.free().expect("the first free returns the pages");
        assert_eq!(pool.in_use(), 0);
        assert_eq!(pool.free_pages(), 8);
        assert_eq!(pool.watermark(), 3, "watermark is a high-water mark");
    }

    /// #563: a stop that abandons a launch it cannot prove complete must not
    /// let that launch's pages reach another owner. A frozen pool ignores
    /// returns, so a dropped lease keeps its ids and its tag.
    #[test]
    fn a_frozen_pool_keeps_the_ids_its_leases_still_name() {
        let pool = PagePool::new(8);
        let mut lease = pool.lease(3).expect("three of eight pages");
        let dropped = pool.lease(2).expect("two more pages");
        assert_eq!(pool.free_pages(), 3);
        pool.freeze();
        assert!(pool.frozen());
        drop(dropped);
        assert_eq!(
            pool.free_pages(),
            3,
            "a dropped lease returns nothing after the freeze"
        );
        lease
            .free()
            .expect("an explicit free still reports success");
        assert_eq!(pool.free_pages(), 3);
        assert_eq!(pool.in_use(), 5, "the frozen ids stay owned");
        assert_eq!(
            pool.lease(4)
                .expect_err("the frozen ids are not re-leasable"),
            KvPoolExhausted {
                wanted: 4,
                available: 3
            }
        );
    }

    #[test]
    fn exhaustion_is_typed_names_the_shortfall_and_takes_nothing() {
        let pool = PagePool::new(4);
        let err = pool.lease(6).expect_err("six pages do not fit four");
        assert_eq!(
            err,
            KvPoolExhausted {
                wanted: 6,
                available: 4
            }
        );
        assert_eq!(err.shortfall(), 2);
        assert!(err.to_string().contains("short by 2"), "{err}");
        assert_eq!(pool.free_pages(), 4, "a refused lease takes no pages");
        assert_eq!(pool.in_use(), 0);
        let lease = pool.lease(4).expect("the whole pool is still free");
        assert_eq!(lease.pages(), &[0, 1, 2, 3]);
    }

    #[test]
    fn a_double_free_is_a_typed_error_and_returns_pages_once() {
        let pool = PagePool::new(4);
        let mut lease = pool.lease(2).expect("two pages");
        assert_eq!(lease.pages(), &[0, 1]);
        lease.free().expect("first free");
        assert_eq!(pool.free_pages(), 4);
        assert_eq!(lease.free(), Err(PagePoolError::AlreadyFreed));
        assert_eq!(pool.free_pages(), 4, "the second free changed nothing");
    }

    #[test]
    fn dropping_a_cancelled_lease_returns_every_page() {
        let pool = PagePool::new(16);
        let lease = pool.lease(7).expect("seven pages");
        assert_eq!(pool.in_use(), 7);
        drop(lease);
        assert_eq!(pool.free_pages(), 16);
        assert_eq!(pool.in_use(), 0);
    }

    #[test]
    fn a_thousand_cancel_and_complete_cycles_do_not_leak() {
        let pool = PagePool::new(32);
        for cycle in 0..1_000usize {
            let pages = 1 + (cycle * 7) % 12;
            let lease = pool.lease(pages).expect("the previous cycle freed");
            if cycle % 3 == 0 {
                drop(lease); // cancel
            } else {
                // complete: an explicit free, then another lease in the same
                // cycle so the two return paths interleave.
                let mut lease = lease;
                lease.free().expect("complete");
                let second = pool.lease(pages / 2 + 1).expect("freed pages reuse");
                drop(second);
            }
            if cycle % 100 == 0 {
                assert_eq!(pool.free_pages(), pool.capacity(), "cycle {cycle} leaked");
            }
        }
        assert_eq!(pool.free_pages(), pool.capacity());
        assert_eq!(pool.in_use(), 0);
    }

    #[test]
    fn page_ids_are_deterministic_for_the_same_request_order() {
        let run = || {
            let pool = PagePool::new(12);
            let mut a = pool.lease(4).expect("a");
            let b = pool.lease(3).expect("b");
            let first_a = a.pages().to_vec();
            let first_b = b.pages().to_vec();
            a.free().expect("a back");
            let c = pool.lease(2).expect("c reuses a's lowest ids");
            let c_pages = c.pages().to_vec();
            drop(b);
            drop(c);
            (first_a, first_b, c_pages)
        };
        let first = run();
        let second = run();
        assert_eq!(first, second, "same order must yield the same page ids");
        assert_eq!(first.0, vec![0, 1, 2, 3]);
        assert_eq!(first.1, vec![4, 5, 6]);
        assert_eq!(first.2, vec![0, 1]);
    }

    #[test]
    fn the_watermark_is_monotonic_and_tracks_peak_use() {
        let pool = PagePool::new(10);
        let a = pool.lease(3).expect("three pages");
        assert_eq!(pool.watermark(), 3);
        let b = pool.lease(5).expect("five more pages");
        assert_eq!(pool.watermark(), 8);
        let mut c = pool.lease(1).expect("a ninth page");
        assert_eq!(pool.watermark(), 9);
        c.free().expect("free the ninth page");
        assert_eq!(pool.watermark(), 9, "freeing never lowers the watermark");
        let mut d = pool.lease(2).expect("the freed page plus one");
        assert_eq!(pool.watermark(), 10);
        d.free().expect("free two");
        drop(a);
        drop(b);
        assert_eq!(pool.watermark(), 10);
        assert_eq!(pool.free_pages(), 10);
    }

    #[test]
    fn leases_do_not_overlap_and_freed_gaps_are_reused_first_fit() {
        let pool = PagePool::new(8);
        let mut first = pool.lease(2).expect("first");
        let second = pool.lease(2).expect("second");
        assert_eq!(first.pages(), &[0, 1]);
        assert_eq!(second.pages(), &[2, 3]);
        first.free().expect("free the low pages");
        let third = pool.lease(3).expect("three free ids are 0,1,4");
        assert_eq!(third.pages(), &[0, 1, 4], "first-fit fills the low hole");
        let mut seen = BTreeSet::new();
        for p in first
            .pages()
            .iter()
            .chain(second.pages())
            .chain(third.pages())
        {
            assert!(seen.insert(*p), "page {p} was leased twice");
        }
        drop(second);
        drop(third);
        assert_eq!(pool.free_pages(), 8);
    }

    #[test]
    fn a_split_moves_the_prefix_without_freeing_or_duplicating_a_page() {
        let pool = PagePool::new(16);
        let mut lease = pool.lease(7).expect("seven pages");
        assert_eq!(lease.pages(), &[0, 1, 2, 3, 4, 5, 6]);
        let mut prefix = lease.split_prefix(3).expect("three-prefix split");
        assert_eq!(prefix.pages(), &[0, 1, 2], "the head keeps token order");
        assert_eq!(
            lease.pages(),
            &[3, 4, 5, 6],
            "the tail stays with the request"
        );
        assert_eq!(pool.in_use(), 7, "splitting frees nothing");
        assert_eq!(pool.free_pages(), 9);

        // Both halves return exactly once; a second free is typed.
        prefix.free().expect("prefix complete");
        lease.free().expect("suffix complete");
        assert_eq!(prefix.free(), Err(PagePoolError::AlreadyFreed));
        assert_eq!(lease.free(), Err(PagePoolError::AlreadyFreed));
        assert_eq!(pool.free_pages(), 16, "every id came back exactly once");
        assert_eq!(pool.in_use(), 0);
    }

    #[test]
    fn an_out_of_range_split_changes_nothing() {
        let pool = PagePool::new(8);
        let mut lease = pool.lease(4).expect("four pages");
        assert!(matches!(
            lease.split_prefix(5),
            Err(PagePoolError::SplitOutOfRange { wanted: 5, len: 4 })
        ));
        assert_eq!(
            lease.pages(),
            &[0, 1, 2, 3],
            "the refused split kept every id"
        );
        assert_eq!(pool.in_use(), 4);
        let mut empty = lease.split_prefix(0).expect("zero-prefix split");
        assert!(empty.is_empty());
        assert_eq!(lease.pages(), &[0, 1, 2, 3]);
        empty.free().expect("empty lease returns");
        assert_eq!(pool.free_pages(), 4, "the empty lease returned no page");
    }

    #[test]
    fn a_thousand_split_store_evict_cycles_keep_the_pool_exact() {
        let pool = PagePool::new(64);
        let mut held: Vec<PageLease> = Vec::new();
        for cycle in 0..1_000usize {
            let wanted = 1 + cycle % 4;
            let mut lease = pool.lease(wanted).expect("the previous cycle returned");
            let prefix = 1 + cycle % wanted;
            let entry = lease.split_prefix(prefix).expect("prefix fits");
            held.push(entry);
            if cycle % 3 == 0 {
                // A cache eviction returns the prefix, the request returns its tail.
                drop(held.remove(0));
                lease.free().expect("the request's suffix completes");
            } else {
                held.push(lease);
            }
            // Keep the resident set bounded so the next lease has room; this is
            // the cache's own capacity eviction, oldest first.
            while held.iter().map(PageLease::len).sum::<usize>() > 24 {
                drop(held.remove(0));
            }
            let resident: usize = held.iter().map(PageLease::len).sum();
            assert_eq!(pool.in_use(), resident, "cycle {cycle} accounting");
            assert_eq!(
                pool.free_pages(),
                pool.capacity() - resident,
                "cycle {cycle}"
            );
        }
        drop(held);
        assert_eq!(pool.free_pages(), pool.capacity());
        assert_eq!(pool.in_use(), 0);
    }

    #[test]
    fn a_zero_page_lease_is_valid_and_does_not_move_the_watermark() {
        let pool = PagePool::new(4);
        let mut lease = pool.lease(0).expect("zero pages");
        assert!(lease.is_empty());
        assert_eq!(pool.watermark(), 0);
        assert_eq!(pool.stats().leases, 1);
        lease.free().expect("zero-page lease frees");
        assert_eq!(lease.free(), Err(PagePoolError::AlreadyFreed));
        assert_eq!(pool.free_pages(), 4);
    }

    #[test]
    fn a_wave_lease_takes_every_request_or_none() {
        let pool = PagePool::new(4);
        let mut wave = pool
            .lease_wave(&[2, 2])
            .expect("two lanes of two pages fit four");
        assert_eq!(wave.len(), 2, "one lease per entry, in input order");
        assert_eq!(wave[0].pages(), &[0, 1]);
        assert_eq!(wave[1].pages(), &[2, 3]);
        assert_eq!(pool.in_use(), 4);
        assert_eq!(pool.free_pages(), 0);
        wave.clear();
        assert_eq!(pool.free_pages(), 4, "dropping the wave returns every page");

        let err = pool
            .lease_wave(&[2, 3])
            .expect_err("five pages do not fit four");
        assert_eq!(
            err,
            KvPoolExhausted {
                wanted: 5,
                available: 4
            }
        );
        assert_eq!(err.shortfall(), 1);
        assert_eq!(pool.in_use(), 0, "a refused wave takes nothing");
        assert_eq!(pool.free_pages(), 4, "a refused wave changes no page");

        let wave = pool
            .lease_wave(&[1, 1, 1, 1])
            .expect("four lanes of one page fit");
        assert_eq!(wave.len(), 4);
        let ids: Vec<u64> = wave
            .iter()
            .flat_map(|lease| lease.pages().iter().copied())
            .collect();
        assert_eq!(ids, vec![0, 1, 2, 3], "lanes take the lowest free ids");
        assert_eq!(pool.in_use(), 4);
    }

    #[test]
    fn a_32_lane_wave_against_31_pages_is_one_typed_refusal() {
        let pool = PagePool::new(31);
        let err = pool
            .lease_wave(&[1; 32])
            .expect_err("thirty-two lanes do not fit thirty-one pages");
        assert_eq!(
            err,
            KvPoolExhausted {
                wanted: 32,
                available: 31
            }
        );
        assert_eq!(err.shortfall(), 1);
        assert_eq!(pool.in_use(), 0, "the refused wave holds zero pages");
        assert_eq!(pool.free_pages(), 31, "the free set is untouched");
        assert_eq!(pool.watermark(), 0, "no page was ever in use");
        let stats = pool.stats();
        assert_eq!(stats.refusals, 1, "one wave is one refusal");
        assert_eq!(stats.leases, 0, "a refused wave grants no lease");
        assert_eq!(stats.pages_leased, 0);
        assert_eq!(stats.last_lease_pages, 0);
        assert_eq!(stats.max_lease_pages, 0);
    }

    #[test]
    fn a_wave_lease_tracks_the_largest_group_not_only_the_last() {
        let pool = PagePool::new(4);
        let wave = pool.lease_wave(&[3, 1]).expect("four pages fit");
        let stats = pool.stats();
        assert_eq!(stats.last_lease_pages, 1, "the last group is one page");
        assert_eq!(
            stats.max_lease_pages, 3,
            "the largest group in the wave is three pages"
        );
        drop(wave);
        assert_eq!(pool.free_pages(), 4);
    }

    #[test]
    fn an_empty_wave_is_ok_and_moves_no_counter() {
        let pool = PagePool::new(4);
        // Give the counters a nonzero history so an accidental reset shows.
        let held = pool.lease_wave(&[1, 2]).expect("three of four pages");
        let before = pool.stats();
        assert_eq!(before.leases, 2);

        let wave = pool.lease_wave(&[]).expect("an empty wave always fits");
        assert!(wave.is_empty(), "no entry means no lease");
        assert_eq!(pool.stats(), before, "an empty wave changes no counter");
        assert_eq!(pool.in_use(), 3);

        drop(held);
        assert_eq!(pool.free_pages(), 4);
    }

    #[test]
    fn a_lease_stamps_every_page_and_verify_all_reports_a_wrong_tag() {
        let pool = PagePool::new(8);
        let lease = pool.lease(3).expect("three pages");
        let tag = lease.tag();
        assert_ne!(tag, 0, "a live lease always has a nonzero tag");
        let checks: Vec<PageTagCheck> = lease
            .pages()
            .iter()
            .map(|&page| PageTagCheck {
                row: 0,
                slot: 0,
                page,
                expected: tag,
            })
            .collect();
        assert!(
            pool.verify_all(&checks).is_empty(),
            "every leased page carries the lease tag"
        );

        let wrong = tag + 1;
        let checks = vec![
            PageTagCheck {
                row: 0,
                slot: 0,
                page: 0,
                expected: tag,
            },
            PageTagCheck {
                row: 3,
                slot: 7,
                page: 2,
                expected: wrong,
            },
        ];
        let mismatches = pool.verify_all(&checks);
        assert_eq!(
            mismatches,
            vec![PageTagMismatch {
                row: 3,
                slot: 7,
                page: 2,
                expected: wrong,
                found: tag,
            }],
            "only the wrong check is reported, with its own coords"
        );
        assert_eq!(
            mismatches[0].to_string(),
            format!("page tag mismatch at row 3 slot 7: page 2 expected tag {wrong}, found {tag}")
        );
    }

    #[test]
    fn a_child_lease_adopts_its_parents_lineage_tag() {
        let pool = PagePool::new(8);
        let parent = pool.lease(2).expect("the head's pages");
        let lineage = parent.tag();
        let mut tail = pool.lease(2).expect("the child's tail");
        assert_ne!(tail.tag(), lineage, "a fresh lease has its own epoch");
        tail.adopt_tag(lineage).expect("a live lineage tag");
        assert_eq!(tail.tag(), lineage);
        let checks: Vec<PageTagCheck> = parent
            .pages()
            .iter()
            .chain(tail.pages())
            .map(|&page| PageTagCheck {
                row: 0,
                slot: 0,
                page,
                expected: lineage,
            })
            .collect();
        assert!(
            pool.verify_all(&checks).is_empty(),
            "the composed span carries one ownership epoch"
        );
        assert_eq!(tail.adopt_tag(0), Err(PagePoolError::InvalidTag));
        drop(tail);
        let freed = checks
            .iter()
            .filter(|check| !parent.pages().contains(&check.page))
            .map(|check| PageTagCheck {
                expected: lineage,
                ..*check
            })
            .collect::<Vec<_>>();
        assert_eq!(
            pool.verify_all(&freed).len(),
            freed.len(),
            "dropping the child frees its pages"
        );
    }

    #[test]
    fn a_split_keeps_the_tag_and_a_dropped_prefix_leaves_free_pages() {
        let pool = PagePool::new(8);
        let mut lease = pool.lease(4).expect("four pages");
        let tag = lease.tag();
        let prefix = lease.split_prefix(2).expect("half splits");
        assert_eq!(prefix.tag(), tag, "the prefix half inherits the tag");
        assert_eq!(lease.tag(), tag, "the tail keeps the tag");
        assert_eq!(prefix.pages(), &[0, 1]);
        assert_eq!(lease.pages(), &[2, 3]);

        drop(prefix);
        let free_checks: Vec<PageTagCheck> = [0u64, 1]
            .iter()
            .map(|&page| PageTagCheck {
                row: 0,
                slot: 0,
                page,
                expected: tag,
            })
            .collect();
        let mismatches = pool.verify_all(&free_checks);
        assert_eq!(mismatches.len(), 2, "the dropped prefix pages are free");
        for mismatch in &mismatches {
            assert_eq!(mismatch.found, 0, "a free page reports tag zero");
            assert_eq!(mismatch.expected, tag);
        }

        let tail_checks: Vec<PageTagCheck> = lease
            .pages()
            .iter()
            .map(|&page| PageTagCheck {
                row: 1,
                slot: 0,
                page,
                expected: tag,
            })
            .collect();
        assert!(
            pool.verify_all(&tail_checks).is_empty(),
            "the tail still carries the tag"
        );
    }

    #[test]
    fn a_returned_page_released_under_a_new_tag_fails_a_stale_check() {
        let pool = PagePool::new(2);
        let mut lease = pool.lease(1).expect("one page");
        let first_tag = lease.tag();
        let page = lease.pages()[0];
        let stale = PageTagCheck {
            row: 1,
            slot: 2,
            page,
            expected: first_tag,
        };
        assert!(pool.verify_all([stale]).is_empty());
        lease.free().expect("return the page");

        let second = pool.lease(1).expect("the freed page is reusable");
        let fresh_tag = second.tag();
        assert_eq!(second.pages(), &[page], "first-fit reuses the same page");
        eprintln!("[page-tag] test3: first_tag={first_tag} fresh_tag={fresh_tag}");
        assert_ne!(fresh_tag, first_tag, "a re-lease gets a new tag");
        assert_eq!(
            pool.verify_all([stale]),
            vec![PageTagMismatch {
                row: 1,
                slot: 2,
                page,
                expected: first_tag,
                found: fresh_tag,
            }]
        );
    }

    #[test]
    fn a_wave_gives_each_lane_a_distinct_tag() {
        let pool = PagePool::new(4);
        let wave = pool.lease_wave(&[1, 1]).expect("two one-page lanes");
        let (lane0, lane1) = (&wave[0], &wave[1]);
        assert_ne!(lane0.tag(), lane1.tag(), "each lane's tag is fresh");
        let checks: Vec<PageTagCheck> = lane0
            .pages()
            .iter()
            .map(|&page| PageTagCheck {
                row: 0,
                slot: 0,
                page,
                expected: lane1.tag(),
            })
            .collect();
        let mismatches = pool.verify_all(&checks);
        assert_eq!(mismatches.len(), 1);
        assert_eq!(mismatches[0].page, lane0.pages()[0]);
        assert_eq!(mismatches[0].expected, lane1.tag());
        assert_eq!(mismatches[0].found, lane0.tag());
    }

    #[test]
    fn verifying_a_full_wave_checks_through_the_last_page() {
        let pool = PagePool::new(32 * 1010);
        let wave = pool.lease_wave(&[1010; 32]).expect("a full pool wave");
        let mut checks = Vec::with_capacity(32 * 1010);
        for (lane, lease) in wave.iter().enumerate() {
            for &page in lease.pages() {
                checks.push(PageTagCheck {
                    row: lane,
                    slot: lane as i64,
                    page,
                    expected: lease.tag(),
                });
            }
        }
        assert_eq!(checks.len(), 32 * 1010);

        assert!(pool.verify_all(&checks).is_empty(), "every tag must match");

        let last = checks.last_mut().expect("full wave");
        let mismatch = PageTagMismatch {
            row: last.row,
            slot: last.slot,
            page: last.page,
            expected: 0,
            found: last.expected,
        };
        last.expected = 0; // A leased page cannot have the free-page tag.
        assert_eq!(pool.verify_all(&checks), [mismatch]);
    }

    #[test]
    fn strict_never_leases_page_zero_and_reports_the_cost() {
        let pool = PagePool::with_hygiene(4, KvHygiene::Strict);
        assert_eq!(pool.hygiene(), KvHygiene::Strict);
        assert_eq!(pool.free_pages(), 3, "page 0 is withheld");
        assert_eq!(pool.stats().reserved_pages, 1);
        assert_eq!(pool.in_use(), 0, "the reserved page is not a lease");
        let mut lease = pool.lease(3).expect("the three non-reserved pages");
        assert_eq!(lease.pages(), &[1, 2, 3], "first-fit starts at id 1");
        assert_eq!(pool.in_use(), 3);
        assert!(
            lease.clear_list().is_empty(),
            "boot made the first use clean"
        );
        lease.free().expect("return the pages");
        assert_eq!(pool.free_pages(), 3);
        assert!(
            pool.lease(4).is_err(),
            "the reserved page is not a fourth usable page"
        );
    }

    #[test]
    fn strict_clear_on_reuse_is_reported_until_the_caller_clears() {
        let pool = PagePool::with_hygiene(8, KvHygiene::Strict);
        let mut first = pool.lease(2).expect("two pages");
        assert_eq!(first.pages(), &[1, 2]);
        assert!(first.clear_list().is_empty());
        first.free().expect("release the first owner");
        let mut second = pool.lease(2).expect("reuse the same ids");
        assert_eq!(second.pages(), &[1, 2]);
        assert_eq!(
            second.clear_list(),
            &[1, 2],
            "a reused page must be cleared"
        );
        second.mark_cleared();
        assert!(second.clear_list().is_empty());
        assert_eq!(pool.stats().pages_cleared_on_reuse, 2);
        second.free().expect("release the second owner");
        let third = pool.lease(2).expect("reuse again");
        assert_eq!(
            third.clear_list(),
            &[1, 2],
            "a released page is dirty for its next owner"
        );
    }

    #[test]
    fn a_release_clear_consumes_the_dirty_set_after_the_lease_is_dropped() {
        let pool = PagePool::with_hygiene(8, KvHygiene::Strict);
        let mut lease = pool.lease(2).expect("two pages");
        let ids = lease.pages().to_vec();
        lease.free().expect("return the pages");
        drop(lease);
        pool.note_cleared(&ids);
        let next = pool.lease(2).expect("the same ids");
        assert_eq!(next.pages(), &ids);
        assert!(
            next.clear_list().is_empty(),
            "note_cleared records the release-time clear"
        );
        assert_eq!(pool.stats().pages_cleared_on_reuse, 2);
    }

    #[test]
    fn strict_alias_release_returns_pages_and_counts_the_clear() {
        let pool = PagePool::with_hygiene(8, KvHygiene::Strict);
        let hold = pool.lease(2).expect("hold the lowest ids");
        assert_eq!(hold.pages(), &[1, 2]);
        assert_eq!(pool.release_alias(&[3, 4]), vec![3, 4]);
        pool.alias_cleared(&[3, 4]);
        let lease = pool.lease(2).expect("the alias pages are now free");
        assert_eq!(lease.pages(), &[3, 4]);
        assert!(
            lease.clear_list().is_empty(),
            "the alias clear covered them"
        );
        let stats = pool.stats();
        assert_eq!(stats.alias_pages_cleared, 2);
        assert_eq!(stats.pages_cleared_on_reuse, 2);
    }

    #[test]
    fn restoring_pool_statistics_preserves_post_window_clear_obligations() {
        let pool = PagePool::with_hygiene(3, KvHygiene::Strict);
        drop(pool.lease(1).unwrap());
        pool.note_cleared(&[1]);
        pool.alias_cleared(&pool.release_alias(&[2]));
        let baseline = pool.stats();
        assert_eq!(baseline.pages_cleared_on_reuse, 2);
        assert_eq!(baseline.alias_pages_cleared, 1);

        // The self-test window returns both pages, but only page 2 is cleared.
        drop(pool.lease(2).unwrap());
        pool.alias_cleared(&pool.release_alias(&[2]));
        pool.restore_statistics(&baseline);

        assert_eq!(pool.stats(), baseline);
        assert_eq!(pool.lease(2).unwrap().clear_list(), &[1]);
    }

    #[test]
    fn an_append_moves_the_tail_pages_into_one_lease_and_retags_them() {
        let pool = PagePool::new(8);
        let mut prefix = pool.lease(2).expect("two prefix pages");
        let mut suffix = pool.lease(2).expect("two suffix pages");
        let prefix_tag = prefix.tag();
        assert_ne!(prefix_tag, suffix.tag(), "a second lease is a new epoch");
        prefix.append(&mut suffix).expect("both leases are live");
        assert_eq!(prefix.pages(), &[0, 1, 2, 3]);
        assert!(suffix.pages().is_empty(), "the tail lease keeps no ids");
        assert_eq!(pool.in_use(), 4, "no page was freed or duplicated");
        let checks: Vec<PageTagCheck> = prefix
            .pages()
            .iter()
            .map(|&page| PageTagCheck {
                row: 0,
                slot: 0,
                page,
                expected: prefix_tag,
            })
            .collect();
        assert!(
            pool.verify_all(&checks).is_empty(),
            "the appended pages carry the prefix's ownership epoch"
        );
        drop(prefix);
        assert_eq!(
            pool.in_use(),
            0,
            "dropping the merged lease returns all four"
        );
    }

    #[test]
    fn a_prepend_places_parent_pages_before_child_pages_and_retags_them() {
        let pool = PagePool::new(8);
        let mut parent = pool.lease(2).expect("two parent pages");
        let mut child = pool.lease(2).expect("two child pages");
        let child_tag = child.tag();
        assert_eq!(parent.pages(), &[0, 1]);
        assert_eq!(child.pages(), &[2, 3]);
        assert_ne!(parent.tag(), child_tag);

        child.prepend(&mut parent).expect("both leases are live");
        assert_eq!(
            child.pages(),
            &[0, 1, 2, 3],
            "prepended parent pages must stay in logical token order before child tail"
        );
        assert!(parent.pages().is_empty(), "the parent lease keeps no ids");
        assert_eq!(pool.in_use(), 4, "no page was freed or duplicated");
        let checks: Vec<PageTagCheck> = child
            .pages()
            .iter()
            .map(|&page| PageTagCheck {
                row: 0,
                slot: 0,
                page,
                expected: child_tag,
            })
            .collect();
        assert!(
            pool.verify_all(&checks).is_empty(),
            "prepended parent pages carry the child lease's ownership epoch"
        );

        let other = PagePool::new(8);
        let mut foreign = other.lease(1).expect("foreign page");
        assert_eq!(
            child.prepend(&mut foreign),
            Err(PagePoolError::ForeignLease)
        );
        assert_eq!(child.pages(), &[0, 1, 2, 3]);
        assert_eq!(foreign.pages(), &[0]);

        assert_eq!(child.prepend(&mut parent), Err(PagePoolError::AlreadyFreed));
        assert_eq!(child.pages(), &[0, 1, 2, 3]);

        drop(child);
        assert_eq!(pool.in_use(), 0, "dropping merged lease returns all four");
    }

    #[test]
    fn an_append_refuses_a_freed_or_foreign_lease_without_changing_either() {
        let pool = PagePool::new(8);
        let other = PagePool::new(8);
        let mut prefix = pool.lease(2).expect("two pages");
        let mut foreign = other.lease(2).expect("two pages in the other pool");
        assert_eq!(
            prefix.append(&mut foreign),
            Err(PagePoolError::ForeignLease)
        );
        assert_eq!(prefix.pages(), &[0, 1]);
        assert_eq!(foreign.pages(), &[0, 1], "the refused tail is unchanged");

        let mut freed = pool.lease(1).expect("one page");
        freed.free().expect("return the page");
        assert_eq!(prefix.append(&mut freed), Err(PagePoolError::AlreadyFreed));
        assert_eq!(prefix.pages(), &[0, 1]);
    }

    #[test]
    fn bitset_first_fit_wave_split_and_error_rollback_preserve_pool_invariants() {
        // Cross multiple 64-bit word boundaries (200 pages = 4 words, last partial).
        let pool = PagePool::new(200);
        assert_eq!(pool.free_ids(), (0u64..200).collect::<Vec<_>>());

        let mut a = pool.lease(65).expect("spans word 0 into word 1");
        let mut b = pool.lease(64).expect("spans word 1 into word 2");
        let mut c = pool
            .lease(71)
            .expect("drains the pool to the last partial word");
        assert_eq!(pool.free_pages(), 0);
        assert!(pool.free_ids().is_empty());

        // Free two holes in different words; first-fit must hand them back ascending.
        let hole_a = a.split_prefix(3).expect("pages 0..3");
        let hole_b = b.split_prefix(5).expect("pages 65..70");
        drop(hole_b);
        drop(hole_a);
        assert_eq!(pool.free_ids(), vec![0, 1, 2, 65, 66, 67, 68, 69]);

        let wave = pool.lease_wave(&[2, 4, 2]).expect("fits exact holes");
        assert_eq!(wave[0].pages(), &[0, 1]);
        assert_eq!(wave[1].pages(), &[2, 65, 66, 67]);
        assert_eq!(wave[2].pages(), &[68, 69]);
        assert_eq!(pool.free_pages(), 0);

        // Return-page rollback: a corrupt return naming an already-free or
        // out-of-range page must leave the pool bitset completely unchanged.
        drop(wave);
        let free_before = pool.free_ids();
        {
            let mut inner = pool.lock();
            assert_eq!(
                inner.return_pages(&[3, 4, 3]),
                Err(PagePoolError::DuplicatePage { page: 3 })
            );
            assert_eq!(
                inner.return_pages(&[3, 4, 200]),
                Err(PagePoolError::PageOutOfRange {
                    page: 200,
                    capacity: 200,
                })
            );
            assert_eq!(
                inner.return_pages(&[3, 0]),
                Err(PagePoolError::DuplicatePage { page: 0 })
            );
        }
        assert_eq!(pool.free_ids(), free_before);

        a.free().unwrap();
        b.free().unwrap();
        c.free().unwrap();
        assert_eq!(pool.free_pages(), 200);
        assert_eq!(pool.free_ids(), (0u64..200).collect::<Vec<_>>());

        // Strict mode: dirty bitset across word boundaries + two-pointer split_prefix.
        let strict = PagePool::with_hygiene(140, KvHygiene::Strict);
        let first = strict.lease(139).expect("all non-reserved pages");
        assert!(first.clear_list().is_empty());
        drop(first);
        let mut second = strict.lease(139).expect("all dirty on second use");
        assert_eq!(second.clear_list().len(), 139);
        let prefix = second.split_prefix(70).expect("cross-word split");
        assert_eq!(prefix.clear_list(), &(1u64..=70).collect::<Vec<_>>()[..]);
        assert_eq!(second.clear_list(), &(71u64..=139).collect::<Vec<_>>()[..]);
    }

    fn count_runs(ids: &[u64]) -> usize {
        if ids.is_empty() {
            return 0;
        }
        let mut runs = 1usize;
        for w in ids.windows(2) {
            if w[1] != w[0] + 1 {
                runs += 1;
            }
        }
        runs
    }

    fn assert_buddy_matches_bitset(pool: &PagePool) {
        let free_ids = pool.free_ids();
        let inner = pool.lock();
        let buddy = inner.buddy.as_ref().expect("buddy free lists present");
        let mut covered = BTreeSet::new();
        for (order, set) in buddy.orders.iter().enumerate() {
            let bit = 1u64 << order;
            assert_eq!(
                (buddy.non_empty_mask & bit) != 0,
                !set.is_empty(),
                "non_empty_mask out of sync at order {order}"
            );
            // Verify summary bitset and min_summary invariant against raw `bits`.
            let mut count = 0usize;
            let mut first_nz_summary = set.summary.len();
            for (w, &word) in set.bits.iter().enumerate() {
                count += word.count_ones() as usize;
                let sw = w >> 6;
                let sbit = (set.summary[sw] >> (w & 63)) & 1;
                assert_eq!(
                    sbit != 0,
                    word != 0,
                    "summary bit mismatch at order={order} word={w}"
                );
                if word != 0 && first_nz_summary == set.summary.len() {
                    first_nz_summary = sw;
                }
            }
            assert_eq!(set.len, count, "len mismatch at order={order}");
            assert!(
                set.min_summary <= first_nz_summary,
                "min_summary ({}) passed first nonzero summary word ({first_nz_summary}) at order={order}",
                set.min_summary
            );
            let block_len = 1u64 << order;
            let starts = set.iter_starts(order);
            for &start in &starts {
                assert_eq!(
                    start & (block_len - 1),
                    0,
                    "unaligned buddy block {start} at order {order}"
                );
                if order < buddy.max_order() {
                    let sib = start ^ block_len;
                    assert!(
                        !set.contains((sib >> order) as usize),
                        "unmerged sibling pair ({start}, {sib}) at order {order}"
                    );
                }
                for p in start..start + block_len {
                    assert!(
                        covered.insert(p),
                        "overlapping buddy coverage for page {p} at order {order}"
                    );
                }
            }
        }
        let expected: BTreeSet<u64> = free_ids.into_iter().collect();
        assert_eq!(
            covered, expected,
            "buddy free lists diverged from free_bits"
        );
    }

    #[test]
    fn buddy_policy_extends_after_last_page_and_preserves_exact_invariants() {
        for (cap, hygiene) in [
            (1, KvHygiene::Off),
            (1, KvHygiene::Strict),
            (8, KvHygiene::Strict),
            (200, KvHygiene::Off),
            (200, KvHygiene::Strict),
        ] {
            let pool = PagePool::with_hygiene_and_policy(cap, hygiene, PageAllocPolicy::Buddy);
            assert_eq!(pool.policy(), PageAllocPolicy::Buddy);
            assert_buddy_matches_bitset(&pool);
        }

        let pool = PagePool::with_hygiene_and_policy(64, KvHygiene::Off, PageAllocPolicy::Buddy);
        let mut a = pool.lease(5).expect("5 pages");
        assert_eq!(a.pages(), &[0, 1, 2, 3, 4]);
        assert_buddy_matches_bitset(&pool);

        // `lease_after(Some(4), 3)` must extend contiguously with [5, 6, 7]
        // instead of jumping to another block.
        let mut grow = pool.lease_after(Some(4), 3).expect("contiguous extend");
        assert_eq!(grow.pages(), &[5, 6, 7]);
        a.append(&mut grow).expect("append");
        assert_eq!(a.pages(), &[0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(count_runs(a.pages()), 1);
        assert_buddy_matches_bitset(&pool);

        // Create two fragmented 1-page holes at 0 and 2, plus a large free region [8..64).
        let p0 = a.split_prefix(1).unwrap();
        let p1 = a.split_prefix(1).unwrap();
        let p2 = a.split_prefix(1).unwrap();
        drop(p0);
        drop(p2);
        assert_buddy_matches_bitset(&pool);

        // Requesting 16 pages under Buddy must take one single contiguous run
        // [16..32) instead of shredding into 0, 2, 8..22 like FirstFit.
        let big = pool.lease(16).expect("16 pages");
        assert_eq!(
            count_runs(big.pages()),
            1,
            "expected 1 contiguous run, got {:?}",
            big.pages()
        );
        assert_buddy_matches_bitset(&pool);

        // Free everything and confirm complete buddy coalescing back to one order-6 block [0..64).
        drop(p1);
        drop(a);
        drop(big);
        assert_eq!(pool.free_pages(), 64);
        assert_buddy_matches_bitset(&pool);
        let inner = pool.lock();
        let buddy = inner.buddy.as_ref().unwrap();
        assert_eq!(buddy.non_empty_mask, 1u64 << 6);
        assert_eq!(buddy.orders[6].iter_starts(6), vec![0]);
    }

    #[test]
    fn buddy_policy_collapses_page_runs_under_multiturn_churn_vs_first_fit() {
        // Simulate a 4,096-page rank under mixed 139-page cold prompts + 1..6-page
        // decode growths and steady eviction churn, measuring total PageRuns across
        // 800 allocations.
        let run_churn = |policy: PageAllocPolicy| -> (usize, usize) {
            let pool = PagePool::with_hygiene_and_policy(4_096, KvHygiene::Strict, policy);
            let mut active: Vec<PageLease> = Vec::new();
            let mut total_runs = 0usize;
            let mut large_runs = 0usize;
            let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
            let mut next_u64 = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };

            for step in 0..800usize {
                let want = if step % 5 == 0 {
                    139 // ~17,792-token cold prompt at 128 tok/page
                } else {
                    1 + (next_u64() as usize % 6) // 1..6 page turn suffix / decode growth
                };
                while pool.free_pages() < want + 64 && !active.is_empty() {
                    let victim = next_u64() as usize % active.len();
                    active.swap_remove(victim);
                }
                let lease = if want <= 6 && !active.is_empty() && (step % 2 == 1) {
                    let target = next_u64() as usize % active.len();
                    let last = active[target].pages().last().copied();
                    let mut tail = pool.lease_after(last, want).expect("tail lease");
                    active[target].append(&mut tail).expect("append");
                    if step % 20 == 0 && policy == PageAllocPolicy::Buddy {
                        assert_buddy_matches_bitset(&pool);
                    }
                    continue;
                } else {
                    pool.lease(want).expect("fresh lease")
                };
                let runs = count_runs(lease.pages());
                total_runs += runs;
                if want == 139 {
                    large_runs += runs;
                }
                active.push(lease);
                if step % 20 == 0 && policy == PageAllocPolicy::Buddy {
                    assert_buddy_matches_bitset(&pool);
                }
            }
            drop(active);
            assert_eq!(pool.free_pages(), 4_095);
            if policy == PageAllocPolicy::Buddy {
                assert_buddy_matches_bitset(&pool);
            }
            (total_runs, large_runs)
        };

        let (ff_total, ff_large) = run_churn(PageAllocPolicy::FirstFit);
        let (bd_total, bd_large) = run_churn(PageAllocPolicy::Buddy);
        eprintln!(
            "[buddy-churn] FirstFit total_runs={ff_total} large139_runs={ff_large} | \
             Buddy total_runs={bd_total} large139_runs={bd_large}"
        );
        assert!(
            bd_large * 2 <= ff_large,
            "expected Buddy to cut 139-page run fragmentation >=2x (ff={ff_large}, buddy={bd_large})"
        );
        assert!(
            bd_total < ff_total,
            "expected Buddy to cut total run fragmentation (ff={ff_total}, buddy={bd_total})"
        );
    }

    /// Independent verbatim `BTreeSet`-backed buddy reference used to verify
    /// bit-for-bit identical deterministic page assignments across arbitrary
    /// lease, `lease_after`, `lease_wave`, split, append, and out-of-order
    /// return sequences.
    struct RefBuddyPool {
        capacity: usize,
        free_bits: Vec<u64>,
        free_count: usize,
        orders: Vec<BTreeSet<u64>>,
        non_empty_mask: u64,
    }

    impl RefBuddyPool {
        fn new(capacity: usize, reserved: Option<u64>) -> Self {
            let words = capacity.div_ceil(64);
            let mut free_bits = vec![u64::MAX; words];
            let rem = capacity & 63;
            if rem != 0 {
                free_bits[words - 1] = (1u64 << rem) - 1;
            }
            let mut free_count = capacity;
            if let Some(r) = reserved {
                let idx = r as usize;
                if idx < capacity {
                    free_bits[idx >> 6] &= !(1u64 << (idx & 63));
                    free_count -= 1;
                }
            }
            let max_order = if capacity == 0 {
                0
            } else {
                capacity.next_power_of_two().trailing_zeros().min(62) as usize
            };
            let mut this = Self {
                capacity,
                free_bits,
                free_count,
                orders: if capacity == 0 {
                    Vec::new()
                } else {
                    vec![BTreeSet::new(); max_order + 1]
                },
                non_empty_mask: 0,
            };
            if capacity > 0 {
                match reserved {
                    Some(r) if (r as usize) < capacity => {
                        if r > 0 {
                            this.insert_range(0, r);
                        }
                        let after = r + 1;
                        if (after as usize) < capacity {
                            this.insert_range(after, capacity as u64 - after);
                        }
                    }
                    _ => this.insert_range(0, capacity as u64),
                }
            }
            this
        }

        fn max_order(&self) -> usize {
            self.orders.len().saturating_sub(1)
        }

        fn insert_block(&mut self, mut start: u64, mut order: usize) {
            let max_order = self.max_order();
            while order < max_order {
                let buddy = start ^ (1u64 << order);
                if self.orders[order].remove(&buddy) {
                    if self.orders[order].is_empty() {
                        self.non_empty_mask &= !(1u64 << order);
                    }
                    start &= !(1u64 << order);
                    order += 1;
                } else {
                    break;
                }
            }
            self.orders[order].insert(start);
            self.non_empty_mask |= 1u64 << order;
        }

        fn insert_range(&mut self, mut start: u64, mut len: u64) {
            let max_order = self.max_order();
            while len > 0 {
                let align_order = if start == 0 {
                    max_order
                } else {
                    (start.trailing_zeros() as usize).min(max_order)
                };
                let len_order = (63 - len.leading_zeros()) as usize;
                let order = align_order.min(len_order).min(max_order);
                let block_len = 1u64 << order;
                self.insert_block(start, order);
                start += block_len;
                len -= block_len;
            }
        }

        fn pop_lowest(&mut self, order: usize) -> Option<u64> {
            let start = self.orders[order].pop_first()?;
            if self.orders[order].is_empty() {
                self.non_empty_mask &= !(1u64 << order);
            }
            Some(start)
        }

        fn claim_contiguous_run(&mut self, mut cur: u64, end: u64) {
            while cur < end {
                let mut mask = self.non_empty_mask;
                while mask != 0 {
                    let order = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let block_len = 1u64 << order;
                    let base = cur & !(block_len - 1);
                    if self.orders[order].remove(&base) {
                        if self.orders[order].is_empty() {
                            self.non_empty_mask &= !(1u64 << order);
                        }
                        let block_end = base + block_len;
                        let take_end = end.min(block_end);
                        if cur > base {
                            self.insert_range(base, cur - base);
                        }
                        if take_end < block_end {
                            self.insert_range(take_end, block_end - take_end);
                        }
                        cur = take_end;
                        break;
                    }
                }
            }
        }

        fn contiguous_free_from(&self, start: u64, limit: usize) -> usize {
            let mut taken = 0usize;
            while taken < limit && (start as usize + taken) < self.capacity {
                let p = start as usize + taken;
                if (self.free_bits[p >> 6] & (1u64 << (p & 63))) == 0 {
                    break;
                }
                taken += 1;
            }
            taken
        }

        fn clear_range(&mut self, start: u64, len: usize) {
            for p in start as usize..start as usize + len {
                self.free_bits[p >> 6] &= !(1u64 << (p & 63));
            }
        }

        fn lease_after(&mut self, after: Option<u64>, count: usize) -> Vec<u64> {
            let mut dst = Vec::with_capacity(count);
            let mut remaining = count;
            if let Some(last) = after {
                if let Some(next) = last.checked_add(1) {
                    let contig = self.contiguous_free_from(next, remaining);
                    if contig > 0 {
                        self.claim_contiguous_run(next, next + contig as u64);
                        self.clear_range(next, contig);
                        dst.extend(next..next + contig as u64);
                        remaining -= contig;
                    }
                }
            }
            if remaining > 0 {
                let mut runs = Vec::new();
                while remaining > 0 {
                    let max_order = self.max_order();
                    let target_k =
                        (remaining.next_power_of_two().trailing_zeros() as usize).min(max_order);
                    let ge_mask = self.non_empty_mask & (!0u64 << target_k);
                    let (base, take) = if ge_mask != 0 {
                        let k = ge_mask.trailing_zeros() as usize;
                        let base = self.pop_lowest(k).unwrap();
                        let block_len = 1usize << k;
                        let take = remaining.min(block_len);
                        if take < block_len {
                            self.insert_range(base + take as u64, (block_len - take) as u64);
                        }
                        (base, take)
                    } else {
                        let k = (63 - self.non_empty_mask.leading_zeros()) as usize;
                        let base = self.pop_lowest(k).unwrap();
                        (base, 1usize << k)
                    };
                    self.clear_range(base, take);
                    let mut run_len = take;
                    remaining -= take;
                    if remaining > 0 {
                        let next = base + run_len as u64;
                        let extra = self.contiguous_free_from(next, remaining);
                        if extra > 0 {
                            self.claim_contiguous_run(next, next + extra as u64);
                            self.clear_range(next, extra);
                            run_len += extra;
                            remaining -= extra;
                        }
                    }
                    runs.push((base, run_len));
                }
                if runs.len() > 1 {
                    runs.sort_unstable_by_key(|&(b, _)| b);
                }
                for (b, l) in runs {
                    dst.extend(b..b + l as u64);
                }
            }
            self.free_count -= count;
            dst
        }

        fn return_pages(&mut self, pages: &[u64]) {
            for &p in pages {
                self.free_bits[p as usize >> 6] |= 1u64 << (p as usize & 63);
            }
            self.free_count += pages.len();
            if pages.is_empty() {
                return;
            }
            let mut sorted = pages.to_vec();
            sorted.sort_unstable();
            let mut start = sorted[0];
            let mut len = 1u64;
            for &p in &sorted[1..] {
                if p == start + len {
                    len += 1;
                } else {
                    self.insert_range(start, len);
                    start = p;
                    len = 1;
                }
            }
            self.insert_range(start, len);
        }
    }

    #[test]
    fn hierarchical_bitset_buddy_matches_btreeset_reference_oracle_bit_for_bit() {
        for &(cap, hygiene) in &[
            (0usize, KvHygiene::Off),
            (1, KvHygiene::Off),
            (1, KvHygiene::Strict),
            (63, KvHygiene::Off),
            (64, KvHygiene::Strict),
            (65, KvHygiene::Off),
            (4_096, KvHygiene::Strict),
            (8_300, KvHygiene::Off),   // spans > 2 summary words at order 0
            (279_889, KvHygiene::Off), // production C1024/C2048 scale (69 summary words at order 0)
        ] {
            let pool = PagePool::with_hygiene_and_policy(cap, hygiene, PageAllocPolicy::Buddy);
            let reserved = (hygiene == KvHygiene::Strict && cap > 0).then_some(0);
            let mut oracle = RefBuddyPool::new(cap, reserved);
            assert_buddy_matches_bitset(&pool);
            if cap <= 1 {
                continue;
            }

            let mut rng = 0xD1B5_4A32_D192_ED03u64 ^ (cap as u64);
            let mut next_u64 = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };

            let mut live: Vec<(PageLease, Vec<u64>)> = Vec::new();
            let steps = if cap >= 100_000 {
                800
            } else if cap >= 4_096 {
                2_000
            } else {
                400
            };
            let audit_stride = if cap >= 100_000 { 200 } else { 100 };
            for step in 0..steps {
                let op = next_u64() % 10;
                if op < 3 && !live.is_empty() {
                    // Return an arbitrary lease (possibly built by append/split out of order).
                    let idx = next_u64() as usize % live.len();
                    let (mut lease, pages) = live.swap_remove(idx);
                    lease.free().unwrap();
                    oracle.return_pages(&pages);
                } else if op == 3 && !live.is_empty() {
                    // Split a prefix and return the tail (tests partial/unsorted returns).
                    let idx = next_u64() as usize % live.len();
                    let len = live[idx].1.len();
                    if len > 1 {
                        let split = 1 + (next_u64() as usize % (len - 1));
                        let prefix_lease = live[idx].0.split_prefix(split).unwrap();
                        let tail_pages = live[idx].1.split_off(split);
                        let old_tail = std::mem::replace(&mut live[idx].0, prefix_lease);
                        drop(old_tail);
                        oracle.return_pages(&tail_pages);
                    }
                } else if op == 4 && live.len() >= 2 {
                    // Append a lower-id lease onto a higher-id lease so later drop exercises unsorted >1-run returns.
                    let a = next_u64() as usize % live.len();
                    let b = (a + 1) % live.len();
                    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                    let (mut tail_lease, tail_pages) = live.swap_remove(hi);
                    live[lo].0.append(&mut tail_lease).unwrap();
                    live[lo].1.extend(tail_pages);
                } else if op == 5 && pool.free_pages() >= 4 {
                    // Multi-lane wave lease.
                    let lanes = 2 + (next_u64() as usize % 4);
                    let mut reqs = Vec::with_capacity(lanes);
                    let mut rem = pool.free_pages();
                    for _ in 0..lanes {
                        if rem == 0 {
                            break;
                        }
                        let w = 1 + (next_u64() as usize % rem.min(32));
                        reqs.push(w);
                        rem -= w;
                    }
                    let leases = pool.lease_wave(&reqs).unwrap();
                    for (lease, &w) in leases.into_iter().zip(&reqs) {
                        let expected = oracle.lease_after(None, w);
                        assert_eq!(
                            lease.pages(),
                            expected.as_slice(),
                            "cap={cap} step={step} wave"
                        );
                        live.push((lease, expected));
                    }
                } else if pool.free_pages() > 0 {
                    // Lease or lease_after (decode growth / cold prompt / >16-fragment worst case).
                    let max_want = pool.free_pages().min(if cap >= 100_000 {
                        if step % 5 == 0 {
                            8_192
                        } else {
                            256
                        }
                    } else if step % 9 == 0 {
                        180
                    } else {
                        19
                    });
                    let want = 1 + (next_u64() as usize % max_want);
                    let after = if !live.is_empty() && (next_u64() % 2 == 0) {
                        let t = next_u64() as usize % live.len();
                        live[t].1.last().copied()
                    } else {
                        None
                    };
                    let lease = pool.lease_after(after, want).unwrap();
                    let expected = oracle.lease_after(after, want);
                    assert_eq!(
                        lease.pages(),
                        expected.as_slice(),
                        "cap={cap} step={step} after={after:?} want={want}"
                    );
                    live.push((lease, expected));
                }
                assert_eq!(pool.free_pages(), oracle.free_count);
                if step % audit_stride == 0 {
                    assert_buddy_matches_bitset(&pool);
                }
            }
            for (mut lease, pages) in live {
                lease.free().unwrap();
                oracle.return_pages(&pages);
            }
            assert_eq!(pool.free_pages(), oracle.free_count);
            assert_buddy_matches_bitset(&pool);
        }
    }

    #[test]
    #[ignore]
    fn bench_buddy_page_pool_280k_c1024_churn() {
        use std::hint::black_box;
        use std::time::Instant;

        // C1024/C2048 279,889-page rank pool under continuous churn:
        // (a) moderate fragmentation (~800 holes, 139-page cold prompts + 1..3-page decode growth)
        // (b) heavy C2048 fragmentation (~20,000 fragmented holes across 280k pages, stressing
        //     deep buddy trees, `lease_after` contiguous claims, and multi-order coalescing).
        const CAP: usize = 279_889;

        // Scenario 1: C1024 mixed cold-prompt + decode-growth churn.
        {
            const STEPS: usize = 40_000;
            let pool =
                PagePool::with_hygiene_and_policy(CAP, KvHygiene::Off, PageAllocPolicy::Buddy);
            let mut live: Vec<PageLease> = Vec::with_capacity(2_500);
            let mut rng = 0x5EED_CAFE_BABE_1234u64;
            let mut next_u64 = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };
            while pool.free_pages() > CAP / 6 {
                let want = if (next_u64() % 5) == 0 {
                    139
                } else {
                    1 + (next_u64() as usize % 32)
                };
                if want > pool.free_pages() {
                    break;
                }
                live.push(pool.lease(want).unwrap());
            }
            for _ in 0..800 {
                if !live.is_empty() {
                    let idx = next_u64() as usize % live.len();
                    live.swap_remove(idx);
                }
            }
            let t0 = Instant::now();
            let mut ops = 0usize;
            for step in 0..STEPS {
                let want = if step % 8 == 0 {
                    139
                } else if step % 4 == 0 {
                    16
                } else {
                    1 + (next_u64() as usize % 3)
                };
                while pool.free_pages() < want + 256 && !live.is_empty() {
                    let idx = next_u64() as usize % live.len();
                    let dropped = live.swap_remove(idx);
                    drop(black_box(dropped));
                    ops += 1;
                }
                if want <= 3 && !live.is_empty() {
                    let idx = next_u64() as usize % live.len();
                    let after = live[idx].pages().last().copied();
                    let mut tail = pool.lease_after(after, want).unwrap();
                    live[idx].append(&mut tail).unwrap();
                } else {
                    let lease = pool.lease(want).unwrap();
                    live.push(black_box(lease));
                }
                ops += 1;
            }
            let elapsed_ns = t0.elapsed().as_nanos() as f64;
            println!(
                "BENCH_PAGE_POOL_BUDDY_C1024 cap={CAP} ops={ops} total_ms={:.3} ns_per_op={:.1}",
                elapsed_ns / 1e6,
                elapsed_ns / ops as f64,
            );
            drop(live);
            assert_eq!(pool.free_pages(), CAP);
        }

        // Scenario 2: Heavy C2048 fragmentation (~20,000 scattered 1..8-page holes across 280k
        // pages) with continuous 1..4-page decode-growth `lease_after` and 1..16-page churn.
        {
            const STEPS: usize = 60_000;
            let pool =
                PagePool::with_hygiene_and_policy(CAP, KvHygiene::Off, PageAllocPolicy::Buddy);
            let mut live: Vec<PageLease> = Vec::with_capacity(60_000);
            let mut rng = 0xCAFE_BABE_9E37_79B9u64;
            let mut next_u64 = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };
            while pool.free_pages() >= 8 {
                let want = 1 + (next_u64() as usize % 7);
                live.push(pool.lease(want).unwrap());
            }
            // Release every second lease to create ~30k fragmented buddy blocks across orders 0..3.
            let mut kept = Vec::with_capacity(live.len() / 2 + 1);
            for (i, lease) in live.into_iter().enumerate() {
                if i % 2 == 0 {
                    kept.push(lease);
                }
            }
            let mut live = kept;
            let t0 = Instant::now();
            let mut ops = 0usize;
            for step in 0..STEPS {
                let want = if step % 16 == 0 {
                    13
                } else if step % 4 == 0 {
                    5
                } else {
                    1 + (next_u64() as usize % 3)
                };
                if (step % 2 == 0) && !live.is_empty() {
                    let idx = next_u64() as usize % live.len();
                    let dropped = live.swap_remove(idx);
                    drop(black_box(dropped));
                    ops += 1;
                }
                if want <= 3 && !live.is_empty() && (step % 3 != 0) {
                    let idx = next_u64() as usize % live.len();
                    let after = live[idx].pages().last().copied();
                    let mut tail = pool.lease_after(after, want).unwrap();
                    live[idx].append(&mut tail).unwrap();
                } else {
                    let lease = pool.lease(want).unwrap();
                    live.push(black_box(lease));
                }
                ops += 1;
            }
            let elapsed_ns = t0.elapsed().as_nanos() as f64;
            println!(
                "BENCH_PAGE_POOL_BUDDY_FRAG20K cap={CAP} ops={ops} total_ms={:.3} ns_per_op={:.1}",
                elapsed_ns / 1e6,
                elapsed_ns / ops as f64,
            );
            drop(live);
            assert_eq!(pool.free_pages(), CAP);
        }
    }

    #[test]
    fn tiered_pool_strictly_prefers_vram_before_host_vmm_under_first_fit_and_buddy() {
        for policy in [PageAllocPolicy::FirstFit, PageAllocPolicy::Buddy] {
            for hygiene in [KvHygiene::Off, KvHygiene::Strict] {
                let pool = PagePool::with_tiers(32, 64, hygiene, policy);
                let reserved = usize::from(hygiene.reserves_page_zero());
                assert_eq!(pool.vram_boundary(), 32);
                assert_eq!(pool.capacity(), 96);
                let ts0 = pool.tier_stats();
                assert_eq!(ts0.vram_capacity, 32);
                assert_eq!(ts0.vram_free, 32 - reserved);
                assert_eq!(ts0.vram_in_use, 0);
                assert_eq!(ts0.vram_reserved, reserved);
                assert_eq!(
                    ts0.vram_in_use + ts0.vram_free + ts0.vram_reserved,
                    ts0.vram_capacity
                );
                assert_eq!(ts0.host_vmm_capacity, 64);
                assert_eq!(ts0.host_vmm_free, 64);
                assert_eq!(ts0.host_vmm_in_use, 0);
                assert_eq!(ts0.host_vmm_reserved, 0);
                assert_eq!(
                    ts0.host_vmm_in_use + ts0.host_vmm_free + ts0.host_vmm_reserved,
                    ts0.host_vmm_capacity
                );

                // Fragment VRAM into two non-contiguous halves; a lease requesting
                // all remaining VRAM MUST still stay 100% inside VRAM (never jump
                // to a larger contiguous Host-VMM buddy block while VRAM has room).
                let l1 = pool.lease(8).unwrap();
                let l2 = pool.lease(8).unwrap();
                let l3 = pool.lease(8).unwrap();
                let l4 = pool.lease(8 - reserved).unwrap();
                assert_eq!(pool.tier_stats().vram_free, 0);
                assert_eq!(pool.tier_stats().host_vmm_in_use, 0);
                assert!(l1.pages().iter().all(|&p| !pool.is_host_vmm_page(p)));
                assert!(l4.pages().iter().all(|&p| !pool.is_host_vmm_page(p)));

                // Free l1 and l3 (two disjoint 8-page VRAM holes = 16 free VRAM pages).
                drop(l1);
                drop(l3);
                assert_eq!(pool.tier_stats().vram_free, 16);

                // Requesting 16 pages MUST take both VRAM holes, 0 Host-VMM pages!
                let big_vram = pool.lease(16).unwrap();
                assert!(
                    big_vram.pages().iter().all(|&p| !pool.is_host_vmm_page(p)),
                    "policy={policy:?} hygiene={hygiene:?} leaked into Host-VMM while VRAM had 16 free pages: {:?}",
                    big_vram.pages()
                );
                assert_eq!(pool.tier_stats().vram_free, 0);
                assert_eq!(pool.tier_stats().host_vmm_in_use, 0);

                // Now VRAM is full; next lease spills cleanly into Host-VMM (`>= 32`).
                let spill = pool.lease(20).unwrap();
                assert!(spill.pages().iter().all(|&p| pool.is_host_vmm_page(p)));
                let ts_spill = pool.tier_stats();
                assert_eq!(ts_spill.vram_free, 0);
                assert_eq!(ts_spill.host_vmm_in_use, 20);
                assert_eq!(ts_spill.host_vmm_free, 44);
                assert_eq!(
                    ts_spill.vram_in_use + ts_spill.host_vmm_in_use,
                    pool.in_use()
                );

                // Free 6 VRAM pages and request 10 -> MUST take 6 VRAM + 4 Host-VMM.
                drop(l2);
                let mixed = pool.lease_after(spill.pages().last().copied(), 10).unwrap();
                let vram_in_mixed = mixed
                    .pages()
                    .iter()
                    .filter(|&&p| !pool.is_host_vmm_page(p))
                    .count();
                let host_in_mixed = mixed
                    .pages()
                    .iter()
                    .filter(|&&p| pool.is_host_vmm_page(p))
                    .count();
                assert_eq!(vram_in_mixed, 8);
                assert_eq!(host_in_mixed, 2);
                assert_eq!(pool.tier_stats().vram_free, 0);
                assert_eq!(pool.tier_stats().host_vmm_in_use, 22);

                drop(mixed);
                drop(spill);
                drop(big_vram);
                drop(l4);
                assert_eq!(pool.tier_stats(), ts0);
            }
        }
    }

    #[test]
    fn tiered_pool_preserves_tier_invariants_under_randomized_churn() {
        let mut rng = 0x1337_beef_cafe_9999u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for hygiene in [KvHygiene::Off, KvHygiene::Strict] {
            let reserved = usize::from(hygiene.reserves_page_zero());
            for policy in [PageAllocPolicy::FirstFit, PageAllocPolicy::Buddy] {
                let pool = PagePool::with_tiers(64, 128, hygiene, policy);
                let mut live: Vec<PageLease> = Vec::new();
                for step in 0..500 {
                    if !live.is_empty() && (next() % 3 == 0) {
                        let idx = (next() as usize) % live.len();
                        drop(live.swap_remove(idx));
                    } else {
                        let want = 1 + ((next() as usize) % 24);
                        let after = if !live.is_empty() && (next() % 2 == 0) {
                            live[(next() as usize) % live.len()].pages().last().copied()
                        } else {
                            None
                        };
                        if let Ok(lease) = pool.lease_after(after, want) {
                            // Invariant: if any page in this lease is Host-VMM, VRAM must now be 100% full!
                            if lease.pages().iter().any(|&p| pool.is_host_vmm_page(p)) {
                                assert_eq!(
                                    pool.tier_stats().vram_free,
                                    0,
                                    "hygiene={hygiene:?} policy={policy:?} step={step}: allocated Host-VMM page while VRAM had free pages"
                                );
                            }
                            live.push(lease);
                        }
                    }
                    let ts = pool.tier_stats();
                    assert_eq!(ts.vram_capacity + ts.host_vmm_capacity, pool.capacity());
                    assert_eq!(ts.vram_free + ts.host_vmm_free, pool.free_pages());
                    assert_eq!(ts.vram_in_use + ts.host_vmm_in_use, pool.in_use());
                    assert_eq!(
                        ts.vram_reserved + ts.host_vmm_reserved,
                        pool.stats().reserved_pages
                    );
                    assert_eq!(
                        ts.vram_in_use + ts.vram_free + ts.vram_reserved,
                        ts.vram_capacity
                    );
                    assert_eq!(
                        ts.host_vmm_in_use + ts.host_vmm_free + ts.host_vmm_reserved,
                        ts.host_vmm_capacity
                    );
                }
                drop(live);
                assert_eq!(pool.free_pages(), 192 - reserved);
                assert_eq!(pool.tier_stats().vram_free, 64 - reserved);
                assert_eq!(pool.tier_stats().vram_reserved, reserved);
                assert_eq!(pool.tier_stats().host_vmm_free, 128);
                assert_eq!(pool.tier_stats().host_vmm_reserved, 0);

                // Also verify pure-Host-VMM edge case (`vram_pages == 0`) reconciles
                // reserved page 0 inside the host tier under `Strict`.
                let host_only = PagePool::with_tiers(0, 16, hygiene, policy);
                let hts = host_only.tier_stats();
                assert_eq!(hts.vram_capacity, 0);
                assert_eq!(hts.vram_reserved, 0);
                assert_eq!(hts.host_vmm_capacity, 16);
                assert_eq!(hts.host_vmm_reserved, reserved);
                assert_eq!(hts.host_vmm_free, 16 - reserved);
                let hlease = host_only.lease(4).unwrap();
                assert!(hlease
                    .pages()
                    .iter()
                    .all(|&p| host_only.is_host_vmm_page(p)));
                let hts2 = host_only.tier_stats();
                assert_eq!(
                    hts2.host_vmm_in_use + hts2.host_vmm_free + hts2.host_vmm_reserved,
                    hts2.host_vmm_capacity
                );
            }
        }
    }

    #[test]
    fn lease_in_tier_enforces_strict_tier_isolation_across_unaligned_boundaries() {
        // Non-64-aligned `vram_boundary = 70` and `host_vmm = 90` exercises
        // partial bitset word masks on both start and end boundaries.
        for policy in [PageAllocPolicy::FirstFit, PageAllocPolicy::Buddy] {
            for hygiene in [KvHygiene::Off, KvHygiene::ReuseAsync, KvHygiene::Strict] {
                let pool = PagePool::with_tiers(70, 90, hygiene, policy);
                let reserved = usize::from(matches!(hygiene, KvHygiene::Strict));
                assert!(pool.has_host_vmm_tier());
                assert_eq!(pool.page_tier(0), Some(PageTier::Vram));
                assert_eq!(pool.page_tier(69), Some(PageTier::Vram));
                assert_eq!(pool.page_tier(70), Some(PageTier::HostVmm));
                assert_eq!(pool.page_tier(159), Some(PageTier::HostVmm));
                assert_eq!(pool.page_tier(160), None);

                // Lease directly from HostVmm even while VRAM is 100% free.
                let host_a = pool.lease_in_tier(PageTier::HostVmm, 75).unwrap();
                assert_eq!(host_a.tier_counts(), (0, 75));
                assert!(host_a
                    .pages()
                    .iter()
                    .all(|&p| pool.page_tier(p) == Some(PageTier::HostVmm)));
                assert_eq!(pool.tier_stats().vram_free, 70 - reserved);
                assert_eq!(pool.tier_stats().host_vmm_free, 15);

                // Exceeding remaining HostVmm fails closed without touching VRAM.
                let err = pool.lease_in_tier(PageTier::HostVmm, 16).unwrap_err();
                assert_eq!(
                    err,
                    KvPoolExhausted {
                        wanted: 16,
                        available: 15
                    }
                );
                assert_eq!(pool.tier_stats().vram_free, 70 - reserved);

                // Lease directly from Vram until full, then verify fail-closed.
                let vram_a = pool.lease_in_tier(PageTier::Vram, 70 - reserved).unwrap();
                assert_eq!(vram_a.tier_counts(), (70 - reserved, 0));
                assert!(vram_a
                    .pages()
                    .iter()
                    .all(|&p| pool.page_tier(p) == Some(PageTier::Vram)));
                let verr = pool.lease_in_tier(PageTier::Vram, 1).unwrap_err();
                assert_eq!(
                    verr,
                    KvPoolExhausted {
                        wanted: 1,
                        available: 0
                    }
                );

                // Freeing returns every page cleanly to its exact originating tier.
                drop(host_a);
                drop(vram_a);
                let ts = pool.tier_stats();
                assert_eq!(ts.vram_free, 70 - reserved);
                assert_eq!(ts.host_vmm_free, 90);
                assert_eq!(pool.free_ids().len(), 160 - reserved);
            }
        }
    }

    #[test]
    fn swap_migrated_pages_demotes_and_promotes_preserving_tags_and_rollback() {
        for policy in [PageAllocPolicy::FirstFit, PageAllocPolicy::Buddy] {
            let pool = PagePool::with_tiers(32, 64, KvHygiene::ReuseAsync, policy);
            let mut prefix = pool.lease(12).unwrap();
            let orig_tag = prefix.tag();
            assert_eq!(prefix.tier_counts(), (12, 0));

            // Demote the first 8 pages from VRAM to HostVmm while keeping the
            // trailing 4 hot pages in VRAM.
            let mut host_dst = pool.lease_in_tier(PageTier::HostVmm, 8).unwrap();
            host_dst.mark_cleared();
            let positions: Vec<usize> = (0..8).collect();
            let displaced = prefix.swap_migrated_pages(&positions, host_dst).unwrap();
            assert_eq!(prefix.tier_counts(), (4, 8));
            assert_eq!(displaced.tier_counts(), (8, 0));
            assert_eq!(prefix.tag(), orig_tag);

            // Every page in `prefix` (both migrated HostVmm and untouched VRAM)
            // must verify under `orig_tag`, and `displaced` under its own tag.
            let checks: Vec<PageTagCheck> = prefix
                .pages()
                .iter()
                .enumerate()
                .map(|(i, &page)| PageTagCheck {
                    row: 0,
                    slot: i as i64,
                    page,
                    expected: orig_tag,
                })
                .collect();
            assert!(pool.verify_all(&checks).is_empty());

            // Dropping `displaced` immediately frees those 8 VRAM pages.
            drop(displaced);
            assert_eq!(pool.tier_stats().vram_in_use, 4);
            assert_eq!(pool.tier_stats().vram_free, 28);
            assert_eq!(pool.tier_stats().host_vmm_in_use, 8);

            // Promote 4 of those HostVmm pages back to VRAM.
            let vram_dst = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
            let old_host = prefix.swap_migrated_pages(&[0, 2, 4, 6], vram_dst).unwrap();
            assert_eq!(prefix.tier_counts(), (8, 4));
            assert_eq!(old_host.tier_counts(), (0, 4));
            drop(old_host);
            assert_eq!(pool.tier_stats().vram_in_use, 8);
            assert_eq!(pool.tier_stats().host_vmm_in_use, 4);

            // Fail-closed error cases must leave `prefix` completely untouched.
            let snapshot = prefix.pages().to_vec();
            let bad_len = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
            assert_eq!(
                prefix.swap_migrated_pages(&[0], bad_len).unwrap_err(),
                PagePoolError::InvalidMigration {
                    expected: 1,
                    got: 2
                }
            );
            let bad_dup = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
            assert_eq!(
                prefix.swap_migrated_pages(&[1, 1], bad_dup).unwrap_err(),
                PagePoolError::DuplicateMigrationIndex { index: 1 }
            );
            let bad_oob = pool.lease_in_tier(PageTier::HostVmm, 1).unwrap();
            assert_eq!(
                prefix.swap_migrated_pages(&[12], bad_oob).unwrap_err(),
                PagePoolError::MigrationIndexOutOfRange { index: 12, len: 12 }
            );
            let foreign_pool = PagePool::with_tiers(8, 8, KvHygiene::Off, policy);
            let foreign_dst = foreign_pool.lease_in_tier(PageTier::HostVmm, 1).unwrap();
            assert_eq!(
                prefix.swap_migrated_pages(&[0], foreign_dst).unwrap_err(),
                PagePoolError::ForeignLease
            );
            assert_eq!(prefix.pages(), snapshot.as_slice());

            drop(prefix);
            assert_eq!(pool.tier_stats().vram_free, 32);
            assert_eq!(pool.tier_stats().host_vmm_free, 64);
        }
    }

    #[test]
    fn swap_migrated_pages_reuses_storage_and_preserves_first_error_and_order() {
        let pool = PagePool::with_tiers(16, 16, KvHygiene::Off, PageAllocPolicy::FirstFit);
        let mut source = pool.lease(8).unwrap();
        let before = source.pages().to_vec();
        for (positions, expected) in [
            (
                [3, 1, 3, 8],
                PagePoolError::DuplicateMigrationIndex { index: 3 },
            ),
            (
                [0, 2, 8, 9],
                PagePoolError::MigrationIndexOutOfRange { index: 8, len: 8 },
            ),
            (
                [8, 1, 1, 2],
                PagePoolError::MigrationIndexOutOfRange { index: 8, len: 8 },
            ),
        ] {
            let dst = pool.lease_in_tier(PageTier::HostVmm, 4).unwrap();
            assert_eq!(
                source.swap_migrated_pages(&positions, dst).unwrap_err(),
                expected
            );
            assert_eq!(source.pages(), before);
            assert_eq!(pool.tier_stats().host_vmm_in_use, 0);
        }
        for positions in [[0, 2, 4, 6], [7, 1, 5, 3]] {
            let dst = pool.lease_in_tier(PageTier::HostVmm, 4).unwrap();
            let storage = dst.pages().as_ptr();
            let incoming = dst.pages().to_vec();
            let tag = dst.tag();
            let displaced = source.swap_migrated_pages(&positions, dst).unwrap();
            assert_eq!(displaced.pages().as_ptr(), storage);
            assert_eq!(displaced.tag(), tag);
            for (i, pos) in positions.into_iter().enumerate() {
                assert_eq!(source.pages()[pos], incoming[i]);
                assert_eq!(displaced.pages()[i], before[pos]);
            }
        }
        assert_eq!(source.tier_counts(), (0, 8));
        assert_eq!(pool.tier_stats().vram_in_use, 0);
    }

    #[test]
    fn swap_migrated_pages_preserves_pending_clear_entries_on_displaced_lease() {
        let pool = PagePool::with_tiers(16, 16, KvHygiene::ReuseAsync, PageAllocPolicy::FirstFit);
        // Dirty VRAM pages 0..6 by leasing and freeing once under ReuseAsync.
        let initial = pool.lease(6).unwrap();
        drop(initial);

        // Re-lease 6 dirty VRAM pages without calling `mark_cleared()`.
        let mut prefix = pool.lease(6).unwrap();
        assert_eq!(prefix.clear_list().len(), 6);
        let displaced_expected = vec![prefix.pages()[1], prefix.pages()[4]];
        let retained_expected = vec![
            prefix.pages()[0],
            prefix.pages()[2],
            prefix.pages()[3],
            prefix.pages()[5],
        ];

        // Lease 2 fresh HostVmm destination pages (clean on first use).
        let host_dst = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
        assert!(host_dst.clear_list().is_empty());

        let displaced = prefix.swap_migrated_pages(&[1, 4], host_dst).unwrap();
        assert_eq!(displaced.clear_list(), displaced_expected.as_slice());
        assert_eq!(prefix.clear_list(), retained_expected.as_slice());

        // Now dirty two HostVmm pages and migrate them into `prefix`: their
        // pending clear entries transfer onto `prefix.clear_list()`.
        let dirty_host_seed = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
        drop(dirty_host_seed);
        let dirty_host_dst = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
        let dirty_host_ids = dirty_host_dst.clear_list().to_vec();
        assert_eq!(dirty_host_ids.len(), 2);

        let displaced2 = prefix.swap_migrated_pages(&[0, 5], dirty_host_dst).unwrap();
        assert_eq!(
            displaced2.clear_list(),
            &[retained_expected[0], retained_expected[3]]
        );
        let mut expected_prefix_clear = vec![retained_expected[1], retained_expected[2]];
        expected_prefix_clear.extend_from_slice(&dirty_host_ids);
        assert_eq!(prefix.clear_list(), expected_prefix_clear.as_slice());
    }

    #[test]
    fn buddy_zero_alloc_return_matches_sorted_oracle_across_orders_and_two_tier() {
        // 1. Verify BuddyFreeLists order-independence bit-for-bit across every order
        //    on sorted, reversed, multi-run, and pseudo-random shuffled inputs.
        const CAP: usize = 512;
        let mut base_pages: Vec<u64> = (0..CAP as u64).filter(|p| p % 5 != 0).collect();
        let mut sorted_buddy = BuddyFreeLists::new(CAP);
        sorted_buddy.insert_pages(&base_pages);

        let mut rev_pages = base_pages.clone();
        rev_pages.reverse();
        let mut rev_buddy = BuddyFreeLists::new(CAP);
        rev_buddy.insert_pages(&rev_pages);

        let mut shuffled = base_pages.clone();
        let mut state = 0x5EED_1234_5678_9ABCu64;
        for i in (1..shuffled.len()).rev() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let j = (state >> 33) as usize % (i + 1);
            shuffled.swap(i, j);
        }
        let mut shuf_buddy = BuddyFreeLists::new(CAP);
        shuf_buddy.insert_pages(&shuffled);

        for order in 0..=sorted_buddy.max_order() {
            assert_eq!(
                rev_buddy.orders[order].iter_starts(order),
                sorted_buddy.orders[order].iter_starts(order),
                "reversed insert diverged at order {order}"
            );
            assert_eq!(
                shuf_buddy.orders[order].iter_starts(order),
                sorted_buddy.orders[order].iter_starts(order),
                "shuffled insert diverged at order {order}"
            );
        }
        assert_eq!(rev_buddy.non_empty_mask, sorted_buddy.non_empty_mask);
        assert_eq!(shuf_buddy.non_empty_mask, sorted_buddy.non_empty_mask);
        let _ = &mut base_pages;

        // 2. Two-tier mixed VRAM + Host-VMM return coalesces back to full capacity
        //    with zero leaks and exact order bitset restoration.
        let pool = PagePool::with_tiers(128, 256, KvHygiene::Strict, PageAllocPolicy::Buddy);
        // Hold `pool.inner` mutex on the SAME thread and verify all 7 lock-free
        // immutable accessors return exact values without deadlocking!
        {
            let _guard = pool.inner.lock().unwrap();
            assert_eq!(pool.capacity(), 384);
            assert_eq!(pool.vram_boundary(), 128);
            assert_eq!(pool.policy(), PageAllocPolicy::Buddy);
            assert_eq!(pool.hygiene(), KvHygiene::Strict);
            assert!(pool.has_host_vmm_tier());
            assert!(!pool.is_host_vmm_page(0));
            assert!(!pool.is_host_vmm_page(127));
            assert!(pool.is_host_vmm_page(128));
            assert!(pool.is_host_vmm_page(383));
            assert!(!pool.is_host_vmm_page(384));
            assert_eq!(pool.page_tier(1), Some(PageTier::Vram));
            assert_eq!(pool.page_tier(128), Some(PageTier::HostVmm));
            assert_eq!(pool.page_tier(384), None);
        }

        // Interleave VRAM and Host-VMM pages inside one mixed lease via append + swap,
        // then drop and verify both tier buddy trees coalesce cleanly.
        let mut mixed = pool.lease_in_tier(PageTier::Vram, 32).unwrap();
        let mut host_a = pool.lease_in_tier(PageTier::HostVmm, 24).unwrap();
        let mut vram_b = pool.lease_in_tier(PageTier::Vram, 16).unwrap();
        let mut host_b = pool.lease_in_tier(PageTier::HostVmm, 40).unwrap();
        mixed.append(&mut host_a).unwrap();
        mixed.append(&mut vram_b).unwrap();
        mixed.append(&mut host_b).unwrap();
        assert_eq!(mixed.tier_counts(), (48, 64));
        drop(mixed);
        assert_eq!(pool.tier_stats().vram_free, 127); // page 0 reserved under Strict
        assert_eq!(pool.tier_stats().host_vmm_free, 256);
        let pure_host = pool.lease_in_tier(PageTier::HostVmm, 128).unwrap();
        drop(pure_host);
        assert_eq!(pool.tier_stats().host_vmm_free, 256);
    }

    #[test]
    #[ignore = "PR4 off-card CPU benchmark: two-tier Buddy return & lock-free PagePool accessors"]
    fn bench_page_pool_two_tier_return_and_lockfree_accessors() {
        use std::time::Instant;

        let pool = PagePool::with_tiers(16_384, 32_768, KvHygiene::Off, PageAllocPolicy::Buddy);

        // 1. Two-tier mixed VRAM + Host-VMM Buddy lease+return churn (zero-alloc return).
        {
            const ITERS: usize = 8_192;
            let t0 = Instant::now();
            for _ in 0..ITERS {
                let mut l = pool.lease_in_tier(PageTier::Vram, 32).unwrap();
                let mut h = pool.lease_in_tier(PageTier::HostVmm, 32).unwrap();
                l.append(&mut h).unwrap();
                drop(l);
            }
            let ns = t0.elapsed().as_secs_f64() * 1e9 / ITERS as f64;
            eprintln!("PR4_BENCH page_pool_two_tier_mixed64_lease_return ns_per_op={ns:.1}");
        }

        // 2. 8-thread concurrent immutable accessor queries (lock-free vs Mutex).
        {
            const THREADS: usize = 8;
            const QUERIES: usize = 500_000;
            let barrier = Arc::new(std::sync::Barrier::new(THREADS));
            let t0 = Instant::now();
            let mut sum = 0usize;
            std::thread::scope(|s| {
                let handles: Vec<_> = (0..THREADS)
                    .map(|tid| {
                        let p = pool.clone();
                        let b = Arc::clone(&barrier);
                        s.spawn(move || {
                            b.wait();
                            let mut local = 0usize;
                            for i in 0..QUERIES {
                                let pid = ((i + tid * 97) % 49_152) as u64;
                                local += usize::from(p.is_host_vmm_page(pid));
                                local += usize::from(p.page_tier(pid) == Some(PageTier::Vram));
                                local += usize::from(p.has_host_vmm_tier());
                            }
                            local
                        })
                    })
                    .collect();
                for h in handles {
                    sum += h.join().unwrap();
                }
            });
            let total_q = THREADS * QUERIES * 3;
            let ns = t0.elapsed().as_secs_f64() * 1e9 / total_q as f64;
            eprintln!(
                "PR4_BENCH page_pool_8t_immutable_accessors queries={total_q} ns_per_query={ns:.2} sum={sum}"
            );
        }
    }

    #[test]
    fn partition_by_index_and_append_ordered_preserve_tags_clear_lists_and_pool_invariants() {
        let pool = PagePool::with_hygiene(64, KvHygiene::Strict);
        // Dirty all pages once so `to_clear` propagation is exercised.
        {
            let dirty = pool.lease(32).expect("seed dirty");
            drop(dirty);
        }
        let mut lease = pool.lease(16).expect("lease 16 logical pages");
        let original_tag = lease.tag();
        let original_pages: Vec<u64> = lease.pages().to_vec();
        assert_eq!(pool.in_use(), 16);

        // Rank 1 keeps g % 4 == 1 (4 pages), atomically moving 12 pages to `dropped`.
        let dropped = lease
            .partition_by_index(|idx, _| idx % 4 == 1)
            .expect("partition succeeds");
        assert_eq!(lease.len(), 4);
        assert_eq!(dropped.len(), 12);
        assert_eq!(
            lease.pages(),
            &[
                original_pages[1],
                original_pages[5],
                original_pages[9],
                original_pages[13]
            ]
        );
        assert_eq!(lease.clear_list().len(), 4);
        assert_eq!(dropped.clear_list().len(), 12);
        assert_eq!(
            pool.in_use(),
            16,
            "no page freed before dropped is released"
        );

        drop(dropped);
        assert_eq!(pool.in_use(), 4, "3/4 of pages immediately freed to pool");
        assert!(pool
            .verify_all(lease.pages().iter().map(|&page| PageTagCheck {
                row: 0,
                slot: 0,
                page,
                expected: original_tag,
            }))
            .is_empty());

        // Reassemble 12 fresh pages into canonical logical order `[0..16)`.
        let mut fresh = pool.lease(12).expect("lease 12 replacement pages");
        let mut canonical = vec![0u64; 16];
        let mut fresh_idx = 0usize;
        for (g, slot) in canonical.iter_mut().enumerate() {
            if g % 4 == 1 {
                *slot = lease.pages()[g / 4];
            } else {
                *slot = fresh.pages()[fresh_idx];
                fresh_idx += 1;
            }
        }
        // Reject non-permutation without mutating either lease.
        let mut bad_order = canonical.clone();
        bad_order[0] = bad_order[1];
        assert!(lease.append_ordered(&mut fresh, &bad_order).is_err());
        assert_eq!(lease.len(), 4);
        assert_eq!(fresh.len(), 12);

        lease
            .append_ordered(&mut fresh, &canonical)
            .expect("append_ordered succeeds");
        assert_eq!(lease.pages(), canonical.as_slice());
        assert_eq!(pool.in_use(), 16);
        assert!(pool
            .verify_all(lease.pages().iter().map(|&page| PageTagCheck {
                row: 0,
                slot: 0,
                page,
                expected: original_tag,
            }))
            .is_empty());
        drop(fresh);
        assert_eq!(pool.in_use(), 16, "empty moved tail drop frees nothing");
        drop(lease);
        assert_eq!(pool.in_use(), 0, "final release returns 100% of pages");
    }

    #[test]
    fn mixed_lease_splits_preserve_vram_headroom_at_each_cut() {
        for policy in [PageAllocPolicy::FirstFit, PageAllocPolicy::Buddy] {
            let pool = PagePool::with_tiers(8, 8, KvHygiene::Off, policy);
            for cut in 0..=8 {
                let mut tail = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
                let mut host = pool.lease_in_tier(PageTier::HostVmm, 4).unwrap();
                tail.append(&mut host).unwrap();
                let prefix = tail.split_prefix(cut).unwrap();
                for limit in [0, 7, 8, 9, 16, u64::MAX] {
                    for lease in [&prefix, &tail, &host] {
                        assert_eq!(
                            lease.pages_below(limit),
                            lease.pages().iter().filter(|&&id| id < limit).count()
                        );
                    }
                }
                assert_eq!(prefix.pages_below(8) + tail.pages_below(8), 4);
            }
        }
    }

    #[test]
    fn lease_tier_counts_are_cached_and_track_every_page_list_mutation() {
        for policy in [PageAllocPolicy::FirstFit, PageAllocPolicy::Buddy] {
            let pool = PagePool::with_tiers(32, 64, KvHygiene::Off, policy);
            let boundary = pool.vram_boundary() as u64;
            let total = pool.capacity() as u64;

            let mut vram = pool.lease_in_tier(PageTier::Vram, 12).unwrap();
            let mut host = pool.lease_in_tier(PageTier::HostVmm, 8).unwrap();
            assert_eq!(vram.tier_counts(), (12, 0));
            assert_eq!(host.tier_counts(), (0, 8));
            assert_eq!(vram.host_vmm_pages_in_range(boundary, total), 0);
            assert_eq!(host.host_vmm_pages_in_range(boundary, total), 8);

            // split_prefix moves the leading pages into a new lease.
            let mut prefix = vram.split_prefix(5).unwrap();
            assert_eq!(prefix.tier_counts(), (5, 0));
            assert_eq!(vram.tier_counts(), (7, 0));

            // append and prepend merge counts and clear the moved source.
            prefix.append(&mut host).unwrap();
            assert_eq!(prefix.tier_counts(), (5, 8));
            assert_eq!(host.tier_counts(), (0, 0));
            assert_eq!(prefix.host_vmm_pages_in_range(boundary, total), 8);

            let mut head = vram.split_prefix(2).unwrap();
            prefix.prepend(&mut head).unwrap();
            assert_eq!(prefix.tier_counts(), (7, 8));
            assert_eq!(head.tier_counts(), (0, 0));
            assert_eq!(prefix.host_vmm_pages_in_range(boundary, total), 8);

            // partition_by_index splits both tier counts between kept and dropped.
            let before: Vec<u64> = prefix.pages().to_vec();
            let expected_kept_vram = before
                .iter()
                .enumerate()
                .filter(|(idx, p)| idx % 2 == 0 && **p < boundary)
                .count();
            let expected_kept_host = before
                .iter()
                .enumerate()
                .filter(|(idx, p)| idx % 2 == 0 && **p >= boundary)
                .count();
            let dropped = prefix.partition_by_index(|idx, _| idx % 2 == 0).unwrap();
            assert_eq!(
                prefix.tier_counts(),
                (expected_kept_vram, expected_kept_host)
            );
            assert_eq!(
                dropped.tier_counts(),
                (7 - expected_kept_vram, 8 - expected_kept_host)
            );

            // append_ordered changes page order but preserves exact counts.
            let mut fresh = pool.lease(4).unwrap();
            let fresh_counts = fresh.tier_counts();
            let prefix_counts = prefix.tier_counts();
            let mut canonical = prefix.pages().to_vec();
            canonical.extend_from_slice(fresh.pages());
            canonical.reverse();
            prefix.append_ordered(&mut fresh, &canonical).unwrap();
            assert_eq!(prefix.pages(), canonical.as_slice());
            assert_eq!(
                prefix.tier_counts(),
                (
                    prefix_counts.0 + fresh_counts.0,
                    prefix_counts.1 + fresh_counts.1
                )
            );
            assert_eq!(fresh.tier_counts(), (0, 0));

            // lease_wave caches each lane's counts on construction.
            let wave = pool.lease_wave(&[2, 3]).unwrap();
            for (lease, count) in wave.iter().zip([2usize, 3usize]) {
                let expected_vram = lease.pages().iter().filter(|&&p| p < boundary).count();
                assert_eq!(lease.tier_counts(), (expected_vram, count - expected_vram));
            }

            // Synthetic mismatched bounds keep the exact page-id scan.
            let pages_after: Vec<u64> = prefix.pages().to_vec();
            let shifted_boundary = boundary + 1;
            let expected_shifted = pages_after
                .iter()
                .filter(|&&p| p >= shifted_boundary && p < total)
                .count();
            assert_eq!(
                prefix.host_vmm_pages_in_range(shifted_boundary, total),
                expected_shifted
            );
            let expected_truncated = pages_after
                .iter()
                .filter(|&&p| p >= boundary && p < total - 1)
                .count();
            assert_eq!(
                prefix.host_vmm_pages_in_range(boundary, total - 1),
                expected_truncated
            );

            // swap_migrated_pages updates both source and displaced counts.
            let swap_pool = PagePool::with_tiers(16, 16, KvHygiene::Off, policy);
            let mut source = swap_pool.lease_in_tier(PageTier::Vram, 4).unwrap();
            let dst = swap_pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
            assert_eq!(source.tier_counts(), (4, 0));
            assert_eq!(dst.tier_counts(), (0, 2));
            let displaced = source.swap_migrated_pages(&[0, 2], dst).unwrap();
            assert_eq!(source.tier_counts(), (2, 2));
            assert_eq!(displaced.tier_counts(), (2, 0));
        }
    }
}
