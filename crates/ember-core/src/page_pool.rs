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

    /// Append every page id from `page_ids` that is currently free in this
    /// pool (`tag == 0`, zero live leases) into `out` under a single lock.
    ///
    /// Out-of-range page ids are excluded (fail closed).
    pub fn filter_free_pages(&self, page_ids: &[u64], out: &mut Vec<u64>) {
        if page_ids.is_empty() {
            return;
        }
        let inner = self.lock();
        for &pid in page_ids {
            if usize::try_from(pid)
                .ok()
                .and_then(|idx| inner.tags.get(idx).copied())
                == Some(0)
            {
                out.push(pid);
            }
        }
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

    /// Verify contiguous slices of `i32` physical page ids against expected
    /// lease tags under one lock, avoiding per-page [`PageTagCheck`] iterator
    /// construction on dense decode drains.
    ///
    /// Exact equivalence with [`Self::verify_all`]: each
    /// `(row, slot, pages, expected)` span checks every `p` in `pages` as
    /// `page = p as u64`, reporting `found = u64::MAX` for out-of-range (or
    /// negative `i32`) ids and `0` for free pages.
    #[must_use]
    pub fn verify_i32_slices<'a>(
        &self,
        spans: impl IntoIterator<Item = (usize, i64, &'a [i32], u64)>,
    ) -> Vec<PageTagMismatch> {
        let inner = self.lock();
        let tags = inner.tags.as_slice();
        let mut mismatches = Vec::new();
        for (row, slot, pages, expected) in spans {
            for &raw_page in pages {
                let page = raw_page as u64;
                let found = usize::try_from(page)
                    .ok()
                    .and_then(|idx| tags.get(idx))
                    .copied()
                    .unwrap_or(u64::MAX);
                if found != expected {
                    mismatches.push(PageTagMismatch {
                        row,
                        slot,
                        page,
                        expected,
                        found,
                    });
                }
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
mod tests;
