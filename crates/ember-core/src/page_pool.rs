//! A fixed-capacity KV page allocator.
//!
//! The cache planes are mapped once at boot; a request is a *lease* over page ids
//! inside them. Before this module a request's pages were a static slice
//! (`slot * pages_per_request`), so every lane was charged for the whole context
//! up front and a finished request's pages could not serve the next one. The pool
//! makes the mapping explicit: capacity is fixed, leases are taken per request,
//! and freeing a lease returns its exact ids to a deterministic first-fit free
//! list.
//!
//! The allocator is deliberately boring and CPU-only:
//!
//! * **first-fit, deterministic** — free ids live in an ordered set, so a lease
//!   takes the lowest free ids. The same request order yields the same page ids.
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

#[derive(Debug)]
struct Inner {
    capacity: usize,
    /// Dense bitset of free physical page ids: bit `i` is `1` iff page `i` is
    /// currently free. Bits `>= capacity` are always `0`.
    free_bits: Vec<u64>,
    free_count: usize,
    /// Lower bound on the first word index in `free_bits` containing a set bit.
    min_free_word: usize,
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

impl Inner {
    fn in_use(&self) -> usize {
        // Page 0 withheld by `strict` is not leased by a request, so it must
        // not look like one in the watermark or in `ember_kv_pool_used_pages`.
        self.capacity
            .saturating_sub(self.free_count)
            .saturating_sub(usize::from(self.hygiene.reserved_page().is_some()))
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
    }

    fn return_pages(&mut self, pages: &[u64]) -> Result<(), PagePoolError> {
        // A frozen pool is the stop disposition of a rank that abandoned a
        // launch it cannot prove complete: the pages may still be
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
            applied += 1;
        }
        self.min_free_word = min_w;
        self.free_count += applied;
        for &page in pages {
            self.tags[page as usize] = 0;
        }
        self.hygiene.released(pages);
        Ok(())
    }
}

/// A fixed set of KV page ids with first-fit leases.
#[derive(Debug, Clone)]
pub struct PagePool {
    inner: Arc<Mutex<Inner>>,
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
        let hygiene = PageHygiene::new(hygiene, capacity_pages);
        let words = capacity_pages.div_ceil(64);
        let mut free_bits = vec![u64::MAX; words];
        let rem = capacity_pages & 63;
        if rem != 0 {
            free_bits[words - 1] = (1u64 << rem) - 1;
        }
        let mut free_count = capacity_pages;
        if let Some(reserved) = hygiene.reserved_page() {
            let idx = reserved as usize;
            if idx < capacity_pages {
                free_bits[idx >> 6] &= !(1u64 << (idx & 63));
                free_count -= 1;
            }
        }
        Self {
            inner: Arc::new(Mutex::new(Inner {
                capacity: capacity_pages,
                free_bits,
                free_count,
                min_free_word: 0,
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
        }
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        // A panic while holding this lock can only come from a bug in this
        // module; recover instead of turning every later request into a panic.
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    #[must_use]
    pub fn capacity(&self) -> usize {
        self.lock().capacity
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
    /// This is the dispose-at-exit half of the rule: a launch this rank could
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

    /// Lease exactly `pages` ids, first-fit from the lowest free ids.
    ///
    /// # Errors
    /// [`KvPoolExhausted`] when fewer than `pages` are free. No page is taken in
    /// that case.
    pub fn lease(&self, pages: usize) -> Result<PageLease, KvPoolExhausted> {
        let mut inner = self.lock();
        if pages > inner.free_count {
            inner.refusals += 1;
            return Err(KvPoolExhausted {
                wanted: pages,
                available: inner.free_count,
            });
        }
        let mut ids = Vec::with_capacity(pages);
        inner.take_lowest(pages, &mut ids);
        let tag = inner.fresh_tag();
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
        })
    }

    /// Lease one page group per entry in `pages`, all under a single lock.
    ///
    /// This is the admission primitive for a wave of lanes: the whole sum must
    /// fit before any id moves, so a wave either owns every page it asked for or
    /// holds nothing. Group `i` receives the next `pages[i]` free ids first-fit
    /// (lowest first), in input order, which is exactly what the same sequence
    /// of [`Self::lease`] calls would have returned.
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
        for &count in pages {
            let mut lane = Vec::with_capacity(count);
            inner.take_lowest(count, &mut lane);
            let tag = inner.fresh_tag();
            for &id in &lane {
                inner.tags[id as usize] = tag;
            }
            let to_clear = inner.hygiene.lease(&lane);
            leases.push(PageLease {
                pool: Arc::clone(&self.inner),
                pages: Some(lane),
                tag,
                to_clear,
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
    #[must_use]
    pub fn hygiene(&self) -> KvHygiene {
        self.lock().hygiene.mode()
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
}

impl PageLease {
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
        Ok(PageLease {
            pool: Arc::clone(&self.pool),
            pages: Some(ids),
            tag: self.tag,
            to_clear: prefix_clear,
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
        self.to_clear.append(&mut tail.to_clear);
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

    /// a stop that abandons a launch it cannot prove complete must not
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
}
