//! The prefix cache: the cached-prefix types, selection and lineage, the store,
//! the admission bookkeeping that releases a pin, and the page-clear helpers.
//!
//! Everything here is the state a `Serving` keeps between requests: which
//! prefix may be restored (`CachedPrefix`, `PrefixBoot`), how a request's
//! policy decision selects one, how a store splits the suffix while keeping the
//! lineage chain, and how a finished, refused or abandoned lane gives its
//! pages back. The functions are pure over the cache entries, the policy types
//! and the device (`crate::session::KvClearDevice`): no function here launches
//! a graph, writes a reply or updates a metric. Moved out of `serve.rs`
//! unchanged (SPLIT3, move 2, C1).

use super::*;

/// A prefix that can be restored.
///
/// The key is PX1's [`PackageIdentity`] over the cached span: token bytes alone
/// prove only that the tokenizer agreed, not that the package, weights,
/// tokenizer, cache namespace, context/page geometry, adapter, render or images
/// did. The page lease and snapshot row are the serving facts PX1 deliberately
/// does not model.
#[derive(Debug)]
pub(crate) struct CachedPrefix {
    pub(crate) key: PackageIdentity,
    pub(crate) slot: i64,
    /// First physical KV page this prefix owns on the legacy static-slice path.
    /// A restore reuses `page_base..page_base + stored_pages`; pooled entries
    /// carry the exact id list in `pages` instead and never use this arithmetic.
    pub(crate) page_base: i64,
    /// The physical KV ids this entry owns, in token order, on a paged boot.
    /// Empty means the legacy contiguous range `page_base..+stored_pages`.
    /// `len()` always equals `stored_pages` when non-empty.
    pub(crate) pages: Vec<i32>,
    /// The pool lease backing `pages`. Held by the entry (not the request) so
    /// no later request can lease the prefix's bytes; dropping the entry on
    /// eviction, invalidation or pin release returns them exactly once. Its
    /// tag is the ownership epoch a dense row expects for this prefix half.
    pub(crate) lease: Option<ember_core::PageLease>,
    /// Whole KV pages this entry's **stored prefix** owns: the floor of
    /// `key.span() / page_tokens`. A span that ends inside a page (an
    /// exact-end checkpoint under `--exact-continue`) keeps its partial tail
    /// page in the snapshot row, not in a lease, so the entry owns only the
    /// whole pages; a reader stages the tail page from its own suffix lease.
    /// This is the entry's entire KV ownership. A legacy hit reads exactly
    /// `[page_base, page_base + stored_pages)`; a pooled hit reads exactly
    /// `pages`. A write outside those ids cannot invalidate the entry, however
    /// much of the storing request's answer window it touches.
    pub(crate) stored_pages: usize,
    /// Whole request window (prompt + answer) the storing request owned. It is
    /// diagnostic and a sanity bound for `stored_pages`, not KV ownership: the
    /// answer tail was never part of the advertised prefix, and a later request
    /// may grow into it. A hit whose prompt needs more pages than this is
    /// admitted when the suffix can be owned independently.
    pub(crate) page_count: usize,
    /// KV ids that physically back this entry's snapshot row. Those pages hold
    /// the prefix state, so a KV write into them invalidates the entry even when
    /// its stored prefix pages are disjoint. Page placement steps over a live
    /// entry's alias so this is the last resort, not the normal path.
    pub(crate) snapshot_pages: std::ops::Range<u32>,
    /// A restore is reading these pages. On a pooled boot a second request may
    /// share the read-only prefix while the first still owns its suffix; the
    /// extra reader is counted in `shared_readers` so the entry stays pinned
    /// until the last one finishes. The legacy static path cannot share: two
    /// restores would write the same suffix window.
    pub(crate) in_use: bool,
    /// Additional pooled readers beyond the first pin. Non-zero means the
    /// entry's metadata and state row must not move: an extension is refused
    /// while any other request is still reading the old span. The finalizer
    /// decrements one reader at a time; `in_use` clears when the last leaves.
    pub(crate) shared_readers: u32,
    /// A hit admitted with [`Serving::hit_reuses_entry_row`] has made this
    /// entry's own snapshot row its destination: the ladder's split snapshot
    /// rewrites it at the request's new boundary. While set, the entry must not
    /// gain a second reader (the old checkpoint is about to be overwritten), and
    /// only the finalizer's committed in-place extension may clear it. An abort,
    /// a refused snapshot or a failed extension invalidates the entry instead of
    /// leaving the moved row behind the old key. The invalidation always waits
    /// for the lane's last launch: a refused snapshot does not drop the lease
    /// while the lane still decodes from the entry's pages.
    pub(crate) row_reuse_inflight: bool,
    /// The entry's stored state was refused (`invalidate_prefix_entry`) while a
    /// live reader still held the pages. It is never selected again, and the
    /// last reader's release removes it: dropping the pages under a live
    /// restore could hand them to another lease. Without this, concurrent
    /// same-lineage traffic keeps restoring the poisoned span forever, and a
    /// refused snapshot would return a reuse hit's pages under the lane still
    /// decoding from them.
    pub(crate) poisoned: bool,
    /// Rank-independent identity of the fenced host image, if this residency
    /// was established by an upload. A newly published row is a new origin.
    pub(crate) host_origin: Option<[u8; 32]>,
    /// Physical request slot and its generation at the committed snapshot.
    /// Unattested (including locally refused) rows must not enter host RAM.
    pub(crate) writer: Option<(i64, i64)>,
    pub(crate) seq: u64,
    pub(crate) last_used: u64,
    /// Wall-clock milliseconds at the checkpoint's last touch (store, hit or
    /// extension). Capacity and chain-budget eviction prefer a checkpoint
    /// outside [`CACHE_ACTIVE_WINDOW_MS`] while one exists, so a conversation
    /// that was active a moment ago is not displaced by an older one. `0` is a
    /// fixture or a pre-clock entry and is treated as outside the window.
    pub(crate) last_active_ms: u64,
    /// The arm whose prefill staged the row in `slot`
    /// ([`crate::prefix_cache::StateArm`]).
    ///
    /// The PX1 key names the boot's state *mode*; this names what the row
    /// *holds*. A speculative restore reads the row as the continuation
    /// prefill wrote it, so a checkpoint the dense arm staged is not a candidate
    /// for a boot that may speculate (`PrefixBoot::mode`, [`prefix_eligible`]).
    /// The field follows the row: every writer that moves the entry to its own
    /// snapshot row stamps it ([`insert_prefix_releasing`],
    /// [`extend_prefix_in_place`]).
    pub(crate) arm: crate::prefix_cache::StateArm,
    /// The block-chain view of `key`'s token span. Serving builds it once at
    /// store time so an admission can find the longest shared prefix without
    /// re-hashing every resident prompt. `None` only in test fixtures that were
    /// never produced by `insert_prefix`.
    pub(crate) chain: Option<std::sync::Arc<crate::session_cache::BlockChain>>,
    /// Where this checkpoint sits in its conversation's parent-linked chain.
    /// `None` is an entry outside a chain (the legacy `--prefix-cache` store,
    /// or a fixture): it behaves exactly as one copy per lineage. A chain is
    /// the head (`parent: None`) plus one child per later turn; a child owns
    /// **only the pages since its parent** (`lease`) while `pages` names the
    /// whole advertised span, so no KV page is stored twice. Ancestors stay
    /// resident and pinned by their children; eviction retires leaves first,
    /// and the per-conversation budget merges an interior checkpoint into its
    /// child instead of dropping its pages.
    pub(crate) link: Option<ChainLink>,
}

/// A checkpoint's parent inside one conversation's chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ChainLink {
    /// Slot of the parent checkpoint. `None` marks the chain's immutable head:
    /// the first successful store, which no later store, hit or eviction of a
    /// descendant may move or remove.
    pub(crate) parent: Option<i64>,
    /// A `--reply-continue` decode-end leaf: the
    /// first to retire under every pressure, never merged into, and cleared
    /// once a later turn stores a child under it.
    pub(crate) reply: bool,
    pub(crate) stored_alloc: u64,
    /// The boot's finished-turn clock at the same moment: the entry's age in
    /// turns. `0` means unstamped, as `stored_alloc`.
    pub(crate) stored_turns: u64,
    /// Whether an exact child checkpoint has ever attached under this entry.
    /// A second exact child sets `shared_or_forked`, distinguishing a real
    /// fork or shared system-prompt head from a private linear turn chain.
    pub(crate) had_child: bool,
    /// Whether this entry has served concurrent shared readers or spawned
    /// multiple branches. Always preserved across host-tier park/restore so
    /// shared system prompts and fork points are never suppressed or pruned by
    /// a single descendant's park.
    pub(crate) shared_or_forked: bool,
}

impl CachedPrefix {
    /// Whether this entry names pool page ids rather than a static base
    /// window. An `--exact-continue` entry whose span ends inside its first
    /// page owns no whole page (its row carries page 0), so the id list alone
    /// cannot tell it from a static entry; its pool lease does.
    pub(crate) fn pooled(&self) -> bool {
        // A stripped host candidate owns no device ids and no lease but is
        // still a pooled placement: its image is restored into a fresh pool
        // lease. This matters for an exact checkpoint that ends inside its
        // first page (`stored_pages == 0`), whose row carries that page.
        !self.pages.is_empty()
            || self.lease.is_some()
            || (self.host_origin.is_some() && self.stored_pages == 0)
    }

    /// Whether a second request may read this entry's prefix while the first
    /// request still holds it.
    ///
    /// Only a pooled entry qualifies: its suffix is a separate lease, so two
    /// restores write disjoint pages. Its state row is dedicated (no KV alias),
    /// and its metadata must stay put while `shared_readers > 0` (the extension
    /// refuses in that window). A legacy static entry writes its suffix into the
    /// same address window and cannot be shared. A hit reusing its own row for
    /// the split snapshot is also exclusive: that snapshot overwrites the row a
    /// second reader would restore from, so it must be admitted as a miss until
    /// the extension commits or the entry is invalidated.
    pub(crate) fn may_share_reader(&self) -> bool {
        self.in_use
            && !self.pages.is_empty()
            && self.lease.is_some()
            && self.snapshot_pages.is_empty()
            && !self.row_reuse_inflight
    }

    /// Take one read lease. The first reader pins the entry; every later reader
    /// only increments the count. The caller must pair this with
    /// [`release_reader`](Self::release_reader).
    pub(crate) fn claim_reader(&mut self) {
        if self.in_use {
            self.shared_readers = self.shared_readers.saturating_add(1);
            if let Some(link) = self.link.as_mut() {
                link.shared_or_forked = true;
            }
        } else {
            self.in_use = true;
            self.shared_readers = 0;
        }
    }

    /// Return one read lease. The entry stays pinned until the last reader
    /// leaves, so a later request can never see a half-released source.
    pub(crate) fn release_reader(&mut self) {
        if self.shared_readers > 0 {
            self.shared_readers -= 1;
        } else {
            self.in_use = false;
        }
    }

    /// An extension needs exclusive ownership of the entry's metadata and state
    /// row. `shared_readers > 0` means another request is still restoring from
    /// the old span; moving the row now would invalidate its `prefix_slot`.
    pub(crate) fn may_extend(&self) -> bool {
        self.shared_readers == 0
    }

    /// Whether this entry owns `page` (a physical KV id). Pooled entries test
    /// their id list; legacy entries test their contiguous range.
    pub(crate) fn owns_page(&self, page: i64) -> bool {
        if self.pages.is_empty() {
            page >= self.page_base && page < self.page_base.saturating_add(self.stored_pages as i64)
        } else {
            self.pages.contains(&(page as i32))
        }
    }

    /// Whether any id this entry owns falls in `[base, base + pages)`.
    pub(crate) fn owns_range(&self, base: i64, pages: usize) -> bool {
        if pages == 0 {
            return false;
        }
        if self.pages.is_empty() {
            page_ranges_overlap(base, pages, self.page_base, self.stored_pages)
        } else {
            let end = base.saturating_add(pages as i64);
            self.pages
                .iter()
                .any(|page| i64::from(*page) >= base && i64::from(*page) < end)
        }
    }

    /// Whether a snapshot row alias overlaps any id this entry owns.
    pub(crate) fn intersects_alias(&self, alias: &std::ops::Range<u32>) -> bool {
        if self.pages.is_empty() {
            range_overlaps_alias(self.page_base, self.stored_pages, alias)
        } else {
            self.pages.iter().any(|page| {
                let page = *page as u32;
                page >= alias.start && page < alias.end
            })
        }
    }

    /// Whether this entry still depends on the bytes of a snapshot row alias.
    ///
    /// [`intersects_alias`](Self::intersects_alias) answers the narrower
    /// question "does this entry's stored **prefix** sit in the alias". A
    /// released row is only unowned when **neither** its state bytes
    /// (`snapshot_pages`) nor a stored prefix names the alias, so the strict
    /// release clear must ask this predicate: clearing a row an entry still
    /// uses as its checkpoint destroys the state a later restore reads.
    pub(crate) fn names_alias(&self, alias: &std::ops::Range<u32>) -> bool {
        let released_len = alias.end.saturating_sub(alias.start) as usize;
        let owned_len = self
            .snapshot_pages
            .end
            .saturating_sub(self.snapshot_pages.start) as usize;
        self.intersects_alias(alias)
            || page_ranges_overlap(
                self.snapshot_pages.start as i64,
                owned_len,
                alias.start as i64,
                released_len,
            )
    }

    /// Whether any id in `ids` is owned by this entry.
    pub(crate) fn owns_any(&self, ids: &[i32]) -> bool {
        if self.pages.is_empty() {
            ids.iter().any(|page| self.owns_page(i64::from(*page)))
        } else if self.pages.len().saturating_mul(ids.len()) <= 256 {
            ids.iter().any(|page| self.pages.contains(page))
        } else if self.pages.len() <= ids.len() {
            let owned = PageIdSet::from_slice(&self.pages);
            ids.iter().any(|&page| owned.contains(page))
        } else {
            let wanted = PageIdSet::from_slice(ids);
            self.pages.iter().any(|&page| wanted.contains(page))
        }
    }

    /// Whole KV pages this entry owns, at the boot's page width. Capacity,
    /// eviction and the reused-page/gauge accounting all use this number; the
    /// storing request's larger answer window (`page_count`) never does.
    ///
    /// A chain child owns only the tail since its parent, so its lease (not
    /// its advertised span) is the cost: summing this over entries is the
    /// number of distinct KV pages the cache holds, never a page twice.
    pub(crate) fn pages(&self, page_tokens: usize) -> u64 {
        debug_assert_eq!(
            self.stored_pages as u64,
            (self.key.span() / page_tokens.max(1)) as u64,
            "stored_pages must be the whole pages of the advertised span"
        );
        match self.lease.as_ref() {
            Some(lease) => lease.len() as u64,
            None => self.stored_pages as u64,
        }
    }

    /// Whether this entry is a chain's immutable head.
    pub(crate) fn is_head(&self) -> bool {
        matches!(self.link, Some(ChainLink { parent: None, .. }))
    }

    /// Whether this entry belongs to a parent-linked chain.
    pub(crate) fn in_chain(&self) -> bool {
        self.link.is_some()
    }

    /// Whether this entry has ever served shared readers or forked into
    /// multiple branches.
    pub(crate) fn is_shared_or_forked(&self) -> bool {
        self.link.is_some_and(|link| link.shared_or_forked)
    }

    /// Slot of this entry's parent checkpoint, if it is a chain child.
    pub(crate) fn parent_slot(&self) -> Option<i64> {
        self.link.and_then(|link| link.parent)
    }
    /// The row-eviction account's kind (`reply_leaf`, `shared_head`,
    /// `exact_boundary`; `None` outside a chain).
    pub(crate) fn row_kind(&self) -> Option<&'static str> {
        let link = self.link.as_ref()?;
        Some(if link.reply {
            "reply_leaf"
        } else if link.parent.is_none() {
            "shared_head"
        } else {
            "exact_boundary"
        })
    }

    /// Whether a restore admitted from this entry since its store
    /// (`last_used` past its own store sequence; an extension implies a hit).
    pub(crate) fn was_hit(&self) -> bool {
        self.last_used > self.seq
    }

    /// Age of this entry's row in ring allocations and finished turns, when
    /// its store was stamped (`stored_alloc > 0`).
    pub(crate) fn row_age(&self, alloc_clock: u64, turn_clock: u64) -> Option<(u64, u64)> {
        let link = self.link.as_ref()?;
        (link.stored_alloc > 0).then(|| {
            (
                alloc_clock.saturating_sub(link.stored_alloc),
                turn_clock.saturating_sub(link.stored_turns),
            )
        })
    }
}

/// Dense bitmap (with sparse fallback for huge/negative ids) for O(1)
/// page-id membership checks during pooled hit admission and overlap tests.
pub(crate) struct PageIdSet {
    bits: Vec<u64>,
    sparse: Option<std::collections::HashSet<i32>>,
    neg: Vec<i32>,
}

impl PageIdSet {
    pub(crate) fn from_slice(ids: &[i32]) -> Self {
        const MAX_BITMAP_WORDS: usize = 1 << 20; // 64 Mi pages, 8 MiB of bits
        let mut high: Option<u32> = None;
        let mut neg: Vec<i32> = Vec::new();
        for &id in ids {
            if let Ok(u) = u32::try_from(id) {
                high = Some(high.map_or(u, |seen| seen.max(u)));
            } else {
                neg.push(id);
            }
        }
        let words = high.map_or(0, |h| h as usize / 64 + 1);
        if words > MAX_BITMAP_WORDS {
            let sparse: std::collections::HashSet<i32> = ids.iter().copied().collect();
            return Self {
                bits: Vec::new(),
                sparse: Some(sparse),
                neg: Vec::new(),
            };
        }
        let mut bits = vec![0u64; words];
        for &id in ids {
            if let Ok(u) = u32::try_from(id) {
                bits[u as usize / 64] |= 1u64 << (u % 64);
            }
        }
        Self {
            bits,
            sparse: None,
            neg,
        }
    }

    #[inline]
    pub(crate) fn contains(&self, id: i32) -> bool {
        if let Some(sparse) = self.sparse.as_ref() {
            return sparse.contains(&id);
        }
        if let Ok(u) = u32::try_from(id) {
            return self
                .bits
                .get(u as usize / 64)
                .is_some_and(|&word| word & (1u64 << (u % 64)) != 0);
        }
        self.neg.contains(&id)
    }
}

/// Compact child-index list for a parent slot in `cached`. Linear chains (the
/// common case) hold one deque index inline with zero heap allocation; forks
/// spill to a `Vec<usize>`.
enum ChildIndices {
    One(usize),
    Many(Vec<usize>),
}

impl ChildIndices {
    fn push(&mut self, index: usize) {
        match self {
            Self::One(first) => *self = Self::Many(vec![*first, index]),
            Self::Many(list) => list.push(index),
        }
    }

    fn single(&self) -> Option<usize> {
        match *self {
            Self::One(index) => Some(index),
            Self::Many(_) => None,
        }
    }

    fn for_each(&self, mut f: impl FnMut(usize)) {
        match self {
            Self::One(index) => f(*index),
            Self::Many(list) => {
                for &index in list {
                    f(index);
                }
            }
        }
    }
}

/// Every resident slot and its chain parent (`None` for a head or a legacy
/// entry). Building this once turns the chain walks below from "scan the deque
/// for each parent step" into O(entries + depth); the deque remains the owner.
fn slot_parents(
    cached: &std::collections::VecDeque<CachedPrefix>,
) -> std::collections::HashMap<i64, Option<i64>> {
    let mut parents = std::collections::HashMap::with_capacity(cached.len());
    for entry in cached {
        // First wins, matching the `cached.iter().find(slot)` walk this
        // replaces if a malformed fixture ever repeats a slot.
        parents
            .entry(entry.slot)
            .or_insert_with(|| entry.parent_slot());
    }
    parents
}

/// The resident slots some entry names as its parent. A slot in this set is an
/// interior checkpoint: it has pages a child's restore still names.
pub(crate) fn slots_with_children(
    cached: &std::collections::VecDeque<CachedPrefix>,
) -> std::collections::HashSet<i64> {
    cached
        .iter()
        .filter_map(CachedPrefix::parent_slot)
        .collect()
}

/// Parent slot -> child slots, in deque order. Used where an operation needs
/// the children of a handful of chain members without scanning the deque for
/// each one.
pub(crate) fn children_by_parent(
    cached: &std::collections::VecDeque<CachedPrefix>,
) -> std::collections::HashMap<i64, Vec<i64>> {
    let mut children: std::collections::HashMap<i64, Vec<i64>> = std::collections::HashMap::new();
    for entry in cached {
        if let Some(parent) = entry.parent_slot() {
            children.entry(parent).or_default().push(entry.slot);
        }
    }
    children
}

/// `chain_root` over a prebuilt parent table, so a caller that walks many
/// slots does not rebuild the table per walk.
fn chain_root_in(
    parents: &std::collections::HashMap<i64, Option<i64>>,
    resident: usize,
    slot: i64,
) -> Option<i64> {
    let mut current = slot;
    for _ in 0..resident.saturating_add(1) {
        match parents.get(&current) {
            Some(None) => return Some(current),
            Some(Some(parent)) => current = *parent,
            None => return None,
        }
    }
    None
}

/// Every slot whose subtree (the slot itself or a descendant) still has a live
/// reader.
///
/// A removal must never take one of these: a chain child names its ancestors'
/// pages, so dropping an ancestor frees pages a pinned child's restore or
/// decode may still read. The set is built by walking each pinned entry's
/// parent links, which also covers the pinned entry itself.
pub(crate) fn slots_with_live_subtree(
    cached: &std::collections::VecDeque<CachedPrefix>,
) -> Vec<i64> {
    if !cached.iter().any(|entry| entry.in_use) {
        return Vec::new();
    }
    let parents = slot_parents(cached);
    let mut blocked = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for entry in cached.iter().filter(|entry| entry.in_use) {
        let mut current = Some(entry.slot);
        while let Some(slot) = current {
            if !seen.insert(slot) {
                break;
            }
            blocked.push(slot);
            current = parents.get(&slot).copied().flatten();
        }
    }
    blocked
}

/// How long a checkpoint stays "active" for eviction ordering.
///
/// The agent replay alternates C1 and C4 passes over the same eight
/// conversations; a pass ends, the other starts, and the second pass re-reads
/// checkpoints the first stored. A conversation touched inside this window is
/// never displaced while an older checkpoint is resident. The policy is a
/// ranking, not a reservation: the hot set draws from the same fixed pool, so
/// no bytes are added beyond the cache's `capacity_pages x page_bytes` bound,
/// and when every candidate is active the ordinary LRU order still applies
/// (the cache cannot exceed its bound by keeping them).
pub(crate) const CACHE_ACTIVE_WINDOW_MS: u64 = 60_000;

/// Whether `entry` was touched inside the active window at `now_ms`.
///
/// `last_active_ms == 0` is a fixture or a pre-clock entry; it ranks as old so
/// the deterministic LRU tests keep their order.
pub(crate) fn cache_entry_active(entry: &CachedPrefix, now_ms: u64) -> bool {
    entry.last_active_ms != 0
        && now_ms.saturating_sub(entry.last_active_ms) < CACHE_ACTIVE_WINDOW_MS
}

/// The idle cache entry a pressure eviction takes next.
pub(crate) fn idle_victim_index(
    cached: &std::collections::VecDeque<CachedPrefix>,
    now_ms: u64,
) -> Option<usize> {
    let children = slots_with_children(cached);
    cached
        .iter()
        .enumerate()
        // Leaves first: a chain parent's pages back its descendants, so an
        // idle parent is not a victim until the last child has retired. A
        // reply leaf goes before any exact boundary.
        .filter(|(_, entry)| !entry.in_use && !children.contains(&entry.slot))
        .min_by_key(|(_, entry)| {
            (
                !entry.is_reply(),
                cache_entry_active(entry, now_ms),
                entry.last_used,
                entry.seq,
                entry.slot,
            )
        })
        .map(|(index, _)| index)
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct IdleVictimKey {
    not_reply: bool,
    active: bool,
    last_used: u64,
    seq: u64,
    slot: i64,
    index: usize,
}

/// Remove idle leaf victims in exact [`idle_victim_index`] priority order until
/// their dropped leases return at least `need_pages` pages or no unpinned leaf
/// remains.
///
/// Builds child counts and parent links in one pass and drives incremental leaf
/// unlocking with a min-heap (`O(N + K log N)` and one deque partition instead
/// of `O(K * N)` repeated scans). Returns `None` only when `cached` contains
/// duplicate `slot` values (unreachable in serving, possible in synthetic
/// fixtures) so the caller can fall back to single-victim removal.
pub(crate) fn take_idle_victims_for_pages(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    need_pages: usize,
    now_ms: u64,
) -> Option<Vec<CachedPrefix>> {
    use std::cmp::Reverse;
    use std::collections::{BinaryHeap, HashMap};

    let len = cached.len();
    if need_pages == 0 || len == 0 {
        return Some(Vec::new());
    }

    let mut slot_to_idx: HashMap<i64, usize> = HashMap::with_capacity(len);
    for (index, entry) in cached.iter().enumerate() {
        if slot_to_idx.insert(entry.slot, index).is_some() {
            return None;
        }
    }

    let mut child_count = vec![0u32; len];
    let mut parent_idx = vec![usize::MAX; len];
    for (index, entry) in cached.iter().enumerate() {
        if let Some(parent_slot) = entry.parent_slot() {
            if let Some(&pidx) = slot_to_idx.get(&parent_slot) {
                parent_idx[index] = pidx;
                child_count[pidx] = child_count[pidx].saturating_add(1);
            }
        }
    }

    let mut heap: BinaryHeap<Reverse<IdleVictimKey>> = BinaryHeap::with_capacity(len);
    for (index, entry) in cached.iter().enumerate() {
        if !entry.in_use && child_count[index] == 0 {
            heap.push(Reverse(IdleVictimKey {
                not_reply: !entry.is_reply(),
                active: cache_entry_active(entry, now_ms),
                last_used: entry.last_used,
                seq: entry.seq,
                slot: entry.slot,
                index,
            }));
        }
    }

    let mut rank = vec![usize::MAX; len];
    let mut removed_count = 0usize;
    let mut sole_removed = usize::MAX;
    let mut freed_pages = 0usize;
    while freed_pages < need_pages {
        let Some(Reverse(victim)) = heap.pop() else {
            break;
        };
        let idx = victim.index;
        rank[idx] = removed_count;
        sole_removed = idx;
        removed_count += 1;
        freed_pages = freed_pages.saturating_add(
            cached[idx]
                .lease
                .as_ref()
                .map_or(0, ember_core::PageLease::len),
        );
        let pidx = parent_idx[idx];
        if pidx != usize::MAX {
            child_count[pidx] -= 1;
            if child_count[pidx] == 0 && !cached[pidx].in_use {
                let parent = &cached[pidx];
                heap.push(Reverse(IdleVictimKey {
                    not_reply: !parent.is_reply(),
                    active: cache_entry_active(parent, now_ms),
                    last_used: parent.last_used,
                    seq: parent.seq,
                    slot: parent.slot,
                    index: pidx,
                }));
            }
        }
    }

    if removed_count == 0 {
        return Some(Vec::new());
    }
    if removed_count == 1 {
        return Some(vec![cached
            .remove(sole_removed)
            .expect("selected victim index is in bounds")]);
    }

    let old = std::mem::take(cached);
    cached.reserve(len - removed_count);
    let mut slots: Vec<Option<CachedPrefix>> = (0..removed_count).map(|_| None).collect();
    for (idx, entry) in old.into_iter().enumerate() {
        let r = rank[idx];
        if r == usize::MAX {
            cached.push_back(entry);
        } else {
            slots[r] = Some(entry);
        }
    }
    Some(
        slots
            .into_iter()
            .map(|slot| slot.expect("every eviction rank was filled"))
            .collect(),
    )
}

/// How the boot obtained [`PrefixBoot::content_id`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ContentOrigin {
    /// The signed `content_id` declaration in the package.
    Declared,
    /// The `derived-v2` identity: computed from signed metadata digests
    /// because the package declares none. `bytes_hashed` is the metadata
    /// volume fed to SHA-256, not the package's file size; `elapsed_ms` is
    /// the measured derivation time.
    DerivedV2 { bytes_hashed: u64, elapsed_ms: u64 },
}

impl ContentOrigin {
    pub(crate) fn kind(self) -> ContentIdentityKind {
        match self {
            Self::Declared => ContentIdentityKind::Declared,
            Self::DerivedV2 { .. } => ContentIdentityKind::DerivedV2,
        }
    }
}

/// The cache namespace a speculation-capable boot writes its entries under.
///
/// The package/namespace identity in [`PrefixBoot::key`] names every fact that
/// changes the KV bytes, but it cannot name the *state mode*: an `--mtp` boot's
/// prefill is the publisher's absorbing operation, so its snapshot row carries
/// the recipe's complete continuation state (state + saved hidden vector), and
/// ordinary execution omits those draft-state updates. Two boots whose physical
/// layouts agree can therefore still disagree about what a restored row means.
///
/// Ember's key is one `PackageIdentity`, so the mode rides in its namespace:
/// a speculation-capable boot appends [`CONTINUATION_NAMESPACE_SUFFIX`], a dense
/// boot keeps the operator's namespace verbatim (byte-identical to every entry
/// a dense boot has ever stored). `domain_digest` hashes the namespace, so the
/// block index, the PX1 comparison and `extend_prefix_in_place`'s lineage all
/// separate the two modes without a second key field.
pub(crate) const CONTINUATION_NAMESPACE_SUFFIX: &str = "#continuation";

/// The serving namespace a boot's prefix entries are keyed under.
pub(crate) fn cache_namespace(base: &str, mode: ContinuationMode) -> String {
    match mode {
        ContinuationMode::Ordinary => base.to_string(),
        ContinuationMode::Mtp => format!("{base}{CONTINUATION_NAMESPACE_SUFFIX}"),
    }
}

/// The package/session facts PX1 compares before any span may be reused.
///
/// Everything here is read at boot from signed package facts: the content id
/// (declared, or the `derived-v2` digest of the package's signed metadata
/// when the package declares none), a digest of the model plan, the tokenizer
/// blob, the serving namespace, the declared context/page geometry and the
/// adapter stack. A fact
/// the boot cannot prove stays `None` (or `Unsupported`) and turns every
/// comparison into `Unknown`, which is a refusal, never a wildcard.
#[derive(Debug, Clone)]
pub(crate) struct PrefixBoot {
    pub(crate) content_id: Option<ContentDigest>,
    /// The origin of `content_id`; `None` exactly when it is unprovable.
    pub(crate) content_origin: Option<ContentOrigin>,
    pub(crate) weights: Option<ContentDigest>,
    pub(crate) tokenizer: Option<ContentDigest>,
    /// The raw serving namespace; `PackageIdentity::with_namespace` wraps it in
    /// the key's `CacheNamespace`.
    pub(crate) namespace: String,
    /// The continuation mode this boot's entries are keyed under
    /// ([`crate::prefix_cache::ContinuationMode`], the same fact
    /// [`cache_namespace`] puts in the key). A continuation-mode boot may run
    /// the speculative arm for any request, so its restores demand a row that
    /// arm staged ([`prefix_eligible`]); the mode is a boot fact while the arm
    /// is chosen per request at prefill, after the prefix decision.
    pub(crate) mode: crate::prefix_cache::ContinuationMode,
    pub(crate) context: ContextGeometry,
    pub(crate) adapter: AdapterIdentity,
    /// The Engram arm that produced this boot's KV image.
    pub(crate) engram: EngramIdentity,
    pub(crate) capacity_pages: Option<u64>,
    pub(crate) page_bytes: u64,
}

impl PrefixBoot {
    /// Whether every KV-changing fact is known. An incomplete boot never
    /// restores or stores: `unknown_reason` names the first missing field.
    pub(crate) fn complete(&self) -> bool {
        self.content_id.is_some()
            && self.content_origin.is_some()
            && self.weights.is_some()
            && self.tokenizer.is_some()
            && self.context.page_tokens > 0
            && !matches!(self.adapter, AdapterIdentity::Unsupported)
    }

    /// The stable reason code of the first unprovable field, in the PX1
    /// comparison order. `None` when the boot is complete.
    pub(crate) fn unknown_reason(&self) -> Option<&'static str> {
        if self.content_id.is_none() {
            return Some(KeyField::PackageContentId.code());
        }
        if self.content_origin.is_none() {
            return Some("content_origin");
        }
        if self.weights.is_none() {
            return Some(KeyField::Weights.code());
        }
        if self.tokenizer.is_none() {
            return Some(KeyField::Tokenizer.code());
        }
        if self.context.page_tokens == 0 {
            return Some(KeyField::Context.code());
        }
        if matches!(self.adapter, AdapterIdentity::Unsupported) {
            return Some(KeyField::Adapter.code());
        }
        None
    }

    /// The boot line's identity state: which source proved `content_id`, or
    /// the first unprovable field. A derived identity states the metadata-byte
    /// volume and time the boot spent, so the cost is visible in the log.
    pub(crate) fn identity_description(&self) -> String {
        if self.content_id.is_none() {
            return format!(
                "incomplete ({})",
                self.unknown_reason().unwrap_or("unknown")
            );
        }
        match self.content_origin {
            Some(ContentOrigin::Declared) => ContentIdentityKind::Declared.code().to_string(),
            Some(ContentOrigin::DerivedV2 {
                bytes_hashed,
                elapsed_ms,
            }) => format!(
                "{} ({bytes_hashed} B metadata hashed in {elapsed_ms} ms)",
                ContentIdentityKind::DerivedV2.code()
            ),
            // A complete boot always records its origin; name the omission
            // rather than claiming a source it did not prove.
            None => "incomplete (content_origin)".to_string(),
        }
    }

    /// The PX1 key for one prompt (the whole live prompt, or the cached span at
    /// store time). `images` are always unknown here: the runtime surfaces no
    /// per-image pixel digest or span, so an image request can never be a hit
    /// or a store and its typed policy reason is `image_identity`.
    pub(crate) fn key(&self, tokens: Vec<u32>, render: RenderIdentity) -> PackageIdentity {
        let mut key = self.package_key(tokens, render);
        if let Some(weights) = self.weights {
            key = key.with_weights(weights);
        }
        key
    }

    /// The rank-independent package domain of this boot: [`Self::key`]'s domain
    /// without the mapped weights plan.
    ///
    /// `weights` is [`prefix_model_digest`] over the boot's mapped plan
    /// allocations, which differ per rank of a tensor-parallel world. The host
    /// tier's image origin is one stamp for the whole world, so it uses this
    /// value; the per-rank domain stays in the resident key and is checked
    /// before a restore. Tokens are excluded from the domain, so an empty span
    /// is the same domain as the live prompt's.
    pub(crate) fn world_domain_digest(&self, render: RenderIdentity) -> [u8; 32] {
        self.package_key(Vec::new(), render).domain_digest()
    }

    /// Every package fact [`Self::key`] carries before the mapped weights
    /// identity.
    fn package_key(&self, tokens: Vec<u32>, render: RenderIdentity) -> PackageIdentity {
        let mut key = PackageIdentity::new(PrefixIdentity {
            tokens,
            render,
            images: Vec::new(),
            page_tokens: self.context.page_tokens,
        })
        .with_namespace(self.namespace.clone())
        .with_context(self.context)
        .with_adapter(self.adapter.clone())
        .with_engram(self.engram);
        if let (Some(content), Some(origin)) = (self.content_id, self.content_origin) {
            key = match origin.kind() {
                ContentIdentityKind::Declared => key.with_content_id(content),
                ContentIdentityKind::DerivedV2 => key.with_derived_content_id(content),
            };
        }
        if let Some(tokenizer) = self.tokenizer {
            key = key.with_tokenizer(tokenizer);
        }
        key.with_known_images()
    }
}

/// The model/weights identity: a digest over what this boot really mapped.
///
/// The signed content id covers the payload bytes; this adds the execution
/// contract around them (model id, reserved/stored model bytes, and every
/// allocation with stored data). A different weight payload, revision or model
/// plan therefore cannot share KV even when the token ids agree. The digest is
/// computed from the verified package facts, never from a constant.
pub(crate) fn prefix_model_digest(
    content: Option<&ember_core::ContentIdentity>,
    model_id: &str,
    plan: &ember_core::LoadPlan,
) -> ContentDigest {
    let mut hasher = Sha256::new();
    hasher.update(b"ember-prefix-model-v1");
    if let Some(content) = content {
        hasher.update(content.digest);
    }
    hasher.update(model_id.as_bytes());
    hasher.update(plan.model_bytes.to_le_bytes());
    hasher.update(plan.stored_bytes.to_le_bytes());
    hasher.update((plan.modules as u64).to_le_bytes());
    for allocation in &plan.allocations {
        if allocation.stored == 0 {
            continue;
        }
        hasher.update(allocation.name.as_bytes());
        hasher.update([0]);
        hasher.update(allocation.va.to_le_bytes());
        hasher.update(allocation.size.to_le_bytes());
        hasher.update(allocation.stored.to_le_bytes());
        hasher.update(allocation.storage.as_bytes());
        hasher.update([0]);
    }
    let mut digest = [0u8; 32];
    digest.copy_from_slice(&hasher.finalize());
    ContentDigest::new(digest)
}

/// The decision a reply reports to an acceptance client (`ember.prefix`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PrefixDecisionView {
    pub(crate) decision: &'static str,
    pub(crate) reason: &'static str,
}

impl PrefixDecisionView {
    pub(crate) fn hit() -> Self {
        Self {
            decision: "hit",
            reason: "eligible",
        }
    }

    pub(crate) fn miss() -> Self {
        Self {
            decision: "miss",
            reason: "eligible",
        }
    }

    pub(crate) fn from_policy(decision: PolicyDecision) -> Self {
        match decision {
            PolicyDecision::Eligible => Self::miss(),
            PolicyDecision::Bypass(_) => Self {
                decision: "bypass",
                reason: decision.code(),
            },
            PolicyDecision::Refused(_) => Self {
                decision: "refused",
                reason: decision.code(),
            },
        }
    }
}

/// One admission: the staging struct, the lifecycle ticket, and the decision a
/// reply reports. `ticket` is `None` only when prefix caching is off, where the
/// runtime keeps its legacy metrics document unchanged.
#[derive(Debug)]
pub(crate) struct PrefixAdmission {
    pub(crate) resume: crate::contract_stage::Resume,
    pub(crate) ticket: Option<Ticket>,
    pub(crate) view: Option<PrefixDecisionView>,
    /// The arm whose prefill wrote the row this hit reads. `None` on a miss.
    /// A dense-staged row may only be read by a lane whose prefill will run
    /// dense; the admission records it so the arm chooser can keep that
    /// promise (`Serve::prefill_stage_ladder`).
    pub(crate) checkpoint_arm: Option<crate::prefix_cache::StateArm>,
    pub(crate) host_origin: Option<[u8; 32]>,
    /// The residency-ledger owner this admission's ops were recorded under.
    /// `0` when the ledger is off (fixtures/followers).
    pub(crate) cache_owner: u64,
}

/// The one place a request row generation advances. The row starts at 1, so
/// the first admitted request claims 1; every later admission - including a
/// replacement in the same slot - must claim a new value or the runtime's
/// completion record never validates.
pub(crate) fn advance_generation(generation: &mut i64) -> i64 {
    *generation += 1;
    *generation
}

/// Assemble a full-prefill (miss) admission from the epoch and ticket the
/// caller chose. All six `prefix_admit` miss arms and the CPU lane harness use
/// this, so an epoch that did not come from the slot's own counter, or an
/// unbound snapshot row, fails the same production helper.
pub(crate) fn fresh_prefix_admission(
    generation: i64,
    ticket: Option<Ticket>,
    snapshot_slot: i64,
    page_base: i64,
    view: Option<PrefixDecisionView>,
) -> PrefixAdmission {
    PrefixAdmission {
        resume: crate::contract_stage::Resume {
            prefix_len: 0,
            prefix_slot: 0,
            snapshot_slot,
            generation,
            page_base,
        },
        ticket,
        view,
        checkpoint_arm: None,
        host_origin: None,
        cache_owner: 0,
    }
}

/// No snapshot row was available; the caller answers `503 snapshot_capacity`
/// exactly as before.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PrefixNoRow;

/// The result of scanning the entry store for one live key.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PrefixLookup {
    pub(crate) index: Option<usize>,
    pub(crate) reason: &'static str,
}

/// Which owner a request's KV pages have.
///
/// A text request may continue and leave a prefix entry. An image or audio request
/// writes its own first pages from base 0 and its snapshot holds media features,
/// not a reusable text prefix: it neither reads nor stores an entry, and every
/// earlier entry must be dropped before the launch because those pages are about
/// to be rewritten. Kept pure so the rule is testable without a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CacheOwnership {
    TextPrefix,
    MediaPages,
}

pub(crate) fn cache_ownership(has_images: bool, has_audio: bool) -> CacheOwnership {
    if has_images || has_audio {
        CacheOwnership::MediaPages
    } else {
        CacheOwnership::TextPrefix
    }
}

/// A media prefill writes its own KV window from page 0. Only entries whose
/// **stored prefix pages or snapshot-state pages** fall inside that window are
/// invalidated; an entry at a disjoint base was not overwritten and stays
/// usable. This replaces the old whole-cache clear, which destroyed entries the
/// media request never touched.
///
/// A pinned conflicting entry is a restore source another live request is
/// reading. Dropping it would let this request write the pages under that read,
/// so the media request is refused instead; the caller answers
/// `503 page_lease_busy` before any device work. Returns how many unpinned
/// entries the media write actually invalidated.
pub(crate) fn invalidate_prefix_cache_for_media_releasing(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    base: i64,
    pages: usize,
    released: &mut Vec<CachedPrefix>,
) -> Result<usize> {
    evict_fresh_pages_releasing(cached, base, pages, released)
}

/// The reply shape of one generation route the wave path serves as a lane.
///
/// The wave admits one internal chat request per lane: prompt ids, sampling,
/// stops, budget and grammar are lane-local, so the three chat-shaped routes
/// share the batch, the speculative ladder and the session cache. The shape
/// only decides how a lane's bytes are rendered on the way out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BatchShape {
    /// `POST /v1/chat/completions`: the `chat.completion` envelope.
    Chat,
    /// `POST /v1/messages`: an Anthropic `message`.
    Messages,
    /// `POST /v1/responses`: a Responses object.
    Responses,
}

impl BatchShape {
    /// The wire family this shape's replies and refusals use.
    pub(crate) fn protocol(self) -> WireProtocol {
        match self {
            Self::Chat => WireProtocol::Chat,
            Self::Messages => WireProtocol::Messages,
            Self::Responses => WireProtocol::Responses,
        }
    }

    /// The shape a lane's route answers with, or `None` when the route is not a
    /// batchable generation route.
    ///
    /// This is the one classification the wave's admission seams
    /// (`handle_batch_inner`, `admit_one_attempt`) and the deferred-row rule
    /// share. `/v1/completions` and the Ollama rows stay on the single path:
    /// a completion prompt is literal (the wave renders the chat template) and
    /// an Ollama stream is NDJSON, not SSE.
    ///
    /// The path is canonicalised first, exactly as [`generation_route`] and
    /// `handle` canonicalise theirs: DeepSeek's `/anthropic/v1/messages` is the
    /// same route under an extra prefix, so a spelling that classified here as
    /// something else would answer the alias as a wave lane but never batch it.
    /// (A client may also append a query string; it is the same endpoint.)
    pub(crate) fn from_path(path: &str) -> Option<Self> {
        let path = super::canonical_route(path.split('?').next().unwrap_or(path));
        match path {
            "/v1/chat/completions" => Some(Self::Chat),
            "/v1/messages" => Some(Self::Messages),
            "/v1/responses" => Some(Self::Responses),
            _ => None,
        }
    }
}

/// Whether one row may join the shared batch.
///
/// There is deliberately no MTP/catalog argument: an MTP boot routes eligible
/// requests through the concurrent speculative path, not the single request
/// path. Contract mode, a POST and a batchable route remain required.
///
/// `/v1/messages` and `/v1/responses` are batchable because the seam normalizes
/// them into the same internal chat request (`messages_chat_body`,
/// `responses_chat_body`): the wave only ever sees one prompt, one sampling
/// block and one stop set per lane, and the lane keeps its own reply shape on
/// output. DeepSeek's Anthropic-compatible alias (`/anthropic/v1/messages`) is
/// the same handler and classifies as the same shape; its one request-rule
/// difference (an absent `anthropic-version` is legal there) is the handler's,
/// and `batch_lane_refusal` parks a row the handler would refuse.
pub(crate) fn batchable_chat_request(contract: bool, method: &str, path: &str) -> bool {
    contract && method == "POST" && BatchShape::from_path(path).is_some()
}

/// Whether one request is a generation route: a POST to one of the six wire
/// endpoints that tokenizes a prompt and launches a graph.
///
/// Everything else — discovery (`/api/tags`, `/api/show`), model cards,
/// `/metrics`, `/health`, `/internal/record`, token counting and the Responses
/// websocket read — is answered without a graph launch, so it may
/// take a rank's single path without naming a wave. One predicate serves the
/// request path's active-request gauge, the world front's gather and the rank
/// dispatch's untagged-cohort refusal.
///
/// The path is canonicalised first: `/anthropic/v1/messages` names the same
/// launch as `/v1/messages`, and the world front decides whether to stamp and
/// wave a request from this predicate, before `handle_request` can map the
/// alias. A spelling that skipped it was forwarded as a whole-body read and
/// launched with no wave.
pub(crate) fn generation_route(method: &str, path: &str) -> bool {
    let path = super::canonical_route(path.split('?').next().unwrap_or(path));
    method == "POST"
        && matches!(
            path,
            "/v1/chat/completions"
                | "/v1/completions"
                | "/v1/responses"
                | "/v1/messages"
                | "/api/chat"
                | "/api/generate"
        )
}

/// Whether the dispatch seam must refuse one job that reached a rank's own port
/// without the world front's wave tag.
pub(crate) fn refuses_untagged(degree: usize, method: &str, path: &str) -> bool {
    degree > 1 && generation_route(method, path)
}

/// Whether a job that cannot join the batch may run inline in the initial wave.
///
/// Lanes admitted earlier in the wave pin the prefix entry they will restore from
/// but have not staged it yet. Their pins are what `invalidate_prefix_cache_for_media`
/// refuses, so a media row (`POST /v1/responses` with an image, or another POST
/// that cannot join the batch) run inline after one of those lanes would answer
/// `503 page_lease_busy` on arrival order alone. Such POSTs wait for the
/// admitted lanes to drain, which is the rule `admit_one` already applies to
/// every non-batchable request mid-wave; the wave releases each lane's pin as it
/// finishes, so the deferred row's page-0 write then finds no reader to refuse.
/// Read-only GETs (`/v1/models`) claim no cache pages and still answer
/// immediately.
pub(crate) fn non_batchable_inline(admitted_lanes: usize, method: &str) -> bool {
    admitted_lanes == 0 || method != "POST"
}

/// The PX1 render identity a prompt was produced under.
///
/// `thinking` is the flag the renderer really used: `reasoning_expected` is
/// false for a tool-constrained turn, where `chat_input` forces thinking off to
/// keep the preamble out of the grammar-enforced JSON.
pub(crate) fn prefix_render(
    reasoning_expected: bool,
    render: &ember_core::RenderOptions,
) -> RenderIdentity {
    RenderIdentity {
        style: render.style.format as u32,
        thinking: reasoning_expected,
    }
}

/// The PX3 request facts for one generation request.
///
/// Every field comes from the parsed request and the boot state; `opt_out` is
/// the request's `ember_test.session_cache: false` (`--allow-test-requests`),
/// which PX3 turns into `bypass(user_opt_out)` before any key lookup. Images
/// are always `UnknownIdentity`: the runtime has no per-image pixel digest or
/// span, so an image can never become cacheable accidentally.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prefix_request_facts(
    ids_len: usize,
    streaming: bool,
    images: usize,
    audio: bool,
    _kv_pool: bool,
    page_tokens: usize,
    context_limit: u64,
    budget: u32,
    ownership: PrefixOwnership,
    opt_out: bool,
) -> RequestFacts {
    RequestFacts {
        stream: if streaming {
            PolicyStream::Streaming
        } else {
            PolicyStream::Buffered
        },
        text: ids_len > 0,
        images: if images > 0 {
            PolicyImages::UnknownIdentity
        } else {
            PolicyImages::None
        },
        audio,
        // Both serving allocators support a non-contiguous restore now: the
        // static-slice path by page-range rebinding, the pool by per-page
        // leases. `Fixed` remains a policy-model variant for callers that do
        // not have either capability; serving never produces it.
        kv_pool: KvPool::Paged,
        geometry: policy::Geometry {
            serving_page_tokens: page_tokens as u32,
            cache_page_tokens: page_tokens as u32,
            context_limit: usize::try_from(context_limit).unwrap_or(usize::MAX),
            prompt_tokens: ids_len,
            output_tokens: budget as usize,
        },
        opt_out,
        ownership,
    }
}

/// PX3's decision with the rollout mode applied. `DefaultOn` can never widen a
/// refusal or a bypass; `Off` turns an eligible request into
/// `bypass(caching_disabled)`.
pub(crate) fn prefix_decision(
    route: PrefixRoute,
    facts: &RequestFacts,
    enabled: bool,
) -> PolicyDecision {
    policy::apply_rollout(
        if enabled {
            policy::RolloutMode::DefaultOn
        } else {
            policy::RolloutMode::Off
        },
        policy::decide(route, facts),
    )
}

/// The longest cached entry this prompt continues, as PX1 defines it.
///
/// Read-only: selection never pins, promotes or evicts. The caller pins the
/// chosen entry before it allocates the snapshot row, so full-ring reclamation
/// cannot take the source this restore is about to read. The refusal reason is
/// the first PX1 field that disagreed, so the metric says which fact failed.
///
/// Eligibility is about the **stored span**, not the window the storing request
/// happened to own. `prompt_len + budget` may need more KV pages than the entry
/// owns; those suffix pages belong to the new request and are owned/validated
/// by `lease_admission`. What the entry must own is exactly the whole pages its
/// advertised span covers, because those are the only bytes a restore reads.
#[cfg(test)]
pub(crate) fn select_prefix(
    cached: &std::collections::VecDeque<CachedPrefix>,
    live: &PackageIdentity,
    prompt_len: usize,
    budget: u32,
    page_tokens: usize,
    reader: crate::prefix_cache::ContinuationMode,
) -> PrefixLookup {
    select_prefix_preferred(cached, live, prompt_len, budget, page_tokens, reader, None)
}

/// Which exact-prefix policy one lookup or store runs under.
///
/// `Off` is the default boot. `Resume` is `--exact-resume`: a
/// page-aligned prompt end may be checkpointed and a whole-prompt entry is a
/// full hit. `Continue` is `--exact-continue` with the request's render
/// evidence (`Serving::prefix_exact`): entry spans and stored prompt ends may
/// also sit inside a page, because the checkpoint row carries the partial tail
/// page and a reader stages that page from its own suffix lease
/// (`compose_pool_window`), never from the entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrefixExact {
    Off,
    Resume,
    Continue,
}

impl PrefixExact {
    /// A whole-prompt entry may be admitted as a full hit.
    pub(crate) fn full_hit(self) -> bool {
        self != PrefixExact::Off
    }

    /// Entry spans and prompt-end boundaries may fall inside a page.
    pub(crate) fn unaligned(self) -> bool {
        self == PrefixExact::Continue
    }
}
/// Whether one resident entry may restore `live`.
///
/// `Err` is the first refusal code, in the same order the linear scan reports.
/// `Err(None)` is a silent skip (an empty span or a prompt that is not longer
/// than the entry), matching the pre-index scan. The body is shared by the
/// linear scan and the block-index candidate, so the two paths cannot drift on
/// what "eligible" means.
///
/// `dense_reader` says this admission's prefill must keep a sidecar because
/// the cohort mask is on. A dense-staged row is then a miss (`arm`): restoring
/// it would force the lane dense (`ArmReason::DenseCheckpoint`) and
/// `demote_dense_wave` would drop every sibling's sidecar. The entry stays
/// resident for a mask-off reader. With the mask off the multi-lane cohort is
/// dense by construction and a one-lane admission that selects a dense row is
/// forced dense by the arm chooser, so the row is its own arm and restorable.
#[cfg(test)]
pub(crate) fn prefix_eligible(
    entry: &CachedPrefix,
    live: &PackageIdentity,
    prompt_len: usize,
    page_tokens: usize,
    reader: crate::prefix_cache::ContinuationMode,
) -> Result<usize, Option<&'static str>> {
    prefix_eligible_for(
        entry,
        live,
        prompt_len,
        page_tokens,
        reader,
        false,
        PrefixExact::Off,
    )
}

/// `prefix_eligible` with the admission's reader facts. `exact`
/// (`Serving::prefix_exact`) also admits an entry whose span is the whole
/// prompt: its key must then equal the live key exactly
/// (`PackageIdentity::compare`) and, unless unaligned ends are allowed
/// (`--exact-continue`), its span must end on a page, so the restore copies
/// whole pages and the resume graph samples from the row's saved prompt-end
/// state. An unaligned partial hit is admissible for the same reason: the row
/// carries the partial tail page, and the reader stages page `floor(span/page)`
/// from its own suffix lease.
#[cfg(test)]
pub(crate) fn prefix_eligible_for(
    entry: &CachedPrefix,
    live: &PackageIdentity,
    prompt_len: usize,
    page_tokens: usize,
    reader: crate::prefix_cache::ContinuationMode,
    dense_reader: bool,
    exact: PrefixExact,
) -> Result<usize, Option<&'static str>> {
    prefix_eligible_with_tokens(
        entry,
        live,
        live.prefix.tokens.as_slice(),
        prompt_len,
        page_tokens,
        reader,
        dense_reader,
        exact,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prefix_eligible_with_tokens(
    entry: &CachedPrefix,
    live_meta: &PackageIdentity,
    live_tokens: &[u32],
    prompt_len: usize,
    page_tokens: usize,
    _reader: crate::prefix_cache::ContinuationMode,
    dense_reader: bool,
    exact: PrefixExact,
) -> Result<usize, Option<&'static str>> {
    // A refused restore poisoned this entry and another reader still pins its
    // pages, so the pages cannot be dropped yet; no admission may select it.
    if entry.poisoned {
        return Err(Some("invalidated"));
    }
    let len = entry.key.span();
    if len == 0 {
        return Err(None);
    }
    // A checkpoint at or past this prompt's length cannot be continued: a hit
    // needs one suffix token, and a longer stored span is not this prompt's
    // prefix. Skip it silently; scoring it as a `prefix` refusal would give it
    // the whole prompt as its common length, and `refusal_rank` compares that
    // before the reason, so it would out-rank the entry this request actually
    // continued (a pinned `in_use` or other-arm `arm` refusal). The scan still
    // keeps every shorter checkpoint, so a lineage's head serves a replay of
    // its first turn after the conversation has grown past it; `hit_is_whole`
    // below is what requires the suffix token. A full hit is the one exception:
    // a span equal to the prompt needs no suffix token.
    let whole_prompt = exact.full_hit() && len == prompt_len;
    if len > prompt_len || (len == prompt_len && !whole_prompt) {
        return Err(None);
    }
    let key = if whole_prompt {
        entry.key.compare_with_tokens(live_meta, live_tokens)
    } else {
        entry.key.continues_with_tokens(live_meta, live_tokens)
    };
    match key {
        KeyCheck::Match => {}
        KeyCheck::Miss(field) | KeyCheck::Unknown(field) => return Err(Some(field.code())),
    }
    // The arm is part of what the row means: a dense-arm checkpoint holds
    // ordinary-execution bytes (one row, no draft state). Under the cohort
    // mask this admission must prefill a sidecar (`ArmReason::CohortSidecar`/
    // `ProbeSpeculative`), so a dense row is a miss and the lane writes its
    // own speculative state block; the entry stays resident for a mask-off
    // reader. With the mask off a multi-lane cohort is dense by construction,
    // and a one-lane admission that selects a dense row is forced dense by
    // the prefill stage ladder (`ArmReason::DenseCheckpoint`,
    // `serve/prefill.rs`) before the plan runs. The old cross-arm refusal hid
    // the C1 70k dense-probe checkpoint from every measured turn; this one
    // fires only while the cohort mask is on.
    if dense_reader && entry.arm == crate::prefix_cache::StateArm::Dense {
        return Err(Some("arm"));
    }
    // A pinned entry is normally a miss: its restore is still reading the same
    // source pages. A later request that continues the *same stored span* on a
    // pooled boot can read the prefix and own a disjoint suffix lease, so it is
    // handed the entry instead of paying a full prefill. The reader may be a
    // different conversation: the shared head is read-only, the pool never
    // grants its ids twice, and its next turn is a legitimate continuation of
    // those bytes. The state row and metadata stay put (`may_extend` is false
    // while the count is non-zero), so the first reader's later finalizer
    // cannot move the row this request named.
    if entry.in_use && !entry.may_share_reader() {
        return Err(Some("in_use"));
    }
    let stored = entry.stored_pages;
    let whole = if exact.unaligned() {
        // The row carries the partial tail page and the reader stages that
        // page from its own suffix lease (`compose_pool_window`), so a span
        // inside a page is as restorable as a whole-page one.
        page_tokens > 0
    } else if whole_prompt {
        page_tokens > 0 && len.is_multiple_of(page_tokens)
    } else {
        ember_core::stage::hit_is_whole(len as u64, prompt_len, page_tokens as u64, false)
    };
    // `stored == 0` is an entry whose span ends inside its first page: only an
    // unaligned pooled entry may be one, and its row carries that page.
    if !whole
        || (stored == 0 && !(exact.unaligned() && (entry.pooled() || entry.host_origin.is_some())))
        || stored > entry.page_count
    {
        return Err(Some("identity"));
    }
    Ok(len)
}

/// [`select_prefix`] with an optional candidate from the block index.
///
/// The candidate is only a fast path: it still runs the full PX1 key and
/// page-wholeness checks, and the scan continues so a longer resident span can
/// win. A rejected candidate leaves the scan's own refusal reason in place.
#[cfg(test)]
pub(crate) fn select_prefix_preferred(
    cached: &std::collections::VecDeque<CachedPrefix>,
    live: &PackageIdentity,
    prompt_len: usize,
    _budget: u32,
    page_tokens: usize,
    reader: crate::prefix_cache::ContinuationMode,
    preferred: Option<usize>,
) -> PrefixLookup {
    select_prefix_preferred_for(
        cached,
        live,
        prompt_len,
        _budget,
        page_tokens,
        reader,
        false,
        PrefixExact::Off,
        preferred,
    )
}

/// Chunked exact longest-common-prefix length over `u32` token slices.
#[inline]
fn common_prefix_u32(left: &[u32], right: &[u32]) -> usize {
    let limit = left.len().min(right.len());
    let mut offset = 0;
    while offset + 32 <= limit {
        if left[offset..offset + 32] != right[offset..offset + 32] {
            break;
        }
        offset += 32;
    }
    while offset < limit && left[offset] == right[offset] {
        offset += 1;
    }
    offset
}

/// Find the longest block-chain candidate directly over `cached` without
/// allocating a temporary [`crate::session_cache::SessionIndex`] `BTreeMap`.
///
/// Mirrors `SessionIndex::match_longest(live_chain, 0)` tie-breaking
/// (`(matched_blocks, entry.last_used, deque_index)`) while pruning entries in
/// O(1) via cumulative block digests. The returned index is only a fast-path
/// hint; `select_prefix_preferred_with_tokens` still runs the full PX1 key and
/// wholeness checks.
pub(crate) fn preferred_chain_match(
    cached: &std::collections::VecDeque<CachedPrefix>,
    live_chain: &crate::session_cache::BlockChain,
) -> Option<usize> {
    let live_blocks = live_chain.blocks();
    let cap = live_chain.max_hit_blocks();
    if live_blocks == 0 || cap == 0 {
        return None;
    }
    let block_tokens = live_chain.block_tokens();
    let domain = live_chain.domain();
    let live_hashes = live_chain.hashes();
    let mut best: Option<(usize, usize, u64, usize)> = None;
    for (idx, entry) in cached.iter().enumerate() {
        let Some(chain) = entry.chain.as_ref() else {
            continue;
        };
        if chain.block_tokens() != block_tokens || chain.domain() != domain {
            continue;
        }
        let max_possible = chain.blocks().min(cap);
        if max_possible == 0 {
            continue;
        }
        let entry_hashes = chain.hashes();
        if let Some((_, best_matched, best_used, best_idx)) = best {
            if max_possible < best_matched {
                continue;
            }
            let tie_wins = (entry.last_used, idx) > (best_used, best_idx);
            if max_possible == best_matched && !tie_wins {
                continue;
            }
            // Cumulative SHA-256 chain hashes: a mismatch at `probe` proves
            // `common_blocks <= probe` in a single 16-byte compare.
            let probe = if tie_wins {
                best_matched - 1
            } else {
                best_matched
            };
            if entry_hashes[probe] != live_hashes[probe] {
                continue;
            }
        }
        let matched = if entry_hashes[max_possible - 1] == live_hashes[max_possible - 1] {
            max_possible
        } else {
            // Binary-search the first differing cumulative step in O(log B).
            let mut lo = 0usize;
            let mut hi = max_possible - 1;
            while lo < hi {
                let mid = lo + ((hi - lo) >> 1);
                if entry_hashes[mid] == live_hashes[mid] {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            lo
        };
        if matched == 0 {
            continue;
        }
        let replace = best.is_none_or(|(_, best_matched, best_used, best_idx)| {
            (matched, entry.last_used, idx) > (best_matched, best_used, best_idx)
        });
        if replace {
            best = Some((idx, matched, entry.last_used, idx));
        }
    }
    best.map(|(idx, _, _, _)| idx)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_prefix_preferred_for(
    cached: &std::collections::VecDeque<CachedPrefix>,
    live: &PackageIdentity,
    prompt_len: usize,
    budget: u32,
    page_tokens: usize,
    reader: crate::prefix_cache::ContinuationMode,
    dense_reader: bool,
    exact: PrefixExact,
    preferred: Option<usize>,
) -> PrefixLookup {
    select_prefix_preferred_with_tokens(
        cached,
        live,
        live.prefix.tokens.as_slice(),
        prompt_len,
        budget,
        page_tokens,
        reader,
        dense_reader,
        exact,
        preferred,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn select_prefix_preferred_with_tokens(
    cached: &std::collections::VecDeque<CachedPrefix>,
    live_meta: &PackageIdentity,
    live_tokens: &[u32],
    prompt_len: usize,
    _budget: u32,
    page_tokens: usize,
    reader: crate::prefix_cache::ContinuationMode,
    dense_reader: bool,
    exact: PrefixExact,
    preferred: Option<usize>,
    live_chain: Option<&crate::session_cache::BlockChain>,
) -> PrefixLookup {
    let mut best: Option<(usize, usize)> = None;
    // A miss's reason must describe the entry the request actually continued,
    // not whichever unrelated deque tail was scanned last. Score every refusal
    // by the shared token prefix and, on a tie, by how specific the reason is.
    let mut refusal: Option<(usize, u8, &'static str)> = None;
    {
        let mut consider = |entry: &CachedPrefix, reason: &'static str| {
            let et = entry.key.prefix.tokens.as_slice();
            let rank = refusal_rank(reason);
            // Exact O(1) lower-bound filter: if `et` cannot reach `best_common`
            // (or strictly exceed it when `rank <= best_rank`), skip the prefix
            // scan completely without altering refusal tie-breaking.
            if let Some((best_common, best_rank, _)) = refusal {
                if rank <= best_rank {
                    if et.len() <= best_common
                        || live_tokens.len() <= best_common
                        || et[best_common] != live_tokens[best_common]
                    {
                        return;
                    }
                } else if et.len() < best_common
                    || live_tokens.len() < best_common
                    || (best_common > 0 && et[best_common - 1] != live_tokens[best_common - 1])
                {
                    return;
                }
            }
            let common = common_prefix_u32(et, live_tokens);
            if refusal
                .is_none_or(|(best_common, best_rank, _)| (common, rank) > (best_common, best_rank))
            {
                refusal = Some((common, rank, reason));
            }
        };
        if let Some(index) = preferred {
            if let Some(entry) = cached.get(index) {
                match prefix_eligible_with_tokens(
                    entry,
                    live_meta,
                    live_tokens,
                    prompt_len,
                    page_tokens,
                    reader,
                    dense_reader,
                    exact,
                ) {
                    Ok(len) => best = Some((index, len)),
                    Err(Some(reason)) => consider(entry, reason),
                    Err(None) => {}
                }
            }
        }
        for (index, entry) in cached.iter().enumerate() {
            if preferred == Some(index) {
                continue;
            }
            if let Some((_, longest)) = best {
                // Once an eligible hit is found, refusal tracking is unused
                // and only a strictly longer span can replace `best`.
                if entry.key.span() <= longest {
                    continue;
                }
                // Reject longer entries from unrelated conversations in O(1)
                // by their last whole-block hash before comparing tokens.
                if let (Some(lc), Some(ec)) = (live_chain, entry.chain.as_ref()) {
                    let blocks = ec.blocks();
                    if blocks > 0
                        && ec.block_tokens() == lc.block_tokens()
                        && ec.domain() == lc.domain()
                        && lc.hashes().get(blocks - 1) != ec.hashes().last()
                    {
                        continue;
                    }
                }
            }
            match prefix_eligible_with_tokens(
                entry,
                live_meta,
                live_tokens,
                prompt_len,
                page_tokens,
                reader,
                dense_reader,
                exact,
            ) {
                Ok(len) => {
                    // A tie keeps the preferred entry (checked above) or the
                    // first eligible entry, matching the pre-index scan.
                    if best.is_none_or(|(_, longest)| len > longest) {
                        best = Some((index, len));
                    }
                }
                Err(Some(reason)) => {
                    // A hit discards `refusal`, so skip the O(prefix_len)
                    // longest-common-prefix miss-reason scan once any eligible
                    // entry has been found.
                    if best.is_none() {
                        consider(entry, reason);
                    }
                }
                Err(None) => {}
            }
        }
    }
    match best {
        Some((index, _)) => PrefixLookup {
            index: Some(index),
            reason: "eligible",
        },
        None => PrefixLookup {
            index: None,
            reason: refusal.map_or("identity", |(_, _, reason)| reason),
        },
    }
}

/// How specific a refusal reason is when two entries share the same token
/// prefix length. A key-matched entry that failed page/wholeness or is pinned is
/// more useful than a generic `prefix` mismatch from an unrelated conversation.
///
/// `mode` ranks with `identity`: a continuation-mode miss is a key-matched entry
/// whose tokens this request does continue, so a generic entry must not out-rank
/// the reason that names it (the sound model emits `mode` as its own label,
/// `prefix_cache::Refusal::Mode`). `arm` ranks the same way and for the same
/// reason: a checkpoint the other arm staged is a key-matched entry this
/// request continues (`prefix_cache::Refusal::Arm`).
pub(crate) fn refusal_rank(reason: &str) -> u8 {
    match reason {
        "prefix" => 0,
        "identity" | "invalidated" | "mode" | "arm" => 3,
        "in_use" | "window_overlap" => 2,
        _ => 1,
    }
}

/// The span a completed request may store, or `None`.
///
/// Product gates, not heuristics: reuse off, any image and audio all leave no
/// entry; a prompt with no whole page leaves nothing a hit could consume. An
/// MTP lane is not gated here: its publisher-resume ladder snapshots the same
/// page boundary and the store reads that row. Kept pure so every gate is
/// executable without a device.
pub(crate) fn storable_span(
    prefix_cache: bool,
    has_images: bool,
    audio: bool,
    ids_len: usize,
    page_tokens: usize,
) -> Option<usize> {
    if !prefix_cache || has_images || audio {
        return None;
    }
    let page = page_tokens.max(1);
    let usable = ids_len.saturating_sub(1) / page * page;
    (usable > 0).then_some(usable)
}

/// The last whole-page prompt boundary a growable session may advertise.
///
/// A replay of this conversation reproduces the prompt up to, but not
/// including, the marker that opens the assistant turn: `replay_tokens` is the
/// number of leading tokens the renderer names as reproduced
/// (`ember_core::dsml::RenderedPrompt::replay_end`, carried through
/// tokenization). Two endings prove why the marker is outside it:
///
/// The **generated tokens are never a prefix**: the sampled stream began with
/// reasoning even when the next render jumps straight to the closed marker,
/// and a tool-call turn is re-rendered with a blank line before the call block.
///
/// Ember's checkpoint row is an exact endpoint (see
/// [`session_store_tokens`]), so the advertised span is the one the row holds;
/// there is no later truncation. Rounding `replay_tokens` down to a page keeps
/// the entry in the part every replay reproduces whatever marker or forced
/// prefix the next render chooses, and leaves a suffix for a retry of the same
/// prompt to hit (`hit_is_whole` requires `consumed < prompt_len`).
pub(crate) fn session_prompt_span(
    ids_len: usize,
    page_tokens: usize,
    replay_tokens: usize,
) -> usize {
    let page = page_tokens.max(1);
    // A span equal to the whole prompt leaves no token to decode from, so even
    // a literal completion (whose next request repeats every prompt token) must
    // stop one token short.
    let last = replay_tokens.min(ids_len.saturating_sub(1));
    last / page * page
}

/// The token span a growable session may store after one turn.
///
/// Only the prompt can be advertised. A checkpoint row is an **exact**
/// endpoint: it copies the request's state row at `boundary`, including the
/// partial tail page the package's restore reads. There
/// is no operation that rewinds a row captured at `S` to `P < S`, so a span
/// past the next prompt's guaranteed prefix cannot be made reusable by
/// truncating it later. The caller must therefore store the page boundary the
/// row really holds and no more.
///
/// `boundary` must be a whole page at or below `session_boundary` — the value
/// [`session_prompt_span`] derived from this request's rendered structure. A
/// later boundary is refused (`None`), never silently shortened: shortening
/// would advertise a span whose row holds a longer state, and the restore would
/// prefill tokens the state already consumed.
#[cfg(test)]
pub(crate) fn session_store_tokens(
    ids: &[u32],
    boundary: usize,
    session_boundary: usize,
    page_tokens: usize,
) -> Option<Vec<u32>> {
    session_store_tokens_at(
        ids,
        boundary,
        session_boundary,
        page_tokens,
        PrefixExact::Off,
    )
}

/// [`session_store_tokens`] with the boot's exact-prefix policy.
///
/// `exact` also accepts `boundary == ids.len()`: the ladder snapshotted the
/// prompt's own end (`mtp_store_boundary`), so the row holds exactly the whole
/// prompt and the span is token-exact. Under `--exact-continue` that end may
/// sit inside a page - the row carries the partial tail page - so the
/// page-multiple check is waived only for a prompt end the policy vouches
/// for. No generated token is ever part of it.
/// Span length version of [`session_store_tokens_at`] that avoids an
/// intermediate `Vec<u32>` copy when the caller only needs a borrowed slice
/// `&ids[..span]`.
pub(crate) fn session_store_span_at(
    ids_len: usize,
    boundary: usize,
    session_boundary: usize,
    page_tokens: usize,
    exact: PrefixExact,
) -> Option<usize> {
    let page = page_tokens.max(1);
    let prompt_end = exact != PrefixExact::Off && boundary == ids_len;
    // Only `--exact-continue` stores an unaligned span, and only at the end.
    let unaligned_end = exact.unaligned() && prompt_end;
    if boundary == 0
        || (boundary > session_boundary && !prompt_end)
        || (!boundary.is_multiple_of(page) && !unaligned_end)
        || (boundary >= ids_len && !prompt_end)
    {
        return None;
    }
    Some(boundary)
}

#[cfg(test)]
pub(crate) fn session_store_tokens_at(
    ids: &[u32],
    boundary: usize,
    session_boundary: usize,
    page_tokens: usize,
    exact: PrefixExact,
) -> Option<Vec<u32>> {
    session_store_span_at(ids.len(), boundary, session_boundary, page_tokens, exact)
        .map(|span| ids[..span].to_vec())
}

/// Whether `entry` is a copy of the conversation `key` continues.
///
/// Same domain (package, weights, tokenizer, geometry, render, images), and the
/// entry's whole stored token span is a prefix of the new span, no longer than
/// it. Such an entry must not stay resident beside the new one: one lineage
/// owns one copy.
pub(crate) fn same_session_lineage(
    entry: &CachedPrefix,
    key: &PackageIdentity,
    tokens: &[u32],
) -> bool {
    entry.key.span() <= tokens.len()
        && entry.key.same_domain(key)
        && crate::prefix_cache::fast_starts_with_u32(tokens, entry.key.prefix.tokens.as_slice())
}

/// Remove every superseded copy of a lineage before a new entry is inserted.
///
/// A pinned predecessor is refused: another request is reading its state and
/// its pages cannot be dropped, so the store is suppressed rather than leaving
/// two resident copies. Removed entries are returned to the caller, which drops
/// their leases only after the KV clear (if any) has run.
#[cfg(test)]
pub(crate) fn supersede_session_lineage(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    key: &PackageIdentity,
    tokens: &[u32],
) -> Result<Vec<CachedPrefix>, ()> {
    let positions = session_lineage_predecessors(cached, key, tokens)?;
    Ok(take_lineage_predecessors(cached, &positions))
}

/// The positions of every unpinned copy of the lineage `key` continues.
///
/// A pinned copy is a concurrent restore; the caller must refuse the store
/// rather than leave two resident copies or drop the source. Positions are in
/// ascending deque order, which is what makes
/// [`take_lineage_predecessors`]/[`restore_lineage_predecessors`] a reversible
/// pair.
pub(crate) fn session_lineage_predecessors(
    cached: &std::collections::VecDeque<CachedPrefix>,
    key: &PackageIdentity,
    tokens: &[u32],
) -> Result<Vec<usize>, ()> {
    if cached
        .iter()
        .any(|entry| same_session_lineage(entry, key, tokens) && entry.in_use)
    {
        return Err(());
    }
    Ok(cached
        .iter()
        .enumerate()
        .filter(|(_, entry)| same_session_lineage(entry, key, tokens))
        .map(|(index, _)| index)
        .collect())
}

pub(crate) fn take_lineage_predecessors(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    positions: &[usize],
) -> Vec<CachedPrefix> {
    let mut taken = Vec::with_capacity(positions.len());
    // Remove from the back so each earlier saved position still names the
    // entry it did when the list was built.
    for &position in positions.iter().rev() {
        if position < cached.len() {
            taken.push(cached.remove(position).expect("position is live"));
        }
    }
    taken.reverse();
    taken
}

/// Put a store's predecessors back exactly where they were. Used when the
/// insert that was meant to replace them is refused: the cache must not lose a
/// valid lineage entry just because the new one did not fit.
pub(crate) fn restore_lineage_predecessors(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    positions: &[usize],
    mut saved: Vec<CachedPrefix>,
) {
    for (position, entry) in positions.iter().copied().zip(saved.drain(..)) {
        cached.insert(position.min(cached.len()), entry);
    }
}

/// Conversation checkpoints retained per **branch** (the budget).
///
/// A branch is the path that starts at the first checkpoint after a shared
/// head: one session's turns. The head itself is shared and is not charged to
/// any branch, so two sessions that send the same system prefix do not evict
/// each other's turn boundaries. Sixteen covers the longest committed agent
/// session (`real-06-e`, 16 turns). A session that stores its own first-turn
/// boundary keeps sixteen checkpoints; one that also stores the shared head
/// first keeps that head plus fifteen turn checkpoints. A branch that fills
/// the budget keeps sixteen turn checkpoints under one shared head, so one
/// conversation owns at most 17 state rows. A row is the package's
/// continuation row (3,043,840 B on DSV41), so sixteen turn checkpoints are
/// 46.4 MiB, a full conversation is 49.3 MiB (51,745,280 B), and eight live
/// conversations can hold up to 395 MiB of the already-mapped 256-row ring; KV
/// pages are shared by the parent-linked chain, so a checkpoint adds no KV
/// bytes. A branch that grows past sixteen merges its oldest interior first,
/// preferring one outside [`CACHE_ACTIVE_WINDOW_MS`], and keeps its oldest
/// (branch-root) and newest boundaries.
pub(crate) const CHECKPOINTS_PER_CONVERSATION: usize = 16;

/// The root (head) slot of the chain `slot` belongs to.
///
/// Walks parent links, stopping at the first missing/head link, so a dropped
/// intermediate cannot make the walk loop (a child is only created under a
/// resident parent with a strictly shorter span).
pub(crate) fn chain_root(
    cached: &std::collections::VecDeque<CachedPrefix>,
    slot: i64,
) -> Option<i64> {
    chain_root_in(&slot_parents(cached), cached.len(), slot)
}

/// The resident entries that share `slot`'s head, as deque indices. A
/// non-chain entry is its own (one-member) chain.
pub(crate) fn chain_members(
    cached: &std::collections::VecDeque<CachedPrefix>,
    slot: i64,
) -> Vec<usize> {
    let parents = slot_parents(cached);
    let Some(root) = chain_root_in(&parents, cached.len(), slot) else {
        return Vec::new();
    };
    let children = children_by_parent(cached);
    let mut members = std::collections::HashSet::new();
    members.insert(root);
    let mut pending = vec![root];
    while let Some(slot) = pending.pop() {
        if let Some(kids) = children.get(&slot) {
            for &child in kids {
                if members.insert(child) {
                    pending.push(child);
                }
            }
        }
    }
    cached
        .iter()
        .enumerate()
        .filter(|(_, entry)| members.contains(&entry.slot))
        .map(|(index, _)| index)
        .collect()
}

/// The first checkpoint after the shared head on `slot`'s path, or `None` when
/// `slot` is itself a head (a head is shared and not charged to any branch) or
/// is not in a parent-linked chain.
///
/// One branch is one session's turns. A head may be adopted by any number of
/// sessions; each of its children starts its own branch, and the budget is
/// enforced over that child's subtree. A broken parent link ends the walk at
/// the highest reachable member, which is still a branch this cache can bill.
pub(crate) fn chain_branch_root(
    cached: &std::collections::VecDeque<CachedPrefix>,
    slot: i64,
) -> Option<i64> {
    let parents = slot_parents(cached);
    let mut current = slot;
    for _ in 0..cached.len().saturating_add(1) {
        match *parents.get(&current)? {
            None => return None,
            Some(parent) => match parents.get(&parent) {
                None => return Some(current),
                Some(None) => return Some(current),
                Some(Some(_)) => current = parent,
            },
        }
    }
    None
}

/// The resident entries in `branch`'s subtree, as deque indices: the branch
/// root and every descendant. The shared head above the root is not a member.
pub(crate) fn chain_branch_members(
    cached: &std::collections::VecDeque<CachedPrefix>,
    branch: i64,
) -> Vec<usize> {
    let children = children_by_parent(cached);
    let mut members = std::collections::HashSet::new();
    members.insert(branch);
    let mut pending = vec![branch];
    while let Some(slot) = pending.pop() {
        if let Some(kids) = children.get(&slot) {
            for &child in kids {
                if members.insert(child) {
                    pending.push(child);
                }
            }
        }
    }
    cached
        .iter()
        .enumerate()
        .filter(|(_, entry)| members.contains(&entry.slot))
        .map(|(index, _)| index)
        .collect()
}

/// The longest resident checkpoint this store continues: same lineage, a
/// strictly shorter span, and a pooled page list a child can share. A chain is
/// keyed by the boot's content/render domain, so a different model, render or
/// media identity never becomes a parent.
pub(crate) fn chain_parent_slot(
    cached: &std::collections::VecDeque<CachedPrefix>,
    key: &PackageIdentity,
    tokens: &[u32],
    arm: crate::prefix_cache::StateArm,
) -> Option<i64> {
    let max_span = tokens.len().min(key.span());
    let mut best: Option<(usize, u64, u64, i64)> = None;
    for entry in cached {
        if !entry.in_chain()
            || entry.poisoned
            // A leased entry is pooled even with no whole page (an exact
            // end inside page 0).
            || entry.lease.is_none()
            // A speculative row may only continue a speculative row: the
            // row it stages is the speculative prefill's block base, and a
            // dense row's draft regions were never written. A dense store
            // may continue either arm: a dense reader consumes only the
            // ordinary-execution bytes, which both rows hold.
            || (arm != crate::prefix_cache::StateArm::Dense
                && entry.arm != crate::prefix_cache::StateArm::Speculative)
        {
            continue;
        }
        let span = entry.key.span();
        if span >= max_span {
            continue;
        }
        let rank = (span, entry.last_used, entry.seq);
        if best.is_some_and(|(b_span, b_used, b_seq, _)| rank <= (b_span, b_used, b_seq)) {
            continue;
        }
        if same_session_lineage(entry, key, tokens) {
            best = Some((span, entry.last_used, entry.seq, entry.slot));
        }
    }
    best.map(|(_, _, _, slot)| slot)
}

/// The slots of every resident entry this store must not retire: the parent it
/// is about to attach to and that parent's ancestors (the head last). Dropping
/// any of them would free pages the new child names.
fn chain_ancestors(cached: &std::collections::VecDeque<CachedPrefix>, parent: i64) -> Vec<i64> {
    let parents = slot_parents(cached);
    let mut protected = vec![parent];
    let mut current = parents.get(&parent).copied().flatten();
    while let Some(slot) = current {
        protected.push(slot);
        current = parents.get(&slot).copied().flatten();
    }
    protected
}

/// Merge the oldest mergeable interior checkpoint of `branch` into its only
/// child. The child already names the interior's pages (its composed list
/// includes every ancestor), so the merge only moves ownership: the child's
/// lease absorbs the interior's lease and the interior's row is released.
///
/// A checkpoint outside [`CACHE_ACTIVE_WINDOW_MS`] is merged before one a
/// conversation touched recently, so the budget's merge cannot take a
/// just-used turn's boundary while an older branch exists. The shared head is
/// not a branch member and is never a victim; the branch root is protected by
/// the caller so a replay of the first turn still finds it.
///
/// A pinned interior and an interior with two children are left alone: the
/// first is being read now, the second is the join point of two forks.
/// Merge the interior at deque index `index` into its sole child at
/// `child_index`, moving ownership and releasing the interior row.
fn merge_interior_indices(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    index: usize,
    child_index: usize,
    released: &mut Vec<CachedPrefix>,
) -> bool {
    if index == child_index || index >= cached.len() || child_index >= cached.len() {
        return false;
    }
    let parent = cached[index].parent_slot();
    let Some(mut lease) = cached[index].lease.take() else {
        return false;
    };
    let Some(child_lease) = cached[child_index].lease.as_mut() else {
        cached[index].lease = Some(lease);
        return false;
    };
    if child_lease.append(&mut lease).is_err() {
        cached[index].lease = Some(lease);
        return false;
    }
    // The merged child is exact: a ring or budget merge never takes an
    // interior whose only child is a reply, the fold of a continued reply
    // merges the reply into an exact child, and the takeover
    // (`take_over_continued_reply`) makes the reply child itself the exact
    // boundary. It keeps its own store stamps: the merge moves the interior's
    // ownership into a row the child already held.
    let child_link = cached[child_index].link;
    let (stored_alloc, stored_turns, had_child, shared_or_forked) =
        child_link.map_or((0, 0, false, false), |link| {
            (
                link.stored_alloc,
                link.stored_turns,
                link.had_child,
                link.shared_or_forked,
            )
        });
    cached[child_index].link = Some(ChainLink {
        parent,
        reply: false,
        stored_alloc,
        stored_turns,
        had_child,
        shared_or_forked,
    });
    let removed = cached.remove(index).expect("the interior index is live");
    released.push(removed);
    true
}

/// Merge the checkpoint at `slot` into its only child. The child already names
/// every page the interior does (its composed list includes all ancestors), so
/// the merge moves only ownership: the child's lease absorbs the interior's
/// lease, the child is re-linked to the interior's parent, and the interior's
/// row is released. Returns false when the slots no longer agree.
pub(crate) fn merge_interior_slot(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    slot: i64,
    released: &mut Vec<CachedPrefix>,
) -> bool {
    let mut index: Option<usize> = None;
    let mut child_index: Option<usize> = None;
    let mut child_count = 0usize;
    for (at, entry) in cached.iter().enumerate() {
        if index.is_none() && entry.slot == slot {
            index = Some(at);
        }
        if entry.parent_slot() == Some(slot) {
            child_count += 1;
            if child_count == 1 {
                child_index = Some(at);
            } else {
                return false;
            }
        }
    }
    let (Some(index), Some(child_index)) = (index, child_index) else {
        return false;
    };
    merge_interior_indices(cached, index, child_index, released)
}

/// Reclaim one row of a full snapshot ring without losing any session's
/// longest prefix: merge the least recently used mergeable interior checkpoint
/// (a turn boundary that is not a leaf, a head or a branch root) into its only
/// child. The merge frees the interior's snapshot row while every leaf keeps
/// its own row and every page. The ordering is the cache's logical recency
/// (`last_used`, then `seq`), the same key the leaf fallback uses; a wall-clock
/// active window would need the clock this allocator does not hold.
///
/// The branch root is the first checkpoint after a shared head; a ladder's
/// warm pass replays the session's first turns, so it is protected even though
/// merging it would also be safe for the pages. An interior with two children
/// is a fork and stays. Returns whether a row was released.
pub(crate) fn reclaim_interior_row(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    slot_lo: i64,
    slot_hi: i64,
    reserved: &std::collections::BTreeSet<i64>,
    usable: &mut impl FnMut(i64) -> bool,
    released: &mut Vec<CachedPrefix>,
) -> bool {
    let mut slot_meta: std::collections::HashMap<i64, (Option<i64>, bool)> =
        std::collections::HashMap::with_capacity(cached.len());
    let mut children: std::collections::HashMap<i64, ChildIndices> =
        std::collections::HashMap::with_capacity(cached.len());
    for (index, entry) in cached.iter().enumerate() {
        let is_reply = entry.is_reply();
        slot_meta
            .entry(entry.slot)
            .and_modify(|(_, reply)| *reply |= is_reply)
            .or_insert_with(|| (entry.parent_slot(), is_reply));
        if let Some(parent) = entry.parent_slot() {
            children
                .entry(parent)
                .and_modify(|kids| kids.push(index))
                .or_insert(ChildIndices::One(index));
        }
    }
    let mut best: Option<(u64, u64, usize, usize)> = None;
    for (index, entry) in cached.iter().enumerate() {
        if entry.in_use
            || entry.is_head()
            || entry.lease.is_none()
            || entry.poisoned
            || entry.row_reuse_inflight
            || entry.slot < slot_lo
            || entry.slot > slot_hi
        {
            continue;
        }
        let Some(child_index) = children.get(&entry.slot).and_then(ChildIndices::single) else {
            continue;
        };
        let child_slot = cached[child_index].slot;
        if slot_meta
            .get(&child_slot)
            .is_some_and(|&(_, is_reply)| is_reply)
        {
            continue;
        }
        // A branch root's parent is a head; the ladder replays the first turn.
        if slot_meta
            .get(&entry.slot)
            .and_then(|&(parent, _)| parent)
            .is_some_and(|parent| {
                slot_meta
                    .get(&parent)
                    .and_then(|&(grandparent, _)| grandparent)
                    .is_none()
            })
        {
            continue;
        }
        if reserved.contains(&entry.slot) || !usable(entry.slot) {
            continue;
        }
        if best.is_some_and(|(used, seq, _, _)| (entry.last_used, entry.seq) >= (used, seq)) {
            continue;
        }
        best = Some((entry.last_used, entry.seq, index, child_index));
    }
    let Some((_, _, index, child_index)) = best else {
        return false;
    };
    merge_interior_indices(cached, index, child_index, released)
}

/// Enforce the per-branch checkpoint budget for the newly stored `slot`,
/// building the parent/child graph once per retirement instead of repeating
/// full-store `HashMap` allocations across `chain_branch_root`,
/// `chain_branch_members`, `reply_leaf_victim`, `merge_oldest_interior`, and
/// `merge_interior_slot`.
#[allow(clippy::too_many_arguments)]
fn enforce_branch_budget(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    slot: i64,
    limit: usize,
    now_ms: u64,
    released: &mut Vec<CachedPrefix>,
    hook: &mut ServingPrefixHook,
) {
    loop {
        let mut slot_to_idx: std::collections::HashMap<i64, usize> =
            std::collections::HashMap::with_capacity(cached.len());
        let mut reply_slots: std::collections::HashSet<i64> = std::collections::HashSet::new();
        let mut children: std::collections::HashMap<i64, ChildIndices> =
            std::collections::HashMap::with_capacity(cached.len());
        for (index, entry) in cached.iter().enumerate() {
            slot_to_idx.entry(entry.slot).or_insert(index);
            if entry.is_reply() {
                reply_slots.insert(entry.slot);
            }
            if let Some(parent) = entry.parent_slot() {
                children
                    .entry(parent)
                    .and_modify(|kids| kids.push(index))
                    .or_insert(ChildIndices::One(index));
            }
        }
        // Locate the branch root (first checkpoint below the shared head).
        let mut current = slot;
        let mut branch: Option<i64> = None;
        for _ in 0..cached.len().saturating_add(1) {
            let Some(&cur_idx) = slot_to_idx.get(&current) else {
                break;
            };
            match cached[cur_idx].parent_slot() {
                None => break,
                Some(parent) => {
                    let parent_has_parent = slot_to_idx
                        .get(&parent)
                        .and_then(|&p_idx| cached[p_idx].parent_slot())
                        .is_some();
                    if !parent_has_parent {
                        branch = Some(current);
                        break;
                    }
                    current = parent;
                }
            }
        }
        let Some(branch) = branch else {
            return;
        };
        let Some(&branch_idx) = slot_to_idx.get(&branch) else {
            return;
        };
        // Collect this branch's subtree indices in O(branch_size) and sort into
        // deque order so tie-breaking matches `chain_branch_members`.
        let mut seen_slots = std::collections::HashSet::new();
        seen_slots.insert(branch);
        let mut members = vec![branch_idx];
        let mut pending = vec![branch];
        while let Some(member_slot) = pending.pop() {
            if let Some(kids) = children.get(&member_slot) {
                kids.for_each(|child_idx| {
                    let child_slot = cached[child_idx].slot;
                    if seen_slots.insert(child_slot) {
                        members.push(child_idx);
                        pending.push(child_slot);
                    }
                });
            }
        }
        if members.len() <= limit {
            return;
        }
        members.sort_unstable();
        let protect = [branch, slot];

        // 1. Reply leaf first.
        let reply_victim = members
            .iter()
            .copied()
            .filter(|&index| {
                let entry = &cached[index];
                entry.is_reply()
                    && !entry.in_use
                    && !protect.contains(&entry.slot)
                    && !children.contains_key(&entry.slot)
            })
            .min_by_key(|&index| {
                (
                    cached[index].last_used,
                    cached[index].seq,
                    cached[index].slot,
                )
            });
        let retired = if let Some(index) = reply_victim {
            released.push(cached.remove(index).expect("the reply index is live"));
            true
        } else {
            // 2. Oldest mergeable interior checkpoint.
            let mut best_interior: Option<(bool, u64, u64, usize, usize)> = None;
            for &index in &members {
                let entry = &cached[index];
                if entry.in_use
                    || entry.is_head()
                    || entry.lease.is_none()
                    || protect.contains(&entry.slot)
                {
                    continue;
                }
                let Some(child_idx) = children.get(&entry.slot).and_then(ChildIndices::single)
                else {
                    continue;
                };
                if reply_slots.contains(&cached[child_idx].slot) {
                    continue;
                }
                let key = (
                    cache_entry_active(entry, now_ms),
                    entry.last_used,
                    entry.seq,
                );
                if best_interior.is_none_or(|cur| key < (cur.0, cur.1, cur.2)) {
                    best_interior = Some((key.0, key.1, key.2, index, child_idx));
                }
            }
            if let Some((_, _, _, index, child_idx)) = best_interior {
                merge_interior_indices(cached, index, child_idx, released)
            } else {
                // 3. Oldest unpinned, unprotected leaf.
                let leaf_victim = members
                    .iter()
                    .copied()
                    .filter(|&index| {
                        let entry = &cached[index];
                        !entry.in_use
                            && !entry.is_head()
                            && !protect.contains(&entry.slot)
                            && !children.contains_key(&entry.slot)
                    })
                    .min_by_key(|&index| {
                        (
                            cache_entry_active(&cached[index], now_ms),
                            cached[index].last_used,
                            cached[index].seq,
                            cached[index].slot,
                        )
                    });
                if let Some(index) = leaf_victim {
                    released.push(cached.remove(index).expect("the leaf index is live"));
                    true
                } else {
                    false
                }
            }
        };
        if !retired {
            return;
        }
        if released.last().is_some_and(CachedPrefix::is_reply) {
            hook.reply_evicted("budget");
        }
        hook.evicted();
        // One retirement shrinks the branch by exactly one entry; when that
        // satisfies `limit` (the steady-state single-turn store), exit without
        // rebuilding the store index.
        if members.len() - 1 <= limit {
            return;
        }
    }
}

/// Store one checkpoint as a head or as a child of `parent_slot`.
///
/// This is the parent-linked chain's only insert path. It differs from
/// [`insert_prefix_releasing`] in ownership: a child keeps **only the tail
/// lease since its parent** (`page_ids[parent_pages..]`) and names the parent's
/// pages in `pages`, so a conversation's KV bytes are stored once. The child
/// adopts the parent's ownership tag, because one restore tag-checks the whole
/// advertised span with one epoch. A head keeps the first `page_ids` pages and
/// its own fresh tag.
///
/// What it refuses, always before a page moves:
/// * a parent that is missing/poisoned, not pooled, or whose tokens are not an
///   exact prefix of this span;
/// * a `page_ids` list that is not the parent's pages followed by this turn's
///   tail ids (the composed span must be exactly what a restore stages);
/// * a lease shorter than the tail, or one whose ids are not those tail ids;
/// * a page capacity that even retiring leaves cannot meet.
///
/// `lease_offset` is the position of the child's tail inside the request's
/// lease: `0` for a hit (the request's lease starts at the parent's span) and
/// `parent_pages` for a full prefill (the lease starts at token zero, so the
/// parent's share of it is a duplicate that returns to the pool). The ids
/// before the tail are freed by this call; the ids after `new_pages` stay with
/// the request.
///
/// `now_ms` stamps the new checkpoint and orders the capacity and budget
/// victims: a checkpoint outside [`CACHE_ACTIVE_WINDOW_MS`] is taken before a
/// recently used one.
/// [`insert_checkpoint_releasing_with_victims`] with the policy victims folded
/// back into `released`, the signature the CPU fixtures use.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn insert_checkpoint_releasing(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    page_tokens: usize,
    capacity_pages: Option<u64>,
    now_ms: u64,
    key: PackageIdentity,
    slot: i64,
    parent_slot: Option<i64>,
    page_base: i64,
    page_ids: Vec<i32>,
    lease: Option<&mut ember_core::PageLease>,
    lease_offset: usize,
    page_count: usize,
    arm: crate::prefix_cache::StateArm,
    budget: usize,
    next_seq: &mut u64,
    hook: &mut ServingPrefixHook,
    released: &mut Vec<CachedPrefix>,
) -> StoreOutcome {
    let mut victims = Vec::new();
    let outcome = insert_checkpoint_releasing_with_victims(
        cached,
        page_tokens,
        capacity_pages,
        now_ms,
        key,
        slot,
        parent_slot,
        page_base,
        page_ids,
        lease,
        lease_offset,
        page_count,
        arm,
        budget,
        next_seq,
        hook,
        released,
        &mut victims,
    );
    released.extend(victims);
    outcome
}

/// Build the stored [`crate::session_cache::BlockChain`] for `key`, reusing a
/// verified prebuilt chain or extending a verified parent prefix chain instead
/// of re-hashing every whole block from block 0 through SHA-256.
fn build_or_extend_chain(
    page: usize,
    key: &PackageIdentity,
    parent: Option<(&[u32], &crate::session_cache::BlockChain)>,
    prebuilt: Option<std::sync::Arc<crate::session_cache::BlockChain>>,
) -> std::sync::Arc<crate::session_cache::BlockChain> {
    let page = page.max(1);
    let digest = key.domain_digest();
    let tokens = key.prefix.tokens.as_slice();
    if let Some(chain) = prebuilt {
        if chain.block_tokens() == page
            && chain.domain() == digest
            && chain.tokens() == tokens.len()
        {
            return chain;
        }
    }
    if let Some((parent_tokens, parent_chain)) = parent {
        let covered = parent_chain.covered_tokens();
        if parent_chain.block_tokens() == page
            && parent_chain.domain() == digest
            && covered <= parent_tokens.len()
            && covered <= tokens.len()
            && crate::prefix_cache::fast_slice_eq_u32(&parent_tokens[..covered], &tokens[..covered])
        {
            if let Some(extended) = parent_chain.extend(tokens) {
                return std::sync::Arc::new(extended);
            }
        }
    }
    std::sync::Arc::new(crate::session_cache::BlockChain::new(page, digest, tokens))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn insert_checkpoint_releasing_with_victims(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    page_tokens: usize,
    capacity_pages: Option<u64>,
    now_ms: u64,
    key: PackageIdentity,
    slot: i64,
    parent_slot: Option<i64>,
    page_base: i64,
    page_ids: Vec<i32>,
    lease: Option<&mut ember_core::PageLease>,
    lease_offset: usize,
    page_count: usize,
    arm: crate::prefix_cache::StateArm,
    budget: usize,
    next_seq: &mut u64,
    hook: &mut ServingPrefixHook,
    released: &mut Vec<CachedPrefix>,
    victims: &mut Vec<CachedPrefix>,
) -> StoreOutcome {
    insert_checkpoint_releasing_with_victims_and_chain(
        cached,
        page_tokens,
        capacity_pages,
        now_ms,
        key,
        slot,
        parent_slot,
        page_base,
        page_ids,
        lease,
        lease_offset,
        page_count,
        arm,
        budget,
        next_seq,
        hook,
        released,
        victims,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn insert_checkpoint_releasing_with_victims_and_chain(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    page_tokens: usize,
    capacity_pages: Option<u64>,
    now_ms: u64,
    key: PackageIdentity,
    slot: i64,
    parent_slot: Option<i64>,
    page_base: i64,
    page_ids: Vec<i32>,
    lease: Option<&mut ember_core::PageLease>,
    lease_offset: usize,
    page_count: usize,
    arm: crate::prefix_cache::StateArm,
    budget: usize,
    next_seq: &mut u64,
    hook: &mut ServingPrefixHook,
    released: &mut Vec<CachedPrefix>,
    victims: &mut Vec<CachedPrefix>,
    prebuilt_chain: Option<std::sync::Arc<crate::session_cache::BlockChain>>,
) -> StoreOutcome {
    let span = key.span();
    let page = page_tokens.max(1);
    if span == 0 {
        return StoreOutcome::EmptySpan;
    }
    // The entry owns the whole pages of its span, `floor(span / page)`. An
    // exact-end checkpoint (`--exact-continue`) may end inside a page: the
    // snapshot row carries the partial tail page and the reader stages that
    // page from its own lease, so `page_ids` names exactly the whole pages and
    // the lane's partial page returns to the pool with the request. Page-
    // aligned callers keep the old arithmetic unchanged.
    let new_pages = span / page;
    if page_ids.len() != new_pages {
        return StoreOutcome::Rejected(crate::prefix_cache::CacheError::ChainLink);
    }
    // A row this store's snapshot just overwrote cannot stay advertised; its
    // children cannot outlive their parent's page list either, so a same-slot
    // owner is dropped with its descendants (allocation avoids live entries,
    // so this is the defensive path). A live reader anywhere in that subtree
    // still refuses: its restore or decode may read the pages. Done first so
    // index arithmetic below sees the post-replacement deque.
    if cached.iter().any(|entry| entry.slot == slot) {
        if slots_with_live_subtree(cached).contains(&slot) {
            return StoreOutcome::Rejected(crate::prefix_cache::CacheError::PinDuringEviction {
                slot,
            });
        }
        let replaced = take_with_descendants(cached, |entry| entry.slot == slot);
        if !replaced.is_empty() {
            hook.invalidated(replaced.len() as u64);
            released.extend(replaced);
        }
    }
    let parent = parent_slot.and_then(|wanted| {
        cached
            .iter()
            .position(|entry| entry.slot == wanted && !entry.poisoned)
    });
    if parent_slot.is_some() && parent.is_none() {
        return StoreOutcome::Rejected(crate::prefix_cache::CacheError::ChainLink);
    }
    let parent_pages = parent.map_or(0, |index| cached[index].stored_pages);
    let parent_span = parent.map_or(0, |index| cached[index].key.span());
    if let Some(index) = parent {
        let entry = &cached[index];
        // A leased parent may own no whole page: an exact end inside page 0
        // (`--exact-continue`), whose row carries that page.
        if entry.lease.is_none()
            || !entry.in_chain()
            || parent_span >= span
            || key.prefix.tokens[..parent_span] != entry.key.prefix.tokens[..]
            // A hit stages the parent's own ids followed by its suffix
            // (`compose_pool_window`), so the shared half must be identical. A
            // full prefill staged the whole prompt itself: its first pages are
            // duplicates of the parent's bytes and return to the pool, so only
            // the tail position has to agree (`lease_offset == parent_pages`).
            || (lease_offset == 0 && page_ids[..parent_pages] != entry.pages[..])
            || (lease_offset != 0 && lease_offset != parent_pages)
        {
            return StoreOutcome::Rejected(crate::prefix_cache::CacheError::ChainLink);
        }
    } else if lease_offset != 0 {
        return StoreOutcome::Rejected(crate::prefix_cache::CacheError::ChainLink);
    }
    // A speculative row extends a speculative row: the admission would have
    // forced a dense parent's reader dense (`ArmReason::DenseCheckpoint`), so
    // this combination means a store bypassed the arm chooser.
    debug_assert!(
        arm != crate::prefix_cache::StateArm::Speculative
            || parent.is_none_or(|index| cached[index].arm != crate::prefix_cache::StateArm::Dense),
        "a speculative checkpoint cannot descend from a dense row"
    );
    let owned_pages = new_pages - parent_pages;
    // An aligned child always owns at least one page past its parent. An
    // exact-end child (`--exact-continue`) whose turn stayed inside the
    // parent's partial page owns none: its new tokens live in its row's tail
    // page, which every reader stages from its own lease. It still holds an
    // (empty) tail lease, so it can be a parent and merges like any interior.
    if owned_pages == 0 && span.is_multiple_of(page) {
        return StoreOutcome::Rejected(crate::prefix_cache::CacheError::ChainLink);
    }
    // The request's lease is validated before the first capacity removal: a
    // refused store must not have shrunk the cache for a request that then
    // falls back to a full prefill. The split itself stays below, so a refusal
    // leaves the caller's lease untouched.
    if let Some(request) = lease.as_deref() {
        let wanted = lease_offset.saturating_add(owned_pages);
        if request.len() < wanted
            || request.pages()[lease_offset..wanted]
                .iter()
                .zip(page_ids[parent_pages..].iter())
                .any(|(id, page)| *id != u64::from(*page as u32))
        {
            return StoreOutcome::Rejected(crate::prefix_cache::CacheError::LeaseMismatch {
                pages: owned_pages,
            });
        }
    }
    // Page capacity: the new child owns only its tail. Victims are leaves, so
    // no surviving checkpoint loses an ancestor's pages. Admission is decided
    // before the first removal, so a refused store never shrinks the cache.
    if let Some(capacity) = capacity_pages {
        if owned_pages as u64 > capacity {
            return StoreOutcome::Rejected(crate::prefix_cache::CacheError::EntryTooLarge {
                pages: owned_pages as u64,
                capacity_pages: capacity,
            });
        }
        let resident: u64 = cached.iter().map(|entry| entry.pages(page)).sum();
        let mut projected = resident.saturating_add(owned_pages as u64);
        let mut victim_slots: Vec<i64> = Vec::new();
        if projected > capacity {
            // Capacity victims must not be an ancestor of this checkpoint: its
            // advertised span names their pages. Only compute the ancestor set
            // when capacity pressure actually requires eviction.
            let protect = match parent {
                Some(index) => chain_ancestors(cached, cached[index].slot),
                None => Vec::new(),
            };
            // An entry outside the active window is taken before any active
            // one; within each class the deterministic LRU key orders the
            // leaves. A short list is the typed pinned-capacity refusal.
            let children = slots_with_children(cached);
            let mut candidates: Vec<(bool, bool, u64, u64, i64, u64)> = cached
                .iter()
                .filter(|entry| {
                    !entry.in_use
                        && !children.contains(&entry.slot)
                        && !protect.contains(&entry.slot)
                })
                .map(|entry| {
                    (
                        !entry.is_reply(),
                        cache_entry_active(entry, now_ms),
                        entry.last_used,
                        entry.seq,
                        entry.slot,
                        entry.pages(page),
                    )
                })
                .collect();
            candidates.sort_by_key(|(exact, active, last_used, seq, slot, _)| {
                (*exact, *active, *last_used, *seq, *slot)
            });
            victim_slots.clear();
            for (_, _, _, _, slot, pages) in candidates {
                if projected <= capacity {
                    break;
                }
                projected = projected.saturating_sub(pages);
                victim_slots.push(slot);
            }
            if projected > capacity {
                return StoreOutcome::Rejected(
                    crate::prefix_cache::CacheError::PinDuringEviction { slot },
                );
            }
        }
        if victim_slots.len() <= 1 {
            for victim in victim_slots {
                if let Some(index) = cached.iter().position(|entry| entry.slot == victim) {
                    let removed = cached.remove(index).expect("the leaf index is live");
                    if removed.is_reply() {
                        hook.reply_evicted("capacity");
                    }
                    victims.push(removed);
                    hook.evicted();
                }
            }
        } else {
            let mut order: std::collections::HashMap<i64, usize> =
                std::collections::HashMap::with_capacity(victim_slots.len());
            for (pos, &victim) in victim_slots.iter().enumerate() {
                order.entry(victim).or_insert(pos);
            }
            let mut extracted: Vec<Option<CachedPrefix>> =
                (0..victim_slots.len()).map(|_| None).collect();
            let old = std::mem::take(cached);
            cached.reserve(old.len().saturating_sub(victim_slots.len()));
            for entry in old {
                if let Some(&pos) = order.get(&entry.slot) {
                    if extracted[pos].is_none() {
                        extracted[pos] = Some(entry);
                        continue;
                    }
                }
                cached.push_back(entry);
            }
            for removed in extracted.into_iter().flatten() {
                if removed.is_reply() {
                    hook.reply_evicted("capacity");
                }
                victims.push(removed);
                hook.evicted();
            }
        }
    }
    // Capacity removal shifts deque indices, so resolve the parent again by
    // slot (the protected set kept it resident).
    let parent = parent_slot.and_then(|wanted| {
        cached
            .iter()
            .position(|entry| entry.slot == wanted && !entry.poisoned)
    });
    if parent_slot.is_some() && parent.is_none() {
        return StoreOutcome::Rejected(crate::prefix_cache::CacheError::ChainLink);
    }
    // Split the request's lease after every fallible check: the ids before the
    // tail are the parent's duplicate share of a full prefill and return to the
    // pool; the tail becomes this checkpoint's ownership. The ids after
    // `new_pages` stay with the request.
    let mut owned = match lease {
        Some(lease) => {
            let prefix_share = match lease.split_prefix(lease_offset) {
                Ok(share) => share,
                Err(_) => {
                    return StoreOutcome::Rejected(
                        crate::prefix_cache::CacheError::LeaseTooShort {
                            wanted: lease_offset,
                            got: lease.len(),
                        },
                    );
                }
            };
            let mut tail = match lease.split_prefix(owned_pages) {
                Ok(tail) => tail,
                Err(_) => {
                    return StoreOutcome::Rejected(
                        crate::prefix_cache::CacheError::LeaseTooShort {
                            wanted: owned_pages,
                            got: lease.len(),
                        },
                    );
                }
            };
            drop(prefix_share);
            if let Some(index) = parent {
                if let Some(parent_lease) = cached[index].lease.as_ref() {
                    if tail.adopt_tag(parent_lease.tag()).is_err() {
                        return StoreOutcome::Rejected(crate::prefix_cache::CacheError::ChainLink);
                    }
                }
            }
            Some(tail)
        }
        None => {
            if parent.is_some() {
                return StoreOutcome::Rejected(crate::prefix_cache::CacheError::ChainLink);
            }
            None
        }
    };
    // Every page of the advertised span: the parent's whole list (which already
    // carries every ancestor) followed by this turn's tail.
    let composed_pages = if parent_pages == 0 {
        page_ids
    } else {
        let mut composed = cached[parent.expect("parent pages imply a parent")]
            .pages
            .clone();
        composed.extend_from_slice(&page_ids[parent_pages..]);
        composed
    };
    // The row-account stamps (`stored_alloc`/`stored_turns`) are the store
    // caller's: it owns the boot's ring-allocation and finished-turn clocks.
    let link = Some(ChainLink {
        parent: parent.map(|index| cached[index].slot),
        reply: false,
        stored_alloc: 0,
        stored_turns: 0,
        had_child: false,
        shared_or_forked: false,
    });
    // A reply leaf a later turn continues is an ordinary turn boundary now;
    // the caller folds it into this child once the hit's pin is returned
    // (`fold_continued_reply`), so it does not count against the budget.
    let continued_reply = parent.is_some_and(|index| cached[index].is_reply());
    if let Some(link) = parent.and_then(|index| cached[index].link.as_mut()) {
        link.reply = false;
        if link.had_child {
            link.shared_or_forked = true;
        } else {
            link.had_child = true;
        }
    }
    *next_seq += 1;
    let seq = *next_seq;
    let parent_prefix = parent.and_then(|index| {
        let entry = &cached[index];
        entry
            .chain
            .as_deref()
            .map(|chain| (entry.key.prefix.tokens.as_slice(), chain))
    });
    let chain = build_or_extend_chain(page, &key, parent_prefix, prebuilt_chain);
    cached.push_front(CachedPrefix {
        key,
        slot,
        page_base,
        pages: composed_pages,
        lease: owned.take(),
        stored_pages: new_pages,
        page_count,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: None,
        writer: None,
        seq,
        last_used: seq,
        last_active_ms: now_ms,
        arm,
        chain: Some(chain),
        link,
    });
    // Per-branch budget: a new child makes this conversation's branch longer
    // than the budget, so retire its oldest mergeable interior (or leaf) after
    // the new one is resident. The shared head is not a member, and the branch
    // root and this new tail are protected; a sibling branch is never a
    // candidate. A head (`parent.is_none()`) is never in a branch.
    if parent.is_some() {
        enforce_branch_budget(
            cached,
            slot,
            budget + usize::from(continued_reply),
            now_ms,
            released,
            hook,
        );
    }
    StoreOutcome::Stored
}

/// Remove every entry whose slot `select` matches, plus every descendant of a
/// matched entry. A chain child cannot outlive its parent's page list, so any
/// path that drops a checkpoint must take its subtree with it.
pub(crate) fn take_with_descendants(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    mut select: impl FnMut(&CachedPrefix) -> bool,
) -> Vec<CachedPrefix> {
    let len = cached.len();
    if len == 0 {
        return Vec::new();
    }
    let mut seeds: Vec<usize> = Vec::new();
    for (index, entry) in cached.iter().enumerate() {
        if select(entry) {
            seeds.push(index);
        }
    }
    if seeds.is_empty() {
        return Vec::new();
    }
    // Common single-leaf fast path: avoid allocating any graph maps or moving
    // the rest of the deque when the sole matched entry has no resident child.
    if seeds.len() == 1 {
        let idx = seeds[0];
        let matched_slot = cached[idx].slot;
        if !cached
            .iter()
            .any(|entry| entry.parent_slot() == Some(matched_slot))
        {
            return vec![cached.remove(idx).expect("seed index is live")];
        }
    }
    let mut children: std::collections::HashMap<i64, ChildIndices> =
        std::collections::HashMap::with_capacity(len);
    for (index, entry) in cached.iter().enumerate() {
        if let Some(parent) = entry.parent_slot() {
            children
                .entry(parent)
                .and_modify(|kids| kids.push(index))
                .or_insert(ChildIndices::One(index));
        }
    }
    // 0-1 BFS computes the exact removal pass of every dropped entry in O(C):
    // a descendant appearing after its parent in deque order (`child > parent`)
    // drops in the same pass (weight 0), while one preceding its parent
    // (`child < parent`) drops in the next pass (weight 1). Sorting dropped
    // entries by `(pass, index)` reproduces the multi-pass removal order
    // identically in a single deque partition.
    let mut best_pass = vec![u32::MAX; len];
    let mut queue: std::collections::VecDeque<(u32, usize)> =
        std::collections::VecDeque::with_capacity(seeds.len());
    for idx in seeds {
        best_pass[idx] = 0;
        queue.push_back((0, idx));
    }
    let mut removed_count = 0usize;
    while let Some((pass, idx)) = queue.pop_front() {
        if pass > best_pass[idx] {
            continue;
        }
        removed_count += 1;
        if let Some(kids) = children.get(&cached[idx].slot) {
            kids.for_each(|child_idx| {
                let next_pass = if child_idx > idx { pass } else { pass + 1 };
                if next_pass < best_pass[child_idx] {
                    best_pass[child_idx] = next_pass;
                    if next_pass == pass {
                        queue.push_front((next_pass, child_idx));
                    } else {
                        queue.push_back((next_pass, child_idx));
                    }
                }
            });
        }
    }
    let old = std::mem::take(cached);
    cached.reserve(len.saturating_sub(removed_count));
    let mut dropped: Vec<(u32, usize, CachedPrefix)> = Vec::with_capacity(removed_count);
    for (idx, entry) in old.into_iter().enumerate() {
        let pass = best_pass[idx];
        if pass != u32::MAX {
            dropped.push((pass, idx, entry));
        } else {
            cached.push_back(entry);
        }
    }
    dropped.sort_unstable_by_key(|&(pass, idx, _)| (pass, idx));
    dropped.into_iter().map(|(_, _, entry)| entry).collect()
}

/// What one grow-in-place extension did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ExtensionOutcome {
    pub(crate) extended: bool,
    pub(crate) pages: usize,
    pub(crate) tokens: usize,
    pub(crate) reason: &'static str,
}

impl ExtensionOutcome {
    pub(crate) const fn refused(reason: &'static str) -> Self {
        Self {
            extended: false,
            pages: 0,
            tokens: 0,
            reason,
        }
    }
}

/// Extend one resident entry along its own conversation lineage.
///
/// The source entry owns the old prefix's pages and state row. The request's
/// suffix lease holds the pages written after it; the first `new_pages -
/// old_pages` of that lease are moved into the entry, never copied. The
/// request's snapshot row becomes the entry's new state row (the session ladder
/// wrote it at `boundary`, the new prompt's last page at or before the last
/// token every replay reproduces — never a decode step).
///
/// Every check runs before a page moves: a shorter or misaligned boundary, a
/// token mismatch, a short lease, or a pinned same-lineage sibling refuses the
/// extension and leaves the old entry intact. Refusing is always correct; it
/// costs a full prefill on the next turn, never a wrong restore.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(crate) fn extend_prefix_in_place(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    page_tokens: usize,
    slot: i64,
    snapshot_slot: i64,
    boundary: usize,
    key: PackageIdentity,
    page_ids: &[i32],
    lease: Option<&mut ember_core::PageLease>,
    snapshot_pages: std::ops::Range<u32>,
    capacity_pages: Option<u64>,
    arm: crate::prefix_cache::StateArm,
    next_seq: &mut u64,
    released: &mut Vec<CachedPrefix>,
) -> ExtensionOutcome {
    extend_prefix_in_place_with_dense(
        cached,
        page_tokens,
        slot,
        snapshot_slot,
        boundary,
        key,
        page_ids,
        lease,
        snapshot_pages,
        capacity_pages,
        0,
        arm,
        false,
        next_seq,
        released,
    )
}

/// [`extend_prefix_in_place`] with the cohort fact.
///
/// `dense_structural` means the extending request's multi-lane prefill ran the
/// dense arm by construction (the cohort mask is off). A dense extension may then
/// re-stamp a speculative-staged entry with its own row: every later turn of
/// this cohort is dense, and the alternative (refuse, keep the shorter
/// speculative span) makes each of them re-prefill the growing suffix — the C4
/// collapse. A one-lane admission keeps the refusal.
#[allow(clippy::too_many_arguments)]
pub(crate) fn extend_prefix_in_place_with_dense(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    page_tokens: usize,
    slot: i64,
    snapshot_slot: i64,
    boundary: usize,
    key: PackageIdentity,
    page_ids: &[i32],
    lease: Option<&mut ember_core::PageLease>,
    snapshot_pages: std::ops::Range<u32>,
    capacity_pages: Option<u64>,
    now_ms: u64,
    arm: crate::prefix_cache::StateArm,
    dense_structural: bool,
    next_seq: &mut u64,
    released: &mut Vec<CachedPrefix>,
) -> ExtensionOutcome {
    let page = page_tokens.max(1);
    let Some(index) = cached.iter().position(|entry| entry.slot == slot) else {
        return ExtensionOutcome::refused("no_entry");
    };
    // A concurrent reader named this entry's current state row. Moving the
    // entry to a later row would make that reader's `prefix_slot` name state
    // that is no longer the one it validated. The last reader extends; an
    // earlier one keeps the old span.
    if !cached[index].may_extend() {
        return ExtensionOutcome::refused("shared_reader");
    }
    // The row this extension would commit is the extending request's own split
    // snapshot, so a different arm would make the entry advertise a row staged
    // by that arm. Keep the existing checkpoint instead of re-stamping it
    // unless the extending prefill is dense by construction: then the new row
    // is dense and every later turn of the cohort runs dense too, so the entry
    // may move.
    let restamp =
        cached[index].arm != arm && dense_structural && arm == crate::prefix_cache::StateArm::Dense;
    if cached[index].arm != arm && !restamp {
        return ExtensionOutcome::refused("arm");
    }
    let old_span = cached[index].key.span();
    let old_pages = cached[index].stored_pages;
    if boundary <= old_span {
        return ExtensionOutcome::refused("not_longer");
    }
    if !boundary.is_multiple_of(page) {
        return ExtensionOutcome::refused("not_whole");
    }
    let new_pages = boundary / page;
    if new_pages <= old_pages || page_ids.len() < new_pages {
        return ExtensionOutcome::refused("page_window");
    }
    if let Some(capacity) = capacity_pages {
        let resident: u64 = cached.iter().map(|entry| entry.pages(page)).sum();
        if resident.saturating_add((new_pages - old_pages) as u64) > capacity {
            return ExtensionOutcome::refused("capacity");
        }
    }
    if key.span() != boundary
        || key.prefix.tokens[..old_span] != cached[index].key.prefix.tokens[..]
    {
        return ExtensionOutcome::refused("prefix_mismatch");
    }
    let Some(lease) = lease else {
        return ExtensionOutcome::refused("no_lease");
    };
    let adopt = new_pages - old_pages;
    if lease.len() < adopt
        || page_ids[old_pages..new_pages]
            .iter()
            .zip(lease.pages())
            .any(|(page, id)| u64::from(*page as u32) != *id)
    {
        return ExtensionOutcome::refused("lease_mismatch");
    }
    // Exactly one resident copy per lineage. A pinned predecessor is a
    // concurrent restore; refusing is safer than two copies. Only the legacy
    // grow-in-place path reaches here: a chain hit takes its own row and adds a
    // child, so it never moves an entry and never drops its ancestors.
    let predecessors: Vec<i64> = cached
        .iter()
        .enumerate()
        .filter(|(other, entry)| {
            *other != index && same_session_lineage(entry, &key, &key.prefix.tokens)
        })
        .map(|(_, entry)| if entry.in_use { -1 } else { entry.slot })
        .collect();
    if predecessors.contains(&-1) {
        return ExtensionOutcome::refused("lineage_pinned");
    }
    let Some(entry_lease) = cached[index].lease.as_mut() else {
        return ExtensionOutcome::refused("not_pooled");
    };
    let Ok(mut adopted) = lease.split_prefix(adopt) else {
        return ExtensionOutcome::refused("lease_split");
    };
    if entry_lease.append(&mut adopted).is_err() {
        return ExtensionOutcome::refused("lease_append");
    }
    let entry = &mut cached[index];
    let old_chain = entry.chain.take();
    let old_key = std::mem::replace(&mut entry.key, key);
    let new_chain = build_or_extend_chain(
        page,
        &entry.key,
        old_chain
            .as_deref()
            .map(|chain| (old_key.prefix.tokens.as_slice(), chain)),
        None,
    );
    entry.host_origin = None;
    entry.writer = None;
    entry.arm = arm;
    entry.stored_pages = new_pages;
    entry
        .pages
        .extend_from_slice(&page_ids[old_pages..new_pages]);
    entry.page_count = entry.page_count.max(page_ids.len());
    entry.slot = snapshot_slot;
    entry.snapshot_pages = snapshot_pages;
    entry.in_use = false;
    entry.shared_readers = 0;
    entry.row_reuse_inflight = false;
    *next_seq += 1;
    entry.last_used = *next_seq;
    entry.last_active_ms = now_ms;
    entry.chain = Some(new_chain);
    // Drop unpinned predecessor copies after the extension commits. The long
    // entry keeps its new snapshot slot; every predecessor slot is distinct.
    if !predecessors.is_empty() {
        let pred_set: Option<std::collections::HashSet<i64>> =
            (predecessors.len() > 4).then(|| predecessors.iter().copied().collect());
        let mut kept = std::collections::VecDeque::with_capacity(
            cached.len().saturating_sub(predecessors.len()),
        );
        for item in cached.drain(..) {
            let is_pred = item.slot != snapshot_slot
                && match pred_set.as_ref() {
                    Some(set) => set.contains(&item.slot),
                    None => predecessors.contains(&item.slot),
                };
            if is_pred {
                released.push(item);
            } else {
                kept.push_back(item);
            }
        }
        *cached = kept;
    }
    ExtensionOutcome {
        extended: true,
        pages: adopt,
        tokens: boundary - old_span,
        reason: "extended",
    }
}

/// Test-only PX1 lookup: an incomplete package key is a refusal naming the
/// first unprovable field, and only a complete key reaches the span comparison.
/// The serving path calls [`admitted_lookup_with_session_for`] with the live
/// chain it already built for the stored-chain memo.
#[cfg(test)]
pub(crate) fn admitted_lookup(
    boot: &PrefixBoot,
    cached: &std::collections::VecDeque<CachedPrefix>,
    ids: &[u32],
    render: RenderIdentity,
    budget: u32,
    page_tokens: usize,
) -> PrefixLookup {
    admitted_lookup_with_session(boot, cached, ids, render, budget, page_tokens, None)
}

/// [`admitted_lookup`] with the session block index as a candidate source.
///
/// The index returns a resident entry id (the snapshot slot) whose whole-block
/// chain continues the live prompt. The candidate is then checked by
/// [`prefix_eligible`] and by the ordinary scan, so a stale, pinned or
/// short-lived entry can only cost a miss, never a wrong restore.
#[cfg(test)]
pub(crate) fn admitted_lookup_with_session(
    boot: &PrefixBoot,
    cached: &std::collections::VecDeque<CachedPrefix>,
    ids: &[u32],
    render: RenderIdentity,
    budget: u32,
    page_tokens: usize,
    session: Option<&mut crate::session_cache::SessionIndex>,
) -> PrefixLookup {
    admitted_lookup_with_session_for(
        boot,
        cached,
        &boot.key(ids.to_vec(), render),
        budget,
        page_tokens,
        false,
        PrefixExact::Off,
        session,
        None,
    )
}

/// [`admitted_lookup`] for an admission that carries `dense_reader`: under the
/// cohort mask its prefill must stage a sidecar, so a dense-staged entry is a
/// miss ([`prefix_eligible_for`]). With the mask off the ordinary rule applies.
///
/// `chain` is the live prompt's block-chain view when the caller already built
/// it from a resident render (the serving admission's stored-chain memo). The
/// chain must have the live prompt's width and domain; the admission checks
/// that as a debug invariant. `None` builds it from scratch (the tests); the
/// serving path passes the chain `PromptTokenCache::chain_for` built, which is
/// also a fresh build on a cold prompt.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn admitted_lookup_with_session_for(
    boot: &PrefixBoot,
    cached: &std::collections::VecDeque<CachedPrefix>,
    live: &PackageIdentity,
    budget: u32,
    page_tokens: usize,
    dense_reader: bool,
    exact: PrefixExact,
    session: Option<&mut crate::session_cache::SessionIndex>,
    chain: Option<std::sync::Arc<crate::session_cache::BlockChain>>,
) -> PrefixLookup {
    if let Some(reason) = boot.unknown_reason() {
        return PrefixLookup {
            index: None,
            reason,
        };
    }
    let ids = live.prefix.tokens.as_slice();
    let mut resolved_chain = chain;
    let preferred = match session {
        Some(index) => {
            let chain_page = page_tokens.max(1);
            let live_chain = resolved_chain.get_or_insert_with(|| {
                std::sync::Arc::new(crate::session_cache::BlockChain::new(
                    chain_page,
                    live.domain_digest(),
                    ids,
                ))
            });
            debug_assert_eq!(live_chain.block_tokens(), chain_page);
            debug_assert_eq!(live_chain.domain(), live.domain_digest());
            index
                .match_longest(live_chain, 0)
                .and_then(|hit| cached.iter().position(|entry| entry.slot == hit.id as i64))
        }
        None => None,
    };
    select_prefix_preferred_with_tokens(
        cached,
        live,
        ids,
        ids.len(),
        budget,
        page_tokens,
        boot.mode,
        dense_reader,
        exact,
        preferred,
        resolved_chain.as_deref(),
    )
}

/// Zero-copy serving lookup using borrowed prompt tokens and direct block-chain
/// matching over `cached`, avoiding both `ids.to_vec()` and temporary
/// `SessionIndex` `BTreeMap` allocation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn admitted_lookup_with_tokens_for(
    boot: &PrefixBoot,
    cached: &std::collections::VecDeque<CachedPrefix>,
    live_meta: &PackageIdentity,
    live_tokens: &[u32],
    budget: u32,
    page_tokens: usize,
    dense_reader: bool,
    exact: PrefixExact,
    session_cache: bool,
    chain: Option<std::sync::Arc<crate::session_cache::BlockChain>>,
) -> PrefixLookup {
    if let Some(reason) = boot.unknown_reason() {
        return PrefixLookup {
            index: None,
            reason,
        };
    }
    let mut resolved_chain = chain;
    let preferred = if session_cache {
        let chain_page = page_tokens.max(1);
        let live_chain = resolved_chain.get_or_insert_with(|| {
            std::sync::Arc::new(crate::session_cache::BlockChain::new(
                chain_page,
                live_meta.domain_digest(),
                live_tokens,
            ))
        });
        debug_assert_eq!(live_chain.block_tokens(), chain_page);
        debug_assert_eq!(live_chain.domain(), live_meta.domain_digest());
        preferred_chain_match(cached, live_chain)
    } else {
        None
    };
    select_prefix_preferred_with_tokens(
        cached,
        live_meta,
        live_tokens,
        live_tokens.len(),
        budget,
        page_tokens,
        boot.mode,
        dense_reader,
        exact,
        preferred,
        resolved_chain.as_deref(),
    )
}

/// The PX1 key a completed request may store, or `None` when the boot cannot
/// prove the package identity. An unprovable key never becomes an entry.
pub(crate) fn store_key(
    boot: &PrefixBoot,
    ids: &[u32],
    reasoning_expected: bool,
    render: &ember_core::RenderOptions,
    span: usize,
) -> Option<PackageIdentity> {
    if boot.unknown_reason().is_some() || span == 0 || span > ids.len() {
        return None;
    }
    Some(boot.key(
        ids[..span].to_vec(),
        prefix_render(reasoning_expected, render),
    ))
}

///
/// A previous entry naming the same snapshot row loses its state to this
/// request's snapshot: that is an ownership invalidation, counted in
/// `invalidations`, not a policy eviction. A capacity victim is the
/// least-recently used unpinned **leaf**; a pinned-only (or all-parent)
/// candidate set refuses the store instead of over-committing. Capacity
/// removals are evictions and are counted as such.
/// Insert one stored span and drop any entry this store invalidates. The test
/// helper keeps the historical signature; production calls
/// [`insert_prefix_releasing`] so the dropped entries can be cleared first.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn insert_prefix(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    page_tokens: usize,
    capacity_pages: Option<u64>,
    key: PackageIdentity,
    slot: i64,
    page_base: i64,
    page_ids: Vec<i32>,
    lease: Option<&mut ember_core::PageLease>,
    page_count: usize,
    next_seq: &mut u64,
    hook: &mut ServingPrefixHook,
) -> StoreOutcome {
    let mut released = Vec::new();
    insert_prefix_releasing(
        cached,
        page_tokens,
        capacity_pages,
        key,
        slot,
        page_base,
        page_ids,
        lease,
        page_count,
        crate::prefix_cache::StateArm::Dense,
        next_seq,
        hook,
        &mut released,
    )
}

/// Insert one span at `now_ms`, enforcing capacity in whole KV pages.
///
/// Capacity victims are idle **leaves** in `(active, last_used, seq, slot)`
/// order. [`slots_with_children`] excludes a chain parent: its pages back
/// every descendant's composed page list, and dropping its lease returns ids a
/// surviving child still names. The parent becomes a candidate again once its
/// last child leaves, on a later insert (this pass keeps the candidate set it
/// chose, like `insert_checkpoint_releasing`). When no idle leaf can make room
/// the store is refused with `PinDuringEviction` rather than over-committing.
/// [`insert_prefix_releasing_at_with_victims`] with the policy victims folded
/// back into `released`, the signature the CPU fixtures use.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn insert_prefix_releasing_at(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    page_tokens: usize,
    capacity_pages: Option<u64>,
    now_ms: u64,
    key: PackageIdentity,
    slot: i64,
    page_base: i64,
    page_ids: Vec<i32>,
    lease: Option<&mut ember_core::PageLease>,
    page_count: usize,
    arm: crate::prefix_cache::StateArm,
    next_seq: &mut u64,
    hook: &mut ServingPrefixHook,
    released: &mut Vec<CachedPrefix>,
) -> StoreOutcome {
    let mut victims = Vec::new();
    let outcome = insert_prefix_releasing_at_with_victims(
        cached,
        page_tokens,
        capacity_pages,
        now_ms,
        key,
        slot,
        page_base,
        page_ids,
        lease,
        page_count,
        arm,
        next_seq,
        hook,
        released,
        &mut victims,
    );
    released.extend(victims);
    outcome
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn insert_prefix_releasing_at_with_victims(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    page_tokens: usize,
    capacity_pages: Option<u64>,
    now_ms: u64,
    key: PackageIdentity,
    slot: i64,
    page_base: i64,
    page_ids: Vec<i32>,
    lease: Option<&mut ember_core::PageLease>,
    page_count: usize,
    arm: crate::prefix_cache::StateArm,
    next_seq: &mut u64,
    hook: &mut ServingPrefixHook,
    released: &mut Vec<CachedPrefix>,
    victims: &mut Vec<CachedPrefix>,
) -> StoreOutcome {
    insert_prefix_releasing_at_with_victims_and_chain(
        cached,
        page_tokens,
        capacity_pages,
        now_ms,
        key,
        slot,
        page_base,
        page_ids,
        lease,
        page_count,
        arm,
        next_seq,
        hook,
        released,
        victims,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn insert_prefix_releasing_at_with_victims_and_chain(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    page_tokens: usize,
    capacity_pages: Option<u64>,
    now_ms: u64,
    key: PackageIdentity,
    slot: i64,
    page_base: i64,
    page_ids: Vec<i32>,
    lease: Option<&mut ember_core::PageLease>,
    page_count: usize,
    arm: crate::prefix_cache::StateArm,
    next_seq: &mut u64,
    hook: &mut ServingPrefixHook,
    released: &mut Vec<CachedPrefix>,
    victims: &mut Vec<CachedPrefix>,
    prebuilt_chain: Option<std::sync::Arc<crate::session_cache::BlockChain>>,
) -> StoreOutcome {
    let span = key.span();
    if span == 0 {
        return StoreOutcome::EmptySpan;
    }
    // A pooled entry owns the whole pages of its span (`floor`), matching
    // `insert_checkpoint_releasing`; the legacy static slice keeps the ceil
    // form its contiguous `page_base..+stored_pages` arithmetic was written
    // for, and every span it stores is page-aligned today anyway.
    let pages = if page_ids.is_empty() && lease.is_none() {
        (span as u64).div_ceil(page_tokens.max(1) as u64)
    } else {
        (span / page_tokens.max(1)) as u64
    };
    // A pooled store keeps exactly the leading ids of the lease that backs it.
    // The checks happen before eviction or any other mutation, so a short or
    // mismatched lease leaves both the cache and the request's lease untouched.
    if !page_ids.is_empty() || lease.is_some() {
        let got = lease.as_ref().map_or(0, |lease| lease.len());
        if page_ids.len() != usize::try_from(pages).unwrap_or(usize::MAX) || got < page_ids.len() {
            return StoreOutcome::Rejected(crate::prefix_cache::CacheError::LeaseTooShort {
                wanted: page_ids.len().max(pages as usize),
                got,
            });
        }
        if let Some(lease) = lease.as_ref() {
            if page_ids
                .iter()
                .zip(lease.pages())
                .any(|(page, id)| u64::from(*page as u32) != *id)
            {
                return StoreOutcome::Rejected(crate::prefix_cache::CacheError::LeaseMismatch {
                    pages: page_ids.len(),
                });
            }
        }
    }
    if let Some(capacity) = capacity_pages {
        if pages > capacity {
            return StoreOutcome::Rejected(crate::prefix_cache::CacheError::EntryTooLarge {
                pages,
                capacity_pages: capacity,
            });
        }
    }
    // The row is about to be overwritten by this request's own snapshot: the
    // previous owner's state is gone. Allocation skips rows a live entry names,
    // so this is defensive. A live reader anywhere in the owner's subtree is
    // still refused rather than silently removed: its restore may be reading
    // that state or the pages the owner's chain names right now.
    if slots_with_live_subtree(cached).contains(&slot) {
        return StoreOutcome::Rejected(crate::prefix_cache::CacheError::PinDuringEviction { slot });
    }
    if cached.iter().any(|entry| entry.slot == slot) {
        let dropped = take_matching(cached, |entry| entry.slot == slot);
        let invalidated = dropped.len();
        released.extend(dropped);
        if invalidated > 0 {
            hook.invalidated(invalidated as u64);
        }
    }
    // Choose every victim first, then remove them. A refused store must not
    // have evicted the entries it needed to make room: the old loop removed
    // one unpinned entry per iteration and could still return
    // `PinDuringEviction`, leaving the cache smaller for a request that was
    // answered from a full prefill.
    let mut capacity_slots: Vec<usize> = Vec::new();
    if let Some(capacity) = capacity_pages {
        let resident: u64 = cached.iter().map(|entry| entry.pages(page_tokens)).sum();
        let mut projected = resident;
        if projected.saturating_add(pages) > capacity {
            // Leaves only: an interior checkpoint's pages back its descendants'
            // composed page lists, so removing it returns ids a surviving child
            // still names to the pool. Its last child leaving makes it a leaf for
            // a later insert; this pass does not re-derive the set.
            let children = slots_with_children(cached);
            let mut candidates: Vec<(bool, u64, u64, i64, usize)> = cached
                .iter()
                .enumerate()
                .filter(|(_, entry)| !entry.in_use && !children.contains(&entry.slot))
                .map(|(index, entry)| {
                    (
                        cache_entry_active(entry, now_ms),
                        entry.last_used,
                        entry.seq,
                        entry.slot,
                        index,
                    )
                })
                .collect();
            candidates.sort_by_key(|(active, last_used, seq, slot, _)| {
                (*active, *last_used, *seq, *slot)
            });
            for (_, _, _, _, index) in candidates {
                if projected.saturating_add(pages) <= capacity {
                    break;
                }
                projected = projected.saturating_sub(cached[index].pages(page_tokens));
                capacity_slots.push(index);
            }
            if projected.saturating_add(pages) > capacity {
                return StoreOutcome::Rejected(
                    crate::prefix_cache::CacheError::PinDuringEviction { slot },
                );
            }
        }
    }
    // The candidate list is in LRU order, not deque order. Partition in a single
    // pass and emit victims in descending original index order to match the
    // exact hook/victim sequence of descending `VecDeque::remove`.
    if capacity_slots.len() == 1 {
        let removed = cached
            .remove(capacity_slots[0])
            .expect("victim index is live");
        if removed.is_reply() {
            hook.reply_evicted("capacity");
        }
        victims.push(removed);
        hook.evicted();
    } else if capacity_slots.len() > 1 {
        capacity_slots.sort_unstable();
        let mut kept = std::collections::VecDeque::with_capacity(
            cached.len().saturating_sub(capacity_slots.len()),
        );
        let mut removed_asc = Vec::with_capacity(capacity_slots.len());
        let mut cursor = 0usize;
        for (idx, item) in cached.drain(..).enumerate() {
            if cursor < capacity_slots.len() && capacity_slots[cursor] == idx {
                removed_asc.push(item);
                cursor += 1;
            } else {
                kept.push_back(item);
            }
        }
        *cached = kept;
        for removed in removed_asc.into_iter().rev() {
            if removed.is_reply() {
                hook.reply_evicted("capacity");
            }
            victims.push(removed);
            hook.evicted();
        }
    }
    // Split only after capacity admission passed: if the store is refused the
    // request keeps its whole lease and nothing was moved.
    let lease = match lease {
        Some(lease) => match lease.split_prefix(page_ids.len()) {
            Ok(prefix) => Some(prefix),
            Err(_) => {
                return StoreOutcome::Rejected(crate::prefix_cache::CacheError::LeaseTooShort {
                    wanted: page_ids.len(),
                    got: lease.len(),
                });
            }
        },
        None => None,
    };
    *next_seq += 1;
    let seq = *next_seq;
    let chain = build_or_extend_chain(page_tokens.max(1), &key, None, prebuilt_chain);
    cached.push_front(CachedPrefix {
        key,
        slot,
        page_base,
        pages: page_ids,
        lease,
        stored_pages: usize::try_from(pages).unwrap_or(usize::MAX),
        page_count,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: None,
        writer: None,
        seq,
        last_used: seq,
        last_active_ms: now_ms,
        arm,
        chain: Some(chain),
        link: None,
    });
    StoreOutcome::Stored
}

/// [`insert_prefix_releasing_at`] on a fixture clock.
///
/// Test fixtures have no wall clock; every entry is stamped `0` (outside the
/// activity window), so the deterministic LRU order is unchanged.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn insert_prefix_releasing(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    page_tokens: usize,
    capacity_pages: Option<u64>,
    key: PackageIdentity,
    slot: i64,
    page_base: i64,
    page_ids: Vec<i32>,
    lease: Option<&mut ember_core::PageLease>,
    page_count: usize,
    arm: crate::prefix_cache::StateArm,
    next_seq: &mut u64,
    hook: &mut ServingPrefixHook,
    released: &mut Vec<CachedPrefix>,
) -> StoreOutcome {
    insert_prefix_releasing_at(
        cached,
        page_tokens,
        capacity_pages,
        0,
        key,
        slot,
        page_base,
        page_ids,
        lease,
        page_count,
        arm,
        next_seq,
        hook,
        released,
    )
}

/// Claim a stored entry's snapshot alias.
///
/// This must run before `Serving::clear_released_entries`: a same-slot store
/// releases the previous owner but the new entry now owns the row, so the
/// release clear must see the new entry in `cached` and leave the row alone.
/// Assigning the alias afterwards lets the clear zero the row this store just
/// wrote, and the later restore then reads zeroed state.
pub(crate) fn claim_prefix_snapshot(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    slot: i64,
    alias: Option<std::ops::Range<u32>>,
) {
    let Some(alias) = alias else {
        return;
    };
    if let Some(entry) = cached.iter_mut().find(|entry| entry.slot == slot) {
        entry.snapshot_pages = alias;
    }
}

/// Derive the prefix gauges from the real entries and the boot's mapped plane.
/// `None` is not possible here: the caller holds the boot facts. Idle tickets
/// come from the lifecycle itself, so an empty cache reports zero.
pub(crate) fn prefix_metrics_view_from(
    cached: &std::collections::VecDeque<CachedPrefix>,
    page_tokens: usize,
    boot: &PrefixBoot,
    hook: &ServingPrefixHook,
) -> PrefixMetricsView {
    let pages_live: u64 = cached.iter().map(|entry| entry.pages(page_tokens)).sum();
    let pinned_pages: u64 = cached
        .iter()
        .filter(|entry| entry.in_use)
        .map(|entry| entry.pages(page_tokens))
        .sum();
    let mut spans: std::collections::HashMap<i64, usize> =
        std::collections::HashMap::with_capacity(cached.len());
    for entry in cached {
        spans.entry(entry.slot).or_insert_with(|| entry.key.span());
    }
    let resident_tokens: u64 = cached
        .iter()
        .map(|entry| {
            // A chain child's pages (and token bytes) before its parent's span
            // are the parent's, already counted: report only the new tail, so
            // the gauge is resident KV, never the same bytes twice.
            let inherited = entry
                .parent_slot()
                .and_then(|slot| spans.get(&slot).copied())
                .map_or(0, |span| span.min(entry.key.span()));
            entry.key.span().saturating_sub(inherited) as u64
        })
        .sum();
    let mut sessions: Vec<(i64, u64)> = cached
        .iter()
        .map(|entry| (entry.slot, entry.key.span() as u64))
        .collect();
    sessions.sort_by_key(|(slot, _)| *slot);
    PrefixMetricsView {
        counters: hook.metrics(),
        entries: cached.len() as u64,
        pages_live,
        pages_capacity: boot.capacity_pages,
        cache_bytes: pages_live.saturating_mul(boot.page_bytes),
        cache_bytes_capacity: boot
            .capacity_pages
            .map(|pages| pages.saturating_mul(boot.page_bytes)),
        tickets_live: hook.open_tickets(),
        tickets_tracked: hook.tracked_tickets() as u64,
        // The pure view has no access to the serving reservation set; the
        // production caller fills this from `Serving::reserved_snapshots`.
        snapshot_rows_reserved: 0,
        pinned_pages,
        session_cache: false,
        resident_tokens,
        sessions,
        // The pure view has no tier; the production caller fills this from
        // `Serving::overflow`.
        overflow: None,
    }
}

/// The prefix pin and snapshot row each lane still holds.
pub(crate) fn lane_leases(lanes: &[Live]) -> Vec<(i64, i64)> {
    lanes
        .iter()
        .map(|lane| (lane.resume.prefix_slot, lane.resume.snapshot_slot))
        .collect()
}

/// Give back the leases of lanes a failed wave will never finish: unpin each
/// source prefix entry and drop each snapshot reservation. A path that abandons
/// a whole wave calls this, so a failed wave cannot leave a pinned entry that
/// makes later media requests answer `503 page_lease_busy` until the server
/// restarts. A per-lane refusal releases its own pair with `release_prefix` and
/// `release_snapshot`, because its siblings keep their leases.
pub(crate) fn release_lease_pairs(
    leases: &[(i64, i64)],
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    reserved_snapshots: &mut std::collections::BTreeSet<i64>,
) -> (usize, usize) {
    let mut invalidated = 0usize;
    let mut reused = 0usize;
    for &(prefix, snapshot) in leases {
        // A lane released here never reaches its finalizer, so a hit that
        // reused this entry's own row cannot commit the in-place extension.
        // The split snapshot may already have rewritten the row at the
        // request's boundary; drop the entry instead of leaving a moved row
        // behind the old key. A second reader cannot exist for this entry
        // (`may_share_reader` refuses while the row is in flight), but keep the
        // poison fallback for the invariant's sake.
        if prefix == snapshot {
            let mut index = 0;
            while index < cached.len() {
                let entry = &cached[index];
                if entry.slot == prefix && entry.row_reuse_inflight && !entry.poisoned {
                    reused += 1;
                    if entry.shared_readers > 0 {
                        cached[index].poisoned = true;
                        index += 1;
                    } else {
                        cached.remove(index);
                        invalidated += 1;
                    }
                    continue;
                }
                index += 1;
            }
        }
        for entry in cached.iter_mut() {
            if entry.slot == prefix {
                entry.release_reader();
            }
        }
        reserved_snapshots.remove(&snapshot);
    }
    let retired = retire_poisoned(cached);
    if invalidated != 0 {
        serve_err!(
            "[  warn  ] Prefix.  dropped {invalidated} reused row(s) released by an abandoned \
             wave before their extension committed"
        );
    }
    (retired + invalidated, reused)
}

/// Drop every poisoned entry whose last reader has left.
///
/// An invalidation marks the entry `poisoned` instead of dropping pages a live
/// reader still reads (a second reader, or the hit lane itself
/// when its row was reused). That reader may finish normally, so the pages must
/// stay until its read lease returns; then the entry (and its lease) can go.
/// Returns how many entries were removed, so the caller can move the PX2
/// `invalidations` counter.
pub(crate) fn retire_poisoned(cached: &mut std::collections::VecDeque<CachedPrefix>) -> usize {
    if !cached.iter().any(|entry| entry.poisoned) {
        return 0;
    }
    // A poisoned checkpoint whose last reader left is dropped together with
    // its descendants: a child names its ancestors' pages, so it cannot outlive
    // the lease that owns them. A descendant may still be pinned (a shared
    // reader on a child, or a lane whose restore was refused), so only a
    // subtree with no live reader is selected; the chain then waits for the
    // last release.
    let blocked = slots_with_live_subtree(cached);
    let removed = take_with_descendants(cached, |entry| {
        entry.poisoned && !blocked.contains(&entry.slot)
    });
    let retired = removed.len();
    if retired != 0 {
        let rows: Vec<i64> = removed.iter().map(|entry| entry.slot).collect();
        serve_err!(
            "[  warn  ] Prefix.  retired {} poisoned entr{} at row(s) {rows:?} after the last \
             reader released",
            retired,
            if retired == 1 { "y" } else { "ies" }
        );
    }
    drop(removed);
    retired
}

/// End the read lease a hit took on its source entry. The suffix and decode
/// may have updated pages after the advertised prefix, but the prefix pages
/// themselves remain the bytes the entry names, so the entry stays reusable.
/// A poisoned entry is removed once this was its last reader; the returned
/// count is what the caller adds to `invalidations`.
pub(crate) fn unpin_prefix(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    slot: i64,
) -> usize {
    for entry in cached.iter_mut() {
        if entry.slot == slot {
            entry.release_reader();
        }
    }
    retire_poisoned(cached)
}

/// Confirm a completed restore: the PX2 `hit` transition, the source unpin and
/// the snapshot reservation release. A free function so the serving wiring is
/// executable without a device (and a removed call fails its test).
pub(crate) fn finish_prefix_hit(
    hook: &mut ServingPrefixHook,
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    reserved_snapshots: &mut std::collections::BTreeSet<i64>,
    ticket: Option<Ticket>,
    prefix_len: usize,
    prefix_slot: i64,
    snapshot_slot: i64,
    page_tokens: u32,
) {
    if let Some(ticket) = ticket {
        let _ = hook.hit(ticket, prefix_len, page_tokens);
    }
    let retired = unpin_prefix(cached, prefix_slot);
    if retired != 0 {
        hook.invalidated(retired as u64);
    }
    reserved_snapshots.remove(&snapshot_slot);
}

/// Confirm a completed full prefill: the PX2 `miss` transition and the
/// snapshot reservation release. A suppressed store is still a miss.
pub(crate) fn finish_prefix_miss(
    hook: &mut ServingPrefixHook,
    reserved_snapshots: &mut std::collections::BTreeSet<i64>,
    ticket: Option<Ticket>,
    stored: bool,
    snapshot_slot: i64,
) {
    if let Some(ticket) = ticket {
        let _ = hook.miss(ticket, stored);
    }
    reserved_snapshots.remove(&snapshot_slot);
}

/// Close an admission whose hit the request refused, after the replacement full
/// prefill finished.
///
/// A hit ticket may only be reported as a hit (`prefix_hook::TicketKind`, I4), so
/// the refused hit closes as a release rather than as a miss: nothing the ticket
/// granted was executed. The store the replacement prefill offered is reported by
/// `prefix_store`'s own counters, not by a miss claim on this ticket.
pub(crate) fn finish_prefix_refused(
    hook: &mut ServingPrefixHook,
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    reserved_snapshots: &mut std::collections::BTreeSet<i64>,
    ticket: Option<Ticket>,
    prefix_slot: i64,
    snapshot_slot: i64,
) {
    if let Some(ticket) = ticket {
        let _ = hook.release(ticket);
    }
    let retired = unpin_prefix(cached, prefix_slot);
    if retired != 0 {
        hook.invalidated(retired as u64);
    }
    reserved_snapshots.remove(&snapshot_slot);
}

/// Abandon an admission without executing it: a failure, a cancellation or a
/// lease refusal. The ticket closes as a `release`, never as a hit or a miss.
pub(crate) fn abandon_prefix_admission(
    hook: &mut ServingPrefixHook,
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    reserved_snapshots: &mut std::collections::BTreeSet<i64>,
    ticket: Option<Ticket>,
    prefix_slot: i64,
    snapshot_slot: i64,
) {
    if let Some(ticket) = ticket {
        let _ = hook.release(ticket);
    }
    let retired = unpin_prefix(cached, prefix_slot);
    if retired != 0 {
        hook.invalidated(retired as u64);
    }
    reserved_snapshots.remove(&snapshot_slot);
}

/// Abandon a wave that was already admitted: give back every live lane's
/// leases, answer its clients, and fail every queued, held and deferred row
/// with the wave's error.
pub(crate) fn release_lane_admissions(
    lives: &mut [Live],
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    reserved_snapshots: &mut std::collections::BTreeSet<i64>,
    hook: &mut ServingPrefixHook,
    metrics: &mut Metrics,
) {
    for lane in lives.iter_mut() {
        if let Some(ticket) = lane.prefix_ticket.take() {
            let _ = hook.release(ticket);
        }
    }
    let (retired, reused) = release_lease_pairs(&lane_leases(lives), cached, reserved_snapshots);
    if retired != 0 {
        hook.invalidated(retired as u64);
    }
    metrics.session_row_reuse_invalidations = metrics
        .session_row_reuse_invalidations
        .saturating_add(reused as u64);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn abandon_wave(
    lives: &mut [Live],
    queued: impl IntoIterator<Item = WaveRow>,
    held: Vec<Job>,
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    reserved_snapshots: &mut std::collections::BTreeSet<i64>,
    hook: &mut ServingPrefixHook,
    metrics: &mut Metrics,
    err: &anyhow::Error,
    context_dead: bool,
    skip_gone: bool,
    cors_origins: &[String],
) {
    release_lane_admissions(lives, cached, reserved_snapshots, hook, metrics);
    // A lane that has not published its first byte still gets a typed status
    // line. A lane whose stream started receives one typed terminal SSE error
    // frame: closing an already-committed 200 with no terminal frame is the
    // empty-200 defect. Lanes whose client is gone are neither counted nor
    // answered.
    let mut dead = context_dead;
    for lane in lives.iter_mut() {
        if skip_gone && lane.gone {
            // There is no client left to answer, but a fact must still be
            // spent by the abort authority: dropping the lane with it held
            // would trip the fact-drop guard.
            lane.sink.release_all();
            continue;
        }
        // A wave abort is terminal: no step plan is coming, so the abort (not a
        // plan) is the authority that spends any pending world fact. A lane
        // that already carries the world's restore refusal is answered with
        // that rank-independent refusal, not the local wave error: the world
        // decision wins over any rank-local failure. A checkpoint refusal has
        // no terminal of its own (the answer survives), so the wave error is
        // its answer.
        let world_refusal = lane
            .restore_refused()
            .then(|| anyhow::Error::new(WorldRestoreRefused { slot: lane.slot }));
        lane.sink.release_all();
        let answer = world_refusal.as_ref().unwrap_or(err);
        super::note_streaming_lane_failure_to(lane, metrics, answer, &mut dead);
        // A continuous-admission lane's response is buffered until the world
        // confirms it. This is an abort, so no confirmation is coming: flush
        // the typed status or terminal frame now, or the drop below closes the
        // socket with the failure still inside the buffer (a silent close).
        lane.sink.release_deferred();
    }
    fail_queued_jobs(queued, metrics, err, context_dead, cors_origins);
    // `held` rows own their pending-bound permits; dropping each job (below)
    // returns the slot. There is no manual release to leak on this path.
    for job in held {
        let Job {
            stream, request, ..
        } = job;
        // A malformed row was already answered and counted by the reader.
        if let Some((method, path, body, headers)) = request {
            fail_queued_jobs(
                std::iter::once((stream, method, path, body, headers)),
                metrics,
                err,
                context_dead,
                cors_origins,
            );
        }
    }
}

/// Run one decode step and, on failure, abandon the whole wave before
/// propagating the error.
///
/// This is the single decode seam `handle_batch` uses. The cleanup state is
/// passed explicitly rather than through `Serving`, so the error path is
/// executable on CPU with a forced failure: a test can supply a closure that
/// returns the same `Err` a real `decode_step` returns and observe every lease,
/// reply and permit. The `abandon_wave` call is inside this seam, not at a call
/// site that a later edit can drop.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_or_abandon(
    decode: impl FnOnce(&mut Vec<Live>) -> Result<Vec<Live>>,
    lives: &mut Vec<Live>,
    joining: &mut Vec<Live>,
    deferred: &mut DeferredWave,
    held: &mut std::collections::VecDeque<Job>,
    // The failed wave's promote seam: a wave-scoped decode failure rehomes the
    // announced join cohorts no rank adopted instead of answering their rows
    // with this wave's error. `None` is wave mode (and every non-world boot).
    admission: Option<&crate::continuous::WorldAdmission>,
    queue: &mut crate::admission::Queue<Job>,
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    reserved_snapshots: &mut std::collections::BTreeSet<i64>,
    hook: &mut ServingPrefixHook,
    metrics: &mut Metrics,
    context_dead: bool,
    cors_origins: &[String],
) -> Result<Vec<Live>> {
    match decode(lives) {
        Ok(done) => Ok(done),
        Err(e) => {
            // The wave failed at a launch. A wholly unadopted join cohort is
            // still the front's request: move it to the next initial wave and
            // requeue its held rows before this abort answers them.
            if let Some(admission) = admission {
                if !shutdown::requested() && !wave_error_aborts_world(&e) {
                    let promoted = admission.promote_pending_joins(WAVE_ENDED_JOIN_REASON);
                    if !promoted.is_empty() {
                        let mut keep = std::collections::VecDeque::with_capacity(held.len());
                        for job in std::mem::take(held) {
                            if job.wave.is_some_and(|tag| promoted.contains(&tag.id)) {
                                queue.push(job.enqueued_at, job);
                            } else {
                                keep.push_back(job);
                            }
                        }
                        *held = keep;
                    }
                }
            }
            // A joiner may have read a rank-local fact after the boundary
            // plan was submitted and before this decode failed. It is still
            // in `joining`; the abort is its terminal authority too, so it
            // must not be dropped with the fact (the tripwire in
            // `lane_sink::LaneHolds` panics on exactly that).
            lives.append(joining);
            abandon_wave(
                lives,
                deferred.take(),
                std::mem::take(held).into_iter().collect(),
                cached,
                reserved_snapshots,
                hook,
                metrics,
                &e,
                context_dead,
                true,
                cors_origins,
            );
            Err(e)
        }
    }
}

/// The page ids a first-use clear owns: every id after the whole pages the
/// cached prefix already owns.
pub(crate) fn strict_window_ids(prefix_len: usize, page_tokens: usize, window: &[i32]) -> &[i32] {
    // The entry owns `floor(prefix / page)` whole pages. A prefix that ends
    // inside a page stages that page from the request's own suffix lease
    // (`compose_pool_window`), so the clear must start at it - floor, not
    // ceil: ceil would skip the lease page the restore graph then writes the
    // row's tail into. The clear runs at staging, before any launch, so it can
    // never wipe a page the restore already filled.
    let restored = prefix_len / page_tokens.max(1);
    let start = restored.min(window.len());
    &window[start..]
}

/// The device half of a lease clear: enqueue clears for every id in every plane,
/// fence, and report the unique page count.
///
/// Devices supporting stream-ordered async clears (`cuMemsetD8Async`) queue
/// directly on `stream` behind prior work and require only one trailing fence on
/// `stream` (`[stream]` instead of `[stream, 0]`).
pub(crate) fn strict_clear_ids_with<D: crate::session::KvClearDevice + ?Sized>(
    device: &D,
    stream: u64,
    planes: &[crate::session::KvPlane],
    ids: &[i32],
) -> Result<u64> {
    if ids.is_empty() {
        return Ok(0);
    }
    if device.supports_async_clear() {
        let cleared = crate::session::clear_kv_page_ids_on_with(device, stream, planes, ids)?;
        device
            .fence_stream(stream)
            .context("fencing a strict KV clear")?;
        return Ok(cleared);
    }
    device
        .fence_stream(stream)
        .context("fencing a strict KV clear")?;
    let cleared = crate::session::clear_kv_page_ids_with(device, planes, ids)?;
    device
        .fence_stream(0)
        .context("fencing a strict KV clear")?;
    Ok(cleared)
}

/// The device half of `Serving::strict_clear_window`, split out so a CPU test
/// can assert the bytes and the fence order with an in-memory device.
pub(crate) fn strict_clear_window_with<D: crate::session::KvClearDevice + ?Sized>(
    device: &D,
    stream: u64,
    planes: &[crate::session::KvPlane],
    prefix_len: usize,
    page_tokens: usize,
    window: &[i32],
) -> Result<u64> {
    let ids = strict_window_ids(prefix_len, page_tokens, window);
    strict_clear_ids_with(device, stream, planes, ids)
}

/// The device half of `Serving::strict_clear_span`.
pub(crate) fn strict_clear_span_with<D: crate::session::KvClearDevice + ?Sized>(
    device: &D,
    stream: u64,
    planes: &[crate::session::KvPlane],
    first: i64,
    pages: usize,
) -> Result<u64> {
    if pages == 0 {
        return Ok(0);
    }
    let first = u64::try_from(first.max(0))
        .map_err(|_| anyhow::anyhow!("a strict KV clear names a negative page base"))?;
    let pages = u64::try_from(pages)
        .map_err(|_| anyhow::anyhow!("strict KV clear page count overflows u64"))?;
    if device.supports_async_clear() {
        let cleared =
            crate::session::clear_kv_page_span_on_with(device, stream, planes, first, pages)?;
        device
            .fence_stream(stream)
            .context("fencing a strict KV clear")?;
        return Ok(cleared);
    }
    device
        .fence_stream(stream)
        .context("fencing a strict KV clear")?;
    let cleared = crate::session::clear_kv_page_span_with(device, planes, first, pages)?;
    device
        .fence_stream(0)
        .context("fencing a strict KV clear")?;
    Ok(cleared)
}

/// The device half of `Serving::strict_release_alias`. The caller decides
/// whether the row is still owned by a live entry; this only refuses an empty
/// or still-named alias, then clears the ids.
pub(crate) fn strict_release_alias_with<D: crate::session::KvClearDevice + ?Sized>(
    device: &D,
    stream: u64,
    planes: &[crate::session::KvPlane],
    alias: Option<std::ops::Range<u32>>,
    cached: &std::collections::VecDeque<CachedPrefix>,
) -> Result<u64> {
    let Some(alias) = alias else {
        return Ok(0);
    };
    if alias.is_empty() || cached.iter().any(|entry| entry.names_alias(&alias)) {
        return Ok(0);
    }
    let first = u64::from(alias.start);
    let pages = u64::from(alias.end - alias.start);
    if device.supports_async_clear() {
        let cleared =
            crate::session::clear_kv_page_span_on_with(device, stream, planes, first, pages)?;
        device
            .fence_stream(stream)
            .context("fencing a released snapshot alias")?;
        return Ok(cleared);
    }
    device
        .fence_stream(stream)
        .context("fencing a released snapshot alias")?;
    let cleared = crate::session::clear_kv_page_span_with(device, planes, first, pages)?;
    device
        .fence_stream(0)
        .context("fencing a released snapshot alias")?;
    Ok(cleared)
}

/// The device half of `Serving::release_lane_pages`.
///
/// A pooled lane's lease is the suffix the request owned (a store split the
/// prefix off); a static lane owns `pages[ceil(prefix/page)..]`. Clearing here
/// keeps a finished request's bytes out of the pool/window even if the next
/// owner never grants a lease for them.
pub(crate) fn release_lane_pages_with<D: crate::session::KvClearDevice + ?Sized>(
    device: &D,
    stream: u64,
    planes: &[crate::session::KvPlane],
    pool: Option<&PagePool>,
    page_tokens: usize,
    pages_cleared_on_reuse: &mut u64,
    lane: &mut Live,
) {
    if let Some(lease) = lane.pool_lease.take() {
        release_leased_pages_with(device, stream, planes, pool, pages_cleared_on_reuse, lease);
        return;
    }
    // A static lane's restored half is the entry's whole pages, `floor`
    // (static restores are page-aligned; the floor keeps the arithmetic
    // consistent with `strict_window_ids` for a hypothetical unaligned one).
    let page = page_tokens.max(1);
    let restored = (lane.resume.prefix_len / page).min(lane.pages.len());
    let ids = lane.pages[restored..].to_vec();
    if ids.is_empty() {
        return;
    }
    match strict_clear_ids_with(device, stream, planes, &ids) {
        Ok(cleared) => {
            *pages_cleared_on_reuse = (*pages_cleared_on_reuse).saturating_add(cleared);
        }
        Err(error) => {
            serve_err!("[  warn  ] Hygiene.  could not clear a finished lane's pages: {error:#}")
        }
    }
}

/// The device half of `Serving::release_leased_pages`: clear every page the
/// lease names, drop it, and consume the pool's dirty mark only after success.
pub(crate) fn release_leased_pages_with<D: crate::session::KvClearDevice + ?Sized>(
    device: &D,
    stream: u64,
    planes: &[crate::session::KvPlane],
    pool: Option<&PagePool>,
    pages_cleared_on_reuse: &mut u64,
    lease: ember_core::PageLease,
) {
    let ids: Vec<i32> = lease.pages().iter().map(|page| *page as i32).collect();
    let ids_u64: Vec<u64> = lease.pages().to_vec();
    let cleared = if ids.is_empty() {
        Some(0)
    } else {
        match strict_clear_ids_with(device, stream, planes, &ids) {
            Ok(cleared) => Some(cleared),
            Err(error) => {
                serve_err!("[  warn  ] Hygiene.  could not clear a released page lease: {error:#}");
                None
            }
        }
    };
    drop(lease);
    if let Some(cleared) = cleared {
        if let Some(pool) = pool {
            pool.note_cleared(&ids_u64);
        }
        *pages_cleared_on_reuse = (*pages_cleared_on_reuse).saturating_add(cleared);
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod planner_reference_tests;
