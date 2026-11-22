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
    /// Whole KV pages this entry's **stored prefix** covers:
    /// `ceil(key.span() / page_tokens)`. This is the entry's entire KV
    /// ownership. A legacy hit reads exactly `[page_base, page_base +
    /// stored_pages`; a pooled hit reads exactly `pages`. A write outside those
    /// ids cannot invalidate the entry, however much of the storing request's
    /// answer window it touches.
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
    /// Monotonic insertion order and last-use clock; the deterministic LRU order
    ///  for capacity eviction.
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
}

impl CachedPrefix {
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

    /// Whether any id this entry owns falls in `[base, base + pages`.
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
        } else {
            ids.iter().any(|page| self.pages.contains(page))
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
            (self.key.span() as u64).div_ceil(page_tokens.max(1) as u64),
            "stored_pages must be the whole pages of the advertised span"
        );
        match self.lease.as_ref() {
            Some(lease) => lease.len() as u64,
            None => self.stored_pages as u64,
        }
    }

    /// Whether this entry is a chain's immutable head.
    pub(crate) fn is_head(&self) -> bool {
        matches!(self.link, Some(ChainLink { parent: None }))
    }

    /// Whether this entry belongs to a parent-linked chain.
    pub(crate) fn in_chain(&self) -> bool {
        self.link.is_some()
    }

    /// Slot of this entry's parent checkpoint, if it is a chain child.
    pub(crate) fn parent_slot(&self) -> Option<i64> {
        self.link.and_then(|link| link.parent)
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
fn children_by_parent(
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
///
/// Order is `(active, last_used, seq, slot)`: an entry outside the active
/// window is taken before any active one, and within each class the
/// deterministic LRU order applies. A pinned entry (`in_use`) is
/// never a victim: a live request is reading its prefix, and the pool rule
/// never preempts a running request.
pub(crate) fn idle_victim_index(
    cached: &std::collections::VecDeque<CachedPrefix>,
    now_ms: u64,
) -> Option<usize> {
    let children = slots_with_children(cached);
    cached
        .iter()
        .enumerate()
        // Leaves first: a chain parent's pages back its descendants, so an
        // idle parent is not a victim until the last child has retired.
        .filter(|(_, entry)| !entry.in_use && !children.contains(&entry.slot))
        .min_by_key(|(_, entry)| {
            (
                cache_entry_active(entry, now_ms),
                entry.last_used,
                entry.seq,
                entry.slot,
            )
        })
        .map(|(index, _)| index)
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
/// Hyperflare separates exactly this axis in its prefix store: the host
/// namespace is `model identity || continuation-state mode`, where the mode is
/// ordinary execution, learned speculation or copy speculation, while the token
/// prefix key keeps the model identity alone
///
/// . Draft limits, concurrency and the
/// verification policy do not change the mode, so an arm switch inside one boot
/// keeps hitting the same entries.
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
    /// Whole KV pages this boot mapped, when it mapped a page plane. This is the
    ///  byte/page capacity, not a guessed bound.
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
    /// allocations, which differ per rank of a tensor-parallel world. The
    /// persistent checkpoint tier names one shard per span for the whole world,
    /// so its file name and chain use this value; the per-rank domain stays in
    /// the shard's header and is checked there. Tokens are excluded from the
    /// domain, so an empty span is the same domain as the live prompt's.
    pub(crate) fn world_domain_digest(&self, render: RenderIdentity) -> [u8; 32] {
        self.package_key(Vec::new(), render).domain_digest()
    }

    /// Every package fact both [`Self::key`] and [`Self::world_domain_digest`]
    /// share, before the mapped weights identity.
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
///
/// Only a generation route can enter the world's ordered launch stream, so only
/// it is the untagged cohort: its launch identities carry
/// `UNTAGGED_WAVE`, which no tagged wave can pair, and the gate parks until the
/// deadline. A non-generation route launches nothing, takes no gate entry and no
/// plan key, and is served on the rank as before — the world front reads
/// `/internal/record`, `/v1/models`, `/metrics` and `/health` from exactly
/// these ports, and a rank that refused them would abort the world on the first
/// successful cohort.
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

/// [`select_prefix`] for an admission that carries `dense_reader`: under the
/// cohort mask its prefill must stage a sidecar, so a dense-staged entry is a
/// miss ([`prefix_eligible_for`]). With the mask off the argument is false and
/// the ordinary rule applies.
pub(crate) fn select_prefix_for(
    cached: &std::collections::VecDeque<CachedPrefix>,
    live: &PackageIdentity,
    prompt_len: usize,
    budget: u32,
    page_tokens: usize,
    reader: crate::prefix_cache::ContinuationMode,
    dense_reader: bool,
) -> PrefixLookup {
    select_prefix_preferred_for(
        cached,
        live,
        prompt_len,
        budget,
        page_tokens,
        reader,
        dense_reader,
        None,
    )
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
    prefix_eligible_for(entry, live, prompt_len, page_tokens, reader, false)
}

pub(crate) fn prefix_eligible_for(
    entry: &CachedPrefix,
    live: &PackageIdentity,
    prompt_len: usize,
    page_tokens: usize,
    _reader: crate::prefix_cache::ContinuationMode,
    dense_reader: bool,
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
    // below is what requires the suffix token.
    if len >= prompt_len {
        return Err(None);
    }
    match entry.key.continues(live) {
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
    if !ember_core::stage::hit_is_whole(len as u64, prompt_len, page_tokens as u64, false)
        || stored == 0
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
        preferred,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn select_prefix_preferred_for(
    cached: &std::collections::VecDeque<CachedPrefix>,
    live: &PackageIdentity,
    prompt_len: usize,
    _budget: u32,
    page_tokens: usize,
    reader: crate::prefix_cache::ContinuationMode,
    dense_reader: bool,
    preferred: Option<usize>,
) -> PrefixLookup {
    let mut best: Option<(usize, usize)> = None;
    // A miss's reason must describe the entry the request actually continued,
    // not whichever unrelated deque tail was scanned last. Score every refusal
    // by the shared token prefix and, on a tie, by how specific the reason is.
    let mut refusal: Option<(usize, u8, &'static str)> = None;
    {
        let mut consider = |entry: &CachedPrefix, reason: &'static str| {
            let common = entry
                .key
                .prefix
                .tokens
                .iter()
                .zip(live.prefix.tokens.iter())
                .take_while(|(cached, live)| cached == live)
                .count();
            let rank = refusal_rank(reason);
            if refusal
                .is_none_or(|(best_common, best_rank, _)| (common, rank) > (best_common, best_rank))
            {
                refusal = Some((common, rank, reason));
            }
        };
        if let Some(index) = preferred {
            if let Some(entry) = cached.get(index) {
                match prefix_eligible_for(
                    entry,
                    live,
                    prompt_len,
                    page_tokens,
                    reader,
                    dense_reader,
                ) {
                    Ok(len) => best = Some((index, len)),
                    Err(Some(reason)) => consider(entry, reason),
                    Err(None) => {}
                }
            }
        }
        for (index, entry) in cached.iter().enumerate() {
            match prefix_eligible_for(entry, live, prompt_len, page_tokens, reader, dense_reader) {
                Ok(len) => {
                    // A tie keeps the first entry, matching the pre-index scan.
                    if best.is_none_or(|(_, longest)| len > longest) {
                        best = Some((index, len));
                    }
                }
                Err(Some(reason)) => consider(entry, reason),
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
/// * the next turn re-renders the assistant message from the client's history,
///   and Ember's recipe emits the **closed** marker there
///   (`</think>`) while the generation prompt opened the block (`<think>`),
///   when the client dropped `reasoning_content` client 18.14.2's default for a
///   non-loopback provider); a renderer that follows the official replay bytes
///   also emits the closed marker at the position of the open one;
/// * `tool_choice: "required"` (or a named choice) appends a forced call-block
///   prefix after the marker (`dsml::encode_text`), so the last prompt token is
///   neither the marker nor the header, and a fixed reserve derived from the
///   header position would overshoot.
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
pub(crate) fn session_store_tokens(
    ids: &[u32],
    boundary: usize,
    session_boundary: usize,
    page_tokens: usize,
) -> Option<Vec<u32>> {
    let page = page_tokens.max(1);
    if boundary == 0
        || boundary > session_boundary
        || !boundary.is_multiple_of(page)
        || boundary >= ids.len()
    {
        return None;
    }
    Some(ids[..boundary].to_vec())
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
    entry.key.domain_digest() == key.domain_digest()
        && entry.key.prefix.render == key.prefix.render
        && entry.key.span() <= tokens.len()
        && tokens.starts_with(entry.key.prefix.tokens.as_slice())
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
    cached
        .iter()
        .filter(|entry| {
            entry.in_chain()
                && !entry.poisoned
                && entry.lease.is_some()
                && !entry.pages.is_empty()
                && entry.key.span() < tokens.len()
                && entry.key.span() < key.span()
                // A speculative row may only continue a speculative row: the
                // row it stages is the speculative prefill's block base, and a
                // dense row's draft regions were never written. A dense store
                // may continue either arm: a dense reader consumes only the
                // ordinary-execution bytes, which both rows hold.
                && (arm == crate::prefix_cache::StateArm::Dense
                    || entry.arm == crate::prefix_cache::StateArm::Speculative)
                && same_session_lineage(entry, key, tokens)
        })
        .max_by_key(|entry| (entry.key.span(), entry.last_used, entry.seq))
        .map(|entry| entry.slot)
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
fn merge_oldest_interior(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    branch: i64,
    protect: &[i64],
    now_ms: u64,
    released: &mut Vec<CachedPrefix>,
) -> bool {
    let children = children_by_parent(cached);
    let mut best: Option<(bool, u64, u64, i64, i64)> = None;
    for index in chain_branch_members(cached, branch) {
        let entry = &cached[index];
        if entry.in_use || entry.is_head() || entry.lease.is_none() || protect.contains(&entry.slot)
        {
            continue;
        }
        let slot = entry.slot;
        let Some(kids) = children.get(&slot) else {
            continue;
        };
        if kids.len() != 1 {
            continue;
        }
        let child = kids[0];
        let key = (
            cache_entry_active(entry, now_ms),
            entry.last_used,
            entry.seq,
            slot,
            child,
        );
        if best.is_none_or(|current| (key.0, key.1, key.2) < (current.0, current.1, current.2)) {
            best = Some(key);
        }
    }
    let Some((_, _, _, slot, _)) = best else {
        return false;
    };
    merge_interior_slot(cached, slot, released)
}

/// Merge the checkpoint at `slot` into its only child. The child already names
/// every page the interior does (its composed list includes all ancestors), so
/// the merge moves only ownership: the child's lease absorbs the interior's
/// lease, the child is re-linked to the interior's parent, and the interior's
/// row is released. Returns false when the slots no longer agree.
fn merge_interior_slot(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    slot: i64,
    released: &mut Vec<CachedPrefix>,
) -> bool {
    let children = children_by_parent(cached);
    let Some(kids) = children.get(&slot) else {
        return false;
    };
    if kids.len() != 1 {
        return false;
    }
    let child = kids[0];
    let Some(index) = cached.iter().position(|entry| entry.slot == slot) else {
        return false;
    };
    let parent = cached[index].parent_slot();
    let Some(mut lease) = cached[index].lease.take() else {
        return false;
    };
    let Some(child_index) = cached.iter().position(|entry| entry.slot == child) else {
        cached[index].lease = Some(lease);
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
    cached[child_index].link = Some(ChainLink { parent });
    let removed = cached.remove(index).expect("the interior index is live");
    released.push(removed);
    true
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
    let children = children_by_parent(cached);
    let parents = slot_parents(cached);
    let mut best: Option<(u64, u64, i64)> = None;
    for entry in cached.iter() {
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
        let Some(kids) = children.get(&entry.slot) else {
            continue;
        };
        if kids.len() != 1 {
            continue;
        }
        // A branch root's parent is a head; the ladder replays the first turn.
        if parents
            .get(&entry.slot)
            .copied()
            .flatten()
            .is_some_and(|parent| parents.get(&parent).copied().flatten().is_none())
        {
            continue;
        }
        if reserved.contains(&entry.slot) || !usable(entry.slot) {
            continue;
        }
        let key = (entry.last_used, entry.seq, entry.slot);
        if best.is_none_or(|current| (key.0, key.1) < (current.0, current.1)) {
            best = Some(key);
        }
    }
    let Some((_, _, slot)) = best else {
        return false;
    };
    merge_interior_slot(cached, slot, released)
}

/// Retire one checkpoint of `branch` to make room: an interior merge first,
/// then the least-recently used leaf that is neither the branch root nor the
/// checkpoint being stored (`protect`). Both steps prefer a checkpoint outside
/// [`CACHE_ACTIVE_WINDOW_MS`]. Returns false when every candidate is pinned or
/// protected.
fn retire_chain_checkpoint(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    branch: i64,
    protect: &[i64],
    now_ms: u64,
    released: &mut Vec<CachedPrefix>,
) -> bool {
    if merge_oldest_interior(cached, branch, protect, now_ms, released) {
        return true;
    }
    let children = slots_with_children(cached);
    let victim = chain_branch_members(cached, branch)
        .into_iter()
        .filter(|&index| {
            let entry = &cached[index];
            !entry.in_use
                && !entry.is_head()
                && !protect.contains(&entry.slot)
                && !children.contains(&entry.slot)
        })
        .min_by_key(|&index| {
            (
                cache_entry_active(&cached[index], now_ms),
                cached[index].last_used,
                cached[index].seq,
                cached[index].slot,
            )
        });
    let Some(index) = victim else {
        return false;
    };
    let removed = cached.remove(index).expect("the leaf index is live");
    released.push(removed);
    true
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
    let span = key.span();
    let page = page_tokens.max(1);
    if span == 0 {
        return StoreOutcome::EmptySpan;
    }
    if !span.is_multiple_of(page) {
        return StoreOutcome::NotAWholeSpan;
    }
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
    if slots_with_live_subtree(cached).contains(&slot) {
        return StoreOutcome::Rejected(crate::prefix_cache::CacheError::PinDuringEviction { slot });
    }
    let replaced = take_with_descendants(cached, |entry| entry.slot == slot);
    if !replaced.is_empty() {
        hook.invalidated(replaced.len() as u64);
        released.extend(replaced);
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
        if entry.lease.is_none()
            || entry.pages.is_empty()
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
    if owned_pages == 0 {
        return StoreOutcome::Rejected(crate::prefix_cache::CacheError::ChainLink);
    }
    // Capacity victims must not be an ancestor of this checkpoint: its
    // advertised span names their pages. The budget's merge may take any
    // interior in this conversation's branch (including this checkpoint's
    // direct parent, whose lease then moves into this child); the shared head
    // and the branch root are protected separately below.
    let protect = match parent {
        Some(index) => chain_ancestors(cached, cached[index].slot),
        None => Vec::new(),
    };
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
        let mut victims: Vec<i64> = Vec::new();
        if projected > capacity {
            // An entry outside the active window is taken before any active
            // one; within each class the deterministic LRU key orders the
            // leaves. A short list is the typed pinned-capacity refusal.
            let children = slots_with_children(cached);
            let mut candidates: Vec<(bool, u64, u64, i64, u64)> = cached
                .iter()
                .filter(|entry| {
                    !entry.in_use
                        && !children.contains(&entry.slot)
                        && !protect.contains(&entry.slot)
                })
                .map(|entry| {
                    (
                        cache_entry_active(entry, now_ms),
                        entry.last_used,
                        entry.seq,
                        entry.slot,
                        entry.pages(page),
                    )
                })
                .collect();
            candidates.sort_by_key(|(active, last_used, seq, slot, _)| {
                (*active, *last_used, *seq, *slot)
            });
            victims.clear();
            for (_, _, _, slot, pages) in candidates {
                if projected <= capacity {
                    break;
                }
                projected = projected.saturating_sub(pages);
                victims.push(slot);
            }
            if projected > capacity {
                return StoreOutcome::Rejected(
                    crate::prefix_cache::CacheError::PinDuringEviction { slot },
                );
            }
        }
        for victim in victims {
            if let Some(index) = cached.iter().position(|entry| entry.slot == victim) {
                let removed = cached.remove(index).expect("the leaf index is live");
                released.push(removed);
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
    let link = Some(ChainLink {
        parent: parent.map(|index| cached[index].slot),
    });
    *next_seq += 1;
    let seq = *next_seq;
    let chain = std::sync::Arc::new(crate::session_cache::BlockChain::new(
        page,
        key.domain_digest(),
        key.prefix.tokens.as_slice(),
    ));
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
    // candidate.
    if let Some(branch) = chain_branch_root(cached, slot) {
        let protect = [branch, slot];
        while chain_branch_members(cached, branch).len() > budget {
            if !retire_chain_checkpoint(cached, branch, &protect, now_ms, released) {
                break;
            }
            hook.evicted();
        }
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
    let mut removed: Vec<CachedPrefix> = Vec::new();
    let mut dropped_slots: std::collections::HashSet<i64> = std::collections::HashSet::new();
    let mut kept = std::collections::VecDeque::with_capacity(cached.len());
    while let Some(entry) = cached.pop_front() {
        if select(&entry)
            || entry
                .parent_slot()
                .is_some_and(|p| dropped_slots.contains(&p))
        {
            dropped_slots.insert(entry.slot);
            removed.push(entry);
        } else {
            kept.push_back(entry);
        }
    }
    *cached = kept;
    // A descendant may precede its parent in deque order; repeat until stable.
    loop {
        let mut again = std::collections::VecDeque::with_capacity(cached.len());
        let mut changed = false;
        while let Some(entry) = cached.pop_front() {
            if entry
                .parent_slot()
                .is_some_and(|p| dropped_slots.contains(&p))
            {
                dropped_slots.insert(entry.slot);
                removed.push(entry);
                changed = true;
            } else {
                again.push_back(entry);
            }
        }
        *cached = again;
        if !changed {
            break;
        }
    }
    removed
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
    entry.key = key;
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
    entry.chain = Some(std::sync::Arc::new(crate::session_cache::BlockChain::new(
        page,
        entry.key.domain_digest(),
        entry.key.prefix.tokens.as_slice(),
    )));
    // Drop unpinned predecessor copies after the extension commits. The long
    // entry keeps its new snapshot slot; every predecessor slot is distinct.
    let mut index = 0;
    while index < cached.len() {
        if cached[index].slot != snapshot_slot && predecessors.contains(&cached[index].slot) {
            released.push(cached.remove(index).expect("index is live"));
        } else {
            index += 1;
        }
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
    admitted_lookup_for(boot, cached, ids, render, budget, page_tokens, false)
}

/// [`admitted_lookup`] for an admission that carries `dense_reader`: under the
/// cohort mask its prefill must stage a sidecar, so a dense-staged entry is a
/// miss ([`prefix_eligible_for`]). With the mask off the ordinary rule applies.
pub(crate) fn admitted_lookup_for(
    boot: &PrefixBoot,
    cached: &std::collections::VecDeque<CachedPrefix>,
    ids: &[u32],
    render: RenderIdentity,
    budget: u32,
    page_tokens: usize,
    dense_reader: bool,
) -> PrefixLookup {
    if let Some(reason) = boot.unknown_reason() {
        return PrefixLookup {
            index: None,
            reason,
        };
    }
    let live = boot.key(ids.to_vec(), render);
    select_prefix_for(
        cached,
        &live,
        ids.len(),
        budget,
        page_tokens,
        boot.mode,
        dense_reader,
    )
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
        ids,
        render,
        budget,
        page_tokens,
        false,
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
#[allow(clippy::too_many_arguments)]
pub(crate) fn admitted_lookup_with_session_for(
    boot: &PrefixBoot,
    cached: &std::collections::VecDeque<CachedPrefix>,
    ids: &[u32],
    render: RenderIdentity,
    budget: u32,
    page_tokens: usize,
    dense_reader: bool,
    session: Option<&mut crate::session_cache::SessionIndex>,
    chain: Option<std::sync::Arc<crate::session_cache::BlockChain>>,
) -> PrefixLookup {
    if let Some(reason) = boot.unknown_reason() {
        return PrefixLookup {
            index: None,
            reason,
        };
    }
    let live = boot.key(ids.to_vec(), render);
    let preferred = match session {
        Some(index) => {
            let chain_page = page_tokens.max(1);
            let chain = chain.unwrap_or_else(|| {
                std::sync::Arc::new(crate::session_cache::BlockChain::new(
                    chain_page,
                    live.domain_digest(),
                    ids,
                ))
            });
            debug_assert_eq!(chain.block_tokens(), chain_page);
            debug_assert_eq!(chain.domain(), live.domain_digest());
            index
                .match_longest(&chain, 0)
                .and_then(|hit| cached.iter().position(|entry| entry.slot == hit.id as i64))
        }
        None => None,
    };
    select_prefix_preferred_for(
        cached,
        &live,
        ids.len(),
        budget,
        page_tokens,
        boot.mode,
        dense_reader,
        preferred,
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

/// Insert one stored span, enforcing capacity in whole KV pages.
///
/// A previous entry naming the same snapshot row loses its state to this
/// request's snapshot: that is an ownership invalidation, counted in
/// `invalidations`, not a policy eviction. A capacity victim is the
/// least-recently used unpinned entry; a pinned-only candidate set refuses the
/// store instead of over-committing. Capacity removals are evictions and are
/// counted as such.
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
    let span = key.span();
    if span == 0 {
        return StoreOutcome::EmptySpan;
    }
    let pages = (span as u64).div_ceil(page_tokens.max(1) as u64);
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
    let dropped = take_matching(cached, |entry| entry.slot == slot);
    let invalidated = dropped.len();
    released.extend(dropped);
    if invalidated > 0 {
        hook.invalidated(invalidated as u64);
    }
    // Choose every victim first, then remove them. A refused store must not
    // have evicted the entries it needed to make room: the old loop removed
    // one unpinned entry per iteration and could still return
    // `PinDuringEviction`, leaving the cache smaller for a request that was
    // answered from a full prefill.
    let mut victims: Vec<usize> = Vec::new();
    if let Some(capacity) = capacity_pages {
        let resident: u64 = cached.iter().map(|entry| entry.pages(page_tokens)).sum();
        let mut projected = resident;
        let mut candidates: Vec<(bool, u64, u64, i64, usize)> = cached
            .iter()
            .enumerate()
            .filter(|(_, entry)| !entry.in_use)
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
        candidates
            .sort_by_key(|(active, last_used, seq, slot, _)| (*active, *last_used, *seq, *slot));
        for (_, _, _, _, index) in candidates {
            if projected.saturating_add(pages) <= capacity {
                break;
            }
            projected = projected.saturating_sub(cached[index].pages(page_tokens));
            victims.push(index);
        }
        if projected.saturating_add(pages) > capacity {
            return StoreOutcome::Rejected(crate::prefix_cache::CacheError::PinDuringEviction {
                slot,
            });
        }
    }
    // The candidate list is in LRU order, not deque order. Remove by descending
    // index so every saved index still names its original entry.
    victims.sort_unstable();
    for index in victims.into_iter().rev() {
        released.push(cached.remove(index).expect("victim index is live"));
        hook.evicted();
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
    let chain = std::sync::Arc::new(crate::session_cache::BlockChain::new(
        page_tokens.max(1),
        key.domain_digest(),
        key.prefix.tokens.as_slice(),
    ));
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
///
/// At the head (`6d805ac`) a decode-step failure returned through
/// `?`: every live lane kept its source prefix pinned and its snapshot row
/// reserved, its client got no response, and the next request could answer
/// `503 page_lease_busy` or `503 snapshot_capacity` until restart. added the
/// lane-lease release; this seam also answers the wave's rows. `held` rows still
/// own a pending-job permit (the permit is released when the row leaves the
/// queue for admission), so the abort releases those too.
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
    // The cache entry owns ceil(prefix / page) whole pages: a prefix that ends
    // inside a page still owns that page's earlier KV bytes, so the clear must
    // start at the next page, not at the page containing the last cached token.
    let restored = prefix_len.div_ceil(page_tokens.max(1));
    let start = restored.min(window.len());
    &window[start..]
}

/// The device half of a lease clear: fence, memset every id in every plane,
/// fence, and report the unique page count.
pub(crate) fn strict_clear_ids_with<D: crate::session::KvClearDevice + ?Sized>(
    device: &D,
    stream: u64,
    planes: &[crate::session::KvPlane],
    ids: &[i32],
) -> Result<u64> {
    if ids.is_empty() {
        return Ok(0);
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
    if ids.is_empty() {
        return Ok(0);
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
    let ids: Vec<i32> = alias.map(|page| page as i32).collect();
    device
        .fence_stream(stream)
        .context("fencing a released snapshot alias")?;
    let cleared = crate::session::clear_kv_page_ids_with(device, planes, &ids)?;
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
    let restored = lane
        .resume
        .prefix_len
        .div_ceil(page_tokens.max(1))
        .min(lane.pages.len());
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
mod tests {
    use super::*;
    use crate::prefix_cache::ContinuationMode;
    use crate::serve::tests::{
        cached, continuation_hit_serving, declare_restore_graph, identity_for, store_pooled_entry,
        synthetic_span, test_boot,
    };

    /// A speculative store must not choose a dense-staged checkpoint as its
    /// chain parent.
    ///
    /// The row a speculative prefill stages is the speculative block base; a
    /// dense row's draft regions were never written. Linking the two trips
    /// `insert_checkpoint_releasing`'s arm invariant, so the parent search must
    /// skip a dense row for a speculative store. A dense store may still
    /// continue either arm: it consumes only the ordinary-execution bytes both
    /// rows hold.
    #[test]
    fn a_speculative_store_never_chains_under_a_dense_row() {
        const PAGE: usize = 16;
        #[allow(clippy::too_many_arguments)]
        fn store(
            cached: &mut std::collections::VecDeque<CachedPrefix>,
            pool: &PagePool,
            boot: &PrefixBoot,
            tokens: &[u32],
            slot: i64,
            parent: Option<i64>,
            arm: crate::prefix_cache::StateArm,
            seq: &mut u64,
            hook: &mut ServingPrefixHook,
            released: &mut Vec<CachedPrefix>,
        ) {
            assert!(tokens.len().is_multiple_of(PAGE));
            let mut lease = pool.lease(tokens.len() / PAGE).expect("the window lease");
            let page_ids: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
            let offset = parent
                .and_then(|slot| cached.iter().find(|entry| entry.slot == slot))
                .map_or(0, |entry| entry.stored_pages);
            let key = boot.key(
                tokens.to_vec(),
                prefix_render(false, &ember_core::RenderOptions::default()),
            );
            assert_eq!(
                insert_checkpoint_releasing(
                    cached,
                    PAGE,
                    None,
                    0,
                    key,
                    slot,
                    parent,
                    0,
                    page_ids,
                    Some(&mut lease),
                    offset,
                    tokens.len(),
                    arm,
                    CHECKPOINTS_PER_CONVERSATION,
                    seq,
                    hook,
                    released,
                ),
                StoreOutcome::Stored
            );
        }

        let pool = PagePool::new(16);
        let boot = test_boot(0x11, PAGE as u32);
        let mut cached = std::collections::VecDeque::new();
        let mut hook = ServingPrefixHook::new();
        let mut seq = 0u64;
        let mut released = Vec::new();
        let dense_head: Vec<u32> = (0..32).collect();
        let dense_child: Vec<u32> = (0..48).collect();
        let spec_head: Vec<u32> = (0..16).collect();
        store(
            &mut cached,
            &pool,
            &boot,
            &dense_head,
            1,
            None,
            crate::prefix_cache::StateArm::Dense,
            &mut seq,
            &mut hook,
            &mut released,
        );
        store(
            &mut cached,
            &pool,
            &boot,
            &dense_child,
            2,
            Some(1),
            crate::prefix_cache::StateArm::Dense,
            &mut seq,
            &mut hook,
            &mut released,
        );
        store(
            &mut cached,
            &pool,
            &boot,
            &spec_head,
            3,
            None,
            crate::prefix_cache::StateArm::Speculative,
            &mut seq,
            &mut hook,
            &mut released,
        );
        let next: Vec<u32> = (0..64).collect();
        let key = boot.key(
            next.clone(),
            prefix_render(false, &ember_core::RenderOptions::default()),
        );
        assert_eq!(
            chain_parent_slot(&cached, &key, &next, crate::prefix_cache::StateArm::Dense),
            Some(2),
            "a dense store takes the longest predecessor, whatever its arm"
        );
        assert_eq!(
            chain_parent_slot(
                &cached,
                &key,
                &next,
                crate::prefix_cache::StateArm::Speculative
            ),
            Some(3),
            "a speculative store skips the longer dense row for its own arm"
        );
        released.extend(cached.drain(..).filter(|entry| entry.slot == 3));
        assert_eq!(
            chain_parent_slot(
                &cached,
                &key,
                &next,
                crate::prefix_cache::StateArm::Speculative
            ),
            None,
            "with no same-arm predecessor a speculative store starts its own chain"
        );
    }

    /// A capacity eviction takes a checkpoint outside the active window before
    /// one a conversation touched a moment ago, even when the LRU clock says
    /// the cold entry is newer.
    #[test]
    fn a_capacity_eviction_takes_a_cold_checkpoint_before_a_hot_one() {
        const PAGE: usize = 16;
        let pool = PagePool::new(8);
        let boot = test_boot(0x11, PAGE as u32);
        let mut cached = std::collections::VecDeque::new();
        let mut hook = ServingPrefixHook::new();
        let mut seq = 0u64;
        let mut released = Vec::new();
        let mut store = |tokens: &[u32], slot: i64, now_ms: u64| {
            let key = boot.key(
                tokens.to_vec(),
                prefix_render(false, &ember_core::RenderOptions::default()),
            );
            let mut lease = pool.lease(1).expect("one page");
            let pages: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
            assert_eq!(
                insert_checkpoint_releasing(
                    &mut cached,
                    PAGE,
                    None,
                    now_ms,
                    key,
                    slot,
                    None,
                    0,
                    pages,
                    Some(&mut lease),
                    0,
                    1,
                    crate::prefix_cache::StateArm::Dense,
                    CHECKPOINTS_PER_CONVERSATION,
                    &mut seq,
                    &mut hook,
                    &mut released,
                ),
                StoreOutcome::Stored
            );
        };
        store(&(0..16).collect::<Vec<u32>>(), 1, 1_000);
        store(&(100..116).collect::<Vec<u32>>(), 2, 99_500);
        // `cached[0]` is the hot entry and `cached[1]` the cold one. The hot
        // entry is older in the LRU clock; only the activity window
        // distinguishes them, and the cold one must be the victim.
        cached[0].last_used = 1;
        cached[1].last_used = 100;
        assert!(cache_entry_active(&cached[0], 100_000));
        assert!(!cache_entry_active(&cached[1], 100_000));

        let now_ms = 100_000;
        let key = boot.key(
            (200..216).collect::<Vec<u32>>(),
            prefix_render(false, &ember_core::RenderOptions::default()),
        );
        let mut lease = pool.lease(1).expect("one page");
        let pages: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
        released.clear();
        assert_eq!(
            insert_checkpoint_releasing(
                &mut cached,
                PAGE,
                Some(2),
                now_ms,
                key,
                3,
                None,
                0,
                pages,
                Some(&mut lease),
                0,
                1,
                crate::prefix_cache::StateArm::Dense,
                CHECKPOINTS_PER_CONVERSATION,
                &mut seq,
                &mut hook,
                &mut released,
            ),
            StoreOutcome::Stored
        );
        assert_eq!(
            released.iter().map(|entry| entry.slot).collect::<Vec<_>>(),
            vec![1],
            "the cold checkpoint is the victim, not the hot one"
        );
        let slots: Vec<i64> = cached.iter().map(|entry| entry.slot).collect();
        assert!(
            slots.contains(&2),
            "the recently active checkpoint survives"
        );
    }

    /// The per-branch budget merges a cold interior checkpoint before a hot
    /// one, even when the hot interior is older in the LRU clock, and never
    /// touches a sibling branch under the same shared head.
    #[test]
    fn the_branch_budget_merges_a_cold_interior_before_a_hot_one() {
        const PAGE: usize = 16;
        const BUDGET: usize = 4;
        let pool = PagePool::new(64);
        let boot = test_boot(0x11, PAGE as u32);
        let mut cached: std::collections::VecDeque<CachedPrefix> =
            std::collections::VecDeque::new();
        let mut hook = ServingPrefixHook::new();
        let mut seq = 0u64;
        let mut released = Vec::new();
        #[allow(clippy::too_many_arguments)]
        fn store(
            cached: &mut std::collections::VecDeque<CachedPrefix>,
            pool: &PagePool,
            boot: &PrefixBoot,
            tokens: &[u32],
            slot: i64,
            parent: Option<i64>,
            now_ms: u64,
            budget: usize,
            seq: &mut u64,
            hook: &mut ServingPrefixHook,
            released: &mut Vec<CachedPrefix>,
        ) {
            let key = boot.key(
                tokens.to_vec(),
                prefix_render(false, &ember_core::RenderOptions::default()),
            );
            let mut lease = pool.lease(tokens.len() / PAGE).expect("the span's pages");
            let pages: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
            let offset = parent
                .and_then(|slot| cached.iter().find(|entry| entry.slot == slot))
                .map_or(0, |entry| entry.stored_pages);
            assert_eq!(
                insert_checkpoint_releasing(
                    cached,
                    PAGE,
                    None,
                    now_ms,
                    key,
                    slot,
                    parent,
                    0,
                    pages,
                    Some(&mut lease),
                    offset,
                    tokens.len() / PAGE,
                    crate::prefix_cache::StateArm::Dense,
                    budget,
                    seq,
                    hook,
                    released,
                ),
                StoreOutcome::Stored
            );
        }
        let head: Vec<u32> = (0..16).collect();
        let span = |extra: u32, pages: u32| {
            let mut tokens = head.clone();
            tokens.extend(extra..extra + pages * 16);
            tokens
        };
        let a0 = span(0, 1);
        let a1 = span(0, 2);
        let a2 = span(0, 3);
        let a3 = span(0, 4);
        let a4 = span(0, 5);
        let b0 = span(100, 1);
        let b1 = span(100, 2);
        store(
            &mut cached,
            &pool,
            &boot,
            &head,
            1,
            None,
            1_000,
            BUDGET,
            &mut seq,
            &mut hook,
            &mut released,
        );
        for (tokens, slot, parent) in [
            (&a0, 2, 1),
            (&a1, 3, 2),
            (&a2, 4, 3),
            (&a3, 5, 4),
            (&b0, 6, 1),
            (&b1, 7, 6),
        ] {
            store(
                &mut cached,
                &pool,
                &boot,
                tokens,
                slot,
                Some(parent),
                1_000,
                BUDGET,
                &mut seq,
                &mut hook,
                &mut released,
            );
        }
        // Branch A is slots 2..=5 (four members, at its budget); branch B is
        // 6..=7. Slot 3 is hot, slot 4 is cold, slot 5 is hot. The next A store
        // leaves A one over budget, so the cold interior merges into its only
        // child. Branch B is a sibling and is not a candidate.
        for (slot, last_used) in [(3, 100), (4, 1), (5, 50)] {
            let at = cached
                .iter()
                .position(|entry| entry.slot == slot)
                .expect("the branch slot is resident");
            cached[at].last_used = last_used;
        }
        released.clear();
        store(
            &mut cached,
            &pool,
            &boot,
            &a4,
            8,
            Some(5),
            99_900,
            BUDGET,
            &mut seq,
            &mut hook,
            &mut released,
        );
        assert_eq!(cached.len(), BUDGET + 3, "head + A's four + B's two");
        assert_eq!(
            released.iter().map(|entry| entry.slot).collect::<Vec<_>>(),
            vec![4],
            "the cold interior in A merges; hot A and sibling B survive"
        );
        for slot in [2, 3, 5, 6, 7, 8] {
            assert!(
                cached.iter().any(|entry| entry.slot == slot),
                "slot {slot} survives"
            );
        }
    }

    /// A shared preamble's budget grows with its branches: four sessions that
    /// adopt one 4,096-token head each keep three turn checkpoints, where the
    /// flat eight-checkpoint budget would evict most of them.
    #[test]
    fn a_shared_preamble_keeps_each_branch_checkpoint() {
        const PAGE: usize = 128;
        const HEAD: usize = 4_096;
        const BUDGET: usize = 8;
        let pool = PagePool::new(512);
        let boot = test_boot(0x11, PAGE as u32);
        let mut cached: std::collections::VecDeque<CachedPrefix> =
            std::collections::VecDeque::new();
        let mut hook = ServingPrefixHook::new();
        let mut seq = 0u64;
        let mut released = Vec::new();
        let head: Vec<u32> = (0..HEAD as u32).collect();
        let mut store = |tokens: &[u32], slot: i64, parent: Option<i64>, now_ms: u64| {
            let key = boot.key(
                tokens.to_vec(),
                prefix_render(false, &ember_core::RenderOptions::default()),
            );
            let mut lease = pool.lease(tokens.len() / PAGE).expect("the span's pages");
            let pages: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
            let offset = parent
                .and_then(|slot| cached.iter().find(|entry| entry.slot == slot))
                .map_or(0, |entry| entry.stored_pages);
            assert_eq!(
                insert_checkpoint_releasing(
                    &mut cached,
                    PAGE,
                    None,
                    now_ms,
                    key,
                    slot,
                    parent,
                    0,
                    pages,
                    Some(&mut lease),
                    offset,
                    tokens.len() / PAGE,
                    crate::prefix_cache::StateArm::Dense,
                    BUDGET,
                    &mut seq,
                    &mut hook,
                    &mut released,
                ),
                StoreOutcome::Stored
            );
        };
        store(&head, 1, None, 1_000);
        let mut last_slots = Vec::new();
        for branch in 0..4i64 {
            let base = HEAD as u32 + (branch as u32) * 1_000;
            for turn in 0..3i64 {
                let slot = 10 + branch * 3 + turn;
                let parent = if turn == 0 { Some(1) } else { Some(slot - 1) };
                let mut tokens = head.clone();
                tokens.extend(base..base + (turn as u32 + 1) * PAGE as u32);
                store(&tokens, slot, parent, 2_000 + turn as u64);
                if turn == 2 {
                    last_slots.push(slot);
                }
            }
        }
        assert_eq!(
            cached.len(),
            13,
            "the shared preamble keeps four branches of three checkpoints"
        );
        for slot in last_slots {
            assert!(
                cached.iter().any(|entry| entry.slot == slot),
                "branch checkpoint {slot} survives the budget"
            );
        }
    }

    /// A shorter store beside a longer resident checkpoint is a new reusable
    /// boundary, not an equal-span duplicate.
    ///
    /// The C4 warm pass can have a conversation's later-boundary checkpoint
    /// resident when an earlier turn's store runs (a replay, a fork, or the
    /// other lane's turn. The old `entry.span() >= stored` test suppressed the
    /// shorter store, so the earlier prompt had no checkpoint even though its
    /// span was cached; `client-05#t2` after `client-05#t3` is that case. A prompt
    /// ending at the shorter span must restore it, while a longer prompt still
    /// takes the longer checkpoint.
    #[test]
    fn a_shorter_store_beside_a_longer_checkpoint_is_kept() {
        const PAGE: usize = 16;
        let mut serving = continuation_hit_serving(PAGE, 8);
        declare_restore_graph(&mut serving);
        let boot = serving.prefix_boot.clone().expect("prefix boot");
        let render = prefix_render(false, &serving.render);
        let long: Vec<u32> = (0..64).collect();
        let long_key = boot.key(long[..48].to_vec(), render);
        let mut long_lease = serving
            .kv_pool
            .as_ref()
            .expect("pool")
            .lease(4)
            .expect("long pages");
        let long_pages: Vec<i32> = long_lease
            .pages()
            .iter()
            .take(3)
            .map(|id| *id as i32)
            .collect();
        let mut released = Vec::new();
        assert_eq!(
            insert_checkpoint_releasing(
                &mut serving.cached,
                PAGE,
                None,
                0,
                long_key,
                1,
                None,
                0,
                long_pages,
                Some(&mut long_lease),
                0,
                4,
                StateArm::Dense,
                8,
                &mut serving.prefix_seq,
                &mut serving.prefix_hook,
                &mut released,
            ),
            StoreOutcome::Stored
        );
        assert_eq!(serving.cached[0].key.span(), 48);

        let mut short_lease = serving
            .kv_pool
            .as_ref()
            .expect("pool")
            .lease(4)
            .expect("short pages");
        let short_pages: Vec<i32> = short_lease
            .pages()
            .iter()
            .take(2)
            .map(|id| *id as i32)
            .collect();
        assert!(
            serving.prefix_store(
                &long,
                32,
                32,
                false,
                2,
                0,
                &short_pages,
                Some(&mut short_lease),
                4,
                StateArm::Dense,
                &[],
                false,
            ),
            "the shorter span stored beside the longer checkpoint"
        );
        assert_eq!(
            serving
                .metrics
                .session_store_suppressed
                .get("equal_span")
                .copied()
                .unwrap_or(0),
            0,
            "only an exact-span store is an equal-span duplicate"
        );
        assert_eq!(serving.cached.len(), 2, "the longer checkpoint survived");

        let short_prompt: Vec<u32> = (0..40).collect();
        let short_hit = serving
            .prefix_admit(
                PrefixRoute::ChatCompletions,
                &[],
                0,
                &short_prompt,
                8,
                false,
                false,
                &[],
                false,
                PrefixOwnership::Single,
                0,
                true,
            )
            .expect("the short prompt admits");
        assert_eq!(short_hit.resume.prefix_len, 32);
        serving.prefix_finish_hit(
            short_hit.ticket,
            short_hit.resume.prefix_len,
            short_hit.resume.prefix_slot,
            short_hit.resume.snapshot_slot,
        );

        let long_prompt: Vec<u32> = (0..64).collect();
        let long_hit = serving
            .prefix_admit(
                PrefixRoute::ChatCompletions,
                &[],
                0,
                &long_prompt,
                8,
                false,
                false,
                &[],
                false,
                PrefixOwnership::Single,
                0,
                true,
            )
            .expect("the long prompt admits");
        assert_eq!(long_hit.resume.prefix_len, 48);
    }

    /// A dense-staged checkpoint is restored under the dense arm.
    ///
    /// The continuation namespace is a boot fact, so both arms of one `--mtp`
    /// boot key the same entry — and the default one-lane schedule serves the
    /// first turn dense and the second speculative. What they stage differs: the
    /// dense arm runs ordinary execution (`Placement::execution_rows = 1`, no
    /// draft state), and the speculative restore reads the row as the
    /// continuation prefill wrote it. The admission therefore names the row's
    /// arm (`checkpoint_arm`), and the arm chooser forces the prefill dense
    /// (`ArmReason::DenseCheckpoint`) instead of refusing the checkpoint.
    #[test]
    fn a_dense_arm_checkpoint_restores_under_the_dense_checkpoint_arm() {
        let page = 16usize;
        let mut serving = continuation_hit_serving(page, 4);
        declare_restore_graph(&mut serving);
        let first: Vec<u32> = (0..80).collect();
        let store = serving.mtp_store_boundary(first.len(), synthetic_span(first.len(), page), 0);
        let _lease = store_pooled_entry(
            &mut serving,
            first[..store].to_vec(),
            1,
            store,
            8,
            StateArm::Dense,
        );
        let next: Vec<u32> = (0..96).collect();
        let hit = serving
            .prefix_admit(
                PrefixRoute::ChatCompletions,
                &[],
                0,
                &next,
                8,
                false,
                false,
                &[],
                false,
                PrefixOwnership::Single,
                0,
                true,
            )
            .expect("the dense continuation admits");
        assert_eq!(hit.resume.prefix_len, store, "the dense row restores");
        assert_eq!(
            hit.checkpoint_arm,
            Some(StateArm::Dense),
            "the hit names the arm the prefill must run"
        );
        serving.prefix_finish_hit(
            hit.ticket,
            hit.resume.prefix_len,
            hit.resume.prefix_slot,
            hit.resume.snapshot_slot,
        );

        // The same span staged by the speculative arm is a second candidate.
        // Selection keeps the first on a tie, and the freshly stored entry is
        // at the head of the deque, so a speculative admission now names it.
        let _lease = store_pooled_entry(
            &mut serving,
            first[..store].to_vec(),
            2,
            store,
            8,
            StateArm::Speculative,
        );
        let hit = serving
            .prefix_admit(
                PrefixRoute::ChatCompletions,
                &[],
                0,
                &next,
                8,
                false,
                false,
                &[],
                false,
                PrefixOwnership::Single,
                0,
                true,
            )
            .expect("the continuation admits");
        assert_eq!(hit.resume.prefix_len, store);
        assert_eq!(
            hit.resume.prefix_slot, 2,
            "the speculative-staged entry is the first same-span candidate"
        );
        assert_eq!(hit.checkpoint_arm, Some(StateArm::Speculative));
    }

    /// An `--mtp` boot stores a one-lane dense probe's checkpoint.
    ///
    /// The row holds ordinary-execution bytes; a one-lane admission that
    /// selects it is forced to the dense prefill (`ArmReason::DenseCheckpoint`),
    /// so the probe's span is not lost. The dense store attaches as a child of
    /// the shorter speculative entry (the conversation's head), not as a
    /// replacement for it.
    #[test]
    fn a_dense_arm_store_is_kept_for_the_dense_checkpoint_arm() {
        let page = 16usize;
        let ids: Vec<u32> = (0..64).collect();
        let span = synthetic_span(ids.len(), page);
        assert_eq!(span, 48, "the fixture needs a whole page and a suffix");
        let suppressed = |serving: &Serving, reason: &str| {
            serving
                .metrics
                .session_store_suppressed
                .get(reason)
                .copied()
                .unwrap_or(0)
        };
        let mut serving = continuation_hit_serving(page, 4);
        declare_restore_graph(&mut serving);
        // The conversation's head is a chain checkpoint: the dense probe must
        // attach under it, not replace it.
        let key = serving
            .prefix_boot
            .as_ref()
            .expect("prefix boot")
            .key(ids[..32].to_vec(), prefix_render(false, &serving.render));
        let mut head_lease = serving
            .kv_pool
            .as_ref()
            .expect("pool")
            .lease(8)
            .expect("head pages");
        let head_pages: Vec<i32> = head_lease
            .pages()
            .iter()
            .take(2)
            .map(|id| *id as i32)
            .collect();
        let mut released = Vec::new();
        assert_eq!(
            insert_checkpoint_releasing(
                &mut serving.cached,
                page,
                None,
                0,
                key,
                1,
                None,
                0,
                head_pages,
                Some(&mut head_lease),
                0,
                8,
                StateArm::Speculative,
                8,
                &mut serving.prefix_seq,
                &mut serving.prefix_hook,
                &mut released,
            ),
            StoreOutcome::Stored,
            "the conversation's speculative head stores"
        );
        assert_eq!(serving.cached[0].key.span(), 32);
        let mut lease = serving
            .kv_pool
            .as_ref()
            .expect("pool")
            .lease(4)
            .expect("suffix pages");
        let pages: Vec<i32> = lease.pages().iter().take(3).map(|id| *id as i32).collect();
        let dense = serving.prefix_store(
            &ids,
            span,
            span,
            false,
            2,
            0,
            &pages,
            Some(&mut lease),
            4,
            StateArm::Dense,
            &[],
            false,
        );
        assert!(dense, "a one-lane dense probe stores its checkpoint");
        assert_eq!(suppressed(&serving, "dense_arm"), 0);
        assert_eq!(
            serving.cached.len(),
            2,
            "the shorter head and the dense child"
        );
        assert_eq!(serving.cached[0].key.span(), 48);
        assert_eq!(serving.cached[0].arm, StateArm::Dense);

        // A one-lane admission reads the dense checkpoint and names the arm
        // its prefill must run.
        let next: Vec<u32> = (0..80).collect();
        let hit = serving
            .prefix_admit(
                PrefixRoute::ChatCompletions,
                &[],
                0,
                &next,
                8,
                false,
                false,
                &[],
                false,
                PrefixOwnership::Single,
                0,
                true,
            )
            .expect("the continuation admits");
        assert_eq!(hit.resume.prefix_len, 48);
        assert_eq!(hit.checkpoint_arm, Some(StateArm::Dense));
        serving.prefix_finish_hit(
            hit.ticket,
            hit.resume.prefix_len,
            hit.resume.prefix_slot,
            hit.resume.snapshot_slot,
        );

        // The speculative arm's own store at the same span is a second
        // checkpoint under the same head: the dense row cannot serve a
        // speculative prefill without forcing it dense, so the chain keeps one
        // child per arm.
        let mut lease = serving
            .kv_pool
            .as_ref()
            .expect("pool")
            .lease(4)
            .expect("suffix pages");
        let pages: Vec<i32> = lease.pages().iter().take(3).map(|id| *id as i32).collect();
        let spec = serving.prefix_store(
            &ids,
            span,
            span,
            false,
            3,
            0,
            &pages,
            Some(&mut lease),
            4,
            StateArm::Speculative,
            &[],
            false,
        );
        assert!(spec, "the speculative arm stores its own span");
        assert_eq!(serving.cached.len(), 3, "head plus one child per arm");
        assert_eq!(serving.cached[0].key.span(), 48);
        assert_eq!(serving.cached[0].arm, StateArm::Speculative);
    }

    /// A checkpoint longer than the prompt is skipped, not scored as the miss
    /// reason. Its common prefix is the whole prompt, so `refusal_rank` would
    /// let its generic `prefix` out-rank the pinned entry the request actually
    /// continues.
    #[test]
    fn a_longer_checkpoint_does_not_stamp_the_miss_reason() {
        let page = 16usize;
        let boot = test_boot(0x11, page as u32);
        let live_tokens: Vec<u32> = (0..32).collect();
        let live = identity_for(&boot, &live_tokens);
        let longer = cached(&(0..48).collect::<Vec<u32>>(), 9, 0, 4);
        let matching = CachedPrefix {
            in_use: true,
            ..cached(&live_tokens[..16], 10, 32, 4)
        };
        let entries = std::collections::VecDeque::from([longer, matching]);
        let lookup = select_prefix(
            &entries,
            &live,
            live_tokens.len(),
            8,
            page,
            ContinuationMode::Ordinary,
        );
        assert_eq!(lookup.index, None);
        assert_eq!(
            lookup.reason, "in_use",
            "the longer checkpoint's whole-prompt common prefix must not out-rank the pin"
        );
    }
}

#[cfg(test)]
mod planner_reference_tests {
    //! The linear scans replaced O(n²) walks; these references are the old
    //! walks, verbatim, so a refactor that changes a complete choice, a tie or
    //! a removal order fails here instead of only in a timing table.

    use super::*;
    use crate::serve::tests::{cached_for, test_boot};

    fn reference_idle_victim(
        cached: &std::collections::VecDeque<CachedPrefix>,
        now_ms: u64,
    ) -> Option<usize> {
        cached
            .iter()
            .enumerate()
            .filter(|(_, entry)| {
                !entry.in_use
                    && !cached
                        .iter()
                        .any(|other| other.parent_slot() == Some(entry.slot))
            })
            .min_by_key(|(_, entry)| {
                (
                    cache_entry_active(entry, now_ms),
                    entry.last_used,
                    entry.seq,
                    entry.slot,
                )
            })
            .map(|(index, _)| index)
    }

    fn reference_chain_root(
        cached: &std::collections::VecDeque<CachedPrefix>,
        slot: i64,
    ) -> Option<i64> {
        let mut current = slot;
        for _ in 0..cached.len().saturating_add(1) {
            let entry = cached.iter().find(|entry| entry.slot == current)?;
            match entry.parent_slot() {
                Some(parent) => current = parent,
                None => return Some(current),
            }
        }
        None
    }

    fn reference_chain_members(
        cached: &std::collections::VecDeque<CachedPrefix>,
        slot: i64,
    ) -> Vec<usize> {
        let Some(root) = reference_chain_root(cached, slot) else {
            return Vec::new();
        };
        cached
            .iter()
            .enumerate()
            .filter(|(_, entry)| reference_chain_root(cached, entry.slot) == Some(root))
            .map(|(index, _)| index)
            .collect()
    }

    fn reference_live_subtree(cached: &std::collections::VecDeque<CachedPrefix>) -> Vec<i64> {
        let mut blocked = Vec::new();
        for entry in cached.iter().filter(|entry| entry.in_use) {
            let mut current = Some(entry.slot);
            while let Some(slot) = current {
                if blocked.contains(&slot) {
                    break;
                }
                blocked.push(slot);
                current = cached
                    .iter()
                    .find(|entry| entry.slot == slot)
                    .and_then(CachedPrefix::parent_slot);
            }
        }
        blocked
    }

    fn reference_take_with_descendants(
        cached: &mut std::collections::VecDeque<CachedPrefix>,
        mut select: impl FnMut(&CachedPrefix) -> bool,
    ) -> Vec<CachedPrefix> {
        let mut removed: Vec<CachedPrefix> = Vec::new();
        let mut dropped_slots: Vec<i64> = Vec::new();
        let mut kept = std::collections::VecDeque::with_capacity(cached.len());
        while let Some(entry) = cached.pop_front() {
            if select(&entry)
                || entry
                    .parent_slot()
                    .is_some_and(|parent| dropped_slots.contains(&parent))
            {
                dropped_slots.push(entry.slot);
                removed.push(entry);
            } else {
                kept.push_back(entry);
            }
        }
        *cached = kept;
        loop {
            let mut again = std::collections::VecDeque::with_capacity(cached.len());
            let mut changed = false;
            while let Some(entry) = cached.pop_front() {
                if entry
                    .parent_slot()
                    .is_some_and(|parent| dropped_slots.contains(&parent))
                {
                    dropped_slots.push(entry.slot);
                    removed.push(entry);
                    changed = true;
                } else {
                    again.push_back(entry);
                }
            }
            *cached = again;
            if !changed {
                break;
            }
        }
        removed
    }

    /// A chain store whose children can precede their parents in deque order,
    /// with duplicate `last_used` values, active and idle entries, and two
    /// pinned subtrees.
    fn fixture() -> std::collections::VecDeque<CachedPrefix> {
        let boot = test_boot(0x11, 16);
        let parents = [
            None,
            Some(1),
            Some(2),
            Some(3),
            Some(1),
            None,
            Some(6),
            Some(7),
            None,
            Some(9),
            Some(10),
            Some(11),
        ];
        // 4 before 3, 8 before 7, 12 before 11: the descendant-precedes-parent
        // order the second removal pass exists for.
        let order = [1, 2, 4, 3, 5, 6, 8, 7, 9, 10, 12, 11];
        let mut cached = std::collections::VecDeque::new();
        for slot in order {
            let tokens: Vec<u32> = (0..32).map(|at| (slot as u32) * 100 + at).collect();
            let mut entry = cached_for(&boot, &tokens, slot, 0, 8);
            entry.link = Some(ChainLink {
                parent: parents[slot as usize - 1],
            });
            entry.last_used = (slot % 3) as u64;
            entry.seq = (slot % 4) as u64;
            entry.last_active_ms = if slot % 4 == 0 { 950 } else { 0 };
            entry.in_use = matches!(slot, 3 | 7);
            cached.push_back(entry);
        }
        cached
    }

    #[test]
    fn linear_chain_scans_keep_every_complete_choice_and_tie() {
        let cached = fixture();
        for now in [0u64, 1_000] {
            assert_eq!(
                idle_victim_index(&cached, now).map(|index| cached[index].slot),
                reference_idle_victim(&cached, now).map(|index| cached[index].slot),
                "victim choice changed at now_ms={now}"
            );
        }
        for slot in 1..=12 {
            assert_eq!(
                chain_root(&cached, slot),
                reference_chain_root(&cached, slot)
            );
            assert_eq!(
                chain_members(&cached, slot),
                reference_chain_members(&cached, slot),
                "member order changed for slot {slot}"
            );
        }
        assert_eq!(
            slots_with_live_subtree(&cached),
            reference_live_subtree(&cached),
            "a pinned subtree lost or gained a slot"
        );

        let boot = test_boot(0x11, 16);
        let hook = ServingPrefixHook::new();
        let view = prefix_metrics_view_from(&cached, 16, &boot, &hook);
        let mut resident_tokens = 0u64;
        for entry in &cached {
            let inherited = entry
                .parent_slot()
                .and_then(|slot| cached.iter().find(|parent| parent.slot == slot))
                .map_or(0, |parent| parent.key.span().min(entry.key.span()));
            resident_tokens += (entry.key.span() - inherited) as u64;
        }
        assert_eq!(view.entries, cached.len() as u64);
        assert_eq!(view.resident_tokens, resident_tokens);
        let mut sessions: Vec<(i64, u64)> = cached
            .iter()
            .map(|entry| (entry.slot, entry.key.span() as u64))
            .collect();
        sessions.sort_by_key(|(slot, _)| *slot);
        assert_eq!(view.sessions, sessions);
    }

    #[test]
    fn linear_removal_keeps_the_old_removal_order() {
        for (selected, expected) in [
            (3i64, vec![3i64, 4]),
            (2, vec![2, 3, 4]),
            (6, vec![6, 7, 8]),
            (1, vec![1, 2, 3, 5, 4]),
        ] {
            let mut fast = fixture();
            let mut reference = fixture();
            let fast_removed = take_with_descendants(&mut fast, |entry| entry.slot == selected);
            let reference_removed =
                reference_take_with_descendants(&mut reference, |entry| entry.slot == selected);
            assert_eq!(
                fast_removed
                    .iter()
                    .map(|entry| entry.slot)
                    .collect::<Vec<_>>(),
                expected,
                "fixture expectation for slot {selected}"
            );
            assert_eq!(
                fast_removed
                    .iter()
                    .map(|entry| entry.slot)
                    .collect::<Vec<_>>(),
                reference_removed
                    .iter()
                    .map(|entry| entry.slot)
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                fast.iter().map(|entry| entry.slot).collect::<Vec<_>>(),
                reference.iter().map(|entry| entry.slot).collect::<Vec<_>>()
            );
        }
    }
}
