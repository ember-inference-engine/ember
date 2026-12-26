//! Stage B/C cross-rank shared DP-EP host-tier lookup, concurrent publication
//! deduplication, and zero-copy `Arc<HostImage>` registry (david/ember#2008).
//!
//! Under DP-Attention + EP-MoE (`AttentionParallel::Dp`, `degree > 1`), every
//! rank holds identical full-width KV planes and continuation state rows for the
//! same `(world_domain, deployment_config, user_group)` [`BackingStoreKey`] —
//! across both `Wide` (`DP4-EP4`) and `Narrow` (`TP4-Attention + EP4-MoE`)
//! dual-mode execution. Sharing immutable [`HostImage`] payloads via [`Arc`]
//! lets any peer rank restore a returning user's checkpoint parked by another
//! rank (in parallel, zero-copy) without `W×` host-DRAM duplication or extra
//! CPU copies, while keeping every live byte charged to its parking rank's
//! existing [`super::HostTier`] budget.
//!
//! Stage C concurrent publication coordination:
//! - Ownership is keyed by a process-wide monotonic per-`HostTier` instance
//!   `owner_id` rather than raw rank index, so two tiers carrying the same rank
//!   index (in-process reboot or CPU fixtures) never withdraw each other on drop.
//! - [`SharedHostTier::try_claim_or_dedupe_park`] atomically checks committed
//!   entries and active in-flight peer parks (`inflight_parks`) under one lock
//!   and issues an RAII [`PublishClaimGuard`] that clears on drop/error,
//!   preventing `W×` redundant lockstep D2H gathers when multiple ranks evict
//!   the same shared-head or Narrow-mode checkpoint simultaneously.
//! - Cross-rank dedupe requires a peer `Full` image unless a compatible local
//!   resident base exists on the importing rank's GPU.
//!
//! Isolation guarantees:
//! - Strictly gated to same-process DP-EP worlds with `AttentionParallel::Dp`
//!   and `degree > 1`; TP4 and standalone single-rank boots never attach.
//! - World registry entries hold `Weak<RankWorld>` and prune dead worlds on
//!   every lookup, preventing memory leaks and pointer-ABA aliasing across tests.
//! - Peer candidates are only materialized onto a rank after strict 98-byte
//!   [`BackingStoreKey::matches`] validation and are rebound to that rank's
//!   local [`PrefixBoot`] key + [`BlockChain`] domain digest.

use super::*;
use crate::serve::session_reclaim::SessionKey;
use std::collections::hash_map::{Entry, RandomState};
use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{BuildHasher, Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// Per-process random seed derived once from [`RandomState`] so fast in-process
/// host-tier hash tables resist collision grinding without per-lookup SipHash.
#[inline]
fn process_hash_seed() -> u64 {
    static SEED: OnceLock<u64> = OnceLock::new();
    *SEED.get_or_init(|| RandomState::new().hash_one(0x9e37_79b9_7f4a_7c15u64))
}

#[inline]
fn mix64(acc: u64, word: u64) -> u64 {
    let z = (acc ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    z ^ (z >> 32)
}

#[inline]
fn mix_bytes(mut acc: u64, bytes: &[u8]) -> u64 {
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let word = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        acc = mix64(acc, word);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = [0u8; 8];
        tail[..rem.len()].copy_from_slice(rem);
        acc = mix64(acc, u64::from_le_bytes(tail));
    }
    mix64(acc, bytes.len() as u64)
}

/// Zero-`unsafe`, per-process seeded full-key hasher for host-tier lookup
/// tables (`[u8; 32]` origins, `u64` record/endpoint IDs, and 130-byte
/// [`SharedRecordKey`] pairs). Mixes every byte of every key in 8-byte chunks
/// plus tail and length so tail differences always diverge.
pub(super) struct SeededFastHasher(u64);

impl Hasher for SeededFastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        self.0 = mix_bytes(self.0, bytes);
    }

    #[inline]
    fn write_u32(&mut self, value: u32) {
        self.0 = mix64(self.0, u64::from(value));
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.0 = mix64(self.0, value);
    }

    #[inline]
    fn write_usize(&mut self, value: usize) {
        self.0 = mix64(self.0, value as u64);
    }
}

/// [`BuildHasher`] seeding every [`SeededFastHasher`] from the process seed.
#[derive(Clone, Copy, Default)]
pub(super) struct SeededFastBuildHasher;

impl BuildHasher for SeededFastBuildHasher {
    type Hasher = SeededFastHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        SeededFastHasher(process_hash_seed())
    }
}

pub(super) type Digest32Map<V> = HashMap<[u8; 32], V, SeededFastBuildHasher>;
pub(super) type FastU64Map<V> = HashMap<u64, V, SeededFastBuildHasher>;
pub(super) type FastU64Set = HashSet<u64, SeededFastBuildHasher>;

/// Small-buffer-optimized candidate ID bucket (zero heap allocation for 1–2
/// host checkpoints sharing the same endpoint digest).
#[derive(Debug, Clone)]
pub(super) enum HostIdBucket {
    One(u64),
    Two(u64, u64),
    Many(Vec<u64>),
}

impl HostIdBucket {
    #[inline]
    pub(super) fn push(&mut self, id: u64) {
        match self {
            Self::One(a) => *self = Self::Two(*a, id),
            Self::Two(a, b) => *self = Self::Many(vec![*a, *b, id]),
            Self::Many(vec) => vec.push(id),
        }
    }

    /// Remove one occurrence of `id`; returns `true` when the bucket becomes empty.
    #[inline]
    pub(super) fn remove(&mut self, id: u64) -> bool {
        match self {
            Self::One(a) => *a == id,
            Self::Two(a, b) => {
                if *a == id {
                    *self = Self::One(*b);
                } else if *b == id {
                    *self = Self::One(*a);
                }
                false
            }
            Self::Many(vec) => {
                if let Some(pos) = vec.iter().position(|&v| v == id) {
                    vec.swap_remove(pos);
                }
                match vec.as_slice() {
                    [] => true,
                    &[a] => {
                        *self = Self::One(a);
                        false
                    }
                    &[a, b] => {
                        *self = Self::Two(a, b);
                        false
                    }
                    _ => false,
                }
            }
        }
    }

    #[inline]
    pub(super) fn for_each(&self, mut f: impl FnMut(u64)) {
        match self {
            Self::One(a) => f(*a),
            Self::Two(a, b) => {
                f(*a);
                f(*b);
            }
            Self::Many(vec) => {
                for &id in vec {
                    f(id);
                }
            }
        }
    }
}

#[inline]
pub(super) fn plane_widths_fingerprint(planes: &[KvPlane]) -> u64 {
    let mut h = planes.len() as u64;
    for plane in planes {
        h = (h ^ plane.page_bytes).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h ^= h >> 32;
    }
    h
}

pub(super) type SharedValidationSig = ([u8; 32], bool, usize, usize, u64);

#[inline]
pub(super) fn boot_validation_fingerprint(
    boot: &PrefixBoot,
    page_tokens: usize,
    row_bytes: usize,
    planes: &[KvPlane],
) -> SharedValidationSig {
    let default_render = RenderIdentity {
        style: 0,
        thinking: false,
    };
    (
        boot.key(Vec::new(), default_render).domain_digest(),
        boot.unknown_reason().is_none(),
        page_tokens,
        row_bytes,
        plane_widths_fingerprint(planes),
    )
}

/// High-bit tag reserving candidate IDs `>= PEER_CANDIDATE_ID_BIT` for synced
/// cross-rank peer entries so they never collide with local monotonic record IDs.
pub(super) const PEER_CANDIDATE_ID_BIT: u64 = 1u64 << 63;

/// Canonical lookup key `(98-byte BackingStoreKey, 32-byte rank-neutral origin)`
/// preventing any cross-package, cross-config, or cross-tenant aliasing inside
/// a shared DP-EP host-tier registry.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) type SharedRecordKey = ([u8; 98], [u8; 32]);

/// Compact bijective internal key `(interned_backing_id, 32-byte origin)` (`36 B`
/// vs `130 B`), avoiding repeated 98-byte `BackingStoreKey` hashing and copying
/// across slot/inflight hash tables and `PublishClaimGuard`.
#[derive(Clone, Copy, PartialEq, Eq)]
struct CompactKey {
    backing_id: u32,
    origin: [u8; 32],
}

impl Hash for CompactKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u32(self.backing_id);
        state.write_u64(u64::from_le_bytes([
            self.origin[0],
            self.origin[1],
            self.origin[2],
            self.origin[3],
            self.origin[4],
            self.origin[5],
            self.origin[6],
            self.origin[7],
        ]));
        state.write_u64(u64::from_le_bytes([
            self.origin[8],
            self.origin[9],
            self.origin[10],
            self.origin[11],
            self.origin[12],
            self.origin[13],
            self.origin[14],
            self.origin[15],
        ]));
        state.write_u64(u64::from_le_bytes([
            self.origin[16],
            self.origin[17],
            self.origin[18],
            self.origin[19],
            self.origin[20],
            self.origin[21],
            self.origin[22],
            self.origin[23],
        ]));
        state.write_u64(u64::from_le_bytes([
            self.origin[24],
            self.origin[25],
            self.origin[26],
            self.origin[27],
            self.origin[28],
            self.origin[29],
            self.origin[30],
            self.origin[31],
        ]));
    }
}

type CompactKeyMap<V> = HashMap<CompactKey, V, SeededFastBuildHasher>;

const BACKING_LINEAR_LIMIT: usize = 8;

/// One slot inside [`BackingInterner`], reference-counted by live committed
/// slab slots and active [`PublishClaimGuard`] handles so departing tenants
/// reclaim both their `BackingStoreKey` and overflow-map entry immediately.
struct BackingSlot {
    key: Option<BackingStoreKey>,
    refs: u32,
}

/// Bijective, reference-counted interner mapping full 98-byte
/// [`BackingStoreKey`] identities to dense `u32` IDs. Single/dual-arm clusters
/// stay in an inline `<= 8` slice scan (zero 98-byte hashing); multi-tenant
/// clusters spill automatically to a seeded hash map for O(1) lookup, and free
/// slot IDs are recycled in O(1) as soon as their last reference drops.
struct BackingInterner {
    slots: Vec<BackingSlot>,
    free: Vec<u32>,
    live: usize,
    overflow: Option<HashMap<[u8; 98], u32, SeededFastBuildHasher>>,
}

impl BackingInterner {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
            live: 0,
            overflow: None,
        }
    }

    #[inline]
    fn get(&self, bk: BackingStoreKey) -> Option<u32> {
        if let Some(ref map) = self.overflow {
            return map.get(&bk.encoded_bytes()).copied();
        }
        for (i, slot) in self.slots.iter().enumerate() {
            if slot.key == Some(bk) {
                return Some(i as u32);
            }
        }
        None
    }

    #[inline]
    fn alloc_slot(&mut self, bk: BackingStoreKey) -> u32 {
        self.live += 1;
        if let Some(id) = self.free.pop() {
            let slot = &mut self.slots[id as usize];
            debug_assert!(slot.key.is_none() && slot.refs == 0);
            slot.key = Some(bk);
            slot.refs = 1;
            id
        } else {
            let id = u32::try_from(self.slots.len()).expect("backing interner id overflow");
            self.slots.push(BackingSlot {
                key: Some(bk),
                refs: 1,
            });
            id
        }
    }

    /// Intern `bk` and increment its live reference count by 1.
    #[inline]
    fn acquire(&mut self, bk: BackingStoreKey) -> u32 {
        if self.overflow.is_some() {
            let encoded = bk.encoded_bytes();
            if let Some(&id) = self.overflow.as_ref().unwrap().get(&encoded) {
                let slot = &mut self.slots[id as usize];
                slot.refs = slot
                    .refs
                    .checked_add(1)
                    .expect("backing interner refcount overflow");
                return id;
            }
            let id = self.alloc_slot(bk);
            self.overflow.as_mut().unwrap().insert(encoded, id);
            return id;
        }
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if slot.key == Some(bk) {
                slot.refs = slot
                    .refs
                    .checked_add(1)
                    .expect("backing interner refcount overflow");
                return i as u32;
            }
        }
        let id = self.alloc_slot(bk);
        if self.slots.len() > BACKING_LINEAR_LIMIT {
            let mut map =
                HashMap::with_capacity_and_hasher(self.slots.len() * 2, SeededFastBuildHasher);
            for (i, slot) in self.slots.iter().enumerate() {
                if let Some(key) = slot.key {
                    map.insert(key.encoded_bytes(), i as u32);
                }
            }
            self.overflow = Some(map);
        }
        id
    }

    /// Release one live reference to `id`, reclaiming its slot and overflow
    /// map entry when the refcount reaches zero.
    #[inline]
    fn release(&mut self, id: u32) {
        let slot = &mut self.slots[id as usize];
        debug_assert!(slot.refs > 0 && slot.key.is_some());
        slot.refs = slot.refs.saturating_sub(1);
        if slot.refs == 0 {
            let old_key = slot.key.take().expect("live backing slot must hold key");
            self.live = self.live.saturating_sub(1);
            if let Some(ref mut map) = self.overflow {
                map.remove(&old_key.encoded_bytes());
            }
            if self.live == 0 {
                self.slots.clear();
                self.free.clear();
                self.overflow = None;
                if self.slots.capacity() > BACKING_LINEAR_LIMIT * 4 {
                    self.slots.shrink_to(BACKING_LINEAR_LIMIT);
                    self.free.shrink_to(BACKING_LINEAR_LIMIT);
                }
            } else {
                self.free.push(id);
            }
        }
    }
}

/// Allocate a process-unique monotonic owner ID for one [`super::HostTier`]
/// instance so two tiers sharing a rank index never withdraw each other's
/// shared-directory ownership on teardown.
pub(super) fn alloc_owner_id() -> u64 {
    static NEXT_OWNER_ID: AtomicU64 = AtomicU64::new(1);
    NEXT_OWNER_ID.fetch_add(1, Ordering::Relaxed)
}

/// Public counter snapshot for DP-EP cross-rank shared host-tier observability.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SharedHostTierStats {
    /// Current count of validated peer candidates rebound into this rank's
    /// admission view.
    pub(crate) synced_peers: usize,
    /// Distinct peer entries rejected during sync validation (backing-key or
    /// geometry mismatch).
    pub(crate) rejected_peers: u64,
    /// Cumulative completed restores satisfied zero-copy from a peer rank.
    pub(crate) peer_restored: u64,
    /// Cumulative redundant D2H victim parks skipped because a peer already
    /// held or was actively parking a safe matching copy.
    pub(crate) peer_dedupe_skips: u64,
    /// Cumulative in-flight publish claims released without committing a
    /// checkpoint into the shared directory (e.g. local budget refusal or D2H
    /// gather error).
    pub(crate) aborted_inflight_claims: u64,
}

/// Immutable rank-neutral metadata + zero-copy [`Arc<HostImage>`] shared across
/// DP-EP ranks in the same world.
#[derive(Clone)]
pub(super) struct SharedHostEntry {
    pub(super) shared_id: u64,
    pub(super) origin: [u8; 32],
    pub(super) backing_key: BackingStoreKey,
    pub(super) pages_kind: RecordPages,
    pub(super) image: Arc<HostImage>,
    pub(super) tokens: crate::prefix_cache::PrefixTokens,
    pub(super) chain: Option<Arc<crate::session_cache::BlockChain>>,
    pub(super) render: RenderIdentity,
    pub(super) namespace: Option<crate::prefix_cache::CacheNamespace>,
    pub(super) arm: StateArm,
    pub(super) reply: bool,
    pub(super) stored_pages: usize,
    pub(super) page_count: usize,
    pub(super) writer: Option<(i64, i64)>,
    pub(super) last_used: u64,
    pub(super) last_active_ms: u64,
    pub(super) in_chain: bool,
    pub(super) stored_alloc: u64,
    pub(super) stored_turns: u64,
    pub(super) had_child: bool,
    pub(super) shared_or_forked: bool,
    pub(super) reused: bool,
    pub(super) session: Option<SessionKey>,
}

impl SharedHostEntry {
    fn from_record(shared_id: u64, record: &HostRecord, backing_key: BackingStoreKey) -> Self {
        let (in_chain, reply, stored_alloc, stored_turns, had_child, shared_or_forked, reused) =
            match record.meta.link.as_ref() {
                Some(link) => (
                    true,
                    link.reply,
                    link.stored_alloc,
                    link.stored_turns,
                    link.had_child,
                    link.shared_or_forked,
                    link.reused,
                ),
                None => (false, false, 0, 0, false, false, false),
            };
        Self {
            shared_id,
            origin: record.origin,
            backing_key,
            pages_kind: record.pages_kind,
            image: Arc::clone(&record.image),
            tokens: record.meta.key.prefix.tokens.clone(),
            chain: record.meta.chain.clone(),
            render: record.meta.key.prefix.render,
            namespace: record.meta.key.namespace.clone(),
            arm: record.meta.arm,
            reply,
            stored_pages: record.meta.stored_pages,
            page_count: record.meta.page_count,
            writer: record.meta.writer,
            last_used: record.meta.last_used,
            last_active_ms: record.meta.last_active_ms,
            in_chain,
            stored_alloc,
            stored_turns,
            had_child,
            shared_or_forked,
            reused,
            session: record.session.clone(),
        }
    }

    /// Materialize a rank-local stripped [`CachedPrefix`] rebound to `boot`'s
    /// local mapped-weights key and [`BlockChain`] domain digest so resident
    /// admission eligibility and block-hash prefilters match on the importing rank.
    ///
    /// Shares the underlying [`crate::prefix_cache::PrefixTokens`] `Arc` with
    /// zero token buffer copies, and reuses the published `Arc<BlockChain>`
    /// directly whenever `(block_tokens, domain_digest, token_len)` match.
    pub(super) fn rebind_meta(&self, boot: &PrefixBoot, page_tokens: usize) -> CachedPrefix {
        let mut key = boot.key_with_salt_tokens(self.tokens.clone(), self.render, None);
        key.namespace = self.namespace.clone();
        let block_tokens = page_tokens.max(1);
        let domain = key.domain_digest();
        let chain = match self.chain.as_ref() {
            Some(existing)
                if existing.block_tokens() == block_tokens
                    && existing.domain() == domain
                    && existing.tokens() == key.prefix.tokens.len() =>
            {
                Some(Arc::clone(existing))
            }
            _ => Some(Arc::new(crate::session_cache::BlockChain::new(
                block_tokens,
                domain,
                &key.prefix.tokens,
            ))),
        };
        let link = self.in_chain.then_some(ChainLink {
            parent: None,
            reply: self.reply,
            stored_alloc: self.stored_alloc,
            stored_turns: self.stored_turns,
            had_child: self.had_child,
            shared_or_forked: self.shared_or_forked,
            reused: self.reused,
        });
        CachedPrefix {
            key,
            slot: 0,
            page_base: 0,
            pages: Vec::new(),
            lease: None,
            stored_pages: self.stored_pages,
            page_count: self.page_count,
            snapshot_pages: 0..0,
            in_use: false,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: Some(self.origin),
            seq: 0,
            last_used: self.last_used,
            last_active_ms: self.last_active_ms,
            arm: self.arm,
            chain,
            link,
            writer: self.writer,
        }
    }
}

/// Rank-local view of one synced cross-rank peer candidate, retaining its
/// rebound [`CachedPrefix`] so [`Serving::host_candidates`] yields `&CachedPrefix`
/// directly with zero per-admission allocation or re-hashing.
pub(super) struct PeerCandidate {
    pub(super) id: u64,
    pub(super) shared_id: u64,
    pub(super) meta: CachedPrefix,
    pub(super) entry: Arc<SharedHostEntry>,
}

const PEER_VALIDATOR_CACHE_LIMIT: usize = 16;

/// Per-sync validator for incoming [`SharedHostEntry`] records.
///
/// Rejects foreign namespaces and mismatched KV/state geometry in O(1) with
/// zero allocations before touching SHA-256, and memoizes both
/// `PrefixBoot::world_domain_digest(render)` and
/// `BackingStoreKey::for_checkpoint(render, arm, namespace)` across the sync
/// batch so repeated peers sharing `(render, arm, namespace)` perform zero
/// redundant SHA-256 hashes or `PackageIdentity` allocations.
pub(super) struct PeerEntryValidator<'a> {
    boot: &'a PrefixBoot,
    raw_page_tokens: usize,
    page_tokens: usize,
    row_bytes: usize,
    kv_planes: &'a [KvPlane],
    world_domains: Vec<(RenderIdentity, [u8; 32])>,
    expected_keys: Vec<(
        RenderIdentity,
        StateArm,
        Option<crate::prefix_cache::CacheNamespace>,
        BackingStoreKey,
    )>,
    next_world_evict: usize,
    next_key_evict: usize,
}

impl<'a> PeerEntryValidator<'a> {
    pub(super) fn new(
        boot: &'a PrefixBoot,
        raw_page_tokens: usize,
        row_bytes: usize,
        kv_planes: &'a [KvPlane],
    ) -> Self {
        Self {
            boot,
            raw_page_tokens,
            page_tokens: raw_page_tokens.max(1),
            row_bytes,
            kv_planes,
            world_domains: Vec::new(),
            expected_keys: Vec::new(),
            next_world_evict: 0,
            next_key_evict: 0,
        }
    }

    fn world_domain_digest(&mut self, render: RenderIdentity) -> [u8; 32] {
        if let Some(&(_, digest)) = self.world_domains.iter().find(|&&(r, _)| r == render) {
            return digest;
        }
        let digest = self.boot.world_domain_digest(render);
        if self.world_domains.len() < PEER_VALIDATOR_CACHE_LIMIT {
            self.world_domains.push((render, digest));
        } else {
            self.world_domains[self.next_world_evict] = (render, digest);
            self.next_world_evict = (self.next_world_evict + 1) % PEER_VALIDATOR_CACHE_LIMIT;
        }
        digest
    }

    fn expected_backing_key(
        &mut self,
        render: RenderIdentity,
        arm: StateArm,
        namespace: Option<&crate::prefix_cache::CacheNamespace>,
    ) -> BackingStoreKey {
        let ns_str = namespace.map(crate::prefix_cache::CacheNamespace::as_str);
        if let Some(&(_, _, _, key)) = self.expected_keys.iter().find(|(r, a, cached_ns, _)| {
            *r == render
                && *a == arm
                && cached_ns
                    .as_ref()
                    .map(crate::prefix_cache::CacheNamespace::as_str)
                    == ns_str
        }) {
            return key;
        }
        let world_domain = self.world_domain_digest(render);
        let key = BackingStoreKey::for_checkpoint(
            world_domain,
            arm,
            self.raw_page_tokens,
            self.kv_planes.iter().map(|plane| plane.page_bytes),
            self.row_bytes,
            ns_str,
        );
        let entry = (render, arm, namespace.cloned(), key);
        if self.expected_keys.len() < PEER_VALIDATOR_CACHE_LIMIT {
            self.expected_keys.push(entry);
        } else {
            self.expected_keys[self.next_key_evict] = entry;
            self.next_key_evict = (self.next_key_evict + 1) % PEER_VALIDATOR_CACHE_LIMIT;
        }
        key
    }

    pub(super) fn is_valid(&mut self, entry: &SharedHostEntry) -> bool {
        if !self.boot.accepts_entry_namespace(entry.namespace.as_ref()) {
            return false;
        }
        if entry.image.page_tokens() as usize != self.page_tokens
            || entry.image.row_bytes() != self.row_bytes
        {
            return false;
        }
        let total_pages = entry.tokens.len() / self.page_tokens;
        if entry.page_count < total_pages
            || Some(entry.image.pages()) != entry.pages_kind.expected_image_pages(total_pages)
        {
            return false;
        }
        let plane_widths = entry.image.plane_widths();
        if plane_widths.len() != self.kv_planes.len()
            || !plane_widths
                .iter()
                .zip(self.kv_planes)
                .all(|(width, plane)| *width == plane.page_bytes)
        {
            return false;
        }
        let expected_key =
            self.expected_backing_key(entry.render, entry.arm, entry.namespace.as_ref());
        entry.backing_key.matches(&expected_key)
    }
}

const SLAB_NONE: u32 = u32::MAX;

/// Inline distinct-owner set with zero heap allocations for up to 4 concurrent
/// DP-EP rank owners (`DP4-EP4`), spilling cleanly to `Vec<u64>` above 4.
enum OwnerSet {
    Small { len: u8, ids: [u64; 4] },
    Many(Vec<u64>),
}

impl OwnerSet {
    #[inline]
    const fn single(owner_id: u64) -> Self {
        Self::Small {
            len: 1,
            ids: [owner_id, 0, 0, 0],
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        match self {
            Self::Small { len, .. } => *len == 0,
            Self::Many(vec) => vec.is_empty(),
        }
    }

    #[inline]
    fn contains(&self, owner_id: u64) -> bool {
        match self {
            Self::Small { len, ids } => ids[..usize::from(*len)].contains(&owner_id),
            Self::Many(vec) => vec.contains(&owner_id),
        }
    }

    /// O(1) check whether any owner `!= exclude_owner` is present: with `>= 2`
    /// distinct owners, at least one is guaranteed to differ from `exclude_owner`.
    #[inline]
    fn has_other(&self, exclude_owner: u64) -> bool {
        match self {
            Self::Small { len: 0, .. } => false,
            Self::Small { len: 1, ids } => ids[0] != exclude_owner,
            Self::Small { .. } => true,
            Self::Many(vec) => match vec.as_slice() {
                [] => false,
                &[only] => only != exclude_owner,
                _ => true,
            },
        }
    }

    #[inline]
    fn insert(&mut self, owner_id: u64) -> bool {
        match self {
            Self::Small { len, ids } => {
                let n = usize::from(*len);
                if ids[..n].contains(&owner_id) {
                    return false;
                }
                if n < 4 {
                    ids[n] = owner_id;
                    *len += 1;
                    return true;
                }
                let mut vec = Vec::with_capacity(8);
                vec.extend_from_slice(ids);
                vec.push(owner_id);
                *self = Self::Many(vec);
                true
            }
            Self::Many(vec) => {
                if vec.contains(&owner_id) {
                    return false;
                }
                vec.push(owner_id);
                true
            }
        }
    }

    #[inline]
    fn remove(&mut self, owner_id: u64) -> bool {
        match self {
            Self::Small { len, ids } => {
                let n = usize::from(*len);
                let Some(pos) = ids[..n].iter().position(|&id| id == owner_id) else {
                    return false;
                };
                let last = n - 1;
                ids[pos] = ids[last];
                ids[last] = 0;
                *len -= 1;
                true
            }
            Self::Many(vec) => {
                let Some(pos) = vec.iter().position(|&id| id == owner_id) else {
                    return false;
                };
                vec.swap_remove(pos);
                if vec.len() <= 4 {
                    let mut ids = [0u64; 4];
                    for (dst, &src) in ids.iter_mut().zip(vec.iter()) {
                        *dst = src;
                    }
                    *self = Self::Small {
                        len: vec.len() as u8,
                        ids,
                    };
                }
                true
            }
        }
    }
}

struct SharedSlot {
    key: CompactKey,
    entry: Arc<SharedHostEntry>,
    /// Per-`HostTier` instance owner IDs whose local `HostTier::records`
    /// currently own and budget this image.
    owners: OwnerSet,
    /// Intrusive doubly-linked MRU pointers (`SLAB_NONE` at list ends).
    mru_prev: u32,
    mru_next: u32,
}

struct SlabSlotEntry {
    gen: u32,
    slot: Option<SharedSlot>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct InflightPark {
    claim_id: u64,
    owner_id: u64,
    pages_kind: RecordPages,
}

/// Inline single-claim bucket eliminating heap `Vec` allocation on 99.9% of
/// concurrent park claims while supporting arbitrary multi-claim contention.
enum InflightBucket {
    One(InflightPark),
    Many(Vec<InflightPark>),
}

impl InflightBucket {
    #[inline]
    fn push(&mut self, claim: InflightPark) {
        match self {
            Self::One(first) => {
                let first_val = *first;
                *self = Self::Many(vec![first_val, claim]);
            }
            Self::Many(vec) => vec.push(claim),
        }
    }

    #[inline]
    fn update_kind(&mut self, claim_id: u64, pages_kind: RecordPages) {
        match self {
            Self::One(claim) => {
                if claim.claim_id == claim_id {
                    claim.pages_kind = pages_kind;
                }
            }
            Self::Many(vec) => {
                if let Some(claim) = vec.iter_mut().find(|c| c.claim_id == claim_id) {
                    claim.pages_kind = pages_kind;
                }
            }
        }
    }

    /// Remove `claim_id`; returns `(found, bucket_now_empty)`.
    #[inline]
    fn remove_claim(&mut self, claim_id: u64) -> (bool, bool) {
        match self {
            Self::One(claim) => {
                if claim.claim_id == claim_id {
                    (true, true)
                } else {
                    (false, false)
                }
            }
            Self::Many(vec) => {
                let Some(pos) = vec.iter().position(|c| c.claim_id == claim_id) else {
                    return (false, vec.is_empty());
                };
                vec.swap_remove(pos);
                match vec.as_slice() {
                    [] => (true, true),
                    &[only] => {
                        *self = Self::One(only);
                        (true, false)
                    }
                    _ => (true, false),
                }
            }
        }
    }

    #[inline]
    fn retain_not_owner(&mut self, owner_id: u64) -> bool {
        match self {
            Self::One(claim) => claim.owner_id != owner_id,
            Self::Many(vec) => {
                vec.retain(|claim| claim.owner_id != owner_id);
                match vec.as_slice() {
                    [] => false,
                    &[only] => {
                        *self = Self::One(only);
                        true
                    }
                    _ => true,
                }
            }
        }
    }

    #[inline]
    fn any(&self, mut pred: impl FnMut(&InflightPark) -> bool) -> bool {
        match self {
            Self::One(claim) => pred(claim),
            Self::Many(vec) => vec.iter().any(pred),
        }
    }

    #[cfg(test)]
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::One(_) => 1,
            Self::Many(vec) => vec.len(),
        }
    }
}

/// RAII claim held by one rank while synchronously parking a checkpoint into
/// [`SharedHostTier`]. Prevents concurrent lockstep evictions on sibling DP-EP
/// ranks from executing redundant `W×` D2H gathers for the exact same
/// `(backing_key, origin)` while guaranteeing clean release on drop or error.
///
/// Callers must call [`Self::mark_published`] once the checkpoint commits into
/// the shared directory so releasing an un-published claim increments
/// `SharedHostTier::aborted_claims()` cleanly. If a shadow pre-park promotion
/// fails and synchronous gather falls back to a different [`RecordPages`] kind,
/// call [`Self::update_kind`] so sibling ranks observe the exact published kind.
pub(super) struct PublishClaimGuard {
    shared: Arc<SharedHostTier>,
    key: CompactKey,
    claim_id: u64,
    published: bool,
}

impl PublishClaimGuard {
    #[inline]
    pub(super) fn mark_published(&mut self) {
        self.published = true;
    }

    /// Re-label the active in-flight claim's [`RecordPages`] kind (for example
    /// when a `Full` shadow pre-park fails validation and synchronous gather
    /// publishes a `Delta` instead).
    pub(super) fn update_kind(&mut self, pages_kind: RecordPages) {
        self.shared
            .update_inflight_park_kind(self.key, self.claim_id, pages_kind);
    }
}

impl Drop for PublishClaimGuard {
    fn drop(&mut self) {
        self.shared
            .release_inflight_park(self.key, self.claim_id, self.published);
    }
}

/// Maximum retained directory mutation events for O(1) incremental peer sync
/// before a lagging rank falls back to a full `SharedHostTier` snapshot.
const MAX_SHARED_CHANGELOG: usize = 4096;

#[derive(Clone, Copy)]
enum SharedEvent {
    Removed(u64),
    CheckSlot { idx: u32, gen: u32 },
}

/// Delta operation returned by [`SharedHostTier::snapshot_peers_since`].
pub(super) enum PeerDeltaOp {
    Upsert(Arc<SharedHostEntry>),
    Remove(u64),
}

/// Result of [`SharedHostTier::snapshot_peers_since`]: either an O(k) delta
/// since `since_gen` or a full snapshot when `since_gen == 0` or the bounded
/// changelog wrapped past `since_gen`.
pub(super) enum PeerSyncDelta {
    Full {
        generation: u64,
        entries: Vec<Arc<SharedHostEntry>>,
    },
    Incremental {
        generation: u64,
        ops: Vec<PeerDeltaOp>,
    },
}

/// Generation-stamped per-owner slot list providing amortized-O(1) publish,
/// unregister, and O(|owner's slots|) `unregister_owner` with a strict
/// `<= max(64, 2 * live)` entry bound.
#[derive(Default)]
struct OwnerIndex {
    live: usize,
    entries: Vec<(u32, u32)>,
}

struct SharedHostTierInner {
    next_shared_id: u64,
    next_claim_id: u64,
    backing: BackingInterner,
    key_to_slot: CompactKeyMap<u32>,
    slab: Vec<SlabSlotEntry>,
    free_slots: Vec<u32>,
    mru_head: u32,
    mru_tail: u32,
    owner_slots: FastU64Map<OwnerIndex>,
    inflight_parks: CompactKeyMap<InflightBucket>,
    changelog: VecDeque<(u64, SharedEvent)>,
    changelog_floor_gen: u64,
}

impl SharedHostTierInner {
    #[inline]
    fn record_event(&mut self, gen: u64, event: SharedEvent) {
        self.changelog.push_back((gen, event));
        while self.changelog.len() > MAX_SHARED_CHANGELOG {
            if let Some((evicted_gen, _)) = self.changelog.pop_front() {
                self.changelog_floor_gen = self.changelog_floor_gen.max(evicted_gen);
            }
        }
    }

    #[inline]
    fn push_mru_head(&mut self, idx: u32) {
        let old_head = self.mru_head;
        if let Some(slot) = self.slab[idx as usize].slot.as_mut() {
            slot.mru_prev = SLAB_NONE;
            slot.mru_next = old_head;
        }
        if old_head != SLAB_NONE {
            if let Some(head_slot) = self.slab[old_head as usize].slot.as_mut() {
                head_slot.mru_prev = idx;
            }
        } else {
            self.mru_tail = idx;
        }
        self.mru_head = idx;
    }

    #[inline]
    fn unlink_mru(&mut self, idx: u32) {
        let (prev, next) = match self.slab[idx as usize].slot.as_mut() {
            Some(slot) => {
                let pair = (slot.mru_prev, slot.mru_next);
                slot.mru_prev = SLAB_NONE;
                slot.mru_next = SLAB_NONE;
                pair
            }
            None => return,
        };
        if prev != SLAB_NONE {
            if let Some(prev_slot) = self.slab[prev as usize].slot.as_mut() {
                prev_slot.mru_next = next;
            }
        } else {
            self.mru_head = next;
        }
        if next != SLAB_NONE {
            if let Some(next_slot) = self.slab[next as usize].slot.as_mut() {
                next_slot.mru_prev = prev;
            }
        } else {
            self.mru_tail = prev;
        }
    }

    #[inline]
    fn move_to_mru_head(&mut self, idx: u32) {
        if self.mru_head == idx {
            return;
        }
        self.unlink_mru(idx);
        self.push_mru_head(idx);
    }

    #[inline]
    fn alloc_slot(&mut self, slot: SharedSlot) -> (u32, u32) {
        if let Some(idx) = self.free_slots.pop() {
            let cell = &mut self.slab[idx as usize];
            cell.slot = Some(slot);
            let gen = cell.gen;
            self.push_mru_head(idx);
            (idx, gen)
        } else {
            let idx = u32::try_from(self.slab.len()).expect("SharedHostTier slab overflow");
            self.slab.push(SlabSlotEntry {
                gen: 1,
                slot: Some(slot),
            });
            self.push_mru_head(idx);
            (idx, 1)
        }
    }

    #[inline]
    fn free_slot(&mut self, idx: u32) -> Option<SharedSlot> {
        self.unlink_mru(idx);
        let cell = &mut self.slab[idx as usize];
        let removed = cell.slot.take();
        let next_gen = cell.gen.wrapping_add(1);
        cell.gen = if next_gen == 0 { 1 } else { next_gen };
        self.free_slots.push(idx);
        removed
    }

    #[inline]
    fn record_owner_add(&mut self, owner_id: u64, idx: u32, gen: u32) {
        let index = self.owner_slots.entry(owner_id).or_default();
        index.live = index.live.saturating_add(1);
        index.entries.push((idx, gen));
    }

    #[inline]
    fn record_owner_remove(&mut self, owner_id: u64) {
        let should_compact = if let Some(index) = self.owner_slots.get_mut(&owner_id) {
            index.live = index.live.saturating_sub(1);
            if index.live == 0 {
                self.owner_slots.remove(&owner_id);
                return;
            }
            index.entries.len() > index.live.saturating_mul(2).max(64)
        } else {
            false
        };
        if should_compact {
            let slab = &self.slab;
            if let Some(index) = self.owner_slots.get_mut(&owner_id) {
                index.entries.retain(|&(s, g)| {
                    slab.get(s as usize).is_some_and(|cell| {
                        cell.gen == g
                            && cell
                                .slot
                                .as_ref()
                                .is_some_and(|sl| sl.owners.contains(owner_id))
                    })
                });
                index.entries.sort_unstable();
                index.entries.dedup();
            }
        }
    }
}

/// Process-local shared DP-EP host-tier directory. Holds zero unbudgeted images:
/// every slot is owned and byte-charged by at least one rank's local [`HostTier`]
/// and is removed as soon as the final owning rank evicts or drops it.
pub(super) struct SharedHostTier {
    generation: AtomicU64,
    aborted_claims: AtomicU64,
    inner: Mutex<SharedHostTierInner>,
}

#[inline]
fn kind_safe_for_peer_dedupe(
    pages_kind: RecordPages,
    has_local_base: &impl Fn(usize, usize) -> bool,
) -> bool {
    match pages_kind {
        RecordPages::Full => true,
        RecordPages::Delta {
            base_span,
            base_pages,
            ..
        } => has_local_base(base_span, base_pages),
    }
}

impl SharedHostTier {
    pub(super) fn new() -> Self {
        Self {
            generation: AtomicU64::new(0),
            aborted_claims: AtomicU64::new(0),
            inner: Mutex::new(SharedHostTierInner {
                next_shared_id: 0,
                next_claim_id: 0,
                backing: BackingInterner::new(),
                key_to_slot: CompactKeyMap::default(),
                slab: Vec::new(),
                free_slots: Vec::new(),
                mru_head: SLAB_NONE,
                mru_tail: SLAB_NONE,
                owner_slots: FastU64Map::default(),
                inflight_parks: CompactKeyMap::default(),
                changelog: VecDeque::new(),
                changelog_floor_gen: 0,
            }),
        }
    }

    #[inline]
    pub(super) fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn aborted_claims(&self) -> u64 {
        self.aborted_claims.load(Ordering::Relaxed)
    }

    fn update_inflight_park_kind(&self, key: CompactKey, claim_id: u64, pages_kind: RecordPages) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(bucket) = inner.inflight_parks.get_mut(&key) {
            bucket.update_kind(claim_id, pages_kind);
        }
    }

    fn release_inflight_park(&self, key: CompactKey, claim_id: u64, published: bool) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut found = false;
        if let Entry::Occupied(mut occ) = inner.inflight_parks.entry(key) {
            let (hit, empty) = occ.get_mut().remove_claim(claim_id);
            found = hit;
            if empty {
                occ.remove();
            }
        }
        // Release the backing reference pinned by `PublishClaimGuard` for its
        // full RAII lifetime (even if `unregister_owner` already pruned the
        // bucket entry), keeping `key.backing_id` ABA-free until drop.
        inner.backing.release(key.backing_id);
        if found && !published {
            self.aborted_claims.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Publish or refresh `record` owned by `owner_id`. A `Full` image always
    /// wins over an existing `Delta` for the same canonical key; concurrent
    /// owners share one slot and each retains ownership until it evicts.
    pub(super) fn publish(&self, owner_id: u64, record: &HostRecord) {
        let Some(backing_key) = record.backing_key else {
            return;
        };
        let mut inner_guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let inner = &mut *inner_guard;
        if let Some(backing_id) = inner.backing.get(backing_key) {
            let key = CompactKey {
                backing_id,
                origin: record.origin,
            };
            if let Some(&idx) = inner.key_to_slot.get(&key) {
                let cell = &mut inner.slab[idx as usize];
                let gen = cell.gen;
                let slot = cell.slot.as_mut().expect("indexed slab slot must exist");
                let upgrade_to_full = slot.entry.pages_kind != RecordPages::Full
                    && record.pages_kind == RecordPages::Full;
                // A later park that republishes the same key with a different
                // explicit session must refresh the shared entry so a peer
                // restore re-attaches the current owner, not a stale session.
                let refresh_session = !upgrade_to_full
                    && record.session.is_some()
                    && slot.entry.session.as_ref() != record.session.as_ref();
                let added_owner = slot.owners.insert(owner_id);
                let old_shared_id = if upgrade_to_full || refresh_session {
                    let old_id = slot.entry.shared_id;
                    inner.next_shared_id = inner.next_shared_id.saturating_add(1);
                    let shared_id = inner.next_shared_id;
                    if upgrade_to_full {
                        slot.entry =
                            Arc::new(SharedHostEntry::from_record(shared_id, record, backing_key));
                    } else {
                        // A Delta owner can republish after a peer upgraded
                        // the image to Full. Keep prior peer snapshots intact.
                        let entry = Arc::make_mut(&mut slot.entry);
                        entry.shared_id = shared_id;
                        entry.session.clone_from(&record.session);
                    }
                    Some(old_id)
                } else {
                    None
                };
                inner.move_to_mru_head(idx);
                if added_owner {
                    inner.record_owner_add(owner_id, idx, gen);
                }
                if let Some(old_id) = old_shared_id {
                    let new_gen = self.generation.load(Ordering::Relaxed).saturating_add(1);
                    inner.record_event(new_gen, SharedEvent::Removed(old_id));
                    inner.record_event(new_gen, SharedEvent::CheckSlot { idx, gen });
                    self.generation.store(new_gen, Ordering::Release);
                } else if added_owner {
                    let new_gen = self.generation.load(Ordering::Relaxed).saturating_add(1);
                    inner.record_event(new_gen, SharedEvent::CheckSlot { idx, gen });
                    self.generation.store(new_gen, Ordering::Release);
                }
                return;
            }
        }
        let backing_id = inner.backing.acquire(backing_key);
        let key = CompactKey {
            backing_id,
            origin: record.origin,
        };
        inner.next_shared_id = inner.next_shared_id.saturating_add(1);
        let shared_id = inner.next_shared_id;
        let entry = Arc::new(SharedHostEntry::from_record(shared_id, record, backing_key));
        let (idx, gen) = inner.alloc_slot(SharedSlot {
            key,
            entry,
            owners: OwnerSet::single(owner_id),
            mru_prev: SLAB_NONE,
            mru_next: SLAB_NONE,
        });
        inner.key_to_slot.insert(key, idx);
        inner.record_owner_add(owner_id, idx, gen);
        let new_gen = self.generation.load(Ordering::Relaxed).saturating_add(1);
        inner.record_event(new_gen, SharedEvent::CheckSlot { idx, gen });
        self.generation.store(new_gen, Ordering::Release);
    }

    /// Remove `owner_id` from the slot for `(backing_key, origin)` and drop
    /// the entry once no `HostTier` owns it anymore.
    pub(super) fn unregister(
        &self,
        owner_id: u64,
        backing_key: Option<BackingStoreKey>,
        origin: [u8; 32],
    ) {
        let Some(backing_key) = backing_key else {
            return;
        };
        let mut inner_guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let inner = &mut *inner_guard;
        let Some(backing_id) = inner.backing.get(backing_key) else {
            return;
        };
        let key = CompactKey { backing_id, origin };
        let Entry::Occupied(occ) = inner.key_to_slot.entry(key) else {
            return;
        };
        let idx = *occ.get();
        let (remove, old_shared_id, slot_gen) = {
            let cell = &mut inner.slab[idx as usize];
            let slot = cell.slot.as_mut().expect("indexed slab slot must exist");
            if !slot.owners.remove(owner_id) {
                return;
            }
            (slot.owners.is_empty(), slot.entry.shared_id, cell.gen)
        };
        if remove {
            occ.remove();
            let _ = inner.free_slot(idx);
            inner.backing.release(backing_id);
        }
        inner.record_owner_remove(owner_id);
        let new_gen = self.generation.load(Ordering::Relaxed).saturating_add(1);
        if remove {
            inner.record_event(new_gen, SharedEvent::Removed(old_shared_id));
        } else {
            inner.record_event(new_gen, SharedEvent::CheckSlot { idx, gen: slot_gen });
        }
        self.generation.store(new_gen, Ordering::Release);
    }

    /// Remove `owner_id` from every committed slot and any stale in-flight
    /// claim on tier teardown in O(|owner's slots|) time.
    pub(super) fn unregister_owner(&self, owner_id: u64) {
        let mut inner_guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let inner = &mut *inner_guard;
        let mut removed_ids = Vec::new();
        let mut touched_slots = Vec::new();
        if let Some(owner_idx) = inner.owner_slots.remove(&owner_id) {
            for (idx, gen) in owner_idx.entries {
                let Some(cell) = inner.slab.get_mut(idx as usize) else {
                    continue;
                };
                if cell.gen != gen {
                    continue;
                }
                let Some(slot) = cell.slot.as_mut() else {
                    continue;
                };
                if !slot.owners.remove(owner_id) {
                    continue;
                }
                if slot.owners.is_empty() {
                    let key = slot.key;
                    let shared_id = slot.entry.shared_id;
                    inner.key_to_slot.remove(&key);
                    let _ = inner.free_slot(idx);
                    inner.backing.release(key.backing_id);
                    removed_ids.push(shared_id);
                } else {
                    touched_slots.push((idx, gen));
                }
            }
        }
        if !inner.inflight_parks.is_empty() {
            inner
                .inflight_parks
                .retain(|_, bucket| bucket.retain_not_owner(owner_id));
        }
        if !removed_ids.is_empty() || !touched_slots.is_empty() {
            let new_gen = self.generation.load(Ordering::Relaxed).saturating_add(1);
            for id in removed_ids {
                inner.record_event(new_gen, SharedEvent::Removed(id));
            }
            for (idx, gen) in touched_slots {
                inner.record_event(new_gen, SharedEvent::CheckSlot { idx, gen });
            }
            self.generation.store(new_gen, Ordering::Release);
        }
    }

    /// Whether any peer tier (`!= exclude_owner`) currently holds a live entry
    /// for `(backing_key, origin)` (requiring `Full` when `require_full` is
    /// true). Touches its MRU position when found so hot cross-rank prefixes
    /// stay ordered first.
    pub(super) fn contains_peer(
        &self,
        exclude_owner: u64,
        backing_key: BackingStoreKey,
        origin: [u8; 32],
        require_full: bool,
    ) -> bool {
        let mut inner_guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let inner = &mut *inner_guard;
        let Some(backing_id) = inner.backing.get(backing_key) else {
            return false;
        };
        let key = CompactKey { backing_id, origin };
        let Some(&idx) = inner.key_to_slot.get(&key) else {
            return false;
        };
        let matched = {
            let slot = inner.slab[idx as usize]
                .slot
                .as_ref()
                .expect("indexed slab slot must exist");
            slot.owners.has_other(exclude_owner)
                && (!require_full || slot.entry.pages_kind == RecordPages::Full)
        };
        if matched {
            inner.move_to_mru_head(idx);
            true
        } else {
            false
        }
    }

    /// Read-only check (used by background shadow pre-park selection) for
    /// whether a peer already owns a safe committed copy or is actively
    /// executing a safe synchronous park for `(backing_key, origin)`.
    pub(super) fn has_safe_peer_or_inflight(
        &self,
        exclude_owner: u64,
        backing_key: BackingStoreKey,
        origin: [u8; 32],
        has_local_base: impl Fn(usize, usize) -> bool,
    ) -> bool {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(backing_id) = inner.backing.get(backing_key) else {
            return false;
        };
        let key = CompactKey { backing_id, origin };
        if let Some(&idx) = inner.key_to_slot.get(&key) {
            if let Some(slot) = inner.slab[idx as usize].slot.as_ref() {
                if slot.owners.has_other(exclude_owner)
                    && kind_safe_for_peer_dedupe(slot.entry.pages_kind, &has_local_base)
                {
                    return true;
                }
            }
        }
        if inner.inflight_parks.is_empty() {
            return false;
        }
        inner.inflight_parks.get(&key).is_some_and(|bucket| {
            bucket.any(|claim| {
                claim.owner_id != exclude_owner
                    && kind_safe_for_peer_dedupe(claim.pages_kind, &has_local_base)
            })
        })
    }

    /// Atomically either deduplicate against an existing safe peer entry /
    /// active peer park (returning `None` and touching the committed slot's MRU
    /// position when present) or register an RAII in-flight publish claim for
    /// `owner_id` (returning `Some(PublishClaimGuard)`).
    ///
    /// A peer `Full` copy (committed or in-flight) always safely deduplicates;
    /// a peer `Delta` deduplicates ONLY when `has_local_base(base_span, base_pages)`
    /// confirms a compatible resident base exists on this rank's GPU.
    pub(super) fn try_claim_or_dedupe_park(
        self: &Arc<Self>,
        owner_id: u64,
        backing_key: BackingStoreKey,
        origin: [u8; 32],
        local_pages_kind: RecordPages,
        has_local_base: impl Fn(usize, usize) -> bool,
    ) -> Option<PublishClaimGuard> {
        let mut inner_guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let inner = &mut *inner_guard;
        if let Some(backing_id) = inner.backing.get(backing_key) {
            let key = CompactKey { backing_id, origin };
            if let Some(&idx) = inner.key_to_slot.get(&key) {
                let deduped = inner.slab[idx as usize].slot.as_ref().is_some_and(|slot| {
                    slot.owners.has_other(owner_id)
                        && kind_safe_for_peer_dedupe(slot.entry.pages_kind, &has_local_base)
                });
                if deduped {
                    inner.move_to_mru_head(idx);
                    return None;
                }
            }
            if !inner.inflight_parks.is_empty()
                && inner.inflight_parks.get(&key).is_some_and(|bucket| {
                    bucket.any(|claim| {
                        claim.owner_id != owner_id
                            && kind_safe_for_peer_dedupe(claim.pages_kind, &has_local_base)
                    })
                })
            {
                return None;
            }
        }
        let backing_id = inner.backing.acquire(backing_key);
        let key = CompactKey { backing_id, origin };
        inner.next_claim_id = inner.next_claim_id.wrapping_add(1);
        let claim_id = inner.next_claim_id;
        let claim = InflightPark {
            claim_id,
            owner_id,
            pages_kind: local_pages_kind,
        };
        match inner.inflight_parks.entry(key) {
            Entry::Occupied(mut occ) => occ.get_mut().push(claim),
            Entry::Vacant(vac) => {
                vac.insert(InflightBucket::One(claim));
            }
        }
        Some(PublishClaimGuard {
            shared: Arc::clone(self),
            key,
            claim_id,
            published: false,
        })
    }

    /// Register an unconditional in-flight publish claim (for locally
    /// delta-anchored `Full` bases that must always park locally even if a peer
    /// already holds a copy, while still letting non-delta-anchored peers
    /// deduplicate concurrent D2H gathers against our in-flight `Full` park).
    pub(super) fn claim_publish_unconditional(
        self: &Arc<Self>,
        owner_id: u64,
        backing_key: BackingStoreKey,
        origin: [u8; 32],
        local_pages_kind: RecordPages,
    ) -> PublishClaimGuard {
        let mut inner_guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let inner = &mut *inner_guard;
        let backing_id = inner.backing.acquire(backing_key);
        let key = CompactKey { backing_id, origin };
        inner.next_claim_id = inner.next_claim_id.wrapping_add(1);
        let claim_id = inner.next_claim_id;
        let claim = InflightPark {
            claim_id,
            owner_id,
            pages_kind: local_pages_kind,
        };
        match inner.inflight_parks.entry(key) {
            Entry::Occupied(mut occ) => occ.get_mut().push(claim),
            Entry::Vacant(vac) => {
                vac.insert(InflightBucket::One(claim));
            }
        }
        PublishClaimGuard {
            shared: Arc::clone(self),
            key,
            claim_id,
            published: false,
        }
    }

    /// O(N) zero-sort MRU traversal over the intrusive doubly-linked slab list.
    fn collect_full_peers(
        inner: &SharedHostTierInner,
        local_owner: u64,
    ) -> Vec<Arc<SharedHostEntry>> {
        let own_live = inner
            .owner_slots
            .get(&local_owner)
            .map_or(0, |idx| idx.live);
        let est_peers = inner.key_to_slot.len().saturating_sub(own_live);
        let mut entries = Vec::with_capacity(est_peers);
        let mut cur = inner.mru_head;
        while cur != SLAB_NONE {
            let Some(slot) = inner.slab[cur as usize].slot.as_ref() else {
                break;
            };
            if !slot.owners.contains(local_owner) {
                entries.push(Arc::clone(&slot.entry));
            }
            cur = slot.mru_next;
        }
        entries
    }

    /// Return either an O(k) incremental delta of peer additions/removals since
    /// `since_gen` (when `since_gen > 0` and still covered by the bounded
    /// changelog) or a full MRU-ordered peer snapshot otherwise.
    pub(super) fn snapshot_peers_since(&self, local_owner: u64, since_gen: u64) -> PeerSyncDelta {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let generation = self.generation.load(Ordering::Acquire);
        if since_gen == 0 || since_gen < inner.changelog_floor_gen {
            return PeerSyncDelta::Full {
                generation,
                entries: Self::collect_full_peers(&inner, local_owner),
            };
        }
        if inner
            .changelog
            .back()
            .is_none_or(|&(ev_gen, _)| ev_gen <= since_gen)
        {
            return PeerSyncDelta::Incremental {
                generation,
                ops: Vec::new(),
            };
        }
        let start = inner
            .changelog
            .partition_point(|&(ev_gen, _)| ev_gen <= since_gen);
        let mut ops = Vec::with_capacity(inner.changelog.len() - start);
        for i in start..inner.changelog.len() {
            match inner.changelog[i].1 {
                SharedEvent::Removed(shared_id) => ops.push(PeerDeltaOp::Remove(shared_id)),
                SharedEvent::CheckSlot { idx, gen } => {
                    if let Some(cell) = inner.slab.get(idx as usize) {
                        if cell.gen == gen {
                            if let Some(slot) = cell.slot.as_ref() {
                                if slot.owners.contains(local_owner) {
                                    ops.push(PeerDeltaOp::Remove(slot.entry.shared_id));
                                } else {
                                    ops.push(PeerDeltaOp::Upsert(Arc::clone(&slot.entry)));
                                }
                            }
                        }
                    }
                }
            }
        }
        PeerSyncDelta::Incremental { generation, ops }
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .key_to_slot
            .len()
    }

    #[cfg(test)]
    pub(super) fn inflight_len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .inflight_parks
            .values()
            .map(InflightBucket::len)
            .sum()
    }

    #[cfg(test)]
    pub(super) fn test_claim_count(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .next_claim_id
    }
}

struct WorldSharedSlot {
    world: Weak<crate::rank_group::RankWorld>,
    tier: Arc<SharedHostTier>,
}

static WORLD_SHARED_TIERS: OnceLock<Mutex<Vec<WorldSharedSlot>>> = OnceLock::new();

/// Resolve (or lazily initialize) the process-wide [`SharedHostTier`] for a
/// same-process DP-EP `RankWorld`. Returns `None` for TP4, single-GPU, or any
/// non-`AttentionParallel::Dp` world so KV-sharded ranks never share images.
pub(super) fn shared_tier_for_world(
    world: &Arc<crate::rank_group::RankWorld>,
) -> Option<Arc<SharedHostTier>> {
    let parallelism = world.parallelism();
    if world.degree() <= 1
        || !parallelism.is_dp_ep()
        || parallelism.attention != ember_core::AttentionParallel::Dp
    {
        return None;
    }
    let table = WORLD_SHARED_TIERS.get_or_init(|| Mutex::new(Vec::new()));
    let mut guard = table.lock().unwrap_or_else(|e| e.into_inner());
    guard.retain(|slot| slot.world.upgrade().is_some());
    let target = Arc::downgrade(world);
    if let Some(existing) = guard.iter().find(|slot| Weak::ptr_eq(&slot.world, &target)) {
        return Some(Arc::clone(&existing.tier));
    }
    let tier = Arc::new(SharedHostTier::new());
    guard.push(WorldSharedSlot {
        world: target,
        tier: Arc::clone(&tier),
    });
    Some(tier)
}

#[cfg(test)]
mod shared_tests {
    use super::*;
    use crate::prefix_cache::{PackageIdentity, PrefixIdentity, RenderIdentity, StateArm};
    use crate::serve::session_reclaim::SessionKey;

    fn make_bench_bk(seed: u8) -> BackingStoreKey {
        BackingStoreKey::for_checkpoint(
            [seed; 32],
            StateArm::Speculative,
            16,
            [64u64].into_iter(),
            32,
            None,
        )
    }

    fn make_bench_origin(idx: u64) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[..8].copy_from_slice(&idx.to_le_bytes());
        out[8..16].copy_from_slice(&(idx.wrapping_mul(0x9e37_79b9_7f4a_7c15)).to_le_bytes());
        out
    }

    fn make_bench_record(
        id: u64,
        bk: BackingStoreKey,
        origin: [u8; 32],
        pages_kind: RecordPages,
        img: &Arc<HostImage>,
    ) -> HostRecord {
        let meta = CachedPrefix {
            key: PackageIdentity::new(PrefixIdentity {
                tokens: vec![1, 2, 3, (id & 0xFFFF) as u32].into(),
                render: RenderIdentity {
                    style: 0,
                    thinking: false,
                },
                images: Vec::new(),
                page_tokens: 16,
            }),
            slot: 0,
            page_base: 0,
            pages: Vec::new(),
            lease: None,
            stored_pages: 1,
            page_count: 1,
            snapshot_pages: 0..0,
            in_use: false,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: Some(origin),
            writer: None,
            seq: id,
            last_used: id,
            last_active_ms: 0,
            arm: StateArm::Speculative,
            chain: None,
            link: None,
        };
        HostRecord {
            id,
            origin,
            meta,
            image: Arc::clone(img),
            pages_kind,
            backing_key: Some(bk),
            peer_sourced: false,
            session: None,
        }
    }

    #[test]
    fn republish_refreshes_shared_session_identity_for_peer_restores() {
        let shared = SharedHostTier::new();
        let bk = make_bench_bk(0x44);
        let origin = make_bench_origin(1);
        let img = Arc::new(
            HostImage::test_payload(vec![0x5A; 64 + 32], vec![64], 16, 32)
                .expect("test host image"),
        );
        let mut rec = make_bench_record(1, bk, origin, RecordPages::Full, &img);
        let session_a: SessionKey = (None, Arc::<str>::from("session-a"));
        let session_b: SessionKey = (None, Arc::<str>::from("session-b"));
        rec.session = Some(session_a);
        shared.publish(1, &rec);
        rec.session = Some(session_b.clone());
        shared.publish(1, &rec);
        let PeerSyncDelta::Full { entries, .. } = shared.snapshot_peers_since(99, 0) else {
            panic!("expected full snapshot");
        };
        assert_eq!(entries.len(), 1);
        assert_eq!(
            entries[0].session.as_ref(),
            Some(&session_b),
            "republishing the key refreshes the shared session identity"
        );
        let generation = shared.generation();
        shared.publish(1, &rec);
        assert_eq!(
            shared.generation(),
            generation,
            "an unchanged republish does not churn the shared entry"
        );
    }

    #[test]
    fn refresh_session_never_downgrades_a_published_full_image_to_delta() {
        let shared = SharedHostTier::new();
        let bk = make_bench_bk(0x45);
        let origin = make_bench_origin(2);
        let img = Arc::new(
            HostImage::test_payload(vec![0x5B; 64 + 32], vec![64], 16, 32)
                .expect("test host image"),
        );
        let session_a: SessionKey = (None, Arc::<str>::from("session-a"));
        let session_b: SessionKey = (None, Arc::<str>::from("session-b"));
        let mut delta = make_bench_record(
            1,
            bk,
            origin,
            RecordPages::Delta {
                base_span: 16,
                base_pages: 1,
                base_origin: make_bench_origin(99),
            },
            &img,
        );
        delta.session = Some(session_a.clone());
        shared.publish(1, &delta);
        let all = Arc::new(HostImage::test_payload(vec![2; 128 + 32], vec![64], 16, 32).unwrap());
        let mut full = make_bench_record(1, bk, origin, RecordPages::Full, &all);
        full.session = Some(session_b);
        shared.publish(2, &full);
        let PeerSyncDelta::Full {
            generation,
            entries: prior,
        } = shared.snapshot_peers_since(99, 0)
        else {
            panic!("expected initial snapshot");
        };
        // Rank 1's different-session Delta MRU touch republishes the key.
        shared.publish(1, &delta);
        assert!(shared.contains_peer(99, bk, origin, true));
        let PeerSyncDelta::Incremental { ops, .. } = shared.snapshot_peers_since(99, generation)
        else {
            panic!("expected refresh delta");
        };
        let [PeerDeltaOp::Remove(old), PeerDeltaOp::Upsert(new)] = ops.as_slice() else {
            panic!("expected peer identity replacement");
        };
        assert_eq!(*old, prior[0].shared_id);
        assert_ne!(*old, new.shared_id);
        assert_eq!(prior[0].session, full.session);
        assert_eq!(new.session, delta.session);
        assert!(Arc::ptr_eq(&new.image, &all));
        assert!(new.tokens.shares_backing_with(&prior[0].tokens));
        let PeerSyncDelta::Full { entries, .. } = shared.snapshot_peers_since(99, 0) else {
            panic!("expected full snapshot");
        };
        assert_eq!(entries.len(), 1);
        assert_eq!(
            entries[0].pages_kind,
            RecordPages::Full,
            "a Delta refresh must not downgrade a shared Full image"
        );
        assert_eq!(entries[0].session.as_ref(), Some(&session_a));
    }

    #[test]
    #[ignore = "CPU release microbenchmark suite for SharedHostTier"]
    fn bench_shared_host_tier_suite() {
        fn mix(h: u64, v: u64) -> u64 {
            let z = (h ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            z ^ (z >> 32)
        }

        let bk = make_bench_bk(0x33);
        let img = Arc::new(
            HostImage::test_payload(vec![0x5Au8; 64 + 32], vec![64], 16, 32)
                .expect("test host image"),
        );
        let records: Vec<HostRecord> = (0..4_096u64)
            .map(|i| {
                let kind = if i % 5 == 0 {
                    RecordPages::Delta {
                        base_span: 16,
                        base_pages: 1,
                        base_origin: make_bench_origin(i + 100_000),
                    }
                } else {
                    RecordPages::Full
                };
                make_bench_record(i + 1, bk, make_bench_origin(i), kind, &img)
            })
            .collect();

        // 1. shared_publish_unregister_4096: 4 ranks publish + co-own + unregister 4,096 slots
        {
            let mut times = [0.0f64; 5];
            let mut last_ck = 0u64;
            for slot in &mut times {
                let shared = SharedHostTier::new();
                let mut ck = 0u64;
                let t0 = std::time::Instant::now();
                for (i, rec) in records.iter().enumerate() {
                    let owner = (i as u64 % 4) + 1;
                    shared.publish(owner, rec);
                }
                // Co-own every 4th slot from a second rank
                for (i, rec) in records.iter().enumerate().step_by(4) {
                    let co_owner = ((i as u64 + 1) % 4) + 1;
                    shared.publish(co_owner, rec);
                }
                ck = mix(ck, shared.len() as u64);
                ck = mix(ck, shared.generation());
                // Unregister primary owners
                for (i, rec) in records.iter().enumerate() {
                    let owner = (i as u64 % 4) + 1;
                    shared.unregister(owner, rec.backing_key, rec.origin);
                }
                ck = mix(ck, shared.len() as u64);
                // Unregister co-owners
                for (i, rec) in records.iter().enumerate().step_by(4) {
                    let co_owner = ((i as u64 + 1) % 4) + 1;
                    shared.unregister(co_owner, rec.backing_key, rec.origin);
                }
                ck = mix(ck, shared.len() as u64);
                ck = mix(ck, shared.generation());
                *slot = t0.elapsed().as_secs_f64() * 1e6;
                last_ck = ck;
            }
            times.sort_by(|a, b| a.total_cmp(b));
            println!(
                "BENCH shared_publish_unregister_4096: median={:.3} us/round runs={:.3?} ck={:#018x}",
                times[2], times, last_ck
            );
        }

        // 2. shared_inflight_claim_release_4096: 4,096 try_claim_or_dedupe_park + drop cycles
        {
            let mut times = [0.0f64; 5];
            let mut last_ck = 0u64;
            for slot in &mut times {
                let shared = Arc::new(SharedHostTier::new());
                let mut ck = 0u64;
                let t0 = std::time::Instant::now();
                for (i, rec) in records.iter().enumerate() {
                    let owner = (i as u64 % 4) + 1;
                    if let Some(mut guard) = shared.try_claim_or_dedupe_park(
                        owner,
                        bk,
                        rec.origin,
                        rec.pages_kind,
                        |_, _| false,
                    ) {
                        if i % 8 == 0 {
                            guard.update_kind(RecordPages::Full);
                        }
                        if i % 4 != 0 {
                            guard.mark_published();
                        }
                        ck = mix(ck, 1);
                    }
                }
                ck = mix(ck, shared.aborted_claims());
                ck = mix(ck, shared.inflight_len() as u64);
                *slot = t0.elapsed().as_secs_f64() * 1e6;
                last_ck = ck;
            }
            times.sort_by(|a, b| a.total_cmp(b));
            println!(
                "BENCH shared_inflight_claim_release_4096: median={:.3} us/round runs={:.3?} ck={:#018x}",
                times[2], times, last_ck
            );
        }

        // 3. shared_snapshot_full_peers_4096: full MRU-ordered peer snapshot (200 iters)
        {
            let shared = SharedHostTier::new();
            for (i, rec) in records.iter().enumerate() {
                shared.publish((i as u64 % 4) + 1, rec);
            }
            // Touch a deterministic subset to scramble insertion vs MRU order
            for i in (0..4_096usize).step_by(7) {
                let _ = shared.contains_peer(99, bk, records[i].origin, false);
            }
            let mut times = [0.0f64; 5];
            let mut last_ck = 0u64;
            for slot in &mut times {
                let mut ck = 0u64;
                let t0 = std::time::Instant::now();
                for iter in 0..200u64 {
                    let local_owner = (iter % 4) + 1;
                    match shared.snapshot_peers_since(local_owner, 0) {
                        PeerSyncDelta::Full {
                            generation,
                            entries,
                        } => {
                            ck = mix(ck, generation);
                            ck = mix(ck, entries.len() as u64);
                            for e in entries.iter().take(16) {
                                ck = mix(ck, e.shared_id);
                            }
                            if let Some(last) = entries.last() {
                                ck = mix(ck, last.shared_id);
                            }
                        }
                        PeerSyncDelta::Incremental { .. } => panic!("expected full snapshot"),
                    }
                }
                *slot = t0.elapsed().as_secs_f64() * 1e6 / 200.0;
                last_ck = ck;
            }
            times.sort_by(|a, b| a.total_cmp(b));
            println!(
                "BENCH shared_snapshot_full_peers_4096: median={:.3} us/snap runs={:.3?} ck={:#018x}",
                times[2], times, last_ck
            );
        }

        // 4. shared_snapshot_incremental_512: 512-event incremental delta replay (500 iters)
        {
            let shared = SharedHostTier::new();
            for (i, rec) in records.iter().enumerate() {
                shared.publish((i as u64 % 4) + 1, rec);
            }
            let since_gen = shared.generation();
            // Apply 512 mixed updates: co-ownership joins + unregisters
            for (i, rec) in records.iter().enumerate().take(256) {
                shared.publish(((i as u64 + 1) % 4) + 1, rec);
            }
            for (i, rec) in records.iter().enumerate().skip(256).take(256) {
                shared.unregister((i as u64 % 4) + 1, Some(bk), rec.origin);
            }
            let mut times = [0.0f64; 5];
            let mut last_ck = 0u64;
            for slot in &mut times {
                let mut ck = 0u64;
                let t0 = std::time::Instant::now();
                for iter in 0..500u64 {
                    let local_owner = (iter % 4) + 1;
                    match shared.snapshot_peers_since(local_owner, since_gen) {
                        PeerSyncDelta::Incremental { generation, ops } => {
                            ck = mix(ck, generation);
                            ck = mix(ck, ops.len() as u64);
                            for op in &ops {
                                match op {
                                    PeerDeltaOp::Upsert(e) => ck = mix(ck, e.shared_id),
                                    PeerDeltaOp::Remove(id) => ck = mix(ck, id ^ 0xA5A5_5A5A),
                                }
                            }
                        }
                        PeerSyncDelta::Full { .. } => panic!("expected incremental delta"),
                    }
                }
                *slot = t0.elapsed().as_secs_f64() * 1e6 / 500.0;
                last_ck = ck;
            }
            times.sort_by(|a, b| a.total_cmp(b));
            println!(
                "BENCH shared_snapshot_incremental_512: median={:.3} us/snap runs={:.3?} ck={:#018x}",
                times[2], times, last_ck
            );
        }

        // 5. shared_contains_and_prepark_probe_4096: hot lookup + shadow-prepark probes
        {
            let shared = SharedHostTier::new();
            for (i, rec) in records.iter().enumerate() {
                shared.publish((i as u64 % 4) + 1, rec);
            }
            let mut times = [0.0f64; 5];
            let mut last_ck = 0u64;
            for slot in &mut times {
                let mut ck = 0u64;
                let t0 = std::time::Instant::now();
                for (i, rec) in records.iter().enumerate() {
                    let owner = ((i as u64 + 1) % 4) + 1;
                    let hit1 = shared.contains_peer(owner, bk, rec.origin, i % 3 == 0);
                    let hit2 =
                        shared.has_safe_peer_or_inflight(owner, bk, rec.origin, |_, _| i % 2 == 0);
                    ck = mix(ck, (u64::from(hit1) << 1) | u64::from(hit2));
                }
                *slot = t0.elapsed().as_secs_f64() * 1e6;
                last_ck = ck;
            }
            times.sort_by(|a, b| a.total_cmp(b));
            println!(
                "BENCH shared_contains_and_prepark_probe_4096: median={:.3} us/round runs={:.3?} ck={:#018x}",
                times[2], times, last_ck
            );
        }

        // 6. shared_unregister_owner_96_of_4096: teardown 1 owner holding 96 of 4,096 slots (200 iters)
        {
            let mut times = [0.0f64; 5];
            let mut last_ck = 0u64;
            for slot in &mut times {
                let shared = SharedHostTier::new();
                for (i, rec) in records.iter().enumerate().skip(96) {
                    shared.publish((i as u64 % 3) + 1, rec);
                }
                let mut ck = 0u64;
                let mut total_us = 0.0f64;
                for _ in 0..200 {
                    for rec in records.iter().take(96) {
                        shared.publish(4, rec);
                    }
                    let t0 = std::time::Instant::now();
                    shared.unregister_owner(4);
                    total_us += t0.elapsed().as_secs_f64() * 1e6;
                    ck = mix(ck, shared.len() as u64);
                }
                *slot = total_us / 200.0;
                last_ck = ck;
            }
            times.sort_by(|a, b| a.total_cmp(b));
            println!(
                "BENCH shared_unregister_owner_96_of_4096: median={:.3} us/op runs={:.3?} ck={:#018x}",
                times[2], times, last_ck
            );
        }
    }

    /// Assert complete internal consistency of `SharedHostTier`'s intrusive MRU
    /// slab, `key_to_slot` bijection, `free_slots` partition, and `owner_slots`
    /// live/compaction bounds.
    fn assert_shared_slab_invariants(shared: &SharedHostTier) {
        let inner = shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut occupied_indices = std::collections::HashSet::new();
        let mut actual_owner_counts: std::collections::HashMap<u64, usize> =
            std::collections::HashMap::new();
        for (idx, cell) in inner.slab.iter().enumerate() {
            assert_ne!(cell.gen, 0, "slab[{idx}] generation must never be zero");
            if let Some(slot) = cell.slot.as_ref() {
                assert!(occupied_indices.insert(idx as u32));
                assert!(!slot.owners.is_empty(), "occupied slot {idx} has no owners");
                assert_eq!(
                    inner.key_to_slot.get(&slot.key).copied(),
                    Some(idx as u32),
                    "key_to_slot bijection mismatch for slot {idx}"
                );
                match &slot.owners {
                    OwnerSet::Small { len, ids } => {
                        for &owner in &ids[..usize::from(*len)] {
                            *actual_owner_counts.entry(owner).or_insert(0) += 1;
                        }
                    }
                    OwnerSet::Many(vec) => {
                        for &owner in vec {
                            *actual_owner_counts.entry(owner).or_insert(0) += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(
            occupied_indices.len(),
            inner.key_to_slot.len(),
            "occupied slab slots != key_to_slot.len()"
        );
        let mut free_set = std::collections::HashSet::new();
        for &free_idx in &inner.free_slots {
            assert!(
                free_set.insert(free_idx),
                "duplicate free_slots entry {free_idx}"
            );
            assert!(
                !occupied_indices.contains(&free_idx),
                "free slot {free_idx} is also occupied"
            );
            assert!(inner.slab[free_idx as usize].slot.is_none());
        }
        assert_eq!(
            occupied_indices.len() + free_set.len(),
            inner.slab.len(),
            "occupied + free != slab.len()"
        );

        // Verify intrusive doubly-linked MRU list forward and backward.
        let mut visited = std::collections::HashSet::new();
        let mut cur = inner.mru_head;
        let mut prev = SLAB_NONE;
        while cur != SLAB_NONE {
            assert!(visited.insert(cur), "cycle in MRU list at {cur}");
            assert!(
                occupied_indices.contains(&cur),
                "unoccupied slot {cur} in MRU list"
            );
            let slot = inner.slab[cur as usize].slot.as_ref().unwrap();
            assert_eq!(slot.mru_prev, prev, "broken mru_prev at {cur}");
            prev = cur;
            cur = slot.mru_next;
        }
        assert_eq!(prev, inner.mru_tail, "mru_tail mismatch");
        assert_eq!(
            visited.len(),
            occupied_indices.len(),
            "MRU list length != occupied slot count"
        );

        // Verify per-owner live counts and strict bounded-entry compaction.
        for (&owner_id, &count) in &actual_owner_counts {
            let idx = inner
                .owner_slots
                .get(&owner_id)
                .expect("owner with live slots must exist in owner_slots");
            assert_eq!(idx.live, count, "owner {owner_id} live count mismatch");
            assert!(
                idx.entries.len() <= idx.live.saturating_mul(2).max(64),
                "owner {owner_id} entries {} exceeded bound for live={}",
                idx.entries.len(),
                idx.live
            );
        }
        for (&owner_id, idx) in &inner.owner_slots {
            let expected = actual_owner_counts.get(&owner_id).copied().unwrap_or(0);
            assert_eq!(idx.live, expected, "owner_slots stale live count");
        }
        assert_eq!(
            inner.owner_slots.len(),
            actual_owner_counts.len(),
            "zero-live owner_slots entries must be reclaimed immediately"
        );

        // Verify BackingInterner refcount & bijection invariants.
        let mut expected_backing_refs: std::collections::HashMap<u32, u32> =
            std::collections::HashMap::new();
        for cell in &inner.slab {
            if let Some(slot) = cell.slot.as_ref() {
                *expected_backing_refs
                    .entry(slot.key.backing_id)
                    .or_insert(0) += 1;
                let bslot = &inner.backing.slots[slot.key.backing_id as usize];
                assert_eq!(
                    bslot.key,
                    Some(slot.entry.backing_key),
                    "backing interner key mismatch for slot"
                );
            }
        }
        for (key, bucket) in &inner.inflight_parks {
            let count = match bucket {
                InflightBucket::One(_) => 1u32,
                InflightBucket::Many(v) => v.len() as u32,
            };
            *expected_backing_refs.entry(key.backing_id).or_insert(0) += count;
        }
        let mut live_backing = 0usize;
        for (id, bslot) in inner.backing.slots.iter().enumerate() {
            if let Some(bk) = bslot.key {
                live_backing += 1;
                assert!(bslot.refs > 0, "live backing slot {id} has zero refs");
                assert_eq!(inner.backing.get(bk), Some(id as u32));
                if let Some(&min_refs) = expected_backing_refs.get(&(id as u32)) {
                    assert!(
                        bslot.refs >= min_refs,
                        "backing slot {id} refs {} < expected {min_refs}",
                        bslot.refs
                    );
                }
            } else {
                assert_eq!(bslot.refs, 0, "vacant backing slot {id} has nonzero refs");
            }
        }
        assert_eq!(live_backing, inner.backing.live, "backing.live mismatch");
        assert_eq!(
            live_backing + inner.backing.free.len(),
            inner.backing.slots.len(),
            "backing live + free != slots.len()"
        );
        if let Some(ref map) = inner.backing.overflow {
            assert_eq!(map.len(), live_backing, "backing overflow len mismatch");
        }
    }

    #[test]
    fn owner_set_small_to_many_and_back_transitions() {
        let mut set = OwnerSet::single(10);
        assert!(!set.is_empty());
        assert!(set.contains(10));
        assert!(!set.has_other(10));
        assert!(set.has_other(99));
        assert!(!set.insert(10)); // idempotent

        // Fill inline Small up to 4
        for id in [20, 30, 40] {
            assert!(set.insert(id));
            assert!(set.contains(id));
            assert!(set.has_other(id));
        }
        assert!(matches!(set, OwnerSet::Small { len: 4, .. }));

        // Spill to Many at 5 and 6
        assert!(set.insert(50));
        assert!(matches!(set, OwnerSet::Many(_)));
        assert!(!set.insert(50));
        assert!(set.insert(60));
        for id in [10, 20, 30, 40, 50, 60] {
            assert!(set.contains(id));
            assert!(set.has_other(id));
        }
        assert!(!set.remove(999));

        // Remove down to 4 -> compacts back to Small
        assert!(set.remove(20));
        assert!(set.remove(50));
        assert!(matches!(set, OwnerSet::Small { len: 4, .. }));
        for id in [10, 30, 40, 60] {
            assert!(set.contains(id));
        }
        // Drain to 1 -> has_other(only) is false
        for id in [30, 40, 60] {
            assert!(set.remove(id));
        }
        assert!(!set.has_other(10));
        assert!(set.has_other(20));
        assert!(set.remove(10));
        assert!(set.is_empty());
        assert!(!set.has_other(10));
        assert!(!set.has_other(20));
    }

    #[test]
    fn backing_interner_linear_to_overflow_exact_bijection_and_reclamation() {
        let mut interner = BackingInterner::new();
        let keys: Vec<BackingStoreKey> = (0..16u8)
            .map(|i| {
                BackingStoreKey::for_checkpoint(
                    [i; 32],
                    if i % 2 == 0 {
                        StateArm::Speculative
                    } else {
                        StateArm::Dense
                    },
                    16,
                    [64u64].into_iter(),
                    32,
                    Some(&format!("tenant-{i}")),
                )
            })
            .collect();
        let unknown = make_bench_bk(0xFE);
        assert_eq!(interner.get(unknown), None);

        for (i, &bk) in keys.iter().enumerate() {
            assert_eq!(interner.get(bk), None);
            let id = interner.acquire(bk);
            assert_eq!(id, i as u32);
            assert_eq!(interner.acquire(bk), id);
            assert_eq!(interner.get(bk), Some(id));
            assert_eq!(interner.get(unknown), None);
        }
        assert!(interner.overflow.is_some());
        assert_eq!(interner.live, 16);
        assert_eq!(interner.overflow.as_ref().unwrap().len(), 16);
        for (i, &bk) in keys.iter().enumerate() {
            assert_eq!(interner.get(bk), Some(i as u32));
            assert_eq!(interner.acquire(bk), i as u32);
        }

        // Release keys[1..16] completely (3 acquires each) while pinning keys[0],
        // then churn 200 ephemeral tenants and verify bounded slot & map sizes.
        for i in 1..16u32 {
            interner.release(i);
            interner.release(i);
            interner.release(i);
            assert_eq!(interner.get(keys[i as usize]), None);
        }
        assert_eq!(interner.live, 1);
        assert_eq!(interner.overflow.as_ref().unwrap().len(), 1);
        for churn in 0..200u32 {
            let ephemeral = BackingStoreKey::for_checkpoint(
                [0xAA; 32],
                StateArm::Dense,
                16,
                [u64::from(churn) + 1].into_iter(),
                32,
                Some(&format!("ephemeral-{churn}")),
            );
            let id = interner.acquire(ephemeral);
            assert!(id < 16, "reclaimed slot id should be reused, got {id}");
            assert_eq!(interner.get(ephemeral), Some(id));
            assert_eq!(interner.live, 2);
            interner.release(id);
            assert_eq!(interner.get(ephemeral), None);
            assert_eq!(interner.live, 1);
        }
        assert_eq!(interner.slots.len(), 16);
        assert_eq!(interner.overflow.as_ref().unwrap().len(), 1);

        // Releasing the final pinned key resets cleanly to empty inline mode.
        interner.release(0);
        interner.release(0);
        interner.release(0);
        assert_eq!(interner.live, 0);
        assert!(interner.slots.is_empty());
        assert!(interner.free.is_empty());
        assert!(interner.overflow.is_none());
        assert_eq!(interner.get(keys[0]), None);
        assert_eq!(interner.acquire(keys[0]), 0);
        assert!(interner.overflow.is_none());
    }

    #[test]
    fn unregister_reclaims_owner_slots_and_backing_ids_while_inflight_guard_pins_aba_safety() {
        let shared = Arc::new(SharedHostTier::new());
        let owner_a = alloc_owner_id();
        let owner_b = alloc_owner_id();
        let bk_a = make_bench_bk(1);
        let bk_b = make_bench_bk(2);
        let origin_1 = [0x11; 32];
        let origin_2 = [0x22; 32];
        let img = Arc::new(
            HostImage::test_payload(vec![0x5Au8; 64 + 32], vec![64], 16, 32)
                .expect("test host image"),
        );

        // Publish and unregister via per-slot unregister (no unregister_owner):
        // owner_slots and BackingInterner must both reclaim immediately at zero live.
        let rec_a = make_bench_record(1, bk_a, origin_1, RecordPages::Full, &img);
        shared.publish(owner_a, &rec_a);
        assert_shared_slab_invariants(&shared);
        shared.unregister(owner_a, rec_a.backing_key, rec_a.origin);
        assert_shared_slab_invariants(&shared);
        {
            let inner = shared.inner.lock().unwrap();
            assert!(!inner.owner_slots.contains_key(&owner_a));
            assert_eq!(inner.backing.live, 0);
            assert!(inner.backing.slots.is_empty());
        }

        // Hold an in-flight PublishClaimGuard for owner_a while unregister_owner(owner_a)
        // runs concurrently; bk_a's backing_id must remain pinned (ABA-free) until guard drop.
        let mut guard =
            shared.claim_publish_unconditional(owner_a, bk_a, origin_1, RecordPages::Full);
        let pinned_id = guard.key.backing_id;
        shared.unregister_owner(owner_a);
        {
            let inner = shared.inner.lock().unwrap();
            assert_eq!(inner.backing.get(bk_a), Some(pinned_id));
            assert_eq!(inner.backing.slots[pinned_id as usize].refs, 1);
        }
        // A different backing key allocated while guard is live gets a distinct ID.
        let rec_b = make_bench_record(2, bk_b, origin_2, RecordPages::Full, &img);
        shared.publish(owner_b, &rec_b);
        {
            let inner = shared.inner.lock().unwrap();
            assert_ne!(inner.backing.get(bk_b), Some(pinned_id));
        }
        // Updating & dropping the stale guard must not collide with bk_b and must
        // cleanly release bk_a's backing slot.
        guard.update_kind(RecordPages::Full);
        drop(guard);
        assert_shared_slab_invariants(&shared);
        {
            let inner = shared.inner.lock().unwrap();
            assert_eq!(inner.backing.get(bk_a), None);
            assert_eq!(inner.backing.live, 1);
        }
        shared.unregister(owner_b, rec_b.backing_key, rec_b.origin);
        assert_shared_slab_invariants(&shared);
        {
            let inner = shared.inner.lock().unwrap();
            assert!(inner.owner_slots.is_empty());
            assert_eq!(inner.backing.live, 0);
            assert!(inner.backing.slots.is_empty());
        }
    }

    #[test]
    fn inflight_bucket_single_multi_update_and_owner_teardown() {
        let c1 = InflightPark {
            claim_id: 1,
            owner_id: 10,
            pages_kind: RecordPages::Full,
        };
        let c2 = InflightPark {
            claim_id: 2,
            owner_id: 20,
            pages_kind: RecordPages::Full,
        };
        let c3 = InflightPark {
            claim_id: 3,
            owner_id: 10,
            pages_kind: RecordPages::Full,
        };
        let delta = RecordPages::Delta {
            base_span: 16,
            base_pages: 1,
            base_origin: [0xAB; 32],
        };

        let mut b = InflightBucket::One(c1);
        b.update_kind(1, delta);
        assert!(b.any(|c| c.claim_id == 1 && c.pages_kind == delta));
        b.push(c2);
        b.push(c3);
        assert_eq!(b.len(), 3);
        b.update_kind(2, delta);
        assert!(b.any(|c| c.claim_id == 2 && c.pages_kind == delta));

        // Removing owner 10 removes c1 & c3 and compacts back to One(c2).
        assert!(b.retain_not_owner(10));
        assert!(matches!(b, InflightBucket::One(c) if c.claim_id == 2));
        assert_eq!(b.remove_claim(999), (false, false));
        assert_eq!(b.remove_claim(2), (true, true));
    }

    #[test]
    fn shared_host_tier_differential_oracle_and_slab_invariants() {
        use std::collections::BTreeSet;

        struct RefSlot {
            shared_id: u64,
            pages_kind: RecordPages,
            owners: BTreeSet<u64>,
            mru_seq: u64,
        }
        struct RefShared {
            next_shared_id: u64,
            mru_clock: u64,
            slots: HashMap<SharedRecordKey, RefSlot>,
        }
        impl RefShared {
            fn new() -> Self {
                Self {
                    next_shared_id: 0,
                    mru_clock: 0,
                    slots: HashMap::new(),
                }
            }
            fn publish(&mut self, owner_id: u64, rec: &HostRecord) {
                let bk = rec.backing_key.unwrap();
                let key = (bk.encoded_bytes(), rec.origin);
                self.mru_clock += 1;
                let seq = self.mru_clock;
                if let Some(slot) = self.slots.get_mut(&key) {
                    let upgrade =
                        slot.pages_kind != RecordPages::Full && rec.pages_kind == RecordPages::Full;
                    slot.owners.insert(owner_id);
                    slot.mru_seq = seq;
                    if upgrade {
                        self.next_shared_id += 1;
                        slot.shared_id = self.next_shared_id;
                        slot.pages_kind = rec.pages_kind;
                    }
                    return;
                }
                self.next_shared_id += 1;
                let mut owners = BTreeSet::new();
                owners.insert(owner_id);
                self.slots.insert(
                    key,
                    RefSlot {
                        shared_id: self.next_shared_id,
                        pages_kind: rec.pages_kind,
                        owners,
                        mru_seq: seq,
                    },
                );
            }
            fn unregister(&mut self, owner_id: u64, bk: BackingStoreKey, origin: [u8; 32]) {
                let key = (bk.encoded_bytes(), origin);
                let remove = if let Some(slot) = self.slots.get_mut(&key) {
                    if !slot.owners.remove(&owner_id) {
                        return;
                    }
                    slot.owners.is_empty()
                } else {
                    return;
                };
                if remove {
                    self.slots.remove(&key);
                }
            }
            fn unregister_owner(&mut self, owner_id: u64) {
                self.slots.retain(|_, slot| {
                    slot.owners.remove(&owner_id);
                    !slot.owners.is_empty()
                });
            }
            fn contains_peer(
                &mut self,
                exclude_owner: u64,
                bk: BackingStoreKey,
                origin: [u8; 32],
                require_full: bool,
            ) -> bool {
                let key = (bk.encoded_bytes(), origin);
                self.mru_clock += 1;
                let seq = self.mru_clock;
                let Some(slot) = self.slots.get_mut(&key) else {
                    return false;
                };
                let ok = slot.owners.iter().any(|&o| o != exclude_owner)
                    && (!require_full || slot.pages_kind == RecordPages::Full);
                if ok {
                    slot.mru_seq = seq;
                }
                ok
            }
            fn full_peers(&self, local_owner: u64) -> Vec<u64> {
                let mut items: Vec<(u64, u64)> = self
                    .slots
                    .values()
                    .filter(|s| !s.owners.contains(&local_owner))
                    .map(|s| (s.mru_seq, s.shared_id))
                    .collect();
                items.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
                items.into_iter().map(|(_, id)| id).collect()
            }
        }

        let bks: Vec<BackingStoreKey> = (0..12u8).map(make_bench_bk).collect();
        let img = Arc::new(
            HostImage::test_payload(vec![0x77u8; 64 + 32], vec![64], 16, 32)
                .expect("test host image"),
        );
        let shared = Arc::new(SharedHostTier::new());
        let mut oracle = RefShared::new();

        // Maintain incremental peer views for owners 1..=6 to verify delta replay parity!
        let mut peer_views: Vec<HashSet<u64>> = vec![HashSet::new(); 7];
        let mut peer_gens = [0u64; 7];

        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next_u64 = || {
            rng = rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };

        let mut active_guards: Vec<PublishClaimGuard> = Vec::new();
        for step in 0..1_000usize {
            let op = next_u64() % 10;
            let owner = (next_u64() % 6) + 1; // 6 owners exercises Small (1..4) AND Many (5..6)!
            let bk = bks[(next_u64() as usize) % bks.len()];
            let origin_id = next_u64() % 32;
            let origin = make_bench_origin(origin_id);

            match op {
                0..=3 => {
                    let kind = if next_u64() % 3 == 0 {
                        RecordPages::Delta {
                            base_span: 16,
                            base_pages: 1,
                            base_origin: make_bench_origin(origin_id + 1_000),
                        }
                    } else {
                        RecordPages::Full
                    };
                    let rec = make_bench_record(step as u64 + 1, bk, origin, kind, &img);
                    shared.publish(owner, &rec);
                    oracle.publish(owner, &rec);
                }
                4..=5 => {
                    shared.unregister(owner, Some(bk), origin);
                    oracle.unregister(owner, bk, origin);
                }
                6 => {
                    let req_full = next_u64() % 2 == 0;
                    assert_eq!(
                        shared.contains_peer(owner, bk, origin, req_full),
                        oracle.contains_peer(owner, bk, origin, req_full),
                        "contains_peer mismatch at step {step}"
                    );
                }
                7 => {
                    // Exercise concurrent in-flight claims (One -> Many -> update_kind -> drop).
                    if active_guards.len() < 4 {
                        let g = shared.claim_publish_unconditional(
                            owner,
                            bk,
                            origin,
                            RecordPages::Full,
                        );
                        active_guards.push(g);
                    } else if let Some(mut g) = active_guards.pop() {
                        if step % 2 == 0 {
                            g.mark_published();
                        }
                        drop(g);
                    }
                }
                8 => {
                    if step % 25 == 0 {
                        shared.unregister_owner(owner);
                        oracle.unregister_owner(owner);
                    } else {
                        // Co-owned thrash on same slot to exercise OwnerIndex dedup compaction.
                        let rec =
                            make_bench_record(step as u64 + 1, bk, origin, RecordPages::Full, &img);
                        shared.publish(owner, &rec);
                        oracle.publish(owner, &rec);
                    }
                }
                _ => {
                    // Sync one owner incrementally and verify exact peer set + full MRU order!
                    let o = owner as usize;
                    match shared.snapshot_peers_since(owner, peer_gens[o]) {
                        PeerSyncDelta::Full {
                            generation,
                            entries,
                        } => {
                            peer_gens[o] = generation;
                            peer_views[o] = entries.iter().map(|e| e.shared_id).collect();
                        }
                        PeerSyncDelta::Incremental { generation, ops } => {
                            peer_gens[o] = generation;
                            for dop in ops {
                                match dop {
                                    PeerDeltaOp::Upsert(e) => {
                                        peer_views[o].insert(e.shared_id);
                                    }
                                    PeerDeltaOp::Remove(id) => {
                                        peer_views[o].remove(&id);
                                    }
                                }
                            }
                        }
                    }
                    let expected_order = oracle.full_peers(owner);
                    let expected_set: HashSet<u64> = expected_order.iter().copied().collect();
                    assert_eq!(
                        peer_views[o], expected_set,
                        "incremental peer view mismatch for owner {owner} at step {step}"
                    );
                    let PeerSyncDelta::Full { entries, .. } = shared.snapshot_peers_since(owner, 0)
                    else {
                        panic!("since_gen=0 must return Full");
                    };
                    let got_order: Vec<u64> = entries.iter().map(|e| e.shared_id).collect();
                    assert_eq!(
                        got_order, expected_order,
                        "full MRU order mismatch for owner {owner} at step {step}"
                    );
                }
            }

            if step % 20 == 0 {
                assert_shared_slab_invariants(&shared);
            }
        }
        active_guards.clear();
        assert_eq!(shared.inflight_len(), 0);
        assert_shared_slab_invariants(&shared);
        for owner in 1..=6u64 {
            let PeerSyncDelta::Full { entries, .. } = shared.snapshot_peers_since(owner, 0) else {
                panic!("expected Full");
            };
            let got_order: Vec<u64> = entries.iter().map(|e| e.shared_id).collect();
            assert_eq!(got_order, oracle.full_peers(owner));
        }
    }

    fn make_test_boot(weights_seed: u8, namespace: &str) -> PrefixBoot {
        PrefixBoot {
            content_id: Some(crate::prefix_cache::ContentDigest::new([0x11; 32])),
            content_origin: Some(crate::serve::ContentOrigin::Declared),
            weights: Some(crate::prefix_cache::ContentDigest::new([weights_seed; 32])),
            tokenizer: Some(crate::prefix_cache::ContentDigest::new([0x33; 32])),
            namespace: namespace.to_string(),
            mode: crate::prefix_cache::ContinuationMode::Ordinary,
            context: crate::prefix_cache::ContextGeometry {
                context_tokens: 4096,
                page_tokens: 16,
            },
            adapter: crate::prefix_cache::AdapterIdentity::Base,
            engram: crate::prefix_cache::EngramIdentity::Legacy,
            capacity_pages: Some(64),
            page_bytes: 65_536,
        }
    }

    #[test]
    fn shared_entry_rebind_shares_prefix_tokens_and_reuses_matching_block_chain() {
        let page_tokens = 16usize;
        let render = RenderIdentity {
            style: 1,
            thinking: true,
        };
        let boot_a = make_test_boot(0x22, "shared-ns");
        let boot_same = make_test_boot(0x22, "shared-ns");
        let boot_other_weights = make_test_boot(0x44, "shared-ns");
        let salt = crate::prefix_cache::CacheSalt::from_raw("tenant-alpha").expect("salt");
        let tokens_arc = Arc::new((0u32..64).collect::<Vec<u32>>());
        let prefix_tokens =
            crate::prefix_cache::PrefixTokens::from_arc_prefix(Arc::clone(&tokens_arc), 64);

        let key = boot_a.key_with_salt_tokens(prefix_tokens, render, Some(salt));
        let orig_chain = Arc::new(crate::session_cache::BlockChain::new(
            page_tokens,
            key.domain_digest(),
            &key.prefix.tokens,
        ));
        let img = Arc::new(
            HostImage::test_payload(vec![0x5A; 4 * 64 + 32], vec![64], page_tokens as u32, 32)
                .expect("test host image"),
        );
        let bk = BackingStoreKey::for_checkpoint(
            boot_a.world_domain_digest(render),
            StateArm::Speculative,
            page_tokens,
            [64u64].into_iter(),
            32,
            key.namespace.as_ref().map(|ns| ns.as_str()),
        );
        let origin = make_bench_origin(42);
        let mut record = HostRecord {
            id: 1,
            origin,
            meta: CachedPrefix {
                key,
                slot: 0,
                page_base: 0,
                pages: Vec::new(),
                lease: None,
                stored_pages: 4,
                page_count: 4,
                snapshot_pages: 0..0,
                in_use: false,
                shared_readers: 0,
                row_reuse_inflight: false,
                poisoned: false,
                host_origin: Some(origin),
                writer: None,
                seq: 1,
                last_used: 1,
                last_active_ms: 0,
                arm: StateArm::Speculative,
                chain: Some(Arc::clone(&orig_chain)),
                link: None,
            },
            image: img,
            pages_kind: RecordPages::Full,
            backing_key: Some(bk),
            peer_sourced: false,
            session: None,
        };

        let shared_entry = SharedHostEntry::from_record(7, &record, bk);
        assert!(shared_entry.tokens.shares_arc(&tokens_arc));
        assert!(shared_entry
            .tokens
            .shares_backing_with(&record.meta.key.prefix.tokens));

        // Identical domain + page_tokens: zero token copy AND zero BlockChain rehash.
        let rebound_same = shared_entry.rebind_meta(&boot_same, page_tokens);
        assert!(rebound_same.key.prefix.tokens.shares_arc(&tokens_arc));
        assert_eq!(rebound_same.key.namespace, record.meta.key.namespace);
        let same_chain = rebound_same.chain.as_ref().expect("chain present");
        assert!(Arc::ptr_eq(same_chain, &orig_chain));

        // Different rank mapped-weights digest: zero token copy, rebuilt domain-bound BlockChain.
        let rebound_other = shared_entry.rebind_meta(&boot_other_weights, page_tokens);
        assert!(rebound_other.key.prefix.tokens.shares_arc(&tokens_arc));
        assert_eq!(rebound_other.key.namespace, record.meta.key.namespace);
        let other_chain = rebound_other.chain.as_ref().expect("chain present");
        assert!(!Arc::ptr_eq(other_chain, &orig_chain));
        let expected_other = crate::session_cache::BlockChain::new(
            page_tokens,
            rebound_other.key.domain_digest(),
            &rebound_other.key.prefix.tokens,
        );
        assert_eq!(other_chain.domain(), rebound_other.key.domain_digest());
        assert_eq!(other_chain.as_ref(), &expected_other);

        // Different page_tokens forces rebuild even on matching weights.
        let rebound_width = shared_entry.rebind_meta(&boot_same, 8);
        assert!(rebound_width.key.prefix.tokens.shares_arc(&tokens_arc));
        let width_chain = rebound_width.chain.as_ref().expect("chain present");
        assert!(!Arc::ptr_eq(width_chain, &orig_chain));
        assert_eq!(width_chain.block_tokens(), 8);

        // Missing published chain falls back cleanly while still sharing PrefixTokens.
        record.meta.chain = None;
        let no_chain_entry = SharedHostEntry::from_record(8, &record, bk);
        let rebound_none = no_chain_entry.rebind_meta(&boot_same, page_tokens);
        assert!(rebound_none.key.prefix.tokens.shares_arc(&tokens_arc));
        assert_eq!(
            rebound_none.chain.as_deref(),
            Some(orig_chain.as_ref()),
            "fallback BlockChain must match precomputed chain exactly"
        );
    }

    #[test]
    fn peer_entry_validator_matches_exact_policy_across_memoized_batches_and_rejections() {
        let page_tokens = 16usize;
        let row_bytes = 32usize;
        let planes = [
            KvPlane {
                va: 0x1000,
                page_bytes: 64,
                pages: 16,
                vmm_vram_bytes: 0,
                vmm_host_chunk_bytes: 0,
            },
            KvPlane {
                va: 0x2000,
                page_bytes: 128,
                pages: 16,
                vmm_vram_bytes: 0,
                vmm_host_chunk_bytes: 0,
            },
        ];
        let boot = make_test_boot(0x22, "shared-ns");
        let img_full = Arc::new(
            HostImage::test_payload(
                vec![0x5A; 2 * (64 + 128) + row_bytes],
                vec![64, 128],
                page_tokens as u32,
                row_bytes,
            )
            .expect("full image"),
        );

        let make_entry = |render: RenderIdentity,
                          arm: StateArm,
                          ns: Option<crate::prefix_cache::CacheNamespace>,
                          bk: BackingStoreKey,
                          img: Arc<HostImage>,
                          pages_kind: RecordPages,
                          page_count: usize| {
            SharedHostEntry {
                shared_id: 1,
                origin: make_bench_origin(1),
                backing_key: bk,
                pages_kind,
                image: img,
                tokens: vec![1u32; 32].into(),
                chain: None,
                render,
                namespace: ns,
                arm,
                reply: false,
                stored_pages: 2,
                page_count,
                writer: None,
                last_used: 1,
                last_active_ms: 0,
                in_chain: false,
                stored_alloc: 0,
                stored_turns: 0,
                had_child: false,
                shared_or_forked: false,
                reused: false,
                session: None,
            }
        };

        let mut validator = PeerEntryValidator::new(&boot, page_tokens, row_bytes, &planes);

        // Exercise > PEER_VALIDATOR_CACHE_LIMIT distinct (render, arm, salt) triples
        // plus repeated cache hits so eviction and memoization are both verified.
        let mut valid_entries = Vec::new();
        for i in 0..20usize {
            let render = RenderIdentity {
                style: (i % 2) as u32,
                thinking: (i % 4) >= 2,
            };
            let arm = if i % 3 == 0 {
                StateArm::Dense
            } else {
                StateArm::Speculative
            };
            let salt = (i > 0).then(|| {
                crate::prefix_cache::CacheSalt::from_raw(&format!("tenant-{i}")).expect("salt")
            });
            let ns = crate::prefix_cache::CacheNamespace::new(
                crate::prefix_cache::CacheNamespace::with_cache_salt(&boot.namespace, salt),
            );
            let bk = BackingStoreKey::for_checkpoint(
                boot.world_domain_digest(render),
                arm,
                page_tokens,
                planes.iter().map(|p| p.page_bytes),
                row_bytes,
                Some(ns.as_str()),
            );
            valid_entries.push(make_entry(
                render,
                arm,
                Some(ns),
                bk,
                Arc::clone(&img_full),
                RecordPages::Full,
                2,
            ));
        }
        for pass in 0..2 {
            for (i, entry) in valid_entries.iter().enumerate() {
                assert!(
                    validator.is_valid(entry),
                    "valid entry {i} rejected on pass {pass}"
                );
            }
        }
        assert!(validator.world_domains.len() <= PEER_VALIDATOR_CACHE_LIMIT);
        assert!(validator.expected_keys.len() <= PEER_VALIDATOR_CACHE_LIMIT);

        let base = &valid_entries[0];

        // Missing namespace, foreign namespace, and forged salt are rejected.
        let mut missing_ns = base.clone();
        missing_ns.namespace = None;
        assert!(!validator.is_valid(&missing_ns));

        let mut foreign_ns = base.clone();
        foreign_ns.namespace = Some(crate::prefix_cache::CacheNamespace::new("other-ns"));
        assert!(!validator.is_valid(&foreign_ns));

        let mut forged_ns = base.clone();
        forged_ns.namespace = Some(crate::prefix_cache::CacheNamespace::new(
            "shared-ns#salt:not-64-hex",
        ));
        assert!(!validator.is_valid(&forged_ns));

        // Mismatched arm (wrong backing key) is rejected even after caching the valid arm.
        let mut wrong_arm = base.clone();
        wrong_arm.arm = StateArm::Speculative;
        assert!(!validator.is_valid(&wrong_arm));

        // Wrong page_count / image pages / row_bytes / page_tokens / plane_widths are rejected.
        let mut short_page_count = base.clone();
        short_page_count.page_count = 1;
        assert!(!validator.is_valid(&short_page_count));

        let mut wrong_kind = base.clone();
        wrong_kind.pages_kind = RecordPages::Delta {
            base_span: 16,
            base_pages: 1,
            base_origin: make_bench_origin(99),
        };
        assert!(!validator.is_valid(&wrong_kind));

        let img_wrong_row = Arc::new(
            HostImage::test_payload(
                vec![0x5A; 2 * (64 + 128) + 64],
                vec![64, 128],
                page_tokens as u32,
                64,
            )
            .expect("wrong row image"),
        );
        let mut wrong_row = base.clone();
        wrong_row.image = img_wrong_row;
        assert!(!validator.is_valid(&wrong_row));

        let img_wrong_widths = Arc::new(
            HostImage::test_payload(
                vec![0x5A; 2 * (64 + 256) + row_bytes],
                vec![64, 256],
                page_tokens as u32,
                row_bytes,
            )
            .expect("wrong width image"),
        );
        let mut wrong_widths = base.clone();
        wrong_widths.image = img_wrong_widths;
        assert!(!validator.is_valid(&wrong_widths));

        let img_wrong_pt = Arc::new(
            HostImage::test_payload(
                vec![0x5A; 2 * (64 + 128) + row_bytes],
                vec![64, 128],
                8,
                row_bytes,
            )
            .expect("wrong page_tokens image"),
        );
        let mut wrong_pt = base.clone();
        wrong_pt.image = img_wrong_pt;
        assert!(!validator.is_valid(&wrong_pt));
    }
}
