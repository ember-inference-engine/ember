//! Data-Parallel Attention + Expert-Parallel MoE (DP-EP) request router,
//! independent per-rank KV page pools, and lockstep EP wave coordinator.
//!
//! Under TP4, all four GPUs execute identical requests and hold identical
//! copies of the MLA latent KV cache (~980 lanes on 4× RTX PRO 6000 Blackwell).
//! Under `--dp-ep`, each rank serves an independent partition of requests with
//! its own rank-local KV pool (unlocking `W×` independent KV capacity, ~3.25×–
//! 3.6× net lanes after DP attention weight replication) while all `W` ranks
//! synchronize at every MoE layer through zero-host-sync `PCIeEpAllToAll`.
//!
//! Because every EP All-to-All barrier involves all `W` ranks, three invariants
//! govern scheduling:
//! 1. **Prefix-affinity routing** ([`DpRankAssigner`]): multi-turn coding-agent
//!    turns should return to the DP rank whose local prefix cache already holds
//!    their prior turns, bounded by a configurable skew cap so hot threads
//!    cannot starve sibling ranks.
//! 2. **Disjoint per-rank KV pools** ([`DpPagePools`]): each rank allocates its
//!    own local physical page IDs `0..pages_per_rank` (what the GPU's
//!    `page_table` indexes) while exposing disjoint global telemetry IDs
//!    `rank * pages_per_rank + local_page`.
//! 3. **Lockstep EP participation** ([`DpEpStepCoordinator`]): every active
//!    wave launches the same graph family across all `W` ranks; ranks with zero
//!    local live tokens still enter the graph with `live_local = 0` so peers'
//!    EP All-to-All dispatch/combine barriers never stall.

use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};

use ember_core::{
    KvHygiene, KvPoolExhausted, PageLease, PagePool, PagePoolStats, ParallelismContract,
};

/// Fast, non-cryptographic 64-bit hasher for single-`u64` prefix-hash keys
/// inside [`DpRankAssigner`]. Not intended for multi-chunk byte slices or
/// unhashed adversarial keys; callers pass already-digested `u64` prefix keys.
#[derive(Default)]
struct PrefixU64Hasher {
    state: u64,
    #[cfg(debug_assertions)]
    writes: u8,
}

impl Hasher for PrefixU64Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.state
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        debug_assert!(
            false,
            "PrefixU64Hasher is specialized for single-u64 keys (got {} bytes)",
            bytes.len()
        );
        for &b in bytes {
            self.state = self
                .state
                .wrapping_mul(0x517c_c1b7_2722_0a95)
                .wrapping_add(u64::from(b));
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        #[cfg(debug_assertions)]
        {
            debug_assert_eq!(
                self.writes, 0,
                "PrefixU64Hasher expects exactly one u64 write per key"
            );
            self.writes = 1;
        }
        // SplitMix64 avalanche: ~3 cycles with full 64-bit mixing even for
        // small sequential integer keys used in session counters and tests.
        let mut x = i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        self.state = x;
    }
}

type PrefixMap<V> = HashMap<u64, V, BuildHasherDefault<PrefixU64Hasher>>;

/// Routing telemetry emitted by [`DpRankAssigner`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AssignStats {
    pub total_assignments: u64,
    pub affinity_hits: u64,
    /// Subset of `affinity_hits` routed to the session's warm secondary rank
    /// (`last_spill != home`) to avoid crossing a captured wide batch bucket or
    /// spilling cold onto a third rank when `home` is full or skew-blocked.
    pub secondary_affinity_hits: u64,
    /// Number of times `home` was promoted to a lighter warm rank on a
    /// structurally imbalanced spill or persistent consecutive spill streak.
    pub home_rebalances: u64,
    pub skew_overrides: u64,
    pub load_balanced: u64,
    pub refusals: u64,
}

/// Consecutive non-home assignments to the same secondary rank required to
/// promote it to `home` when per-rank recent working-set ownership is already
/// balanced. Preserves single (and double) transient spikes on the original
/// `home` while letting persistently contended sessions settle cleanly.
const HOME_PROMOTE_STREAK: u8 = 3;

/// Minimum recent-ownership gap (`recent_owned[old] >= recent_owned[new] + gap`)
/// that promotes `home` immediately when a session spills off `old` to `new`.
/// Avoids oscillation (a 3-session gap becomes 1 after promotion) and keeps
/// small transient 1–2 session differences anchored on `home`.
const HOME_PROMOTE_OWNED_GAP: usize = 3;

/// Active-load divisor for widening fresh keyed-session ownership balancing
/// (`fresh_window = (min_active / FRESH_WINDOW_DIV).clamp(1, max_skew)`).
/// Keeps small cohorts (`min_active < 12`, i.e. `C <= 48`) strictly within
/// `min_active + 1` while widening to ~7..10 lanes during `C128 -> C256`
/// ramp-up so transiently idle/thinking warm sessions do not bias new pins.
const FRESH_WINDOW_DIV: usize = 6;

/// Minimum estimated prompt pages (~4,096 tokens at 128 tok/page) for a
/// brand-new cold arrival (`affinity.is_none()`) to engage per-rank
/// cold-prefill backlog balancing. Keeps small prompts and light-load routing
/// untouched while spreading multi-chunk `EncoderOnly` cold arrivals across
/// all DP ranks.
const COLD_PREFILL_BALANCE_MIN_PAGES: usize = 32;

/// Cold-prefill page excess (~8,192 uncached tokens, 2–4 `EncoderOnly` chunks)
/// above the lightest eligible rank before a rank is deprioritized for
/// additional brand-new cold arrivals.
const COLD_PREFILL_SKEW_PAGES: usize = 64;

/// Active cold-prefill backlog (~16,384 uncached tokens, 4+ `EncoderOnly`
/// chunks) on any rank above which even short interactive arrivals
/// (`estimated_pages < COLD_PREFILL_BALANCE_MIN_PAGES`) and multi-rank
/// shared-preamble content matches steer toward cold-free decode ranks to
/// prevent R3 mixed-workload head-of-line TTFT/ITL stalls.
const HEAVY_COLD_PREFILL_PAGES: usize = 128;

/// Maximum pre-assignment active-lane excess above `min_active` that `#2354`
/// heavy-cold avoidance permits on non-cold ranks. Because a peer at
/// `min_active + HEAVY_COLD_MAX_SKEW` can accept one more arrival and reach
/// `min_active + 3`, post-assignment rank skew stays `<= content_skew` (`3` at
/// `min_active < 8`, `< 6` at `min_active >= 8`), preventing heavy-cold steering
/// from spilling returning warm headerless sessions cold.
const HEAVY_COLD_MAX_SKEW: usize = 2;

/// Maximum `recent_owned` excess a peer rank may accumulate while absorbing
/// brand-new cold arrivals diverted away from a cold-overloaded rank. Bounding
/// this slack keeps long-term warm-session ownership balanced across DP ranks
/// so cold-churn spreading never induces sustained KV eviction skew.
const COLD_PREFILL_MAX_RECENT_SLACK: usize = 2;

/// Quantization granularity (in KV pages, ~4,096 uncached tokens at 128
/// tok/page) for publishing live rank pending-prefill backlog from the wave
/// loop into [`DpRankAssigner`]. Keeps steady decode and small `< 4k`-token
/// multi-turn prefills lock-free (`bucket == 0`) while preserving exact
/// [`COLD_PREFILL_SKEW_PAGES`] (`64`) and [`HEAVY_COLD_PREFILL_PAGES`] (`128`)
/// regime boundaries.
pub(crate) const PREFILL_BACKLOG_QUANTUM_PAGES: usize = 32;

/// Quantization granularity (in KV pages) for publishing live rank KV headroom
/// from the wave loop to [`DpRankAssigner`], keeping idle placement immune to
/// 1-page boot differences and avoiding router mutex traffic on steady waves.
pub(crate) const KV_HEADROOM_QUANTUM_PAGES: usize = 256;

/// Minimum live KV headroom gap (in pages, ~262k tokens / ~228 MiB at 128
/// tok/page) between the most-free eligible rank and a sibling before steering
/// brand-new cold arrivals toward the higher-headroom rank.
const KV_HEADROOM_SKEW_PAGES: usize = 2_048;

/// DeepInfer-style GPU KV occupancy watermark divisor (`90%` used <=>
/// `< 10%` free+peer_reclaimable KV headroom before prefix eviction).
pub(crate) const KV_WATERMARK_FREE_DIVISOR: usize = 10;

/// Free-headroom percentage threshold below which coarse KV-headroom steering
/// activates for brand-new cold arrivals. Above this threshold (`>= 20%` free
/// across all eligible ranks), KV-headroom bucketing is inert so healthy pools
/// preserve exact baseline placement and 4-rank cold-burst spreading.
pub(crate) const KV_PRESSURE_FREE_PCT: usize = 20;

/// Minimum estimated warm-cached KV pages (~32,768 tokens / ~128 KiB matched
/// prompt prefix at ~4 B/tok, 128 tok/page) above which [`DpRankAssigner`]
/// explicitly weighs cold re-prefill cost against waiting briefly on a busy
/// warm rank. Conversations below this threshold preserve exact baseline
/// `max_skew`, `content_skew`, and `affinity_slack` limits.
const LARGE_CACHE_MIN_PAGES: usize = 256;

/// Heuristic prompt bytes per KV page matching `estimate_prompt_pages_with_continuation`
/// (~4 bytes/token × 128 tokens/page).
const BYTES_PER_KV_PAGE: usize = 512;

/// Cached KV pages (~8,192 tokens) equivalent to one extra lane of skew on a
/// warm rank before moving a large-cache conversation onto a cold card.
const LARGE_CACHE_PAGES_PER_SKEW_LANE: usize = 64;

/// Cached KV pages (~16,384 tokens) equivalent to one extra queued lane above
/// `max_lanes_per_rank + affinity_slack` during active continuous epochs.
const LARGE_CACHE_PAGES_PER_SLACK_LANE: usize = 128;

/// Hard upper bound on additional continuous-epoch queue slack granted to a
/// large-cache returning conversation so a stalled or saturated rank still
/// spills cleanly past a bounded wait.
const LARGE_CACHE_MAX_EXTRA_SLACK: usize = 24;

/// Number of leading preamble/early message boundaries retained permanently in
/// [`ContentPrefixes`] while deeper boundaries slide across the tail window.
const CONTENT_PREFIX_HEAD: usize = 8;

/// Maximum progressive cumulative message-prefix hashes carried per request on
/// the stack (zero heap allocation). Conversations with `<= 32` messages record
/// every message boundary verbatim; longer conversations keep the first `8`
/// boundaries (shared preamble/repo/early turns) plus the most recent `24`
/// boundaries (surviving up to 23 parallel tool-result messages in a single
/// turn without losing the prior turn's deepest prefix match).
pub(crate) const MAX_CONTENT_PREFIXES: usize = 32;

/// Stack-allocated progressive cumulative message-prefix fingerprints extracted
/// from a request JSON body during the single-pass accept scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ContentPrefixes {
    entries: [(u64, u32); MAX_CONTENT_PREFIXES],
    len: u8,
    total_bytes: u32,
}

impl Default for ContentPrefixes {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl ContentPrefixes {
    pub(crate) const EMPTY: Self = Self {
        entries: [(0, 0); MAX_CONTENT_PREFIXES],
        len: 0,
        total_bytes: 0,
    };

    #[inline]
    pub(crate) const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(crate) const fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub(crate) const fn total_bytes(&self) -> u32 {
        self.total_bytes
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[(u64, u32)] {
        &self.entries[..self.len as usize]
    }

    /// Append one cumulative message-boundary fingerprint `(hash, cum_bytes)`.
    #[inline]
    pub(crate) fn push(&mut self, hash: u64, cum_bytes: u32) {
        self.total_bytes = self.total_bytes.max(cum_bytes);
        let len = self.len as usize;
        if len < MAX_CONTENT_PREFIXES {
            self.entries[len] = (hash, cum_bytes);
            self.len += 1;
        } else {
            // Preserve the first `CONTENT_PREFIX_HEAD` preamble/early boundaries
            // and slide the tail window forward so the deepest turns and full
            // prompt stay present even across multi-tool bursts.
            self.entries.copy_within(
                CONTENT_PREFIX_HEAD + 1..MAX_CONTENT_PREFIXES,
                CONTENT_PREFIX_HEAD,
            );
            self.entries[MAX_CONTENT_PREFIXES - 1] = (hash, cum_bytes);
        }
    }

    /// Insert a shallow fallback fingerprint `(hash, bytes)` at index `0`
    /// (before any deeper message-boundary fingerprints) so
    /// `lookup_deepest_content_match` falls back to it only when no deeper
    /// boundary matches.
    #[inline]
    pub(crate) fn prepend_shallow(&mut self, hash: u64, bytes: u32) {
        self.total_bytes = self.total_bytes.max(bytes);
        let len = self.len as usize;
        if len < MAX_CONTENT_PREFIXES {
            self.entries.copy_within(0..len, 1);
            self.entries[0] = (hash, bytes);
            self.len += 1;
        } else {
            // Preserve the deepest tail window; shift only the shallow head.
            self.entries.copy_within(0..CONTENT_PREFIX_HEAD - 1, 1);
            self.entries[0] = (hash, bytes);
        }
    }

    /// Mix an out-of-band top-level `system`/`instructions` hash into every
    /// recorded message prefix (order-independent of JSON key placement).
    #[inline]
    pub(crate) fn mix_system(&mut self, sys_hash: u64, sys_bytes: u32) {
        let mixed_seed = sys_hash.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.total_bytes = self.total_bytes.saturating_add(sys_bytes);
        for entry in &mut self.entries[..self.len as usize] {
            entry.0 = entry.0.rotate_left(17) ^ mixed_seed;
            entry.1 = entry.1.saturating_add(sys_bytes);
        }
    }

    /// Scope every progressive prefix fingerprint to a request-level
    /// [`crate::prefix_cache::CacheSalt`] without changing prefix byte lengths,
    /// so requests sharing the same salt coalesce while distinct salts balance
    /// independently across DP ranks.
    pub(crate) fn mix_salt(&mut self, salt: crate::prefix_cache::CacheSalt) {
        let bytes = salt.as_bytes();
        let s0 = u64::from_le_bytes(bytes[0..8].try_into().expect("8 bytes"));
        let s1 = u64::from_le_bytes(bytes[8..16].try_into().expect("8 bytes"));
        let mixed_seed = (s0 ^ s1.rotate_left(31)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for entry in &mut self.entries[..self.len as usize] {
            entry.0 = entry.0.rotate_left(23) ^ mixed_seed;
        }
    }
}

/// One request in arrival order. `owner` is scratch during planning and holds
/// the selected rank (or `None` on refusal) when assignment completes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DpLaneBid {
    pub(crate) prefix_hash: Option<u64>,
    pub(crate) content_prefixes: ContentPrefixes,
    pub(crate) estimated_pages: usize,
    pub(crate) interactive: bool,
    pub(crate) owner: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ContentAffinity {
    warm_mask: u64,
    last_rank: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Affinity {
    home: usize,
    // Initially home. Updated when a turn serves on a non-home rank, and holds
    // the prior `home` after a structural rebalance so the session keeps both
    // warm ranks as a power-of-two pair.
    last_spill: usize,
    // Consecutive non-home assignments to `last_spill`; reset on any `home` hit.
    spill_streak: u8,
    // Whether this entry is currently counted in `recent_owned[home]`.
    in_recent: bool,
    // True once a content-bearing request under this `prefix_hash` has been
    // served on a rank other than `home` (e.g. a shared `X-Session-Id` or
    // `prompt_cache_key` multiplexed across a main agent and subagents).
    multiplexed: bool,
    // Monotonic sequence tick of the entry's active `recent_order` marker.
    last_seq: u64,
    // Bitmask of DP ranks (`rank < 64`) that have served this prefix hash.
    warm_mask: u64,
}

impl Affinity {
    #[inline]
    fn rank_bit(rank: usize) -> u64 {
        if rank < 64 {
            1u64 << rank
        } else {
            0
        }
    }

    #[inline]
    fn is_warm(self, rank: usize) -> bool {
        rank == self.home || rank == self.last_spill || (self.warm_mask & Self::rank_bit(rank)) != 0
    }

    #[inline]
    fn mark_warm(&mut self, rank: usize) {
        self.warm_mask |= Self::rank_bit(rank);
    }
}

/// Prefix-affinity + load-balanced DP rank router.
///
/// Tracks per-rank active lane counts, per-rank free KV page estimates,
/// optional sorted wide batch bucket capacities, a recency-bounded live
/// working-set ownership count per rank, live concurrency per active prefix
/// hash (so concurrent same-prefix bursts spread evenly across ranks while
/// sequential multi-turn turns preserve warm home affinity), and a bounded FIFO
/// affinity map from a request's prefix block hash (e.g. conversation root or
/// session header) to its primary (`home`) and secondary (`last_spill`) warm
/// ranks.
#[derive(Debug)]
pub struct DpRankAssigner {
    world_size: usize,
    max_lanes_per_rank: usize,
    /// Extra per-rank routing headroom reserved strictly for returning warm
    /// sessions (`affinity.is_some()`) during active continuous epochs, so a
    /// full home rank queues briefly in its local `deferred_joins` instead of
    /// cold-spilling tens of thousands of cached tokens onto a cold peer.
    affinity_slack: usize,
    max_skew: usize,
    affinity_capacity: usize,
    recency_window: usize,
    wide_batch_buckets: Vec<usize>,
    active_lanes: Vec<usize>,
    /// Live lanes originally admitted on rank `r` that have migrated onto
    /// another rank via live Wide P2P rebalancing (`david/ember#2334`).
    in_flight_migrations_from: Vec<usize>,
    /// Early `release_with_hash(origin_rank)` calls observed while a migrated
    /// lane was still active on another rank and `active_lanes[origin_rank]`
    /// was already zero; consumed when `revert_migrated_lane` runs on drop.
    pending_origin_releases: Vec<usize>,
    free_pages: Vec<usize>,
    /// Physical GPU KV pool capacity per rank (`pages_per_rank` at boot).
    kv_capacity_pages: Vec<usize>,
    /// Live unused GPU KV headroom per rank (`pool.free_pages() +
    /// peer_block_cache.reclaimable_pages()`, excluding evictable cached
    /// prefixes), kept separate from [`Self::free_pages`] reclaimable admission
    /// capacity so full prefix caches never falsely refuse returning turns.
    kv_headroom_pages: Vec<usize>,
    owned_affinities: Vec<usize>,
    recent_owned: Vec<usize>,
    recent_order: VecDeque<(u64, u64)>,
    access_seq: u64,
    remaining_pins: Vec<usize>,
    /// Live active lease count per `prefix_hash` (at most fleet capacity).
    /// Sequential multi-turn sessions release their prior turn before the next
    /// arrives (`count == 0`); simultaneous identical-prefix bursts observe
    /// `count >= 1` and spread evenly without crossing wide batch buckets or
    /// overflowing saturated ranks via `affinity_slack`.
    active_by_hash: PrefixMap<usize>,
    /// Estimated prompt pages of currently in-flight brand-new Turn-0 cold
    /// sessions per rank (zeroed on `release_with_hash`, returning warm Turn 1+,
    /// or fleet idle).
    active_cold_pages: Vec<usize>,
    /// Live quantized remaining uncached prefill backlog in KV pages per rank,
    /// published by the wave loop (`RankWorld::dp_ep_publish_prefill_backlog`).
    /// Captures returning multi-turn heavy prefill bursts (16k–198k uncached
    /// tokens) that Turn-0 `active_cold_pages` cannot observe.
    live_prefill_pages: Vec<usize>,
    /// In-flight brand-new Turn-0 cold sessions keyed by `prefix_hash` ->
    /// `(rank, estimated_pages)` for exact `active_cold_pages` accounting.
    active_cold_by_hash: PrefixMap<(usize, usize)>,
    /// Per-rank FIFO of unkeyed/headerless (`prefix_hash == None`) in-flight
    /// arrivals' cold-prefill pages (`>= COLD_PREFILL_BALANCE_MIN_PAGES` or `0`
    /// for short/warm unkeyed arrivals while a heavy unkeyed cold entry is
    /// still active on that rank), drained on `release_with_hash(rank, None)`
    /// or whenever `active_lanes[rank]` drops to `0`.
    unkeyed_cold_fifo: Vec<VecDeque<usize>>,
    affinity: PrefixMap<Affinity>,
    affinity_order: VecDeque<u64>,
    /// Bounded FIFO directory mapping cumulative message-prefix content hashes
    /// to the bitmask of DP ranks that have served them. Enables deepest-prefix
    /// routing across distinct session headers sharing identical Turn-1 prompts
    /// (e.g. 4x parallel agent runs) and across multi-turn chats without
    /// session headers (preventing shallow few-shot preamble collisions).
    content_dir: PrefixMap<ContentAffinity>,
    content_order: VecDeque<u64>,
    content_capacity: usize,
    /// Reusable per-batch scratch table mapping `prefix_hash -> (batch_count, pin_seen)`
    /// to eliminate heap allocations on every multi-request arrival wave.
    scratch_batch: PrefixMap<(usize, bool)>,
    /// When true on `world_size >= 4` (even), prefer empty ranks whose fixed
    /// contiguous `CP2` pair sibling (`r ^ 1`) is also idle so cold `C=2`
    /// arrivals spread across `{0, 1}` and `{2, 3}` for simultaneous
    /// `DP2-CP2-EP4` prefill.
    cp2_pair_spread: bool,
    next_rr: usize,
    stats: AssignStats,
}

impl DpRankAssigner {
    /// Create a DP rank assigner for `world_size` independent attention ranks.
    ///
    /// * `max_lanes_per_rank`: hard concurrent lane limit on one rank.
    /// * `pages_per_rank`: initial free KV pages available on each rank.
    /// * `max_skew`: maximum allowed excess of the warm rank's active lane
    ///   count over the least loaded rank that can accept this request.
    /// * `affinity_capacity`: maximum retained prefix-hash entries.
    #[must_use]
    pub fn new(
        world_size: usize,
        max_lanes_per_rank: usize,
        pages_per_rank: usize,
        max_skew: usize,
        affinity_capacity: usize,
    ) -> Self {
        let world = world_size.max(1);
        let affinity_cap = affinity_capacity.max(1);
        let recency_window = world
            .saturating_mul(max_lanes_per_rank)
            .saturating_mul(8)
            .max(64)
            .min(affinity_cap);
        Self {
            world_size: world,
            max_lanes_per_rank,
            affinity_slack: 0,
            max_skew,
            affinity_capacity: affinity_cap,
            recency_window,
            wide_batch_buckets: Vec::new(),
            active_lanes: vec![0; world],
            in_flight_migrations_from: vec![0; world],
            pending_origin_releases: vec![0; world],
            free_pages: vec![pages_per_rank; world],
            kv_capacity_pages: vec![pages_per_rank; world],
            kv_headroom_pages: vec![pages_per_rank; world],
            owned_affinities: vec![0; world],
            recent_owned: vec![0; world],
            recent_order: VecDeque::new(),
            access_seq: 0,
            remaining_pins: vec![0; world],
            active_by_hash: PrefixMap::default(),
            active_cold_pages: vec![0; world],
            live_prefill_pages: vec![0; world],
            active_cold_by_hash: PrefixMap::default(),
            unkeyed_cold_fifo: vec![VecDeque::new(); world],
            affinity: PrefixMap::default(),
            affinity_order: VecDeque::new(),
            content_dir: PrefixMap::default(),
            content_order: VecDeque::new(),
            content_capacity: affinity_cap.saturating_mul(8),
            scratch_batch: PrefixMap::default(),
            cp2_pair_spread: false,
            next_rr: 0,
            stats: AssignStats::default(),
        }
    }

    #[inline]
    fn increment_active_hash(&mut self, prefix_hash: Option<u64>) {
        if let Some(hash) = prefix_hash {
            *self.active_by_hash.entry(hash).or_insert(0) += 1;
        }
    }

    #[inline]
    fn decrement_active_hash(&mut self, prefix_hash: Option<u64>) {
        if self.active_by_hash.is_empty() {
            return;
        }
        if let Some(hash) = prefix_hash {
            if let std::collections::hash_map::Entry::Occupied(mut entry) =
                self.active_by_hash.entry(hash)
            {
                let next = entry.get().saturating_sub(1);
                if next == 0 {
                    entry.remove();
                } else {
                    *entry.get_mut() = next;
                }
            }
        }
    }

    #[inline]
    fn active_hash_count(&self, prefix_hash: Option<u64>) -> usize {
        if self.active_by_hash.is_empty() {
            return 0;
        }
        prefix_hash.map_or(0, |hash| {
            self.active_by_hash.get(&hash).copied().unwrap_or(0)
        })
    }

    #[inline]
    fn record_active_cold(
        &mut self,
        prefix_hash: Option<u64>,
        rank: usize,
        estimated_pages: usize,
    ) {
        if let Some(hash) = prefix_hash {
            if estimated_pages == 0 {
                return;
            }
            if let std::collections::hash_map::Entry::Vacant(slot) =
                self.active_cold_by_hash.entry(hash)
            {
                slot.insert((rank, estimated_pages));
                self.active_cold_pages[rank] =
                    self.active_cold_pages[rank].saturating_add(estimated_pages);
            }
        } else if estimated_pages >= COLD_PREFILL_BALANCE_MIN_PAGES {
            self.unkeyed_cold_fifo[rank].push_back(estimated_pages);
            self.active_cold_pages[rank] =
                self.active_cold_pages[rank].saturating_add(estimated_pages);
        } else if !self.unkeyed_cold_fifo[rank].is_empty() {
            self.unkeyed_cold_fifo[rank].push_back(0);
        }
    }

    #[inline]
    fn note_unkeyed_non_cold(&mut self, prefix_hash: Option<u64>, rank: usize) {
        if prefix_hash.is_none() && !self.unkeyed_cold_fifo[rank].is_empty() {
            self.unkeyed_cold_fifo[rank].push_back(0);
        }
    }

    #[inline]
    fn clear_active_cold(&mut self, prefix_hash: Option<u64>) {
        if self.active_cold_by_hash.is_empty() {
            return;
        }
        if let Some(hash) = prefix_hash {
            if let Some((cold_rank, pages)) = self.active_cold_by_hash.remove(&hash) {
                self.active_cold_pages[cold_rank] =
                    self.active_cold_pages[cold_rank].saturating_sub(pages);
            }
        }
    }

    #[inline]
    fn effective_prefill_pages(&self, rank: usize) -> usize {
        self.active_cold_pages[rank].max(self.live_prefill_pages[rank])
    }

    #[inline]
    fn is_heavy_prefill_rank(&self, rank: usize) -> bool {
        self.effective_prefill_pages(rank) >= HEAVY_COLD_PREFILL_PAGES
    }

    #[inline]
    fn has_heavy_active_cold(&self) -> bool {
        (0..self.world_size).any(|r| self.is_heavy_prefill_rank(r))
    }

    /// Populate `self.scratch_batch` with `(count, false)` for every keyed bid in
    /// `bids` and return whether any `prefix_hash` appears at least twice.
    #[inline]
    fn populate_scratch_batch(&mut self, bids: &[DpLaneBid]) -> bool {
        self.scratch_batch.clear();
        let max_retain = self
            .world_size
            .saturating_mul(self.max_lanes_per_rank)
            .max(256)
            .saturating_mul(2);
        if self.scratch_batch.capacity() > max_retain && bids.len() <= max_retain {
            self.scratch_batch.shrink_to(max_retain);
        }
        let mut has_batch_dups = false;
        for bid in bids {
            if let Some(hash) = bid.prefix_hash {
                let entry = self.scratch_batch.entry(hash).or_insert((0, false));
                entry.0 += 1;
                if entry.0 >= 2 {
                    has_batch_dups = true;
                }
            }
        }
        has_batch_dups
    }

    /// Whether this arrival is part of a genuine concurrent same-prefix burst
    /// (`active_same >= 2`) rather than a sequential returning turn racing its
    /// prior turn's TCP/SSE close (`active_same == 1`).
    ///
    /// Note that `batch_dup` (2+ copies in the same arrival wave) separately
    /// blocks `affinity_slack` and bucket-crossing on `home`, keeping 2-way
    /// bursts balanced across ranks while preserving exact batch-vs-sequential
    /// parity when no wide batch buckets are configured.
    #[inline]
    fn is_concurrent_duplicate(&self, prefix_hash: Option<u64>) -> bool {
        self.active_hash_count(prefix_hash) >= 2
    }

    /// Configure the package's captured wide per-rank batch capacities (e.g.
    /// `[1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 96, 128]`).
    ///
    /// Keeps positive widths `<= max_lanes_per_rank` in sorted, deduplicated
    /// order. When non-empty, fresh keyed placements, batch pin lookahead, and
    /// zero-cold-miss secondary warm redirects avoid pushing `max(active_lanes)`
    /// across the smallest bucket covering `ceil(total_active / world_size)`.
    pub fn set_wide_batch_buckets(&mut self, buckets: impl IntoIterator<Item = usize>) {
        let cap = self.max_lanes_per_rank;
        let mut normalized: Vec<usize> =
            buckets.into_iter().filter(|&b| b > 0 && b <= cap).collect();
        normalized.sort_unstable();
        normalized.dedup();
        self.wide_batch_buckets = normalized;
    }

    /// Configured sorted wide per-rank batch capacities, if any.
    #[must_use]
    pub fn wide_batch_buckets(&self) -> &[usize] {
        &self.wide_batch_buckets
    }

    /// Configure extra per-rank headroom reserved for returning warm sessions
    /// during active continuous DP-EP epochs (`assign_with_slack` /
    /// `assign_batch_with_slack` with `allow_slack = true`).
    pub fn set_affinity_slack(&mut self, slack: usize) {
        self.affinity_slack = slack;
    }

    /// Enable contiguous-pair spread (`{0,1}` vs `{2,3}`) for empty-rank
    /// tie-breaking on signed `DP2-CP2-EP4` packages (`world_size >= 4`, even).
    pub fn set_cp2_pair_spread(&mut self, enabled: bool) {
        self.cp2_pair_spread = enabled;
    }

    /// Configured per-rank affinity queue slack.
    #[must_use]
    pub fn affinity_slack(&self) -> usize {
        self.affinity_slack
    }

    fn target_bucket_for(&self, total_lanes: usize) -> usize {
        if self.wide_batch_buckets.is_empty() {
            return self.max_lanes_per_rank;
        }
        let ideal_per_rank = total_lanes.div_ceil(self.world_size);
        self.wide_batch_buckets
            .iter()
            .copied()
            .find(|&b| b >= ideal_per_rank)
            .unwrap_or(self.max_lanes_per_rank)
            .min(self.max_lanes_per_rank)
    }

    fn recent_refresh_stride(&self) -> u64 {
        (self.recency_window / 4).max(1) as u64
    }

    #[inline]
    fn prune_recent(&mut self) {
        let cutoff = self.access_seq.saturating_sub(self.recency_window as u64);
        if self
            .recent_order
            .front()
            .is_some_and(|&(seq, _)| seq <= cutoff)
        {
            self.prune_recent_slow(cutoff);
        }
    }

    #[cold]
    #[inline(never)]
    fn prune_recent_slow(&mut self, cutoff: u64) {
        while let Some(&(seq, hash)) = self.recent_order.front() {
            if seq > cutoff {
                break;
            }
            self.recent_order.pop_front();
            if let Some(entry) = self.affinity.get_mut(&hash) {
                if entry.last_seq == seq && entry.in_recent {
                    entry.in_recent = false;
                    self.recent_owned[entry.home] = self.recent_owned[entry.home].saturating_sub(1);
                }
            }
        }
    }

    fn touch_recent(&mut self, prefix_hash: u64) {
        let next_seq = self.access_seq.saturating_add(1);
        self.access_seq = next_seq;
        let stride = self.recent_refresh_stride();
        if let Some(entry) = self.affinity.get_mut(&prefix_hash) {
            if !entry.in_recent {
                entry.in_recent = true;
                entry.last_seq = next_seq;
                self.recent_owned[entry.home] = self.recent_owned[entry.home].saturating_add(1);
                self.recent_order.push_back((next_seq, prefix_hash));
            } else if next_seq.saturating_sub(entry.last_seq) >= stride {
                entry.last_seq = next_seq;
                self.recent_order.push_back((next_seq, prefix_hash));
            }
        }
        self.prune_recent();
    }

    fn touch_recent_home_fast(&mut self, prefix_hash: u64, snapshot: Affinity) {
        let next_seq = self.access_seq.saturating_add(1);
        let stride = self.recent_refresh_stride();
        if snapshot.spill_streak == 0
            && snapshot.in_recent
            && next_seq.saturating_sub(snapshot.last_seq) < stride
        {
            self.access_seq = next_seq;
            self.prune_recent();
            return;
        }
        self.access_seq = next_seq;
        if let Some(entry) = self.affinity.get_mut(&prefix_hash) {
            entry.spill_streak = 0;
            if !entry.in_recent {
                entry.in_recent = true;
                entry.last_seq = next_seq;
                self.recent_owned[entry.home] = self.recent_owned[entry.home].saturating_add(1);
                self.recent_order.push_back((next_seq, prefix_hash));
            } else if next_seq.saturating_sub(entry.last_seq) >= stride {
                entry.last_seq = next_seq;
                self.recent_order.push_back((next_seq, prefix_hash));
            }
        }
        self.prune_recent();
    }

    fn record_secondary_use(&mut self, prefix_hash: u64, rank: usize) {
        // Refresh recency first so `recent_owned[old_home]` includes this key
        // before testing the structural ownership gap.
        self.touch_recent(prefix_hash);
        let Some(entry) = self.affinity.get_mut(&prefix_hash) else {
            return;
        };
        entry.mark_warm(rank);
        let old_home = entry.home;
        if old_home == rank {
            entry.spill_streak = 0;
            return;
        }
        let structural_gap = self.recent_owned[old_home]
            >= self.recent_owned[rank]
                .saturating_add(HOME_PROMOTE_OWNED_GAP.max(self.max_lanes_per_rank / 8));
        let promote = if structural_gap {
            true
        } else if entry.last_spill == rank {
            entry.spill_streak = entry.spill_streak.saturating_add(1);
            entry.spill_streak >= HOME_PROMOTE_STREAK
        } else {
            entry.last_spill = rank;
            entry.spill_streak = 1;
            false
        };
        if promote {
            self.owned_affinities[old_home] = self.owned_affinities[old_home].saturating_sub(1);
            self.owned_affinities[rank] = self.owned_affinities[rank].saturating_add(1);
            if entry.in_recent {
                self.recent_owned[old_home] = self.recent_owned[old_home].saturating_sub(1);
                self.recent_owned[rank] = self.recent_owned[rank].saturating_add(1);
            }
            entry.last_spill = old_home;
            entry.home = rank;
            entry.spill_streak = 0;
            self.stats.home_rebalances += 1;
        }
    }

    #[must_use]
    pub fn world_size(&self) -> usize {
        self.world_size
    }

    #[must_use]
    pub fn active_lanes(&self, rank: usize) -> usize {
        self.active_lanes.get(rank).copied().unwrap_or(0)
    }

    #[must_use]
    pub fn total_active_lanes(&self) -> usize {
        self.active_lanes.iter().sum()
    }

    #[must_use]
    pub fn stats(&self) -> AssignStats {
        self.stats
    }

    /// Synchronize rank `rank`'s observed free KV page count from its [`PagePool`].
    pub fn update_free_pages(&mut self, rank: usize, free_pages: usize) {
        if let Some(slot) = self.free_pages.get_mut(rank) {
            *slot = free_pages;
        }
    }

    /// Seed rank `rank`'s physical KV pool capacity and initial live headroom at boot.
    pub fn set_kv_capacity(&mut self, rank: usize, capacity_pages: usize) {
        if let Some(cap) = self.kv_capacity_pages.get_mut(rank) {
            *cap = capacity_pages;
        }
        if let Some(headroom) = self.kv_headroom_pages.get_mut(rank) {
            *headroom = capacity_pages;
        }
    }

    /// Publish rank `rank`'s live reclaimable GPU KV headroom (`free_pages +
    /// peer_reclaimable_pages + idle_unpinned_prefix_pages`) without altering
    /// [`Self::free_pages`] admission capacity.
    pub fn update_kv_headroom(
        &mut self,
        rank: usize,
        headroom_pages: usize,
        capacity_pages: usize,
    ) {
        if rank >= self.world_size {
            return;
        }
        if capacity_pages > 0 {
            self.kv_capacity_pages[rank] = capacity_pages;
        }
        let cap = self.kv_capacity_pages[rank];
        self.kv_headroom_pages[rank] = if cap > 0 {
            headroom_pages.min(cap)
        } else {
            headroom_pages
        };
    }

    /// Publish rank `rank`'s live remaining uncached prefill backlog in KV
    /// pages (quantized at [`PREFILL_BACKLOG_QUANTUM_PAGES`]).
    pub fn update_prefill_backlog(&mut self, rank: usize, pending_prefill_pages: usize) {
        if let Some(slot) = self.live_prefill_pages.get_mut(rank) {
            *slot = pending_prefill_pages;
        }
    }

    #[cfg(test)]
    pub(crate) fn live_prefill_pages_snapshot(&self) -> Vec<usize> {
        self.live_prefill_pages.clone()
    }

    /// True when rank `rank` has crossed the `90%` GPU KV occupancy watermark
    /// (`kv_headroom_pages < 10%` of `kv_capacity_pages`).
    #[inline]
    pub fn is_kv_tight(&self, rank: usize) -> bool {
        let cap = self.kv_capacity_pages.get(rank).copied().unwrap_or(0);
        cap > 0
            && self
                .kv_headroom_pages
                .get(rank)
                .copied()
                .unwrap_or(cap)
                .saturating_mul(KV_WATERMARK_FREE_DIVISOR)
                < cap
    }

    /// True when rank `rank` has dropped below [`KV_PRESSURE_FREE_PCT`]% live
    /// free+peer_reclaimable KV headroom.
    #[inline]
    pub fn is_kv_pressured(&self, rank: usize) -> bool {
        let cap = self.kv_capacity_pages.get(rank).copied().unwrap_or(0);
        cap > 0
            && self
                .kv_headroom_pages
                .get(rank)
                .copied()
                .unwrap_or(cap)
                .saturating_mul(100)
                < cap.saturating_mul(KV_PRESSURE_FREE_PCT)
    }

    /// Explicitly pin a prefix hash to `rank` (e.g. after restoring a snapshot
    /// or warming a shared system prompt prefix on a rank).
    pub fn record_affinity(&mut self, prefix_hash: u64, rank: usize) {
        if rank >= self.world_size {
            return;
        }
        if let Some(prev) = self.affinity.get_mut(&prefix_hash) {
            let old = prev.home;
            if old != rank {
                self.owned_affinities[old] = self.owned_affinities[old].saturating_sub(1);
                self.owned_affinities[rank] = self.owned_affinities[rank].saturating_add(1);
                if prev.in_recent {
                    self.recent_owned[old] = self.recent_owned[old].saturating_sub(1);
                    self.recent_owned[rank] = self.recent_owned[rank].saturating_add(1);
                }
                prev.home = rank;
                prev.last_spill = rank;
                prev.spill_streak = 0;
                prev.warm_mask = Affinity::rank_bit(rank);
            }
            self.touch_recent(prefix_hash);
            return;
        }
        self.insert_new_affinity(prefix_hash, rank);
    }

    /// Insert an affinity already proven absent by the caller's initial lookup.
    fn insert_new_affinity(&mut self, prefix_hash: u64, rank: usize) {
        if self.affinity.len() >= self.affinity_capacity {
            while let Some(evicted) = self.affinity_order.pop_front() {
                if let Some(old) = self.affinity.remove(&evicted) {
                    self.owned_affinities[old.home] =
                        self.owned_affinities[old.home].saturating_sub(1);
                    if old.in_recent {
                        self.recent_owned[old.home] = self.recent_owned[old.home].saturating_sub(1);
                    }
                    break;
                }
            }
        }
        let next_seq = self.access_seq.saturating_add(1);
        self.access_seq = next_seq;
        let previous = self.affinity.insert(
            prefix_hash,
            Affinity {
                home: rank,
                last_spill: rank,
                spill_streak: 0,
                in_recent: true,
                multiplexed: false,
                last_seq: next_seq,
                warm_mask: Affinity::rank_bit(rank),
            },
        );
        debug_assert!(previous.is_none(), "new affinity was already present");
        self.owned_affinities[rank] = self.owned_affinities[rank].saturating_add(1);
        self.recent_owned[rank] = self.recent_owned[rank].saturating_add(1);
        self.recent_order.push_back((next_seq, prefix_hash));
        self.affinity_order.push_back(prefix_hash);
        self.prune_recent();
    }

    fn has_capacity(&self, rank: usize, estimated_pages: usize) -> bool {
        self.active_lanes[rank] < self.max_lanes_per_rank
            && self.free_pages[rank] >= estimated_pages
    }

    #[inline]
    fn cached_pages_from_match(match_bytes: u32) -> usize {
        (match_bytes as usize) / BYTES_PER_KV_PAGE
    }

    /// Effective skew budget for a returning turn with `cached_pages` warm on
    /// its target rank: keeps baseline `base_skew` when `max_skew == 0` or
    /// `cached_pages < LARGE_CACHE_MIN_PAGES`, and otherwise lifts the budget
    /// from at least `max_skew` plus `cached_pages / LARGE_CACHE_PAGES_PER_SKEW_LANE`
    /// (bounded by `max_lanes_per_rank`) so large cached conversations weigh
    /// cold re-prefill cost against temporary card skew.
    #[inline]
    fn large_cache_skew_limit(&self, base_skew: usize, cached_pages: usize) -> usize {
        if self.max_skew == 0 || cached_pages < LARGE_CACHE_MIN_PAGES {
            return base_skew;
        }
        let bonus = cached_pages / LARGE_CACHE_PAGES_PER_SKEW_LANE;
        base_skew
            .max(self.max_skew)
            .saturating_add(bonus)
            .min(self.max_lanes_per_rank)
    }

    /// Bounded extra continuous-epoch queue slack above `max_lanes_per_rank +
    /// affinity_slack` for returning conversations with large warm caches
    /// (`>= LARGE_CACHE_MIN_PAGES`), keeping baseline slack untouched for small
    /// prompts, wave/narrow mode (`!allow_slack`), and zero-slack configs.
    #[inline]
    fn large_cache_extra_slack(&self, allow_slack: bool, cached_pages: usize) -> usize {
        if !allow_slack || self.affinity_slack == 0 || cached_pages < LARGE_CACHE_MIN_PAGES {
            return 0;
        }
        (cached_pages / LARGE_CACHE_PAGES_PER_SLACK_LANE)
            .min(self.max_lanes_per_rank / 2)
            .min(LARGE_CACHE_MAX_EXTRA_SLACK)
    }

    #[inline]
    fn has_affinity_capacity(
        &self,
        rank: usize,
        estimated_pages: usize,
        allow_slack: bool,
    ) -> bool {
        self.has_affinity_capacity_with_extra_slack(rank, estimated_pages, allow_slack, 0)
    }

    #[inline]
    fn has_affinity_capacity_with_extra_slack(
        &self,
        rank: usize,
        estimated_pages: usize,
        allow_slack: bool,
        extra_slack: usize,
    ) -> bool {
        let cap = if allow_slack {
            self.max_lanes_per_rank
                .saturating_add(self.affinity_slack)
                .saturating_add(extra_slack)
        } else {
            self.max_lanes_per_rank
        };
        self.active_lanes[rank] < cap && self.free_pages[rank] >= estimated_pages
    }

    fn needs_pin_lookahead(&self, bids: &[DpLaneBid]) -> bool {
        if bids.len() <= 1 {
            return false;
        }
        // Before bid i, each rank has used at most i more slots, and there
        // are at most n - i - 1 later pins. With n free slots below the active
        // batch bucket (which is `<= max_lanes_per_rank`) on every rank at
        // entry, no later pin can bind against either the hard cap or the
        // target wide batch bucket, regardless of page eligibility.
        let total_next = self.total_active_lanes().saturating_add(bids.len());
        let cap = self.target_bucket_for(total_next);
        if cap
            .checked_sub(bids.len())
            .is_some_and(|limit| self.active_lanes.iter().all(|&active| active <= limit))
        {
            return false;
        }
        // A flexible request must not be steered onto the only rank that
        // could take a later, page-constrained request.
        let min_pages = *self.free_pages.iter().min().expect("nonempty rank world");
        bids.iter().all(|bid| bid.estimated_pages <= min_pages)
    }

    /// Only an equal-load fallback may yield to a later, already warm bid.
    /// Snapshot owners before routing: fresh assignments can change the affinity map.
    pub(crate) fn assign_batch(&mut self, bids: &mut [DpLaneBid]) {
        self.assign_batch_with_slack(bids, false);
    }

    /// Record cumulative content-prefix hashes as warm on `rank`.
    fn record_content_prefixes(&mut self, prefixes: &ContentPrefixes, rank: usize) {
        if prefixes.is_empty() || self.content_capacity == 0 {
            return;
        }
        let bit = Affinity::rank_bit(rank);
        for &(hash, _) in prefixes.as_slice() {
            if let Some(entry) = self.content_dir.get_mut(&hash) {
                entry.warm_mask |= bit;
                entry.last_rank = rank;
            } else {
                while self.content_dir.len() >= self.content_capacity {
                    let Some(oldest) = self.content_order.pop_front() else {
                        break;
                    };
                    self.content_dir.remove(&oldest);
                }
                self.content_dir.insert(
                    hash,
                    ContentAffinity {
                        warm_mask: bit,
                        last_rank: rank,
                    },
                );
                self.content_order.push_back(hash);
            }
        }
    }

    /// Walk `prefixes` from deepest (longest) to shallowest and return the
    /// deepest prefix held by a strict non-empty subset of ranks
    /// (`1 <= warm_ranks < world_size`). If a prefix is already warm on every
    /// rank (`warm_ranks >= world_size`), stop immediately so normal load
    /// balancing spreads traffic across all warm ranks.
    fn lookup_deepest_content_match(
        &self,
        prefixes: &ContentPrefixes,
    ) -> Option<(u64, usize, u32, u32)> {
        if prefixes.is_empty() || self.world_size <= 1 || self.content_dir.is_empty() {
            return None;
        }
        let world_mask = if self.world_size >= 64 {
            u64::MAX
        } else {
            (1u64 << self.world_size) - 1
        };
        let total_bytes = prefixes.total_bytes();
        for &(hash, bytes) in prefixes.as_slice().iter().rev() {
            if bytes == 0 {
                continue;
            }
            if let Some(entry) = self.content_dir.get(&hash) {
                let mask = entry.warm_mask & world_mask;
                let warm_count = mask.count_ones() as usize;
                if warm_count >= self.world_size {
                    return None;
                }
                if warm_count > 0 {
                    return Some((mask, entry.last_rank, bytes, total_bytes));
                }
            }
        }
        None
    }

    /// Return the unique warm owner rank for a headerless `content_prefixes`
    /// bid when its deepest match is held by exactly one rank and passes the
    /// deep-match threshold (`>= 50%` of bytes or `>= 4 KiB`).
    #[inline]
    fn unique_content_pin_owner(
        &self,
        prefixes: &ContentPrefixes,
        estimated_pages: usize,
        allow_slack: bool,
    ) -> Option<usize> {
        let (warm_mask, _, match_bytes, total_bytes) =
            self.lookup_deepest_content_match(prefixes)?;
        if warm_mask.count_ones() != 1 {
            return None;
        }
        let deep_match = match_bytes.saturating_mul(2) >= total_bytes || match_bytes >= 4_096;
        if !deep_match {
            return None;
        }
        let home = warm_mask.trailing_zeros() as usize;
        if home < self.world_size && self.has_affinity_capacity(home, estimated_pages, allow_slack)
        {
            Some(home)
        } else {
            None
        }
    }

    /// Record cumulative content-prefix hashes as warm on `rank`, and mark
    /// `prefix_hash` as multiplexed when a content-bearing request lands on a
    /// rank other than its `home`.
    fn record_content_and_multiplex(
        &mut self,
        prefix_hash: Option<u64>,
        prefixes: &ContentPrefixes,
        rank: usize,
    ) {
        if prefixes.is_empty() {
            return;
        }
        if let Some(hash) = prefix_hash {
            if let Some(entry) = self.affinity.get_mut(&hash) {
                if entry.home != rank {
                    entry.multiplexed = true;
                }
            }
        }
        self.record_content_prefixes(prefixes, rank);
    }

    /// Return the deepest byte length in `prefixes` that is warm on `rank` and
    /// not yet warm on every rank in the world (i.e. rank-specific cache that
    /// would be lost if moved off `rank`).
    fn matched_bytes_on_rank(&self, prefixes: &ContentPrefixes, rank: usize) -> u32 {
        if prefixes.is_empty() || self.world_size <= 1 || self.content_dir.is_empty() {
            return 0;
        }
        let world_mask = if self.world_size >= 64 {
            u64::MAX
        } else {
            (1u64 << self.world_size) - 1
        };
        let bit = Affinity::rank_bit(rank);
        for &(hash, bytes) in prefixes.as_slice().iter().rev() {
            if bytes == 0 {
                continue;
            }
            if let Some(entry) = self.content_dir.get(&hash) {
                let mask = entry.warm_mask & world_mask;
                if (mask.count_ones() as usize) >= self.world_size {
                    return 0;
                }
                if (mask & bit) != 0 {
                    return bytes;
                }
            }
        }
        0
    }

    #[inline]
    fn affinity_home_cached_pages(
        &self,
        home: usize,
        content_prefixes: &ContentPrefixes,
        estimated_pages: usize,
    ) -> usize {
        if content_prefixes.is_empty() {
            estimated_pages
        } else {
            Self::cached_pages_from_match(self.matched_bytes_on_rank(content_prefixes, home))
        }
    }

    /// Check whether progressive `content_prefixes` should disambiguate a
    /// multiplexed `prefix_hash` (e.g. a shared `X-Session-Id` or
    /// `prompt_cache_key` reused across a main agent and concurrent subagents).
    ///
    /// Single-rank non-concurrent sessions (`!concurrent_dup && !batch_dup &&
    /// !a.multiplexed`) return `None` in O(1) without touching `content_dir`,
    /// preserving the zero-overhead fast path. Exact prompt duplicates
    /// (`match_bytes == total_bytes`) during concurrent or same-batch bursts
    /// (`concurrent_dup || batch_dup`) also return `None` so replicated Turn-1
    /// bursts continue spreading evenly across ranks.
    #[inline]
    fn lookup_multiplexed_content_match(
        &self,
        affinity: Option<Affinity>,
        concurrent_dup: bool,
        batch_dup: bool,
        content_prefixes: &ContentPrefixes,
    ) -> Option<(u64, usize, u32, u32)> {
        if content_prefixes.is_empty() {
            return None;
        }
        let multiplexed = concurrent_dup || batch_dup || affinity.is_some_and(|a| a.multiplexed);
        if !multiplexed {
            return None;
        }
        let matched @ (_, _, match_bytes, total_bytes) =
            self.lookup_deepest_content_match(content_prefixes)?;
        if (concurrent_dup || batch_dup) && match_bytes == total_bytes {
            return None;
        }
        Some(matched)
    }

    /// Batch assignment with optional continuous-epoch affinity slack.
    pub(crate) fn assign_batch_with_slack(&mut self, bids: &mut [DpLaneBid], allow_slack: bool) {
        if bids.len() <= 1 {
            for bid in bids {
                bid.owner = self.assign_inner::<false>(
                    bid.prefix_hash,
                    bid.content_prefixes,
                    bid.estimated_pages,
                    allow_slack,
                    false,
                    bid.interactive,
                );
            }
            return;
        }
        let has_batch_dups = self.populate_scratch_batch(bids);
        if !self.needs_pin_lookahead(bids) {
            for bid in bids {
                let batch_dup = has_batch_dups
                    && bid
                        .prefix_hash
                        .is_some_and(|h| self.scratch_batch.get(&h).is_some_and(|&(c, _)| c >= 2));
                bid.owner = self.assign_inner::<false>(
                    bid.prefix_hash,
                    bid.content_prefixes,
                    bid.estimated_pages,
                    allow_slack,
                    batch_dup,
                    bid.interactive,
                );
            }
            return;
        }
        for bid in bids.iter_mut() {
            bid.owner = match bid.prefix_hash {
                Some(hash) => {
                    let is_dup = self.is_concurrent_duplicate(Some(hash));
                    let batch_dup = has_batch_dups
                        && self.scratch_batch.get(&hash).is_some_and(|&(c, _)| c >= 2);
                    let affinity = self.affinity.get(&hash).copied();
                    if let Some((warm_mask, _, match_bytes, total_bytes)) = self
                        .lookup_multiplexed_content_match(
                            affinity,
                            is_dup,
                            batch_dup,
                            &bid.content_prefixes,
                        )
                    {
                        let deep_match =
                            match_bytes.saturating_mul(2) >= total_bytes || match_bytes >= 4_096;
                        if warm_mask.count_ones() == 1 && deep_match {
                            let home = warm_mask.trailing_zeros() as usize;
                            (home < self.world_size
                                && self.has_affinity_capacity(home, bid.estimated_pages, false))
                            .then_some(home)
                        } else {
                            None
                        }
                    } else if is_dup || self.scratch_batch.get(&hash).is_some_and(|&(_, seen)| seen)
                    {
                        None
                    } else if let Some(home) = affinity.map(|a| a.home) {
                        if self.active_lanes[home] < self.max_lanes_per_rank {
                            if let Some(slot) = self.scratch_batch.get_mut(&hash) {
                                slot.1 = true;
                            }
                            Some(home)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                None => {
                    self.unique_content_pin_owner(&bid.content_prefixes, bid.estimated_pages, false)
                }
            };
            if let Some(r) = bid.owner {
                self.remaining_pins[r] += 1;
            }
        }
        for bid in bids {
            if let Some(r) = bid.owner {
                self.remaining_pins[r] -= 1;
            }
            let batch_dup = has_batch_dups
                && bid
                    .prefix_hash
                    .is_some_and(|h| self.scratch_batch.get(&h).is_some_and(|&(c, _)| c >= 2));
            bid.owner = self.assign_inner::<true>(
                bid.prefix_hash,
                bid.content_prefixes,
                bid.estimated_pages,
                allow_slack,
                batch_dup,
                bid.interactive,
            );
        }
    }

    /// Select a DP rank for an incoming request turn.
    ///
    /// Returns `None` only when every rank is either at `max_lanes_per_rank` or
    /// lacks `estimated_pages` free KV pages.
    pub fn assign(&mut self, prefix_hash: Option<u64>, estimated_pages: usize) -> Option<usize> {
        self.assign_with_slack(prefix_hash, estimated_pages, false)
    }

    /// Select a DP rank for an incoming request turn, optionally permitting a
    /// returning warm session (`prefix_hash` already pinned) to exceed
    /// `max_lanes_per_rank` by up to `affinity_slack` so it queues briefly in
    /// its warm home rank's `deferred_joins` instead of cold-spilling.
    pub fn assign_with_slack(
        &mut self,
        prefix_hash: Option<u64>,
        estimated_pages: usize,
        allow_slack: bool,
    ) -> Option<usize> {
        self.assign_with_slack_and_content(
            prefix_hash,
            ContentPrefixes::EMPTY,
            estimated_pages,
            allow_slack,
        )
    }

    /// [`Self::assign_with_slack`] with progressive message-prefix hashes for
    /// deepest content-prefix routing.
    pub(crate) fn assign_with_slack_and_content(
        &mut self,
        prefix_hash: Option<u64>,
        content_prefixes: ContentPrefixes,
        estimated_pages: usize,
        allow_slack: bool,
    ) -> Option<usize> {
        self.assign_inner::<false>(
            prefix_hash,
            content_prefixes,
            estimated_pages,
            allow_slack,
            false,
            false,
        )
    }

    /// Affinity-aware balanced owner assignment used while a dual-mode
    /// package executes in [`crate::dual_mode::ExecutionMode::Narrow`].
    ///
    /// Only `owner_rank` publishes `SessionCache` entries and snapshot rows
    /// (`--exact-continue` / `--reply-continue`), while all `W` ranks run
    /// TP-Attention in lockstep over the union of Narrow lanes (so small
    /// per-rank owner skew has zero GPU compute cost in Narrow mode). Allowing
    /// a bounded narrow skew (`self.max_skew.min(2)`) keeps returning turns on
    /// their warm `home` rank instead of triggering cold cross-rank hydration
    /// bounces when a sibling rank finishes a few milliseconds earlier, while
    /// concurrent same-prefix bursts spread strictly by `min_active` (preferring
    /// already-warm ranks on ties) so zero-copy `Narrow -> Wide` flips land
    /// evenly inside the smallest captured Wide batch bucket. Fresh keyed
    /// sessions balance `owned_affinities` within `min_active + 1` so
    /// multi-turn fleets enter Wide C64/C128 with an even session partition
    /// across ranks.
    pub fn assign_narrow_balanced(
        &mut self,
        prefix_hash: Option<u64>,
        estimated_pages: usize,
    ) -> Option<usize> {
        self.assign_narrow_balanced_with_content(
            prefix_hash,
            ContentPrefixes::EMPTY,
            estimated_pages,
        )
    }

    /// [`Self::assign_narrow_balanced`] routing headerless turns via
    /// progressive message-prefix hashes and recording those hashes onto the
    /// selected owner rank for both Narrow and post-widen Wide affinity.
    pub(crate) fn assign_narrow_balanced_with_content(
        &mut self,
        prefix_hash: Option<u64>,
        content_prefixes: ContentPrefixes,
        estimated_pages: usize,
    ) -> Option<usize> {
        let rank = self.assign_narrow_inner::<false>(
            prefix_hash,
            content_prefixes,
            estimated_pages,
            false,
            false,
        );
        if let Some(r) = rank {
            self.record_content_and_multiplex(prefix_hash, &content_prefixes, r);
        }
        rank
    }

    /// Assign a batch of Narrow arrivals while keeping equal-load fallbacks
    /// from taking a rank that a later warm bid in the same batch prefers.
    pub(crate) fn assign_narrow_batch(&mut self, bids: &mut [DpLaneBid]) {
        if bids.len() <= 1 {
            for bid in bids {
                let rank = self.assign_narrow_inner::<false>(
                    bid.prefix_hash,
                    bid.content_prefixes,
                    bid.estimated_pages,
                    false,
                    bid.interactive,
                );
                if let Some(r) = rank {
                    self.record_content_and_multiplex(bid.prefix_hash, &bid.content_prefixes, r);
                }
                bid.owner = rank;
            }
            return;
        }
        let mut has_batch_dups = self.populate_scratch_batch(bids);
        // Track identical headerless prompts (`prefix_hash == None`) in the
        // same Narrow arrival batch so concurrent identical cold primers spread
        // evenly across ranks for zero-copy Narrow -> Wide flips.
        for bid in bids.iter() {
            if bid.prefix_hash.is_none() {
                if let Some(&(deepest, _)) = bid.content_prefixes.as_slice().last() {
                    let entry = self.scratch_batch.entry(deepest).or_insert((0, false));
                    entry.0 += 1;
                    if entry.0 >= 2 {
                        has_batch_dups = true;
                    }
                }
            }
        }
        for bid in bids.iter_mut() {
            bid.owner = match bid.prefix_hash {
                Some(hash) => {
                    let is_dup = self.is_concurrent_duplicate(Some(hash));
                    let batch_dup = has_batch_dups
                        && self.scratch_batch.get(&hash).is_some_and(|&(c, _)| c >= 2);
                    let affinity = self.affinity.get(&hash).copied();
                    if let Some((warm_mask, _, _, _)) = self.lookup_multiplexed_content_match(
                        affinity,
                        is_dup,
                        batch_dup,
                        &bid.content_prefixes,
                    ) {
                        if warm_mask.count_ones() == 1 {
                            let home = warm_mask.trailing_zeros() as usize;
                            (home < self.world_size && self.has_capacity(home, bid.estimated_pages))
                                .then_some(home)
                        } else {
                            None
                        }
                    } else if is_dup || self.scratch_batch.get(&hash).is_some_and(|&(_, seen)| seen)
                    {
                        None
                    } else if let Some(home) = affinity.map(|a| a.home) {
                        if self.has_capacity(home, bid.estimated_pages) {
                            if let Some(slot) = self.scratch_batch.get_mut(&hash) {
                                slot.1 = true;
                            }
                            Some(home)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                None => {
                    let dup_key = bid.content_prefixes.as_slice().last().map(|&(h, _)| h);
                    let is_dup = dup_key.is_some_and(|h| {
                        self.scratch_batch
                            .get(&h)
                            .is_some_and(|&(c, seen)| c >= 2 || seen)
                    });
                    if is_dup {
                        None
                    } else {
                        let owner = self
                            .lookup_deepest_content_match(&bid.content_prefixes)
                            .and_then(|(warm_mask, _, _, _)| {
                                if warm_mask.count_ones() != 1 {
                                    return None;
                                }
                                let home = warm_mask.trailing_zeros() as usize;
                                (home < self.world_size
                                    && self.has_capacity(home, bid.estimated_pages))
                                .then_some(home)
                            });
                        if owner.is_some() {
                            if let Some(h) = dup_key {
                                if let Some(slot) = self.scratch_batch.get_mut(&h) {
                                    slot.1 = true;
                                }
                            }
                        }
                        owner
                    }
                }
            };
            if let Some(r) = bid.owner {
                self.remaining_pins[r] += 1;
            }
        }
        for bid in bids {
            if let Some(r) = bid.owner {
                self.remaining_pins[r] -= 1;
            }
            let dup_key = bid
                .prefix_hash
                .or_else(|| bid.content_prefixes.as_slice().last().map(|&(h, _)| h));
            let batch_dup = has_batch_dups
                && dup_key
                    .is_some_and(|h| self.scratch_batch.get(&h).is_some_and(|&(c, _)| c >= 2));
            let rank = self.assign_narrow_inner::<true>(
                bid.prefix_hash,
                bid.content_prefixes,
                bid.estimated_pages,
                batch_dup,
                bid.interactive,
            );
            if let Some(r) = rank {
                self.record_content_and_multiplex(bid.prefix_hash, &bid.content_prefixes, r);
            }
            bid.owner = rank;
        }
    }

    fn assign_narrow_inner<const LOOKAHEAD: bool>(
        &mut self,
        prefix_hash: Option<u64>,
        content_prefixes: ContentPrefixes,
        estimated_pages: usize,
        batch_dup: bool,
        interactive: bool,
    ) -> Option<usize> {
        let world = self.world_size;
        let mut min_active = usize::MAX;
        let mut total_active = 0usize;
        for r in 0..world {
            let active = self.active_lanes[r];
            total_active = total_active.saturating_add(active);
            if self.has_capacity(r, estimated_pages) && active < min_active {
                min_active = active;
            }
        }
        if min_active == usize::MAX {
            self.stats.refusals += 1;
            return None;
        }

        let affinity = prefix_hash.and_then(|hash| self.affinity.get(&hash).copied());
        let concurrent_dup = self.is_concurrent_duplicate(prefix_hash);
        if affinity.is_some() && !concurrent_dup {
            self.clear_active_cold(prefix_hash);
        }

        let has_buckets = !self.wide_batch_buckets.is_empty();
        let target_bucket = if has_buckets {
            self.target_bucket_for(total_active.saturating_add(1))
        } else {
            self.max_lanes_per_rank
        };
        let any_below_bucket_all = has_buckets && min_active < target_bucket;
        let narrow_skew = self.max_skew.min(2);

        if let Some((warm_mask, last_rank, match_bytes, total_bytes)) = self
            .lookup_multiplexed_content_match(
                affinity,
                concurrent_dup,
                batch_dup,
                &content_prefixes,
            )
        {
            let deep_match = match_bytes.saturating_mul(2) >= total_bytes || match_bytes >= 4_096;
            let cached_pages = Self::cached_pages_from_match(match_bytes);
            let skew_cap =
                min_active.saturating_add(self.large_cache_skew_limit(narrow_skew, cached_pages));
            let best_warm = (0..world)
                .filter(|&r| {
                    (warm_mask & Affinity::rank_bit(r)) != 0
                        && self.has_capacity(r, estimated_pages)
                        && self.active_lanes[r] <= skew_cap
                        && (deep_match
                            || !(any_below_bucket_all && self.active_lanes[r] >= target_bucket))
                })
                .min_by_key(|&r| {
                    (
                        self.is_kv_tight(r),
                        any_below_bucket_all && self.active_lanes[r] >= target_bucket,
                        self.is_heavy_prefill_rank(r),
                        self.active_lanes[r],
                        r != last_rank,
                        self.recent_owned[r],
                    )
                });
            if let Some(rank) = best_warm {
                self.active_lanes[rank] += 1;
                self.increment_active_hash(prefix_hash);
                self.stats.total_assignments += 1;
                self.stats.affinity_hits += 1;
                if let Some(hash) = prefix_hash {
                    if let Some(entry) = self.affinity.get_mut(&hash) {
                        entry.mark_warm(rank);
                    } else {
                        self.insert_new_affinity(hash, rank);
                    }
                    self.touch_recent(hash);
                }
                return Some(rank);
            }
        }

        if concurrent_dup {
            let hash = prefix_hash.expect("active hash requires prefix_hash");
            let chosen = (self.next_rr..world)
                .chain(0..self.next_rr)
                .filter(|&r| {
                    self.has_capacity(r, estimated_pages) && self.active_lanes[r] == min_active
                })
                .min_by_key(|&r| {
                    let wanted_later = LOOKAHEAD && self.remaining_pins[r] > 0;
                    let warm = affinity.is_some_and(|a| a.is_warm(r));
                    let is_home = affinity.is_some_and(|a| a.home == r);
                    (
                        wanted_later,
                        !warm,
                        self.is_heavy_prefill_rank(r),
                        !is_home,
                        self.recent_owned[r],
                    )
                });
            let Some(rank) = chosen else {
                self.stats.refusals += 1;
                return None;
            };
            self.next_rr = if rank + 1 == world { 0 } else { rank + 1 };
            self.active_lanes[rank] += 1;
            self.increment_active_hash(Some(hash));
            self.stats.total_assignments += 1;
            match affinity {
                None => {
                    self.stats.load_balanced += 1;
                    self.insert_new_affinity(hash, rank);
                }
                Some(a) => {
                    if a.is_warm(rank) {
                        self.stats.affinity_hits += 1;
                        if rank != a.home {
                            self.stats.secondary_affinity_hits += 1;
                        }
                    } else {
                        self.stats.load_balanced += 1;
                        if let Some(entry) = self.affinity.get_mut(&hash) {
                            entry.mark_warm(rank);
                        }
                    }
                    self.touch_recent(hash);
                }
            }
            return Some(rank);
        }

        let mut preferred_lacked_pages = false;
        if let Some(a) = affinity {
            let preferred = a.home;
            if self.has_capacity(preferred, estimated_pages) {
                let batch_dup_blocked = batch_dup
                    && any_below_bucket_all
                    && self.active_lanes[preferred] >= target_bucket;
                let within_narrow_skew =
                    self.active_lanes[preferred] <= min_active.saturating_add(narrow_skew) || {
                        let cached_pages = self.affinity_home_cached_pages(
                            preferred,
                            &content_prefixes,
                            estimated_pages,
                        );
                        self.active_lanes[preferred]
                            <= min_active.saturating_add(
                                self.large_cache_skew_limit(narrow_skew, cached_pages),
                            )
                    };
                if !batch_dup_blocked && within_narrow_skew {
                    self.active_lanes[preferred] += 1;
                    self.increment_active_hash(prefix_hash);
                    self.stats.total_assignments += 1;
                    self.stats.affinity_hits += 1;
                    if let Some(hash) = prefix_hash {
                        self.touch_recent_home_fast(hash, a);
                    }
                    return Some(preferred);
                }
                self.stats.skew_overrides += 1;
            } else if self.free_pages[preferred] < estimated_pages {
                preferred_lacked_pages = true;
            }
        } else if prefix_hash.is_none() {
            // Headerless multi-message turns route through progressive
            // `content_prefixes` (`world_proxy/dp_ep.rs` sets `prefix_hash = None`
            // when `content_prefixes.len() > 1`). Honor the deepest warm owner
            // rank within `narrow_skew` so returning multi-turn agents hit their
            // owner-rank `SessionCache` instead of round-robining across all 4
            // ranks, while concurrent identical cold primers (`batch_dup &&
            // match_bytes == total_bytes`) still spread at `min_active` so
            // zero-copy `Narrow -> Wide` flips stay evenly balanced.
            if let Some((warm_mask, last_rank, match_bytes, total_bytes)) =
                self.lookup_deepest_content_match(&content_prefixes)
            {
                let deep_match =
                    match_bytes.saturating_mul(2) >= total_bytes || match_bytes >= 4_096;
                let exact_batch_dup = batch_dup && match_bytes == total_bytes;
                let skew_cap = if exact_batch_dup {
                    min_active
                } else {
                    let cached_pages = Self::cached_pages_from_match(match_bytes);
                    min_active
                        .saturating_add(self.large_cache_skew_limit(narrow_skew, cached_pages))
                };
                let best_warm = (0..world)
                    .filter(|&r| {
                        (warm_mask & Affinity::rank_bit(r)) != 0
                            && self.has_capacity(r, estimated_pages)
                            && self.active_lanes[r] <= skew_cap
                            && (deep_match
                                || !(any_below_bucket_all && self.active_lanes[r] >= target_bucket))
                    })
                    .min_by_key(|&r| {
                        let wanted_later = LOOKAHEAD && self.remaining_pins[r] > 0;
                        (
                            exact_batch_dup && wanted_later,
                            self.is_kv_tight(r),
                            any_below_bucket_all && self.active_lanes[r] >= target_bucket,
                            self.is_heavy_prefill_rank(r),
                            self.active_lanes[r],
                            r != last_rank,
                            self.recent_owned[r],
                        )
                    });
                if let Some(rank) = best_warm {
                    self.active_lanes[rank] += 1;
                    self.note_unkeyed_non_cold(None, rank);
                    self.stats.total_assignments += 1;
                    self.stats.affinity_hits += 1;
                    return Some(rank);
                }
                if !exact_batch_dup {
                    self.stats.skew_overrides += 1;
                }
            }
        }

        let balance_fresh_owned = affinity.is_none() && prefix_hash.is_some();
        let any_below_bucket = balance_fresh_owned && any_below_bucket_all;
        let steer_kv = affinity.is_none();
        let any_heavy_cold = affinity.is_none() && min_active > 0 && self.has_heavy_active_cold();
        let balance_cold_pages = affinity.is_none()
            && min_active > 0
            && (estimated_pages >= COLD_PREFILL_BALANCE_MIN_PAGES || any_heavy_cold);
        let interactive_skew_cap = min_active.saturating_add(self.max_skew.max(2));
        let eligible_narrow_window = |r: usize| -> bool {
            self.has_capacity(r, estimated_pages)
                && if interactive && affinity.is_none() {
                    self.active_lanes[r] <= interactive_skew_cap
                } else if balance_fresh_owned {
                    self.active_lanes[r] <= min_active.saturating_add(1)
                        && !(any_below_bucket && self.active_lanes[r] >= target_bucket)
                } else {
                    self.active_lanes[r] == min_active
                }
        };
        let mut any_non_tight = false;
        let mut any_kv_pressured = false;
        let mut max_headroom_non_tight = 0usize;
        let mut max_headroom_all = 0usize;
        let mut min_recent_non_tight = usize::MAX;
        let mut min_recent_all = usize::MAX;
        let mut min_cold_non_tight = usize::MAX;
        let mut min_cold_all = usize::MAX;
        if steer_kv || balance_cold_pages {
            for r in 0..world {
                if !eligible_narrow_window(r) {
                    continue;
                }
                let tight = steer_kv && self.is_kv_tight(r);
                if steer_kv {
                    if !tight {
                        any_non_tight = true;
                    }
                    if self.is_kv_pressured(r) {
                        any_kv_pressured = true;
                    }
                    let headroom = self.kv_headroom_pages[r];
                    max_headroom_all = max_headroom_all.max(headroom);
                    if !tight {
                        max_headroom_non_tight = max_headroom_non_tight.max(headroom);
                    }
                }
                if balance_fresh_owned {
                    let recent = self.recent_owned[r];
                    min_recent_all = min_recent_all.min(recent);
                    if !tight {
                        min_recent_non_tight = min_recent_non_tight.min(recent);
                    }
                } else if balance_cold_pages {
                    let cold = self.effective_prefill_pages(r);
                    min_cold_all = min_cold_all.min(cold);
                    if !tight {
                        min_cold_non_tight = min_cold_non_tight.min(cold);
                    }
                }
            }
        }
        let max_kv_headroom = if any_kv_pressured {
            if any_non_tight {
                max_headroom_non_tight
            } else {
                max_headroom_all
            }
        } else {
            0
        };
        let min_recent = if (balance_cold_pages || any_kv_pressured) && balance_fresh_owned {
            let m = if steer_kv && any_non_tight {
                min_recent_non_tight
            } else {
                min_recent_all
            };
            if m == usize::MAX {
                0
            } else {
                m
            }
        } else {
            0
        };
        let min_cold_pages = if !balance_cold_pages {
            0
        } else if !balance_fresh_owned {
            let m = if steer_kv && any_non_tight {
                min_cold_non_tight
            } else {
                min_cold_all
            };
            if m == usize::MAX {
                0
            } else {
                m
            }
        } else {
            let recent_cap = min_recent.saturating_add(COLD_PREFILL_MAX_RECENT_SLACK);
            let mut m = usize::MAX;
            for r in 0..world {
                if eligible_narrow_window(r)
                    && !(steer_kv && any_non_tight && self.is_kv_tight(r))
                    && self.recent_owned[r] <= recent_cap
                {
                    m = m.min(self.effective_prefill_pages(r));
                }
            }
            if m == usize::MAX {
                0
            } else {
                m
            }
        };
        let chosen = if interactive && affinity.is_none() {
            (self.next_rr..world)
                .chain(0..self.next_rr)
                .filter(|&r| self.has_capacity(r, estimated_pages))
                .min_by_key(|&r| {
                    let kv_tight = steer_kv && any_non_tight && self.is_kv_tight(r);
                    let over_skew = self.active_lanes[r] > interactive_skew_cap;
                    let prefill_bucket = self.effective_prefill_pages(r) / COLD_PREFILL_SKEW_PAGES;
                    let over_bucket = any_below_bucket_all && self.active_lanes[r] >= target_bucket;
                    let kv_bucket = if any_kv_pressured {
                        max_kv_headroom.saturating_sub(self.kv_headroom_pages[r])
                            / KV_HEADROOM_SKEW_PAGES
                    } else {
                        0
                    };
                    (
                        kv_tight,
                        over_skew,
                        self.is_heavy_prefill_rank(r),
                        prefill_bucket,
                        over_bucket,
                        self.active_lanes[r],
                        kv_bucket,
                        self.recent_owned[r],
                    )
                })
        } else {
            (self.next_rr..world)
                .chain(0..self.next_rr)
                .filter(|&r| {
                    self.has_capacity(r, estimated_pages)
                        && if balance_fresh_owned {
                            self.active_lanes[r] <= min_active.saturating_add(1)
                        } else {
                            self.active_lanes[r] == min_active
                        }
                })
                .min_by_key(|&r| {
                    let over_bucket = any_below_bucket && self.active_lanes[r] >= target_bucket;
                    let wanted_later = LOOKAHEAD && self.remaining_pins[r] > 0;
                    let revisit = affinity.is_some_and(|a| a.is_warm(r));
                    let kv_tight = steer_kv && any_non_tight && self.is_kv_tight(r);
                    let kv_bucket = if any_kv_pressured {
                        max_kv_headroom.saturating_sub(self.kv_headroom_pages[r])
                            / KV_HEADROOM_SKEW_PAGES
                    } else {
                        0
                    };
                    let cold_pages = if balance_cold_pages {
                        self.effective_prefill_pages(r)
                    } else {
                        0
                    };
                    let recent_over_slack = (balance_cold_pages || any_kv_pressured)
                        && balance_fresh_owned
                        && self.recent_owned[r]
                            > min_recent.saturating_add(COLD_PREFILL_MAX_RECENT_SLACK);
                    let cold_overloaded = balance_cold_pages
                        && cold_pages >= min_cold_pages.saturating_add(COLD_PREFILL_SKEW_PAGES);
                    let cp2_pair_busy = self.cp2_pair_spread
                        && world >= 4
                        && world.is_multiple_of(2)
                        && self.active_lanes[r] == 0
                        && self.active_lanes[r ^ 1] > 0;
                    if balance_fresh_owned {
                        (
                            over_bucket,
                            wanted_later,
                            !revisit,
                            kv_tight,
                            recent_over_slack,
                            cold_overloaded,
                            cp2_pair_busy,
                            kv_bucket,
                            self.recent_owned[r],
                            cold_pages,
                            self.active_lanes[r],
                        )
                    } else {
                        (
                            false,
                            wanted_later,
                            !revisit,
                            kv_tight,
                            false,
                            cold_overloaded,
                            cp2_pair_busy,
                            kv_bucket,
                            self.active_lanes[r],
                            cold_pages,
                            self.recent_owned[r],
                        )
                    }
                })
        };

        let Some(rank) = chosen else {
            self.stats.refusals += 1;
            return None;
        };

        self.next_rr = if rank + 1 == world { 0 } else { rank + 1 };
        self.active_lanes[rank] += 1;
        self.increment_active_hash(prefix_hash);
        if affinity.is_none() {
            self.record_active_cold(prefix_hash, rank, estimated_pages);
        }
        self.stats.total_assignments += 1;
        self.stats.load_balanced += 1;
        if let Some(hash) = prefix_hash {
            match affinity {
                None => self.insert_new_affinity(hash, rank),
                Some(_) if preferred_lacked_pages => self.record_affinity(hash, rank),
                Some(a) => {
                    if let Some(entry) = self.affinity.get_mut(&hash) {
                        if a.last_spill != rank {
                            entry.last_spill = rank;
                        }
                        entry.mark_warm(rank);
                    }
                    self.touch_recent(hash);
                }
            }
        }
        Some(rank)
    }

    fn assign_inner<const LOOKAHEAD: bool>(
        &mut self,
        prefix_hash: Option<u64>,
        content_prefixes: ContentPrefixes,
        estimated_pages: usize,
        allow_slack: bool,
        batch_dup: bool,
        interactive: bool,
    ) -> Option<usize> {
        let rank = self.assign_inner_core::<LOOKAHEAD>(
            prefix_hash,
            content_prefixes,
            estimated_pages,
            allow_slack,
            batch_dup,
            interactive,
        );
        if let Some(r) = rank {
            self.record_content_and_multiplex(prefix_hash, &content_prefixes, r);
        }
        rank
    }

    fn assign_inner_core<const LOOKAHEAD: bool>(
        &mut self,
        prefix_hash: Option<u64>,
        content_prefixes: ContentPrefixes,
        estimated_pages: usize,
        allow_slack: bool,
        batch_dup: bool,
        interactive: bool,
    ) -> Option<usize> {
        let affinity = prefix_hash.and_then(|hash| self.affinity.get(&hash).copied());
        let concurrent_dup = self.is_concurrent_duplicate(prefix_hash);
        if affinity.is_some() && !concurrent_dup {
            self.clear_active_cold(prefix_hash);
        }
        let effective_allow_slack = allow_slack && !concurrent_dup && !batch_dup;
        // Fast path for the common primary warm hit with no distinct secondary
        // rank and a single-rank non-multiplexed warm set: skips bucket
        // division, content-prefix lookup, and full-world scans when `home` is
        // already within `max_skew` of zero.
        if !concurrent_dup && !batch_dup {
            if let Some(a) = affinity {
                let preferred = a.home;
                if a.last_spill == preferred
                    && !a.multiplexed
                    && self.has_affinity_capacity(preferred, estimated_pages, effective_allow_slack)
                    && self.active_lanes[preferred] <= self.max_skew
                {
                    let hash = prefix_hash.expect("affinity requires prefix_hash");
                    self.active_lanes[preferred] += 1;
                    self.increment_active_hash(Some(hash));
                    self.stats.total_assignments += 1;
                    self.stats.affinity_hits += 1;
                    self.touch_recent_home_fast(hash, a);
                    return Some(preferred);
                }
            }
        }

        let multiplexed_match = prefix_hash.and_then(|_| {
            self.lookup_multiplexed_content_match(
                affinity,
                concurrent_dup,
                batch_dup,
                &content_prefixes,
            )
        });

        let world = self.world_size;
        let mut min_active = usize::MAX;
        let mut total_active = 0usize;
        for r in 0..world {
            let active = self.active_lanes[r];
            total_active = total_active.saturating_add(active);
            if self.has_capacity(r, estimated_pages) && active < min_active {
                min_active = active;
            }
        }
        let mut cached_content_match: Option<Option<(u64, usize, u32, u32)>> = None;
        if min_active == usize::MAX {
            let slack_ok = if let Some((warm_mask, _, match_bytes, total_bytes)) = multiplexed_match
            {
                let deep_match =
                    match_bytes.saturating_mul(2) >= total_bytes || match_bytes >= 4_096;
                let extra_slack = self.large_cache_extra_slack(
                    allow_slack && deep_match,
                    Self::cached_pages_from_match(match_bytes),
                );
                allow_slack
                    && deep_match
                    && (0..world).any(|r| {
                        (warm_mask & Affinity::rank_bit(r)) != 0
                            && self.has_affinity_capacity_with_extra_slack(
                                r,
                                estimated_pages,
                                true,
                                extra_slack,
                            )
                    })
            } else if effective_allow_slack {
                if let Some(a) = affinity {
                    let home_cached_pages =
                        self.affinity_home_cached_pages(a.home, &content_prefixes, estimated_pages);
                    let extra_slack = self.large_cache_extra_slack(true, home_cached_pages);
                    self.has_affinity_capacity_with_extra_slack(
                        a.home,
                        estimated_pages,
                        true,
                        extra_slack,
                    )
                } else {
                    let m = self.lookup_deepest_content_match(&content_prefixes);
                    cached_content_match = Some(m);
                    m.is_some_and(|(warm_mask, _, match_bytes, total_bytes)| {
                        let deep_match =
                            match_bytes.saturating_mul(2) >= total_bytes || match_bytes >= 4_096;
                        let extra_slack = self.large_cache_extra_slack(
                            deep_match,
                            Self::cached_pages_from_match(match_bytes),
                        );
                        deep_match
                            && (0..world).any(|r| {
                                (warm_mask & Affinity::rank_bit(r)) != 0
                                    && self.has_affinity_capacity_with_extra_slack(
                                        r,
                                        estimated_pages,
                                        true,
                                        extra_slack,
                                    )
                            })
                    })
                }
            } else {
                false
            };
            if slack_ok {
                for r in 0..world {
                    if self.free_pages[r] >= estimated_pages {
                        min_active = min_active.min(self.active_lanes[r]);
                    }
                }
            }
            if min_active == usize::MAX {
                self.stats.refusals += 1;
                return None;
            }
        }

        let skew_limit = min_active.saturating_add(self.max_skew);
        // Fast path for primary warm hit under high load (`active > max_skew`)
        // when no distinct secondary rank or multiplexed warm set exists:
        // avoids `target_bucket_for`.
        if !concurrent_dup && !batch_dup {
            if let Some(a) = affinity {
                let preferred = a.home;
                if a.last_spill == preferred
                    && !a.multiplexed
                    && self.has_affinity_capacity(preferred, estimated_pages, effective_allow_slack)
                    && self.active_lanes[preferred] <= skew_limit
                {
                    let hash = prefix_hash.expect("affinity requires prefix_hash");
                    self.active_lanes[preferred] += 1;
                    self.increment_active_hash(Some(hash));
                    self.stats.total_assignments += 1;
                    self.stats.affinity_hits += 1;
                    self.touch_recent_home_fast(hash, a);
                    return Some(preferred);
                }
            }
        }

        let has_buckets = !self.wide_batch_buckets.is_empty();
        let target_bucket = if has_buckets {
            self.target_bucket_for(total_active.saturating_add(1))
        } else {
            self.max_lanes_per_rank
        };
        let any_below_bucket = has_buckets && min_active < target_bucket;
        let is_binding = |rank: usize, active: usize| -> bool {
            if !LOOKAHEAD {
                return false;
            }
            let pins = self.remaining_pins[rank];
            if pins == 0 {
                return false;
            }
            let hard = pins >= self.max_lanes_per_rank.saturating_sub(active);
            let bucket = has_buckets && active < target_bucket && pins >= target_bucket - active;
            hard || bucket
        };

        if let Some((warm_mask, last_rank, match_bytes, total_bytes)) = multiplexed_match {
            let deep_match = match_bytes.saturating_mul(2) >= total_bytes || match_bytes >= 4_096;
            let cached_pages = Self::cached_pages_from_match(match_bytes);
            let base_content_skew = if deep_match {
                let cap = if min_active < 8 { 3 } else { 6 };
                self.max_skew.min(cap)
            } else {
                self.max_skew.min(2)
            };
            let content_skew = if deep_match {
                self.large_cache_skew_limit(base_content_skew, cached_pages)
            } else {
                base_content_skew
            };
            let content_skew_limit = min_active.saturating_add(content_skew);
            let content_allow_slack = allow_slack && deep_match;
            let content_extra_slack =
                self.large_cache_extra_slack(content_allow_slack, cached_pages);
            let best_warm = (0..world)
                .filter(|&r| {
                    (warm_mask & Affinity::rank_bit(r)) != 0
                        && self.has_affinity_capacity_with_extra_slack(
                            r,
                            estimated_pages,
                            content_allow_slack,
                            content_extra_slack,
                        )
                        && self.active_lanes[r] <= content_skew_limit
                        && (deep_match || !is_binding(r, self.active_lanes[r]))
                        && (deep_match
                            || !(any_below_bucket && self.active_lanes[r] >= target_bucket))
                })
                .min_by_key(|&r| {
                    (
                        is_binding(r, self.active_lanes[r]),
                        self.is_kv_tight(r),
                        any_below_bucket && self.active_lanes[r] >= target_bucket,
                        self.is_heavy_prefill_rank(r),
                        self.active_lanes[r],
                        r != last_rank,
                        self.recent_owned[r],
                    )
                });
            if let Some(rank) = best_warm {
                self.active_lanes[rank] += 1;
                self.increment_active_hash(prefix_hash);
                self.stats.total_assignments += 1;
                self.stats.affinity_hits += 1;
                if let Some(hash) = prefix_hash {
                    if let Some(entry) = self.affinity.get_mut(&hash) {
                        entry.mark_warm(rank);
                    } else {
                        self.insert_new_affinity(hash, rank);
                    }
                    self.touch_recent(hash);
                }
                return Some(rank);
            }
        }

        if concurrent_dup {
            let hash = prefix_hash.expect("active hash requires prefix_hash");
            let chosen = (self.next_rr..world)
                .chain(0..self.next_rr)
                .filter(|&r| {
                    self.has_capacity(r, estimated_pages) && self.active_lanes[r] == min_active
                })
                .min_by_key(|&r| {
                    let active = self.active_lanes[r];
                    let binding = is_binding(r, active);
                    let warm = affinity.is_some_and(|a| a.is_warm(r));
                    let is_home = affinity.is_some_and(|a| a.home == r);
                    let cp2_pair_busy = self.cp2_pair_spread
                        && world >= 4
                        && world.is_multiple_of(2)
                        && active == 0
                        && self.active_lanes[r ^ 1] > 0;
                    (
                        binding,
                        !warm,
                        self.is_heavy_prefill_rank(r),
                        !is_home,
                        cp2_pair_busy,
                        self.recent_owned[r],
                    )
                });
            let Some(rank) = chosen else {
                self.stats.refusals += 1;
                return None;
            };
            self.next_rr = if rank + 1 == world { 0 } else { rank + 1 };
            self.active_lanes[rank] += 1;
            self.increment_active_hash(Some(hash));
            self.stats.total_assignments += 1;
            match affinity {
                None => {
                    self.stats.load_balanced += 1;
                    self.insert_new_affinity(hash, rank);
                }
                Some(a) => {
                    if a.is_warm(rank) {
                        self.stats.affinity_hits += 1;
                        if rank != a.home {
                            self.stats.secondary_affinity_hits += 1;
                        }
                    } else {
                        self.stats.load_balanced += 1;
                        if let Some(entry) = self.affinity.get_mut(&hash) {
                            entry.mark_warm(rank);
                        }
                    }
                    self.touch_recent(hash);
                }
            }
            return Some(rank);
        }

        let mut preferred_lacked_pages = false;

        if let Some(a) = affinity {
            let hash = prefix_hash.expect("affinity requires prefix_hash");
            let preferred = a.home;
            let alt = a.last_spill;
            let alt_usable = alt != preferred
                && self.has_capacity(alt, estimated_pages)
                && self.active_lanes[alt] <= skew_limit
                && !is_binding(alt, self.active_lanes[alt])
                && !(batch_dup && any_below_bucket && self.active_lanes[alt] >= target_bucket);

            // Prefer `home` whenever eligible and within `max_skew`, except for
            // a zero-cold-miss bucket redirect: when `home` would push the
            // lockstep wave across `target_bucket` and this session already has
            // a warm secondary rank (`alt`) strictly below `target_bucket`.
            // Otherwise, if `home` is full, lacks pages, or exceeded `max_skew`,
            // reuse warm `alt` before cold-spilling onto a third rank. On a
            // skew override `active[alt] <= skew_limit < active[home]`, so
            // taking `alt` never raises `max(active_lanes)`.
            let home_has_cap_base =
                self.has_affinity_capacity(preferred, estimated_pages, effective_allow_slack);
            let home_within_skew_base =
                home_has_cap_base && self.active_lanes[preferred] <= skew_limit;
            let (home_has_cap, home_within_skew) = if home_within_skew_base {
                (true, true)
            } else {
                let home_cached_pages =
                    self.affinity_home_cached_pages(preferred, &content_prefixes, estimated_pages);
                let home_extra_slack =
                    self.large_cache_extra_slack(effective_allow_slack, home_cached_pages);
                let home_skew_limit = min_active
                    .saturating_add(self.large_cache_skew_limit(self.max_skew, home_cached_pages));
                let has_cap = self.has_affinity_capacity_with_extra_slack(
                    preferred,
                    estimated_pages,
                    effective_allow_slack,
                    home_extra_slack,
                );
                (
                    has_cap,
                    has_cap && self.active_lanes[preferred] <= home_skew_limit,
                )
            };
            let batch_dup_over_bucket =
                batch_dup && any_below_bucket && self.active_lanes[preferred] >= target_bucket;
            // Only bucket-redirect to `alt` while the session is already riding
            // `alt` (`spill_streak > 0`), so its latest turn checkpoint actually
            // resides on `alt`. Once a session has returned to `home`
            // (`spill_streak == 0`), `alt` is stale and redirecting there causes
            // multi-turn prefix-cache ping-pong misses.
            let bucket_redirect = home_within_skew
                && a.spill_streak > 0
                && any_below_bucket
                && alt_usable
                && self.active_lanes[preferred] >= target_bucket
                && self.active_lanes[alt] < target_bucket;

            if home_within_skew && !bucket_redirect && !batch_dup_over_bucket {
                self.active_lanes[preferred] += 1;
                self.increment_active_hash(Some(hash));
                self.stats.total_assignments += 1;
                self.stats.affinity_hits += 1;
                self.touch_recent_home_fast(hash, a);
                return Some(preferred);
            }
            if home_has_cap && !bucket_redirect {
                self.stats.skew_overrides += 1;
            } else if !home_has_cap && self.free_pages[preferred] < estimated_pages {
                preferred_lacked_pages = true;
            }
            if alt_usable {
                self.active_lanes[alt] += 1;
                self.increment_active_hash(Some(hash));
                self.stats.total_assignments += 1;
                self.stats.affinity_hits += 1;
                self.stats.secondary_affinity_hits += 1;
                if preferred_lacked_pages {
                    self.record_affinity(hash, alt);
                } else {
                    self.record_secondary_use(hash, alt);
                }
                return Some(alt);
            }
        } else if let Some((warm_mask, last_rank, match_bytes, total_bytes)) = cached_content_match
            .unwrap_or_else(|| self.lookup_deepest_content_match(&content_prefixes))
        {
            // Cold session key (or multi-message request without an explicit
            // session header) that shares a rank-specific content prefix with
            // an already-warm DP rank: route to the least-loaded eligible warm
            // rank within skew/bucket bounds so parallel identical prompts
            // (e.g. 4x agent runs) coalesce onto one warm rank and multi-turn
            // headerless agents return to their deepest warm prefix rank.
            let deep_match = match_bytes.saturating_mul(2) >= total_bytes || match_bytes >= 4_096;
            let cached_pages = Self::cached_pages_from_match(match_bytes);
            let base_content_skew = if deep_match {
                let cap = if min_active < 8 { 3 } else { 6 };
                self.max_skew.min(cap)
            } else {
                self.max_skew.min(2)
            };
            let content_skew = if deep_match {
                self.large_cache_skew_limit(base_content_skew, cached_pages)
            } else {
                base_content_skew
            };
            let content_skew_limit = min_active.saturating_add(content_skew);
            let content_allow_slack = effective_allow_slack && deep_match;
            let content_extra_slack =
                self.large_cache_extra_slack(content_allow_slack, cached_pages);
            let best_warm = (0..world)
                .filter(|&r| {
                    (warm_mask & Affinity::rank_bit(r)) != 0
                        && self.has_affinity_capacity_with_extra_slack(
                            r,
                            estimated_pages,
                            content_allow_slack,
                            content_extra_slack,
                        )
                        && self.active_lanes[r] <= content_skew_limit
                        && (deep_match || !is_binding(r, self.active_lanes[r]))
                        && (deep_match
                            || !(any_below_bucket && self.active_lanes[r] >= target_bucket))
                })
                .min_by_key(|&r| {
                    (
                        is_binding(r, self.active_lanes[r]),
                        self.is_kv_tight(r),
                        any_below_bucket && self.active_lanes[r] >= target_bucket,
                        self.is_heavy_prefill_rank(r),
                        self.active_lanes[r],
                        r != last_rank,
                        self.recent_owned[r],
                    )
                });
            if let Some(rank) = best_warm {
                self.active_lanes[rank] += 1;
                self.increment_active_hash(prefix_hash);
                self.note_unkeyed_non_cold(prefix_hash, rank);
                self.stats.total_assignments += 1;
                self.stats.affinity_hits += 1;
                if let Some(hash) = prefix_hash {
                    self.insert_new_affinity(hash, rank);
                }
                return Some(rank);
            }
        }

        // Deterministic least-loaded rank with capacity; break equal-active ties
        // against consuming a later pinned bid's last slot (hard cap or target
        // wide bucket), then favor the last spill for this key, fewer recently
        // active owned affinities, and round-robin. `has_capacity` enforces the
        // KV page gate (`free_pages[r] >= estimated_pages`), whereas `free_pages`
        // is seeded once from per-card boot VRAM: keeping static boot
        // `free_pages` out of the tie-breaker prevents a 1-page per-card VRAM
        // difference from collapsing all idle/sequential admissions onto a
        // single card.
        //
        // For a brand-new keyed conversation arriving while every rank is
        // already busy (`min_active > 0`), balance `recent_owned` within an
        // occupancy-proportional active window (`min_active + fresh_window`),
        // strictly preferring ranks below `target_bucket` and non-binding ranks
        // so fresh cold arrivals neither widen the lockstep graph bucket nor
        // accumulate onto ranks whose warm sessions are momentarily idle
        // between turns (nor get distorted by retired sessions aged out of the
        // recency window).
        let balance_fresh_owned = affinity.is_none() && prefix_hash.is_some() && min_active > 0;
        let fresh_window = (min_active / FRESH_WINDOW_DIV).clamp(1, self.max_skew.max(1));
        let heavy_cold_window = self.max_skew.min(HEAVY_COLD_MAX_SKEW);
        let steer_kv = affinity.is_none();
        let any_heavy_cold = affinity.is_none() && min_active > 0 && self.has_heavy_active_cold();
        let balance_cold_pages = affinity.is_none()
            && min_active > 0
            && (estimated_pages >= COLD_PREFILL_BALANCE_MIN_PAGES || any_heavy_cold);
        let interactive_skew_cap = min_active.saturating_add(self.max_skew.max(2));
        let eligible_wide_window = |r: usize| -> bool {
            if !self.has_capacity(r, estimated_pages) {
                return false;
            }
            let active = self.active_lanes[r];
            if is_binding(r, active) {
                return false;
            }
            if interactive && affinity.is_none() {
                return active <= interactive_skew_cap;
            }
            if balance_fresh_owned {
                !(any_below_bucket && active >= target_bucket)
                    && active <= min_active.saturating_add(fresh_window)
            } else if any_heavy_cold {
                !(any_below_bucket && active >= target_bucket)
                    && active <= min_active.saturating_add(heavy_cold_window)
            } else {
                active == min_active
            }
        };
        let mut any_non_tight = false;
        let mut any_kv_pressured = false;
        let mut max_headroom_non_tight = 0usize;
        let mut max_headroom_all = 0usize;
        let mut min_recent_non_tight = usize::MAX;
        let mut min_recent_all = usize::MAX;
        let mut min_cold_non_tight = usize::MAX;
        let mut min_cold_all = usize::MAX;
        if steer_kv || balance_cold_pages {
            for r in 0..world {
                if !eligible_wide_window(r) {
                    continue;
                }
                let tight = steer_kv && self.is_kv_tight(r);
                if steer_kv {
                    if !tight {
                        any_non_tight = true;
                    }
                    if self.is_kv_pressured(r) {
                        any_kv_pressured = true;
                    }
                    let headroom = self.kv_headroom_pages[r];
                    max_headroom_all = max_headroom_all.max(headroom);
                    if !tight {
                        max_headroom_non_tight = max_headroom_non_tight.max(headroom);
                    }
                }
                if balance_fresh_owned {
                    let recent = self.recent_owned[r];
                    min_recent_all = min_recent_all.min(recent);
                    if !tight {
                        min_recent_non_tight = min_recent_non_tight.min(recent);
                    }
                } else if balance_cold_pages {
                    let cold = self.effective_prefill_pages(r);
                    min_cold_all = min_cold_all.min(cold);
                    if !tight {
                        min_cold_non_tight = min_cold_non_tight.min(cold);
                    }
                }
            }
        }
        let max_kv_headroom = if any_kv_pressured {
            if any_non_tight {
                max_headroom_non_tight
            } else {
                max_headroom_all
            }
        } else {
            0
        };
        let min_recent = if (balance_cold_pages || any_kv_pressured) && balance_fresh_owned {
            let m = if steer_kv && any_non_tight {
                min_recent_non_tight
            } else {
                min_recent_all
            };
            if m == usize::MAX {
                0
            } else {
                m
            }
        } else {
            0
        };
        let min_cold_pages = if !balance_cold_pages {
            0
        } else if !balance_fresh_owned {
            let m = if steer_kv && any_non_tight {
                min_cold_non_tight
            } else {
                min_cold_all
            };
            if m == usize::MAX {
                0
            } else {
                m
            }
        } else {
            let recent_cap = min_recent.saturating_add(COLD_PREFILL_MAX_RECENT_SLACK);
            let mut m = usize::MAX;
            for r in 0..world {
                if eligible_wide_window(r)
                    && !(steer_kv && any_non_tight && self.is_kv_tight(r))
                    && self.recent_owned[r] <= recent_cap
                {
                    m = m.min(self.effective_prefill_pages(r));
                }
            }
            if m == usize::MAX {
                0
            } else {
                m
            }
        };
        let chosen = if interactive && affinity.is_none() {
            (self.next_rr..world)
                .chain(0..self.next_rr)
                .filter(|&r| self.has_capacity(r, estimated_pages))
                .min_by_key(|&r| {
                    let active = self.active_lanes[r];
                    let binding = is_binding(r, active);
                    let kv_tight = steer_kv && any_non_tight && self.is_kv_tight(r);
                    let over_skew = active > interactive_skew_cap;
                    let prefill_bucket = self.effective_prefill_pages(r) / COLD_PREFILL_SKEW_PAGES;
                    let over_bucket = any_below_bucket && active >= target_bucket;
                    let kv_bucket = if any_kv_pressured {
                        max_kv_headroom.saturating_sub(self.kv_headroom_pages[r])
                            / KV_HEADROOM_SKEW_PAGES
                    } else {
                        0
                    };
                    (
                        binding,
                        kv_tight,
                        over_skew,
                        self.is_heavy_prefill_rank(r),
                        prefill_bucket,
                        over_bucket,
                        active,
                        kv_bucket,
                        self.recent_owned[r],
                    )
                })
        } else {
            (self.next_rr..world)
                .chain(0..self.next_rr)
                .filter(|&r| self.has_capacity(r, estimated_pages))
                .min_by_key(|&r| {
                    let active = self.active_lanes[r];
                    let binding = is_binding(r, active);
                    let revisit = affinity.is_some_and(|a| a.is_warm(r));
                    let recent = self.recent_owned[r];
                    let kv_tight = steer_kv && any_non_tight && self.is_kv_tight(r);
                    let kv_bucket = if any_kv_pressured {
                        max_kv_headroom.saturating_sub(self.kv_headroom_pages[r])
                            / KV_HEADROOM_SKEW_PAGES
                    } else {
                        0
                    };
                    let cold_pages = if balance_cold_pages {
                        self.effective_prefill_pages(r)
                    } else {
                        0
                    };
                    let recent_over_slack = (balance_cold_pages || any_kv_pressured)
                        && balance_fresh_owned
                        && recent > min_recent.saturating_add(COLD_PREFILL_MAX_RECENT_SLACK);
                    let cold_overloaded = balance_cold_pages
                        && cold_pages >= min_cold_pages.saturating_add(COLD_PREFILL_SKEW_PAGES);
                    let cp2_pair_busy = self.cp2_pair_spread
                        && world >= 4
                        && world.is_multiple_of(2)
                        && active == 0
                        && self.active_lanes[r ^ 1] > 0;
                    if balance_fresh_owned {
                        let over_bucket = any_below_bucket && active >= target_bucket;
                        let over_window = active > min_active.saturating_add(fresh_window);
                        (
                            usize::from(over_bucket),
                            binding,
                            over_window,
                            kv_tight,
                            recent_over_slack,
                            cold_overloaded,
                            cp2_pair_busy,
                            kv_bucket,
                            recent,
                            cold_pages,
                            active,
                        )
                    } else if any_heavy_cold {
                        let over_bucket = any_below_bucket && active >= target_bucket;
                        let over_window = active > min_active.saturating_add(heavy_cold_window);
                        (
                            usize::from(over_bucket),
                            binding,
                            over_window,
                            kv_tight,
                            false,
                            cold_overloaded,
                            cp2_pair_busy,
                            kv_bucket,
                            active,
                            cold_pages,
                            recent,
                        )
                    } else {
                        (
                            active,
                            binding,
                            !revisit,
                            kv_tight,
                            false,
                            cold_overloaded,
                            cp2_pair_busy,
                            kv_bucket,
                            recent,
                            cold_pages,
                            active,
                        )
                    }
                })
        };

        let Some(rank) = chosen else {
            self.stats.refusals += 1;
            return None;
        };

        self.next_rr = if rank + 1 == world { 0 } else { rank + 1 };
        self.active_lanes[rank] += 1;
        self.increment_active_hash(prefix_hash);
        if affinity.is_none() {
            self.record_active_cold(prefix_hash, rank, estimated_pages);
        }
        self.stats.total_assignments += 1;
        self.stats.load_balanced += 1;
        // Pin fresh conversations to their assigned rank, and re-pin when the
        // previous owner lacked KV page capacity (`free_pages < estimated_pages`).
        // On lane-cap or skew spills, retain the prior owner across transient
        // spikes while recording `last_spill` as a warm secondary rank and
        // rebalancing `home` only on structural ownership skew or persistent
        // consecutive spills (`record_secondary_use`).
        if let Some(hash) = prefix_hash {
            match affinity {
                None => self.insert_new_affinity(hash, rank),
                Some(_) if preferred_lacked_pages => self.record_affinity(hash, rank),
                Some(_) => self.record_secondary_use(hash, rank),
            }
        }
        Some(rank)
    }

    /// Exact signed-balance increment (`net[r] = active_lanes[r] - pending_origin_releases[r]`).
    #[inline]
    fn inc_active_balance(&mut self, rank: usize) {
        if let Some(pending) = self.pending_origin_releases.get_mut(rank) {
            if *pending > 0 {
                *pending -= 1;
                return;
            }
        }
        if let Some(slot) = self.active_lanes.get_mut(rank) {
            *slot += 1;
        }
    }

    /// Exact signed-balance decrement (`net[r] = active_lanes[r] - pending_origin_releases[r]`),
    /// bounded below by `-in_flight_migrations_from[rank]` so spurious releases
    /// with no live migration still saturate cleanly at zero.
    #[inline]
    fn dec_active_balance(&mut self, rank: usize) {
        if let Some(slot) = self.active_lanes.get_mut(rank) {
            if *slot > 0 {
                *slot -= 1;
                return;
            }
        }
        if let (Some(pending), Some(&in_flight)) = (
            self.pending_origin_releases.get_mut(rank),
            self.in_flight_migrations_from.get(rank),
        ) {
            if *pending < in_flight {
                *pending += 1;
            }
        }
    }

    /// Release one active lane slot on `rank` when a request completes or cancels.
    pub fn release(&mut self, rank: usize) {
        self.release_with_hash(rank, None);
    }

    /// Release one active lane slot on `rank` together with the request's
    /// `prefix_hash` so concurrent same-prefix duplicate tracking stays exact.
    pub fn release_with_hash(&mut self, rank: usize, prefix_hash: Option<u64>) {
        self.dec_active_balance(rank);
        self.decrement_active_hash(prefix_hash);
        if prefix_hash.is_some() {
            self.clear_active_cold(prefix_hash);
        } else if let Some(fifo) = self.unkeyed_cold_fifo.get_mut(rank) {
            if let Some(pages) = fifo.pop_front() {
                if pages > 0 {
                    self.active_cold_pages[rank] =
                        self.active_cold_pages[rank].saturating_sub(pages);
                }
            }
        }
        if rank < self.world_size
            && self.active_lanes[rank] == 0
            && !self.unkeyed_cold_fifo[rank].is_empty()
        {
            let leftover: usize = self.unkeyed_cold_fifo[rank].drain(..).sum();
            self.active_cold_pages[rank] = self.active_cold_pages[rank].saturating_sub(leftover);
        }
        if self.total_active_lanes() == 0 {
            if !self.active_by_hash.is_empty() {
                self.active_by_hash.clear();
            }
            if !self.active_cold_by_hash.is_empty() {
                self.active_cold_by_hash.clear();
            }
            for fifo in &mut self.unkeyed_cold_fifo {
                fifo.clear();
            }
            self.active_cold_pages.fill(0);
        }
    }

    /// Transfer one live active lane from `src_rank` to `dst_rank` during live
    /// Wide P2P lane migration (`david/ember#2334`).
    ///
    /// Pass `first_hop = true` when the lane first leaves its admission
    /// `origin_rank` (so early client disconnects on `origin_rank` are tracked
    /// without underflow); pass `first_hop = false` on subsequent hops.
    pub fn transfer_migrated_lane(&mut self, src_rank: usize, dst_rank: usize, first_hop: bool) {
        if src_rank == dst_rank || src_rank >= self.world_size || dst_rank >= self.world_size {
            return;
        }
        if first_hop {
            self.in_flight_migrations_from[src_rank] += 1;
        }
        self.dec_active_balance(src_rank);
        self.active_lanes[dst_rank] += 1;
    }

    /// Revert live-migration accounting when a migrated lane finishes, aborts,
    /// or disconnects on `current_rank` (returning its accounting balance to
    /// `origin_rank`, where `DpLaneLease::drop` calls `release_with_hash`).
    pub fn revert_migrated_lane(&mut self, current_rank: usize, origin_rank: usize) {
        if current_rank >= self.world_size || origin_rank >= self.world_size {
            return;
        }
        if current_rank == origin_rank {
            // The lane returned to `origin_rank` (e.g. `0 -> 1 -> 0`): if an
            // early `DpLaneLease` drop recorded a pending release while the lane
            // was away, settle it against the lane's active slot on `origin_rank`;
            // otherwise moving `-1 + 1` on the same rank is a no-op (avoiding
            // saturation underflow if `DpLaneLease` already dropped after return).
            if self.pending_origin_releases[origin_rank] > 0 {
                self.pending_origin_releases[origin_rank] -= 1;
                self.dec_active_balance(origin_rank);
            }
        } else {
            self.dec_active_balance(current_rank);
            self.inc_active_balance(origin_rank);
        }
        self.in_flight_migrations_from[origin_rank] =
            self.in_flight_migrations_from[origin_rank].saturating_sub(1);
    }
}

/// A rank-scoped KV page lease returned by [`DpPagePools`].
#[derive(Debug)]
pub struct DpPageLease {
    rank: usize,
    pages_per_rank: usize,
    lease: PageLease,
}

impl DpPageLease {
    #[must_use]
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Rank-local physical page IDs in `0..pages_per_rank`, written directly
    /// into that rank's GPU `page_table`.
    #[must_use]
    pub fn local_pages(&self) -> &[u64] {
        self.lease.pages()
    }

    /// Disjoint cluster-wide page ID `rank * pages_per_rank + local_page` for
    /// unified scheduler telemetry and collision checks.
    #[must_use]
    pub fn global_pages(&self) -> Vec<u64> {
        let base = (self.rank as u64).saturating_mul(self.pages_per_rank as u64);
        self.lease
            .pages()
            .iter()
            .map(|&p| base.saturating_add(p))
            .collect()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.lease.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lease.is_empty()
    }
}

/// Independent per-rank [`PagePool`] collection for DP-Attention packages.
///
/// Under TP4 (`!contract.is_dp_ep()`), builds a single shared pool (`len == 1`)
/// matching legacy behavior identically. Under DP4-EP4, builds `dp_world_size`
/// independent pools so aggregate KV capacity scales by `dp_world_size`.
#[derive(Debug, Clone)]
pub struct DpPagePools {
    pages_per_rank: usize,
    pools: Vec<PagePool>,
}

impl DpPagePools {
    /// Construct pools sized for `contract`: 1 shared pool for TP, or
    /// `dp_world_size` independent pools for DP-EP.
    #[must_use]
    pub fn for_contract(
        contract: ParallelismContract,
        pages_per_rank: usize,
        hygiene: KvHygiene,
    ) -> Self {
        let count = if contract.is_dp_ep() {
            contract.dp_world_size.max(1)
        } else {
            1
        };
        let pools = (0..count)
            .map(|_| PagePool::with_hygiene(pages_per_rank, hygiene))
            .collect();
        Self {
            pages_per_rank,
            pools,
        }
    }

    #[must_use]
    pub fn num_pools(&self) -> usize {
        self.pools.len()
    }

    #[must_use]
    pub fn pages_per_rank(&self) -> usize {
        self.pages_per_rank
    }

    #[must_use]
    pub fn total_capacity_pages(&self) -> usize {
        self.pools.iter().map(PagePool::capacity).sum()
    }

    #[must_use]
    pub fn total_free_pages(&self) -> usize {
        self.pools.iter().map(PagePool::free_pages).sum()
    }

    #[must_use]
    pub fn rank_stats(&self, rank: usize) -> Option<PagePoolStats> {
        self.pools.get(rank).map(PagePool::stats)
    }

    /// Lease `pages` physical pages from `rank`'s independent KV pool.
    pub fn lease(&self, rank: usize, pages: usize) -> Result<DpPageLease, KvPoolExhausted> {
        let Some(pool) = self.pools.get(rank) else {
            return Err(KvPoolExhausted {
                wanted: pages,
                available: 0,
            });
        };
        let lease = pool.lease(pages)?;
        Ok(DpPageLease {
            rank,
            pages_per_rank: self.pages_per_rank,
            lease,
        })
    }
}

/// Per-rank execution descriptor inside one lockstep EP wave.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RankStepPlan {
    pub rank: usize,
    pub live_tokens: usize,
    pub graph_capacity: usize,
    /// True when this rank has zero local live tokens but still enters the
    /// captured graph so all `W` ranks cross the EP All-to-All barriers
    /// together.
    pub is_idle_participant: bool,
}

/// Lockstep wave plan shared across all `W` DP-EP ranks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DpEpWavePlan<'a> {
    pub graph_capacity: usize,
    pub max_local_tokens: usize,
    pub total_global_tokens: usize,
    pub active_ranks: usize,
    pub idle_ranks: usize,
    live_tokens: &'a [usize],
}

impl DpEpWavePlan<'_> {
    /// Project only the executing rank's descriptor from the validated world
    /// vector. Each participant already holds that vector in its shared decision.
    pub fn rank(&self, rank: usize) -> Option<RankStepPlan> {
        let &live_tokens = self.live_tokens.get(rank)?;
        Some(RankStepPlan {
            rank,
            live_tokens,
            graph_capacity: self.graph_capacity,
            is_idle_participant: live_tokens == 0,
        })
    }
}

/// Coordinates lockstep EP4 waves across independent DP-Attention ranks.
#[derive(Debug, Clone)]
pub struct DpEpStepCoordinator {
    world_size: usize,
    capacities: Vec<usize>,
}

impl DpEpStepCoordinator {
    /// Create a coordinator for `world_size` EP ranks and a package's sorted
    /// per-rank graph token capacities (e.g. `[1, 2, 4, ..., 1024, 4096]`).
    #[must_use]
    pub fn new(world_size: usize, mut capacities: Vec<usize>) -> Self {
        capacities.retain(|&c| c > 0);
        capacities.sort_unstable();
        capacities.dedup();
        Self {
            world_size: world_size.max(1),
            capacities,
        }
    }

    /// Build a lockstep EP wave from each rank's pending live token count.
    ///
    /// * Returns `Ok(None)` when every rank has zero live tokens (no launch).
    /// * Returns `Err` when `live_tokens.len() != world_size` or when the
    ///   busiest rank exceeds every prepared graph capacity.
    /// * Any rank with `live_tokens[r] == 0` while at least one peer has work
    ///   is scheduled as `is_idle_participant = true` at the same shared
    ///   `graph_capacity` so `PCIeEpAllToAll` barriers remain deadlock-free.
    pub fn plan_wave<'a>(
        &self,
        live_tokens: &'a [usize],
    ) -> Result<Option<DpEpWavePlan<'a>>, String> {
        if live_tokens.len() != self.world_size {
            return Err(format!(
                "expected {} per-rank live token counts, got {}",
                self.world_size,
                live_tokens.len()
            ));
        }
        let mut max_local_tokens = 0;
        let mut active_ranks = 0;
        let mut total_global_tokens = 0usize;
        for &live in live_tokens {
            max_local_tokens = max_local_tokens.max(live);
            active_ranks += usize::from(live != 0);
            total_global_tokens = total_global_tokens.saturating_add(live);
        }
        if max_local_tokens == 0 {
            return Ok(None);
        }
        let Some(&graph_capacity) = self.capacities.iter().find(|&&cap| cap >= max_local_tokens)
        else {
            return Err(format!(
                "rank live_tokens={max_local_tokens} exceeds widest prepared EP graph capacity {:?}",
                self.capacities.last()
            ));
        };
        Ok(Some(DpEpWavePlan {
            graph_capacity,
            max_local_tokens,
            total_global_tokens,
            active_ranks,
            idle_ranks: self.world_size - active_ranks,
            live_tokens,
        }))
    }
}

#[cfg(test)]
mod multiplex_tests;
#[cfg(test)]
mod parity_tests;
#[cfg(test)]
mod qos_tests;
#[cfg(test)]
mod tests;
