//! Per-rank CPU execution wrapper around Ember's real [`Serving`] struct.
//!
//! Each of the 4 DP-EP ranks owns an actual `crate::serve::Serving` instance
//! (no CUDA `Session`, no TCP sockets), driving Ember's live production code
//! for:
//! - KV page pool & idle-prefix eviction (`ember_core::PagePool`,
//!   `Serving::evict_idle_prefixes_until`, `kv_pool_lease_growable_request_for`)
//! - Prefix cache, lineage chains & LRU (`CachedRing`, `ResidentChainIndex`,
//!   `Serving::prefix_admit_with_cohort_arm`, `Serving::prefix_store`,
//!   `Serving::prefix_finish_hit_session`, `Serving::prefix_finish_hit`,
//!   `Serving::prefix_finish_miss`, `Serving::keeps_exact_end`)
//! - Cold shared-head pioneer gating (`Serving::cold_shared_head_key`,
//!   `Serving::dp_ep_cold_pioneer_enabled`)
//! - Snapshot overflow tier (`SnapshotOverflow`, `overflow_device_reserve_bytes`,
//!   `overflow_rows`, `Serving::stage_overflow_restore`, `Serving::demote_for_room`)
//! - Reply-continue & adaptive backoff (`ReplyContinueGate`, `Serving::reply_plan`,
//!   `stale_reply_leaves`, `Serving::retire_reply_slots`, `Serving::reply_row`,
//!   `Serving::store_reply_row`)
//! - Dual-mode follower page mirroring (`DualModePeerBlockCache`)

use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasher, Hasher};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::Result;

use super::super::reply_continue::ReplyTurn;
use super::super::*;
use super::input::{synthesize_reply_tokens, PreparedTrace};
use super::metrics::{FleetCountersSnapshot, TurnRecord};
use super::timing::HardwareProfile;
use crate::mtp_serve::NamedSpecGraph;
use crate::prefill_batch::{plan_cohort_wave, BatchGraph, CohortStep, CohortTurnItem};
use crate::prefix_cache::{
    AdapterIdentity, ContentDigest, ContextGeometry, ContinuationMode, EngramIdentity, StateArm,
};
use crate::prefix_policy::{Ownership as PrefixOwnership, Route as PrefixRoute};
use crate::rank_group::{
    DpEpGraphDurationTracker, DpEpPackedPrefill, DpEpPrefillCandidate, DpEpRankAction,
    DpEpRankStepReport,
};
use crate::serve::cache::ContentOrigin;
use crate::session_cache::BlockDigest;

/// Runtime policy toggles (all default to the branch's live production behavior).
#[derive(Debug, Clone)]
pub(crate) struct SimPolicyOpts {
    pub(crate) max_batch: usize,
    pub(crate) prefill_chunk: usize,
    pub(crate) admission_prefill_chunk: usize,
    pub(crate) ep_hetero_recv_tokens: usize,
    /// Package `--speculative-token-capacity` (`512` on `477b27bd`, `1024` on Export 1f, `2048`/`4096` on C1024/C2048).
    pub(crate) spec_token_capacity: usize,
    /// Package `--split-speculative-drafts` (`1..=7`, default `7`).
    pub(crate) split_drafts: usize,
    /// Optional explicit device snapshot-row override (`None` = live `auto_snapshot_rows_cap`,
    /// `Some(0)` = uncapped declared snapshots, `Some(N)` = cap to `N`).
    pub(crate) snapshot_rows_override: Option<u64>,
    /// Optional explicit per-rank host overflow rows override (`None` = live `default_host_overflow_rows_for_batch`).
    pub(crate) host_overflow_rows_override: Option<u64>,
    /// Whether the simulated package embeds the Narrow TP4 catalog (`narrow<=32` vs `narrow=0`).
    pub(crate) has_narrow_catalog: bool,
    /// Whether to model `--draft-head-quantization mxfp8`.
    pub(crate) draft_head_mxfp8: bool,
    /// Optional explicit per-rank KV page override (for KV-pressure studies).
    pub(crate) kv_pages_override: Option<Vec<usize>>,
    /// Honor `#2137` cold shared-head pioneer gating (`true` = branch live code).
    pub(crate) pioneer_gating: bool,
    /// Honor `#2138` adaptive reply-continue backoff (`false` = deterministic 100%).
    pub(crate) reply_backoff: bool,
    /// Honor `#2138` boot device overflow VRAM reservation (`true` = live `overflow_device_reserve_bytes`).
    pub(crate) overflow_reserve: bool,
    /// Honor `#2139` router affinity slack & widened skew (`true` = live `init_dp_ep_router` formula).
    pub(crate) affinity_slack: bool,
    /// Honor `#2141` steady-wide dual-mode skip (`true` = live `can_skip_steady_wide_dual_mode_turn`).
    pub(crate) steady_wide_fast: bool,
    /// Enable dual-mode Narrow (`<= 32` lanes) tail & peer block mirroring.
    pub(crate) dual_mode: bool,
    /// Enable split W8/D7 speculation (false forces x1 control on unmasked waves).
    pub(crate) split_spec: bool,
    /// Override `own_replies` matching on continuation turns.
    pub(crate) own_replies: bool,
}

impl Default for SimPolicyOpts {
    fn default() -> Self {
        Self {
            max_batch: 128,
            prefill_chunk: 4_096,
            admission_prefill_chunk: 2_048,
            ep_hetero_recv_tokens: 8_192,
            spec_token_capacity: 512,
            split_drafts: 7,
            snapshot_rows_override: None,
            host_overflow_rows_override: None,
            has_narrow_catalog: true,
            draft_head_mxfp8: false,
            kv_pages_override: None,
            pioneer_gating: true,
            reply_backoff: true,
            overflow_reserve: true,
            affinity_slack: true,
            steady_wide_fast: true,
            dual_mode: true,
            split_spec: true,
            own_replies: false,
        }
    }
}

/// Fidelity & offload extensions kept separate from [`SimPolicyOpts`] so
/// existing callers and golden regression tests remain backwards-compatible.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SimFidelityOpts {
    /// Model `#2179` `HeteroSplit` (`SplitVerify` overlapped with `FullMainOnly` prefill).
    pub(crate) hetero_split: bool,
    /// Model `#2180` wait-tracked SRPT prefill ordering and starvation rescue.
    pub(crate) prefill_srpt: bool,
    /// Model `#2181` split-chain midpoint elision (`~0.8 ms` saved on settled/single-candidate waves).
    pub(crate) split_chain: bool,
    /// Model `#2182` dual-cap adaptive `EncoderOnly` `prefill4096` under churn backlog.
    pub(crate) encoder_prefill4096: bool,
    /// Model `#2184` host-backed `16`-row GPU device overflow shrink and
    /// `POST_GRAPH_FREE_MARGIN` (`96 MiB` vs legacy `256 MiB`) VRAM reclaim.
    pub(crate) vram_reclaim_2184: bool,
    /// Model `#2189` live GPU KV headroom routing (`set_kv_capacity` /
    /// `update_kv_headroom`) and 90% watermark deferral (`kv_free_pages` /
    /// `kv_capacity_pages` on `DpEpRankStepReport`).
    pub(crate) kv_headroom_gating: bool,
    /// Model `up-hyperflare-recipes#159` + `#2187` multi-width packed prefill
    /// (`b8-w256-p2048`, `b4-w512-p2048`, `b2-w1024-p2048`) alongside Export 1f `w=128`.
    pub(crate) wide_packed_prefill: bool,
    /// Model `up-hyperflare-recipes#181` full-4K packed terminal & encoder prefill
    /// (`b{2,4,8,16}-p4096` terminal + `b{2,4,8}-p4096` `EncoderOnly`).
    pub(crate) full_4k_packed_prefill: bool,
    /// Per-rank single-strip local token ceiling (`0` = legacy `<= 4096`).
    pub(crate) ep_max_local_tokens: usize,
    /// Per-strip cross-rank EP receive budget for two-strip TBO prefill waves (`0` = off).
    pub(crate) ep_tbo_hetero_recv_tokens: usize,
    /// Minimum even local token count for two-strip TBO prefill (`0` = off).
    pub(crate) ep_prefill_tbo_min_tokens: usize,
    /// Model `recipes#196` wide `coexec_prefill{T}` (`FullMainOnly` single-strip
    /// non-terminal prefill graphs) for elastic `1P+3D` / `2P+2D` PD co-execution.
    pub(crate) dp_ep_coexec_prefill: bool,
    /// Model opt-in `--dp-ep-cp-prefill` (`CP4-EP4` `cp4_prefill{4096,8192,16384}`
    /// and `DP2-CP2-EP4` `cp2_prefill{4096,8192}`) context-parallel prefill.
    pub(crate) dp_ep_cp_prefill: bool,
    /// Model VMM-aliased snapshot backing pages (non-zero `snapshot_backing_pages`)
    /// instead of Ember's dedicated non-aliased paged snapshot rows.
    pub(crate) aliased_snapshots: bool,
    /// Fleet-wide host-DRAM KV-page offload capacity in GiB (`0.0` = disabled).
    pub(crate) host_kv_gib: f64,
    /// Zero-DraftProbs point-mass Prompt+Self Suffix Automaton tail extension
    /// depth (`0..=10`; total verify width capped at `16`, `0` = disabled).
    pub(crate) sa_extension_depth: usize,
    /// Per-lane probability that Prompt+Self SA finds a qualifying suffix match
    /// (`0.0..=1.0`, default `0.50`).
    pub(crate) sa_trigger_prob: f64,
    /// Conditional acceptance hazard for matched Prompt+Self SA tokens (`0.0..=0.995`).
    pub(crate) sa_hazard: f64,
    /// Enable Low-C (`<= 16` lanes) Narrow multi-branch tree verification (`W <= 16`).
    pub(crate) narrow_tree_verify: bool,
}

impl SimFidelityOpts {
    /// Legacy pre-`#2179` configuration preserving pinned synthetic golden tests.
    #[cfg(test)]
    pub(crate) const fn legacy_pinned() -> Self {
        Self {
            hetero_split: false,
            prefill_srpt: false,
            split_chain: false,
            encoder_prefill4096: false,
            vram_reclaim_2184: false,
            kv_headroom_gating: false,
            wide_packed_prefill: false,
            full_4k_packed_prefill: false,
            ep_max_local_tokens: 0,
            ep_tbo_hetero_recv_tokens: 0,
            ep_prefill_tbo_min_tokens: 0,
            dp_ep_coexec_prefill: false,
            dp_ep_cp_prefill: false,
            aliased_snapshots: false,
            host_kv_gib: 0.0,
            sa_extension_depth: 0,
            sa_trigger_prob: 0.50,
            sa_hazard: 0.86,
            narrow_tree_verify: false,
        }
    }

    /// Current `main` runtime fidelity (`#2179` + `#2180` + `#2181` + `#2182` + `#2184` + `#2189`).
    #[cfg(test)]
    pub(crate) const fn main_default() -> Self {
        Self {
            hetero_split: true,
            prefill_srpt: true,
            split_chain: true,
            encoder_prefill4096: true,
            vram_reclaim_2184: true,
            kv_headroom_gating: true,
            wide_packed_prefill: false,
            full_4k_packed_prefill: false,
            ep_max_local_tokens: 0,
            ep_tbo_hetero_recv_tokens: 0,
            ep_prefill_tbo_min_tokens: 0,
            dp_ep_coexec_prefill: false,
            dp_ep_cp_prefill: false,
            aliased_snapshots: false,
            host_kv_gib: 0.0,
            sa_extension_depth: 0,
            sa_trigger_prob: 0.50,
            sa_hazard: 0.86,
            narrow_tree_verify: false,
        }
    }

    /// Effective verification draft depth for packed-budget ceiling sizing at
    /// per-rank batch `batch`. In the weight-bandwidth-bound regime (`batch <= 32`),
    /// widening `packed` up to `batch * (split_drafts + 1 + sa_extension_depth)`
    /// pays minimal marginal latency; in the compute-bound regime (`batch >= 64`),
    /// keeping the packed ceiling at `batch * (split_drafts + 1)` lets high-yield
    /// SA tails outbid low-confidence DSpark drafts inside the same optimal `P`
    /// budget with zero extra GPU verify time.
    #[inline]
    pub(crate) const fn effective_packed_drafts_for_batch(
        self,
        split_drafts: usize,
        batch: usize,
    ) -> usize {
        if batch <= 32 {
            self.effective_verify_drafts(split_drafts)
        } else {
            split_drafts
        }
    }

    /// Effective verification draft depth including point-mass SA tail extensions
    /// (defensively saturated at `15`, i.e. `W <= 16`; `run_simulation_with_extra`
    /// fails closed when `split_drafts + sa_extension_depth > 15`). Returns
    /// `split_drafts` unchanged when `sa_extension_depth == 0`.
    #[inline]
    pub(crate) const fn effective_verify_drafts(self, split_drafts: usize) -> usize {
        if split_drafts == 0 || self.sa_extension_depth == 0 {
            split_drafts
        } else {
            let sum = split_drafts + self.sa_extension_depth;
            if sum > 15 {
                15
            } else {
                sum
            }
        }
    }

    #[inline]
    pub(crate) fn any_prefill_fidelity(self) -> bool {
        self.hetero_split
            || self.prefill_srpt
            || self.encoder_prefill4096
            || self.wide_packed_prefill
            || self.full_4k_packed_prefill
            || self.ep_tbo_hetero_recv_tokens > 0
            || self.ep_max_local_tokens > 0
            || self.ep_prefill_tbo_min_tokens > 0
            || self.dp_ep_coexec_prefill
            || self.dp_ep_cp_prefill
    }

    /// Fail-closed validation matching `ember_core::ParallelismContract::validate`
    /// so `trace-sim` rejects contract-invalid TBO flag combinations instead of
    /// silently simulating shapes no package can publish.
    pub(crate) fn validate(self) -> anyhow::Result<()> {
        let max_ep = ember_core::parallelism::MAX_EP_HETERO_RECV_TOKENS;
        if self.ep_max_local_tokens > max_ep {
            anyhow::bail!(
                "--ep-max-local-tokens ({}) exceeds maximum {max_ep}",
                self.ep_max_local_tokens
            );
        }
        if self.ep_tbo_hetero_recv_tokens > max_ep {
            anyhow::bail!(
                "--ep-tbo-hetero-recv-tokens ({}) exceeds maximum {max_ep}",
                self.ep_tbo_hetero_recv_tokens
            );
        }
        if self.ep_prefill_tbo_min_tokens > max_ep {
            anyhow::bail!(
                "--ep-prefill-tbo-min-tokens ({}) exceeds maximum {max_ep}",
                self.ep_prefill_tbo_min_tokens
            );
        }
        if self.ep_prefill_tbo_min_tokens > 0 && !self.ep_prefill_tbo_min_tokens.is_multiple_of(2) {
            anyhow::bail!(
                "--ep-prefill-tbo-min-tokens ({}) must be an even integer",
                self.ep_prefill_tbo_min_tokens
            );
        }
        if self.ep_tbo_hetero_recv_tokens > 0 {
            if self.ep_prefill_tbo_min_tokens == 0 {
                anyhow::bail!(
                    "--ep-tbo-hetero-recv-tokens requires --ep-prefill-tbo-min-tokens > 0"
                );
            }
            if self.ep_max_local_tokens == 0
                || self.ep_max_local_tokens >= self.ep_prefill_tbo_min_tokens
            {
                anyhow::bail!(
                    "--ep-max-local-tokens ({}) must be positive and strictly less than \
                     --ep-prefill-tbo-min-tokens ({}) when --ep-tbo-hetero-recv-tokens > 0",
                    self.ep_max_local_tokens,
                    self.ep_prefill_tbo_min_tokens
                );
            }
        } else if self.ep_max_local_tokens > 0
            && self.ep_prefill_tbo_min_tokens > 0
            && self.ep_max_local_tokens >= self.ep_prefill_tbo_min_tokens
        {
            anyhow::bail!(
                "--ep-max-local-tokens ({}) must be strictly less than \
                 --ep-prefill-tbo-min-tokens ({})",
                self.ep_max_local_tokens,
                self.ep_prefill_tbo_min_tokens
            );
        }
        if self.sa_extension_depth > 10 {
            anyhow::bail!(
                "--sa-extension-depth ({}) exceeds maximum 10",
                self.sa_extension_depth
            );
        }
        if !self.sa_trigger_prob.is_finite() || !(0.0..=1.0).contains(&self.sa_trigger_prob) {
            anyhow::bail!(
                "--sa-trigger-prob ({}) must be finite and in 0.0..=1.0",
                self.sa_trigger_prob
            );
        }
        if !self.sa_hazard.is_finite() || !(0.0..=0.995).contains(&self.sa_hazard) {
            anyhow::bail!(
                "--sa-hazard ({}) must be finite and in 0.0..=0.995",
                self.sa_hazard
            );
        }
        Ok(())
    }

    /// Validate fidelity flags together with [`SimPolicyOpts`] constraints
    /// (closing parity with `ParallelismContract::validate`, including enforcing
    /// `ep_hetero_recv_tokens <= MAX_EP_HETERO_RECV_TOKENS` and requiring
    /// `--ep-hetero-recv-tokens >= 512` whenever `--dp-ep-coexec-prefill` is set).
    pub(crate) fn validate_for_policy(self, ep_hetero_recv_tokens: usize) -> anyhow::Result<()> {
        self.validate()?;
        if ep_hetero_recv_tokens > ember_core::parallelism::MAX_EP_HETERO_RECV_TOKENS {
            anyhow::bail!(
                "--ep-hetero-recv-tokens ({ep_hetero_recv_tokens}) exceeds maximum supported \
                 hetero receive budget ({})",
                ember_core::parallelism::MAX_EP_HETERO_RECV_TOKENS
            );
        }
        if self.dp_ep_coexec_prefill && ep_hetero_recv_tokens < 512 {
            anyhow::bail!(
                "--dp-ep-coexec-prefill requires --ep-hetero-recv-tokens >= 512 (got {ep_hetero_recv_tokens})"
            );
        }
        Ok(())
    }
}

const NO_LRU_LINK: u32 = u32::MAX;

static HOST_KV_TIER_SEED: OnceLock<u64> = OnceLock::new();

#[inline]
fn host_kv_tier_seed() -> u64 {
    *HOST_KV_TIER_SEED.get_or_init(|| {
        std::collections::hash_map::RandomState::new().hash_one(0x9e37_79b9_7f4a_7c15u64)
    })
}

/// Per-process `RandomState`-seeded SplitMix64 hasher for 128-bit `(h1, h2)`
/// prefix keys in [`SimHostKvTier`].
#[derive(Clone, Copy, Debug)]
struct SeededHostKvBuildHasher(u64);

impl Default for SeededHostKvBuildHasher {
    #[inline]
    fn default() -> Self {
        Self(host_kv_tier_seed())
    }
}

struct SeededHostKvHasher(u64);

impl BuildHasher for SeededHostKvBuildHasher {
    type Hasher = SeededHostKvHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        SeededHostKvHasher(self.0)
    }
}

impl Hasher for SeededHostKvHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let word = u64::from_le_bytes(chunk.try_into().expect("8-byte chunk"));
            h = (h.rotate_left(5) ^ word).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (i * 8);
            }
            h = (h.rotate_left(5) ^ tail).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

/// One evicted GPU prefix checkpoint parked in the rank's simulated host-DRAM
/// KV-page offload tier (`--host-kv-gib`), stored in an intrusive arena LRU.
#[derive(Debug, Clone, Copy)]
struct HostKvNode {
    key: (u64, u64),
    aligned_tokens: usize,
    pages: usize,
    prev: u32,
    next: u32,
}

/// Bounded per-rank `O(1)` intrusive-arena LRU host-DRAM KV-page cache modeling
/// `serve/host_tier.rs` writeback on GPU prefix eviction and delta-page restore
/// on returning-user GPU prefix misses (`c118578` / `c118601`).
#[derive(Debug)]
pub(crate) struct SimHostKvTier {
    capacity_pages: usize,
    live_pages: usize,
    /// Upper bound on `aligned_tokens` across all currently resident entries
    /// (reset to `0` when the tier empties) so `lookup_longest` never hashes
    /// prompt tokens past the longest parked prefix.
    max_aligned_tokens: usize,
    nodes: Vec<HostKvNode>,
    free_slots: Vec<u32>,
    head: u32,
    tail: u32,
    index: HashMap<(u64, u64), u32, SeededHostKvBuildHasher>,
    pub(crate) parks: u64,
    pub(crate) pages_parked: u64,
    pub(crate) restores: u64,
    pub(crate) pages_restored: u64,
    pub(crate) evictions: u64,
}

impl Default for SimHostKvTier {
    fn default() -> Self {
        Self::new(0)
    }
}

impl SimHostKvTier {
    pub(crate) fn new(capacity_pages: usize) -> Self {
        Self {
            capacity_pages,
            live_pages: 0,
            max_aligned_tokens: 0,
            nodes: Vec::new(),
            free_slots: Vec::new(),
            head: NO_LRU_LINK,
            tail: NO_LRU_LINK,
            index: HashMap::with_hasher(SeededHostKvBuildHasher::default()),
            parks: 0,
            pages_parked: 0,
            restores: 0,
            pages_restored: 0,
            evictions: 0,
        }
    }

    #[inline]
    pub(crate) fn enabled(&self) -> bool {
        self.capacity_pages > 0
    }

    #[inline]
    pub(crate) fn live_pages(&self) -> u64 {
        self.live_pages as u64
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.index.len()
    }

    #[inline]
    fn link_front(&mut self, idx: u32) {
        let old_head = self.head;
        let node = &mut self.nodes[idx as usize];
        node.prev = NO_LRU_LINK;
        node.next = old_head;
        if old_head != NO_LRU_LINK {
            self.nodes[old_head as usize].prev = idx;
        } else {
            self.tail = idx;
        }
        self.head = idx;
    }

    #[inline]
    fn unlink(&mut self, idx: u32) {
        let (prev, next) = {
            let node = &mut self.nodes[idx as usize];
            let p = node.prev;
            let n = node.next;
            node.prev = NO_LRU_LINK;
            node.next = NO_LRU_LINK;
            (p, n)
        };
        if prev != NO_LRU_LINK {
            self.nodes[prev as usize].next = next;
        } else {
            self.head = next;
        }
        if next != NO_LRU_LINK {
            self.nodes[next as usize].prev = prev;
        } else {
            self.tail = prev;
        }
    }

    #[inline]
    fn move_to_front(&mut self, idx: u32) {
        if self.head == idx {
            return;
        }
        self.unlink(idx);
        self.link_front(idx);
    }

    /// Park an evicted GPU prefix checkpoint (already hashed) into host DRAM,
    /// evicting oldest entries in `O(1)` when the host-DRAM page budget is exceeded.
    pub(crate) fn park_hashed(
        &mut self,
        key: (u64, u64),
        aligned_tokens: usize,
        delta_pages: usize,
    ) {
        if !self.enabled() || aligned_tokens == 0 || delta_pages == 0 {
            return;
        }
        let store_pages = delta_pages.min(self.capacity_pages);
        if let Some(&existing_idx) = self.index.get(&key) {
            self.move_to_front(existing_idx);
            return;
        }
        while self.live_pages + store_pages > self.capacity_pages && self.tail != NO_LRU_LINK {
            let victim_idx = self.tail;
            self.unlink(victim_idx);
            let removed = self.nodes[victim_idx as usize];
            self.index.remove(&removed.key);
            self.free_slots.push(victim_idx);
            self.live_pages = self.live_pages.saturating_sub(removed.pages);
            self.evictions += 1;
        }
        if self.index.is_empty() {
            self.max_aligned_tokens = 0;
        }
        if self.live_pages + store_pages <= self.capacity_pages {
            let node = HostKvNode {
                key,
                aligned_tokens,
                pages: store_pages,
                prev: NO_LRU_LINK,
                next: NO_LRU_LINK,
            };
            let idx = if let Some(free) = self.free_slots.pop() {
                self.nodes[free as usize] = node;
                free
            } else {
                let next = u32::try_from(self.nodes.len()).expect("host KV tier nodes fit u32");
                self.nodes.push(node);
                next
            };
            self.link_front(idx);
            self.index.insert(key, idx);
            if aligned_tokens > self.max_aligned_tokens {
                self.max_aligned_tokens = aligned_tokens;
            }
            self.live_pages += store_pages;
            self.parks += 1;
            self.pages_parked += store_pages as u64;
        }
    }

    /// Look up the longest page-aligned prefix of `ids` (strictly longer than
    /// `gpu_prefix_len`) parked in host DRAM in a single chunked rolling-hash pass.
    pub(crate) fn lookup_longest(
        &mut self,
        ids: &[u32],
        page_tokens: usize,
        gpu_prefix_len: usize,
    ) -> Option<usize> {
        if !self.enabled() || self.index.is_empty() {
            return None;
        }
        let page = page_tokens.max(1);
        let max_aligned = (ids.len().min(self.max_aligned_tokens) / page) * page;
        if max_aligned <= gpu_prefix_len {
            return None;
        }
        let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
        let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
        let mut best: Option<(u32, usize)> = None;
        let mut len = 0usize;
        for chunk in ids[..max_aligned].chunks_exact(page) {
            for &tok in chunk {
                let t = u64::from(tok);
                h1 ^= t;
                h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
                h2 = h2.wrapping_add(t.wrapping_mul(0x9e37_79b9_7f4a_7c15));
                h2 ^= h2 >> 29;
                h2 = h2.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            }
            len += page;
            if len > gpu_prefix_len {
                let k = (h1, h2);
                if let Some(&idx) = self.index.get(&k) {
                    if self.nodes[idx as usize].aligned_tokens == len {
                        best = Some((idx, len));
                    }
                }
            }
        }
        if let Some((hit_idx, hit_len)) = best {
            self.move_to_front(hit_idx);
            let restored_pages = hit_len.saturating_sub(gpu_prefix_len) / page;
            self.restores += 1;
            self.pages_restored += restored_pages as u64;
            return Some(hit_len);
        }
        None
    }
}

#[inline]
fn hash_prefix_tokens(tokens: &[u32]) -> (u64, u64) {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    for &tok in tokens {
        let t = u64::from(tok);
        h1 ^= t;
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 = h2.wrapping_add(t.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        h2 ^= h2 >> 29;
        h2 = h2.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    }
    (h1, h2)
}

/// Request queued on a DP-EP rank waiting for a free physical slot or pioneer release.
#[derive(Debug, Clone)]
pub(crate) struct SimDeferredJoin {
    pub(crate) client_lane: usize,
    pub(crate) trace_idx: usize,
    pub(crate) turn_index: usize,
    pub(crate) is_opening_turn: bool,
    pub(crate) cold_churn: bool,
    pub(crate) arrived_us: u64,
    pub(crate) head_key: Option<SharedHeadKey>,
}

/// One admitted active lane on a DP-EP rank.
pub(crate) struct SimLane {
    pub(crate) client_lane: usize,
    pub(crate) trace_idx: usize,
    pub(crate) turn_index: usize,
    pub(crate) is_opening_turn: bool,
    pub(crate) cold_churn: bool,
    pub(crate) slot: usize,
    pub(crate) prompt_len: usize,
    pub(crate) cached_len: usize,
    /// How many prompt tokens have been processed (`cached_len..=prompt_len`).
    pub(crate) prefill_done: usize,
    /// Per-step prefill chunk cap (`4096` for idle-rank pioneer, else `2048`).
    pub(crate) prefill_chunk_cap: usize,
    pub(crate) exact_end_ok: bool,
    pub(crate) cold_reply_head: bool,
    pub(crate) session_boundary: usize,
    pub(crate) shared_head_pioneer: Option<SharedHeadKey>,
    pub(crate) resume: crate::contract_stage::Resume,
    pub(crate) prefix_ticket: Option<Ticket>,
    pub(crate) early_prefix_published: bool,
    pub(crate) early_prefix_slot: Option<i64>,
    pub(crate) stored_prefix: bool,
    pub(crate) cache_boundary: usize,
    pub(crate) pages: Vec<i32>,
    pub(crate) pool_lease: Option<ember_core::PageLease>,
    pub(crate) target_output_tokens: usize,
    pub(crate) emitted_tokens: usize,
    pub(crate) window_output_tokens: usize,
    pub(crate) started_us: u64,
    pub(crate) first_output_us: Option<u64>,
    pub(crate) last_token_us: Option<u64>,
    pub(crate) has_tools: bool,
    /// True once prefill/resume is complete and the lane is ready to decode.
    pub(crate) decode_ready: bool,
    /// Whether this lane has already run its rank-local `resume` launch when `cached == prompt`.
    pub(crate) resume_done: bool,
    /// Number of whole KV pages already mirrored to follower ranks during Narrow mode.
    pub(crate) mirrored_pages: usize,
    /// Consecutive prefill collectives this pending prefill lane waited without advancing (`#2180`).
    pub(crate) prefill_wait_waves: u32,
    /// Whether this lane's prefix was restored from host-DRAM KV offload (`--host-kv-gib`).
    pub(crate) host_kv_restored: bool,
}

impl SimLane {
    #[inline]
    pub(crate) fn active_pioneer_key(&self) -> Option<SharedHeadKey> {
        (!self.early_prefix_published)
            .then_some(self.shared_head_pioneer)
            .flatten()
    }

    #[inline]
    pub(crate) fn remaining_prefill(&self) -> usize {
        self.prompt_len.saturating_sub(self.prefill_done)
    }

    #[inline]
    pub(crate) fn remaining_output(&self) -> usize {
        self.target_output_tokens
            .saturating_sub(self.emitted_tokens)
    }

    #[inline]
    pub(crate) fn is_finished(&self) -> bool {
        self.decode_ready && self.emitted_tokens >= self.target_output_tokens
    }
}

/// One DP-EP rank backed by a live CPU `Serving`.
pub(crate) struct SimRank {
    pub(crate) rank: usize,
    pub(crate) serving: Serving,
    pub(crate) deferred_joins: VecDeque<SimDeferredJoin>,
    pub(crate) lanes: Vec<SimLane>,
    pub(crate) max_batch: usize,
    pub(crate) kv_capacity_pages: usize,
    pub(crate) page_bytes: u64,
    pub(crate) overflow_dev_capacity: i64,
    pub(crate) overflow_host_capacity: i64,
    pub(crate) dedicated_snapshot_capacity: u64,
    /// Pre-built signed wide split-verify ladder shared across step reports.
    pub(crate) masked_verifiers: Arc<[NamedSpecGraph]>,
    /// Pre-built signed wide split-proposal ladder paired with `masked_verifiers` (`#2179`).
    pub(crate) hetero_split_proposals: Arc<[NamedSpecGraph]>,
    /// Pre-built packed prefill catalog (Export 1f `w=128` + optional `recipes#159` wide shapes).
    pub(crate) packed_batch_graphs: Vec<BatchGraph>,
    /// Per-rank simulated host-DRAM KV-page offload tier (`--host-kv-gib`).
    pub(crate) host_kv: SimHostKvTier,
    /// Cached `(prefix_hash, aligned_tokens, pages)` per live GPU cached slot so
    /// GPU evictions park into `host_kv` in O(1) without cloning token vectors.
    host_kv_slot_meta: HashMap<i64, ((u64, u64), usize, usize)>,
    pub(crate) sim_kv_exhaustions: u64,
}

fn minimal_sim_tokenizer() -> ember_core::Tokenizer {
    let json = serde_json::json!({
        "version": "1.0",
        "model": {
            "type": "BPE",
            "vocab": { "<bos>": 0, "<eos>": 1, "a": 2 },
            "merges": []
        },
        "added_tokens": [
            { "id": 0, "content": "<bos>", "special": true },
            { "id": 1, "content": "<eos>", "special": true }
        ]
    });
    let bytes = serde_json::to_vec(&json).expect("minimal tokenizer json");
    ember_core::Tokenizer::from_json(&bytes).expect("minimal tokenizer parses")
}

fn build_sim_contracts(
    profile: &HardwareProfile,
    opts: &SimPolicyOpts,
    fidelity: &SimFidelityOpts,
    effective_snapshots: u64,
) -> crate::contract_stage::PackageContracts {
    let page_tokens = profile.page_tokens;
    let prefill_chunk = opts.prefill_chunk;
    let mk = |name: &str, kind: u64| ember_core::GraphContract {
        pending_token: None,
        name: name.to_string(),
        kind,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: Vec::new(),
    };
    let mut graphs = vec![
        mk("init1", 1),
        mk("restore1", 2),
        mk("snapshot1", 3),
        mk("resume1", 11),
        mk("prefill128", 4),
        mk("prefill256", 4),
        mk("prefill512", 4),
        mk("prefill1024", 4),
        mk("prefill2048", 4),
        mk("prefill4096", 4),
        mk("terminal_prefill256", 14),
        mk("terminal_prefill512", 14),
        mk("terminal_prefill1024", 14),
        mk("terminal_prefill2048", 14),
        mk("terminal_prefill4096", 14),
    ];
    for &(b, t) in &[
        (4, 512),
        (4, 1024),
        (8, 1024),
        (4, 2048),
        (8, 2048),
        (16, 2048),
        (4, 4096),
        (8, 4096),
        (16, 4096),
        (32, 4096),
    ] {
        graphs.push(mk(&format!("packed_prefill{b}x{t}"), 4));
        graphs.push(mk(&format!("terminal_packed_prefill{b}x{t}"), 14));
    }
    let width = opts.split_drafts + 1;
    let drafts = opts.split_drafts;
    let verify_drafts = fidelity.effective_verify_drafts(drafts);
    let verify_width = verify_drafts + 1;
    for b in profile.wide_batch_buckets(opts.max_batch) {
        graphs.push(mk(&format!("speculative{b}x1"), 6));
        if drafts > 0 {
            graphs.push(mk(
                &format!("packed-proposal{b}x{width}-drafts{drafts}"),
                15,
            ));
            for p in profile.wide_verify_packeds_for(b, opts.spec_token_capacity, verify_drafts) {
                graphs.push(mk(
                    &format!("packed-verify{b}x{verify_width}-drafts{drafts}-tokens{p}"),
                    16,
                ));
            }
        }
    }
    crate::contract_stage::PackageContracts {
        path: std::path::PathBuf::from(format!("/sim/{}", profile.name)),
        model: ember_core::ModelContract {
            version: 1,
            vocabulary: 129_280,
            vision: ember_core::VisionCapacity {
                features_per_request: 0,
                max_images: 0,
                patches_per_feature: 0,
                patch_capacities: Vec::new(),
                feature_slots: 0,
            },
            cache: ember_core::CacheContract {
                page_tokens: profile.page_tokens as u64,
                page_tables: Vec::new(),
                regions: 1,
            },
            frontend: ember_core::FrontendContract::default(),
            audio: None,
            graphs,
        },
        frontend: ember_core::FrontendSettings::default(),
        max_sequence_tokens: 131_072,
        serving_page_tokens: page_tokens as u64,
        serving_concurrency: opts.max_batch as u64,
        serving_model_id: "dsv41-sim".to_string(),
        serving_snapshots: effective_snapshots,
        prefill_chunk_size: prefill_chunk as u64,
    }
}

fn build_masked_verifiers(
    profile: &HardwareProfile,
    opts: &SimPolicyOpts,
    fidelity: &SimFidelityOpts,
) -> Arc<[NamedSpecGraph]> {
    let mut out = Vec::new();
    let drafts = opts.split_drafts;
    if drafts == 0 {
        return Arc::from(out);
    }
    let verify_drafts = fidelity.effective_verify_drafts(drafts);
    let verify_width = verify_drafts + 1;
    for b in profile.wide_batch_buckets(opts.max_batch) {
        for p in profile.wide_verify_packeds_for(b, opts.spec_token_capacity, verify_drafts) {
            out.push(NamedSpecGraph {
                name: format!("packed-verify{b}x{verify_width}-drafts{drafts}-tokens{p}"),
                graph: ember_core::mtp::SpecGraph {
                    batch: b,
                    drafts: verify_drafts,
                    width: verify_width,
                    packed: p,
                },
                device_prefix: true,
                draft_bindings: true,
                state_rows_per_request: 1,
                draft_cursor_lag: Some(0),
            });
        }
    }
    Arc::from(out)
}

fn build_hetero_split_proposals(
    profile: &HardwareProfile,
    opts: &SimPolicyOpts,
) -> Arc<[NamedSpecGraph]> {
    let mut out = Vec::new();
    let drafts = opts.split_drafts;
    if drafts == 0 {
        return Arc::from(out);
    }
    let width = drafts + 1;
    for b in profile.wide_batch_buckets(opts.max_batch) {
        out.push(NamedSpecGraph {
            name: format!("packed-proposal{b}x{width}-drafts{drafts}"),
            graph: ember_core::mtp::SpecGraph {
                batch: b,
                drafts,
                width,
                packed: b.saturating_mul(width),
            },
            device_prefix: true,
            draft_bindings: true,
            state_rows_per_request: 1,
            draft_cursor_lag: Some(0),
        });
    }
    Arc::from(out)
}

fn build_sim_packed_batch_graphs(
    wide_packed_prefill: bool,
    full_4k_packed_prefill: bool,
) -> Vec<BatchGraph> {
    let mut graphs = Vec::new();
    // Export 1f compact single-width packed terminal prefill family (`w=128`).
    for &(b, w, p) in &[(4u64, 128u64, 512u64), (8, 128, 1024), (16, 128, 2048)] {
        graphs.push(BatchGraph {
            name: format!("packed-terminal-prefill-b{b}-w{w}-p{p}"),
            batch: b,
            tokens: p,
            max_query_tokens: w,
            encoder_twin: None,
            speculation_enabled: Some(true),
        });
    }
    if wide_packed_prefill || full_4k_packed_prefill {
        // `up-hyperflare-recipes#159` mid-width `p<=2048` shapes (`#2187` multi-width cohorting).
        for &(b, w, p) in &[(8u64, 256u64, 2048u64), (4, 512, 2048), (2, 1024, 2048)] {
            graphs.push(BatchGraph {
                name: format!("packed-terminal-prefill-b{b}-w{w}-p{p}"),
                batch: b,
                tokens: p,
                max_query_tokens: w,
                encoder_twin: None,
                speculation_enabled: Some(true),
            });
        }
    }
    if full_4k_packed_prefill {
        // `up-hyperflare-recipes#181` full-4K packed terminal + `EncoderOnly` shapes.
        for &(b, w, p, has_encoder_twin) in &[
            (16u64, 256u64, 4096u64, false),
            (8, 512, 4096, true),
            (4, 1024, 4096, true),
            (2, 2048, 4096, true),
        ] {
            graphs.push(BatchGraph {
                name: format!("packed-terminal-prefill-b{b}-w{w}-p{p}"),
                batch: b,
                tokens: p,
                max_query_tokens: w,
                encoder_twin: has_encoder_twin.then(|| format!("packed-prefill-b{b}-w{w}-p{p}")),
                speculation_enabled: Some(true),
            });
        }
    }
    graphs
}

fn build_sim_prefix_boot(profile: &HardwareProfile, kv_pages: usize) -> PrefixBoot {
    PrefixBoot {
        content_id: Some(ContentDigest::new([0x47; 32])),
        content_origin: Some(ContentOrigin::DerivedV2 {
            bytes_hashed: 0,
            elapsed_ms: 0,
        }),
        weights: Some(ContentDigest::new([0x7b; 32])),
        tokenizer: Some(ContentDigest::new([0x27; 32])),
        namespace: "trace-sim".to_string(),
        mode: ContinuationMode::Mtp,
        context: ContextGeometry {
            context_tokens: 131_072,
            page_tokens: profile.page_tokens as u32,
        },
        adapter: AdapterIdentity::Base,
        engram: EngramIdentity::Full,
        capacity_pages: Some(kv_pages as u64),
        page_bytes: profile.page_bytes,
    }
}

fn build_sim_serving(
    rank: usize,
    profile: &HardwareProfile,
    opts: &SimPolicyOpts,
    fidelity: &SimFidelityOpts,
) -> Result<(Serving, usize, i64, i64, u64)> {
    let declared_snapshots = profile.default_declared_snapshots;
    let host_rows = match opts.host_overflow_rows_override {
        Some(explicit) => explicit as i64,
        None => {
            crate::serve::cache_boot::default_host_overflow_rows_for_batch(opts.max_batch) as i64
        }
    };
    let effective_host_rows = if fidelity.vram_reclaim_2184 {
        host_rows.max(0) as u64
    } else {
        0
    };
    let effective_snapshot_cap = match opts.snapshot_rows_override {
        Some(0) => 0,
        Some(explicit) => explicit,
        None => crate::serve::kv_boot::auto_snapshot_rows_cap_with_host_overflow(
            declared_snapshots,
            0,
            opts.max_batch,
            Some(1),
            true,
            effective_host_rows,
        ),
    };
    let effective_snapshots = crate::serve::kv_boot::configured_snapshots_for(
        declared_snapshots,
        effective_snapshot_cap,
        opts.max_batch,
        Some(1),
    )
    .max(2);
    let (auto_kv_pages, dev_rows) = profile.rank_boot_capacity_with_vram_reclaim(
        rank,
        opts.max_batch,
        effective_snapshots,
        opts.overflow_reserve,
        effective_host_rows,
        fidelity.vram_reclaim_2184,
        opts.split_drafts,
        opts.has_narrow_catalog,
        opts.draft_head_mxfp8,
    );
    let kv_pages = opts
        .kv_pages_override
        .as_ref()
        .and_then(|v| v.get(rank).or_else(|| v.first()).copied())
        .unwrap_or(auto_kv_pages);

    let tokenizer = minimal_sim_tokenizer();
    let contracts = build_sim_contracts(profile, opts, fidelity, effective_snapshots);
    let chat = crate::chat_frontend::ChatFrontend::select_with_template_error(
        None,
        None,
        "<｜Assistant｜>",
        None,
    );
    let render = ember_core::RenderOptions {
        enable_thinking: Some(false),
        style: chat.style,
        ..ember_core::RenderOptions::default()
    };

    // Carve 1 transfer row off the top of the device snapshot ring, matching
    // live `finalize_boot_cache_state` (`slot_lo = 1 + max_batch`,
    // `declared_slot_hi = slot_lo + effective_snapshots - 1`).
    let slot_lo = 1 + opts.max_batch as i64;
    let declared_slot_hi = slot_lo + effective_snapshots as i64 - 1;
    let transfer_row = declared_slot_hi;
    let hot_slot_hi = declared_slot_hi - TRANSFER_ROWS;
    let mut reserved_snapshots = std::collections::BTreeSet::new();
    reserved_snapshots.insert(transfer_row);

    // On real paged Ember boots (`aliased_snapshots == false`), snapshot rows are
    // dedicated non-aliased VRAM rows (`snapshot_pages` is empty, matching live
    // `kv_boot.rs:108`). When `--aliased-snapshots` models VMM-aliased snapshot
    // geometry, each hot snapshot row maps onto disjoint KV-pool backing pages
    // (`row_bytes.div_ceil(page_bytes)` pages/row).
    let snapshot_pages: Vec<std::ops::Range<u32>> = if fidelity.aliased_snapshots {
        let pages_per_row = profile.row_bytes.div_ceil(profile.page_bytes).max(1) as u32;
        (0..effective_snapshots as u32)
            .map(|i| {
                let start = i.saturating_mul(pages_per_row);
                start..start.saturating_add(pages_per_row)
            })
            .collect()
    } else {
        Vec::new()
    };

    let target_device_rows = crate::serve::kv_boot::device_overflow_rows_for_boot(
        crate::serve::snapshot_overflow::DEFAULT_SNAPSHOT_OVERFLOW_ROWS,
        effective_host_rows,
    );
    let overflow = SnapshotOverflow::new(
        target_device_rows as i64,
        dev_rows,
        declared_slot_hi,
        &[transfer_row],
        profile.row_bytes,
    )?
    .with_host_rows(host_rows)?;

    let prefix_boot = build_sim_prefix_boot(profile, kv_pages);
    let pool = ember_core::PagePool::new(kv_pages);

    let mut serving = Serving {
        engram_delivery: None,
        pending_page_scratch: None,
        s: SessionSlot::empty(),
        capture: None,
        logprob_geometry: None,
        logprob_surface_error: None,
        prompt_logprob_surface: PromptLogprobSurface::Absent,
        logits_dump: None,
        grammar: None,
        contract: true,
        contracts,
        namespace: "trace-sim",
        model_id: "dsv41-sim".to_string(),
        overlay: None,
        discovery_created: 0,
        max_tokens: 131_072,
        page_table_reach: 0,
        sse_keepalive: std::time::Duration::ZERO,
        prefill_chunk: opts.prefill_chunk as u64,
        prefill_batch: PrefillBatch::Auto,
        prefill_batches: Vec::new(),
        prefill_shared_sampling: false,
        cohort_logged: false,
        decode_attn: DecodeAttn::Auto,
        decode_step: DecodeStep::Package,
        decode_wave: DecodeWave::Batched,
        decode_exclude: DecodeExclusions::default(),
        decode_step_refusals: std::collections::BTreeSet::new(),
        lane_attn_available: false,
        image_bounds: (0, 0),
        image_geometry: None,
        audio_silence_rms: 0.0,
        feature_slots: FeatureSlotPool::new(0),
        defaults: Defaults {
            max_new_tokens: None,
            temperature: 0.7,
            top_p: 0.95,
            top_k: 20,
            prefix_tokens: None,
        },
        cached: CachedRing::new(),
        resident_chain_index: ResidentChainIndex::default(),
        session_owners: SessionOwnershipIndex::new(),
        peer_block_cache: crate::dual_mode::peer_block_cache::DualModePeerBlockCache::default(),
        dual_mode_digests: crate::dual_mode::digest_cache::DualModeDigestCache::default(),
        slot_lo,
        slot_hi: hot_slot_hi,
        next_slot: slot_lo,
        snapshot_row_lo: slot_lo,
        snapshot_pages,
        reserved_snapshots,
        generations: std::collections::HashMap::new(),
        last_admitted_epoch: std::collections::HashMap::new(),
        prefix_boot: Some(prefix_boot),
        prefix_hook: ServingPrefixHook::new(),
        cache_events: cache_events::CacheEvents::new(false, None),
        prefix_seq: 0,
        cache_epoch: std::time::Instant::now(),
        cache_now_override: Some(1),
        ring_alloc_clock: 0,
        turn_clock: 0,
        reply_row_displacements: 0,
        page_tokens: profile.page_tokens,
        eos: vec![1],
        allow_ignore_eos: false,
        exact_resume: true,
        exact_continue: true,
        reply_continue: true,
        reply_continue_gate: crate::serve::reply_continue::ReplyContinueGate::default(),
        trailing_anchor_gate: crate::serve::cache::TrailingAnchorGate::default(),
        overflow: Some(overflow),
        host_tier: host_tier::HostTier::new(false),
        allow_test_requests: false,
        greedy: false,
        api_keys: None,
        cors_origins: Vec::new(),
        files: Arc::new(files::FileStore::default()),
        continuations: Arc::new(continuations::ContinuationStore::default()),
        prefix_cache: true,
        session_cache: true,
        mtp: true,
        mtp_catalog: None,
        narrow_mtp_catalog: None,
        cp_decode_mtp_catalog: None,
        narrow_prefill_batches: Vec::new(),
        mtp_policy: crate::mtp_serve::VerificationPolicy {
            draft_tokens: opts.split_drafts,
            adaptive: true,
            max_verification_tokens: opts.spec_token_capacity,
            alpha: 1.0,
        },
        mtp_costs: crate::mtp_serve::DenseFallbackPolicy::default(),
        mtp_acceptance: crate::mtp_serve::AcceptanceEstimate::official_prior(),
        mtp_round_costs: crate::mtp_serve::RoundCosts::new(),
        mtp_calibration: None,
        measured_round_costs: crate::mtp_serve::RoundCosts::new(),
        spec_round: None,
        wide_round: None,
        legacy_round: None,
        fallback_round: false,
        projected_wide: None,
        graph_builds: 0,
        mtp_forecast_prior: (0..crate::mtp_serve::MAX_SPECULATIVE_DRAFTS)
            .map(|depth| 0.5f32.powi(depth as i32 + 1))
            .collect(),
        mtp_forecast_observed: false,
        mtp_confidence: true,
        mtp_split_enabled: opts.split_spec,
        packed_masks: None,
        wave_delivery: None,
        mtp_split_depth: Default::default(),
        last_split_round: None,
        crowded_pricing: None,
        spec_stage_us: 0,
        wave_upload: Default::default(),
        sa_upload: Default::default(),
        wide_p2p_hydrated_sources: std::collections::HashMap::new(),
        prefill_upload: Default::default(),
        prefill_upload_alt: Default::default(),
        local_state_burst: Default::default(),
        wave_resident: crate::serve::mtp::wave_upload::WaveResident::from_boot(false),
        spec_upload_us: 0,
        spec_upload_counts: Default::default(),
        spec_sync_us: 0,
        spec_read_us: 0,
        spec_build_us: 0,
        spec_launch_us: 0,
        spec_gate_us: 0,
        spec_wake_us: None,
        plan_board_wait_us: 0,
        plan_board_wake_us: 0,
        boundary_plan_us: 0,
        window_plan_us: 0,
        window_discards: 0,
        wide_stage: Default::default(),
        prefill_split: opts.prefill_chunk,
        max_batch: opts.max_batch,
        decode_costs: crate::decode_cover::CoverCosts::new(),
        deterministic: !opts.reply_backoff,
        diagnostic_forced_decode: false,
        state_block_rows: 1,
        step_log: None,
        step_timeline: None,
        timeline_gap: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        dp_ep_step_boundary_started: None,
        timeline_launch: std::cell::Cell::new(None),
        timeline_gate_ns: std::cell::Cell::new(0),
        timeline_events_ok: std::cell::Cell::new(false),
        retired_timeline_end: None,
        spec_timeline_event_pool: None,
        perf: DevicePerf::default(),
        pending_perf: None,
        event_pool: Vec::new(),
        dense_upload_arenas: Vec::new(),
        dense_upload_arena_failed: false,
        dense_resident: crate::serve::dense::DenseResident::from_boot(false, false),
        dense_zero_buf: Vec::new(),
        dense_disabled_grammar_mask: Vec::new(),
        mtp_upload_arena: None,
        mtp_upload_arena_failed: false,
        contract_stage: staging::PrefillStage::default(),
        trace_tokens: false,
        trace_batch: false,
        dense_launch_started: Vec::new(),
        decode_graph: None,
        decode_graph_arc: None,
        cached_prefetch_graph: None,
        cached_single_cover: None,
        dense_inflight: None,
        spec_ready_at: None,
        spec_idle: IdleWindow::default(),
        round_publisher: Default::default(),
        round_trace: None,
        round_journal: Default::default(),
        census: None,
        round_lanes: 0,
        round_spec: false,
        round_prepared: None,
        planner_summary: None,
        dense_launch_graphs: std::collections::BTreeMap::new(),
        prepared_step_plan: None,
        spec_staged: None,
        spec_fenced: Vec::new(),
        spec_boundary_waits: SpecBoundaryWaits::default(),
        spec_inflight: false,
        spec_inflight_round: None,
        spec_queue: Default::default(),
        pending_page: None,
        wave_ahead: Default::default(),
        narrow_header_ahead: Default::default(),
        spec_upload_stream: None,
        spec_consumer_event: None,
        spec_upload_event: None,
        dual_mode_p2p_stream: None,
        dual_mode_phase1_event: None,
        wide_p2p_async: Default::default(),
        phase1_source_hold: Phase1SourceHold::default(),
        spec_frame_probe: std::collections::BTreeMap::new(),
        spec_next_step: None,
        spec_next_pool: std::collections::BTreeSet::new(),
        spec_boundary_prepares: 0,
        spec_post_sync_tail: PostSyncTail::default(),
        spec_prepared_step_used: false,
        spec_post_sync_start: None,
        spec_frames_built_during_flight: 0,
        spec_frames_built_after_sync: 0,
        spec_post_sync_reads: 0,
        spec_post_sync_launches: 0,
        retired_launches: Vec::new(),
        abandoned_launch: false,
        stop_disposition: false,
        launch_fingerprint: None,
        launch_gate_graph: None,
        current_plan: None,
        planned_prefill_slots: std::collections::BTreeSet::new(),
        prepared_joins: Vec::new(),
        join_preadmit: false,
        pre_admitting: false,
        generation: crate::launch_plan::UNTAGGED_GENERATION,
        gate_skew: None,
        #[cfg(test)]
        forced_admission_refusal: None,
        gate_entries: std::cell::Cell::new(0),
        rank,
        world: true,
        #[cfg(test)]
        test_world: None,
        #[cfg(test)]
        prefix_refusal_log: Vec::new(),
        #[cfg(test)]
        join_cohorts: Vec::new(),
        #[cfg(test)]
        prefill_turns: Vec::new(),
        #[cfg(test)]
        packed_prefill_launches: Vec::new(),
        #[cfg(test)]
        deferred_drain_at: None,
        #[cfg(test)]
        scripted_decode: false,
        #[cfg(test)]
        scripted_dense_us: 0,
        #[cfg(test)]
        scripted_sigint_at_step: None,
        #[cfg(test)]
        test_lookahead_session: None,
        plan_seq: 0,
        admission_mode: crate::continuous::AdmissionMode::Continuous,
        admission_prefill_chunk: opts.admission_prefill_chunk,
        admission_join_active: false,
        world_join_pending: false,
        host_pacing_armed: false,
        host_restore_defer: false,
        suppress_host_candidate: false,
        decode_shared_sampling: false,
        dense_decode: false,
        submission: 0,
        backed: Some(BackedPages {
            pages: kv_pages as u64,
            page_bytes: profile.page_bytes,
        }),
        kv_pool: Some(pool),
        hygiene: KvHygiene::Off,
        kv_planes: Vec::new(),
        warm_restart: None,
        pages_cleared_on_reuse: 0,
        alias_pages_cleared: 0,
        context_dead: false,
        engram_mode: crate::engram_delivery::EngramMode::Full,
        metrics: Metrics::default(),
        self_test: None,
        self_test_window: crate::serve::self_test::Window::default(),
        metrics_snapshot: None,
        prefill_launches: 0,
        prefill_rung_costs: crate::launch_plan::PrefillCostTracker::default(),
        graph_uploads: 0,
        tokenizer: Arc::new(tokenizer),
        native_schemas: Arc::new(Default::default()),
        dp_ep_pre_prep_active: false,
        pending_resident_lookup: None,
        pending_local_chain: None,
        vram_busy_gate: None,
        prompt_tokens: Arc::new(std::sync::Mutex::new(Default::default())),
        raw_body_cache: Arc::new(raw_body_cache::RawChatPrefixCache::new()),
        lane_witness: LaneWitnessTable::default(),
        model_defaults: ModelDefaults::default(),
        world_pages: Some(kv_pages as u64),
        built: std::collections::BTreeMap::new(),
        names: Vec::new(),
        request_ready: true,
        graphs_ready: Arc::new(GraphSeedStatus::complete()),
        template: ember_core::Frame::default(),
        stream: 0,
        readback_stream: 0,
        hash_va: None,
        table: None,
        cache: None,
        prefix: Vec::new(),
        prefix_tokens: None,
        render,
        chat,
        profile_seq: 0,
        #[cfg(test)]
        pending_snapshot_probe: None,
        #[cfg(test)]
        scripted: None,
        #[cfg(test)]
        plan_override: None,
        #[cfg(test)]
        clear_probe: None,
        #[cfg(test)]
        row_copy_probe: None,
    };

    // Match package 477b27bd: speculative-only catalog (cohort_mask_limit = usize::MAX
    // so every cohort requires StateArm::Speculative checkpoints).
    serving.mtp_costs.cohort_mask_limit = usize::MAX;
    Ok((serving, kv_pages, dev_rows, host_rows, effective_snapshots))
}

#[inline]
pub(crate) fn sim_cp_lane_uid(lane: &SimLane) -> u64 {
    ((lane.client_lane as u64) << 32) | (lane.turn_index as u64)
}

impl SimRank {
    pub(crate) fn new(
        rank: usize,
        profile: &HardwareProfile,
        opts: &SimPolicyOpts,
        fidelity: &SimFidelityOpts,
    ) -> Result<Self> {
        let (
            serving,
            kv_capacity_pages,
            overflow_dev_capacity,
            overflow_host_capacity,
            dedicated_snapshot_capacity,
        ) = build_sim_serving(rank, profile, opts, fidelity)?;
        let host_kv_pages_cap = if fidelity.host_kv_gib > 0.0 {
            let per_rank_bytes =
                (fidelity.host_kv_gib * 1_073_741_824.0) / (profile.world_size.max(1) as f64);
            (per_rank_bytes / (profile.page_bytes.max(1) as f64)).floor() as usize
        } else {
            0
        };
        Ok(Self {
            rank,
            serving,
            deferred_joins: VecDeque::new(),
            lanes: Vec::new(),
            max_batch: opts.max_batch,
            kv_capacity_pages,
            page_bytes: profile.page_bytes,
            overflow_dev_capacity,
            overflow_host_capacity,
            dedicated_snapshot_capacity,
            masked_verifiers: build_masked_verifiers(profile, opts, fidelity),
            hetero_split_proposals: build_hetero_split_proposals(profile, opts),
            packed_batch_graphs: build_sim_packed_batch_graphs(
                fidelity.wide_packed_prefill,
                fidelity.full_4k_packed_prefill,
            ),
            host_kv: SimHostKvTier::new(host_kv_pages_cap),
            host_kv_slot_meta: HashMap::new(),
            sim_kv_exhaustions: 0,
        })
    }

    /// Reconcile `self.host_kv_slot_meta` against `self.serving.cached`:
    /// any previously-tracked GPU slot that disappeared was evicted and is
    /// parked in `self.host_kv` using its cached prefix hash (zero token clones),
    /// and any newly stored GPU slot is hashed once and registered.
    fn sync_host_kv_evictions(&mut self) {
        if !self.host_kv.enabled() {
            return;
        }
        let page = self.serving.page_tokens.max(1);
        let live_slots: std::collections::HashSet<i64> =
            self.serving.cached.iter().map(|e| e.slot).collect();
        let mut evicted: Vec<((u64, u64), usize, usize)> = Vec::new();
        self.host_kv_slot_meta.retain(|slot, meta| {
            if live_slots.contains(slot) {
                true
            } else {
                evicted.push(*meta);
                false
            }
        });
        for (hash, aligned, pages) in evicted {
            self.host_kv.park_hashed(hash, aligned, pages);
        }
        for e in &self.serving.cached {
            let aligned = (e.key.prefix.tokens.len() / page) * page;
            if aligned == 0 {
                continue;
            }
            let pages = e
                .lease
                .as_ref()
                .map_or(aligned / page, ember_core::PageLease::len);
            let needs_update = match self.host_kv_slot_meta.get(&e.slot) {
                Some(&(_, prev_aligned, prev_pages)) => {
                    prev_aligned != aligned || prev_pages != pages
                }
                None => true,
            };
            if needs_update {
                let hash = hash_prefix_tokens(&e.key.prefix.tokens[..aligned]);
                self.host_kv_slot_meta
                    .insert(e.slot, (hash, aligned, pages));
            }
        }
    }

    /// Evict idle GPU prefixes to satisfy `want` free pages, parking any evicted
    /// checkpoints into `self.host_kv` when `--host-kv-gib > 0`.
    fn evict_idle_prefixes_with_host_park(&mut self, want: usize) {
        self.serving.evict_idle_prefixes_until(want);
        self.sync_host_kv_evictions();
    }

    pub(crate) fn set_virtual_time_us(&mut self, now_us: u64) {
        self.serving.cache_now_override = Some((now_us / 1_000).max(1));
    }

    pub(crate) fn free_kv_pages(&self) -> usize {
        self.serving
            .kv_pool
            .as_ref()
            .map_or(self.kv_capacity_pages, ember_core::PagePool::free_pages)
    }

    /// Ancestor-aware idle prefix KV pages that `evict_idle_prefixes_until` can
    /// reclaim immediately without displacing any `in_use` entry or any ancestor
    /// pinned along a reader or continuation anchor's parent chain.
    pub(crate) fn reclaimable_idle_prefix_pages(&self) -> usize {
        let pins = self
            .serving
            .continuations
            .snapshot_pinned_anchors(self.serving.cache_now_ms());
        crate::serve::cache::idle_cached_reclaimable_pages_with_pinned_anchors(
            &self.serving.cached,
            pins.as_deref(),
        )
    }

    /// Live KV pool capacity (`PagePool::capacity()`), falling back to the boot-time
    /// `kv_capacity_pages` seed only when running without a backing `PagePool`.
    /// Matches production `dp_ep_wave.rs` so `kv_free_pages` and `kv_capacity_pages`
    /// always share one denominator and `free_kv_pct` cannot exceed `100%`.
    pub(crate) fn live_kv_capacity_pages(&self) -> usize {
        self.serving
            .kv_pool
            .as_ref()
            .map_or(self.kv_capacity_pages, ember_core::PagePool::capacity)
    }

    /// Free + reclaimable KV pages (ancestor-aware idle unpinned prefix leases +
    /// follower peer blocks), matching the headroom `evict_idle_prefixes_until`
    /// can reclaim before leasing a new request (`rank_group::init_dp_ep_router`
    /// and `#2189` / `#2199` KV headroom publication), capped at live
    /// `PagePool::capacity()` just like production `dp_ep_wave.rs`.
    pub(crate) fn reclaimable_kv_pages(&self) -> usize {
        let idle_prefix = self.reclaimable_idle_prefix_pages();
        let peer = self.serving.peer_block_cache.reclaimable_pages();
        let cap = self.live_kv_capacity_pages();
        self.free_kv_pages()
            .saturating_add(idle_prefix)
            .saturating_add(peer)
            .min(cap)
    }

    fn free_slot(&self) -> Option<usize> {
        (0..self.max_batch).find(|&s| !self.lanes.iter().any(|l| l.slot == s))
    }

    /// Compute Ember's exact `cold_shared_head_key` using `Serving`'s real
    /// cache lookup (without mutating cache state).
    fn compute_cold_shared_head_key(
        &self,
        trace: &PreparedTrace,
        turn_index: usize,
        pioneer_enabled: bool,
    ) -> Option<SharedHeadKey> {
        if !pioneer_enabled {
            return None;
        }
        // Temporarily respect `dp_ep_cold_pioneer_enabled()` except when
        // `--no-reply-backoff` set `deterministic = true` only for backoff ablation.
        let turn = &trace.turns[turn_index];
        if !turn.effective_shared_head || turn.effective_session_boundary == 0 {
            return None;
        }
        let page = self.serving.page_tokens.max(1);
        let aligned = turn.effective_session_boundary / page * page;
        if aligned < page || aligned > turn.prompt_tokens {
            return None;
        }
        // Run the exact residency check from `Serving::cold_shared_head_key`.
        let head = &trace.full_tokens[..aligned];
        let last = head[aligned - 1];
        let render = prefix_render(false, &self.serving.render);
        let resident = self.serving.cached.iter().any(|entry| {
            !entry.poisoned
                && entry.lease.is_some()
                && entry.arm == StateArm::Speculative
                && entry.key.prefix.render == render
                && entry.key.span() >= aligned
                && entry.key.prefix.tokens.get(aligned - 1) == Some(&last)
                && entry.key.prefix.tokens.starts_with(head)
        });
        if resident {
            return None;
        }
        // Also check production `dp_ep_cold_pioneer_enabled()` preconditions
        // (ignoring `self.deterministic` if only reply backoff was ablated).
        if !(self.serving.prefix_cache
            && self.serving.session_cache
            && self.serving.kv_pool.is_some()
            && self.serving.can_keep_cut_checkpoint()
            && self.serving.prefix_restore_graph_declared()
            && self
                .serving
                .prefix_boot
                .as_ref()
                .is_some_and(|boot| boot.unknown_reason().is_none()))
        {
            return None;
        }
        Some(SharedHeadKey {
            boundary: aligned,
            digest: crate::serve::lanes::digest_shared_head_tokens(head),
            arm: StateArm::Speculative,
            reasoning_expected: false,
        })
    }

    /// Admit deferred joins into free physical slots on this rank, executing
    /// `#2137` cold shared-head pioneer gating and Ember's real prefix-cache
    /// admission, overflow restore, host-DRAM KV-page restore (`--host-kv-gib`),
    /// and KV-pool leasing.
    ///
    /// Returns `(admitted_count, host_restores_delta, host_demotions_delta, host_kv_pages_restored_delta)`.
    pub(crate) fn admit_deferred(
        &mut self,
        traces: &[PreparedTrace],
        now_us: u64,
        opts: &SimPolicyOpts,
    ) -> (usize, u64, u64, usize) {
        self.set_virtual_time_us(now_us);
        let host_restores_before = self
            .serving
            .overflow
            .as_ref()
            .map_or(0, |o| o.host_restores);
        let host_demotions_before = self
            .serving
            .overflow
            .as_ref()
            .map_or(0, |o| o.host_demotions);
        let host_kv_pages_before = self.host_kv.pages_restored;

        let mut admitted = 0usize;
        let mut remaining = self.deferred_joins.len();
        let mut active_pioneers: Vec<SharedHeadKey> = self
            .lanes
            .iter()
            .filter_map(SimLane::active_pioneer_key)
            .collect();

        while remaining > 0 {
            remaining -= 1;
            let Some(slot) = self.free_slot() else {
                break;
            };
            let Some(mut item) = self.deferred_joins.pop_front() else {
                break;
            };
            if item
                .head_key
                .is_some_and(|key| active_pioneers.contains(&key))
            {
                self.deferred_joins.push_back(item);
                continue;
            }
            let trace = &traces[item.trace_idx];
            let turn = &trace.turns[item.turn_index];
            let head_key =
                self.compute_cold_shared_head_key(trace, item.turn_index, opts.pioneer_gating);
            if head_key.is_some_and(|key| active_pioneers.contains(&key)) {
                item.head_key = head_key;
                self.deferred_joins.push_back(item);
                continue;
            }

            let ids = &trace.full_tokens[..turn.prompt_tokens];
            let budget = turn.max_tokens.min(u32::MAX as usize) as u32;
            let ownership = PrefixOwnership::Batch {
                lane: slot,
                max_batch: self.max_batch,
                page_rebinding_measured: true,
            };

            let admission = match self.serving.prefix_admit_with_cohort_arm(
                PrefixRoute::ChatCompletions,
                &[],
                slot,
                ids,
                budget,
                true,
                false,
                &[],
                false,
                ownership,
                0,
                true,
                true, // speculative checkpoint arm
            ) {
                Ok(adm) => {
                    self.sync_host_kv_evictions();
                    adm
                }
                Err(_) => {
                    self.sync_host_kv_evictions();
                    // Snapshot ring temporarily saturated; re-queue for next boundary.
                    self.deferred_joins.push_back(item);
                    break;
                }
            };

            let mut resume = admission.resume;
            let prefix_ticket = admission.ticket;
            let restored_pages = resume.prefix_len / self.serving.page_tokens.max(1);

            // Production KV-pool admission (`serve/admit.rs:588-626`): evict idle
            // peer blocks and prefixes if free pages < want, then lease.
            let want = kv_boot::pooled_admission_pages(
                self.serving.page_tokens,
                ids.len(),
                budget.max(1),
                restored_pages,
                true,
            );
            if self.free_kv_pages() < want {
                self.evict_idle_prefixes_with_host_park(want);
            }
            let pool_admission = match self.serving.kv_pool.as_ref().and_then(|pool| {
                kv_boot::kv_pool_lease_growable_request_for(
                    pool,
                    self.serving.page_tokens,
                    ids.len(),
                    budget.max(1),
                    restored_pages,
                )
                .ok()
            }) {
                Some(adm) => adm,
                None => {
                    self.sim_kv_exhaustions += 1;
                    self.serving.prefix_abandon(
                        prefix_ticket,
                        resume.prefix_slot,
                        resume.snapshot_slot,
                    );
                    self.deferred_joins.push_back(item);
                    break;
                }
            };

            let (pages, pool_lease) = match self.serving.compose_pool_pages(&resume, pool_admission)
            {
                Ok((p, l)) => (p, Some(l)),
                Err(_) => {
                    self.serving.prefix_abandon(
                        prefix_ticket,
                        resume.prefix_slot,
                        resume.snapshot_slot,
                    );
                    self.deferred_joins.push_back(item);
                    break;
                }
            };

            // Stage overflow restore into the turn's destination row using a copy
            // of `resume` (`serve/contract.rs:135`), keeping `resume.prefix_slot`
            // on the virtual overflow id so exact-resume releases the unused hot
            // `snapshot_slot` and finish releases the real reader pin!
            let mut staged = resume;
            let transfers = match self.serving.stage_overflow_transfers(&mut staged) {
                Ok(t) => t,
                Err(_) => {
                    self.serving.prefix_abandon(
                        prefix_ticket,
                        resume.prefix_slot,
                        resume.snapshot_slot,
                    );
                    self.deferred_joins.push_back(item);
                    break;
                }
            };
            if let Some((vsrc, xfer)) = transfers.restore {
                let _ = self.serving.enqueue_virtual_overflow_restore(vsrc, xfer);
            }
            if staged.prefix_len == 0 && resume.prefix_len > 0 {
                resume.prefix_len = 0;
            }

            let exact_end_ok = self.serving.keeps_exact_end(
                turn.exact_end_ok,
                turn.effective_shared_head,
                turn.effective_session_boundary,
                resume.prefix_len,
            );
            let cold_reply_head = turn.exact_end_ok && !exact_end_ok;

            let pioneer_full_chunk = head_key.is_some()
                && self.lanes.is_empty()
                && head_key.is_some_and(|k| resume.prefix_len < k.boundary);
            let prefill_chunk_cap = if pioneer_full_chunk {
                opts.prefill_chunk
            } else {
                opts.admission_prefill_chunk
            };
            let shared_head_pioneer = head_key.filter(|k| resume.prefix_len < k.boundary);
            if let Some(key) = shared_head_pioneer {
                if !active_pioneers.contains(&key) {
                    active_pioneers.push(key);
                }
            }

            let mut cached_len = resume.prefix_len;
            let mut host_kv_restored = false;
            if self.host_kv.enabled() && cached_len < turn.prompt_tokens {
                if let Some(hit_len) =
                    self.host_kv
                        .lookup_longest(ids, self.serving.page_tokens, cached_len)
                {
                    cached_len = hit_len.min(turn.prompt_tokens);
                    host_kv_restored = true;
                }
            }
            self.lanes.push(SimLane {
                client_lane: item.client_lane,
                trace_idx: item.trace_idx,
                turn_index: item.turn_index,
                is_opening_turn: item.is_opening_turn,
                cold_churn: item.cold_churn,
                slot,
                prompt_len: turn.prompt_tokens,
                cached_len,
                prefill_done: cached_len,
                prefill_chunk_cap,
                exact_end_ok,
                cold_reply_head,
                session_boundary: turn.effective_session_boundary,
                shared_head_pioneer,
                resume,
                prefix_ticket,
                early_prefix_published: false,
                early_prefix_slot: None,
                stored_prefix: false,
                cache_boundary: cached_len,
                pages,
                pool_lease,
                target_output_tokens: turn.output_tokens,
                emitted_tokens: 0,
                window_output_tokens: 0,
                started_us: item.arrived_us,
                first_output_us: None,
                last_token_us: None,
                has_tools: trace.has_tools,
                decode_ready: false,
                resume_done: false,
                mirrored_pages: 0,
                prefill_wait_waves: 0,
                host_kv_restored,
            });
            admitted += 1;
        }

        let host_restores_delta = self
            .serving
            .overflow
            .as_ref()
            .map_or(0, |o| o.host_restores)
            .saturating_sub(host_restores_before);
        let host_demotions_delta = self
            .serving
            .overflow
            .as_ref()
            .map_or(0, |o| o.host_demotions)
            .saturating_sub(host_demotions_before);
        let host_kv_pages_delta = self
            .host_kv
            .pages_restored
            .saturating_sub(host_kv_pages_before) as usize;
        (
            admitted,
            host_restores_delta,
            host_demotions_delta,
            host_kv_pages_delta,
        )
    }

    /// Execute rank-local exact-hit `resume` launches (`cached_len == prompt_len`)
    /// so fully cached turns release their unused hot snapshot row immediately
    /// (matching `serve/publication.rs:731`) and become decode-ready.
    ///
    /// Returns the number of exact-hit turns resumed (0 or >=1 batched into one launch).
    pub(crate) fn run_local_exact_resumes(
        &mut self,
        traces: &[PreparedTrace],
        now_us: u64,
    ) -> usize {
        self.set_virtual_time_us(now_us);
        let mut resumed = 0usize;
        for idx in 0..self.lanes.len() {
            if self.lanes[idx].decode_ready || self.lanes[idx].remaining_prefill() > 0 {
                continue;
            }
            if self.lanes[idx].host_kv_restored && !self.lanes[idx].early_prefix_published {
                self.publish_lane_prefix_checkpoint(idx, traces, false);
            }
            let lane = &mut self.lanes[idx];
            // Exact full-prompt hit: release unused hot snapshot row immediately,
            // keeping `prefix_slot` pinned as a shared reader until decode finishes.
            if !lane.early_prefix_published
                && lane.resume.prefix_len > 0
                && lane.resume.prefix_len == lane.prompt_len
                && lane.resume.prefix_slot != lane.resume.snapshot_slot
                && self
                    .serving
                    .reserved_snapshots
                    .contains(&lane.resume.snapshot_slot)
            {
                lane.early_prefix_published = true;
                self.serving.prefix_finish_hit(
                    lane.prefix_ticket.take(),
                    lane.resume.prefix_len,
                    lane.resume.prefix_slot,
                    lane.resume.snapshot_slot,
                );
                if let Some(entry) = self
                    .serving
                    .cached
                    .iter_mut()
                    .find(|e| e.slot == lane.resume.prefix_slot)
                {
                    entry.claim_reader();
                    lane.early_prefix_slot = Some(lane.resume.prefix_slot);
                }
            }
            lane.resume_done = true;
            lane.decode_ready = true;
            lane.emitted_tokens = lane.emitted_tokens.max(1);
            if lane.first_output_us.is_none() {
                lane.first_output_us = Some(now_us);
                lane.last_token_us = Some(now_us);
            }
            resumed += 1;
        }
        resumed
    }

    /// Effective per-chunk prefill cap for `lane`, modeling `#2182` dual-cap
    /// adaptive `EncoderOnly` `prefill4096` under churn backlog while keeping
    /// terminal chunks (`FullMainOnly`) capped at `admission_prefill_chunk`.
    fn effective_lane_chunk_cap(
        &self,
        lane: &SimLane,
        opts: &SimPolicyOpts,
        fidelity: &SimFidelityOpts,
        active_decode: usize,
        active_prefill: usize,
    ) -> usize {
        if !fidelity.encoder_prefill4096 {
            return lane.prefill_chunk_cap;
        }
        let rem = lane.remaining_prefill();
        let is_non_terminal = rem > opts.admission_prefill_chunk;
        let allow_encoder_4096 = active_decode == 0 || active_prefill >= 2;
        if is_non_terminal && allow_encoder_4096 {
            opts.prefill_chunk
        } else {
            lane.prefill_chunk_cap.min(opts.admission_prefill_chunk)
        }
    }

    /// Build a production `DpEpRankStepReport` for `crate::rank_group::decide_dp_ep_step`,
    /// preserving the exact legacy pre-`#2179` path when `fidelity.any_prefill_fidelity()`
    /// is false and modeling `#2179` (`HeteroSplit`), `#2180` (SRPT + wait tracking),
    /// `#2182` (`EncoderOnly` `prefill4096`), and `#2187` / `recipes#159` packed
    /// cohorting when enabled.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_step_report(
        &self,
        generation: u64,
        world_step: u64,
        profile: &HardwareProfile,
        opts: &SimPolicyOpts,
        fidelity: &SimFidelityOpts,
        masked_prefill_streak: usize,
        prefill_streak: usize,
        prefill_waited: usize,
        prefill_epoch_step: u64,
        prefill_bypassed: usize,
        graph_durations: Option<&Arc<Mutex<DpEpGraphDurationTracker>>>,
    ) -> DpEpRankStepReport {
        self.build_step_report_with_cp_relay(
            generation,
            world_step,
            profile,
            opts,
            fidelity,
            masked_prefill_streak,
            prefill_streak,
            prefill_waited,
            prefill_epoch_step,
            prefill_bypassed,
            graph_durations,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_step_report_with_cp_relay(
        &self,
        generation: u64,
        world_step: u64,
        profile: &HardwareProfile,
        opts: &SimPolicyOpts,
        fidelity: &SimFidelityOpts,
        masked_prefill_streak: usize,
        prefill_streak: usize,
        prefill_waited: usize,
        prefill_epoch_step: u64,
        prefill_bypassed: usize,
        graph_durations: Option<&Arc<Mutex<DpEpGraphDurationTracker>>>,
        cp_relay: Option<&crate::rank_group::cp_prefill::CpWorldRelay>,
    ) -> DpEpRankStepReport {
        if !fidelity.any_prefill_fidelity() {
            let mut report = self.build_step_report_legacy(
                generation,
                world_step,
                profile,
                opts,
                fidelity,
                masked_prefill_streak,
                prefill_streak,
                prefill_waited,
            );
            if fidelity.kv_headroom_gating {
                report.kv_capacity_pages = self.live_kv_capacity_pages();
                report.kv_free_pages = self.reclaimable_kv_pages();
            }
            return report;
        }

        let spec_lanes = self.lanes.iter().filter(|l| l.decode_ready).count();
        let active_prefill = self
            .lanes
            .iter()
            .filter(|l| !l.decode_ready && l.remaining_prefill() > 0)
            .count();

        // Collect pending prefill lanes ordered by `#2180` SRPT (starved first,
        // then shortest remaining prefill, then oldest arrival) when enabled.
        let mut pending: Vec<usize> = self
            .lanes
            .iter()
            .enumerate()
            .filter(|(_, l)| !l.decode_ready && l.remaining_prefill() > 0)
            .map(|(i, _)| i)
            .collect();
        if fidelity.prefill_srpt {
            const STARVE_WAVES: u32 = 4;
            pending.sort_by_key(|&i| {
                let l = &self.lanes[i];
                let starved = l.prefill_wait_waves >= STARVE_WAVES;
                (!starved, l.remaining_prefill(), l.started_us)
            });
        }

        let mut prefill_candidates: Vec<DpEpPrefillCandidate> = Vec::new();
        let mut prefill_candidate_wait: Vec<u32> = Vec::new();
        let coexec_max = if fidelity.dp_ep_coexec_prefill && opts.ep_hetero_recv_tokens >= 512 {
            opts.ep_hetero_recv_tokens.min(opts.prefill_chunk).min(4096)
        } else {
            0
        };
        let mut coexec_prefill_candidates: Vec<DpEpPrefillCandidate> = Vec::new();
        let mut coexec_prefill_candidate_waits: Vec<u32> = Vec::new();
        let mut coexec_prefill_candidate_kv_contexts: Vec<usize> = Vec::new();
        let mut cp4_prefill_candidates: Vec<DpEpPrefillCandidate> = Vec::new();
        let mut cp2_prefill_candidates: Vec<DpEpPrefillCandidate> = Vec::new();
        for &idx in &pending {
            let lane = &self.lanes[idx];
            let rem = lane.remaining_prefill();
            let cap_limit =
                self.effective_lane_chunk_cap(lane, opts, fidelity, spec_lanes, active_prefill);
            let chunk = rem.min(cap_limit);
            let is_terminal = chunk == rem;
            let cap = next_prefill_bucket(chunk);
            let graph = if is_terminal && cap >= 256 {
                format!("terminal_prefill{cap}")
            } else {
                format!("prefill{cap}")
            };
            if let Some(pos) = prefill_candidates.iter().position(|c| c.graph == graph) {
                prefill_candidate_wait[pos] =
                    prefill_candidate_wait[pos].max(lane.prefill_wait_waves);
            } else {
                prefill_candidates.push(DpEpPrefillCandidate {
                    graph,
                    capacity: cap,
                    tokens: chunk,
                    complete: is_terminal,
                    native: true,
                });
                prefill_candidate_wait.push(lane.prefill_wait_waves);
            }
            if !is_terminal && coexec_max > 0 && rem > 1 {
                for &coexec_cap in &[512usize, 1_024, 2_048, 4_096] {
                    if coexec_cap > coexec_max || coexec_cap >= rem {
                        continue;
                    }
                    let cgraph = format!("coexec_prefill{coexec_cap}");
                    let kv_ctx = lane.prefill_done.saturating_add(coexec_cap);
                    if let Some(pos) = coexec_prefill_candidates
                        .iter()
                        .position(|c| c.graph == cgraph)
                    {
                        coexec_prefill_candidate_waits[pos] =
                            coexec_prefill_candidate_waits[pos].max(lane.prefill_wait_waves);
                        coexec_prefill_candidate_kv_contexts[pos] =
                            coexec_prefill_candidate_kv_contexts[pos].max(kv_ctx);
                    } else {
                        coexec_prefill_candidates.push(DpEpPrefillCandidate {
                            graph: cgraph,
                            capacity: coexec_cap,
                            tokens: coexec_cap,
                            complete: true,
                            native: true,
                        });
                        coexec_prefill_candidate_waits.push(lane.prefill_wait_waves);
                        coexec_prefill_candidate_kv_contexts.push(kv_ctx);
                    }
                }
            }
            if fidelity.dp_ep_cp_prefill && rem > 4_096 {
                for &(cp_group, caps) in &[
                    (4usize, &[16_384usize, 8_192, 4_096][..]),
                    (2usize, &[8_192usize, 4_096][..]),
                ] {
                    if let Some(relay) = cp_relay {
                        if !relay.can_run_cp_chunk(
                            self.rank,
                            sim_cp_lane_uid(lane),
                            lane.resume.generation,
                            lane.prefill_done,
                            cp_group,
                        ) {
                            continue;
                        }
                    }
                    for &cp_cap in caps {
                        if cp_cap >= rem {
                            continue;
                        }
                        let cgraph = format!("cp{cp_group}_prefill{cp_cap}");
                        let list = if cp_group == 4 {
                            &mut cp4_prefill_candidates
                        } else {
                            &mut cp2_prefill_candidates
                        };
                        if !list.iter().any(|c| c.graph == cgraph) {
                            list.push(DpEpPrefillCandidate {
                                graph: cgraph,
                                capacity: cp_cap,
                                tokens: cp_cap,
                                complete: false,
                                native: true,
                            });
                        }
                    }
                }
            }
        }

        // Plan packed prefill cohorts through Ember's real
        // `prefill_batch::plan_cohort_wave` using Export 1f `w<=128`,
        // `--wide-packed-prefill` (`recipes#159` `w<=256/512/1024`), or
        // `--full-4k-packed-prefill` (`recipes#181` `b2/4/8 p4096` terminal +
        // `packed-prefill-b*` `EncoderOnly` twins).
        let max_packed_w = self
            .packed_batch_graphs
            .iter()
            .map(|g| g.max_query_tokens as usize)
            .max()
            .unwrap_or(128);
        let terminal_items: Vec<(usize, CohortTurnItem)> = pending
            .iter()
            .filter_map(|&idx| {
                let lane = &self.lanes[idx];
                let rem = lane.remaining_prefill();
                let (chunk, is_terminal) = if fidelity.full_4k_packed_prefill {
                    let cap_limit = self.effective_lane_chunk_cap(
                        lane,
                        opts,
                        fidelity,
                        spec_lanes,
                        active_prefill,
                    );
                    let chunk = rem.min(cap_limit);
                    (chunk, chunk == rem)
                } else {
                    (rem, true)
                };
                if chunk == 0 || chunk > max_packed_w {
                    return None;
                }
                Some((
                    idx,
                    CohortTurnItem {
                        slot: lane.slot as i64,
                        tokens: chunk,
                        sample: is_terminal,
                        is_mtp: true,
                        eligible: true,
                        settings_group: 0,
                    },
                ))
            })
            .collect();

        let cohort_items: Vec<CohortTurnItem> = terminal_items.iter().map(|(_, it)| *it).collect();
        let mut packed_prefill: Option<DpEpPackedPrefill> = None;
        let mut packed_prefill_max_wait: u32 = 0;
        let mut packed_prefill_candidates: Vec<DpEpPrefillCandidate> = Vec::new();
        if cohort_items.len() >= 2 {
            // Apply `#2187` seed-locked width-tier ordering when multi-width graphs
            // are present so `plan_cohort_wave` packs same-tier peers cleanly.
            let ordered_items: Vec<(usize, CohortTurnItem)> = if fidelity.wide_packed_prefill {
                self.order_packed_items_by_width_tier(&terminal_items)
            } else {
                terminal_items.clone()
            };
            let ordered_cohort: Vec<CohortTurnItem> =
                ordered_items.iter().map(|(_, it)| *it).collect();
            let steps = plan_cohort_wave(
                PrefillBatch::Auto,
                &self.packed_batch_graphs,
                &ordered_cohort,
                false,
            );
            if let Some(CohortStep::Packed {
                graph,
                batch_capacity,
                token_capacity,
                turn_indices,
                ..
            }) = steps
                .into_iter()
                .find(|s| matches!(s, CohortStep::Packed { .. }))
            {
                let packed_toks: usize = turn_indices
                    .iter()
                    .map(|&ti| ordered_cohort[ti].tokens)
                    .sum();
                packed_prefill_max_wait = turn_indices
                    .iter()
                    .map(|&ti| self.lanes[ordered_items[ti].0].prefill_wait_waves)
                    .max()
                    .unwrap_or(0);
                let complete = crate::prefill_policy::is_terminal_prefill(&graph);
                packed_prefill = Some(DpEpPackedPrefill {
                    graph: graph.clone(),
                    batch: batch_capacity,
                    capacity: token_capacity,
                    tokens: packed_toks.min(token_capacity as usize),
                });
                packed_prefill_candidates.push(DpEpPrefillCandidate {
                    graph,
                    capacity: token_capacity as usize,
                    tokens: packed_toks.min(token_capacity as usize),
                    complete,
                    native: true,
                });
            }
        }
        // Offer piggyback packed candidates for sibling ranks when >=1 packable lane fits.
        if packed_prefill_candidates.is_empty() && !terminal_items.is_empty() {
            let lead = terminal_items[0].1;
            let lead_toks = lead.tokens;
            for bg in &self.packed_batch_graphs {
                if lead_toks <= bg.max_query_tokens as usize && lead_toks <= bg.tokens as usize {
                    if let Some(launch) = bg.launch_name(lead.sample) {
                        packed_prefill_candidates.push(DpEpPrefillCandidate {
                            graph: launch.to_string(),
                            capacity: bg.tokens as usize,
                            tokens: lead_toks,
                            complete: lead.sample,
                            native: true,
                        });
                    }
                }
            }
        }

        let native_masked_spec = self.lanes.iter().any(|l| l.decode_ready && l.has_tools);
        let want_split = opts.split_drafts > 0 && (opts.split_spec || native_masked_spec);
        let (spec_batch, spec_graph, spec_width_one_graph, spec_packed, split_tokens) =
            if spec_lanes > 0 {
                let batch = profile.cover_wide_batch(spec_lanes, opts.max_batch);
                let verify_drafts = fidelity.effective_verify_drafts(opts.split_drafts);
                let packed_drafts =
                    fidelity.effective_packed_drafts_for_batch(opts.split_drafts, batch);
                let packeds =
                    profile.wide_verify_packeds_for(batch, opts.spec_token_capacity, packed_drafts);
                let max_p = *packeds.last().unwrap_or(&opts.spec_token_capacity);
                let width = verify_drafts + 1;
                let packed_width = packed_drafts + 1;
                let drafts = opts.split_drafts;
                let graph = if want_split {
                    format!("packed-verify{batch}x{width}-drafts{drafts}-tokens{max_p}")
                } else {
                    format!("speculative{batch}x1")
                };
                let split_tok = self
                    .lanes
                    .iter()
                    .filter(|l| l.decode_ready)
                    .map(|l| l.remaining_output().clamp(1, packed_width))
                    .sum::<usize>()
                    .min(max_p);
                (
                    batch,
                    Some(graph),
                    Some(format!("speculative{batch}x1")),
                    if want_split { max_p } else { batch },
                    if want_split { split_tok } else { 0 },
                )
            } else {
                (0, None, None, 0, 0)
            };

        let split_submitted_lanes = if want_split { spec_lanes } else { 0 };
        let split_first_draft_floor = if want_split {
            self.lanes
                .iter()
                .filter(|l| l.decode_ready)
                .map(|l| 1 + usize::from(l.remaining_output() > 1))
                .sum()
        } else {
            0
        };

        let mut report = DpEpRankStepReport::default();
        report.generation = generation;
        report.world_step = world_step;
        report.prefill_candidates = prefill_candidates;
        report.prefill_candidate_waits = if fidelity.prefill_srpt {
            prefill_candidate_wait
        } else {
            Vec::new()
        };
        report.packed_prefill = packed_prefill;
        report.packed_prefill_max_wait = if fidelity.prefill_srpt {
            packed_prefill_max_wait
        } else {
            0
        };
        report.packed_prefill_candidates = packed_prefill_candidates;
        report.spec_lanes = spec_lanes;
        report.spec_graph = spec_graph;
        report.spec_batch = spec_batch;
        let split_width = fidelity.effective_verify_drafts(opts.split_drafts) + 1;
        report.spec_width = if want_split { split_width } else { 1 };
        report.spec_packed = spec_packed;
        report.split_tokens = split_tokens;
        report.split_submitted_lanes = split_submitted_lanes;
        report.split_first_draft_floor = split_first_draft_floor;
        report.split_bounds_shape =
            (spec_lanes > 0 && want_split).then_some((split_width, spec_batch));
        report.max_split_tokens = opts.spec_token_capacity;
        report.masked_verifiers =
            (spec_lanes > 0 && want_split).then(|| Arc::clone(&self.masked_verifiers));
        if fidelity.hetero_split && spec_lanes > 0 && want_split {
            report.hetero_split_verifiers = Some(Arc::clone(&self.masked_verifiers));
            report.hetero_split_proposals = Some(Arc::clone(&self.hetero_split_proposals));
        }
        report.native_masked_spec = native_masked_spec;
        report.spec_width_one_graph = spec_width_one_graph;
        report.width_one_masked_ok = true;
        report.spec_adaptive = true;
        report.spec_split_midpoint = want_split;
        report.zero_live_full_main_graph = Some(Arc::from("speculative1x1"));
        report.zero_live_encoder_graph = Some(Arc::from("prefill128"));
        if fidelity.ep_prefill_tbo_min_tokens > 0 {
            report.zero_live_full_main_two_strip_graph = Some(Arc::from("terminal_prefill1024"));
            report.zero_live_encoder_two_strip_graph = Some(Arc::from("prefill1024"));
        }
        report.continuous = true;
        report.prefill_streak = prefill_streak;
        report.masked_prefill_streak = masked_prefill_streak;
        report.prefill_waited = prefill_waited;
        report.prefill_epoch_step = prefill_epoch_step;
        report.prefill_bypassed = prefill_bypassed;
        report.deferred_joins = self.deferred_joins.len();
        report.ep_hetero_recv_tokens = opts.ep_hetero_recv_tokens;
        report.ep_max_local_tokens = fidelity.ep_max_local_tokens;
        report.ep_tbo_hetero_recv_tokens = fidelity.ep_tbo_hetero_recv_tokens;
        report.ep_prefill_tbo_min_tokens = fidelity.ep_prefill_tbo_min_tokens;
        report.ep_coexec_prefill_max_tokens = coexec_max;
        report.coexec_prefill_candidates = coexec_prefill_candidates;
        report.coexec_prefill_candidate_waits = if fidelity.prefill_srpt {
            coexec_prefill_candidate_waits
        } else {
            Vec::new()
        };
        report.coexec_prefill_candidate_kv_contexts = coexec_prefill_candidate_kv_contexts;
        if fidelity.dp_ep_cp_prefill {
            report.cp_prefill_enabled = true;
            report.cp_prefill_max_tokens = 16_384;
            report.cp_group_sizes_mask = ember_core::CP_GROUP_BIT_2 | ember_core::CP_GROUP_BIT_4;
            report.cp_prefill_zigzag = true;
            report.cp4_prefill_candidates = cp4_prefill_candidates;
            report.cp2_prefill_candidates = cp2_prefill_candidates;
        }
        if fidelity.kv_headroom_gating {
            report.kv_capacity_pages = self.live_kv_capacity_pages();
            report.kv_free_pages = self.reclaimable_kv_pages();
        }
        if let Some(tracker) = graph_durations {
            report.dp_ep_graph_durations = Some(Arc::clone(tracker));
        }
        report
    }

    /// `#2187` seed-locked width-tier ordering for multi-width packed catalogs:
    /// keep `items[0]` (the oldest / highest-priority seed) first, pack same
    /// tightest-width-tier peers next, then smaller tiers descending, then
    /// larger tiers ascending.
    fn order_packed_items_by_width_tier(
        &self,
        items: &[(usize, CohortTurnItem)],
    ) -> Vec<(usize, CohortTurnItem)> {
        if items.len() <= 2 {
            return items.to_vec();
        }
        let tier_of = |toks: usize| -> u64 {
            self.packed_batch_graphs
                .iter()
                .filter(|g| toks as u64 <= g.max_query_tokens && toks as u64 <= g.tokens)
                .map(|g| g.max_query_tokens)
                .min()
                .unwrap_or(u64::MAX)
        };
        let seed_tier = tier_of(items[0].1.tokens);
        let mut same = Vec::with_capacity(items.len());
        let mut smaller = Vec::new();
        let mut larger = Vec::new();
        same.push(items[0]);
        for &entry in &items[1..] {
            let t = tier_of(entry.1.tokens);
            if t == seed_tier {
                same.push(entry);
            } else if t < seed_tier {
                smaller.push((t, entry));
            } else {
                larger.push((t, entry));
            }
        }
        smaller.sort_by(|a, b| b.0.cmp(&a.0));
        larger.sort_by_key(|a| a.0);
        same.extend(smaller.into_iter().map(|(_, e)| e));
        same.extend(larger.into_iter().map(|(_, e)| e));
        same
    }

    /// Legacy pre-`#2179` step report builder preserved for bit-exact golden tests.
    #[allow(clippy::too_many_arguments)]
    fn build_step_report_legacy(
        &self,
        generation: u64,
        world_step: u64,
        profile: &HardwareProfile,
        opts: &SimPolicyOpts,
        fidelity: &SimFidelityOpts,
        masked_prefill_streak: usize,
        prefill_streak: usize,
        prefill_waited: usize,
    ) -> DpEpRankStepReport {
        let mut prefill_candidates = Vec::new();
        let mut packable_lanes = 0usize;
        let mut packable_tokens = 0usize;
        let mut max_chunk_tokens = 0usize;

        for lane in &self.lanes {
            if lane.decode_ready {
                continue;
            }
            let rem = lane.remaining_prefill();
            if rem == 0 {
                continue;
            }
            let chunk = rem.min(lane.prefill_chunk_cap);
            let is_terminal = chunk == rem;
            let cap = next_prefill_bucket(chunk);
            let graph = if is_terminal && cap >= 256 {
                format!("terminal_prefill{cap}")
            } else {
                format!("prefill{cap}")
            };
            if !prefill_candidates
                .iter()
                .any(|c: &DpEpPrefillCandidate| c.graph == graph)
            {
                prefill_candidates.push(DpEpPrefillCandidate {
                    graph,
                    capacity: cap,
                    tokens: chunk,
                    complete: is_terminal,
                    native: true,
                });
            }
            if packable_lanes < 32 && packable_tokens + chunk <= opts.prefill_chunk {
                packable_lanes += 1;
                packable_tokens += chunk;
            }
            max_chunk_tokens = max_chunk_tokens.max(chunk);
        }

        let packed_prefill = if packable_lanes >= 2 {
            let bucket_toks = next_packed_bucket(packable_tokens);
            let bucket_b = next_packed_batch(packable_lanes, bucket_toks);
            let graph = format!("terminal_packed_prefill{bucket_b}x{bucket_toks}");
            Some(DpEpPackedPrefill {
                graph,
                batch: bucket_b as u64,
                capacity: bucket_toks as u64,
                tokens: packable_tokens.min(bucket_toks),
            })
        } else {
            None
        };

        let mut packed_prefill_candidates = Vec::new();
        if let Some(ref p) = packed_prefill {
            packed_prefill_candidates.push(DpEpPrefillCandidate {
                graph: p.graph.clone(),
                capacity: p.tokens,
                tokens: p.tokens,
                complete: true,
                native: true,
            });
        } else if packable_lanes == 1 && max_chunk_tokens > 0 {
            for &(b, t) in &[
                (4, 512),
                (4, 1024),
                (8, 1024),
                (4, 2048),
                (8, 2048),
                (16, 2048),
                (4, 4096),
                (8, 4096),
                (16, 4096),
                (32, 4096),
            ] {
                if max_chunk_tokens <= t {
                    packed_prefill_candidates.push(DpEpPrefillCandidate {
                        graph: format!("terminal_packed_prefill{b}x{t}"),
                        capacity: t,
                        tokens: max_chunk_tokens,
                        complete: true,
                        native: true,
                    });
                }
            }
        }

        let spec_lanes = self.lanes.iter().filter(|l| l.decode_ready).count();
        let native_masked_spec = self.lanes.iter().any(|l| l.decode_ready && l.has_tools);
        let want_split = opts.split_drafts > 0 && (opts.split_spec || native_masked_spec);
        let (spec_batch, spec_graph, spec_width_one_graph, spec_packed, split_tokens) =
            if spec_lanes > 0 {
                let batch = profile.cover_wide_batch(spec_lanes, opts.max_batch);
                let verify_drafts = fidelity.effective_verify_drafts(opts.split_drafts);
                let packed_drafts =
                    fidelity.effective_packed_drafts_for_batch(opts.split_drafts, batch);
                let packeds =
                    profile.wide_verify_packeds_for(batch, opts.spec_token_capacity, packed_drafts);
                let max_p = *packeds.last().unwrap_or(&opts.spec_token_capacity);
                let width = verify_drafts + 1;
                let packed_width = packed_drafts + 1;
                let drafts = opts.split_drafts;
                let graph = if want_split {
                    format!("packed-verify{batch}x{width}-drafts{drafts}-tokens{max_p}")
                } else {
                    format!("speculative{batch}x1")
                };
                let split_tok = self
                    .lanes
                    .iter()
                    .filter(|l| l.decode_ready)
                    .map(|l| l.remaining_output().clamp(1, packed_width))
                    .sum::<usize>()
                    .min(max_p);
                (
                    batch,
                    Some(graph),
                    Some(format!("speculative{batch}x1")),
                    if want_split { max_p } else { batch },
                    if want_split { split_tok } else { 0 },
                )
            } else {
                (0, None, None, 0, 0)
            };

        let split_submitted_lanes = if want_split { spec_lanes } else { 0 };
        let split_first_draft_floor = if want_split {
            self.lanes
                .iter()
                .filter(|l| l.decode_ready)
                .map(|l| 1 + usize::from(l.remaining_output() > 1))
                .sum()
        } else {
            0
        };

        let mut report = DpEpRankStepReport::default();
        report.generation = generation;
        report.world_step = world_step;
        report.prefill_candidates = prefill_candidates;
        report.packed_prefill = packed_prefill;
        report.packed_prefill_candidates = packed_prefill_candidates;
        report.spec_lanes = spec_lanes;
        report.spec_graph = spec_graph;
        report.spec_batch = spec_batch;
        let split_width = fidelity.effective_verify_drafts(opts.split_drafts) + 1;
        report.spec_width = if want_split { split_width } else { 1 };
        report.spec_packed = spec_packed;
        report.split_tokens = split_tokens;
        report.split_submitted_lanes = split_submitted_lanes;
        report.split_first_draft_floor = split_first_draft_floor;
        report.split_bounds_shape =
            (spec_lanes > 0 && want_split).then_some((split_width, spec_batch));
        report.max_split_tokens = opts.spec_token_capacity;
        report.masked_verifiers =
            (spec_lanes > 0 && want_split).then(|| Arc::clone(&self.masked_verifiers));
        report.native_masked_spec = native_masked_spec;
        report.spec_width_one_graph = spec_width_one_graph;
        report.width_one_masked_ok = true;
        report.spec_adaptive = true;
        report.spec_split_midpoint = want_split;
        report.zero_live_full_main_graph = Some(Arc::from("speculative1x1"));
        report.continuous = true;
        report.prefill_streak = prefill_streak;
        report.masked_prefill_streak = masked_prefill_streak;
        report.prefill_waited = prefill_waited;
        report.deferred_joins = self.deferred_joins.len();
        report.ep_hetero_recv_tokens = opts.ep_hetero_recv_tokens;
        report
    }

    /// Execute one prefill step on this rank (single or packed) with optional
    /// `#2180` SRPT, `#2182` dual-cap `EncoderOnly` `prefill4096`, and `#2187`
    /// multi-width packed cohorting.
    ///
    /// Returns `(lanes_ran, tokens_computed, avg_ctx, host_demotions_delta, is_encoder_only, used_encoder_4096, used_wide_packed)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_prefill_with_fidelity(
        &mut self,
        traces: &[PreparedTrace],
        elected_graph: Option<&str>,
        packed_budget: Option<usize>,
        now_us: u64,
        opts: &SimPolicyOpts,
        fidelity: &SimFidelityOpts,
    ) -> (usize, usize, usize, u64, bool, bool, bool) {
        self.execute_prefill_with_fidelity_and_cp_relay(
            traces,
            elected_graph,
            packed_budget,
            now_us,
            opts,
            fidelity,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_prefill_with_fidelity_and_cp_relay(
        &mut self,
        traces: &[PreparedTrace],
        elected_graph: Option<&str>,
        packed_budget: Option<usize>,
        now_us: u64,
        opts: &SimPolicyOpts,
        fidelity: &SimFidelityOpts,
        cp_relay: Option<&crate::rank_group::cp_prefill::CpWorldRelay>,
    ) -> (usize, usize, usize, u64, bool, bool, bool) {
        if !fidelity.any_prefill_fidelity() {
            let (lanes, toks, avg_ctx, h_dems) =
                self.execute_prefill(traces, packed_budget, now_us);
            return (lanes, toks, avg_ctx, h_dems, false, false, false);
        }
        self.set_virtual_time_us(now_us);
        let host_dem_before = self
            .serving
            .overflow
            .as_ref()
            .map_or(0, |o| o.host_demotions);

        let active_decode = self.lanes.iter().filter(|l| l.decode_ready).count();
        let active_prefill = self
            .lanes
            .iter()
            .filter(|l| !l.decode_ready && l.remaining_prefill() > 0)
            .count();

        let is_packed = packed_budget.is_some();
        let is_coexec = elected_graph.is_some_and(crate::prefill_policy::is_coexec_prefill);
        let cp_spec = elected_graph.and_then(crate::prefill_policy::cp_prefill_spec);
        let is_cp = cp_spec.is_some();
        let (max_lanes, max_query_cap, mut remaining_budget) = if let Some(g) = elected_graph {
            if is_packed {
                parse_packed_prefill_spec(g)
            } else if let Some(cap) = crate::prefill_policy::coexec_prefill_capacity(g) {
                (1, usize::MAX, cap)
            } else if let Some((_, cp_cap)) = cp_spec {
                (1, usize::MAX, cp_cap)
            } else {
                (1, usize::MAX, opts.prefill_chunk)
            }
        } else if let Some(b) = packed_budget {
            (32, usize::MAX, b)
        } else {
            (1, usize::MAX, opts.prefill_chunk)
        };
        let is_non_terminal =
            elected_graph.is_some_and(|g| !crate::prefill_policy::is_terminal_prefill(g));
        // `coexec_prefill{T}` runs all 40 main MoE layers (`FullMainOnly`, 20
        // live encoder + 20 EP-helper), so keep `is_encoder_only == false` to
        // conservatively charge full 40-layer prefill wall time in `engine.rs`.
        let is_encoder_only = is_non_terminal && !is_coexec;
        let used_wide_packed = is_packed && max_query_cap > 128 && max_query_cap < usize::MAX;

        // Order pending lanes by `#2180` SRPT (or `#2187` width-tier when packing).
        let mut order: Vec<usize> = self
            .lanes
            .iter()
            .enumerate()
            .filter(|(_, l)| !l.decode_ready && l.remaining_prefill() > 0)
            .map(|(i, _)| i)
            .collect();
        if fidelity.prefill_srpt {
            const STARVE_WAVES: u32 = 4;
            order.sort_by_key(|&i| {
                let l = &self.lanes[i];
                let starved = l.prefill_wait_waves >= STARVE_WAVES;
                (!starved, l.remaining_prefill(), l.started_us)
            });
        }
        if is_packed && fidelity.wide_packed_prefill && order.len() > 2 {
            // Seed-locked width-tier preference among lanes fitting `max_query_cap`.
            let chunk_for = |i: usize| -> Option<usize> {
                let rem = self.lanes[i].remaining_prefill();
                if is_encoder_only {
                    let lc = self.effective_lane_chunk_cap(
                        &self.lanes[i],
                        opts,
                        fidelity,
                        active_decode,
                        active_prefill,
                    );
                    let chunk = rem.min(lc);
                    (chunk > 0 && chunk < rem && chunk <= max_query_cap).then_some(chunk)
                } else {
                    (rem > 0 && rem <= max_query_cap).then_some(rem)
                }
            };
            let fitting: Vec<usize> = order
                .iter()
                .copied()
                .filter(|&i| chunk_for(i).is_some())
                .collect();
            if fitting.len() >= 2 {
                let seed_toks = chunk_for(fitting[0]).unwrap_or(0) as u64;
                let seed_tier = self
                    .packed_batch_graphs
                    .iter()
                    .filter(|g| seed_toks <= g.max_query_tokens && seed_toks <= g.tokens)
                    .map(|g| g.max_query_tokens)
                    .min()
                    .unwrap_or(u64::MAX);
                let mut tiered = Vec::with_capacity(fitting.len());
                tiered.push(fitting[0]);
                for &i in &fitting[1..] {
                    let r = chunk_for(i).unwrap_or(0) as u64;
                    let t = self
                        .packed_batch_graphs
                        .iter()
                        .filter(|g| r <= g.max_query_tokens && r <= g.tokens)
                        .map(|g| g.max_query_tokens)
                        .min()
                        .unwrap_or(u64::MAX);
                    if t == seed_tier {
                        tiered.push(i);
                    }
                }
                for &i in &fitting[1..] {
                    if !tiered.contains(&i) {
                        tiered.push(i);
                    }
                }
                order = tiered;
            }
        }

        // For single-lane non-terminal steps (`prefill*` or `coexec_prefill*`),
        // prefer a lane that actually has non-terminal work when available.
        if !is_packed && is_non_terminal {
            if let Some(pos) = order.iter().position(|&i| {
                let rem = self.lanes[i].remaining_prefill();
                if is_coexec {
                    rem > remaining_budget
                } else {
                    rem > opts.admission_prefill_chunk
                }
            }) {
                let chosen = order.remove(pos);
                order.insert(0, chosen);
            }
        }

        let mut total_tokens = 0usize;
        let mut ctx_weighted = 0u64;
        let mut ran_lanes = 0usize;
        let mut ran_indices = Vec::new();
        let mut used_encoder_4096 = false;

        for idx in order {
            if ran_lanes >= max_lanes || remaining_budget == 0 {
                break;
            }
            let rem = self.lanes[idx].remaining_prefill();
            if rem == 0 {
                continue;
            }
            if let Some((cp_group, _)) = cp_spec {
                if rem <= remaining_budget {
                    continue;
                }
                if let Some(relay) = cp_relay {
                    let lane = &self.lanes[idx];
                    if !relay.can_run_cp_chunk(
                        self.rank,
                        sim_cp_lane_uid(lane),
                        lane.resume.generation,
                        lane.prefill_done,
                        cp_group,
                    ) {
                        continue;
                    }
                }
            }
            let lane_cap = self.effective_lane_chunk_cap(
                &self.lanes[idx],
                opts,
                fidelity,
                active_decode,
                active_prefill,
            );
            let cap = if is_cp || is_coexec {
                remaining_budget
            } else {
                lane_cap.min(remaining_budget)
            };
            let step_toks = if is_packed {
                if is_encoder_only {
                    let chunk = rem.min(lane_cap);
                    if chunk == 0
                        || chunk >= rem
                        || chunk > max_query_cap
                        || chunk > remaining_budget
                    {
                        continue;
                    }
                    chunk
                } else {
                    if rem > max_query_cap || rem > remaining_budget {
                        continue;
                    }
                    rem
                }
            } else if is_coexec || is_cp {
                // `coexec_prefill{T}` and `cp{2,4}_prefill{T}` are strictly
                // `sample = false`: never finish the prompt in a non-terminal
                // rung; leave >= 1 token for the terminal sampling rung.
                rem.min(cap).min(rem.saturating_sub(1))
            } else {
                rem.min(cap)
            };
            if step_toks == 0 {
                continue;
            }
            if !is_packed && is_encoder_only && step_toks > opts.admission_prefill_chunk {
                used_encoder_4096 = true;
            }
            let start_pos = self.lanes[idx].prefill_done;
            let end_pos = start_pos + step_toks;
            self.lanes[idx].prefill_done = end_pos;
            self.lanes[idx].prefill_wait_waves = 0;
            total_tokens += step_toks;
            ctx_weighted += (step_toks as u64) * ((start_pos + end_pos) as u64 / 2);
            remaining_budget = remaining_budget.saturating_sub(step_toks);
            ran_lanes += 1;
            ran_indices.push(idx);

            if !self.lanes[idx].early_prefix_published
                && self.lanes[idx].shared_head_pioneer.is_some()
                && self.lanes[idx].session_boundary > 0
                && end_pos >= self.lanes[idx].session_boundary
            {
                self.publish_lane_prefix_checkpoint(idx, traces, true);
            }
            if end_pos >= self.lanes[idx].prompt_len {
                if !self.lanes[idx].early_prefix_published {
                    self.publish_lane_prefix_checkpoint(idx, traces, false);
                }
                self.lanes[idx].decode_ready = true;
                self.lanes[idx].emitted_tokens = self.lanes[idx].emitted_tokens.max(1);
                if self.lanes[idx].first_output_us.is_none() {
                    self.lanes[idx].first_output_us = Some(now_us);
                    self.lanes[idx].last_token_us = Some(now_us);
                }
            }
        }

        // Increment wait counter for any pending prefill lane that sat out this step.
        if fidelity.prefill_srpt {
            for (idx, lane) in self.lanes.iter_mut().enumerate() {
                if !lane.decode_ready && lane.remaining_prefill() > 0 && !ran_indices.contains(&idx)
                {
                    lane.prefill_wait_waves = lane.prefill_wait_waves.saturating_add(1);
                }
            }
        }

        let avg_ctx = if total_tokens > 0 {
            (ctx_weighted / total_tokens as u64) as usize
        } else {
            0
        };
        let host_dem_delta = self
            .serving
            .overflow
            .as_ref()
            .map_or(0, |o| o.host_demotions)
            .saturating_sub(host_dem_before);
        (
            ran_lanes,
            total_tokens,
            avg_ctx,
            host_dem_delta,
            is_encoder_only,
            used_encoder_4096,
            used_wide_packed,
        )
    }

    /// Execute one prefill step on this rank (single or packed), publish any
    /// newly reached shared-head (`session_boundary`) or prompt-end checkpoints
    /// into Ember's real `CachedRing`, and return `(lanes_ran, tokens_computed,
    /// avg_ctx, host_demotions_delta)`.
    pub(crate) fn execute_prefill(
        &mut self,
        traces: &[PreparedTrace],
        packed_budget: Option<usize>,
        now_us: u64,
    ) -> (usize, usize, usize, u64) {
        self.set_virtual_time_us(now_us);
        let host_dem_before = self
            .serving
            .overflow
            .as_ref()
            .map_or(0, |o| o.host_demotions);

        let mut total_tokens = 0usize;
        let mut ctx_weighted = 0u64;
        let mut remaining_budget = packed_budget.unwrap_or(usize::MAX);
        let max_lanes = if packed_budget.is_some() { 32 } else { 1 };
        let mut ran_lanes = 0usize;

        for idx in 0..self.lanes.len() {
            if ran_lanes >= max_lanes || remaining_budget == 0 {
                break;
            }
            if self.lanes[idx].decode_ready || self.lanes[idx].remaining_prefill() == 0 {
                continue;
            }
            let cap = self.lanes[idx].prefill_chunk_cap.min(remaining_budget);
            let rem = self.lanes[idx].remaining_prefill();
            let step_toks = rem.min(cap);
            if step_toks == 0 {
                continue;
            }
            // If pioneer has not crossed `session_boundary` yet and this chunk reaches or
            // crosses it, align the chunk boundary right after `session_boundary` or advance
            // normally and immediately publish the shared head so deferred siblings wake up!
            let start_pos = self.lanes[idx].prefill_done;
            let end_pos = start_pos + step_toks;
            self.lanes[idx].prefill_done = end_pos;
            total_tokens += step_toks;
            ctx_weighted += (step_toks as u64) * ((start_pos + end_pos) as u64 / 2);
            remaining_budget = remaining_budget.saturating_sub(step_toks);
            ran_lanes += 1;

            // Check early shared-head publish on cold pioneers once `prefill_done >= session_boundary`!
            if !self.lanes[idx].early_prefix_published
                && self.lanes[idx].shared_head_pioneer.is_some()
                && self.lanes[idx].session_boundary > 0
                && end_pos >= self.lanes[idx].session_boundary
            {
                self.publish_lane_prefix_checkpoint(idx, traces, true);
            }

            // If this chunk reached `prompt_len`, publish prompt-end checkpoint
            // and transition the lane to decode-ready (emitting token 1).
            if end_pos >= self.lanes[idx].prompt_len {
                if !self.lanes[idx].early_prefix_published {
                    self.publish_lane_prefix_checkpoint(idx, traces, false);
                }
                self.lanes[idx].decode_ready = true;
                self.lanes[idx].emitted_tokens = self.lanes[idx].emitted_tokens.max(1);
                if self.lanes[idx].first_output_us.is_none() {
                    self.lanes[idx].first_output_us = Some(now_us);
                    self.lanes[idx].last_token_us = Some(now_us);
                }
            }
        }

        let avg_ctx = if total_tokens > 0 {
            (ctx_weighted / total_tokens as u64) as usize
        } else {
            0
        };
        let host_dem_delta = self
            .serving
            .overflow
            .as_ref()
            .map_or(0, |o| o.host_demotions)
            .saturating_sub(host_dem_before);
        (ran_lanes, total_tokens, avg_ctx, host_dem_delta)
    }

    /// Store a lane's prefix checkpoint (either early shared-head at `session_boundary`
    /// for a cold pioneer, or full prompt-end checkpoint at `prompt_len` / `session_boundary`)
    /// directly through Ember's real `Serving::prefix_store` / `prefix_finish_hit_session`.
    fn publish_lane_prefix_checkpoint(
        &mut self,
        idx: usize,
        traces: &[PreparedTrace],
        early_shared_head: bool,
    ) {
        let trace_idx = self.lanes[idx].trace_idx;
        let prompt_len = self.lanes[idx].prompt_len;
        let page = self.serving.page_tokens.max(1);
        let ids = &traces[trace_idx].full_tokens[..prompt_len];
        let session_boundary = self.lanes[idx].session_boundary;
        let exact_end_ok = self.lanes[idx].exact_end_ok;
        let prefix_len = self.lanes[idx].resume.prefix_len;

        // Exact production store boundary (`serve/plan.rs`):
        // - Cold shared-head pioneer (`exact_end_ok == false`, `cold_reply_head == true`):
        //   checkpoints `session_boundary` (17,792) only!
        // - Warm hit with `exact_end_ok == true`: checkpoints exact `prompt_len`!
        // - Unshared cold turn (`real-06-{f,g,l}`, `exact_end_ok == false`, `session_boundary == own_aligned`):
        //   checkpoints `own_aligned`!
        let target_boundary = if early_shared_head {
            session_boundary
        } else if exact_end_ok {
            prompt_len
        } else {
            session_boundary
        };
        if target_boundary < page || target_boundary <= prefix_len {
            return;
        }

        self.lanes[idx].early_prefix_published = true;
        self.lanes[idx].cache_boundary = target_boundary;
        let snapshot_slot = self.lanes[idx].resume.snapshot_slot;
        let prefix_slot = self.lanes[idx].resume.prefix_slot;
        let page_base = self.lanes[idx].resume.page_base;
        let page_count = self.lanes[idx].pages.len();
        let pages_copy = self.lanes[idx].pages.clone();
        let ticket = self.lanes[idx].prefix_ticket.take();

        // Set `exact_continue` temporarily according to `lane.exact_end_ok` so
        // `prefix_store` / `prefix_finish_hit_session` uses the exact production span.
        let saved_exact = self.serving.exact_continue;
        self.serving.exact_continue = exact_end_ok && !early_shared_head;

        let stored = if prefix_len == 0 {
            let ok = self.serving.prefix_store(
                ids,
                target_boundary,
                session_boundary,
                false,
                snapshot_slot,
                page_base,
                &pages_copy,
                self.lanes[idx].pool_lease.as_mut(),
                page_count,
                StateArm::Speculative,
                &[],
                false,
            );
            self.serving.prefix_finish_miss(ticket, ok, snapshot_slot);
            ok
        } else {
            let ok = self.serving.prefix_finish_hit_session(
                ticket,
                prefix_len,
                prefix_slot,
                snapshot_slot,
                ids,
                target_boundary,
                session_boundary,
                &pages_copy,
                self.lanes[idx].pool_lease.as_mut(),
                false,
                false,
                StateArm::Speculative,
            );
            ok
        };

        self.serving.exact_continue = saved_exact;
        self.sync_host_kv_evictions();
        self.lanes[idx].stored_prefix = stored;
        if stored {
            if let Some(entry) = self
                .serving
                .cached
                .iter_mut()
                .find(|e| e.slot == snapshot_slot)
            {
                entry.claim_reader();
                self.lanes[idx].early_prefix_slot = Some(snapshot_slot);
            }
        }
    }

    /// Grow KV page leases for decoding lanes before a decode round
    /// (matching `Serving::grow_pooled_lane_lease`).
    pub(crate) fn grow_decode_leases(&mut self, max_step_width: usize) {
        let page = self.serving.page_tokens.max(1);
        for idx in 0..self.lanes.len() {
            if !self.lanes[idx].decode_ready {
                continue;
            }
            let needed_tokens =
                self.lanes[idx].prompt_len + self.lanes[idx].emitted_tokens + max_step_width;
            let needed_pages = needed_tokens.div_ceil(page);
            let have_pages = self.lanes[idx].pages.len();
            if needed_pages <= have_pages {
                continue;
            }
            let missing = needed_pages - have_pages;
            if self.free_kv_pages() < missing {
                self.evict_idle_prefixes_with_host_park(missing);
            }
            let extra = self
                .serving
                .kv_pool
                .as_ref()
                .and_then(|pool| pool.lease(missing).ok());
            match extra {
                Some(mut lease) => {
                    let lane = &mut self.lanes[idx];
                    if let Some(owner) = lane.pool_lease.as_mut() {
                        let before = owner.len();
                        if owner.append(&mut lease).is_ok() {
                            lane.pages
                                .extend(owner.pages()[before..].iter().map(|&p| p as i32));
                        }
                    }
                }
                None => {
                    self.sim_kv_exhaustions += 1;
                }
            }
        }
    }

    /// Finish completed lanes on this rank: run Ember's real reply-continue
    /// storage (`ReplyContinueGate`, `reply_plan`, `stale_reply_leaves`,
    /// `retire_reply_slots("superseded")`, `reply_row`, `store_reply_row`),
    /// release prefix pins & page leases, and emit `TurnRecord`s.
    ///
    /// Returns `(finished_records, reply_stores, host_demotions_delta)`.
    pub(crate) fn finish_completed_lanes(
        &mut self,
        traces: &[PreparedTrace],
        now_us: u64,
        phase_start_us: u64,
        window_deadline_us: Option<u64>,
    ) -> (Vec<TurnRecord>, u64, u64) {
        self.set_virtual_time_us(now_us);
        let host_dem_before = self
            .serving
            .overflow
            .as_ref()
            .map_or(0, |o| o.host_demotions);
        let reply_stores_before = self.serving.metrics.reply_rows_stored;

        let mut records = Vec::new();
        let mut idx = 0usize;
        while idx < self.lanes.len() {
            if !self.lanes[idx].is_finished() {
                idx += 1;
                continue;
            }
            let mut lane = self.lanes.swap_remove(idx);
            let trace = &traces[lane.trace_idx];

            // 1. Run Ember's real reply-continue path (`keep_lane_reply` logic).
            if self.serving.reply_continue && self.serving.mtp {
                self.serving.turn_clock += 1;
                let parent_span = if lane.exact_end_ok {
                    Some(lane.prompt_len)
                } else if lane.cold_reply_head
                    && lane.session_boundary > 0
                    && lane.session_boundary < lane.prompt_len
                    && lane.cache_boundary == lane.session_boundary
                {
                    Some(lane.session_boundary)
                } else {
                    self.serving.reply_skip_quiet("no_render_evidence");
                    None
                };

                if let Some(parent_span) = parent_span {
                    if !self.serving.deterministic
                        && !self.serving.reply_continue_gate.should_store()
                    {
                        self.serving.reply_skip_quiet("unused_backoff");
                    } else if lane.emitted_tokens > 1 {
                        let fed = lane.emitted_tokens - 1;
                        let reply_tokens = synthesize_reply_tokens(trace, lane.turn_index, fed);
                        let prompt = &trace.full_tokens[..lane.prompt_len];
                        let turn = ReplyTurn {
                            prompt,
                            reply: &reply_tokens,
                            reasoning_expected: false,
                            cache_salt: None,
                            page_base: lane.resume.page_base,
                            pages: &lane.pages,
                        };
                        if let Ok(plan) = self.serving.reply_plan(&turn, parent_span) {
                            let stale = self.serving.stale_reply_leaves_indexed(plan.parent);
                            self.serving.retire_reply_slots(&stale, "superseded");
                            if let Some(row) = self.serving.reply_row(Some(plan.parent)) {
                                let scratch = self.serving.overflow_scratch_for_store(row);
                                self.serving.reserved_snapshots.insert(row);
                                if let Some(s) = scratch {
                                    self.serving.overflow_release_scratch(s);
                                }
                                let _ = self.serving.store_reply_row(
                                    row,
                                    &turn,
                                    plan,
                                    lane.pool_lease.as_mut(),
                                );
                                self.serving.reserved_snapshots.remove(&row);
                            } else {
                                self.serving.reply_skip_quiet("no_free_row");
                            }
                        } else {
                            self.serving.reply_skip_quiet("no_exact_parent");
                        }
                    }
                }
            }

            // 2. Release prefix reader pins & any remaining ticket/reservation.
            if let Some(slot) = lane.early_prefix_slot.take() {
                if let Some(entry) = self.serving.cached.iter_mut().find(|e| e.slot == slot) {
                    entry.release_reader();
                }
            }
            if let Some(ticket) = lane.prefix_ticket.take() {
                if lane.resume.prefix_len > 0 {
                    self.serving.prefix_finish_hit(
                        Some(ticket),
                        lane.resume.prefix_len,
                        lane.resume.prefix_slot,
                        lane.resume.snapshot_slot,
                    );
                } else {
                    self.serving.prefix_finish_miss(
                        Some(ticket),
                        lane.stored_prefix,
                        lane.resume.snapshot_slot,
                    );
                }
            }
            // Drop remaining suffix/decode page lease back into `kv_pool`.
            drop(lane.pool_lease);

            let first_us = lane.first_output_us.unwrap_or(now_us);
            let over_window = window_deadline_us.is_some_and(|dl| now_us > dl);
            records.push(TurnRecord {
                lane: lane.client_lane,
                trace_id: trace.id.clone(),
                turn_index: lane.turn_index,
                rank: self.rank,
                prompt_tokens: lane.prompt_len,
                cached_tokens: lane.cached_len,
                uncached_tokens: lane.prompt_len.saturating_sub(lane.cached_len),
                output_tokens: lane.emitted_tokens,
                started_s: ((lane.started_us.saturating_sub(phase_start_us)) as f64) / 1e6,
                first_output_s: ((first_us.saturating_sub(phase_start_us)) as f64) / 1e6,
                finished_s: ((now_us.saturating_sub(phase_start_us)) as f64) / 1e6,
                ttft_ms: ((first_us.saturating_sub(lane.started_us)) as f64) / 1_000.0,
                end_to_end_ms: ((now_us.saturating_sub(lane.started_us)) as f64) / 1_000.0,
                over_window,
                is_opening_turn: lane.is_opening_turn,
                cold_churn: lane.cold_churn,
                window_output_tokens: lane.window_output_tokens,
            });
        }

        let reply_stores = self
            .serving
            .metrics
            .reply_rows_stored
            .saturating_sub(reply_stores_before);
        let host_dem_delta = self
            .serving
            .overflow
            .as_ref()
            .map_or(0, |o| o.host_demotions)
            .saturating_sub(host_dem_before);
        (records, reply_stores, host_dem_delta)
    }

    /// Mirror a peer rank's whole KV block into this follower rank's real
    /// `DualModePeerBlockCache`, leasing one real page from this rank's `kv_pool`.
    pub(crate) fn mirror_peer_block(&mut self, digest: BlockDigest) {
        if self.serving.peer_block_cache.lookup_page(digest).is_some() {
            return;
        }
        let Some(pool) = self.serving.kv_pool.as_ref() else {
            return;
        };
        if pool.free_pages() < 64 {
            return;
        }
        if let Ok(lease) = pool.lease(1) {
            let phys = lease.pages().first().copied().unwrap_or(0) as u32;
            self.serving
                .peer_block_cache
                .insert(digest, phys, Some(lease));
        }
    }

    /// Count deduplicated KV pool pages backing cached/reserved snapshot aliases
    /// directly via Ember's production `cache_admit::unique_snapshot_backing_pages`.
    pub(crate) fn unique_snapshot_backing_pages(&self) -> u64 {
        crate::serve::cache_admit::unique_snapshot_backing_pages(
            &self.serving.cached,
            &self.serving.reserved_snapshots,
            self.serving.snapshot_row_lo,
            &self.serving.snapshot_pages,
        )
    }

    /// Count live hot GPU snapshot rows in use (non-overflow cached entries plus
    /// currently reserved snapshot rows) for dedicated paged Ember boots.
    pub(crate) fn dedicated_snapshot_rows_in_use(&self) -> usize {
        let mut live = std::collections::HashSet::new();
        let ov = self.serving.overflow.as_ref();
        for entry in &self.serving.cached {
            if !ov.is_some_and(|o| o.is_virtual(entry.slot)) {
                live.insert(entry.slot);
            }
        }
        for &slot in &self.serving.reserved_snapshots {
            if !ov.is_some_and(|o| o.is_virtual(slot)) {
                live.insert(slot);
            }
        }
        live.len()
    }

    /// Snapshot this rank's live counters directly from `Serving`.
    pub(crate) fn snapshot_counters(&self) -> FleetCountersSnapshot {
        let kv_used = self
            .serving
            .kv_pool
            .as_ref()
            .map_or(0, |p| p.stats().in_use);
        let kv_free = self.free_kv_pages();
        let kv_exhausted = self
            .serving
            .kv_pool
            .as_ref()
            .map_or(0, |p| p.stats().refusals)
            + self.sim_kv_exhaustions;
        let page = self.serving.page_tokens.max(1);
        let prefix_pages_live: u64 = self.serving.cached.iter().map(|e| e.pages(page)).sum();
        let snapshot_backing_pages = self.unique_snapshot_backing_pages();
        let peer_mirrored = self.serving.peer_block_cache.reclaimable_pages();
        let hook = self.serving.prefix_hook.metrics();

        let (
            ov_rows_in_use,
            ov_host_in_use,
            ov_dem,
            ov_host_dem,
            ov_res_ex,
            ov_res_rep,
            ov_host_res,
            ov_ev_ex,
        ) = match self.serving.overflow.as_ref() {
            Some(ov) => {
                let mut total = 0usize;
                let mut host = 0usize;
                for e in &self.serving.cached {
                    if ov.is_virtual(e.slot) {
                        total += 1;
                        if ov.is_host(e.slot) {
                            host += 1;
                        }
                    }
                }
                (
                    total,
                    host,
                    ov.demotions,
                    ov.host_demotions,
                    ov.restores_exact,
                    ov.restores_reply,
                    ov.host_restores,
                    ov.evicted_exact,
                )
            }
            None => (0, 0, 0, 0, 0, 0, 0, 0),
        };

        let m = &self.serving.metrics;
        FleetCountersSnapshot {
            kv_capacity_pages: self.live_kv_capacity_pages(),
            kv_used_pages: kv_used,
            kv_free_pages: kv_free,
            kv_exhaustions: kv_exhausted,
            prefix_live_entries: self.serving.cached.len(),
            prefix_pages_live,
            snapshot_backing_pages,
            dedicated_snapshot_rows_in_use: self.dedicated_snapshot_rows_in_use(),
            dedicated_snapshot_rows_capacity: self.dedicated_snapshot_capacity,
            peer_mirrored_pages: peer_mirrored,
            peer_block_cache_reclaimable_pages: self.serving.peer_block_cache.reclaimable_pages(),
            prefix_evictions: hook.evictions,
            reply_rows_stored: m.reply_rows_stored,
            reply_rows_skipped_unused_backoff: m
                .reply_skips_by_reason
                .get("unused_backoff")
                .copied()
                .unwrap_or(0),
            reply_rows_skipped_no_render: m
                .reply_skips_by_reason
                .get("no_render_evidence")
                .copied()
                .unwrap_or(0),
            reply_evictions_superseded: hook
                .reply_evictions
                .get("superseded")
                .copied()
                .unwrap_or(0),
            reply_evictions_budget: hook.reply_evictions.get("budget").copied().unwrap_or(0),
            reply_snapshot_us: m.reply_snapshot_us,
            overflow_device_capacity: self.overflow_dev_capacity,
            overflow_host_capacity: self.overflow_host_capacity,
            overflow_rows_in_use: ov_rows_in_use,
            overflow_host_rows_in_use: ov_host_in_use,
            overflow_demotions: ov_dem,
            overflow_host_demotions: ov_host_dem,
            overflow_restores_exact: ov_res_ex,
            overflow_restores_reply: ov_res_rep,
            overflow_host_restores: ov_host_res,
            overflow_evicted_exact: ov_ev_ex,
            host_kv_pages_live: self.host_kv.live_pages(),
            host_kv_bytes_live: self.host_kv.live_pages().saturating_mul(self.page_bytes),
            host_kv_entries_live: self.host_kv.len(),
            host_kv_parks: self.host_kv.parks,
            host_kv_bytes_in_total: self.host_kv.pages_parked.saturating_mul(self.page_bytes),
            host_kv_restores: self.host_kv.restores,
            host_kv_pages_restored: self.host_kv.pages_restored,
            host_kv_bytes_out_total: self.host_kv.pages_restored.saturating_mul(self.page_bytes),
            host_kv_evictions: self.host_kv.evictions,
        }
    }
}

fn next_prefill_bucket(tokens: usize) -> usize {
    for &cap in &[128, 256, 512, 1024, 2048, 4096] {
        if tokens <= cap {
            return cap;
        }
    }
    4096
}

fn next_packed_bucket(tokens: usize) -> usize {
    for &cap in &[512, 1024, 2048, 4096] {
        if tokens <= cap {
            return cap;
        }
    }
    4096
}

fn next_packed_batch(lanes: usize, tok_bucket: usize) -> usize {
    let caps: &[usize] = match tok_bucket {
        512 => &[4],
        1024 => &[4, 8],
        2048 => &[4, 8, 16],
        _ => &[4, 8, 16, 32],
    };
    caps.iter()
        .copied()
        .find(|&b| b >= lanes)
        .unwrap_or(*caps.last().unwrap_or(&4))
}

/// Extract `(batch_cap, max_query_cap, total_tokens)` from either compact
/// `packed-terminal-prefill-b{B}-w{W}-p{P}` or legacy `terminal_packed_prefill{B}x{T}`.
pub(crate) fn parse_packed_prefill_spec(graph: &str) -> (usize, usize, usize) {
    if let Some((_, rest)) = graph.split_once("-b") {
        let mut parts = rest.split('-');
        let b = parts
            .next()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(16);
        let w = parts
            .next()
            .and_then(|s| s.strip_prefix('w'))
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(usize::MAX);
        let p = parts
            .next()
            .and_then(|s| s.strip_prefix('p'))
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(2048);
        return (b, w, p);
    }
    if let Some((left, right)) = graph.rsplit_once('x') {
        let p = right.parse::<usize>().unwrap_or(4096);
        let b_digits: String = left
            .chars()
            .rev()
            .take_while(|c| c.is_ascii_digit())
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        let b = b_digits.parse::<usize>().unwrap_or(32);
        return (b, usize::MAX, p);
    }
    (32, usize::MAX, 4096)
}

/// Extract the packed token count from `packed-terminal-prefill-b{B}-w{W}-p{P}`,
/// `packed_prefill{B}x{T}`, or `terminal_packed_prefill{B}x{T}`.
pub(crate) fn parse_packed_prefill_tokens(graph: &str) -> usize {
    parse_packed_prefill_spec(graph).2
}

/// Extract `(elected_graph, packed_budget)` for `DpEpRankAction`.
pub(crate) fn rank_action_prefill_budget(action: &DpEpRankAction) -> Option<(&str, Option<usize>)> {
    match action {
        DpEpRankAction::PackedPrefill(g) => {
            Some((g.as_str(), Some(parse_packed_prefill_tokens(g))))
        }
        DpEpRankAction::Prefill(g) => Some((g.as_str(), None)),
        _ => None,
    }
}

#[cfg(test)]
mod host_kv_tier_tests {
    use super::*;

    /// Verbatim pre-change `HashMap + min_by_key` reference oracle for [`SimHostKvTier`].
    #[derive(Debug, Clone, Copy)]
    struct RefEntry {
        aligned_tokens: usize,
        pages: usize,
        last_touch: u64,
    }

    #[derive(Default)]
    struct RefSimHostKvTier {
        capacity_pages: usize,
        live_pages: usize,
        touch_clock: u64,
        entries: HashMap<(u64, u64), RefEntry>,
        parks: u64,
        pages_parked: u64,
        restores: u64,
        pages_restored: u64,
        evictions: u64,
    }

    impl RefSimHostKvTier {
        fn new(capacity_pages: usize) -> Self {
            Self {
                capacity_pages,
                ..Self::default()
            }
        }

        fn park_hashed(&mut self, key: (u64, u64), aligned_tokens: usize, delta_pages: usize) {
            if self.capacity_pages == 0 || aligned_tokens == 0 || delta_pages == 0 {
                return;
            }
            let store_pages = delta_pages.min(self.capacity_pages);
            self.touch_clock = self.touch_clock.wrapping_add(1);
            if let Some(existing) = self.entries.get_mut(&key) {
                existing.last_touch = self.touch_clock;
                return;
            }
            while self.live_pages + store_pages > self.capacity_pages && !self.entries.is_empty() {
                let Some((&victim_key, _)) = self.entries.iter().min_by_key(|(_, e)| e.last_touch)
                else {
                    break;
                };
                if let Some(removed) = self.entries.remove(&victim_key) {
                    self.live_pages = self.live_pages.saturating_sub(removed.pages);
                    self.evictions += 1;
                }
            }
            if self.live_pages + store_pages <= self.capacity_pages {
                self.entries.insert(
                    key,
                    RefEntry {
                        aligned_tokens,
                        pages: store_pages,
                        last_touch: self.touch_clock,
                    },
                );
                self.live_pages += store_pages;
                self.parks += 1;
                self.pages_parked += store_pages as u64;
            }
        }

        fn lookup_longest(
            &mut self,
            ids: &[u32],
            page_tokens: usize,
            gpu_prefix_len: usize,
        ) -> Option<usize> {
            if self.capacity_pages == 0 || self.entries.is_empty() {
                return None;
            }
            let page = page_tokens.max(1);
            let max_aligned = (ids.len() / page) * page;
            if max_aligned <= gpu_prefix_len {
                return None;
            }
            let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
            let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
            let mut best: Option<((u64, u64), usize)> = None;
            for (idx, &tok) in ids.iter().take(max_aligned).enumerate() {
                let t = u64::from(tok);
                h1 ^= t;
                h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
                h2 = h2.wrapping_add(t.wrapping_mul(0x9e37_79b9_7f4a_7c15));
                h2 ^= h2 >> 29;
                h2 = h2.wrapping_mul(0xbf58_476d_1ce4_e5b9);
                let len = idx + 1;
                if len % page == 0 && len > gpu_prefix_len {
                    let k = (h1, h2);
                    if let Some(entry) = self.entries.get(&k) {
                        if entry.aligned_tokens == len {
                            best = Some((k, len));
                        }
                    }
                }
            }
            if let Some((hit_key, hit_len)) = best {
                self.touch_clock = self.touch_clock.wrapping_add(1);
                if let Some(entry) = self.entries.get_mut(&hit_key) {
                    entry.last_touch = self.touch_clock;
                }
                let restored_pages = hit_len.saturating_sub(gpu_prefix_len) / page;
                self.restores += 1;
                self.pages_restored += restored_pages as u64;
                return Some(hit_len);
            }
            None
        }
    }

    fn assert_lru_invariants(tier: &SimHostKvTier) {
        let mut count = 0usize;
        let mut cur = tier.head;
        let mut prev = NO_LRU_LINK;
        let mut sum_pages = 0usize;
        let mut observed_max_tokens = 0usize;
        while cur != NO_LRU_LINK {
            let node = tier.nodes[cur as usize];
            assert_eq!(node.prev, prev, "broken prev link at node {cur}");
            assert_eq!(tier.index.get(&node.key), Some(&cur));
            sum_pages += node.pages;
            observed_max_tokens = observed_max_tokens.max(node.aligned_tokens);
            prev = cur;
            cur = node.next;
            count += 1;
            assert!(count <= tier.nodes.len(), "cycle detected in LRU list");
        }
        assert_eq!(prev, tier.tail, "tail must match final forward node");
        assert_eq!(count, tier.len());
        assert_eq!(count + tier.free_slots.len(), tier.nodes.len());
        assert_eq!(sum_pages, tier.live_pages);
        assert!(observed_max_tokens <= tier.max_aligned_tokens);
    }

    #[test]
    fn sim_host_kv_tier_o1_lru_and_chunked_lookup_match_reference_oracle() {
        let page = 128usize;
        let mut opt = SimHostKvTier::new(192);
        let mut reference = RefSimHostKvTier::new(192);
        let mut seed = 0x51a7_c0de_2026_1213u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        // Pre-generate 64 multi-turn token traces with shared & distinct prefixes.
        let traces: Vec<Vec<u32>> = (0..64usize)
            .map(|t| {
                let mut v = Vec::with_capacity(page * 12);
                let group = (t % 8) as u32;
                for i in 0..(page * 4) {
                    v.push(100 + group * 1000 + (i as u32 % 500));
                }
                for i in (page * 4)..(page * 12) {
                    v.push(50_000 + (t as u32) * 2048 + (i as u32));
                }
                v
            })
            .collect();

        for op in 0..10_000usize {
            let tid = (next_u64() as usize) % traces.len();
            let trace = &traces[tid];
            let mode = next_u64() % 10;
            if mode < 5 {
                let pages_len = 1 + (next_u64() as usize % 12);
                let aligned = pages_len * page;
                let delta_pages = 1 + (next_u64() as usize % 24);
                let key = hash_prefix_tokens(&trace[..aligned]);
                opt.park_hashed(key, aligned, delta_pages);
                reference.park_hashed(key, aligned, delta_pages);
            } else {
                let prompt_pages = 1 + (next_u64() as usize % 12);
                let tail_rem = (next_u64() as usize) % page;
                let prompt_len = (prompt_pages * page + tail_rem).min(trace.len());
                let gpu_pages = (next_u64() as usize) % (prompt_pages + 1);
                let gpu_prefix = gpu_pages * page;
                let got = opt.lookup_longest(&trace[..prompt_len], page, gpu_prefix);
                let exp = reference.lookup_longest(&trace[..prompt_len], page, gpu_prefix);
                assert_eq!(
                    got, exp,
                    "lookup mismatch op={op} tid={tid} gpu_prefix={gpu_prefix}"
                );
            }
            assert_eq!(
                opt.live_pages(),
                reference.live_pages as u64,
                "live_pages op={op}"
            );
            assert_eq!(opt.len(), reference.entries.len(), "len op={op}");
            assert_eq!(opt.parks, reference.parks, "parks op={op}");
            assert_eq!(
                opt.pages_parked, reference.pages_parked,
                "pages_parked op={op}"
            );
            assert_eq!(opt.restores, reference.restores, "restores op={op}");
            assert_eq!(
                opt.pages_restored, reference.pages_restored,
                "pages_restored op={op}"
            );
            assert_eq!(opt.evictions, reference.evictions, "evictions op={op}");
            if op % 250 == 0 {
                assert_lru_invariants(&opt);
            }
        }
        assert_lru_invariants(&opt);

        // Edge cases: disabled tier, zero aligned/delta, oversized delta clamped to capacity,
        // full drain resetting `max_aligned_tokens`, and unaligned trailing tokens.
        let mut disabled = SimHostKvTier::new(0);
        disabled.park_hashed((1, 2), 128, 1);
        assert_eq!(disabled.len(), 0);
        assert_eq!(disabled.lookup_longest(&traces[0], page, 0), None);

        let mut tiny = SimHostKvTier::new(8);
        let k1 = hash_prefix_tokens(&traces[0][..page * 2]);
        let k2 = hash_prefix_tokens(&traces[1][..page * 4]);
        tiny.park_hashed(k1, page * 2, 0);
        assert_eq!(tiny.len(), 0);
        tiny.park_hashed(k1, 0, 2);
        assert_eq!(tiny.len(), 0);
        tiny.park_hashed(k1, page * 2, 4);
        // Oversized delta clamps to capacity (8) and evicts k1 completely.
        tiny.park_hashed(k2, page * 4, 32);
        assert_eq!(tiny.len(), 1);
        assert_eq!(tiny.live_pages(), 8);
        assert_eq!(tiny.evictions, 1);
        assert_eq!(tiny.lookup_longest(&traces[0], page, 0), None);
        assert_eq!(tiny.lookup_longest(&traces[1], page, 0), Some(page * 4));
        assert_lru_invariants(&tiny);
    }

    #[test]
    #[ignore = "CPU A/B microbenchmark for SimHostKvTier LRU eviction and chunked rolling lookup"]
    fn bench_sim_host_kv_tier_lru_and_lookup_ab() {
        use std::hint::black_box;

        let page = 128usize;
        // 1. Host-KV churn eviction scaling (N = 512, 2048, 8192 live entries under continuous eviction).
        for &(label, cap_entries, ops) in &[
            ("evict_n512", 512usize, 20_000usize),
            ("evict_n2048", 2_048, 12_000),
            ("evict_n8192", 8_192, 6_000),
        ] {
            let mut tier = SimHostKvTier::new(cap_entries);
            let mut seed = 0xfeed_face_cafe_0001u64 ^ (cap_entries as u64);
            let mut next_u64 = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };
            // Pre-fill to steady-state capacity.
            for i in 0..cap_entries as u64 {
                tier.park_hashed(
                    (i.wrapping_mul(0x9e37_79b9_7f4a_7c15), i ^ 0x55aa),
                    page * 4,
                    1,
                );
            }
            let t0 = std::time::Instant::now();
            for step in 0..ops as u64 {
                let k = if step % 4 == 0 {
                    let hit = next_u64() % (cap_entries as u64);
                    (hit.wrapping_mul(0x9e37_79b9_7f4a_7c15), hit ^ 0x55aa)
                } else {
                    let id = (cap_entries as u64) + step;
                    (id.wrapping_mul(0x9e37_79b9_7f4a_7c15), id ^ 0xa55a)
                };
                tier.park_hashed(k, page * 4, 1);
            }
            let ns_per_op = t0.elapsed().as_nanos() as f64 / ops as f64;
            let fnv = tier.evictions.wrapping_mul(0x0000_0100_0000_01b3)
                ^ tier.parks.rotate_left(13)
                ^ tier.live_pages();
            black_box(&tier);
            println!(
                "HOST_KV_TIER_BENCH {label}: {ns_per_op:.1} ns/op (ops={ops} evictions={} hash={fnv:016x})",
                tier.evictions
            );
        }

        // 2. Long-prompt lookup_longest (16k-token prompts against 4,096 parked 2k-token prefixes).
        let parked_len = 2_048usize;
        let prompt_len = 16_384usize;
        let mut tier = SimHostKvTier::new(16_384);
        let prompts: Vec<Vec<u32>> = (0..64usize)
            .map(|p| {
                (0..prompt_len)
                    .map(|i| ((p * 131 + i * 17) % 120_000) as u32)
                    .collect()
            })
            .collect();
        for (idx, p) in prompts.iter().enumerate() {
            if idx % 2 == 0 {
                let k = hash_prefix_tokens(&p[..parked_len]);
                tier.park_hashed(k, parked_len, 4);
            }
        }
        // Add 4,000 unrelated entries of length <= parked_len to model a populated tier.
        for i in 0..4_000u64 {
            tier.park_hashed(
                (i.wrapping_mul(0xbf58_476d_1ce4_e5b9), i ^ 0x1357_9bdf),
                parked_len,
                2,
            );
        }
        let lookup_ops = 4_000usize;
        let mut fnv = 0xcbf2_9ce4_8422_2325u64;
        let t0 = std::time::Instant::now();
        for i in 0..lookup_ops {
            let p = &prompts[i & 63];
            let res = tier.lookup_longest(p, page, 0);
            fnv = (fnv ^ res.unwrap_or(0) as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
        let ns_per_lookup = t0.elapsed().as_nanos() as f64 / lookup_ops as f64;
        black_box(&tier);
        println!(
            "HOST_KV_TIER_BENCH lookup_16k_parked2k: {ns_per_lookup:.1} ns/op (ops={lookup_ops} restores={} hash={fnv:016x})",
            tier.restores
        );
    }
}
