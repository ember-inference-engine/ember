//! Lockstep world-wide narrow serving & live burst-and-return switch
//! coordinator (`TP-Attention + EP-MoE` narrow <-> `DP-Attention + EP-MoE`
//! wide; `david/ember#998`).
//!
//! Coordinates all `W` ranks inside [`crate::serve::Serving::handle_dp_ep_wave`]
//! via double-buffered [`crate::launch_plan::PlanBoard`] rendezvous so every
//! rank observes the exact same step decision, `LaunchGate` fingerprint,
//! `NarrowJoinAssignment`, `WideToNarrowPlan`, `NarrowToWidePlan`, and
//! post-step [`super::runtime::NarrowStepOutcome`]s while respecting
//! `RankWorld::abort` and shutdown deadlines (zero unbounded waits).

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{ensure, Result};

use crate::launch_plan::{PlanBoard, ProgressClock};
use crate::rank_group::DpEpEpochSync;
use crate::session_cache::BlockDigest;

use super::checkpoint_index::{EvictionRetireOutcome, ParkedCheckpointStore, WidePeerCandidate};
use super::prefill_burst::{
    hash_uncached_tail, narrow_prefill_streak_charge, select_narrow_packed_prefill,
    should_escalate_narrow_prefill_burst, OwnedPrefillWork,
};
use super::runtime::{DualModeWorldState, NarrowStepOutcome};
use super::transfer::LiveCommitLane;
use super::{
    plan_narrow_to_wide, plan_wide_to_narrow, CheckpointHydrationPlan, DualModeObservation,
    ExecutionMode, LocalSlotMove, ModeAction, NarrowLaneSnapshot, NarrowToWidePlan,
    PeerCachedPageBind, PeerPageCopy, SamplerRestoreSlot, TransferGeometry, TransitionReason,
    WideLaneSnapshot, WideToNarrowPlan,
};

/// Maximum parked cross-rank checkpoints tracked in `DualModeWorldState` so
/// burst-and-return lookup metadata stays bounded in host RAM (~62 MiB at
/// 32k ctx) while holding C512/C1024/C2048 fleets (up to 4 ranks × (512
/// resident GPU snapshot rows + 512 active lanes) = 4,096 with 2× warm
/// headroom) without mutual FIFO eviction.
const MAX_PARKED_CHECKPOINTS: usize = 8192;

/// Maximum consecutive Narrow prefill steps allowed in continuous mode while
/// mirrored decode-ready lanes have a covering narrow decode/speculative graph,
/// preventing a multi-chunk cold prompt from freezing active decoders.
pub(crate) const NARROW_MAX_PREFILL_STREAK: usize = 2;

/// Maximum continuation rungs chained behind rung `0` in one world-agreed
/// `DualModeStepDecision::NarrowPrefill` step (total up to 8 rungs = 32k
/// tokens at 4k chunking per world barrier), keeping cold multi-chunk prefills
/// and terminal tail chunks bubble-free while still polling incoming
/// `NarrowJoin` arrivals and shutdown regularly.
pub(crate) const MAX_NARROW_PREFILL_CHAIN_TAIL: usize = 7;

/// Process-unique monotonic lane counter so sibling physical slots admitted at
/// `generation = 1` never collide in [`dual_mode_lane_id`], and a lane's ID
/// stays immutable across slot relocations and Phase-2c `restore*` epoch bumps.
static NEXT_LIVE_LANE_UID: AtomicU64 = AtomicU64::new(1);

#[must_use]
pub(crate) fn next_live_lane_uid() -> u64 {
    NEXT_LIVE_LANE_UID.fetch_add(1, Ordering::Relaxed)
}

/// Globally unique deterministic lane identifier combining `owner_rank` and
/// the lane's immutable monotonic `lane_uid`.
#[must_use]
pub(crate) fn dual_mode_lane_id(owner_rank: usize, lane_uid: u64) -> u64 {
    let rank_bits = ((owner_rank as u64) & 0xffff) << 48;
    let uid_bits = lane_uid & 0x0000_ffff_ffff_ffff;
    rank_bits | uid_bits
}

/// Inline stack capacity covering standard C1..C64 narrow cohorts without
/// heap allocations in `decide_dual_mode_step` and `narrow_step_fingerprint`.
const INLINE_NARROW_COHORT: usize = 64;

/// Compute an identical `LaunchGate` [`ember_cuda::BatchFingerprint`] across
/// all `W` ranks for one lockstep `narrow-*` graph launch from an exact-size
/// iterator of slot IDs (zero heap allocation up to 64 slots).
#[must_use]
pub(super) fn narrow_step_fingerprint_from_slots(
    step_tag: usize,
    world_step: u64,
    graph: &str,
    narrow_slots: impl ExactSizeIterator<Item = usize>,
    total_tokens: usize,
) -> ember_cuda::BatchFingerprint {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in graph.as_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let mut hasher = ember_cuda::BatchGroupHasher::new();
    hasher.push(0x4e41_5257); // "NARW" domain tag disjoint from wide DP-EP
    hasher.push(step_tag);
    hasher.push((world_step & 0xffff_ffff) as usize);
    hasher.push(((world_step >> 32) & 0xffff_ffff) as usize);
    hasher.push((hash & 0xffff_ffff) as usize);
    hasher.push(((hash >> 32) & 0xffff_ffff) as usize);
    hasher.push(total_tokens);
    let len = narrow_slots.len();
    let mut stack_slots = [0i64; INLINE_NARROW_COHORT];
    if len <= stack_slots.len() {
        for (dst, s) in stack_slots.iter_mut().zip(narrow_slots) {
            *dst = s as i64;
        }
        hasher.finish_with_slots(total_tokens.max(len), &stack_slots[..len])
    } else {
        let slots_i64: Vec<i64> = narrow_slots.map(|s| s as i64).collect();
        hasher.finish_with_slots(total_tokens.max(slots_i64.len()), &slots_i64)
    }
}

/// Compute an identical `LaunchGate` [`ember_cuda::BatchFingerprint`] across
/// all `W` ranks for one lockstep `narrow-*` graph launch.
#[must_use]
pub(crate) fn narrow_step_fingerprint(
    step_tag: usize,
    world_step: u64,
    graph: &str,
    narrow_slots: &[usize],
    total_tokens: usize,
) -> ember_cuda::BatchFingerprint {
    narrow_step_fingerprint_from_slots(
        step_tag,
        world_step,
        graph,
        narrow_slots.iter().copied(),
        total_tokens,
    )
}

/// Compute the lockstep `LaunchGate` fingerprint for rung `chain_idx` inside a
/// world-agreed `DualModeStepDecision::NarrowPrefill` step.
///
/// Rung `0` preserves `base_fingerprint`; continuation rungs (`chain_idx >= 1`)
/// hash a disjoint step tag (`100 + chain_idx`) with the world step, graph,
/// narrow slot, and chunk token count so every rank computes the exact same
/// `BatchFingerprint` without an intervening `agree_step` barrier.
#[must_use]
pub(crate) fn narrow_prefill_chain_fingerprint(
    world_step: u64,
    chain_idx: usize,
    graph: &str,
    narrow_slot: usize,
    total_tokens: usize,
    base_fingerprint: ember_cuda::BatchFingerprint,
) -> ember_cuda::BatchFingerprint {
    if chain_idx == 0 {
        base_fingerprint
    } else {
        narrow_step_fingerprint(
            100usize.saturating_add(chain_idx),
            world_step,
            graph,
            &[narrow_slot],
            total_tokens.max(1),
        )
    }
}

/// One continuation `narrow-prefill*` / `narrow-terminal_prefill*` rung chained
/// directly behind a non-sampling [`NarrowPrefillRungInfo`] on the same lane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NarrowPrefillChainRung {
    pub(crate) graph: String,
    pub(crate) prompt_start: usize,
    pub(crate) prompt_end: usize,
    pub(crate) sample: bool,
    pub(crate) is_mtp: bool,
}

/// One pending narrow prefill rung ready on a lane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NarrowPrefillRungInfo {
    pub(crate) graph: String,
    pub(crate) prompt_start: usize,
    pub(crate) prompt_end: usize,
    pub(crate) complete: bool,
    pub(crate) sample: bool,
    pub(crate) is_mtp: bool,
    pub(crate) packable: bool,
    /// Subsequent contiguous `narrow-prefill*` / `narrow-terminal_prefill*`
    /// rungs on this lane eligible to chain immediately behind a non-sampling
    /// rung without intermediate stream syncs or cross-rank barriers.
    pub(crate) chain_tail: Vec<NarrowPrefillChainRung>,
}

/// Select which continuation rungs from `rung.chain_tail` may chain behind
/// `rung` in a single world-agreed `DualModeStepDecision::NarrowPrefill`.
///
/// - Never chains behind a sampling rung (`rung.sample == true`) or when no
///   continuation rungs were reported.
/// - When no mirrored decode lane is waiting (`!can_run_narrow_decode`) or
///   continuous decode interleaving is off (`!continuous`), chains up to
///   [`MAX_NARROW_PREFILL_CHAIN_TAIL`] contiguous chunks straight through the
///   terminal tail chunk.
/// - When active decoders are waiting in continuous mode, preserves decode ITL
///   by chaining ONLY a single terminal tail chunk (`[non-sample, terminal]`)
///   when `remaining_streak >= 2` and no other prefill lane competes, crediting
///   both rungs against `NARROW_MAX_PREFILL_STREAK` so decode runs immediately
///   afterward.
#[must_use]
pub(crate) fn select_narrow_prefill_chain(
    rung: &NarrowPrefillRungInfo,
    continuous: bool,
    can_run_narrow_decode: bool,
    remaining_streak: usize,
    other_prefill_lanes: usize,
) -> Vec<NarrowPrefillChainRung> {
    if rung.sample || rung.chain_tail.is_empty() {
        return Vec::new();
    }
    if !continuous || !can_run_narrow_decode {
        return rung
            .chain_tail
            .iter()
            .take(MAX_NARROW_PREFILL_CHAIN_TAIL)
            .cloned()
            .collect();
    }
    if remaining_streak >= 2
        && other_prefill_lanes == 0
        && rung.chain_tail.len() == 1
        && rung.chain_tail[0].sample
    {
        return rung.chain_tail.clone();
    }
    Vec::new()
}

/// One lane selected into a world-agreed multi-lane `narrow-packed_prefill*`
/// cohort launch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NarrowPackedPrefillLane {
    pub(crate) lane_id: u64,
    pub(crate) owner_rank: usize,
    pub(crate) narrow_slot: usize,
    pub(crate) prompt_start: usize,
    pub(crate) prompt_end: usize,
}

/// Predicted next Narrow prefill Engram lookahead emitted alongside
/// [`DualModeStepDecision::NarrowPackedPrefill`] so all `W` ranks
/// deterministically arm wave `k + 1` in lockstep while wave `k` runs on GPU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum NextNarrowPackedEngram {
    /// Next wave is another multi-lane `narrow-packed_prefill*` /
    /// `narrow-terminal_packed_prefill*` cohort (`>= 2` lanes): armed into
    /// one single `PrefetchSlot` via `prefetch_packed_prefill_lookahead`.
    Packed {
        graph: String,
        lanes: Vec<NarrowPackedPrefillLane>,
    },
    /// Next wave is a single-lane `narrow-prefill*` / `narrow-terminal_prefill*`
    /// rung (for example a lone remaining lane or prioritized terminal suffix):
    /// armed on both owner (`lane.prearmed`) and followers (`epoch.mirror_prearmed`).
    Single {
        lane_id: u64,
        owner_rank: usize,
        graph: String,
        prompt_start: usize,
        prompt_end: usize,
    },
}

/// Owner-rank sampler/budget/grammar metadata propagated to sibling ranks at
/// `Wide -> Narrow` and single-lane mirror boundaries so Phase-2c `restore*`
/// writes identical device sampler tables and world-monotonic `generation`
/// epochs across all `W` ranks.
#[derive(Clone, Debug)]
pub(crate) struct NarrowSamplerMeta {
    pub(crate) lane_id: u64,
    /// Fresh world-monotonic `Generation[narrow_slot]` epoch strictly greater
    /// than every rank's prior epoch on `narrow_slot` so Phase-2c `restore*`
    /// satisfies `_admission_validate` (`epoch > Generation[slot]`) on BOTH
    /// in-place/relocated owners and all `W - 1` peers.
    pub(crate) generation: i64,
    pub(crate) sampling: ember_core::stage::Sampling,
    pub(crate) budget: u32,
    pub(crate) eos_count: usize,
    pub(crate) grammar_mask: Option<Arc<[u32]>>,
}

/// Snapshot of one owned live lane reported by its `owner_rank` at a dual-mode
/// step boundary.
#[derive(Clone, Debug)]
pub(crate) struct DualModeLaneReport {
    pub(crate) lane_id: u64,
    pub(crate) owner_rank: usize,
    pub(crate) slot: usize,
    pub(crate) narrow_slot: Option<usize>,
    pub(crate) generation: i64,
    pub(crate) consumed_tokens: usize,
    pub(crate) pending_token: Option<u32>,
    pub(crate) penalties_active: bool,
    /// Populated only when transfer/mirroring or shared-sampling packed prefill
    /// requires it (`mode == Wide`, `!mirrored_on_peers`, or packable sampling
    /// prefill with shared sampling); `None` on steady Narrow decode rounds to
    /// avoid cloning stop strings and logit-bias vectors on every step.
    pub(crate) sampling: Option<ember_core::stage::Sampling>,
    pub(crate) budget: u32,
    pub(crate) eos_count: usize,
    pub(crate) grammar_mask: Option<Arc<[u32]>>,
    pub(crate) is_prefill: bool,
    pub(crate) next_narrow_prefill: Option<NarrowPrefillRungInfo>,
    /// `Some(is_mtp)` when this lane has already restored its full prompt on all
    /// `W` ranks and is waiting for a lockstep `narrow-resume*` launch.
    pub(crate) next_narrow_resume: Option<bool>,
    pub(crate) next_wide_prefill_graph: Option<String>,
    pub(crate) mirrored_on_peers: bool,
    pub(crate) is_spec_ready: bool,
    pub(crate) is_dense_ready: bool,
    pub(crate) spec_ceiling: usize,
    pub(crate) width_one: bool,
    /// Committed native-tool prefix for this narrow round (owned once, shared
    /// by all VP ranks); `grammar_mask` above is the independent slot grammar.
    pub(crate) mask: Option<Arc<crate::serve::MaskLane>>,
    pub(crate) block_digests: Arc<[BlockDigest]>,
    pub(crate) page_ids: Vec<u32>,
}

/// Announcement broadcast by `owner_rank` for a brand-new HTTP request admitted
/// while the fleet is executing in [`ExecutionMode::Narrow`].
#[derive(Clone, Debug)]
pub(crate) struct NarrowJoinAnnouncement {
    pub(crate) lane_id: u64,
    pub(crate) owner_rank: usize,
    pub(crate) owner_local_slot: usize,
    pub(crate) generation: i64,
    pub(crate) prompt_tokens: Arc<Vec<u32>>,
    pub(crate) prompt_blocks: Arc<[BlockDigest]>,
    /// Tokens already matched against `owner_rank`'s local `SessionCache`
    /// (`lane.resume.prefix_len`, including any `--exact-continue` partial tail).
    pub(crate) owner_local_prefix_len: usize,
    /// Snapshot ring row on `owner_rank` holding the matched local prefix
    /// (`lane.resume.prefix_slot`), if any.
    pub(crate) owner_local_snapshot_row: Option<usize>,
    /// Whole-block physical KV page IDs on `owner_rank` backing
    /// `0..(owner_local_prefix_len / page_tokens)`.
    pub(crate) owner_local_prefix_pages: Vec<u32>,
    /// True when `owner_rank` admitted a full-prompt `--exact-resume` hit
    /// (`restore*` + `resume*`, zero prefill rungs).
    pub(crate) owner_exact_resume: bool,
    pub(crate) sampling: ember_core::stage::Sampling,
    pub(crate) budget: u32,
    pub(crate) eos_count: usize,
    pub(crate) penalties_active: bool,
    pub(crate) is_mtp: bool,
    pub(crate) has_narrow_prefill: bool,
    pub(crate) grammar_mask: Option<Arc<[u32]>>,
}

/// World-agreed slot, monotonic device epoch, and optional cross-rank
/// checkpoint hydration assigned to a newly arrived narrow request.
#[derive(Clone, Debug)]
pub(crate) struct NarrowJoinAssignment {
    pub(crate) announcement: NarrowJoinAnnouncement,
    pub(crate) narrow_slot: usize,
    /// Fresh world-monotonic `Generation[narrow_slot]` epoch for this join.
    pub(crate) narrow_generation: i64,
    pub(crate) hydration: Option<CheckpointHydrationPlan>,
    pub(crate) hydration_src_snapshot_row: Option<usize>,
}

/// One active slot in a world-agreed narrow speculative or dense decode cohort.
#[derive(Clone, Debug)]
pub(crate) struct NarrowCohortSlot {
    pub(crate) lane_id: u64,
    pub(crate) owner_rank: usize,
    pub(crate) narrow_slot: usize,
    pub(crate) desired_tokens: usize,
    pub(crate) width_one: bool,
    pub(crate) mask: Option<Arc<crate::serve::MaskLane>>,
}

/// One active lane in a world-agreed batched `narrow-resume*` step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NarrowResumeLane {
    pub(crate) lane_id: u64,
    pub(crate) owner_rank: usize,
    pub(crate) narrow_slot: usize,
    pub(crate) is_mtp: bool,
}

/// Summary of the narrow speculative/decode/packed-prefill graphs available on
/// this boot (identical across all `W` ranks).
#[derive(Clone, Debug, Default)]
pub(crate) struct NarrowGraphMenu {
    pub(crate) split_pairs: Vec<NarrowSplitMenuEntry>,
    pub(crate) width1_graphs: Vec<(usize, String)>,
    pub(crate) dense_graphs: Vec<(usize, String)>,
    pub(crate) resume_graphs: Vec<(usize, String)>,
    pub(crate) resume_shared_sampling: bool,
    pub(crate) prefill_batches: Vec<crate::prefill_batch::BatchGraph>,
    pub(crate) prefill_batch_require: bool,
    pub(crate) prefill_shared_sampling: bool,
    pub(crate) has_narrow_prefill: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NarrowSplitMenuEntry {
    pub(crate) batch: usize,
    /// Phase-1 proposal verification width (`D + 1` for SA split catalogs, or
    /// `width` for standard non-SA split pairs). Phase-1 `speculative_prefix_limits`
    /// MUST stay `<= proposal_width` (`paged_batch.py:426`).
    pub(crate) proposal_width: usize,
    /// Phase-2 verifier width (`D + 1 + E` for SA split catalogs, used for KV
    /// lookahead headroom).
    pub(crate) width: usize,
    pub(crate) drafts: usize,
    pub(crate) packed: usize,
    pub(crate) proposal_graph: String,
    pub(crate) verify_graph: String,
}

impl NarrowGraphMenu {
    /// Pick the narrowest covering split `(proposal, verify)` pair for `lanes`
    /// and `desired_tokens`, preferring tightest `batch >= lanes` then tightest
    /// `packed >= desired_tokens`.
    #[must_use]
    pub(crate) fn select_split(
        &self,
        lanes: usize,
        desired_tokens: usize,
    ) -> Option<&NarrowSplitMenuEntry> {
        let wanted = lanes.max(1);
        let mut best_cover: Option<(
            (usize, bool, usize, std::cmp::Reverse<usize>, &str),
            &NarrowSplitMenuEntry,
        )> = None;
        let mut fallback: Option<((usize, usize, usize), &NarrowSplitMenuEntry)> = None;
        for e in &self.split_pairs {
            if e.batch >= wanted {
                let covers = e.packed >= desired_tokens;
                let key = (
                    e.batch,
                    !covers,
                    if covers {
                        e.packed
                    } else {
                        usize::MAX - e.packed
                    },
                    std::cmp::Reverse(e.width),
                    e.verify_graph.as_str(),
                );
                if best_cover.is_none_or(|(cur_key, _)| key < cur_key) {
                    best_cover = Some((key, e));
                }
            } else if best_cover.is_none() {
                let fkey = (e.batch, e.packed, e.width);
                if fallback.is_none_or(|(cur_key, _)| fkey >= cur_key) {
                    fallback = Some((fkey, e));
                }
            }
        }
        best_cover
            .map(|(_, e)| e)
            .or_else(|| fallback.map(|(_, e)| e))
    }

    /// Pick the narrowest covering width-1 speculative graph (`narrow-speculative{B}x1`),
    /// returning `(batch_capacity, graph_name)`; falls back to the largest graph.
    #[must_use]
    pub(crate) fn select_width1(&self, lanes: usize) -> Option<(usize, &str)> {
        let wanted = lanes.max(1);
        self.width1_graphs
            .iter()
            .filter(|(b, _)| *b >= wanted)
            .min_by_key(|(b, name)| (*b, name.as_str()))
            .or_else(|| self.width1_graphs.iter().max_by_key(|(b, _)| *b))
            .map(|(b, name)| (*b, name.as_str()))
    }

    /// Pick the narrowest covering dense decode graph (`narrow-decode{B}`),
    /// returning `(batch_capacity, graph_name)`; falls back to the largest graph.
    #[must_use]
    pub(crate) fn select_dense(&self, lanes: usize) -> Option<(usize, &str)> {
        let wanted = lanes.max(1);
        self.dense_graphs
            .iter()
            .filter(|(b, _)| *b >= wanted)
            .min_by_key(|(b, name)| (*b, name.as_str()))
            .or_else(|| self.dense_graphs.iter().max_by_key(|(b, _)| *b))
            .map(|(b, name)| (*b, name.as_str()))
    }

    /// Pick the narrowest covering exact-resume graph (`narrow-resume{B}`),
    /// returning `(batch_capacity, graph_name)`.
    #[must_use]
    pub(crate) fn select_resume(&self, lanes: usize) -> Option<(usize, &str)> {
        let wanted = lanes.max(1);
        self.resume_graphs
            .iter()
            .filter(|(b, _)| *b >= wanted)
            .min_by_key(|(b, name)| (*b, name.as_str()))
            .or_else(|| self.resume_graphs.iter().max_by_key(|(b, _)| *b))
            .map(|(b, name)| (*b, name.as_str()))
    }
}

/// Per-rank report submitted at every iteration of a dual-mode epoch.
#[derive(Clone, Debug, Default)]
pub(crate) struct DualModeRankReport {
    pub(crate) generation: u64,
    pub(crate) world_step: u64,
    pub(crate) rank: usize,
    pub(crate) lanes: Vec<DualModeLaneReport>,
    /// Total active owned lanes on this rank. Steady high-concurrency `Wide`
    /// steps (`local_active > enter_max_lanes`) elide per-lane
    /// [`DualModeLaneReport`] allocation while populating this count so
    /// [`Self::owned_lane_count`] stays exact with zero heap traffic.
    pub(crate) owned_lane_count: usize,
    pub(crate) new_joins: Vec<NarrowJoinAnnouncement>,
    /// Enrolled Narrow `lane_id`s whose owner retired them outside a narrow
    /// step outcome exchange (e.g., client disconnect or KV-grow failure);
    /// empty on steady rounds.
    pub(crate) retired_lanes: Vec<u64>,
    pub(crate) active_pages: usize,
    pub(crate) free_pages: usize,
    /// Unpinned KV pages immediately reclaimable on demand from follower
    /// `DualModePeerBlockCache` and idle `SessionCache` entries so warm caches
    /// never starve Narrow headroom or block `Wide -> Narrow`.
    pub(crate) reclaimable_pages: usize,
    pub(crate) pages_per_rank: usize,
    pub(crate) page_tokens: usize,
    /// Per-lane pre-launch KV lookahead (`draft_tokens + 1`, `>= 1`) used to
    /// price follower mirror page headroom before committing `NarrowJoin`.
    pub(crate) lookahead_tokens: usize,
    pub(crate) slot_capacity: usize,
    pub(crate) deferred_joins: usize,
    pub(crate) continuous: bool,
    pub(crate) phase1_ready: bool,
    /// Current rank-local `Serving::submission` sequence number, folded across
    /// all `W` ranks at every `agree_step` so asymmetric rank-local `snapshot*`
    /// rungs never desync `seq` / `completion_frame` on the next Narrow launch.
    pub(crate) submission: i64,
    pub(crate) cached_blocks: Arc<BTreeSet<BlockDigest>>,
    pub(crate) narrow_menu: Arc<NarrowGraphMenu>,
    pub(crate) mask_requires_wide: bool,
    pub(crate) mirror_kv_exhausted: bool,
    /// True when any active Narrow lane or mirror on this rank holds Host-VMM
    /// pages (`pid >= vram_limit`), blocking BAR1-only CP sharded-KV entry.
    pub(crate) sharded_kv_host_vmm_blocked: bool,
    /// Sharded-KV lane IDs whose owner-only VRAM page growth failed on this
    /// rank (`kv_pool` exhausted) so all `W` ranks retire them cleanly with
    /// `finish_reason = "length"` instead of triggering an OOM-widen wave abort.
    pub(crate) sharded_kv_exhausted_lanes: Vec<u64>,
    /// Actual grown `logical_pages` per active sharded-KV lane on each rank
    /// (includes decode/MTP lookahead pages), consumed by reassembly feasibility.
    pub(crate) sharded_logical_pages: BTreeMap<u64, usize>,
    /// True when `--exact-resume` is permitted on this boot so cross-rank
    /// parked full-prompt checkpoints may hydrate into `narrow-resume*`.
    pub(crate) exact_resume_enabled: bool,
    pub(crate) pending_host_returns: usize,
    /// Remaining uncached prefill work for already-enrolled lanes owned by this
    /// rank (populated only in `Narrow` or low-load `Wide` cohorts).
    pub(crate) owned_prefill_work: Vec<OwnedPrefillWork>,
    /// Effective Narrow prefill chunk capacity (`0` disables cold-prefill burst
    /// widen escalation, e.g. in minimal synthetic tests).
    pub(crate) prefill_chunk_tokens: usize,
    pub(crate) epoch_sync: Option<Arc<DpEpEpochSync>>,
    pub(crate) dual_mode: Option<Arc<DualModeWorldState>>,
}

impl DualModeRankReport {
    /// Total active owned lanes on this rank, falling back to `self.lanes.len()`
    /// for callers that populate `lanes` directly without setting
    /// `owned_lane_count`.
    #[inline]
    #[must_use]
    pub(crate) fn owned_lane_count(&self) -> usize {
        self.owned_lane_count.max(self.lanes.len())
    }
}

/// World-agreed decision returned by [`DualModeCohortSync::agree_step`].
#[derive(Clone, Debug)]
pub(crate) enum DualModeStepDecision {
    Done {
        generation: u64,
        world_step: u64,
    },
    WaitJoin {
        generation: u64,
        world_step: u64,
    },
    /// Stay in [`ExecutionMode::Wide`] and run the normal DP4-EP4 step loop.
    RunWideStep {
        generation: u64,
        world_step: u64,
    },
    /// Start overlapped Phase-1 background P2P mirroring on `p2p_stream`, then
    /// immediately execute this iteration's normal Wide DP4-EP4 step!
    BeginPhase1Mirror {
        generation: u64,
        world_step: u64,
        plan: Arc<WideToNarrowPlan>,
    },
    /// Abort in-flight Phase-1 mirror cleanly (releasing 100% of peer pages),
    /// then execute this iteration's normal Wide DP4-EP4 step.
    AbortPhase1Mirror {
        generation: u64,
        world_step: u64,
        reason: TransitionReason,
    },
    /// Quiesced wave boundary: reconcile Phase 1 against `live_lanes`, run
    /// Phase 2a D2D + world barrier + Phase 2b P2P + Phase 2c rank-local
    /// `restore*`, install `MirrorLane`s, and flip active mode to `Narrow`.
    CommitWideToNarrow {
        generation: u64,
        world_step: u64,
        plan: Arc<WideToNarrowPlan>,
        live_lanes: Vec<LiveCommitLane>,
        sampler_meta: Vec<NarrowSamplerMeta>,
        reason: TransitionReason,
    },
    /// Zero-copy, zero-pause `Narrow -> Wide` flip (`0 B, 0 ms`): drop all
    /// `MirrorLane`s (retaining whole prefix blocks in local `SessionCache`)
    /// and fall straight into this iteration's Wide DP4-EP4 step.
    WidenImmediate {
        generation: u64,
        world_step: u64,
        plan: Arc<NarrowToWidePlan>,
        reason: TransitionReason,
    },
    /// Enroll newly arrived narrow lanes on all `W` ranks (creating
    /// `MirrorLane`s on sibling ranks and hydrating any cross-rank parked
    /// checkpoint via P2P + `restore*`).
    NarrowJoin {
        generation: u64,
        world_step: u64,
        assignments: Vec<NarrowJoinAssignment>,
    },
    /// Execute one lockstep multi-lane `narrow-resume*` launch across all `W`
    /// ranks for exact full-prompt cache hits already hydrated by `NarrowJoin`.
    NarrowResume {
        generation: u64,
        world_step: u64,
        graph: String,
        lanes: Vec<NarrowResumeLane>,
        fingerprint: ember_cuda::BatchFingerprint,
    },
    /// Execute one lockstep multi-lane `narrow-packed_prefill*` /
    /// `narrow-terminal_packed_prefill*` cohort launch across all `W` ranks.
    NarrowPackedPrefill {
        generation: u64,
        world_step: u64,
        graph: String,
        sample: bool,
        is_mtp: bool,
        lanes: Vec<NarrowPackedPrefillLane>,
        /// Next Narrow prefill cohort or single-lane rung predicted across all
        /// `W` ranks so wave `k + 1`'s Deferred Engram gather overlaps wave `k`.
        next_engram: Option<NextNarrowPackedEngram>,
        fingerprint: ember_cuda::BatchFingerprint,
    },
    /// Execute one lockstep `narrow-prefill*` / `narrow-terminal_prefill*` rung
    /// (plus any eligible contiguous continuation `chain` rungs on the same
    /// lane) across all `W` ranks.
    NarrowPrefill {
        generation: u64,
        world_step: u64,
        lane_id: u64,
        owner_rank: usize,
        narrow_slot: usize,
        rung: NarrowPrefillRungInfo,
        chain: Vec<NarrowPrefillChainRung>,
        /// Next contiguous narrow prefill rung immediately following `chain`
        /// (if any), broadcast to all `W` ranks so BOTH owner and followers
        /// prearm chunk `8, 16, 24, ...` together while the chain's final rung
        /// executes on GPU.
        next_after_chain: Option<NarrowPrefillChainRung>,
        fingerprint: ember_cuda::BatchFingerprint,
    },
    /// Minimal first-graph fallback: package declares `narrow-*` decode/spec
    /// graphs without `narrow-prefill*` yet. `owner_rank` runs its wide prefill
    /// rung while sibling ranks participate zero-live in EP4.
    NarrowWidePrefill {
        generation: u64,
        world_step: u64,
        owner_rank: usize,
        lane_id: u64,
        narrow_slot: usize,
        graph: String,
        fingerprint: ember_cuda::BatchFingerprint,
    },
    /// Minimal first-graph fallback: mirror one newly wide-prefilled lane from
    /// `owner_rank` to its `W - 1` sibling ranks via P2P + Phase-2c `restore*`
    /// so subsequent decode rounds run on `narrow-*` graphs immediately.
    NarrowMirrorSingleLane {
        generation: u64,
        world_step: u64,
        plan: Arc<WideToNarrowPlan>,
        live_lane: LiveCommitLane,
        sampler_meta: NarrowSamplerMeta,
    },
    /// Execute one lockstep narrow speculative round (`narrow-packed-proposal*`
    /// -> `narrow-packed-verify*` or `narrow-speculative*x1`) across all `W` ranks.
    NarrowSpeculative {
        generation: u64,
        world_step: u64,
        proposal_graph: Option<String>,
        verify_graph: String,
        cohort: Vec<NarrowCohortSlot>,
        total_rows: usize,
        bypass_midpoint: bool,
        fingerprint: ember_cuda::BatchFingerprint,
    },
    /// Execute one lockstep narrow dense decode step (`narrow-decode*` or
    /// `cp{G}_decode*`) across all `W` ranks.
    NarrowDecode {
        generation: u64,
        world_step: u64,
        graph: String,
        cohort: Vec<NarrowCohortSlot>,
        fingerprint: ember_cuda::BatchFingerprint,
    },
    /// Zero-copy `0 ms` transition into `1 / W` page-striped CP sharded-KV
    /// decode (`owner(g) = g % group_size`): each rank keeps only its owned
    /// pages inside `[0..canonical_logical_pages)` and releases all non-owned
    /// and excess tail pages back to `kv_pool`.
    EnterShardedKvDecode {
        generation: u64,
        world_step: u64,
        group_size: usize,
        entries: Vec<(u64, usize)>,
    },
    /// Gracefully retire sharded-KV lanes that exhausted VRAM page growth
    /// (`finish_reason = "length"`, zero wave abort).
    RetireShardedKvOom {
        generation: u64,
        world_step: u64,
        lane_ids: Vec<u64>,
    },
    /// Zero-recompute BAR1 P2P reassembly restoring canonical `[0..P)` page
    /// tables on `owner_rank` (`widen_only = true`, chained immediately into
    /// `WidenImmediate` when `then_widen_reason.is_some()`) or on all `W`
    /// ranks (`widen_only = false`, returning to unsharded Narrow decode).
    ReassembleShardedKv {
        generation: u64,
        world_step: u64,
        lane_ids: Vec<u64>,
        widen_only: bool,
        then_widen_reason: Option<TransitionReason>,
    },
}

/// Per-rank post-step outcome report in Narrow mode: each owner publishes step
/// deltas (and updated VP grammar masks, if constrained) for its owned lanes,
/// plus its local `submission` high-water mark so all ranks stay on identical
/// completion frames.
#[derive(Clone, Debug, Default)]
pub(crate) struct DualModeOutcomeReport {
    pub(crate) rank: usize,
    pub(crate) outcomes: Vec<NarrowStepOutcome>,
    pub(crate) grammar_masks: Vec<(u64, Option<Arc<[u32]>>)>,
    pub(crate) max_submission: i64,
}

/// Merged post-step outcomes delivered identically to all `W` ranks.
#[derive(Clone, Debug, Default)]
pub(crate) struct DualModeOutcomeBatch {
    pub(crate) outcomes: Vec<NarrowStepOutcome>,
    pub(crate) grammar_masks: Vec<(u64, Option<Arc<[u32]>>)>,
    pub(crate) max_submission: i64,
}

/// Stored parked checkpoint entry for cross-rank burst-and-return hydration.
#[derive(Clone, Debug)]
pub(crate) struct ParkedCheckpointRecord {
    pub(crate) checkpoint: super::ParkedCheckpoint,
    pub(crate) snapshot_row: Option<usize>,
    pub(crate) snapshot_source: Option<super::p2p_transfer::PeerStateRowSource>,
}

impl std::borrow::Borrow<super::ParkedCheckpoint> for ParkedCheckpointRecord {
    fn borrow(&self) -> &super::ParkedCheckpoint {
        &self.checkpoint
    }
}

/// Mutable world-level narrow coordination state protected under one mutex.
pub(crate) struct DualModeLiveCoordinatorState {
    active_phase1_plan: Option<Arc<WideToNarrowPlan>>,
    pub(crate) parked_checkpoints: ParkedCheckpointStore,
}

impl Default for DualModeLiveCoordinatorState {
    fn default() -> Self {
        Self {
            active_phase1_plan: None,
            parked_checkpoints: ParkedCheckpointStore::new(MAX_PARKED_CHECKPOINTS),
        }
    }
}

impl DualModeLiveCoordinatorState {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn register_parked_checkpoint(
        &mut self,
        owner_rank: usize,
        parked_tokens: usize,
        block_digests: Vec<BlockDigest>,
        tail_tokens: Vec<u32>,
        page_ids: Vec<u32>,
        snapshot_row: Option<usize>,
        snapshot_source: Option<super::p2p_transfer::PeerStateRowSource>,
    ) -> (u64, Option<u64>) {
        self.parked_checkpoints.register_with_source(
            owner_rank,
            parked_tokens,
            block_digests,
            tail_tokens,
            page_ids,
            snapshot_row,
            snapshot_source,
        )
    }

    pub(crate) fn retain_rank_parked_checkpoint_ids(
        &mut self,
        owner_rank: usize,
        live_ids: &HashSet<u64>,
    ) {
        self.parked_checkpoints
            .retain_rank_ids(owner_rank, live_ids);
    }

    pub(crate) fn remove_rank_parked_checkpoint_ids(
        &mut self,
        owner_rank: usize,
        ids: &[u64],
    ) -> usize {
        self.parked_checkpoints
            .remove_checkpoint_ids_for_rank(owner_rank, ids)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lookup_hydration<S>(
        &mut self,
        prompt_blocks: &[BlockDigest],
        prompt_tokens: usize,
        prompt_token_ids: Option<&[u32]>,
        world_size: usize,
        peer_cached_blocks: &[S],
        peer_free_pages: &[usize],
        geometry: TransferGeometry,
        allow_exact_resume: bool,
    ) -> Result<Option<(CheckpointHydrationPlan, Option<usize>)>>
    where
        S: std::borrow::Borrow<BTreeSet<BlockDigest>>,
    {
        self.parked_checkpoints.lookup_hydration(
            prompt_blocks,
            prompt_tokens,
            prompt_token_ids,
            world_size,
            peer_cached_blocks,
            peer_free_pages,
            geometry,
            allow_exact_resume,
        )
    }

    pub(crate) fn set_active_phase1_plan(&mut self, plan: Option<Arc<WideToNarrowPlan>>) {
        self.active_phase1_plan = plan;
    }

    pub(crate) fn active_phase1_plan(&self) -> Option<Arc<WideToNarrowPlan>> {
        self.active_phase1_plan.clone()
    }

    pub(crate) fn take_active_phase1_plan(&mut self) -> Option<Arc<WideToNarrowPlan>> {
        self.active_phase1_plan.take()
    }

    #[must_use]
    pub(crate) fn parked_checkpoints(&self) -> &ParkedCheckpointStore {
        &self.parked_checkpoints
    }

    pub(crate) fn parked_checkpoints_mut(&mut self) -> &mut ParkedCheckpointStore {
        &mut self.parked_checkpoints
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lookup_wide_peer_candidate(
        &mut self,
        dst_rank: usize,
        prompt_blocks: &[BlockDigest],
        prompt_tokens: usize,
        prompt_token_ids: Option<&[u32]>,
        world_size: usize,
        page_tokens: usize,
        local_hit_tokens: usize,
        min_gain_tokens: usize,
        dst_cached_blocks: &BTreeSet<BlockDigest>,
        allow_exact_resume: bool,
    ) -> Result<Option<WidePeerCandidate>> {
        self.parked_checkpoints.lookup_wide_peer_candidate(
            dst_rank,
            prompt_blocks,
            prompt_tokens,
            prompt_token_ids,
            world_size,
            page_tokens,
            local_hit_tokens,
            min_gain_tokens,
            dst_cached_blocks,
            allow_exact_resume,
        )
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn pin_parked_checkpoint(
        &mut self,
        checkpoint_id: u64,
    ) -> Option<ParkedCheckpointRecord> {
        self.parked_checkpoints.pin_checkpoint(checkpoint_id)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn unpin_parked_checkpoint(&mut self, checkpoint_id: u64) -> bool {
        self.parked_checkpoints.unpin_checkpoint(checkpoint_id)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[must_use]
    pub(crate) fn is_parked_slot_pinned(&self, owner_rank: usize, snapshot_row: usize) -> bool {
        self.parked_checkpoints
            .is_rank_slot_pinned(owner_rank, snapshot_row)
    }

    #[must_use]
    pub(crate) fn pinned_snapshot_rows_for_rank(&self, owner_rank: usize) -> Vec<usize> {
        self.parked_checkpoints
            .pinned_snapshot_rows_for_rank(owner_rank)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn try_retire_parked_slot_for_eviction(
        &mut self,
        owner_rank: usize,
        snapshot_row: usize,
    ) -> EvictionRetireOutcome {
        self.parked_checkpoints
            .try_retire_for_eviction(owner_rank, snapshot_row)
    }

    pub(crate) fn try_retire_all_parked_for_rank(
        &mut self,
        owner_rank: usize,
    ) -> EvictionRetireOutcome {
        self.parked_checkpoints.try_retire_all_for_rank(owner_rank)
    }

    pub(crate) fn retire_refused_parked_checkpoint(
        &mut self,
        checkpoint_id: u64,
    ) -> Option<(usize, Option<usize>)> {
        self.parked_checkpoints
            .retire_refused_checkpoint(checkpoint_id)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[must_use]
    pub(crate) fn pinned_parked_checkpoint_count(&self) -> usize {
        self.parked_checkpoints.pinned_count()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[must_use]
    pub(crate) fn active_parked_pin_ref_count(&self) -> usize {
        self.parked_checkpoints.active_pin_ref_count()
    }

    #[must_use]
    pub(crate) fn parked_checkpoint_count(&self) -> usize {
        self.parked_checkpoints.len()
    }
}

/// Per-rank Phase-2 synchronization payload used at snapshot-sealed `Wide -> Narrow`
/// barriers: publishes owner Phase-2a snapshot ring rows (`lane_id -> snapshot_row`)
/// before Phase-2b P2P and synchronizes the world max `submission` sequence after
/// Phase-2c rank-local `restore*` so all `W` ranks enter narrow lockstep on the exact
/// same completion frame.
#[derive(Clone, Debug, Default)]
pub(crate) struct Phase2SyncReport {
    pub(crate) snapshot_rows: Vec<(u64, usize)>,
    pub(crate) max_submission: i64,
    /// Narrow slots whose rank-local `restore*` was refused on this rank
    /// during `apply_narrow_joins` (empty on normal healthy joins and on
    /// `Wide -> Narrow` Phase-2 syncs).
    pub(crate) refused_narrow_slots: Vec<usize>,
    /// Per-slot local epoch high-water marks `(narrow_slot, max_epoch)`
    /// reported by each rank during `apply_narrow_joins` so `merge_phase2_sync`
    /// derives one world-identical, strictly greater fallback epoch per refused
    /// narrow slot.
    pub(crate) slot_epoch_floors: Vec<(usize, i64)>,
}

impl Phase2SyncReport {
    pub(crate) fn new(snapshot_rows: Vec<(u64, usize)>, max_submission: i64) -> Self {
        Self {
            snapshot_rows,
            max_submission,
            refused_narrow_slots: Vec::new(),
            slot_epoch_floors: Vec::new(),
        }
    }
}

/// World-merged Phase-2 synchronization payload delivered identically to all `W` ranks.
#[derive(Clone, Debug, Default)]
pub(crate) struct Phase2SyncBatch {
    pub(crate) snapshot_rows: BTreeMap<u64, usize>,
    pub(crate) max_submission: i64,
    /// World-agreed union of refused `NarrowJoin` slots paired with a fresh
    /// strictly greater, world-identical fallback `Generation[slot]` epoch
    /// `(narrow_slot, fallback_generation)`, sorted by `narrow_slot`.
    pub(crate) refused_narrow_slots: Vec<(usize, i64)>,
}

/// Cache-line-padded atomic counter so per-rank dual-mode barrier keys never
/// false-share across worker cores.
#[repr(align(64))]
struct PaddedAtomicU64(AtomicU64);

#[path = "narrow_sa_midpoint.rs"]
mod narrow_sa_midpoint;
#[path = "scalar_gate.rs"]
mod scalar_gate;

use narrow_sa_midpoint::NarrowSaMidpointBoard;
pub(crate) use narrow_sa_midpoint::NarrowSaMidpointDecision;
use scalar_gate::DualModeScalarGate;

/// Lockstep rendezvous boards owned by `RankWorld` for dual-mode serving.
pub(crate) struct DualModeCohortSync {
    step_board: Arc<PlanBoard<DualModeRankReport, DualModeStepDecision>>,
    step_keys: Vec<PaddedAtomicU64>,
    outcome_board: Arc<PlanBoard<DualModeOutcomeReport, DualModeOutcomeBatch>>,
    outcome_keys: Vec<PaddedAtomicU64>,
    barrier_gate: DualModeScalarGate,
    barrier_keys: Vec<PaddedAtomicU64>,
    phase2_board: Arc<PlanBoard<Phase2SyncReport, Phase2SyncBatch>>,
    phase2_keys: Vec<PaddedAtomicU64>,
    split_verify_gate: DualModeScalarGate,
    split_verify_keys: Vec<PaddedAtomicU64>,
    sa_midpoint_board: NarrowSaMidpointBoard,
    sa_midpoint_keys: Vec<PaddedAtomicU64>,
    narrow_split_depth: Mutex<crate::mtp_serve::split_depth::SplitDepthController>,
    live_state: Mutex<DualModeLiveCoordinatorState>,
}

impl DualModeCohortSync {
    pub(crate) fn new(
        degree: usize,
        timeout: Duration,
        progress: Option<Arc<ProgressClock>>,
    ) -> Self {
        let make_keys = || {
            (0..degree)
                .map(|_| PaddedAtomicU64(AtomicU64::new(0)))
                .collect()
        };
        Self {
            step_board: PlanBoard::with_progress(
                degree,
                timeout,
                decide_dual_mode_step,
                progress.clone(),
            ),
            step_keys: make_keys(),
            outcome_board: PlanBoard::with_progress(
                degree,
                timeout,
                merge_dual_mode_outcomes,
                progress.clone(),
            ),
            outcome_keys: make_keys(),
            barrier_gate: DualModeScalarGate::new(
                "dual-mode world barrier",
                degree,
                timeout,
                progress.clone(),
            ),
            barrier_keys: make_keys(),
            phase2_board: PlanBoard::with_progress(
                degree,
                timeout,
                merge_phase2_sync,
                progress.clone(),
            ),
            phase2_keys: make_keys(),
            split_verify_gate: DualModeScalarGate::new(
                "narrow split verify agreement",
                degree,
                timeout,
                progress.clone(),
            ),
            split_verify_keys: make_keys(),
            sa_midpoint_board: NarrowSaMidpointBoard::new(degree, timeout, progress),
            sa_midpoint_keys: make_keys(),
            narrow_split_depth: Mutex::new(
                crate::mtp_serve::split_depth::SplitDepthController::new(),
            ),
            live_state: Mutex::new(DualModeLiveCoordinatorState::default()),
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn step_rounds(&self) -> u64 {
        self.step_keys
            .first()
            .map_or(0, |k| k.0.load(Ordering::Relaxed))
    }

    pub(crate) fn abort(&self, reason: String) {
        self.step_board.abort(reason.clone());
        self.outcome_board.abort(reason.clone());
        self.barrier_gate.abort(reason.clone());
        self.phase2_board.abort(reason.clone());
        self.split_verify_gate.abort(reason.clone());
        self.sa_midpoint_board.abort(reason);
    }

    pub(crate) fn agree_step(
        &self,
        rank: usize,
        mut report: DualModeRankReport,
        epoch_sync: Arc<DpEpEpochSync>,
        dual_mode: Arc<DualModeWorldState>,
    ) -> Result<Arc<DualModeStepDecision>> {
        ensure!(
            rank < self.step_keys.len(),
            "rank {rank} outside dual-mode step_keys {}",
            self.step_keys.len()
        );
        let key = self.step_keys[rank]
            .0
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1);
        report.world_step = key;
        if rank == 0 {
            report.epoch_sync = Some(epoch_sync);
            report.dual_mode = Some(dual_mode);
        }
        self.step_board.report(rank, key, report)
    }

    pub(crate) fn exchange_outcomes(
        &self,
        rank: usize,
        report: DualModeOutcomeReport,
    ) -> Result<Arc<DualModeOutcomeBatch>> {
        ensure!(
            rank < self.outcome_keys.len(),
            "rank {rank} outside dual-mode outcome_keys {}",
            self.outcome_keys.len()
        );
        let key = self.outcome_keys[rank]
            .0
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1);
        self.outcome_board.report(rank, key, report)
    }

    /// Abortable lockstep world barrier used between Phase 2a D2D slot
    /// evacuation and Phase 2b inter-rank P2P copies.
    pub(crate) fn world_barrier(&self, rank: usize) -> Result<()> {
        ensure!(
            rank < self.barrier_keys.len(),
            "rank {rank} outside dual-mode barrier_keys {}",
            self.barrier_keys.len()
        );
        let key = self.barrier_keys[rank]
            .0
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1);
        let agreed = self.barrier_gate.agree_u64(rank, key, key)?;
        ensure!(
            agreed == key,
            "dual-mode Phase-2a barrier epoch mismatch: local {key} vs agreed {agreed}"
        );
        Ok(())
    }

    /// Abortable lockstep Phase-2 metadata exchange barrier (publishes owner
    /// Phase-2a snapshot ring rows and/or synchronizes max submission sequence).
    pub(crate) fn exchange_phase2_sync(
        &self,
        rank: usize,
        report: Phase2SyncReport,
    ) -> Result<Arc<Phase2SyncBatch>> {
        ensure!(
            rank < self.phase2_keys.len(),
            "rank {rank} outside dual-mode phase2_keys {}",
            self.phase2_keys.len()
        );
        let key = self.phase2_keys[rank]
            .0
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1);
        self.phase2_board.report(rank, key, report)
    }

    /// Lockstep narrow split midpoint agreement: rank 0 reports its chosen
    /// Phase-2 `packed` verifier capacity (`Some(packed)`), followers report
    /// `None`, and all `W` ranks receive the exact same `packed > 0`.
    pub(crate) fn agree_narrow_split_verify(
        &self,
        rank: usize,
        leader_packed: Option<usize>,
    ) -> Result<usize> {
        ensure!(
            rank < self.split_verify_keys.len(),
            "rank {rank} outside dual-mode split_verify_keys {}",
            self.split_verify_keys.len()
        );
        let key = self.split_verify_keys[rank]
            .0
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1);
        let agreed =
            self.split_verify_gate
                .agree_u64(rank, key, leader_packed.unwrap_or(0) as u64)? as usize;
        ensure!(
            agreed > 0,
            "narrow split verify agreement received no positive leader packed capacity"
        );
        Ok(agreed)
    }

    /// Fused single-wakeup Narrow TP4 SA midpoint exchange + verifier/length
    /// agreement: followers submit owned rows once and wait once while rank 0
    /// merges rows, executes `leader_decide(&batch)`, and broadcasts one shared
    /// [`NarrowSaMidpointDecision`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn agree_narrow_sa_midpoint<F>(
        &self,
        rank: usize,
        cohort_len: usize,
        prop_depth: usize,
        sa_ext_depth: usize,
        owned_rows: Vec<crate::mtp_serve::sa_tail::NarrowSaOwnedRow>,
        leader_decide: F,
    ) -> Result<Arc<NarrowSaMidpointDecision>>
    where
        F: FnOnce(
            &crate::mtp_serve::sa_tail::NarrowSaMergedBatch,
        ) -> Result<(usize, Vec<u8>, Vec<u8>)>,
    {
        ensure!(
            rank < self.sa_midpoint_keys.len(),
            "rank {rank} outside dual-mode sa_midpoint_keys {}",
            self.sa_midpoint_keys.len()
        );
        let key = self.sa_midpoint_keys[rank]
            .0
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1);
        self.sa_midpoint_board.agree(
            rank,
            key,
            cohort_len,
            prop_depth,
            sa_ext_depth,
            owned_rows,
            leader_decide,
        )
    }

    /// Borrow the process-wide narrow [`SplitDepthController`] (strictly
    /// isolated from Wide DP-EP's `Serving::mtp_split_depth` so TP4-Attention
    /// narrow timings and DP4-Attention wide timings never mix).
    pub(crate) fn with_narrow_split_depth<R>(
        &self,
        f: impl FnOnce(&mut crate::mtp_serve::split_depth::SplitDepthController) -> R,
    ) -> R {
        let mut guard = self
            .narrow_split_depth
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        f(&mut guard)
    }

    pub(crate) fn with_live_state<R>(
        &self,
        f: impl FnOnce(&mut DualModeLiveCoordinatorState) -> R,
    ) -> R {
        let mut guard = self
            .live_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        f(&mut guard)
    }
}

fn merge_phase2_sync(reports: &[Phase2SyncReport]) -> Phase2SyncBatch {
    let mut snapshot_rows = BTreeMap::new();
    let mut max_submission = 0i64;
    let mut any_refused = false;
    for r in reports {
        for &(lane_id, row) in &r.snapshot_rows {
            snapshot_rows.insert(lane_id, row);
        }
        max_submission = max_submission.max(r.max_submission);
        if !r.refused_narrow_slots.is_empty() {
            any_refused = true;
        }
    }
    let refused_narrow_slots = if any_refused {
        let mut refused = BTreeSet::new();
        for r in reports {
            for &slot in &r.refused_narrow_slots {
                refused.insert(slot);
            }
        }
        let mut floors: BTreeMap<usize, i64> = BTreeMap::new();
        for r in reports {
            for &(slot, epoch) in &r.slot_epoch_floors {
                if refused.contains(&slot) {
                    let entry = floors.entry(slot).or_insert(0);
                    if epoch > *entry {
                        *entry = epoch;
                    }
                }
            }
        }
        refused
            .into_iter()
            .map(|slot| {
                let floor = floors.get(&slot).copied().unwrap_or(0);
                (slot, floor.saturating_add(1).max(1))
            })
            .collect()
    } else {
        Vec::new()
    };
    Phase2SyncBatch {
        snapshot_rows,
        max_submission,
        refused_narrow_slots,
    }
}

fn merge_dual_mode_outcomes(reports: &[DualModeOutcomeReport]) -> DualModeOutcomeBatch {
    let total_outcomes: usize = reports.iter().map(|r| r.outcomes.len()).sum();
    let total_masks: usize = reports.iter().map(|r| r.grammar_masks.len()).sum();
    let mut outcomes = Vec::with_capacity(total_outcomes);
    let mut grammar_masks = Vec::with_capacity(total_masks);
    let mut max_submission = 0i64;
    for r in reports {
        outcomes.extend(r.outcomes.iter().cloned());
        grammar_masks.extend(r.grammar_masks.iter().cloned());
        max_submission = max_submission.max(r.max_submission);
    }
    DualModeOutcomeBatch {
        outcomes,
        grammar_masks,
        max_submission,
    }
}

const MAX_INLINE_RANKS: usize = 16;
const INLINE_SLOT_WORDS: usize = 8; // 512 slots inline
const INLINE_LANE_HASH_CAP: usize = 64; // holds up to 32 lanes at <=50% load inline

/// Stack-backed per-rank buffer (`<= 16` ranks inline, heap spill above 16)
/// eliminating per-step `Vec` allocations across DP2/DP4/DP8/DP16 worlds.
enum RankBuf<T> {
    Inline {
        data: [T; MAX_INLINE_RANKS],
        len: usize,
    },
    Heap(Vec<T>),
}

impl<T: Copy> RankBuf<T> {
    #[inline]
    fn from_fn(len: usize, default: T, mut f: impl FnMut(usize) -> T) -> Self {
        if len <= MAX_INLINE_RANKS {
            let mut data = [default; MAX_INLINE_RANKS];
            for (i, slot) in data.iter_mut().take(len).enumerate() {
                *slot = f(i);
            }
            Self::Inline { data, len }
        } else {
            let mut v = Vec::with_capacity(len);
            for i in 0..len {
                v.push(f(i));
            }
            Self::Heap(v)
        }
    }

    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Inline { data, len } => &data[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::Inline { data, len } => &mut data[..*len],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }
}

/// Dense bitset with an `O(1)`-amortized monotonic `trailing_zeros` cursor for
/// lowest-free narrow-slot assignment over `0..limit`.
///
/// Uses an inline `[u64; 8]` (512 slots) before spilling to heap. Callers bound
/// `limit` by `cap.min(existing_lanes + total_joins)` (pigeonhole bound), so
/// even synthetic `usize::MAX` capacities allocate only `O(lanes + joins)` words.
struct DenseSlotBitset {
    inline: [u64; INLINE_SLOT_WORDS],
    heap: Vec<u64>,
    limit: usize,
    next_word: usize,
}

impl DenseSlotBitset {
    #[inline]
    fn new(limit: usize) -> Self {
        let words = limit.div_ceil(64);
        let heap = if words > INLINE_SLOT_WORDS {
            vec![0u64; words]
        } else {
            Vec::new()
        };
        Self {
            inline: [0u64; INLINE_SLOT_WORDS],
            heap,
            limit,
            next_word: 0,
        }
    }

    #[inline]
    fn words(&self) -> &[u64] {
        if self.heap.is_empty() {
            &self.inline[..self.limit.div_ceil(64)]
        } else {
            &self.heap
        }
    }

    #[inline]
    fn words_mut(&mut self) -> &mut [u64] {
        if self.heap.is_empty() {
            let n = self.limit.div_ceil(64);
            &mut self.inline[..n]
        } else {
            &mut self.heap
        }
    }

    #[inline]
    fn mark_used(&mut self, slot: usize) {
        if slot < self.limit {
            self.words_mut()[slot >> 6] |= 1u64 << (slot & 63);
        }
    }

    /// Find and claim the lowest unoccupied slot in `0..self.limit`.
    #[inline]
    fn alloc_lowest_free(&mut self) -> Option<usize> {
        let words_len = self.words().len();
        while self.next_word < words_len {
            let w = self.words()[self.next_word];
            let free = !w;
            if free != 0 {
                let bit = free.trailing_zeros() as usize;
                let slot = (self.next_word << 6) | bit;
                if slot >= self.limit {
                    return None;
                }
                let word_idx = self.next_word;
                self.words_mut()[word_idx] = w | (1u64 << bit);
                return Some(slot);
            }
            self.next_word += 1;
        }
        None
    }
}

#[inline]
fn live_hash_seed() -> u64 {
    static SEED: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *SEED.get_or_init(|| {
        use std::hash::{BuildHasher, Hasher};
        std::collections::hash_map::RandomState::new()
            .build_hasher()
            .finish()
    })
}

#[inline]
fn mix_lane_id(id: u64, seed: u64) -> usize {
    let mut x = (id ^ seed).wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (x ^ (x >> 31)) as usize
}

/// Stack-backed open-addressed `u64` set (`<= 32` entries inline, heap spill
/// above) with an explicit `has_zero` flag so `lane_id == 0` is stored cleanly
/// while `0` acts as the empty table sentinel.
struct LaneIdSet {
    inline: [u64; INLINE_LANE_HASH_CAP],
    heap: Vec<u64>,
    has_zero: bool,
    seed: u64,
}

impl LaneIdSet {
    fn with_expected(expected: usize) -> Self {
        let cap = expected
            .saturating_mul(2)
            .checked_next_power_of_two()
            .expect("lane count must fit in a power-of-two open-addressed table")
            .max(INLINE_LANE_HASH_CAP);
        debug_assert!(cap > expected);
        let heap = if cap > INLINE_LANE_HASH_CAP {
            vec![0u64; cap]
        } else {
            Vec::new()
        };
        Self {
            inline: [0u64; INLINE_LANE_HASH_CAP],
            heap,
            has_zero: false,
            seed: live_hash_seed(),
        }
    }

    #[inline]
    fn table(&self) -> &[u64] {
        if self.heap.is_empty() {
            &self.inline
        } else {
            &self.heap
        }
    }

    #[inline]
    fn table_mut(&mut self) -> &mut [u64] {
        if self.heap.is_empty() {
            &mut self.inline
        } else {
            &mut self.heap
        }
    }

    #[inline]
    fn insert(&mut self, id: u64) {
        if id == 0 {
            self.has_zero = true;
            return;
        }
        let seed = self.seed;
        let table = self.table_mut();
        let mask = table.len() - 1;
        let mut idx = mix_lane_id(id, seed) & mask;
        loop {
            let cur = table[idx];
            if cur == 0 {
                table[idx] = id;
                return;
            }
            if cur == id {
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn contains(&self, id: u64) -> bool {
        if id == 0 {
            return self.has_zero;
        }
        let table = self.table();
        let mask = table.len() - 1;
        let mut idx = mix_lane_id(id, self.seed) & mask;
        loop {
            let cur = table[idx];
            if cur == 0 {
                return false;
            }
            if cur == id {
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }
}

/// Stack-backed open-addressed `u64 -> usize` map (`<= 32` entries inline, heap
/// spill above) for `CommitWideToNarrow` cursor slot resolution.
struct LaneSlotMap {
    inline: [(u64, usize); INLINE_LANE_HASH_CAP],
    heap: Vec<(u64, usize)>,
    zero_slot: Option<usize>,
    seed: u64,
}

impl LaneSlotMap {
    fn with_expected(expected: usize) -> Self {
        let cap = expected
            .saturating_mul(2)
            .checked_next_power_of_two()
            .expect("lane count must fit in a power-of-two open-addressed map")
            .max(INLINE_LANE_HASH_CAP);
        debug_assert!(cap > expected);
        let heap = if cap > INLINE_LANE_HASH_CAP {
            vec![(0u64, 0usize); cap]
        } else {
            Vec::new()
        };
        Self {
            inline: [(0u64, 0usize); INLINE_LANE_HASH_CAP],
            heap,
            zero_slot: None,
            seed: live_hash_seed(),
        }
    }

    #[inline]
    fn table(&self) -> &[(u64, usize)] {
        if self.heap.is_empty() {
            &self.inline
        } else {
            &self.heap
        }
    }

    #[inline]
    fn table_mut(&mut self) -> &mut [(u64, usize)] {
        if self.heap.is_empty() {
            &mut self.inline
        } else {
            &mut self.heap
        }
    }

    #[inline]
    fn insert(&mut self, id: u64, slot: usize) {
        if id == 0 {
            self.zero_slot = Some(slot);
            return;
        }
        let seed = self.seed;
        let table = self.table_mut();
        let mask = table.len() - 1;
        let mut idx = mix_lane_id(id, seed) & mask;
        loop {
            let (cur, _) = table[idx];
            if cur == 0 || cur == id {
                table[idx] = (id, slot);
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn get(&self, id: u64) -> Option<usize> {
        if id == 0 {
            return self.zero_slot;
        }
        let table = self.table();
        let mask = table.len() - 1;
        let mut idx = mix_lane_id(id, self.seed) & mask;
        loop {
            let (cur, slot) = table[idx];
            if cur == 0 {
                return None;
            }
            if cur == id {
                return Some(slot);
            }
            idx = (idx + 1) & mask;
        }
    }
}

/// Build a peer hydration plan from `owner_rank`'s already-verified local
/// prefix cache hit (`owner_local_prefix_len`, including any `--exact-continue`
/// partial tail packed in `owner_local_snapshot_row`), checking peer KV page
/// headroom before committing.
fn plan_owner_local_prefix_hydration(
    ann: &NarrowJoinAnnouncement,
    world_size: usize,
    peer_cached: &[&BTreeSet<BlockDigest>],
    peer_free: &[usize],
    geometry: TransferGeometry,
    allow_exact_resume: bool,
) -> Option<(CheckpointHydrationPlan, Option<usize>)> {
    let hit_tokens = ann.owner_local_prefix_len;
    let is_exact_full = hit_tokens == ann.prompt_tokens.len();
    if hit_tokens == 0
        || hit_tokens > ann.prompt_tokens.len()
        || (is_exact_full && !allow_exact_resume)
    {
        return None;
    }
    let page_tokens = geometry.page_tokens.max(1);
    let hit_blocks = hit_tokens / page_tokens;
    let needs_tail_page = !hit_tokens.is_multiple_of(page_tokens);
    let src_row = ann.owner_local_snapshot_row;
    if (needs_tail_page || hit_blocks == 0 || is_exact_full) && src_row.is_none() {
        return None;
    }
    if ann.owner_local_prefix_pages.len() < hit_blocks || ann.prompt_blocks.len() < hit_blocks {
        return None;
    }

    let peer_count = world_size.saturating_sub(usize::from(ann.owner_rank < world_size));
    let any_cached = (0..world_size).any(|r| r != ann.owner_rank && !peer_cached[r].is_empty());
    let mut cached_page_binds = if any_cached {
        Vec::with_capacity(hit_blocks.min(64))
    } else {
        Vec::new()
    };
    let mut page_copies = Vec::with_capacity(if any_cached {
        hit_blocks.saturating_mul(peer_count).min(256)
    } else {
        hit_blocks.saturating_mul(peer_count)
    });
    let mut prefix_reused_pages = 0usize;
    let mut total_tx = 0u64;
    let mut max_peer_rx = 0u64;
    let mut snapshot_copies = 0usize;
    let pb = geometry.page_bytes as u64;
    let sb = geometry.state_row_bytes as u64;
    let tail_need = usize::from(needs_tail_page);

    for dst_rank in 0..world_size {
        if dst_rank == ann.owner_rank {
            continue;
        }
        let peer_set = peer_cached[dst_rank];
        let mut needed = tail_need;
        let mut peer_rx = 0u64;
        if peer_set.is_empty() {
            needed += hit_blocks;
            if needed > peer_free[dst_rank] {
                return None;
            }
            for block_index in 0..hit_blocks {
                page_copies.push(PeerPageCopy {
                    lane_id: ann.lane_id,
                    src_rank: ann.owner_rank,
                    dst_rank,
                    block_index,
                    src_page_id: ann.owner_local_prefix_pages[block_index],
                    bytes: geometry.page_bytes,
                });
                total_tx = total_tx.saturating_add(pb);
                peer_rx = peer_rx.saturating_add(pb);
            }
        } else {
            for block_index in 0..hit_blocks {
                let block_digest = ann.prompt_blocks[block_index];
                if peer_set.contains(&block_digest) {
                    cached_page_binds.push(PeerCachedPageBind {
                        lane_id: ann.lane_id,
                        dst_rank,
                        block_index,
                        block_digest,
                    });
                    prefix_reused_pages += 1;
                } else {
                    needed += 1;
                    if needed > peer_free[dst_rank] {
                        return None;
                    }
                    page_copies.push(PeerPageCopy {
                        lane_id: ann.lane_id,
                        src_rank: ann.owner_rank,
                        dst_rank,
                        block_index,
                        src_page_id: ann.owner_local_prefix_pages[block_index],
                        bytes: geometry.page_bytes,
                    });
                    total_tx = total_tx.saturating_add(pb);
                    peer_rx = peer_rx.saturating_add(pb);
                }
            }
            if needed > peer_free[dst_rank] {
                return None;
            }
        }
        if src_row.is_some() {
            snapshot_copies += 1;
            total_tx = total_tx.saturating_add(sb);
            peer_rx = peer_rx.saturating_add(sb);
        }
        max_peer_rx = max_peer_rx.max(peer_rx);
    }

    let bottleneck_bytes = max_peer_rx.max(total_tx);
    let estimated_us = geometry.bytes_to_us(bottleneck_bytes);
    Some((
        CheckpointHydrationPlan {
            checkpoint_id: ann.lane_id,
            source_rank: ann.owner_rank,
            hit_blocks,
            hit_tokens,
            prefix_reused_pages,
            cached_page_binds,
            page_copies,
            snapshot_copies,
            total_bytes: total_tx,
            bottleneck_bytes,
            estimated_us,
        },
        src_row,
    ))
}

fn decide_dual_mode_step(reports: &[DualModeRankReport]) -> DualModeStepDecision {
    let decision = decide_dual_mode_step_inner(reports);
    if let Some(dm) = reports.first().and_then(|r| r.dual_mode.as_ref()) {
        dm.cp_sharded_kv().maybe_intercept_widen(decision)
    } else {
        decision
    }
}

fn collect_unit_narrow_cohort(
    all_lanes: &[&DualModeLaneReport],
    limit: usize,
    ready: impl Fn(&DualModeLaneReport) -> bool,
) -> Vec<NarrowCohortSlot> {
    let mut cohort = Vec::with_capacity(limit);
    for &l in all_lanes {
        if ready(l) {
            if let Some(ns) = l.narrow_slot {
                cohort.push(NarrowCohortSlot {
                    lane_id: l.lane_id,
                    owner_rank: l.owner_rank,
                    narrow_slot: ns,
                    desired_tokens: 1,
                    width_one: true,
                    mask: None,
                });
                if cohort.len() == limit {
                    break;
                }
            }
        }
    }
    cohort
}

fn decide_dual_mode_step_inner(reports: &[DualModeRankReport]) -> DualModeStepDecision {
    let world_size = reports.len();
    let generation = reports.first().map_or(0, |r| r.generation);
    let world_step = reports.first().map_or(0, |r| r.world_step);
    let continuous = reports.iter().any(|r| r.continuous);
    let any_deferred = reports.iter().any(|r| r.deferred_joins > 0);
    let total_deferred: usize = reports.iter().map(|r| r.deferred_joins).sum();
    let any_host_returns = reports.iter().any(|r| r.pending_host_returns > 0);
    let total_owned: usize = reports
        .iter()
        .map(DualModeRankReport::owned_lane_count)
        .sum();
    let total_joins: usize = reports.iter().map(|r| r.new_joins.len()).sum();
    let total_active = total_owned.saturating_add(total_joins);
    let observed_lanes = total_active.saturating_add(total_deferred);

    // 1. Clean continuous / wave Done vs WaitJoin check (identical atomic rule to DP-EP).
    if total_active == 0 && !any_deferred && !any_host_returns {
        if continuous {
            if let Some(sync) = reports.first().and_then(|r| r.epoch_sync.as_ref()) {
                if sync.has_pending_or_clear_if_active(generation) {
                    return DualModeStepDecision::WaitJoin {
                        generation,
                        world_step,
                    };
                }
            }
        }
        // Reset cleanly back to Narrow once a Wide burst finishes all active
        // work so the next low-load arrival starts straight in Narrow (0 B, 0 ms).
        if let Some(dm) = reports.first().and_then(|r| r.dual_mode.as_ref()) {
            dm.reset_to_narrow_on_idle();
        }
        return DualModeStepDecision::Done {
            generation,
            world_step,
        };
    }

    let Some(dm) = reports.first().and_then(|r| r.dual_mode.as_ref()) else {
        return DualModeStepDecision::RunWideStep {
            generation,
            world_step,
        };
    };

    // Fold every rank's `Serving::submission` sequence at every step boundary
    // so asymmetric rank-local `snapshot*` rungs (e.g. post-prefill checkpoint
    // stores or reply snapshots on `owner_rank`) never desync `seq` /
    // `completion_frame` across ranks on the next lockstep Narrow launch.
    let max_submission = reports.iter().map(|r| r.submission).max().unwrap_or(0);
    dm.record_world_submission(max_submission);

    let active_fleet_pages: usize = reports.iter().map(|r| r.active_pages).sum();
    let min_peer_free_pages = reports
        .iter()
        .map(|r| r.free_pages.saturating_add(r.reclaimable_pages))
        .min()
        .unwrap_or(0);
    let pages_per_rank = reports
        .iter()
        .map(|r| r.pages_per_rank)
        .min()
        .unwrap_or(1)
        .max(1);
    let page_tokens = reports
        .iter()
        .map(|r| r.page_tokens)
        .find(|&p| p > 0)
        .unwrap_or(super::DEFAULT_PAGE_TOKENS);
    let slot_capacity = reports
        .iter()
        .map(|r| r.slot_capacity)
        .filter(|&c| c > 0)
        .min()
        .unwrap_or(64);
    let policy = dm.policy();
    let mask_requires_wide = reports.iter().any(|r| r.mask_requires_wide);
    let any_mirror_kv_exhausted = reports.iter().any(|r| r.mirror_kv_exhausted);

    match dm.active_mode() {
        ExecutionMode::Narrow => {
            // Propagate any out-of-band Narrow lane retirements (e.g., client
            // disconnect or KV-grow failure outside a narrow step outcome
            // exchange) so sibling ranks release orphaned `LiveMirror` KV
            // leases and cached-prefix reader pins immediately.
            if reports.iter().any(|r| !r.retired_lanes.is_empty()) {
                let mut retired = Vec::new();
                for r in reports {
                    retired.extend_from_slice(&r.retired_lanes);
                }
                dm.record_retired_narrow_lanes(retired);
            }
            if reports
                .iter()
                .any(|r| !r.sharded_kv_exhausted_lanes.is_empty())
            {
                let mut lane_ids = Vec::new();
                for r in reports {
                    for &lid in &r.sharded_kv_exhausted_lanes {
                        if !lane_ids.contains(&lid) {
                            lane_ids.push(lid);
                        }
                    }
                }
                return DualModeStepDecision::RetireShardedKvOom {
                    generation,
                    world_step,
                    lane_ids,
                };
            }
            let hold_sharded_widen = dm.cp_sharded_kv().has_active_lanes()
                && !dm.cp_sharded_kv().reassembly_is_feasible(
                    reports,
                    world_size,
                    page_tokens,
                    true,
                );
            if !hold_sharded_widen
                && (any_host_returns || mask_requires_wide || any_mirror_kv_exhausted)
            {
                let reason = if mask_requires_wide {
                    TransitionReason::ToolMaskRequiresWide
                } else if any_mirror_kv_exhausted {
                    TransitionReason::PeerHeadroomExhausted
                } else {
                    TransitionReason::HostReturnRequiresWide
                };
                dm.force_widen_because(reason);
                let snapshots = build_narrow_snapshots(reports, page_tokens);
                let plan = plan_narrow_to_wide(&snapshots, world_size, slot_capacity)
                    .unwrap_or_else(|_| NarrowToWidePlan {
                        assignments: Vec::new(),
                        releases: Vec::new(),
                        per_rank_lanes: vec![0; world_size],
                        p2p_bytes: 0,
                        pause_us: 0,
                    });
                return DualModeStepDecision::WidenImmediate {
                    generation,
                    world_step,
                    plan: Arc::new(plan),
                    reason,
                };
            }
            if !hold_sharded_widen {
                let narrow_fleet_pages = dm.cp_sharded_kv().effective_narrow_fleet_pages(
                    reports,
                    world_size,
                    page_tokens,
                    total_joins,
                    active_fleet_pages,
                );
                let action = dm.observe_wave(DualModeObservation {
                    active_lanes: observed_lanes,
                    active_fleet_pages: narrow_fleet_pages,
                    pages_per_rank,
                    min_peer_free_pages,
                    pending_mirror_pages: 0,
                });
                if let ModeAction::WidenImmediate { reason } = action {
                    let snapshots = build_narrow_snapshots(reports, page_tokens);
                    let plan = plan_narrow_to_wide(&snapshots, world_size, slot_capacity)
                        .unwrap_or_else(|_| NarrowToWidePlan {
                            assignments: Vec::new(),
                            releases: Vec::new(),
                            per_rank_lanes: vec![0; world_size],
                            p2p_bytes: 0,
                            pause_us: 0,
                        });
                    return DualModeStepDecision::WidenImmediate {
                        generation,
                        world_step,
                        plan: Arc::new(plan),
                        reason,
                    };
                }
            }

            // 2a. Enroll newly arrived narrow lanes on all W ranks (assigning globally
            // disjoint narrow_slots, checking cumulative follower KV page headroom
            // across the full join batch, and attaching any checkpoint hydration).
            if total_joins > 0 && !hold_sharded_widen {
                let geometry = dm.transfer_geometry(page_tokens);
                let narrow_cap = policy.leave_above_lanes.min(slot_capacity);
                let bitset_limit = narrow_cap.min(total_owned.saturating_add(total_joins));
                let mut used_slots = DenseSlotBitset::new(bitset_limit);
                for r in reports {
                    for lane in &r.lanes {
                        if let Some(ns) = lane.narrow_slot {
                            used_slots.mark_used(ns);
                        }
                    }
                }
                let empty_set = BTreeSet::new();
                let peer_cached_buf = RankBuf::from_fn(world_size, &empty_set, |i| {
                    reports[i].cached_blocks.as_ref()
                });
                let peer_cached = peer_cached_buf.as_slice();
                let mut peer_raw_free_buf =
                    RankBuf::from_fn(world_size, 0usize, |i| reports[i].free_pages);
                let mut peer_reclaim_buf =
                    RankBuf::from_fn(world_size, 0usize, |i| reports[i].reclaimable_pages);
                let mut peer_effective_buf = RankBuf::from_fn(world_size, 0usize, |_| 0usize);
                let mut lookup_peer_free_buf = RankBuf::from_fn(world_size, 0usize, |_| 0usize);
                let mut binds_per_rank_buf = RankBuf::from_fn(world_size, 0usize, |_| 0usize);
                let lookahead = reports
                    .iter()
                    .map(|r| r.lookahead_tokens)
                    .max()
                    .unwrap_or(1)
                    .max(1);
                let has_narrow_resume = !reports[0].narrow_menu.resume_graphs.is_empty();
                let mut pending_assignments: Vec<(
                    NarrowJoinAnnouncement,
                    usize,
                    Option<CheckpointHydrationPlan>,
                    Option<usize>,
                )> = Vec::with_capacity(total_joins);
                for r in reports {
                    let owner_allows_exact = has_narrow_resume && r.exact_resume_enabled;
                    for ann in &r.new_joins {
                        let Some(narrow_slot) = used_slots.alloc_lowest_free() else {
                            // Narrow slots saturated: widen cleanly instead of stranding joins.
                            dm.force_widen_because(TransitionReason::LaneCountExceedsNarrowCap);
                            let snapshots = build_narrow_snapshots(reports, page_tokens);
                            let plan = plan_narrow_to_wide(&snapshots, world_size, slot_capacity)
                                .unwrap_or_else(|_| NarrowToWidePlan {
                                    assignments: Vec::new(),
                                    releases: Vec::new(),
                                    per_rank_lanes: vec![0; world_size],
                                    p2p_bytes: 0,
                                    pause_us: 0,
                                });
                            return DualModeStepDecision::WidenImmediate {
                                generation,
                                world_step,
                                plan: Arc::new(plan),
                                reason: TransitionReason::LaneCountExceedsNarrowCap,
                            };
                        };
                        {
                            let raw_slice = peer_raw_free_buf.as_slice();
                            let rec_slice = peer_reclaim_buf.as_slice();
                            let eff_slice = peer_effective_buf.as_mut_slice();
                            for idx in 0..world_size {
                                eff_slice[idx] = raw_slice[idx].saturating_add(rec_slice[idx]);
                            }
                        }
                        let legacy_owner_exact_resume =
                            ann.owner_exact_resume && !has_narrow_resume;
                        // Consult parked checkpoints whenever the owner does not already hold
                        // an exact full-prompt hit: a shorter local hit (e.g. `shared_head`
                        // 17,792 tokens or an earlier turn T-2 after a skew spill) can still
                        // upgrade to a strictly longer cross-rank session checkpoint (22k+
                        // tokens or exact prompt hit) parked on a sibling rank, avoiding
                        // thousands of re-prefilled tokens on skew overrides and cross-rank
                        // session reuse.
                        let cross_rank_upgrade = if !legacy_owner_exact_resume
                            && ann.owner_local_prefix_len < ann.prompt_tokens.len()
                        {
                            // Owner already pre-allocated `lane.pages` for the full prompt, so
                            // cross-rank lookup must not reject a valid peer checkpoint on the
                            // owner rank's own free-page headroom.
                            let lookup_slice = lookup_peer_free_buf.as_mut_slice();
                            lookup_slice.copy_from_slice(peer_effective_buf.as_slice());
                            if ann.owner_rank < lookup_slice.len() {
                                lookup_slice[ann.owner_rank] = usize::MAX;
                            }
                            dm.lookup_parked_hydration(
                                &ann.prompt_blocks,
                                ann.prompt_tokens.len(),
                                Some(ann.prompt_tokens.as_slice()),
                                world_size,
                                peer_cached,
                                lookup_slice,
                                geometry,
                                owner_allows_exact,
                            )
                            .ok()
                            .flatten()
                            .and_then(|(mut p, s)| {
                                // Never upgrade from a checkpoint parked on `ann.owner_rank`
                                // itself (including when `owner_local_prefix_len == 0` after a
                                // late early-publish on the same rank): `build_checkpoint_hydration_plan`
                                // omits `dst_rank == source_rank`, so the owner's `lane.pages`
                                // would remain uncopied while `restore*` jumps to `hit_tokens`.
                                if p.hit_tokens <= ann.owner_local_prefix_len
                                    || p.source_rank == ann.owner_rank
                                {
                                    return None;
                                }
                                // When upgrading from a shorter owner-local hit, `lane.pages`
                                // already holds read-only shared `CachedPrefix` pages for
                                // `0..owner_local_whole`: strip any owner-targeted binds/copies
                                // below `owner_local_whole` so those shared pages are never
                                // overwritten or re-pinned.
                                let owner_local_whole = ann.owner_local_prefix_len / page_tokens;
                                if owner_local_whole > 0 {
                                    let before_binds = p.cached_page_binds.len();
                                    p.cached_page_binds.retain(|b| {
                                        !(b.dst_rank == ann.owner_rank
                                            && b.block_index < owner_local_whole)
                                    });
                                    let removed_binds =
                                        before_binds.saturating_sub(p.cached_page_binds.len());
                                    p.prefix_reused_pages =
                                        p.prefix_reused_pages.saturating_sub(removed_binds);
                                    let mut removed_bytes = 0u64;
                                    p.page_copies.retain(|c| {
                                        let drop = c.dst_rank == ann.owner_rank
                                            && c.block_index < owner_local_whole;
                                        if drop {
                                            removed_bytes =
                                                removed_bytes.saturating_add(c.bytes as u64);
                                        }
                                        !drop
                                    });
                                    p.total_bytes = p.total_bytes.saturating_sub(removed_bytes);
                                }
                                Some((p, s))
                            })
                        } else {
                            None
                        };
                        let (hydration, hydration_src_snapshot_row) = if legacy_owner_exact_resume {
                            // Legacy package without `narrow-resume*`: full-hit exact resume
                            // runs rank-local `restore*` + `resume*` on `owner_rank` at
                            // `narrow_slot` and then mirrors post-resume via
                            // `NarrowMirrorSingleLane` (step 2c).
                            (None, None)
                        } else if let Some((p, s)) = cross_rank_upgrade {
                            (Some(p), s)
                        } else if ann.owner_local_prefix_len > 0 {
                            match plan_owner_local_prefix_hydration(
                                ann,
                                world_size,
                                peer_cached,
                                peer_effective_buf.as_slice(),
                                geometry,
                                has_narrow_resume,
                            ) {
                                Some((p, s)) => (Some(p), s),
                                None => {
                                    // Owner has a local prefix hit that peers cannot hydrate
                                    // (missing snapshot row or exhausted peer KV): widen cleanly
                                    // so the owner keeps its local prefix hit without corruption.
                                    dm.force_widen_because(TransitionReason::PeerHeadroomExhausted);
                                    let snapshots = build_narrow_snapshots(reports, page_tokens);
                                    let plan =
                                        plan_narrow_to_wide(&snapshots, world_size, slot_capacity)
                                            .unwrap_or_else(|_| NarrowToWidePlan {
                                                assignments: Vec::new(),
                                                releases: Vec::new(),
                                                per_rank_lanes: vec![0; world_size],
                                                p2p_bytes: 0,
                                                pause_us: 0,
                                            });
                                    return DualModeStepDecision::WidenImmediate {
                                        generation,
                                        world_step,
                                        plan: Arc::new(plan),
                                        reason: TransitionReason::PeerHeadroomExhausted,
                                    };
                                }
                            }
                        } else {
                            (None, None)
                        };
                        // Verify and charge cumulative follower KV pages (`prompt + lookahead`,
                        // minus local `cached_page_binds`) BEFORE committing `NarrowJoin` so a
                        // long prompt or concurrent multi-join burst widens cleanly (`0 B, 0 ms`)
                        // instead of hitting `alloc_rank_mirror_page` exhaustion mid-join.
                        // Bound cached pages are pinned out of `peer_reclaim` first so we never
                        // count a pinned block as simultaneously reclaimable!
                        if !legacy_owner_exact_resume {
                            let total_pages = ann
                                .prompt_tokens
                                .len()
                                .saturating_add(lookahead)
                                .div_ceil(page_tokens)
                                .max(1);
                            let binds_per_rank = binds_per_rank_buf.as_mut_slice();
                            binds_per_rank.fill(0);
                            if let Some(h) = hydration.as_ref() {
                                for b in &h.cached_page_binds {
                                    if b.dst_rank < world_size {
                                        binds_per_rank[b.dst_rank] += 1;
                                    }
                                }
                            }
                            let peer_raw_free = peer_raw_free_buf.as_mut_slice();
                            let peer_reclaim = peer_reclaim_buf.as_mut_slice();
                            for dst_rank in 0..world_size {
                                if dst_rank == ann.owner_rank {
                                    continue;
                                }
                                let cached_binds = binds_per_rank[dst_rank];
                                let reclaim_after_pins =
                                    peer_reclaim[dst_rank].saturating_sub(cached_binds);
                                let avail =
                                    peer_raw_free[dst_rank].saturating_add(reclaim_after_pins);
                                let needed = total_pages.saturating_sub(cached_binds);
                                if needed > avail {
                                    dm.force_widen_because(TransitionReason::PeerHeadroomExhausted);
                                    let snapshots = build_narrow_snapshots(reports, page_tokens);
                                    let plan =
                                        plan_narrow_to_wide(&snapshots, world_size, slot_capacity)
                                            .unwrap_or_else(|_| NarrowToWidePlan {
                                                assignments: Vec::new(),
                                                releases: Vec::new(),
                                                per_rank_lanes: vec![0; world_size],
                                                p2p_bytes: 0,
                                                pause_us: 0,
                                            });
                                    return DualModeStepDecision::WidenImmediate {
                                        generation,
                                        world_step,
                                        plan: Arc::new(plan),
                                        reason: TransitionReason::PeerHeadroomExhausted,
                                    };
                                }
                                peer_reclaim[dst_rank] = reclaim_after_pins;
                                let from_raw = needed.min(peer_raw_free[dst_rank]);
                                peer_raw_free[dst_rank] -= from_raw;
                                peer_reclaim[dst_rank] -= needed - from_raw;
                            }
                        }
                        pending_assignments.push((
                            ann.clone(),
                            narrow_slot,
                            hydration,
                            hydration_src_snapshot_row,
                        ));
                    }
                }
                // Check whether the combined fleet uncached prefill work
                // (already-enrolled lanes + incoming joins after subtracting
                // local & cross-rank hydrated prefixes) forms a heavy distinct
                // multi-owner cold burst that should execute 4× faster in
                // parallel on Wide DP4-EP4 BEFORE allocating slot epochs or
                // follower mirror KV pages.
                let prefill_chunk = reports
                    .iter()
                    .map(|r| r.prefill_chunk_tokens)
                    .filter(|&c| c > 0)
                    .min()
                    .unwrap_or(0);
                if prefill_chunk > 0 && world_size >= 2 {
                    let existing_work_count: usize =
                        reports.iter().map(|r| r.owned_prefill_work.len()).sum();
                    if existing_work_count.saturating_add(pending_assignments.len()) >= 2 {
                        let mut burst_items: Vec<(usize, OwnedPrefillWork)> = Vec::with_capacity(
                            existing_work_count.saturating_add(pending_assignments.len()),
                        );
                        for r in reports {
                            for &work in &r.owned_prefill_work {
                                burst_items.push((r.rank, work));
                            }
                        }
                        for (ann, _, hydration, _) in &pending_assignments {
                            if ann.owner_exact_resume {
                                continue;
                            }
                            let effective_prefix =
                                hydration.as_ref().map_or(ann.owner_local_prefix_len, |h| {
                                    h.hit_tokens.max(ann.owner_local_prefix_len)
                                });
                            let uncached_tokens =
                                ann.prompt_tokens.len().saturating_sub(effective_prefix);
                            if uncached_tokens > 0 {
                                burst_items.push((
                                    ann.owner_rank,
                                    OwnedPrefillWork {
                                        uncached_tail_hash: hash_uncached_tail(
                                            &ann.prompt_tokens,
                                            effective_prefix,
                                        ),
                                        uncached_tokens,
                                    },
                                ));
                            }
                        }
                        if should_escalate_narrow_prefill_burst(
                            world_size,
                            prefill_chunk,
                            &burst_items,
                        ) {
                            dm.force_widen_because(TransitionReason::HeavyColdPrefillBurst);
                            let snapshots = build_narrow_snapshots(reports, page_tokens);
                            let plan = plan_narrow_to_wide(&snapshots, world_size, slot_capacity)
                                .unwrap_or_else(|_| NarrowToWidePlan {
                                    assignments: Vec::new(),
                                    releases: Vec::new(),
                                    per_rank_lanes: vec![0; world_size],
                                    p2p_bytes: 0,
                                    pause_us: 0,
                                });
                            return DualModeStepDecision::WidenImmediate {
                                generation,
                                world_step,
                                plan: Arc::new(plan),
                                reason: TransitionReason::HeavyColdPrefillBurst,
                            };
                        }
                    }
                }
                let assignments = pending_assignments
                    .into_iter()
                    .map(
                        |(announcement, narrow_slot, hydration, hydration_src_snapshot_row)| {
                            let narrow_generation =
                                dm.alloc_slot_epoch(narrow_slot as i64, announcement.generation);
                            NarrowJoinAssignment {
                                announcement,
                                narrow_slot,
                                narrow_generation,
                                hydration,
                                hydration_src_snapshot_row,
                            }
                        },
                    )
                    .collect();
                return DualModeStepDecision::NarrowJoin {
                    generation,
                    world_step,
                    assignments,
                };
            }

            // Collect all active lanes ordered deterministically by `(narrow_slot, lane_id)`
            // on the stack for C1..C64 narrow cohorts (zero heap allocation).
            let mut all_lanes_stack: [&DualModeLaneReport; INLINE_NARROW_COHORT];
            let mut all_lanes_heap: Vec<&DualModeLaneReport>;
            let all_lanes: &[&DualModeLaneReport] = if total_owned == 0 {
                &[]
            } else if total_owned <= INLINE_NARROW_COHORT {
                let mut iter = reports.iter().flat_map(|r| r.lanes.iter());
                let first = iter.next().expect("total_owned > 0");
                all_lanes_stack = [first; INLINE_NARROW_COHORT];
                let mut len = 1usize;
                for lane in iter {
                    all_lanes_stack[len] = lane;
                    len += 1;
                }
                sort_narrow_lanes(&mut all_lanes_stack[..len]);
                &all_lanes_stack[..len]
            } else {
                all_lanes_heap = Vec::with_capacity(total_owned);
                all_lanes_heap.extend(reports.iter().flat_map(|r| r.lanes.iter()));
                sort_narrow_lanes(&mut all_lanes_heap);
                &all_lanes_heap
            };

            let menu = &reports[0].narrow_menu;
            let has_split_menu = !menu.split_pairs.is_empty();
            let has_width1_menu = !menu.width1_graphs.is_empty();
            let has_dense_menu = !menu.dense_graphs.is_empty();

            // Single fused classification pass over `all_lanes` so steady
            // narrow decode rounds skip resume, prefill, and single-lane mirror
            // checks without intermediate `Vec` allocations.
            let mut has_resume = false;
            let mut has_prefill = false;
            let mut has_unmirrored = false;
            let mut can_run_narrow_decode = false;
            let mut spec_ready_count = 0usize;
            let mut any_masked = false;
            let mut all_width_one_raw = true;
            let mut desired_tokens = 0usize;
            let mut dense_ready_count = 0usize;
            for &lane in all_lanes {
                if lane.narrow_slot.is_none() {
                    continue;
                }
                if lane.next_narrow_resume.is_some() && lane.mirrored_on_peers {
                    has_resume = true;
                }
                if lane.is_prefill {
                    has_prefill = true;
                } else if lane.next_narrow_resume.is_none() && !lane.mirrored_on_peers {
                    has_unmirrored = true;
                } else if lane.mirrored_on_peers
                    && ((lane.is_spec_ready
                        && (has_split_menu || (has_width1_menu && lane.mask.is_none())))
                        || (lane.is_dense_ready && has_dense_menu))
                {
                    can_run_narrow_decode = true;
                }
                if lane.is_spec_ready {
                    spec_ready_count += 1;
                    if lane.mask.is_some() {
                        any_masked = true;
                    }
                    if !lane.width_one {
                        all_width_one_raw = false;
                    }
                    desired_tokens += if lane.width_one {
                        1
                    } else {
                        lane.spec_ceiling.max(1)
                    };
                }
                if lane.is_dense_ready {
                    dense_ready_count += 1;
                }
            }

            // 2b-0. Lockstep batched `narrow-resume*`: all exact full-prompt
            // cache hits hydrated by `NarrowJoin` run one TP4-sharded LM-head +
            // sampling launch (~250 us, zero transformer layers) across all `W`
            // ranks, immediately promoting every ready lane into decode without
            // wide `resume1`, `snapshot1`, or `NarrowMirrorSingleLane`.
            if has_resume && !menu.resume_graphs.is_empty() {
                let mut candidates: Vec<(&DualModeLaneReport, usize, bool)> = all_lanes
                    .iter()
                    .filter_map(|&lane| {
                        let narrow_slot = lane.narrow_slot?;
                        let is_mtp = lane.next_narrow_resume?;
                        if !lane.mirrored_on_peers {
                            return None;
                        }
                        Some((lane, narrow_slot, is_mtp))
                    })
                    .collect();
                candidates.sort_by_key(|(lane, narrow_slot, _)| (*narrow_slot, lane.lane_id));
                if !candidates.is_empty() {
                    let mut resume_lanes: Vec<NarrowResumeLane> =
                        Vec::with_capacity(candidates.len());
                    if menu.resume_shared_sampling && candidates.len() > 1 {
                        let (first_lane, first_slot, first_mtp) = candidates[0];
                        resume_lanes.push(NarrowResumeLane {
                            lane_id: first_lane.lane_id,
                            owner_rank: first_lane.owner_rank,
                            narrow_slot: first_slot,
                            is_mtp: first_mtp,
                        });
                        if let Some(ref first_sampling) = first_lane.sampling {
                            for &(lane, narrow_slot, is_mtp) in &candidates[1..] {
                                if lane.budget == first_lane.budget
                                    && lane
                                        .sampling
                                        .as_ref()
                                        .is_some_and(|s| s.same_distribution(first_sampling))
                                {
                                    resume_lanes.push(NarrowResumeLane {
                                        lane_id: lane.lane_id,
                                        owner_rank: lane.owner_rank,
                                        narrow_slot,
                                        is_mtp,
                                    });
                                }
                            }
                        }
                    } else {
                        for (lane, narrow_slot, is_mtp) in candidates {
                            resume_lanes.push(NarrowResumeLane {
                                lane_id: lane.lane_id,
                                owner_rank: lane.owner_rank,
                                narrow_slot,
                                is_mtp,
                            });
                        }
                    }
                    if let Some((batch_cap, graph)) = menu.select_resume(resume_lanes.len()) {
                        resume_lanes.truncate(batch_cap);
                        let fp = narrow_step_fingerprint_from_slots(
                            6,
                            world_step,
                            graph,
                            resume_lanes.iter().map(|l| l.narrow_slot),
                            resume_lanes.len(),
                        );
                        return DualModeStepDecision::NarrowResume {
                            generation,
                            world_step,
                            graph: graph.to_string(),
                            lanes: resume_lanes,
                            fingerprint: fp,
                        };
                    }
                }
            }

            // 2b-pre. Before launching serial Narrow prefill on already-enrolled
            // lanes, check whether multi-owner distinct cold prefill work
            // warrants zero-copy widening to Wide DP4-EP4.
            if has_prefill {
                let prefill_chunk = reports
                    .iter()
                    .map(|r| r.prefill_chunk_tokens)
                    .filter(|&c| c > 0)
                    .min()
                    .unwrap_or(0);
                let work_count: usize = reports.iter().map(|r| r.owned_prefill_work.len()).sum();
                if prefill_chunk > 0 && world_size >= 2 && work_count >= 2 {
                    let mut burst_items = Vec::with_capacity(work_count);
                    for r in reports {
                        for &work in &r.owned_prefill_work {
                            burst_items.push((r.rank, work));
                        }
                    }
                    if should_escalate_narrow_prefill_burst(world_size, prefill_chunk, &burst_items)
                    {
                        dm.force_widen_because(TransitionReason::HeavyColdPrefillBurst);
                        let snapshots = build_narrow_snapshots(reports, page_tokens);
                        let plan = plan_narrow_to_wide(&snapshots, world_size, slot_capacity)
                            .unwrap_or_else(|_| NarrowToWidePlan {
                                assignments: Vec::new(),
                                releases: Vec::new(),
                                per_rank_lanes: vec![0; world_size],
                                p2p_bytes: 0,
                                pause_us: 0,
                            });
                        return DualModeStepDecision::WidenImmediate {
                            generation,
                            world_step,
                            plan: Arc::new(plan),
                            reason: TransitionReason::HeavyColdPrefillBurst,
                        };
                    }
                }
            }

            // 2b. Prefill ready narrow lanes: pack `>= 2` compatible narrow prefill
            // rungs into one `narrow-packed_prefill*` / `narrow-terminal_packed_prefill*`
            // collective launch whenever the catalog declares one, otherwise fall back
            // to single-lane `narrow-prefill*` / `NarrowWidePrefill` (preferring
            // terminal shortest-suffix rungs first to minimize TTFT).
            //
            // In continuous mode, bound consecutive prefill steps to
            // `NARROW_MAX_PREFILL_STREAK` whenever mirrored decode-ready lanes have
            // a covering narrow decode/speculative graph so multi-chunk cold prompts
            // never freeze active decoders for seconds.
            let streak = dm.narrow_prefill_streak();
            let limit_heavy = continuous && can_run_narrow_decode;
            if has_prefill && (!limit_heavy || streak < NARROW_MAX_PREFILL_STREAK) {
                if let Some(packed) =
                    select_narrow_packed_prefill(menu, all_lanes, generation, world_step)
                {
                    let (packed_is_terminal, packed_tokens) = match &packed {
                        DualModeStepDecision::NarrowPackedPrefill { sample, lanes, .. } => (
                            *sample,
                            lanes
                                .iter()
                                .map(|l| l.prompt_end.saturating_sub(l.prompt_start))
                                .sum(),
                        ),
                        _ => (false, 0),
                    };
                    let has_terminal_single = !packed_is_terminal
                        && all_lanes.iter().any(|l| {
                            l.narrow_slot.is_some()
                                && l.is_prefill
                                && l.next_narrow_prefill.as_ref().is_some_and(|r| r.sample)
                        });
                    if !has_terminal_single {
                        if let Some(steps) = narrow_prefill_streak_charge(
                            limit_heavy,
                            packed_is_terminal,
                            packed_tokens,
                            0,
                            streak,
                            NARROW_MAX_PREFILL_STREAK,
                        ) {
                            dm.note_narrow_prefill_steps(steps);
                            return packed;
                        }
                    }
                }
                let best_narrow = all_lanes
                    .iter()
                    .filter_map(|&lane| {
                        let narrow_slot = lane.narrow_slot?;
                        if !lane.is_prefill {
                            return None;
                        }
                        let rung = lane.next_narrow_prefill.as_ref()?;
                        let tokens = rung.prompt_end.saturating_sub(rung.prompt_start).max(1);
                        Some((
                            (!rung.sample, tokens, narrow_slot, lane.lane_id),
                            lane,
                            narrow_slot,
                            rung,
                        ))
                    })
                    .min_by_key(|(key, _, _, _)| *key);
                if let Some((_, lane, narrow_slot, rung)) = best_narrow {
                    let tokens = rung.prompt_end.saturating_sub(rung.prompt_start).max(1);
                    let remaining_streak = NARROW_MAX_PREFILL_STREAK.saturating_sub(streak);
                    let other_prefill_lanes = all_lanes
                        .iter()
                        .filter(|other| {
                            other.lane_id != lane.lane_id
                                && other.narrow_slot.is_some()
                                && other.is_prefill
                                && other.next_narrow_prefill.is_some()
                        })
                        .count();
                    let chain = select_narrow_prefill_chain(
                        rung,
                        continuous,
                        can_run_narrow_decode,
                        remaining_streak,
                        other_prefill_lanes,
                    );
                    if let Some(steps) = narrow_prefill_streak_charge(
                        limit_heavy,
                        rung.sample,
                        tokens,
                        chain.len(),
                        streak,
                        NARROW_MAX_PREFILL_STREAK,
                    ) {
                        let fp = narrow_step_fingerprint(
                            1,
                            world_step,
                            &rung.graph,
                            &[narrow_slot],
                            tokens,
                        );
                        dm.note_narrow_prefill_steps(steps);
                        let next_after_chain = rung.chain_tail.get(chain.len()).cloned();
                        let mut decision_rung = rung.clone();
                        decision_rung.chain_tail.clear();
                        return DualModeStepDecision::NarrowPrefill {
                            generation,
                            world_step,
                            lane_id: lane.lane_id,
                            owner_rank: lane.owner_rank,
                            narrow_slot,
                            rung: decision_rung,
                            chain,
                            next_after_chain,
                            fingerprint: fp,
                        };
                    }
                }
                for &lane in all_lanes {
                    let Some(narrow_slot) = lane.narrow_slot else {
                        continue;
                    };
                    if !lane.is_prefill || lane.next_narrow_resume.is_some() {
                        continue;
                    }
                    if let Some(ref wide_graph) = lane.next_wide_prefill_graph {
                        // Minimal first-graph package without `narrow-prefill*`:
                        // run wide prefill on `owner_rank` (peers zero-live), then mirror to peers.
                        let fp =
                            narrow_step_fingerprint(2, world_step, wide_graph, &[narrow_slot], 1);
                        dm.note_narrow_prefill_step();
                        return DualModeStepDecision::NarrowWidePrefill {
                            generation,
                            world_step,
                            owner_rank: lane.owner_rank,
                            lane_id: lane.lane_id,
                            narrow_slot,
                            graph: wide_graph.clone(),
                            fingerprint: fp,
                        };
                    }
                }
            }

            // 2c. Minimal first-graph package: if any decode-ready lane finished wide prefill
            // on its owner and has not yet been mirrored to sibling ranks, mirror it now!
            if has_unmirrored {
                let geometry = dm.transfer_geometry(page_tokens);
                for &lane in all_lanes {
                    let Some(narrow_slot) = lane.narrow_slot else {
                        continue;
                    };
                    if lane.is_prefill
                        || lane.next_narrow_resume.is_some()
                        || lane.mirrored_on_peers
                    {
                        continue;
                    }
                    let snap = WideLaneSnapshot {
                        lane_id: lane.lane_id,
                        owner_rank: lane.owner_rank,
                        owner_slot: lane.slot,
                        consumed_tokens: lane.consumed_tokens,
                        pending_token: lane.pending_token,
                        penalties_active: lane.penalties_active,
                        block_digests: lane.block_digests.to_vec(),
                        page_ids: lane.page_ids.clone(),
                    };
                    let peer_cached: Vec<&BTreeSet<BlockDigest>> =
                        reports.iter().map(|r| r.cached_blocks.as_ref()).collect();
                    let peer_free: Vec<usize> = reports
                        .iter()
                        .map(|r| r.free_pages.saturating_add(r.reclaimable_pages))
                        .collect();
                    if let Ok(mut plan) = plan_wide_to_narrow(
                        &[snap],
                        world_size,
                        &peer_cached,
                        &peer_free,
                        slot_capacity,
                        geometry,
                    ) {
                        // Preserve the lane's assigned `narrow_slot` when mirroring into Narrow.
                        if let Some(c) = plan.cursors.first_mut() {
                            c.narrow_slot = narrow_slot;
                        }
                        plan.local_slot_moves.clear();
                        if lane.slot != narrow_slot {
                            plan.local_slot_moves.push(LocalSlotMove {
                                rank: lane.owner_rank,
                                lane_id: lane.lane_id,
                                from_slot: lane.slot,
                                to_slot: narrow_slot,
                                state_bytes: geometry.state_row_bytes,
                                histogram_bytes: if lane.penalties_active {
                                    geometry.histogram_bytes
                                } else {
                                    0
                                },
                            });
                        }
                        for copy in &mut plan.phase2_state_copies {
                            copy.src_slot = narrow_slot;
                            copy.dst_slot = narrow_slot;
                        }
                        plan.phase2_sampler_restores.clear();
                        for rank in 0..world_size {
                            plan.phase2_sampler_restores.push(SamplerRestoreSlot {
                                rank,
                                lane_id: lane.lane_id,
                                narrow_slot,
                                consumed_tokens: lane.consumed_tokens,
                                relocated_owner: rank == lane.owner_rank
                                    && lane.slot != narrow_slot,
                            });
                        }
                        let restored_generation =
                            dm.alloc_slot_epoch(narrow_slot as i64, lane.generation);
                        let live_lane = LiveCommitLane {
                            lane_id: lane.lane_id,
                            owner_rank: lane.owner_rank,
                            owner_slot: lane.slot,
                            consumed_tokens: lane.consumed_tokens,
                            pending_token: lane.pending_token,
                            penalties_active: lane.penalties_active,
                            block_digests: Arc::clone(&lane.block_digests),
                            page_ids: lane.page_ids.clone(),
                        };
                        let sampler_meta = NarrowSamplerMeta {
                            lane_id: lane.lane_id,
                            generation: restored_generation,
                            sampling: lane.sampling.clone().unwrap_or_default(),
                            budget: lane.budget,
                            eos_count: lane.eos_count,
                            grammar_mask: lane.grammar_mask.clone(),
                        };
                        return DualModeStepDecision::NarrowMirrorSingleLane {
                            generation,
                            world_step,
                            plan: Arc::new(plan),
                            live_lane,
                            sampler_meta,
                        };
                    }
                    // Peer KV exhausted while mirroring a single lane: widen cleanly!
                    dm.force_widen_because(TransitionReason::PeerHeadroomExhausted);
                    let snapshots = build_narrow_snapshots(reports, page_tokens);
                    let plan = plan_narrow_to_wide(&snapshots, world_size, slot_capacity)
                        .unwrap_or_else(|_| NarrowToWidePlan {
                            assignments: Vec::new(),
                            releases: Vec::new(),
                            per_rank_lanes: vec![0; world_size],
                            p2p_bytes: 0,
                            pause_us: 0,
                        });
                    return DualModeStepDecision::WidenImmediate {
                        generation,
                        world_step,
                        plan: Arc::new(plan),
                        reason: TransitionReason::PeerHeadroomExhausted,
                    };
                }
            }

            // 2d. Execute one lockstep narrow speculative or dense decode step
            // (preferring homogeneous `cp{G}_*` sharded-KV decode when enabled
            // and eligible).
            if dm.cp_sharded_kv().is_enabled() || dm.cp_sharded_kv().has_active_lanes() {
                dm.cp_sharded_kv().prune_to_live_lanes(all_lanes);
                let kv_pressure_tight = min_peer_free_pages
                    <= policy.min_free_pages_per_peer.saturating_mul(2)
                    || policy.kv_budget_exceeded(active_fleet_pages, pages_per_rank);
                let host_vmm_blocked = reports.iter().any(|r| r.sharded_kv_host_vmm_blocked);
                if let Some(action) = dm.cp_sharded_kv().plan_decode_step(
                    reports,
                    world_size,
                    page_tokens,
                    all_lanes,
                    spec_ready_count,
                    dense_ready_count,
                    desired_tokens,
                    all_width_one_raw,
                    any_masked,
                    kv_pressure_tight,
                    host_vmm_blocked,
                ) {
                    match action {
                        super::sharded_kv::CpShardedDecodeAction::Enter {
                            group_size,
                            entries,
                        } => {
                            return DualModeStepDecision::EnterShardedKvDecode {
                                generation,
                                world_step,
                                group_size,
                                entries,
                            };
                        }
                        super::sharded_kv::CpShardedDecodeAction::RunSpec {
                            proposal_graph,
                            verify_graph,
                            cohort,
                            total_rows,
                            bypass_midpoint,
                        } => {
                            let fp = narrow_step_fingerprint_from_slots(
                                3,
                                world_step,
                                &verify_graph,
                                cohort.iter().map(|c| c.narrow_slot),
                                total_rows,
                            );
                            dm.reset_narrow_prefill_streak();
                            return DualModeStepDecision::NarrowSpeculative {
                                generation,
                                world_step,
                                proposal_graph,
                                verify_graph,
                                cohort,
                                total_rows,
                                bypass_midpoint,
                                fingerprint: fp,
                            };
                        }
                        super::sharded_kv::CpShardedDecodeAction::RunDecode { graph, cohort } => {
                            let fp = narrow_step_fingerprint_from_slots(
                                4,
                                world_step,
                                &graph,
                                cohort.iter().map(|c| c.narrow_slot),
                                cohort.len(),
                            );
                            dm.reset_narrow_prefill_streak();
                            return DualModeStepDecision::NarrowDecode {
                                generation,
                                world_step,
                                graph,
                                cohort,
                                fingerprint: fp,
                            };
                        }
                        super::sharded_kv::CpShardedDecodeAction::ReassembleForNarrow {
                            lane_ids,
                        } => {
                            return DualModeStepDecision::ReassembleShardedKv {
                                generation,
                                world_step,
                                lane_ids,
                                widen_only: false,
                                then_widen_reason: None,
                            };
                        }
                    }
                }
            }
            if spec_ready_count > 0 {
                let all_width_one = !any_masked && all_width_one_raw;
                if all_width_one {
                    if let Some((batch_cap, w1)) = menu.select_width1(spec_ready_count) {
                        let limit = batch_cap.min(spec_ready_count).max(1);
                        let cohort =
                            collect_unit_narrow_cohort(all_lanes, limit, |l| l.is_spec_ready);
                        let total_rows = cohort.len();
                        let fp = narrow_step_fingerprint_from_slots(
                            3,
                            world_step,
                            w1,
                            cohort.iter().map(|c| c.narrow_slot),
                            total_rows,
                        );
                        dm.reset_narrow_prefill_streak();
                        return DualModeStepDecision::NarrowSpeculative {
                            generation,
                            world_step,
                            proposal_graph: None,
                            verify_graph: w1.to_string(),
                            cohort,
                            total_rows,
                            bypass_midpoint: true,
                            fingerprint: fp,
                        };
                    }
                }
                if let Some(split) = menu.select_split(spec_ready_count, desired_tokens) {
                    let limit = split.batch.min(spec_ready_count).max(1);
                    let mut cohort = Vec::with_capacity(limit);
                    let mut total_rows = 0usize;
                    let mut bypass_midpoint = true;
                    let phase1_cap = if split.proposal_width > 0 {
                        split.proposal_width
                    } else {
                        split.width
                    };
                    for &l in all_lanes {
                        if !l.is_spec_ready {
                            continue;
                        }
                        let Some(ns) = l.narrow_slot else {
                            continue;
                        };
                        let desired = if l.width_one {
                            1
                        } else {
                            l.spec_ceiling.min(phase1_cap).max(1)
                        };
                        total_rows += desired;
                        if l.mask.is_some() {
                            bypass_midpoint = false;
                        }
                        cohort.push(NarrowCohortSlot {
                            lane_id: l.lane_id,
                            owner_rank: l.owner_rank,
                            narrow_slot: ns,
                            desired_tokens: desired,
                            width_one: l.width_one,
                            mask: l.mask.clone(),
                        });
                        if cohort.len() == limit {
                            break;
                        }
                    }
                    let fp = narrow_step_fingerprint_from_slots(
                        3,
                        world_step,
                        &split.verify_graph,
                        cohort.iter().map(|c| c.narrow_slot),
                        total_rows,
                    );
                    dm.reset_narrow_prefill_streak();
                    return DualModeStepDecision::NarrowSpeculative {
                        generation,
                        world_step,
                        proposal_graph: Some(split.proposal_graph.clone()),
                        verify_graph: split.verify_graph.clone(),
                        cohort,
                        total_rows,
                        bypass_midpoint,
                        fingerprint: fp,
                    };
                }
                if let Some((batch_cap, w1)) =
                    menu.select_width1(spec_ready_count).filter(|_| !any_masked)
                {
                    let limit = batch_cap.min(spec_ready_count).max(1);
                    let cohort = collect_unit_narrow_cohort(all_lanes, limit, |l| l.is_spec_ready);
                    let total_rows = cohort.len();
                    let fp = narrow_step_fingerprint_from_slots(
                        3,
                        world_step,
                        w1,
                        cohort.iter().map(|c| c.narrow_slot),
                        total_rows,
                    );
                    dm.reset_narrow_prefill_streak();
                    return DualModeStepDecision::NarrowSpeculative {
                        generation,
                        world_step,
                        proposal_graph: None,
                        verify_graph: w1.to_string(),
                        cohort,
                        total_rows,
                        bypass_midpoint: true,
                        fingerprint: fp,
                    };
                }
            }

            if dense_ready_count > 0 {
                if let Some((batch_cap, dg)) = menu.select_dense(dense_ready_count) {
                    let limit = batch_cap.min(dense_ready_count).max(1);
                    let cohort = collect_unit_narrow_cohort(all_lanes, limit, |l| l.is_dense_ready);
                    let fp = narrow_step_fingerprint_from_slots(
                        4,
                        world_step,
                        dg,
                        cohort.iter().map(|c| c.narrow_slot),
                        cohort.len(),
                    );
                    dm.reset_narrow_prefill_streak();
                    return DualModeStepDecision::NarrowDecode {
                        generation,
                        world_step,
                        graph: dg.to_string(),
                        cohort,
                        fingerprint: fp,
                    };
                }
            }

            // Fallback: no narrow graph covers this lane class (e.g. dense-only lane on
            // spec-only narrow package); widen cleanly to Wide DP-EP.
            dm.force_widen_because(TransitionReason::NarrowGraphClassMissing);
            let snapshots = build_narrow_snapshots(reports, page_tokens);
            let plan =
                plan_narrow_to_wide(&snapshots, world_size, slot_capacity).unwrap_or_else(|_| {
                    NarrowToWidePlan {
                        assignments: Vec::new(),
                        releases: Vec::new(),
                        per_rank_lanes: vec![0; world_size],
                        p2p_bytes: 0,
                        pause_us: 0,
                    }
                });
            DualModeStepDecision::WidenImmediate {
                generation,
                world_step,
                plan: Arc::new(plan),
                reason: TransitionReason::NarrowGraphClassMissing,
            }
        }
        ExecutionMode::Wide => {
            let mirror_in_flight = dm.mirror_in_flight();

            let heavy_cold_prefill_active = if observed_lanes <= policy.enter_max_lanes {
                let prefill_chunk = reports
                    .iter()
                    .map(|r| r.prefill_chunk_tokens)
                    .filter(|&c| c > 0)
                    .min()
                    .unwrap_or(0);
                let work_count: usize = reports.iter().map(|r| r.owned_prefill_work.len()).sum();
                if prefill_chunk > 0 && world_size >= 2 && work_count >= 2 {
                    let mut burst_items = Vec::with_capacity(work_count);
                    for r in reports {
                        for &work in &r.owned_prefill_work {
                            burst_items.push((r.rank, work));
                        }
                    }
                    should_escalate_narrow_prefill_burst(world_size, prefill_chunk, &burst_items)
                } else {
                    false
                }
            } else {
                false
            };

            // Never mirror across pending host-tier KV restores, wide-only
            // tool-mask lanes (a forced DSML opener needs the wide overlay), or
            // an active multi-owner heavy distinct cold-prefill burst.
            if (any_host_returns || mask_requires_wide || heavy_cold_prefill_active)
                && !mirror_in_flight
            {
                dm.reset_low_load_dwell();
                return DualModeStepDecision::RunWideStep {
                    generation,
                    world_step,
                };
            }
            if (any_host_returns || mask_requires_wide || heavy_cold_prefill_active)
                && mirror_in_flight
            {
                let _ = dm.take_active_phase1_plan();
                dm.abort_in_flight_mirror();
                return DualModeStepDecision::AbortPhase1Mirror {
                    generation,
                    world_step,
                    reason: if mask_requires_wide {
                        TransitionReason::ToolMaskRequiresWide
                    } else if heavy_cold_prefill_active {
                        TransitionReason::HeavyColdPrefillBurst
                    } else {
                        TransitionReason::BurstResumedDuringMirror
                    },
                };
            }

            let pending_mirror_pages = if mirror_in_flight
                && reports.iter().all(|r| r.phase1_ready)
                && !reports.iter().any(|r| r.lanes.iter().any(|l| l.is_prefill))
            {
                0
            } else {
                1
            };

            let action = dm.observe_wave(DualModeObservation {
                active_lanes: observed_lanes,
                active_fleet_pages,
                pages_per_rank,
                min_peer_free_pages,
                pending_mirror_pages,
            });
            match action {
                ModeAction::BeginNarrowMirror { .. } => {
                    // Snapshot only decode-ready lanes so Phase 1 never copies
                    // incomplete mid-prefill KV pages; any lane still prefilling
                    // is folded into the collision-free commit plan once ready.
                    let wide_snaps = build_decode_ready_wide_snapshots(reports);
                    if wide_snaps.is_empty() {
                        dm.defer_mirror_start_for_prefill();
                        return DualModeStepDecision::RunWideStep {
                            generation,
                            world_step,
                        };
                    }
                    let geometry = dm.transfer_geometry(page_tokens);
                    let empty_set = BTreeSet::new();
                    let peer_cached_buf = RankBuf::from_fn(world_size, &empty_set, |i| {
                        reports[i].cached_blocks.as_ref()
                    });
                    let peer_free_buf = RankBuf::from_fn(world_size, 0usize, |i| {
                        reports[i]
                            .free_pages
                            .saturating_add(reports[i].reclaimable_pages)
                    });
                    match plan_wide_to_narrow(
                        &wide_snaps,
                        world_size,
                        peer_cached_buf.as_slice(),
                        peer_free_buf.as_slice(),
                        slot_capacity,
                        geometry,
                    ) {
                        Ok(plan) => {
                            let plan = Arc::new(plan);
                            dm.set_active_phase1_plan(Some(Arc::clone(&plan)));
                            DualModeStepDecision::BeginPhase1Mirror {
                                generation,
                                world_step,
                                plan,
                            }
                        }
                        Err(_) => {
                            dm.cancel_unstarted_mirror_plan();
                            DualModeStepDecision::RunWideStep {
                                generation,
                                world_step,
                            }
                        }
                    }
                }
                ModeAction::AbortNarrowMirror { reason } => {
                    let _ = dm.take_active_phase1_plan();
                    DualModeStepDecision::AbortPhase1Mirror {
                        generation,
                        world_step,
                        reason,
                    }
                }
                ModeAction::CommitNarrow { reason } => {
                    let active_plan = dm.take_active_phase1_plan();
                    let had_active_plan = active_plan.is_some();
                    // If a sub-threshold newcomer arrived or finished prefill
                    // while Phase-1 P2P was in flight, re-plan slot moves and
                    // Phase-2 metadata for the full current live set while
                    // preserving every surviving Phase-1 P2P page in
                    // `commit_rank_phase2`.
                    let needs_replan = match active_plan.as_ref() {
                        None => true,
                        Some(plan) => {
                            let mut planned_ids = LaneIdSet::with_expected(plan.cursors.len());
                            for c in &plan.cursors {
                                planned_ids.insert(c.lane_id);
                            }
                            reports
                                .iter()
                                .flat_map(|r| r.lanes.iter())
                                .any(|l| !planned_ids.contains(l.lane_id))
                        }
                    };
                    let plan = if !needs_replan {
                        active_plan.expect("needs_replan is false only when active_plan is Some")
                    } else {
                        let geometry = dm.transfer_geometry(page_tokens);
                        let wide_snaps = build_wide_snapshots(reports);
                        let empty_set = BTreeSet::new();
                        let peer_cached_buf = RankBuf::from_fn(world_size, &empty_set, |i| {
                            reports[i].cached_blocks.as_ref()
                        });
                        let peer_free_buf = RankBuf::from_fn(world_size, 0usize, |i| {
                            reports[i]
                                .free_pages
                                .saturating_add(reports[i].reclaimable_pages)
                        });
                        match plan_wide_to_narrow(
                            &wide_snaps,
                            world_size,
                            peer_cached_buf.as_slice(),
                            peer_free_buf.as_slice(),
                            slot_capacity,
                            geometry,
                        ) {
                            Ok(p) => Arc::new(p),
                            Err(_) => {
                                dm.force_widen_because(TransitionReason::PeerHeadroomExhausted);
                                if had_active_plan {
                                    return DualModeStepDecision::AbortPhase1Mirror {
                                        generation,
                                        world_step,
                                        reason: TransitionReason::PeerHeadroomExhausted,
                                    };
                                }
                                return DualModeStepDecision::RunWideStep {
                                    generation,
                                    world_step,
                                };
                            }
                        }
                    };
                    dm.reset_narrow_prefill_streak();
                    let mut live_lanes = Vec::with_capacity(total_owned);
                    let mut cursor_slots = LaneSlotMap::with_expected(plan.cursors.len());
                    for c in &plan.cursors {
                        cursor_slots.insert(c.lane_id, c.narrow_slot);
                    }
                    let mut sampler_meta = Vec::with_capacity(total_owned);
                    for r in reports {
                        for l in &r.lanes {
                            live_lanes.push(LiveCommitLane {
                                lane_id: l.lane_id,
                                owner_rank: l.owner_rank,
                                owner_slot: l.slot,
                                consumed_tokens: l.consumed_tokens,
                                pending_token: l.pending_token,
                                penalties_active: l.penalties_active,
                                block_digests: Arc::clone(&l.block_digests),
                                page_ids: l.page_ids.clone(),
                            });
                            let narrow_slot = cursor_slots.get(l.lane_id).unwrap_or(l.slot);
                            let restored_generation =
                                dm.alloc_slot_epoch(narrow_slot as i64, l.generation);
                            sampler_meta.push(NarrowSamplerMeta {
                                lane_id: l.lane_id,
                                generation: restored_generation,
                                sampling: l.sampling.clone().unwrap_or_default(),
                                budget: l.budget,
                                eos_count: l.eos_count,
                                grammar_mask: l.grammar_mask.clone(),
                            });
                        }
                    }
                    DualModeStepDecision::CommitWideToNarrow {
                        generation,
                        world_step,
                        plan,
                        live_lanes,
                        sampler_meta,
                        reason,
                    }
                }
                ModeAction::Stay(_) | ModeAction::WidenImmediate { .. } => {
                    DualModeStepDecision::RunWideStep {
                        generation,
                        world_step,
                    }
                }
            }
        }
    }
}

fn build_narrow_snapshots(
    reports: &[DualModeRankReport],
    page_tokens: usize,
) -> Vec<NarrowLaneSnapshot> {
    let total: usize = reports.iter().map(|r| r.lanes.len()).sum();
    let denom = page_tokens.max(1);
    let mut out = Vec::with_capacity(total);
    for r in reports {
        for l in &r.lanes {
            out.push(NarrowLaneSnapshot {
                lane_id: l.lane_id,
                narrow_slot: l.narrow_slot.unwrap_or(l.slot),
                home_rank_hint: Some(l.owner_rank),
                whole_blocks: l.consumed_tokens / denom,
                consumed_tokens: l.consumed_tokens,
            });
        }
    }
    out
}

fn build_decode_ready_wide_snapshots(reports: &[DualModeRankReport]) -> Vec<WideLaneSnapshot> {
    let total: usize = reports
        .iter()
        .map(|r| r.lanes.iter().filter(|l| !l.is_prefill).count())
        .sum();
    let mut out = Vec::with_capacity(total);
    for r in reports {
        for l in &r.lanes {
            if l.is_prefill {
                continue;
            }
            out.push(WideLaneSnapshot {
                lane_id: l.lane_id,
                owner_rank: l.owner_rank,
                owner_slot: l.slot,
                consumed_tokens: l.consumed_tokens,
                pending_token: l.pending_token,
                penalties_active: l.penalties_active,
                block_digests: l.block_digests.to_vec(),
                page_ids: l.page_ids.clone(),
            });
        }
    }
    out
}

fn build_wide_snapshots(reports: &[DualModeRankReport]) -> Vec<WideLaneSnapshot> {
    let total: usize = reports.iter().map(|r| r.lanes.len()).sum();
    let mut out = Vec::with_capacity(total);
    for r in reports {
        for l in &r.lanes {
            out.push(WideLaneSnapshot {
                lane_id: l.lane_id,
                owner_rank: l.owner_rank,
                owner_slot: l.slot,
                consumed_tokens: l.consumed_tokens,
                pending_token: l.pending_token,
                penalties_active: l.penalties_active,
                block_digests: l.block_digests.to_vec(),
                page_ids: l.page_ids.clone(),
            });
        }
    }
    out
}

/// Deterministically order narrow lanes by `(narrow_slot, lane_id)` using a
/// zero-allocation stable insertion sort for `<= 32` lanes (and skipping sort
/// entirely when already ordered).
fn sort_narrow_lanes(lanes: &mut [&DualModeLaneReport]) {
    #[inline]
    fn lane_key(l: &DualModeLaneReport) -> (usize, u64) {
        (l.narrow_slot.unwrap_or(usize::MAX), l.lane_id)
    }
    if lanes.windows(2).all(|w| lane_key(w[0]) <= lane_key(w[1])) {
        return;
    }
    if lanes.len() <= 32 {
        for i in 1..lanes.len() {
            let item = lanes[i];
            let key = lane_key(item);
            let mut j = i;
            while j > 0 && lane_key(lanes[j - 1]) > key {
                lanes[j] = lanes[j - 1];
                j -= 1;
            }
            lanes[j] = item;
        }
    } else {
        lanes.sort_by_key(|l| lane_key(l));
    }
}

#[cfg(test)]
mod wide_turnover_tests {
    use super::*;
    use crate::dual_mode::DualModePolicy;

    fn mk_lane(
        lane_id: u64,
        owner_rank: usize,
        slot: usize,
        consumed_tokens: usize,
        is_prefill: bool,
    ) -> DualModeLaneReport {
        let page_tokens = crate::dual_mode::DEFAULT_PAGE_TOKENS;
        let whole_blocks = consumed_tokens / page_tokens;
        let needed_pages = consumed_tokens.div_ceil(page_tokens);
        let digests: Vec<BlockDigest> = (0..whole_blocks)
            .map(|b| {
                let mut d = [0u8; 16];
                d[..8].copy_from_slice(&lane_id.to_le_bytes());
                d[8..].copy_from_slice(&(b as u64).to_le_bytes());
                d
            })
            .collect();
        DualModeLaneReport {
            lane_id,
            owner_rank,
            slot,
            narrow_slot: None,
            generation: (lane_id & 0xffff) as i64,
            consumed_tokens,
            pending_token: Some(42),
            penalties_active: false,
            sampling: Some(ember_core::stage::Sampling::default()),
            budget: 16,
            eos_count: 1,
            grammar_mask: None,
            is_prefill,
            next_narrow_prefill: None,
            next_narrow_resume: None,
            next_wide_prefill_graph: None,
            mirrored_on_peers: false,
            is_spec_ready: !is_prefill,
            is_dense_ready: false,
            spec_ceiling: 8,
            width_one: false,
            mask: None,
            block_digests: Arc::from(digests.into_boxed_slice()),
            page_ids: (0..needed_pages as u32)
                .map(|p| (owner_rank as u32) * 100 + p)
                .collect(),
        }
    }

    fn mk_reports(
        dm: &Arc<DualModeWorldState>,
        lanes_by_rank: [Vec<DualModeLaneReport>; 4],
        phase1_ready: bool,
    ) -> Vec<DualModeRankReport> {
        lanes_by_rank
            .into_iter()
            .enumerate()
            .map(|(rank, lanes)| DualModeRankReport {
                generation: 1,
                world_step: 1,
                rank,
                active_pages: lanes.iter().map(|l| l.page_ids.len()).sum(),
                owned_lane_count: lanes.len(),
                lanes,
                new_joins: Vec::new(),
                retired_lanes: Vec::new(),
                free_pages: 4_096,
                reclaimable_pages: 0,
                pages_per_rank: 8_192,
                page_tokens: crate::dual_mode::DEFAULT_PAGE_TOKENS,
                lookahead_tokens: 1,
                slot_capacity: 64,
                deferred_joins: 0,
                continuous: true,
                phase1_ready,
                cached_blocks: Arc::new(BTreeSet::new()),
                narrow_menu: Arc::new(NarrowGraphMenu::default()),
                mask_requires_wide: false,
                mirror_kv_exhausted: false,
                sharded_kv_exhausted_lanes: Vec::new(),
                sharded_logical_pages: BTreeMap::new(),
                sharded_kv_host_vmm_blocked: false,
                exact_resume_enabled: false,
                pending_host_returns: 0,
                owned_prefill_work: Vec::new(),
                prefill_chunk_tokens: 0,
                submission: 0,
                epoch_sync: None,
                dual_mode: Some(Arc::clone(dm)),
            })
            .collect()
    }

    #[test]
    fn wide_to_narrow_survives_sub_threshold_newcomer_and_transient_prefill_without_abort() {
        let mut policy = DualModePolicy::for_narrow_lanes(4, 6);
        policy.enter_max_lanes = 4;
        policy.enter_dwell_rounds = 4;
        let dm = Arc::new(DualModeWorldState::new(policy));
        dm.force_widen();
        assert_eq!(dm.active_mode(), ExecutionMode::Wide);

        let l1 = mk_lane(1, 0, 0, 300, false);
        let l2_prefill = mk_lane(2, 1, 0, 256, true);
        let l2_ready = mk_lane(2, 1, 0, 300, false);
        // Sub-threshold newcomer arriving during Phase 1 on rank 2, colliding on slot 0!
        let l3_newcomer_prefill = mk_lane(3, 2, 0, 256, true);
        let l3_newcomer_ready = mk_lane(3, 2, 0, 300, false);

        // Rounds 1..=3: transient prefill on rank 1 must NOT freeze `low_load_dwell`!
        for step in 1..=3 {
            let reports = mk_reports(
                &dm,
                [vec![l1.clone()], vec![l2_prefill.clone()], vec![], vec![]],
                false,
            );
            assert!(
                matches!(
                    decide_dual_mode_step(&reports),
                    DualModeStepDecision::RunWideStep { .. }
                ),
                "step {step} should still be dwelling"
            );
        }
        assert!(
            dm.needs_wide_transition_snapshot(),
            "dwell reached enter_dwell_rounds - 1 despite transient prefill"
        );

        // Round 4: `BeginPhase1Mirror` launches for decode-ready `l1` while `l2` is still prefilling.
        let reports = mk_reports(
            &dm,
            [vec![l1.clone()], vec![l2_prefill.clone()], vec![], vec![]],
            false,
        );
        match decide_dual_mode_step(&reports) {
            DualModeStepDecision::BeginPhase1Mirror { plan, .. } => {
                assert_eq!(plan.cursors.len(), 1);
                assert_eq!(plan.cursors[0].lane_id, 1);
            }
            other => panic!("expected BeginPhase1Mirror for decode-ready l1, got {other:?}"),
        }
        assert!(dm.mirror_in_flight());

        // Round 5: `l2` finishes prefill AND newcomer `l3` arrives while Phase 1 is in flight
        // (total active = 3 <= enter_max_lanes = 4): MUST NOT abort Phase 1!
        let reports = mk_reports(
            &dm,
            [
                vec![l1.clone()],
                vec![l2_ready.clone()],
                vec![l3_newcomer_prefill.clone()],
                vec![],
            ],
            false,
        );
        assert!(matches!(
            decide_dual_mode_step(&reports),
            DualModeStepDecision::RunWideStep { .. }
        ));
        assert!(dm.mirror_in_flight());
        assert_eq!(dm.health_snapshot().stats.mirror_aborts, 0);

        // Round 6: Phase 1 ready while newcomer `l3` is still prefilling -> stay Wide 1 round,
        // do NOT abort!
        let reports = mk_reports(
            &dm,
            [
                vec![l1.clone()],
                vec![l2_ready.clone()],
                vec![l3_newcomer_prefill],
                vec![],
            ],
            true,
        );
        assert!(matches!(
            decide_dual_mode_step(&reports),
            DualModeStepDecision::RunWideStep { .. }
        ));
        assert!(dm.mirror_in_flight());
        assert_eq!(dm.health_snapshot().stats.mirror_aborts, 0);

        // Round 7: Phase 1 ready and all 3 lanes decode-ready -> `CommitWideToNarrow` re-plans
        // collision-free narrow slots across `[l1, l2, l3]` with ZERO mirror aborts!
        let reports = mk_reports(
            &dm,
            [vec![l1], vec![l2_ready], vec![l3_newcomer_ready], vec![]],
            true,
        );
        match decide_dual_mode_step(&reports) {
            DualModeStepDecision::CommitWideToNarrow {
                plan, live_lanes, ..
            } => {
                assert_eq!(live_lanes.len(), 3);
                assert_eq!(plan.cursors.len(), 3);
                let slots: BTreeSet<usize> = plan.cursors.iter().map(|c| c.narrow_slot).collect();
                assert_eq!(
                    slots.len(),
                    3,
                    "all three lanes must get disjoint narrow slots"
                );
            }
            other => panic!("expected CommitWideToNarrow with replanned newcomer, got {other:?}"),
        }
        assert_eq!(dm.active_mode(), ExecutionMode::Narrow);
        assert_eq!(dm.health_snapshot().stats.mirror_aborts, 0);
        assert_eq!(dm.health_snapshot().stats.wide_to_narrow, 1);
    }

    #[test]
    fn wide_to_narrow_defers_when_all_lanes_prefilling_and_aborts_only_on_true_burst() {
        let mut policy = DualModePolicy::for_narrow_lanes(4, 6);
        policy.enter_max_lanes = 2;
        policy.enter_dwell_rounds = 3;
        let dm = Arc::new(DualModeWorldState::new(policy));
        dm.force_widen();

        let p1 = mk_lane(10, 0, 0, 256, true);
        let r1 = mk_lane(10, 0, 0, 300, false);

        // Dwell 3 rounds while the sole lane is prefilling: round 3 defers mirror start
        // without resetting dwell or recording a mirror abort.
        for _ in 0..3 {
            let reports = mk_reports(&dm, [vec![p1.clone()], vec![], vec![], vec![]], false);
            assert!(matches!(
                decide_dual_mode_step(&reports),
                DualModeStepDecision::RunWideStep { .. }
            ));
        }
        assert!(!dm.mirror_in_flight());
        assert_eq!(dm.health_snapshot().stats.mirror_starts, 0);
        assert_eq!(dm.health_snapshot().stats.mirror_aborts, 0);
        assert!(dm.needs_wide_transition_snapshot());

        // The very next round once `r1` finishes prefill launches `BeginPhase1Mirror` immediately.
        let reports = mk_reports(&dm, [vec![r1.clone()], vec![], vec![], vec![]], false);
        assert!(matches!(
            decide_dual_mode_step(&reports),
            DualModeStepDecision::BeginPhase1Mirror { .. }
        ));
        assert!(dm.mirror_in_flight());

        // True burst (> enter_max_lanes = 2) during Phase 1 MUST still abort cleanly!
        let r2 = mk_lane(11, 1, 0, 300, false);
        let r3 = mk_lane(12, 2, 0, 300, false);
        let burst = mk_reports(&dm, [vec![r1], vec![r2], vec![r3], vec![]], false);
        match decide_dual_mode_step(&burst) {
            DualModeStepDecision::AbortPhase1Mirror { reason, .. } => {
                assert_eq!(reason, TransitionReason::BurstResumedDuringMirror);
            }
            other => panic!("expected AbortPhase1Mirror on true burst, got {other:?}"),
        }
        assert!(!dm.mirror_in_flight());
        assert_eq!(dm.health_snapshot().stats.mirror_aborts, 1);
    }

    #[test]
    fn parked_checkpoint_cap_covers_c2048_fleet_within_bounded_host_ram() {
        // C2048 DP4-EP4: 4 ranks × (512 resident GPU snapshot rows + 512 active lanes) with 2× headroom.
        const C2048_FLEET_RESIDENT_AND_HEADROOM: usize = 4 * (512 + 512);
        const PER_RECORD_32K_BYTES: usize = std::mem::size_of::<ParkedCheckpointRecord>()
            + 256 * (std::mem::size_of::<BlockDigest>() + std::mem::size_of::<u32>())
            + 128 * std::mem::size_of::<u32>();
        const {
            assert!(MAX_PARKED_CHECKPOINTS >= C2048_FLEET_RESIDENT_AND_HEADROOM);
            assert!(std::mem::size_of::<ParkedCheckpointRecord>() <= 256);
            assert!(MAX_PARKED_CHECKPOINTS * PER_RECORD_32K_BYTES < 96 * 1024 * 1024);
        }
    }

    #[test]
    fn narrow_join_upgrades_shorter_owner_local_prefix_to_longer_cross_rank_checkpoint_and_keeps_ties_local(
    ) {
        let policy = DualModePolicy::for_narrow_lanes(4, 32);
        let dm = Arc::new(DualModeWorldState::new(policy));
        let page_tokens = 128usize;
        let prompt: Vec<u32> = (0..640u32).map(|i| 1000 + i).collect();
        let blocks: Vec<BlockDigest> = (0..5u8).map(|i| [i + 1; 16]).collect();

        // Rank 0 parks a 512-token (4-block) session checkpoint.
        dm.register_parked_checkpoint(
            0,
            512,
            blocks[..4].to_vec(),
            Vec::new(),
            vec![10, 11, 12, 13],
            Some(12),
        );

        let mk_join_reports = |owner_local_prefix_len: usize,
                               owner_free_pages: usize|
         -> Vec<DualModeRankReport> {
            let menu = Arc::new(NarrowGraphMenu {
                has_narrow_prefill: true,
                resume_graphs: vec![(4, "narrow-resume4".to_string())],
                ..Default::default()
            });
            let owner_cached: Arc<BTreeSet<BlockDigest>> = Arc::new(
                blocks[..owner_local_prefix_len / page_tokens]
                    .iter()
                    .copied()
                    .collect(),
            );
            let empty_cached = Arc::new(BTreeSet::new());
            (0..4usize)
                .map(|rank| {
                    let mut rep = DualModeRankReport {
                        generation: 1,
                        world_step: 1,
                        rank,
                        lanes: Vec::new(),
                        owned_lane_count: 0,
                        new_joins: Vec::new(),
                        retired_lanes: Vec::new(),
                        active_pages: 0,
                        free_pages: if rank == 1 { owner_free_pages } else { 256 },
                        reclaimable_pages: 0,
                        pages_per_rank: 1024,
                        page_tokens,
                        lookahead_tokens: 8,
                        slot_capacity: 64,
                        deferred_joins: 0,
                        continuous: true,
                        phase1_ready: false,
                        submission: 1,
                        cached_blocks: if rank == 1 {
                            Arc::clone(&owner_cached)
                        } else {
                            Arc::clone(&empty_cached)
                        },
                        narrow_menu: Arc::clone(&menu),
                        mask_requires_wide: false,
                        mirror_kv_exhausted: false,
                        sharded_kv_exhausted_lanes: Vec::new(),
                        sharded_logical_pages: BTreeMap::new(),
                        sharded_kv_host_vmm_blocked: false,
                        exact_resume_enabled: true,
                        pending_host_returns: 0,
                        owned_prefill_work: Vec::new(),
                        prefill_chunk_tokens: 0,
                        epoch_sync: None,
                        dual_mode: Some(Arc::clone(&dm)),
                    };
                    if rank == 1 {
                        let whole = owner_local_prefix_len / page_tokens;
                        rep.new_joins.push(NarrowJoinAnnouncement {
                            lane_id: dual_mode_lane_id(1, 42),
                            owner_rank: 1,
                            owner_local_slot: 0,
                            generation: 1,
                            prompt_tokens: Arc::new(prompt.clone()),
                            prompt_blocks: Arc::from(blocks.as_slice()),
                            owner_local_prefix_len,
                            owner_local_snapshot_row: (owner_local_prefix_len > 0).then_some(5),
                            owner_local_prefix_pages: (0..whole as u32).map(|p| 30 + p).collect(),
                            owner_exact_resume: false,
                            sampling: ember_core::stage::Sampling::default(),
                            budget: 64,
                            eos_count: 1,
                            penalties_active: false,
                            is_mtp: true,
                            has_narrow_prefill: true,
                            grammar_mask: None,
                        });
                    }
                    rep
                })
                .collect()
        };

        // Case 1: Rank 1 has shorter local hit (`shared_head` = 256 tokens, 2 blocks) and
        // even `0` free pool pages (its own `lane.pages` are pre-allocated). Must upgrade to
        // Rank 0's 512-token parked checkpoint AND strip owner binds/copies for blocks `< 2`!
        let reports_upgrade = mk_join_reports(256, 0);
        match decide_dual_mode_step(&reports_upgrade) {
            DualModeStepDecision::NarrowJoin { assignments, .. } => {
                assert_eq!(assignments.len(), 1);
                let hyd = assignments[0]
                    .hydration
                    .as_ref()
                    .expect("must upgrade to cross-rank checkpoint");
                assert_eq!(hyd.source_rank, 0);
                assert_eq!(hyd.hit_tokens, 512);
                assert_eq!(assignments[0].hydration_src_snapshot_row, Some(12));
                assert!(
                    hyd.cached_page_binds
                        .iter()
                        .all(|b| !(b.dst_rank == 1 && b.block_index < 2)),
                    "owner shared local blocks 0..2 must be stripped from cached_page_binds"
                );
                assert!(
                    hyd.page_copies
                        .iter()
                        .all(|c| !(c.dst_rank == 1 && c.block_index < 2)),
                    "owner shared local blocks 0..2 must be stripped from page_copies"
                );
                let owner_copies: Vec<usize> = hyd
                    .page_copies
                    .iter()
                    .filter(|c| c.dst_rank == 1)
                    .map(|c| c.block_index)
                    .collect();
                assert_eq!(
                    owner_copies,
                    vec![2, 3],
                    "owner rank must only P2P-copy suffix blocks 2..4"
                );
            }
            other => panic!("expected NarrowJoin upgrade, got {other:?}"),
        }

        // Case 2: Equal-length tie (`owner_local_prefix_len == 512 == parked 512`) keeps
        // owner-local hydration (`source_rank == 1`) instead of bouncing cross-rank.
        let reports_tie = mk_join_reports(512, 256);
        match decide_dual_mode_step(&reports_tie) {
            DualModeStepDecision::NarrowJoin { assignments, .. } => {
                let hyd = assignments[0]
                    .hydration
                    .as_ref()
                    .expect("tie must keep owner-local hydration");
                assert_eq!(hyd.source_rank, 1);
                assert_eq!(hyd.hit_tokens, 512);
                assert_eq!(assignments[0].hydration_src_snapshot_row, Some(5));
            }
            other => panic!("expected NarrowJoin tie-keep-local, got {other:?}"),
        }
    }

    #[test]
    fn narrow_step_fingerprint_and_decide_dual_mode_step_cover_inline_and_spill_cohorts() {
        // Verify stack-inline (<= 64) and heap-spill (> 64) narrow fingerprints
        // match `narrow_step_fingerprint` bit-for-bit.
        for count in [1usize, 16, 32, 64, 65, 96] {
            let slots: Vec<usize> = (0..count).map(|i| (i * 3) % 128).collect();
            let direct = narrow_step_fingerprint(
                3,
                42,
                "narrow-packed-verify32x8-drafts7-tokens128",
                &slots,
                count * 4,
            );
            let iter_fp = narrow_step_fingerprint_from_slots(
                3,
                42,
                "narrow-packed-verify32x8-drafts7-tokens128",
                slots.iter().copied(),
                count * 4,
            );
            assert_eq!(direct, iter_fp, "fingerprint mismatch at count={count}");
        }

        // Verify `select_split` single-pass tie-breaking matches exact min_by_key / max_by_key.
        let menu = NarrowGraphMenu {
            split_pairs: vec![
                NarrowSplitMenuEntry {
                    batch: 4,
                    proposal_width: 8,
                    width: 8,
                    drafts: 7,
                    packed: 16,
                    proposal_graph: "p4a".to_string(),
                    verify_graph: "v4a".to_string(),
                },
                NarrowSplitMenuEntry {
                    batch: 4,
                    proposal_width: 8,
                    width: 8,
                    drafts: 7,
                    packed: 16,
                    proposal_graph: "p4b".to_string(),
                    verify_graph: "v4b".to_string(),
                },
                NarrowSplitMenuEntry {
                    batch: 8,
                    proposal_width: 8,
                    width: 8,
                    drafts: 7,
                    packed: 32,
                    proposal_graph: "p8a".to_string(),
                    verify_graph: "v8a".to_string(),
                },
                NarrowSplitMenuEntry {
                    batch: 8,
                    proposal_width: 8,
                    width: 8,
                    drafts: 7,
                    packed: 32,
                    proposal_graph: "p8b".to_string(),
                    verify_graph: "v8b".to_string(),
                },
            ],
            ..Default::default()
        };
        assert_eq!(
            menu.select_split(4, 16).map(|e| e.verify_graph.as_str()),
            Some("v4a"),
            "covering tie keeps first lexicographic verify_graph"
        );
        assert_eq!(
            menu.select_split(16, 128).map(|e| e.verify_graph.as_str()),
            Some("v8b"),
            "fallback max_by_key tie keeps last entry matching Iterator::max_by_key"
        );

        // Verify unsorted narrow lanes across 4 ranks sort deterministically and
        // emit bit-exact `NarrowSpeculative` for both C16 (inline) and C65 (spill).
        for total in [16usize, 65usize] {
            let policy = DualModePolicy::for_narrow_lanes(4, 96);
            let dm = Arc::new(DualModeWorldState::new(policy));
            dm.note_narrow_prefill_step();
            assert_eq!(dm.narrow_prefill_streak(), 1);
            let shared_menu = Arc::new(NarrowGraphMenu {
                split_pairs: vec![NarrowSplitMenuEntry {
                    batch: 96,
                    proposal_width: 8,
                    width: 8,
                    drafts: 7,
                    packed: 256,
                    proposal_graph: "narrow-packed-proposal96x8-drafts7".to_string(),
                    verify_graph: "narrow-packed-verify96x8-drafts7-tokens256".to_string(),
                }],
                ..Default::default()
            });
            let mut lanes_by_rank: [Vec<DualModeLaneReport>; 4] = Default::default();
            for i in (0..total).rev() {
                let rank = i % 4;
                let mut lane =
                    mk_lane(dual_mode_lane_id(rank, (i + 1) as u64), rank, i, 256, false);
                lane.narrow_slot = Some(i);
                lane.mirrored_on_peers = true;
                lane.is_spec_ready = true;
                lane.spec_ceiling = 6;
                lanes_by_rank[rank].push(lane);
            }
            let mut reports = mk_reports(&dm, lanes_by_rank, false);
            for r in &mut reports {
                r.slot_capacity = 96;
                r.narrow_menu = Arc::clone(&shared_menu);
            }
            match decide_dual_mode_step(&reports) {
                DualModeStepDecision::NarrowSpeculative {
                    proposal_graph,
                    verify_graph,
                    cohort,
                    total_rows,
                    bypass_midpoint,
                    fingerprint,
                    ..
                } => {
                    assert_eq!(
                        proposal_graph.as_deref(),
                        Some("narrow-packed-proposal96x8-drafts7")
                    );
                    assert_eq!(verify_graph, "narrow-packed-verify96x8-drafts7-tokens256");
                    assert_eq!(cohort.len(), total);
                    assert_eq!(total_rows, total * 6);
                    assert!(bypass_midpoint);
                    let slots: Vec<usize> = cohort.iter().map(|c| c.narrow_slot).collect();
                    let expected_slots: Vec<usize> = (0..total).collect();
                    assert_eq!(slots, expected_slots);
                    assert_eq!(
                        fingerprint,
                        narrow_step_fingerprint(3, 1, &verify_graph, &slots, total_rows)
                    );
                    assert_eq!(
                        dm.narrow_prefill_streak(),
                        0,
                        "speculative decode step must reset lock-free narrow_prefill_streak"
                    );
                }
                other => panic!("expected NarrowSpeculative for total={total}, got {other:?}"),
            }
        }
    }

    #[test]
    fn dual_mode_widens_immediately_when_deferred_siblings_exceed_narrow_cap() {
        let policy = DualModePolicy::for_narrow_lanes(4, 32);
        let dm = Arc::new(DualModeWorldState::new(policy));
        let mut lanes_by_rank: [Vec<DualModeLaneReport>; 4] = Default::default();
        for (rank, lanes) in lanes_by_rank.iter_mut().enumerate() {
            lanes.push(mk_lane(dual_mode_lane_id(rank, 1), rank, 0, 256, true));
        }
        let mut reports = mk_reports(&dm, lanes_by_rank, false);
        for r in &mut reports {
            r.deferred_joins = 127;
        }
        match decide_dual_mode_step(&reports) {
            DualModeStepDecision::WidenImmediate { .. } => {}
            other => panic!(
                "4 active pioneers + 508 deferred siblings must widen out of Narrow, got {other:?}"
            ),
        }
        assert_eq!(dm.active_mode(), crate::dual_mode::ExecutionMode::Wide);
    }

    /// Verbatim pre-optimization `plan_owner_local_prefix_hydration` oracle for
    /// differential parity testing.
    fn legacy_plan_owner_local_prefix_hydration(
        ann: &NarrowJoinAnnouncement,
        world_size: usize,
        peer_cached: &[&BTreeSet<BlockDigest>],
        peer_free: &[usize],
        geometry: TransferGeometry,
        allow_exact_resume: bool,
    ) -> Option<(CheckpointHydrationPlan, Option<usize>)> {
        let hit_tokens = ann.owner_local_prefix_len;
        let is_exact_full = hit_tokens == ann.prompt_tokens.len();
        if hit_tokens == 0
            || hit_tokens > ann.prompt_tokens.len()
            || (is_exact_full && !allow_exact_resume)
        {
            return None;
        }
        let page_tokens = geometry.page_tokens.max(1);
        let hit_blocks = hit_tokens / page_tokens;
        let needs_tail_page = !hit_tokens.is_multiple_of(page_tokens);
        let src_row = ann.owner_local_snapshot_row;
        if (needs_tail_page || hit_blocks == 0 || is_exact_full) && src_row.is_none() {
            return None;
        }
        if ann.owner_local_prefix_pages.len() < hit_blocks || ann.prompt_blocks.len() < hit_blocks {
            return None;
        }
        let mut cached_page_binds = Vec::new();
        let mut page_copies = Vec::new();
        let mut prefix_reused_pages = 0usize;
        let mut peer_needed = vec![0usize; world_size];
        let mut total_tx = 0u64;
        let mut rx_per_peer = vec![0u64; world_size];
        let mut snapshot_copies = 0usize;

        for dst_rank in 0..world_size {
            if dst_rank == ann.owner_rank {
                continue;
            }
            let peer_set = peer_cached[dst_rank];
            for block_index in 0..hit_blocks {
                let block_digest = ann.prompt_blocks[block_index];
                if peer_set.contains(&block_digest) {
                    cached_page_binds.push(PeerCachedPageBind {
                        lane_id: ann.lane_id,
                        dst_rank,
                        block_index,
                        block_digest,
                    });
                    prefix_reused_pages += 1;
                } else {
                    page_copies.push(PeerPageCopy {
                        lane_id: ann.lane_id,
                        src_rank: ann.owner_rank,
                        dst_rank,
                        block_index,
                        src_page_id: ann.owner_local_prefix_pages[block_index],
                        bytes: geometry.page_bytes,
                    });
                    peer_needed[dst_rank] += 1;
                    let pb = geometry.page_bytes as u64;
                    total_tx = total_tx.saturating_add(pb);
                    rx_per_peer[dst_rank] = rx_per_peer[dst_rank].saturating_add(pb);
                }
            }
            if needs_tail_page {
                peer_needed[dst_rank] += 1;
            }
            if src_row.is_some() {
                snapshot_copies += 1;
                let sb = geometry.state_row_bytes as u64;
                total_tx = total_tx.saturating_add(sb);
                rx_per_peer[dst_rank] = rx_per_peer[dst_rank].saturating_add(sb);
            }
            if peer_needed[dst_rank] > peer_free[dst_rank] {
                return None;
            }
        }

        let max_peer_rx = rx_per_peer.into_iter().max().unwrap_or(0);
        let bottleneck_bytes = max_peer_rx.max(total_tx);
        let estimated_us = geometry.bytes_to_us(bottleneck_bytes);
        Some((
            CheckpointHydrationPlan {
                checkpoint_id: ann.lane_id,
                source_rank: ann.owner_rank,
                hit_blocks,
                hit_tokens,
                prefix_reused_pages,
                cached_page_binds,
                page_copies,
                snapshot_copies,
                total_bytes: total_tx,
                bottleneck_bytes,
                estimated_us,
            },
            src_row,
        ))
    }

    #[test]
    fn dense_slot_bitset_lane_tables_hydration_and_packed_prefill_match_legacy_oracles() {
        // 1. DenseSlotBitset vs BTreeSet across inline (<=512), heap (>512), and
        //    synthetic usize::MAX pigeonhole-bounded limits.
        let mut rng = 0x517c_c1b7_2722_0a95u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for &(cap, n_used, n_joins) in &[
            (16usize, 8usize, 12usize),
            (64, 40, 30),
            (512, 300, 250),
            (600, 350, 280),
            (usize::MAX, 20, 40),
        ] {
            let mut ref_used = BTreeSet::new();
            let bitset_limit = cap.min(n_used.saturating_add(n_joins));
            let mut fast = DenseSlotBitset::new(bitset_limit);
            for _ in 0..n_used {
                let s = (next() as usize) % cap.min(700);
                ref_used.insert(s);
                fast.mark_used(s);
            }
            for step in 0..n_joins {
                let expected = (0..cap).find(|s| !ref_used.contains(s));
                let got = fast.alloc_lowest_free();
                assert_eq!(got, expected, "cap={cap} step={step}");
                if let Some(s) = expected {
                    ref_used.insert(s);
                }
            }
        }

        // 2. LaneIdSet and LaneSlotMap across 0, u64::MAX, inline (<=32), and heap (>32).
        for &count in &[0usize, 1, 16, 32, 33, 128, 512] {
            let mut set = LaneIdSet::with_expected(count);
            let mut map = LaneSlotMap::with_expected(count);
            let mut ref_map = BTreeMap::new();
            for i in 0..count {
                let id = match i {
                    0 => 0u64,
                    1 => u64::MAX,
                    _ => next(),
                };
                let slot = i * 3 + 1;
                set.insert(id);
                map.insert(id, slot);
                ref_map.insert(id, slot);
            }
            for (&id, &slot) in &ref_map {
                assert!(set.contains(id));
                assert_eq!(map.get(id), Some(slot));
            }
            for _ in 0..64 {
                let probe = next();
                assert_eq!(set.contains(probe), ref_map.contains_key(&probe));
                assert_eq!(map.get(probe), ref_map.get(&probe).copied());
            }
        }

        // 3. plan_owner_local_prefix_hydration exact parity across empty/partial/full
        //    peer caches, tail pages, exact-resume, and tight peer headroom.
        let geom = TransferGeometry {
            page_tokens: 128,
            page_bytes: 512 * 1024,
            state_row_bytes: 16 * 1024 * 1024,
            histogram_bytes: 64 * 1024,
            peer_bandwidth_gb_s: 20.0,
        };
        for &world_size in &[2usize, 4, 8, 20] {
            let blocks: Vec<BlockDigest> = (0..48usize)
                .map(|b| {
                    let mut d = [0u8; 16];
                    d[..8].copy_from_slice(&(b as u64 + 1).to_le_bytes());
                    d
                })
                .collect();
            let pages: Vec<u32> = (0..48u32).map(|i| 100 + i).collect();
            for &(hit_tokens, prompt_len, src_row, hit_pct, tight_rank) in &[
                (4096usize, 8192usize, None, 0usize, None),
                (4096, 8192, Some(2), 50, None),
                (4160, 8192, Some(3), 100, None),
                (4096, 4096, Some(1), 25, None),
                (4096, 8192, Some(1), 0, Some(world_size - 1)),
                (4096, 8192, Some(1), 50, Some(1)),
                (64, 128, Some(0), 0, None),
                (64, 128, None, 0, None),
            ] {
                let ann = NarrowJoinAnnouncement {
                    lane_id: 77,
                    owner_rank: 0,
                    owner_local_slot: 0,
                    generation: 1,
                    prompt_tokens: Arc::new(vec![1u32; prompt_len]),
                    prompt_blocks: Arc::from(blocks.as_slice()),
                    owner_local_prefix_len: hit_tokens,
                    owner_local_snapshot_row: src_row,
                    owner_local_prefix_pages: pages.clone(),
                    owner_exact_resume: false,
                    sampling: ember_core::stage::Sampling::default(),
                    budget: 64,
                    eos_count: 1,
                    penalties_active: false,
                    is_mtp: false,
                    has_narrow_prefill: true,
                    grammar_mask: None,
                };
                let peer_sets: Vec<BTreeSet<BlockDigest>> = (0..world_size)
                    .map(|r| {
                        let mut s = BTreeSet::new();
                        if hit_pct > 0 && r > 0 {
                            for (bi, &d) in blocks.iter().enumerate() {
                                if (bi * 100) / blocks.len() < hit_pct {
                                    s.insert(d);
                                }
                            }
                        }
                        s
                    })
                    .collect();
                let peer_refs: Vec<&BTreeSet<BlockDigest>> = peer_sets.iter().collect();
                let mut peer_free = vec![256usize; world_size];
                if let Some(tr) = tight_rank {
                    peer_free[tr] = 4;
                }
                for allow_exact in [false, true] {
                    let got = plan_owner_local_prefix_hydration(
                        &ann,
                        world_size,
                        &peer_refs,
                        &peer_free,
                        geom,
                        allow_exact,
                    );
                    let expected = legacy_plan_owner_local_prefix_hydration(
                        &ann,
                        world_size,
                        &peer_refs,
                        &peer_free,
                        geom,
                        allow_exact,
                    );
                    assert_eq!(
                        got.is_some(),
                        expected.is_some(),
                        "w={world_size} hit={hit_tokens} pct={hit_pct} tight={tight_rank:?}"
                    );
                    if let (Some((gp, gr)), Some((ep, er))) = (got, expected) {
                        assert_eq!(gr, er);
                        assert_eq!(gp.checkpoint_id, ep.checkpoint_id);
                        assert_eq!(gp.source_rank, ep.source_rank);
                        assert_eq!(gp.hit_blocks, ep.hit_blocks);
                        assert_eq!(gp.hit_tokens, ep.hit_tokens);
                        assert_eq!(gp.prefix_reused_pages, ep.prefix_reused_pages);
                        assert_eq!(gp.cached_page_binds, ep.cached_page_binds);
                        assert_eq!(gp.page_copies, ep.page_copies);
                        assert_eq!(gp.snapshot_copies, ep.snapshot_copies);
                        assert_eq!(gp.total_bytes, ep.total_bytes);
                        assert_eq!(gp.bottleneck_bytes, ep.bottleneck_bytes);
                        assert_eq!(gp.estimated_us, ep.estimated_us);
                    }
                }
            }
        }

        // 4. Shared-sampling group assignment parity in select_narrow_packed_prefill
        //    across 128 lanes with mixed None/shared/distinct sampling profiles.
        let menu = NarrowGraphMenu {
            prefill_shared_sampling: true,
            prefill_batches: vec![crate::prefill_batch::BatchGraph {
                name: "narrow-terminal_packed_prefill-b16-w256-p4096".to_string(),
                batch: 16,
                tokens: 4096,
                max_query_tokens: 256,
                encoder_twin: None,
                speculation_enabled: Some(false),
            }],
            ..Default::default()
        };
        let mut owned_lanes = Vec::with_capacity(128);
        for i in 0..128usize {
            let mut l = mk_lane(i as u64 + 1, i % 4, i / 4, 0, true);
            l.narrow_slot = Some(i);
            l.next_narrow_prefill = Some(NarrowPrefillRungInfo {
                graph: "narrow-terminal_prefill256".to_string(),
                prompt_start: 0,
                prompt_end: 256,
                complete: true,
                sample: true,
                is_mtp: false,
                packable: true,
                chain_tail: Vec::new(),
            });
            l.budget = match i % 5 {
                0..=2 => 128,
                3 => 256,
                _ => 512,
            };
            l.sampling = if i % 11 == 0 {
                None
            } else {
                Some(ember_core::stage::Sampling {
                    temperature: match i % 3 {
                        0 => 0.0,
                        1 => 0.7,
                        _ => 1.0,
                    },
                    ..Default::default()
                })
            };
            owned_lanes.push(l);
        }
        let lane_refs: Vec<&DualModeLaneReport> = owned_lanes.iter().collect();
        let got = select_narrow_packed_prefill(&menu, &lane_refs, 1, 7)
            .expect("must select packed prefill cohort");
        // Verify exact settings_group equivalence against O(N^2) reference.
        let mut legacy_groups = Vec::with_capacity(lane_refs.len());
        for pos in 0..lane_refs.len() {
            let lane = lane_refs[pos];
            let mut g = pos as u64;
            if let Some(ref sampling) = lane.sampling {
                for (ep, other) in lane_refs[..pos].iter().enumerate() {
                    if let Some(ref os) = other.sampling {
                        if sampling.same_distribution(os) && lane.budget == other.budget {
                            g = ep as u64;
                            break;
                        }
                    }
                }
            }
            legacy_groups.push(g);
        }
        let mut fast_reps: Vec<(usize, &ember_core::stage::Sampling, u32)> = Vec::new();
        let mut fast_groups = Vec::with_capacity(lane_refs.len());
        for (pos, &lane) in lane_refs.iter().enumerate() {
            let mut g = pos as u64;
            if let Some(ref sampling) = lane.sampling {
                let mut found = false;
                for &(rp, rs, rb) in &fast_reps {
                    if lane.budget == rb && sampling.same_distribution(rs) {
                        g = rp as u64;
                        found = true;
                        break;
                    }
                }
                if !found {
                    fast_reps.push((pos, sampling, lane.budget));
                }
            }
            fast_groups.push(g);
        }
        assert_eq!(fast_groups, legacy_groups);
        match got {
            DualModeStepDecision::NarrowPackedPrefill { lanes, .. } => {
                assert!(lanes.len() >= 2);
            }
            other => panic!("expected NarrowPackedPrefill, got {other:?}"),
        }
    }

    #[test]
    #[ignore = "A/B microbenchmark: run with --release -- --ignored --nocapture --test-threads=1"]
    fn bench_dual_mode_live_hot_paths() {
        use std::hint::black_box;
        use std::time::Instant;

        let geom = TransferGeometry {
            page_tokens: 128,
            page_bytes: 512 * 1024,
            state_row_bytes: 16 * 1024 * 1024,
            histogram_bytes: 64 * 1024,
            peer_bandwidth_gb_s: 20.0,
        };
        let blocks: Vec<BlockDigest> = (0..64usize)
            .map(|b| {
                let mut d = [0u8; 16];
                d[..8].copy_from_slice(&(b as u64 + 1).to_le_bytes());
                d
            })
            .collect();
        let pages: Vec<u32> = (0..64u32).map(|i| 100 + i).collect();
        let ann = NarrowJoinAnnouncement {
            lane_id: 42,
            owner_rank: 0,
            owner_local_slot: 0,
            generation: 1,
            prompt_tokens: Arc::new(vec![1u32; 8192]),
            prompt_blocks: Arc::from(blocks.as_slice()),
            owner_local_prefix_len: 8192,
            owner_local_snapshot_row: Some(1),
            owner_local_prefix_pages: pages,
            owner_exact_resume: false,
            sampling: ember_core::stage::Sampling::default(),
            budget: 64,
            eos_count: 1,
            penalties_active: false,
            is_mtp: false,
            has_narrow_prefill: true,
            grammar_mask: None,
        };
        let empty_sets: Vec<BTreeSet<BlockDigest>> = (0..4).map(|_| BTreeSet::new()).collect();
        let empty_refs: Vec<&BTreeSet<BlockDigest>> = empty_sets.iter().collect();
        let peer_free = [512usize; 4];

        let mut checksum = 0usize;
        let t0 = Instant::now();
        for _ in 0..50_000 {
            let (p, _) = plan_owner_local_prefix_hydration(
                black_box(&ann),
                4,
                black_box(&empty_refs),
                black_box(&peer_free),
                geom,
                true,
            )
            .unwrap();
            checksum = checksum.wrapping_add(p.page_copies.len());
        }
        let hyd_us = t0.elapsed().as_secs_f64() * 1e6 / 50_000.0;

        // Narrow join burst with 64 existing lanes + 64 joining lanes across 4 ranks.
        let policy = DualModePolicy::for_narrow_lanes(4, 256);
        let dm = Arc::new(DualModeWorldState::new(policy));
        let mut lanes_by_rank: [Vec<DualModeLaneReport>; 4] = Default::default();
        for i in 0..64usize {
            let r = i % 4;
            let mut l = mk_lane(dual_mode_lane_id(r, (i + 1) as u64), r, i / 4, 256, false);
            l.narrow_slot = Some(i * 2);
            lanes_by_rank[r].push(l);
        }
        let mut reports = mk_reports(&dm, lanes_by_rank, false);
        for (r, report) in reports.iter_mut().enumerate().take(4) {
            report.slot_capacity = 256;
            report.free_pages = 8192;
            for j in 0..16usize {
                let lid = dual_mode_lane_id(r, (1000 + r * 16 + j) as u64);
                report.new_joins.push(NarrowJoinAnnouncement {
                    lane_id: lid,
                    owner_rank: r,
                    owner_local_slot: 32 + j,
                    generation: 1,
                    prompt_tokens: Arc::new(vec![7u32; 512]),
                    prompt_blocks: Arc::from(&blocks[..4]),
                    owner_local_prefix_len: 0,
                    owner_local_snapshot_row: None,
                    owner_local_prefix_pages: Vec::new(),
                    owner_exact_resume: false,
                    sampling: ember_core::stage::Sampling::default(),
                    budget: 64,
                    eos_count: 1,
                    penalties_active: false,
                    is_mtp: false,
                    has_narrow_prefill: true,
                    grammar_mask: None,
                });
            }
        }
        let t1 = Instant::now();
        for _ in 0..2_000 {
            if let DualModeStepDecision::NarrowJoin { assignments, .. } =
                decide_dual_mode_step(black_box(&reports))
            {
                checksum =
                    checksum.wrapping_add(assignments.iter().map(|a| a.narrow_slot).sum::<usize>());
            }
        }
        let join_us = t1.elapsed().as_secs_f64() * 1e6 / 2_000.0;

        // Shared-sampling packed prefill selection at N=128 lanes.
        let menu = NarrowGraphMenu {
            prefill_shared_sampling: true,
            prefill_batches: vec![crate::prefill_batch::BatchGraph {
                name: "narrow-terminal_packed_prefill-b16-w256-p4096".to_string(),
                batch: 16,
                tokens: 4096,
                max_query_tokens: 256,
                encoder_twin: None,
                speculation_enabled: Some(false),
            }],
            ..Default::default()
        };
        let mut pack_lanes = Vec::with_capacity(128);
        for i in 0..128usize {
            let mut l = mk_lane(i as u64 + 1, i % 4, i / 4, 0, true);
            l.narrow_slot = Some(i);
            l.next_narrow_prefill = Some(NarrowPrefillRungInfo {
                graph: "narrow-terminal_prefill256".to_string(),
                prompt_start: 0,
                prompt_end: 256,
                complete: true,
                sample: true,
                is_mtp: false,
                packable: true,
                chain_tail: Vec::new(),
            });
            l.budget = 128;
            l.sampling = Some(ember_core::stage::Sampling::default());
            pack_lanes.push(l);
        }
        let pack_refs: Vec<&DualModeLaneReport> = pack_lanes.iter().collect();
        let t2 = Instant::now();
        for _ in 0..2_000 {
            if let Some(DualModeStepDecision::NarrowPackedPrefill { lanes, .. }) =
                select_narrow_packed_prefill(black_box(&menu), black_box(&pack_refs), 1, 7)
            {
                checksum = checksum.wrapping_add(lanes.len());
            }
        }
        let pack_us = t2.elapsed().as_secs_f64() * 1e6 / 2_000.0;

        println!(
            "BENCH dual_mode_live hyd_8k_cold={hyd_us:.3}us join64_c128={join_us:.3}us pack_shared128={pack_us:.3}us chk={checksum}"
        );
    }

    fn mk_cold_join(
        owner_rank: usize,
        uid: u64,
        prompt: Vec<u32>,
        owner_local_prefix_len: usize,
        page_tokens: usize,
    ) -> NarrowJoinAnnouncement {
        let blocks: Vec<BlockDigest> = prompt
            .chunks_exact(page_tokens)
            .enumerate()
            .map(|(idx, chunk)| {
                let mut d = [0u8; 16];
                let h = hash_uncached_tail(chunk, 0);
                d[..8].copy_from_slice(&h.to_le_bytes());
                d[8..].copy_from_slice(&(idx as u64).to_le_bytes());
                d
            })
            .collect();
        NarrowJoinAnnouncement {
            lane_id: dual_mode_lane_id(owner_rank, uid),
            owner_rank,
            owner_local_slot: 0,
            generation: 1,
            prompt_tokens: Arc::new(prompt),
            prompt_blocks: Arc::from(blocks.into_boxed_slice()),
            owner_local_prefix_len,
            owner_local_snapshot_row: (owner_local_prefix_len > 0).then_some(0),
            owner_local_prefix_pages: (0..(owner_local_prefix_len / page_tokens))
                .map(|p| p as u32)
                .collect(),
            owner_exact_resume: false,
            sampling: ember_core::stage::Sampling::default(),
            budget: 64,
            eos_count: 1,
            penalties_active: false,
            is_mtp: true,
            has_narrow_prefill: true,
            grammar_mask: None,
        }
    }

    #[test]
    fn narrow_escalates_heavy_distinct_cold_joins_and_preserves_c1_stampede_and_warm() {
        let page_tokens = crate::dual_mode::DEFAULT_PAGE_TOKENS;
        let policy = DualModePolicy::for_narrow_lanes(4, 16);

        // 1. C1 long cold prompt (64k on rank 0) -> stays Narrow (NarrowJoin).
        let dm_c1 = Arc::new(DualModeWorldState::new(policy));
        let mut c1_reports = mk_reports(&dm_c1, [vec![], vec![], vec![], vec![]], false);
        for r in &mut c1_reports {
            r.prefill_chunk_tokens = 4_096;
        }
        c1_reports[0]
            .new_joins
            .push(mk_cold_join(0, 1, (0..65_536u32).collect(), 0, page_tokens));
        assert!(
            matches!(
                decide_dual_mode_step(&c1_reports),
                DualModeStepDecision::NarrowJoin { .. }
            ),
            "C1 long cold prompt must stay Narrow"
        );
        assert_eq!(dm_c1.active_mode(), ExecutionMode::Narrow);

        // 2. Identical 32k cold stampede across all 4 ranks -> deduplicates -> stays Narrow.
        let dm_stampede = Arc::new(DualModeWorldState::new(policy));
        let mut stampede_reports =
            mk_reports(&dm_stampede, [vec![], vec![], vec![], vec![]], false);
        let shared_prompt: Vec<u32> = (0..32_768u32).collect();
        for (rank, r) in stampede_reports.iter_mut().enumerate() {
            r.prefill_chunk_tokens = 4_096;
            r.new_joins.push(mk_cold_join(
                rank,
                rank as u64 + 10,
                shared_prompt.clone(),
                0,
                page_tokens,
            ));
        }
        assert!(
            matches!(
                decide_dual_mode_step(&stampede_reports),
                DualModeStepDecision::NarrowJoin { .. }
            ),
            "identical cold stampede must deduplicate and stay Narrow"
        );
        assert_eq!(dm_stampede.active_mode(), ExecutionMode::Narrow);

        // 3. Four distinct 16k cold prompts sharing a 1,280-token system preamble
        //    (parallelizable = 3 * 16,384 = 49,152 >= 2 * 4 * 4,096 = 32,768)
        //    -> immediately widens with HeavyColdPrefillBurst BEFORE NarrowJoin!
        let dm_burst = Arc::new(DualModeWorldState::new(policy));
        let mut burst_reports = mk_reports(&dm_burst, [vec![], vec![], vec![], vec![]], false);
        let preamble: Vec<u32> = (0..1_280u32).collect();
        for (rank, r) in burst_reports.iter_mut().enumerate() {
            r.prefill_chunk_tokens = 4_096;
            let mut prompt = preamble.clone();
            prompt.extend((0..15_104u32).map(|i| 100_000 + (rank as u32) * 50_000 + i));
            r.new_joins
                .push(mk_cold_join(rank, rank as u64 + 20, prompt, 0, page_tokens));
        }
        match decide_dual_mode_step(&burst_reports) {
            DualModeStepDecision::WidenImmediate { reason, .. } => {
                assert_eq!(reason, TransitionReason::HeavyColdPrefillBurst);
            }
            other => panic!("expected WidenImmediate(HeavyColdPrefillBurst), got {other:?}"),
        }
        assert_eq!(dm_burst.active_mode(), ExecutionMode::Wide);
        let snap = dm_burst.health_snapshot();
        assert_eq!(snap.stats.widen_cold_prefill, 1);
        assert_eq!(
            snap.stats.last_widen_reason,
            Some(TransitionReason::HeavyColdPrefillBurst)
        );
        assert_eq!(
            snap.to_json()["transitions"]["widen_by_reason"]["heavy_cold_prefill_burst"],
            1
        );

        // 4. Four distinct 32k prompts that are WARM locally (31,488 cached,
        //    only 1,280 uncached each -> parallelizable = 3,840 << 32,768) -> Narrow.
        let dm_warm = Arc::new(DualModeWorldState::new(policy));
        let mut warm_reports = mk_reports(&dm_warm, [vec![], vec![], vec![], vec![]], false);
        for (rank, r) in warm_reports.iter_mut().enumerate() {
            r.prefill_chunk_tokens = 4_096;
            let prompt: Vec<u32> = (0..32_768u32)
                .map(|i| 200_000 + (rank as u32) * 50_000 + i)
                .collect();
            r.new_joins.push(mk_cold_join(
                rank,
                rank as u64 + 30,
                prompt,
                31_488,
                page_tokens,
            ));
        }
        assert!(
            matches!(
                decide_dual_mode_step(&warm_reports),
                DualModeStepDecision::NarrowJoin { .. }
            ),
            "warm multi-turn delta burst must stay Narrow"
        );
        assert_eq!(dm_warm.active_mode(), ExecutionMode::Narrow);

        // 5. Cross-rank parked warm hits: 4 distinct 32k prompts arrive with
        //    owner_local_prefix_len == 0, but each matches a 31,488-token
        //    checkpoint parked on `(rank + 1) % 4` -> post-hydration uncached
        //    is 1,280/rank (parallelizable = 3,840 << 32,768) -> stays Narrow!
        let dm_parked = Arc::new(DualModeWorldState::new(policy));
        let mut parked_reports = mk_reports(&dm_parked, [vec![], vec![], vec![], vec![]], false);
        for (rank, rep) in parked_reports.iter_mut().enumerate() {
            let prompt: Vec<u32> = (0..32_768u32)
                .map(|i| 300_000 + (rank as u32) * 50_000 + i)
                .collect();
            let join = mk_cold_join(rank, rank as u64 + 40, prompt, 0, page_tokens);
            let parked_rank = (rank + 1) % 4;
            let cached_blocks = 31_488 / page_tokens;
            let _ = dm_parked.register_parked_checkpoint(
                parked_rank,
                31_488,
                join.prompt_blocks[..cached_blocks].to_vec(),
                Vec::new(),
                (0..cached_blocks as u32).collect(),
                Some(rank),
            );
            rep.prefill_chunk_tokens = 4_096;
            rep.new_joins.push(join);
        }
        assert!(
            matches!(
                decide_dual_mode_step(&parked_reports),
                DualModeStepDecision::NarrowJoin { .. }
            ),
            "cross-rank parked warm hits must subtract hydrated prefix and stay Narrow"
        );
        assert_eq!(dm_parked.active_mode(), ExecutionMode::Narrow);
    }

    #[test]
    fn narrow_escalates_midflight_enrolled_plus_joins_and_wide_holds_until_prefill_drains() {
        let mut policy = DualModePolicy::for_narrow_lanes(4, 16);
        policy.enter_dwell_rounds = 1;
        let dm = Arc::new(DualModeWorldState::new(policy));

        // 0. Already-enrolled multi-owner heavy prefill lanes (total_joins == 0)
        //    widen before launching serial NarrowPrefill.
        let dm_enrolled = Arc::new(DualModeWorldState::new(policy));
        let enrolled_lanes: [Vec<DualModeLaneReport>; 4] = std::array::from_fn(|r| {
            let mut l = mk_lane(dual_mode_lane_id(r, 90 + r as u64), r, 0, 128, true);
            l.narrow_slot = Some(r);
            vec![l]
        });
        let mut enrolled_reports = mk_reports(&dm_enrolled, enrolled_lanes, false);
        for (r, rep) in enrolled_reports.iter_mut().enumerate() {
            rep.prefill_chunk_tokens = 4_096;
            rep.owned_prefill_work.push(OwnedPrefillWork {
                uncached_tail_hash: 0x7000 + r as u64,
                uncached_tokens: 16_384,
            });
        }
        match decide_dual_mode_step(&enrolled_reports) {
            DualModeStepDecision::WidenImmediate { reason, .. } => {
                assert_eq!(reason, TransitionReason::HeavyColdPrefillBurst);
            }
            other => panic!("expected enrolled prefill HeavyColdPrefillBurst widen, got {other:?}"),
        }

        // 1. Mid-flight escalation: rank 0 already has an enrolled prefill lane
        //    with 24k remaining; ranks 1..3 join with distinct 16k cold prompts
        //    -> parallelizable = 48k >= 32,768 -> WidenImmediate(HeavyColdPrefillBurst).
        let mut r0_lane = mk_lane(dual_mode_lane_id(0, 1), 0, 0, 4_096, true);
        r0_lane.narrow_slot = Some(0);
        let mut reports = mk_reports(&dm, [vec![r0_lane], vec![], vec![], vec![]], false);
        reports[0].prefill_chunk_tokens = 4_096;
        reports[0].owned_prefill_work.push(OwnedPrefillWork {
            uncached_tail_hash: 0xaaaa,
            uncached_tokens: 24_576,
        });
        for (rank, rep) in reports.iter_mut().enumerate().skip(1) {
            rep.prefill_chunk_tokens = 4_096;
            let prompt: Vec<u32> = (0..16_384u32)
                .map(|i| 400_000 + (rank as u32) * 50_000 + i)
                .collect();
            rep.new_joins.push(mk_cold_join(
                rank,
                rank as u64 + 50,
                prompt,
                0,
                crate::dual_mode::DEFAULT_PAGE_TOKENS,
            ));
        }
        match decide_dual_mode_step(&reports) {
            DualModeStepDecision::WidenImmediate { reason, .. } => {
                assert_eq!(reason, TransitionReason::HeavyColdPrefillBurst);
            }
            other => panic!("expected mid-flight HeavyColdPrefillBurst widen, got {other:?}"),
        }
        assert_eq!(dm.active_mode(), ExecutionMode::Wide);

        // 2. While still prefilling in Wide (`observed_lanes = 4 <= enter_max_lanes`),
        //    heavy cold prefill suppresses Wide -> Narrow dwell / mirror start.
        let wide_prefill_lanes: [Vec<DualModeLaneReport>; 4] = std::array::from_fn(|r| {
            vec![mk_lane(
                dual_mode_lane_id(r, 100 + r as u64),
                r,
                0,
                4_096,
                true,
            )]
        });
        let mut wide_reports = mk_reports(&dm, wide_prefill_lanes, false);
        for (r, rep) in wide_reports.iter_mut().enumerate() {
            rep.prefill_chunk_tokens = 4_096;
            rep.owned_prefill_work.push(OwnedPrefillWork {
                uncached_tail_hash: 0x1000 + r as u64,
                uncached_tokens: 16_384,
            });
        }
        for _ in 0..3 {
            assert!(
                matches!(
                    decide_dual_mode_step(&wide_reports),
                    DualModeStepDecision::RunWideStep { .. }
                ),
                "Wide must stay in Wide while heavy distinct cold prefill is active"
            );
            assert!(!dm.mirror_in_flight());
        }

        // 3. Once cold prefill finishes (lanes become decode-ready, no prefill work),
        //    Wide immediately begins narrowing back to Narrow TP4.
        let wide_decode_lanes: [Vec<DualModeLaneReport>; 4] = std::array::from_fn(|r| {
            let mut l = mk_lane(dual_mode_lane_id(r, 100 + r as u64), r, 0, 16_384, false);
            l.is_spec_ready = true;
            vec![l]
        });
        let mut decode_reports = mk_reports(&dm, wide_decode_lanes, false);
        for rep in &mut decode_reports {
            rep.prefill_chunk_tokens = 4_096;
        }
        assert!(
            matches!(
                decide_dual_mode_step(&decode_reports),
                DualModeStepDecision::BeginPhase1Mirror { .. }
            ),
            "once cold prefill completes, Wide must smoothly initiate Narrow return"
        );

        // 4. If a fresh heavy distinct cold burst hits mid-mirror in Wide,
        //    Phase-1 mirror aborts cleanly with HeavyColdPrefillBurst.
        for (r, rep) in decode_reports.iter_mut().enumerate() {
            rep.owned_prefill_work.push(OwnedPrefillWork {
                uncached_tail_hash: 0x2000 + r as u64,
                uncached_tokens: 16_384,
            });
        }
        match decide_dual_mode_step(&decode_reports) {
            DualModeStepDecision::AbortPhase1Mirror { reason, .. } => {
                assert_eq!(reason, TransitionReason::HeavyColdPrefillBurst);
            }
            other => panic!("expected AbortPhase1Mirror(HeavyColdPrefillBurst), got {other:?}"),
        }
        assert!(!dm.mirror_in_flight());
    }

    #[test]
    fn four_rank_narrow_sa_exchange_and_verify_agreement_converge_identically() {
        let sync = Arc::new(DualModeCohortSync::new(4, Duration::from_secs(5), None));
        let mut handles = Vec::new();
        for rank in 0..4usize {
            let sync = Arc::clone(&sync);
            handles.push(std::thread::spawn(move || {
                let owned = match rank {
                    0 => vec![crate::mtp_serve::sa_tail::NarrowSaOwnedRow {
                        row_idx: 0,
                        slot: 0,
                        generation: 1,
                        legal_phase2_ceiling: 16,
                        sa_hazard: 0.9,
                        sa_diverged_hazard: 0.31,
                        sa_agree_len: ember_core::SUFFIX_AGREE_SINGLE,
                        sa_tokens: vec![10, 11, 12, 13],
                    }],
                    2 => vec![crate::mtp_serve::sa_tail::NarrowSaOwnedRow {
                        row_idx: 1,
                        slot: 1,
                        generation: 2,
                        legal_phase2_ceiling: 14,
                        sa_hazard: 0.85,
                        sa_diverged_hazard: 0.31,
                        sa_agree_len: ember_core::SUFFIX_AGREE_SINGLE,
                        sa_tokens: vec![20, 21, 22],
                    }],
                    _ => Vec::new(),
                };
                let agreed = sync
                    .agree_narrow_sa_midpoint(rank, 2, 5, 10, owned, |batch| {
                        assert_eq!(rank, 0);
                        assert_eq!(batch.rows.len(), 2);
                        Ok((32, vec![4, 3], vec![10, 9]))
                    })
                    .unwrap();
                assert_eq!(agreed.batch.rows.len(), 2);
                assert_eq!(
                    agreed.batch.rows[0].as_ref().unwrap().sa_tokens,
                    vec![10, 11, 12, 13]
                );
                assert_eq!(
                    agreed.batch.rows[1].as_ref().unwrap().sa_tokens,
                    vec![20, 21, 22]
                );
                assert_eq!(agreed.packed, 32);
                assert_eq!(agreed.sa_lens, vec![4, 3]);
                assert_eq!(agreed.prefix_limits, vec![10, 9]);
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn narrow_sa_split_decision_clamps_phase1_desired_to_proposal_width_while_selecting_sa_verifier(
    ) {
        // Reproduces `c135055` §1: Narrow SA package (`D=5, E=10, W_prop=6,
        // W_verify=16`) where `VerificationPolicy` sets `spec_ceiling = 16`.
        // Phase-1 `desired_tokens` MUST clamp to `proposal_width` (6) so
        // `narrow-packed-proposal{B}x6-drafts5` (`paged_batch.py:426`) never
        // rejects rows and Narrow SA triggers, while `select_split` still picks
        // the `tokens16` fallback verifier for `C=1`.
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            4, 32,
        )));
        let sa_menu = Arc::new(NarrowGraphMenu {
            split_pairs: vec![
                NarrowSplitMenuEntry {
                    batch: 1,
                    proposal_width: 6,
                    width: 16,
                    drafts: 5,
                    packed: 6,
                    proposal_graph: "narrow-packed-proposal1x6-drafts5".to_string(),
                    verify_graph: "narrow-packed-verify1x16-drafts5-tokens6".to_string(),
                },
                NarrowSplitMenuEntry {
                    batch: 1,
                    proposal_width: 6,
                    width: 16,
                    drafts: 5,
                    packed: 16,
                    proposal_graph: "narrow-packed-proposal1x6-drafts5".to_string(),
                    verify_graph: "narrow-packed-verify1x16-drafts5-tokens16".to_string(),
                },
            ],
            ..Default::default()
        });
        let mut l0 = mk_lane(dual_mode_lane_id(0, 1), 0, 0, 128, true);
        l0.narrow_slot = Some(0);
        l0.is_spec_ready = true;
        l0.spec_ceiling = 16;
        let lanes_by_rank: [Vec<DualModeLaneReport>; 4] = [vec![l0], vec![], vec![], vec![]];
        let mut reports = mk_reports(&dm, lanes_by_rank, false);
        for rep in &mut reports {
            rep.narrow_menu = Arc::clone(&sa_menu);
        }
        match decide_dual_mode_step(&reports) {
            DualModeStepDecision::NarrowSpeculative {
                proposal_graph,
                verify_graph,
                cohort,
                total_rows,
                ..
            } => {
                assert_eq!(
                    proposal_graph.as_deref(),
                    Some("narrow-packed-proposal1x6-drafts5")
                );
                assert_eq!(verify_graph, "narrow-packed-verify1x16-drafts5-tokens16");
                assert_eq!(cohort.len(), 1);
                assert_eq!(cohort[0].desired_tokens, 6);
                assert_eq!(total_rows, 6);
            }
            other => panic!("expected NarrowSpeculative with SA verifier, got {other:?}"),
        }
    }
}

#[cfg(test)]
#[path = "live_fallback_cohort_tests.rs"]
mod live_fallback_cohort_tests;
