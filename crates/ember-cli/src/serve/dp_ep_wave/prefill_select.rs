//! DP-EP prefill candidate collection, wait aging, deterministic lane
//! selection (in-progress -> oldest starved -> active shared-head pioneer ->
//! SRPT), and `HeteroSplit` Phase-1/2 host-deferred Engram prearming (`#2008`).
//!
//! Offer construction (`collect_dp_ep_prefill_candidates_with_waits`) and
//! execution (`dp_ep_run_active_prefill_rung`, both native and up-cast paths)
//! share the exact same [`native_prefill_lane_rank`] comparator so the token
//! count priced into [`DpEpRankStepReport`] and `ep_hetero_recv_tokens` always
//! matches the exact lane launched on the GPU.

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

use super::super::packed_prefill;
use super::graph_index::IndexedGraph;
use super::{is_ep_collective_graph, next_prefill_report, Live, PackedPrefillOffers, Serving};
use crate::dp_ep_schedule::DP_EP_PREFILL_STARVE_STEPS;
use crate::rank_group::{DpEpPrefillCandidate, DpEpRankAction, DpEpRankStepReport};
use crate::serve::{PrefillBatch, RequestPriority};
use anyhow::Result;

mod coexec_subchunk;
pub(super) use coexec_subchunk::{commit_coexec_subchunk_remainder, splice_subchunk_frame};

/// Effective prefix token count eligible for wide `coexec_prefill{T}[-no-mtp]`
/// offers and execution on `(lane, report, meta)` under `tbo_min`:
/// - Non-terminal single-lane prefill rungs contribute their full `tokens`.
/// - Two-strip TBO complete/terminal single-lane prefill rungs
///   (`tbo_min > 0 && meta.capacity >= tbo_min && meta.capacity.is_multiple_of(2)`)
///   contribute `tokens - TERMINAL_PREFILL_MIN_TOKENS` (> 0) so the re-staged
///   complete/terminal remainder always keeps at least `129` tokens (`sliding_window + 1`).
/// - Single-strip complete/terminal rungs return `None` because they already
///   overlap sibling single-strip `Decode`/`SplitVerify` natively.
#[inline]
fn coexec_effective_tokens(
    lane: &Live,
    report: &crate::contract_stage::Report,
    meta: IndexedGraph,
    tbo_min: usize,
) -> Option<usize> {
    if !meta.is_collective || !meta.is_prefill_kind || meta.is_packed_or_piped {
        return None;
    }
    let tokens = report.prompt_end.saturating_sub(report.prompt_start);
    if !meta.is_complete_prefill {
        (tokens > 0 && coexec_subchunk::lane_supports_coexec_subchunk(lane, report))
            .then_some(tokens)
    } else if tbo_min > 0
        && meta.capacity >= tbo_min
        && meta.capacity.is_multiple_of(2)
        && coexec_subchunk::lane_supports_terminal_coexec_subchunk(lane, report)
    {
        tokens
            .checked_sub(crate::contract_stage::TERMINAL_PREFILL_MIN_TOKENS)
            .filter(|&t| t > 0)
    } else {
        None
    }
}

/// Only the final sampling report can switch to a terminal co-execution graph.
/// A complete pre-snapshot report is not a sampling boundary.
fn terminal_coexec_eligible(
    lane: &Live,
    report: &crate::contract_stage::Report,
    meta: IndexedGraph,
) -> bool {
    meta.is_complete_prefill
        && meta.is_prefill_kind
        && !meta.is_packed_or_piped
        && report.sample
        && !report.pending_input
        && report.prompt_end == lane.ids.len()
        && report.prompt_end.saturating_sub(report.prompt_start)
            >= crate::contract_stage::TERMINAL_PREFILL_MIN_TOKENS
        && lane
            .mtp_prefill
            .as_ref()
            .is_none_or(|s| s.next == s.last_prefill)
}

/// Zero-`unsafe` SplitMix64 hasher for private `u64` lane-UID scratch sets
/// (process-internal monotonic `lane_uid`s, never attacker-controlled keys).
#[derive(Default)]
pub(super) struct FastU64Hasher(u64);

impl Hasher for FastU64Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        let mut z = self.0.wrapping_add(i).wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.0 = z ^ (z >> 31);
    }
}

type FastU64Set = HashSet<u64, BuildHasherDefault<FastU64Hasher>>;
pub(super) type FastU64Map<V> = HashMap<u64, V, BuildHasherDefault<FastU64Hasher>>;

/// Upper bound in entries on retained capacity for [`ACTIVE_PREFILL_UIDS`]:
/// steady-state queues up to `4,096` live lanes stay allocation-free once warmed,
/// while transient spikes above `4,096` entries shrink back after use so idle
/// worker threads do not retain oversized sets.
const ACTIVE_PREFILL_UIDS_RETAIN_CAP: usize = 4_096;

thread_local! {
    static ACTIVE_PREFILL_UIDS: RefCell<FastU64Set> = RefCell::new(FastU64Set::default());
}

#[cfg(test)]
fn reset_active_prefill_uids_scratch() {
    let _ = ACTIVE_PREFILL_UIDS.try_with(|cell| {
        if let Ok(mut active) = cell.try_borrow_mut() {
            *active = FastU64Set::default();
        }
    });
}

/// Remove retired lane UIDs from `prefill_first_seen` in `O(|lives| + |prefill_first_seen|)`
/// using a recycled TLS SplitMix64 set instead of an `O(|prefill_first_seen| * |lives|)` scan.
fn prune_prefill_first_seen(lives: &[Live], prefill_first_seen: &mut FastU64Map<u64>) {
    if prefill_first_seen.len() <= lives.len().saturating_add(64) {
        return;
    }
    ACTIVE_PREFILL_UIDS.with(|cell| {
        if let Ok(mut active) = cell.try_borrow_mut() {
            active.clear();
            active.reserve(lives.len());
            for l in lives {
                if !l.done && next_prefill_report(l).is_some() {
                    active.insert(l.lane_uid);
                }
            }
            prefill_first_seen.retain(|uid, _| active.contains(uid));
            if active.capacity() > ACTIVE_PREFILL_UIDS_RETAIN_CAP {
                active.clear();
                active.shrink_to(ACTIVE_PREFILL_UIDS_RETAIN_CAP);
            }
        } else {
            let mut active =
                FastU64Set::with_capacity_and_hasher(lives.len(), BuildHasherDefault::default());
            for l in lives {
                if !l.done && next_prefill_report(l).is_some() {
                    active.insert(l.lane_uid);
                }
            }
            prefill_first_seen.retain(|uid, _| active.contains(uid));
        }
    });
}

/// Maximum remaining uncached prompt tokens for an already-started
/// (`in_progress`) multi-chunk lane to retain unconditional finish-through
/// priority ahead of active pioneers, starved lanes, and shorter turns
/// (`2 × 4,096`-token chunks).
///
/// Lanes within `<= 8,192` tokens of entering decode finish straight through
/// without partial-progress thrashing, while `16k..134k` multi-chunk giants
/// yield to pioneers and shorter returning turns instead of monopolizing
/// 8–32 consecutive prefill waves (`c141933`).
pub(super) const DP_EP_PREFILL_FINISH_THROUGH_MAX_TOKENS: usize = 8_192;

/// Starvation-wait cooldown granted after an aged multi-chunk lane executes a
/// partial prefill chunk (`DP_EP_PREFILL_STARVE_STEPS / 4 = 8` waves).
///
/// Prevents a `32k..134k` giant that crossed `lane_wait >= 32` on Chunk 1 from
/// staying latched at `wait >= 32` for all 32 remaining chunks (which would
/// lock `hetero_prefill_rescue_active` on `2/3` of all waves and preempt
/// `PackedPrefill` + single-strip `(1, 1)` decode-overlap turns), while still
/// guaranteeing steady forward progress (`>= 1` chunk every `<= 8` waves) even
/// under continuous short-turn flood.
pub(super) const DP_EP_PREFILL_PROGRESS_COOLDOWN_STEPS: u64 = 8;

#[inline]
fn lane_prefill_cursor(lane: &Live) -> Option<(usize, usize)> {
    let (reports, next) = lane_reports_and_next(lane)?;
    let clamped = next.min(reports.len());
    let prompt_start = reports.get(clamped).map_or(usize::MAX, |r| r.prompt_start);
    Some((clamped, prompt_start))
}

/// Snapshot prefill cursors for lanes whose age is at or above the progress
/// cooldown floor (`DP_EP_PREFILL_STARVE_STEPS - DP_EP_PREFILL_PROGRESS_COOLDOWN_STEPS`)
/// right before executing a continuous prefill step.
pub(super) fn snapshot_aged_prefill_cursors(
    lives: &[Live],
    prefill_first_seen: &FastU64Map<u64>,
    offer_epoch_step: u64,
    out: &mut Vec<(u64, (usize, usize))>,
) {
    out.clear();
    let cooldown_floor =
        u64::from(DP_EP_PREFILL_STARVE_STEPS).saturating_sub(DP_EP_PREFILL_PROGRESS_COOLDOWN_STEPS);
    for lane in lives {
        if lane.done {
            continue;
        }
        let Some(&seen) = prefill_first_seen.get(&lane.lane_uid) else {
            continue;
        };
        if offer_epoch_step.saturating_sub(seen) < cooldown_floor {
            continue;
        }
        if let Some(cursor) = lane_prefill_cursor(lane) {
            out.push((lane.lane_uid, cursor));
        }
    }
}

/// Grant a bounded starvation-wait cooldown (`DP_EP_PREFILL_PROGRESS_COOLDOWN_STEPS`)
/// to any aged lane whose prefill cursor advanced on this step, and remove lanes
/// that completed prefill cleanly from `prefill_first_seen`.
pub(super) fn credit_progressed_prefill_lanes(
    lives: &[Live],
    aged_before: &[(u64, (usize, usize))],
    prefill_first_seen: &mut FastU64Map<u64>,
    new_epoch_step: u64,
) {
    if aged_before.is_empty() {
        return;
    }
    let min_first_seen = new_epoch_step.saturating_sub(
        u64::from(DP_EP_PREFILL_STARVE_STEPS).saturating_sub(DP_EP_PREFILL_PROGRESS_COOLDOWN_STEPS),
    );
    for &(uid, old_cursor) in aged_before {
        let cur_cursor = lives
            .iter()
            .find(|l| !l.done && l.lane_uid == uid)
            .and_then(lane_prefill_cursor);
        match cur_cursor {
            None => {
                prefill_first_seen.remove(&uid);
            }
            Some(new_cursor) if new_cursor != old_cursor => {
                if let Some(seen) = prefill_first_seen.get_mut(&uid) {
                    if *seen < min_first_seen {
                        *seen = min_first_seen;
                    }
                }
            }
            Some(_) => {}
        }
    }
}

/// Immutable snapshot of continuous-epoch wait-tracking state passed from offer
/// construction (`dp_ep_prefill_offers`) into step execution
/// (`dp_ep_run_active_prefill_rung` / `dp_ep_execute_hetero_split_step`).
///
/// Using the pre-increment `epoch_step` guarantees bit-identical lane choice
/// between offer pricing and GPU launch.
#[derive(Clone, Copy)]
pub(super) struct PrefillSelectContext<'a> {
    pub(super) continuous: bool,
    pub(super) first_seen: Option<&'a FastU64Map<u64>>,
    pub(super) epoch_step: u64,
}

impl<'a> PrefillSelectContext<'a> {
    #[inline]
    pub(super) fn closed() -> Self {
        Self {
            continuous: false,
            first_seen: None,
            epoch_step: 0,
        }
    }

    #[inline]
    pub(super) fn continuous_with(first_seen: &'a FastU64Map<u64>, epoch_step: u64) -> Self {
        Self {
            continuous: true,
            first_seen: Some(first_seen),
            epoch_step,
        }
    }

    #[inline]
    pub(super) fn next_epoch(self) -> Self {
        Self {
            epoch_step: self.epoch_step.saturating_add(1),
            ..self
        }
    }

    #[inline]
    pub(super) fn lane_wait(&self, lane_uid: u64) -> u32 {
        let Some(first_seen) = self.first_seen else {
            return 0;
        };
        let seen = first_seen
            .get(&lane_uid)
            .copied()
            .unwrap_or(self.epoch_step);
        u32::try_from(self.epoch_step.saturating_sub(seen)).unwrap_or(u32::MAX)
    }
}

#[inline]
fn lane_reports_and_next(lane: &Live) -> Option<(&[crate::contract_stage::Report], usize)> {
    if let Some(state) = lane.mtp_prefill.as_ref() {
        Some((state.reports.as_slice(), state.next))
    } else {
        lane.prefill
            .as_ref()
            .map(|state| (state.reports.as_slice(), state.next))
    }
}

/// Whether this lane has already executed at least one EP-collective prefill
/// chunk (distinct from leading rank-local `init*`/`restore*` rungs).
#[inline]
pub(super) fn lane_in_progress(lane: &Live) -> bool {
    let Some((reports, next)) = lane_reports_and_next(lane) else {
        return false;
    };
    let clamped_next = next.min(reports.len());
    clamped_next > 0
        && reports[..clamped_next]
            .iter()
            .rev()
            .any(|r| is_ep_collective_graph(&r.graph))
}

/// Total uncached prompt tokens still remaining across this lane's pending
/// EP-collective prefill rungs (matching `lane_prefill_progress` bit-for-bit).
#[inline]
fn lane_remaining_tokens(lane: &Live, next_report: &crate::contract_stage::Report) -> usize {
    lane_remaining_tokens_at(lane, next_report, 0)
}

/// Packed lookahead reads a future report before the live cursor advances.
/// Count work from that same report, excluding the chunk already in flight.
#[inline]
pub(super) fn lane_remaining_tokens_at(
    lane: &Live,
    next_report: &crate::contract_stage::Report,
    step_offset: usize,
) -> usize {
    let Some((reports, next)) = lane_reports_and_next(lane) else {
        return next_report
            .prompt_end
            .saturating_sub(next_report.prompt_start);
    };
    let clamped_next = next.saturating_add(step_offset).min(reports.len());
    // When only the current rung remains, `&reports[clamped_next]` is
    // `next_report`, so both branches yield `prompt_end - prompt_start`.
    if clamped_next + 1 == reports.len() {
        debug_assert!(std::ptr::eq(&reports[clamped_next], next_report));
        return next_report
            .prompt_end
            .saturating_sub(next_report.prompt_start);
    }
    let remaining: usize = reports[clamped_next..]
        .iter()
        .filter(|r| is_ep_collective_graph(&r.graph))
        .map(|r| r.prompt_end.saturating_sub(r.prompt_start))
        .sum();
    if remaining > 0 {
        remaining
    } else {
        next_report
            .prompt_end
            .saturating_sub(next_report.prompt_start)
    }
}

#[cfg(test)]
fn lane_prefill_progress(
    lane: &Live,
    next_report: &crate::contract_stage::Report,
) -> (bool, usize) {
    (
        lane_in_progress(lane),
        lane_remaining_tokens(lane, next_report),
    )
}

type NativeLaneRank = (
    bool,
    bool,
    bool,
    u32,
    bool,
    bool,
    bool,
    Reverse<usize>,
    bool,
    u32,
    Reverse<u64>,
    Reverse<usize>,
);

/// Leading 7-tuple of [`NativeLaneRank`] (`interactive_jump`,
/// `finishing_in_progress`, `starved`, `starved_wait`, `is_interactive`,
/// `is_not_background`, `is_pioneer`) used to short-circuit
/// `lane_remaining_tokens` scans when a lane is already strictly dominated on
/// priority tier.
#[inline]
fn rank_prefix(rank: &NativeLaneRank) -> (bool, bool, bool, u32, bool, bool, bool) {
    (rank.0, rank.1, rank.2, rank.3, rank.4, rank.5, rank.6)
}

#[derive(Default)]
struct FusedWavePrefillOffers {
    single: Vec<DpEpPrefillCandidate>,
    single_waits: Vec<u32>,
    single_interactive_mask: u64,
    coexec: Vec<DpEpPrefillCandidate>,
    coexec_waits: Vec<u32>,
    coexec_kv_contexts: Vec<usize>,
    coexec_interactive_mask: u64,
    cp4: Vec<DpEpPrefillCandidate>,
    cp2: Vec<DpEpPrefillCandidate>,
}

/// 4-slot MRU wrapper around `DpEpGraphIndex::resolve` for lane-selection scans
/// over homogeneous high-concurrency prefill queues.
#[inline]
fn resolve_graph_mru<'a>(
    graph_index: &super::graph_index::DpEpGraphIndex,
    rgraph: &'a str,
    cache: &mut [Option<(&'a str, IndexedGraph)>; 4],
    cache_len: &mut usize,
) -> IndexedGraph {
    for (slot_i, entry) in cache[..*cache_len].iter().enumerate() {
        if let Some((name, meta)) = entry {
            if *name == rgraph {
                let meta = *meta;
                if slot_i > 0 {
                    cache[..=slot_i].rotate_right(1);
                }
                return meta;
            }
        }
    }
    let meta = graph_index.resolve(rgraph);
    let insert_at = (*cache_len).min(cache.len() - 1);
    cache[..=insert_at].rotate_right(1);
    cache[0] = Some((rgraph, meta));
    *cache_len = (*cache_len + 1).min(cache.len());
    meta
}

/// Deterministic comparator (larger wins) shared by offer pricing and active
/// prefill launch (native and up-cast) for single-lane EP prefill graphs:
/// - Closed waves (`!continuous`) keep legacy first-match `lives` order (and
///   largest-token tie-breaking on up-cast).
/// - Continuous waves (`continuous`) run nearly-done already-started
///   (`in_progress && remaining_tokens <= DP_EP_PREFILL_FINISH_THROUGH_MAX_TOKENS`)
///   multi-chunk prompts straight through to completion (eliminating tail
///   partial-progress thrashing while preventing `32k..134k` giants from
///   monopolizing 8–32 consecutive waves), then rescue starved lanes
///   (`lane_wait >= DP_EP_PREFILL_STARVE_STEPS`) oldest-first (breaking
///   equal-age ties by active pioneer status and shortest remaining prompt),
///   then prioritize active shared-head pioneers (`is_pioneer`, unblocking
///   gated deferred siblings ahead of shorter unshared prompts), and otherwise
///   order unstarved lanes shortest-remaining-processing-time (SRPT) first
///   (breaking equal-size ties by `in_progress` continuity so equal giants
///   never ping-pong).
#[allow(dead_code)]
#[inline]
fn native_prefill_lane_rank(
    in_progress: bool,
    lane_wait: u32,
    is_pioneer: bool,
    remaining_tokens: usize,
    lane_uid: u64,
    idx: usize,
    continuous: bool,
) -> NativeLaneRank {
    native_prefill_lane_rank_with_priority(
        RequestPriority::Normal,
        in_progress,
        lane_wait,
        is_pioneer,
        remaining_tokens,
        lane_uid,
        idx,
        continuous,
    )
}

#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
#[inline]
fn native_prefill_lane_rank_with_priority(
    priority: RequestPriority,
    in_progress: bool,
    lane_wait: u32,
    is_pioneer: bool,
    remaining_tokens: usize,
    lane_uid: u64,
    idx: usize,
    continuous: bool,
) -> NativeLaneRank {
    native_prefill_lane_rank_with_qos(
        priority,
        in_progress,
        lane_wait,
        is_pioneer,
        remaining_tokens,
        lane_uid,
        idx,
        continuous,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn native_prefill_lane_rank_with_qos(
    priority: RequestPriority,
    in_progress: bool,
    lane_wait: u32,
    is_pioneer: bool,
    remaining_tokens: usize,
    lane_uid: u64,
    idx: usize,
    continuous: bool,
    allow_interactive_jump: bool,
) -> NativeLaneRank {
    if !continuous {
        return (
            false,
            false,
            false,
            0,
            false,
            false,
            false,
            Reverse(0),
            false,
            0,
            Reverse(0),
            Reverse(idx),
        );
    }
    let is_interactive = priority == RequestPriority::Interactive;
    let interactive_jump = allow_interactive_jump && is_interactive;
    let finishing_in_progress =
        in_progress && remaining_tokens <= DP_EP_PREFILL_FINISH_THROUGH_MAX_TOKENS;
    let starved = lane_wait >= DP_EP_PREFILL_STARVE_STEPS;
    let starved_wait = if starved { lane_wait } else { 0 };
    let is_not_background = priority != RequestPriority::Background;
    (
        interactive_jump,
        finishing_in_progress,
        starved,
        starved_wait,
        is_interactive,
        is_not_background,
        is_pioneer,
        Reverse(remaining_tokens),
        in_progress,
        lane_wait,
        Reverse(lane_uid),
        Reverse(idx),
    )
}

/// Select the highest-ranked native lane in `lives` whose next prefill rung
/// matches `graph`.
pub(super) fn select_best_native_prefill_lane(
    lives: &[Live],
    graph: &str,
    ctx: PrefillSelectContext<'_>,
) -> Option<usize> {
    if !ctx.continuous {
        for (idx, lane) in lives.iter().enumerate() {
            if lane.done {
                continue;
            }
            if let Some((report, _)) = next_prefill_report(lane) {
                if report.graph == graph {
                    return Some(idx);
                }
            }
        }
        return None;
    }
    let allow_interactive_jump =
        crate::dp_ep_schedule::interactive_prefill_jump_ahead_slot(ctx.epoch_step);
    let mut best: Option<(NativeLaneRank, usize)> = None;
    for (idx, lane) in lives.iter().enumerate() {
        if lane.done {
            continue;
        }
        let Some((report, _)) = next_prefill_report(lane) else {
            continue;
        };
        if report.graph != graph {
            continue;
        }
        let priority = lane.request_priority();
        let is_interactive = priority == RequestPriority::Interactive;
        let interactive_jump = allow_interactive_jump && is_interactive;
        if let Some((cur, _)) = best {
            if !interactive_jump && cur.0 {
                continue;
            }
        }
        let in_progress = lane_in_progress(lane);
        if let Some((cur, _)) = best {
            if !interactive_jump && !in_progress && cur.1 {
                continue;
            }
        }
        let is_not_background = priority != RequestPriority::Background;
        let lane_wait = ctx.lane_wait(lane.lane_uid);
        let starved = lane_wait >= DP_EP_PREFILL_STARVE_STEPS;
        let starved_wait = if starved { lane_wait } else { 0 };
        let is_pioneer = lane.active_shared_head_pioneer().is_some();
        if let Some((cur, _)) = best {
            if (
                interactive_jump,
                in_progress,
                starved,
                starved_wait,
                is_interactive,
                is_not_background,
                is_pioneer,
            ) < rank_prefix(&cur)
            {
                continue;
            }
        }
        let remaining_tokens = lane_remaining_tokens(lane, report);
        let rank = native_prefill_lane_rank_with_qos(
            priority,
            in_progress,
            lane_wait,
            is_pioneer,
            remaining_tokens,
            lane.lane_uid,
            idx,
            true,
            allow_interactive_jump,
        );
        if best.is_none_or(|(cur, _)| rank > cur) {
            best = Some((rank, idx));
        }
    }
    best.map(|(_, idx)| idx)
}

impl Serving {
    /// Advance the lockstep `prefill_epoch_step` counter on any agreed decision
    /// that executes a prefill collective (homogeneous `Prefill`/`PackedPrefill`
    /// or prefill-bearing `HeteroMain`/`HeteroSplit`).
    #[inline]
    pub(super) fn advance_prefill_epoch_step(
        decision: &crate::rank_group::DpEpStepDecision,
        prefill_epoch_step: &mut u64,
    ) {
        let ran_prefill = match decision.kind {
            crate::rank_group::DpEpStepKind::PackedPrefill
            | crate::rank_group::DpEpStepKind::Prefill => true,
            crate::rank_group::DpEpStepKind::HeteroMain
            | crate::rank_group::DpEpStepKind::HeteroSplit => {
                decision.per_rank_actions.iter().any(|action| {
                    matches!(
                        action,
                        DpEpRankAction::Prefill(_) | DpEpRankAction::PackedPrefill(_)
                    )
                })
            }
            _ => false,
        };
        if ran_prefill {
            *prefill_epoch_step = prefill_epoch_step.saturating_add(1);
        }
    }

    /// Populate `report`'s prefill offers when `has_prefill` is true, or clear
    /// `prefill_first_seen` when no prefill lanes remain on this rank.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dp_ep_prefill_offers_or_clear(
        &self,
        has_prefill: bool,
        lives: &[Live],
        refused_packed: &BTreeSet<String>,
        refused_upcasts: &BTreeSet<String>,
        continuous: bool,
        hetero_cap: usize,
        prefill_first_seen: &mut FastU64Map<u64>,
        prefill_epoch_step: u64,
        report: &mut DpEpRankStepReport,
    ) -> PackedPrefillOffers {
        if has_prefill {
            self.dp_ep_prefill_offers(
                lives,
                refused_packed,
                refused_upcasts,
                continuous,
                hetero_cap,
                prefill_first_seen,
                prefill_epoch_step,
                report,
            )
        } else {
            if !prefill_first_seen.is_empty() {
                prefill_first_seen.clear();
            }
            report.prefill_candidate_interactive_mask = 0;
            report.packed_prefill_interactive_mask = 0;
            report.coexec_prefill_candidate_interactive_mask = 0;
            PackedPrefillOffers::default()
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dp_ep_prefill_offers(
        &self,
        lives: &[Live],
        refused_packed: &BTreeSet<String>,
        refused_upcasts: &BTreeSet<String>,
        continuous: bool,
        hetero_cap: usize,
        prefill_first_seen: &mut FastU64Map<u64>,
        prefill_epoch_step: u64,
        report: &mut DpEpRankStepReport,
    ) -> PackedPrefillOffers {
        prune_prefill_first_seen(lives, prefill_first_seen);
        let packed_ctx = if continuous {
            PrefillSelectContext::continuous_with(prefill_first_seen, prefill_epoch_step)
        } else {
            PrefillSelectContext::closed()
        };
        let packed = self.dp_ep_packed_prefill_report_with_ctx(
            lives,
            refused_packed,
            continuous,
            packed_ctx,
        );
        let packed_trigger_has_interactive = packed.trigger.as_ref().is_some_and(|cohort| {
            cohort.lane_indices.iter().any(|&idx| {
                lives
                    .get(idx)
                    .is_some_and(|l| l.request_priority() == RequestPriority::Interactive)
            })
        });
        let has_unpacked_interactive = continuous
            && packed.trigger.is_some()
            && !packed_trigger_has_interactive
            && lives.iter().any(|l| {
                !l.done
                    && l.request_priority() == RequestPriority::Interactive
                    && next_prefill_report(l).is_some()
            });
        let want_single =
            packed.trigger.is_none() || (continuous && hetero_cap > 0) || has_unpacked_interactive;
        if !want_single && continuous {
            // A packed trigger suppresses single offers, not the wait of lanes
            // outside the selected cohorts. Age those lanes even when the
            // fused pass has no coexec or CP offers to collect.
            let graph_index = self.dp_ep_graph_index();
            let mut first_graph = None;
            for lane in lives.iter().filter(|lane| !lane.done) {
                let Some((r, _)) = next_prefill_report(lane) else {
                    continue;
                };
                if graph_index.is_collective(&r.graph) {
                    prefill_first_seen
                        .entry(lane.lane_uid)
                        .or_insert(prefill_epoch_step);
                    if first_graph.is_none() && self.prefill_batch == PrefillBatch::Auto {
                        first_graph = Some(r.graph.clone());
                    }
                }
            }
            // Auto can also serve the packed owner on its first native graph.
            if let Some(graph) = first_graph {
                let ctx =
                    PrefillSelectContext::continuous_with(prefill_first_seen, prefill_epoch_step);
                if let Some(best_idx) = select_best_native_prefill_lane(lives, &graph, ctx) {
                    if let Some((r, _)) = next_prefill_report(&lives[best_idx]) {
                        let n = r.prompt_end.saturating_sub(r.prompt_start);
                        if n > 0 {
                            report.packed_owner_native = Some((graph, n));
                        }
                    }
                }
            }
        }
        let coexec_max = if continuous && hetero_cap > 0 {
            report.ep_coexec_prefill_max_tokens.max(
                self.rank_world_ref()
                    .map_or(0, |w| w.parallelism().ep_coexec_prefill_max_tokens),
            )
        } else {
            0
        };
        let tbo_min = report.ep_prefill_tbo_min_tokens.max(
            self.rank_world_ref()
                .map_or(0, |w| w.parallelism().ep_prefill_tbo_min_tokens),
        );
        let (cp_max, cp_mask) = {
            let world_cp = self
                .rank_world_ref()
                .and_then(|w| w.parallelism().cp_prefill);
            let max_toks = report
                .cp_prefill_max_tokens
                .max(world_cp.map_or(0, |c| c.max_tokens));
            let mask = if report.cp_group_sizes_mask != 0 {
                report.cp_group_sizes_mask
            } else {
                world_cp.map_or(0, |c| c.group_sizes_mask)
            };
            (max_toks, mask)
        };
        let want_cp4 = cp_max > 0 && (cp_mask & ember_core::CP_GROUP_BIT_4) != 0;
        let want_cp2 = cp_max > 0 && (cp_mask & ember_core::CP_GROUP_BIT_2) != 0;

        // Single fused pass over `lives` populating single/upcast, coexec, CP4,
        // and CP2 offers while sharing one 4-slot MRU `graph_cache`, one
        // `prefill_first_seen` lookup, and lazy per-lane progress/rank state.
        let fused = self.collect_dp_ep_wave_prefill_offers_fused(
            lives,
            refused_upcasts,
            continuous,
            want_single,
            coexec_max,
            tbo_min,
            want_cp4,
            want_cp2,
            cp_max,
            Some((prefill_first_seen, prefill_epoch_step)),
        );
        if want_single {
            report.prefill_candidates = fused.single;
            report.prefill_candidate_waits = fused.single_waits;
            report.prefill_candidate_interactive_mask = fused.single_interactive_mask;
        } else {
            report.prefill_candidate_interactive_mask = 0;
        }
        if coexec_max > 0 {
            report.coexec_prefill_candidates = fused.coexec;
            report.coexec_prefill_candidate_waits = fused.coexec_waits;
            report.coexec_prefill_candidate_kv_contexts = fused.coexec_kv_contexts;
            report.coexec_prefill_candidate_interactive_mask = fused.coexec_interactive_mask;
        } else {
            report.coexec_prefill_candidate_interactive_mask = 0;
        }
        if want_cp4 {
            report.cp4_prefill_candidates = fused.cp4;
        }
        if want_cp2 {
            report.cp2_prefill_candidates = fused.cp2;
        }

        // Track oldest wait and per-cohort `Interactive` membership across both
        // triggered and piggyback packed cohorts so an aged piggyback cohort
        // cannot be preempted by a younger single and interactive cohorts jump
        // ahead cleanly.
        let mut max_packed_wait = 0u32;
        let mut packed_interactive_mask = 0u64;
        if let Some(trigger) = packed.trigger.as_ref() {
            for &idx in &trigger.lane_indices {
                if let Some(lane) = lives.get(idx) {
                    let seen = *prefill_first_seen
                        .entry(lane.lane_uid)
                        .or_insert(prefill_epoch_step);
                    let wait =
                        u32::try_from(prefill_epoch_step.saturating_sub(seen)).unwrap_or(u32::MAX);
                    max_packed_wait = max_packed_wait.max(wait);
                    if lane.request_priority() == RequestPriority::Interactive {
                        packed_interactive_mask |= 1u64;
                    }
                }
            }
        }
        for (piggy_idx, cohort) in packed.piggybacks.iter().enumerate() {
            for &idx in &cohort.lane_indices {
                if let Some(lane) = lives.get(idx) {
                    let seen = *prefill_first_seen
                        .entry(lane.lane_uid)
                        .or_insert(prefill_epoch_step);
                    let wait =
                        u32::try_from(prefill_epoch_step.saturating_sub(seen)).unwrap_or(u32::MAX);
                    max_packed_wait = max_packed_wait.max(wait);
                    if piggy_idx < 63 && lane.request_priority() == RequestPriority::Interactive {
                        packed_interactive_mask |= 1u64 << (piggy_idx + 1);
                    }
                }
            }
        }
        report.packed_prefill_max_wait = max_packed_wait;
        report.packed_prefill_interactive_mask = packed_interactive_mask;
        packed.write_report(report);
        packed
    }

    fn select_best_cp_prefill_lane(
        &self,
        lives: &[Live],
        graph: &str,
        cp_max: usize,
        refused_upcast: &BTreeSet<String>,
        ctx: PrefillSelectContext<'_>,
    ) -> Option<usize> {
        let (cp_group, target_cap) = crate::prefill_policy::cp_encoder_prefill_spec(graph)?;
        let target_no_mtp = graph.ends_with("-no-mtp");
        let graph_index = self.dp_ep_graph_index();
        let enforce_bucket_parity = match cp_group {
            4 => graph_index.has_wide_cp4_prefills(),
            2 => graph_index.has_wide_cp2_prefills(),
            _ => false,
        };
        let allow_interactive_jump = ctx.continuous
            && crate::dp_ep_schedule::interactive_prefill_jump_ahead_slot(ctx.epoch_step);
        let mut best: Option<(NativeLaneRank, usize)> = None;
        let mut graph_cache: [Option<(&str, IndexedGraph)>; 4] = [None; 4];
        let mut graph_cache_len = 0usize;
        for (idx, lane) in lives.iter().enumerate() {
            if lane.done {
                continue;
            }
            let Some((report, _)) = next_prefill_report(lane) else {
                continue;
            };
            if !packed_prefill::lane_report_packable_fields(lane, report) {
                continue;
            }
            let rgraph = report.graph.as_str();
            let meta =
                resolve_graph_mru(&graph_index, rgraph, &mut graph_cache, &mut graph_cache_len);
            if !meta.is_collective
                || !meta.is_prefill_kind
                || meta.is_complete_prefill
                || meta.is_packed_or_piped
                || meta.no_mtp != target_no_mtp
            {
                continue;
            }
            if !ctx.continuous {
                let remaining = lane_remaining_tokens(lane, report);
                if remaining <= target_cap {
                    continue;
                }
                if enforce_bucket_parity
                    && !graph_index.has_non_terminal_cp_prefill(
                        cp_group,
                        graph,
                        remaining,
                        meta.no_mtp,
                        cp_max,
                        refused_upcast,
                    )
                {
                    continue;
                }
                return Some(idx);
            }
            let priority = lane.request_priority();
            let is_interactive = priority == RequestPriority::Interactive;
            let interactive_jump = allow_interactive_jump && is_interactive;
            if let Some((cur, _)) = best {
                if !interactive_jump && cur.0 {
                    continue;
                }
            }
            let in_progress = lane_in_progress(lane);
            if let Some((cur, _)) = best {
                if !interactive_jump && !in_progress && cur.1 {
                    continue;
                }
            }
            let is_not_background = priority != RequestPriority::Background;
            let lane_wait = ctx.lane_wait(lane.lane_uid);
            let starved = lane_wait >= DP_EP_PREFILL_STARVE_STEPS;
            let starved_wait = if starved { lane_wait } else { 0 };
            let is_pioneer = lane.active_shared_head_pioneer().is_some();
            if let Some((cur, _)) = best {
                if (
                    interactive_jump,
                    in_progress,
                    starved,
                    starved_wait,
                    is_interactive,
                    is_not_background,
                    is_pioneer,
                ) < rank_prefix(&cur)
                {
                    continue;
                }
            }
            let remaining = lane_remaining_tokens(lane, report);
            if remaining <= target_cap {
                continue;
            }
            if enforce_bucket_parity
                && !graph_index.has_non_terminal_cp_prefill(
                    cp_group,
                    graph,
                    remaining,
                    meta.no_mtp,
                    cp_max,
                    refused_upcast,
                )
            {
                continue;
            }
            let rank = native_prefill_lane_rank_with_qos(
                priority,
                in_progress,
                lane_wait,
                is_pioneer,
                remaining,
                lane.lane_uid,
                idx,
                true,
                allow_interactive_jump,
            );
            if best.is_none_or(|(cur, _)| rank > cur) {
                best = Some((rank, idx));
            }
        }
        best.map(|(_, idx)| idx)
    }

    /// Collect all distinct ready EP-collective single-lane prefill graphs
    /// across live lanes on this rank (native planned rungs plus compatible
    /// wider up-cast targets) using the exact signed-kind predicate
    /// [`Self::is_dp_ep_collective_graph`] so every rung that stopped
    /// [`Self::advance_dp_ep_local_rungs`] is offered as a candidate.
    #[cfg(test)]
    pub(crate) fn collect_dp_ep_prefill_candidates(
        &self,
        lives: &[Live],
        refused_upcast: &BTreeSet<String>,
    ) -> Vec<DpEpPrefillCandidate> {
        self.collect_dp_ep_prefill_candidates_with_waits(lives, refused_upcast, false, None)
            .0
    }

    #[cfg(test)]
    pub(super) fn collect_dp_ep_prefill_candidates_with_waits(
        &self,
        lives: &[Live],
        refused_upcast: &BTreeSet<String>,
        continuous: bool,
        wait_tracker: Option<(&mut FastU64Map<u64>, u64)>,
    ) -> (Vec<DpEpPrefillCandidate>, Vec<u32>) {
        let fused = self.collect_dp_ep_wave_prefill_offers_fused(
            lives,
            refused_upcast,
            continuous,
            true,
            0,
            0,
            false,
            false,
            0,
            wait_tracker,
        );
        (fused.single, fused.single_waits)
    }

    /// Single-pass fused collector populating single/upcast, coexec, CP4, and
    /// CP2 DP-EP prefill offers in one scan of `lives`, sharing a 4-slot MRU
    /// `graph_cache`, one `prefill_first_seen` lookup, lazy progress/rank
    /// evaluation, O(1) coexec bucket indexing, and saturation-gated CP4/CP2
    /// unlocking with bit-exact parity against separate passes.
    #[allow(clippy::too_many_arguments)]
    fn collect_dp_ep_wave_prefill_offers_fused(
        &self,
        lives: &[Live],
        refused_upcast: &BTreeSet<String>,
        continuous: bool,
        want_single: bool,
        coexec_max: usize,
        tbo_min: usize,
        want_cp4: bool,
        want_cp2: bool,
        cp_max: usize,
        mut wait_tracker: Option<(&mut FastU64Map<u64>, u64)>,
    ) -> FusedWavePrefillOffers {
        let mut out_offers = FusedWavePrefillOffers::default();
        let graph_index = self.dp_ep_graph_index();
        let do_coexec = coexec_max > 0 && graph_index.has_wide_coexec_prefills();
        let do_terminal = coexec_max > 0 && graph_index.has_wide_coexec_terminals();
        let do_cp4 = want_cp4 && graph_index.has_wide_cp4_prefills();
        let do_cp2 = want_cp2 && graph_index.has_wide_cp2_prefills();
        if !want_single && !do_coexec && !do_terminal && !do_cp4 && !do_cp2 {
            return out_offers;
        }

        let allow_interactive_jump = continuous
            && crate::dp_ep_schedule::interactive_prefill_jump_ahead_slot(
                wait_tracker.as_ref().map_or(0, |(_, step)| *step),
            );
        let mut single_best_ranks: Vec<Option<NativeLaneRank>> = Vec::new();
        let mut single_expanded_max: Vec<usize> = Vec::new();
        let mut single_expanded_best_rank: Vec<Option<NativeLaneRank>> = Vec::new();

        let mut coexec_best_ranks: Vec<NativeLaneRank> = Vec::new();
        let mut coexec_pos: [[u16; 16]; 2] = [[u16::MAX; 16]; 2];

        let cp4_max_usable = if do_cp4 {
            [
                graph_index.wide_cp_max_usable_cap(4, false, cp_max, refused_upcast),
                graph_index.wide_cp_max_usable_cap(4, true, cp_max, refused_upcast),
            ]
        } else {
            [0, 0]
        };
        let cp2_max_usable = if do_cp2 {
            [
                graph_index.wide_cp_max_usable_cap(2, false, cp_max, refused_upcast),
                graph_index.wide_cp_max_usable_cap(2, true, cp_max, refused_upcast),
            ]
        } else {
            [0, 0]
        };
        let cp_sat_cap = [
            cp4_max_usable[0].max(cp2_max_usable[0]),
            cp4_max_usable[1].max(cp2_max_usable[1]),
        ];
        let mut cp_max_rem = [0usize; 2];
        let mut cp4_emitted = [0u64; 2];
        let mut cp2_emitted = [0u64; 2];

        // Shared 4-slot MRU cache of `(graph_name, meta, single_out_pos)`
        // eliminates repeated `graph_index.resolve` and `single.iter().position`
        // scans across homogeneous high-concurrency prefill queues.
        let mut graph_cache: [Option<(&str, IndexedGraph, Option<usize>)>; 4] = [None; 4];
        let mut graph_cache_len = 0usize;

        for (idx, lane) in lives.iter().enumerate() {
            if lane.done {
                continue;
            }
            let Some((report, _is_mtp)) = next_prefill_report(lane) else {
                continue;
            };
            let graph = report.graph.as_str();
            let mut cached_slot = None;
            for (slot_i, entry) in graph_cache[..graph_cache_len].iter().enumerate() {
                if let Some((cached_name, _, _)) = entry {
                    if *cached_name == graph {
                        cached_slot = Some(slot_i);
                        break;
                    }
                }
            }
            let (meta, cached_pos) = if let Some(slot_i) = cached_slot {
                let (_, meta, pos) = graph_cache[slot_i].unwrap();
                if slot_i > 0 {
                    graph_cache[..=slot_i].rotate_right(1);
                }
                (meta, pos)
            } else {
                let meta = graph_index.resolve(graph);
                if !meta.is_collective {
                    let insert_at = graph_cache_len.min(graph_cache.len() - 1);
                    graph_cache[..=insert_at].rotate_right(1);
                    graph_cache[0] = Some((graph, meta, None));
                    graph_cache_len = (graph_cache_len + 1).min(graph_cache.len());
                    continue;
                }
                (meta, None)
            };
            if !meta.is_collective {
                continue;
            }

            let tokens = report.prompt_end.saturating_sub(report.prompt_start);
            let complete = meta.is_complete_prefill;
            let non_terminal_single_prefill =
                meta.is_prefill_kind && !complete && !meta.is_packed_or_piped;
            let mut packable_cache: Option<bool> = None;
            let mut get_packable = || -> bool {
                *packable_cache.get_or_insert_with(|| {
                    packed_prefill::lane_report_packable_fields(lane, report)
                })
            };

            let coexec_tokens = if do_coexec {
                coexec_effective_tokens(lane, report, meta, tbo_min)
            } else {
                None
            };
            let terminal_target = if do_terminal && terminal_coexec_eligible(lane, report, meta) {
                graph_index.coexec_terminal_target(tokens, meta.no_mtp, coexec_max, refused_upcast)
            } else {
                None
            };
            let coexec_eligible =
                (coexec_tokens.is_some() || terminal_target.is_some()) && get_packable();
            let cp_eligible = (do_cp4 || do_cp2) && non_terminal_single_prefill && get_packable();

            if !want_single && !coexec_eligible && !cp_eligible {
                if cached_slot.is_none() {
                    let insert_at = graph_cache_len.min(graph_cache.len() - 1);
                    graph_cache[..=insert_at].rotate_right(1);
                    graph_cache[0] = Some((graph, meta, None));
                    graph_cache_len = (graph_cache_len + 1).min(graph_cache.len());
                }
                continue;
            }

            let lane_wait = if let Some((first_seen, epoch_step)) = wait_tracker.as_mut() {
                let seen = *first_seen.entry(lane.lane_uid).or_insert(*epoch_step);
                u32::try_from(epoch_step.saturating_sub(seen)).unwrap_or(u32::MAX)
            } else {
                0
            };

            // Lazy per-lane progress & rank cache shared across single/upcast,
            // coexec, and CP4/CP2 so `lane_in_progress` and
            // `lane_remaining_tokens` run at most once per lane.
            let mut in_progress_cache: Option<bool> = None;
            let mut pioneer_cache: Option<bool> = None;
            let mut remaining_cache: Option<usize> = None;
            let mut cont_rank_cache: Option<NativeLaneRank> = None;
            let priority = lane.request_priority();
            let is_interactive = priority == RequestPriority::Interactive;
            let interactive_jump = allow_interactive_jump && is_interactive;
            let is_not_background = priority != RequestPriority::Background;
            let starved = lane_wait >= DP_EP_PREFILL_STARVE_STEPS;
            let starved_wait = if starved { lane_wait } else { 0 };

            let get_prefix = |in_prog: &mut Option<bool>,
                              pioneer: &mut Option<bool>|
             -> (bool, bool, bool, u32, bool, bool, bool) {
                let ip = *in_prog.get_or_insert_with(|| lane_in_progress(lane));
                let pio =
                    *pioneer.get_or_insert_with(|| lane.active_shared_head_pioneer().is_some());
                (
                    interactive_jump,
                    ip,
                    starved,
                    starved_wait,
                    is_interactive,
                    is_not_background,
                    pio,
                )
            };
            let get_cont_rank = |in_prog: &mut Option<bool>,
                                 pioneer: &mut Option<bool>,
                                 rem_cache: &mut Option<usize>,
                                 rank_cache: &mut Option<NativeLaneRank>|
             -> NativeLaneRank {
                if let Some(r) = *rank_cache {
                    return r;
                }
                let ip = *in_prog.get_or_insert_with(|| lane_in_progress(lane));
                let pio =
                    *pioneer.get_or_insert_with(|| lane.active_shared_head_pioneer().is_some());
                let rem = *rem_cache.get_or_insert_with(|| lane_remaining_tokens(lane, report));
                let r = native_prefill_lane_rank_with_qos(
                    priority,
                    ip,
                    lane_wait,
                    pio,
                    rem,
                    lane.lane_uid,
                    idx,
                    true,
                    allow_interactive_jump,
                );
                *rank_cache = Some(r);
                r
            };

            // 1. Single-lane native + up-cast offers.
            if want_single {
                let existing_pos =
                    cached_pos.or_else(|| out_offers.single.iter().position(|c| c.graph == graph));
                let mut handled_existing_native = false;
                if let Some(pos) = existing_pos {
                    if continuous && out_offers.single[pos].native {
                        handled_existing_native = true;
                        out_offers.single_waits[pos] = out_offers.single_waits[pos].max(lane_wait);
                        if is_interactive && pos < 64 {
                            out_offers.single_interactive_mask |= 1u64 << pos;
                        }
                        let prefix = get_prefix(&mut in_progress_cache, &mut pioneer_cache);
                        let can_beat_native =
                            single_best_ranks[pos].is_none_or(|cur| prefix >= rank_prefix(&cur));
                        let needs_upcast = tokens > 0
                            && meta.is_prefill_kind
                            && (tokens > meta.capacity
                                || single_expanded_best_rank[pos]
                                    .is_none_or(|cur| prefix >= rank_prefix(&cur)));
                        if cached_slot.is_none() {
                            let insert_at = graph_cache_len.min(graph_cache.len() - 1);
                            graph_cache[..=insert_at].rotate_right(1);
                            graph_cache[0] = Some((graph, meta, Some(pos)));
                            graph_cache_len = (graph_cache_len + 1).min(graph_cache.len());
                        }
                        if can_beat_native || needs_upcast {
                            let rank = get_cont_rank(
                                &mut in_progress_cache,
                                &mut pioneer_cache,
                                &mut remaining_cache,
                                &mut cont_rank_cache,
                            );
                            if can_beat_native
                                && single_best_ranks[pos].is_none_or(|cur| rank > cur)
                            {
                                out_offers.single[pos].tokens = tokens;
                                single_best_ranks[pos] = Some(rank);
                            }
                            if needs_upcast && get_packable() {
                                let already_covered = tokens <= meta.capacity
                                    && single_expanded_best_rank[pos]
                                        .is_some_and(|cur| cur >= rank);
                                if !already_covered {
                                    graph_index.for_each_wide_upcast_target_meta(
                                        graph,
                                        meta.capacity,
                                        meta.no_mtp,
                                        meta.is_packed_or_piped,
                                        tokens,
                                        complete,
                                        refused_upcast,
                                        |target_graph, target_cap| {
                                            if let Some(tpos) = out_offers
                                                .single
                                                .iter()
                                                .position(|c| c.graph == target_graph)
                                            {
                                                if !out_offers.single[tpos].native
                                                    && single_best_ranks[tpos]
                                                        .is_none_or(|cur| rank > cur)
                                                {
                                                    out_offers.single[tpos].tokens = tokens;
                                                    single_best_ranks[tpos] = Some(rank);
                                                }
                                            } else {
                                                out_offers.single.push(DpEpPrefillCandidate {
                                                    graph: target_graph.to_owned(),
                                                    tokens,
                                                    capacity: target_cap,
                                                    native: false,
                                                    complete,
                                                });
                                                out_offers.single_waits.push(0);
                                                single_best_ranks.push(Some(rank));
                                                single_expanded_max.push(0);
                                                single_expanded_best_rank.push(None);
                                            }
                                        },
                                    );
                                    if tokens <= meta.capacity {
                                        single_expanded_max[pos] =
                                            single_expanded_max[pos].max(tokens);
                                        if single_expanded_best_rank[pos]
                                            .is_none_or(|cur| rank > cur)
                                        {
                                            single_expanded_best_rank[pos] = Some(rank);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if !handled_existing_native {
                    let rank = if continuous {
                        get_cont_rank(
                            &mut in_progress_cache,
                            &mut pioneer_cache,
                            &mut remaining_cache,
                            &mut cont_rank_cache,
                        )
                    } else {
                        native_prefill_lane_rank(
                            false,
                            lane_wait,
                            false,
                            0,
                            lane.lane_uid,
                            idx,
                            false,
                        )
                    };
                    let native_pos = if let Some(pos) = existing_pos {
                        if !out_offers.single[pos].native {
                            out_offers.single[pos].native = true;
                            out_offers.single[pos].tokens = tokens;
                            out_offers.single_waits[pos] = lane_wait;
                            single_best_ranks[pos] = Some(rank);
                        } else {
                            out_offers.single_waits[pos] =
                                out_offers.single_waits[pos].max(lane_wait);
                            if single_best_ranks[pos].is_none_or(|cur| rank > cur) {
                                out_offers.single[pos].tokens = tokens;
                                single_best_ranks[pos] = Some(rank);
                            }
                        }
                        pos
                    } else {
                        out_offers.single.push(DpEpPrefillCandidate {
                            graph: graph.to_owned(),
                            tokens,
                            capacity: meta.capacity,
                            native: true,
                            complete,
                        });
                        out_offers.single_waits.push(lane_wait);
                        single_best_ranks.push(Some(rank));
                        single_expanded_max.push(0);
                        single_expanded_best_rank.push(None);
                        out_offers.single.len() - 1
                    };
                    if is_interactive && native_pos < 64 {
                        out_offers.single_interactive_mask |= 1u64 << native_pos;
                    }
                    if cached_slot.is_none() {
                        let insert_at = graph_cache_len.min(graph_cache.len() - 1);
                        graph_cache[..=insert_at].rotate_right(1);
                        graph_cache[0] = Some((graph, meta, Some(native_pos)));
                        graph_cache_len = (graph_cache_len + 1).min(graph_cache.len());
                    }
                    if tokens > 0 && meta.is_prefill_kind && get_packable() {
                        let already_covered = if continuous {
                            tokens <= meta.capacity
                                && single_expanded_best_rank[native_pos]
                                    .is_some_and(|cur| cur >= rank)
                        } else {
                            tokens <= meta.capacity && single_expanded_max[native_pos] >= tokens
                        };
                        if !already_covered {
                            graph_index.for_each_wide_upcast_target_meta(
                                graph,
                                meta.capacity,
                                meta.no_mtp,
                                meta.is_packed_or_piped,
                                tokens,
                                complete,
                                refused_upcast,
                                |target_graph, target_cap| {
                                    if let Some(pos) = out_offers
                                        .single
                                        .iter()
                                        .position(|c| c.graph == target_graph)
                                    {
                                        if !out_offers.single[pos].native {
                                            if continuous {
                                                if single_best_ranks[pos]
                                                    .is_none_or(|cur| rank > cur)
                                                {
                                                    out_offers.single[pos].tokens = tokens;
                                                    single_best_ranks[pos] = Some(rank);
                                                }
                                            } else {
                                                out_offers.single[pos].tokens =
                                                    out_offers.single[pos].tokens.max(tokens);
                                            }
                                        }
                                    } else {
                                        out_offers.single.push(DpEpPrefillCandidate {
                                            graph: target_graph.to_owned(),
                                            tokens,
                                            capacity: target_cap,
                                            native: false,
                                            complete,
                                        });
                                        out_offers.single_waits.push(0);
                                        single_best_ranks.push(continuous.then_some(rank));
                                        single_expanded_max.push(0);
                                        single_expanded_best_rank.push(None);
                                    }
                                },
                            );
                            if tokens <= meta.capacity {
                                single_expanded_max[native_pos] =
                                    single_expanded_max[native_pos].max(tokens);
                                if continuous
                                    && single_expanded_best_rank[native_pos]
                                        .is_none_or(|cur| rank > cur)
                                {
                                    single_expanded_best_rank[native_pos] = Some(rank);
                                }
                            }
                        }
                    }
                }
            } else if cached_slot.is_none() {
                let insert_at = graph_cache_len.min(graph_cache.len() - 1);
                graph_cache[..=insert_at].rotate_right(1);
                graph_cache[0] = Some((graph, meta, None));
                graph_cache_len = (graph_cache_len + 1).min(graph_cache.len());
            }

            // 2. Rank whole terminal and prefix offers with the same lane comparator.
            if coexec_eligible {
                let nm = usize::from(meta.no_mtp);
                let prefix = get_prefix(&mut in_progress_cache, &mut pioneer_cache);
                let mut offer =
                    |tidx: usize, target_graph: &str, target_cap: usize, run_tokens: usize| {
                        let existing = if tidx < coexec_pos[nm].len() {
                            let p = coexec_pos[nm][tidx];
                            (p != u16::MAX).then_some(p as usize)
                        } else {
                            out_offers
                                .coexec
                                .iter()
                                .position(|c| c.graph == target_graph)
                        };
                        let kv_ctx = report.prompt_start.saturating_add(run_tokens);
                        if let Some(pos) = existing {
                            out_offers.coexec_waits[pos] =
                                out_offers.coexec_waits[pos].max(lane_wait);
                            if is_interactive && pos < 64 {
                                out_offers.coexec_interactive_mask |= 1u64 << pos;
                            }
                            if prefix >= rank_prefix(&coexec_best_ranks[pos]) {
                                let rank = get_cont_rank(
                                    &mut in_progress_cache,
                                    &mut pioneer_cache,
                                    &mut remaining_cache,
                                    &mut cont_rank_cache,
                                );
                                if rank > coexec_best_ranks[pos] {
                                    out_offers.coexec[pos].tokens = run_tokens;
                                    out_offers.coexec_kv_contexts[pos] = kv_ctx;
                                    coexec_best_ranks[pos] = rank;
                                }
                            }
                        } else {
                            let rank = get_cont_rank(
                                &mut in_progress_cache,
                                &mut pioneer_cache,
                                &mut remaining_cache,
                                &mut cont_rank_cache,
                            );
                            let pos = out_offers.coexec.len();
                            out_offers.coexec.push(DpEpPrefillCandidate {
                                graph: target_graph.to_owned(),
                                tokens: run_tokens,
                                capacity: target_cap,
                                native: true,
                                complete: true,
                            });
                            out_offers.coexec_waits.push(lane_wait);
                            out_offers.coexec_kv_contexts.push(kv_ctx);
                            if is_interactive && pos < 64 {
                                out_offers.coexec_interactive_mask |= 1u64 << pos;
                            }
                            coexec_best_ranks.push(rank);
                            if tidx < coexec_pos[nm].len() && pos < u16::MAX as usize {
                                coexec_pos[nm][tidx] = pos as u16;
                            }
                        }
                    };
                if let Some((idx, name, cap)) = terminal_target {
                    offer(idx, name, cap, tokens);
                }
                if let Some(effective_tokens) = coexec_tokens {
                    graph_index.for_each_wide_coexec_prefill_indexed(
                        effective_tokens,
                        meta.no_mtp,
                        coexec_max,
                        refused_upcast,
                        offer,
                    );
                }
            }

            // 3. Context-parallel prefill offers (`cp4_prefill{T}` / `cp2_prefill{T}`).
            //    Since every CP offer has constant `tokens == capacity`, only
            //    lanes strictly increasing `cp_max_rem[no_mtp]` up to saturation
            //    can ever unlock a new CP bucket, preserving exact `Vec` order
            //    with zero dead rank calculations.
            if cp_eligible {
                let nm = usize::from(meta.no_mtp);
                if cp_sat_cap[nm] > 0 && cp_max_rem[nm] <= cp_sat_cap[nm] {
                    let remaining =
                        *remaining_cache.get_or_insert_with(|| lane_remaining_tokens(lane, report));
                    if remaining > cp_max_rem[nm] {
                        cp_max_rem[nm] = remaining;
                        if do_cp4 && cp4_max_usable[nm] > 0 {
                            graph_index.for_each_non_terminal_cp_prefill_indexed(
                                4,
                                remaining,
                                meta.no_mtp,
                                cp_max,
                                refused_upcast,
                                |tidx, target_graph, target_cap| {
                                    let already = if tidx < 64 {
                                        (cp4_emitted[nm] & (1u64 << tidx)) != 0
                                    } else {
                                        out_offers.cp4.iter().any(|c| c.graph == target_graph)
                                    };
                                    if !already {
                                        if tidx < 64 {
                                            cp4_emitted[nm] |= 1u64 << tidx;
                                        }
                                        out_offers.cp4.push(DpEpPrefillCandidate {
                                            graph: target_graph.to_owned(),
                                            capacity: target_cap,
                                            tokens: target_cap,
                                            complete: false,
                                            native: true,
                                        });
                                    }
                                },
                            );
                        }
                        if do_cp2 && cp2_max_usable[nm] > 0 {
                            graph_index.for_each_non_terminal_cp_prefill_indexed(
                                2,
                                remaining,
                                meta.no_mtp,
                                cp_max,
                                refused_upcast,
                                |tidx, target_graph, target_cap| {
                                    let already = if tidx < 64 {
                                        (cp2_emitted[nm] & (1u64 << tidx)) != 0
                                    } else {
                                        out_offers.cp2.iter().any(|c| c.graph == target_graph)
                                    };
                                    if !already {
                                        if tidx < 64 {
                                            cp2_emitted[nm] |= 1u64 << tidx;
                                        }
                                        out_offers.cp2.push(DpEpPrefillCandidate {
                                            graph: target_graph.to_owned(),
                                            capacity: target_cap,
                                            tokens: target_cap,
                                            complete: false,
                                            native: true,
                                        });
                                    }
                                },
                            );
                        }
                    }
                }
            }
        }
        out_offers
    }

    /// Resolve the single active lane (`(lane_index, is_upcast)`) that Phase-2
    /// `Prefill(graph)` execution and host-deferred Engram prearming both
    /// select: deterministically ranked native match first, then a compatible
    /// smaller single-lane up-cast when `graph` is neither refused nor
    /// packed/piped.
    fn select_active_prefill_lane(
        &self,
        lives: &[Live],
        graph: &str,
        refused_upcast: &BTreeSet<String>,
        select: PrefillSelectContext<'_>,
    ) -> Option<(usize, bool)> {
        if crate::prefill_policy::is_coexec_prefill(graph) {
            if refused_upcast.contains(graph) {
                return None;
            }
            return self
                .select_best_coexec_prefill_lane(lives, graph, refused_upcast, select)
                .map(|idx| (idx, true));
        }
        if crate::prefill_policy::is_cp_prefill(graph) {
            // Mixed CP2 always needs an agreed owner/helper plan and vote;
            // it is never a single-rank prefill (including prearming).
            if crate::prefill_policy::is_coexec_cp2_prefill(graph) || refused_upcast.contains(graph)
            {
                return None;
            }
            let cp_max = self
                .rank_world_ref()
                .map_or(0, |w| w.parallelism().ep_cp_prefill_max_tokens());
            return self
                .select_best_cp_prefill_lane(lives, graph, cp_max, refused_upcast, select)
                .map(|idx| (idx, true));
        }
        if let Some(idx) = select_best_native_prefill_lane(lives, graph, select) {
            return Some((idx, false));
        }
        if !refused_upcast.contains(graph)
            && !crate::prefill_policy::is_packed_prefill(graph)
            && !crate::prefill_policy::is_piped_prefill(graph)
        {
            return self
                .select_best_upcast_prefill_lane(lives, graph, select)
                .map(|idx| (idx, true));
        }
        None
    }

    fn select_best_coexec_prefill_lane(
        &self,
        lives: &[Live],
        graph: &str,
        refused_upcast: &BTreeSet<String>,
        ctx: PrefillSelectContext<'_>,
    ) -> Option<usize> {
        let target_cap = crate::prefill_policy::coexec_prefill_capacity(graph)?;
        if target_cap == 0 {
            return None;
        }
        let target_no_mtp = graph.ends_with("-no-mtp");
        let terminal = crate::prefill_policy::is_coexec_terminal_prefill(graph);
        let graph_index = self.dp_ep_graph_index();
        let enforce_bucket_parity = !terminal && graph_index.has_wide_coexec_prefills();
        let tbo_min = self
            .rank_world_ref()
            .map_or(0, |w| w.parallelism().ep_prefill_tbo_min_tokens);
        let allow_interactive_jump = ctx.continuous
            && crate::dp_ep_schedule::interactive_prefill_jump_ahead_slot(ctx.epoch_step);
        let mut best: Option<(NativeLaneRank, usize)> = None;
        let mut graph_cache: [Option<(&str, IndexedGraph)>; 4] = [None; 4];
        let mut graph_cache_len = 0usize;
        for (idx, lane) in lives.iter().enumerate() {
            if lane.done {
                continue;
            }
            let Some((report, _)) = next_prefill_report(lane) else {
                continue;
            };
            let rgraph = report.graph.as_str();
            let meta =
                resolve_graph_mru(&graph_index, rgraph, &mut graph_cache, &mut graph_cache_len);
            if meta.no_mtp != target_no_mtp {
                continue;
            }
            let effective_tokens = if terminal {
                let tokens = report.prompt_end.saturating_sub(report.prompt_start);
                if !terminal_coexec_eligible(lane, report, meta)
                    || graph_index
                        .coexec_terminal_target(tokens, meta.no_mtp, target_cap, refused_upcast)
                        .is_none_or(|(_, name, _)| name != graph)
                {
                    continue;
                }
                tokens
            } else if let Some(tokens) = coexec_effective_tokens(lane, report, meta, tbo_min) {
                tokens
            } else {
                continue;
            };
            if !packed_prefill::lane_report_packable_fields(lane, report) {
                continue;
            }
            if !ctx.continuous {
                if enforce_bucket_parity
                    && graph_index
                        .wide_coexec_prefill_run_tokens(
                            graph,
                            effective_tokens,
                            meta.no_mtp,
                            0,
                            refused_upcast,
                        )
                        .is_none()
                {
                    continue;
                }
                return Some(idx);
            }
            let priority = lane.request_priority();
            let is_interactive = priority == RequestPriority::Interactive;
            let interactive_jump = allow_interactive_jump && is_interactive;
            if let Some((cur, _)) = best {
                if !interactive_jump && cur.0 {
                    continue;
                }
            }
            let in_progress = lane_in_progress(lane);
            if let Some((cur, _)) = best {
                if !interactive_jump && !in_progress && cur.1 {
                    continue;
                }
            }
            let is_not_background = priority != RequestPriority::Background;
            let lane_wait = ctx.lane_wait(lane.lane_uid);
            let starved = lane_wait >= DP_EP_PREFILL_STARVE_STEPS;
            let starved_wait = if starved { lane_wait } else { 0 };
            let is_pioneer = lane.active_shared_head_pioneer().is_some();
            if let Some((cur, _)) = best {
                if (
                    interactive_jump,
                    in_progress,
                    starved,
                    starved_wait,
                    is_interactive,
                    is_not_background,
                    is_pioneer,
                ) < rank_prefix(&cur)
                {
                    continue;
                }
            }
            if enforce_bucket_parity
                && graph_index
                    .wide_coexec_prefill_run_tokens(
                        graph,
                        effective_tokens,
                        meta.no_mtp,
                        0,
                        refused_upcast,
                    )
                    .is_none()
            {
                continue;
            }
            let remaining = lane_remaining_tokens(lane, report);
            let rank = native_prefill_lane_rank_with_qos(
                priority,
                in_progress,
                lane_wait,
                is_pioneer,
                remaining,
                lane.lane_uid,
                idx,
                true,
                allow_interactive_jump,
            );
            if best.is_none_or(|(cur, _)| rank > cur) {
                best = Some((rank, idx));
            }
        }
        best.map(|(_, idx)| idx)
    }

    /// Execute one lockstep EP prefill rung for one active lane on this rank,
    /// using the deterministically ranked native match first (matching offer
    /// pricing) or up-casting / dynamically sub-chunking a compatible
    /// single-lane rung onto the world-elected `graph` instead of running
    /// zero-live idle.
    pub(super) fn dp_ep_run_active_prefill_rung(
        &mut self,
        lives: &mut [Live],
        graph: &str,
        refused_upcast: &mut BTreeSet<String>,
        select: PrefillSelectContext<'_>,
    ) -> Result<()> {
        self.dp_ep_run_active_prefill_rung_with_meta(lives, graph, refused_upcast, select)
            .map(|_| ())
    }

    /// Execute one DP-EP prefill rung and return `Ok(Some((kv_context_tokens,
    /// run_tokens)))` for the launched active lane (or `Ok(None)` when this
    /// rank launched zero-live idle) so `coexec_prefill` duration tracking knows
    /// the exact executed post-chunk KV context length (`prompt_end`) and chunk size.
    pub(super) fn dp_ep_run_active_prefill_rung_with_meta(
        &mut self,
        lives: &mut [Live],
        graph: &str,
        refused_upcast: &mut BTreeSet<String>,
        select: PrefillSelectContext<'_>,
    ) -> Result<Option<(usize, usize)>> {
        match self.select_active_prefill_lane(lives, graph, refused_upcast, select) {
            Some((idx, false)) => {
                let meta = next_prefill_report(&lives[idx])
                    .map(|(r, _)| (r.prompt_end, r.prompt_end.saturating_sub(r.prompt_start)));
                self.prefill_step(&mut lives[idx])?;
                Ok(meta)
            }
            Some((idx, true)) => {
                let meta = next_prefill_report(&lives[idx]).map(|(r, _)| {
                    coexec_subchunk::coexec_subchunk_split_end(r, graph).map_or_else(
                        || (r.prompt_end, r.prompt_end.saturating_sub(r.prompt_start)),
                        |(run_tokens, split_end)| (split_end, run_tokens),
                    )
                });
                if self.is_coexec_subchunk_rung(&lives[idx], graph) {
                    self.dp_ep_run_coexec_subchunk_rung(&mut lives[idx], graph, refused_upcast)?;
                } else {
                    self.dp_ep_run_upcast_prefill_rung(&mut lives[idx], graph, refused_upcast)?;
                }
                Ok(meta)
            }
            None => {
                self.launch_dp_ep_zero_live(graph)?;
                Ok(None)
            }
        }
    }

    fn select_best_upcast_prefill_lane(
        &self,
        lives: &[Live],
        graph: &str,
        ctx: PrefillSelectContext<'_>,
    ) -> Option<usize> {
        let graph_index = self.dp_ep_graph_index();
        let target_meta = graph_index.resolve(graph);
        let target_cap = target_meta.capacity;
        let target_complete = target_meta.is_complete_prefill;
        let target_no_mtp = target_meta.no_mtp;
        let allow_interactive_jump = ctx.continuous
            && crate::dp_ep_schedule::interactive_prefill_jump_ahead_slot(ctx.epoch_step);
        let mut best_continuous: Option<(NativeLaneRank, usize)> = None;
        let mut best_closed: Option<(usize, Reverse<usize>, usize)> = None;
        let mut graph_cache: [Option<(&str, IndexedGraph)>; 4] = [None; 4];
        let mut graph_cache_len = 0usize;
        for (idx, lane) in lives.iter().enumerate() {
            if lane.done {
                continue;
            }
            let Some((report, _is_mtp)) = next_prefill_report(lane) else {
                continue;
            };
            let tokens = report.prompt_end.saturating_sub(report.prompt_start);
            if tokens == 0 || target_cap < tokens {
                continue;
            }
            if !ctx.continuous && best_closed.is_some_and(|(bt, _, _)| tokens <= bt) {
                continue;
            }
            if !packed_prefill::lane_report_packable_fields(lane, report) {
                continue;
            }
            let rgraph = report.graph.as_str();
            let meta =
                resolve_graph_mru(&graph_index, rgraph, &mut graph_cache, &mut graph_cache_len);
            if !meta.is_collective
                || !meta.is_prefill_kind
                || meta.is_packed_or_piped
                || meta.no_mtp != target_no_mtp
                || meta.is_complete_prefill != target_complete
                || target_cap <= meta.capacity
            {
                continue;
            }
            if ctx.continuous {
                let priority = lane.request_priority();
                let is_interactive = priority == RequestPriority::Interactive;
                let interactive_jump = allow_interactive_jump && is_interactive;
                if let Some((cur, _)) = best_continuous {
                    if !interactive_jump && cur.0 {
                        continue;
                    }
                }
                let in_progress = lane_in_progress(lane);
                if let Some((cur, _)) = best_continuous {
                    if !interactive_jump && !in_progress && cur.1 {
                        continue;
                    }
                }
                let is_not_background = priority != RequestPriority::Background;
                let lane_wait = ctx.lane_wait(lane.lane_uid);
                let starved = lane_wait >= DP_EP_PREFILL_STARVE_STEPS;
                let starved_wait = if starved { lane_wait } else { 0 };
                let is_pioneer = lane.active_shared_head_pioneer().is_some();
                if let Some((cur, _)) = best_continuous {
                    if (
                        interactive_jump,
                        in_progress,
                        starved,
                        starved_wait,
                        is_interactive,
                        is_not_background,
                        is_pioneer,
                    ) < rank_prefix(&cur)
                    {
                        continue;
                    }
                }
                let remaining_tokens = lane_remaining_tokens(lane, report);
                let rank = native_prefill_lane_rank_with_qos(
                    priority,
                    in_progress,
                    lane_wait,
                    is_pioneer,
                    remaining_tokens,
                    lane.lane_uid,
                    idx,
                    true,
                    allow_interactive_jump,
                );
                if best_continuous.is_none_or(|(cur, _)| rank > cur) {
                    best_continuous = Some((rank, idx));
                }
            } else {
                let cand = (tokens, Reverse(idx), idx);
                if best_closed.is_none_or(|cur| cand > cur) {
                    best_closed = Some(cand);
                }
            }
        }
        if ctx.continuous {
            best_continuous.map(|(_, idx)| idx)
        } else {
            best_closed.map(|(_, _, idx)| idx)
        }
    }

    /// Best-effort host-only deferred Engram gather for a Phase-2 `Prefill` or
    /// `PackedPrefill` action, invoked on the CPU while Phase 1
    /// (`packed-proposal`) executes on the GPU inside
    /// [`crate::rank_group::DpEpStepKind::HeteroSplit`].
    ///
    /// Strictly uses `whole_ladder = false` (`PrefillLookahead::Deferred`), so
    /// it performs zero CUDA stream, upload-arena, or mailbox mutations while
    /// Phase 1 is in flight, and shares [`Self::select_active_prefill_lane`]
    /// (including `refused_upcast`) with [`Self::dp_ep_run_active_prefill_rung`]
    /// so refused up-cast graphs never waste host Engram gathers.
    pub(super) fn prearm_hetero_phase2_engram(
        &mut self,
        action: &DpEpRankAction,
        lives: &mut [Live],
        packed_offers: &PackedPrefillOffers,
        refused_upcast: &BTreeSet<String>,
        select: PrefillSelectContext<'_>,
    ) {
        if self.engram_delivery.is_none() || !self.engram_full() {
            return;
        }
        match action {
            DpEpRankAction::Prefill(graph) => {
                if let Some((idx, _is_upcast)) =
                    self.select_active_prefill_lane(lives, graph, refused_upcast, select)
                {
                    self.prearm_lane_next_engram_for_graph(&mut lives[idx], Some(graph));
                }
            }
            DpEpRankAction::PackedPrefill(graph) => {
                if let Some(cohort) = packed_offers.for_graph(graph) {
                    if cohort.lane_indices.len() == 1 {
                        if let Some(lane) = lives.get_mut(cohort.lane_indices[0]) {
                            self.prearm_lane_next_engram_for_graph(lane, None);
                        }
                    } else if cohort.lane_indices.len() >= 2 {
                        self.prearm_packed_cohort_engram(graph, lives, &cohort.lane_indices);
                    }
                }
            }
            _ => {}
        }
    }

    /// Arm **one** single-slot packed cohort Engram lookahead for a multi-lane
    /// (`>= 2`) Phase-2 `PackedPrefill` action rather than claiming up to `B`
    /// separate per-lane `PrefetchSlot`s (which overflows the 8-slot pool on
    /// `B = 16` cohorts and drops all partial gathers at Phase-2 stitch).
    fn prearm_packed_cohort_engram(
        &mut self,
        graph: &str,
        lives: &mut [Live],
        lane_indices: &[usize],
    ) {
        let mut lane_windows = Vec::with_capacity(lane_indices.len());
        for &idx in lane_indices {
            let Some(lane) = lives.get(idx) else {
                return;
            };
            let Some((report, _)) = next_prefill_report(lane) else {
                return;
            };
            if report.prompt_start >= report.prompt_end || report.prompt_end > lane.ids.len() {
                return;
            }
            lane_windows.push((idx, report.prompt_start, report.prompt_end));
        }
        let Some(key) = packed_prefill::build_packed_lookahead_key_if_needed(lives, &lane_windows)
        else {
            // Every lane already holds an exact matching per-lane gather;
            // Phase 2 stitches them directly with zero extra host gathers.
            return;
        };
        if self
            .engram_delivery
            .as_ref()
            .is_some_and(|d| d.has_packed_lookahead_for(&key))
        {
            return;
        }
        #[cfg(test)]
        for &(idx, start, end) in &lane_windows {
            tests::record_phase2_prearm(lives[idx].lane_uid, graph, start, end);
        }
        if !self.engram_consumes(graph) {
            return;
        }
        // All-or-nothing stitching cannot succeed because at least one lane in
        // this cohort lacks a matching gather; Phase 2 would drop every lane's
        // individual `prearmed` arm anyway. Clear them first so a saturated
        // 8-slot pool (e.g. a 16-lane arrival burst) immediately frees a pinned
        // slot for the single-slot cohort gather.
        for &(idx, _, _) in &lane_windows {
            if let Some(st) = lives[idx].mtp_prefill.as_mut() {
                st.prearmed = None;
            } else if let Some(st) = lives[idx].prefill.as_mut() {
                st.prearmed = None;
            }
        }
        let windows: Vec<crate::engram_delivery::PackedPromptWindow<'_>> = lane_windows
            .iter()
            .map(
                |&(idx, start, end)| crate::engram_delivery::PackedPromptWindow {
                    prompt: &lives[idx].ids,
                    start,
                    end,
                },
            )
            .collect();
        let _ = self.prefetch_packed_prefill_lookahead(graph, key, &windows);
    }

    fn prearm_lane_next_engram_for_graph(&mut self, lane: &mut Live, override_graph: Option<&str>) {
        let terminal =
            override_graph.filter(|g| crate::prefill_policy::is_coexec_terminal_prefill(g));
        #[cfg(test)]
        let lane_uid = lane.lane_uid;
        let Live {
            ids,
            prefill,
            mtp_prefill,
            ..
        } = lane;
        if let Some(state) = mtp_prefill.as_mut() {
            let Some(report) = state.reports.get(state.next) else {
                return;
            };
            let subchunk = override_graph
                .filter(|_| {
                    if report.sample {
                        state.next == state.last_prefill
                    } else {
                        state.next < state.last_prefill
                    }
                })
                .and_then(|g| {
                    coexec_subchunk::coexec_subchunk_split_end(report, g).map(|(_, e)| (g, e))
                });
            let (graph, start, end, is_subchunk) = match subchunk {
                Some((g, split_end)) => (g.to_owned(), report.prompt_start, split_end, true),
                None => (
                    terminal.unwrap_or(&report.graph).to_owned(),
                    report.prompt_start,
                    report.prompt_end,
                    false,
                ),
            };
            if is_subchunk {
                if let Some(crate::serve::PrearmedEngram::Gathered { pending, .. }) =
                    state.prearmed.as_ref()
                {
                    if pending.matches_subslice(ids, start, end, None).is_some() {
                        return;
                    }
                }
                state.prearmed = None;
            } else if state.prearmed.is_some() {
                return;
            }
            let seq = report.sequence;
            #[cfg(test)]
            tests::record_phase2_prearm(lane_uid, &graph, start, end);
            let _ = self.prefetch_prefill_lookahead(
                ids,
                &graph,
                seq,
                start,
                end,
                false,
                &mut state.prearmed,
            );
        } else if let Some(state) = prefill.as_mut() {
            let Some(report) = state.reports.get(state.next) else {
                return;
            };
            let subchunk = override_graph.and_then(|g| {
                coexec_subchunk::coexec_subchunk_split_end(report, g).map(|(_, e)| (g, e))
            });
            let (graph, start, end, is_subchunk) = match subchunk {
                Some((g, split_end)) => (g.to_owned(), report.prompt_start, split_end, true),
                None => (
                    terminal.unwrap_or(&report.graph).to_owned(),
                    report.prompt_start,
                    report.prompt_end,
                    false,
                ),
            };
            if is_subchunk {
                if let Some(crate::serve::PrearmedEngram::Gathered { pending, .. }) =
                    state.prearmed.as_ref()
                {
                    if pending.matches_subslice(ids, start, end, None).is_some() {
                        return;
                    }
                }
                state.prearmed = None;
            } else if state.prearmed.is_some() {
                return;
            }
            let seq = report.sequence;
            #[cfg(test)]
            tests::record_phase2_prearm(lane_uid, &graph, start, end);
            let _ = self.prefetch_prefill_lookahead(
                ids,
                &graph,
                seq,
                start,
                end,
                false,
                &mut state.prearmed,
            );
        }
    }
}

/// Select the widest non-terminal `cp4_prefill{T}[-no-mtp]` upgrade graph for
/// a single-user Narrow `C=1` prompt chunk with `remaining_tokens` uncached
/// tokens (`0 ms` handoff to `narrow-terminal_prefill` + Narrow TP4 decode).
///
/// Refuses terminal chunks (`T >= remaining_tokens`), vision/audio prompts,
/// prompt-logprob prompts, and packages without signed `CP4-EP4` support.
#[allow(dead_code)]
#[must_use]
pub(in crate::serve) fn select_narrow_cp4_upgrade<'a>(
    parallelism: &ember_core::ParallelismContract,
    graph_index: &'a super::graph_index::DpEpGraphIndex,
    remaining_tokens: usize,
    no_mtp: bool,
    is_vision_or_audio: bool,
    prompt_logprobs: bool,
    refused: &BTreeSet<String>,
) -> Option<(&'a str, usize)> {
    if is_vision_or_audio
        || prompt_logprobs
        || !parallelism.supports_cp_group(4)
        || !graph_index.has_wide_cp4_prefills()
    {
        return None;
    }
    let max_cap = parallelism.ep_cp_prefill_max_tokens();
    if max_cap == 0 || remaining_tokens <= 1 {
        return None;
    }
    graph_index.widest_non_terminal_cp_prefill_for(4, remaining_tokens, no_mtp, max_cap, refused)
}

#[cfg(test)]
pub(super) mod tests;
