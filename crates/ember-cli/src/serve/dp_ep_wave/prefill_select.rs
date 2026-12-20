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
use crate::serve::PrefillBatch;
use anyhow::Result;

mod coexec_subchunk;
pub(super) use coexec_subchunk::splice_subchunk_frame;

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

/// Zero-`unsafe` SplitMix64 hasher for private `u64` lane-UID scratch sets
/// (process-internal monotonic `lane_uid`s, never attacker-controlled keys).
#[derive(Default)]
struct FastU64Hasher(u64);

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
fn prune_prefill_first_seen(lives: &[Live], prefill_first_seen: &mut HashMap<u64, u64>) {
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
    prefill_first_seen: &HashMap<u64, u64>,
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
    prefill_first_seen: &mut HashMap<u64, u64>,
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
    pub(super) first_seen: Option<&'a HashMap<u64, u64>>,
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
    pub(super) fn continuous_with(first_seen: &'a HashMap<u64, u64>, epoch_step: u64) -> Self {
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
    u32,
    bool,
    Reverse<usize>,
    bool,
    u32,
    Reverse<u64>,
    Reverse<usize>,
);

/// Leading 4-tuple of [`NativeLaneRank`] (`in_progress`, `starved`,
/// `starved_wait`, `is_pioneer`) used to short-circuit `lane_remaining_tokens`
/// scans when a lane is already strictly dominated on priority tier.
#[inline]
fn rank_prefix(rank: &NativeLaneRank) -> (bool, bool, u32, bool) {
    (rank.0, rank.1, rank.2, rank.3)
}

#[derive(Default)]
struct FusedWavePrefillOffers {
    single: Vec<DpEpPrefillCandidate>,
    single_waits: Vec<u32>,
    coexec: Vec<DpEpPrefillCandidate>,
    coexec_waits: Vec<u32>,
    coexec_kv_contexts: Vec<usize>,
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
    if !continuous {
        return (
            false,
            false,
            0,
            false,
            Reverse(0),
            false,
            0,
            Reverse(0),
            Reverse(idx),
        );
    }
    let finishing_in_progress =
        in_progress && remaining_tokens <= DP_EP_PREFILL_FINISH_THROUGH_MAX_TOKENS;
    let starved = lane_wait >= DP_EP_PREFILL_STARVE_STEPS;
    let starved_wait = if starved { lane_wait } else { 0 };
    (
        finishing_in_progress,
        starved,
        starved_wait,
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
        let in_progress = lane_in_progress(lane);
        if let Some((cur, _)) = best {
            if !in_progress && cur.0 {
                continue;
            }
        }
        let lane_wait = ctx.lane_wait(lane.lane_uid);
        let starved = lane_wait >= DP_EP_PREFILL_STARVE_STEPS;
        let starved_wait = if starved { lane_wait } else { 0 };
        let is_pioneer = lane.active_shared_head_pioneer().is_some();
        if let Some((cur, _)) = best {
            if (in_progress, starved, starved_wait, is_pioneer) < rank_prefix(&cur) {
                continue;
            }
        }
        let remaining_tokens = lane_remaining_tokens(lane, report);
        let rank = native_prefill_lane_rank(
            in_progress,
            lane_wait,
            is_pioneer,
            remaining_tokens,
            lane.lane_uid,
            idx,
            true,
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
        prefill_first_seen: &mut HashMap<u64, u64>,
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
        prefill_first_seen: &mut HashMap<u64, u64>,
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
        let want_single = packed.trigger.is_none() || (continuous && hetero_cap > 0);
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
        }
        if coexec_max > 0 {
            report.coexec_prefill_candidates = fused.coexec;
            report.coexec_prefill_candidate_waits = fused.coexec_waits;
            report.coexec_prefill_candidate_kv_contexts = fused.coexec_kv_contexts;
        }
        if want_cp4 {
            report.cp4_prefill_candidates = fused.cp4;
        }
        if want_cp2 {
            report.cp2_prefill_candidates = fused.cp2;
        }

        // Track oldest wait across both triggered and piggyback packed cohorts
        // so an aged piggyback cohort cannot be preempted by a younger single.
        let mut max_packed_wait = 0u32;
        for cohort in packed.trigger.iter().chain(packed.piggybacks.iter()) {
            for &idx in &cohort.lane_indices {
                if let Some(lane) = lives.get(idx) {
                    let seen = *prefill_first_seen
                        .entry(lane.lane_uid)
                        .or_insert(prefill_epoch_step);
                    let wait =
                        u32::try_from(prefill_epoch_step.saturating_sub(seen)).unwrap_or(u32::MAX);
                    max_packed_wait = max_packed_wait.max(wait);
                }
            }
        }
        report.packed_prefill_max_wait = max_packed_wait;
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
        let (cp_group, target_cap) = crate::prefill_policy::cp_prefill_spec(graph)?;
        let target_no_mtp = graph.ends_with("-no-mtp");
        let graph_index = self.dp_ep_graph_index();
        let enforce_bucket_parity = match cp_group {
            4 => graph_index.has_wide_cp4_prefills(),
            2 => graph_index.has_wide_cp2_prefills(),
            _ => false,
        };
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
            let in_progress = lane_in_progress(lane);
            if let Some((cur, _)) = best {
                if !in_progress && cur.0 {
                    continue;
                }
            }
            let lane_wait = ctx.lane_wait(lane.lane_uid);
            let starved = lane_wait >= DP_EP_PREFILL_STARVE_STEPS;
            let starved_wait = if starved { lane_wait } else { 0 };
            let is_pioneer = lane.active_shared_head_pioneer().is_some();
            if let Some((cur, _)) = best {
                if (in_progress, starved, starved_wait, is_pioneer) < rank_prefix(&cur) {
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
            let rank = native_prefill_lane_rank(
                in_progress,
                lane_wait,
                is_pioneer,
                remaining,
                lane.lane_uid,
                idx,
                true,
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
        wait_tracker: Option<(&mut HashMap<u64, u64>, u64)>,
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
        mut wait_tracker: Option<(&mut HashMap<u64, u64>, u64)>,
    ) -> FusedWavePrefillOffers {
        let mut out_offers = FusedWavePrefillOffers::default();
        let graph_index = self.dp_ep_graph_index();
        let do_coexec = coexec_max > 0 && graph_index.has_wide_coexec_prefills();
        let do_cp4 = want_cp4 && graph_index.has_wide_cp4_prefills();
        let do_cp2 = want_cp2 && graph_index.has_wide_cp2_prefills();
        if !want_single && !do_coexec && !do_cp4 && !do_cp2 {
            return out_offers;
        }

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
            let coexec_eligible = coexec_tokens.is_some() && get_packable();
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
            let starved = lane_wait >= DP_EP_PREFILL_STARVE_STEPS;
            let starved_wait = if starved { lane_wait } else { 0 };

            let get_prefix = |in_prog: &mut Option<bool>,
                              pioneer: &mut Option<bool>|
             -> (bool, bool, u32, bool) {
                let ip = *in_prog.get_or_insert_with(|| lane_in_progress(lane));
                let pio =
                    *pioneer.get_or_insert_with(|| lane.active_shared_head_pioneer().is_some());
                (ip, starved, starved_wait, pio)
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
                let r = native_prefill_lane_rank(ip, lane_wait, pio, rem, lane.lane_uid, idx, true);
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

            // 2. Wide DP-EP co-execution prefill offers (`coexec_prefill{T}[-no-mtp]`).
            if coexec_eligible {
                let effective_tokens = coexec_tokens.expect("checked coexec_eligible");
                let nm = usize::from(meta.no_mtp);
                let prefix = get_prefix(&mut in_progress_cache, &mut pioneer_cache);
                graph_index.for_each_wide_coexec_prefill_indexed(
                    effective_tokens,
                    meta.no_mtp,
                    coexec_max,
                    refused_upcast,
                    |tidx, target_graph, target_cap, run_tokens| {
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
                            coexec_best_ranks.push(rank);
                            if tidx < coexec_pos[nm].len() && pos < u16::MAX as usize {
                                coexec_pos[nm][tidx] = pos as u16;
                            }
                        }
                    },
                );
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
            if refused_upcast.contains(graph) {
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
        let graph_index = self.dp_ep_graph_index();
        let enforce_bucket_parity = graph_index.has_wide_coexec_prefills();
        let tbo_min = self
            .rank_world_ref()
            .map_or(0, |w| w.parallelism().ep_prefill_tbo_min_tokens);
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
            let Some(effective_tokens) = coexec_effective_tokens(lane, report, meta, tbo_min)
            else {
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
            let in_progress = lane_in_progress(lane);
            if let Some((cur, _)) = best {
                if !in_progress && cur.0 {
                    continue;
                }
            }
            let lane_wait = ctx.lane_wait(lane.lane_uid);
            let starved = lane_wait >= DP_EP_PREFILL_STARVE_STEPS;
            let starved_wait = if starved { lane_wait } else { 0 };
            let is_pioneer = lane.active_shared_head_pioneer().is_some();
            if let Some((cur, _)) = best {
                if (in_progress, starved, starved_wait, is_pioneer) < rank_prefix(&cur) {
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
            let rank = native_prefill_lane_rank(
                in_progress,
                lane_wait,
                is_pioneer,
                remaining,
                lane.lane_uid,
                idx,
                true,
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
                let in_progress = lane_in_progress(lane);
                if let Some((cur, _)) = best_continuous {
                    if !in_progress && cur.0 {
                        continue;
                    }
                }
                let lane_wait = ctx.lane_wait(lane.lane_uid);
                let starved = lane_wait >= DP_EP_PREFILL_STARVE_STEPS;
                let starved_wait = if starved { lane_wait } else { 0 };
                let is_pioneer = lane.active_shared_head_pioneer().is_some();
                if let Some((cur, _)) = best_continuous {
                    if (in_progress, starved, starved_wait, is_pioneer) < rank_prefix(&cur) {
                        continue;
                    }
                }
                let remaining_tokens = lane_remaining_tokens(lane, report);
                let rank = native_prefill_lane_rank(
                    in_progress,
                    lane_wait,
                    is_pioneer,
                    remaining_tokens,
                    lane.lane_uid,
                    idx,
                    true,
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
                    report.graph.clone(),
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
                    report.graph.clone(),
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
pub(super) mod tests {
    use std::cell::RefCell;

    use super::*;
    use crate::serve::dp_ep_wave::dp_ep_audit_tests::{c64_packed_graphs, dp4_world};

    type Phase2PrearmEvent = (u64, String, usize, usize);

    thread_local! {
        static PHASE2_PREARM_LOG: RefCell<Option<Vec<Phase2PrearmEvent>>> = const { RefCell::new(None) };
    }

    pub(super) fn record_phase2_prearm(lane_uid: u64, graph: &str, start: usize, end: usize) {
        PHASE2_PREARM_LOG.with(|slot| {
            if let Some(events) = slot.borrow_mut().as_mut() {
                events.push((lane_uid, graph.to_owned(), start, end));
            }
        });
    }

    fn capture_phase2_prearms(f: impl FnOnce()) -> Vec<Phase2PrearmEvent> {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                PHASE2_PREARM_LOG.with(|slot| *slot.borrow_mut() = None);
            }
        }
        PHASE2_PREARM_LOG.with(|slot| *slot.borrow_mut() = Some(Vec::new()));
        let _reset = Reset;
        f();
        PHASE2_PREARM_LOG.with(|slot| slot.borrow_mut().take().unwrap_or_default())
    }
    use crate::serve::sim4::sim::{sim_serving, SimConfig};
    use crate::serve::tests::{pair, pending_prefill_ladder, test_live};
    use crate::serve::NetConn;

    pub(in super::super) fn mk_multi_chunk_lane(
        conn: &std::net::TcpStream,
        uid: u64,
        slot: i64,
        chunks: &[(&str, usize, usize, bool)],
        next: usize,
    ) -> Live {
        let total_end = chunks.iter().map(|c| c.2).max().unwrap_or(0);
        let mut lane = test_live(NetConn::new(conn.try_clone().unwrap()));
        lane.lane_uid = uid;
        lane.slot = slot;
        lane.ids = vec![7; total_end].into();
        let mut st = pending_prefill_ladder(0, total_end.max(1));
        st.reports = chunks
            .iter()
            .enumerate()
            .map(|(i, &(graph, start, end, sample))| {
                let mut r = pending_prefill_ladder(start, end.max(start + 1))
                    .reports
                    .pop()
                    .unwrap();
                r.graph = graph.to_string();
                r.prompt_start = start;
                r.prompt_end = end;
                r.sample = sample;
                r.sequence = (i + 1) as i64;
                r
            })
            .collect();
        st.next = next;
        lane.prefill = Some(Box::new(st));
        lane
    }

    #[test]
    fn dp_ep_prefill_offers_tracks_max_waits_across_trigger_and_piggybacks() {
        let world = dp4_world();
        let cfg = SimConfig {
            official_contract: true,
            ..Default::default()
        };
        let mut serving = sim_serving(&cfg, 0, &world);
        serving.begin_wave(1);
        serving.prefill_batch = PrefillBatch::Auto;
        serving.prefill_batches = c64_packed_graphs();
        let (_peer, conn) = pair();
        let mk_lane = |uid: u64, slot: i64, graph: &str, toks: usize, sample: bool| {
            mk_multi_chunk_lane(&conn, uid, slot, &[(graph, 0, toks, sample)], 0)
        };

        // Two packable 64-tok lanes (forming a packed trigger) plus two
        // `prefill2048` EncoderOnly lanes where the younger lane sits FIRST in
        // `lives` order and the older lane sits SECOND.
        let lanes = vec![
            mk_lane(101, 0, "prefill128", 64, true),
            mk_lane(102, 1, "prefill128", 64, true),
            mk_lane(103, 2, "prefill2048", 2048, false),
            mk_lane(104, 3, "prefill2048", 1800, false),
        ];
        let refused = BTreeSet::new();
        let mut first_seen = HashMap::new();
        // Seed lane 104 (second in `lives`) as arriving at step 10, and lane
        // 103 (first in `lives`) as arriving much later at step 40.
        first_seen.insert(101, 10);
        first_seen.insert(102, 10);
        first_seen.insert(103, 40);
        first_seen.insert(104, 10);

        let mut r1 = DpEpRankStepReport::default();
        let p1 = serving.dp_ep_prefill_offers(
            &lanes,
            &refused,
            &refused,
            true,
            8192,
            &mut first_seen,
            45,
            &mut r1,
        );
        assert!(p1.trigger.is_some());
        assert_eq!(r1.packed_prefill_max_wait, 35);
        let enc_idx = r1
            .prefill_candidates
            .iter()
            .position(|c| c.native && c.graph == "prefill2048")
            .expect("hetero keeps single-lane candidates alongside packed trigger");
        // Max wait across matching native lanes must reflect older lane 104
        // (wait = 35), not younger lane 103 (wait = 5), and priced tokens must
        // match lane 104 (1800) which execution will run!
        assert_eq!(r1.prefill_candidate_waits[enc_idx], 35);
        assert_eq!(r1.prefill_candidates[enc_idx].tokens, 1800);

        // Piggyback-only rank (only 1 packable lane -> no trigger, piggyback
        // candidate only) must still report its lane's age in
        // `packed_prefill_max_wait`.
        let piggy_only = vec![mk_lane(201, 0, "prefill128", 64, true)];
        let mut piggy_seen = HashMap::new();
        piggy_seen.insert(201, 5);
        let mut r_piggy = DpEpRankStepReport::default();
        let p_piggy = serving.dp_ep_prefill_offers(
            &piggy_only,
            &refused,
            &refused,
            true,
            8192,
            &mut piggy_seen,
            45,
            &mut r_piggy,
        );
        assert!(p_piggy.trigger.is_none());
        assert!(!r_piggy.packed_prefill_candidates.is_empty());
        assert_eq!(r_piggy.packed_prefill_max_wait, 40);
    }

    #[test]
    fn continuous_native_prefill_selection_prefers_in_progress_then_starved_then_srpt() {
        let world = dp4_world();
        let cfg = SimConfig {
            official_contract: true,
            ..Default::default()
        };
        let serving = sim_serving(&cfg, 0, &world);
        let (_peer, conn) = pair();

        // 1. Unstarved SRPT: shorter remaining prompt (lane 2: 2048 + 512 = 2560)
        //    beats longer remaining prompt (lane 1: 2048 + 2048 + 2048 = 6144),
        //    even though lane 1 sits earlier in `lives`.
        let long_cold = mk_multi_chunk_lane(
            &conn,
            1,
            0,
            &[
                ("init1", 0, 0, false),
                ("prefill2048", 0, 2048, false),
                ("prefill2048", 2048, 4096, false),
                ("terminal_prefill2048", 4096, 6144, true),
            ],
            1,
        );
        let short_cold = mk_multi_chunk_lane(
            &conn,
            2,
            1,
            &[
                ("init1", 0, 0, false),
                ("prefill2048", 0, 2000, false),
                ("terminal_prefill512", 2000, 2512, true),
            ],
            1,
        );
        let lanes = vec![long_cold, short_cold];
        let mut first_seen = HashMap::from([(1, 10), (2, 12)]);
        let ctx = PrefillSelectContext::continuous_with(&first_seen, 15);
        assert_eq!(
            select_best_native_prefill_lane(&lanes, "prefill2048", ctx),
            Some(1)
        );
        let (cands, waits) = serving.collect_dp_ep_prefill_candidates_with_waits(
            &lanes,
            &BTreeSet::new(),
            true,
            Some((&mut first_seen, 15)),
        );
        let pos = cands
            .iter()
            .position(|c| c.native && c.graph == "prefill2048")
            .unwrap();
        assert_eq!(
            cands[pos].tokens, 2000,
            "offer tokens must match SRPT winner"
        );
        assert_eq!(
            waits[pos], 5,
            "wait must reflect oldest lane (lane 1: 15-10)"
        );

        // Closed wave (`continuous = false`) preserves legacy first-match order.
        assert_eq!(
            select_best_native_prefill_lane(&lanes, "prefill2048", PrefillSelectContext::closed()),
            Some(0)
        );

        // 2. Starvation rescue beats SRPT: once long_cold crosses
        //    DP_EP_PREFILL_STARVE_STEPS (wait = 35 >= 32), long_cold wins over
        //    unstarved short_cold (wait = 5).
        first_seen.insert(1, 10);
        first_seen.insert(2, 40);
        let ctx_starved = PrefillSelectContext::continuous_with(&first_seen, 45);
        assert_eq!(
            select_best_native_prefill_lane(&lanes, "prefill2048", ctx_starved),
            Some(0)
        );

        // 3. In-progress multi-chunk lane (has already executed chunk 1, now at
        //    `next = 2` on chunk 2) finishes straight through ahead of even a
        //    starved not-yet-started lane; a warm restored lane whose `next = 1`
        //    only ran `restore1` (non-collective) is NOT treated as in-progress.
        let mut in_prog = mk_multi_chunk_lane(
            &conn,
            3,
            2,
            &[
                ("init1", 0, 0, false),
                ("prefill2048", 0, 2048, false),
                ("prefill2048", 2048, 3900, false),
                ("terminal_prefill512", 3900, 4200, true),
            ],
            2,
        );
        let warm_restored = mk_multi_chunk_lane(
            &conn,
            4,
            3,
            &[
                ("restore1", 0, 0, false),
                ("prefill2048", 16384, 18432, false),
                ("terminal_prefill2048", 18432, 20480, true),
            ],
            1,
        );
        assert!(
            !lane_prefill_progress(
                &warm_restored,
                next_prefill_report(&warm_restored).unwrap().0
            )
            .0
        );
        assert!(lane_prefill_progress(&in_prog, next_prefill_report(&in_prog).unwrap().0).0);

        first_seen.insert(3, 44);
        first_seen.insert(4, 44);
        let lanes_prog = vec![lanes[0].clone_for_select_test(&conn), warm_restored, {
            in_prog.slot = 2;
            in_prog
        }];
        let ctx_prog = PrefillSelectContext::continuous_with(&first_seen, 45);
        assert_eq!(
            select_best_native_prefill_lane(&lanes_prog, "prefill2048", ctx_prog),
            Some(2)
        );
        let (cands_prog, waits_prog) = serving.collect_dp_ep_prefill_candidates_with_waits(
            &lanes_prog,
            &BTreeSet::new(),
            true,
            Some((&mut first_seen, 45)),
        );
        let pos_prog = cands_prog
            .iter()
            .position(|c| c.native && c.graph == "prefill2048")
            .unwrap();
        assert_eq!(
            cands_prog[pos_prog].tokens,
            3900 - 2048,
            "offer tokens must match in-progress lane that execution runs"
        );
        assert_eq!(waits_prog[pos_prog], 35);
    }

    #[test]
    fn production_prefill_epoch_step_and_wait_tracking_rescues_at_starve_threshold_and_clears_on_idle(
    ) {
        use crate::rank_group::{DpEpStepKind, RankWorld};
        use std::sync::Arc;
        use std::time::Duration;

        let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
            .expect("four-rank world");
        world
            .install_parallelism(
                ember_core::ParallelismContract::dp_ep(
                    4,
                    ember_core::EpCodec::Mxfp8,
                    ember_core::EpCodec::Mxfp8,
                    ember_core::EpExpertLayout::Interleaved,
                    false,
                )
                .and_then(|c| c.with_ep_hetero_recv_tokens(8192))
                .expect("DP4-EP4 hetero contract"),
            )
            .expect("install DP4-EP4 hetero");

        let cfg = SimConfig {
            official_contract: true,
            ..Default::default()
        };
        let mut servings: Vec<_> = (0..4).map(|r| sim_serving(&cfg, r, &world)).collect();
        for s in &mut servings {
            s.begin_wave(1);
        }
        let (_peer, conn) = pair();
        let mut first_seen: Vec<HashMap<u64, u64>> = vec![HashMap::new(); 4];
        let mut epoch_steps = [0u64; 4];
        let refused = BTreeSet::new();

        // Rank 0 carries a waiting EncoderOnly `prefill2048` lane from step 0
        // alongside continuously replenished fresh `terminal_prefill512`
        // FullMainOnly lanes on all 4 ranks (with active decode lanes).
        let enc_lane = mk_multi_chunk_lane(&conn, 9_000, 0, &[("prefill2048", 0, 2048, false)], 0);
        let mut rescued_at_step = None;

        for step in 0..36usize {
            let mut reports = Vec::with_capacity(4);
            for rank in 0..4 {
                let mut lanes = vec![mk_multi_chunk_lane(
                    &conn,
                    100 + (step as u64) * 4 + rank as u64,
                    1,
                    &[("terminal_prefill512", 0, 400, true)],
                    0,
                )];
                if rank == 0 && rescued_at_step.is_none() {
                    lanes.push(enc_lane.clone_for_select_test(&conn));
                }
                let mut report = DpEpRankStepReport::default();
                report.generation = 1;
                report.continuous = true;
                report.spec_lanes = 16;
                report.spec_graph = Some("packed-speculative16x8".into());
                report.spec_batch = 16;
                report.spec_width = 8;
                report.spec_packed = 128;
                report.spec_width_one_graph = Some("speculative16x1".into());
                report.zero_live_full_main_graph = Some("decode1".into());
                report.zero_live_encoder_graph = Some("prefill128".into());
                report.prefill_epoch_step = epoch_steps[rank];
                let _ = servings[rank].dp_ep_prefill_offers_or_clear(
                    true,
                    &lanes,
                    &refused,
                    &refused,
                    true,
                    8192,
                    &mut first_seen[rank],
                    epoch_steps[rank],
                    &mut report,
                );
                if rank == 0 && step == DP_EP_PREFILL_STARVE_STEPS as usize {
                    let enc_idx = report
                        .prefill_candidates
                        .iter()
                        .position(|c| c.native && c.graph == "prefill2048")
                        .expect("rank 0 still offers EncoderOnly prefill2048");
                    assert_eq!(
                        report.prefill_candidate_waits[enc_idx],
                        DP_EP_PREFILL_STARVE_STEPS
                    );
                }
                reports.push(report);
            }

            let decisions: Vec<_> = std::thread::scope(|scope| {
                let handles: Vec<_> = reports
                    .into_iter()
                    .enumerate()
                    .map(|(rank, report)| {
                        let w = Arc::clone(&world);
                        scope.spawn(move || w.dp_ep_agree_step(rank, report).expect("agree").0)
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let d = &decisions[0];
            for epoch_step in &mut epoch_steps {
                Serving::advance_prefill_epoch_step(d, epoch_step);
            }
            assert_eq!(epoch_steps, [(step + 1) as u64; 4]);
            let ran_enc = matches!(d.kind, DpEpStepKind::Prefill if d.graph == "prefill2048")
                || matches!(
                    d.kind,
                    DpEpStepKind::HeteroMain if matches!(
                        d.per_rank_actions.first(),
                        Some(DpEpRankAction::Prefill(g)) if g == "prefill2048"
                    )
                );
            if ran_enc && rescued_at_step.is_none() {
                rescued_at_step = Some(step);
            }
        }
        // Step 32 (`32 % 3 == 2`) is the fast slot; step 33 (`33 % 3 == 0`) is
        // the first rescue slot after reaching `DP_EP_PREFILL_STARVE_STEPS = 32`.
        assert_eq!(rescued_at_step, Some(33));
        assert!(!first_seen[0].is_empty());

        // When no prefill lanes remain (`has_prefill = false`), production
        // `dp_ep_prefill_offers_or_clear` clears `prefill_first_seen`.
        let mut idle_report = DpEpRankStepReport::default();
        let _ = servings[0].dp_ep_prefill_offers_or_clear(
            false,
            &[],
            &refused,
            &refused,
            true,
            8192,
            &mut first_seen[0],
            epoch_steps[0],
            &mut idle_report,
        );
        assert!(first_seen[0].is_empty());
    }

    trait SelectTestExt {
        fn clone_for_select_test(&self, conn: &std::net::TcpStream) -> Live;
    }

    impl SelectTestExt for Live {
        fn clone_for_select_test(&self, conn: &std::net::TcpStream) -> Live {
            let st = self.prefill.as_ref().expect("prefill state");
            let chunks: Vec<(&str, usize, usize, bool)> = st
                .reports
                .iter()
                .map(|r| (r.graph.as_str(), r.prompt_start, r.prompt_end, r.sample))
                .collect();
            mk_multi_chunk_lane(conn, self.lane_uid, self.slot, &chunks, st.next)
        }
    }

    #[test]
    fn continuous_prefill_selection_prioritizes_active_pioneer_and_keeps_upcast_offer_launch_parity(
    ) {
        let world = dp4_world();
        let cfg = SimConfig {
            official_contract: true,
            ..Default::default()
        };
        let serving = sim_serving(&cfg, 0, &world);
        let (_peer, conn) = pair();

        // 1. Active shared-head pioneer (`remaining = 6144`) must outrank a shorter
        //    unstarved non-pioneer (`remaining = 2512`) so gated deferred siblings
        //    are not starved behind SRPT, while a starved non-pioneer (`wait >= 32`)
        //    still wins to preserve starvation freedom.
        let mut pioneer = mk_multi_chunk_lane(
            &conn,
            10,
            0,
            &[
                ("init1", 0, 0, false),
                ("prefill2048", 0, 2048, false),
                ("prefill2048", 2048, 4096, false),
                ("terminal_prefill2048", 4096, 6144, true),
            ],
            1,
        );
        pioneer.shared_head_pioneer = Some(crate::serve::SharedHeadKey {
            boundary: 4096,
            digest: 0x5a5a,
            arm: crate::prefix_cache::StateArm::Speculative,
            reasoning_expected: false,
        });
        let short_unshared = mk_multi_chunk_lane(
            &conn,
            11,
            1,
            &[
                ("init1", 0, 0, false),
                ("prefill2048", 0, 2000, false),
                ("terminal_prefill512", 2000, 2512, true),
            ],
            1,
        );
        let lanes = vec![pioneer, short_unshared];
        let mut first_seen = HashMap::from([(10, 40), (11, 40)]);
        let ctx_fresh = PrefillSelectContext::continuous_with(&first_seen, 45);
        assert_eq!(
            select_best_native_prefill_lane(&lanes, "prefill2048", ctx_fresh),
            Some(0),
            "active shared-head pioneer must outrank unstarved shorter prompt"
        );
        // Once short_unshared crosses DP_EP_PREFILL_STARVE_STEPS, starvation rescue wins.
        first_seen.insert(11, 5);
        let ctx_starved = PrefillSelectContext::continuous_with(&first_seen, 45);
        assert_eq!(
            select_best_native_prefill_lane(&lanes, "prefill2048", ctx_starved),
            Some(1),
            "starved non-pioneer must still beat unstarted pioneer"
        );

        // 2. Up-cast offer pricing and execution parity: two non-native `terminal_prefill*`
        //    lanes eligible to up-cast onto `terminal_prefill2048`:
        //    - lane 20: fresh 1000-tok `terminal_prefill1024` (more tokens!)
        //    - lane 21: shorter 220-tok `terminal_prefill256` (SRPT winner, and also
        //      in-progress or starved in continuous mode)
        //    In continuous mode, BOTH `collect_dp_ep_prefill_candidates_with_waits`
        //    and `select_best_upcast_prefill_lane` must select lane 21 (220 tokens),
        //    while closed waves (`!continuous`) keep max-tokens lane 20 (1000 tokens).
        let big_fresh =
            mk_multi_chunk_lane(&conn, 20, 0, &[("terminal_prefill1024", 0, 1000, true)], 0);
        let short_srpt =
            mk_multi_chunk_lane(&conn, 21, 1, &[("terminal_prefill256", 0, 220, true)], 0);
        let upcast_lanes = vec![big_fresh, short_srpt];
        let mut upcast_seen = HashMap::from([(20, 10), (21, 10)]);
        let upcast_ctx = PrefillSelectContext::continuous_with(&upcast_seen, 15);
        let selected_cont = serving.select_best_upcast_prefill_lane(
            &upcast_lanes,
            "terminal_prefill2048",
            upcast_ctx,
        );
        assert_eq!(selected_cont, Some(1), "continuous upcast must follow SRPT");
        let (cands_cont, _) = serving.collect_dp_ep_prefill_candidates_with_waits(
            &upcast_lanes,
            &BTreeSet::new(),
            true,
            Some((&mut upcast_seen, 15)),
        );
        let upcast_offer = cands_cont
            .iter()
            .find(|c| !c.native && c.graph == "terminal_prefill2048")
            .expect("expected non-native upcast offer for terminal_prefill2048");
        assert_eq!(
            upcast_offer.tokens, 220,
            "continuous upcast offer tokens must match select_best_upcast_prefill_lane winner"
        );
        assert_eq!(
            serving.select_best_upcast_prefill_lane(
                &upcast_lanes,
                "terminal_prefill2048",
                PrefillSelectContext::closed(),
            ),
            Some(0),
            "closed-wave upcast must preserve largest-token selection"
        );
    }

    #[test]
    fn packed_owner_native_skips_leading_non_collective_lane() {
        let world = dp4_world();
        let cfg = SimConfig {
            official_contract: true,
            ..Default::default()
        };
        let mut serving = sim_serving(&cfg, 0, &world);
        serving.begin_wave(1);
        serving.prefill_batch = PrefillBatch::Auto;
        serving.prefill_batches = c64_packed_graphs();
        let (_peer, conn) = pair();

        // Lane 0 sits on rank-local `init1` (non-collective), while lanes 1..2 are
        // packable collective `prefill128` lanes forming a packed trigger on a
        // homogeneous world (`hetero_cap == 0`).
        let lanes = vec![
            mk_multi_chunk_lane(&conn, 301, 0, &[("init1", 0, 0, false)], 0),
            mk_multi_chunk_lane(&conn, 302, 1, &[("prefill128", 0, 64, true)], 0),
            mk_multi_chunk_lane(&conn, 303, 2, &[("prefill128", 0, 80, true)], 0),
        ];
        let refused = BTreeSet::new();
        let mut first_seen = HashMap::new();
        let mut report = DpEpRankStepReport::default();
        let offers = serving.dp_ep_prefill_offers(
            &lanes,
            &refused,
            &refused,
            true,
            0,
            &mut first_seen,
            10,
            &mut report,
        );
        assert!(offers.trigger.is_some());
        assert_eq!(
            report.packed_owner_native,
            Some(("prefill128".to_string(), 64)),
            "leading non-collective init1 lane must not drop packed_owner_native to None"
        );
    }

    #[test]
    fn prearm_hetero_phase2_engram_follows_upcast_selection_and_honors_refused_graphs() {
        let world = dp4_world();
        let cfg = SimConfig {
            official_contract: true,
            ..Default::default()
        };
        let mut serving = sim_serving(&cfg, 0, &world);
        serving.engram_mode = crate::engram_delivery::EngramMode::Full;
        serving.engram_delivery = Some(crate::engram_delivery::MailboxDelivery::empty_for_test());
        assert!(serving.engram_full());
        let (_peer, conn) = pair();

        // Only smaller packable `terminal_prefill*` lanes exist; none natively
        // matches `terminal_prefill2048`, so Phase-2 prearm must fall back to
        // `select_best_upcast_prefill_lane` and honor `refused_upcast`.
        let mut lanes = vec![
            mk_multi_chunk_lane(&conn, 20, 0, &[("terminal_prefill1024", 0, 1000, true)], 0),
            mk_multi_chunk_lane(&conn, 21, 1, &[("terminal_prefill256", 0, 220, true)], 0),
        ];
        let first_seen = HashMap::from([(20, 10), (21, 10)]);
        let ctx_cont = PrefillSelectContext::continuous_with(&first_seen, 15);
        let offers = PackedPrefillOffers::default();
        let mut refused = BTreeSet::new();
        let action = DpEpRankAction::Prefill("terminal_prefill2048".to_string());

        let armed_cont = capture_phase2_prearms(|| {
            serving.prearm_hetero_phase2_engram(&action, &mut lanes, &offers, &refused, ctx_cont);
        });
        assert_eq!(
            armed_cont,
            vec![(21, "terminal_prefill256".to_string(), 0, 220)],
            "continuous production prearm_hetero_phase2_engram must arm SRPT up-cast winner (220 tok)"
        );

        let armed_closed = capture_phase2_prearms(|| {
            serving.prearm_hetero_phase2_engram(
                &action,
                &mut lanes,
                &offers,
                &refused,
                PrefillSelectContext::closed(),
            );
        });
        assert_eq!(
            armed_closed,
            vec![(20, "terminal_prefill1024".to_string(), 0, 1000)],
            "closed production prearm_hetero_phase2_engram must arm largest-token up-cast winner (1000 tok)"
        );

        // Once the target graph is refused for up-cast, Phase-2 execution runs
        // zero-live so production prearm must NOT arm any lane.
        refused.insert("terminal_prefill2048".to_string());
        let armed_refused = capture_phase2_prearms(|| {
            serving.prearm_hetero_phase2_engram(&action, &mut lanes, &offers, &refused, ctx_cont);
        });
        assert!(
            armed_refused.is_empty(),
            "refused up-cast graph must suppress production Phase-2 Engram prearm"
        );
        refused.clear();

        // PackedPrefill action built from real `dp_ep_prefill_offers` arms every lane
        // in the offered packed cohort through the production wrapper.
        let mut packed_serving = sim_serving(&cfg, 0, &world);
        packed_serving.begin_wave(1);
        packed_serving.prefill_batch = PrefillBatch::Auto;
        packed_serving.prefill_batches = c64_packed_graphs();
        packed_serving.engram_mode = crate::engram_delivery::EngramMode::Full;
        packed_serving.engram_delivery =
            Some(crate::engram_delivery::MailboxDelivery::empty_for_test());
        let mut packed_lanes = vec![
            mk_multi_chunk_lane(&conn, 30, 0, &[("prefill128", 0, 80, true)], 0),
            mk_multi_chunk_lane(&conn, 31, 1, &[("prefill128", 0, 64, true)], 0),
        ];
        let mut packed_seen = HashMap::from([(30, 10), (31, 10)]);
        let mut packed_report = DpEpRankStepReport::default();
        let packed_offers = packed_serving.dp_ep_prefill_offers(
            &packed_lanes,
            &refused,
            &refused,
            true,
            8192,
            &mut packed_seen,
            15,
            &mut packed_report,
        );
        let packed_graph = packed_report
            .packed_prefill
            .as_ref()
            .expect("2 packable lanes produce a packed trigger")
            .graph
            .clone();
        let packed_action = DpEpRankAction::PackedPrefill(packed_graph.clone());
        let armed_packed = capture_phase2_prearms(|| {
            packed_serving.prearm_hetero_phase2_engram(
                &packed_action,
                &mut packed_lanes,
                &packed_offers,
                &refused,
                PrefillSelectContext::continuous_with(&packed_seen, 15),
            );
        });
        assert_eq!(
            armed_packed,
            vec![
                (30, packed_graph.clone(), 0, 80),
                (31, packed_graph.clone(), 0, 64),
            ],
            "PackedPrefill production prearm must arm ONE cohort gather targeting packed_graph in lane order"
        );

        // When every lane in the cohort already holds an exact matching admission
        // `PrearmedEngram::Gathered`, Phase-2 prearm must skip redundant cohort
        // gathering so Phase 2 stitches the existing per-lane buffers with 0 work.
        for lane in &mut packed_lanes {
            let ids = lane.ids.clone();
            let (rep_graph, rep_seq, rep_start, rep_end) = {
                let rep = &lane.prefill.as_ref().unwrap().reports[0];
                (
                    rep.graph.clone(),
                    rep.sequence,
                    rep.prompt_start,
                    rep.prompt_end,
                )
            };
            lane.prefill.as_mut().unwrap().prearmed =
                Some(crate::serve::PrearmedEngram::Gathered {
                    graph: rep_graph,
                    sequence: rep_seq,
                    pending: crate::engram_delivery::PendingPrefetch::for_window_test(
                        128,
                        rep_end - rep_start,
                        &ids,
                        rep_start,
                        rep_end,
                    ),
                });
        }
        let armed_all_gathered = capture_phase2_prearms(|| {
            packed_serving.prearm_hetero_phase2_engram(
                &packed_action,
                &mut packed_lanes,
                &packed_offers,
                &refused,
                PrefillSelectContext::continuous_with(&packed_seen, 15),
            );
        });
        assert!(
            armed_all_gathered.is_empty(),
            "complete per-lane admission gathers must bypass redundant cohort prearm"
        );

        // When only ONE of the two lanes holds an admission gather (partial coverage,
        // where all-or-nothing stitching cannot succeed), Phase-2 prearm must arm
        // the single-slot cohort gather for `packed_graph`.
        packed_lanes[1].prefill.as_mut().unwrap().prearmed = None;
        let armed_partial = capture_phase2_prearms(|| {
            packed_serving.prearm_hetero_phase2_engram(
                &packed_action,
                &mut packed_lanes,
                &packed_offers,
                &refused,
                PrefillSelectContext::continuous_with(&packed_seen, 15),
            );
        });
        assert_eq!(
            armed_partial,
            vec![(30, packed_graph.clone(), 0, 80), (31, packed_graph, 0, 64),],
            "partial per-lane gathers must fall through to single-slot cohort prearm"
        );

        // Disabling `engram_full()` suppresses production prearming unconditionally.
        serving.engram_mode = crate::engram_delivery::EngramMode::Skip;
        let armed_skip = capture_phase2_prearms(|| {
            serving.prearm_hetero_phase2_engram(&action, &mut lanes, &offers, &refused, ctx_cont);
        });
        assert!(armed_skip.is_empty());
    }

    #[test]
    fn end_to_end_continuous_upcast_offer_election_and_rung_launch_stay_in_parity() {
        use std::sync::Arc;
        use std::time::Duration;

        let world = dp4_world();
        let cfg = SimConfig {
            official_contract: true,
            ..Default::default()
        };

        // Ranks 0..2 carry native `terminal_prefill2048` (2000 tok each);
        // Rank 3 carries ONLY two smaller packable lanes eligible to up-cast
        // onto `terminal_prefill2048` (`lane_uid=40`: 1000 tok, `lane_uid=41`: 220 tok).
        // Offer pricing -> `elect_dp_ep_prefill` (`elect_fleet_single`) ->
        // `dp_ep_run_active_prefill_rung` must agree end-to-end on 220 tokens
        // (lane 41) for Rank 3, and refusing the graph must run zero-live.
        std::thread::scope(|scope| {
            for rank in 0..4 {
                let world = Arc::clone(&world);
                let cfg = cfg.clone();
                scope.spawn(move || {
                    let mut serving = sim_serving(&cfg, rank, &world);
                    serving.begin_wave(1);
                    let (_peer, conn) = pair();
                    let mut lanes = if rank < 3 {
                        vec![
                            mk_multi_chunk_lane(
                                &conn,
                                10 + rank as u64,
                                rank as i64,
                                &[("terminal_prefill2048", 0, 2000, true)],
                                0,
                            ),
                            mk_multi_chunk_lane(
                                &conn,
                                20 + rank as u64,
                                4 + rank as i64,
                                &[("terminal_prefill2048", 0, 2000, true)],
                                0,
                            ),
                        ]
                    } else {
                        vec![
                            mk_multi_chunk_lane(
                                &conn,
                                40,
                                0,
                                &[("terminal_prefill1024", 0, 1000, true)],
                                0,
                            ),
                            mk_multi_chunk_lane(
                                &conn,
                                41,
                                1,
                                &[("terminal_prefill256", 0, 220, true)],
                                0,
                            ),
                        ]
                    };
                    for lane in &mut lanes {
                        lane.streaming = false;
                    }
                    let hooks = crate::serve::sim4::Hooks {
                        world: Arc::clone(&world),
                        rank,
                        ordinal: 0,
                        launches: Default::default(),
                        prefill_delay: Duration::ZERO,
                        decode_delay: Arc::new(|_| Duration::ZERO),
                        refuse_next_state: Default::default(),
                        perturbation: None,
                        perturb_calls: Default::default(),
                        perturb_fired: Default::default(),
                    };
                    crate::serve::sim4::with_hooks(hooks, || {
                        let mut refused = BTreeSet::new();
                        let mut first_seen = HashMap::from([(40, 10), (41, 10)]);
                        let mut report = DpEpRankStepReport::default();
                        let _offers = serving.dp_ep_prefill_offers(
                            &lanes,
                            &refused,
                            &refused,
                            true,
                            0,
                            &mut first_seen,
                            15,
                            &mut report,
                        );
                        report.continuous = true;
                        report.generation = 1;
                        let (decision, plan) = world.dp_ep_agree_step(rank, report).unwrap();
                        assert_eq!(decision.graph, "terminal_prefill2048");
                        assert_eq!(
                            decision.local_live_tokens,
                            vec![2000, 2000, 2000, 220],
                            "elected plan tokens for up-cast Rank 3 must match SRPT lane 41 (220)"
                        );
                        assert!(!plan.unwrap().is_idle_participant);
                        serving.launch_fingerprint = Some(decision.fingerprint);
                        serving
                            .dp_ep_run_active_prefill_rung(
                                &mut lanes,
                                &decision.graph,
                                &mut refused,
                                PrefillSelectContext::continuous_with(&first_seen, 15),
                            )
                            .unwrap();
                        if rank == 3 {
                            assert!(
                                lanes[1].prefill.is_none(),
                                "up-cast launch must have completed SRPT lane 41 (220 tok)"
                            );
                            assert!(
                                lanes[0].prefill.is_some(),
                                "1000-tok lane 40 must remain pending after SRPT up-cast"
                            );
                            // Step 2: refuse up-cast onto `terminal_prefill2048`; offer
                            // pricing and rung launch must both drop Rank 3 to zero-live.
                            refused.insert("terminal_prefill2048".to_string());
                        }
                        let mut report2 = DpEpRankStepReport::default();
                        let _offers2 = serving.dp_ep_prefill_offers(
                            &lanes,
                            &refused,
                            &refused,
                            true,
                            0,
                            &mut first_seen,
                            16,
                            &mut report2,
                        );
                        report2.continuous = true;
                        report2.generation = 1;
                        let (decision2, plan2) = world.dp_ep_agree_step(rank, report2).unwrap();
                        assert_eq!(decision2.graph, "terminal_prefill2048");
                        assert_eq!(decision2.local_live_tokens, vec![2000, 2000, 2000, 0]);
                        serving.launch_fingerprint = Some(decision2.fingerprint);
                        if rank == 3 {
                            assert!(plan2.unwrap().is_idle_participant);
                        }
                        serving
                            .dp_ep_run_active_prefill_rung(
                                &mut lanes,
                                &decision2.graph,
                                &mut refused,
                                PrefillSelectContext::continuous_with(&first_seen, 16),
                            )
                            .unwrap();
                        if rank == 3 {
                            assert!(
                                lanes[0].prefill.is_some(),
                                "refused up-cast graph must run zero-live and leave lane 40 pending"
                            );
                        }
                    });
                });
            }
        });
    }

    #[test]
    fn prefill_select_o_n_prune_cache_and_early_out_match_legacy_reference_oracle() {
        // Verbatim pre-change reference implementations for bit-exact parity.
        fn legacy_lane_prefill_progress(
            lane: &Live,
            next_report: &crate::contract_stage::Report,
        ) -> (bool, usize) {
            let (reports, next) = if let Some(state) = lane.mtp_prefill.as_ref() {
                (state.reports.as_slice(), state.next)
            } else if let Some(state) = lane.prefill.as_ref() {
                (state.reports.as_slice(), state.next)
            } else {
                return (
                    false,
                    next_report
                        .prompt_end
                        .saturating_sub(next_report.prompt_start),
                );
            };
            let clamped_next = next.min(reports.len());
            let in_progress = clamped_next > 0
                && reports[..clamped_next]
                    .iter()
                    .any(|r| is_ep_collective_graph(&r.graph));
            let remaining: usize = reports[clamped_next..]
                .iter()
                .filter(|r| is_ep_collective_graph(&r.graph))
                .map(|r| r.prompt_end.saturating_sub(r.prompt_start))
                .sum();
            let remaining_tokens = if remaining > 0 {
                remaining
            } else {
                next_report
                    .prompt_end
                    .saturating_sub(next_report.prompt_start)
            };
            (in_progress, remaining_tokens)
        }

        fn legacy_select_best_native(
            lives: &[Live],
            graph: &str,
            ctx: PrefillSelectContext<'_>,
        ) -> Option<usize> {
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
                let (in_progress, remaining_tokens) = if ctx.continuous {
                    legacy_lane_prefill_progress(lane, report)
                } else {
                    (false, 0)
                };
                let is_pioneer = ctx.continuous && lane.active_shared_head_pioneer().is_some();
                let lane_wait = if ctx.continuous {
                    ctx.lane_wait(lane.lane_uid)
                } else {
                    0
                };
                let rank = native_prefill_lane_rank(
                    in_progress,
                    lane_wait,
                    is_pioneer,
                    remaining_tokens,
                    lane.lane_uid,
                    idx,
                    ctx.continuous,
                );
                if best.is_none_or(|(cur, _)| rank > cur) {
                    best = Some((rank, idx));
                }
            }
            best.map(|(_, idx)| idx)
        }

        fn legacy_collect_with_waits(
            serving: &Serving,
            lives: &[Live],
            refused_upcast: &BTreeSet<String>,
            continuous: bool,
            mut wait_tracker: Option<(&mut HashMap<u64, u64>, u64)>,
        ) -> (Vec<DpEpPrefillCandidate>, Vec<u32>) {
            let mut out: Vec<DpEpPrefillCandidate> = Vec::new();
            let mut waits: Vec<u32> = Vec::new();
            let mut best_ranks: Vec<Option<NativeLaneRank>> = Vec::new();
            let mut expanded_max: Vec<usize> = Vec::new();
            let mut expanded_best_rank: Vec<Option<NativeLaneRank>> = Vec::new();
            let graph_index = serving.dp_ep_graph_index();
            for (idx, lane) in lives.iter().enumerate() {
                if lane.done {
                    continue;
                }
                let Some((report, _)) = next_prefill_report(lane) else {
                    continue;
                };
                let graph = report.graph.as_str();
                let meta = graph_index.resolve(graph);
                if !meta.is_collective {
                    continue;
                }
                let lane_wait = if let Some((first_seen, epoch_step)) = wait_tracker.as_mut() {
                    let seen = *first_seen.entry(lane.lane_uid).or_insert(*epoch_step);
                    u32::try_from(epoch_step.saturating_sub(seen)).unwrap_or(u32::MAX)
                } else {
                    0
                };
                let tokens = report.prompt_end.saturating_sub(report.prompt_start);
                let complete = meta.is_complete_prefill;
                let (in_progress, remaining_tokens) = if continuous {
                    legacy_lane_prefill_progress(lane, report)
                } else {
                    (false, 0)
                };
                let is_pioneer = continuous && lane.active_shared_head_pioneer().is_some();
                let rank = native_prefill_lane_rank(
                    in_progress,
                    lane_wait,
                    is_pioneer,
                    remaining_tokens,
                    lane.lane_uid,
                    idx,
                    continuous,
                );
                let native_pos = if let Some(pos) = out.iter().position(|c| c.graph == graph) {
                    if !out[pos].native {
                        out[pos].native = true;
                        out[pos].tokens = tokens;
                        waits[pos] = lane_wait;
                        best_ranks[pos] = Some(rank);
                    } else {
                        waits[pos] = waits[pos].max(lane_wait);
                        if best_ranks[pos].is_none_or(|cur| rank > cur) {
                            out[pos].tokens = tokens;
                            best_ranks[pos] = Some(rank);
                        }
                    }
                    pos
                } else {
                    out.push(DpEpPrefillCandidate {
                        graph: graph.to_owned(),
                        tokens,
                        capacity: meta.capacity,
                        native: true,
                        complete,
                    });
                    waits.push(lane_wait);
                    best_ranks.push(Some(rank));
                    expanded_max.push(0);
                    expanded_best_rank.push(None);
                    out.len() - 1
                };
                if tokens > 0
                    && meta.is_prefill_kind
                    && packed_prefill::lane_report_packable_fields(lane, report)
                {
                    let already_covered = if continuous {
                        tokens <= meta.capacity
                            && expanded_best_rank[native_pos].is_some_and(|cur| cur >= rank)
                    } else {
                        tokens <= meta.capacity && expanded_max[native_pos] >= tokens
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
                                if let Some(pos) = out.iter().position(|c| c.graph == target_graph)
                                {
                                    if !out[pos].native {
                                        if continuous {
                                            if best_ranks[pos].is_none_or(|cur| rank > cur) {
                                                out[pos].tokens = tokens;
                                                best_ranks[pos] = Some(rank);
                                            }
                                        } else {
                                            out[pos].tokens = out[pos].tokens.max(tokens);
                                        }
                                    }
                                } else {
                                    out.push(DpEpPrefillCandidate {
                                        graph: target_graph.to_owned(),
                                        tokens,
                                        capacity: target_cap,
                                        native: false,
                                        complete,
                                    });
                                    waits.push(0);
                                    best_ranks.push(continuous.then_some(rank));
                                    expanded_max.push(0);
                                    expanded_best_rank.push(None);
                                }
                            },
                        );
                        if tokens <= meta.capacity {
                            expanded_max[native_pos] = expanded_max[native_pos].max(tokens);
                            if continuous
                                && expanded_best_rank[native_pos].is_none_or(|cur| rank > cur)
                            {
                                expanded_best_rank[native_pos] = Some(rank);
                            }
                        }
                    }
                }
            }
            (out, waits)
        }

        fn legacy_select_best_upcast(
            serving: &Serving,
            lives: &[Live],
            graph: &str,
            ctx: PrefillSelectContext<'_>,
        ) -> Option<usize> {
            let graph_index = serving.dp_ep_graph_index();
            let target_meta = graph_index.resolve(graph);
            let target_cap = target_meta.capacity;
            let target_complete = target_meta.is_complete_prefill;
            let target_no_mtp = target_meta.no_mtp;
            let mut best_continuous: Option<(NativeLaneRank, usize)> = None;
            let mut best_closed: Option<(usize, Reverse<usize>, usize)> = None;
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
                let meta = graph_index.resolve(&report.graph);
                if !meta.is_collective
                    || !meta.is_prefill_kind
                    || meta.is_packed_or_piped
                    || meta.no_mtp != target_no_mtp
                    || meta.is_complete_prefill != target_complete
                {
                    continue;
                }
                let tokens = report.prompt_end.saturating_sub(report.prompt_start);
                if tokens == 0 || target_cap <= meta.capacity || target_cap < tokens {
                    continue;
                }
                if ctx.continuous {
                    let (in_progress, remaining_tokens) =
                        legacy_lane_prefill_progress(lane, report);
                    let is_pioneer = lane.active_shared_head_pioneer().is_some();
                    let lane_wait = ctx.lane_wait(lane.lane_uid);
                    let rank = native_prefill_lane_rank(
                        in_progress,
                        lane_wait,
                        is_pioneer,
                        remaining_tokens,
                        lane.lane_uid,
                        idx,
                        true,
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

        let world = dp4_world();
        let cfg = SimConfig {
            official_contract: true,
            ..Default::default()
        };
        let mut serving = sim_serving(&cfg, 0, &world);
        serving.begin_wave(1);
        let (_peer, conn) = pair();

        // Cover >4 distinct graphs (MRU cache eviction), non-collective init/restore,
        // multi-chunk in-progress, starved, pioneers, non-packable lanes, and done lanes.
        let graphs = [
            "init1",
            "restore1",
            "prefill128",
            "prefill256",
            "prefill1024",
            "prefill2048",
            "terminal_prefill256",
            "terminal_prefill1024",
            "terminal_prefill2048",
        ];
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for trial in 0..12usize {
            let n = 24 + (trial % 4) * 16; // 24..72 lanes, well under FD limit
            let mut lanes = Vec::with_capacity(n);
            let mut first_seen_base = HashMap::new();
            let epoch_step = 100u64;
            for i in 0..n {
                let uid = 1_000 + (trial as u64) * 500 + (i as u64);
                let g = graphs[(next_u64() as usize) % graphs.len()];
                let chunks_cnt = 1 + (next_u64() as usize % 5);
                let mut chunks: Vec<(&str, usize, usize, bool)> = Vec::with_capacity(chunks_cnt);
                let mut cursor = 0usize;
                for c in 0..chunks_cnt {
                    let cg = if c == 0 && (next_u64() % 5 == 0) {
                        "restore1"
                    } else if c + 1 == chunks_cnt {
                        g
                    } else {
                        "prefill1024"
                    };
                    let step_toks = if cg == "restore1" || cg == "init1" {
                        0
                    } else {
                        16 + (next_u64() as usize % 200)
                    };
                    chunks.push((cg, cursor, cursor + step_toks, c + 1 == chunks_cnt));
                    cursor += step_toks;
                }
                let next_idx = (next_u64() as usize) % chunks_cnt;
                let mut lane = mk_multi_chunk_lane(&conn, uid, i as i64, &chunks, next_idx);
                if next_u64().is_multiple_of(9) {
                    lane.done = true;
                }
                if next_u64().is_multiple_of(7) {
                    lane.had_images = true;
                }
                if next_u64().is_multiple_of(6) {
                    lane.shared_head_pioneer = Some(crate::serve::lanes::SharedHeadKey {
                        boundary: 64,
                        digest: uid,
                        arm: crate::serve::StateArm::Speculative,
                        reasoning_expected: false,
                    });
                }
                if next_u64() % 4 != 0 {
                    let age = next_u64() % (u64::from(DP_EP_PREFILL_STARVE_STEPS) * 2 + 5);
                    first_seen_base.insert(uid, epoch_step.saturating_sub(age));
                }
                lanes.push(lane);
            }
            // Add >64 stale UIDs to trigger prune_prefill_first_seen every trial.
            for s in 0..96u64 {
                first_seen_base.insert(900_000 + s, 10 + s);
            }

            // 1. Differential parity of prune_prefill_first_seen.
            let mut pruned_fast = first_seen_base.clone();
            let mut pruned_ref = first_seen_base.clone();
            prune_prefill_first_seen(&lanes, &mut pruned_fast);
            if pruned_ref.len() > lanes.len().saturating_add(64) {
                pruned_ref.retain(|uid, _| {
                    lanes
                        .iter()
                        .any(|l| !l.done && l.lane_uid == *uid && next_prefill_report(l).is_some())
                });
            }
            assert_eq!(pruned_fast, pruned_ref, "trial={trial} prune mismatch");

            let mut refused = BTreeSet::new();
            if trial % 3 == 0 {
                refused.insert("terminal_prefill2048".to_string());
            }

            // 2. Differential parity of collect_dp_ep_prefill_candidates_with_waits,
            //    select_best_native_prefill_lane, and select_best_upcast_prefill_lane.
            for continuous in [false, true] {
                let mut seen_fast = pruned_fast.clone();
                let mut seen_ref = pruned_ref.clone();
                let got = serving.collect_dp_ep_prefill_candidates_with_waits(
                    &lanes,
                    &refused,
                    continuous,
                    Some((&mut seen_fast, epoch_step)),
                );
                let want = legacy_collect_with_waits(
                    &serving,
                    &lanes,
                    &refused,
                    continuous,
                    Some((&mut seen_ref, epoch_step)),
                );
                assert_eq!(got, want, "trial={trial} continuous={continuous} collect");
                assert_eq!(
                    seen_fast, seen_ref,
                    "trial={trial} continuous={continuous} first_seen"
                );

                let ctx = if continuous {
                    PrefillSelectContext::continuous_with(&seen_fast, epoch_step)
                } else {
                    PrefillSelectContext::closed()
                };
                for &g in &graphs {
                    assert_eq!(
                        select_best_native_prefill_lane(&lanes, g, ctx),
                        legacy_select_best_native(&lanes, g, ctx),
                        "trial={trial} continuous={continuous} native graph={g}"
                    );
                    assert_eq!(
                        serving.select_best_upcast_prefill_lane(&lanes, g, ctx),
                        legacy_select_best_upcast(&serving, &lanes, g, ctx),
                        "trial={trial} continuous={continuous} upcast graph={g}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "CPU release microbenchmark for prefill_select C256..C2048 (64..512 lanes/rank) scaling"]
    fn bench_prefill_select_high_concurrency_scaling() {
        use std::hint::black_box;
        use std::time::Instant;

        let world = dp4_world();
        let cfg = SimConfig {
            official_contract: true,
            ..Default::default()
        };
        let mut serving = sim_serving(&cfg, 0, &world);
        serving.begin_wave(1);
        let (_peer, conn) = pair();
        let refused = BTreeSet::new();

        // DP4-EP4 per-rank lane counts: 64 (C256), 256 (C1024), 512 (C2048).
        for &(label, n_lanes, stale_uids, iters) in &[
            ("C256_R64", 64usize, 128usize, 2_000usize),
            ("C1024_R256", 256usize, 512usize, 600usize),
            ("C2048_R512", 512usize, 1_024usize, 300usize),
        ] {
            let mut lanes = Vec::with_capacity(n_lanes);
            let mut seed_seen = HashMap::with_capacity(n_lanes + stale_uids);
            let graphs = ["prefill1024", "terminal_prefill2048", "terminal_prefill256"];
            let multi_chunks: Vec<(&str, usize, usize, bool)> = (0..12)
                .map(|c| {
                    let g = if c == 11 {
                        "terminal_prefill1024"
                    } else {
                        "prefill1024"
                    };
                    (g, c * 1024, (c + 1) * 1024, c == 11)
                })
                .collect();
            for i in 0..n_lanes {
                let uid = 10_000 + i as u64;
                let lane = if i == 0 {
                    // Lane 0 is an already-in-progress multi-chunk prompt.
                    mk_multi_chunk_lane(&conn, uid, i as i64, &multi_chunks, 2)
                } else {
                    let g = graphs[i % graphs.len()];
                    if g == "prefill1024" {
                        mk_multi_chunk_lane(&conn, uid, i as i64, &multi_chunks, 0)
                    } else {
                        let toks = 128 + (i % 128);
                        mk_multi_chunk_lane(&conn, uid, i as i64, &[(g, 0, toks, true)], 0)
                    }
                };
                seed_seen.insert(uid, 100 - (i as u64 % 5));
                lanes.push(lane);
            }
            for s in 0..stale_uids {
                seed_seen.insert(900_000 + s as u64, 1);
            }

            // 1. Prune benchmark (simulating steady-state retired UID eviction).
            let mut prune_chk = 0u64;
            let t_prune = Instant::now();
            for _ in 0..iters {
                let mut m = seed_seen.clone();
                if m.len() > lanes.len().saturating_add(64) {
                    let mut rep = DpEpRankStepReport::default();
                    let _ = serving.dp_ep_prefill_offers(
                        black_box(&lanes),
                        &refused,
                        &refused,
                        true,
                        0,
                        &mut m,
                        105,
                        &mut rep,
                    );
                    prune_chk = prune_chk
                        .wrapping_add(m.len() as u64)
                        .wrapping_add(rep.prefill_candidates.len() as u64);
                }
            }
            let offers_prune_us = t_prune.elapsed().as_secs_f64() * 1e6 / iters as f64;

            // 2. Steady-state offer collection (no stale UIDs) + native/upcast selection.
            let mut steady_seen: HashMap<u64, u64> = (0..n_lanes)
                .map(|i| (10_000 + i as u64, 100 - (i as u64 % 5)))
                .collect();
            let mut collect_chk = 0u64;
            let t_collect = Instant::now();
            for _ in 0..iters {
                let (cands, waits) = serving.collect_dp_ep_prefill_candidates_with_waits(
                    black_box(&lanes),
                    &refused,
                    true,
                    Some((&mut steady_seen, 105)),
                );
                let ctx = PrefillSelectContext::continuous_with(&steady_seen, 105);
                let nat = select_best_native_prefill_lane(black_box(&lanes), "prefill1024", ctx);
                let up = serving.select_best_upcast_prefill_lane(
                    black_box(&lanes),
                    "terminal_prefill2048",
                    ctx,
                );
                collect_chk = collect_chk
                    .wrapping_add(cands.iter().map(|c| c.tokens as u64).sum::<u64>())
                    .wrapping_add(waits.iter().map(|&w| u64::from(w)).sum::<u64>())
                    .wrapping_add(nat.unwrap_or(999) as u64)
                    .wrapping_add(up.unwrap_or(999) as u64);
            }
            let collect_select_us = t_collect.elapsed().as_secs_f64() * 1e6 / iters as f64;
            println!(
                "BENCH_PREFILL_SELECT_{label} offers_prune_us={offers_prune_us:.2} collect_select_us={collect_select_us:.2} chk=({prune_chk},{collect_chk})"
            );
        }
    }

    #[test]
    fn prune_prefill_first_seen_bounds_tls_scratch_after_spike() {
        reset_active_prefill_uids_scratch();
        // Simulate a transient high-capacity spike on `ACTIVE_PREFILL_UIDS`.
        let cap_before = ACTIVE_PREFILL_UIDS.with(|cell| {
            let mut set = cell.borrow_mut();
            set.reserve(16_384);
            let cap = set.capacity();
            assert!(cap > ACTIVE_PREFILL_UIDS_RETAIN_CAP * 2);
            cap
        });
        let (_peer, conn) = crate::serve::tests::pair();
        let lane = mk_multi_chunk_lane(&conn, 42, 0, &[("prefill1024", 0, 128, false)], 0);
        let lives = [lane];
        let mut first_seen: HashMap<u64, u64> = (0..100u64).map(|uid| (uid, 1)).collect();
        prune_prefill_first_seen(&lives, &mut first_seen);
        assert_eq!(first_seen.len(), 1);
        assert!(first_seen.contains_key(&42));
        ACTIVE_PREFILL_UIDS.with(|cell| {
            let set = cell.borrow();
            let cap_after = set.capacity();
            // HashBrown rounds `shrink_to(cap)` up to the next power-of-two table capacity
            // (at most `2 * ACTIVE_PREFILL_UIDS_RETAIN_CAP`), strictly below the 16k+ spike.
            assert!(
                cap_after > 0
                    && cap_after < cap_before
                    && cap_after <= ACTIVE_PREFILL_UIDS_RETAIN_CAP * 2,
                "ACTIVE_PREFILL_UIDS capacity did not shrink after spike: before={cap_before}, after={cap_after}"
            );
        });
        reset_active_prefill_uids_scratch();
    }

    #[test]
    fn dp_ep_coexec_prefill_offer_and_execution_keep_exact_bucket_and_rank_parity() {
        let world = dp4_world();
        let cfg = SimConfig {
            official_contract: true,
            ..Default::default()
        };
        let mut serving = sim_serving(&cfg, 0, &world);
        serving.begin_wave(1);
        for name in [
            "coexec_prefill512",
            "coexec_prefill1024",
            "coexec_prefill2048",
        ] {
            serving
                .contracts
                .model
                .graphs
                .push(ember_core::GraphContract {
                    name: name.to_string(),
                    kind: crate::contract_stage::kind::PREFILL,
                    inputs: Vec::new(),
                    draft_cursor_lag: None,
                    pending_token: None,
                    state_rows_per_request: 1,
                });
        }

        let (_peer, conn) = pair();
        // Lane 0: short 512-tok non-terminal chunk (higher SRPT rank, remaining=640) -> maps to coexec_prefill512.
        // Lane 1: long 2000-tok non-terminal chunk (remaining=8000) -> maps to coexec_prefill2048.
        // Lane 2: terminal_prefill2048 (complete) -> must NOT enter coexec_prefill_candidates.
        let lanes = vec![
            mk_multi_chunk_lane(
                &conn,
                201,
                0,
                &[
                    ("prefill512", 0, 512, false),
                    ("terminal_prefill128", 512, 640, true),
                ],
                0,
            ),
            mk_multi_chunk_lane(
                &conn,
                202,
                1,
                &[
                    ("prefill2048", 0, 2000, false),
                    ("prefill2048", 2000, 4000, false),
                    ("prefill2048", 4000, 6000, false),
                    ("terminal_prefill2048", 6000, 8000, true),
                ],
                0,
            ),
            mk_multi_chunk_lane(&conn, 203, 2, &[("terminal_prefill2048", 0, 1500, true)], 0),
        ];

        let mut refused = BTreeSet::new();
        let mut first_seen = HashMap::from([(201, 10), (202, 10), (203, 10)]);
        let mut rep = DpEpRankStepReport::default();
        rep.ep_coexec_prefill_max_tokens = 2048;
        let _ = serving.dp_ep_prefill_offers(
            &lanes,
            &refused,
            &refused,
            true,
            8192,
            &mut first_seen,
            20,
            &mut rep,
        );

        // Lane 0 (512 tok, higher SRPT rank) maps to coexec_prefill512;
        // Lane 1 (2000 tok) emits sub-chunks 512/1024 AND covering 2048(2000),
        // so all 3 coexec buckets are offered with exact rank parity!
        assert_eq!(rep.coexec_prefill_candidates.len(), 3);
        let c512 = rep
            .coexec_prefill_candidates
            .iter()
            .find(|c| c.graph == "coexec_prefill512")
            .expect("coexec_prefill512 offered");
        assert_eq!(c512.tokens, 512);
        assert!(c512.complete);
        let c1024 = rep
            .coexec_prefill_candidates
            .iter()
            .find(|c| c.graph == "coexec_prefill1024")
            .expect("coexec_prefill1024 sub-chunk offered for 2000-tok lane");
        assert_eq!(c1024.tokens, 1024);
        assert!(c1024.complete);
        let c2048 = rep
            .coexec_prefill_candidates
            .iter()
            .find(|c| c.graph == "coexec_prefill2048")
            .expect("coexec_prefill2048 offered");
        assert_eq!(c2048.tokens, 2000);

        // Execution selection MUST match the exact priced lane per bucket (lane 0 for 512,
        // lane 1 for 1024 sub-chunk and 2048 whole-rung — never launching the higher-SRPT
        // 512-tok lane under coexec_prefill1024 or coexec_prefill2048!).
        let ctx = PrefillSelectContext::continuous_with(&first_seen, 20);
        assert_eq!(
            serving.select_active_prefill_lane(&lanes, "coexec_prefill512", &refused, ctx),
            Some((0, true))
        );
        assert_eq!(
            serving.select_active_prefill_lane(&lanes, "coexec_prefill1024", &refused, ctx),
            Some((1, true))
        );
        assert_eq!(
            serving.select_active_prefill_lane(&lanes, "coexec_prefill2048", &refused, ctx),
            Some((1, true))
        );

        // Refusing coexec_prefill512 falls forward identically in BOTH offer and execution to coexec_prefill1024
        // (lane 0 beats lane 1 on SRPT rank, so 1024 now prices lane 0's 512 tokens and selects lane 0!).
        refused.insert("coexec_prefill512".to_string());
        let mut rep2 = DpEpRankStepReport::default();
        rep2.ep_coexec_prefill_max_tokens = 2048;
        let _ = serving.dp_ep_prefill_offers(
            &lanes,
            &BTreeSet::new(),
            &refused,
            true,
            8192,
            &mut first_seen,
            20,
            &mut rep2,
        );
        assert!(
            rep2.coexec_prefill_candidates
                .iter()
                .any(|c| c.graph == "coexec_prefill1024" && c.tokens == 512),
            "refused coexec_prefill512 must fall forward to coexec_prefill1024: {:?}",
            rep2.coexec_prefill_candidates
        );
        let ctx2 = PrefillSelectContext::continuous_with(&first_seen, 20);
        assert_eq!(
            serving.select_active_prefill_lane(&lanes, "coexec_prefill512", &refused, ctx2),
            None
        );
        assert_eq!(
            serving.select_active_prefill_lane(&lanes, "coexec_prefill1024", &refused, ctx2),
            Some((0, true))
        );

        // 4096-tok cold prompt under coexec_max = 2048 still offers 512/1024/2048 sub-chunks
        // and prearms the exact sub-chunk Engram window (replacing a stale full-rung arm).
        let mut cold_4k = vec![mk_multi_chunk_lane(
            &conn,
            299,
            0,
            &[
                ("prefill4096", 0, 4096, false),
                ("terminal_prefill1024", 4096, 5120, true),
            ],
            0,
        )];
        let mut rep_4k = DpEpRankStepReport::default();
        rep_4k.ep_coexec_prefill_max_tokens = 2048;
        let mut seen_4k = HashMap::from([(299, 10)]);
        let _ = serving.dp_ep_prefill_offers(
            &cold_4k,
            &BTreeSet::new(),
            &BTreeSet::new(),
            true,
            8192,
            &mut seen_4k,
            20,
            &mut rep_4k,
        );
        let offered_4k: Vec<(&str, usize)> = rep_4k
            .coexec_prefill_candidates
            .iter()
            .map(|c| (c.graph.as_str(), c.tokens))
            .collect();
        assert_eq!(
            offered_4k,
            vec![
                ("coexec_prefill512", 512),
                ("coexec_prefill1024", 1024),
                ("coexec_prefill2048", 2048),
            ],
            "cold 4096-tok rung must emit 512/1024/2048 sub-chunks even when coexec_max == 2048"
        );

        // Phase-2 Engram prearming:
        // 1. Covering non-CP full-rung [0..4096) Gathered arm is PRESERVED without
        //    re-gathering because `upcast_engram` slices [0..1024) directly via zero-copy
        //    pinned DMA and retains [1024..4096) for subsequent sub-chunks / tail.
        serving.engram_delivery = Some(crate::engram_delivery::MailboxDelivery::empty_for_test());
        let ids_4k = cold_4k[0].ids.clone();
        cold_4k[0].prefill.as_mut().unwrap().prearmed =
            Some(crate::serve::PrearmedEngram::Gathered {
                graph: "prefill4096".to_string(),
                sequence: 1,
                pending: crate::engram_delivery::PendingPrefetch::for_window_test(
                    4096, 4096, &ids_4k, 0, 4096,
                ),
            });
        let action_1024 = DpEpRankAction::Prefill("coexec_prefill1024".to_string());
        let empty_refused = BTreeSet::new();
        let ctx_4k = PrefillSelectContext::continuous_with(&seen_4k, 20);
        let events_cover = capture_phase2_prearms(|| {
            serving.prearm_hetero_phase2_engram(
                &action_1024,
                &mut cold_4k,
                &PackedPrefillOffers::default(),
                &empty_refused,
                ctx_4k,
            );
        });
        assert!(
            events_cover.is_empty(),
            "covering non-CP [0..4096) Gathered arm must be preserved for zero-re-gather prefix slicing"
        );
        assert!(cold_4k[0].prefill.as_ref().unwrap().prearmed.is_some());

        // 2. Non-covering [512..4096) Gathered arm or CP-sharded [0..4096) arm MUST fail
        //    closed and be replaced with exact [0..1024) sub-chunk gather.
        cold_4k[0].prefill.as_mut().unwrap().prearmed =
            Some(crate::serve::PrearmedEngram::Gathered {
                graph: "prefill4096".to_string(),
                sequence: 1,
                pending: crate::engram_delivery::PendingPrefetch::for_window_test(
                    4096, 3584, &ids_4k, 512, 4096,
                ),
            });
        let events_mismatch = capture_phase2_prearms(|| {
            serving.prearm_hetero_phase2_engram(
                &action_1024,
                &mut cold_4k,
                &PackedPrefillOffers::default(),
                &empty_refused,
                ctx_4k,
            );
        });
        assert_eq!(
            events_mismatch,
            vec![(299, "coexec_prefill1024".to_string(), 0, 1024)],
            "Phase-2 prearm must replace non-covering [512..4096) arm with exact [0..1024) gather"
        );
        let cp_ctx = crate::engram_delivery::CpEngramContext {
            rank: 0,
            world_size: 4,
            contract: ember_core::CpPrefillContract::new(4096, &[4], true).unwrap(),
        };
        let cp_plan =
            crate::engram_delivery::CpShardPlan::resolve(cp_ctx, "cp4_prefill4096", 4096, 4096)
                .unwrap();
        cold_4k[0].prefill.as_mut().unwrap().prearmed =
            Some(crate::serve::PrearmedEngram::Gathered {
                graph: "cp4_prefill4096".to_string(),
                sequence: 1,
                pending: crate::engram_delivery::PendingPrefetch::for_window_test(
                    4096, 4096, &ids_4k, 0, 4096,
                )
                .with_cp_shard_for_test(Some(cp_plan)),
            });
        let events_cp = capture_phase2_prearms(|| {
            serving.prearm_hetero_phase2_engram(
                &action_1024,
                &mut cold_4k,
                &PackedPrefillOffers::default(),
                &empty_refused,
                ctx_4k,
            );
        });
        assert_eq!(
            events_cp,
            vec![(299, "coexec_prefill1024".to_string(), 0, 1024)],
            "Phase-2 prearm must replace CP-sharded [0..4096) arm with exact [0..1024) gather"
        );

        // 3. Already-matching exact [0..1024) Gathered arm is preserved without re-gathering.
        cold_4k[0].prefill.as_mut().unwrap().prearmed =
            Some(crate::serve::PrearmedEngram::Gathered {
                graph: "coexec_prefill1024".to_string(),
                sequence: 1,
                pending: crate::engram_delivery::PendingPrefetch::for_window_test(
                    1024, 1024, &ids_4k, 0, 1024,
                ),
            });
        let events_dup = capture_phase2_prearms(|| {
            serving.prearm_hetero_phase2_engram(
                &action_1024,
                &mut cold_4k,
                &PackedPrefillOffers::default(),
                &empty_refused,
                ctx_4k,
            );
        });
        assert!(
            events_dup.is_empty(),
            "already-matching [0..1024) Gathered arm must be preserved without re-gathering"
        );
    }

    #[test]
    fn dp_ep_cp_prefill_offer_and_execution_keep_exact_bucket_and_rank_parity() {
        let world = dp4_world();
        let cfg = SimConfig {
            official_contract: true,
            ..Default::default()
        };
        let mut serving = sim_serving(&cfg, 0, &world);
        serving.begin_wave(1);
        for name in [
            "cp4_prefill4096",
            "cp4_prefill8192",
            "cp4_prefill16384",
            "cp2_prefill4096",
            "cp2_prefill8192",
        ] {
            serving
                .contracts
                .model
                .graphs
                .push(ember_core::GraphContract {
                    name: name.to_string(),
                    kind: crate::contract_stage::kind::PREFILL,
                    inputs: Vec::new(),
                    draft_cursor_lag: None,
                    pending_token: None,
                    state_rows_per_request: 1,
                });
        }

        let (_peer, conn) = pair();
        // Lane 0: 10,000 remaining tokens -> maps to cp4_prefill8192 & cp2_prefill8192.
        // Lane 1: 20,480 remaining tokens -> maps to cp4_prefill16384 & cp2_prefill8192.
        // Lane 2: 3,000 remaining terminal -> must NOT enter cp4 or cp2 candidates.
        let lanes = vec![
            mk_multi_chunk_lane(
                &conn,
                301,
                0,
                &[
                    ("prefill4096", 0, 4096, false),
                    ("prefill4096", 4096, 8192, false),
                    ("terminal_prefill2048", 8192, 10_000, true),
                ],
                0,
            ),
            mk_multi_chunk_lane(
                &conn,
                302,
                1,
                &[
                    ("prefill4096", 0, 4096, false),
                    ("prefill4096", 4096, 8192, false),
                    ("prefill4096", 8192, 12_288, false),
                    ("prefill4096", 12_288, 16_384, false),
                    ("terminal_prefill4096", 16_384, 20_480, true),
                ],
                0,
            ),
            mk_multi_chunk_lane(&conn, 303, 2, &[("terminal_prefill4096", 0, 3000, true)], 0),
        ];

        let mut refused = BTreeSet::new();
        let mut first_seen = HashMap::from([(301, 10), (302, 10), (303, 10)]);
        let mut rep = DpEpRankStepReport::default();
        rep.cp_prefill_max_tokens = 16_384;
        rep.cp_group_sizes_mask = ember_core::CP_GROUP_BIT_2 | ember_core::CP_GROUP_BIT_4;
        let _ = serving.dp_ep_prefill_offers(
            &lanes,
            &refused,
            &refused,
            true,
            8192,
            &mut first_seen,
            20,
            &mut rep,
        );

        assert!(rep
            .cp4_prefill_candidates
            .iter()
            .any(|c| c.graph == "cp4_prefill8192" && c.tokens == 8192));
        assert!(rep
            .cp4_prefill_candidates
            .iter()
            .any(|c| c.graph == "cp4_prefill16384" && c.tokens == 16_384));
        assert!(rep
            .cp2_prefill_candidates
            .iter()
            .any(|c| c.graph == "cp2_prefill8192" && c.tokens == 8192));

        // Lane 0 (10k remaining) and Lane 1 (20.48k remaining) both fit cp4_prefill8192;
        // SRPT (`native_prefill_lane_rank`) selects the shorter remaining lane 0 for 8192,
        // and lane 1 exclusively for cp4_prefill16384.
        let ctx = PrefillSelectContext::continuous_with(&first_seen, 20);
        assert_eq!(
            serving.select_active_prefill_lane(&lanes, "cp4_prefill8192", &refused, ctx),
            Some((0, true))
        );
        assert_eq!(
            serving.select_active_prefill_lane(&lanes, "cp4_prefill16384", &refused, ctx),
            Some((1, true))
        );

        // Refusing cp4_prefill16384 falls back cleanly to cp4_prefill8192 in BOTH offer & execution.
        refused.insert("cp4_prefill16384".to_string());
        assert_eq!(
            serving.select_active_prefill_lane(&lanes, "cp4_prefill16384", &refused, ctx),
            None
        );
        assert_eq!(
            serving.select_active_prefill_lane(&lanes, "cp4_prefill8192", &refused, ctx),
            Some((0, true))
        );
    }

    #[test]
    fn narrow_cp4_upgrade_selects_widest_non_terminal_and_protects_terminal_and_media() {
        use crate::contract_stage::kind;
        use crate::serve::dp_ep_wave::graph_index::{DpEpGraphIndex, GraphTableStamp};
        use ember_core::{CpPrefillContract, EpCodec, EpExpertLayout, ParallelismContract};

        let graphs = vec![
            ember_core::GraphContract {
                name: "cp4_prefill4096".to_string(),
                kind: kind::PREFILL,
                inputs: Vec::new(),
                draft_cursor_lag: None,
                pending_token: None,
                state_rows_per_request: 1,
            },
            ember_core::GraphContract {
                name: "cp4_prefill8192".to_string(),
                kind: kind::PREFILL,
                inputs: Vec::new(),
                draft_cursor_lag: None,
                pending_token: None,
                state_rows_per_request: 1,
            },
            ember_core::GraphContract {
                name: "cp4_prefill16384".to_string(),
                kind: kind::PREFILL,
                inputs: Vec::new(),
                draft_cursor_lag: None,
                pending_token: None,
                state_rows_per_request: 1,
            },
            ember_core::GraphContract {
                name: "narrow-prefill4096".to_string(),
                kind: kind::PREFILL,
                inputs: Vec::new(),
                draft_cursor_lag: None,
                pending_token: None,
                state_rows_per_request: 1,
            },
            ember_core::GraphContract {
                name: "narrow-terminal_prefill4096".to_string(),
                kind: kind::TERMINAL_PREFILL,
                inputs: Vec::new(),
                draft_cursor_lag: None,
                pending_token: None,
                state_rows_per_request: 1,
            },
        ];
        let mut idx = DpEpGraphIndex::default();
        idx.rebuild(&graphs, GraphTableStamp::compute(&graphs));
        let parallelism = ParallelismContract::dp_ep(
            4,
            EpCodec::Mxfp8,
            EpCodec::Mxfp8,
            EpExpertLayout::Interleaved,
            false,
        )
        .unwrap()
        .with_cp_prefill(Some(CpPrefillContract::new(16_384, &[2, 4], true).unwrap()))
        .unwrap();
        let empty = BTreeSet::new();

        // 128k prompt picks cp4_prefill16384 (widest strictly < remaining).
        assert_eq!(
            select_narrow_cp4_upgrade(&parallelism, &idx, 131_072, false, false, false, &empty),
            Some(("cp4_prefill16384", 16_384))
        );
        // 16384 exact remaining MUST leave >=1 token for narrow-terminal_prefill -> picks cp4_prefill8192!
        assert_eq!(
            select_narrow_cp4_upgrade(&parallelism, &idx, 16_384, false, false, false, &empty),
            Some(("cp4_prefill8192", 8_192))
        );
        // 4096 exact remaining stays on narrow-terminal_prefill (returns None).
        assert_eq!(
            select_narrow_cp4_upgrade(&parallelism, &idx, 4_096, false, false, false, &empty),
            None
        );
        // Media and prompt-logprobs never upgrade.
        assert_eq!(
            select_narrow_cp4_upgrade(&parallelism, &idx, 131_072, false, true, false, &empty),
            None
        );
        assert_eq!(
            select_narrow_cp4_upgrade(&parallelism, &idx, 131_072, false, false, true, &empty),
            None
        );
    }

    /// Reference 4-pass naive oracle matching the pre-fusion `dp_ep_prefill_offers`
    /// plus legacy `select_best_coexec_prefill_lane` and `select_best_cp_prefill_lane`.
    fn legacy_four_pass_offers_oracle(
        serving: &Serving,
        lives: &[Live],
        refused_packed: &BTreeSet<String>,
        refused_upcasts: &BTreeSet<String>,
        continuous: bool,
        hetero_cap: usize,
        prefill_first_seen: &mut HashMap<u64, u64>,
        prefill_epoch_step: u64,
        report: &mut DpEpRankStepReport,
    ) {
        let graph_index = serving.dp_ep_graph_index();
        prune_prefill_first_seen(lives, prefill_first_seen);
        let packed_ctx = if continuous {
            PrefillSelectContext::continuous_with(prefill_first_seen, prefill_epoch_step)
        } else {
            PrefillSelectContext::closed()
        };
        let packed = serving.dp_ep_packed_prefill_report_with_ctx(
            lives,
            refused_packed,
            continuous,
            packed_ctx,
        );
        let want_single = packed.trigger.is_none() || (continuous && hetero_cap > 0);
        if want_single {
            let mut out: Vec<DpEpPrefillCandidate> = Vec::new();
            let mut waits: Vec<u32> = Vec::new();
            let mut best_ranks: Vec<Option<NativeLaneRank>> = Vec::new();
            for (idx, lane) in lives.iter().enumerate() {
                if lane.done {
                    continue;
                }
                let Some((r, _)) = next_prefill_report(lane) else {
                    continue;
                };
                let meta = graph_index.resolve(&r.graph);
                if !meta.is_collective {
                    continue;
                }
                let tokens = r.prompt_end.saturating_sub(r.prompt_start);
                let seen = *prefill_first_seen
                    .entry(lane.lane_uid)
                    .or_insert(prefill_epoch_step);
                let lane_wait =
                    u32::try_from(prefill_epoch_step.saturating_sub(seen)).unwrap_or(u32::MAX);
                let (in_progress, remaining_tokens) = if continuous {
                    lane_prefill_progress(lane, r)
                } else {
                    (false, 0)
                };
                let rank = native_prefill_lane_rank(
                    in_progress,
                    lane_wait,
                    continuous && lane.active_shared_head_pioneer().is_some(),
                    remaining_tokens,
                    lane.lane_uid,
                    idx,
                    continuous,
                );
                let complete = meta.is_complete_prefill;
                if let Some(pos) = out.iter().position(|c| c.graph == r.graph) {
                    if !out[pos].native {
                        out[pos].native = true;
                        out[pos].tokens = tokens;
                        waits[pos] = lane_wait;
                        best_ranks[pos] = Some(rank);
                    } else {
                        waits[pos] = waits[pos].max(lane_wait);
                        if best_ranks[pos].is_none_or(|cur| rank > cur) {
                            out[pos].tokens = tokens;
                            best_ranks[pos] = Some(rank);
                        }
                    }
                } else {
                    out.push(DpEpPrefillCandidate {
                        graph: r.graph.clone(),
                        tokens,
                        capacity: meta.capacity,
                        native: true,
                        complete,
                    });
                    waits.push(lane_wait);
                    best_ranks.push(Some(rank));
                }
                if tokens > 0
                    && meta.is_prefill_kind
                    && packed_prefill::lane_report_packable_fields(lane, r)
                {
                    graph_index.for_each_wide_upcast_target_meta(
                        &r.graph,
                        meta.capacity,
                        meta.no_mtp,
                        meta.is_packed_or_piped,
                        tokens,
                        complete,
                        refused_upcasts,
                        |target_graph, target_cap| {
                            if let Some(pos) = out.iter().position(|c| c.graph == target_graph) {
                                if !out[pos].native {
                                    if continuous {
                                        if best_ranks[pos].is_none_or(|cur| rank > cur) {
                                            out[pos].tokens = tokens;
                                            best_ranks[pos] = Some(rank);
                                        }
                                    } else {
                                        out[pos].tokens = out[pos].tokens.max(tokens);
                                    }
                                }
                            } else {
                                out.push(DpEpPrefillCandidate {
                                    graph: target_graph.to_owned(),
                                    tokens,
                                    capacity: target_cap,
                                    native: false,
                                    complete,
                                });
                                waits.push(0);
                                best_ranks.push(continuous.then_some(rank));
                            }
                        },
                    );
                }
            }
            report.prefill_candidates = out;
            report.prefill_candidate_waits = waits;
        } else if continuous {
            for lane in lives.iter().filter(|lane| !lane.done) {
                if next_prefill_report(lane)
                    .is_some_and(|(r, _)| serving.is_dp_ep_collective_graph(&r.graph))
                {
                    prefill_first_seen
                        .entry(lane.lane_uid)
                        .or_insert(prefill_epoch_step);
                }
            }
        }
        if !want_single && continuous && serving.prefill_batch == PrefillBatch::Auto {
            let first_graph = lives
                .iter()
                .filter(|lane| !lane.done)
                .filter_map(next_prefill_report)
                .find(|(r, _)| serving.is_dp_ep_collective_graph(&r.graph))
                .map(|(r, _)| r.graph.clone());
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
        let mut max_packed_wait = 0u32;
        for cohort in packed.trigger.iter().chain(packed.piggybacks.iter()) {
            for &idx in &cohort.lane_indices {
                if let Some(lane) = lives.get(idx) {
                    let seen = *prefill_first_seen
                        .entry(lane.lane_uid)
                        .or_insert(prefill_epoch_step);
                    let wait =
                        u32::try_from(prefill_epoch_step.saturating_sub(seen)).unwrap_or(u32::MAX);
                    max_packed_wait = max_packed_wait.max(wait);
                }
            }
        }
        report.packed_prefill_max_wait = max_packed_wait;
        packed.write_report(report);

        let coexec_max = report.ep_coexec_prefill_max_tokens.max(
            serving
                .rank_world_ref()
                .map_or(0, |w| w.parallelism().ep_coexec_prefill_max_tokens),
        );
        let tbo_min = report.ep_prefill_tbo_min_tokens.max(
            serving
                .rank_world_ref()
                .map_or(0, |w| w.parallelism().ep_prefill_tbo_min_tokens),
        );
        if continuous && hetero_cap > 0 && coexec_max > 0 && graph_index.has_wide_coexec_prefills()
        {
            let mut out: Vec<DpEpPrefillCandidate> = Vec::new();
            let mut waits: Vec<u32> = Vec::new();
            let mut kv_contexts: Vec<usize> = Vec::new();
            let mut best_ranks: Vec<NativeLaneRank> = Vec::new();
            for (idx, lane) in lives.iter().enumerate() {
                if lane.done {
                    continue;
                }
                let Some((r, _)) = next_prefill_report(lane) else {
                    continue;
                };
                let meta = graph_index.resolve(&r.graph);
                let Some(effective_tokens) = coexec_effective_tokens(lane, r, meta, tbo_min) else {
                    continue;
                };
                if !packed_prefill::lane_report_packable_fields(lane, r) {
                    continue;
                }
                let seen = *prefill_first_seen
                    .entry(lane.lane_uid)
                    .or_insert(prefill_epoch_step);
                let lane_wait =
                    u32::try_from(prefill_epoch_step.saturating_sub(seen)).unwrap_or(u32::MAX);
                let rank = native_prefill_lane_rank(
                    lane_in_progress(lane),
                    lane_wait,
                    lane.active_shared_head_pioneer().is_some(),
                    lane_remaining_tokens(lane, r),
                    lane.lane_uid,
                    idx,
                    true,
                );
                graph_index.for_each_wide_coexec_prefill_for(
                    effective_tokens,
                    meta.no_mtp,
                    coexec_max,
                    refused_upcasts,
                    |target_graph, target_cap, run_tokens| {
                        let kv_ctx = r.prompt_start.saturating_add(run_tokens);
                        if let Some(pos) = out.iter().position(|c| c.graph == target_graph) {
                            waits[pos] = waits[pos].max(lane_wait);
                            if rank > best_ranks[pos] {
                                out[pos].tokens = run_tokens;
                                kv_contexts[pos] = kv_ctx;
                                best_ranks[pos] = rank;
                            }
                        } else {
                            out.push(DpEpPrefillCandidate {
                                graph: target_graph.to_owned(),
                                tokens: run_tokens,
                                capacity: target_cap,
                                native: true,
                                complete: true,
                            });
                            waits.push(lane_wait);
                            kv_contexts.push(kv_ctx);
                            best_ranks.push(rank);
                        }
                    },
                );
            }
            report.coexec_prefill_candidates = out;
            report.coexec_prefill_candidate_waits = waits;
            report.coexec_prefill_candidate_kv_contexts = kv_contexts;
        }

        let (cp_max, cp_mask) = {
            let world_cp = serving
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
        let collect_cp_legacy = |cp_group: usize, seen_map: &mut HashMap<u64, u64>| {
            let has_cp = match cp_group {
                4 => graph_index.has_wide_cp4_prefills(),
                2 => graph_index.has_wide_cp2_prefills(),
                _ => false,
            };
            if cp_max == 0 || !has_cp {
                return Vec::new();
            }
            let mut out: Vec<DpEpPrefillCandidate> = Vec::new();
            let mut best_ranks: Vec<NativeLaneRank> = Vec::new();
            for (idx, lane) in lives.iter().enumerate() {
                if lane.done {
                    continue;
                }
                let Some((r, _)) = next_prefill_report(lane) else {
                    continue;
                };
                if !packed_prefill::lane_report_packable_fields(lane, r) {
                    continue;
                }
                let meta = graph_index.resolve(&r.graph);
                if !meta.is_collective
                    || !meta.is_prefill_kind
                    || meta.is_complete_prefill
                    || meta.is_packed_or_piped
                {
                    continue;
                }
                let remaining = lane_remaining_tokens(lane, r);
                let seen = *seen_map.entry(lane.lane_uid).or_insert(prefill_epoch_step);
                let lane_wait =
                    u32::try_from(prefill_epoch_step.saturating_sub(seen)).unwrap_or(u32::MAX);
                let rank = native_prefill_lane_rank(
                    lane_in_progress(lane),
                    lane_wait,
                    lane.active_shared_head_pioneer().is_some(),
                    remaining,
                    lane.lane_uid,
                    idx,
                    true,
                );
                graph_index.for_each_non_terminal_cp_prefill_for(
                    cp_group,
                    remaining,
                    meta.no_mtp,
                    cp_max,
                    refused_upcasts,
                    |target_graph, target_cap| {
                        if let Some(pos) = out.iter().position(|c| c.graph == target_graph) {
                            if rank > best_ranks[pos] {
                                out[pos].tokens = target_cap;
                                best_ranks[pos] = rank;
                            }
                        } else {
                            out.push(DpEpPrefillCandidate {
                                graph: target_graph.to_owned(),
                                capacity: target_cap,
                                tokens: target_cap,
                                complete: false,
                                native: true,
                            });
                            best_ranks.push(rank);
                        }
                    },
                );
            }
            out
        };
        if cp_max > 0 && cp_mask != 0 {
            if (cp_mask & ember_core::CP_GROUP_BIT_4) != 0 {
                report.cp4_prefill_candidates = collect_cp_legacy(4, prefill_first_seen);
            }
            if (cp_mask & ember_core::CP_GROUP_BIT_2) != 0 {
                report.cp2_prefill_candidates = collect_cp_legacy(2, prefill_first_seen);
            }
        }
    }

    fn legacy_select_coexec_oracle(
        serving: &Serving,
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
        let graph_index = serving.dp_ep_graph_index();
        let enforce_bucket_parity = graph_index.has_wide_coexec_prefills();
        let tbo_min = serving
            .rank_world_ref()
            .map_or(0, |w| w.parallelism().ep_prefill_tbo_min_tokens);
        let mut best: Option<(NativeLaneRank, usize)> = None;
        for (idx, lane) in lives.iter().enumerate() {
            if lane.done {
                continue;
            }
            let Some((r, _)) = next_prefill_report(lane) else {
                continue;
            };
            let meta = graph_index.resolve(&r.graph);
            if meta.no_mtp != target_no_mtp {
                continue;
            }
            let Some(effective_tokens) = coexec_effective_tokens(lane, r, meta, tbo_min) else {
                continue;
            };
            if !packed_prefill::lane_report_packable_fields(lane, r) {
                continue;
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
            let lane_wait = ctx.lane_wait(lane.lane_uid);
            let rank = native_prefill_lane_rank(
                lane_in_progress(lane),
                lane_wait,
                lane.active_shared_head_pioneer().is_some(),
                lane_remaining_tokens(lane, r),
                lane.lane_uid,
                idx,
                ctx.continuous,
            );
            if best.is_none_or(|(cur, _)| rank > cur) {
                best = Some((rank, idx));
            }
        }
        best.map(|(_, idx)| idx)
    }

    fn legacy_select_cp_oracle(
        serving: &Serving,
        lives: &[Live],
        graph: &str,
        cp_max: usize,
        refused_upcast: &BTreeSet<String>,
        ctx: PrefillSelectContext<'_>,
    ) -> Option<usize> {
        let (cp_group, target_cap) = crate::prefill_policy::cp_prefill_spec(graph)?;
        let target_no_mtp = graph.ends_with("-no-mtp");
        let graph_index = serving.dp_ep_graph_index();
        let enforce_bucket_parity = match cp_group {
            4 => graph_index.has_wide_cp4_prefills(),
            2 => graph_index.has_wide_cp2_prefills(),
            _ => false,
        };
        let mut best: Option<(NativeLaneRank, usize)> = None;
        for (idx, lane) in lives.iter().enumerate() {
            if lane.done {
                continue;
            }
            let Some((r, _)) = next_prefill_report(lane) else {
                continue;
            };
            if !packed_prefill::lane_report_packable_fields(lane, r) {
                continue;
            }
            let meta = graph_index.resolve(&r.graph);
            if !meta.is_collective
                || !meta.is_prefill_kind
                || meta.is_complete_prefill
                || meta.is_packed_or_piped
                || meta.no_mtp != target_no_mtp
            {
                continue;
            }
            let remaining = lane_remaining_tokens(lane, r);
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
            let lane_wait = ctx.lane_wait(lane.lane_uid);
            let rank = native_prefill_lane_rank(
                lane_in_progress(lane),
                lane_wait,
                lane.active_shared_head_pioneer().is_some(),
                remaining,
                lane.lane_uid,
                idx,
                ctx.continuous,
            );
            if best.is_none_or(|(cur, _)| rank > cur) {
                best = Some((rank, idx));
            }
        }
        best.map(|(_, idx)| idx)
    }

    #[test]
    fn fused_wave_prefill_offers_and_coexec_cp_selection_match_four_pass_oracle() {
        let world = dp4_world();
        let cfg = SimConfig {
            official_contract: true,
            ..Default::default()
        };
        let mut serving = sim_serving(&cfg, 0, &world);
        serving.begin_wave(1);
        serving.prefill_batch = PrefillBatch::Auto;
        serving.prefill_batches = c64_packed_graphs();
        let extra_graphs = [
            "prefill4096-no-mtp",
            "terminal_prefill4096-no-mtp",
            "coexec_prefill512",
            "coexec_prefill1024",
            "coexec_prefill2048",
            "coexec_prefill512-no-mtp",
            "coexec_prefill1024-no-mtp",
            "coexec_prefill2048-no-mtp",
            "cp4_prefill4096",
            "cp4_prefill8192",
            "cp4_prefill16384",
            "cp4_prefill4096-no-mtp",
            "cp4_prefill8192-no-mtp",
            "cp4_prefill16384-no-mtp",
            "cp2_prefill4096",
            "cp2_prefill8192",
            "cp2_prefill4096-no-mtp",
            "cp2_prefill8192-no-mtp",
        ];
        for name in extra_graphs {
            let kind = if name.starts_with("terminal_") {
                crate::contract_stage::kind::TERMINAL_PREFILL
            } else {
                crate::contract_stage::kind::PREFILL
            };
            serving
                .contracts
                .model
                .graphs
                .push(ember_core::GraphContract {
                    name: name.to_string(),
                    kind,
                    inputs: Vec::new(),
                    draft_cursor_lag: None,
                    pending_token: None,
                    state_rows_per_request: 1,
                });
        }

        let (_peer, conn) = pair();
        let mut rng = 0x517C_C1B7_2722_0A95u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let coexec_probe = [
            "coexec_prefill512",
            "coexec_prefill1024",
            "coexec_prefill2048",
            "coexec_prefill512-no-mtp",
            "coexec_prefill1024-no-mtp",
            "coexec_prefill2048-no-mtp",
        ];
        let cp_probe = [
            "cp4_prefill4096",
            "cp4_prefill8192",
            "cp4_prefill16384",
            "cp4_prefill4096-no-mtp",
            "cp4_prefill8192-no-mtp",
            "cp4_prefill16384-no-mtp",
            "cp2_prefill4096",
            "cp2_prefill8192",
            "cp2_prefill4096-no-mtp",
            "cp2_prefill8192-no-mtp",
        ];
        // Boundary remaining lengths specifically stress strict `target_cap < remaining`
        // and saturation-threshold unlocking across ascending/descending/random orders.
        let boundary_totals = [
            64usize, 512, 1024, 2048, 4096, 4097, 8192, 8193, 12_288, 16_384, 16_385, 24_576,
        ];

        for trial in 0..24usize {
            let n = 16 + (trial % 4) * 12;
            let epoch_step = 200u64 + trial as u64;
            let mut lanes = Vec::with_capacity(n);
            let mut first_seen_base = HashMap::new();
            for i in 0..n {
                let uid = 50_000 + (trial as u64) * 1000 + i as u64;
                let no_mtp = next_u64().is_multiple_of(3);
                let total = boundary_totals[(next_u64() as usize) % boundary_totals.len()];
                let mut chunks: Vec<(&str, usize, usize, bool)> = Vec::new();
                if next_u64().is_multiple_of(5) {
                    chunks.push(("restore1", 0, 0, false));
                }
                if total <= 128 && !no_mtp && next_u64().is_multiple_of(2) {
                    chunks.push(("prefill128", 0, 64, true));
                } else {
                    let mut cursor = 0usize;
                    while cursor < total {
                        let rem = total - cursor;
                        let step = if rem <= 2048 {
                            rem
                        } else {
                            rem.min(match next_u64() % 3 {
                                0 => 1024,
                                1 => 2048,
                                _ => 4096,
                            })
                        };
                        let last = cursor + step == total;
                        let g = if last {
                            if no_mtp {
                                "terminal_prefill4096-no-mtp"
                            } else if step <= 256 {
                                "terminal_prefill256"
                            } else if step <= 2048 {
                                "terminal_prefill2048"
                            } else {
                                "terminal_prefill4096"
                            }
                        } else if no_mtp {
                            "prefill4096-no-mtp"
                        } else if step <= 1024 {
                            "prefill1024"
                        } else if step <= 2048 {
                            "prefill2048"
                        } else {
                            "prefill4096"
                        };
                        chunks.push((g, cursor, cursor + step, last));
                        cursor += step;
                    }
                }
                let next_idx = if chunks.len() > 1 && next_u64().is_multiple_of(3) {
                    1 + ((next_u64() as usize) % (chunks.len() - 1))
                } else {
                    0
                };
                let mut lane = mk_multi_chunk_lane(&conn, uid, i as i64, &chunks, next_idx);
                if next_u64().is_multiple_of(11) {
                    lane.done = true;
                }
                if next_u64().is_multiple_of(8) {
                    lane.had_images = true;
                }
                if next_u64().is_multiple_of(7) {
                    lane.shared_head_pioneer = Some(crate::serve::lanes::SharedHeadKey {
                        boundary: 64,
                        digest: uid,
                        arm: crate::serve::StateArm::Speculative,
                        reasoning_expected: false,
                    });
                }
                if next_u64() % 4 != 0 {
                    let age = next_u64() % (u64::from(DP_EP_PREFILL_STARVE_STEPS) * 2 + 5);
                    first_seen_base.insert(uid, epoch_step.saturating_sub(age));
                }
                lanes.push(lane);
            }

            let mut refused_upcasts = BTreeSet::new();
            if trial % 3 == 0 {
                refused_upcasts.insert("coexec_prefill512".to_string());
                refused_upcasts.insert("cp4_prefill16384".to_string());
            }
            if trial % 4 == 1 {
                refused_upcasts.insert("cp2_prefill8192-no-mtp".to_string());
                refused_upcasts.insert("terminal_prefill2048".to_string());
            }
            let refused_packed = BTreeSet::new();

            for continuous in [false, true] {
                for hetero_cap in [0usize, 8192usize] {
                    let mut seen_fast = first_seen_base.clone();
                    let mut seen_ref = first_seen_base.clone();
                    let mut rep_fast = DpEpRankStepReport::default();
                    let mut rep_ref = DpEpRankStepReport::default();
                    for rep in [&mut rep_fast, &mut rep_ref] {
                        rep.ep_coexec_prefill_max_tokens = 2048;
                        rep.cp_prefill_max_tokens = if trial % 5 == 0 { 8192 } else { 16_384 };
                        rep.cp_group_sizes_mask = match trial % 3 {
                            0 => ember_core::CP_GROUP_BIT_4 | ember_core::CP_GROUP_BIT_2,
                            1 => ember_core::CP_GROUP_BIT_4,
                            _ => ember_core::CP_GROUP_BIT_2,
                        };
                    }
                    let _ = serving.dp_ep_prefill_offers(
                        &lanes,
                        &refused_packed,
                        &refused_upcasts,
                        continuous,
                        hetero_cap,
                        &mut seen_fast,
                        epoch_step,
                        &mut rep_fast,
                    );
                    legacy_four_pass_offers_oracle(
                        &serving,
                        &lanes,
                        &refused_packed,
                        &refused_upcasts,
                        continuous,
                        hetero_cap,
                        &mut seen_ref,
                        epoch_step,
                        &mut rep_ref,
                    );

                    assert_eq!(
                        rep_fast.prefill_candidates, rep_ref.prefill_candidates,
                        "trial={trial} cont={continuous} hetero={hetero_cap} single candidates"
                    );
                    assert_eq!(
                        rep_fast.prefill_candidate_waits, rep_ref.prefill_candidate_waits,
                        "trial={trial} cont={continuous} hetero={hetero_cap} single waits"
                    );
                    assert_eq!(
                        rep_fast.coexec_prefill_candidates, rep_ref.coexec_prefill_candidates,
                        "trial={trial} cont={continuous} hetero={hetero_cap} coexec candidates"
                    );
                    assert_eq!(
                        rep_fast.coexec_prefill_candidate_waits,
                        rep_ref.coexec_prefill_candidate_waits,
                        "trial={trial} cont={continuous} hetero={hetero_cap} coexec waits"
                    );
                    assert_eq!(
                        rep_fast.coexec_prefill_candidate_kv_contexts,
                        rep_ref.coexec_prefill_candidate_kv_contexts,
                        "trial={trial} cont={continuous} hetero={hetero_cap} coexec kv_contexts"
                    );
                    assert_eq!(
                        rep_fast.cp4_prefill_candidates, rep_ref.cp4_prefill_candidates,
                        "trial={trial} cont={continuous} hetero={hetero_cap} cp4 candidates"
                    );
                    assert_eq!(
                        rep_fast.cp2_prefill_candidates, rep_ref.cp2_prefill_candidates,
                        "trial={trial} cont={continuous} hetero={hetero_cap} cp2 candidates"
                    );
                    assert_eq!(
                        rep_fast.packed_owner_native, rep_ref.packed_owner_native,
                        "trial={trial} cont={continuous} hetero={hetero_cap} packed_owner_native"
                    );
                    assert_eq!(
                        rep_fast.packed_prefill_max_wait, rep_ref.packed_prefill_max_wait,
                        "trial={trial} cont={continuous} hetero={hetero_cap} packed_max_wait"
                    );
                    assert_eq!(
                        seen_fast, seen_ref,
                        "trial={trial} cont={continuous} hetero={hetero_cap} prefill_first_seen"
                    );

                    let ctx = if continuous {
                        PrefillSelectContext::continuous_with(&seen_fast, epoch_step)
                    } else {
                        PrefillSelectContext::closed()
                    };
                    for &g in &coexec_probe {
                        assert_eq!(
                            serving.select_best_coexec_prefill_lane(
                                &lanes,
                                g,
                                &refused_upcasts,
                                ctx
                            ),
                            legacy_select_coexec_oracle(&serving, &lanes, g, &refused_upcasts, ctx),
                            "trial={trial} cont={continuous} coexec select {g}"
                        );
                    }
                    let cp_max = rep_fast.cp_prefill_max_tokens;
                    for &g in &cp_probe {
                        assert_eq!(
                            serving.select_best_cp_prefill_lane(
                                &lanes,
                                g,
                                cp_max,
                                &refused_upcasts,
                                ctx
                            ),
                            legacy_select_cp_oracle(
                                &serving,
                                &lanes,
                                g,
                                cp_max,
                                &refused_upcasts,
                                ctx
                            ),
                            "trial={trial} cont={continuous} cp select {g}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "CPU release microbenchmark comparing fused single-pass vs legacy 4-pass dp_ep_prefill_offers and coexec/CP selection"]
    fn bench_fused_dp_ep_prefill_offers_coexec_cp_vs_four_pass() {
        use std::hint::black_box;
        use std::time::Instant;

        let world = dp4_world();
        let cfg = SimConfig {
            official_contract: true,
            ..Default::default()
        };
        let mut serving = sim_serving(&cfg, 0, &world);
        serving.begin_wave(1);
        for name in [
            "coexec_prefill512",
            "coexec_prefill1024",
            "coexec_prefill2048",
            "cp4_prefill4096",
            "cp4_prefill8192",
            "cp4_prefill16384",
            "cp2_prefill4096",
            "cp2_prefill8192",
        ] {
            serving
                .contracts
                .model
                .graphs
                .push(ember_core::GraphContract {
                    name: name.to_string(),
                    kind: crate::contract_stage::kind::PREFILL,
                    inputs: Vec::new(),
                    draft_cursor_lag: None,
                    pending_token: None,
                    state_rows_per_request: 1,
                });
        }
        let (_peer, conn) = pair();
        let refused = BTreeSet::new();

        // 16-rung 32k prompt matching DeepSeek-V4.1 Export #1 long-context multi-chunk prefill.
        let long_chunks: Vec<(&str, usize, usize, bool)> = (0..16)
            .map(|c| {
                let g = if c == 15 {
                    "terminal_prefill2048"
                } else {
                    "prefill2048"
                };
                (g, c * 2048, (c + 1) * 2048, c == 15)
            })
            .collect();

        for &(label, n_lanes, iters) in &[
            ("C256_R64", 64usize, 4_000usize),
            ("C1024_R256", 256usize, 1_500usize),
            ("C2048_R512", 512usize, 800usize),
        ] {
            let mut lanes = Vec::with_capacity(n_lanes);
            let mut steady_seen = HashMap::with_capacity(n_lanes);
            for i in 0..n_lanes {
                let uid = 20_000 + i as u64;
                // Lane 0 is in-progress at rung 12/16; remaining lanes are queued multi-chunk prompts.
                let next_idx = if i == 0 { 12 } else { 0 };
                let lane = mk_multi_chunk_lane(&conn, uid, i as i64, &long_chunks, next_idx);
                steady_seen.insert(uid, 100 - (i as u64 % 5));
                lanes.push(lane);
            }

            let mut rep_fast = DpEpRankStepReport::default();
            rep_fast.ep_coexec_prefill_max_tokens = 2048;
            rep_fast.cp_prefill_max_tokens = 16_384;
            rep_fast.cp_group_sizes_mask = ember_core::CP_GROUP_BIT_4 | ember_core::CP_GROUP_BIT_2;
            let mut rep_ref = rep_fast.clone();
            let mut seen_a = steady_seen.clone();
            let mut seen_b = steady_seen.clone();
            let _ = serving.dp_ep_prefill_offers(
                &lanes,
                &refused,
                &refused,
                true,
                8192,
                &mut seen_a,
                105,
                &mut rep_fast,
            );
            legacy_four_pass_offers_oracle(
                &serving,
                &lanes,
                &refused,
                &refused,
                true,
                8192,
                &mut seen_b,
                105,
                &mut rep_ref,
            );
            assert_eq!(rep_fast.prefill_candidates, rep_ref.prefill_candidates);
            assert_eq!(
                rep_fast.coexec_prefill_candidates,
                rep_ref.coexec_prefill_candidates
            );
            assert_eq!(
                rep_fast.cp4_prefill_candidates,
                rep_ref.cp4_prefill_candidates
            );
            assert_eq!(
                rep_fast.cp2_prefill_candidates,
                rep_ref.cp2_prefill_candidates
            );
            assert_eq!(seen_a, seen_b);

            let mut chk_old = 0u64;
            let t_old = Instant::now();
            for _ in 0..iters {
                let mut rep = DpEpRankStepReport::default();
                rep.ep_coexec_prefill_max_tokens = 2048;
                rep.cp_prefill_max_tokens = 16_384;
                rep.cp_group_sizes_mask = ember_core::CP_GROUP_BIT_4 | ember_core::CP_GROUP_BIT_2;
                legacy_four_pass_offers_oracle(
                    &serving,
                    black_box(&lanes),
                    &refused,
                    &refused,
                    true,
                    8192,
                    &mut seen_b,
                    105,
                    &mut rep,
                );
                let ctx = PrefillSelectContext::continuous_with(&seen_b, 105);
                let c_idx = legacy_select_coexec_oracle(
                    &serving,
                    black_box(&lanes),
                    "coexec_prefill2048",
                    &refused,
                    ctx,
                );
                let p_idx = legacy_select_cp_oracle(
                    &serving,
                    black_box(&lanes),
                    "cp4_prefill16384",
                    16_384,
                    &refused,
                    ctx,
                );
                chk_old = chk_old
                    .wrapping_add(rep.prefill_candidates.len() as u64)
                    .wrapping_add(rep.coexec_prefill_candidates.len() as u64)
                    .wrapping_add(rep.cp4_prefill_candidates.len() as u64)
                    .wrapping_add(rep.cp2_prefill_candidates.len() as u64)
                    .wrapping_add(c_idx.unwrap_or(999) as u64)
                    .wrapping_add(p_idx.unwrap_or(999) as u64);
            }
            let old_us = t_old.elapsed().as_secs_f64() * 1e6 / iters as f64;

            let mut chk_new = 0u64;
            let t_new = Instant::now();
            for _ in 0..iters {
                let mut rep = DpEpRankStepReport::default();
                rep.ep_coexec_prefill_max_tokens = 2048;
                rep.cp_prefill_max_tokens = 16_384;
                rep.cp_group_sizes_mask = ember_core::CP_GROUP_BIT_4 | ember_core::CP_GROUP_BIT_2;
                let _ = serving.dp_ep_prefill_offers(
                    black_box(&lanes),
                    &refused,
                    &refused,
                    true,
                    8192,
                    &mut seen_a,
                    105,
                    &mut rep,
                );
                let ctx = PrefillSelectContext::continuous_with(&seen_a, 105);
                let c_idx = serving.select_best_coexec_prefill_lane(
                    black_box(&lanes),
                    "coexec_prefill2048",
                    &refused,
                    ctx,
                );
                let p_idx = serving.select_best_cp_prefill_lane(
                    black_box(&lanes),
                    "cp4_prefill16384",
                    16_384,
                    &refused,
                    ctx,
                );
                chk_new = chk_new
                    .wrapping_add(rep.prefill_candidates.len() as u64)
                    .wrapping_add(rep.coexec_prefill_candidates.len() as u64)
                    .wrapping_add(rep.cp4_prefill_candidates.len() as u64)
                    .wrapping_add(rep.cp2_prefill_candidates.len() as u64)
                    .wrapping_add(c_idx.unwrap_or(999) as u64)
                    .wrapping_add(p_idx.unwrap_or(999) as u64);
            }
            let new_us = t_new.elapsed().as_secs_f64() * 1e6 / iters as f64;
            assert_eq!(chk_old, chk_new);
            println!(
                "BENCH_FUSED_OFFERS_{label} old_4pass_us={old_us:.2} new_fused_us={new_us:.2} speedup={:.2}x chk={chk_new}",
                old_us / new_us
            );
        }
    }
}
