//! Continuous DP4-EP4 lockstep prefill election, coalescing, and
//! prefill-vs-decode interleaving helpers (`#998`).
//!
//! On homogeneous DP-EP worlds (`ep_hetero_recv_tokens == 0`), every MoE layer
//! synchronizes all `W` ranks through `PCIeEpAllToAll`, so a prefill collective
//! launched when only one owner has a ready returning turn stalls all `W - 1`
//! sibling GPUs as zero-live participants while pausing every active decode
//! lane across the fleet.
//!
//! Three deterministic, lockstep-safe rules govern continuous DP-EP epochs.
//! Closed waves are unaffected.
//! 1. **Homogeneous fleet-wide rate-optimal prefill election**: compare packed and
//!    single rates across classes. At equal rates prefer packed graphs
//!    (trigger or piggyback with `>= 2` active ranks) over single-lane rungs.
//!    Packed graphs execute homogeneously even with a heterogeneous receive budget.
//!    Maximize `total_fleet_live_tokens / modeled_step_tenths_ms` for continuous
//!    packed election; single-lane rate election requires a homogeneous world.
//!    On homogeneous worlds, a ready owner at [`DP_EP_PREFILL_BYPASS_CAP`] can
//!    force single-lane election if no eligible packed graph can serve it.
//! 2. **Bounded DP-EP prefill coalescing**: when fleet decode occupancy is at
//!    least [`DP_EP_COALESCE_MIN_DECODE_LANES`] (zero delay at C1/C4/C8), hold
//!    a low-occupancy prefill (`active_ranks < min_coalesce_ranks`) for decode
//!    rounds for returning turns, at most [`DP_EP_COALESCE_MAX_DECODE_ROUNDS`]
//!    (and [`DP_EP_COALESCE_SINGLE_OWNER_DECODE_ROUNDS`] while only one owner
//!    is ready), including `HeteroMain` waves whose sibling riders would be
//!    downgraded from multi-token speculation (`spec_width > 1` or split
//!    verification) to width-1 `SpecWidthOne`. Full-rate `Decode` and
//!    un-downgraded width-1 riders are never deferred.
//!    If every owner already offers prefill, advance the elected graph instead.
//! 3. **Occupancy-sensitive prefill-vs-decode interleaving**: while decode-ready
//!    lanes exist, a single active prefill rank (`active_ranks == 1`), a
//!    heavyweight (`capacity >= DP_EP_HEAVY_ENCODER_MIN_CAPACITY`)
//!    non-completing `EncoderOnly` prefill-only wave at high decode occupancy
//!    (`total_decode >= DP_EP_COALESCE_MIN_DECODE_LANES`, C16+), or a KV-tight
//!    non-completing `EncoderOnly` wave yields after one consecutive prefill
//!    collective (preventing back-to-back ~100-250 ms `prefill2048`/`prefill4096`
//!    waves from freezing active decode); completing `FullMainOnly` /
//!    `PackedPrefill`, lightweight (`<= 1024`) encoder chunks, and light-load
//!    (`total_decode < 8`) waves interleave one decode round after
//!    [`DP_EP_MAX_PREFILL_STREAK`] consecutive prefill collectives.
//!    With a heterogeneous receive budget, apply this streak cap only to actual
//!    prefill-only steps (`hetero_prefill_only_owners()`), matching
//!    `next_prefill_streak()`; lane-gated coalescing (`total_decode >= 8`)
//!    additionally holds `SpecWidthOne`-downgraded waves.

use crate::prefill_batch::modeled_base_tenths_ms;
use crate::rank_group::{DpEpRankAction, DpEpRankStepReport, DpEpStepDecision, DpEpStepKind};

/// Maximum decode rounds a continuous DP-EP epoch holds a low-occupancy prefill
/// (`active_ranks < min_coalesce_ranks`) to coalesce sibling owners' returning
/// turns into one collective once two owners are ready.
pub(crate) const DP_EP_COALESCE_MAX_DECODE_ROUNDS: usize = 2;

/// Decode rounds a **lone** ready owner may be held for coalescing once fleet
/// decode occupancy reaches [`DP_EP_COALESCE_MIN_DECODE_LANES`] (`>= 8`).
///
/// Kept as an independent knob from [`DP_EP_COALESCE_MAX_DECODE_ROUNDS`] and
/// aligned at `2` globally for both `ZeroLive` and downgraded `SpecWidthOne`
/// siblings: at C16+, holding a lone returning turn for up to two decode rounds
/// trades a bounded single-turn TTFT increase for higher multi-owner prefill
/// coalescing and far fewer W8->W1 (`SpecWidthOne`) sibling downgrades while
/// keeping TTFT p95 flat and lowering E2E p50.
pub(crate) const DP_EP_COALESCE_SINGLE_OWNER_DECODE_ROUNDS: usize = 2;

/// Decode rounds a low-occupancy prefill may wait before it must run.
fn coalesce_wait_rounds(active_owners: usize) -> usize {
    if active_owners <= 1 {
        DP_EP_COALESCE_SINGLE_OWNER_DECODE_ROUNDS
    } else {
        DP_EP_COALESCE_MAX_DECODE_ROUNDS
    }
}

/// Minimum fleet-wide decode-ready (`spec_lanes + decode_lanes`) lanes before
/// coalescing holds a low-occupancy prefill. Keeps light traffic (C1–C8) at
/// zero coalescing delay while activating from C16 upward.
pub(crate) const DP_EP_COALESCE_MIN_DECODE_LANES: usize = 8;

/// Maximum consecutive prefill-only steps in a continuous DP-EP epoch while
/// decode-ready lanes exist before interleaving one decode round. This is
/// the multi-owner cap; a single active prefill rank instead yields after one.
pub(crate) const DP_EP_MAX_PREFILL_STREAK: usize = 2;

/// Dual threshold (`2048` tokens) governing single-step decode interleaving for
/// non-completing `EncoderOnly` prefill-only waves (`prefill2048`/`prefill4096`
/// or wide non-terminal `packed_prefill*`) once fleet decode occupancy reaches
/// [`DP_EP_COALESCE_MIN_DECODE_LANES`].
///
/// Serves both roles in `single_step_encoder_streak`:
/// 1. Minimum per-rank encoder graph capacity (`elected_prefill_capacity >= 2048`).
/// 2. Minimum fleet-wide summed live tokens across participating ranks
///    (`elected_prefill_live_tokens >= 2048`) so sparsely filled wide packed
///    waves keep [`DP_EP_MAX_PREFILL_STREAK`] (`2`) instead of paying
///    unnecessary decode interleaves.
///
/// Smaller `<= 1024` encoder chunks (`~15-30 ms`) keep
/// [`DP_EP_MAX_PREFILL_STREAK`] (`2`), while heavyweight `>= 2048` encoder
/// chunks (`~100-250 ms`) interleave decode after every wave so back-to-back
/// non-overlapping prefill waves cannot freeze active decoders for ~400-500 ms.
pub(crate) const DP_EP_HEAVY_ENCODER_MIN_CAPACITY: usize = 2048;

/// Bounded decode-drain defer rounds for non-completing `EncoderOnly`
/// prefill-only waves (both single-lane `prefill*` and non-terminal
/// `packed_prefill*`) when any rank holding both ready prefill and runnable
/// local decode lanes has crossed the `90%` GPU KV occupancy watermark.
pub(crate) const DP_EP_KV_WATERMARK_DEFER_ROUNDS: usize = 3;

/// Maximum consecutive prefill collectives a rank with ready prefill may be
/// bypassed by higher-rate sibling graphs before rate-optimal election restricts
/// candidates to those serving at least one bypassed rank.
pub(crate) const DP_EP_PREFILL_BYPASS_CAP: usize = 2;

/// Wait count (in executed epoch prefill collectives since the first matching
/// native lane became prefill-ready) after which a single-lane prefill
/// candidate enters bounded-cadence starvation rescue across classes
/// (`FullMainOnly`, `EncoderOnly`, and `PackedPrefill`) and capacities.
pub(crate) const DP_EP_PREFILL_STARVE_STEPS: u32 = 32;

/// Period (in epoch prefill collectives) for bounded-cadence starvation rescue
/// while both starved (`wait >= DP_EP_PREFILL_STARVE_STEPS`) and unstarved
/// fast (`PackedPrefill` / `FullMainOnly`) work exist: 2 of every 3 prefill
/// waves (`step % 3 != 2`, 66.7%) rescue the oldest starved candidate across
/// all classes, while 1 of every 3 waves (`step % 3 == 2`, 33.3%) keeps a fast
/// lane open so fresh short turns avoid FIFO convoy stalls.
pub(crate) const DP_EP_PREFILL_RESCUE_PERIOD: u64 = 3;

/// Period (in epoch prefill collectives) governing bounded cold-storm
/// `Interactive` prefill jump-ahead over starved non-interactive work (`8:1`
/// interactive:rescue, matching `DP_EP_DEFERRED_INTERACTIVE_BURST_CAP = 8`).
///
/// The 1-in-9 rescue slot is placed at [`DP_EP_INTERACTIVE_PREFILL_RESCUE_SLOT`]
/// (`7 mod 9`, which satisfies `(9k + 7) % 3 == 1 != 2`) so it **never**
/// collides with [`DP_EP_PREFILL_RESCUE_PERIOD`]'s `2 mod 3` fast slot:
/// - On `8` of every `9` prefill collectives (`epoch_step % 9 != 7`), ready
///   `Interactive` prefills preempt starved `Normal`/`Background` prefills
///   across fleet election, heterogeneous rank assignment, packed cohort
///   formation, and rank-local lane selection for immediate cold-storm TTFT.
/// - On the `9`th collective (`epoch_step % 9 == 7`), starved non-interactive
///   rescue takes precedence whenever any non-interactive candidate is starved,
///   guaranteeing bounded forward progress under sustained `Interactive` floods.
pub(crate) const DP_EP_INTERACTIVE_PREFILL_JUMP_PERIOD: u64 = 9;
pub(crate) const DP_EP_INTERACTIVE_PREFILL_RESCUE_SLOT: u64 = 7;

#[inline]
pub(crate) const fn interactive_prefill_jump_ahead_slot(prefill_epoch_step: u64) -> bool {
    (prefill_epoch_step % DP_EP_INTERACTIVE_PREFILL_JUMP_PERIOD)
        != DP_EP_INTERACTIVE_PREFILL_RESCUE_SLOT
}

#[inline]
pub(crate) fn interactive_prefill_jump_ahead_active(reports: &[DpEpRankStepReport]) -> bool {
    let epoch_step = reports
        .iter()
        .map(|r| r.prefill_epoch_step)
        .max()
        .unwrap_or(0);
    interactive_prefill_jump_ahead_slot(epoch_step)
}

#[inline]
pub(crate) fn candidate_is_interactive(r: &DpEpRankStepReport, idx: usize) -> bool {
    idx < 64 && (r.prefill_candidate_interactive_mask & (1u64 << idx)) != 0
}

#[inline]
pub(crate) fn coexec_candidate_is_interactive(r: &DpEpRankStepReport, idx: usize) -> bool {
    idx < 64 && (r.coexec_prefill_candidate_interactive_mask & (1u64 << idx)) != 0
}

#[inline]
pub(crate) fn packed_trigger_is_interactive(r: &DpEpRankStepReport) -> bool {
    r.packed_prefill.is_some() && (r.packed_prefill_interactive_mask & 1u64) != 0
}

#[inline]
pub(crate) fn packed_candidate_is_interactive(r: &DpEpRankStepReport, idx: usize) -> bool {
    idx < 63 && (r.packed_prefill_interactive_mask & (1u64 << (idx + 1))) != 0
}

#[inline]
pub(crate) fn packed_graph_is_interactive(r: &DpEpRankStepReport, graph: &str) -> bool {
    if r.packed_prefill.as_ref().is_some_and(|p| p.graph == graph)
        && packed_trigger_is_interactive(r)
    {
        return true;
    }
    r.packed_prefill_candidates
        .iter()
        .enumerate()
        .any(|(i, c)| c.graph == graph && packed_candidate_is_interactive(r, i))
}

fn any_native_interactive_single(reports: &[DpEpRankStepReport]) -> bool {
    reports.iter().any(|r| {
        r.prefill_candidate_interactive_mask != 0
            && r.prefill_candidates
                .iter()
                .enumerate()
                .any(|(i, c)| c.native && candidate_is_interactive(r, i))
    })
}

fn any_electable_interactive_packed(reports: &[DpEpRankStepReport]) -> bool {
    reports.iter().any(|r| {
        if r.packed_prefill_interactive_mask == 0 {
            return false;
        }
        if packed_trigger_is_interactive(r) {
            return true;
        }
        r.packed_prefill_candidates
            .iter()
            .enumerate()
            .any(|(i, c)| {
                packed_candidate_is_interactive(r, i)
                    && (reports.iter().any(|other| {
                        other
                            .packed_prefill
                            .as_ref()
                            .is_some_and(|p| p.graph == c.graph)
                    }) || reports
                        .iter()
                        .filter(|other| packed_rank_tokens(other, &c.graph) > 0)
                        .count()
                        >= 2)
            })
    })
}

/// Compact [`DpEpRankStepReport::qos_flags`] bitmask constants governing
/// single-box interactive QoS scheduling (`0` = all `Normal`, bit-identical
/// legacy scheduling):
/// - [`DP_EP_QOS_INTERACTIVE_PREFILL`]: rank owns at least one ready
///   `Interactive` prefill lane (bypasses low-occupancy coalescing and
///   KV-watermark deferral for immediate TTFT).
/// - [`DP_EP_QOS_INTERACTIVE_DECODE`]: rank owns at least one active
///   `Interactive` decode/speculative lane (tightens non-interactive prefill
///   streaks to `1` across both prefill-only and mixed-rank waves).
/// - [`DP_EP_QOS_BACKGROUND_ONLY_PREFILL`]: all ready prefill lanes on this
///   rank are `Background` (yields after `1` wave whenever active decoders exist).
pub(crate) const DP_EP_QOS_INTERACTIVE_PREFILL: u8 = 1 << 0;
pub(crate) const DP_EP_QOS_INTERACTIVE_DECODE: u8 = 1 << 1;
pub(crate) const DP_EP_QOS_BACKGROUND_ONLY_PREFILL: u8 = 1 << 2;

#[cfg(test)]
mod qos_tests;

#[inline]
pub(crate) fn any_interactive_prefill(reports: &[DpEpRankStepReport]) -> bool {
    reports
        .iter()
        .any(|r| (r.qos_flags & DP_EP_QOS_INTERACTIVE_PREFILL) != 0)
}

#[inline]
pub(crate) fn any_interactive_decode(reports: &[DpEpRankStepReport]) -> bool {
    reports
        .iter()
        .any(|r| (r.qos_flags & DP_EP_QOS_INTERACTIVE_DECODE) != 0)
}

#[inline]
pub(crate) fn all_ready_prefill_background_only(reports: &[DpEpRankStepReport]) -> bool {
    let mut saw_ready = false;
    for r in reports {
        if rank_has_ready_prefill(r) {
            saw_ready = true;
            if (r.qos_flags & DP_EP_QOS_BACKGROUND_ONLY_PREFILL) == 0 {
                return false;
            }
        }
    }
    saw_ready
}

/// Elected homogeneous prefill step before optional continuous deferral.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ElectedDpEpPrefill {
    Packed {
        graph: String,
        local_live_tokens: Vec<usize>,
    },
    Single {
        graph: String,
        capacity: usize,
        complete: bool,
        local_live_tokens: Vec<usize>,
    },
}

impl ElectedDpEpPrefill {
    fn graph_name(&self) -> &str {
        match self {
            Self::Packed { graph, .. } | Self::Single { graph, .. } => graph.as_str(),
        }
    }

    fn local_live_tokens(&self) -> &[usize] {
        match self {
            Self::Packed {
                local_live_tokens, ..
            }
            | Self::Single {
                local_live_tokens, ..
            } => local_live_tokens,
        }
    }

    pub(crate) fn active_ranks(&self) -> usize {
        self.local_live_tokens().iter().filter(|&&t| t > 0).count()
    }

    pub(crate) fn is_non_completing_encoder(&self) -> bool {
        match self {
            Self::Single { complete, .. } => !*complete,
            Self::Packed { graph, .. } => !crate::prefill_policy::is_terminal_prefill(graph),
        }
    }
}

fn rank_has_ready_prefill(r: &DpEpRankStepReport) -> bool {
    r.packed_prefill.is_some()
        || !r.packed_prefill_candidates.is_empty()
        || r.prefill_candidates.iter().any(|c| c.native)
}

fn min_coalesce_ranks(world: usize) -> usize {
    world.saturating_sub(1).max(2).min(world)
}

#[inline]
pub(crate) fn candidate_wait(r: &DpEpRankStepReport, idx: usize) -> u32 {
    r.prefill_candidate_waits.get(idx).copied().unwrap_or(0)
}

fn max_starved_single_wait(reports: &[DpEpRankStepReport]) -> Option<u32> {
    reports
        .iter()
        .flat_map(|r| {
            r.prefill_candidates
                .iter()
                .enumerate()
                .filter(|(_, c)| c.native)
                .map(|(i, _)| candidate_wait(r, i))
        })
        .filter(|&w| w >= DP_EP_PREFILL_STARVE_STEPS)
        .max()
}

fn has_unstarved_fast_prefill(reports: &[DpEpRankStepReport]) -> bool {
    reports.iter().any(|r| {
        (r.packed_prefill.is_some() && r.packed_prefill_max_wait < DP_EP_PREFILL_STARVE_STEPS)
            || r.prefill_candidates.iter().enumerate().any(|(i, c)| {
                c.native && c.complete && candidate_wait(r, i) < DP_EP_PREFILL_STARVE_STEPS
            })
    })
}

/// True when heterogeneous continuous prefill election should execute a
/// starvation-rescue wave on this epoch prefill step (`2:1` rescue:fast
/// cadence while both starved and unstarved fast work exist; unconditional
/// when only starved work remains).
pub(crate) fn hetero_prefill_rescue_active(reports: &[DpEpRankStepReport]) -> bool {
    if max_starved_single_wait(reports).is_none() {
        return false;
    }
    let epoch_step = reports
        .iter()
        .map(|r| r.prefill_epoch_step)
        .max()
        .unwrap_or(0);
    let fast_slot = (epoch_step % DP_EP_PREFILL_RESCUE_PERIOD) == (DP_EP_PREFILL_RESCUE_PERIOD - 1);
    !fast_slot || !has_unstarved_fast_prefill(reports)
}

/// Capacity ordering for heterogeneous continuous single-lane prefill:
/// - Under active decode, prompt-completing `FullMainOnly` graphs (`complete`)
///   order shortest-completing-first (`256 -> 512 -> 1024 -> 2048`) to ramp
///   active decode occupancy and eliminate small-bucket starvation.
/// - `EncoderOnly` intermediate chunks (`!complete`) and cold boot with no
///   runnable decode order widest-first (`4096 -> 2048 -> ...`) for peak
///   prefill throughput.
#[inline]
pub(crate) fn hetero_capacity_order(capacity: usize, complete: bool, decode_active: bool) -> usize {
    if decode_active && complete {
        usize::MAX - capacity
    } else {
        capacity
    }
}

/// Rank-level prefill-wave bypass starvation (`prefill_bypassed >= cap`).
///
/// Used to release low-occupancy coalescing immediately once a rank has
/// already lost sibling prefill collectives. Does **not** trigger on
/// per-candidate `prefill_candidate_waits >= DP_EP_PREFILL_STARVE_STEPS` so
/// multi-chunk cold `EncoderOnly` sessions still coalesce for up to
/// [`coalesce_wait_rounds`] decode rounds across sibling GPUs instead of
/// launching 1-rank `ZeroLive` waves on every remaining chunk.
fn any_rank_prefill_bypassed(reports: &[DpEpRankStepReport]) -> bool {
    reports
        .iter()
        .any(|r| rank_has_ready_prefill(r) && r.prefill_bypassed >= DP_EP_PREFILL_BYPASS_CAP)
}

fn any_rank_bypass_starved(reports: &[DpEpRankStepReport]) -> bool {
    any_rank_prefill_bypassed(reports)
        || reports.iter().any(|r| {
            r.prefill_candidates
                .iter()
                .enumerate()
                .any(|(i, c)| c.native && candidate_wait(r, i) >= DP_EP_PREFILL_STARVE_STEPS)
        })
}

pub(crate) fn has_runnable_decode(reports: &[DpEpRankStepReport]) -> bool {
    reports.iter().any(|r| {
        (r.spec_lanes > 0 && r.spec_graph.is_some())
            || (r.decode_lanes > 0 && r.decode_graph.is_some())
    })
}

/// Compare two exact rational rates `a_toks / a_cost` vs `b_toks / b_cost`
/// using integer cross-multiplication so election is bit-deterministic across
/// every platform.
pub(crate) fn cmp_rate(
    a_toks: usize,
    a_cost: u64,
    b_toks: usize,
    b_cost: u64,
) -> std::cmp::Ordering {
    let lhs = u128::from(a_toks as u64) * u128::from(b_cost.max(1));
    let rhs = u128::from(b_toks as u64) * u128::from(a_cost.max(1));
    lhs.cmp(&rhs)
}

/// Elect the best packed or single-lane prefill candidate across all `W` ranks.
///
/// Fast-paths with zero heap allocations when no rank offers prefill work (the
/// common pure-decode round).
pub(crate) fn elect_dp_ep_prefill(
    reports: &[DpEpRankStepReport],
    hetero_cap: usize,
) -> Option<ElectedDpEpPrefill> {
    let continuous = || reports.iter().any(|r| r.continuous);
    if reports.iter().any(|r| r.packed_prefill.is_some()) {
        // Packed steps run one graph across the fleet even on hetero packages,
        // unless a ready `Interactive` single-lane prefill preempts
        // non-interactive packed work under bounded `8:1` jump-ahead or a
        // rescue wave is serving an older starved single-lane prefill.
        let continuous = continuous();
        let allow_interactive_jump = continuous && interactive_prefill_jump_ahead_active(reports);
        let packed_has_interactive = continuous && any_electable_interactive_packed(reports);
        let any_interactive_single = continuous && any_native_interactive_single(reports);
        let any_packed_starved = any_interactive_single
            && !packed_has_interactive
            && !allow_interactive_jump
            && reports.iter().any(|r| {
                (r.packed_prefill.is_some() || !r.packed_prefill_candidates.is_empty())
                    && (r.packed_prefill_max_wait >= DP_EP_PREFILL_STARVE_STEPS
                        || r.prefill_bypassed >= DP_EP_PREFILL_BYPASS_CAP)
            });
        let interactive_single_preempts_packed = continuous
            && any_interactive_single
            && !packed_has_interactive
            && (allow_interactive_jump || !any_packed_starved);
        let single_rescue_preempts_packed = continuous
            && hetero_cap > 0
            && hetero_prefill_rescue_active(reports)
            && !(allow_interactive_jump && packed_has_interactive)
            && max_starved_single_wait(reports).is_some_and(|single_wait| {
                let max_packed_wait = reports
                    .iter()
                    .filter(|r| {
                        r.packed_prefill.is_some() || !r.packed_prefill_candidates.is_empty()
                    })
                    .map(|r| r.packed_prefill_max_wait)
                    .max()
                    .unwrap_or(0);
                single_wait > max_packed_wait
            });
        if !interactive_single_preempts_packed && !single_rescue_preempts_packed {
            let packed = elect_packed_prefill(reports, continuous);
            // Both elections prioritize capped owners within their own class.
            // When a cap is in play, keep the existing precedence:
            // Compare classes only when a capped owner has a single-lane offer.
            if continuous
                && hetero_cap == 0
                && reports.iter().any(|r| {
                    // Nonnative upcasts may join a graph but cannot nominate it.
                    r.prefill_candidates.iter().any(|c| c.native)
                })
            {
                return Some(packed.elect_with_native_singles(reports));
            }
            return Some(packed.into_elected());
        }
    }
    if reports
        .iter()
        .any(|r| r.prefill_candidates.iter().any(|c| c.native))
    {
        return elect_single_prefill(reports, hetero_cap, continuous());
    }
    None
}

/// Update one rank's `prefill_waited` / `prefill_bypassed` counters after a
/// [`DpEpStepKind::HeteroMain`] step.
///
/// Mirrors the homogeneous `PackedPrefill | Prefill` and `Decode` counter rules:
/// - Ranks that executed a `Prefill` or `PackedPrefill` action (or held no
///   local prefill) reset both counters to `0`. A CP helper advances a
///   peer's prompt, so its own waiting prefill still earns bypass credit.
/// - Ranks that held a ready local prefill but ran `ZeroLive`, `SpecWidthOne`,
///   or `Decode` alongside sibling prefill(s) increment `prefill_bypassed` so
///   [`DP_EP_PREFILL_BYPASS_CAP`] prevents indefinite phase starvation.
/// - On a decode-only `HeteroMain` step (no rank ran prefill), waiting prefill
///   owners increment `prefill_waited` just like homogeneous `Decode`.
pub(crate) fn update_hetero_prefill_counters(
    decision: &DpEpStepDecision,
    rank: usize,
    has_local_prefill: bool,
    prefill_waited: &mut usize,
    prefill_bypassed: &mut usize,
) {
    let is_prefill = |action: &DpEpRankAction| {
        matches!(
            action,
            DpEpRankAction::Prefill(_) | DpEpRankAction::PackedPrefill(_)
        )
    };
    let advanced_local = decision.per_rank_actions.get(rank).is_some_and(is_prefill)
        && decision
            .cp_prefill
            .as_ref()
            .is_none_or(|cp| cp.per_rank_owner[rank] == Some(rank));
    if !has_local_prefill || advanced_local {
        *prefill_waited = 0;
        *prefill_bypassed = 0;
    } else if decision.per_rank_actions.iter().any(is_prefill) {
        *prefill_bypassed = prefill_bypassed.saturating_add(1);
    } else {
        *prefill_waited = prefill_waited.saturating_add(1);
    }
}

/// True when any rank holding both ready prefill and runnable local decode
/// lanes has crossed the `90%` GPU KV occupancy watermark (`kv_tight()`).
///
/// Requires local decode lanes on the tight rank itself because DP-EP ranks
/// hold independent KV pools: running decode on sibling ranks never releases
/// KV pages on a tight rank that has no local decoders.
fn any_kv_tight_with_local_decode(reports: &[DpEpRankStepReport]) -> bool {
    reports.iter().any(|r| {
        rank_has_ready_prefill(r)
            && r.kv_tight()
            && ((r.spec_lanes > 0 && r.spec_graph.is_some())
                || (r.decode_lanes > 0 && r.decode_graph.is_some()))
    })
}

#[inline]
fn total_decode_lanes(reports: &[DpEpRankStepReport]) -> usize {
    reports
        .iter()
        .map(|r| r.spec_lanes.saturating_add(r.decode_lanes))
        .sum()
}

/// Resolve the declared prefill capacity for `elected` from the fleet's step
/// reports, returning `None` only if an elected packed graph is absent from
/// every report (invariant violation in production).
fn try_elected_prefill_capacity(
    reports: &[DpEpRankStepReport],
    elected: &ElectedDpEpPrefill,
) -> Option<usize> {
    match elected {
        ElectedDpEpPrefill::Single { capacity, .. } => Some(*capacity),
        ElectedDpEpPrefill::Packed { graph, .. } => reports.iter().find_map(|r| {
            r.packed_prefill
                .as_ref()
                .filter(|p| p.graph == *graph)
                .map(|p| p.capacity as usize)
                .or_else(|| {
                    r.packed_prefill_candidates
                        .iter()
                        .find(|c| c.graph == *graph)
                        .map(|c| c.capacity)
                })
        }),
    }
}

/// Pure fallback resolution for [`elected_prefill_capacity`]: returns the
/// looked-up capacity or falls back conservatively to
/// [`DP_EP_HEAVY_ENCODER_MIN_CAPACITY`] when missing (the release path).
#[inline]
fn resolve_elected_prefill_capacity(looked_up: Option<usize>) -> usize {
    looked_up.unwrap_or(DP_EP_HEAVY_ENCODER_MIN_CAPACITY)
}

fn elected_prefill_capacity(reports: &[DpEpRankStepReport], elected: &ElectedDpEpPrefill) -> usize {
    let looked_up = try_elected_prefill_capacity(reports, elected);
    debug_assert!(
        looked_up.is_some(),
        "elected packed prefill graph `{}` missing from step reports",
        elected.graph_name()
    );
    resolve_elected_prefill_capacity(looked_up)
}

#[inline]
fn elected_prefill_live_tokens(
    elected: &ElectedDpEpPrefill,
    hetero: Option<&DpEpStepDecision>,
) -> usize {
    let per_rank = match hetero {
        Some(step) => step.local_live_tokens.as_slice(),
        None => elected.local_live_tokens(),
    };
    per_rank.iter().copied().sum()
}

/// True when a non-completing `EncoderOnly` prefill-only wave (`prefill*` or
/// non-terminal `packed_prefill*`) should yield a decode round after a single
/// consecutive prefill step: either a rank with runnable local decode has
/// crossed the `90%` GPU KV occupancy watermark, or fleet decode occupancy is
/// at least [`DP_EP_COALESCE_MIN_DECODE_LANES`] (`>= 8`), the elected encoder
/// capacity is at least [`DP_EP_HEAVY_ENCODER_MIN_CAPACITY`] (`>= 2048`), and
/// the wave carries at least [`DP_EP_HEAVY_ENCODER_MIN_CAPACITY`] summed live
/// tokens across participating ranks (preventing back-to-back ~100-250 ms
/// non-overlapping chunks from freezing active decoders without charging
/// sparsely filled wide packed waves).
fn single_step_encoder_streak(
    reports: &[DpEpRankStepReport],
    elected: &ElectedDpEpPrefill,
    hetero: Option<&DpEpStepDecision>,
) -> bool {
    if !elected.is_non_completing_encoder() {
        return false;
    }
    any_kv_tight_with_local_decode(reports)
        || (total_decode_lanes(reports) >= DP_EP_COALESCE_MIN_DECODE_LANES
            && elected_prefill_capacity(reports, elected) >= DP_EP_HEAVY_ENCODER_MIN_CAPACITY
            && elected_prefill_live_tokens(elected, hetero) >= DP_EP_HEAVY_ENCODER_MIN_CAPACITY)
}

/// Shared occupancy- and phase-weighted streak bound. The caller counts only
/// live prefill owners.
///
/// Yields after `1` prefill-only wave when only a single rank is active or
/// when `single_step_encoder` holds (high-concurrency or KV-tight
/// non-completing `EncoderOnly` waves), and [`DP_EP_MAX_PREFILL_STREAK`]
/// otherwise.
fn prefill_streak_exhausted(
    reports: &[DpEpRankStepReport],
    active_ranks: usize,
    single_step_encoder: bool,
) -> bool {
    let interactive_decode_tight =
        any_interactive_decode(reports) && !any_interactive_prefill(reports);
    let background_only = all_ready_prefill_background_only(reports);
    let cap = if active_ranks == 1
        || single_step_encoder
        || interactive_decode_tight
        || background_only
    {
        1
    } else {
        DP_EP_MAX_PREFILL_STREAK
    };
    reports.iter().any(|r| r.prefill_streak >= cap)
}

/// True when any rank holding both ready **non-interactive** prefill and
/// runnable local decode lanes has crossed the `90%` GPU KV occupancy
/// watermark (`kv_tight()`).
///
/// Interactive prefill bypasses KV-watermark deferral ONLY for ranks that
/// themselves own an interactive prefill; an unrelated KV-tight rank running a
/// non-completing `Normal`/`Background` encoder still defers so its active
/// decoders can drain KV pages.
fn any_non_interactive_kv_tight_with_local_decode(reports: &[DpEpRankStepReport]) -> bool {
    reports.iter().any(|r| {
        rank_has_ready_prefill(r)
            && r.kv_tight()
            && (r.qos_flags & DP_EP_QOS_INTERACTIVE_PREFILL) == 0
            && ((r.spec_lanes > 0 && r.spec_graph.is_some())
                || (r.decode_lanes > 0 && r.decode_graph.is_some()))
    })
}

/// Defer a non-completing `EncoderOnly` prefill-only wave for up to
/// [`DP_EP_KV_WATERMARK_DEFER_ROUNDS`] decode rounds while any rank holding
/// both ready non-interactive prefill and runnable local decode lanes is above
/// the `90%` KV watermark, allowing active decoders to finish and free KV
/// pages before allocating additional cold `EncoderOnly` chunks.
fn should_defer_kv_watermark_encoder(
    reports: &[DpEpRankStepReport],
    is_non_completing_encoder: bool,
) -> bool {
    if !is_non_completing_encoder
        || any_rank_prefill_bypassed(reports)
        || !any_non_interactive_kv_tight_with_local_decode(reports)
    {
        return false;
    }
    reports
        .iter()
        .filter(|r| rank_has_ready_prefill(r))
        .all(|r| r.prefill_waited < DP_EP_KV_WATERMARK_DEFER_ROUNDS)
}

impl DpEpStepDecision {
    /// Count the owners in a heterogeneous prefill-only step, or `None` if
    /// the step serves decode. Zero-live participants never count as either.
    fn hetero_prefill_only_owners(&self) -> Option<usize> {
        let mut owners = 0;
        for action in &self.per_rank_actions {
            match action {
                DpEpRankAction::Prefill(_) | DpEpRankAction::PackedPrefill(_) => owners += 1,
                DpEpRankAction::Decode(_)
                | DpEpRankAction::SpecWidthOne(_)
                | DpEpRankAction::SplitVerify { .. } => return None,
                DpEpRankAction::ZeroLive(_) => {}
            }
        }
        Some(owners)
    }

    /// Count the live prefill owners in a heterogeneous step when every
    /// non-prefill rank is either `ZeroLive` or downgraded from multi-token
    /// speculation (`spec_width > 1` or split verification) to width-1
    /// `SpecWidthOne`. Returns `None` if any rank runs full-rate `Decode` or
    /// un-downgraded width-1 `SpecWidthOne`.
    fn hetero_deferrable_prefill_owners(&self, reports: &[DpEpRankStepReport]) -> Option<usize> {
        debug_assert_eq!(self.per_rank_actions.len(), reports.len());
        let mut owners = 0;
        for (rank, action) in self.per_rank_actions.iter().enumerate() {
            match action {
                DpEpRankAction::Prefill(_) | DpEpRankAction::PackedPrefill(_) => owners += 1,
                DpEpRankAction::Decode(_) | DpEpRankAction::SplitVerify { .. } => return None,
                DpEpRankAction::SpecWidthOne(_) => {
                    let downgraded_spec = reports.get(rank).is_some_and(|r| {
                        r.spec_lanes > 0
                            && r.pending_only_batch == 0
                            && (r.spec_width > 1
                                || (r.split_tokens > r.spec_lanes
                                    && (r.max_split_tokens == 0
                                        || r.split_tokens <= r.max_split_tokens)))
                    });
                    if !downgraded_spec {
                        return None;
                    }
                }
                DpEpRankAction::ZeroLive(_) => {}
            }
        }
        Some(owners)
    }

    pub(crate) fn next_prefill_streak(&self, previous: usize) -> usize {
        let prefill_only = match self.kind {
            DpEpStepKind::Prefill | DpEpStepKind::PackedPrefill => true,
            DpEpStepKind::HeteroMain => self.hetero_prefill_only_owners().is_some(),
            _ => false,
        };
        if prefill_only {
            previous.saturating_add(1)
        } else {
            0
        }
    }

    /// Next consecutive count of non-terminal `coexec_prefill` steps on `rank`
    /// while `rank` also owns active local decode or speculative lanes
    /// (unmasked or tool-masked). Resets to `0` on any decode/spec/terminal/idle
    /// step or whenever `has_local_decode` is false (so dedicated `1P+3D` /
    /// `2P+2D` ranks never accumulate a mixed-rank yield streak).
    pub(crate) fn next_coexec_prefill_streak(
        &self,
        rank: usize,
        previous: usize,
        has_local_decode: bool,
    ) -> usize {
        if !has_local_decode {
            return 0;
        }
        match self.kind {
            DpEpStepKind::HeteroMain | DpEpStepKind::HeteroSplit
                if matches!(
                    self.per_rank_actions.get(rank),
                    Some(DpEpRankAction::Prefill(g)) if is_coexec_chunk(g)
                ) =>
            {
                previous.saturating_add(1)
            }
            DpEpStepKind::Prefill
                if is_coexec_chunk(&self.graph)
                    && self.active_ranks.get(rank).copied().unwrap_or(false) =>
            {
                previous.saturating_add(1)
            }
            _ => 0,
        }
    }

    /// Next consecutive count of prefill steps on `rank` while `rank` also owns
    /// active local decode or speculative lanes.
    ///
    /// Unlike `next_prefill_streak` (which resets whenever sibling ranks decode
    /// inside `HeteroMain`/`HeteroSplit`) and `next_coexec_prefill_streak`
    /// (which tracks only `coexec_prefill*`), this bounds local-rank unmasked
    /// decode starvation when `rank` executes back-to-back returning
    /// `terminal_prefill*` / `packed-terminal-prefill*` waves alongside sibling
    /// decoders. Dedicated prefill ranks (`has_local_decode == false`) always
    /// stay at `0`.
    pub(crate) fn next_local_prefill_streak(
        &self,
        rank: usize,
        previous: usize,
        has_local_decode: bool,
    ) -> usize {
        if !has_local_decode {
            return 0;
        }
        match self.kind {
            DpEpStepKind::HeteroMain | DpEpStepKind::HeteroSplit
                if matches!(
                    self.per_rank_actions.get(rank),
                    Some(DpEpRankAction::Prefill(_) | DpEpRankAction::PackedPrefill(_))
                ) =>
            {
                previous.saturating_add(1)
            }
            DpEpStepKind::Prefill | DpEpStepKind::PackedPrefill
                if self.active_ranks.get(rank).copied().unwrap_or(false) =>
            {
                previous.saturating_add(1)
            }
            _ => 0,
        }
    }
}

// A sampling coexec terminal finishes the prompt. It resets the chunk streak
// but still counts toward the ordinary local prefill limit.
fn is_coexec_chunk(graph: &str) -> bool {
    crate::prefill_policy::is_coexec_prefill(graph)
        && !crate::prefill_policy::is_coexec_terminal_prefill(graph)
}

/// True when a homogeneous `coexec_prefill*` wave would stall active local
/// decode/speculative lanes on a participating mixed rank after already running
/// `1` consecutive mixed coexec step. Mirrors the heterogeneous
/// `coexec_prefill_streak >= 1` fairness yield so homogeneous and mixed
/// `coexec_prefill*` steps enforce the exact same local decoder yield guarantee
/// at every fleet occupancy (including `C=2..7`), while dedicated `1P+3D` /
/// `2P+2D` ranks with 0 local decode lanes never yield here.
fn homogeneous_coexec_streak_exhausted(
    reports: &[DpEpRankStepReport],
    elected: &ElectedDpEpPrefill,
) -> bool {
    is_coexec_chunk(elected.graph_name())
        && elected
            .local_live_tokens()
            .iter()
            .enumerate()
            .any(|(rank, &tokens)| {
                tokens > 0
                    && reports.get(rank).is_some_and(|r| {
                        (r.decode_lanes > 0 || r.spec_lanes > 0) && r.coexec_prefill_streak >= 1
                    })
            })
}

/// Hold a low-occupancy prefill-only step (`active_owners < min_coalesce_ranks`)
/// for at most [`coalesce_wait_rounds`] decode rounds while fleet decode
/// occupancy is at least [`DP_EP_COALESCE_MIN_DECODE_LANES`].
fn should_coalesce_low_occupancy_prefill(
    reports: &[DpEpRankStepReport],
    active_owners: usize,
) -> bool {
    let total_decode = total_decode_lanes(reports);
    if total_decode < DP_EP_COALESCE_MIN_DECODE_LANES
        || any_interactive_prefill(reports)
        || any_rank_prefill_bypassed(reports)
    {
        return false;
    }
    let min_ranks = min_coalesce_ranks(reports.len());
    if active_owners >= min_ranks {
        return false;
    }
    let wait_rounds = coalesce_wait_rounds(active_owners);
    let mut awaiting_owner = false;
    for rank in reports {
        if !rank_has_ready_prefill(rank) {
            awaiting_owner = true;
        } else if rank.prefill_waited >= wait_rounds {
            return false;
        }
    }
    // Decode does not advance queued prefills onto a compatible graph.
    awaiting_owner
}

/// Decide whether a continuous heterogeneous-capable (`hetero_cap > 0`) world
/// should defer a prefill plan for one decode round:
/// 1. Occupancy-sensitive streak interleaving (`prefill_streak_exhausted`)
///    applies strictly to prefill-only plans (`hetero_prefill_only_owners()`),
///    matching [`DpEpStepDecision::next_prefill_streak`] and keeping low-load
///    (`total_decode < DP_EP_COALESCE_MIN_DECODE_LANES`, C1–C8) `SpecWidthOne`
///    overlap unchanged.
/// 2. Lane-gated low-occupancy coalescing (`should_coalesce_low_occupancy_prefill`)
///    holds returning turns when sibling ranks would sit `ZeroLive` or be
///    downgraded from multi-token speculation to width-1 `SpecWidthOne`.
///
/// A true result requests a decode election; keep the prefill if it fails.
/// A heterogeneous step that overlaps full-rate sibling `Decode` or
/// un-downgraded width-1 `SpecWidthOne` is never deferred.
pub(crate) fn should_defer_hetero_prefill(
    reports: &[DpEpRankStepReport],
    elected: &ElectedDpEpPrefill,
    hetero: Option<&DpEpStepDecision>,
) -> bool {
    if !reports
        .iter()
        .any(|r| r.continuous && (r.decode_lanes > 0 || r.spec_lanes > 0))
    {
        return false;
    }
    let prefill_only_owners = match hetero {
        Some(step) => step.hetero_prefill_only_owners(),
        None => Some(elected.active_ranks()),
    };
    if let Some(owners) = prefill_only_owners {
        let is_non_completing_encoder = elected.is_non_completing_encoder();
        let single_step_encoder = single_step_encoder_streak(reports, elected, hetero);
        if prefill_streak_exhausted(reports, owners, single_step_encoder)
            || should_defer_kv_watermark_encoder(reports, is_non_completing_encoder)
            || homogeneous_coexec_streak_exhausted(reports, elected)
        {
            return true;
        }
    } else if let Some(step) = hetero {
        // When a prefill action runs on a rank that also owns active local
        // decode/speculative lanes (unmasked or masked) inside a mixed
        // `HeteroMain`/`HeteroSplit` wave, yield one full-fleet decode round
        // after `1` consecutive `coexec_prefill` step or
        // `DP_EP_MAX_PREFILL_STREAK` (`2`) consecutive non-coexec
        // `Prefill`/`PackedPrefill` steps so the prefill rank's own local
        // unmasked decoders never starve while siblings stream tokens
        // True `1P+3D`/`2P+2D` ranks with 0 local
        // decode lanes never yield here.
        if step
            .per_rank_actions
            .iter()
            .enumerate()
            .any(|(rank, action)| {
                reports.get(rank).is_some_and(|r| {
                    if r.decode_lanes == 0 && r.spec_lanes == 0 {
                        return false;
                    }
                    let tight_local_cap = if ((r.qos_flags & DP_EP_QOS_INTERACTIVE_DECODE) != 0
                        && (r.qos_flags & DP_EP_QOS_INTERACTIVE_PREFILL) == 0)
                        || (r.qos_flags & DP_EP_QOS_BACKGROUND_ONLY_PREFILL) != 0
                    {
                        1
                    } else {
                        DP_EP_MAX_PREFILL_STREAK
                    };
                    match action {
                        DpEpRankAction::Prefill(g) if is_coexec_chunk(g) => {
                            r.coexec_prefill_streak >= 1
                                || r.local_prefill_streak >= tight_local_cap
                        }
                        DpEpRankAction::Prefill(_) | DpEpRankAction::PackedPrefill(_) => {
                            r.local_prefill_streak >= tight_local_cap
                        }
                        _ => false,
                    }
                })
            })
        {
            return true;
        }
    }
    let Some(coalesce_owners) = (match hetero {
        Some(step) => step.hetero_deferrable_prefill_owners(reports),
        None => Some(elected.active_ranks()),
    }) else {
        return false;
    };
    should_coalesce_low_occupancy_prefill(reports, coalesce_owners)
}

/// Decide whether a continuous homogeneous DP-EP epoch should defer the elected
/// prefill step for one decode round (for prefill/decode interleaving,
/// `90%` KV-watermark decode drain, or low-occupancy coalescing).
///
/// The streak cap is one when `active_ranks == 1` or on a high-occupancy
/// (`total_decode >= DP_EP_COALESCE_MIN_DECODE_LANES`) or KV-tight
/// non-completing `EncoderOnly` wave, and [`DP_EP_MAX_PREFILL_STREAK`]
/// otherwise.
///
/// Always returns `false` on closed waves, heterogeneous packages
/// (`hetero_cap > 0`), or when no runnable decode/speculative lane exists.
pub(crate) fn should_defer_continuous_prefill_elected(
    reports: &[DpEpRankStepReport],
    elected: &ElectedDpEpPrefill,
    hetero_cap: usize,
) -> bool {
    if hetero_cap > 0 || !reports.iter().any(|r| r.continuous) || !has_runnable_decode(reports) {
        return false;
    }
    let active_ranks = elected.active_ranks();
    let is_non_completing_encoder = elected.is_non_completing_encoder();
    let single_step_encoder = single_step_encoder_streak(reports, elected, None);
    if prefill_streak_exhausted(reports, active_ranks, single_step_encoder)
        || should_defer_kv_watermark_encoder(reports, is_non_completing_encoder)
        || homogeneous_coexec_streak_exhausted(reports, elected)
    {
        return true;
    }
    should_coalesce_low_occupancy_prefill(reports, active_ranks)
}

/// Legacy signature used by unit tests exercising homogeneous deferral directly
/// without an [`ElectedDpEpPrefill`] wrapper.
#[cfg(test)]
pub(crate) fn should_defer_continuous_prefill(
    reports: &[DpEpRankStepReport],
    active_ranks: usize,
    hetero_cap: usize,
) -> bool {
    if hetero_cap > 0 || !reports.iter().any(|r| r.continuous) || !has_runnable_decode(reports) {
        return false;
    }
    if prefill_streak_exhausted(reports, active_ranks, false) {
        return true;
    }
    should_coalesce_low_occupancy_prefill(reports, active_ranks)
}

fn packed_rank_tokens(r: &DpEpRankStepReport, graph: &str) -> usize {
    if let Some(trigger) = r.packed_prefill.as_ref().filter(|p| p.graph == graph) {
        trigger.tokens.max(1)
    } else {
        r.packed_prefill_candidates
            .iter()
            .find(|c| c.graph == graph)
            .map_or(0, |c| c.tokens.max(1))
    }
}

/// Reuse two rank-token buffers across shapes: keep the winner intact while
/// scoring the next candidate, then swap only if it wins.
#[derive(Default)]
struct ElectionTokens {
    candidate: Vec<usize>,
    winner: Vec<usize>,
}

impl ElectionTokens {
    fn score(
        &mut self,
        reports: &[DpEpRankStepReport],
        rank_tokens: impl Fn(&DpEpRankStepReport) -> usize,
    ) -> (usize, usize, bool) {
        self.candidate.clear();
        self.candidate.reserve(reports.len());
        let (mut active, mut total, mut serves_starved) = (0, 0, false);
        for r in reports {
            let tokens = rank_tokens(r);
            self.candidate.push(tokens);
            if tokens != 0 {
                active += 1;
                total += tokens;
                serves_starved |=
                    r.prefill_bypassed >= DP_EP_PREFILL_BYPASS_CAP && rank_has_ready_prefill(r);
            }
        }
        (active, total, serves_starved)
    }

    fn keep_candidate(&mut self) {
        std::mem::swap(&mut self.winner, &mut self.candidate);
    }
}

/// A sole trigger has no competing packed shape, so price it only when a
/// native single actually challenges it.
enum PackedRate<'a> {
    Sole(&'a crate::rank_group::DpEpPackedPrefill),
    Scored { total_tokens: usize, cost: u64 },
}

struct PackedIncumbent<'a> {
    graph: &'a str,
    tokens: ElectionTokens,
    /// Priority-mode, jump-ahead interactive, and capped packed winners cannot
    /// be displaced by singles.
    rate_to_beat: Option<PackedRate<'a>>,
    serves_interactive: bool,
}

impl PackedIncumbent<'_> {
    fn elect_with_native_singles(mut self, reports: &[DpEpRankStepReport]) -> ElectedDpEpPrefill {
        let rate = match self.rate_to_beat {
            None => return self.into_elected(),
            Some(PackedRate::Sole(trigger)) => (
                trigger.tokens.max(1),
                modeled_base_tenths_ms(
                    trigger.capacity,
                    crate::prefill_policy::is_terminal_prefill(self.graph),
                ),
                self.serves_interactive,
            ),
            Some(PackedRate::Scored { total_tokens, cost }) => {
                (total_tokens, cost, self.serves_interactive)
            }
        };
        match elect_fleet_single(reports, &mut self.tokens, Some(rate)) {
            Some(single) => single,
            None => self.into_elected(),
        }
    }

    fn into_elected(self) -> ElectedDpEpPrefill {
        ElectedDpEpPrefill::Packed {
            graph: self.graph.to_owned(),
            local_live_tokens: self.tokens.winner,
        }
    }
}

fn elect_packed_prefill(
    reports: &[DpEpRankStepReport],
    use_fleet_rate: bool,
) -> PackedIncumbent<'_> {
    if !use_fleet_rate {
        let winner = reports
            .iter()
            .filter_map(|r| r.packed_prefill.as_ref())
            .max_by(|a, b| a.priority().cmp(&b.priority()))
            .expect("caller checked packed_prefill.is_some()");
        let local_live_tokens = reports
            .iter()
            .map(|r| packed_rank_tokens(r, &winner.graph))
            .collect();
        return PackedIncumbent {
            graph: &winner.graph,
            tokens: ElectionTokens {
                winner: local_live_tokens,
                candidate: Vec::new(),
            },
            rate_to_beat: None,
            serves_interactive: false,
        };
    }

    let allow_interactive_jump = interactive_prefill_jump_ahead_active(reports);
    // Collect distinct candidate packed graphs from all triggers and piggybacks.
    // Tuple: (graph, capacity, is_terminal, batch, is_trigger).
    let mut shapes: Vec<(&str, u64, bool, u64, bool)> = Vec::new();
    for (rank, r) in reports.iter().enumerate() {
        if let Some(t) = r.packed_prefill.as_ref() {
            // An untriggered shape needs two owners. With no earlier packed
            // offers and none after this rank, only its trigger can win.
            if shapes.is_empty()
                && reports[rank + 1..].iter().all(|other| {
                    other.packed_prefill.is_none() && other.packed_prefill_candidates.is_empty()
                })
            {
                let mut local_live_tokens = vec![0; reports.len()];
                local_live_tokens[rank] = t.tokens.max(1);
                let serves_interactive = packed_trigger_is_interactive(r);
                let interactive_jump = allow_interactive_jump && serves_interactive;
                return PackedIncumbent {
                    graph: &t.graph,
                    tokens: ElectionTokens {
                        winner: local_live_tokens,
                        candidate: Vec::new(),
                    },
                    rate_to_beat: (!interactive_jump
                        && r.prefill_bypassed < DP_EP_PREFILL_BYPASS_CAP
                        && r.packed_prefill_max_wait < DP_EP_PREFILL_STARVE_STEPS)
                        .then_some(PackedRate::Sole(t)),
                    serves_interactive,
                };
            }
            if let Some(existing) = shapes.iter_mut().find(|s| s.0 == t.graph.as_str()) {
                existing.3 = existing.3.max(t.batch);
                existing.4 = true;
            } else {
                shapes.push((
                    t.graph.as_str(),
                    t.capacity,
                    crate::prefill_policy::is_terminal_prefill(&t.graph),
                    t.batch,
                    true,
                ));
            }
        }
        for c in &r.packed_prefill_candidates {
            if !shapes.iter().any(|s| s.0 == c.graph.as_str()) {
                shapes.push((
                    c.graph.as_str(),
                    c.capacity as u64,
                    crate::prefill_policy::is_terminal_prefill(&c.graph),
                    0,
                    false,
                ));
            }
        }
    }

    struct ScoredPacked<'a> {
        graph: &'a str,
        capacity: u64,
        is_terminal: bool,
        batch: u64,
        interactive_jump: bool,
        serves_wait_starved: bool,
        serves_starved: bool,
        serves_interactive: bool,
        total_tokens: usize,
        cost_tenths: u64,
        active_ranks: usize,
    }

    let has_interactive_offers = reports.iter().any(|r| {
        r.prefill_candidate_interactive_mask != 0 || r.packed_prefill_interactive_mask != 0
    });
    let mut best: Option<ScoredPacked<'_>> = None;
    let mut tokens = ElectionTokens::default();
    for (graph, capacity, is_terminal, batch, is_trigger) in shapes {
        let (active_ranks, total_tokens, bypass_starved) =
            tokens.score(reports, |r| packed_rank_tokens(r, graph));
        let wait_starved = reports.iter().any(|r| {
            r.packed_prefill_max_wait >= DP_EP_PREFILL_STARVE_STEPS
                && (r.packed_prefill.as_ref().is_some_and(|p| p.graph == graph)
                    || r.packed_prefill_candidates.iter().any(|c| c.graph == graph))
        });
        let serves_starved = bypass_starved || wait_starved;
        let serves_wait_starved = has_interactive_offers && wait_starved;
        // A non-trigger piggyback shape only competes when >= 2 ranks join it,
        // preventing a single-rank 1-lane piggyback from beating a multi-lane trigger.
        if !is_trigger && active_ranks < 2 {
            continue;
        }
        let serves_interactive = reports
            .iter()
            .any(|r| packed_graph_is_interactive(r, graph));
        let interactive_jump = allow_interactive_jump && serves_interactive;
        let cost_tenths = modeled_base_tenths_ms(capacity, is_terminal).max(1);
        let cand = ScoredPacked {
            graph,
            capacity,
            is_terminal,
            batch,
            interactive_jump,
            serves_wait_starved,
            serves_starved,
            serves_interactive,
            total_tokens,
            cost_tenths,
            active_ranks,
        };
        let replace = match &best {
            None => true,
            Some(cur) => cand
                .interactive_jump
                .cmp(&cur.interactive_jump)
                .then_with(|| cand.serves_starved.cmp(&cur.serves_starved))
                .then_with(|| cand.serves_wait_starved.cmp(&cur.serves_wait_starved))
                .then_with(|| cand.serves_interactive.cmp(&cur.serves_interactive))
                .then_with(|| {
                    cmp_rate(
                        cand.total_tokens,
                        cand.cost_tenths,
                        cur.total_tokens,
                        cur.cost_tenths,
                    )
                })
                .then_with(|| cand.active_ranks.cmp(&cur.active_ranks))
                .then_with(|| cand.total_tokens.cmp(&cur.total_tokens))
                .then_with(|| cand.capacity.cmp(&cur.capacity))
                .then_with(|| cand.is_terminal.cmp(&cur.is_terminal))
                .then_with(|| cand.batch.cmp(&cur.batch))
                .then_with(|| cand.graph.cmp(cur.graph))
                .is_gt(),
        };
        if replace {
            tokens.keep_candidate();
            best = Some(cand);
        }
    }

    let winner = best.expect("at least one packed trigger is eligible");
    PackedIncumbent {
        graph: winner.graph,
        tokens,
        rate_to_beat: (!winner.serves_starved && !winner.interactive_jump).then_some(
            PackedRate::Scored {
                total_tokens: winner.total_tokens,
                cost: winner.cost_tenths,
            },
        ),
        serves_interactive: winner.serves_interactive,
    }
}

fn single_rank_tokens(r: &DpEpRankStepReport, graph: &str) -> usize {
    r.prefill_candidates
        .iter()
        .filter(|c| c.graph == graph)
        .max_by_key(|c| (c.native, c.tokens))
        .map_or(0, |c| c.tokens.max(1))
}

fn elect_single_prefill(
    reports: &[DpEpRankStepReport],
    hetero_cap: usize,
    continuous: bool,
) -> Option<ElectedDpEpPrefill> {
    if !continuous {
        let (win_cap, _, win_complete, winner_graph) = reports
            .iter()
            .flat_map(|r| r.prefill_candidates.iter())
            .filter(|cand| cand.native)
            .map(|cand| {
                let is_terminal = crate::prefill_policy::is_terminal_prefill(&cand.graph);
                (
                    cand.capacity,
                    is_terminal,
                    cand.complete,
                    cand.graph.as_str(),
                )
            })
            .max()?;
        let local_live_tokens = reports
            .iter()
            .map(|r| single_rank_tokens(r, winner_graph))
            .collect();
        return Some(ElectedDpEpPrefill::Single {
            graph: winner_graph.to_string(),
            capacity: win_cap,
            complete: win_complete,
            local_live_tokens,
        });
    }
    if hetero_cap > 0 {
        // On heterogeneous continuous epochs (`ep_hetero_recv_tokens > 0`),
        // `try_decide_hetero_prefill` packs all native single-strip ranks of
        // the elected phase (`complete = true` `FullMainOnly` vs `false`
        // `EncoderOnly`). When decode/speculative lanes are active:
        // 1. Bounded-cadence starvation rescue (`hetero_prefill_rescue_active`)
        //    serves the oldest starved candidate (`wait >= DP_EP_PREFILL_STARVE_STEPS`)
        //    across all classes on 2 of every 3 prefill collectives so neither
        //    `EncoderOnly` (`>2,048` chunks) nor small-bucket `FullMainOnly`
        //    (`prefill256`) can starve behind newer turns, while reserving 1
        //    of every 3 collectives for fresh fast work.
        // 2. Otherwise, true single-strip `FullMainOnly` (`(1, 1)`, e.g.
        //    `prefill256` / `terminal_prefill512`) overlaps sibling `Decode` /
        //    `SpecWidthOne` in shortest-completing-first order (`256 -> 512`),
        //    while non-overlapping waves (two-strip TBO `terminal_prefill{1024..4096}`,
        //    `EncoderOnly`, and cold boot `!decode_active`) prioritize higher
        //    matching-strip cohort occupancy and widest capacity (`4096 -> 2048 -> ...`).
        let decode_active = has_runnable_decode(reports);
        let rescue_active = hetero_prefill_rescue_active(reports);
        let allow_interactive_jump = interactive_prefill_jump_ahead_active(reports);
        let strip_policy = crate::rank_group::dp_ep_prefill::EpStripPolicy::from_reports(reports);
        let single_full_sig = Some(crate::rank_group::dp_ep_prefill::PrefillStripSig {
            encoder: 1,
            suffix: 1,
        });
        #[derive(PartialEq, Eq, PartialOrd, Ord)]
        struct HeteroSingleBid<'a> {
            interactive_jump: bool,
            rescue_starved: bool,
            rescue_wait: u32,
            phase_starved: bool,
            is_interactive: bool,
            overlap_priority: bool,
            cohort_ranks: usize,
            cap_order: usize,
            wait: u32,
            is_terminal: bool,
            complete: bool,
            tokens: usize,
            graph: &'a str,
            capacity: usize,
        }
        let winner = reports
            .iter()
            .flat_map(|r| {
                r.prefill_candidates
                    .iter()
                    .enumerate()
                    .filter(|(_, cand)| cand.native)
                    .map(move |(idx, cand)| (r, idx, cand))
            })
            .map(|(r, idx, cand)| {
                let wait = candidate_wait(r, idx);
                let is_interactive = candidate_is_interactive(r, idx);
                let interactive_jump = allow_interactive_jump && is_interactive;
                let rescue_starved = rescue_active && wait >= DP_EP_PREFILL_STARVE_STEPS;
                let rescue_wait = if rescue_starved { wait } else { 0 };
                let sig = strip_policy.prefill_strip_sig(&cand.graph, cand.capacity, cand.complete);
                let can_overlap_decode = cand.complete && sig == single_full_sig;
                let phase_starved = reports.iter().any(|other| {
                    other.prefill_bypassed >= DP_EP_PREFILL_BYPASS_CAP
                        && other.prefill_candidates.iter().any(|oc| {
                            oc.native
                                && oc.complete == cand.complete
                                && (sig.is_none()
                                    || strip_policy.prefill_strip_sig(
                                        &oc.graph,
                                        oc.capacity,
                                        oc.complete,
                                    ) == sig)
                        })
                });
                let overlap_priority = decode_active && can_overlap_decode;
                let cohort_ranks = if !decode_active || overlap_priority {
                    0
                } else {
                    reports
                        .iter()
                        .filter(|other| {
                            other.prefill_candidates.iter().any(|oc| {
                                oc.native
                                    && oc.complete == cand.complete
                                    && match sig {
                                        Some(s) => {
                                            strip_policy.prefill_strip_sig(
                                                &oc.graph,
                                                oc.capacity,
                                                oc.complete,
                                            ) == Some(s)
                                        }
                                        None => oc.graph == cand.graph,
                                    }
                            }) || sig.is_some_and(|s| {
                                let packed_matches = |g: &str, cap: usize| {
                                    crate::prefill_policy::is_terminal_prefill(g) == cand.complete
                                        && strip_policy.prefill_strip_sig(g, cap, cand.complete)
                                            == Some(s)
                                };
                                other
                                    .packed_prefill
                                    .as_ref()
                                    .is_some_and(|p| packed_matches(&p.graph, p.capacity as usize))
                                    || other
                                        .packed_prefill_candidates
                                        .iter()
                                        .any(|c| packed_matches(&c.graph, c.capacity))
                            })
                        })
                        .count()
                };
                let cap_order =
                    hetero_capacity_order(cand.capacity, can_overlap_decode, decode_active);
                let is_terminal = crate::prefill_policy::is_terminal_prefill(&cand.graph);
                HeteroSingleBid {
                    interactive_jump,
                    rescue_starved,
                    rescue_wait,
                    phase_starved,
                    is_interactive,
                    overlap_priority,
                    cohort_ranks,
                    cap_order,
                    wait,
                    is_terminal,
                    complete: cand.complete,
                    tokens: cand.tokens,
                    graph: cand.graph.as_str(),
                    capacity: cand.capacity,
                }
            })
            .max()?;
        let winner_graph = winner.graph;
        let win_cap = winner.capacity;
        let win_complete = winner.complete;
        let local_live_tokens = reports
            .iter()
            .map(|r| single_rank_tokens(r, winner_graph))
            .collect();
        return Some(ElectedDpEpPrefill::Single {
            graph: winner_graph.to_string(),
            capacity: win_cap,
            complete: win_complete,
            local_live_tokens,
        });
    }
    elect_fleet_single(reports, &mut ElectionTokens::default(), None)
}

fn elect_fleet_single(
    reports: &[DpEpRankStepReport],
    tokens: &mut ElectionTokens,
    packed_rate: Option<(usize, u64, bool)>,
) -> Option<ElectedDpEpPrefill> {
    let mut natives = reports
        .iter()
        .flat_map(|r| &r.prefill_candidates)
        .filter(|c| c.native);
    let first = natives.next()?;
    let mut others: Vec<&crate::rank_group::DpEpPrefillCandidate> = Vec::new();
    for c in natives {
        if c.graph != first.graph && !others.iter().any(|old| old.graph == c.graph) {
            others.push(c);
        }
    }
    if others.is_empty() && packed_rate.is_none() {
        // Nothing can outbid this graph. Upcast-only peers can still join it.
        return Some(ElectedDpEpPrefill::Single {
            graph: first.graph.clone(),
            capacity: first.capacity,
            complete: first.complete,
            local_live_tokens: reports
                .iter()
                .map(|r| single_rank_tokens(r, &first.graph))
                .collect(),
        });
    }
    // A packed incumbent reaching here does not serve a capped owner. If one
    // is waiting, only a single that actually serves one may displace it.
    let needs_capped = packed_rate.is_some() && any_rank_bypass_starved(reports);

    struct ScoredSingle<'a> {
        graph: &'a str,
        capacity: usize,
        is_terminal: bool,
        complete: bool,
        interactive_jump: bool,
        serves_wait_starved: bool,
        serves_starved: bool,
        serves_interactive: bool,
        total_tokens: usize,
        cost_tenths: u64,
        active_ranks: usize,
    }

    let allow_interactive_jump = interactive_prefill_jump_ahead_active(reports);
    let has_interactive_offers = reports.iter().any(|r| {
        r.prefill_candidate_interactive_mask != 0 || r.packed_prefill_interactive_mask != 0
    });
    let mut best: Option<ScoredSingle<'_>> = None;
    for shape in std::iter::once(first).chain(others) {
        let graph = shape.graph.as_str();
        let capacity = shape.capacity;
        let complete = shape.complete;
        let is_terminal = crate::prefill_policy::is_terminal_prefill(graph);
        let (active_ranks, total_tokens, bypass_starved) =
            tokens.score(reports, |r| single_rank_tokens(r, graph));
        let wait_starved = reports.iter().any(|r| {
            r.prefill_candidates.iter().enumerate().any(|(i, c)| {
                c.native && c.graph == graph && candidate_wait(r, i) >= DP_EP_PREFILL_STARVE_STEPS
            })
        });
        let serves_starved = bypass_starved || wait_starved;
        let serves_wait_starved = has_interactive_offers && wait_starved;
        let serves_interactive = reports.iter().any(|r| {
            r.prefill_candidate_interactive_mask != 0
                && r.prefill_candidates
                    .iter()
                    .enumerate()
                    .any(|(i, c)| c.native && c.graph == graph && candidate_is_interactive(r, i))
        });
        let interactive_jump = allow_interactive_jump && serves_interactive;
        // `complete` is true for both `terminal_*` and complete `prefill128/256`;
        // encoder-only twins (`!complete`) save the LM head (~12.8 ms).
        let cost_tenths = modeled_base_tenths_ms(capacity as u64, is_terminal || complete).max(1);
        let cand = ScoredSingle {
            graph,
            capacity,
            is_terminal,
            complete,
            interactive_jump,
            serves_wait_starved,
            serves_starved,
            serves_interactive,
            total_tokens,
            cost_tenths,
            active_ranks,
        };
        let replace = match &best {
            None => {
                packed_rate.is_none_or(|(packed_tokens, packed_cost, packed_is_interactive)| {
                    interactive_jump
                        || serves_starved
                        || (!needs_capped
                            && !packed_is_interactive
                            && (serves_interactive
                                || cmp_rate(total_tokens, cost_tenths, packed_tokens, packed_cost)
                                    .is_gt()))
                })
            }
            Some(cur) => cand
                .interactive_jump
                .cmp(&cur.interactive_jump)
                .then_with(|| cand.serves_starved.cmp(&cur.serves_starved))
                .then_with(|| cand.serves_wait_starved.cmp(&cur.serves_wait_starved))
                .then_with(|| cand.serves_interactive.cmp(&cur.serves_interactive))
                .then_with(|| {
                    cmp_rate(
                        cand.total_tokens,
                        cand.cost_tenths,
                        cur.total_tokens,
                        cur.cost_tenths,
                    )
                })
                .then_with(|| cand.active_ranks.cmp(&cur.active_ranks))
                .then_with(|| cand.total_tokens.cmp(&cur.total_tokens))
                .then_with(|| cand.capacity.cmp(&cur.capacity))
                .then_with(|| cand.is_terminal.cmp(&cur.is_terminal))
                .then_with(|| cand.complete.cmp(&cur.complete))
                .then_with(|| cand.graph.cmp(cur.graph))
                .is_gt(),
        };
        if replace {
            tokens.keep_candidate();
            best = Some(cand);
        }
    }

    let winner = best?;
    // Never let a fallback row outbid its own packed cohort. Fill idle
    // participants only after a peer's single has beaten the packed bid.
    // A bypass-capped packed incumbent never reaches this fill.
    if packed_rate.is_some() {
        for (r, tokens) in reports.iter().zip(&mut tokens.winner) {
            if let Some((graph, n)) = &r.packed_owner_native {
                if graph == winner.graph {
                    *tokens = *n;
                }
            }
        }
    }
    Some(ElectedDpEpPrefill::Single {
        graph: winner.graph.to_string(),
        capacity: winner.capacity,
        complete: winner.complete,
        local_live_tokens: std::mem::take(&mut tokens.winner),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rank_group::{DpEpPackedPrefill, DpEpPrefillCandidate};

    fn continuous_spec_report(spec_lanes: usize) -> DpEpRankStepReport {
        let mut report = DpEpRankStepReport::default();
        report.continuous = true;
        report.spec_lanes = spec_lanes;
        report.spec_graph = (spec_lanes > 0).then(|| format!("packed-speculative{spec_lanes}x8"));
        report.spec_batch = spec_lanes;
        report.spec_width = if spec_lanes > 0 { 8 } else { 0 };
        report.spec_packed = spec_lanes.saturating_mul(8);
        report
    }

    #[test]
    fn continuous_packed_election_prefers_four_rank_2048_over_one_rank_4096_hijack() {
        // Rank 0 triggers `packed_prefill4x4096` (2x2048 = 4096) and can also
        // run `packed_prefill4x2048` (2048). Ranks 1..3 each carry 1x2048
        // piggybacks on both shapes. Fleet rate:
        //   4x2048: 8192 / 54.0 ms = 151.7 tok/ms
        //   4x4096: 10240 / 102.2 ms = 100.2 tok/ms
        let mut reports = vec![continuous_spec_report(4); 4];
        reports[0].packed_prefill = Some(DpEpPackedPrefill {
            graph: "packed_prefill4x4096".into(),
            batch: 4,
            capacity: 4096,
            tokens: 4096,
        });
        reports[0]
            .packed_prefill_candidates
            .push(DpEpPrefillCandidate {
                graph: "packed_prefill4x2048".into(),
                tokens: 2048,
                capacity: 2048,
                native: true,
                complete: false,
            });
        for r in &mut reports[1..] {
            r.packed_prefill_candidates.push(DpEpPrefillCandidate {
                graph: "packed_prefill4x4096".into(),
                tokens: 2048,
                capacity: 4096,
                native: true,
                complete: false,
            });
            r.packed_prefill_candidates.push(DpEpPrefillCandidate {
                graph: "packed_prefill4x2048".into(),
                tokens: 2048,
                capacity: 2048,
                native: true,
                complete: false,
            });
            // This later eligible shape loses; its ragged rank-token vector
            // must not overwrite the four-rank winner's vector.
            r.packed_prefill_candidates.push(DpEpPrefillCandidate {
                graph: "packed_prefill4x1024".into(),
                tokens: 128,
                capacity: 1024,
                native: true,
                complete: false,
            });
        }

        let continuous_win = elect_dp_ep_prefill(&reports, 0).expect("packed election");
        assert_eq!(
            continuous_win,
            ElectedDpEpPrefill::Packed {
                graph: "packed_prefill4x2048".into(),
                local_live_tokens: vec![2048, 2048, 2048, 2048],
            }
        );

        // Closed waves keep widest-trigger priority unchanged.
        for r in &mut reports {
            r.continuous = false;
        }
        let closed_win = elect_dp_ep_prefill(&reports, 0).expect("closed packed election");
        assert_eq!(
            closed_win,
            ElectedDpEpPrefill::Packed {
                graph: "packed_prefill4x4096".into(),
                local_live_tokens: vec![4096, 2048, 2048, 2048],
            }
        );
    }

    #[test]
    fn c64_hetero_budget_keeps_continuous_packed_election_fleet_wide() {
        let wide = "terminal_packed_prefill4x4096";
        let narrow = "terminal_packed_prefill8x1024";
        let mut reports = vec![continuous_spec_report(0); 4];
        // Oldest-first refill puts the four oldest 128-token suffixes on
        // the wide trigger, even if a later pair of long suffixes nominated it.
        reports[0].packed_prefill = Some(DpEpPackedPrefill {
            graph: wide.into(),
            batch: 4,
            capacity: 4096,
            tokens: 512,
        });
        let offer = |graph: &str, capacity, tokens| DpEpPrefillCandidate {
            graph: graph.into(),
            capacity,
            tokens,
            native: true,
            complete: true,
        };
        reports[0].packed_prefill_candidates = vec![offer(narrow, 1024, 1024)];
        // One short sibling can join either capture but cannot trigger alone.
        reports[1].packed_prefill_candidates =
            vec![offer(wide, 4096, 128), offer(narrow, 1024, 128)];
        assert_eq!(
            elect_dp_ep_prefill(&reports, 8192),
            Some(ElectedDpEpPrefill::Packed {
                graph: narrow.into(),
                local_live_tokens: vec![1024, 128, 0, 0],
            })
        );
        for report in &mut reports {
            report.continuous = false;
        }
        assert_eq!(
            elect_dp_ep_prefill(&reports, 8192),
            Some(ElectedDpEpPrefill::Packed {
                graph: wide.into(),
                local_live_tokens: vec![512, 128, 0, 0],
            })
        );
    }

    #[test]
    fn sole_packed_owner_keeps_trigger_tokens_and_capped_single_fallback() {
        let mut reports = vec![continuous_spec_report(4); 4];
        let trigger = "packed_prefill4x4096";
        reports[2].packed_prefill = Some(DpEpPackedPrefill {
            graph: trigger.into(),
            batch: 4,
            capacity: 4096,
            tokens: 0,
        });
        let offer = |graph: &str, capacity, tokens| DpEpPrefillCandidate {
            graph: graph.into(),
            capacity,
            tokens,
            native: true,
            complete: false,
        };
        reports[2].packed_prefill_candidates = vec![
            offer(trigger, 4096, 4000),
            offer("packed_prefill4x2048", 2048, 2048),
        ];
        let packed = Some(ElectedDpEpPrefill::Packed {
            graph: trigger.into(),
            local_live_tokens: vec![0, 0, 1, 0],
        });
        assert_eq!(elect_dp_ep_prefill(&reports, 0), packed);

        reports[1]
            .prefill_candidates
            .push(offer("prefill1024", 1024, 700));
        reports[1].prefill_bypassed = DP_EP_PREFILL_BYPASS_CAP;
        assert_eq!(
            elect_dp_ep_prefill(&reports, 0),
            Some(ElectedDpEpPrefill::Single {
                graph: "prefill1024".into(),
                capacity: 1024,
                complete: false,
                local_live_tokens: vec![0, 700, 0, 0],
            })
        );
        for r in &mut reports {
            r.continuous = false;
        }
        assert_eq!(elect_dp_ep_prefill(&reports, 0), packed);
    }

    #[test]
    fn packed_trigger_yields_to_a_serviceable_bypassed_owner() {
        let mut reports = vec![continuous_spec_report(4); 4];
        let candidate = |graph: &str, capacity, tokens| DpEpPrefillCandidate {
            graph: graph.into(),
            tokens,
            capacity,
            native: true,
            complete: graph.starts_with("terminal_"),
        };
        let graph = "packed_prefill4x2048";
        reports[0].packed_prefill = Some(DpEpPackedPrefill {
            graph: graph.into(),
            batch: 4,
            capacity: 2048,
            tokens: 2048,
        });
        reports[1]
            .packed_prefill_candidates
            .push(candidate(graph, 2048, 1024));
        reports[2]
            .prefill_candidates
            .push(candidate("prefill4096", 4096, 4096));
        reports[3]
            .prefill_candidates
            .push(candidate("terminal_prefill1024", 1024, 900));
        // Rank 3's one-rank piggyback does not make it eligible for a packed launch.
        reports[3].packed_prefill_candidates.push(candidate(
            "terminal_packed_prefill4x1024",
            1024,
            900,
        ));

        let packed = Some(ElectedDpEpPrefill::Packed {
            graph: graph.into(),
            local_live_tokens: vec![2048, 1024, 0, 0],
        });
        reports[3].prefill_bypassed = DP_EP_PREFILL_BYPASS_CAP - 1;
        assert_eq!(elect_dp_ep_prefill(&reports, 0), packed);
        reports[3].prefill_bypassed = DP_EP_PREFILL_BYPASS_CAP;
        assert_eq!(
            elect_dp_ep_prefill(&reports, 0),
            Some(ElectedDpEpPrefill::Single {
                graph: "terminal_prefill1024".into(),
                capacity: 1024,
                complete: true,
                local_live_tokens: vec![0, 0, 0, 900],
            })
        );
        assert_eq!(elect_dp_ep_prefill(&reports, 2048), packed);
        for r in &mut reports {
            r.continuous = false;
        }
        assert_eq!(elect_dp_ep_prefill(&reports, 0), packed);
        for r in &mut reports {
            r.continuous = true;
        }

        // If packed can serve *any* capped owner, it retains priority.
        reports[1].prefill_bypassed = DP_EP_PREFILL_BYPASS_CAP;
        assert_eq!(elect_dp_ep_prefill(&reports, 0), packed);
        // Even a faster unrelated native single (4096 / 1022 vs 2048 / 540)
        // must not displace packed when neither can serve the only capped rank.
        reports[1].prefill_bypassed = 0;
        reports[3].prefill_candidates.clear();
        reports[0].packed_prefill.as_mut().unwrap().tokens = 1024;
        assert_eq!(
            elect_dp_ep_prefill(&reports, 0),
            Some(ElectedDpEpPrefill::Packed {
                graph: graph.into(),
                local_live_tokens: vec![1024, 1024, 0, 0],
            })
        );
    }

    #[test]
    fn continuous_cross_class_prefill_compares_fleet_rates() {
        let mut reports = vec![continuous_spec_report(0); 4];
        let graph = "packed_prefill4x4096";
        reports[0].packed_prefill = Some(DpEpPackedPrefill {
            graph: graph.into(),
            batch: 4,
            capacity: 4096,
            tokens: 4096,
        });
        for r in &mut reports[1..] {
            r.prefill_candidates.push(DpEpPrefillCandidate {
                graph: "terminal_prefill1024".into(),
                capacity: 1024,
                tokens: 900,
                complete: true,
                native: true,
            });
        }
        let packed = Some(ElectedDpEpPrefill::Packed {
            graph: graph.into(),
            local_live_tokens: vec![4096, 0, 0, 0],
        });
        // 2700 / 477 beats 4096 / 1022, although no individual single does.
        let single = Some(ElectedDpEpPrefill::Single {
            graph: "terminal_prefill1024".into(),
            capacity: 1024,
            complete: true,
            local_live_tokens: vec![0, 900, 900, 900],
        });
        assert_eq!(elect_dp_ep_prefill(&reports, 0), single);
        assert_eq!(elect_dp_ep_prefill(&reports, 4096), packed);
        for r in &mut reports {
            r.continuous = false;
        }
        assert_eq!(elect_dp_ep_prefill(&reports, 0), packed);
        for r in &mut reports {
            r.continuous = true;
        }

        // Even a faster capped single cannot displace a capped packed owner.
        reports[1].prefill_bypassed = DP_EP_PREFILL_BYPASS_CAP;
        reports[0].prefill_bypassed = DP_EP_PREFILL_BYPASS_CAP;
        assert_eq!(elect_dp_ep_prefill(&reports, 0), packed);
        reports[0].prefill_bypassed = 0;
        reports[1].prefill_bypassed = 0;

        // Upcasts can join but not nominate a single graph.
        reports[2].prefill_candidates[0].native = false;
        reports[3].prefill_candidates[0].native = false;
        assert_eq!(elect_dp_ep_prefill(&reports, 0), single);
        reports[1].prefill_candidates[0].native = false;
        assert_eq!(elect_dp_ep_prefill(&reports, 0), packed);
    }

    #[test]
    fn continuous_cross_class_prefill_prices_completion_and_keeps_packed_ties() {
        let mut reports = vec![continuous_spec_report(0); 4];
        let graph = "terminal_packed_prefill4x512";
        reports[0].packed_prefill = Some(DpEpPackedPrefill {
            graph: graph.into(),
            batch: 4,
            capacity: 512,
            tokens: 390,
        });
        for (r, n) in reports[1..].iter_mut().zip([100, 100, 33]) {
            r.prefill_candidates.push(DpEpPrefillCandidate {
                graph: "prefill128".into(),
                capacity: 128,
                tokens: n,
                complete: true,
                native: true,
            });
        }
        // Both launches include the head. 390 / 390 ties 233 / 233,
        // even though the unprefixed complete graph serves more owners.
        assert_eq!(
            elect_dp_ep_prefill(&reports, 0),
            Some(ElectedDpEpPrefill::Packed {
                graph: graph.into(),
                local_live_tokens: vec![390, 0, 0, 0],
            })
        );
        reports[0].packed_prefill.as_mut().unwrap().tokens -= 1;
        assert_eq!(
            elect_dp_ep_prefill(&reports, 0),
            Some(ElectedDpEpPrefill::Single {
                graph: "prefill128".into(),
                capacity: 128,
                complete: true,
                local_live_tokens: vec![0, 100, 100, 33],
            })
        );
    }

    #[test]
    fn continuous_single_prefill_prefers_four_rank_terminal_1024_and_honors_bypass_cap() {
        // Rank 0 has one 2048-token encoder chunk (2048 / 54.0 = 37.9 tok/ms);
        // ranks 1..3 each have a 900-token terminal suffix (2700 / 47.7 = 56.6 tok/ms).
        let mut reports = vec![continuous_spec_report(4); 4];
        reports[0].prefill_candidates.push(DpEpPrefillCandidate {
            graph: "prefill2048".into(),
            tokens: 2048,
            capacity: 2048,
            native: true,
            complete: false,
        });
        for r in &mut reports[1..] {
            r.prefill_candidates.push(DpEpPrefillCandidate {
                graph: "terminal_prefill1024".into(),
                tokens: 900,
                capacity: 1024,
                native: true,
                complete: true,
            });
        }

        let elected = elect_dp_ep_prefill(&reports, 0).expect("single prefill");
        assert_eq!(
            elected,
            ElectedDpEpPrefill::Single {
                graph: "terminal_prefill1024".into(),
                capacity: 1024,
                complete: true,
                local_live_tokens: vec![0, 900, 900, 900],
            }
        );

        // Once rank 0 hits the bypass cap, rate election serves rank 0 next so
        // no rank can starve under a continuous stream of higher-rate siblings.
        reports[0].prefill_bypassed = DP_EP_PREFILL_BYPASS_CAP;
        let anti_starve = elect_dp_ep_prefill(&reports, 0).expect("starved rank served");
        assert_eq!(
            anti_starve,
            ElectedDpEpPrefill::Single {
                graph: "prefill2048".into(),
                capacity: 2048,
                complete: false,
                local_live_tokens: vec![2048, 0, 0, 0],
            }
        );
    }

    #[test]
    fn coalescing_and_interleaving_gates_zero_delay_on_c1_c8_and_bound_wait_at_c16_plus() {
        // C1: no decode lanes ready -> never defer.
        let mut c1 = vec![continuous_spec_report(0); 4];
        c1[0].prefill_candidates.push(DpEpPrefillCandidate {
            graph: "terminal_prefill512".into(),
            tokens: 400,
            capacity: 512,
            native: true,
            complete: true,
        });
        assert!(!should_defer_continuous_prefill(&c1, 1, 0));

        // C4/C8 (total decode < 8): no coalescing hold, but streak cap still interleaves.
        let mut c8 = vec![continuous_spec_report(1); 4];
        c8[0].prefill_candidates.push(DpEpPrefillCandidate {
            graph: "terminal_prefill512".into(),
            tokens: 400,
            capacity: 512,
            native: true,
            complete: true,
        });
        assert!(!should_defer_continuous_prefill(&c8, 1, 0));
        c8[0].prefill_streak = DP_EP_MAX_PREFILL_STREAK;
        assert!(should_defer_continuous_prefill(&c8, 4, 0));

        // C16+ (total decode >= 8): hold one or two owners up to the coalescing
        // decode-round cap; release immediately once >= 3 ranks join or the
        // budget elapses.
        let mut c32 = vec![continuous_spec_report(8); 4];
        c32[0].prefill_candidates.push(DpEpPrefillCandidate {
            graph: "terminal_prefill1024".into(),
            tokens: 700,
            capacity: 1024,
            native: true,
            complete: true,
        });
        assert!(should_defer_continuous_prefill(&c32, 1, 0));
        c32[0].prefill_waited = 1;
        assert!(should_defer_continuous_prefill(&c32, 1, 0));
        assert!(should_defer_continuous_prefill(&c32, 2, 0));
        assert!(!should_defer_continuous_prefill(&c32, 3, 0));

        c32[0].prefill_waited = DP_EP_COALESCE_SINGLE_OWNER_DECODE_ROUNDS;
        assert!(!should_defer_continuous_prefill(&c32, 1, 0));
        c32[0].prefill_waited = DP_EP_COALESCE_MAX_DECODE_ROUNDS;
        assert!(!should_defer_continuous_prefill(&c32, 2, 0));

        // Heterogeneous decisions do not use this homogeneous deferral path.
        c32[0].prefill_waited = 0;
        c32[0].prefill_streak = DP_EP_MAX_PREFILL_STREAK;
        assert!(!should_defer_continuous_prefill(&c32, 1, 2048));
    }

    /// A lone returning turn and a two-owner pair both wait at most two decode
    /// rounds before launching, bounding TTFT while giving sibling ranks two
    /// decode rounds to join into a multi-owner prefill wave.
    #[test]
    fn lone_returning_turn_and_pair_bound_coalescing_wait_to_two_decode_rounds() {
        let candidate = || DpEpPrefillCandidate {
            graph: "terminal_prefill1024".into(),
            tokens: 700,
            capacity: 1024,
            native: true,
            complete: true,
        };
        // C64 shape: 16 spec lanes on every rank, leaving one owner ready.
        let mut reports = vec![continuous_spec_report(16); 4];
        reports[0].spec_lanes = 15;
        reports[0].prefill_candidates.push(candidate());

        // Rounds 0 and 1: hold for a sibling return.
        assert!(should_defer_continuous_prefill(&reports, 1, 0));
        reports[0].prefill_waited = 1;
        assert!(should_defer_continuous_prefill(&reports, 1, 0));
        // Round 2: lone owner releases at the two-round cap.
        reports[0].prefill_waited = DP_EP_COALESCE_SINGLE_OWNER_DECODE_ROUNDS;
        assert!(!should_defer_continuous_prefill(&reports, 1, 0));

        // A sibling returned during the hold: the pair shares the same two-round cap.
        reports[1].prefill_candidates.push(candidate());
        reports[0].prefill_waited = 0;
        reports[1].prefill_waited = 0;
        assert!(should_defer_continuous_prefill(&reports, 2, 0));
        reports[0].prefill_waited = 1;
        assert!(should_defer_continuous_prefill(&reports, 2, 0));
        reports[0].prefill_waited = DP_EP_COALESCE_MAX_DECODE_ROUNDS;
        assert!(!should_defer_continuous_prefill(&reports, 2, 0));
    }

    /// Paired `--release` measurement harness: drive the production decision
    /// round by round for the lone C64 returning turn and print the deferred
    /// decode rounds. The identical test body is run on the unmodified base to
    /// quote the before/after number; the assertion is the invariant, not the
    /// policy value.
    #[test]
    fn coalescing_hold_rounds_for_the_c64_lone_returning_turn() {
        let mut reports = vec![continuous_spec_report(16); 4];
        reports[0].spec_lanes = 15;
        reports[0].prefill_candidates.push(DpEpPrefillCandidate {
            graph: "terminal_prefill1024".into(),
            tokens: 700,
            capacity: 1024,
            native: true,
            complete: true,
        });
        let mut deferred = 0usize;
        while should_defer_continuous_prefill(&reports, 1, 0) {
            deferred += 1;
            reports[0].prefill_waited = reports[0].prefill_waited.saturating_add(1);
            assert!(
                deferred <= DP_EP_COALESCE_MAX_DECODE_ROUNDS,
                "coalescing must release by the maximum budget"
            );
        }
        println!("C64 lone-owner deferred decode rounds = {deferred}");

        // Decision-path cost: a single branch on the owner count, measured so
        // the policy change cannot hide a per-boundary CPU regression.
        let reports = vec![continuous_spec_report(16); 4];
        let start = std::time::Instant::now();
        let mut sink = 0usize;
        for _ in 0..2_000_000 {
            sink += usize::from(should_defer_continuous_prefill(&reports, 1, 0));
        }
        let elapsed = start.elapsed();
        println!(
            "decision ns = {:.2} (sink {sink})",
            elapsed.as_nanos() as f64 / 2_000_000.0
        );
    }

    #[test]
    fn interleaving_streak_cap_is_occupancy_sensitive() {
        let reports = |active_ranks: usize, prefill_streak: usize, spec_lanes: usize| {
            let mut reports = vec![continuous_spec_report(spec_lanes); 4];
            for r in &mut reports[..active_ranks] {
                r.prefill_streak = prefill_streak;
                // Sixteen decode lanes enable coalescing; exhaust its wait budget
                // so these assertions isolate the occupancy-sensitive streak cap.
                r.prefill_waited = DP_EP_COALESCE_MAX_DECODE_ROUNDS;
                r.prefill_candidates.push(DpEpPrefillCandidate {
                    graph: "terminal_prefill1024".into(),
                    tokens: 700,
                    capacity: 1024,
                    native: true,
                    complete: true,
                });
            }
            reports
        };

        let single = reports(1, 1, 4);
        assert!(should_defer_continuous_prefill(&single, 1, 0));

        for active_ranks in [2, 3] {
            let multi = reports(active_ranks, 1, 4);
            assert!(!should_defer_continuous_prefill(&multi, active_ranks, 0));
        }

        let multi_capped = reports(2, DP_EP_MAX_PREFILL_STREAK, 4);
        assert!(should_defer_continuous_prefill(&multi_capped, 2, 0));

        let no_decode = reports(1, 1, 0);
        assert!(!should_defer_continuous_prefill(&no_decode, 1, 0));
        assert!(!should_defer_continuous_prefill(&single, 1, 2048));

        let mut closed = single.clone();
        for report in &mut closed {
            report.continuous = false;
        }
        assert!(!should_defer_continuous_prefill(&closed, 1, 0));
    }

    #[test]
    fn four_rank_world_coalesces_returning_turns_and_interleaves_decode() {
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
                .expect("DP4-EP4 contract"),
            )
            .expect("install DP4-EP4");

        let agree = |reports: Vec<DpEpRankStepReport>| {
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
            for rank in 1..4 {
                assert_eq!(decisions[rank], decisions[0]);
            }
            decisions.into_iter().next().unwrap()
        };

        let mk_cand = |graph: &str, tokens: usize, capacity: usize| DpEpPrefillCandidate {
            graph: graph.to_string(),
            tokens,
            capacity,
            native: true,
            complete: graph.starts_with("terminal_"),
        };

        // Step 1: 16 decoding lanes across 4 ranks, only rank 0 has a ready prefill.
        // Coalescing defers the 1-rank prefill so decode runs across all 4 GPUs.
        let mut step1 = vec![continuous_spec_report(4); 4];
        for r in &mut step1 {
            r.generation = 1;
        }
        step1[0]
            .prefill_candidates
            .push(mk_cand("terminal_prefill1024", 700, 1024));
        let d1 = agree(step1);
        assert_eq!(d1.kind, DpEpStepKind::Speculative);

        // Step 2: ranks 1 and 2 finish a turn and enter prefill during that decode
        // round -> 3 active ranks immediately coalesce into one shared prefill!
        let mut step2 = vec![continuous_spec_report(4); 4];
        for r in &mut step2 {
            r.generation = 1;
        }
        step2[0].prefill_waited = 1;
        step2[0]
            .prefill_candidates
            .push(mk_cand("terminal_prefill1024", 700, 1024));
        step2[1]
            .prefill_candidates
            .push(mk_cand("terminal_prefill1024", 650, 1024));
        step2[2]
            .prefill_candidates
            .push(mk_cand("terminal_prefill1024", 600, 1024));
        let d2 = agree(step2);
        assert_eq!(d2.kind, DpEpStepKind::Prefill);
        assert_eq!(d2.graph, "terminal_prefill1024");
        assert_eq!(d2.active_ranks, vec![true, true, true, false]);

        // Step 3: one active prefill rank yields after one consecutive prefill.
        // Exhaust rank 0's coalescing wait so every rank observes the
        // single-owner interleave decision rather than another coalescing hold.
        let mut step3 = vec![continuous_spec_report(4); 4];
        for r in &mut step3 {
            r.generation = 1;
            r.prefill_streak = 1;
        }
        step3[0].prefill_waited = DP_EP_COALESCE_MAX_DECODE_ROUNDS;
        step3[0]
            .prefill_candidates
            .push(mk_cand("terminal_prefill1024", 700, 1024));
        let d3 = agree(step3);
        assert_eq!(d3.kind, DpEpStepKind::Speculative);

        // Step 4: after 2 consecutive prefill steps (`prefill_streak == 2`),
        // even a 4-rank prefill yields one interleaved decode round to bound ITL.
        let mut step4 = vec![continuous_spec_report(4); 4];
        for r in &mut step4 {
            r.generation = 1;
            r.prefill_streak = DP_EP_MAX_PREFILL_STREAK;
            r.prefill_candidates
                .push(mk_cand("prefill2048", 2048, 2048));
        }
        let d4 = agree(step4);
        assert_eq!(d4.kind, DpEpStepKind::Speculative);

        // Two encoder owners and two terminal owners already have work. They
        // cannot join the same graph just by waiting through another decode.
        let mut split = vec![continuous_spec_report(8); 4];
        for (rank, report) in split.iter_mut().enumerate() {
            report.generation = 1;
            let cand = if rank < 2 {
                mk_cand("prefill2048", 2048, 2048)
            } else {
                mk_cand("terminal_prefill1024", 900, 1024)
            };
            report.prefill_candidates.push(cand);
        }
        let d5 = agree(split.clone());
        assert_eq!(d5.kind, DpEpStepKind::Prefill);
        assert_eq!(d5.active_ranks, vec![true, true, false, false]);
        split[3].prefill_candidates.clear();
        assert_eq!(agree(split).kind, DpEpStepKind::Speculative);
    }

    #[test]
    fn hetero_prefill_only_coalesces_masked_c64_and_never_defers_live_riders() {
        use crate::rank_group::{DpEpRankAction, DpEpStepKind, RankWorld};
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
                .and_then(|c| c.with_ep_hetero_recv_tokens(2048))
                .expect("DP4-EP4 hetero contract"),
            )
            .expect("install DP4-EP4 hetero");

        let agree = |reports: Vec<DpEpRankStepReport>| {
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
            for rank in 1..4 {
                assert_eq!(decisions[rank], decisions[0]);
            }
            decisions.into_iter().next().unwrap()
        };

        let ladder: Arc<[crate::mtp_serve::NamedSpecGraph]> =
            Arc::from([crate::mtp_serve::NamedSpecGraph {
                name: "packed-verify16x8-drafts7-tokens128".into(),
                graph: ember_core::mtp::SpecGraph {
                    batch: 16,
                    width: 8,
                    drafts: 7,
                    packed: 128,
                },
                device_prefix: true,
                draft_bindings: false,
                state_rows_per_request: 8,
                draft_cursor_lag: None,
            }]);
        let mk_cand = |graph: &str, tokens: usize, capacity: usize| DpEpPrefillCandidate {
            graph: graph.to_string(),
            tokens,
            capacity,
            native: true,
            complete: graph.starts_with("terminal_"),
        };
        let mk_masked_c64 = || {
            let mut reports = vec![continuous_spec_report(16); 4];
            for r in &mut reports {
                r.generation = 1;
                r.split_tokens = 128;
                r.max_split_tokens = 128;
                r.masked_verifiers = Some(Arc::clone(&ladder));
                r.native_masked_spec = true;
                r.spec_width_one_graph = Some("speculative16x1".into());
                r.zero_live_full_main_graph = Some("prefill128".into());
                r.zero_live_encoder_graph = Some("prefill512".into());
            }
            reports
        };

        // 1. C64 masked split decode on a hetero_cap=2048 package: rank 0 offers
        //    `terminal_prefill256`, while siblings 1..3 are tool-masked so
        //    `SpecWidthOne` cannot ride. Coalescing must defer the 1-rank prefill
        //    for up to `DP_EP_COALESCE_MAX_DECODE_ROUNDS` decode rounds instead
        //    of running `HeteroMain` with 3 idle `ZeroLive` GPUs!
        let mut step1 = mk_masked_c64();
        step1[0]
            .prefill_candidates
            .push(mk_cand("terminal_prefill256", 230, 256));
        let d1 = agree(step1.clone());
        assert_eq!(d1.kind, DpEpStepKind::Speculative);
        assert_eq!(d1.graph, "packed-verify16x8-drafts7-tokens128");

        // 2. Once 2 more ranks join (3 active prefill owners >= min_coalesce_ranks(4)=3),
        //    the fleet immediately launches a coalesced multi-rank prefill!
        let mut step2 = step1.clone();
        step2[0].prefill_waited = 1;
        step2[1]
            .prefill_candidates
            .push(mk_cand("terminal_prefill256", 200, 256));
        step2[2]
            .prefill_candidates
            .push(mk_cand("terminal_prefill256", 210, 256));
        let d2 = agree(step2);
        assert_eq!(d2.kind, DpEpStepKind::HeteroMain);
        assert_eq!(d2.active_ranks, vec![true, true, true, false]);

        // 3. Once `prefill_waited` reaches `DP_EP_COALESCE_MAX_DECODE_ROUNDS`, even
        //    a lone 1-rank masked prefill releases immediately (bounded TTFT).
        let mut step3 = step1.clone();
        step3[0].prefill_waited = DP_EP_COALESCE_MAX_DECODE_ROUNDS;
        let d3 = agree(step3);
        assert_eq!(d3.kind, DpEpStepKind::HeteroMain);
        assert_eq!(d3.active_ranks, vec![true, false, false, false]);

        // 4. A 1-rank `PackedPrefill` on `hetero_cap=2048` (`hetero == None`)
        //    also coalesces while masked C64 lanes decode.
        let mut packed = mk_masked_c64();
        packed[0].packed_prefill = Some(DpEpPackedPrefill {
            graph: "terminal_packed_prefill4x1024".into(),
            batch: 4,
            capacity: 1024,
            tokens: 600,
        });
        assert_eq!(agree(packed).kind, DpEpStepKind::Speculative);

        // 5. Light traffic (C4: total_decode = 4 < DP_EP_COALESCE_MIN_DECODE_LANES = 8)
        //    keeps zero coalescing delay even when masked.
        let mut c4 = mk_masked_c64();
        for r in &mut c4 {
            r.spec_lanes = 1;
            r.split_tokens = 8;
        }
        c4[0]
            .prefill_candidates
            .push(mk_cand("terminal_prefill256", 230, 256));
        let d_c4 = agree(c4);
        assert_eq!(d_c4.kind, DpEpStepKind::HeteroMain);
        assert_eq!(d_c4.active_ranks, vec![true, false, false, false]);

        // 6. Unmasked C64 where sibling ranks would be downgraded from multi-token
        //    speculation (`spec_width == 8` / `split_tokens == 128`) to `SpecWidthOne`:
        //    coalescing defers rounds 0..2 behind W8 decode, then launches `HeteroMain`
        //    with `SpecWidthOne` riders once the wait cap elapses. Un-downgraded
        //    width-1 (`spec_width == 1, split_tokens == 16`) or dense `Decode` riders
        //    are never deferred.
        let mut unmasked = mk_masked_c64();
        for r in &mut unmasked {
            r.masked_verifiers = None;
            r.native_masked_spec = false;
        }
        unmasked[0]
            .prefill_candidates
            .push(mk_cand("terminal_prefill256", 230, 256));
        assert_eq!(agree(unmasked.clone()).kind, DpEpStepKind::Speculative);
        unmasked[0].prefill_waited = 1;
        assert_eq!(agree(unmasked.clone()).kind, DpEpStepKind::Speculative);
        unmasked[0].prefill_waited = DP_EP_COALESCE_SINGLE_OWNER_DECODE_ROUNDS;
        let d_unmasked = agree(unmasked.clone());
        assert_eq!(d_unmasked.kind, DpEpStepKind::HeteroMain);
        assert_eq!(d_unmasked.active_ranks, vec![true, true, true, true]);
        assert!(matches!(
            d_unmasked.per_rank_actions[1],
            DpEpRankAction::SpecWidthOne(_)
        ));

        // 7. Un-downgraded width-1 speculative riders (`spec_width == 1` and
        //    `split_tokens <= spec_lanes`) launch `HeteroMain` immediately at wait 0.
        let mut w1_only = unmasked.clone();
        w1_only[0].prefill_waited = 0;
        for r in &mut w1_only {
            r.spec_width = 1;
            r.spec_packed = r.spec_lanes;
            r.split_tokens = r.spec_lanes;
        }
        let d_w1 = agree(w1_only);
        assert_eq!(d_w1.kind, DpEpStepKind::HeteroMain);
        assert!(matches!(
            d_w1.per_rank_actions[1],
            DpEpRankAction::SpecWidthOne(_)
        ));

        // 8. Full-rate dense `Decode` riders are never deferred even at wait 0.
        let mut dense = unmasked.clone();
        dense[0].prefill_waited = 0;
        for r in &mut dense[1..] {
            r.spec_lanes = 0;
            r.spec_graph = None;
            r.spec_width_one_graph = None;
            r.decode_lanes = 16;
            r.decode_tokens = 16;
            r.decode_graph = Some("decode16".into());
        }
        let d_dense = agree(dense);
        assert_eq!(d_dense.kind, DpEpStepKind::HeteroMain);
        assert!(matches!(
            d_dense.per_rank_actions[1],
            DpEpRankAction::Decode(_)
        ));

        // 9. Low-load C1–C8 (`total_decode = 6 < DP_EP_COALESCE_MIN_DECODE_LANES`)
        //    stays unchanged even after a prefill-only step (`prefill_streak = 1`):
        //    streak interleaving applies only to prefill-only steps, not
        //    `SpecWidthOne` riders.
        let mut c6_streak = unmasked;
        c6_streak[0].spec_lanes = 0;
        c6_streak[0].spec_graph = None;
        c6_streak[0].spec_width_one_graph = None;
        c6_streak[0].split_tokens = 0;
        c6_streak[0].prefill_waited = 0;
        c6_streak[0].prefill_streak = 1;
        c6_streak[0].prefill_candidates.clear();
        c6_streak[0]
            .prefill_candidates
            .push(mk_cand("terminal_prefill512", 512, 512));
        for r in &mut c6_streak[1..] {
            r.spec_lanes = 2;
            r.spec_width = 8;
            r.spec_packed = 16;
            r.split_tokens = 8;
            r.prefill_streak = 1;
            r.spec_width_one_graph = Some("speculative8x1".into());
        }
        let d_c6 = agree(c6_streak);
        assert_eq!(d_c6.kind, DpEpStepKind::HeteroMain);
        assert_eq!(d_c6.active_ranks, vec![true, true, true, true]);
        assert!(matches!(
            d_c6.per_rank_actions[1],
            DpEpRankAction::SpecWidthOne(_)
        ));
    }

    #[test]
    fn hetero_continuous_single_prefers_full_main_decode_overlap_and_honors_bypass_cap() {
        let mut reports = vec![continuous_spec_report(16); 4];
        for r in &mut reports {
            r.spec_width_one_graph = Some("speculative16x1".into());
            r.zero_live_full_main_graph = Some("decode1".into());
            r.zero_live_encoder_graph = Some("prefill128".into());
        }
        // Rank 0 offers a wide EncoderOnly chunk (`prefill2048`, `complete = false`)
        // while Ranks 1..3 offer smaller FullMainOnly terminal suffixes.
        reports[0].prefill_candidates.push(DpEpPrefillCandidate {
            graph: "prefill2048".into(),
            tokens: 2048,
            capacity: 2048,
            native: true,
            complete: false,
        });
        for r in &mut reports[1..] {
            r.prefill_candidates.push(DpEpPrefillCandidate {
                graph: "terminal_prefill1024".into(),
                tokens: 800,
                capacity: 1024,
                native: true,
                complete: true,
            });
        }

        // 1. With active decode lanes and `hetero_cap = 8192`, FullMainOnly
        //    (`complete = true`) wins so sibling decode overlaps instead of
        //    forcing Ranks 1..3 ZeroLive behind Rank 0's EncoderOnly chunk.
        let elected = elect_dp_ep_prefill(&reports, 8192).expect("full-main phase wins");
        assert!(matches!(
            elected,
            ElectedDpEpPrefill::Single {
                ref graph,
                complete: true,
                ..
            } if graph == "terminal_prefill1024"
        ));

        // 2. Once Rank 0 hits `DP_EP_PREFILL_BYPASS_CAP`, its EncoderOnly chunk
        //    takes priority so long cold prefixes never starve.
        reports[0].prefill_bypassed = DP_EP_PREFILL_BYPASS_CAP;
        let starved = elect_dp_ep_prefill(&reports, 8192).expect("starved encoder wins");
        assert!(matches!(
            starved,
            ElectedDpEpPrefill::Single {
                ref graph,
                complete: false,
                ..
            } if graph == "prefill2048"
        ));

        // 3. When both phases have a starved owner, FullMainOnly still breaks
        //    the tie cleanly under active decode.
        reports[1].prefill_bypassed = DP_EP_PREFILL_BYPASS_CAP;
        let both_starved = elect_dp_ep_prefill(&reports, 8192).expect("both starved");
        assert!(matches!(
            both_starved,
            ElectedDpEpPrefill::Single { complete: true, .. }
        ));

        // 4. With no runnable decode lanes (initial cold burst) or closed waves,
        //    widest-capacity-wins is preserved.
        for r in &mut reports {
            r.prefill_bypassed = 0;
            r.spec_lanes = 0;
            r.spec_graph = None;
        }
        let no_decode = elect_dp_ep_prefill(&reports, 8192).expect("no decode widest wins");
        assert!(matches!(
            no_decode,
            ElectedDpEpPrefill::Single {
                ref graph,
                complete: false,
                ..
            } if graph == "prefill2048"
        ));

        let mut closed = vec![continuous_spec_report(16); 4];
        for r in &mut closed {
            r.continuous = false;
        }
        closed[0].prefill_candidates.push(DpEpPrefillCandidate {
            graph: "prefill2048".into(),
            tokens: 2048,
            capacity: 2048,
            native: true,
            complete: false,
        });
        closed[1].prefill_candidates.push(DpEpPrefillCandidate {
            graph: "terminal_prefill1024".into(),
            tokens: 800,
            capacity: 1024,
            native: true,
            complete: true,
        });
        let closed_win = elect_dp_ep_prefill(&closed, 8192).expect("closed widest wins");
        assert!(matches!(
            closed_win,
            ElectedDpEpPrefill::Single {
                ref graph,
                complete: false,
                ..
            } if graph == "prefill2048"
        ));
    }

    #[test]
    fn update_hetero_prefill_counters_tracks_bypassed_and_decode_only_steps() {
        let mk_decision = |actions: Vec<DpEpRankAction>| DpEpStepDecision {
            kind: DpEpStepKind::HeteroMain,
            generation: 1,
            world_step: 1,
            graph: "hetero".into(),
            per_rank_actions: actions,
            local_live_tokens: vec![2048, 0, 16, 0],
            active_ranks: vec![true, false, true, false],
            fingerprint: ember_cuda::BatchFingerprint::unshaped(),
            split_midpoint_verify: None,
            hetero_parked_decode: 0,
            fleet_live_lanes: 0,
            hetero_split: None,
            cp_prefill: None,
        };

        // Prefill HeteroMain: rank 0 ran prefill, rank 1 sat ZeroLive with a
        // ready prefill, rank 2 ran SpecWidthOne with a ready prefill, rank 3
        // had no local prefill.
        let prefill_step = mk_decision(vec![
            DpEpRankAction::Prefill("prefill2048".into()),
            DpEpRankAction::ZeroLive("prefill128".into()),
            DpEpRankAction::SpecWidthOne("speculative16x1".into()),
            DpEpRankAction::ZeroLive("prefill128".into()),
        ]);

        let (mut w0, mut b0) = (2, 1);
        update_hetero_prefill_counters(&prefill_step, 0, true, &mut w0, &mut b0);
        assert_eq!((w0, b0), (0, 0));

        let (mut w1, mut b1) = (1, 1);
        update_hetero_prefill_counters(&prefill_step, 1, true, &mut w1, &mut b1);
        assert_eq!((w1, b1), (1, 2));

        let (mut w2, mut b2) = (0, 0);
        update_hetero_prefill_counters(&prefill_step, 2, true, &mut w2, &mut b2);
        assert_eq!((w2, b2), (0, 1));

        let (mut w3, mut b3) = (3, 2);
        update_hetero_prefill_counters(&prefill_step, 3, false, &mut w3, &mut b3);
        assert_eq!((w3, b3), (0, 0));

        // Decode-only HeteroMain: waiting prefill rank increments `prefill_waited`.
        let decode_step = mk_decision(vec![
            DpEpRankAction::Decode("decode16".into()),
            DpEpRankAction::ZeroLive("decode1".into()),
            DpEpRankAction::Decode("decode4".into()),
            DpEpRankAction::ZeroLive("decode1".into()),
        ]);
        let (mut wd, mut bd) = (0, 1);
        update_hetero_prefill_counters(&decode_step, 1, true, &mut wd, &mut bd);
        assert_eq!((wd, bd), (1, 1));
    }

    fn agree_hetero(
        mut reports: Vec<DpEpRankStepReport>,
        hetero_cap: usize,
    ) -> std::sync::Arc<DpEpStepDecision> {
        use crate::rank_group::RankWorld;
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
                .and_then(|c| c.with_ep_hetero_recv_tokens(hetero_cap))
                .expect("DP4-EP4 hetero contract"),
            )
            .expect("install DP4-EP4 hetero");
        for r in &mut reports {
            if r.generation == 0 {
                r.generation = 1;
            }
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
        for rank in 1..4 {
            assert_eq!(decisions[rank], decisions[0]);
        }
        decisions.into_iter().next().unwrap()
    }

    #[test]
    fn hetero_continuous_full_main_orders_shortest_completing_first_under_active_decode() {
        let mk_cand =
            |graph: &str, tokens: usize, capacity: usize, complete: bool| DpEpPrefillCandidate {
                graph: graph.into(),
                tokens,
                capacity,
                native: true,
                complete,
            };
        let mut reports = vec![continuous_spec_report(16); 4];
        for r in &mut reports {
            r.spec_width_one_graph = Some("speculative16x1".into());
            r.zero_live_full_main_graph = Some("decode1".into());
            r.zero_live_encoder_graph = Some("prefill128".into());
        }
        // Rank 0 offers both `prefill256` and `terminal_prefill2048`; siblings
        // offer `terminal_prefill512`, `terminal_prefill1024`, `terminal_prefill2048`.
        reports[0]
            .prefill_candidates
            .push(mk_cand("terminal_prefill2048", 1800, 2048, true));
        reports[0]
            .prefill_candidates
            .push(mk_cand("prefill256", 200, 256, true));
        reports[1]
            .prefill_candidates
            .push(mk_cand("terminal_prefill2048", 1700, 2048, true));
        reports[1]
            .prefill_candidates
            .push(mk_cand("terminal_prefill512", 400, 512, true));
        reports[2]
            .prefill_candidates
            .push(mk_cand("terminal_prefill1024", 900, 1024, true));
        reports[3]
            .prefill_candidates
            .push(mk_cand("terminal_prefill2048", 1600, 2048, true));

        // 1. Under active decode, FullMainOnly orders ascending by capacity (SJF).
        let elected = elect_dp_ep_prefill(&reports, 8192).expect("SJF winner");
        assert!(matches!(
            elected,
            ElectedDpEpPrefill::Single {
                ref graph,
                capacity: 256,
                complete: true,
                ..
            } if graph == "prefill256"
        ));
        let agreed = agree_hetero(reports.clone(), 8192);
        assert_eq!(agreed.kind, DpEpStepKind::HeteroMain);
        assert_eq!(
            agreed.per_rank_actions,
            vec![
                DpEpRankAction::Prefill("prefill256".into()),
                DpEpRankAction::Prefill("terminal_prefill512".into()),
                DpEpRankAction::Prefill("terminal_prefill1024".into()),
                DpEpRankAction::Prefill("terminal_prefill2048".into()),
            ]
        );

        // 2. EncoderOnly (`complete = false`) stays widest-first even under active decode.
        let mut enc_only = vec![continuous_spec_report(16); 4];
        enc_only[0]
            .prefill_candidates
            .push(mk_cand("prefill512", 512, 512, false));
        enc_only[1]
            .prefill_candidates
            .push(mk_cand("prefill2048", 2048, 2048, false));
        let enc_win = elect_dp_ep_prefill(&enc_only, 8192).expect("encoder widest wins");
        assert!(matches!(
            enc_win,
            ElectedDpEpPrefill::Single {
                ref graph,
                capacity: 2048,
                complete: false,
                ..
            } if graph == "prefill2048"
        ));

        // 3. Cold boot with no runnable decode stays widest-first even for FullMainOnly.
        let mut cold = reports.clone();
        for r in &mut cold {
            r.spec_lanes = 0;
            r.spec_graph = None;
        }
        let cold_win = elect_dp_ep_prefill(&cold, 8192).expect("cold widest wins");
        assert!(matches!(
            cold_win,
            ElectedDpEpPrefill::Single {
                ref graph,
                capacity: 2048,
                complete: true,
                ..
            } if graph == "terminal_prefill2048"
        ));
    }

    #[test]
    fn hetero_continuous_starvation_rescue_crosses_class_and_capacity_with_2_to_1_cadence() {
        let mk_cand =
            |graph: &str, tokens: usize, capacity: usize, complete: bool| DpEpPrefillCandidate {
                graph: graph.into(),
                tokens,
                capacity,
                native: true,
                complete,
            };
        let mut reports = vec![continuous_spec_report(16); 4];
        for r in &mut reports {
            r.prefill_bypassed = 0;
            r.spec_width_one_graph = Some("speculative16x1".into());
            r.zero_live_full_main_graph = Some("decode1".into());
            r.zero_live_encoder_graph = Some("prefill128".into());
        }
        // Rank 0 holds both a fresh FullMainOnly turn and a starved EncoderOnly
        // chunk (`wait = DP_EP_PREFILL_STARVE_STEPS`, `prefill_bypassed = 0`).
        reports[0].prefill_candidates = vec![
            mk_cand("terminal_prefill2048", 1800, 2048, true),
            mk_cand("prefill2048", 2048, 2048, false),
        ];
        reports[0].prefill_candidate_waits = vec![0, DP_EP_PREFILL_STARVE_STEPS];
        for r in &mut reports[1..] {
            r.prefill_candidates = vec![mk_cand("prefill256", 200, 256, true)];
            r.prefill_candidate_waits = vec![0];
        }

        // Exact 2:1 rescue:fast cadence across epoch prefill steps 0..6:
        // steps 0,1,3,4 rescue starved EncoderOnly; steps 2,5 keep the fast lane open.
        for step in 0..6u64 {
            for r in &mut reports {
                r.prefill_epoch_step = step;
            }
            let elected = elect_dp_ep_prefill(&reports, 8192).expect("elected");
            let expect_rescue = (step % DP_EP_PREFILL_RESCUE_PERIOD) != 2;
            assert_eq!(hetero_prefill_rescue_active(&reports), expect_rescue);
            if expect_rescue {
                assert!(matches!(
                    elected,
                    ElectedDpEpPrefill::Single {
                        ref graph,
                        complete: false,
                        ..
                    } if graph == "prefill2048"
                ));
            } else {
                assert!(matches!(
                    elected,
                    ElectedDpEpPrefill::Single {
                        ref graph,
                        complete: true,
                        ..
                    } if graph == "prefill256"
                ));
            }
        }

        // When no unstarved fast work remains, even step % 3 == 2 runs rescue.
        let mut starved_only = reports.clone();
        for r in &mut starved_only {
            r.prefill_epoch_step = 2;
            r.prefill_candidates.clear();
            r.prefill_candidate_waits.clear();
        }
        starved_only[0].prefill_candidates = vec![mk_cand("prefill2048", 2048, 2048, false)];
        starved_only[0].prefill_candidate_waits = vec![DP_EP_PREFILL_STARVE_STEPS + 5];
        starved_only[1].prefill_candidates = vec![mk_cand("prefill256", 200, 256, true)];
        starved_only[1].prefill_candidate_waits = vec![DP_EP_PREFILL_STARVE_STEPS];
        assert!(hetero_prefill_rescue_active(&starved_only));
        assert!(matches!(
            elect_dp_ep_prefill(&starved_only, 8192),
            Some(ElectedDpEpPrefill::Single { ref graph, .. }) if graph == "prefill2048"
        ));

        // Intra-FullMainOnly rescue: starved `terminal_prefill2048` preempts
        // fresh `prefill256` on rescue slots, and yields on fast slots.
        let mut fm_reports = vec![continuous_spec_report(16); 4];
        fm_reports[0].prefill_candidates = vec![
            mk_cand("prefill256", 200, 256, true),
            mk_cand("terminal_prefill2048", 1800, 2048, true),
        ];
        fm_reports[0].prefill_candidate_waits = vec![0, DP_EP_PREFILL_STARVE_STEPS];
        for r in &mut fm_reports {
            r.prefill_epoch_step = 0;
        }
        assert!(matches!(
            elect_dp_ep_prefill(&fm_reports, 8192),
            Some(ElectedDpEpPrefill::Single { ref graph, .. }) if graph == "terminal_prefill2048"
        ));
        for r in &mut fm_reports {
            r.prefill_epoch_step = 2;
        }
        assert!(matches!(
            elect_dp_ep_prefill(&fm_reports, 8192),
            Some(ElectedDpEpPrefill::Single { ref graph, .. }) if graph == "prefill256"
        ));
    }

    #[test]
    fn hetero_rescue_wave_preempts_packed_prefill_only_when_single_is_older() {
        let mk_cand =
            |graph: &str, tokens: usize, capacity: usize, complete: bool| DpEpPrefillCandidate {
                graph: graph.into(),
                tokens,
                capacity,
                native: true,
                complete,
            };
        let mut reports = vec![continuous_spec_report(16); 4];
        for r in &mut reports {
            r.spec_width_one_graph = Some("speculative16x1".into());
            r.zero_live_full_main_graph = Some("decode1".into());
            r.zero_live_encoder_graph = Some("prefill128".into());
        }
        reports[0].packed_prefill = Some(DpEpPackedPrefill {
            graph: "terminal_packed_prefill4x512".into(),
            batch: 4,
            capacity: 512,
            tokens: 256,
        });
        reports[0].packed_prefill_max_wait = 5;
        reports[0].prefill_candidates = vec![mk_cand("prefill2048", 2048, 2048, false)];
        reports[0].prefill_candidate_waits = vec![DP_EP_PREFILL_STARVE_STEPS + 8];

        // 1. Rescue slot + strictly older starved single -> preempts PackedPrefill.
        for r in &mut reports {
            r.prefill_epoch_step = 0;
        }
        assert!(matches!(
            elect_dp_ep_prefill(&reports, 8192),
            Some(ElectedDpEpPrefill::Single {
                ref graph,
                complete: false,
                ..
            }) if graph == "prefill2048"
        ));

        // 2. Fast slot (step % 3 == 2) -> PackedPrefill keeps the fast lane.
        for r in &mut reports {
            r.prefill_epoch_step = 2;
        }
        assert!(matches!(
            elect_dp_ep_prefill(&reports, 8192),
            Some(ElectedDpEpPrefill::Packed { ref graph, .. })
                if graph == "terminal_packed_prefill4x512"
        ));

        // 3. Rescue slot when PackedPrefill is at least as old as the starved
        //    single -> PackedPrefill runs, and Pass 2 sibling ranks honor SJF
        //    for unstarved candidates and rescue for starved candidates.
        for r in &mut reports {
            r.prefill_epoch_step = 1;
        }
        reports[0].packed_prefill_max_wait = DP_EP_PREFILL_STARVE_STEPS + 8;
        reports[1].prefill_candidates = vec![
            mk_cand("terminal_prefill2048", 1800, 2048, true),
            mk_cand("prefill256", 200, 256, true),
        ];
        reports[1].prefill_candidate_waits = vec![0, 0];
        reports[2].prefill_candidates = vec![
            mk_cand("terminal_prefill2048", 1800, 2048, true),
            mk_cand("prefill256", 200, 256, true),
        ];
        reports[2].prefill_candidate_waits = vec![DP_EP_PREFILL_STARVE_STEPS + 4, 0];

        let d = agree_hetero(reports.clone(), 8192);
        assert_eq!(d.kind, DpEpStepKind::HeteroMain);
        assert_eq!(
            d.per_rank_actions[0],
            DpEpRankAction::PackedPrefill("terminal_packed_prefill4x512".into())
        );
        // Rank 1 unstarved -> SJF chooses `prefill256`; Rank 2 starved -> rescues `terminal_prefill2048`.
        assert_eq!(
            d.per_rank_actions[1],
            DpEpRankAction::Prefill("prefill256".into())
        );
        assert_eq!(
            d.per_rank_actions[2],
            DpEpRankAction::Prefill("terminal_prefill2048".into())
        );
    }

    #[test]
    fn try_decide_hetero_prefill_locks_trigger_rank_to_rescued_winner_graph() {
        let mk_cand =
            |graph: &str, tokens: usize, capacity: usize, complete: bool| DpEpPrefillCandidate {
                graph: graph.into(),
                tokens,
                capacity,
                native: true,
                complete,
            };
        let mut reports = vec![continuous_spec_report(16); 4];
        for r in &mut reports {
            r.prefill_epoch_step = 0;
            r.spec_width_one_graph = Some("speculative16x1".into());
            r.zero_live_full_main_graph = Some("decode1".into());
            r.zero_live_encoder_graph = Some("prefill128".into());
        }
        // Rank 0 has both fresh `prefill256` and starved `terminal_prefill2048`.
        reports[0].prefill_candidates = vec![
            mk_cand("prefill256", 200, 256, true),
            mk_cand("terminal_prefill2048", 1800, 2048, true),
        ];
        reports[0].prefill_candidate_waits = vec![0, DP_EP_PREFILL_STARVE_STEPS + 18];
        // Rank 1 has fresh `prefill256`; Rank 2 has starved `prefill256`; Rank 3 has fresh `prefill256`.
        reports[1].prefill_candidates = vec![mk_cand("prefill256", 200, 256, true)];
        reports[1].prefill_candidate_waits = vec![0];
        reports[2].prefill_candidates = vec![mk_cand("prefill256", 200, 256, true)];
        reports[2].prefill_candidate_waits = vec![DP_EP_PREFILL_STARVE_STEPS + 5];
        reports[3].prefill_candidates = vec![mk_cand("prefill256", 200, 256, true)];
        reports[3].prefill_candidate_waits = vec![0];

        // With tight `hetero_cap = 2050`, only Rank 0 (1800) + ONE 200-tok sibling
        // fit: Rank 0 must stay locked to its rescued `terminal_prefill2048` and
        // starved Rank 2 must beat unstarved Ranks 1 and 3 for the leftover budget.
        let d = agree_hetero(reports.clone(), 2050);
        assert_eq!(d.kind, DpEpStepKind::HeteroMain);
        assert_eq!(
            d.per_rank_actions[0],
            DpEpRankAction::Prefill("terminal_prefill2048".into())
        );
        assert_eq!(
            d.per_rank_actions[2],
            DpEpRankAction::Prefill("prefill256".into())
        );
        assert!(!matches!(d.per_rank_actions[1], DpEpRankAction::Prefill(_)));
    }

    #[test]
    fn homogeneous_fleet_election_recognizes_per_candidate_starvation_wait() {
        let mut reports = vec![continuous_spec_report(16); 4];
        for r in &mut reports {
            r.prefill_bypassed = 0;
        }
        // Ranks 0..3 offer a high-rate packed prefill, while Rank 3 also carries
        // an unserviceable starved single-lane `prefill256` (`wait >= cap`).
        for r in &mut reports[..3] {
            r.packed_prefill = Some(DpEpPackedPrefill {
                graph: "terminal_packed_prefill4x512".into(),
                batch: 4,
                capacity: 512,
                tokens: 512,
            });
        }
        reports[3].prefill_candidates.push(DpEpPrefillCandidate {
            graph: "prefill256".into(),
            tokens: 256,
            capacity: 256,
            native: true,
            complete: true,
        });
        reports[3].prefill_candidate_waits = vec![DP_EP_PREFILL_STARVE_STEPS];

        assert!(any_rank_bypass_starved(&reports));
        assert!(matches!(
            elect_dp_ep_prefill(&reports, 0),
            Some(ElectedDpEpPrefill::Single { ref graph, .. }) if graph == "prefill256"
        ));
    }

    #[test]
    fn starved_encoder_chunk_still_coalesces_low_occupancy_while_bypass_starved_releases() {
        let mk_enc = || DpEpPrefillCandidate {
            graph: "prefill2048".into(),
            tokens: 2048,
            capacity: 2048,
            native: true,
            complete: false,
        };
        // Rank 0 carries a starved multi-chunk EncoderOnly cold prompt
        // (`wait >= DP_EP_PREFILL_STARVE_STEPS`, `prefill_bypassed = 0`), while
        // ranks 1..3 are actively decoding with no ready prefill yet.
        let mut reports = vec![continuous_spec_report(32); 4];
        for r in &mut reports {
            r.spec_width_one_graph = Some("speculative32x1".into());
            r.zero_live_full_main_graph = Some("decode1".into());
            r.zero_live_encoder_graph = Some("prefill128".into());
        }
        reports[0].prefill_candidates.push(mk_enc());
        reports[0].prefill_candidate_waits = vec![DP_EP_PREFILL_STARVE_STEPS + 12];

        // Rounds 0 and 1: must coalesce (defer for decode) instead of firing a
        // 1-rank ZeroLive EncoderOnly wave on every remaining chunk.
        assert_eq!(
            agree_hetero(reports.clone(), 12_288).kind,
            DpEpStepKind::Speculative
        );
        reports[0].prefill_waited = 1;
        assert_eq!(
            agree_hetero(reports.clone(), 12_288).kind,
            DpEpStepKind::Speculative
        );

        // Once the coalescing cap elapses (wait == 2), it launches immediately.
        reports[0].prefill_waited = DP_EP_COALESCE_SINGLE_OWNER_DECODE_ROUNDS;
        let launched = agree_hetero(reports.clone(), 12_288);
        assert!(matches!(
            launched.kind,
            DpEpStepKind::Prefill | DpEpStepKind::HeteroMain
        ));

        // Genuine rank-level bypass starvation (`prefill_bypassed >= cap`)
        // still bypasses coalescing immediately at `prefill_waited = 0`.
        reports[0].prefill_waited = 0;
        reports[0].prefill_bypassed = DP_EP_PREFILL_BYPASS_CAP;
        let bypassed = agree_hetero(reports, 12_288);
        assert!(matches!(
            bypassed.kind,
            DpEpStepKind::Prefill | DpEpStepKind::HeteroMain
        ));
    }

    #[test]
    fn starved_packed_and_piggyback_waits_govern_fast_slot_and_preemption() {
        let mk_cand =
            |graph: &str, tokens: usize, capacity: usize, complete: bool| DpEpPrefillCandidate {
                graph: graph.into(),
                tokens,
                capacity,
                native: true,
                complete,
            };
        let mut reports = vec![continuous_spec_report(16); 4];
        for r in &mut reports {
            r.prefill_epoch_step = 2; // fast slot (step % 3 == 2)
            r.spec_width_one_graph = Some("speculative16x1".into());
            r.zero_live_full_main_graph = Some("decode1".into());
            r.zero_live_encoder_graph = Some("prefill128".into());
        }
        // 1. A starved packed trigger (`packed_prefill_max_wait >= 32`) must
        //    NOT count as unstarved fast work for `has_unstarved_fast_prefill`,
        //    so even on `step % 3 == 2` rescue stays active.
        reports[0].packed_prefill = Some(DpEpPackedPrefill {
            graph: "terminal_packed_prefill4x512".into(),
            batch: 4,
            capacity: 512,
            tokens: 256,
        });
        reports[0].packed_prefill_max_wait = DP_EP_PREFILL_STARVE_STEPS;
        reports[1].prefill_candidates = vec![mk_cand("prefill2048", 2048, 2048, false)];
        reports[1].prefill_candidate_waits = vec![DP_EP_PREFILL_STARVE_STEPS + 10];
        assert!(!has_unstarved_fast_prefill(&reports));
        assert!(hetero_prefill_rescue_active(&reports));
        assert!(matches!(
            elect_dp_ep_prefill(&reports, 8192),
            Some(ElectedDpEpPrefill::Single { ref graph, .. }) if graph == "prefill2048"
        ));

        // 2. When a piggyback sibling (rank 2, no local trigger) carries an
        //    even older packed cohort (`packed_prefill_max_wait = 50 > 42`),
        //    the younger starved single (wait = 42) must NOT preempt the
        //    packed collective.
        reports[0].packed_prefill_max_wait = 0;
        reports[2].packed_prefill_candidates.push(mk_cand(
            "terminal_packed_prefill4x512",
            128,
            512,
            true,
        ));
        reports[2].packed_prefill_max_wait = DP_EP_PREFILL_STARVE_STEPS + 18;
        for r in &mut reports {
            r.prefill_epoch_step = 0; // rescue slot
        }
        assert!(matches!(
            elect_dp_ep_prefill(&reports, 8192),
            Some(ElectedDpEpPrefill::Packed { ref graph, .. })
                if graph == "terminal_packed_prefill4x512"
        ));

        // 3. On homogeneous continuous DP-EP (`hetero_cap == 0`), a sole
        //    starved packed trigger (`packed_prefill_max_wait >= 32`,
        //    `prefill_bypassed == 0`, no other packed offers/candidates) must
        //    NOT be displaced by a higher-rate unstarved single-lane prefill
        //    on another rank — matching the general multi-shape packed path.
        let mut homo = vec![continuous_spec_report(16); 4];
        homo[0].packed_prefill = Some(DpEpPackedPrefill {
            graph: "terminal_packed_prefill4x512".into(),
            batch: 4,
            capacity: 512,
            tokens: 256,
        });
        homo[0].packed_prefill_max_wait = DP_EP_PREFILL_STARVE_STEPS;
        homo[1].prefill_candidates = vec![mk_cand("prefill2048", 2048, 2048, false)];
        homo[1].prefill_candidate_waits = vec![0];
        assert!(matches!(
            elect_dp_ep_prefill(&homo, 0),
            Some(ElectedDpEpPrefill::Packed { ref graph, .. })
                if graph == "terminal_packed_prefill4x512"
        ));
    }

    #[test]
    fn kv_watermark_defers_non_completing_single_and_packed_encoder_while_preserving_terminal() {
        let mk_cand =
            |graph: &str, tokens: usize, cap: usize, complete: bool| DpEpPrefillCandidate {
                graph: graph.into(),
                tokens,
                capacity: cap,
                native: true,
                complete,
            };
        let make_enc_reports = |kv_free: usize, waited: usize| {
            let mut reports = vec![continuous_spec_report(32); 4];
            for r in &mut reports {
                r.prefill_waited = waited;
                r.kv_free_pages = kv_free;
                r.kv_capacity_pages = 100;
                r.zero_live_full_main_graph = Some("decode1".into());
                r.zero_live_encoder_graph = Some("prefill128".into());
                r.prefill_candidates
                    .push(mk_cand("prefill2048", 2048, 2048, false));
            }
            reports
        };

        // 1. Healthy KV (10/100 free): full-fleet EncoderOnly launches immediately at wait=0.
        assert!(matches!(
            agree_hetero(make_enc_reports(10, 0), 12_288).kind,
            DpEpStepKind::Prefill | DpEpStepKind::HeteroMain
        ));

        // 2. Above 90% KV watermark (9/100 free) with local decode: defers EncoderOnly
        //    for DP_EP_KV_WATERMARK_DEFER_ROUNDS decode waves so local decoders drain.
        for wait in 0..DP_EP_KV_WATERMARK_DEFER_ROUNDS {
            assert_eq!(
                agree_hetero(make_enc_reports(9, wait), 12_288).kind,
                DpEpStepKind::Speculative,
                "wait={wait} under 90% KV watermark must drain local decode before EncoderOnly"
            );
        }
        // Bounded fairness: once DP_EP_KV_WATERMARK_DEFER_ROUNDS elapses, prefill runs.
        assert!(matches!(
            agree_hetero(make_enc_reports(9, DP_EP_KV_WATERMARK_DEFER_ROUNDS), 12_288).kind,
            DpEpStepKind::Prefill | DpEpStepKind::HeteroMain
        ));

        // 3. Streak cap drops to 1 under the 90% KV watermark (even once waited >= 3).
        let mut tight_streak = make_enc_reports(9, DP_EP_KV_WATERMARK_DEFER_ROUNDS);
        for r in &mut tight_streak {
            r.prefill_streak = 1;
        }
        assert_eq!(
            agree_hetero(tight_streak, 12_288).kind,
            DpEpStepKind::Speculative
        );

        // 4. A kv-tight rank with ZERO local decode does NOT trigger watermark deferral.
        let mut no_local_dec = make_enc_reports(50, 0);
        no_local_dec[0].kv_free_pages = 5;
        no_local_dec[0].spec_lanes = 0;
        no_local_dec[0].spec_graph = None;
        assert!(matches!(
            agree_hetero(no_local_dec, 12_288).kind,
            DpEpStepKind::Prefill | DpEpStepKind::HeteroMain
        ));

        // 5. Completing FullMainOnly single prefills are NOT deferred by the KV watermark.
        let mut complete_tight = make_enc_reports(5, 0);
        for r in &mut complete_tight {
            r.prefill_candidates[0] = mk_cand("terminal_prefill2048", 1800, 2048, true);
        }
        assert!(matches!(
            agree_hetero(complete_tight, 12_288).kind,
            DpEpStepKind::Prefill | DpEpStepKind::HeteroMain
        ));

        // 6. Non-terminal packed_prefill* IS deferred under the 90% KV watermark, while
        //    completing terminal_packed_prefill* launches immediately.
        let mut packed_enc = vec![continuous_spec_report(32); 4];
        for r in &mut packed_enc {
            r.kv_free_pages = 5;
            r.kv_capacity_pages = 100;
            r.zero_live_full_main_graph = Some("decode1".into());
            r.zero_live_encoder_graph = Some("prefill128".into());
            r.packed_prefill = Some(DpEpPackedPrefill {
                graph: "packed_prefill4x4096".into(),
                batch: 4,
                capacity: 4096,
                tokens: 4096,
            });
        }
        assert_eq!(
            agree_hetero(packed_enc.clone(), 12_288).kind,
            DpEpStepKind::Speculative,
            "non-terminal packed_prefill* must defer under 90% KV watermark"
        );
        for r in &mut packed_enc {
            r.packed_prefill.as_mut().unwrap().graph = "terminal_packed_prefill4x4096".into();
        }
        assert!(
            matches!(
                agree_hetero(packed_enc, 12_288).kind,
                DpEpStepKind::PackedPrefill | DpEpStepKind::HeteroMain
            ),
            "completing terminal_packed_prefill* must not defer under EncoderOnly KV watermark"
        );
    }

    #[test]
    fn high_occupancy_non_completing_encoder_yields_after_single_streak_while_low_load_and_complete_keep_cap_two(
    ) {
        let mk_cand =
            |graph: &str, tokens: usize, capacity: usize, complete: bool| DpEpPrefillCandidate {
                graph: graph.into(),
                tokens,
                capacity,
                native: true,
                complete,
            };
        let agree_with_cap = |mut reports: Vec<DpEpRankStepReport>, cap: usize| {
            for r in &mut reports {
                r.generation = 1;
                r.ep_hetero_recv_tokens = cap;
            }
            crate::rank_group::decide_dp_ep_step(&reports)
        };

        // 1. High decode occupancy (`total_decode = 4 * 4 = 16 >= 8`) with
        //    healthy KV: a 4-rank non-completing `EncoderOnly` (`prefill4096`)
        //    wave with `prefill_streak == 1` yields a decode round on BOTH
        //    heterogeneous (`cap = 12288`) and homogeneous (`cap = 0`) worlds.
        let mut high_enc = vec![continuous_spec_report(4); 4];
        for r in &mut high_enc {
            r.kv_free_pages = 80;
            r.kv_capacity_pages = 100;
            r.prefill_streak = 1;
            r.zero_live_full_main_graph = Some("decode1".into());
            r.zero_live_encoder_graph = Some("prefill128".into());
            r.prefill_candidates
                .push(mk_cand("prefill4096", 4096, 4096, false));
        }
        assert_eq!(
            agree_with_cap(high_enc.clone(), 12_288).kind,
            DpEpStepKind::Speculative,
            "hetero high-occupancy EncoderOnly must interleave decode after 1 wave"
        );
        assert_eq!(
            agree_with_cap(high_enc.clone(), 0).kind,
            DpEpStepKind::Speculative,
            "homogeneous high-occupancy EncoderOnly must interleave decode after 1 wave"
        );

        // 1b. Lightweight `<= 1024` non-completing EncoderOnly (`prefill1024`)
        //     under healthy KV keeps `DP_EP_MAX_PREFILL_STREAK = 2` even at
        //     high occupancy (`total_decode = 16 >= 8`).
        let mut light_enc = high_enc;
        for r in &mut light_enc {
            r.prefill_candidates[0] = mk_cand("prefill1024", 1024, 1024, false);
        }
        assert!(
            matches!(
                agree_with_cap(light_enc.clone(), 12_288).kind,
                DpEpStepKind::Prefill | DpEpStepKind::HeteroMain
            ),
            "lightweight prefill1024 (< DP_EP_HEAVY_ENCODER_MIN_CAPACITY) must keep cap 2"
        );
        assert_eq!(agree_with_cap(light_enc, 0).kind, DpEpStepKind::Prefill);

        // 2. Low decode occupancy (`total_decode = 4 * 1 = 4 < 8`, C1-C8) with
        //    healthy KV keeps full `DP_EP_MAX_PREFILL_STREAK = 2` for 4-rank
        //    EncoderOnly on both hetero and homogeneous worlds, while KV-tight
        //    (`9/100` free) still drops the streak cap to 1.
        let mut low_enc = vec![continuous_spec_report(1); 4];
        for r in &mut low_enc {
            r.kv_free_pages = 80;
            r.kv_capacity_pages = 100;
            r.prefill_streak = 1;
            r.zero_live_full_main_graph = Some("decode1".into());
            r.zero_live_encoder_graph = Some("prefill128".into());
            r.prefill_candidates
                .push(mk_cand("prefill4096", 4096, 4096, false));
        }
        assert!(matches!(
            agree_with_cap(low_enc.clone(), 12_288).kind,
            DpEpStepKind::Prefill | DpEpStepKind::HeteroMain
        ));
        assert_eq!(
            agree_with_cap(low_enc.clone(), 0).kind,
            DpEpStepKind::Prefill
        );
        for r in &mut low_enc {
            r.kv_free_pages = 9;
            r.prefill_waited = DP_EP_KV_WATERMARK_DEFER_ROUNDS;
        }
        assert_eq!(
            agree_with_cap(low_enc, 12_288).kind,
            DpEpStepKind::Speculative,
            "KV-tight low-load EncoderOnly must still drop streak cap to 1"
        );

        // 3. Completing `FullMainOnly` (`terminal_prefill*`) and completing
        //    `terminal_packed_prefill*` keep `DP_EP_MAX_PREFILL_STREAK = 2`
        //    even at high decode occupancy (`total_decode = 128 >= 8`).
        let mut high_complete = vec![continuous_spec_report(32); 4];
        for r in &mut high_complete {
            r.kv_free_pages = 80;
            r.kv_capacity_pages = 100;
            r.prefill_streak = 1;
            r.zero_live_full_main_graph = Some("decode1".into());
            r.zero_live_encoder_graph = Some("prefill128".into());
            r.prefill_candidates
                .push(mk_cand("terminal_prefill2048", 1800, 2048, true));
        }
        assert!(
            matches!(
                agree_with_cap(high_complete.clone(), 12_288).kind,
                DpEpStepKind::Prefill | DpEpStepKind::HeteroMain
            ),
            "completing FullMainOnly must keep DP_EP_MAX_PREFILL_STREAK = 2 at high occupancy"
        );
        assert_eq!(agree_with_cap(high_complete, 0).kind, DpEpStepKind::Prefill);

        let mut high_packed_term = vec![continuous_spec_report(32); 4];
        for r in &mut high_packed_term {
            r.kv_free_pages = 80;
            r.kv_capacity_pages = 100;
            r.prefill_streak = 1;
            r.zero_live_full_main_graph = Some("decode1".into());
            r.zero_live_encoder_graph = Some("prefill128".into());
            r.packed_prefill = Some(DpEpPackedPrefill {
                graph: "terminal_packed_prefill16x128".into(),
                batch: 16,
                capacity: 2048,
                tokens: 1500,
            });
        }
        assert!(
            matches!(
                agree_with_cap(high_packed_term.clone(), 12_288).kind,
                DpEpStepKind::PackedPrefill | DpEpStepKind::HeteroMain
            ),
            "completing terminal_packed_prefill* must keep DP_EP_MAX_PREFILL_STREAK = 2"
        );
        assert_eq!(
            agree_with_cap(high_packed_term, 0).kind,
            DpEpStepKind::PackedPrefill
        );

        // 4. Heavyweight non-terminal `packed_prefill4x4096` (`capacity = 4096 >= 2048`):
        //    - Densely filled (`4 * 600 = 2,400 >= 2,048` live tokens) yields after 1 wave.
        //    - Sparsely filled (`4 * 300 = 1,200 < 2,048` live tokens) under healthy KV
        //      keeps `DP_EP_MAX_PREFILL_STREAK = 2` so wide-but-empty waves do not pay
        //      unnecessary decode interleaves.
        //    - Sparsely filled under 90% KV-tight (`9/100` free) STILL yields after 1 wave.
        let mut high_packed_enc = vec![continuous_spec_report(32); 4];
        for r in &mut high_packed_enc {
            r.kv_free_pages = 80;
            r.kv_capacity_pages = 100;
            r.prefill_streak = 1;
            r.zero_live_full_main_graph = Some("decode1".into());
            r.zero_live_encoder_graph = Some("prefill128".into());
            r.packed_prefill = Some(DpEpPackedPrefill {
                graph: "packed_prefill4x4096".into(),
                batch: 4,
                capacity: 4096,
                tokens: 600,
            });
        }
        assert_eq!(
            agree_with_cap(high_packed_enc.clone(), 12_288).kind,
            DpEpStepKind::Speculative,
            "dense heavy non-terminal packed_prefill4x4096 (2400 live tok) must interleave decode after 1 wave"
        );
        assert_eq!(
            agree_with_cap(high_packed_enc.clone(), 0).kind,
            DpEpStepKind::Speculative
        );

        let mut sparse_packed_enc = high_packed_enc;
        for r in &mut sparse_packed_enc {
            r.packed_prefill.as_mut().unwrap().tokens = 300;
        }
        assert!(
            matches!(
                agree_with_cap(sparse_packed_enc.clone(), 12_288).kind,
                DpEpStepKind::PackedPrefill | DpEpStepKind::HeteroMain
            ),
            "sparsely filled packed_prefill4x4096 (1200 < 2048 live tok) under healthy KV must keep cap 2"
        );
        assert_eq!(
            agree_with_cap(sparse_packed_enc.clone(), 0).kind,
            DpEpStepKind::PackedPrefill,
            "homogeneous sparsely filled packed_prefill4x4096 under healthy KV must keep cap 2"
        );
        for r in &mut sparse_packed_enc {
            r.kv_free_pages = 9;
            r.prefill_waited = DP_EP_KV_WATERMARK_DEFER_ROUNDS;
        }
        assert_eq!(
            agree_with_cap(sparse_packed_enc, 12_288).kind,
            DpEpStepKind::Speculative,
            "KV-tight sparse packed_prefill4x4096 must still yield after 1 wave"
        );
    }

    #[test]
    fn elected_prefill_capacity_missing_packed_graph_resolves_to_heavy_floor() {
        let reports = vec![continuous_spec_report(32); 4];
        let elected = ElectedDpEpPrefill::Packed {
            graph: "packed_prefill4x4096".to_string(),
            local_live_tokens: vec![600, 600, 600, 600],
        };
        let looked_up = try_elected_prefill_capacity(&reports, &elected);
        assert_eq!(looked_up, None);
        assert_eq!(
            resolve_elected_prefill_capacity(looked_up),
            DP_EP_HEAVY_ENCODER_MIN_CAPACITY
        );
        assert_eq!(resolve_elected_prefill_capacity(Some(4096)), 4096);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(
        expected = "elected packed prefill graph `packed_prefill4x4096` missing from step reports"
    )]
    fn elected_prefill_capacity_missing_packed_graph_panics_in_debug() {
        let reports = vec![continuous_spec_report(32); 4];
        let elected = ElectedDpEpPrefill::Packed {
            graph: "packed_prefill4x4096".to_string(),
            local_live_tokens: vec![600, 600, 600, 600],
        };
        let _ = elected_prefill_capacity(&reports, &elected);
    }

    #[cfg(not(debug_assertions))]
    #[test]
    fn elected_prefill_capacity_missing_packed_graph_falls_back_to_heavy_floor_in_release() {
        let reports = vec![continuous_spec_report(32); 4];
        let elected = ElectedDpEpPrefill::Packed {
            graph: "packed_prefill4x4096".to_string(),
            local_live_tokens: vec![600, 600, 600, 600],
        };
        assert_eq!(
            elected_prefill_capacity(&reports, &elected),
            DP_EP_HEAVY_ENCODER_MIN_CAPACITY
        );
    }

    #[test]
    fn elected_prefill_live_tokens_prefers_hetero_step_live_tokens_when_present() {
        let elected = ElectedDpEpPrefill::Packed {
            graph: "packed_prefill4x4096".to_string(),
            local_live_tokens: vec![300, 300, 0, 0],
        };
        let hetero = DpEpStepDecision {
            kind: DpEpStepKind::HeteroMain,
            generation: 1,
            world_step: 1,
            graph: "hetero:packed_prefill4x4096".to_string(),
            per_rank_actions: vec![
                DpEpRankAction::PackedPrefill("packed_prefill4x4096".to_string()),
                DpEpRankAction::PackedPrefill("packed_prefill4x4096".to_string()),
                DpEpRankAction::Prefill("prefill1024".to_string()),
                DpEpRankAction::Prefill("prefill1024".to_string()),
            ],
            local_live_tokens: vec![300, 300, 900, 800],
            active_ranks: vec![true, true, true, true],
            fingerprint: ember_cuda::BatchFingerprint::unshaped(),
            split_midpoint_verify: None,
            hetero_parked_decode: 0,
            fleet_live_lanes: 0,
            hetero_split: None,
            cp_prefill: None,
        };
        assert_eq!(elected_prefill_live_tokens(&elected, None), 600);
        assert_eq!(elected_prefill_live_tokens(&elected, Some(&hetero)), 2300);
    }

    #[test]
    fn next_coexec_prefill_streak_advances_on_homogeneous_coexec_prefill_for_active_mixed_ranks() {
        let homogeneous_coexec = DpEpStepDecision {
            kind: DpEpStepKind::Prefill,
            generation: 1,
            world_step: 1,
            graph: "coexec_prefill1024".to_string(),
            per_rank_actions: Vec::new(),
            local_live_tokens: vec![1024, 1024, 0, 0],
            active_ranks: vec![true, true, false, false],
            fingerprint: ember_cuda::BatchFingerprint::unshaped(),
            split_midpoint_verify: None,
            hetero_parked_decode: 0,
            fleet_live_lanes: 0,
            hetero_split: None,
            cp_prefill: None,
        };
        assert_eq!(
            homogeneous_coexec.next_coexec_prefill_streak(0, 0, true),
            1,
            "active mixed rank running homogeneous coexec_prefill must advance fairness streak"
        );
        assert_eq!(
            homogeneous_coexec.next_coexec_prefill_streak(0, 1, false),
            0,
            "dedicated prefill rank without local decode never accumulates fairness streak"
        );
        assert_eq!(
            homogeneous_coexec.next_coexec_prefill_streak(2, 1, true),
            0,
            "inactive zero-live rank resets fairness streak"
        );

        // Homogeneous `coexec_prefill1024` (capacity < 2048, so not covered by
        // `single_step_encoder_streak`) must still yield after 1 consecutive
        // coexec step when an active participating rank holds local decode
        // lanes under high fleet occupancy, while dedicated 2P+2D prefill
        // ranks (0 local decode lanes) do not yield.
        let elected = ElectedDpEpPrefill::Single {
            graph: "coexec_prefill1024".to_string(),
            capacity: 1024,
            complete: false,
            local_live_tokens: vec![1024, 1024, 0, 0],
        };
        let coexec_cand = crate::rank_group::DpEpPrefillCandidate {
            graph: "coexec_prefill1024".to_string(),
            capacity: 1024,
            tokens: 1024,
            complete: false,
            native: true,
        };
        let mut mixed_reports = vec![continuous_spec_report(4); 4];
        for r in &mut mixed_reports[..2] {
            r.prefill_candidates.push(coexec_cand.clone());
            r.prefill_waited = DP_EP_COALESCE_MAX_DECODE_ROUNDS;
            r.coexec_prefill_streak = 1;
            r.prefill_streak = 1;
        }
        assert!(
            should_defer_hetero_prefill(&mixed_reports, &elected, None),
            "homogeneous coexec_prefill1024 must yield after streak=1 on active mixed rank"
        );
        assert!(
            should_defer_continuous_prefill_elected(&mixed_reports, &elected, 0),
            "homogeneous continuous path must also honor coexec_prefill_streak >= 1"
        );
        let mut dedicated_reports = vec![continuous_spec_report(4); 4];
        for r in &mut dedicated_reports[..2] {
            r.prefill_candidates.push(coexec_cand.clone());
            r.spec_lanes = 0;
            r.decode_lanes = 0;
            r.prefill_waited = DP_EP_COALESCE_MAX_DECODE_ROUNDS;
            r.coexec_prefill_streak = 0;
            r.prefill_streak = 1;
        }
        assert!(
            !should_defer_hetero_prefill(&dedicated_reports, &elected, None),
            "dedicated 2P+2D prefill ranks with 0 local decode lanes must not yield on coexec streak"
        );
        assert!(
            !should_defer_continuous_prefill_elected(&dedicated_reports, &elected, 0),
            "dedicated 2P+2D prefill ranks must not yield on continuous homogeneous coexec streak"
        );
    }

    #[test]
    fn coexec_prefill_streak_yields_for_mixed_rank_at_low_decode_occupancy_c2_to_c7() {
        let coexec_cand = crate::rank_group::DpEpPrefillCandidate {
            graph: "coexec_prefill1024".to_string(),
            capacity: 1024,
            tokens: 1024,
            complete: false,
            native: true,
        };
        let elected = ElectedDpEpPrefill::Single {
            graph: "coexec_prefill1024".to_string(),
            capacity: 1024,
            complete: false,
            local_live_tokens: vec![1024, 0, 0, 0],
        };
        let hetero = DpEpStepDecision {
            kind: DpEpStepKind::HeteroMain,
            generation: 1,
            world_step: 2,
            graph: "coexec_prefill1024".to_string(),
            local_live_tokens: vec![1024, 1, 1, 1],
            per_rank_actions: vec![
                DpEpRankAction::Prefill("coexec_prefill1024".to_string()),
                DpEpRankAction::SpecWidthOne("speculative1x1".to_string()),
                DpEpRankAction::SpecWidthOne("speculative1x1".to_string()),
                DpEpRankAction::SpecWidthOne("speculative1x1".to_string()),
            ],
            active_ranks: vec![true, true, true, true],
            fingerprint: ember_cuda::BatchFingerprint::unshaped(),
            split_midpoint_verify: None,
            hetero_parked_decode: 0,
            fleet_live_lanes: 4,
            hetero_split: None,
            cp_prefill: None,
        };

        // Total fleet decode lanes = 4 (< DP_EP_COALESCE_MIN_DECODE_LANES = 8),
        // with Rank 0 holding 1 local decode lane + 1 active coexec prefill.
        let mut mixed_c4 = vec![continuous_spec_report(1); 4];
        mixed_c4[0].prefill_candidates.push(coexec_cand.clone());
        mixed_c4[0].prefill_waited = DP_EP_COALESCE_MAX_DECODE_ROUNDS;
        mixed_c4[0].coexec_prefill_streak = 1;
        mixed_c4[0].prefill_streak = 0;

        assert!(
            should_defer_hetero_prefill(&mixed_c4, &elected, Some(&hetero)),
            "mixed rank at C=4 (< 8) must yield after 1 coexec_prefill step instead of starving local decode"
        );
        assert!(
            should_defer_hetero_prefill(&mixed_c4, &elected, None),
            "homogeneous coexec_prefill at C=4 (< 8) must also yield after streak=1 on mixed rank"
        );

        // Dedicated 1P+3D rank at C=3 (Rank 0 has 0 local decode/spec lanes)
        // must STILL never yield.
        let mut dedicated_c3 = vec![continuous_spec_report(1); 4];
        dedicated_c3[0].spec_lanes = 0;
        dedicated_c3[0].decode_lanes = 0;
        dedicated_c3[0].prefill_candidates.push(coexec_cand);
        dedicated_c3[0].prefill_waited = DP_EP_COALESCE_MAX_DECODE_ROUNDS;
        dedicated_c3[0].coexec_prefill_streak = 0;
        assert!(
            !should_defer_hetero_prefill(&dedicated_c3, &elected, Some(&hetero)),
            "dedicated 1P+3D rank at C=3 with 0 local decode lanes must never yield"
        );
    }

    #[test]
    fn hetero_local_prefill_streak_bounds_unmasked_local_decode_starvation() {
        let term_cand = DpEpPrefillCandidate {
            graph: "terminal_prefill512".to_string(),
            capacity: 512,
            tokens: 320,
            complete: true,
            native: true,
        };
        let elected = ElectedDpEpPrefill::Single {
            graph: "terminal_prefill512".to_string(),
            capacity: 512,
            complete: true,
            local_live_tokens: vec![320, 0, 0, 0],
        };
        let hetero = DpEpStepDecision {
            kind: DpEpStepKind::HeteroMain,
            generation: 1,
            world_step: 5,
            graph: "hetero:terminal_prefill512|decode16|decode16|decode16".to_string(),
            local_live_tokens: vec![320, 16, 16, 16],
            per_rank_actions: vec![
                DpEpRankAction::Prefill("terminal_prefill512".to_string()),
                DpEpRankAction::Decode("decode16".to_string()),
                DpEpRankAction::Decode("decode16".to_string()),
                DpEpRankAction::Decode("decode16".to_string()),
            ],
            active_ranks: vec![true, true, true, true],
            fingerprint: ember_cuda::BatchFingerprint::unshaped(),
            split_midpoint_verify: None,
            hetero_parked_decode: 0,
            fleet_live_lanes: 48,
            hetero_split: None,
            cp_prefill: None,
        };

        // Rank 0 has active local unmasked decoders AND keeps winning returning
        // `terminal_prefill512` waves while sibling ranks 1..3 run `Decode`.
        // `next_prefill_streak` stays 0 and `next_coexec_prefill_streak` stays 0,
        // but `next_local_prefill_streak` advances 0 -> 1 -> 2 and forces a
        // full-fleet decode yield at `DP_EP_MAX_PREFILL_STREAK` (2).
        assert_eq!(hetero.next_prefill_streak(0), 0);
        assert_eq!(hetero.next_coexec_prefill_streak(0, 0, true), 0);
        let s1 = hetero.next_local_prefill_streak(0, 0, true);
        assert_eq!(s1, 1);
        let s2 = hetero.next_local_prefill_streak(0, s1, true);
        assert_eq!(s2, DP_EP_MAX_PREFILL_STREAK);
        // Sibling decoding ranks reset their own local_prefill_streak to 0.
        assert_eq!(hetero.next_local_prefill_streak(1, 2, true), 0);
        // Dedicated 1P+3D prefill rank (0 local decode lanes) stays strictly 0.
        assert_eq!(hetero.next_local_prefill_streak(0, 0, false), 0);

        let mut mixed = vec![DpEpRankStepReport::default(); 4];
        for r in &mut mixed {
            r.continuous = true;
            r.ep_hetero_recv_tokens = 8_192;
            r.decode_lanes = 16;
            r.decode_tokens = 16;
            r.decode_graph = Some("decode16".to_string());
            r.zero_live_full_main_graph = Some("decode1".into());
        }
        mixed[0].prefill_candidates.push(term_cand);
        mixed[0].prefill_waited = DP_EP_COALESCE_MAX_DECODE_ROUNDS;

        mixed[0].local_prefill_streak = s1;
        assert!(
            !should_defer_hetero_prefill(&mixed, &elected, Some(&hetero)),
            "streak == 1 < DP_EP_MAX_PREFILL_STREAK must allow the second hetero terminal wave"
        );

        mixed[0].local_prefill_streak = s2;
        assert!(
            should_defer_hetero_prefill(&mixed, &elected, Some(&hetero)),
            "streak == DP_EP_MAX_PREFILL_STREAK must yield full-fleet decode so rank 0 local unmasked decoders never starve"
        );

        // Dedicated prefill rank (`decode_lanes == 0, spec_lanes == 0`) never yields.
        let mut dedicated = mixed;
        dedicated[0].decode_lanes = 0;
        dedicated[0].decode_tokens = 0;
        dedicated[0].decode_graph = None;
        dedicated[0].local_prefill_streak = 5;
        assert!(
            !should_defer_hetero_prefill(&dedicated, &elected, Some(&hetero)),
            "dedicated prefill rank with 0 local decode lanes must never yield on local_prefill_streak"
        );
    }

    #[test]
    fn dp2_cp2_prefill_defers_for_parked_sibling_pair_decoders_after_one_wave() {
        let mut reports: Vec<DpEpRankStepReport> = (0..4)
            .map(|_| {
                let mut r = DpEpRankStepReport::default();
                r.generation = 1;
                r.world_step = 10;
                r.continuous = true;
                r.ep_hetero_recv_tokens = 8_192;
                r.cp_prefill_enabled = true;
                r.cp_prefill_max_tokens = 16_384;
                r.cp_group_sizes_mask = ember_core::CP_GROUP_BIT_2 | ember_core::CP_GROUP_BIT_4;
                r.cp_prefill_zigzag = true;
                r.zero_live_full_main_graph = Some("decode1".into());
                r.zero_live_encoder_graph = Some("prefill128".into());
                r
            })
            .collect();
        // Pair {0, 1} holds a cold 128k prompt on rank 0 (decode-free pair).
        reports[0].prefill_candidates.push(DpEpPrefillCandidate {
            graph: "prefill4096".to_string(),
            capacity: 4_096,
            tokens: 4_096,
            complete: false,
            native: true,
        });
        reports[0]
            .cp2_prefill_candidates
            .push(DpEpPrefillCandidate {
                graph: "cp2_prefill8192".to_string(),
                capacity: 8_192,
                tokens: 8_192,
                complete: false,
                native: true,
            });
        reports[0].prefill_waited = DP_EP_COALESCE_MAX_DECODE_ROUNDS;

        // Pair {2, 3} holds active parked decoders (no coexec_prefill available).
        reports[2].decode_lanes = 4;
        reports[2].decode_tokens = 4;
        reports[2].decode_graph = Some("decode4".to_string());

        // Wave 1 (prefill_streak == 0): runs DP2-CP2 `cp2_prefill8192` on pair {0, 1}.
        let w1 = crate::rank_group::decide_dp_ep_step(&reports);
        assert_eq!(w1.kind, DpEpStepKind::Prefill);
        assert_eq!(w1.graph, "cp2_prefill8192");
        assert!(w1.cp_prefill.is_some());

        // Wave 2 (prefill_streak == 1): MUST yield Decode to pair {2, 3} instead of
        // starving pair {2, 3} across back-to-back multi-chunk CP2 waves.
        let mut after_one = reports.clone();
        let next_streak = w1.next_prefill_streak(0);
        assert_eq!(next_streak, 1);
        for r in &mut after_one {
            r.prefill_streak = next_streak;
        }
        let w2 = crate::rank_group::decide_dp_ep_step(&after_one);
        assert!(
            w2.cp_prefill.is_none(),
            "DP2-CP2 must defer after 1 wave while sibling pair holds decoders, got {w2:?}"
        );
        assert!(
            matches!(
                w2.per_rank_actions.get(2),
                Some(DpEpRankAction::Decode(g)) if g == "decode4"
            ),
            "parked sibling pair rank 2 must advance Decode on yield wave, got {w2:?}"
        );
        assert!(
            !w2.per_rank_actions.iter().any(|action| matches!(
                action,
                DpEpRankAction::Prefill(_) | DpEpRankAction::PackedPrefill(_)
            )),
            "yield wave must not run prefill ahead of parked sibling pair decoders, got {w2:?}"
        );
        assert_eq!(
            w2.next_prefill_streak(next_streak),
            0,
            "decode yield wave must reset prefill_streak for clean 1:1 CP2/decode interleave"
        );

        // Pure-cold (0 decode lanes anywhere): high prefill_streak never defers CP2.
        let mut pure_cold = after_one;
        pure_cold[2].decode_lanes = 0;
        pure_cold[2].decode_tokens = 0;
        pure_cold[2].decode_graph = None;
        for r in &mut pure_cold {
            r.prefill_streak = 8;
        }
        let w_cold = crate::rank_group::decide_dp_ep_step(&pure_cold);
        assert_eq!(w_cold.kind, DpEpStepKind::Prefill);
        assert_eq!(w_cold.graph, "cp2_prefill8192");
        assert!(w_cold.cp_prefill.is_some());
    }
}
