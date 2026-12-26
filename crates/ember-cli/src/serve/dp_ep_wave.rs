//! Lockstep DP-Attention + EP-MoE wave execution on one rank.
//!
//! Under DP4-EP4 (`world.parallelism().is_dp_ep()`), the world front routes
//! each incoming client request to **one** prefix-affine owner rank and sends a
//! lightweight tagged [`DP_EP_BARRIER_PATH`] sentinel to any sibling rank that
//! received zero requests in that wave. All `W` ranks therefore enter every
//! epoch with the same `X-Ember-Wave-Id` generation, admit/stage ONLY their own
//! requests against their independent KV pools, and step through every
//! EP-collective CUDA graph (`packed_prefill*`, `prefill*`,
//! `terminal_prefill*`, `packed-speculative*`, `speculative*`, `decode*`) in
//! lockstep via [`crate::rank_group::RankWorld::dp_ep_agree_step`] (which
//! validates each step through [`crate::rank_group::RankWorld::dp_ep_plan_wave`]).
//!
//! Purely rank-local maintenance rungs (`init*`, `restore*`, `snapshot*`,
//! `resume*`) carry `runtime=None` under `--dp-ep` and run rank-locally without
//! entering the world `LaunchGate`. Any rank with zero local live work on an
//! EP-collective step enters the agreed graph as a zero-live participant
//! (`live_rows = 0`, padded `row_slot_ids = -1`, active `REQUEST_ROW` slots
//! untouched) so all 40 layers' `PCIeEpAllToAll` barriers and the world
//! `LaunchGate` stay strictly lockstep with zero cross-owner output leakage.
//!
//! In `--admission continuous` mode, arriving requests join the active epoch
//! directly on their prefix-affine owner rank via [`DP_EP_JOIN_HEADER`] at the
//! top of any step boundary, eliminating closed-wave straggler drain while
//! keeping all `W` ranks strictly lockstep across every EP collective.

use std::collections::{BTreeSet, VecDeque};
use std::io::Write;
use std::sync::mpsc::Receiver;
use std::time::Duration;

use super::admit::PreparedBatchJoin;
use super::*;
use crate::dp_ep_spec_policy::{DpEpLaneHazard, DpEpLaneHazards, DpEpRankSpecLanes};
use crate::mtp_serve::{AcceptanceEstimate, NamedSpecGraph, RoundPlan};
use crate::prefill_batch::{
    batch_graph_has_dense_split, plan_cohort_wave_with_tiers, select_piggyback_lanes_for_graph,
    CohortStep, CohortTurnItem, PackedWidthTiers,
};

mod cp_warm_hydrate;
mod cp_wide_exec;
mod deferred_joins;
pub(in crate::serve) mod dual_mode_step;
pub(crate) use dual_mode_step::wide_rebalance::{WideRebalanceStats, WideRebalanceWorld};
pub(in crate::serve) mod graph_index;
mod hetero_split;
mod host_return;
pub(in crate::serve) mod local_rungs;
mod prefill_select;
mod upcast_engram;
mod wide_p2p_hydration;
use crate::rank_group::{
    DpEpPackedPrefill, DpEpPrefillCandidate, DpEpRankAction, DpEpRankStepReport, DpEpStepKind,
    RankWorld,
};
use deferred_joins::{
    enqueue_deferred_join, fail_deferred_joins, DeferredDpEpJoin, DeferredDpEpPayload,
};
use prefill_select::PrefillSelectContext;
pub(in crate::serve) use wide_p2p_hydration::{AsyncWideHydrationSlot, WidePeerHydrationStep};

/// Internal path the DP-EP world front sends (tagged with `X-Ember-Wave-*`) to
/// ranks that own zero client requests in a wave so they join the lockstep EP
/// collectives with `live_local = 0`.
pub(crate) const DP_EP_BARRIER_PATH: &str = "/internal/dp-ep-barrier";

/// Internal HTTP header marking a mid-wave DP-EP join request bound to an
/// already-running continuous DP-EP epoch (`X-Ember-Dp-Ep-Join: <epoch_wave>`).
pub(crate) const DP_EP_JOIN_HEADER: &str = "X-Ember-Dp-Ep-Join";

/// Wait slice during [`DpEpStepKind::WaitJoin`] while an in-flight mid-wave
/// join crosses loopback to its owner rank.
const DP_EP_JOIN_WAIT_SLICE: Duration = Duration::from_millis(2);

/// Maximum interval between live `/metrics` snapshot refreshes inside a running
/// continuous DP-EP epoch. A rank with local lanes also refreshes once on the
/// active -> idle edge when its last local lane finishes; follower ranks whose
/// `lives` is permanently empty while they only hold `DualModeEpochState::mirrors`
/// do not refresh every lockstep round.
const DP_EP_METRICS_REFRESH_INTERVAL: Duration = Duration::from_millis(250);

/// Whether this lockstep round should refresh the live `/metrics` snapshot and
/// drain the shadow-probe D2H counters.
///
/// `local_active_before` is whether the previous round held at least one
/// unfinished local `Live` lane. A rank with no local lanes (a C=1 follower
/// keeping only `mirrors`) is idle from the first round and must refresh on
/// the fixed interval, not once per round; an owner that just finished its
/// last local lane publishes once immediately so its completion is visible
/// without waiting for the interval.
#[inline]
fn dp_ep_metrics_due(
    local_active_before: bool,
    local_active_now: bool,
    since_last_publish: Duration,
) -> bool {
    (local_active_before && !local_active_now)
        || since_last_publish >= DP_EP_METRICS_REFRESH_INTERVAL
}

/// Maximum wait in the top-level dispatch loop for an orphan mid-wave DP-EP
/// join whose active epoch's initial wave has not yet reached this rank.
pub(crate) const DP_EP_ORPHAN_JOIN_DEADLINE: Duration = Duration::from_secs(5);

/// Whether `graph` enters `PCIeEpAllToAll` and therefore requires all `W` ranks
/// to launch it in lockstep. Maintenance, resume, and rank-local vision encoder
/// graphs have `runtime=None` under `--dp-ep` and execute rank-locally.
pub(crate) fn is_ep_collective_graph(graph: &str) -> bool {
    !(graph.starts_with("init")
        || graph.starts_with("restore")
        || graph.starts_with("snapshot")
        || graph.starts_with("resume")
        || graph.starts_with("vision"))
}

/// One DP-EP step's effect on this rank's dense-lane wait count.
///
/// [`crate::rank_group::decide_dp_ep_step`] gives a ready dense lane the next
/// [`DpEpStepKind::Decode`] as soon as any rank reports a positive wait, so
/// every step that leaves a dense lane unserved must count. A fused
/// [`DpEpStepKind::Speculative`] step and a heterogeneous
/// [`DpEpRankAction::SpecWidthOne`] step are the same stall for that lane; a
/// decode step serves it and resets the count. Prefill, packed-prefill and
/// zero-live steps do not count: `decode_due` asks whether the lane is stalled
/// behind speculative decode, not how long since it last ran.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DenseWaitStep {
    Speculative,
    SpecWidthOne,
    Decode,
}

fn dense_wait_after_step(step: DenseWaitStep, decode_lanes: usize, waited: usize) -> usize {
    match step {
        DenseWaitStep::Decode => 0,
        DenseWaitStep::Speculative | DenseWaitStep::SpecWidthOne if decode_lanes > 0 => {
            waited.saturating_add(1)
        }
        DenseWaitStep::Speculative | DenseWaitStep::SpecWidthOne => waited,
    }
}

type SpecStepSnapshot = (i64, i64, usize, AcceptanceEstimate);

/// Match nondecreasing physical slots to their pre-commit counters. A fresh
/// cursor for each stable partition (surviving or finished lanes) advances
/// across the snapshots just once, regardless of holes in the submitted set.
fn spec_step_snapshot_cursor<'a>(
    snapshots: impl Iterator<Item = &'a SpecStepSnapshot> + Clone + 'a,
) -> impl FnMut(i64, i64) -> Option<(usize, AcceptanceEstimate)> + 'a {
    let mut cursor = snapshots.peekable();
    move |slot, generation| {
        while cursor.next_if(|entry| entry.0 < slot).is_some() {}
        let mut entry = *cursor.peek()?;
        if entry.0 != slot {
            return None;
        }
        if entry.1 != generation {
            // Preserve the original exact-key lookup even on a refused wave
            // whose inputs repeat a physical slot with another generation.
            entry = cursor
                .clone()
                .skip(1)
                .take_while(|entry| entry.0 == slot)
                .find(|entry| entry.1 == generation)?;
        }
        Some((entry.2, entry.3))
    }
}

/// Extract the continuous DP-EP epoch id from raw HTTP request headers when
/// tagged with [`DP_EP_JOIN_HEADER`]. Uses the last matching header so an
/// upstream proxy header always takes precedence over any earlier value.
pub(crate) fn dp_ep_join_epoch(headers: &str) -> Option<u64> {
    let mut found = None;
    for line in headers.lines() {
        let line = line.trim_end_matches('\r');
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        if name.trim().eq_ignore_ascii_case(DP_EP_JOIN_HEADER) {
            if let Ok(epoch) = value.trim().parse::<u64>() {
                found = Some(epoch);
            }
        }
    }
    found
}

/// Whether `job` is a continuous DP-EP mid-wave join targeting an active epoch
/// rather than a standalone outer wave.
pub(crate) fn job_is_dp_ep_join(job: &Job) -> bool {
    job.request
        .as_ref()
        .is_some_and(|(_, _, _, headers)| dp_ep_join_epoch(headers).is_some())
}

/// Remove any queued DP-EP mid-wave join whose target epoch is no longer active
/// (e.g. cleared after abort/timeout or already retired) or whose top-level
/// orphan wait exceeded [`DP_EP_ORPHAN_JOIN_DEADLINE`]. Answers each purged
/// client with HTTP 503 and forgets its synthetic `WaveDelivery` entry so
/// neither the client nor ordinary admission stalls.
pub(crate) fn purge_stale_dp_ep_joins(
    queue: &mut crate::admission::Queue<Job>,
    metrics: &mut Metrics,
    wave_delivery: Option<&WaveDelivery>,
    world: Option<&RankWorld>,
    rank: usize,
    active_epoch: Option<u64>,
    now: std::time::Instant,
) -> usize {
    let stale = queue.take_matching(|job| {
        let Some(join_epoch) = job
            .request
            .as_ref()
            .and_then(|(_, _, _, headers)| dp_ep_join_epoch(headers))
        else {
            return false;
        };
        active_epoch != Some(join_epoch)
            || now.saturating_duration_since(job.enqueued_at) >= DP_EP_ORPHAN_JOIN_DEADLINE
    });
    let count = stale.len();
    for (_, job) in stale {
        if let Some(tag) = job.wave {
            if let Some(delivery) = wave_delivery {
                delivery.forget(tag.id);
            }
            if let Some(world) = world {
                world.dp_ep_join_consumed(rank, tag.id);
            }
        }
        // The poll front claims `batch_prep` and kicks off background prep for
        // stamped DP-EP joins before enqueueing the job. A purged join will
        // never consume that entry, so discard it (invalidating any in-flight
        // guard epoch) just like the deferred-join stale/disconnected paths.
        if let (Some(world), Some((_, path, _, headers))) = (world, job.request.as_ref()) {
            deferred_joins::discard_dp_ep_batch_prep(world, path, headers);
        }
        let mut conn = NetConn::new(job.stream);
        let expired = job
            .request
            .as_ref()
            .and_then(|(_, _, _, headers)| dp_ep_join_epoch(headers))
            .is_some_and(|epoch| active_epoch == Some(epoch));
        let (msg, code) = if expired {
            (
                "DP-EP continuous join timed out waiting for its epoch's initial wave; retry shortly",
                "dp_ep_join_timeout",
            )
        } else {
            (
                "DP-EP epoch ended before mid-wave join could be admitted; retry shortly",
                "dp_ep_stale_join",
            )
        };
        reply_error(
            &mut conn,
            metrics,
            "503 Service Unavailable",
            msg,
            "server_error",
            code,
        );
    }
    count
}

pub(crate) fn parse_prefill_capacity(name: &str) -> usize {
    let base = name.strip_suffix("-no-mtp").unwrap_or(name);
    let Some(digits_end) = base.rfind(|c: char| c.is_ascii_digit()).map(|i| i + 1) else {
        return 0;
    };
    let digits_start = base[..digits_end]
        .rfind(|c: char| !c.is_ascii_digit())
        .map_or(0, |idx| idx + 1);
    base[digits_start..digits_end].parse().unwrap_or(0)
}

pub(super) fn next_prefill_report(lane: &Live) -> Option<(&crate::contract_stage::Report, bool)> {
    prefill_report_at_offset(lane, 0)
}

fn prefill_report_at_offset(
    lane: &Live,
    step_offset: usize,
) -> Option<(&crate::contract_stage::Report, bool)> {
    if let Some(state) = lane.mtp_prefill.as_ref() {
        return state
            .reports
            .get(state.next.saturating_add(step_offset))
            .map(|r| (r, true));
    }
    lane.prefill
        .as_ref()
        .and_then(|state| state.reports.get(state.next.saturating_add(step_offset)))
        .map(|r| (r, false))
}

/// Sum remaining uncached prefill work across all non-done lanes on this rank
/// (in KV pages) for live prefill-backlog-aware DP routing.
pub(crate) fn dp_ep_live_pending_prefill_pages(lives: &[Live], page_tokens: usize) -> usize {
    let mut total_tokens = 0usize;
    for lane in lives {
        if lane.done {
            continue;
        }
        let reports_and_next = lane
            .mtp_prefill
            .as_ref()
            .map(|s| (s.reports.as_slice(), s.next))
            .or_else(|| {
                lane.prefill
                    .as_ref()
                    .map(|s| (s.reports.as_slice(), s.next))
            });
        let Some((reports, next)) = reports_and_next else {
            continue;
        };
        let initial_uncached = lane.ids.len().saturating_sub(lane.resume.prefix_len);
        if reports.is_empty() {
            total_tokens = total_tokens.saturating_add(initial_uncached);
            continue;
        }
        let clamped_next = next.min(reports.len());
        let mut saw_collective = false;
        let mut rem_collective = 0usize;
        let mut rem_any = 0usize;
        for (idx, r) in reports.iter().enumerate() {
            let is_coll = is_ep_collective_graph(&r.graph);
            if is_coll {
                saw_collective = true;
            }
            if idx >= clamped_next {
                let start = r.prompt_start.max(lane.resume.prefix_len);
                let span = r.prompt_end.saturating_sub(start);
                rem_any = rem_any.saturating_add(span);
                if is_coll {
                    rem_collective = rem_collective.saturating_add(span);
                }
            }
        }
        let lane_rem = if saw_collective {
            rem_collective
        } else {
            rem_any
        };
        total_tokens = total_tokens.saturating_add(lane_rem.min(initial_uncached));
    }
    if total_tokens == 0 {
        0
    } else {
        total_tokens.div_ceil(page_tokens.max(1))
    }
}

fn lane_is_decode_ready(lane: &Live) -> bool {
    !lane.done
        && !lane.host_return_pending()
        && lane.prefill.is_none()
        && lane.mtp_prefill.is_none()
}

fn lane_is_spec_ready(lane: &Live) -> bool {
    lane_is_decode_ready(lane) && lane.mtp.is_some()
}

fn lane_is_dense_ready(lane: &Live) -> bool {
    lane_is_decode_ready(lane) && lane.mtp.is_none()
}

/// Count decode demand and decide whether either prefill offer builder can find work.
#[derive(Default)]
struct DpEpReady {
    spec: usize,
    masked_spec: bool,
    dense: usize,
    has_prefill: bool,
    host_returns: usize,
}

impl DpEpReady {
    fn classify(lives: &[Live]) -> Self {
        let mut ready = Self::default();
        for lane in lives {
            if lane.done {
                continue;
            }
            if lane.host_return_pending() {
                ready.host_returns += 1;
                continue;
            }
            if lane.prefill.is_some() || lane.mtp_prefill.is_some() {
                ready.has_prefill = true;
            } else if lane.mtp.is_some() {
                ready.spec += 1;
                ready.masked_spec |= lane.needs_packed_mask();
            } else {
                ready.dense += 1;
            }
        }
        ready
    }
}

fn dp_ep_settings_groups(lives: &[Live], lane_indices: &[usize]) -> Vec<u64> {
    let mut groups = Vec::with_capacity(lane_indices.len());
    for (pos, &lane_idx) in lane_indices.iter().enumerate() {
        let lane = &lives[lane_idx];
        let mut group = pos as u64;
        for (earlier_pos, &earlier_idx) in lane_indices[..pos].iter().enumerate() {
            let other = &lives[earlier_idx];
            if lane.sampling.same_distribution(&other.sampling) && lane.budget == other.budget {
                group = earlier_pos as u64;
                break;
            }
        }
        groups.push(group);
    }
    groups
}

/// The world sees only the signed shape and token count. The owner keeps the
/// exact lane indices until launch; `lives` is unchanged across the vote.
pub(super) struct PackedPrefillCohort {
    pub(super) shape: DpEpPackedPrefill,
    pub(super) sample: bool,
    pub(super) is_mtp: bool,
    pub(super) lane_indices: Vec<usize>,
}

#[derive(Default)]
pub(super) struct PackedPrefillOffers {
    trigger: Option<PackedPrefillCohort>,
    piggybacks: Vec<PackedPrefillCohort>,
}

#[inline]
fn is_sorted_subset(needle: &[usize], haystack: &[usize]) -> bool {
    if needle.len() > haystack.len() {
        return false;
    }
    let mut hi = 0usize;
    for &n in needle {
        while hi < haystack.len() && haystack[hi] < n {
            hi += 1;
        }
        if hi >= haystack.len() || haystack[hi] != n {
            return false;
        }
        hi += 1;
    }
    true
}

impl PackedPrefillOffers {
    /// Reprice the priority-ordered cohort, not the planner's original rows. A
    /// substitute must cover every lane in the ordered cohort at no higher
    /// modeled cost. Keep the old capture available for a multi-owner vote.
    fn tighten_refilled_trigger(&mut self) {
        let Some(trigger) = self.trigger.as_mut() else {
            return;
        };
        let cost = |c: &PackedPrefillCohort| {
            crate::prefill_batch::modeled_base_tenths_ms(
                c.shape.capacity,
                crate::prefill_policy::is_terminal_prefill(&c.shape.graph),
            )
        };
        let trigger_cost = cost(trigger);
        let (mut best_tokens, mut best_cost) = (trigger.shape.tokens, trigger_cost);
        let mut best = None;
        for c in &mut self.piggybacks {
            if crate::prefill_policy::is_coexec_packed_terminal_prefill(&c.shape.graph) {
                continue;
            }
            let price = cost(c);
            if price <= trigger_cost
                && crate::dp_ep_schedule::cmp_rate(c.shape.tokens, price, best_tokens, best_cost)
                    .then_with(|| c.shape.tokens.cmp(&best_tokens))
                    .is_gt()
                && is_sorted_subset(&trigger.lane_indices, &c.lane_indices)
            {
                best_tokens = c.shape.tokens;
                best_cost = price;
                best = Some(c);
            }
        }
        if let Some(best) = best {
            std::mem::swap(trigger, best);
        }
    }

    pub(super) fn write_report(&self, report: &mut DpEpRankStepReport) {
        report.packed_prefill = self.trigger.as_ref().map(|c| c.shape.clone());
        report.packed_prefill_candidates = self
            .piggybacks
            .iter()
            .map(|c| DpEpPrefillCandidate {
                graph: c.shape.graph.clone(),
                tokens: c.shape.tokens,
                capacity: c.shape.capacity as usize,
                native: true,
                complete: crate::prefill_policy::is_terminal_prefill(&c.shape.graph),
            })
            .collect();
    }

    pub(super) fn for_graph(&self, graph: &str) -> Option<&PackedPrefillCohort> {
        self.trigger
            .iter()
            .chain(&self.piggybacks)
            .find(|c| c.shape.graph == graph)
    }

    pub(super) fn has_any(&self) -> bool {
        self.trigger.is_some() || !self.piggybacks.is_empty()
    }
}

fn write_barrier_ok(conns: &mut Vec<NetConn>) {
    const BODY: &[u8] = b"{}";
    let resp = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        BODY.len()
    );
    for conn in conns.drain(..) {
        let mut stream = conn.stream;
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.write_all(BODY);
        let _ = stream.flush();
    }
}

fn write_barrier_error(conns: &mut Vec<NetConn>, message: &str) {
    let body = serde_json::json!({
        "error": {
            "message": message,
            "type": "rank_world_error",
            "code": "dp_ep_wave_failed",
        }
    })
    .to_string();
    let header = format!(
        "HTTP/1.1 503 Service Unavailable\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    for conn in conns.drain(..) {
        let mut stream = conn.stream;
        let _ = stream.write_all(header.as_bytes());
        let _ = stream.write_all(body.as_bytes());
        let _ = stream.flush();
    }
}

/// Resolve the executed `(batch, packed)` split-verifier shape for a
/// `DpEpStepKind::Speculative` wave.
///
/// Midpoint-synced waves use the rank-agreed `(batch, packed)` returned by
/// `world.dp_ep_split.take_rank_agreed`. Pre-Phase-1 chained and `kept_len == 1`
/// bypassed waves (`decision.split_midpoint_verify == Some(forced)`) resolve
/// `(batch, packed)` directly from `catalog.split_verifiers()` even when
/// `forced == decision.graph`, so `world.dp_ep_split.record_outcome` receives
/// live post-verify wall time and token telemetry on all 16/16 waves instead of
/// going blind across 15/16 chained waves (`SPLIT_CHAIN_AUDIT_INTERVAL`).
pub(super) fn resolved_split_outcome_shape(
    catalog: Option<&crate::mtp_serve::SpeculativeCatalog>,
    decision: &crate::rank_group::DpEpStepDecision,
    midpoint: Option<(usize, usize)>,
) -> Option<(usize, usize)> {
    midpoint.or_else(|| {
        let forced = decision.split_midpoint_verify.as_deref()?;
        catalog?
            .split_verifiers()
            .iter()
            .find(|v| v.name == forced)
            .map(|v| (v.graph.batch, v.graph.packed))
    })
}

/// Indexed, family-preserving DP-EP speculative graph lookup. Mirrors the base
/// `packed-verify* -> split_verifiers()` / other -> `graphs()` selection,
/// including first-occurrence semantics for duplicate names.
fn dp_ep_spec_named_graph(
    catalog: &crate::mtp_serve::SpeculativeCatalog,
    graph: &str,
) -> Option<NamedSpecGraph> {
    let found = if graph.starts_with("packed-verify") {
        catalog.split_verifier_ref_by_name(graph)
    } else {
        catalog.graphs.get_by_name(graph)
    };
    #[cfg(test)]
    note_dp_ep_spec_indexed_lookup();
    found.as_deref().cloned()
}

const DP_EP_SPEC_PLAN_BUFFER_RETAIN: usize = 1_024;

struct DpEpSpecPlanBuffers {
    submitted: Vec<usize>,
    lengths: Vec<Option<usize>>,
}

thread_local! {
    static DP_EP_SPEC_PLAN_BUFFERS: std::cell::RefCell<Option<DpEpSpecPlanBuffers>> =
        const { std::cell::RefCell::new(None) };
}

fn take_dp_ep_spec_plan_buffers() -> (Vec<usize>, Vec<Option<usize>>) {
    let mut buffers = DP_EP_SPEC_PLAN_BUFFERS
        .try_with(|cell| cell.try_borrow_mut().ok().and_then(|mut slot| slot.take()))
        .ok()
        .flatten()
        .unwrap_or_else(|| DpEpSpecPlanBuffers {
            submitted: Vec::new(),
            lengths: Vec::new(),
        });
    buffers.submitted.clear();
    buffers.lengths.clear();
    (buffers.submitted, buffers.lengths)
}

/// Return plan buffers to the bounded TLS slot after the round consumes `plan`.
/// Capacity is capped so a pathological wave cannot pin large storage; if the
/// slot is already occupied or TLS is tearing down, the buffers simply drop.
fn recycle_dp_ep_spec_plan(plan: RoundPlan) {
    let mut submitted = plan.submitted;
    let mut lengths = plan.lengths;
    if submitted.capacity() > DP_EP_SPEC_PLAN_BUFFER_RETAIN
        || lengths.capacity() > DP_EP_SPEC_PLAN_BUFFER_RETAIN
    {
        return;
    }
    submitted.clear();
    lengths.clear();
    let recycled = DpEpSpecPlanBuffers { submitted, lengths };
    let _ = DP_EP_SPEC_PLAN_BUFFERS.try_with(|cell| {
        if let Ok(mut slot) = cell.try_borrow_mut() {
            if slot.is_none() {
                *slot = Some(recycled);
            }
        }
    });
}

#[cfg(test)]
thread_local! {
    static DP_EP_SPEC_INDEXED_LOOKUPS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn note_dp_ep_spec_indexed_lookup() {
    DP_EP_SPEC_INDEXED_LOOKUPS.with(|c| c.set(c.get().saturating_add(1)));
}

#[cfg(test)]
fn reset_dp_ep_spec_indexed_lookups() {
    DP_EP_SPEC_INDEXED_LOOKUPS.with(|c| c.set(0));
}

#[cfg(test)]
fn dp_ep_spec_indexed_lookups() -> usize {
    DP_EP_SPEC_INDEXED_LOOKUPS.with(std::cell::Cell::get)
}

#[cfg(test)]
mod spec_plan_recycle_tests {
    use super::*;

    #[test]
    fn dp_ep_spec_plan_lookup_is_indexed_and_family_preserving() {
        use crate::mtp_serve::PackageEligibility;

        const PROPOSAL: &str = "packed-proposal4x8-drafts7";
        const TARGET: &str = "packed-verify4x8-drafts7-tokens32";
        let mut names = vec![PROPOSAL.to_string()];
        for packed in 8..32 {
            names.push(format!("packed-verify4x8-drafts7-tokens{packed}"));
        }
        names.push(TARGET.to_string());
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let (mut pkg, _) = crate::contract_spec::measured_packed_gb202(&refs);
        pkg.model.graphs.retain(|g| refs.contains(&g.name.as_str()));
        let PackageEligibility::Eligible(catalog) =
            crate::mtp_serve::SpeculativeCatalog::classify(&pkg.model)
        else {
            panic!("expected paired split catalog");
        };
        assert_eq!(catalog.split_verifiers().len(), 25);

        reset_dp_ep_spec_indexed_lookups();
        let found = dp_ep_spec_named_graph(&catalog, TARGET).expect("indexed verify hit");
        assert_eq!(found.name, TARGET);
        assert_eq!(dp_ep_spec_indexed_lookups(), 1);
        assert!(
            dp_ep_spec_named_graph(&catalog, PROPOSAL).is_none(),
            "non-verify lookup checks graphs() only; split proposals are excluded"
        );
        assert!(
            dp_ep_spec_named_graph(&catalog, "packed-verify4x8-drafts7-tokens999").is_none(),
            "unknown packed-verify name must miss split_verifiers()"
        );
    }

    #[test]
    fn dp_ep_spec_plan_lookup_uses_fused_graph_family() {
        use crate::mtp_serve::PackageEligibility;

        const TARGET: &str = "packed-speculative4x8-drafts7-tokens32";
        let mut names: Vec<String> = (16..32)
            .map(|p| format!("packed-speculative4x8-drafts7-tokens{p}"))
            .collect();
        names.push(TARGET.to_string());
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let (mut pkg, _) = crate::contract_spec::measured_packed_gb202(&refs);
        pkg.model.graphs.retain(|g| refs.contains(&g.name.as_str()));
        let PackageEligibility::Eligible(catalog) =
            crate::mtp_serve::SpeculativeCatalog::classify(&pkg.model)
        else {
            panic!("expected fused packed catalog");
        };

        reset_dp_ep_spec_indexed_lookups();
        let found = dp_ep_spec_named_graph(&catalog, TARGET).expect("indexed fused hit");
        assert_eq!(found.name, TARGET);
        assert_eq!(dp_ep_spec_indexed_lookups(), 1);
        assert!(
            dp_ep_spec_named_graph(&catalog, "packed-verify4x8-drafts7-tokens32").is_none(),
            "packed-verify name must not resolve from a fused-only catalog"
        );
    }

    #[test]
    fn dp_ep_spec_plan_recycles_submitted_and_lengths_buffers() {
        use crate::serve::{sim4, tests::mtp_advanced_live};

        const PROPOSAL: &str = "packed-proposal4x8-drafts7";
        const VERIFY: &str = "packed-verify4x8-drafts7-tokens8";
        let (mut pkg, _) = crate::contract_spec::measured_packed_gb202(&[PROPOSAL, VERIFY]);
        pkg.model
            .graphs
            .retain(|g| g.name == PROPOSAL || g.name == VERIFY);
        let crate::mtp_serve::PackageEligibility::Eligible(catalog) =
            crate::mtp_serve::SpeculativeCatalog::classify(&pkg.model)
        else {
            panic!("expected paired split catalog");
        };
        let world = dp_ep_audit_tests::dp4_world();
        let mut serving = sim4::sim::sim_serving(&Default::default(), 0, &world);
        serving.mtp_catalog = Some(catalog);

        let _ = DP_EP_SPEC_PLAN_BUFFERS.try_with(|cell| {
            *cell.borrow_mut() = None;
        });

        let first = mtp_advanced_live(41, 7, 16, &[]).0;
        let plan1 = serving
            .build_dp_ep_spec_plan(&[first], VERIFY)
            .expect("first plan");
        assert_eq!(plan1.named.name, VERIFY);
        let submitted_ptr = plan1.submitted.as_ptr() as usize;
        let lengths_ptr = plan1.lengths.as_ptr() as usize;
        recycle_dp_ep_spec_plan(plan1);

        let second = mtp_advanced_live(41, 7, 16, &[]).0;
        let plan2 = serving
            .build_dp_ep_spec_plan(&[second], VERIFY)
            .expect("second plan");
        assert_eq!(plan2.named.name, VERIFY);
        assert_eq!(
            plan2.submitted.as_ptr() as usize,
            submitted_ptr,
            "submitted Vec backing storage must be recycled across rounds"
        );
        assert_eq!(
            plan2.lengths.as_ptr() as usize,
            lengths_ptr,
            "lengths Vec backing storage must be recycled across rounds"
        );
        recycle_dp_ep_spec_plan(plan2);

        // Oversized buffers exceeding the retention cap must drop rather than
        // pin memory in TLS.
        let mut oversized = serving
            .build_dp_ep_spec_plan(&[mtp_advanced_live(41, 7, 16, &[]).0], VERIFY)
            .expect("oversized plan");
        oversized
            .submitted
            .reserve(DP_EP_SPEC_PLAN_BUFFER_RETAIN + 16);
        recycle_dp_ep_spec_plan(oversized);
        assert!(
            DP_EP_SPEC_PLAN_BUFFERS.with(|cell| cell.borrow().is_none()),
            "oversized plan buffers must not be retained in TLS"
        );
    }
}

impl Serving {
    /// Whether this rank belongs to a DP-Attention + EP-MoE world.
    pub(crate) fn is_dp_ep_world(&self) -> bool {
        self.rank_world_ref()
            .is_some_and(|world| world.parallelism().is_dp_ep())
    }

    /// Whether an MTP prefill may publish its first admission token before a
    /// trailing `snapshot1` rung finishes. Only TP multi-rank plans discard a
    /// refused snapshot and keep the answer; single-rank and DP-EP lanes end
    /// on a refused snapshot (`apply_state_transfer_decision`), so publishing
    /// before `snapshot1` validates would commit HTTP 200 ahead of a refusal.
    pub(crate) fn allows_early_mtp_admission_publish(&self) -> bool {
        self.world
            && self
                .rank_world()
                .is_some_and(|world| world.degree() > 1 && !world.parallelism().is_dp_ep())
    }

    /// Lazily-built `O(1)` lookup index over `self.contracts.model.graphs`.
    #[inline]
    pub(in crate::serve) fn dp_ep_graph_index(
        &self,
    ) -> std::cell::Ref<'_, graph_index::DpEpGraphIndex> {
        let graphs = &self.contracts.model.graphs;
        let stamp = graph_index::GraphTableStamp::compute(graphs);
        {
            let guard = self.wide_stage.dp_ep_graphs.borrow();
            if guard.matches_stamp(stamp) {
                return guard;
            }
        }
        self.wide_stage
            .dp_ep_graphs
            .borrow_mut()
            .rebuild(graphs, stamp);
        self.wide_stage.dp_ep_graphs.borrow()
    }

    /// Whether `graph` enters an EP collective and therefore requires lockstep
    /// world gating. Checks the signed [`ember_core::GraphContract::kind`]
    /// first—treating ONLY signed maintenance/resume/vision kinds (`INIT`,
    /// `RESTORE`, `SNAPSHOT`, `RESUME`, `VISION`) as rank-local and failing
    /// closed as collective for any other, unknown, or undeclared graph when a
    /// signed contract table is loaded—falling back to [`is_ep_collective_graph`]
    /// only when `self.contracts.model.graphs` is empty in minimal unit tests.
    pub(crate) fn is_dp_ep_collective_graph(&self, graph: &str) -> bool {
        self.dp_ep_graph_index().is_collective(graph)
    }

    /// Reject image inputs that the loaded DP-EP package cannot serve (missing
    /// vision graphs, oversized patches, image/feature count limits) with a
    /// protocol-consistent HTTP `422 unsupported_image` before slot admission.
    pub(in crate::serve) fn reject_dp_ep_unservable_images(
        &mut self,
        conn: &mut NetConn,
        protocol: WireProtocol,
        images: &[ember_core::VisionInputs],
    ) -> bool {
        if images.is_empty() {
            return false;
        }
        let strict = images.len() > 1;
        let Some(message) =
            image_support_error(images, VisionLimits::of(&self.contracts), |patches| {
                crate::contract_stage::vision_coverage(&self.contracts, patches, strict)
            })
        else {
            return false;
        };
        crate::serve_log::log_request_rejected(message.as_str());
        reply_generation_error(
            conn,
            &mut self.metrics,
            protocol,
            422,
            &message,
            "invalid_request_error",
            "unsupported_image",
        );
        true
    }

    /// Smallest declared dense decode graph (`kind::DECODE`) that covers
    /// `lanes` active requests on this rank.
    ///
    /// Never falls back to a `speculative*` graph: `dp_ep_run_active_decode_step`
    /// launches through the dense ABI (`launch_dense_step`), whereas speculative
    /// lanes use [`Self::dp_ep_spec_graph_for`] and
    /// [`Self::dp_ep_run_active_spec_step`].
    pub(crate) fn dp_ep_decode_graph(&self, lanes: usize) -> Result<String> {
        let wanted = lanes.max(1);
        if let Some(name) = self.dp_ep_graph_index().dense_decode_graph(wanted) {
            return Ok(name.to_owned());
        }
        anyhow::bail!(
            "no declared dense decode graph covers {wanted} lane(s) in DP-EP wave \
             (speculative-only packages require MTP-eligible lanes)"
        );
    }

    /// Best covering speculative graph from `self.mtp_catalog` for `lanes`
    /// speculative-ready requests on this rank.
    ///
    /// Prefers draft-bearing graphs (`width > 1`), then the **narrowest**
    /// covering `batch >= lanes` (`Reverse(batch)` before `packed` so light
    /// waves never overshoot into oversized packed graphs such as
    /// `packed-speculative16x8-tokens128` for 1 lane), then the smallest
    /// `packed >= desired_tokens` (or largest `packed` when `desired_tokens` is
    /// `None` or exceeds every graph at that `batch`), then widest verification
    /// width. If `lanes` exceeds every graph's `batch`, falls back to the
    /// widest `batch` in the catalog so a partial round-robin subset can
    /// advance cleanly without stalling.
    #[cfg(test)]
    pub(crate) fn dp_ep_spec_graph_for(&self, lanes: usize) -> Result<NamedSpecGraph> {
        self.dp_ep_spec_graph_for_tokens(lanes, None)
    }

    pub(crate) fn dp_ep_spec_graph_for_tokens(
        &self,
        lanes: usize,
        desired_tokens: Option<usize>,
    ) -> Result<NamedSpecGraph> {
        let catalog = self.mtp_catalog.as_ref().ok_or_else(|| {
            anyhow::anyhow!("DP-EP speculative step requested without MTP catalog")
        })?;
        let wanted = lanes.max(1);
        let covering = catalog
            .graphs()
            .iter()
            .filter(|g| g.graph.batch >= wanted)
            .max_by(|a, b| {
                let packed_rank = |g: &NamedSpecGraph| -> (bool, usize) {
                    match desired_tokens {
                        Some(desired) => {
                            let covers = g.graph.packed >= desired;
                            let score = if covers {
                                usize::MAX.saturating_sub(g.graph.packed)
                            } else {
                                g.graph.packed
                            };
                            (covers, score)
                        }
                        None => (true, g.graph.packed),
                    }
                };
                let a_key = (
                    a.graph.width > 1,
                    std::cmp::Reverse(a.graph.batch),
                    packed_rank(a),
                    a.graph.width,
                    a.name.as_str(),
                );
                let b_key = (
                    b.graph.width > 1,
                    std::cmp::Reverse(b.graph.batch),
                    packed_rank(b),
                    b.graph.width,
                    b.name.as_str(),
                );
                a_key.cmp(&b_key)
            });
        if let Some(best) = covering {
            return Ok(best.clone());
        }
        catalog
            .graphs()
            .iter()
            .max_by(|a, b| {
                let a_key = (
                    a.graph.batch,
                    a.graph.width > 1,
                    a.graph.packed,
                    a.graph.width,
                    a.name.as_str(),
                );
                let b_key = (
                    b.graph.batch,
                    b.graph.width > 1,
                    b.graph.packed,
                    b.graph.width,
                    b.name.as_str(),
                );
                a_key.cmp(&b_key)
            })
            .cloned()
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "MTP catalog declares no speculative graph covering {wanted} DP-EP lane(s)"
                )
            })
    }

    /// Aggregate desired verification tokens across all speculative-ready lanes
    /// on this rank (clamped per lane to `min(ceiling, policy_limit, max_width)`
    /// or `1` for `width_one` lanes), used to pick the tightest `packed` budget
    /// among graphs sharing the narrowest covering `batch`.
    /// Also report whether every ready lane is limited to the pending row.
    /// When adaptive pricing is enabled, append the same lanes' hazard inputs
    /// directly to the rank report, preserving lane order.
    #[cfg(test)]
    pub(super) fn dp_ep_spec_demand(
        &self,
        lives: &[Live],
        hazards: Option<(&DpEpRankSpecLanes, &mut DpEpLaneHazards)>,
    ) -> Option<(usize, bool)> {
        let catalog = self.mtp_catalog.as_ref()?;
        let fused = catalog.dp_ep_demand_graphs()?;
        let empty_split = DpEpRankSpecLanes::default();
        self.dp_ep_spec_demand_and_split(
            lives,
            Some(fused),
            None,
            hazards.map(|(fused_lanes, out)| (fused_lanes, &empty_split, out)),
        )
        .0
    }

    /// Single-pass per-rank demand and hazard collection for both fused
    /// (`packed-speculative*`) and split (`packed-verify*`) speculative waves.
    ///
    /// Masked owners pass `fused = None` so they scan `lives` once for split
    /// demand and split lane hazards only; unmasked owners on split-capable
    /// packages populate both fused and split fields in the same pass from
    /// their disjoint rank-local trackers so an unmasked peer never leaks fused
    /// priors into a peer-triggered split election (or vice versa).
    fn dp_ep_spec_demand_and_split(
        &self,
        lives: &[Live],
        fused: Option<(
            &ember_core::mtp::SpecGraph,
            Option<&ember_core::mtp::SpecGraph>,
        )>,
        split: Option<&ember_core::mtp::SpecGraph>,
        mut hazards: Option<(&DpEpRankSpecLanes, &DpEpRankSpecLanes, &mut DpEpLaneHazards)>,
    ) -> (Option<(usize, bool)>, (usize, usize, usize)) {
        if fused.is_none() && split.is_none() {
            return (None, (0, 0, 0));
        }
        let policy_limit = self.mtp_policy.draft_tokens.saturating_add(1).max(1);
        let same_split_limit = matches!(
            (fused, split),
            (Some((w, _)), Some(sg)) if w.lane_limit() == sg.lane_limit() && w.width == sg.width
        );
        let mut pending_only = true;
        let mut fused_sum = 0usize;
        let mut split_sum = 0usize;
        let mut split_submitted = 0usize;
        let mut split_first_draft_floor = 0usize;
        for lane in lives {
            if !lane_is_spec_ready(lane) {
                continue;
            }
            let Some(sidecar) = lane.mtp.as_ref() else {
                continue;
            };
            let fused_desired = fused.and_then(|(widest, alternate)| {
                let ceiling = ember_core::mtp::lane_ceiling(&sidecar.lane, &sidecar.limits, widest);
                if pending_only && policy_limit > 1 && !sidecar.width_one() {
                    pending_only = alternate.map_or(ceiling, |g| {
                        ember_core::mtp::lane_ceiling(&sidecar.lane, &sidecar.limits, g)
                    }) <= 1;
                }
                (ceiling > 0).then(|| {
                    if widest.width <= 1 || sidecar.width_one() {
                        1
                    } else {
                        ceiling.min(policy_limit).min(widest.width).max(1)
                    }
                })
            });
            let split_desired = match split {
                Some(_) if same_split_limit => fused_desired.unwrap_or(0),
                Some(sg) => {
                    let ceiling = ember_core::mtp::lane_ceiling(&sidecar.lane, &sidecar.limits, sg);
                    if ceiling == 0 {
                        0
                    } else if sg.width <= 1 || sidecar.width_one() {
                        1
                    } else {
                        ceiling.min(policy_limit).min(sg.width).max(1)
                    }
                }
                None => fused_desired.unwrap_or(0),
            };
            if let Some(d) = fused_desired {
                fused_sum = fused_sum.saturating_add(d);
            }
            split_sum = split_sum.saturating_add(split_desired);
            if split_desired > 0 {
                split_submitted = split_submitted.saturating_add(1);
                split_first_draft_floor =
                    split_first_draft_floor.saturating_add(1 + usize::from(split_desired > 1));
            }
            let fused_c = fused_desired.unwrap_or(0);
            let split_c = if split.is_some() { split_desired } else { 0 };
            if fused_c == 0 && split_c == 0 {
                continue;
            }
            if let Some((fused_lanes, split_lanes, out)) = &mut hazards {
                let (succ, trials) = if fused_c > 0 {
                    fused_lanes.get(lane.slot, sidecar.lane.generation)
                } else {
                    (0.0, 0.0)
                };
                let (split_succ, split_trials) = if split_c > 0 {
                    split_lanes.get(lane.slot, sidecar.lane.generation)
                } else {
                    (0.0, 0.0)
                };
                out.push(DpEpLaneHazard {
                    ceiling: fused_c.min(usize::from(u8::MAX)) as u8,
                    succ,
                    trials,
                    split_ceiling: split_c.min(usize::from(u8::MAX)) as u8,
                    split_succ,
                    split_trials,
                });
            }
        }
        (
            fused.map(|_| (fused_sum, pending_only)),
            (split_sum, split_submitted, split_first_draft_floor),
        )
    }

    /// Draft-bearing speculative candidates declared at `batch` and its two
    /// nearest wider batches in this rank's signed MTP catalog. The world
    /// coordinator evaluates tighter packed budgets `P` at the native batch and
    /// the widest and tightest full-demand `P` at each wider batch. Two wider
    /// batches let B6 reach B12 even when B8 is also unhealthy. Cached per
    /// batch for the epoch to avoid per-step string/vector allocations.
    pub(super) fn dp_ep_spec_candidates_for_batch(
        &self,
        batch: usize,
    ) -> Option<std::sync::Arc<[crate::dp_ep_spec_policy::DpEpSpecCandidate]>> {
        let catalog = self.mtp_catalog.as_ref()?;
        let mut up_batches = [usize::MAX; 2];
        for graph in catalog
            .graphs()
            .iter()
            .filter(|g| g.graph.batch > batch && g.graph.width > 1)
        {
            let up = graph.graph.batch;
            if up_batches.contains(&up) {
                continue;
            }
            let Some(pos) = up_batches.iter().position(|&known| up < known) else {
                continue;
            };
            for idx in (pos + 1..up_batches.len()).rev() {
                up_batches[idx] = up_batches[idx - 1];
            }
            up_batches[pos] = up;
        }
        let cands: Vec<crate::dp_ep_spec_policy::DpEpSpecCandidate> = catalog
            .graphs()
            .iter()
            .filter(|g| {
                g.graph.width > 1 && (g.graph.batch == batch || up_batches.contains(&g.graph.batch))
            })
            .map(|g| crate::dp_ep_spec_policy::DpEpSpecCandidate {
                graph: g.name.clone(),
                batch: g.graph.batch,
                width: g.graph.width,
                packed: g.graph.packed,
            })
            .collect();
        (!cands.is_empty()).then(|| cands.into())
    }

    /// Smallest covering width-1 speculative graph (`speculative{B}x1`,
    /// `self.draft = None`, `FullMainOnly`) for `lanes` speculative-ready
    /// requests, enabling deadlock-free decode overlap on sibling ranks during
    /// a `FullMainOnly` heterogeneous prefill step (`ep_hetero_recv_tokens > 0`).
    fn dp_ep_spec_width_one_graph_for(&self, lanes: usize) -> Option<&NamedSpecGraph> {
        let catalog = self.mtp_catalog.as_ref()?;
        let wanted = lanes.max(1);
        catalog
            .graphs()
            .iter()
            .filter(|g| g.graph.width == 1 && g.graph.batch >= wanted)
            .min_by(|a, b| {
                a.graph
                    .batch
                    .cmp(&b.graph.batch)
                    .then_with(|| a.name.cmp(&b.name))
            })
            .or_else(|| {
                catalog
                    .graphs()
                    .iter()
                    .filter(|g| g.graph.width == 1)
                    .max_by(|a, b| {
                        a.graph
                            .batch
                            .cmp(&b.graph.batch)
                            .then_with(|| a.name.cmp(&b.name))
                    })
            })
    }

    /// Visit compatible wider single-lane prefill graphs in contract order.
    #[cfg(test)]
    pub(in crate::serve) fn dp_ep_upcast_targets(
        &self,
        planned_graph: &str,
        tokens: usize,
        planned_complete: bool,
        refused: &BTreeSet<String>,
        visit: impl FnMut(&str, usize),
    ) {
        self.dp_ep_graph_index().for_each_wide_upcast_target(
            planned_graph,
            tokens,
            planned_complete,
            refused,
            visit,
        );
    }

    /// Build a rank-local [`RoundPlan`] targeting the world-agreed speculative
    /// `graph` for this rank's `ready` speculative lanes (sorted by physical
    /// slot).
    fn build_dp_ep_spec_plan(&self, ready: &[Live], graph: &str) -> Result<RoundPlan> {
        let catalog = self.mtp_catalog.as_ref().ok_or_else(|| {
            anyhow::anyhow!("DP-EP speculative plan requested without MTP catalog")
        })?;
        let named = dp_ep_spec_named_graph(catalog, graph).with_context(|| {
            format!("DP-EP speculative graph {graph:?} missing from MTP catalog")
        })?;

        let limit = named.graph.batch.min(ready.len()).max(1);
        let (mut submitted, mut lengths) = take_dp_ep_spec_plan_buffers();
        submitted.extend(0..ready.len());
        if ready.len() > limit {
            submitted.sort_by(|&a, &b| {
                let a_skip = ready[a].mtp.as_ref().map_or(0, |s| s.skipped);
                let b_skip = ready[b].mtp.as_ref().map_or(0, |s| s.skipped);
                b_skip.cmp(&a_skip).then_with(|| a.cmp(&b))
            });
            submitted.truncate(limit);
            submitted.sort_unstable();
        }

        let policy_limit = self.mtp_policy.draft_tokens.saturating_add(1).max(1);
        lengths.resize(ready.len(), None);
        let mut total_rows = 0;
        submitted.retain(|&idx| {
            let Some(sidecar) = ready[idx].mtp.as_ref() else {
                return false;
            };
            let ceiling =
                ember_core::mtp::lane_ceiling(&sidecar.lane, &sidecar.limits, &named.graph);
            if ceiling == 0 {
                return false;
            }
            let desired = if named.graph.width <= 1 || sidecar.width_one() {
                1
            } else {
                ceiling
                    .min(policy_limit)
                    .min(named.graph.width)
                    .min(named.graph.packed.max(1))
                    .max(1)
            };
            lengths[idx] = Some(desired);
            total_rows += desired;
            true
        });

        if !named.device_prefix {
            let cap = named.graph.packed.max(submitted.len());
            while total_rows > cap {
                let mut trimmed = false;
                for &idx in submitted.iter().rev() {
                    if total_rows <= cap {
                        break;
                    }
                    if let Some(len) = lengths[idx].as_mut() {
                        if *len > 1 {
                            *len -= 1;
                            total_rows -= 1;
                            trimmed = true;
                        }
                    }
                }
                if !trimmed {
                    break;
                }
            }
        }

        Ok(RoundPlan {
            named,
            lengths,
            submitted,
            total_rows,
            width_reason: None,
            probe: false,
            ledger_decision: None,
        })
    }

    /// Compute both:
    /// 1. The best multi-lane packed prefill trigger (`>= 2` packable lanes) on
    ///    this rank, excluding any graphs that previously refused staging in
    ///    this epoch; and
    /// 2. All declared packed prefill graphs for which this rank has `>= 1`
    ///    packable lane ready so sibling ranks can piggyback on another rank's
    ///    triggered packed prefill collective instead of sitting zero-live.
    #[cfg(test)]
    pub(super) fn dp_ep_packed_prefill_report(
        &self,
        lives: &[Live],
        refused_graphs: &BTreeSet<String>,
        continuous: bool,
    ) -> PackedPrefillOffers {
        self.dp_ep_packed_prefill_report_with_ctx(
            lives,
            refused_graphs,
            continuous,
            prefill_select::PrefillSelectContext::closed(),
        )
    }

    /// Context-aware variant of [`Self::dp_ep_packed_prefill_report`].
    ///
    /// On continuous waves with wait tracking (`ctx.first_seen.is_some()`),
    /// packable lanes are ordered deterministically by starvation age, active
    /// shared-head pioneer status, finishing `in_progress` tail status,
    /// terminal completion, and shortest remaining prompt (SRPT) before width
    /// tiering and trigger/piggyback selection — preventing newly arrived
    /// low-slot lanes from repeatedly jumping ahead of starved high-slot turns
    /// and preventing `single_rescue_preempts_packed` from tearing down
    /// multi-lane packed waves into 1-lane waves (`c141933`).
    fn dp_ep_packed_prefill_report_with_ctx(
        &self,
        lives: &[Live],
        refused_graphs: &BTreeSet<String>,
        continuous: bool,
        ctx: prefill_select::PrefillSelectContext<'_>,
    ) -> PackedPrefillOffers {
        self.dp_ep_packed_prefill_report_with_ctx_at(lives, refused_graphs, continuous, ctx, &[])
    }

    fn dp_ep_packed_prefill_report_with_ctx_at(
        &self,
        lives: &[Live],
        refused_graphs: &BTreeSet<String>,
        continuous: bool,
        ctx: prefill_select::PrefillSelectContext<'_>,
        advancing_indices: &[usize],
    ) -> PackedPrefillOffers {
        let coexec_max = self
            .rank_world_ref()
            .map_or(0, |w| w.parallelism().ep_coexec_prefill_max_tokens);
        let has_coexec_packed = coexec_max > 0
            && !self
                .dp_ep_graph_index()
                .wide_coexec_packed_terminals()
                .is_empty();
        if (self.prefill_batches.is_empty() && !has_coexec_packed)
            || self.prefill_batch == crate::prefill_batch::PrefillBatch::Off
        {
            return PackedPrefillOffers::default();
        }

        let priority_order = continuous && ctx.first_seen.is_some();
        let allow_interactive_jump = priority_order
            && crate::dp_ep_schedule::interactive_prefill_jump_ahead_slot(ctx.epoch_step);
        let mut lane_indices: Vec<usize> = Vec::with_capacity(lives.len());
        let mut items: Vec<CohortTurnItem> = Vec::with_capacity(lives.len());
        let mut item_waits: Vec<u32> = Vec::new();
        let mut item_pioneers: Vec<bool> = Vec::new();
        let mut item_interactive: Vec<bool> = Vec::new();
        let empty_catalog = self.contracts.model.graphs.is_empty();
        let graph_index = self.dp_ep_graph_index();
        #[allow(clippy::type_complexity)]
        let mut ranked_packable: Vec<(
            (
                bool,
                bool,
                u32,
                bool,
                bool,
                bool,
                bool,
                bool,
                std::cmp::Reverse<usize>,
                u32,
                std::cmp::Reverse<u64>,
                std::cmp::Reverse<usize>,
            ),
            usize,
            CohortTurnItem,
            u32,
            bool,
            bool,
        )> = Vec::new();
        let progress_cooldown_wait = crate::dp_ep_schedule::DP_EP_PREFILL_STARVE_STEPS
            .saturating_sub(prefill_select::DP_EP_PREFILL_PROGRESS_COOLDOWN_STEPS as u32);
        packed_prefill::with_advancing_bitset(
            lives.len(),
            lives.len(),
            advancing_indices,
            |bitset_opt| {
                for (idx, lane) in lives.iter().enumerate() {
                    if lane.done {
                        continue;
                    }
                    let step_offset = if advancing_indices.is_empty() {
                        0
                    } else {
                        let is_advancing = match bitset_opt {
                            Some(bits) => (bits[idx >> 6] & (1u64 << (idx & 63))) != 0,
                            None => advancing_indices.contains(&idx),
                        };
                        usize::from(is_advancing)
                    };
                    let Some((report, is_mtp)) = prefill_report_at_offset(lane, step_offset) else {
                        continue;
                    };
                    // With a signed catalog, lane_report_packable already requires a
                    // prefill kind, which is collective. Only the empty-catalog fallback
                    // needs to exclude rank-local rungs by name.
                    if empty_catalog && !is_ep_collective_graph(&report.graph) {
                        continue;
                    }
                    if !packed_prefill::lane_report_packable_fields(lane, report)
                        || !graph_index.is_prefill_graph(&report.graph)
                        || graph_index
                            .requires_complete_non_sampling_prefill(&report.graph, report.sample)
                    {
                        continue;
                    }
                    let tokens = report.prompt_end - report.prompt_start;
                    let item = CohortTurnItem {
                        slot: lane.slot,
                        tokens,
                        sample: report.sample,
                        is_mtp,
                        eligible: true,
                        settings_group: 0,
                    };
                    if priority_order {
                        let priority = lane.request_priority();
                        let is_interactive = priority == crate::serve::RequestPriority::Interactive;
                        let interactive_jump = allow_interactive_jump && is_interactive;
                        let is_not_background =
                            priority != crate::serve::RequestPriority::Background;
                        let raw_wait = ctx.lane_wait(lane.lane_uid);
                        let lane_wait = if step_offset > 0 {
                            raw_wait.min(progress_cooldown_wait)
                        } else {
                            raw_wait
                        };
                        let starved =
                            lane_wait >= crate::dp_ep_schedule::DP_EP_PREFILL_STARVE_STEPS;
                        let starved_wait = if starved { lane_wait } else { 0 };
                        let is_pioneer = lane.active_shared_head_pioneer().is_some();
                        let remaining =
                            prefill_select::lane_remaining_tokens_at(lane, report, step_offset);
                        let finishing_in_progress = (prefill_select::lane_in_progress(lane)
                            || step_offset > 0)
                            && remaining <= prefill_select::DP_EP_PREFILL_FINISH_THROUGH_MAX_TOKENS;
                        ranked_packable.push((
                            (
                                interactive_jump,
                                starved,
                                starved_wait,
                                is_interactive,
                                is_not_background,
                                is_pioneer,
                                finishing_in_progress,
                                item.sample,
                                std::cmp::Reverse(remaining),
                                lane_wait,
                                std::cmp::Reverse(lane.lane_uid),
                                std::cmp::Reverse(idx),
                            ),
                            idx,
                            item,
                            lane_wait,
                            is_pioneer,
                            is_interactive,
                        ));
                    } else {
                        lane_indices.push(idx);
                        items.push(item);
                    }
                }
            },
        );
        drop(graph_index);
        if priority_order {
            if ranked_packable.is_empty() {
                return PackedPrefillOffers::default();
            }
            ranked_packable.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            item_waits.reserve(ranked_packable.len());
            item_pioneers.reserve(ranked_packable.len());
            item_interactive.reserve(ranked_packable.len());
            for (_, idx, item, wait, is_pioneer, is_interactive) in ranked_packable {
                lane_indices.push(idx);
                items.push(item);
                item_waits.push(wait);
                item_pioneers.push(is_pioneer);
                item_interactive.push(is_interactive);
            }
        } else if items.is_empty() {
            return PackedPrefillOffers::default();
        }

        // Shared launch inputs cannot conflict with fewer than two sampling rows.
        let enforce_shared = self.prefill_shared_sampling
            && items.iter().filter(|item| item.sample).nth(1).is_some();
        if enforce_shared {
            let groups = dp_ep_settings_groups(lives, &lane_indices);
            for (item, group) in items.iter_mut().zip(groups) {
                item.settings_group = group;
            }
        }

        // Precompute width tiers once for both trigger planning and piggyback selection.
        let width_tiers = PackedWidthTiers::build(&self.prefill_batches);

        // Trigger: >= 2 packable lanes selected by `plan_cohort_wave_with_tiers`.
        // When continuous wait tracking is active, prefer cohorts rescuing
        // starved lanes or active shared-head pioneers ahead of raw capacity.
        let mut trigger = if items.len() >= 2 {
            plan_cohort_wave_with_tiers(
                self.prefill_batch,
                &self.prefill_batches,
                &width_tiers,
                &items,
                enforce_shared,
            )
            .into_iter()
            .filter_map(|step| match step {
                CohortStep::Packed {
                    graph,
                    batch_capacity,
                    token_capacity,
                    turn_indices,
                    sample,
                    is_mtp,
                } if !refused_graphs.contains(&graph) => {
                    let (has_interactive, starved_wait, has_pioneer) = if priority_order {
                        let max_w = turn_indices
                            .iter()
                            .map(|&ti| item_waits[ti])
                            .max()
                            .unwrap_or(0);
                        let sw = if max_w >= crate::dp_ep_schedule::DP_EP_PREFILL_STARVE_STEPS {
                            max_w
                        } else {
                            0
                        };
                        let pio = turn_indices.iter().any(|&ti| item_pioneers[ti]);
                        let inter = turn_indices.iter().any(|&ti| item_interactive[ti]);
                        (inter, sw, pio)
                    } else {
                        (false, 0, false)
                    };
                    let interactive_jump = allow_interactive_jump && has_interactive;
                    Some((
                        (
                            interactive_jump,
                            starved_wait > 0,
                            starved_wait,
                            has_interactive,
                            has_pioneer,
                        ),
                        PackedPrefillCohort {
                            shape: DpEpPackedPrefill {
                                graph,
                                batch: batch_capacity,
                                capacity: token_capacity,
                                tokens: turn_indices.iter().map(|&ti| items[ti].tokens).sum(),
                            },
                            lane_indices: turn_indices,
                            sample,
                            is_mtp,
                        },
                    ))
                }
                _ => None,
            })
            .max_by(|a, b| {
                a.0.cmp(&b.0)
                    .then_with(|| a.1.shape.priority().cmp(&b.1.shape.priority()))
            })
            .map(|(_, cohort)| cohort)
        } else {
            None
        };

        // Piggyback candidates: >= 1 compatible packable lane for any declared
        // packed graph (encoder or terminal), gated per `(sample, is_mtp)` bucket.
        let has_dense_split = batch_graph_has_dense_split(&self.prefill_batches);
        let mut lane_tiers: Vec<u64> = Vec::new();
        let lane_tiers_opt = if width_tiers.any_multiple_tiers() {
            width_tiers.precompute_lane_tiers(&items, &mut lane_tiers);
            Some(lane_tiers.as_slice())
        } else {
            None
        };
        let piggyback_positions: Vec<usize> = if priority_order {
            (0..items.len()).collect()
        } else {
            Vec::new()
        };
        let piggyback_indices: &[usize] = if priority_order {
            &piggyback_positions
        } else {
            &lane_indices
        };
        let mut piggybacks: Vec<PackedPrefillCohort> = Vec::new();
        let mut selected: Vec<usize> = Vec::with_capacity(items.len());
        let mut smaller_peers: Vec<(u64, usize, usize)> = Vec::new();
        let mut larger_peers: Vec<(u64, usize, usize)> = Vec::new();
        for bg in &self.prefill_batches {
            for graph_name in [bg.launch_name(false), bg.launch_name(true)]
                .into_iter()
                .flatten()
            {
                let is_trigger = trigger
                    .as_ref()
                    .is_some_and(|c| c.shape.graph == graph_name);
                if (!continuous && is_trigger)
                    || refused_graphs.contains(graph_name)
                    || piggybacks.iter().any(|c| c.shape.graph == graph_name)
                {
                    continue;
                }
                if let Some((sample, is_mtp, tokens)) = select_piggyback_lanes_for_graph(
                    bg,
                    graph_name,
                    has_dense_split,
                    &width_tiers,
                    &items,
                    piggyback_indices,
                    lane_tiers_opt,
                    &mut selected,
                    &mut smaller_peers,
                    &mut larger_peers,
                ) {
                    let chosen_lanes = if priority_order {
                        let mut mapped: Vec<usize> =
                            selected.iter().map(|&pos| lane_indices[pos]).collect();
                        mapped.sort_unstable();
                        mapped
                    } else {
                        selected.clone()
                    };
                    piggybacks.push(PackedPrefillCohort {
                        shape: DpEpPackedPrefill {
                            graph: graph_name.to_string(),
                            batch: bg.batch,
                            capacity: bg.tokens,
                            tokens,
                        },
                        sample,
                        is_mtp,
                        lane_indices: chosen_lanes,
                    });
                }
            }
        }

        if continuous {
            // Only a real planner group can trigger, but refilling the owner
            // must not indefinitely bypass its first compatible lane.
            trigger = trigger.and_then(|planned| {
                let i = piggybacks
                    .iter()
                    .position(|c| c.shape.graph == planned.shape.graph)?;
                Some(piggybacks.swap_remove(i))
            });
        } else if let Some(planned) = &mut trigger {
            for index in &mut planned.lane_indices {
                *index = lane_indices[*index];
            }
        }
        let mut offers = PackedPrefillOffers {
            trigger,
            piggybacks,
        };
        // Packed steps use one shared graph even with a mixed receive budget.
        if continuous {
            offers.tighten_refilled_trigger();
        }
        // Offer wide single-strip `coexec_packed_terminal_prefill-*` cohorts as
        // piggybacks only (never replacing the homogeneous native `trigger`).
        if coexec_max > 0 {
            let graph_index = self.dp_ep_graph_index();
            let coexec_batches = graph_index.wide_coexec_packed_terminals();
            if !coexec_batches.is_empty() {
                let coexec_tiers = PackedWidthTiers::build(coexec_batches);
                let coexec_dense_split = batch_graph_has_dense_split(coexec_batches);
                let mut coexec_lane_tiers: Vec<u64> = Vec::new();
                let coexec_lane_tiers_opt = if coexec_tiers.any_multiple_tiers() {
                    coexec_tiers.precompute_lane_tiers(&items, &mut coexec_lane_tiers);
                    Some(coexec_lane_tiers.as_slice())
                } else {
                    None
                };
                for bg in coexec_batches {
                    if bg.tokens > coexec_max as u64 {
                        continue;
                    }
                    let graph_name = bg.name.as_str();
                    if refused_graphs.contains(graph_name)
                        || offers
                            .piggybacks
                            .iter()
                            .any(|c| c.shape.graph == graph_name)
                    {
                        continue;
                    }
                    if let Some((sample, is_mtp, tokens)) = select_piggyback_lanes_for_graph(
                        bg,
                        graph_name,
                        coexec_dense_split,
                        &coexec_tiers,
                        &items,
                        piggyback_indices,
                        coexec_lane_tiers_opt,
                        &mut selected,
                        &mut smaller_peers,
                        &mut larger_peers,
                    ) {
                        let chosen_lanes = if priority_order {
                            let mut mapped: Vec<usize> =
                                selected.iter().map(|&pos| lane_indices[pos]).collect();
                            mapped.sort_unstable();
                            mapped
                        } else {
                            selected.clone()
                        };
                        offers.piggybacks.push(PackedPrefillCohort {
                            shape: DpEpPackedPrefill {
                                graph: graph_name.to_string(),
                                batch: bg.batch,
                                capacity: bg.tokens,
                                tokens,
                            },
                            sample,
                            is_mtp,
                            lane_indices: chosen_lanes,
                        });
                    }
                }
            }
        }
        offers
    }

    /// Predict the exact next DP-EP packed prefill cohort across **all** waiting
    /// and multi-chunk lanes in `lives` once `advancing_indices` complete their
    /// current rung, reusing [`Self::dp_ep_packed_prefill_report_with_ctx_at`]
    /// for 100% key and priority-order parity with wave `k + 1`.
    #[cfg(test)]
    pub(super) fn predict_dp_ep_next_packed_cohort(
        &self,
        lives: &[Live],
        advancing_indices: &[usize],
        refused_graphs: &BTreeSet<String>,
        continuous: bool,
    ) -> Option<packed_prefill::PlannedNextPacked> {
        self.predict_dp_ep_next_packed_cohort_with_ctx(
            lives,
            advancing_indices,
            refused_graphs,
            continuous,
            PrefillSelectContext::closed(),
        )
    }

    fn predict_dp_ep_next_packed_cohort_with_ctx(
        &self,
        lives: &[Live],
        advancing_indices: &[usize],
        refused_graphs: &BTreeSet<String>,
        continuous: bool,
        next_ctx: PrefillSelectContext<'_>,
    ) -> Option<packed_prefill::PlannedNextPacked> {
        let next_offers = self.dp_ep_packed_prefill_report_with_ctx_at(
            lives,
            refused_graphs,
            continuous,
            next_ctx,
            advancing_indices,
        );
        let trigger = next_offers.trigger?;
        if trigger.lane_indices.len() < 2 {
            return None;
        }
        let mut lane_windows = Vec::with_capacity(trigger.lane_indices.len());
        packed_prefill::with_advancing_bitset(
            lives.len(),
            trigger.lane_indices.len(),
            advancing_indices,
            |bitset_opt| {
                for &idx in &trigger.lane_indices {
                    let is_advancing = match bitset_opt {
                        Some(bits) => (bits[idx >> 6] & (1u64 << (idx & 63))) != 0,
                        None => advancing_indices.contains(&idx),
                    };
                    let (report, _) =
                        prefill_report_at_offset(&lives[idx], usize::from(is_advancing))?;
                    lane_windows.push((idx, report.prompt_start, report.prompt_end));
                }
                Some(())
            },
        )?;
        Some(packed_prefill::PlannedNextPacked {
            graph: trigger.shape.graph,
            lane_windows,
        })
    }

    /// Stage exactly the local rows priced by the election. A clean staging
    /// refusal still enters the agreed graph as a zero-live participant.
    fn dp_ep_run_packed_prefill(
        &mut self,
        lives: &mut [Live],
        graph: &str,
        live_tokens: usize,
        offers: &PackedPrefillOffers,
        refused_graphs: &mut BTreeSet<String>,
        next_prefill_select: PrefillSelectContext<'_>,
    ) -> Result<()> {
        let cohort = offers
            .for_graph(graph)
            .with_context(|| format!("active DP-EP packed graph {graph} has no local cohort"))?;
        anyhow::ensure!(
            cohort.shape.tokens == live_tokens,
            "DP-EP packed graph {graph} agreed on {live_tokens} local tokens, offered {}",
            cohort.shape.tokens
        );

        let next_hint = if self.engram_full() && self.engram_delivery.is_some() {
            self.predict_dp_ep_next_packed_cohort_with_ctx(
                lives,
                &cohort.lane_indices,
                refused_graphs,
                self.admission_mode.is_continuous(),
                next_prefill_select,
            )
        } else {
            None
        };
        let executed = self.execute_packed_prefill_cohort_with_hint(
            lives,
            graph,
            cohort.sample,
            cohort.is_mtp,
            &cohort.lane_indices,
            cohort.lane_indices.len(),
            next_hint,
        )?;
        if !executed {
            refused_graphs.insert(graph.to_string());
            return self.launch_dp_ep_zero_live(graph);
        }
        Ok(())
    }

    /// Advance any leading purely rank-local state-transfer rungs (`init*`,
    /// `restore*`, `snapshot*`, `resume*`) on all local lanes, stream-pipelining
    /// multi-lane bursts (`M >= 2`) behind one `cuStreamSynchronize` per sweep.
    fn advance_dp_ep_local_rungs(&mut self, lives: &mut [Live]) -> Result<()> {
        self.advance_dp_ep_local_rungs_pipelined(lives)
    }

    /// Settle unpublished dense sentinel lanes, retire zero-ceiling speculative
    /// lanes, and grow pooled decode KV pages across active local lanes before
    /// reporting to [`RankWorld::dp_ep_agree_step`].
    fn settle_and_grow_dp_ep_lanes(
        &mut self,
        lives: &mut Vec<Live>,
        first_error: &mut Option<anyhow::Error>,
    ) {
        // A dense-only owner can run the sentinel pass on its resident buffer.
        // Otherwise extract only dense-ready lanes, settling MTP in place.
        let mut dense_ready: Vec<_> = if lives.iter().all(lane_is_dense_ready) {
            std::mem::take(lives)
        } else {
            lives
                .extract_if(.., |lane| {
                    if !lane_is_decode_ready(lane) {
                        return false;
                    }
                    let Some(sidecar) = lane.mtp.as_mut() else {
                        return true;
                    };
                    if !sidecar.lane.is_finished()
                        && sidecar.lane.consumed >= sidecar.limits.context_tokens
                    {
                        sidecar.lane.end = Some(ember_core::mtp::End::Length);
                        lane.stopped = false;
                    }
                    lane.done = sidecar.lane.is_finished()
                        || sidecar.lane.pending.is_none()
                        || sidecar.lane.remaining(&sidecar.limits) == 0;
                    false
                })
                .collect()
        };
        let settled = self.settle_unpublished_decode_lanes(&mut dense_ready);
        for done_lane in settled {
            if let Some(held) = self.finish_lane(done_lane, first_error) {
                dense_ready.push(held);
            }
        }
        if lives.is_empty() {
            *lives = dense_ready;
        } else {
            lives.extend(dense_ready);
        }
        let exhausted = self.grow_decode_pages(lives);
        for done_lane in exhausted {
            if let Some(held) = self.finish_lane(done_lane, first_error) {
                lives.push(held);
            }
        }
        self.sweep_done_lanes(lives, first_error);
    }

    /// Resolve only a signed verifier and its paired proposal. Neither phase
    /// may be inferred from a rank-local mask, live count or confidence.
    pub(in crate::serve) fn dp_ep_paired_proposal(&self, verify: &str) -> Result<&NamedSpecGraph> {
        anyhow::ensure!(
            self.packed_masks.is_some(),
            "DP-EP {verify}: rank has no enabled packed grammar ABI"
        );
        let cat = self
            .mtp_catalog
            .as_ref()
            .context("missing DP-EP MTP catalog")?;
        let v = cat
            .split_verifiers()
            .iter()
            .find(|v| v.name == verify)
            .with_context(|| format!("DP-EP verifier {verify:?} missing from signed catalog"))?;
        anyhow::ensure!(
            self.mtp_policy.max_verification_tokens == 0
                || v.graph.packed <= self.mtp_policy.max_verification_tokens,
            "DP-EP {verify}: elected verifier exceeds rank's packed token limit"
        );
        cat.split_proposal_for(v.graph.batch, v.graph.width, v.graph.drafts)
            .with_context(|| format!("DP-EP verifier {verify:?} has no paired proposal"))
    }

    /// Execute one zero-live EP participant launch of `graph` so all 40 layers'
    /// `PCIeEpAllToAll` barriers and the world `LaunchGate` stay in lockstep.
    fn launch_dp_ep_zero_live(&mut self, graph: &str) -> Result<()> {
        self.launch_dp_ep_zero_live_with(graph, false)
    }

    /// Observe host inter-step stall (`ember_step_stall_us`) right before
    /// launching a Wide or Narrow DP-EP GPU step.
    #[inline]
    pub(in crate::serve) fn observe_dp_ep_step_stall(&mut self) {
        if let Some(began) = self.dp_ep_step_boundary_started.take() {
            self.metrics
                .step_stall_us
                .observe(began.elapsed().as_micros() as f64, &STEP_STALL_BUCKETS_US);
        }
    }

    /// Narrow-turn helper for `dual_mode_step_turn`: clears the boundary timer
    /// on idle `Done`/`WaitJoin` decisions and observes `ember_step_stall_us`
    /// right before launching a Narrow GPU step.
    #[inline]
    pub(in crate::serve) fn dp_ep_narrow_step_stall(
        &mut self,
        decision: &crate::dual_mode::live::DualModeStepDecision,
        is_gpu_step: bool,
    ) {
        if matches!(
            decision,
            crate::dual_mode::live::DualModeStepDecision::Done { .. }
                | crate::dual_mode::live::DualModeStepDecision::WaitJoin { .. }
        ) {
            self.clear_dp_ep_step_stall();
        } else if is_gpu_step {
            self.observe_dp_ep_step_stall();
        }
    }

    /// Record the end of an active DP-EP GPU step (or wave entry) as the
    /// start of the next host inter-step boundary.
    #[inline]
    pub(in crate::serve) fn mark_dp_ep_step_finished(&mut self) {
        self.dp_ep_step_boundary_started = Some(std::time::Instant::now());
    }

    /// Clear any pending host boundary timer on idle waits (`WaitJoin`/`Done`)
    /// or wave teardown so idle sleep never inflates `ember_step_stall_us`.
    #[inline]
    pub(in crate::serve) fn clear_dp_ep_step_stall(&mut self) {
        self.dp_ep_step_boundary_started = None;
    }

    pub(crate) fn launch_dp_ep_zero_live_with(
        &mut self,
        graph: &str,
        bypass_midpoint: bool,
    ) -> Result<()> {
        // Zero-live EP collectives run uninstrumented graphs on `self.stream`;
        // mark a timeline gap so the next active decode step does not report
        // this collective's execution time as `ember_step_idle_seconds`.
        self.mark_timeline_gap();
        if graph.starts_with("packed-verify") {
            self.launch_dp_ep_zero_live_split_with(graph, bypass_midpoint)
        } else {
            self.stage_dp_ep_zero_live(graph)
        }
    }

    pub(in crate::serve) fn prepare_dp_ep_zero_live_stage(
        &mut self,
        graph: &str,
    ) -> Result<(
        i64,
        bool,
        super::mtp::wave_upload::PageableUploadOwner,
        bool,
    )> {
        if let Some((seq, is_packed_prefill)) = self.try_pack_dp_ep_zero_live_direct(graph)? {
            let (enqueued_any, upload_res) =
                self.enqueue_staged_prefill_or_direct(None, "dp-ep zero-live");
            let staged = match upload_res {
                Ok(owner) => owner,
                Err((mut owner, error)) => {
                    self.settle_abandoned_prefill_upload(&mut owner, enqueued_any);
                    return Err(error);
                }
            };
            let lane =
                !is_packed_prefill && lane_prefill_selected(self.lane_attn_available, true, graph);
            return Ok((seq, lane, staged, enqueued_any));
        }
        let (seq, is_packed_prefill, planned) = self.plan_dp_ep_zero_live_stage(graph)?;
        let write_refs: Vec<&ember_core::frame::FrameWrite> = planned.writes.iter().collect();
        let enqueued_any = !write_refs.is_empty();
        let staged = match self.enqueue_prefill_writes(&write_refs, None, "dp-ep zero-live") {
            Ok(owner) => owner,
            Err((mut owner, error)) => {
                self.settle_abandoned_prefill_upload(&mut owner, enqueued_any);
                return Err(error);
            }
        };
        let lane =
            !is_packed_prefill && lane_prefill_selected(self.lane_attn_available, true, graph);
        Ok((seq, lane, staged, enqueued_any))
    }

    pub(in crate::serve) fn stage_dp_ep_zero_live(&mut self, graph: &str) -> Result<()> {
        self.stage_dp_ep_zero_live_with_shadow(graph, |_| {})
    }

    /// Stage and launch a zero-live EP collective, invoking `on_gpu_running`
    /// on the CPU immediately after the CUDA graph has been enqueued on
    /// `self.stream` and before blocking in `stream_sync`.
    pub(super) fn stage_dp_ep_zero_live_with_shadow(
        &mut self,
        graph: &str,
        on_gpu_running: impl FnOnce(&mut Self),
    ) -> Result<()> {
        #[cfg(test)]
        if self.s.session.is_none() {
            let res = self.launch(0, graph);
            if res.is_ok() {
                on_gpu_running(self);
            }
            return res;
        }
        let (seq, lane, mut staged, enqueued_any) = self.prepare_dp_ep_zero_live_stage(graph)?;
        let result =
            self.launch_staged_dp_ep_zero_live_with_shadow(graph, lane, seq, on_gpu_running);
        if result.is_ok() {
            staged.mark_drained();
            self.prefill_upload_synced();
        } else {
            self.settle_abandoned_prefill_upload(&mut staged, enqueued_any);
        }
        result
    }

    pub(in crate::serve) fn launch_staged_dp_ep_zero_live(
        &mut self,
        graph: &str,
        lane: bool,
        seq: i64,
    ) -> Result<()> {
        self.launch_staged_dp_ep_zero_live_with_shadow(graph, lane, seq, |_| {})
    }

    fn launch_staged_dp_ep_zero_live_with_shadow(
        &mut self,
        graph: &str,
        lane: bool,
        seq: i64,
        on_gpu_running: impl FnOnce(&mut Self),
    ) -> Result<()> {
        #[cfg(test)]
        if self.s.session.is_none() {
            let res = self.launch(0, graph);
            if res.is_ok() {
                on_gpu_running(self);
            }
            return res;
        }
        let exec = self.ensure_built(graph, lane, None, None)?;
        let (engram_tokens, engram_live) = if self.engram_full() && self.engram_consumes(graph) {
            (self.engram_rows_for(graph)?, 0usize)
        } else {
            (0, 0)
        };
        let mut on_gpu_running = Some(on_gpu_running);
        // On peer-copy graphs (`#1236`), `LaunchGate::launch` synchronously
        // drains the GPU graph before returning. Because a zero-live
        // participant gathers zero Engram rows (`engram_live == 0`), starting
        // the CPU-only Phase-2 Engram prearm before `launch_with_engram`
        // overlaps 100% of Phase 2's host gather with Phase 1's GPU execution
        // without issuing any CUDA calls or host DMA ahead of `LaunchGate`.
        if self.s.cuda.is_peer_copy_graph(exec) && engram_live == 0 {
            if let Some(cb) = on_gpu_running.take() {
                cb(self);
            }
        }
        let ticket = self.launch_with_engram(exec, graph, seq, engram_tokens, engram_live)?;
        let host_return_shadow = self.enqueue_host_return_shadow_uncredited();
        if let Some(cb) = on_gpu_running.take() {
            cb(self);
        }
        let sync_res = self.sync_serving_stream();
        if host_return_shadow {
            self.finish_host_return_shadow();
        }
        let final_res = if ticket.is_some() {
            self.finish_engram_after(sync_res)
        } else {
            sync_res
        };
        drop(ticket);
        final_res
    }

    /// Re-stage and launch one lane's pending single-lane prefill rung onto a
    /// wider compatible `graph`, falling back cleanly to
    /// [`Self::launch_dp_ep_zero_live`] if staging refuses pre-launch so all
    /// `W` ranks stay strictly lockstep at `LaunchGate`.
    fn dp_ep_run_upcast_prefill_rung(
        &mut self,
        lane: &mut Live,
        graph: &str,
        refused_upcast: &mut BTreeSet<String>,
    ) -> Result<()> {
        self.note_plan_progress();
        #[cfg(test)]
        if self.scripted.is_some() {
            if let Some(world) = self.rank_world_ref() {
                world.note_dp_ep_upcast_prefill();
            }
            if let Some(state) = lane.mtp_prefill.as_mut() {
                if let Some(report) = state.reports.get_mut(state.next) {
                    report.graph = graph.to_string();
                }
            } else if let Some(state) = lane.prefill.as_mut() {
                if let Some(report) = state.reports.get_mut(state.next) {
                    report.graph = graph.to_string();
                }
            }
            return self.prefill_step(lane);
        }

        let Some(spec) = upcast_engram::extract_upcast_rung(lane) else {
            return self.launch_dp_ep_zero_live(graph);
        };
        let (is_mtp, prompt_start, prompt_end, sample, lane_seq, execution_rows) = (
            spec.is_mtp,
            spec.prompt_start,
            spec.prompt_end,
            spec.sample,
            spec.lane_seq,
            spec.execution_rows,
        );
        let tokens = prompt_end.saturating_sub(prompt_start);
        if tokens == 0 || prompt_end > lane.ids.len() {
            return self.launch_dp_ep_zero_live(graph);
        }

        let cohort_seq = self.submission.max(lane_seq).saturating_add(1).max(1);
        let eos_count = if lane.eos.suppresses(0) {
            0
        } else {
            self.eos.len()
        };
        let lane_ref = crate::contract_stage::PrefillBatchLaneRef {
            slot: lane.slot,
            state_slot: lane.state_slot,
            generation: lane.resume.generation,
            consumed: prompt_start as i64,
            tokens: &lane.ids[prompt_start..prompt_end],
            pages: &lane.pages,
            sample,
            sampling: &lane.sampling,
            budget: lane.budget,
            eos_count,
        };
        let needs_overlay = sample
            && lane
                .packed_mask()
                .is_some_and(crate::serve::mtp::packed_mask::MaskLane::needs_prefill_overlay);
        let (overlay_words, overlay_row) = if needs_overlay {
            let Some(pm) = self.packed_masks.as_ref() else {
                refused_upcast.insert(graph.to_string());
                return self.launch_dp_ep_zero_live(graph);
            };
            let mask = lane.packed_mask().expect("checked needs_overlay above");
            (pm.mask_words(), Some(pm.build_prefill_mask_row(mask)))
        } else {
            (0, None)
        };
        let overlay_slot = usize::try_from(lane.slot).ok();
        let single_row = overlay_row
            .as_deref()
            .zip(overlay_slot)
            .map(|(m, s)| [(s, ember_core::stage_contract::DirectGrammarRow::Mask(m))]);
        let grammar_override = single_row.as_ref().map(|rows| {
            ember_core::stage_contract::DirectGrammarOverride {
                words: overlay_words,
                rows: rows.as_slice(),
                report_bytes:
                    ember_core::stage_contract::DirectGrammarReportBytes::IncludeIfContractBound,
            }
        });
        let (frame, rung_report) = match self.stage_single_prefill_into_upload_with_grammar(
            graph,
            &lane_ref,
            &lane.ids,
            cohort_seq,
            execution_rows,
            grammar_override,
            true,
        ) {
            Ok(staged) => staged,
            Err(error) => {
                serve_err!(
                    "[  warn  ] DP-EP prefill up-cast.  {graph} ({tokens} tokens) refused staging \
                     ({error:#}); falling back to zero-live participant"
                );
                if let Some(world) = self.rank_world_ref() {
                    world.note_dp_ep_upcast_refused();
                }
                refused_upcast.insert(graph.to_string());
                return self.launch_dp_ep_zero_live(graph);
            }
        };

        if let Some(world) = self.rank_world_ref() {
            world.note_dp_ep_upcast_prefill();
        }
        self.submission = cohort_seq;
        self.spec_ready_at = None;
        if lane.per_request.prefill_started.is_none() {
            lane.per_request.prefill_started = Some(std::time::Instant::now());
        }
        let raw_prearmed = upcast_engram::take_lane_prearmed_for_upcast(lane);
        self.prefill_launches = self.prefill_launches.saturating_add(1);

        let (enqueued_any, upload_res) =
            self.enqueue_staged_prefill_or_direct(frame.as_ref(), "dp-ep upcast prefill staging");
        let mut staged_owner = match upload_res {
            Ok(owner) => owner,
            Err((mut owner, error)) => {
                self.settle_abandoned_prefill_upload(&mut owner, enqueued_any);
                return Err(error);
            }
        };
        let use_lane_attn = lane_prefill_selected(self.lane_attn_available, true, graph);
        let exec = match self.ensure_built(graph, use_lane_attn, None, None) {
            Ok(exec) => exec,
            Err(error) => {
                self.settle_abandoned_prefill_upload(&mut staged_owner, enqueued_any);
                return Err(error);
            }
        };
        let wall_us = upcast_engram::launch_and_drain_upcast_rung(
            self,
            lane,
            &spec,
            graph,
            exec,
            cohort_seq,
            rung_report.frame,
            tokens,
            raw_prearmed,
            &mut staged_owner,
            enqueued_any,
        )?;
        drop(staged_owner);
        self.note_gap_prefill(lane.slot, wall_us);
        if self.s.session.is_some() && !self.deterministic {
            self.prefill_rung_costs.observe(tokens, wall_us);
        }
        if sample {
            self.dump_logits()?;
        }
        let completion_frames = self.completion_frame_count();
        self.finish_packed_lane_post_launch(
            lane,
            graph,
            sample,
            is_mtp,
            cohort_seq,
            rung_report.frame,
            completion_frames,
        )
    }

    fn dp_ep_spec_step_obs(
        &self,
        decision: &crate::rank_group::DpEpStepDecision,
        midpoint: Option<(usize, usize)>,
        submitted_lanes: usize,
        emitted_tokens: usize,
        offered_trials: u32,
        accepted_drafts: u32,
        wall_us: u64,
        builds_before: u64,
    ) -> Option<crate::dp_ep_spec_policy::DpEpSpecStepObs> {
        let (named, split) = self.mtp_catalog.as_ref().and_then(|c| {
            c.graphs()
                .iter()
                .find(|g| g.name == decision.graph)
                .map(|g| (g, false))
                .or_else(|| {
                    c.split_verifiers()
                        .iter()
                        .find(|g| g.name == decision.graph)
                        .map(|g| (g, true))
                })
        })?;
        let executed_packed = if split {
            midpoint.and_then(|(exec_batch, exec_packed)| {
                (exec_batch == named.graph.batch && exec_packed < named.graph.packed)
                    .then_some(exec_packed)
            })
        } else {
            None
        };
        Some(crate::dp_ep_spec_policy::DpEpSpecStepObs {
            world_step: decision.world_step,
            split,
            batch: named.graph.batch,
            packed: named.graph.packed,
            executed_packed,
            submitted_lanes,
            emitted_tokens,
            offered_trials,
            accepted_drafts,
            wall_us,
            steady: self.graph_builds == builds_before,
        })
    }

    /// Execute one lockstep EP speculative (MTP) decode round for all
    /// speculative-ready lanes on this rank using the world-agreed `graph`.
    ///
    /// Returns `(submitted_lanes, emitted_tokens, offered_trials, accepted_drafts)`.
    pub(super) fn dp_ep_run_active_spec_step(
        &mut self,
        lives: &mut Vec<Live>,
        graph: &str,
        trace_step: i64,
        first_error: &mut Option<anyhow::Error>,
        rank_lanes: Option<&mut crate::dp_ep_spec_policy::DpEpRankSpecLanes>,
    ) -> Result<(usize, usize, u32, u32)> {
        self.dp_ep_run_active_spec_step_tracked(
            lives,
            graph,
            trace_step,
            first_error,
            rank_lanes,
            None,
        )
    }

    /// Execute one lockstep EP speculative (MTP) decode round while routing
    /// fused (`packed-speculative*`) and split (`packed-verify*`) draft
    /// outcomes to disjoint per-rank lane trackers.
    #[cfg_attr(not(test), allow(dead_code))]
    fn dp_ep_run_active_spec_step_tracked(
        &mut self,
        lives: &mut Vec<Live>,
        graph: &str,
        trace_step: i64,
        first_error: &mut Option<anyhow::Error>,
        fused_lanes: Option<&mut crate::dp_ep_spec_policy::DpEpRankSpecLanes>,
        split_lanes: Option<&mut crate::dp_ep_spec_policy::DpEpRankSpecLanes>,
    ) -> Result<(usize, usize, u32, u32)> {
        self.dp_ep_run_active_spec_step_tracked_with(
            lives,
            graph,
            trace_step,
            first_error,
            fused_lanes,
            split_lanes,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::serve) fn dp_ep_run_active_spec_step_tracked_with(
        &mut self,
        lives: &mut Vec<Live>,
        graph: &str,
        trace_step: i64,
        first_error: &mut Option<anyhow::Error>,
        fused_lanes: Option<&mut crate::dp_ep_spec_policy::DpEpRankSpecLanes>,
        split_lanes: Option<&mut crate::dp_ep_spec_policy::DpEpRankSpecLanes>,
        bypass_midpoint: bool,
    ) -> Result<(usize, usize, u32, u32)> {
        // The DP-EP driver names its own decode round: the live count at entry
        // keys the device-time rows (this rank may pad into a wider
        // world-agreed graph) and opens the always-on planner summary that the
        // launch seams inside the commit feed.
        self.begin_dp_ep_decode_round(lives.len(), true);
        let mut ready = std::mem::take(lives);
        let waiting: Vec<_> = ready
            .extract_if(.., |lane| !lane_is_spec_ready(lane))
            .collect();
        if ready.is_empty() {
            *lives = waiting;
            let launched = self.launch_dp_ep_zero_live_with(graph, bypass_midpoint);
            self.finish_dp_ep_decode_round(launched.is_ok());
            launched?;
            return Ok((0, 0, 0, 0));
        }
        ready.sort_by_key(|lane| lane.slot);

        let plan = match self.build_dp_ep_spec_plan(&ready, graph) {
            Ok(plan) => plan,
            Err(err) => {
                self.finish_dp_ep_decode_round(false);
                ready.extend(waiting);
                *lives = ready;
                return Err(err);
            }
        };
        if plan.submitted.is_empty() {
            recycle_dp_ep_spec_plan(plan);
            ready.extend(waiting);
            *lives = ready;
            let launched = self.launch_dp_ep_zero_live_with(graph, bypass_midpoint);
            self.finish_dp_ep_decode_round(launched.is_ok());
            launched?;
            return Ok((0, 0, 0, 0));
        }

        let submitted_count = plan.submitted.len();
        // Route fused and split draft outcomes to disjoint per-rank trackers so
        // split verifiers never train fused lane predictions while still
        // feeding split-verifier survival telemetry.
        // For split verifiers, price request-accounted completion IDs rather
        // than device-generated tokens (which can include a discarded suffix
        // past an honored EOS or host stop); keep fused counters unchanged.
        let split = plan.named.name.starts_with("packed-verify");
        let price_counter = |s: &crate::mtp_serve::ServingLane, reply: &LaneReply, eos| {
            if !split {
                s.lane.generated
            } else if matches!(reply, LaneReply::Chat) {
                super::chat::chat_completion_tokens(eos, s.lane.text.len(), s.lane.usage)
            } else {
                s.lane.text.len()
            }
        };
        let mut active_lanes = if ember_core::mtp::is_speculative_name(&plan.named.name) {
            fused_lanes
        } else if split {
            split_lanes
        } else {
            None
        };
        let track_drafts = active_lanes.is_some() && plan.named.graph.width > 1;
        let prev_mtp_acceptance = self.mtp_acceptance;
        let mut pre_inline = [(0i64, 0i64, 0usize, AcceptanceEstimate::default());
            crate::dp_ep_spec_policy::MAX_INLINE_SPEC_LANES];
        let mut pre_inline_len = 0usize;
        let mut pre_overflow = Vec::<SpecStepSnapshot>::new();
        for &idx in &plan.submitted {
            let lane = &mut ready[idx];
            if let Some(sidecar) = lane.mtp.as_mut() {
                let prev_acc = sidecar.acceptance;
                if track_drafts {
                    // Clear before commit on draft-bearing graphs so a 0-draft
                    // lane (where `AcceptanceEstimate::observe(0, 0)` is a
                    // no-op) cannot re-expose its prior round's counts.
                    sidecar.acceptance = crate::mtp_serve::AcceptanceEstimate::default();
                }
                let entry = (
                    lane.slot,
                    sidecar.lane.generation,
                    price_counter(sidecar, &lane.reply, lane.eos),
                    prev_acc,
                );
                if pre_inline_len < pre_inline.len() {
                    pre_inline[pre_inline_len] = entry;
                    pre_inline_len += 1;
                } else {
                    pre_overflow.push(entry);
                }
            }
        }
        // build_dp_ep_spec_plan emits indices in the order of `ready`, which
        // was sorted by physical slot above, even when it skipped lanes.
        let snapshots =
            || spec_step_snapshot_cursor(pre_inline[..pre_inline_len].iter().chain(&pre_overflow));

        let commit = self.dp_ep_commit_spec_round(&mut ready, trace_step, &plan, bypass_midpoint);
        recycle_dp_ep_spec_plan(plan);
        let mut finished = match commit {
            Ok(done) => done,
            Err(err) => {
                if track_drafts {
                    self.mtp_acceptance = prev_mtp_acceptance;
                    let mut prior = snapshots();
                    for lane in &mut ready {
                        let Some(sidecar) = lane.mtp.as_mut() else {
                            continue;
                        };
                        if let Some((_, prev_acc)) = prior(lane.slot, sidecar.lane.generation) {
                            sidecar.acceptance = prev_acc;
                        }
                    }
                }
                ready.extend(waiting);
                *lives = ready;
                self.finish_dp_ep_decode_round(false);
                return Err(err);
            }
        };

        let mut emitted_tokens = 0usize;
        let mut offered_trials = 0u32;
        let mut accepted_drafts = 0u32;
        let mut last_observed_acc = None;
        // Commit preserves order within both partitions, not across their
        // concatenation. Keep the existing ready-then-finished update order.
        for partition in [&mut ready, &mut finished] {
            let mut prior = snapshots();
            for lane in partition {
                let Some(sidecar) = lane.mtp.as_mut() else {
                    continue;
                };
                let Some((before, prev_acc)) = prior(lane.slot, sidecar.lane.generation) else {
                    continue;
                };
                let delta = price_counter(sidecar, &lane.reply, lane.eos).saturating_sub(before);
                emitted_tokens = emitted_tokens.saturating_add(delta);
                if track_drafts {
                    // A split commit can retain zero new chargeable IDs; its
                    // freshly recorded draft counts are still valid observations.
                    if (split || delta > 0)
                        && !sidecar.acceptance.prior
                        && sidecar.acceptance.offered > 0
                    {
                        last_observed_acc = Some(sidecar.acceptance);
                        let offered = sidecar.acceptance.offered as usize;
                        let accepted = sidecar.acceptance.accepted as usize;
                        if let Some(tracker) = active_lanes.as_deref_mut() {
                            let (acc, tr) = tracker.observe(
                                lane.slot,
                                sidecar.lane.generation,
                                offered,
                                accepted,
                            );
                            accepted_drafts = accepted_drafts.saturating_add(acc);
                            offered_trials = offered_trials.saturating_add(tr);
                        }
                    } else {
                        sidecar.acceptance = prev_acc;
                    }
                }
            }
        }
        if track_drafts && self.is_leader() {
            // Restore leader-level `mtp_acceptance` if the last committed lane
            // had 0 drafts (otherwise `commit_spec_round` copied the cleared
            // default into `self.mtp_acceptance`).
            self.mtp_acceptance = last_observed_acc.unwrap_or(prev_mtp_acceptance);
        }

        self.settle_finished_lanes(finished, &mut ready, first_error);
        ready.extend(waiting);
        *lives = ready;
        self.finish_dp_ep_decode_round(true);
        Ok((
            submitted_count,
            emitted_tokens,
            offered_trials,
            accepted_drafts,
        ))
    }

    fn dp_ep_commit_spec_round(
        &mut self,
        ready: &mut Vec<Live>,
        trace_step: i64,
        plan: &RoundPlan,
        bypass_midpoint: bool,
    ) -> Result<Vec<Live>> {
        self.dp_ep_commit_spec_round_with(ready, trace_step, plan, bypass_midpoint, None)
    }

    pub(super) fn dp_ep_commit_spec_round_with(
        &mut self,
        ready: &mut Vec<Live>,
        trace_step: i64,
        plan: &RoundPlan,
        bypass_midpoint: bool,
        hetero_phase2: Option<&super::mtp::split_stage::HeteroSplitPhase2Context>,
    ) -> Result<Vec<Live>> {
        #[cfg(test)]
        if self.s.session.is_none() {
            if plan.named.name.starts_with("packed-verify") {
                let proposal = self.dp_ep_paired_proposal(&plan.named.name)?.clone();
                self.launch(0, &proposal.name)?;
                if let Some(ctx) = hetero_phase2 {
                    let chosen_plan =
                        self.sim_choose_hetero_split_plan(ready, plan, &proposal, ctx)?;
                    self.launch_gate_graph = Some(ctx.gate_label.clone());
                    self.launch_fingerprint = Some(ctx.fingerprint);
                    let res = self.replay_dp_ep_spec_round(ready, trace_step, &chosen_plan);
                    self.launch_gate_graph = None;
                    return res;
                }
                if !bypass_midpoint {
                    if let (Some(cat), Some(world)) = (self.mtp_catalog.as_ref(), self.rank_world())
                    {
                        if let Some(verifiers) = self.dp_ep_split_midpoint_verifiers(
                            cat,
                            &proposal,
                            plan.named.graph.packed,
                        ) {
                            let max_packed = plan.named.graph.packed;
                            let mut packeds = [0usize;
                                crate::mtp_serve::dp_ep_split_depth::MAX_DP_EP_SPLIT_RUNGS];
                            for (dst, v) in packeds.iter_mut().zip(verifiers.iter()) {
                                *dst = v.graph.packed;
                            }
                            let conf_matrix = self.wave_ahead.confidence_buf_ref();
                            let inputs: Vec<crate::mtp_serve::split_depth::SplitLaneInput<'_>> =
                                plan.submitted
                                    .iter()
                                    .enumerate()
                                    .map(|(sub_row, &idx)| {
                                        let lane = &ready[idx];
                                        let generation =
                                            lane.mtp.as_ref().map_or(0, |s| s.lane.generation);
                                        let ceiling = plan.lengths[idx].unwrap_or(1);
                                        let confidence = conf_matrix.row(sub_row).unwrap_or(&[]);
                                        crate::mtp_serve::split_depth::SplitLaneInput {
                                            slot: usize::try_from(lane.slot).unwrap_or(0),
                                            generation,
                                            ceiling,
                                            confidence,
                                        }
                                    })
                                    .collect();
                            let have_conf = inputs.iter().all(|l| !l.confidence.is_empty());
                            let bid = if have_conf {
                                let (expected_at, delta_e) = self
                                    .mtp_split_depth
                                    .causal_rung_matrix(&inputs, &packeds[..verifiers.len()]);
                                crate::mtp_serve::dp_ep_split_depth::DpEpSplitMidpointBid::active(
                                    proposal.graph.batch,
                                    max_packed,
                                    &inputs,
                                    &packeds[..verifiers.len()],
                                    expected_at,
                                    delta_e,
                                )
                            } else {
                                crate::mtp_serve::dp_ep_split_depth::DpEpSplitMidpointBid::fallback(
                                    proposal.graph.batch,
                                    max_packed,
                                )
                            };
                            let decision = world.dp_ep_split.agree(self.rank, bid)?;
                            let chosen = verifiers
                                .iter()
                                .find(|v| v.graph.packed == decision.packed)
                                .with_context(|| {
                                    format!(
                                        "DP-EP split midpoint test named packed={} absent from {}",
                                        decision.packed, proposal.name
                                    )
                                })?;
                            let mut agreed_plan = plan.clone();
                            agreed_plan.named = chosen.clone();
                            return self.replay_dp_ep_spec_round(ready, trace_step, &agreed_plan);
                        }
                    }
                }
            }
            return self.replay_dp_ep_spec_round(ready, trace_step, plan);
        }
        self.reap_fenced_specs();
        if self.spec_staged.is_some() {
            self.abandon_prepared_successor();
        }
        let width_one = plan.named.graph.width <= 1;
        self.decode_spec_group_with_hetero(
            ready,
            trace_step,
            width_one,
            Some(plan),
            false,
            bypass_midpoint,
            hetero_phase2,
        )?;
        Ok(ready.extract_if(.., |lane| lane.done).collect())
    }

    /// Execute one lockstep EP dense decode step for all dense decode-ready
    /// lanes on this rank using the world-agreed `graph`.
    fn dp_ep_run_active_decode_step(
        &mut self,
        lives: &mut Vec<Live>,
        graph: &str,
        trace_step: i64,
        first_error: &mut Option<anyhow::Error>,
        homogeneous_world: Option<(&RankWorld, u64, u64)>,
    ) -> Result<()> {
        // Same round seam as the speculative step: the live count at entry
        // keys this rank's device-time row and opens the always-on summary,
        // which the dense commit notes.
        self.drain_pending_async_reply_if_needed();
        self.begin_dp_ep_decode_round(lives.len(), false);
        let mut ready = std::mem::take(lives);
        let waiting: Vec<_> = ready
            .extract_if(.., |lane| !lane_is_dense_ready(lane))
            .collect();
        if ready.is_empty() {
            *lives = waiting;
            let launched = self.launch_dp_ep_zero_live(graph);
            self.finish_dp_ep_decode_round(launched.is_ok());
            return launched;
        }
        ready.sort_by_key(|lane| lane.slot);

        let baseline = homogeneous_world.map(|(world, generation, world_step)| {
            (
                world,
                generation,
                world_step,
                self.graph_builds,
                std::time::Instant::now(),
            )
        });
        let finished = {
            #[cfg(test)]
            if self.s.session.is_none() {
                let res = (|| -> Result<Vec<Live>> {
                    self.launch(0, graph)?;
                    crate::serve::sim4::sleep_decode(ready.len());
                    let sampled: Vec<i64> = ready
                        .iter()
                        .map(|lane| {
                            crate::serve::sim4::decode_token(lane.slot, lane.steps as usize) as i64
                        })
                        .collect();
                    let terminal = vec![false; ready.len()];
                    let commit = vec![true; ready.len()];
                    self.commit_dense_publications(&mut ready, &sampled, &terminal, None, &commit)
                })();
                match res {
                    Ok(done) => done,
                    Err(err) => {
                        ready.extend(waiting);
                        *lives = ready;
                        self.finish_dp_ep_decode_round(false);
                        return Err(err);
                    }
                }
            } else {
                let res = (|| -> Result<Vec<Live>> {
                    self.submission = self.submission.saturating_add(1);
                    let seq = self.submission;
                    let refs: Vec<&Live> = ready.iter().collect();
                    let (inflight, _) =
                        self.launch_dense_step(&refs, graph, trace_step, 0, seq, false, false)?;
                    self.dense_inflight = Some(inflight);
                    self.prepare_dense_successor_frame(&ready, graph);
                    self.drain_dense_inflight(&mut ready, trace_step, false)
                })();
                match res {
                    Ok(done) => done,
                    Err(err) => {
                        ready.extend(waiting);
                        *lives = ready;
                        self.finish_dp_ep_decode_round(false);
                        return Err(err);
                    }
                }
            }
            #[cfg(not(test))]
            {
                let res = (|| -> Result<Vec<Live>> {
                    self.submission = self.submission.saturating_add(1);
                    let seq = self.submission;
                    let refs: Vec<&Live> = ready.iter().collect();
                    let (inflight, _) =
                        self.launch_dense_step(&refs, graph, trace_step, 0, seq, false, false)?;
                    self.dense_inflight = Some(inflight);
                    self.prepare_dense_successor_frame(&ready, graph);
                    self.drain_dense_inflight(&mut ready, trace_step, false)
                })();
                match res {
                    Ok(done) => done,
                    Err(err) => {
                        ready.extend(waiting);
                        *lives = ready;
                        self.finish_dp_ep_decode_round(false);
                        return Err(err);
                    }
                }
            }
        };

        // The coexec pacer needs the decode-only baseline, not the cost of
        // rendering final replies or waiting for a heterogeneous sibling.
        if let Some((world, generation, world_step, builds_before, began)) = baseline {
            if self.graph_builds == builds_before {
                let us = u64::try_from(began.elapsed().as_micros()).unwrap_or(u64::MAX);
                world.record_dp_ep_graph_duration_us_for_rank(self.rank, graph, us, true);
                world.record_dp_ep_stall_step_us_for_rank(self.rank, generation, world_step, us);
            }
        }
        self.settle_finished_lanes(finished, &mut ready, first_error);
        ready.extend(waiting);
        *lives = ready;
        self.finish_dp_ep_decode_round(true);
        Ok(())
    }

    /// Execute one tagged DP4-EP4 wave (or continuous DP4-EP4 epoch) on this
    /// rank in lockstep with all sibling ranks.
    pub(crate) fn handle_dp_ep_wave(
        &mut self,
        jobs: Vec<BatchRow>,
        work: &Receiver<Job>,
        queue: &mut crate::admission::Queue<Job>,
    ) -> std::result::Result<(), BatchFailure> {
        let Some(world) = self.rank_world() else {
            return Err(BatchFailure::Wave(anyhow::anyhow!(
                "DP-EP wave handler entered without an installed RankWorld"
            )));
        };

        let mut barrier_conns: Vec<NetConn> = Vec::new();
        let mut candidates: Vec<WaveCandidate> = Vec::new();
        let mut deferred_joins: VecDeque<DeferredDpEpJoin> = VecDeque::new();
        let continuous = self.admission_mode.is_continuous();
        let cold_pioneer_enabled = continuous && self.dp_ep_cold_pioneer_enabled();
        let expected_wave_cohort = jobs.len().max(1);
        let narrow_initial_dm = self.narrow_fleet_within_cap(expected_wave_cohort);
        let mut wave_pioneers: Vec<SharedHeadKey> = Vec::new();
        let mut candidate_pioneers: Vec<Option<SharedHeadKey>> = Vec::new();
        let mut packed_refused_graphs: BTreeSet<String> = BTreeSet::new();
        let mut upcast_refused_graphs: BTreeSet<String> = BTreeSet::new();
        let mut warm_cp_refused: BTreeSet<(u64, usize)> = BTreeSet::new();
        let (zero_live_full_main_graph, zero_live_encoder_graph) = self.dp_ep_zero_live_graphs();
        let (zero_live_full_main_two_strip_graph, zero_live_encoder_two_strip_graph) =
            self.dp_ep_zero_live_two_strip_graphs(world.parallelism().ep_prefill_tbo_min_tokens);
        // Attestation requires one common (W,D) for all packed-mask rungs.
        // Capturing the split ceiling once per epoch lets each rank compute
        // fused and split demand/hazards in a single pass over `lives`.
        let split_ceiling = self
            .mtp_catalog
            .as_ref()
            .filter(|_| self.packed_masks.is_some())
            .and_then(|cat| {
                cat.split_verifiers().first().map(|v| {
                    let sa_ext = cat.verifier_sa_extension_depth(v);
                    (v.graph, v.graph.with_sa_extension_depth(sa_ext))
                })
            });
        let hetero_split_catalog = self.dp_ep_hetero_split_catalog();
        self.launch_fingerprint = None;
        self.launch_gate_graph = None;
        let mut initial_vision_slots_left = self.feature_slots.available();

        for BatchRow {
            stream,
            method,
            path,
            body,
            headers,
            enqueued_at,
        } in jobs
        {
            self.note_plan_progress();
            let mut conn = NetConn::new(stream);
            if method == "POST" && path == DP_EP_BARRIER_PATH {
                barrier_conns.push(conn);
                continue;
            }
            if peer_closed(&conn.stream) {
                deferred_joins::discard_dp_ep_batch_prep(&world, &path, &headers);
                self.metrics.offline_completions += 1;
                serve_err!(
                    "[  info  ] stream. client disconnected before DP-EP admission; \
                     request skipped"
                );
                continue;
            }
            grant_origin(&mut conn, &self.cors_origins, &headers);
            let shape = BatchShape::from_path(&path);
            let batchable = batchable_chat_request(self.contract, &method, &path)
                && shape.is_some_and(|shape| !batch_lane_refusal(shape, &path, &headers));
            if !batchable {
                // Non-batchable generation routes (`/v1/completions`,
                // `/api/chat`, `/api/generate`) cannot fall back to unsynchronized
                // single-rank `self.handle` inside a DP-EP wave without risking a
                // LaunchGate deadlock against idle sibling ranks waiting on
                // `dp_ep_agree_step`; refuse fail-closed until a lockstep adapter
                // routes them.
                reply_error(
                    &mut conn,
                    &mut self.metrics,
                    "400 Bad Request",
                    "route is not supported in a DP-EP generation wave",
                    "invalid_request_error",
                    "dp_ep_unsupported_route",
                );
                continue;
            }
            let Some(lane) = prepare_batch_lane(self, &mut conn, &headers, &body, &path) else {
                continue;
            };
            let BatchLane {
                input,
                session,
                req,
                reply,
                stamp,
                precomputed_local_chain,
                precomputed_dm_chain,
            } = lane;
            let protocol = reply.protocol();
            // Audio towers still have no DP-EP execution path; refuse fail-closed
            // before admission. Vision requests execute rank-local `vision*`
            // graphs into their leased feature slot before Wide `prefill*`.
            if input.n > 1 {
                reply_generation_error(
                    &mut conn,
                    &mut self.metrics,
                    protocol,
                    400,
                    "n > 1 is not supported in a DP-EP generation wave; send n = 1",
                    "invalid_request_error",
                    "dp_ep_unsupported_fanout",
                );
                continue;
            }
            if input.audio.is_some() {
                reply_generation_error(
                    &mut conn,
                    &mut self.metrics,
                    protocol,
                    400,
                    "audio tower inputs are not supported in a DP-EP generation wave",
                    "invalid_request_error",
                    "dp_ep_unsupported_tower",
                );
                continue;
            }
            if self.reject_dp_ep_unservable_images(&mut conn, protocol, &input.images) {
                continue;
            }
            let baseline = candidates
                .first()
                .map(|planned| (&planned.input.sampling, planned.input.budget.max(1) as u32));
            if reject_mixed_settings_against(
                &mut conn,
                &mut self.metrics,
                protocol,
                baseline,
                &input,
                self.decode_shared_sampling,
            ) {
                continue;
            }
            if let Err(e) = crate::contract_stage::check_declared_context(
                input.ids.len(),
                input.budget,
                self.context_limit_tokens(),
            ) {
                reply_generation_error(
                    &mut conn,
                    &mut self.metrics,
                    protocol,
                    400,
                    &e.to_string(),
                    "invalid_request_error",
                    "context_limit",
                );
                continue;
            }
            self.capture_request(&method, &path, &body, &headers);
            if !input.images.is_empty() {
                if initial_vision_slots_left == 0 {
                    if continuous && self.feature_slots.capacity() > 0 {
                        let internal_self_test_lane = input.test.is_self_test();
                        enqueue_deferred_join(
                            &mut deferred_joins,
                            DeferredDpEpJoin {
                                payload: DeferredDpEpPayload::Prepared {
                                    join: Box::new(PreparedBatchJoin {
                                        conn,
                                        lane: BatchLane {
                                            input,
                                            session,
                                            req,
                                            reply,
                                            stamp,
                                            precomputed_local_chain,
                                            precomputed_dm_chain,
                                        },
                                        internal_self_test_lane,
                                        enqueued_at: Some(enqueued_at),
                                    }),
                                    head_key: None,
                                },
                                _permit: None,
                            },
                        );
                    } else {
                        reply_capacity_error(
                            &mut conn,
                            &mut self.metrics,
                            protocol,
                            "no vision feature slot is available; retry after active image requests finish",
                            "feature_slot_capacity",
                        );
                    }
                    continue;
                }
                initial_vision_slots_left -= 1;
            }
            if cold_pioneer_enabled && !self.cached.is_empty() {
                self.resident_chain_index
                    .ensure_synced(&self.cached, self.page_tokens);
            }
            let head_key = cold_pioneer_enabled
                .then(|| {
                    self.cold_shared_head_key_with_chain(
                        &input,
                        expected_wave_cohort,
                        precomputed_local_chain.as_ref(),
                    )
                })
                .flatten();
            if let Some(key) = head_key {
                let claimed = !wave_pioneers.contains(&key)
                    && narrow_initial_dm.as_ref().is_none_or(|dm| {
                        dm.try_claim_narrow_pioneer(self.rank, key.as_narrow_key())
                    });
                if !claimed {
                    let internal_self_test_lane = input.test.is_self_test();
                    enqueue_deferred_join(
                        &mut deferred_joins,
                        DeferredDpEpJoin {
                            payload: DeferredDpEpPayload::Prepared {
                                join: Box::new(PreparedBatchJoin {
                                    conn,
                                    lane: BatchLane {
                                        input,
                                        session,
                                        req,
                                        reply,
                                        stamp,
                                        precomputed_local_chain,
                                        precomputed_dm_chain,
                                    },
                                    internal_self_test_lane,
                                    enqueued_at: Some(enqueued_at),
                                }),
                                head_key: Some(key),
                            },
                            _permit: None,
                        },
                    );
                    continue;
                }
                wave_pioneers.push(key);
            }
            candidate_pioneers.push(head_key);
            let lane_idx = candidates.len();
            candidates.push(WaveCandidate {
                stamp,
                session,
                conn,
                req,
                input,
                reply,
                ownership: PrefixOwnership::Batch {
                    lane: lane_idx,
                    max_batch: self.max_batch,
                    page_rebinding_measured: true,
                },
                page_base: lane_idx as i64 * self.pages_per_request(),
                enqueued_at,
            });
        }

        // Admit and stage ONLY this rank's local requests against its own
        // independent KV pool. A local admission refusal answers ONLY this
        // rank's affected clients while keeping the rank alive as a zero-live
        // participant so sibling ranks' EP collectives never stall.
        self.mark_dp_ep_step_finished();
        let _host_pin_pause = self.enter_host_pin_serve_pause_if_pending();
        let mut lives: Vec<Live> = self.admit_dp_ep_initial_wave_with_backpressure(
            candidates,
            &candidate_pioneers,
            continuous,
            &mut deferred_joins,
        );
        for lane in &mut lives {
            let slot_idx = usize::try_from(lane.slot).ok();
            if let Some(key) = slot_idx
                .and_then(|idx| candidate_pioneers.get(idx).copied())
                .flatten()
            {
                if lane.resume.prefix_len < key.boundary
                    && (lane.prefill.is_some() || lane.mtp_prefill.is_some())
                {
                    lane.shared_head_pioneer = Some(key);
                }
            }
        }

        let mut first_error: Option<anyhow::Error> = None;
        let mut trace_step = 0i64;
        let mut decode_waited = 0usize;
        let mut prefill_waited = 0usize;
        let mut prefill_streak = 0usize;
        let mut masked_prefill_streak = 0usize;
        let mut coexec_prefill_streak = 0usize;
        let mut local_prefill_streak = 0usize;
        let mut prefill_bypassed = 0usize;
        let mut prefill_epoch_step = 0u64;
        let mut idle_prefix_pages_cache = IdlePrefixPages::default();
        let mut prefill_first_seen: prefill_select::FastU64Map<u64> =
            prefill_select::FastU64Map::default();
        let mut aged_prefill_cursors: Vec<(u64, (usize, usize))> = Vec::new();
        let hetero_cap = world
            .parallelism()
            .ep_hetero_recv_tokens
            .max(world.parallelism().ep_tbo_hetero_recv_tokens);
        let mut last_metrics_publish = std::time::Instant::now();
        let mut metrics_local_active = false;
        let mut dp_ep_spec_lanes = crate::dp_ep_spec_policy::DpEpRankSpecLanes::default();
        let mut dp_ep_split_lanes = crate::dp_ep_spec_policy::DpEpRankSpecLanes::default();
        let mut dp_ep_spec_candidates: std::collections::BTreeMap<
            usize,
            Option<std::sync::Arc<[crate::dp_ep_spec_policy::DpEpSpecCandidate]>>,
        > = std::collections::BTreeMap::new();
        let mut last_spec_obs: Option<crate::dp_ep_spec_policy::DpEpSpecStepObs> = None;
        // Narrow mode mirrors peer KV pages through `kv_pool`; a live CUDA
        // session without a paged KV pool (e.g. `--deterministic` or
        // static-slice fallback) stays strictly in Wide mode so synthetic test
        // fallback page IDs can never alias live static-slice KV pages.
        let mut dual_epoch = if self.s.session.is_some() && self.kv_pool.is_none() {
            None
        } else {
            world.dual_mode_arc().map(|dm| {
                dual_mode_step::DualModeEpochState::with_digests(
                    dm,
                    self.build_narrow_graph_menu(),
                    std::mem::take(&mut self.dual_mode_digests),
                )
            })
        };
        if let Some(de) = dual_epoch.as_mut() {
            if self.rank == 0 {
                if let Some(cp_menu) = self.build_cp_sharded_kv_menu(world.degree()) {
                    de.dual_mode.cp_sharded_kv().install_menu(cp_menu);
                }
            }
            self.sync_parked_checkpoints_published_only(de);
            de.dual_mode.sync_rank_narrow_pioneers(
                self.rank,
                lives.iter().filter_map(|l| {
                    l.active_shared_head_pioneer()
                        .map(SharedHeadKey::as_narrow_key)
                }),
            );
        }
        let mut prev_wide_fleet_lanes: usize = 0;
        let mut wide_rebalance_step: u64 = 0;
        let mut last_wide_world_step: u64 = 0;
        let mut shadow_refresh_step: u64 = 0;
        let max_spec_width = self.mtp_policy.draft_tokens.saturating_add(1).max(1);
        let mut wide_cp_helpers = cp_wide_exec::WideCpHelperPool::default();

        let abort_epoch = |serving: &mut Serving,
                           dual_epoch: &mut Option<dual_mode_step::DualModeEpochState>,
                           lives: &mut Vec<Live>,
                           deferred: &mut VecDeque<DeferredDpEpJoin>,
                           barriers: &mut Vec<NetConn>,
                           err: &anyhow::Error| {
            serving.clear_dp_ep_step_stall();
            serving.drain_async_wide_peer_hydration_blocking();
            if let Some(mut de) = dual_epoch.take() {
                serving.restore_dual_mode_digests(&mut de);
            }
            serving.launch_gate_graph = None;
            serving.host_restore_abort_all();
            let dead = serving.context_dead;
            serving.abandon_wave_and_clear(lives, std::iter::empty(), Vec::new(), err, dead, true);
            fail_deferred_joins(deferred, &mut serving.metrics, err, dead);
            write_barrier_error(barriers, &err.to_string());
            world.dp_ep_publish_prefill_backlog(serving.rank, 0);
            world.dp_ep_clear_epoch(serving.generation);
            serving.drain_async_reply_snapshots_blocking();
        };

        loop {
            if shutdown::requested() {
                let err = shutdown::error();
                wide_cp_helpers.release_all(self, &world);
                abort_epoch(
                    self,
                    &mut dual_epoch,
                    &mut lives,
                    &mut deferred_joins,
                    &mut barrier_conns,
                    &err,
                );
                return Err(BatchFailure::Wave(err));
            }
            if let Some(reason) = world.abort_reason() {
                let err = anyhow::anyhow!("world aborted during DP-EP wave: {reason}");
                wide_cp_helpers.release_all(self, &world);
                abort_epoch(
                    self,
                    &mut dual_epoch,
                    &mut lives,
                    &mut deferred_joins,
                    &mut barrier_conns,
                    &err,
                );
                return Err(BatchFailure::Wave(err));
            }
            self.note_plan_progress();
            self.poll_async_reply_snapshots();
            // Pre-admission wave boundary: retire any completed async VMM D2H
            // demotions / H2D promotions from the previous GPU step in O(1)
            // non-blocking `cuEventQuery` and adopt deferred overflow host rows.
            // Full `step_vmm_tier_maintenance` runs right after admission below
            // so freshly-finished lanes demote asynchronously in parallel with
            // the upcoming GPU step rather than being synchronously drained
            // microseconds later during admission.
            self.adopt_deferred_host_rows_pre_admit();
            self.poll_async_wide_peer_hydration();
            self.update_host_pin_pressure(lives.len().saturating_add(deferred_joins.len()));

            if continuous {
                self.ingest_dp_ep_joins_with_fleet(
                    &world,
                    work,
                    queue,
                    &mut deferred_joins,
                    &mut lives,
                    &mut barrier_conns,
                    prev_wide_fleet_lanes > 0,
                    &mut wide_cp_helpers,
                );
            } else if !deferred_joins.is_empty() {
                self.prune_disconnected_dp_ep_joins(&world, &mut deferred_joins);
            }
            self.retire_disconnected_dp_ep_lanes(&mut lives, &mut first_error);
            self.promote_dp_ep_host_returns(&mut lives, &mut first_error);

            if let Err(err) =
                self.advance_dp_ep_local_rungs_for_mode(&mut lives, dual_epoch.as_ref())
            {
                wide_cp_helpers.release_all(self, &world);
                abort_epoch(
                    self,
                    &mut dual_epoch,
                    &mut lives,
                    &mut deferred_joins,
                    &mut barrier_conns,
                    &err,
                );
                return Err(BatchFailure::Wave(err));
            }
            if let Some(de) = dual_epoch.as_mut() {
                self.reconcile_narrow_pioneer_publications(de, &mut lives);
            }
            self.settle_and_grow_dp_ep_lanes(&mut lives, &mut first_error);
            if continuous && !deferred_joins.is_empty() {
                // Non-blocking poll after rank-local rung syncs so any reply
                // snapshot that completed on `self.stream` commits before the
                // second admission pass runs prefix lookups.
                self.poll_async_reply_snapshots();
                // Reclaim helper scratch KV leases before admitting new client
                // joins so arriving prompts never hit spurious KV exhaustion or
                // scratch slot collisions.
                wide_cp_helpers.release_all(self, &world);
                let newly_admitted = self.admit_deferred_dp_ep_joins_with_fleet(
                    &mut deferred_joins,
                    &mut lives,
                    &mut barrier_conns,
                    prev_wide_fleet_lanes > 0,
                );
                if newly_admitted > 0 {
                    wide_cp_helpers.release_conflicting_slots(self, &world, &lives);
                    self.sweep_done_lanes(&mut lives, &mut first_error);
                    if let Some(de) = dual_epoch.as_mut() {
                        if de.dual_mode.active_mode() == crate::dual_mode::ExecutionMode::Narrow {
                            self.sync_parked_checkpoints_published_only(de);
                        }
                    }
                    if let Err(err) =
                        self.advance_dp_ep_local_rungs_for_mode(&mut lives, dual_epoch.as_ref())
                    {
                        wide_cp_helpers.release_all(self, &world);
                        abort_epoch(
                            self,
                            &mut dual_epoch,
                            &mut lives,
                            &mut deferred_joins,
                            &mut barrier_conns,
                            &err,
                        );
                        return Err(BatchFailure::Wave(err));
                    }
                }
            }
            // Post-admission wave boundary: run async Two-Tier VMM maintenance
            // after `settle_and_grow_dp_ep_lanes` and deferred join admission so
            // newly-finished lanes demote on `copy_stream` concurrently with the
            // upcoming GPU step (1-branch no-op on pure-VRAM boots).
            self.step_vmm_tier_maintenance();
            self.maintain_host_tier_headroom();

            world.dp_ep_publish_prefill_backlog(
                self.rank,
                dp_ep_live_pending_prefill_pages(&lives, self.page_tokens),
            );

            let skip_dual_mode_turn = dual_epoch.as_ref().is_some_and(|dm_epoch| {
                dual_mode_step::can_skip_steady_wide_dual_mode_turn(dm_epoch, prev_wide_fleet_lanes)
            });
            if !skip_dual_mode_turn {
                if let Some(dm_epoch) = dual_epoch.as_mut() {
                    if dm_epoch.dual_mode.active_mode() == crate::dual_mode::ExecutionMode::Narrow {
                        wide_cp_helpers.release_all(self, &world);
                    }
                    let dm_cached_before = self.cached_head_sig();
                    match self.dual_mode_step_turn(
                        &world,
                        dm_epoch,
                        &mut lives,
                        deferred_joins.len(),
                        continuous,
                        &mut trace_step,
                        &mut first_error,
                        work,
                        queue,
                    ) {
                        Ok(dual_mode_step::DualModeLoopControl::BreakDone) => {
                            self.clear_dp_ep_step_stall();
                            wide_cp_helpers.release_all(self, &world);
                            world.dp_ep_publish_prefill_backlog(self.rank, 0);
                            break;
                        }
                        Ok(dual_mode_step::DualModeLoopControl::ContinueLoop) => {
                            if self.round_journal.enabled() {
                                self.round_journal.end_round(std::time::Instant::now());
                            }
                            wide_cp_helpers.release_all(self, &world);
                            prev_wide_fleet_lanes = 0;
                            shadow_refresh_step = shadow_refresh_step.wrapping_add(1);
                            if let Err(err) =
                                self.try_shadow_eplb_refresh_step(&world, shadow_refresh_step)
                            {
                                if let Some(mut de) = dual_epoch.take() {
                                    self.cleanup_dual_mode_epoch(&mut de);
                                    self.restore_dual_mode_digests(&mut de);
                                }
                                abort_epoch(
                                    self,
                                    &mut dual_epoch,
                                    &mut lives,
                                    &mut deferred_joins,
                                    &mut barrier_conns,
                                    &err,
                                );
                                return Err(BatchFailure::Wave(err));
                            }
                            self.poll_async_reply_snapshots();
                            let cached_changed = self.cached_head_sig() != dm_cached_before;
                            let local_active_now = lives
                                .iter()
                                .any(|lane| !lane.done && !lane.host_return_pending());
                            let metrics_due = dp_ep_metrics_due(
                                metrics_local_active,
                                local_active_now,
                                last_metrics_publish.elapsed(),
                            );
                            metrics_local_active = local_active_now;
                            if cached_changed || metrics_due {
                                self.sync_parked_checkpoints_published_only(dm_epoch);
                            }
                            if metrics_due {
                                self.drain_shadow_probe_metrics();
                                self.publish_metrics_snapshot();
                                last_metrics_publish = std::time::Instant::now();
                            }
                            continue;
                        }
                        Ok(dual_mode_step::DualModeLoopControl::RunWideStep) => {}
                        Err(err) => {
                            wide_cp_helpers.release_all(self, &world);
                            if let Some(mut de) = dual_epoch.take() {
                                self.cleanup_dual_mode_epoch(&mut de);
                                self.restore_dual_mode_digests(&mut de);
                            }
                            abort_epoch(
                                self,
                                &mut dual_epoch,
                                &mut lives,
                                &mut deferred_joins,
                                &mut barrier_conns,
                                &err,
                            );
                            return Err(BatchFailure::Wave(err));
                        }
                    }
                }
            } else if let Some(dm_epoch) = dual_epoch.as_mut() {
                // Steady Wide mode skips `dual_mode_step_turn`, so prune
                // retired lanes out of `dm_epoch.digests.lanes` here before
                // `try_wide_rebalance_step` runs.
                self.prune_retired_wide_digest_lanes(dm_epoch, &lives);
            }

            wide_rebalance_step = wide_rebalance_step.wrapping_add(1);
            shadow_refresh_step = shadow_refresh_step.wrapping_add(1);
            if let Some(dm_epoch) = dual_epoch.as_mut() {
                if let Err(err) = self.try_wide_rebalance_step(
                    &world,
                    dm_epoch,
                    &mut lives,
                    wide_rebalance_step,
                    deferred_joins.len(),
                ) {
                    wide_cp_helpers.release_all(self, &world);
                    if let Some(mut de) = dual_epoch.take() {
                        self.cleanup_dual_mode_epoch(&mut de);
                        self.restore_dual_mode_digests(&mut de);
                    }
                    abort_epoch(
                        self,
                        &mut dual_epoch,
                        &mut lives,
                        &mut deferred_joins,
                        &mut barrier_conns,
                        &err,
                    );
                    return Err(BatchFailure::Wave(err));
                }
                if !wide_cp_helpers.is_empty() {
                    wide_cp_helpers.release_conflicting_slots(self, &world, &lives);
                }
            }
            if let Err(err) = self.try_shadow_eplb_refresh_step(&world, shadow_refresh_step) {
                wide_cp_helpers.release_all(self, &world);
                if let Some(mut de) = dual_epoch.take() {
                    self.cleanup_dual_mode_epoch(&mut de);
                    self.restore_dual_mode_digests(&mut de);
                }
                abort_epoch(
                    self,
                    &mut dual_epoch,
                    &mut lives,
                    &mut deferred_joins,
                    &mut barrier_conns,
                    &err,
                );
                return Err(BatchFailure::Wave(err));
            }

            let ready = DpEpReady::classify(&lives);
            let split_only = split_ceiling.is_some()
                && self
                    .mtp_catalog
                    .as_ref()
                    .is_some_and(|catalog| !catalog.has_fused_draft());
            let split_route = ready.masked_spec || split_only;
            let mut report = DpEpRankStepReport::default();
            let packed_offers = self.dp_ep_prefill_offers_or_clear(
                ready.has_prefill,
                &lives,
                &packed_refused_graphs,
                &upcast_refused_graphs,
                continuous,
                hetero_cap,
                &mut prefill_first_seen,
                prefill_epoch_step,
                &mut report,
            );

            let spec_adaptive = self.mtp_policy.adaptive && !self.deterministic;
            let spec_lanes = ready.spec;
            let fused_demand_graphs = (!split_route)
                .then(|| {
                    self.mtp_catalog
                        .as_ref()
                        .and_then(|cat| cat.dp_ep_demand_graphs())
                })
                .flatten();
            let (spec_demand, (split_tokens, split_submitted_lanes, split_first_draft_floor)) =
                if spec_lanes > 0 {
                    // A non-adaptive active rank disables adaptive election fleet-wide.
                    self.dp_ep_spec_demand_and_split(
                        &lives,
                        fused_demand_graphs,
                        split_ceiling.as_ref().map(|(_, eff)| eff),
                        spec_adaptive.then_some((
                            &dp_ep_spec_lanes,
                            &dp_ep_split_lanes,
                            &mut report.spec_lane_hazards,
                        )),
                    )
                } else {
                    (None, (0, 0, 0))
                };
            let spec_desired = spec_demand.map(|(sum, _)| sum).filter(|&sum| sum > 0);
            let spec_selected = if spec_lanes > 0
                && !split_route
                && self
                    .mtp_catalog
                    .as_ref()
                    .is_some_and(|cat| !cat.graphs().is_empty())
            {
                match self.dp_ep_spec_graph_for_tokens(spec_lanes, spec_desired) {
                    Ok(named) => Some(named),
                    Err(err) => {
                        wide_cp_helpers.release_all(self, &world);
                        abort_epoch(
                            self,
                            &mut dual_epoch,
                            &mut lives,
                            &mut deferred_joins,
                            &mut barrier_conns,
                            &err,
                        );
                        return Err(BatchFailure::Wave(err));
                    }
                }
            } else {
                None
            };
            let width_one_masked_ok = ready.masked_spec
                && self
                    .packed_masks
                    .as_ref()
                    .is_some_and(|pm| pm.width_one_ready_for(&lives));
            let spec_width_one_graph = (spec_lanes > 0
                && (!ready.masked_spec || width_one_masked_ok))
                .then(|| self.dp_ep_spec_width_one_graph_for(spec_lanes))
                .flatten();

            let decode_lanes = ready.dense;
            let decode_graph = if decode_lanes > 0 {
                match self.dp_ep_decode_graph(decode_lanes) {
                    Ok(g) => Some(g),
                    Err(err) => {
                        wide_cp_helpers.release_all(self, &world);
                        abort_epoch(
                            self,
                            &mut dual_epoch,
                            &mut lives,
                            &mut deferred_joins,
                            &mut barrier_conns,
                            &err,
                        );
                        return Err(BatchFailure::Wave(err));
                    }
                }
            } else {
                None
            };

            let spec_candidates = if spec_adaptive {
                spec_selected.as_ref().and_then(|g| {
                    dp_ep_spec_candidates
                        .entry(g.graph.batch)
                        .or_insert_with(|| self.dp_ep_spec_candidates_for_batch(g.graph.batch))
                        .as_ref()
                        .map(std::sync::Arc::clone)
                })
            } else {
                None
            };

            let has_local_prefill =
                packed_offers.has_any() || report.prefill_candidates.iter().any(|c| c.native);
            report.generation = self.generation;
            report.spec_lanes = spec_lanes;
            report.split_tokens = split_tokens;
            report.split_submitted_lanes = split_submitted_lanes;
            report.split_first_draft_floor = split_first_draft_floor;
            report.split_bounds_shape = split_ceiling.map(|(raw, _)| (raw.width, raw.lane_limit()));
            report.max_split_tokens = self.mtp_policy.max_verification_tokens;
            report.native_masked_spec = ready.masked_spec;
            if split_route {
                report.masked_verifiers = Some(
                    self.mtp_catalog
                        .as_ref()
                        .filter(|_| self.packed_masks.is_some())
                        .map_or_else(|| std::sync::Arc::from([]), |cat| cat.dp_ep_verifier_rows()),
                );
            }
            if spec_lanes > 0 {
                if let Some((verifiers, proposals)) = hetero_split_catalog.as_ref() {
                    report.hetero_split_verifiers = Some(std::sync::Arc::clone(verifiers));
                    report.hetero_split_proposals = Some(std::sync::Arc::clone(proposals));
                }
            }
            report.spec_batch = spec_selected.as_ref().map_or(0, |g| g.graph.batch);
            report.spec_width = spec_selected.as_ref().map_or(0, |g| g.graph.width);
            report.spec_packed = spec_selected.as_ref().map_or(0, |g| g.graph.packed);
            report.spec_graph = spec_selected.map(|g| g.name);
            report.pending_only_batch = spec_width_one_graph
                .filter(|_| spec_demand.is_some_and(|(_, pending_only)| pending_only))
                .map_or(0, |g| g.graph.batch);
            report.spec_width_one_graph = spec_width_one_graph.map(|g| g.name.clone());
            report.width_one_masked_ok = width_one_masked_ok;
            report.spec_adaptive = spec_adaptive;
            report.spec_split_midpoint =
                self.mtp_confidence && self.mtp_policy.adaptive && !self.deterministic;
            report.spec_candidates = spec_candidates;
            report.last_spec_obs = last_spec_obs.take();
            report.decode_lanes = decode_lanes;
            report.decode_graph = decode_graph;
            report.decode_tokens = decode_lanes;
            report.decode_waited = if decode_lanes > 0 { decode_waited } else { 0 };
            report.prefill_waited = if has_local_prefill { prefill_waited } else { 0 };
            report.prefill_streak = prefill_streak;
            report.masked_prefill_streak = masked_prefill_streak;
            report.coexec_prefill_streak = coexec_prefill_streak;
            report.local_prefill_streak = local_prefill_streak;
            let has_local_decode_or_spec = report.decode_lanes > 0 || report.spec_lanes > 0;
            report.prefill_bypassed = if has_local_prefill {
                prefill_bypassed
            } else {
                0
            };
            report.prefill_epoch_step = prefill_epoch_step;
            report.qos_flags = super::qos::rank_qos_flags(&lives);
            report.zero_live_full_main_graph = zero_live_full_main_graph.clone();
            report.zero_live_encoder_graph = zero_live_encoder_graph.clone();
            report.zero_live_full_main_two_strip_graph =
                zero_live_full_main_two_strip_graph.clone();
            report.zero_live_encoder_two_strip_graph = zero_live_encoder_two_strip_graph.clone();
            report.continuous = continuous;
            report.deferred_joins = deferred_joins.len();
            report.pending_host_returns = ready.host_returns;
            wide_cp_helpers.reconcile_and_prune(self, &world, &lives, last_wide_world_step);
            if let Some(pool) = self.kv_pool.as_ref() {
                // Live `PagePool::capacity()` is the authoritative pooled KV
                // denominator (superseding the pre-wave mapped-page boot seed in
                // `RankWorld::init_dp_ep_router`). Headroom includes free pages,
                // reclaimable follower peer blocks, and idle unpinned prefix
                // cache leases with no live descendant (`slots_with_live_subtree`),
                // matching `evict_idle_prefixes_until` so a warm resident prefix
                // cache never permanently trips the 90% watermark.
                let cap = pool.capacity();
                let pins = self
                    .continuations
                    .snapshot_pinned_anchors(self.cache_now_ms());
                let idle_prefix_pages = idle_prefix_pages_cache.get(&self.cached, pins);
                report.kv_capacity_pages = cap;
                report.kv_free_pages = pool
                    .free_pages()
                    .saturating_add(self.peer_block_cache.reclaimable_pages())
                    .saturating_add(idle_prefix_pages)
                    .min(cap);
            }

            self.prepare_wide_cp_prefill_report(
                &world,
                dual_epoch.as_ref(),
                &lives,
                &upcast_refused_graphs,
                &warm_cp_refused,
                &wide_cp_helpers,
                &prefill_first_seen,
                prefill_epoch_step,
                last_wide_world_step,
                &mut report,
            );

            let (decision, rank_plan) = match world.dp_ep_agree_step(self.rank, report) {
                Ok(agreed) => agreed,
                Err(err) => {
                    wide_cp_helpers.release_all(self, &world);
                    abort_epoch(
                        self,
                        &mut dual_epoch,
                        &mut lives,
                        &mut deferred_joins,
                        &mut barrier_conns,
                        &err,
                    );
                    return Err(BatchFailure::Wave(err));
                }
            };
            last_wide_world_step = decision.world_step;
            prev_wide_fleet_lanes =
                dual_mode_step::wide_decision_fleet_lane_lower_bound(&decision, max_spec_width);

            if matches!(decision.kind, DpEpStepKind::Done) {
                self.clear_dp_ep_step_stall();
                self.drain_async_reply_snapshots_blocking();
                wide_cp_helpers.release_all(self, &world);
                world.dp_ep_publish_prefill_backlog(self.rank, 0);
                if let Some(de) = dual_epoch.as_ref() {
                    de.dual_mode.reset_to_narrow_on_idle();
                }
                break;
            }
            if matches!(decision.kind, DpEpStepKind::WaitHostReturn) {
                wide_cp_helpers.release_all(self, &world);
                prefill_waited = 0;
                prefill_streak = 0;
                masked_prefill_streak = 0;
                coexec_prefill_streak = 0;
                local_prefill_streak = 0;
                prefill_bypassed = 0;
                self.advance_dp_ep_host_return_after_step(None, &lives);
                continue;
            }
            if matches!(decision.kind, DpEpStepKind::WaitJoin) {
                self.clear_dp_ep_step_stall();
                self.poll_async_reply_snapshots();
                wide_cp_helpers.release_all(self, &world);
                prefill_waited = 0;
                prefill_streak = 0;
                masked_prefill_streak = 0;
                coexec_prefill_streak = 0;
                local_prefill_streak = 0;
                prefill_bypassed = 0;
                if self.has_pending_async_wide_peer_hydration() {
                    self.wait_async_wide_peer_hydration_event(DP_EP_JOIN_WAIT_SLICE);
                } else if world.dp_ep_pending_joins_for(self.rank) > 0 {
                    if let Ok(job) = work.recv_timeout(DP_EP_JOIN_WAIT_SLICE) {
                        ingest_job(queue, &mut self.metrics, job);
                    }
                } else {
                    world.dp_ep_wait_for_join_or_abort(DP_EP_JOIN_WAIT_SLICE);
                }
                continue;
            }

            // Preserve Wide CP helper KV mirrors across interleaved `Decode`,
            // `Speculative`, and non-CP waves so multi-chunk `CP4-EP4` /
            // `DP2-CP2-EP4` prompts survive continuous `defer_cp` decode turns
            // (`#2516`). Mirrors are reconciled against owner cursors, slot
            // collisions, decode VRAM headroom, and idle TTL by
            // `WideCpHelperPool::reconcile_and_prune`. When this rank executes
            // an active non-CP prefill, drop dormant helper Engram arms first
            // so helper `PrefetchSlot`s never contend with active lookahead.
            if !wide_cp_helpers.is_empty() {
                let local_non_cp_prefill = match decision.kind {
                    DpEpStepKind::PackedPrefill => decision
                        .active_ranks
                        .get(self.rank)
                        .copied()
                        .unwrap_or(false),
                    DpEpStepKind::Prefill => {
                        decision.cp_prefill.is_none()
                            && decision
                                .active_ranks
                                .get(self.rank)
                                .copied()
                                .unwrap_or(false)
                    }
                    DpEpStepKind::HeteroMain | DpEpStepKind::HeteroSplit => {
                        decision.cp_prefill.is_none()
                            && matches!(
                                decision.per_rank_actions.get(self.rank),
                                Some(DpEpRankAction::Prefill(_) | DpEpRankAction::PackedPrefill(_))
                            )
                    }
                    _ => false,
                };
                if local_non_cp_prefill {
                    wide_cp_helpers.clear_prearmed();
                }
            }

            // Carry the validated per-rank `RankStepPlan` from `DpEpWavePlan`
            // directly into step execution so active vs zero-live participation
            // is governed by the world-agreed plan on every EP collective.
            let rank_plan = match rank_plan {
                Some(plan)
                    if plan.rank == self.rank
                        && plan.is_idle_participant
                            != decision
                                .active_ranks
                                .get(self.rank)
                                .copied()
                                .unwrap_or(false) =>
                {
                    plan
                }
                other => {
                    let err = anyhow::anyhow!(
                        "DP-EP step {} missing or inconsistent RankStepPlan for rank {}: {:?}",
                        decision.world_step,
                        self.rank,
                        other
                    );
                    wide_cp_helpers.release_all(self, &world);
                    abort_epoch(
                        self,
                        &mut dual_epoch,
                        &mut lives,
                        &mut deferred_joins,
                        &mut barrier_conns,
                        &err,
                    );
                    return Err(BatchFailure::Wave(err));
                }
            };
            let active = !rank_plan.is_idle_participant && rank_plan.live_tokens > 0;
            prefill_streak = decision.next_prefill_streak(prefill_streak);
            masked_prefill_streak = decision.next_masked_prefill_streak(
                self.rank,
                masked_prefill_streak,
                ready.masked_spec,
            );
            coexec_prefill_streak = decision.next_coexec_prefill_streak(
                self.rank,
                coexec_prefill_streak,
                has_local_decode_or_spec,
            );
            local_prefill_streak = decision.next_local_prefill_streak(
                self.rank,
                local_prefill_streak,
                has_local_decode_or_spec,
            );
            let offer_epoch_step = prefill_epoch_step;
            let prefill_select = if continuous {
                PrefillSelectContext::continuous_with(&prefill_first_seen, offer_epoch_step)
            } else {
                PrefillSelectContext::closed()
            };
            Self::advance_prefill_epoch_step(&decision, &mut prefill_epoch_step);
            if continuous && prefill_epoch_step > offer_epoch_step {
                prefill_select::snapshot_aged_prefill_cursors(
                    &lives,
                    &prefill_first_seen,
                    offer_epoch_step,
                    &mut aged_prefill_cursors,
                );
            }
            match decision.kind {
                DpEpStepKind::PackedPrefill | DpEpStepKind::Prefill => {
                    if !has_local_prefill || active {
                        prefill_waited = 0;
                        prefill_bypassed = 0;
                    } else {
                        prefill_bypassed = prefill_bypassed.saturating_add(1);
                    }
                }
                DpEpStepKind::HeteroMain | DpEpStepKind::HeteroSplit => {
                    crate::dp_ep_schedule::update_hetero_prefill_counters(
                        &decision,
                        self.rank,
                        has_local_prefill,
                        &mut prefill_waited,
                        &mut prefill_bypassed,
                    );
                }
                DpEpStepKind::Speculative | DpEpStepKind::Decode => {
                    if has_local_prefill {
                        prefill_waited = prefill_waited.saturating_add(1);
                    } else {
                        prefill_waited = 0;
                        prefill_bypassed = 0;
                    }
                }
                DpEpStepKind::Done
                | DpEpStepKind::WaitJoin
                | DpEpStepKind::WaitHostReturn
                | DpEpStepKind::UnavailableSpec => {}
            }
            let cached_before = self.cached_head_sig();
            let mut credited_decode_round: Option<i64> = None;
            let wave_phase_kind = match decision.kind {
                DpEpStepKind::PackedPrefill | DpEpStepKind::Prefill => {
                    Some(super::phase_metrics::PhaseKind::Prefill)
                }
                DpEpStepKind::Speculative | DpEpStepKind::Decode => {
                    Some(super::phase_metrics::PhaseKind::Decode)
                }
                DpEpStepKind::HeteroMain | DpEpStepKind::HeteroSplit => {
                    let any_prefill = decision.per_rank_actions.iter().any(|a| {
                        matches!(
                            a,
                            DpEpRankAction::Prefill(_) | DpEpRankAction::PackedPrefill(_)
                        )
                    });
                    let any_decode = decision.per_rank_actions.iter().any(|a| {
                        matches!(
                            a,
                            DpEpRankAction::Decode(_)
                                | DpEpRankAction::SpecWidthOne(_)
                                | DpEpRankAction::SplitVerify { .. }
                        )
                    });
                    Some(match (any_prefill, any_decode) {
                        (true, true) => super::phase_metrics::PhaseKind::Hetero,
                        (true, false) => super::phase_metrics::PhaseKind::Prefill,
                        (false, _) => super::phase_metrics::PhaseKind::Decode,
                    })
                }
                DpEpStepKind::Done
                | DpEpStepKind::WaitJoin
                | DpEpStepKind::WaitHostReturn
                | DpEpStepKind::UnavailableSpec => None,
            };
            if wave_phase_kind.is_some() {
                self.observe_dp_ep_step_stall();
            }
            let wave_phase_began = std::time::Instant::now();

            match decision.kind {
                DpEpStepKind::Done
                | DpEpStepKind::WaitJoin
                | DpEpStepKind::WaitHostReturn
                | DpEpStepKind::UnavailableSpec => {
                    unreachable!()
                }
                DpEpStepKind::PackedPrefill => {
                    self.launch_gate_graph = None;
                    self.launch_fingerprint = Some(decision.fingerprint);
                    let builds_before = self.graph_builds;
                    let step_began = std::time::Instant::now();
                    let step_res = if active {
                        self.dp_ep_run_packed_prefill(
                            &mut lives,
                            &decision.graph,
                            rank_plan.live_tokens,
                            &packed_offers,
                            &mut packed_refused_graphs,
                            prefill_select.next_epoch(),
                        )
                    } else {
                        self.launch_dp_ep_zero_live(&decision.graph)
                    };
                    if let Err(err) = step_res {
                        wide_cp_helpers.release_all(self, &world);
                        abort_epoch(
                            self,
                            &mut dual_epoch,
                            &mut lives,
                            &mut deferred_joins,
                            &mut barrier_conns,
                            &err,
                        );
                        return Err(BatchFailure::Wave(err));
                    }
                    if active {
                        self.dp_ep_record_homogeneous_duration(
                            &world,
                            &decision.graph,
                            builds_before,
                            step_began,
                        );
                    }
                    self.sweep_done_lanes(&mut lives, &mut first_error);
                }
                DpEpStepKind::Prefill => {
                    self.launch_gate_graph = None;
                    self.launch_fingerprint = Some(decision.fingerprint);
                    let builds_before = self.graph_builds;
                    let step_began = std::time::Instant::now();
                    let (step_res, record_duration) =
                        if let Some(cp_plan) = decision.cp_prefill.as_deref() {
                            let is_owner = cp_plan.per_rank_owner.get(self.rank).copied().flatten()
                                == Some(self.rank);
                            let res = self.dp_ep_run_wide_cp_step(
                                &world,
                                dual_epoch.as_mut(),
                                cp_plan,
                                decision.world_step,
                                &mut lives,
                                &mut wide_cp_helpers,
                                &mut upcast_refused_graphs,
                                &mut warm_cp_refused,
                                prefill_select,
                            );
                            (res, is_owner)
                        } else if active {
                            (
                                self.dp_ep_run_active_prefill_rung(
                                    &mut lives,
                                    &decision.graph,
                                    &mut upcast_refused_graphs,
                                    prefill_select,
                                ),
                                true,
                            )
                        } else {
                            (self.launch_dp_ep_zero_live(&decision.graph), false)
                        };
                    if let Err(err) = step_res {
                        wide_cp_helpers.release_all(self, &world);
                        abort_epoch(
                            self,
                            &mut dual_epoch,
                            &mut lives,
                            &mut deferred_joins,
                            &mut barrier_conns,
                            &err,
                        );
                        return Err(BatchFailure::Wave(err));
                    }
                    if record_duration {
                        self.dp_ep_record_homogeneous_duration(
                            &world,
                            &decision.graph,
                            builds_before,
                            step_began,
                        );
                    }
                    self.sweep_done_lanes(&mut lives, &mut first_error);
                }
                DpEpStepKind::Speculative => {
                    self.launch_gate_graph = None;
                    self.launch_fingerprint = Some(decision.fingerprint);
                    decode_waited = dense_wait_after_step(
                        DenseWaitStep::Speculative,
                        decode_lanes,
                        decode_waited,
                    );
                    let exec_graph = decision
                        .split_midpoint_verify
                        .as_deref()
                        .unwrap_or(&decision.graph);
                    let bypass_midpoint = decision.split_midpoint_verify.is_some();
                    let step_began = std::time::Instant::now();
                    let builds_before = self.graph_builds;
                    let step_res = if active {
                        self.dp_ep_run_active_spec_step_tracked_with(
                            &mut lives,
                            exec_graph,
                            trace_step,
                            &mut first_error,
                            Some(&mut dp_ep_spec_lanes),
                            Some(&mut dp_ep_split_lanes),
                            bypass_midpoint,
                        )
                    } else {
                        self.launch_dp_ep_zero_live_with(exec_graph, bypass_midpoint)
                            .map(|()| (0, 0, 0, 0))
                    };
                    let (submitted_lanes, emitted_tokens, offered_trials, accepted_drafts) =
                        match step_res {
                            Ok(stats) => stats,
                            Err(err) => {
                                if decision.graph.starts_with("packed-verify") {
                                    // Clear any agreed midpoint shape if phase 2 failed after agreement.
                                    let _ = world.dp_ep_split.take_rank_agreed(self.rank);
                                    // Peers may already be waiting on the proposal or verifier.
                                    world.abort_in_wave(
                                        self.rank,
                                        self.generation,
                                        format!("{err:#}"),
                                    );
                                }
                                wide_cp_helpers.release_all(self, &world);
                                abort_epoch(
                                    self,
                                    &mut dual_epoch,
                                    &mut lives,
                                    &mut deferred_joins,
                                    &mut barrier_conns,
                                    &err,
                                );
                                return Err(BatchFailure::Wave(err));
                            }
                        };
                    let wall_us =
                        u64::try_from(step_began.elapsed().as_micros()).unwrap_or(u64::MAX);
                    let midpoint =
                        if !bypass_midpoint && decision.graph.starts_with("packed-verify") {
                            world.dp_ep_split.take_rank_agreed(self.rank)
                        } else {
                            None
                        };
                    if active {
                        self.dp_ep_record_spec_duration(
                            &world,
                            exec_graph,
                            midpoint,
                            builds_before,
                            wall_us,
                        );
                        if self.graph_builds == builds_before {
                            world.record_dp_ep_stall_step_us_for_rank(
                                self.rank,
                                decision.generation,
                                decision.world_step,
                                wall_us,
                            );
                        }
                    }
                    let executed_split_shape = resolved_split_outcome_shape(
                        self.mtp_catalog.as_ref(),
                        &decision,
                        midpoint,
                    );
                    last_spec_obs = self.dp_ep_spec_step_obs(
                        &decision,
                        executed_split_shape,
                        submitted_lanes,
                        emitted_tokens,
                        offered_trials,
                        accepted_drafts,
                        wall_us,
                        builds_before,
                    );
                    if let Some((batch, packed)) = executed_split_shape {
                        world.dp_ep_split.record_outcome(
                            self.rank,
                            crate::mtp_serve::dp_ep_split_depth::DpEpSplitRankOutcome {
                                world_step: decision.world_step,
                                batch,
                                packed,
                                submitted_lanes,
                                emitted_tokens,
                                wall_us,
                                steady: self.graph_builds == builds_before,
                            },
                        );
                    }
                    trace_step = trace_step.saturating_add(1);
                    if active {
                        credited_decode_round = Some(trace_step);
                    }
                }
                DpEpStepKind::Decode => {
                    self.launch_gate_graph = None;
                    self.launch_fingerprint = Some(decision.fingerprint);
                    decode_waited =
                        dense_wait_after_step(DenseWaitStep::Decode, decode_lanes, decode_waited);
                    let step_res = if active {
                        self.dp_ep_run_active_decode_step(
                            &mut lives,
                            &decision.graph,
                            trace_step,
                            &mut first_error,
                            Some((&world, decision.generation, decision.world_step)),
                        )
                    } else {
                        self.launch_dp_ep_zero_live(&decision.graph)
                    };
                    if let Err(err) = step_res {
                        wide_cp_helpers.release_all(self, &world);
                        abort_epoch(
                            self,
                            &mut dual_epoch,
                            &mut lives,
                            &mut deferred_joins,
                            &mut barrier_conns,
                            &err,
                        );
                        return Err(BatchFailure::Wave(err));
                    }
                    trace_step = trace_step.saturating_add(1);
                    if active {
                        credited_decode_round = Some(trace_step);
                    }
                }
                DpEpStepKind::HeteroMain => {
                    let Some(action) = decision.per_rank_actions.get(self.rank).cloned() else {
                        let err = anyhow::anyhow!(
                            "DP-EP hetero step {} missing per-rank action for rank {}",
                            decision.world_step,
                            self.rank
                        );
                        wide_cp_helpers.release_all(self, &world);
                        abort_epoch(
                            self,
                            &mut dual_epoch,
                            &mut lives,
                            &mut deferred_joins,
                            &mut barrier_conns,
                            &err,
                        );
                        return Err(BatchFailure::Wave(err));
                    };
                    self.launch_fingerprint = Some(decision.fingerprint);
                    self.launch_gate_graph = Some(decision.graph.clone());
                    let swept_prefill = matches!(
                        action,
                        DpEpRankAction::Prefill(_) | DpEpRankAction::PackedPrefill(_)
                    );
                    let is_hetero_decode = matches!(
                        action,
                        DpEpRankAction::Decode(_) | DpEpRankAction::SpecWidthOne(_)
                    );
                    let hetero_prefill_graph = swept_prefill.then(|| action.graph().to_owned());
                    let builds_before = self.graph_builds;
                    let step_began = std::time::Instant::now();
                    let mut hetero_coexec_meta: Option<(usize, usize)> = None;
                    let step_res = match action {
                        DpEpRankAction::Prefill(g) => {
                            if let Some(cp) = decision.cp_prefill.as_deref() {
                                self.dp_ep_run_wide_cp_step(
                                    &world,
                                    dual_epoch.as_mut(),
                                    cp,
                                    decision.world_step,
                                    &mut lives,
                                    &mut wide_cp_helpers,
                                    &mut upcast_refused_graphs,
                                    &mut warm_cp_refused,
                                    prefill_select,
                                )
                            } else {
                                self.dp_ep_run_active_prefill_rung_with_meta(
                                    &mut lives,
                                    &g,
                                    &mut upcast_refused_graphs,
                                    prefill_select,
                                )
                                .map(|meta| {
                                    hetero_coexec_meta = meta;
                                })
                            }
                        }
                        DpEpRankAction::PackedPrefill(g) => self.dp_ep_run_packed_prefill(
                            &mut lives,
                            &g,
                            rank_plan.live_tokens,
                            &packed_offers,
                            &mut packed_refused_graphs,
                            prefill_select.next_epoch(),
                        ),
                        DpEpRankAction::Decode(g) => {
                            decode_waited = dense_wait_after_step(
                                DenseWaitStep::Decode,
                                decode_lanes,
                                decode_waited,
                            );
                            let res = self.dp_ep_run_active_decode_step(
                                &mut lives,
                                &g,
                                trace_step,
                                &mut first_error,
                                None,
                            );
                            if res.is_ok() {
                                trace_step = trace_step.saturating_add(1);
                                credited_decode_round = Some(trace_step);
                            }
                            res
                        }
                        DpEpRankAction::SpecWidthOne(g) => {
                            decode_waited = dense_wait_after_step(
                                DenseWaitStep::SpecWidthOne,
                                decode_lanes,
                                decode_waited,
                            );
                            let res = self
                                .dp_ep_run_active_spec_step(
                                    &mut lives,
                                    &g,
                                    trace_step,
                                    &mut first_error,
                                    None,
                                )
                                .map(|_| ());
                            if res.is_ok() {
                                trace_step = trace_step.saturating_add(1);
                                credited_decode_round = Some(trace_step);
                            }
                            res
                        }
                        DpEpRankAction::SplitVerify { .. } => Err(anyhow::anyhow!(
                            "unexpected SplitVerify action in HeteroMain step {}",
                            decision.world_step
                        )),
                        DpEpRankAction::ZeroLive(g) => self.launch_dp_ep_zero_live(&g),
                    };
                    self.launch_gate_graph = None;
                    if step_res.is_ok() && swept_prefill {
                        if let Some(ref g) = hetero_prefill_graph {
                            self.dp_ep_record_hetero_prefill_duration(
                                &world,
                                (decision.generation, decision.world_step),
                                &decision.per_rank_actions,
                                g,
                                hetero_coexec_meta,
                                None,
                                builds_before,
                                step_began,
                            );
                        }
                        self.sweep_done_lanes(&mut lives, &mut first_error);
                    } else if step_res.is_ok()
                        && self.graph_builds == builds_before
                        && is_hetero_decode
                    {
                        let us =
                            u64::try_from(step_began.elapsed().as_micros()).unwrap_or(u64::MAX);
                        world.record_dp_ep_stall_step_us_for_rank(
                            self.rank,
                            decision.generation,
                            decision.world_step,
                            us,
                        );
                    }
                    if let Err(err) = step_res {
                        wide_cp_helpers.release_all(self, &world);
                        abort_epoch(
                            self,
                            &mut dual_epoch,
                            &mut lives,
                            &mut deferred_joins,
                            &mut barrier_conns,
                            &err,
                        );
                        return Err(BatchFailure::Wave(err));
                    }
                }
                DpEpStepKind::HeteroSplit => {
                    if let Err(err) = self.dp_ep_execute_hetero_split_step(
                        &world,
                        &decision,
                        &rank_plan,
                        &mut lives,
                        &packed_offers,
                        prefill_select,
                        &mut packed_refused_graphs,
                        &mut upcast_refused_graphs,
                        &mut dp_ep_split_lanes,
                        decode_lanes,
                        &mut decode_waited,
                        &mut trace_step,
                        &mut credited_decode_round,
                        &mut first_error,
                    ) {
                        wide_cp_helpers.release_all(self, &world);
                        abort_epoch(
                            self,
                            &mut dual_epoch,
                            &mut lives,
                            &mut deferred_joins,
                            &mut barrier_conns,
                            &err,
                        );
                        return Err(BatchFailure::Wave(err));
                    }
                }
            }
            if continuous && prefill_epoch_step > offer_epoch_step {
                prefill_select::credit_progressed_prefill_lanes(
                    &lives,
                    &aged_prefill_cursors,
                    &mut prefill_first_seen,
                    prefill_epoch_step,
                );
            }
            if let Some(phase_kind) = wave_phase_kind {
                let elapsed_us =
                    u64::try_from(wave_phase_began.elapsed().as_micros()).unwrap_or(u64::MAX);
                self.metrics.phase.record_step(
                    super::phase_metrics::PhaseExecMode::Wide,
                    phase_kind,
                    elapsed_us,
                );
                self.mark_dp_ep_step_finished();
            }
            self.advance_dp_ep_host_return_after_step(credited_decode_round, &lives);
            if decision
                .cp_prefill
                .as_ref()
                .is_none_or(|cp| cp.per_rank_owner[self.rank].is_none())
            {
                wide_cp_helpers.reconcile_and_prune(self, &world, &lives, last_wide_world_step);
            }
            let steady_wide_fast = dual_epoch.as_ref().is_some_and(|de| {
                dual_mode_step::can_skip_steady_wide_dual_mode_turn(de, prev_wide_fleet_lanes)
            });
            let wide_metrics_due = lives.is_empty()
                || last_metrics_publish.elapsed() >= DP_EP_METRICS_REFRESH_INTERVAL;
            self.poll_async_reply_snapshots();
            let wide_cached_changed = self.cached_head_sig() != cached_before;
            if wide_cached_changed || (!steady_wide_fast && wide_metrics_due) {
                if let Some(de) = dual_epoch.as_mut() {
                    self.sync_parked_checkpoints_published_only(de);
                }
            }
            let local_active_now = lives
                .iter()
                .any(|lane| !lane.done && !lane.host_return_pending());
            let wide_metrics_publish = dp_ep_metrics_due(
                metrics_local_active,
                local_active_now,
                last_metrics_publish.elapsed(),
            );
            metrics_local_active = local_active_now;
            if wide_metrics_publish {
                self.drain_shadow_probe_metrics();
                self.publish_metrics_snapshot();
                last_metrics_publish = std::time::Instant::now();
            }
        }

        self.drain_async_wide_peer_hydration_blocking();
        wide_cp_helpers.release_all(self, &world);
        self.host_restore_abort_all();
        self.sweep_done_lanes(&mut lives, &mut first_error);
        if let Some(mut de) = dual_epoch.take() {
            self.cleanup_dual_mode_epoch(&mut de);
            self.sync_parked_checkpoints_published_only(&mut de);
            self.restore_dual_mode_digests(&mut de);
        }
        if !deferred_joins.is_empty() {
            let err = anyhow::anyhow!(
                "DP-EP epoch ended before {} deferred join(s) could be admitted",
                deferred_joins.len()
            );
            fail_deferred_joins(
                &mut deferred_joins,
                &mut self.metrics,
                &err,
                self.context_dead,
            );
        }
        self.drain_async_reply_snapshots_blocking();
        self.drain_shadow_probe_metrics();
        self.publish_metrics_snapshot();
        write_barrier_ok(&mut barrier_conns);
        match first_error {
            Some(err) => Err(BatchFailure::Lane(err)),
            None => Ok(()),
        }
    }

    /// Synchronize boot-time shadow probe patched graph/node counts and world
    /// shadow gauges into `PhaseCounters` before initial `/metrics` publication.
    pub(in crate::serve) fn sync_shadow_metrics_from_state(&self) {
        if let Some(probe) = self
            .s
            .session
            .as_ref()
            .and_then(|s| s.shadow_probe.as_ref())
        {
            self.metrics
                .phase
                .set_shadow_probe_patched(probe.graphs_patched, probe.nodes_patched);
        }
        if let Some(snap) = self
            .rank_world_ref()
            .and_then(|w| w.dual_mode())
            .and_then(|dm| dm.shadow_eplb_snapshot())
        {
            self.metrics.phase.update_shadow_world_gauges(
                snap.shadow_vram_bytes_per_rank,
                snap.populated_slots,
                snap.total_slots,
                snap.routing.oracle_topk_remote_deflected_bps,
                snap.routing.oracle_curve,
                snap.refresh_epoch,
                snap.total_swaps_applied,
                snap.total_swap_p2p_bytes,
            );
        }
    }

    /// Disarm rank-local shadow probe sampling and mark this rank inside the
    /// boot `self_test` window so synthetic self-test prompts never pollute
    /// online shadow EWMA, cooldowns, oracle curves, or trigger P2P swaps.
    pub(in crate::serve) fn enter_shadow_self_test_window(&mut self) {
        if let Some(dm) = self.rank_world_ref().and_then(|w| w.dual_mode()) {
            dm.enter_shadow_self_test_window();
        }
        if let Some(s) = self.s.session.as_mut() {
            if let Some(probe) = s.shadow_probe.as_mut() {
                if let Err(err) = probe.set_sample_enabled(&s.cuda, false) {
                    serve_err!(
                        "[  warn  ] Shadow probe. rank {} self_test gate disarm failed: {err}",
                        self.rank
                    );
                }
            }
        }
    }

    /// Drain & discard any residual device shadow probe deltas accumulated
    /// during boot `self_test`, scrub host EWMA/oracle/routing counters for
    /// this rank, and re-arm `*sample_gate = 1` so the first live request gets
    /// immediate fresh adaptation.
    pub(in crate::serve) fn exit_shadow_self_test_window(&mut self) {
        let stream = crate::dual_mode::shadow_probe::readback_stream(self.stream);
        if let Some(s) = self.s.session.as_mut() {
            if let Some(probe) = s.shadow_probe.as_mut() {
                let readback = crate::session::readback::Device::new(&s.cuda, &s.readback);
                if let Err(err) = probe.drain_deltas(readback, stream) {
                    serve_err!(
                        "[  warn  ] Shadow probe. rank {} post-self_test baseline drain failed: {err}",
                        self.rank
                    );
                }
                if let Err(err) = probe.set_sample_enabled(&s.cuda, true) {
                    serve_err!(
                        "[  warn  ] Shadow probe. rank {} post-self_test gate re-arm failed: {err}",
                        self.rank
                    );
                }
            }
        }
        if let Some(dm) = self.rank_world_ref().and_then(|w| w.dual_mode()) {
            dm.exit_shadow_self_test_window(self.rank);
        }
    }

    /// Execute one synchronized lockstep online adaptive shadow-expert EPLB
    /// checkpoint every `SHADOW_REFRESH_CHECK_INTERVAL` waves across all `W`
    /// ranks (`david/ember#2516`, `c140738`).
    ///
    /// Zero locks and zero barriers on non-checkpoint waves, deterministic runs,
    /// non-shadow packages, or `--ep-shadow={static,off}`. Safe rollbacks never
    /// interrupt serving. An unconfirmed repair or lost post-write barrier
    /// must abort the wave before another launch can read a stale redirect.
    fn try_shadow_eplb_refresh_step(
        &mut self,
        world: &crate::rank_group::RankWorld,
        shadow_step: u64,
    ) -> Result<()> {
        if self.deterministic
            || shadow_step == 0
            || !shadow_step
                .is_multiple_of(crate::dual_mode::shadow_refresh::SHADOW_REFRESH_CHECK_INTERVAL)
        {
            return Ok(());
        }
        let Some(dm) = world
            .dual_mode()
            .filter(|dm| dm.shadow_eplb_adaptive_ready())
        else {
            return Ok(());
        };
        let self_test_active = crate::serve::self_test::window_active(self.self_test.as_deref())
            || dm.shadow_self_test_gated();
        let stream = crate::dual_mode::shadow_probe::readback_stream(self.stream);
        let Some(s) = self.s.session.as_mut() else {
            return Ok(());
        };

        let drain = if let Some(probe) = s.shadow_probe.as_mut() {
            let graphs_patched = probe.graphs_patched;
            let nodes_patched = probe.nodes_patched;
            let readback = crate::session::readback::Device::new(&s.cuda, &s.readback);
            let res = probe.drain_deltas(readback, stream);
            self.metrics
                .phase
                .set_shadow_probe_patched(graphs_patched, nodes_patched);
            if self_test_active {
                // Keep device baseline advanced while discarding synthetic self-test counts.
                None
            } else {
                match res {
                    Ok(Some(d)) => {
                        self.metrics.phase.record_shadow_probe_drain(&d, None);
                        Some(d)
                    }
                    Ok(None) => None,
                    Err(err) => {
                        serve_err!(
                            "[  warn  ] Shadow probe. rank {} refresh drain failed: {err}",
                            self.rank
                        );
                        None
                    }
                }
            }
        } else {
            None
        };

        let device = crate::dual_mode::shadow_refresh::CudaShadowRankDevice::new(
            &s.cuda,
            crate::session::readback::Device::new(&s.cuda, &s.readback),
            self.stream,
        );
        let aborted = || shutdown::requested() || world.abort_reason().is_some();
        let outcome = match dm.run_lockstep_shadow_refresh_step(
            self.rank,
            drain,
            self_test_active,
            &device,
            &aborted,
        ) {
            Ok(out) => out,
            Err(err) => {
                if aborted() || !err.is::<crate::dual_mode::shadow_refresh::ShadowPlanSkipped>() {
                    return Err(err);
                }
                serve_err!(
                    "[  warn  ] Shadow EPLB. rank {} lockstep refresh skipped: {err:#}",
                    self.rank
                );
                return Ok(());
            }
        };

        self.metrics
            .phase
            .record_shadow_refresh_timing(outcome.elapsed_us);

        if let Some(probe) = s.shadow_probe.as_mut() {
            if let Err(err) = probe.set_sample_enabled(&s.cuda, outcome.next_sample_enabled) {
                serve_err!(
                    "[  warn  ] Shadow probe. rank {} sample_gate update failed: {err}",
                    self.rank
                );
            }
        }

        self.sync_shadow_metrics_from_state();

        if self.rank == 0 {
            if let Some(receipt) = outcome.committed {
                let (hit_pct, oracle_pct) = dm.shadow_eplb_snapshot().map_or((0.0, 0.0), |snap| {
                    (
                        f64::from(snap.routing.remote_deflected_bps()) / 100.0,
                        f64::from(snap.routing.oracle_topk_remote_deflected_bps) / 100.0,
                    )
                });
                serve_out!(
                    "[    OK    ] Shadow EPLB.  refresh epoch {} · {} swap(s) ({} table(s)) · \
                     {:.1} MiB P2P in {:.2} ms · hit={hit_pct:.2}% oracle={oracle_pct:.2}%",
                    receipt.epoch,
                    receipt.swaps_applied,
                    receipt.tables_uploaded,
                    receipt.total_transfer_bytes as f64 / (1u64 << 20) as f64,
                    outcome.elapsed_us as f64 / 1_000.0,
                );
            } else if outcome.rolled_back {
                serve_err!(
                    "[  warn  ] Shadow EPLB.  refresh rolled back cleanly in {:.2} ms \
                     (serving uninterrupted)",
                    outcome.elapsed_us as f64 / 1_000.0,
                );
            }
        }
        Ok(())
    }

    /// Drain rank-local monotonic `--ep-shadow=probe` device counters at a
    /// quiescent wave boundary and fold exact deltas into `DualModeWorldState`
    /// and `PhaseCounters`. Never fails serving on a diagnostic readback fault.
    fn drain_shadow_probe_metrics(&mut self) {
        let self_test_active = crate::serve::self_test::window_active(self.self_test.as_deref())
            || self
                .rank_world_ref()
                .and_then(|w| w.dual_mode())
                .is_some_and(|dm| dm.shadow_self_test_gated());
        let stream = crate::dual_mode::shadow_probe::readback_stream(self.stream);
        let Some(s) = self.s.session.as_mut() else {
            return;
        };
        let Some(probe) = s.shadow_probe.as_mut() else {
            return;
        };
        let graphs_patched = probe.graphs_patched;
        let nodes_patched = probe.nodes_patched;
        let rank = probe.rank;
        let readback = crate::session::readback::Device::new(&s.cuda, &s.readback);
        let drain_result = probe.drain_deltas(readback, stream);
        self.metrics
            .phase
            .set_shadow_probe_patched(graphs_patched, nodes_patched);
        if self_test_active {
            // Advance device delta baseline without folding synthetic boot
            // self-test routing counts into live counters or oracle curves.
            return;
        }
        match drain_result {
            Ok(Some(drain)) => {
                let oracle_update =
                    self.rank_world_ref()
                        .and_then(|w| w.dual_mode())
                        .and_then(|dm| match dm.record_shadow_probe_drain(rank, &drain) {
                            Ok(summary) => Some((
                                summary.oracle_topk_remote_deflected_bps,
                                summary.oracle_curve,
                            )),
                            Err(err) => {
                                serve_err!(
                                "[  warn  ] Shadow probe. rank {rank} histogram fold failed: {err}"
                            );
                                None
                            }
                        });
                self.metrics
                    .phase
                    .record_shadow_probe_drain(&drain, oracle_update);
            }
            Ok(None) => {
                // Even if this rank saw zero new route launches (e.g., asymmetric
                // zero-live waves), refresh rank-0 world gauges so peer histogram
                // updates propagate to `ember_shadow_oracle_topk_remote_deflected_bps`.
                self.sync_shadow_metrics_from_state();
            }
            Err(err) => {
                serve_err!("[  warn  ] Shadow probe. rank {rank} counter readback failed: {err}");
            }
        }
    }
}

/// Router headroom counts lease lengths across both tiers, not VRAM-only
/// residency. Only pinned lookups also need the ring's chain identities.
#[derive(Default)]
struct IdlePrefixPages {
    ring: Option<(u64, u64)>,
    pins: Option<Arc<std::collections::HashSet<continuations::AnchorPinKey>>>,
    pages: usize,
}

impl IdlePrefixPages {
    fn get(
        &mut self,
        cached: &super::cache::CachedRing,
        pins: Option<Arc<std::collections::HashSet<continuations::AnchorPinKey>>>,
    ) -> usize {
        let epoch = if pins.is_some() {
            cached.epoch()
        } else {
            cached.reclaim_epoch()
        };
        let ring = (cached.ring_id(), epoch);
        // Retain the previous snapshot: TTL expiry and repinning can change
        // eligibility without touching the ring, even at the same pin count.
        let same_pins = match (&self.pins, &pins) {
            (Some(old), Some(new)) => Arc::ptr_eq(old, new),
            (None, None) => true,
            _ => false,
        };
        if self.ring != Some(ring) || !same_pins {
            self.pages = super::cache::idle_cached_reclaimable_pages_with_pinned_anchors(
                cached,
                pins.as_deref(),
            );
            self.ring = Some(ring);
            self.pins = pins;
        }
        self.pages
    }
}

#[cfg(test)]
pub(in crate::serve) mod dp_ep_audit_tests;
#[cfg(test)]
mod tests;
