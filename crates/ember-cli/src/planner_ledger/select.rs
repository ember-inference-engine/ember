//! The non-wave MTP selector's ledger contract and CPU replay entry point.
//!
//! One `mtp_input` is written before a decision from a lossless snapshot of
//! exactly what the selector reads: policy, catalogue, ordered lanes,
//! `RoundCosts`, the prior/pin and the route gates. `mtp_candidate` records
//! each candidate's constructed state as a diagnostic; `mtp_select` is the
//! decision every replay must reproduce. Results never travel on the input or
//! select side: the executor's own events carry them.
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::cell::Cell;

use crate::mtp_cohort::LaneMask;
use crate::mtp_serve::{
    RoundCosts, RoundCostsSnapshot, RoundPlan, SelectionCatalog, ServingLane, ServingLaneSnapshot,
    VerificationPolicy,
};
use crate::planner_ledger::event;

/// One captured graph's selection-relevant fields.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct MtpGraphSnapshot {
    pub(crate) name: String,
    pub(crate) batch: usize,
    pub(crate) width: usize,
    pub(crate) packed: usize,
    pub(crate) drafts: usize,
    pub(crate) device_prefix: bool,
    pub(crate) draft_bindings: bool,
    pub(crate) state_rows_per_request: u64,
    pub(crate) draft_cursor_lag: Option<u64>,
}

/// The ordered catalogue the selector filters.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct MtpCatalogSnapshot {
    pub(crate) host_staged_engram: bool,
    pub(crate) max_batch: usize,
    pub(crate) max_drafts: usize,
    pub(crate) graphs: Vec<MtpGraphSnapshot>,
}

/// The verification policy, floats as exact bits.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) struct MtpPolicySnapshot {
    pub(crate) draft_tokens: usize,
    pub(crate) adaptive: bool,
    pub(crate) max_verification_tokens: usize,
    pub(crate) alpha_bits: u64,
}

impl MtpPolicySnapshot {
    pub(crate) fn of(policy: &VerificationPolicy) -> Self {
        Self {
            draft_tokens: policy.draft_tokens,
            adaptive: policy.adaptive,
            max_verification_tokens: policy.max_verification_tokens,
            alpha_bits: u64::from(policy.alpha.to_bits()),
        }
    }

    pub(crate) fn to_policy(self) -> VerificationPolicy {
        VerificationPolicy {
            draft_tokens: self.draft_tokens,
            adaptive: self.adaptive,
            max_verification_tokens: self.max_verification_tokens,
            alpha: f32::from_bits(self.alpha_bits as u32),
        }
    }
}

/// One measured window, as the selector reads it.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) struct MtpWindow {
    pub(crate) samples: usize,
    pub(crate) micros: u64,
    pub(crate) tokens: u64,
}

/// The dense step this boundary could replace, at its own lane count.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub(crate) struct MtpDenseSnapshot {
    pub(crate) lane: usize,
    /// The configured dense cover's seed price at this lane count.
    pub(crate) us: Option<u64>,
    pub(crate) window: Option<MtpWindow>,
    /// The measured dense rate (`RateWindow::rate`) at this lane count.
    pub(crate) measured_rate_bits: Option<u64>,
    /// The resolved alternative the legacy guard compared.
    pub(crate) rate_bits: Option<u64>,
    /// Whether `EMBER_TRACE_BATCH` forced the seed fallback at this boundary.
    pub(crate) trace: bool,
}

/// Why a boundary took this selector: the exact gate answer, not a label the
/// replay may trust without checking the same gates.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct MtpRouteSnapshot {
    pub(crate) branch: String,
    pub(crate) live: usize,
    pub(crate) mask_limit: usize,
    pub(crate) wide_floor: usize,
    pub(crate) c4: bool,
    pub(crate) wide: bool,
    pub(crate) deterministic: bool,
    pub(crate) dense_decode: bool,
    pub(crate) no_sidecar: bool,
    /// `Live::mtp.is_some()` per live position at the boundary. A dense lane
    /// has no `ServingLane`, so a partition replay cannot infer this from the
    /// lane snapshots alone.
    pub(crate) sidecar: Vec<bool>,
    pub(crate) pinned: Vec<u32>,
    pub(crate) prior_pin: Option<u32>,
    pub(crate) calibration: Option<u32>,
}

/// Prior and calibration state that is not part of `RoundCosts`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct MtpPriorSnapshot {
    pub(crate) prior_packed: usize,
    pub(crate) prior_override: Option<usize>,
    pub(crate) forecast_prior_bits: Vec<u64>,
    pub(crate) calibrated_one_lane_graph: Option<String>,
}

/// One decision's complete pre-outcome input.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct MtpDecisionInput {
    pub(crate) decision_id: u64,
    pub(crate) rank: u32,
    pub(crate) step: i64,
    pub(crate) world_round: i64,
    pub(crate) attempt: u64,
    pub(crate) site: String,
    pub(crate) route: MtpRouteSnapshot,
    pub(crate) policy: MtpPolicySnapshot,
    pub(crate) catalog: MtpCatalogSnapshot,
    pub(crate) lanes: Vec<ServingLaneSnapshot>,
    pub(crate) costs: Option<RoundCostsSnapshot>,
    pub(crate) dense: MtpDenseSnapshot,
    pub(crate) prior: MtpPriorSnapshot,
    pub(crate) pricing: Option<Value>,
}

/// One executed group's shape, for deterministic/cover partitions that have no
/// single `RoundPlan` covering every lane.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct MtpSelectedGroup {
    pub(crate) kind: String,
    pub(crate) graph: Option<String>,
    pub(crate) mask: LaneMask,
    pub(crate) lengths: Vec<usize>,
    pub(crate) submitted: Vec<usize>,
    pub(crate) total_rows: usize,
}

/// The selected plan. `plan` is absent for a true dense decision; `groups`
/// carries every group when the decision is a partition (depth 0 groups stay
/// empty on the one-lane/legacy path).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct MtpSelectedPlan {
    pub(crate) kind: String,
    pub(crate) graph: Option<String>,
    pub(crate) mask: LaneMask,
    pub(crate) lengths: Vec<usize>,
    pub(crate) submitted: Vec<usize>,
    pub(crate) total_rows: usize,
    pub(crate) value_bits: u64,
    pub(crate) expected_bits: u64,
    pub(crate) duration_us: Option<u64>,
    pub(crate) rate_bits: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) groups: Vec<MtpSelectedGroup>,
}

/// The comparison target: what the selector chose, never what ran.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct MtpSelect {
    pub(crate) decision_id: u64,
    pub(crate) site: String,
    pub(crate) branch: String,
    pub(crate) submitted: bool,
    pub(crate) reason: Option<String>,
    pub(crate) plan: Option<MtpSelectedPlan>,
}

/// One candidate's constructed state. These are diagnostic outputs of the
/// selector, never inputs fed back to it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct MtpCandidate {
    pub(crate) decision_id: u64,
    pub(crate) index: usize,
    pub(crate) name: String,
    pub(crate) batch: usize,
    pub(crate) width: usize,
    pub(crate) packed: usize,
    pub(crate) drafts: usize,
    pub(crate) device_prefix: bool,
    pub(crate) eligible: bool,
    pub(crate) ineligible_reason: Option<String>,
    pub(crate) ceiling: usize,
    pub(crate) lengths: Vec<usize>,
    pub(crate) value_bits: u64,
    pub(crate) expected_tokens_bits: u64,
    pub(crate) duration_us: Option<u64>,
    pub(crate) samples: usize,
    pub(crate) rate_bits: u64,
    pub(crate) rank_rate_bits: u64,
    pub(crate) class: u8,
    pub(crate) fresh_window: Option<MtpWindow>,
    pub(crate) rank_window: Option<MtpWindow>,
    pub(crate) median_us: Option<u64>,
    pub(crate) switch: Option<MtpSwitchSnapshot>,
    pub(crate) width_choice: Option<MtpWidthChoiceSnapshot>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct MtpSwitchSnapshot {
    pub(crate) incumbent: String,
    pub(crate) incumbent_rate_bits: u64,
    pub(crate) incumbent_rankable: bool,
    pub(crate) probe_due: bool,
    pub(crate) probe_target: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct MtpWidthChoiceSnapshot {
    pub(crate) width: usize,
    pub(crate) expected_bits: u64,
    pub(crate) score_bits: u64,
    pub(crate) reason: String,
}

/// Frozen context stamped on a selection and readable by the executor.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SelectTrace {
    pub(crate) decision_id: u64,
}

impl SelectTrace {
    pub(crate) fn next(_ctx: SelectContext) -> Self {
        Self {
            decision_id: crate::planner_ledger::next_decision_id(),
        }
    }
}

/// The live context the serving caller knows; defaults are used off a step
/// boundary (a boot receipt or a unit test).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SelectContext {
    pub(crate) rank: u32,
    pub(crate) step: i64,
    pub(crate) world_round: i64,
    pub(crate) attempt: u64,
}

thread_local! {
    static CONTEXT: Cell<SelectContext> = const { Cell::new(SelectContext { rank: 0, step: -1, world_round: -1, attempt: 0 }) };
    static LAST_PRIMARY: Cell<Option<u64>> = const { Cell::new(None) };
    static LAST_SHADOW: Cell<Option<u64>> = const { Cell::new(None) };
    static SUPPRESS: Cell<u32> = const { Cell::new(0) };
}

/// Stamp the rank/step a selector runs at; the executor also reads this.
pub(crate) fn note_context(rank: u32, step: i64, world_round: i64, attempt: u64) {
    if !crate::planner_ledger::enabled() {
        return;
    }
    CONTEXT.with(|ctx| {
        ctx.set(SelectContext {
            rank,
            step,
            world_round,
            attempt,
        })
    });
}

pub(crate) fn context() -> SelectContext {
    CONTEXT.with(Cell::get)
}

/// Clear selector linkage at a fleet segment or skipped-wave boundary.
pub(crate) fn reset_segment_state() {
    CONTEXT.with(|ctx| ctx.set(SelectContext::default()));
    LAST_PRIMARY.with(|slot| slot.set(None));
    LAST_SHADOW.with(|slot| slot.set(None));
    SUPPRESS.with(|depth| depth.set(0));
}

/// A selection decision by role: the round the boundary runs (`primary`) or a
/// successor priced ahead of it (`shadow`).
pub(crate) fn current_decision(role: &str) -> Option<u64> {
    match role {
        "primary" => LAST_PRIMARY.with(Cell::get),
        "shadow" => LAST_SHADOW.with(Cell::get),
        _ => None,
    }
}

/// Run `f` with plan-level tracing suppressed. A caller that owns the outer
/// decision (the legacy/wide router) uses this so one boundary is not split
/// into several competing decision records.
pub(crate) fn suppress_trace<T>(f: impl FnOnce() -> T) -> T {
    if !crate::planner_ledger::enabled() {
        return f();
    }
    SUPPRESS.with(|depth| depth.set(depth.get() + 1));
    let result = f();
    SUPPRESS.with(|depth| depth.set(depth.get().saturating_sub(1)));
    result
}

pub(crate) fn trace_suppressed() -> bool {
    SUPPRESS.with(|depth| depth.get() != 0)
}

fn remember(select: &MtpSelect, role: &str) {
    let id = select.decision_id;
    match role {
        "shadow" => LAST_SHADOW.with(|slot| slot.set(Some(id))),
        _ => LAST_PRIMARY.with(|slot| slot.set(Some(id))),
    }
}

/// Write one decision's input event. The caller has already built the
/// snapshot; this serializes it only when the ledger is on.
pub(crate) fn emit_input(input: &MtpDecisionInput) {
    if !crate::planner_ledger::enabled() {
        return;
    }
    event("mtp_input", || input);
}

/// Write one candidate diagnostic.
pub(crate) fn emit_candidate(candidate: &MtpCandidate) {
    if !crate::planner_ledger::enabled() {
        return;
    }
    event("mtp_candidate", || candidate);
}

/// Write the comparison target and make it the current decision for the
/// executor's stamp.
pub(crate) fn emit_select(select: &MtpSelect, role: &str) {
    if !crate::planner_ledger::enabled() {
        return;
    }
    event("mtp_select", || select);
    remember(select, role);
}

/// Pack lane positions (`0..512`) into a [`LaneMask`].
#[inline]
pub(crate) fn lane_mask_from_positions(positions: &[usize]) -> LaneMask {
    let mut mask = LaneMask::EMPTY;
    for &position in positions {
        mask.set(position);
    }
    mask
}

/// Convert a selected `RoundPlan` into the ledger's plan shape.
pub(crate) fn selected_plan(
    plan: &RoundPlan,
    value: f64,
    duration_us: Option<u64>,
    rate: Option<f64>,
) -> MtpSelectedPlan {
    MtpSelectedPlan {
        kind: match plan.named.graph.width {
            1 => "width_one".to_string(),
            _ => "packed".to_string(),
        },
        graph: Some(plan.named.name.clone()),
        mask: lane_mask_from_positions(&plan.submitted),
        lengths: plan
            .lengths
            .iter()
            .map(|length| length.unwrap_or(0))
            .collect(),
        submitted: plan.submitted.clone(),
        total_rows: plan.total_rows,
        value_bits: value.to_bits(),
        expected_bits: value.to_bits(),
        duration_us,
        rate_bits: rate.unwrap_or(0.0).to_bits(),
        groups: Vec::new(),
    }
}

/// Route facts a plan-level call knows at the selection seam.
pub(crate) struct PlanRouteFacts<'a> {
    pub(crate) site: &'static str,
    pub(crate) branch: &'static str,
    pub(crate) role: &'static str,
    /// The boundary's live-lane count when it is not the length of `lanes`
    /// (a legacy gate record carries no `ServingLane`s; a deterministic
    /// partition records sidecar lanes only).
    pub(crate) live: Option<usize>,
    pub(crate) mask_limit: usize,
    pub(crate) wide_floor: usize,
    pub(crate) c4: bool,
    pub(crate) wide: bool,
    pub(crate) deterministic: bool,
    pub(crate) dense_decode: bool,
    pub(crate) no_sidecar: bool,
    pub(crate) sidecar: Vec<bool>,
    pub(crate) pinned: Vec<u32>,
    pub(crate) dense: MtpDenseSnapshot,
    pub(crate) forecast_prior: &'a [f32],
}

impl PlanRouteFacts<'_> {
    /// The default route a plain measured plan call runs under.
    pub(crate) fn measured(lanes: usize, width_one: bool) -> PlanRouteFacts<'static> {
        PlanRouteFacts {
            site: if lanes == 1 { "one_lane" } else { "legacy" },
            branch: if lanes == 1 {
                "one_lane"
            } else if width_one {
                "legacy_width_one"
            } else {
                "legacy_packed"
            },
            role: "primary",
            live: Some(lanes),
            mask_limit: 0,
            wide_floor: 0,
            c4: false,
            wide: false,
            deterministic: false,
            dense_decode: true,
            no_sidecar: false,
            sidecar: vec![true; lanes],
            pinned: Vec::new(),
            dense: MtpDenseSnapshot {
                lane: lanes,
                us: None,
                window: None,
                measured_rate_bits: None,
                rate_bits: None,
                trace: false,
            },
            forecast_prior: &[],
        }
    }
}

/// Snapshot one plan-level decision input.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_input(
    decision_id: u64,
    catalog: &SelectionCatalog,
    lanes: &[ServingLane],
    policy: &VerificationPolicy,
    costs: Option<&RoundCosts>,
    prior_pin: Option<usize>,
    now: std::time::Instant,
    route: &PlanRouteFacts<'_>,
) -> MtpDecisionInput {
    let ctx = context();
    MtpDecisionInput {
        decision_id,
        rank: ctx.rank,
        step: ctx.step,
        world_round: ctx.world_round,
        attempt: ctx.attempt,
        site: route.site.to_string(),
        route: MtpRouteSnapshot {
            branch: route.branch.to_string(),
            live: route
                .live
                .unwrap_or_else(|| lanes.iter().filter(|lane| !lane.lane.is_finished()).count()),
            mask_limit: route.mask_limit,
            wide_floor: route.wide_floor,
            c4: route.c4,
            wide: route.wide,
            deterministic: route.deterministic,
            dense_decode: route.dense_decode,
            no_sidecar: route.no_sidecar,
            sidecar: route.sidecar.clone(),
            pinned: route.pinned.clone(),
            prior_pin: prior_pin.map(|pin| u32::try_from(pin).unwrap_or(u32::MAX)),
            calibration: costs.and_then(|costs| costs.calibrated_one_lane().map(u32::from)),
        },
        policy: MtpPolicySnapshot::of(policy),
        catalog: MtpCatalogSnapshot {
            host_staged_engram: catalog.host_staged_engram,
            max_batch: catalog
                .graphs
                .iter()
                .map(|graph| graph.graph.batch)
                .max()
                .unwrap_or(0),
            max_drafts: catalog
                .graphs
                .iter()
                .map(|graph| graph.graph.drafts)
                .max()
                .unwrap_or(0),
            graphs: catalog
                .graphs
                .iter()
                .map(|graph| MtpGraphSnapshot {
                    name: graph.name.clone(),
                    batch: graph.graph.batch,
                    width: graph.graph.width,
                    packed: graph.graph.packed,
                    drafts: graph.graph.drafts,
                    device_prefix: graph.device_prefix,
                    draft_bindings: graph.draft_bindings,
                    state_rows_per_request: graph.state_rows_per_request,
                    draft_cursor_lag: graph.draft_cursor_lag,
                })
                .collect(),
        },
        lanes: lanes.iter().map(ServingLaneSnapshot::of).collect(),
        costs: costs.map(|costs| costs.snapshot_at(now)),
        dense: route.dense,
        prior: MtpPriorSnapshot {
            prior_packed: catalog.prior_packed,
            prior_override: prior_pin,
            forecast_prior_bits: route
                .forecast_prior
                .iter()
                .map(|value| u64::from(value.to_bits()))
                .collect(),
            calibrated_one_lane_graph: Some(
                ember_core::payload2::ONE_LANE_CALIBRATED_GRAPH.to_string(),
            ),
        },
        pricing: None,
    }
}

/// Stream the exact [`MtpDecisionInput`] JSON directly into `out` without
/// cloning catalogue graph names, building `Vec<PrefixEstimateSnapshot>`, or
/// allocating a `BTreeMap<String, ShapeCostSnapshot>`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_input_json<W: std::io::Write + ?Sized>(
    out: &mut W,
    decision_id: u64,
    catalog: &SelectionCatalog,
    lanes: &[ServingLane],
    policy: &VerificationPolicy,
    costs: Option<&RoundCosts>,
    prior_pin: Option<usize>,
    now: std::time::Instant,
    route: &PlanRouteFacts<'_>,
) -> std::io::Result<()> {
    use super::json_wire::{
        write_bool, write_i64, write_json_str, write_opt_u32, write_opt_u64, write_opt_usize,
        write_u32, write_u64, write_usize,
    };
    let ctx = context();
    let live = route
        .live
        .unwrap_or_else(|| lanes.iter().filter(|lane| !lane.lane.is_finished()).count());
    let max_batch = catalog
        .graphs
        .iter()
        .map(|graph| graph.graph.batch)
        .max()
        .unwrap_or(0);
    let max_drafts = catalog
        .graphs
        .iter()
        .map(|graph| graph.graph.drafts)
        .max()
        .unwrap_or(0);

    out.write_all(b"{\"decision_id\":")?;
    write_u64(out, decision_id)?;
    out.write_all(b",\"rank\":")?;
    write_u32(out, ctx.rank)?;
    out.write_all(b",\"step\":")?;
    write_i64(out, ctx.step)?;
    out.write_all(b",\"world_round\":")?;
    write_i64(out, ctx.world_round)?;
    out.write_all(b",\"attempt\":")?;
    write_u64(out, ctx.attempt)?;
    out.write_all(b",\"site\":")?;
    write_json_str(out, route.site)?;
    out.write_all(b",\"route\":{\"branch\":")?;
    write_json_str(out, route.branch)?;
    out.write_all(b",\"live\":")?;
    write_usize(out, live)?;
    out.write_all(b",\"mask_limit\":")?;
    write_usize(out, route.mask_limit)?;
    out.write_all(b",\"wide_floor\":")?;
    write_usize(out, route.wide_floor)?;
    out.write_all(b",\"c4\":")?;
    write_bool(out, route.c4)?;
    out.write_all(b",\"wide\":")?;
    write_bool(out, route.wide)?;
    out.write_all(b",\"deterministic\":")?;
    write_bool(out, route.deterministic)?;
    out.write_all(b",\"dense_decode\":")?;
    write_bool(out, route.dense_decode)?;
    out.write_all(b",\"no_sidecar\":")?;
    write_bool(out, route.no_sidecar)?;
    out.write_all(b",\"sidecar\":[")?;
    for (idx, &has) in route.sidecar.iter().enumerate() {
        if idx > 0 {
            out.write_all(b",")?;
        }
        write_bool(out, has)?;
    }
    out.write_all(b"],\"pinned\":[")?;
    for (idx, &pos) in route.pinned.iter().enumerate() {
        if idx > 0 {
            out.write_all(b",")?;
        }
        write_u32(out, pos)?;
    }
    out.write_all(b"],\"prior_pin\":")?;
    write_opt_u32(
        out,
        prior_pin.map(|pin| u32::try_from(pin).unwrap_or(u32::MAX)),
    )?;
    out.write_all(b",\"calibration\":")?;
    write_opt_u32(
        out,
        costs.and_then(|costs| costs.calibrated_one_lane().map(u32::from)),
    )?;
    out.write_all(b"},\"policy\":{\"draft_tokens\":")?;
    write_usize(out, policy.draft_tokens)?;
    out.write_all(b",\"adaptive\":")?;
    write_bool(out, policy.adaptive)?;
    out.write_all(b",\"max_verification_tokens\":")?;
    write_usize(out, policy.max_verification_tokens)?;
    out.write_all(b",\"alpha_bits\":")?;
    write_u64(out, u64::from(policy.alpha.to_bits()))?;
    out.write_all(b"},\"catalog\":{\"host_staged_engram\":")?;
    write_bool(out, catalog.host_staged_engram)?;
    out.write_all(b",\"max_batch\":")?;
    write_usize(out, max_batch)?;
    out.write_all(b",\"max_drafts\":")?;
    write_usize(out, max_drafts)?;
    out.write_all(b",\"graphs\":[")?;
    for (idx, graph) in catalog.graphs.iter().enumerate() {
        if idx > 0 {
            out.write_all(b",")?;
        }
        out.write_all(b"{\"name\":")?;
        write_json_str(out, &graph.name)?;
        out.write_all(b",\"batch\":")?;
        write_usize(out, graph.graph.batch)?;
        out.write_all(b",\"width\":")?;
        write_usize(out, graph.graph.width)?;
        out.write_all(b",\"packed\":")?;
        write_usize(out, graph.graph.packed)?;
        out.write_all(b",\"drafts\":")?;
        write_usize(out, graph.graph.drafts)?;
        out.write_all(b",\"device_prefix\":")?;
        write_bool(out, graph.device_prefix)?;
        out.write_all(b",\"draft_bindings\":")?;
        write_bool(out, graph.draft_bindings)?;
        out.write_all(b",\"state_rows_per_request\":")?;
        write_u64(out, graph.state_rows_per_request)?;
        out.write_all(b",\"draft_cursor_lag\":")?;
        write_opt_u64(out, graph.draft_cursor_lag)?;
        out.write_all(b"}")?;
    }
    out.write_all(b"]},\"lanes\":[")?;
    for (idx, lane) in lanes.iter().enumerate() {
        if idx > 0 {
            out.write_all(b",")?;
        }
        ServingLaneSnapshot::write_json(lane, out)?;
    }
    out.write_all(b"],\"costs\":")?;
    match costs {
        Some(costs) => costs.write_snapshot_json_at(now, out)?,
        None => out.write_all(b"null")?,
    }
    out.write_all(b",\"dense\":{\"lane\":")?;
    write_usize(out, route.dense.lane)?;
    out.write_all(b",\"us\":")?;
    write_opt_u64(out, route.dense.us)?;
    out.write_all(b",\"window\":")?;
    match route.dense.window {
        Some(w) => {
            out.write_all(b"{\"samples\":")?;
            write_usize(out, w.samples)?;
            out.write_all(b",\"micros\":")?;
            write_u64(out, w.micros)?;
            out.write_all(b",\"tokens\":")?;
            write_u64(out, w.tokens)?;
            out.write_all(b"}")?;
        }
        None => out.write_all(b"null")?,
    }
    out.write_all(b",\"measured_rate_bits\":")?;
    write_opt_u64(out, route.dense.measured_rate_bits)?;
    out.write_all(b",\"rate_bits\":")?;
    write_opt_u64(out, route.dense.rate_bits)?;
    out.write_all(b",\"trace\":")?;
    write_bool(out, route.dense.trace)?;
    out.write_all(b"},\"prior\":{\"prior_packed\":")?;
    write_usize(out, catalog.prior_packed)?;
    out.write_all(b",\"prior_override\":")?;
    write_opt_usize(out, prior_pin)?;
    out.write_all(b",\"forecast_prior_bits\":[")?;
    for (idx, &value) in route.forecast_prior.iter().enumerate() {
        if idx > 0 {
            out.write_all(b",")?;
        }
        write_u64(out, u64::from(value.to_bits()))?;
    }
    out.write_all(b"],\"calibrated_one_lane_graph\":")?;
    write_json_str(out, ember_core::payload2::ONE_LANE_CALIBRATED_GRAPH)?;
    out.write_all(b"},\"pricing\":null}")
}

/// Run one plan-level choice under the ledger: the input event is written
/// before the selector runs, candidates are attributed to it, and the plan
/// carries its id.
pub(crate) fn plan_traced(
    catalog: &SelectionCatalog,
    lanes: &[ServingLane],
    policy: &VerificationPolicy,
    costs: Option<&RoundCosts>,
    prior_pin: Option<usize>,
    now: std::time::Instant,
    route: &PlanRouteFacts<'_>,
) -> Result<(RoundPlan, f64, Option<u64>)> {
    let trace = SelectTrace::next(context());
    crate::planner_ledger::event_raw("mtp_input", |out| {
        write_input_json(
            out,
            trace.decision_id,
            catalog,
            lanes,
            policy,
            costs,
            prior_pin,
            now,
            route,
        )
    });
    let traced = SelectionCatalog {
        graphs: catalog.graphs,
        host_staged_engram: catalog.host_staged_engram,
        prior_packed: catalog.prior_packed,
        decision_id: Some(trace.decision_id),
        sa_extension_depth: catalog.sa_extension_depth,
    };
    let (plan, value, duration) = match traced.select(lanes, policy, costs, prior_pin, now) {
        Ok(selected) => selected,
        Err(error) => {
            let select = MtpSelect {
                decision_id: trace.decision_id,
                site: route.site.to_string(),
                branch: route.branch.to_string(),
                submitted: false,
                reason: Some("selector_refused".to_string()),
                plan: None,
            };
            emit_select(&select, route.role);
            return Err(error);
        }
    };
    let select = MtpSelect {
        decision_id: trace.decision_id,
        site: route.site.to_string(),
        branch: route.branch.to_string(),
        submitted: !plan.submitted.is_empty(),
        reason: plan.width_reason_name().map(str::to_string),
        plan: Some(selected_plan(
            &plan,
            value,
            duration,
            costs.and_then(|costs| {
                costs
                    .rank_window_at(now, &plan.named.name)
                    .map(|window| window.rate())
            }),
        )),
    };
    emit_select(&select, route.role);
    Ok((plan, value, duration))
}
