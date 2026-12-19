//! The wave-decision half of the planner ledger.
//!
//! One leader boundary builds a [`WaveInput`] and runs exactly one pure
//! selector. This module records that input (independent of the outcome) and
//! the selector's complete group partition, so a CPU replay can rebuild the
//! same [`WaveInput`] and call the same production selector.
//!
//! Two events describe one role of one decision:
//!
//! - [`WAVE_INPUT_KIND`] carries routing, lanes, candidates, dense covers,
//!   calibration and the exact curves the selector read.
//! - [`WAVE_CHOICE_KIND`] carries the selected groups, or a refusal.
//!
//! A priced boundary has a `primary` role (the crowded correction applied)
//! and a `shadow` role (the shipped uncorrected comparison). Both share one
//! strictly increasing `decision_id` per rank stream and are emitted primary
//! first. Every floating-point input is an integer bit pattern
//! ([`f64::to_bits`]); no decimal round-trip can move a decision.
//!
//! [`route`] is the complete routing rule and [`decide`] runs the production
//! selector compositions behind it; the trace path and the replay both call
//! this module, never a labels-of-the-choice shortcut.
//!
//! The wire form is deliberately irreducible: a lane records the two curves
//! the selector reads, the raw profiles and legal-state facts behind them, and
//! the counts behind the curve, not three copies of the same curve. A candidate
//! records only its per-decision eligibility and already-resolved cost; its
//! captured identity is the ledger header's catalogue. The exact
//! [`crate::mtp_cohort::round::WaveShape`] is `launchable ? captured : zeros`.
//! A priced role records the crowded calibration once at the top level, not
//! once per lane, and the round-cost rings once per decision.

#[cfg(test)]
use crate::mtp_cohort::round::Group;
use crate::mtp_cohort::round::{self, GroupKind, WaveInput, WavePlan};
use crate::mtp_serve::crowded::PricingSnapshot;
use ember_core::mtp::SpecGraph;
use serde::{Deserialize, Serialize};
use std::cell::Cell;

/// One `wave_input` record in the rank stream.
pub(crate) const WAVE_INPUT_KIND: &str = "wave_input";
/// One `wave_choice` record in the rank stream.
pub(crate) const WAVE_CHOICE_KIND: &str = "wave_choice";

thread_local! {
    /// The selected primary plan the executor is running, until the next
    /// boundary that prices one. Execution events use it to name the plan.
    static CURRENT_PRIMARY: Cell<Option<u64>> = const { Cell::new(None) };
    /// Set only while a device-window projection is being priced. The
    /// projection path is a real decision but is not the round executing now.
    static PROJECTION: Cell<bool> = const { Cell::new(false) };
}

/// Mark the closure's wave decisions as device-window projections. The call
/// site wraps `wide_cohort_plan` in `prepare_wide_successor`; a projection is
/// recorded and replayed like any decision but never relinks the executing
/// round's `current_primary`.
pub(crate) fn with_projection<T>(project: impl FnOnce() -> T) -> T {
    if !super::enabled() {
        return project();
    }
    PROJECTION.with(|active| {
        let previous = active.replace(true);
        let result = project();
        active.set(previous);
        result
    })
}

pub(crate) fn projection() -> bool {
    PROJECTION.with(Cell::get)
}

/// The plan the executor is currently running, for execution linkage.
pub(crate) fn current_primary() -> Option<u64> {
    CURRENT_PRIMARY.with(Cell::get)
}

/// [`current_primary`] for a role-named caller. Only the primary plan is
/// executed; a shadow projection is never a launch input.
pub(crate) fn current_decision(role: &str) -> Option<u64> {
    (role == "primary").then(current_primary).flatten()
}

pub(crate) fn set_current_primary(decision_id: Option<u64>) {
    CURRENT_PRIMARY.with(|current| current.set(decision_id));
}

/// Clear wave-scoped linkage at a fleet segment or skipped-wave boundary.
/// A decision priced for one segment must never stamp a later segment's launch.
pub(crate) fn reset_segment_state() {
    CURRENT_PRIMARY.with(|current| current.set(None));
    PROJECTION.with(|projection| projection.set(false));
}

/// Which side of a priced boundary this record is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum WaveRole {
    /// The crowded-priced decision that can execute.
    Primary,
    /// The shipped uncorrected comparison. It never executes.
    Shadow,
}

impl WaveRole {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Primary => "primary",
            Self::Shadow => "shadow",
        }
    }
}

/// Where a decision was priced. A projection may be installed later; it is
/// not the round the executor is running when it is produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum DecisionSite {
    Plan,
    Projection,
}

impl DecisionSite {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Plan => "plan",
            Self::Projection => "projection",
        }
    }
}

/// The selector family a boundary runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum WaveRoute {
    /// The official C4 capacity policy, falling back to the complete
    /// partition when it has no legal rung.
    C4ThenRound,
    /// The package-gated full-wave family.
    Wide,
    /// The historical complete-partition search.
    Round,
}

impl WaveRoute {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::C4ThenRound => "c4_then_round",
            Self::Wide => "wide",
            Self::Round => "round",
        }
    }
}

/// The three routing facts. This is a pure function of the boundary facts; a
/// replay recomputes it from `wave_input.routing` and never trusts a label.
pub(crate) fn route(c4: bool, wide: bool, priced: bool) -> WaveRoute {
    // Mirrors `priced_cohort_plan`: the uncorrected C4 arm owns an unpriced
    // four-lane wave and falls back to the complete partition; anything wide
    // (or a priced C4 wave) runs the wide family; every other boundary runs
    // the historical complete partition.
    if c4 && !priced {
        WaveRoute::C4ThenRound
    } else if wide || c4 {
        WaveRoute::Wide
    } else {
        WaveRoute::Round
    }
}

/// Run the production selector composition for `route` on `input`.
///
/// This is the only dispatch both the serving trace and the CPU replay use;
/// the `or_else` is part of the route, not a replay decision.
pub(crate) fn decide(
    route: WaveRoute,
    input: &WaveInput<'_, '_>,
    max_verification_tokens: usize,
) -> Option<WavePlan> {
    match route {
        WaveRoute::C4ThenRound => round::plan_c4_round(input, max_verification_tokens)
            .or_else(|| round::plan_round(input)),
        WaveRoute::Wide => round::plan_wide_round(input, max_verification_tokens),
        WaveRoute::Round => round::plan_round(input),
    }
}

/// The routing facts one role recorded.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) struct WaveRouting {
    pub(crate) live_lanes: usize,
    pub(crate) c4: bool,
    pub(crate) wide: bool,
    pub(crate) priced: bool,
    pub(crate) budget: usize,
    pub(crate) force_after: u32,
}

/// Everything one role of one boundary needs to emit its two records.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DecisionContext {
    pub(crate) decision_id: u64,
    pub(crate) role: WaveRole,
    pub(crate) site: DecisionSite,
    pub(crate) route: WaveRoute,
    pub(crate) routing: WaveRouting,
    /// The world generation the live lanes belong to, when known.
    pub(crate) generation: u64,
    /// The world step, when the caller can name it. `None` is honest: the
    /// executor matches by `decision_id`/role and its own step.
    pub(crate) step: Option<u64>,
}

/// One live lane's state as the boundary raised it, outside the two curves.
///
/// `generated`, `remaining` and `context_left` are the facts a counterfactual
/// must respect: a wider length than the request can still legally verify is
/// not a plan, however it scores. The two profile snapshots are the raw
/// per-sidecar state an independent curve derivation must reproduce; they never
/// contain request or token text.
#[cfg(test)]
#[derive(Clone, Debug)]
pub(crate) struct LaneObservation {
    pub(crate) position: usize,
    pub(crate) slot: i64,
    pub(crate) generation: i64,
    pub(crate) generated: Option<u64>,
    pub(crate) remaining: Option<usize>,
    pub(crate) context_left: Option<usize>,
    pub(crate) forecast_rounds: u64,
    pub(crate) survival_rounds: u64,
    pub(crate) width_one_graph: bool,
    pub(crate) host_stop: bool,
    pub(crate) grammar: bool,
    pub(crate) force_width_one: bool,
    pub(crate) forecast_profile: Option<crate::mtp_serve::AcceptanceProfileSnapshot>,
    pub(crate) survival_profile: Option<crate::mtp_serve::AcceptanceProfileSnapshot>,
}

/// The calibration evidence behind one lane's forecast curve.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct LaneCalibration {
    /// The crowded correction started from the multi-lane prior because this
    /// lane had no committed proposal-confidence round.
    pub(crate) prior_used: bool,
    pub(crate) forecast_rounds: u64,
    pub(crate) survival_rounds: u64,
    /// The crowded correction was applied to this lane.
    pub(crate) corrected: bool,
}

/// One lane's exact selector input.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct WaveLaneRecord {
    pub(crate) position: usize,
    pub(crate) slot: i64,
    pub(crate) generation: i64,
    pub(crate) ceiling: usize,
    pub(crate) skipped: u32,
    pub(crate) width_one: bool,
    pub(crate) speculable: bool,
    pub(crate) generated: Option<u64>,
    pub(crate) remaining: Option<usize>,
    pub(crate) context_left: Option<usize>,
    pub(crate) width_one_graph: bool,
    pub(crate) host_stop: bool,
    pub(crate) grammar: bool,
    pub(crate) force_width_one: bool,
    /// The exact `WaveLane::forecast` curve. For a priced primary this is the
    /// corrected curve; for an uncorrected role it is the shipped curve.
    pub(crate) forecast_bits: Vec<u64>,
    /// The exact `WaveLane::survival` curve.
    pub(crate) survival_bits: Vec<u64>,
    /// Raw per-sidecar profiles: an offline proof can re-derive the curves
    /// before applying the recorded crowded correction.
    pub(crate) forecast_profile: Option<crate::mtp_serve::AcceptanceProfileSnapshot>,
    pub(crate) survival_profile: Option<crate::mtp_serve::AcceptanceProfileSnapshot>,
    pub(crate) calibration: LaneCalibration,
}

/// The per-decision state of one catalogue candidate. The captured identity
/// (name, batch, width, packed, drafts, device prefix) is the ledger header's
/// catalogue at `index`; repeating it in every decision is pure volume. The
/// exact post-filter [`crate::mtp_cohort::round::WaveShape`] is
/// `launchable ? header.catalogue[index] + measured_us + samples + seeded_from
/// : zeros`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct WaveShapeRecord {
    pub(crate) index: usize,
    pub(crate) launchable: bool,
    /// `None` when the candidate entered the selector; otherwise the first
    /// failed boot-policy check.
    pub(crate) reject_reason: Option<String>,
    /// The effective measured wall already fed to the selector (only a
    /// launchable candidate has one). A rung priced from a measured neighbour
    /// ([`seeded_from`](Self::seeded_from)) carries that neighbour's wall here.
    pub(crate) measured_us: Option<u64>,
    /// The effective fresh-window sample count already fed to the selector.
    pub(crate) samples: usize,
    /// The catalogue index whose fresh median seeded `measured_us`, or `None`
    /// for the shape's own measurement, a cold rung and every probe round
    /// (`mtp_cohort/seed.rs`). The selector reads it: a seeded price never
    /// unlocks the optional dense complement. Absent in ledgers recorded
    /// before the seed existed, which never seeded.
    #[serde(default)]
    pub(crate) seeded_from: Option<usize>,
}

/// One fresh measurement window.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) struct WindowRecord {
    pub(crate) samples: usize,
    pub(crate) tokens: u64,
    pub(crate) micros: u64,
}

/// Why one catalogue entry was or was not a candidate. Internal only; the
/// wire carries `launchable` and `reject_reason`.
#[derive(Clone, Debug)]
pub(crate) struct ShapeEligibility {
    pub(crate) launchable: bool,
    pub(crate) reject_reason: Option<&'static str>,
}

impl ShapeEligibility {
    pub(crate) fn of(
        graph: &SpecGraph,
        device_prefix: bool,
        budget: usize,
        max_width: usize,
        host_staged_engram: bool,
    ) -> Self {
        let launchable = graph.batch != 0
            && (budget == 0 || graph.packed <= budget)
            && if graph.width == 1 {
                device_prefix || graph.packed >= graph.batch
            } else {
                graph.drafts > 0
                    && graph.width <= max_width
                    && graph.packed >= graph.batch
                    && !host_staged_engram
            };
        let reject_reason = if launchable {
            None
        } else if graph.batch == 0 {
            Some("batch_zero")
        } else if budget != 0 && graph.packed > budget {
            Some("row_budget")
        } else if graph.width == 1 {
            Some("width_one_without_device_prefix_or_cover")
        } else if graph.drafts == 0 {
            Some("drafts_zero")
        } else if graph.width > max_width {
            Some("width_over_request")
        } else if graph.packed < graph.batch {
            Some("packed_below_batch")
        } else {
            Some("host_staged_engram")
        };
        Self {
            launchable,
            reject_reason,
        }
    }
}

/// Where a dense cover price came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum DenseSource {
    /// A fresh measured dense window.
    Measured,
    /// The identified legal dense seed because this width has no window.
    Fallback,
    /// No legal cover.
    None,
}

impl DenseSource {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Measured => "measured",
            Self::Fallback => "fallback",
            Self::None => "none",
        }
    }
}

/// One dense-cover price in the table the selector reads.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) struct DenseRecord {
    pub(crate) lanes: usize,
    pub(crate) us: Option<u64>,
    pub(crate) source: DenseSource,
    pub(crate) window: Option<WindowRecord>,
}

/// The prior a boundary's forecast curves start from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum PriorSource {
    /// The recorded multi-lane agent-text acceptance.
    MultiLaneAgentText,
    /// The boot's learned one-lane population prior.
    Population,
}

impl PriorSource {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::MultiLaneAgentText => "multi_lane_agent_text",
            Self::Population => "population",
        }
    }
}

/// Calibration common to every lane at this boundary.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct WaveCalibration {
    pub(crate) prior_source: PriorSource,
    pub(crate) population_observed: bool,
    pub(crate) prior_bits: Vec<u64>,
}

/// The selector's constant and policy inputs.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) struct WavePolicyRecord {
    pub(crate) alpha_bits: u64,
    pub(crate) output_token_value_bits: u64,
    pub(crate) decode_age_price_bits: u64,
    pub(crate) allow_dense_complement: bool,
    pub(crate) max_verification_tokens: usize,
    pub(crate) max_width: usize,
}

/// The complete, outcome-free input of one role of one wave decision.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct WaveInputRecord {
    pub(crate) decision_id: u64,
    pub(crate) role: WaveRole,
    pub(crate) site: DecisionSite,
    pub(crate) route: WaveRoute,
    pub(crate) routing: WaveRouting,
    pub(crate) lanes: Vec<WaveLaneRecord>,
    pub(crate) shapes: Vec<WaveShapeRecord>,
    pub(crate) dense: Vec<DenseRecord>,
    pub(crate) policy: WavePolicyRecord,
    pub(crate) calibration: WaveCalibration,
    /// The exact round-cost table (rings, TTL freshness, controller and arm
    /// state) the selector read at this decision. One snapshot serves every
    /// candidate: the header catalogue keys the graphs, and `measured_us` /
    /// `samples` in each shape row are the already-resolved values.
    pub(crate) costs: crate::mtp_serve::RoundCostsSnapshot,
    /// The exact crowded-calibration state, when this role was priced. It is
    /// recorded once per priced decision; the derived tables are rebuilt.
    pub(crate) pricing: Option<PricingSnapshot>,
}

/// One selected launch, in the selector's execution order.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct WaveGroupRecord {
    pub(crate) ordinal: usize,
    /// `"dense"`, `"width_one"` or `"packed"`.
    pub(crate) kind: String,
    pub(crate) shape: Option<usize>,
    pub(crate) mask: crate::mtp_cohort::LaneMask,
    pub(crate) lengths: Vec<usize>,
    pub(crate) surplus_bits: u64,
    /// A speculative group has a carried round; the true dense path does not.
    pub(crate) submitted: bool,
    /// Physical slots and generations in mask/execution order, for the
    /// executor's linkage. They are derived from the input lane rows.
    pub(crate) slots: Vec<i64>,
    pub(crate) generations: Vec<i64>,
}

/// The selected partition, or the selector's refusal.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct WaveChoiceRecord {
    pub(crate) decision_id: u64,
    pub(crate) role: WaveRole,
    pub(crate) site: DecisionSite,
    pub(crate) route: WaveRoute,
    /// The world generation, when known.
    pub(crate) generation: u64,
    /// The world step, when the caller can name it.
    pub(crate) step: Option<u64>,
    pub(crate) groups: Option<Vec<WaveGroupRecord>>,
    pub(crate) submitted: bool,
    /// Stable `"no_legal_plan"` code (optionally followed by detail) when
    /// `groups` is null; null when a plan was returned.
    pub(crate) reason: Option<String>,
}

#[cfg(test)]
fn bits(values: impl IntoIterator<Item = f64>) -> Vec<u64> {
    values.into_iter().map(f64::to_bits).collect()
}

#[cfg(test)]
fn f32_bits(values: impl IntoIterator<Item = f32>) -> Vec<u64> {
    values
        .into_iter()
        .map(|value| f64::from(value).to_bits())
        .collect()
}

/// The lane records of a built `wave_input`.
#[cfg(test)]
pub(crate) fn lane_records(
    input: &WaveInput<'_, '_>,
    observations: impl IntoIterator<Item = LaneObservation>,
) -> Vec<WaveLaneRecord> {
    observations
        .into_iter()
        .map(|observed| {
            let lane = &input.lanes[observed.position];
            let corrected = input.pricing.is_some() && lane.speculable;
            WaveLaneRecord {
                position: observed.position,
                slot: observed.slot,
                generation: observed.generation,
                ceiling: lane.ceiling,
                skipped: lane.skipped,
                width_one: lane.width_one,
                speculable: lane.speculable,
                generated: observed.generated,
                remaining: observed.remaining,
                context_left: observed.context_left,
                width_one_graph: observed.width_one_graph,
                host_stop: observed.host_stop,
                grammar: observed.grammar,
                force_width_one: observed.force_width_one,
                forecast_bits: bits(lane.forecast.iter().copied()),
                survival_bits: bits(lane.survival.iter().copied()),
                forecast_profile: observed.forecast_profile,
                survival_profile: observed.survival_profile,
                calibration: LaneCalibration {
                    prior_used: corrected && observed.forecast_rounds == 0,
                    forecast_rounds: observed.forecast_rounds,
                    survival_rounds: observed.survival_rounds,
                    corrected,
                },
            }
        })
        .collect()
}

/// Calibration common to one boundary.
#[cfg(test)]
pub(crate) fn calibration(
    prior_source: PriorSource,
    population_observed: bool,
    prior: &[f32],
) -> WaveCalibration {
    WaveCalibration {
        prior_source,
        population_observed,
        prior_bits: f32_bits(prior.iter().copied()),
    }
}

/// The choice record for one role. `identities` is `(slot, generation)` in
/// input lane order.
#[cfg(test)]
pub(crate) fn choice_record(
    context: &DecisionContext,
    plan: Option<&WavePlan>,
    identities: &[(i64, i64)],
) -> WaveChoiceRecord {
    let groups = plan.map(|plan| {
        plan.groups
            .iter()
            .enumerate()
            .map(|(ordinal, group)| group_record(ordinal, group, identities))
            .collect::<Vec<_>>()
    });
    WaveChoiceRecord {
        decision_id: context.decision_id,
        role: context.role,
        site: context.site,
        route: context.route,
        generation: context.generation,
        step: context.step,
        submitted: groups.is_some(),
        reason: groups.is_none().then(|| "no_legal_plan".to_string()),
        groups,
    }
}

#[cfg(test)]
fn group_record(ordinal: usize, group: &Group, identities: &[(i64, i64)]) -> WaveGroupRecord {
    let kind = match group.kind {
        GroupKind::Dense => "dense",
        GroupKind::WidthOne => "width_one",
        GroupKind::Packed => "packed",
    }
    .to_string();
    let mut slots = Vec::new();
    let mut generations = Vec::new();
    for position in group.mask.iter_ones() {
        if let Some(&(slot, generation)) = identities.get(position) {
            slots.push(slot);
            generations.push(generation);
        }
    }
    WaveGroupRecord {
        ordinal,
        kind,
        shape: group.shape,
        mask: group.mask,
        lengths: group.lengths.clone(),
        surplus_bits: group.surplus.to_bits(),
        submitted: group.kind != GroupKind::Dense,
        slots,
        generations,
    }
}

/// Stream the exact [`WaveChoiceRecord`] JSON directly into `out` without
/// intermediate `Vec` or `String` allocations.
pub(crate) fn write_choice_json<W: std::io::Write + ?Sized>(
    out: &mut W,
    context: &DecisionContext,
    plan: Option<&WavePlan>,
    identity_at: impl Fn(usize) -> Option<(i64, i64)>,
) -> std::io::Result<()> {
    use super::json_wire::{
        write_bool, write_i64, write_json_str, write_opt_u64, write_opt_usize, write_u64,
        write_usize,
    };
    out.write_all(b"{\"decision_id\":")?;
    write_u64(out, context.decision_id)?;
    out.write_all(b",\"role\":")?;
    write_json_str(out, context.role.as_str())?;
    out.write_all(b",\"site\":")?;
    write_json_str(out, context.site.as_str())?;
    out.write_all(b",\"route\":")?;
    write_json_str(out, context.route.as_str())?;
    out.write_all(b",\"generation\":")?;
    write_u64(out, context.generation)?;
    out.write_all(b",\"step\":")?;
    write_opt_u64(out, context.step)?;
    out.write_all(b",\"groups\":")?;
    if let Some(plan) = plan {
        out.write_all(b"[")?;
        for (ordinal, group) in plan.groups.iter().enumerate() {
            if ordinal > 0 {
                out.write_all(b",")?;
            }
            let kind = match group.kind {
                GroupKind::Dense => "dense",
                GroupKind::WidthOne => "width_one",
                GroupKind::Packed => "packed",
            };
            out.write_all(b"{\"ordinal\":")?;
            write_usize(out, ordinal)?;
            out.write_all(b",\"kind\":")?;
            write_json_str(out, kind)?;
            out.write_all(b",\"shape\":")?;
            write_opt_usize(out, group.shape)?;
            out.write_all(b",\"mask\":")?;
            group.mask.write_json(out)?;
            out.write_all(b",\"lengths\":[")?;
            for (idx, &length) in group.lengths.iter().enumerate() {
                if idx > 0 {
                    out.write_all(b",")?;
                }
                write_usize(out, length)?;
            }
            out.write_all(b"],\"surplus_bits\":")?;
            write_u64(out, group.surplus.to_bits())?;
            out.write_all(b",\"submitted\":")?;
            write_bool(out, group.kind != GroupKind::Dense)?;
            out.write_all(b",\"slots\":[")?;
            let mut first = true;
            for position in group.mask.iter_ones() {
                if let Some((slot, _)) = identity_at(position) {
                    if !first {
                        out.write_all(b",")?;
                    }
                    first = false;
                    write_i64(out, slot)?;
                }
            }
            out.write_all(b"],\"generations\":[")?;
            let mut first = true;
            for position in group.mask.iter_ones() {
                if let Some((_, generation)) = identity_at(position) {
                    if !first {
                        out.write_all(b",")?;
                    }
                    first = false;
                    write_i64(out, generation)?;
                }
            }
            out.write_all(b"]}")?;
        }
        out.write_all(b"],\"submitted\":true,\"reason\":null}")
    } else {
        out.write_all(b"null,\"submitted\":false,\"reason\":\"no_legal_plan\"}")
    }
}

/// Emit one role's outcome-free input directly into the ledger's bounded buffer.
pub(crate) fn emit_input_raw(
    write: impl FnOnce(&mut super::json_wire::BudgetVecWriter<'_>) -> std::io::Result<()>,
) {
    crate::planner_ledger::event_raw(WAVE_INPUT_KIND, write);
}

/// Emit one role's selected partition directly into the ledger's bounded buffer
/// and update the executor linkage.
pub(crate) fn emit_choice_raw(
    role: WaveRole,
    site: DecisionSite,
    decision_id: u64,
    submitted: bool,
    write: impl FnOnce(&mut super::json_wire::BudgetVecWriter<'_>) -> std::io::Result<()>,
) {
    crate::planner_ledger::event_raw(WAVE_CHOICE_KIND, write);
    if role == WaveRole::Primary && site == DecisionSite::Plan {
        set_current_primary(submitted.then_some(decision_id));
    }
}

/// Emit one role's outcome-free input. `build` runs inside the ledger's timed
/// event closure, so the trace reports what recording actually costs; the
/// record is serialized directly, not through an intermediate JSON tree.
#[allow(dead_code)]
pub(crate) fn emit_input(build: impl FnOnce() -> WaveInputRecord) {
    crate::planner_ledger::event(WAVE_INPUT_KIND, build);
}

/// Emit one role's selected partition and update the executor linkage.
/// `build` runs inside the timed event closure.
#[allow(dead_code)]
pub(crate) fn emit_choice(
    role: WaveRole,
    site: DecisionSite,
    decision_id: u64,
    submitted: bool,
    build: impl FnOnce() -> WaveChoiceRecord,
) {
    crate::planner_ledger::event(WAVE_CHOICE_KIND, build);
    if role == WaveRole::Primary && site == DecisionSite::Plan {
        set_current_primary(submitted.then_some(decision_id));
    }
}
