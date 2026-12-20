use std::cell::RefCell;

use super::{
    cohort_lane_ceiling, cohort_lanes, CohortGroup, CohortKind, CohortPlan, Live, PricingTrace,
    RoundPlan, Serving,
};
use crate::mtp_serve::crowded::FactorCounts;
use crate::planner_ledger::wave::{
    self as ledger_wave, DenseSource, PriorSource, ShapeEligibility, WindowRecord,
};
#[cfg(test)]
use crate::planner_ledger::wave::{
    calibration, lane_records, DenseRecord, LaneObservation, WaveInputRecord, WavePolicyRecord,
    WaveShapeRecord,
};

const INLINE_CURVE_DEPTHS: usize = 7;

/// Read-only zero curve shared by lanes without an MTP sidecar and by
/// forecast-only wide waves (`!need_survival`) that never consult survival.
static ZERO_CURVE: [f64; crate::mtp_cohort::round::MAX_DEPTHS] =
    [0.0; crate::mtp_cohort::round::MAX_DEPTHS];

/// Compact per-lane metadata cached during curve population so the second pass
/// that builds `&[WaveLane]` never re-touches the large `Live` structs or
/// recomputes `cohort_lane_ceiling`.
#[derive(Clone, Copy, Default)]
struct LaneMeta {
    ceiling: usize,
    skipped: u32,
    width_one: bool,
    speculable: bool,
}

/// Reusable flat curve buffers for wide waves (`live > 64` or
/// `curve_depths > INLINE_CURVE_DEPTHS`), eliminating up to `3 * live + 2`
/// per-lane `Vec<f64>` allocations per wave at C512-C2048.
#[derive(Default)]
struct WideWaveInputScratch {
    forecast: Vec<f64>,
    survival: Vec<f64>,
    alias_survival: Vec<bool>,
    meta: Vec<LaneMeta>,
}

/// Reusable `dense_us` table for wide waves (`live > INLINE_WAVE_LANES`).
/// Tracks whether only one index (wide-cohort fast path) or the whole table
/// was written so steady-state wide waves reset in O(1) without zeroing 8 KiB.
#[derive(Default)]
struct WideDenseScratch {
    buf: Vec<Option<u64>>,
    dirty_all: bool,
    dirty_idx: Option<usize>,
}

impl WideDenseScratch {
    fn prepare(&mut self, live_len: usize) -> &mut [Option<u64>] {
        if self.dirty_all {
            self.buf.fill(None);
            self.dirty_all = false;
            self.dirty_idx = None;
        } else if let Some(idx) = self.dirty_idx.take() {
            if let Some(slot) = self.buf.get_mut(idx) {
                *slot = None;
            }
        }
        if self.buf.len() <= live_len {
            self.buf.resize(live_len + 1, None);
        }
        &mut self.buf[..=live_len]
    }
}

/// Reusable `WaveShape` table for `run_cohort_wave`, avoiding unconditional
/// 10 KiB (`128 * 80 B`) stack zeroing on every speculative decode round.
/// Tracks which tightest-batch indices were written so steady-state `Wide`
/// rounds clear only those 3–6 slots in O(1).
struct WideShapesScratch {
    buf: Box<[crate::mtp_cohort::round::WaveShape; crate::mtp_cohort::seed::INLINE_SHAPES]>,
    dirty_all: bool,
    dirty_indices: [usize; 32],
    dirty_len: usize,
}

impl Default for WideShapesScratch {
    fn default() -> Self {
        Self {
            buf: Box::new(
                [crate::mtp_cohort::seed::EMPTY_WAVE_SHAPE; crate::mtp_cohort::seed::INLINE_SHAPES],
            ),
            dirty_all: false,
            dirty_indices: [0; 32],
            dirty_len: 0,
        }
    }
}

impl WideShapesScratch {
    #[inline]
    fn clear_dirty(&mut self) {
        if self.dirty_all {
            self.buf.fill(crate::mtp_cohort::seed::EMPTY_WAVE_SHAPE);
            self.dirty_all = false;
            self.dirty_len = 0;
        } else if self.dirty_len > 0 {
            for &idx in &self.dirty_indices[..self.dirty_len] {
                self.buf[idx] = crate::mtp_cohort::seed::EMPTY_WAVE_SHAPE;
            }
            self.dirty_len = 0;
        }
    }
}

thread_local! {
    static WIDE_WAVE_INPUT_SCRATCH: RefCell<WideWaveInputScratch> =
        RefCell::new(WideWaveInputScratch::default());
    static WIDE_DENSE_SCRATCH: RefCell<WideDenseScratch> =
        RefCell::new(WideDenseScratch::default());
    static WIDE_SHAPES_SCRATCH: RefCell<WideShapesScratch> =
        RefCell::new(WideShapesScratch::default());
}

#[inline]
fn fill_acceptance_curve(profile: &crate::mtp_serve::AcceptanceProfile, dst: &mut [f64]) {
    let written = profile.fill_curve_into(dst);
    dst[written..].fill(0.0);
}

impl Serving {
    /// The leader-priced plan, or `None` when the wide family has no legal
    /// decision for this population.
    ///
    /// Eligible C4 uses the wide family's measured rungs under device-prefix
    /// pricing. Uncorrected boots and traced comparisons retain #1015.
    pub(super) fn priced_cohort_plan(
        &self,
        live: &[Live],
        now: std::time::Instant,
    ) -> Option<CohortPlan> {
        let wide = self.mtp_costs.wide_cohort;
        let c4 = self.c4_policy_applies(live);
        let budget = self.mtp_policy.max_verification_tokens;
        let priced = self.crowded_pricing.is_some();
        let ledger = crate::planner_ledger::enabled();
        let decision_id = ledger.then(crate::planner_ledger::next_decision_id);
        let site = if ledger && ledger_wave::projection() {
            ledger_wave::DecisionSite::Projection
        } else {
            ledger_wave::DecisionSite::Plan
        };
        if ledger && site == ledger_wave::DecisionSite::Plan {
            // A plan decision replaces the carried plan; a projection only
            // observes. This also prevents a stale id surviving a boundary
            // that emitted no choice.
            ledger_wave::set_current_primary(None);
        }
        // One run is one role of one decision: the same pure routing rule and
        // the same production selector composition for the trace and replay.
        let trace_pricing = priced && self.round_trace.is_some();
        let mut calibration = FactorCounts::default();
        let mut run = |pricing: Option<&crate::mtp_serve::crowded::Pricing>,
                       role: ledger_wave::WaveRole,
                       role_priced: bool| {
            let route = ledger_wave::route(c4, wide, role_priced);
            let context = decision_id.map(|decision_id| ledger_wave::DecisionContext {
                decision_id,
                role,
                site,
                route,
                routing: ledger_wave::WaveRouting {
                    live_lanes: live.len(),
                    c4,
                    wide,
                    priced: role_priced,
                    budget,
                    force_after: crate::mtp_cohort::MAX_COHORT_SKIP_ROUNDS,
                },
                generation: self.generation,
                step: None,
            });
            self.with_cohort_wave(
                live,
                now,
                pricing,
                trace_pricing.then_some(&mut calibration),
                context.as_ref(),
                route,
                |input| {
                    let plan = ledger_wave::decide(route, input, budget);
                    // One receipt per exercised seed on the primary, never the shadow.
                    if let (ledger_wave::WaveRole::Primary, Some(plan)) = (role, plan.as_ref()) {
                        self.trace_seeded_prices(input, plan);
                    }
                    plan
                },
            )
        };
        let wave = run(
            self.crowded_pricing.as_deref(),
            ledger_wave::WaveRole::Primary,
            priced,
        )??;
        // Shadow only the decision the production round trace already prices.
        // The ledger records that comparison when the trace is on; it never
        // invents an extra uncorrected plan for a ledger-only boot. A replay
        // computes counterfactuals from the same input without claiming a
        // decision the production planner did not take.
        let shadow = trace_pricing
            .then(|| run(None, ledger_wave::WaveRole::Shadow, false))
            .flatten();
        let trace = trace_pricing.then(|| {
            let same = shadow
                .as_ref()
                .and_then(|plan| plan.as_ref())
                .is_some_and(|base| {
                    base.groups.len() == wave.groups.len()
                        && base.groups.iter().zip(&wave.groups).all(|(a, b)| {
                            a.kind == b.kind
                                && a.shape == b.shape
                                && a.mask == b.mask
                                && a.lengths == b.lengths
                        })
                });
            let mut factor_bins = [0; 5];
            for g in &wave.groups {
                if g.kind == crate::mtp_cohort::round::GroupKind::Packed {
                    let bin = [1., 1.1, 1.25, 1.5].partition_point(|&upper| g.surplus > upper);
                    factor_bins[bin] += 1;
                }
            }
            PricingTrace {
                changed: !same,
                factor_bins,
                calibration,
            }
        });
        // A carried round names the ledger decision that priced it, so the
        // executor stamps this plan rather than a later projection or shadow.
        let translated = self.translate_wave_plan(live, wave, trace, decision_id);
        if translated.is_none() && ledger {
            // The selected plan was refused by translation; the deterministic
            // cover about to execute is not that decision.
            ledger_wave::set_current_primary(None);
        }
        translated
    }

    /// Translate the pure planner's complete partition into executable launch
    /// data. Group masks/indexes never reach the executor: each speculative
    /// group carries its graph and group-local lengths.
    fn translate_wave_plan(
        &self,
        live: &[Live],
        wave: crate::mtp_cohort::round::WavePlan,
        pricing_trace: Option<PricingTrace>,
        ledger_decision: Option<u64>,
    ) -> Option<CohortPlan> {
        use crate::mtp_cohort::round::GroupKind;
        let catalog = self.mtp_catalog.as_ref()?;
        if live.is_empty()
            || live.len() > crate::mtp_cohort::round::MAX_WAVE_LANES
            || wave.groups.is_empty()
            || live.iter().any(|lane| lane.done)
        {
            debug_assert!(false, "plan_round emitted an invalid or done wave");
            return None;
        }
        let lanes = cohort_lanes(live);
        let mut groups = Vec::with_capacity(wave.groups.len());
        let all_mask = crate::mtp_cohort::LaneMask::all(live.len());
        let mut seen_mask = crate::mtp_cohort::LaneMask::EMPTY;
        for group in &wave.groups {
            let masked = group.mask & all_mask;
            if masked.is_empty() || masked.intersects(seen_mask) {
                debug_assert!(false, "plan_round emitted a non-partition mask");
                return None;
            }
            seen_mask |= masked;
            let mut positions = Vec::with_capacity(masked.count_ones() as usize);
            positions.extend(masked.iter_ones());
            let kind = match group.kind {
                GroupKind::Dense => CohortKind::Dense,
                GroupKind::Packed => CohortKind::Packed,
                GroupKind::WidthOne => CohortKind::WidthOne,
            };
            let spec = match kind {
                CohortKind::Dense => {
                    if group.shape.is_some()
                        || positions
                            .iter()
                            .any(|&position| group.lengths.get(position).copied().unwrap_or(0) != 1)
                    {
                        debug_assert!(false, "a dense group must stage one token per lane");
                        return None;
                    }
                    None
                }
                CohortKind::Packed | CohortKind::WidthOne => {
                    let named = catalog.planning_graphs().get(group.shape?)?.clone();
                    let graph = named.graph;
                    let kind_ok = match kind {
                        CohortKind::WidthOne => graph.width == 1 && graph.batch >= positions.len(),
                        CohortKind::Packed => graph.width > 1 && graph.batch >= positions.len(),
                        CohortKind::Dense => false,
                    };
                    if !kind_ok {
                        debug_assert!(false, "plan_round emitted an illegal graph kind/batch");
                        return None;
                    }
                    let lane_limit = graph.lane_limit();
                    let mut lengths = Vec::with_capacity(positions.len());
                    let mut submitted = Vec::with_capacity(positions.len());
                    let mut total_rows = 0usize;
                    for (row, &position) in positions.iter().enumerate() {
                        let length = group.lengths.get(position).copied().unwrap_or(0);
                        let Some(sidecar) = live[position].mtp.as_ref() else {
                            debug_assert!(false, "plan_round assigned a non-speculable lane");
                            return None;
                        };
                        if length == 0
                            || length > lane_limit
                            || length
                                > ember_core::mtp::lane_ceiling(
                                    &sidecar.lane,
                                    &sidecar.limits,
                                    &graph,
                                )
                            || (sidecar.width_one() && length != 1)
                            || (sidecar.width_one_graph() && graph.width != 1)
                            || (kind == CohortKind::WidthOne && length != 1)
                        {
                            debug_assert!(false, "plan_round emitted a plan the executor refuses");
                            return None;
                        }
                        lengths.push(Some(length));
                        submitted.push(row);
                        total_rows = total_rows.checked_add(length)?;
                    }
                    if !named.device_prefix && total_rows > graph.packed {
                        debug_assert!(false, "plan_round exceeded graph.packed rows");
                        return None;
                    }
                    Some(RoundPlan {
                        named,
                        lengths,
                        submitted,
                        total_rows,
                        width_reason: None,
                        probe: group.probe,
                        ledger_decision,
                    })
                }
            };
            groups.push(CohortGroup {
                kind,
                lanes: positions,
                spec,
            });
        }
        if seen_mask != all_mask {
            debug_assert!(false, "plan_round must cover every live lane once");
            return None;
        }
        let plan = CohortPlan {
            lanes,
            groups,
            priced: true,
            pricing_trace,
            device_window: false,
        };
        debug_assert!(
            plan.matches(live),
            "translate_wave_plan invariant mismatch with CohortPlan::matches"
        );
        Some(plan)
    }

    /// Print one `[mtp] seed` line per priced group whose wall came from a
    /// measured neighbour. The round trace is the builder's plan receipt, and
    /// `round=` plus the two graph names say exactly which estimate priced the
    /// launch; a probe round carries no seed, so nothing is printed there.
    fn trace_seeded_prices(
        &self,
        input: &crate::mtp_cohort::round::WaveInput<'_, '_>,
        plan: &crate::mtp_cohort::round::WavePlan,
    ) {
        if self.round_trace.is_none() {
            return;
        }
        let Some(catalog) = self.mtp_catalog.as_ref() else {
            return;
        };
        let rounds = self.measured_round_costs.rounds;
        for group in &plan.groups {
            let Some(index) = group.shape else {
                continue;
            };
            let Some(shape) = input.shapes.get(index) else {
                continue;
            };
            let Some(from) = shape.seeded_from else {
                continue;
            };
            let name = catalog
                .planning_graphs()
                .get(index)
                .map_or("?", |named| named.name.as_str());
            let from_name = catalog
                .planning_graphs()
                .get(from)
                .map_or("?", |named| named.name.as_str());
            crate::serve_log::out(format_args!(
                "[mtp] seed round={rounds} graph={name} from={from_name} price_us={} lanes={}",
                shape.measured_us.unwrap_or(0),
                group.mask.count_ones()
            ));
        }
    }
}

/// Pre-scanned tightest-batch legal shapes for an untraced [`WaveRoute::Wide`]
/// decision, allowing both `with_inline_lanes` (skipping unused survival
/// curves when every tightest-batch shape is `device_prefix`) and
/// `run_cohort_wave` (skipping off-batch `RoundCosts` lookups when the tightest
/// batch is warm or on a probe round) to avoid redundant work.
struct WideTightest {
    indices: [usize; 32],
    len: usize,
    max_index: usize,
    need_survival: bool,
    overflow: bool,
}

fn scan_wide_tightest(
    planning: &[crate::mtp_serve::NamedSpecGraph],
    host_staged_engram: bool,
    policy: &crate::mtp_serve::VerificationPolicy,
    sa_extension_depth: usize,
    live: usize,
) -> WideTightest {
    let mut out = WideTightest {
        indices: [0; 32],
        len: 0,
        max_index: 0,
        need_survival: false,
        overflow: false,
    };
    if host_staged_engram || live < 2 {
        return out;
    }
    let max_width = crate::mtp_cohort::seed::policy_max_width(policy, sa_extension_depth)
        .min(crate::mtp_cohort::round::MAX_SHAPE_WIDTH);
    let budget = policy.max_verification_tokens;
    let mut best_batch: Option<usize> = None;
    for (index, named) in planning.iter().enumerate() {
        let g = &named.graph;
        if g.batch < live
            || g.width < 2
            || g.width > max_width
            || g.drafts == 0
            || g.packed < g.batch
            || g.packed <= live
            || (budget != 0 && g.packed > budget)
        {
            continue;
        }
        if best_batch.is_none_or(|b| g.batch < b) {
            best_batch = Some(g.batch);
            out.len = 0;
            out.max_index = 0;
            out.need_survival = false;
            out.overflow = false;
        }
        if best_batch == Some(g.batch) {
            out.need_survival |= !named.device_prefix;
            out.max_index = index;
            if out.len < out.indices.len() {
                out.indices[out.len] = index;
                out.len += 1;
            } else {
                out.overflow = true;
            }
        }
    }
    out
}

impl Serving {
    /// Build the pure planner's `WaveInput` for one leader decision and run
    /// `decide` inside its borrow. Two inline curves per lane, no heap
    /// allocation per request per round for `W <= 8`; shapes stay in catalogue
    /// order so a profile's resolved graph indices and `Group::shape` mean the
    /// same slice.
    #[allow(clippy::too_many_arguments)]
    fn with_cohort_wave(
        &self,
        live: &[Live],
        now: std::time::Instant,
        pricing: Option<&crate::mtp_serve::crowded::Pricing>,
        counts: Option<&mut FactorCounts>,
        context: Option<&ledger_wave::DecisionContext>,
        route: ledger_wave::WaveRoute,
        decide: impl FnOnce(
            &crate::mtp_cohort::round::WaveInput<'_, '_>,
        ) -> Option<crate::mtp_cohort::round::WavePlan>,
    ) -> Option<Option<crate::mtp_cohort::round::WavePlan>> {
        use crate::mtp_cohort::round::WaveLane;
        let catalog = self.mtp_catalog.as_ref()?;
        if live.is_empty() || live.len() > crate::mtp_serve::MAX_COHORT_LANES {
            return None;
        }
        let policy = &self.mtp_policy;
        let untraced_wide = context.is_none() && route == ledger_wave::WaveRoute::Wide;
        let fail_fast_wide = untraced_wide && counts.is_none();
        if fail_fast_wide {
            // O(1) entry guards mirrored from `full_wave_choice::choose`; per-lane
            // eligibility checks are fused into the single curve-population pass so
            // clean waves touch each `Live` struct only once.
            let alpha = f64::from(policy.alpha);
            if live.len() < 2 || !alpha.is_finite() || alpha < 0.0 {
                return Some(None);
            }
        }
        let wide_tightest = untraced_wide.then(|| {
            scan_wide_tightest(
                catalog.planning_graphs(),
                catalog.host_staged_engram(),
                policy,
                catalog.sa_extension_depth(),
                live.len(),
            )
        });
        let need_survival = wide_tightest.as_ref().is_none_or(|t| t.need_survival);
        // Curves are sized to the catalogue's widest draft horizon (at least 7
        // for `W <= 8` ledger compatibility). Uncorrected pricing can use
        // verified survival while a forecast is cold. Calibration is against
        // confidence, not that survival proxy.
        let curve_depths = catalog
            .max_drafts()
            .clamp(7, crate::mtp_cohort::round::MAX_DEPTHS);
        if curve_depths <= INLINE_CURVE_DEPTHS && live.len() <= 64 {
            let run_wave = |lanes: &[WaveLane<'_>]| {
                self.run_cohort_wave(
                    live,
                    now,
                    pricing,
                    context,
                    wide_tightest.as_ref(),
                    lanes,
                    decide,
                )
            };
            let ran = if !need_survival {
                if live.len() <= 8 {
                    self.with_inline_lanes_forecast_only::<8, _>(
                        live,
                        curve_depths,
                        pricing,
                        fail_fast_wide,
                        counts,
                        run_wave,
                    )
                } else if live.len() <= 16 {
                    self.with_inline_lanes_forecast_only::<16, _>(
                        live,
                        curve_depths,
                        pricing,
                        fail_fast_wide,
                        counts,
                        run_wave,
                    )
                } else if live.len() <= 32 {
                    self.with_inline_lanes_forecast_only::<32, _>(
                        live,
                        curve_depths,
                        pricing,
                        fail_fast_wide,
                        counts,
                        run_wave,
                    )
                } else {
                    self.with_inline_lanes_forecast_only::<64, _>(
                        live,
                        curve_depths,
                        pricing,
                        fail_fast_wide,
                        counts,
                        run_wave,
                    )
                }
            } else if live.len() <= 8 {
                self.with_inline_lanes::<8, _>(
                    live,
                    curve_depths,
                    pricing,
                    need_survival,
                    fail_fast_wide,
                    counts,
                    run_wave,
                )
            } else if live.len() <= 16 {
                self.with_inline_lanes::<16, _>(
                    live,
                    curve_depths,
                    pricing,
                    need_survival,
                    fail_fast_wide,
                    counts,
                    run_wave,
                )
            } else if live.len() <= 32 {
                self.with_inline_lanes::<32, _>(
                    live,
                    curve_depths,
                    pricing,
                    need_survival,
                    fail_fast_wide,
                    counts,
                    run_wave,
                )
            } else {
                self.with_inline_lanes::<64, _>(
                    live,
                    curve_depths,
                    pricing,
                    need_survival,
                    fail_fast_wide,
                    counts,
                    run_wave,
                )
            };
            return ran.unwrap_or(Some(None));
        }
        self.with_wide_lanes(
            live,
            curve_depths,
            pricing,
            need_survival,
            fail_fast_wide,
            counts,
            |lanes| {
                self.run_cohort_wave(
                    live,
                    now,
                    pricing,
                    context,
                    wide_tightest.as_ref(),
                    lanes,
                    decide,
                )
            },
        )
        .unwrap_or(Some(None))
    }

    /// Populate per-lane forecast curves on the stack for `W <= 8` when no
    /// candidate shape reads survival (`!need_survival`), halving stack size
    /// and zero-initialization relative to the dual-curve path.
    #[inline(never)]
    fn with_inline_lanes_forecast_only<const N: usize, R>(
        &self,
        live: &[Live],
        curve_depths: usize,
        pricing: Option<&crate::mtp_serve::crowded::Pricing>,
        fail_fast_wide: bool,
        mut counts: Option<&mut FactorCounts>,
        run: impl FnOnce(&[crate::mtp_cohort::round::WaveLane<'_>]) -> R,
    ) -> Option<R> {
        use crate::mtp_cohort::round::WaveLane;
        let policy = &self.mtp_policy;
        let live_len = live.len();
        let mut buf = [[0.0f64; INLINE_CURVE_DEPTHS]; N];
        let mut alias_survival = [false; N];
        let mut meta = [LaneMeta::default(); N];
        let prior = pricing.map(|_| self.spec_forecast_prior(live_len));
        let pop_factors = pricing.map(|p| p.population_factors(curve_depths));
        let mut raw_means = [0.0f64; INLINE_CURVE_DEPTHS];
        for (((lane, forecast_buf), alias), lane_meta) in live
            .iter()
            .zip(buf.iter_mut())
            .zip(alias_survival.iter_mut())
            .zip(meta.iter_mut())
        {
            let Some(sidecar) = &lane.mtp else {
                if fail_fast_wide {
                    return None;
                }
                *lane_meta = LaneMeta {
                    ceiling: cohort_lane_ceiling(lane, policy),
                    skipped: 0,
                    width_one: false,
                    speculable: false,
                };
                continue;
            };
            let width_one = sidecar.width_one_graph();
            let ceiling = cohort_lane_ceiling(lane, policy);
            if fail_fast_wide && (width_one || ceiling == 0) {
                return None;
            }
            *lane_meta = LaneMeta {
                ceiling,
                skipped: sidecar.skipped,
                width_one,
                speculable: true,
            };
            if let (Some(pricing), Some(pop_factors)) = (pricing, pop_factors.as_ref()) {
                let prior = prior.unwrap_or(&[]);
                if sidecar.forecast.rounds() == 0 {
                    pricing.correct_into_with_pop(
                        lane.slot as usize,
                        sidecar.lane.generation,
                        &mut forecast_buf[..curve_depths],
                        counts.as_deref_mut(),
                        pop_factors,
                        |depth| f64::from(prior.get(depth).copied().unwrap_or(0.)),
                    );
                } else {
                    sidecar
                        .forecast
                        .fill_raw_means_into(&mut raw_means[..curve_depths]);
                    pricing.correct_into_with_pop(
                        lane.slot as usize,
                        sidecar.lane.generation,
                        &mut forecast_buf[..curve_depths],
                        counts.as_deref_mut(),
                        pop_factors,
                        |depth| raw_means[depth],
                    );
                }
            } else if sidecar.survival.rounds() > 0 && sidecar.forecast.rounds() == 0 {
                fill_acceptance_curve(&sidecar.survival, &mut forecast_buf[..curve_depths]);
                *alias = true;
            } else {
                fill_acceptance_curve(&sidecar.forecast, &mut forecast_buf[..curve_depths]);
            }
        }
        let zero = &ZERO_CURVE[..curve_depths];
        let dummy = WaveLane {
            ceiling: 0,
            forecast: zero,
            survival: zero,
            skipped: 0,
            width_one: false,
            speculable: false,
        };
        let mut lanes = [dummy; N];
        for (((lane_meta, forecast_buf), &alias), dst) in meta[..live_len]
            .iter()
            .zip(&buf[..live_len])
            .zip(&alias_survival[..live_len])
            .zip(&mut lanes[..live_len])
        {
            let (forecast, survival) = if !lane_meta.speculable {
                (zero, zero)
            } else {
                let forecast = &forecast_buf[..curve_depths];
                let survival = if alias { forecast } else { zero };
                (forecast, survival)
            };
            *dst = WaveLane {
                ceiling: lane_meta.ceiling,
                forecast,
                survival,
                skipped: lane_meta.skipped,
                width_one: lane_meta.width_one,
                speculable: lane_meta.speculable,
            };
        }
        Some(run(&lanes[..live_len]))
    }

    /// Populate flat contiguous curves for wide waves (`live > 64` or
    /// `curve_depths > 7`) using reusable thread-local scratch and hoisted
    /// per-wave prior/population calibration factors, eliminating per-lane
    /// `Vec<f64>` allocations at C512-C2048.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn with_wide_lanes<R>(
        &self,
        live: &[Live],
        curve_depths: usize,
        pricing: Option<&crate::mtp_serve::crowded::Pricing>,
        need_survival: bool,
        fail_fast_wide: bool,
        mut counts: Option<&mut FactorCounts>,
        run: impl FnOnce(&[crate::mtp_cohort::round::WaveLane<'_>]) -> R,
    ) -> Option<R> {
        use crate::mtp_cohort::round::WaveLane;
        let policy = &self.mtp_policy;
        let live_len = live.len();
        let total = live_len * curve_depths;
        let prior = pricing.map(|_| self.spec_forecast_prior(live_len));
        let pop_factors = pricing.map(|p| p.population_factors(curve_depths));
        let mut raw_means = [0.0f64; crate::mtp_cohort::round::MAX_DEPTHS];

        let mut populate = |scratch: &mut WideWaveInputScratch| -> bool {
            if scratch.forecast.len() < total {
                scratch.forecast.resize(total, 0.0);
            }
            if need_survival && scratch.survival.len() < total {
                scratch.survival.resize(total, 0.0);
            }
            if scratch.alias_survival.len() < live_len {
                scratch.alias_survival.resize(live_len, false);
            }
            if scratch.meta.len() < live_len {
                scratch.meta.resize(live_len, LaneMeta::default());
            }
            for (position, lane) in live.iter().enumerate() {
                scratch.alias_survival[position] = false;
                let Some(sidecar) = &lane.mtp else {
                    if fail_fast_wide {
                        return false;
                    }
                    scratch.meta[position] = LaneMeta {
                        ceiling: cohort_lane_ceiling(lane, policy),
                        skipped: 0,
                        width_one: false,
                        speculable: false,
                    };
                    continue;
                };
                let width_one = sidecar.width_one_graph();
                let ceiling = cohort_lane_ceiling(lane, policy);
                if fail_fast_wide && (width_one || ceiling == 0) {
                    return false;
                }
                scratch.meta[position] = LaneMeta {
                    ceiling,
                    skipped: sidecar.skipped,
                    width_one,
                    speculable: true,
                };
                let base = position * curve_depths;
                let forecast_buf = &mut scratch.forecast[base..base + curve_depths];
                let use_survival_proxy = pricing.is_none()
                    && sidecar.survival.rounds() > 0
                    && sidecar.forecast.rounds() == 0;
                if need_survival {
                    fill_acceptance_curve(
                        &sidecar.survival,
                        &mut scratch.survival[base..base + curve_depths],
                    );
                }
                if let (Some(pricing), Some(pop_factors)) = (pricing, pop_factors.as_ref()) {
                    let prior = prior.unwrap_or(&[]);
                    if sidecar.forecast.rounds() == 0 {
                        pricing.correct_into_with_pop(
                            lane.slot as usize,
                            sidecar.lane.generation,
                            forecast_buf,
                            counts.as_deref_mut(),
                            pop_factors,
                            |depth| f64::from(prior.get(depth).copied().unwrap_or(0.)),
                        );
                    } else {
                        sidecar
                            .forecast
                            .fill_raw_means_into(&mut raw_means[..curve_depths]);
                        pricing.correct_into_with_pop(
                            lane.slot as usize,
                            sidecar.lane.generation,
                            forecast_buf,
                            counts.as_deref_mut(),
                            pop_factors,
                            |depth| raw_means[depth],
                        );
                    }
                } else if use_survival_proxy {
                    if !need_survival {
                        fill_acceptance_curve(&sidecar.survival, forecast_buf);
                    }
                    scratch.alias_survival[position] = true;
                } else {
                    fill_acceptance_curve(&sidecar.forecast, forecast_buf);
                }
            }
            true
        };

        let zero = &ZERO_CURVE[..curve_depths];
        fn fill_wide_lanes<'a>(
            dst_lanes: &mut [crate::mtp_cohort::round::WaveLane<'a>],
            scratch: &'a WideWaveInputScratch,
            curve_depths: usize,
            need_survival: bool,
            zero: &'a [f64],
        ) {
            let live_len = dst_lanes.len();
            let total = live_len * curve_depths;
            if need_survival {
                for ((dst, meta), ((forecast_chunk, survival_chunk), &alias)) in
                    dst_lanes.iter_mut().zip(&scratch.meta[..live_len]).zip(
                        scratch.forecast[..total]
                            .chunks_exact(curve_depths)
                            .zip(scratch.survival[..total].chunks_exact(curve_depths))
                            .zip(&scratch.alias_survival[..live_len]),
                    )
                {
                    let (forecast, survival) = if !meta.speculable {
                        (zero, zero)
                    } else if alias {
                        (survival_chunk, survival_chunk)
                    } else {
                        (forecast_chunk, survival_chunk)
                    };
                    *dst = crate::mtp_cohort::round::WaveLane {
                        ceiling: meta.ceiling,
                        forecast,
                        survival,
                        skipped: meta.skipped,
                        width_one: meta.width_one,
                        speculable: meta.speculable,
                    };
                }
            } else {
                for ((dst, meta), (forecast_chunk, &alias)) in
                    dst_lanes.iter_mut().zip(&scratch.meta[..live_len]).zip(
                        scratch.forecast[..total]
                            .chunks_exact(curve_depths)
                            .zip(&scratch.alias_survival[..live_len]),
                    )
                {
                    let (forecast, survival) = if !meta.speculable {
                        (zero, zero)
                    } else if alias {
                        (forecast_chunk, forecast_chunk)
                    } else {
                        (forecast_chunk, zero)
                    };
                    *dst = crate::mtp_cohort::round::WaveLane {
                        ceiling: meta.ceiling,
                        forecast,
                        survival,
                        skipped: meta.skipped,
                        width_one: meta.width_one,
                        speculable: meta.speculable,
                    };
                }
            }
        }

        #[inline(never)]
        fn invoke_wide_tier<const N: usize, R>(
            live_len: usize,
            scratch: &WideWaveInputScratch,
            curve_depths: usize,
            need_survival: bool,
            zero: &[f64],
            run: impl FnOnce(&[crate::mtp_cohort::round::WaveLane<'_>]) -> R,
        ) -> R {
            use crate::mtp_cohort::round::WaveLane;
            let dummy = WaveLane {
                ceiling: 0,
                forecast: zero,
                survival: zero,
                skipped: 0,
                width_one: false,
                speculable: false,
            };
            let mut lanes = [dummy; N];
            fill_wide_lanes(
                &mut lanes[..live_len],
                scratch,
                curve_depths,
                need_survival,
                zero,
            );
            run(&lanes[..live_len])
        }

        let invoke_with_scratch = |scratch: &mut WideWaveInputScratch| -> Option<R> {
            if !populate(scratch) {
                return None;
            }
            Some(if live_len <= 128 {
                invoke_wide_tier::<128, R>(
                    live_len,
                    scratch,
                    curve_depths,
                    need_survival,
                    zero,
                    run,
                )
            } else if live_len <= 256 {
                invoke_wide_tier::<256, R>(
                    live_len,
                    scratch,
                    curve_depths,
                    need_survival,
                    zero,
                    run,
                )
            } else if live_len <= crate::mtp_serve::MAX_COHORT_LANES {
                invoke_wide_tier::<{ crate::mtp_serve::MAX_COHORT_LANES }, R>(
                    live_len,
                    scratch,
                    curve_depths,
                    need_survival,
                    zero,
                    run,
                )
            } else {
                let dummy = WaveLane {
                    ceiling: 0,
                    forecast: zero,
                    survival: zero,
                    skipped: 0,
                    width_one: false,
                    speculable: false,
                };
                let mut lanes = vec![dummy; live_len];
                fill_wide_lanes(&mut lanes, scratch, curve_depths, need_survival, zero);
                run(&lanes)
            })
        };

        WIDE_WAVE_INPUT_SCRATCH.with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                invoke_with_scratch(&mut scratch)
            } else {
                let mut fallback = WideWaveInputScratch::default();
                invoke_with_scratch(&mut fallback)
            }
        })
    }

    /// Populate per-lane forecast/survival curves on the stack for `W <= 8`
    /// (`curve_depths <= 7`) and invoke `run` on `&lanes[..live.len()]`.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn with_inline_lanes<const N: usize, R>(
        &self,
        live: &[Live],
        curve_depths: usize,
        pricing: Option<&crate::mtp_serve::crowded::Pricing>,
        need_survival: bool,
        fail_fast_wide: bool,
        mut counts: Option<&mut FactorCounts>,
        run: impl FnOnce(&[crate::mtp_cohort::round::WaveLane<'_>]) -> R,
    ) -> Option<R> {
        use crate::mtp_cohort::round::WaveLane;
        let policy = &self.mtp_policy;
        let live_len = live.len();
        let mut buf = [[[0.0f64; INLINE_CURVE_DEPTHS]; 2]; N];
        let mut forecast_is_survival = [false; N];
        let mut meta = [LaneMeta::default(); N];
        let prior = pricing.map(|_| self.spec_forecast_prior(live_len));
        let pop_factors = pricing.map(|p| p.population_factors(curve_depths));
        let mut raw_means = [0.0f64; INLINE_CURVE_DEPTHS];
        for (((lane, [forecast_buf, survival_buf]), alias_survival), lane_meta) in live
            .iter()
            .zip(buf.iter_mut())
            .zip(forecast_is_survival.iter_mut())
            .zip(meta.iter_mut())
        {
            let Some(sidecar) = &lane.mtp else {
                if fail_fast_wide {
                    return None;
                }
                *lane_meta = LaneMeta {
                    ceiling: cohort_lane_ceiling(lane, policy),
                    skipped: 0,
                    width_one: false,
                    speculable: false,
                };
                continue;
            };
            let width_one = sidecar.width_one_graph();
            let ceiling = cohort_lane_ceiling(lane, policy);
            if fail_fast_wide && (width_one || ceiling == 0) {
                return None;
            }
            *lane_meta = LaneMeta {
                ceiling,
                skipped: sidecar.skipped,
                width_one,
                speculable: true,
            };
            let use_survival_proxy = pricing.is_none()
                && sidecar.survival.rounds() > 0
                && sidecar.forecast.rounds() == 0;
            if need_survival || use_survival_proxy {
                fill_acceptance_curve(&sidecar.survival, &mut survival_buf[..curve_depths]);
            }
            if let (Some(pricing), Some(pop_factors)) = (pricing, pop_factors.as_ref()) {
                let prior = prior.unwrap_or(&[]);
                if sidecar.forecast.rounds() == 0 {
                    pricing.correct_into_with_pop(
                        lane.slot as usize,
                        sidecar.lane.generation,
                        &mut forecast_buf[..curve_depths],
                        counts.as_deref_mut(),
                        pop_factors,
                        |depth| f64::from(prior.get(depth).copied().unwrap_or(0.)),
                    );
                } else {
                    sidecar
                        .forecast
                        .fill_raw_means_into(&mut raw_means[..curve_depths]);
                    pricing.correct_into_with_pop(
                        lane.slot as usize,
                        sidecar.lane.generation,
                        &mut forecast_buf[..curve_depths],
                        counts.as_deref_mut(),
                        pop_factors,
                        |depth| raw_means[depth],
                    );
                }
            } else if use_survival_proxy {
                *alias_survival = true;
            } else {
                fill_acceptance_curve(&sidecar.forecast, &mut forecast_buf[..curve_depths]);
            }
        }
        let dummy = WaveLane {
            ceiling: 0,
            forecast: &[][..],
            survival: &[][..],
            skipped: 0,
            width_one: false,
            speculable: false,
        };
        let mut lanes = [dummy; N];
        for (((lane_meta, [forecast_buf, survival_buf]), &alias_survival), dst) in meta[..live_len]
            .iter()
            .zip(&buf[..live_len])
            .zip(&forecast_is_survival[..live_len])
            .zip(&mut lanes[..live_len])
        {
            let survival = &survival_buf[..curve_depths];
            let forecast = if alias_survival {
                survival
            } else {
                &forecast_buf[..curve_depths]
            };
            *dst = WaveLane {
                ceiling: lane_meta.ceiling,
                forecast,
                survival,
                skipped: lane_meta.skipped,
                width_one: lane_meta.width_one,
                speculable: lane_meta.speculable,
            };
        }
        Some(run(&lanes[..live_len]))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_cohort_wave(
        &self,
        live: &[Live],
        now: std::time::Instant,
        pricing: Option<&crate::mtp_serve::crowded::Pricing>,
        context: Option<&ledger_wave::DecisionContext>,
        wide_tightest: Option<&WideTightest>,
        lanes: &[crate::mtp_cohort::round::WaveLane<'_>],
        decide: impl FnOnce(
            &crate::mtp_cohort::round::WaveInput<'_, '_>,
        ) -> Option<crate::mtp_cohort::round::WavePlan>,
    ) -> Option<Option<crate::mtp_cohort::round::WavePlan>> {
        let catalog = self.mtp_catalog.as_ref()?;
        let policy = &self.mtp_policy;
        let costs = &self.measured_round_costs;
        let probe = costs.rounds != 0
            && costs
                .rounds
                .is_multiple_of(crate::mtp_serve::ROUND_COST_PROBE_PERIOD);
        let planning = catalog.planning_graphs();
        let invoke_with_shapes = |scratch: &mut WideShapesScratch| {
            scratch.clear_dirty();
            let shapes_heap: Vec<crate::mtp_cohort::round::WaveShape>;
            // Untraced `Wide` fast path: `full_wave_choice::choose` only considers
            // the tightest legal batch. When every tightest-batch rung is already
            // measured (or on a probe round where seeding is off), we skip all
            // off-batch `RoundCosts` lookups, `seed_unmeasured`, and 10 KiB shape
            // table zeroing. Any cold rung on a non-probe round falls through to
            // the full catalogue build so neighbour seeding sees every donor across
            // all batches identically.
            let fast_len = if let Some(tight) = wide_tightest.filter(|t| !t.overflow) {
                if tight.len == 0 {
                    Some(0)
                } else if tight.max_index < scratch.buf.len() {
                    let clock = costs.fresh_clock(now);
                    let mut cursor = 0usize;
                    let mut any_cold = false;
                    let mut written = 0usize;
                    for &idx in &tight.indices[..tight.len] {
                        let named = &planning[idx];
                        let (samples, median) = costs
                            .fresh_window_and_median_cursor_clock(clock, &named.name, &mut cursor)
                            .unwrap_or((0, None));
                        let measured_us = if samples >= crate::mtp_serve::ROUND_COST_MIN_SAMPLES {
                            median
                        } else {
                            None
                        };
                        if measured_us.is_none() {
                            any_cold = true;
                            if !probe {
                                break;
                            }
                        }
                        scratch.buf[idx] = crate::mtp_cohort::round::WaveShape {
                            batch: named.graph.batch,
                            width: named.graph.width,
                            packed: named.graph.packed,
                            drafts: named.graph.drafts,
                            device_prefix: named.device_prefix,
                            measured_us,
                            samples,
                            seeded_from: None,
                        };
                        scratch.dirty_indices[written] = idx;
                        written += 1;
                    }
                    scratch.dirty_len = written;
                    if !any_cold || probe {
                        Some(tight.max_index + 1)
                    } else {
                        scratch.clear_dirty();
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            let shapes: &[crate::mtp_cohort::round::WaveShape] = if let Some(len) = fast_len {
                &scratch.buf[..len]
            } else if let Some(len) = crate::mtp_cohort::seed::wave_shapes_slice(
                planning
                    .iter()
                    .map(|named| (named.name.as_str(), &named.graph, named.device_prefix)),
                catalog.host_staged_engram(),
                policy,
                catalog.sa_extension_depth(),
                costs,
                now,
                probe,
                &mut *scratch.buf,
            ) {
                scratch.dirty_all = true;
                &scratch.buf[..len]
            } else {
                shapes_heap = crate::mtp_cohort::seed::wave_shapes(
                    planning
                        .iter()
                        .map(|named| (named.name.as_str(), &named.graph, named.device_prefix)),
                    catalog.host_staged_engram(),
                    policy,
                    catalog.sa_extension_depth(),
                    costs,
                    now,
                    probe,
                );
                &shapes_heap
            };
            // Untraced `WaveRoute::Wide` waves omit survival curves when `wide_tightest`
            // reports `!need_survival`; traced ledger waves (`wide_tightest.is_none()`)
            // unconditionally materialize both curves, so this guard cross-checks the
            // untraced omission against the shared production `legal_shape` predicate.
            #[cfg(debug_assertions)]
            if wide_tightest.is_some_and(|t| !t.need_survival) {
                let live_len = live.len();
                let budget = policy.max_verification_tokens;
                let tightest_batch = shapes
                    .iter()
                    .filter(|shape| {
                        crate::mtp_cohort::full_wave_choice::legal_shape(shape, live_len, budget)
                    })
                    .map(|shape| shape.batch)
                    .min();
                debug_assert!(
                    tightest_batch.is_none_or(|b| shapes
                        .iter()
                        .filter(|shape| {
                            crate::mtp_cohort::full_wave_choice::legal_shape(
                                shape, live_len, budget,
                            ) && shape.batch == b
                        })
                        .all(|shape| shape.device_prefix)),
                    "need_survival=false omitted survival curves while an eligible tightest-batch non-device_prefix shape exists (live={live_len}, budget={budget}, tightest_batch={tightest_batch:?})"
                );
            }
            self.finish_cohort_wave(live, now, pricing, context, lanes, shapes, decide)
        };
        WIDE_SHAPES_SCRATCH.with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                invoke_with_shapes(&mut scratch)
            } else {
                let mut fallback = WideShapesScratch::default();
                invoke_with_shapes(&mut fallback)
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_cohort_wave(
        &self,
        live: &[Live],
        now: std::time::Instant,
        pricing: Option<&crate::mtp_serve::crowded::Pricing>,
        context: Option<&ledger_wave::DecisionContext>,
        lanes: &[crate::mtp_cohort::round::WaveLane<'_>],
        shapes: &[crate::mtp_cohort::round::WaveShape],
        decide: impl FnOnce(
            &crate::mtp_cohort::round::WaveInput<'_, '_>,
        ) -> Option<crate::mtp_cohort::round::WavePlan>,
    ) -> Option<Option<crate::mtp_cohort::round::WavePlan>> {
        use crate::mtp_cohort::round::WaveInput;
        let policy = &self.mtp_policy;
        // One whole-wave dense step per lane count. A measured dense arm window
        // is the actual rate and wins; a boot that never ran a dense step at
        // this width (the #823 mask keeps every lane speculative) falls back to
        // the legal cover's seed step time, summed over the launches the boot
        // would stage. The seed is the package's identified receipt table, not
        // an invented fit or a graph-width lookup; an unmeasured packed shape
        // still sorts as an exploration candidate above it.
        let finish_with_dense = |dense_us: &[Option<u64>]| {
            let input = WaveInput {
                pricing,
                lanes,
                shapes,
                dense_us,
                // A measured packed plan may run the
                // low-acceptance lanes dense in the same boundary. The dense group
                // is priced and executed as true dense work; it is never a
                // width-one stand-in.
                allow_dense_complement: true,
                alpha: f64::from(policy.alpha),
                output_token_value: crate::mtp_serve::OUTPUT_TOKEN_VALUE,
                decode_age_price: crate::mtp_serve::DECODE_AGE_PRICE,
                force_after: crate::mtp_cohort::MAX_COHORT_SKIP_ROUNDS,
            };
            // Record the input before the selector reads it: no decision output is
            // part of the replay input, and the crowded tables are derived state.
            if let Some(context) = context {
                ledger_wave::emit_input_raw(|out| {
                    self.write_wave_input_json(out, context, &input, shapes, live, now)
                });
            }
            let decision = decide(&input);
            // The choice is a separate record so a replay never mistakes it for an
            // input, and so a refusal (`groups: null`) is lossless.
            if let Some(context) = context {
                let submitted = decision.is_some();
                ledger_wave::emit_choice_raw(
                    context.role,
                    context.site,
                    context.decision_id,
                    submitted,
                    |out| {
                        ledger_wave::write_choice_json(
                            out,
                            context,
                            decision.as_ref(),
                            |position| {
                                live.get(position)
                                    .map(|lane| (lane.slot, super::cohort_generation(lane)))
                            },
                        )
                    },
                );
            }
            Some(decision)
        };
        if live.len() <= crate::mtp_cohort::INLINE_WAVE_LANES {
            let mut dense = [None; crate::mtp_cohort::INLINE_WAVE_LANES + 1];
            let dense_us = &mut dense[..=live.len()];
            if self.mtp_costs.wide_cohort {
                // F1 has no partial dense complement.
                dense_us[live.len()] = self.dense_step_price_us(live.len());
            } else {
                self.fill_dense_step_prices_us(dense_us);
            }
            finish_with_dense(dense_us)
        } else {
            let live_len = live.len();
            WIDE_DENSE_SCRATCH.with(|cell| {
                if let Ok(mut scratch) = cell.try_borrow_mut() {
                    let dense_us = scratch.prepare(live_len);
                    if self.mtp_costs.wide_cohort {
                        dense_us[live_len] = self.dense_step_price_us(live_len);
                        scratch.dirty_idx = Some(live_len);
                    } else {
                        self.fill_dense_step_prices_us(dense_us);
                        scratch.dirty_all = true;
                    }
                    finish_with_dense(&scratch.buf[..=live_len])
                } else {
                    let mut dense = vec![None; live_len + 1];
                    if self.mtp_costs.wide_cohort {
                        dense[live_len] = self.dense_step_price_us(live_len);
                    } else {
                        self.fill_dense_step_prices_us(&mut dense);
                    }
                    finish_with_dense(&dense)
                }
            })
        }
    }

    /// Stream the exact [`WaveInputRecord`] JSON directly into `out` without
    /// building intermediate `LaneObservation`, `WaveLaneRecord`,
    /// `PrefixEstimateSnapshot`, `BTreeMap<String, ShapeCostSnapshot>`, or
    /// `PricingSnapshot` allocations.
    pub(in crate::serve) fn write_wave_input_json<W: std::io::Write + ?Sized>(
        &self,
        out: &mut W,
        context: &ledger_wave::DecisionContext,
        input: &crate::mtp_cohort::round::WaveInput<'_, '_>,
        shapes: &[crate::mtp_cohort::round::WaveShape],
        live: &[Live],
        now: std::time::Instant,
    ) -> std::io::Result<()> {
        use crate::planner_ledger::json_wire::{
            write_bool, write_i64, write_json_str, write_opt_json_str, write_opt_u64,
            write_opt_usize, write_u32, write_u64, write_usize,
        };
        let policy = &self.mtp_policy;
        let max_width = crate::mtp_cohort::seed::policy_max_width(
            policy,
            self.mtp_catalog
                .as_ref()
                .map_or(0, crate::mtp_serve::SpeculativeCatalog::sa_extension_depth),
        );
        let budget = policy.max_verification_tokens;
        let host_staged_engram = self
            .mtp_catalog
            .as_ref()
            .is_some_and(crate::mtp_serve::SpeculativeCatalog::host_staged_engram);

        out.write_all(b"{\"decision_id\":")?;
        write_u64(out, context.decision_id)?;
        out.write_all(b",\"role\":")?;
        write_json_str(out, context.role.as_str())?;
        out.write_all(b",\"site\":")?;
        write_json_str(out, context.site.as_str())?;
        out.write_all(b",\"route\":")?;
        write_json_str(out, context.route.as_str())?;
        out.write_all(b",\"routing\":{\"live_lanes\":")?;
        write_usize(out, context.routing.live_lanes)?;
        out.write_all(b",\"c4\":")?;
        write_bool(out, context.routing.c4)?;
        out.write_all(b",\"wide\":")?;
        write_bool(out, context.routing.wide)?;
        out.write_all(b",\"priced\":")?;
        write_bool(out, context.routing.priced)?;
        out.write_all(b",\"budget\":")?;
        write_usize(out, context.routing.budget)?;
        out.write_all(b",\"force_after\":")?;
        write_u32(out, context.routing.force_after)?;
        out.write_all(b"},\"lanes\":[")?;
        for (position, lane) in live.iter().enumerate() {
            if position > 0 {
                out.write_all(b",")?;
            }
            let wave_lane = &input.lanes[position];
            let sidecar = lane.mtp.as_ref();
            let corrected = input.pricing.is_some() && wave_lane.speculable;
            let forecast_rounds = sidecar.map_or(0, |s| s.forecast.rounds());
            let survival_rounds = sidecar.map_or(0, |s| s.survival.rounds());
            out.write_all(b"{\"position\":")?;
            write_usize(out, position)?;
            out.write_all(b",\"slot\":")?;
            write_i64(out, lane.slot)?;
            out.write_all(b",\"generation\":")?;
            write_i64(out, super::cohort_generation(lane))?;
            out.write_all(b",\"ceiling\":")?;
            write_usize(out, wave_lane.ceiling)?;
            out.write_all(b",\"skipped\":")?;
            write_u32(out, wave_lane.skipped)?;
            out.write_all(b",\"width_one\":")?;
            write_bool(out, wave_lane.width_one)?;
            out.write_all(b",\"speculable\":")?;
            write_bool(out, wave_lane.speculable)?;
            out.write_all(b",\"generated\":")?;
            write_opt_u64(
                out,
                sidecar.map(|s| u64::try_from(s.lane.generated).unwrap_or(u64::MAX)),
            )?;
            out.write_all(b",\"remaining\":")?;
            write_opt_usize(out, sidecar.map(|s| s.lane.remaining(&s.limits)))?;
            out.write_all(b",\"context_left\":")?;
            write_opt_usize(
                out,
                sidecar.map(|s| s.limits.context_tokens.saturating_sub(s.lane.consumed)),
            )?;
            out.write_all(b",\"width_one_graph\":")?;
            write_bool(
                out,
                sidecar.is_some_and(crate::mtp_serve::ServingLane::width_one_graph),
            )?;
            out.write_all(b",\"host_stop\":")?;
            write_bool(out, sidecar.is_some_and(|s| s.host_stop))?;
            out.write_all(b",\"grammar\":")?;
            write_bool(out, sidecar.is_some_and(|s| s.lane.grammar))?;
            out.write_all(b",\"force_width_one\":")?;
            write_bool(out, sidecar.is_some_and(|s| s.force_width_one))?;
            out.write_all(b",\"forecast_bits\":[")?;
            for (idx, &v) in wave_lane.forecast.iter().enumerate() {
                if idx > 0 {
                    out.write_all(b",")?;
                }
                write_u64(out, v.to_bits())?;
            }
            out.write_all(b"],\"survival_bits\":[")?;
            for (idx, &v) in wave_lane.survival.iter().enumerate() {
                if idx > 0 {
                    out.write_all(b",")?;
                }
                write_u64(out, v.to_bits())?;
            }
            out.write_all(b"],\"forecast_profile\":")?;
            match sidecar {
                Some(s) => s.forecast.write_snapshot_json(out)?,
                None => out.write_all(b"null")?,
            }
            out.write_all(b",\"survival_profile\":")?;
            match sidecar {
                Some(s) => s.survival.write_snapshot_json(out)?,
                None => out.write_all(b"null")?,
            }
            out.write_all(b",\"calibration\":{\"prior_used\":")?;
            write_bool(out, corrected && forecast_rounds == 0)?;
            out.write_all(b",\"forecast_rounds\":")?;
            write_u64(out, forecast_rounds)?;
            out.write_all(b",\"survival_rounds\":")?;
            write_u64(out, survival_rounds)?;
            out.write_all(b",\"corrected\":")?;
            write_bool(out, corrected)?;
            out.write_all(b"}}")?;
        }
        out.write_all(b"],\"shapes\":[")?;
        if let Some(catalog) = self.mtp_catalog.as_ref() {
            for (index, named) in catalog.planning_graphs().iter().enumerate() {
                if index > 0 {
                    out.write_all(b",")?;
                }
                let eligibility = ShapeEligibility::of(
                    &named.graph,
                    named.device_prefix,
                    budget,
                    max_width,
                    host_staged_engram,
                );
                let effective = shapes.get(index);
                out.write_all(b"{\"index\":")?;
                write_usize(out, index)?;
                out.write_all(b",\"launchable\":")?;
                write_bool(out, eligibility.launchable)?;
                out.write_all(b",\"reject_reason\":")?;
                write_opt_json_str(out, eligibility.reject_reason)?;
                out.write_all(b",\"measured_us\":")?;
                write_opt_u64(out, effective.and_then(|s| s.measured_us))?;
                out.write_all(b",\"samples\":")?;
                write_usize(out, effective.map_or(0, |s| s.samples))?;
                out.write_all(b",\"seeded_from\":")?;
                write_opt_usize(out, effective.and_then(|s| s.seeded_from))?;
                out.write_all(b"}")?;
            }
        }
        out.write_all(b"],\"dense\":[")?;
        for lanes_n in 0..=live.len() {
            if lanes_n > 0 {
                out.write_all(b",")?;
            }
            let us = input.dense_us.get(lanes_n).copied().flatten();
            let dense_win = self.mtp_costs.dense.get(lanes_n);
            let window = dense_win.and_then(|w| {
                let (tokens, micros, samples) = w.totals();
                (samples > 0 && micros > 0).then_some(WindowRecord {
                    samples,
                    tokens,
                    micros,
                })
            });
            let measured = dense_win
                .and_then(crate::mtp_serve::RateWindow::rate)
                .is_some_and(|rate| rate > 0.0);
            let source = match (us, measured) {
                (None, _) => DenseSource::None,
                (Some(_), true) => DenseSource::Measured,
                (Some(_), false) => DenseSource::Fallback,
            };
            out.write_all(b"{\"lanes\":")?;
            write_usize(out, lanes_n)?;
            out.write_all(b",\"us\":")?;
            write_opt_u64(out, us)?;
            out.write_all(b",\"source\":")?;
            write_json_str(out, source.as_str())?;
            out.write_all(b",\"window\":")?;
            match window {
                Some(w) => {
                    out.write_all(b"{\"samples\":")?;
                    write_usize(out, w.samples)?;
                    out.write_all(b",\"tokens\":")?;
                    write_u64(out, w.tokens)?;
                    out.write_all(b",\"micros\":")?;
                    write_u64(out, w.micros)?;
                    out.write_all(b"}")?;
                }
                None => out.write_all(b"null")?,
            }
            out.write_all(b"}")?;
        }
        let prior = self.spec_forecast_prior(live.len());
        let prior_source = if live.len() > 1 && !self.mtp_forecast_observed {
            PriorSource::MultiLaneAgentText
        } else {
            PriorSource::Population
        };
        out.write_all(b"],\"policy\":{\"alpha_bits\":")?;
        write_u64(out, f64::from(policy.alpha).to_bits())?;
        out.write_all(b",\"output_token_value_bits\":")?;
        write_u64(out, crate::mtp_serve::OUTPUT_TOKEN_VALUE.to_bits())?;
        out.write_all(b",\"decode_age_price_bits\":")?;
        write_u64(out, crate::mtp_serve::DECODE_AGE_PRICE.to_bits())?;
        out.write_all(b",\"allow_dense_complement\":")?;
        write_bool(out, input.allow_dense_complement)?;
        out.write_all(b",\"max_verification_tokens\":")?;
        write_usize(out, budget)?;
        out.write_all(b",\"max_width\":")?;
        write_usize(out, max_width)?;
        out.write_all(b"},\"calibration\":{\"prior_source\":")?;
        write_json_str(out, prior_source.as_str())?;
        out.write_all(b",\"population_observed\":")?;
        write_bool(out, self.mtp_forecast_observed)?;
        out.write_all(b",\"prior_bits\":[")?;
        for (idx, &value) in prior.iter().enumerate() {
            if idx > 0 {
                out.write_all(b",")?;
            }
            write_u64(out, f64::from(value).to_bits())?;
        }
        out.write_all(b"]},\"costs\":")?;
        self.measured_round_costs.write_snapshot_json_at(now, out)?;
        out.write_all(b",\"pricing\":")?;
        match input.pricing {
            Some(pricing) => pricing.write_snapshot_json(out)?,
            None => out.write_all(b"null")?,
        }
        out.write_all(b"}")
    }

    /// The outcome-free `wave_input` payload of one role.
    #[cfg(test)]
    pub(in crate::serve) fn wave_input_record(
        &self,
        context: &ledger_wave::DecisionContext,
        input: &crate::mtp_cohort::round::WaveInput<'_, '_>,
        shapes: &[crate::mtp_cohort::round::WaveShape],
        live: &[Live],
        now: std::time::Instant,
    ) -> WaveInputRecord {
        let policy = &self.mtp_policy;
        let max_width = crate::mtp_cohort::seed::policy_max_width(
            policy,
            self.mtp_catalog
                .as_ref()
                .map_or(0, crate::mtp_serve::SpeculativeCatalog::sa_extension_depth),
        );
        let budget = policy.max_verification_tokens;
        let host_staged_engram = self
            .mtp_catalog
            .as_ref()
            .is_some_and(crate::mtp_serve::SpeculativeCatalog::host_staged_engram);
        let observations: Vec<LaneObservation> = live
            .iter()
            .enumerate()
            .map(|(position, lane)| {
                let sidecar = lane.mtp.as_ref();
                LaneObservation {
                    position,
                    slot: lane.slot,
                    generation: super::cohort_generation(lane),
                    generated: sidecar
                        .map(|sidecar| u64::try_from(sidecar.lane.generated).unwrap_or(u64::MAX)),
                    remaining: sidecar.map(|sidecar| sidecar.lane.remaining(&sidecar.limits)),
                    context_left: sidecar.map(|sidecar| {
                        sidecar
                            .limits
                            .context_tokens
                            .saturating_sub(sidecar.lane.consumed)
                    }),
                    forecast_rounds: sidecar.map_or(0, |sidecar| sidecar.forecast.rounds()),
                    survival_rounds: sidecar.map_or(0, |sidecar| sidecar.survival.rounds()),
                    width_one_graph: sidecar
                        .is_some_and(crate::mtp_serve::ServingLane::width_one_graph),
                    host_stop: sidecar.is_some_and(|sidecar| sidecar.host_stop),
                    grammar: sidecar.is_some_and(|sidecar| sidecar.lane.grammar),
                    force_width_one: sidecar.is_some_and(|sidecar| sidecar.force_width_one),
                    forecast_profile: sidecar.map(|sidecar| sidecar.forecast.snapshot()),
                    survival_profile: sidecar.map(|sidecar| sidecar.survival.snapshot()),
                }
            })
            .collect();
        let lanes = lane_records(input, observations);
        // The effective wall and sample count are exactly the ones the
        // production shape slice already passed to the selector; do not
        // recompute a median here. The raw ring/age snapshot at the top level
        // lets a replay check how those effective values were derived.
        let shape_records = self.mtp_catalog.as_ref().map_or_else(Vec::new, |catalog| {
            catalog
                .planning_graphs()
                .iter()
                .enumerate()
                .map(|(index, named)| {
                    let eligibility = ShapeEligibility::of(
                        &named.graph,
                        named.device_prefix,
                        budget,
                        max_width,
                        host_staged_engram,
                    );
                    let effective = shapes.get(index);
                    WaveShapeRecord {
                        index,
                        launchable: eligibility.launchable,
                        reject_reason: eligibility.reject_reason.map(|reason| reason.to_string()),
                        measured_us: effective.and_then(|shape| shape.measured_us),
                        samples: effective.map_or(0, |shape| shape.samples),
                        seeded_from: effective.and_then(|shape| shape.seeded_from),
                    }
                })
                .collect()
        });
        let dense = (0..=live.len())
            .map(|lanes| {
                let us = input.dense_us.get(lanes).copied().flatten();
                let window = self.mtp_costs.dense.get(lanes).and_then(|window| {
                    let (tokens, micros, samples) = window.totals();
                    (samples > 0 && micros > 0).then_some(WindowRecord {
                        samples,
                        tokens,
                        micros,
                    })
                });
                let measured = self
                    .mtp_costs
                    .dense
                    .get(lanes)
                    .and_then(crate::mtp_serve::RateWindow::rate)
                    .is_some_and(|rate| rate > 0.0);
                let source = match (us, measured) {
                    (None, _) => DenseSource::None,
                    (Some(_), true) => DenseSource::Measured,
                    (Some(_), false) => DenseSource::Fallback,
                };
                DenseRecord {
                    lanes,
                    us,
                    source,
                    window,
                }
            })
            .collect();
        let prior = self.spec_forecast_prior(live.len());
        let prior_source = if live.len() > 1 && !self.mtp_forecast_observed {
            PriorSource::MultiLaneAgentText
        } else {
            PriorSource::Population
        };
        WaveInputRecord {
            decision_id: context.decision_id,
            role: context.role,
            site: context.site,
            route: context.route,
            routing: context.routing,
            lanes,
            shapes: shape_records,
            dense,
            policy: WavePolicyRecord {
                alpha_bits: f64::from(policy.alpha).to_bits(),
                output_token_value_bits: crate::mtp_serve::OUTPUT_TOKEN_VALUE.to_bits(),
                decode_age_price_bits: crate::mtp_serve::DECODE_AGE_PRICE.to_bits(),
                allow_dense_complement: input.allow_dense_complement,
                max_verification_tokens: budget,
                max_width,
            },
            calibration: calibration(prior_source, self.mtp_forecast_observed, prior),
            costs: self.measured_round_costs.snapshot_at(now),
            pricing: input.pricing.map(|pricing| pricing.snapshot()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mtp_serve::crowded::{Feedback, Pricing, RoundCalibration};
    use crate::mtp_serve::{NamedSpecGraph, RoundKind, VerificationPolicy, ROUND_COST_MIN_SAMPLES};
    use crate::serve::tests::{mtp_advanced_live, mtp_seam_catalog, replay_serving};
    use std::time::Instant;

    fn wide_serving_and_lanes(
        live_count: usize,
        width: usize,
        device_prefix: bool,
        with_pricing: bool,
        mixed_states: bool,
        now: Instant,
    ) -> (Serving, Vec<Live>) {
        let mut catalog = mtp_seam_catalog();
        let template = catalog.graphs[0].clone();
        let drafts = width - 1;
        let rung_packeds = [
            live_count + live_count / 2,
            live_count * 2,
            live_count * 3,
            live_count * 4,
            live_count * width,
        ];
        catalog.graphs = rung_packeds
            .into_iter()
            .map(|packed| {
                let name =
                    format!("packed-speculative{live_count}x{width}-drafts{drafts}-tokens{packed}");
                NamedSpecGraph {
                    graph: ember_core::mtp::SpecGraph {
                        batch: live_count,
                        width,
                        packed,
                        drafts,
                    },
                    name,
                    device_prefix,
                    ..template.clone()
                }
            })
            .collect();
        let mut serving = replay_serving(false, &[], false);
        serving.mtp = true;
        serving.mtp_costs.wide_cohort = true;
        serving.mtp_policy = VerificationPolicy {
            adaptive: true,
            alpha: 0.6,
            draft_tokens: drafts,
            max_verification_tokens: 0,
        };
        for (idx, named) in catalog.graphs.iter().enumerate() {
            let us = 5_000 + (named.graph.packed as u64) * 35 + (idx as u64) * 17;
            for _ in 0..ROUND_COST_MIN_SAMPLES {
                serving
                    .measured_round_costs
                    .observe_at(now, &named.name, us, 4, RoundKind::Steady);
            }
        }
        serving.mtp_costs.dense.push_at(
            live_count,
            crate::mtp_serve::CohortSample::new(
                live_count,
                live_count,
                10_000 + (live_count as u64) * 120,
            ),
        );
        serving.mtp_catalog = Some(catalog);

        let mut lives = Vec::with_capacity(live_count);
        for slot in 0..live_count {
            let ceiling = 2 + (slot % (width - 1)).max(1);
            let mut lane = mtp_advanced_live(32, 7, ceiling + 4, &[]).0;
            lane.slot = slot as i64;
            if let Some(sidecar) = lane.mtp.as_mut() {
                sidecar.lane.generation = (slot as i64) + 1;
                if !mixed_states || slot % 5 != 0 {
                    let base =
                        0.35 + 0.55 * ((slot * 17 + 3) % live_count) as f32 / live_count as f32;
                    let conf: Vec<f32> = (0..drafts)
                        .map(|d| (base * 0.88f32.powi(d as i32)).clamp(0.05, 0.99))
                        .collect();
                    sidecar.forecast.observe_confidence(&conf, width, 0);
                }
                if !mixed_states || slot % 3 != 1 {
                    let surv: Vec<f32> = (0..drafts)
                        .map(|d| (0.82f32.powi(d as i32 + 1)).clamp(0.05, 0.99))
                        .collect();
                    sidecar.survival.observe_confidence(&surv, width, 0);
                }
            }
            if mixed_states && (slot == live_count - 1 || slot % 19 == 7) {
                lane.mtp = None;
            }
            lives.push(lane);
        }

        if with_pricing {
            let mut pricing = Pricing::default();
            for round in 0..8u32 {
                let mut cal = RoundCalibration::default();
                for lane in &lives {
                    let Some(sidecar) = lane.mtp.as_ref() else {
                        continue;
                    };
                    if (lane.slot as usize).is_multiple_of(2) {
                        let conf: Vec<f32> = (0..drafts).map(|_| 0.85).collect();
                        pricing.observe(
                            &mut cal,
                            lane.slot as usize,
                            sidecar.lane.generation,
                            &sidecar.forecast,
                            Feedback {
                                confidence: &conf,
                                survival: None,
                                observed: drafts,
                                accepted: (round as usize + lane.slot as usize) % width,
                                generated_before: round * 2,
                            },
                        );
                    }
                }
                pricing.finish(cal);
            }
            serving.crowded_pricing = Some(Box::new(pricing));
        }

        (serving, lives)
    }

    fn legacy_build_curves(
        serving: &Serving,
        live: &[Live],
        curve_depths: usize,
        pricing: Option<&Pricing>,
        mut counts: Option<&mut FactorCounts>,
    ) -> Vec<(Vec<f64>, Vec<f64>)> {
        let curve = |p: &crate::mtp_serve::AcceptanceProfile| -> Vec<f64> {
            let mut values = p.curve_iter();
            (0..curve_depths)
                .map(|_| values.next().unwrap_or(0.0))
                .collect()
        };
        live.iter()
            .map(|lane| {
                let Some(sidecar) = &lane.mtp else {
                    return (vec![0.0; curve_depths], vec![0.0; curve_depths]);
                };
                let survival = curve(&sidecar.survival);
                let forecast = if let Some(pricing) = pricing {
                    let prior = serving.spec_forecast_prior(live.len());
                    pricing.correct(
                        lane.slot as usize,
                        sidecar.lane.generation,
                        curve_depths,
                        counts.as_deref_mut(),
                        |depth| {
                            if sidecar.forecast.rounds() == 0 {
                                f64::from(prior.get(depth).copied().unwrap_or(0.))
                            } else {
                                sidecar.forecast.mean_at(depth)
                            }
                        },
                    )
                } else if sidecar.survival.rounds() > 0 && sidecar.forecast.rounds() == 0 {
                    survival.clone()
                } else {
                    curve(&sidecar.forecast)
                };
                (forecast, survival)
            })
            .collect()
    }

    #[test]
    fn wide_wave_input_matches_legacy_reference_bit_for_bit_across_c128_to_c512() {
        // Isolate 512-lane loopback fixture sockets from parallel tests under `ulimit -n 1024`.
        if !crate::serve::tests::run_isolated_test() {
            return;
        }
        let now = Instant::now();
        for &(live_count, width, device_prefix, with_pricing) in &[
            (4usize, 8usize, true, true),
            (4, 8, false, false),
            (32, 16, true, true),
            (32, 16, false, false),
            (64, 8, true, true),
            (64, 8, false, false),
            (128, 8, true, true),
            (128, 8, true, false),
            (128, 8, false, true),
            (256, 8, true, true),
            (256, 16, false, true),
            (512, 8, true, true),
            (512, 8, false, false),
        ] {
            let (serving, lives) =
                wide_serving_and_lanes(live_count, width, device_prefix, with_pricing, true, now);
            let pricing = serving.crowded_pricing.as_deref();
            let curve_depths = serving
                .mtp_catalog
                .as_ref()
                .unwrap()
                .max_drafts()
                .clamp(7, crate::mtp_cohort::round::MAX_DEPTHS);
            if width > INLINE_CURVE_DEPTHS + 1 {
                assert!(
                    curve_depths > INLINE_CURVE_DEPTHS,
                    "expected curve_depths ({curve_depths}) > INLINE_CURVE_DEPTHS ({INLINE_CURVE_DEPTHS}) for width={width}"
                );
            }
            let mut ref_counts = FactorCounts::default();
            let expected_curves = legacy_build_curves(
                &serving,
                &lives,
                curve_depths,
                pricing,
                Some(&mut ref_counts),
            );
            let mut got_counts = FactorCounts::default();
            let route = ledger_wave::WaveRoute::Wide;
            let got = serving
                .with_cohort_wave(
                    &lives,
                    now,
                    pricing,
                    Some(&mut got_counts),
                    None,
                    route,
                    |input| {
                        assert_eq!(input.lanes.len(), live_count);
                        assert_eq!(input.dense_us.len(), live_count + 1);
                        assert_eq!(
                            input.dense_us[live_count],
                            serving.dense_step_price_us(live_count)
                        );
                        assert!(input.dense_us[..live_count].iter().all(Option::is_none));
                        for (pos, lane) in input.lanes.iter().enumerate() {
                            let got_f: Vec<u64> = lane.forecast.iter().map(|v| v.to_bits()).collect();
                            let exp_f: Vec<u64> =
                                expected_curves[pos].0.iter().map(|v| v.to_bits()).collect();
                            assert_eq!(
                                got_f, exp_f,
                                "forecast bits mismatch live={live_count} w={width} dev={device_prefix} priced={with_pricing} pos={pos}"
                            );
                            if !device_prefix {
                                let got_s: Vec<u64> =
                                    lane.survival.iter().map(|v| v.to_bits()).collect();
                                let exp_s: Vec<u64> =
                                    expected_curves[pos].1.iter().map(|v| v.to_bits()).collect();
                                assert_eq!(
                                    got_s, exp_s,
                                    "survival bits mismatch live={live_count} w={width} dev={device_prefix} priced={with_pricing} pos={pos}"
                                );
                            }
                        }
                        ledger_wave::decide(route, input, 0)
                    },
                )
                .expect("catalog present");
            assert_eq!(
                got_counts, ref_counts,
                "factor counts mismatch live={live_count} w={width} dev={device_prefix} priced={with_pricing}"
            );
            // Mixed states intentionally contain `lane.mtp = None`, so full-wave
            // refuses; drop its sockets before creating the clean 512-lane wave
            // so open descriptors stay well below `ulimit -n 1024`.
            assert!(got.is_none());
            drop((serving, lives));

            let (clean_serving, clean_lives) =
                wide_serving_and_lanes(live_count, width, device_prefix, with_pricing, false, now);
            let clean_pricing = clean_serving.crowded_pricing.as_deref();
            let clean_curves = legacy_build_curves(
                &clean_serving,
                &clean_lives,
                curve_depths,
                clean_pricing,
                None,
            );
            let clean_plan = clean_serving
                .with_cohort_wave(
                    &clean_lives,
                    now,
                    clean_pricing,
                    None,
                    None,
                    route,
                    |input| {
                        for (pos, lane) in input.lanes.iter().enumerate() {
                            let got_f: Vec<u64> =
                                lane.forecast.iter().map(|v| v.to_bits()).collect();
                            let exp_f: Vec<u64> =
                                clean_curves[pos].0.iter().map(|v| v.to_bits()).collect();
                            assert_eq!(
                                got_f, exp_f,
                                "clean forecast mismatch live={live_count} pos={pos}"
                            );
                        }
                        ledger_wave::decide(route, input, 0)
                    },
                )
                .flatten()
                .expect("all-speculable wide plan");
            assert_eq!(clean_plan.groups.len(), 1);
            assert_eq!(clean_plan.groups[0].lengths.len(), live_count);
        }
    }

    #[test]
    fn wide_wave_input_steady_state_reuses_flat_scratch_and_skips_survival() {
        // Isolate 512-lane loopback fixture sockets from parallel tests under `ulimit -n 1024`.
        if !crate::serve::tests::run_isolated_test() {
            return;
        }
        let now = Instant::now();
        for live_count in [128usize, 256, 512] {
            let (serving, lives) = wide_serving_and_lanes(live_count, 8, true, true, false, now);
            let pricing = serving.crowded_pricing.as_deref();
            let route = ledger_wave::WaveRoute::Wide;
            // Clear thread-local scratch so survival starts empty for this width.
            WIDE_WAVE_INPUT_SCRATCH.with(|cell| {
                let mut s = cell.borrow_mut();
                s.forecast.clear();
                s.survival.clear();
                s.alias_survival.clear();
            });
            let warmup = serving
                .with_cohort_wave(&lives, now, pricing, None, None, route, |input| {
                    ledger_wave::decide(route, input, 0)
                })
                .flatten()
                .expect("warmup wide plan");
            assert_eq!(warmup.groups.len(), 1);
            assert_eq!(warmup.groups[0].lengths.len(), live_count);

            let (f_ptr_before, f_cap_before, s_len_before) = WIDE_WAVE_INPUT_SCRATCH.with(|cell| {
                let s = cell.borrow();
                (s.forecast.as_ptr(), s.forecast.capacity(), s.survival.len())
            });
            let (d_ptr_before, d_cap_before) = WIDE_DENSE_SCRATCH.with(|cell| {
                let s = cell.borrow();
                (s.buf.as_ptr(), s.buf.capacity())
            });
            assert_eq!(
                s_len_before, 0,
                "device_prefix wide wave must not populate survival scratch at live={live_count}"
            );

            for _ in 0..8 {
                let plan = serving
                    .with_cohort_wave(&lives, now, pricing, None, None, route, |input| {
                        ledger_wave::decide(route, input, 0)
                    })
                    .flatten()
                    .expect("steady wide plan");
                assert_eq!(plan.groups[0].shape, warmup.groups[0].shape);
                assert_eq!(plan.groups[0].lengths, warmup.groups[0].lengths);
            }

            let (f_ptr_after, f_cap_after, s_len_after) = WIDE_WAVE_INPUT_SCRATCH.with(|cell| {
                let s = cell.borrow();
                (s.forecast.as_ptr(), s.forecast.capacity(), s.survival.len())
            });
            let (d_ptr_after, d_cap_after) = WIDE_DENSE_SCRATCH.with(|cell| {
                let s = cell.borrow();
                (s.buf.as_ptr(), s.buf.capacity())
            });
            assert_eq!(
                f_ptr_before, f_ptr_after,
                "forecast scratch reallocated at live={live_count}"
            );
            assert_eq!(
                f_cap_before, f_cap_after,
                "forecast capacity changed at live={live_count}"
            );
            assert_eq!(
                s_len_after, 0,
                "survival scratch unexpectedly populated at live={live_count}"
            );
            assert_eq!(
                d_ptr_before, d_ptr_after,
                "dense scratch reallocated at live={live_count}"
            );
            assert_eq!(
                d_cap_before, d_cap_after,
                "dense capacity changed at live={live_count}"
            );
        }
    }

    #[test]
    fn wide_wave_input_untraced_fail_fast_and_shapes_scratch_parity() {
        if !crate::serve::tests::run_isolated_test() {
            return;
        }
        let now = Instant::now();
        let route = ledger_wave::WaveRoute::Wide;

        // 1. Mixed wave (one dense-only lane) and width_one_graph (grammar-pinned)
        // wave must both fail fast to `Some(None)` on untraced `Wide`, matching
        // traced/counts path (`Some(&mut counts)`).
        for live_count in [64usize, 128] {
            let (serving, lives) = wide_serving_and_lanes(live_count, 8, true, true, true, now);
            let pricing = serving.crowded_pricing.as_deref();
            let mut counts = FactorCounts::default();
            let traced = serving
                .with_cohort_wave(
                    &lives,
                    now,
                    pricing,
                    Some(&mut counts),
                    None,
                    route,
                    |input| ledger_wave::decide(route, input, 0),
                )
                .expect("catalog present");
            let mut decide_called = false;
            let fast = serving
                .with_cohort_wave(&lives, now, pricing, None, None, route, |input| {
                    decide_called = true;
                    ledger_wave::decide(route, input, 0)
                })
                .expect("catalog present");
            assert!(traced.is_none());
            assert!(fast.is_none());
            assert!(
                !decide_called,
                "untraced mixed Wide wave should short-circuit before building curves"
            );
            drop((serving, lives));

            // Grammar-pinned lane (`width_one_graph == true`).
            let (serving, mut lives) =
                wide_serving_and_lanes(live_count, 8, true, true, false, now);
            lives[live_count / 2].mtp.as_mut().unwrap().lane.grammar = true;
            let pricing = serving.crowded_pricing.as_deref();
            let mut counts = FactorCounts::default();
            let traced = serving
                .with_cohort_wave(
                    &lives,
                    now,
                    pricing,
                    Some(&mut counts),
                    None,
                    route,
                    |input| ledger_wave::decide(route, input, 0),
                )
                .expect("catalog present");
            let mut decide_called = false;
            let fast = serving
                .with_cohort_wave(&lives, now, pricing, None, None, route, |input| {
                    decide_called = true;
                    ledger_wave::decide(route, input, 0)
                })
                .expect("catalog present");
            assert!(traced.is_none());
            assert!(fast.is_none());
            assert!(
                !decide_called,
                "untraced grammar-pinned Wide wave should short-circuit before building curves"
            );
            drop((serving, lives));
        }

        // 2. No legal packed shape (tiny budget) must STILL fall back to the
        // dense plan rather than failing fast to `None`.
        let (mut serving, lives) = wide_serving_and_lanes(64, 8, true, true, false, now);
        serving.mtp_policy.max_verification_tokens = 16;
        let pricing = serving.crowded_pricing.as_deref();
        let dense_fallback = serving
            .with_cohort_wave(&lives, now, pricing, None, None, route, |input| {
                ledger_wave::decide(route, input, serving.mtp_policy.max_verification_tokens)
            })
            .flatten()
            .expect("tiny-budget Wide wave must still return dense fallback plan");
        assert_eq!(dense_fallback.groups.len(), 1);
        assert_eq!(
            dense_fallback.groups[0].kind,
            crate::mtp_cohort::round::GroupKind::Dense
        );
        drop((serving, lives));

        // 3. `WideShapesScratch` cold -> warm -> different-catalogue transitions
        // must never leak stale `WaveShape` entries across rounds.
        let (mut cold_serving, cold_lives) = wide_serving_and_lanes(64, 8, true, true, false, now);
        // Clear measurements on one rung so `run_cohort_wave` falls through to
        // `wave_shapes_slice` (`dirty_all = true`), then run a warm wave on the
        // `fast_len` path (`dirty_indices`) and confirm identical decisions.
        cold_serving.measured_round_costs = Default::default();
        let cold_plan = cold_serving
            .priced_cohort_plan(&cold_lives, now)
            .expect("cold priced_cohort_plan");
        assert!(cold_plan.matches(&cold_lives));
        drop((cold_serving, cold_lives));

        let (warm_serving, warm_lives) = wide_serving_and_lanes(64, 8, true, true, false, now);
        let warm_plan = warm_serving
            .priced_cohort_plan(&warm_lives, now)
            .expect("warm priced_cohort_plan");
        assert!(warm_plan.matches(&warm_lives));
        // Second call hits clean `WideShapesScratch` after `dirty_indices` clear.
        let warm_plan2 = warm_serving
            .priced_cohort_plan(&warm_lives, now)
            .expect("warm priced_cohort_plan 2");
        assert_eq!(warm_plan.groups.len(), warm_plan2.groups.len());
        assert_eq!(
            warm_plan.groups[0].spec.as_ref().map(|s| &s.named.name),
            warm_plan2.groups[0].spec.as_ref().map(|s| &s.named.name)
        );
    }

    #[test]
    #[ignore = "CPU A/B microbenchmark for C64-C2048 wide cohort wave input + full_wave_choice"]
    fn bench_wide_wave_input_and_choice_c64_to_c2048() {
        let now = Instant::now();
        let route = ledger_wave::WaveRoute::Wide;
        for live_count in [64usize, 128, 256, 512] {
            let (serving, lives) = wide_serving_and_lanes(live_count, 8, true, true, false, now);
            let pricing = serving.crowded_pricing.as_deref();
            for _ in 0..64 {
                std::hint::black_box(serving.with_cohort_wave(
                    &lives,
                    now,
                    pricing,
                    None,
                    None,
                    route,
                    |input| ledger_wave::decide(route, input, 0),
                ));
            }
            let iters = match live_count {
                64 => 10_000u32,
                128 => 5_000,
                256 => 2_500,
                _ => 1_500,
            };
            let t0 = Instant::now();
            let mut shape_sum = 0usize;
            for _ in 0..iters {
                let plan = serving
                    .with_cohort_wave(&lives, now, pricing, None, None, route, |input| {
                        ledger_wave::decide(route, input, 0)
                    })
                    .flatten()
                    .unwrap();
                shape_sum += plan.groups[0].shape.unwrap_or(0);
                std::hint::black_box(plan);
            }
            let ns = t0.elapsed().as_secs_f64() * 1e9 / f64::from(iters);
            eprintln!(
                "wide_wave_end_to_end live={live_count} ns={ns:.1} iters={iters} sink={shape_sum}"
            );
            drop((serving, lives));

            // Also benchmark mixed-wave fail-fast (e.g. one grammar/dense lane at C64..C512).
            let (mixed_serving, mixed_lives) =
                wide_serving_and_lanes(live_count, 8, true, true, true, now);
            let mixed_pricing = mixed_serving.crowded_pricing.as_deref();
            for _ in 0..64 {
                std::hint::black_box(mixed_serving.with_cohort_wave(
                    &mixed_lives,
                    now,
                    mixed_pricing,
                    None,
                    None,
                    route,
                    |input| ledger_wave::decide(route, input, 0),
                ));
            }
            let mixed_iters = iters * 10;
            let t1 = Instant::now();
            let mut none_count = 0usize;
            for _ in 0..mixed_iters {
                let plan = mixed_serving
                    .with_cohort_wave(
                        &mixed_lives,
                        now,
                        mixed_pricing,
                        None,
                        None,
                        route,
                        |input| ledger_wave::decide(route, input, 0),
                    )
                    .flatten();
                none_count += usize::from(plan.is_none());
            }
            let mixed_ns = t1.elapsed().as_secs_f64() * 1e9 / f64::from(mixed_iters);
            eprintln!(
                "wide_wave_mixed_fail_fast live={live_count} ns={mixed_ns:.1} iters={mixed_iters} none={none_count}"
            );
        }
    }
}
