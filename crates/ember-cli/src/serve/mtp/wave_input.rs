use super::{
    cohort_lane_ceiling, cohort_lanes, CohortGroup, CohortKind, CohortPlan, Live, PricingTrace,
    RoundPlan, Serving,
};
use crate::mtp_serve::crowded::FactorCounts;
use crate::planner_ledger::wave::{
    self as ledger_wave, calibration, lane_records, DenseRecord, DenseSource, LaneObservation,
    PriorSource, ShapeEligibility, WaveInputRecord, WavePolicyRecord, WaveShapeRecord,
    WindowRecord,
};

const INLINE_CURVE_DEPTHS: usize = 7;

fn fill_acceptance_curve(profile: &crate::mtp_serve::AcceptanceProfile, dst: &mut [f64]) {
    let mut values = profile.curve_iter();
    for slot in dst {
        *slot = values.next().unwrap_or(0.0);
    }
}

impl Serving {
    /// The leader-priced plan, or `None` when the wide family has no legal
    /// decision for this population.
    ///
    /// Eligible C4 uses the wide family's measured rungs under device-prefix
    /// pricing.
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
                |input| {
                    let plan = ledger_wave::decide(route, input, budget);
                    // Log each exercised seed once on the primary, never the shadow.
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
        let lanes = cohort_lanes(live);
        let mut groups = Vec::with_capacity(wave.groups.len());
        let all_mask = if live.len() >= 64 {
            u64::MAX
        } else {
            (1u64 << live.len()) - 1
        };
        let mut seen_mask = 0u64;
        for group in &wave.groups {
            let masked = group.mask & all_mask;
            if masked == 0 || (masked & seen_mask) != 0 {
                debug_assert!(false, "plan_round emitted a non-partition mask");
                return None;
            }
            seen_mask |= masked;
            let mut positions = Vec::with_capacity(masked.count_ones() as usize);
            let mut rem = masked;
            while rem != 0 {
                let position = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                positions.push(position);
            }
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
                    let mut lengths = Vec::with_capacity(positions.len());
                    let mut submitted = Vec::with_capacity(positions.len());
                    let mut total_rows = 0usize;
                    for (row, &position) in positions.iter().enumerate() {
                        let length = group.lengths.get(position).copied().unwrap_or(0);
                        if length == 0 {
                            debug_assert!(false, "a masked lane has no staged length");
                            return None;
                        }
                        lengths.push(Some(length));
                        submitted.push(row);
                        total_rows = total_rows.checked_add(length)?;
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
        if groups.is_empty() || live.len() > 64 || seen_mask != all_mask {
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
        if !plan.matches(live) {
            debug_assert!(false, "plan_round emitted a plan the executor refuses");
            return None;
        }
        Some(plan)
    }

    /// Print one `[mtp] seed` line per priced group whose wall came from a
    /// measured neighbour. The round trace records the plan, and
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

    /// Build the pure planner's `WaveInput` for one leader decision and run
    /// `decide` inside its borrow. Two inline curves per lane, no heap
    /// allocation per request per round for `W <= 8`; shapes stay in catalogue
    /// order so a profile's resolved graph indices and `Group::shape` mean the
    /// same slice.
    fn with_cohort_wave(
        &self,
        live: &[Live],
        now: std::time::Instant,
        pricing: Option<&crate::mtp_serve::crowded::Pricing>,
        mut counts: Option<&mut FactorCounts>,
        context: Option<&ledger_wave::DecisionContext>,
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
        // Curves are sized to the catalogue's widest draft horizon (at least 7
        // for `W <= 8` ledger compatibility). Uncorrected pricing can use
        // verified survival while a forecast is cold. Calibration is against
        // confidence, not that survival proxy.
        let curve_depths = catalog
            .max_drafts()
            .clamp(7, crate::mtp_cohort::round::MAX_DEPTHS);
        if curve_depths <= INLINE_CURVE_DEPTHS && live.len() <= 8 {
            return self.with_inline_lanes::<8, _>(live, curve_depths, pricing, counts, |lanes| {
                self.run_cohort_wave(live, now, pricing, context, lanes, decide)
            });
        }
        if curve_depths <= INLINE_CURVE_DEPTHS && live.len() <= 16 {
            return self.with_inline_lanes::<16, _>(live, curve_depths, pricing, counts, |lanes| {
                self.run_cohort_wave(live, now, pricing, context, lanes, decide)
            });
        }
        if curve_depths <= INLINE_CURVE_DEPTHS && live.len() <= 32 {
            return self.with_inline_lanes::<32, _>(live, curve_depths, pricing, counts, |lanes| {
                self.run_cohort_wave(live, now, pricing, context, lanes, decide)
            });
        }
        if curve_depths <= INLINE_CURVE_DEPTHS && live.len() <= 64 {
            return self.with_inline_lanes::<64, _>(live, curve_depths, pricing, counts, |lanes| {
                self.run_cohort_wave(live, now, pricing, context, lanes, decide)
            });
        }
        let curve = |p: &crate::mtp_serve::AcceptanceProfile| -> Vec<f64> {
            let mut values = p.curve_iter();
            (0..curve_depths)
                .map(|_| values.next().unwrap_or(0.0))
                .collect()
        };
        let curves: Vec<(Vec<f64>, Vec<f64>)> = live
            .iter()
            .map(|lane| {
                let Some(sidecar) = &lane.mtp else {
                    return (vec![0.0; curve_depths], vec![0.0; curve_depths]);
                };
                let survival = curve(&sidecar.survival);
                let forecast = if let Some(pricing) = pricing {
                    let prior = self.spec_forecast_prior(live.len());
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
            .collect();
        let lanes: Vec<WaveLane<'_>> = live
            .iter()
            .enumerate()
            .map(|(position, lane)| WaveLane {
                ceiling: cohort_lane_ceiling(lane, policy),
                forecast: &curves[position].0,
                survival: &curves[position].1,
                skipped: lane.mtp.as_ref().map_or(0, |sidecar| sidecar.skipped),
                // Host-stop lanes speculate at full width in packed groups;
                // only a graph pin (grammar, retry, or forced width-one) keeps
                // a lane out.
                width_one: lane
                    .mtp
                    .as_ref()
                    .is_some_and(crate::mtp_serve::ServingLane::width_one_graph),
                speculable: lane.mtp.is_some(),
            })
            .collect();
        self.run_cohort_wave(live, now, pricing, context, &lanes, decide)
    }

    /// Populate per-lane forecast/survival curves on the stack for `W <= 8`
    /// (`curve_depths <= 7`) and invoke `run` on `&lanes[..live.len()]`.
    fn with_inline_lanes<const N: usize, R>(
        &self,
        live: &[Live],
        curve_depths: usize,
        pricing: Option<&crate::mtp_serve::crowded::Pricing>,
        mut counts: Option<&mut FactorCounts>,
        run: impl FnOnce(&[crate::mtp_cohort::round::WaveLane<'_>]) -> R,
    ) -> R {
        use crate::mtp_cohort::round::WaveLane;
        let policy = &self.mtp_policy;
        let mut buf = [[[0.0f64; INLINE_CURVE_DEPTHS]; 2]; N];
        let prior = pricing.map(|_| self.spec_forecast_prior(live.len()));
        for (lane, [forecast_buf, survival_buf]) in live.iter().zip(buf.iter_mut()) {
            let Some(sidecar) = &lane.mtp else {
                continue;
            };
            fill_acceptance_curve(&sidecar.survival, &mut survival_buf[..curve_depths]);
            if let Some(pricing) = pricing {
                let prior = prior.unwrap_or(&[]);
                pricing.correct_into(
                    lane.slot as usize,
                    sidecar.lane.generation,
                    &mut forecast_buf[..curve_depths],
                    counts.as_deref_mut(),
                    |depth| {
                        if sidecar.forecast.rounds() == 0 {
                            f64::from(prior.get(depth).copied().unwrap_or(0.))
                        } else {
                            sidecar.forecast.mean_at(depth)
                        }
                    },
                );
            } else if sidecar.survival.rounds() > 0 && sidecar.forecast.rounds() == 0 {
                forecast_buf[..curve_depths].copy_from_slice(&survival_buf[..curve_depths]);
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
        for ((lane, [forecast_buf, survival_buf]), dst) in
            live.iter().zip(buf.iter()).zip(lanes.iter_mut())
        {
            *dst = WaveLane {
                ceiling: cohort_lane_ceiling(lane, policy),
                forecast: &forecast_buf[..curve_depths],
                survival: &survival_buf[..curve_depths],
                skipped: lane.mtp.as_ref().map_or(0, |sidecar| sidecar.skipped),
                // Host-stop lanes speculate at full width in packed groups;
                // only a graph pin (grammar, retry, or forced width-one) keeps
                // a lane out.
                width_one: lane
                    .mtp
                    .as_ref()
                    .is_some_and(crate::mtp_serve::ServingLane::width_one_graph),
                speculable: lane.mtp.is_some(),
            };
        }
        run(&lanes[..live.len()])
    }

    fn run_cohort_wave(
        &self,
        live: &[Live],
        now: std::time::Instant,
        pricing: Option<&crate::mtp_serve::crowded::Pricing>,
        context: Option<&ledger_wave::DecisionContext>,
        lanes: &[crate::mtp_cohort::round::WaveLane<'_>],
        decide: impl FnOnce(
            &crate::mtp_cohort::round::WaveInput<'_, '_>,
        ) -> Option<crate::mtp_cohort::round::WavePlan>,
    ) -> Option<Option<crate::mtp_cohort::round::WavePlan>> {
        use crate::mtp_cohort::round::WaveInput;
        let catalog = self.mtp_catalog.as_ref()?;
        let policy = &self.mtp_policy;
        // The leader prices from its live table; only its report carries the
        // decision, so no follower re-reads a TTL or re-ranks the selected
        // graph. A shape the policy cannot launch (a verification width past
        // the requested drafts, a packed extent past the budget, a host-staged
        // Engram wave's device-owned draft rows) is not a candidate. One entry
        // per captured graph, in catalogue order: `Group::shape` indexes the
        // leader's catalogue when the plan is translated, so the entries a
        // policy filter rejects stay in the list as zero-row placeholders.
        // Filtering the list would shift every later shape and launch a graph
        // the planner never priced.
        let costs = &self.measured_round_costs;
        // The one-lane chooser's cadence (`mtp_serve/spec.rs::plan_one_lane`):
        // one round in `ROUND_COST_PROBE_PERIOD` is the exploration probe. On
        // that round a cold rung keeps no seeded price, so the planner's
        // least-sampled-first rule measures one; on every other round the cold
        // rung competes on its nearest measured neighbour's wall.
        let probe = costs.rounds != 0
            && costs
                .rounds
                .is_multiple_of(crate::mtp_serve::ROUND_COST_PROBE_PERIOD);
        let mut shapes_stack =
            [crate::mtp_cohort::seed::EMPTY_WAVE_SHAPE; crate::mtp_cohort::seed::INLINE_SHAPES];
        let shapes_heap: Vec<crate::mtp_cohort::round::WaveShape>;
        let shapes: &[crate::mtp_cohort::round::WaveShape] = if let Some(len) =
            crate::mtp_cohort::seed::wave_shapes_slice(
                catalog
                    .planning_graphs()
                    .iter()
                    .map(|named| (named.name.as_str(), &named.graph, named.device_prefix)),
                catalog.host_staged_engram(),
                policy,
                costs,
                now,
                probe,
                &mut shapes_stack,
            ) {
            &shapes_stack[..len]
        } else {
            shapes_heap = crate::mtp_cohort::seed::wave_shapes(
                catalog
                    .planning_graphs()
                    .iter()
                    .map(|named| (named.name.as_str(), &named.graph, named.device_prefix)),
                catalog.host_staged_engram(),
                policy,
                costs,
                now,
                probe,
            );
            &shapes_heap
        };
        // One whole-wave dense step per lane count. A measured dense arm window
        // is the actual rate and wins; a boot that never ran a dense step at
        // this width falls back to
        // the legal cover's seed step time, summed over the launches the boot
        // would stage. The seed is the measurements for this package, not
        // an invented fit or a graph-width lookup; an unmeasured packed shape
        // still sorts as an exploration candidate above it.
        let mut dense = [None; crate::mtp_cohort::round::MAX_WAVE_LANES + 1];
        let dense_us = dense.get_mut(..=live.len())?;
        if self.mtp_costs.wide_cohort {
            // Wide cohorts have no partial dense complement.
            dense_us[live.len()] = self.dense_step_price_us(live.len());
        } else {
            for (n, price) in dense_us.iter_mut().enumerate().skip(1) {
                *price = self.dense_step_price_us(n);
            }
        }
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
            ledger_wave::emit_input(|| self.wave_input_record(context, &input, shapes, live, now));
        }
        let decision = decide(&input);
        // The choice is a separate record so a replay never mistakes it for an
        // input, and so a refusal (`groups: null`) is lossless.
        if let Some(context) = context {
            let submitted = decision.is_some();
            ledger_wave::emit_choice(
                context.role,
                context.site,
                context.decision_id,
                submitted,
                || {
                    let identities: Vec<(i64, i64)> = live
                        .iter()
                        .map(|lane| (lane.slot, super::cohort_generation(lane)))
                        .collect();
                    ledger_wave::choice_record(context, decision.as_ref(), &identities)
                },
            );
        }
        Some(decision)
    }

    /// The outcome-free `wave_input` payload of one role.
    fn wave_input_record(
        &self,
        context: &ledger_wave::DecisionContext,
        input: &crate::mtp_cohort::round::WaveInput<'_, '_>,
        shapes: &[crate::mtp_cohort::round::WaveShape],
        live: &[Live],
        now: std::time::Instant,
    ) -> WaveInputRecord {
        let policy = &self.mtp_policy;
        let max_width = policy.draft_tokens.saturating_add(1);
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
