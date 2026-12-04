//! The host-side shape selector shared by production and the planner ledger.
//!
//! `SpeculativeCatalog` versions the captured catalogue; this type is the
//! selection input view of it. Production passes its catalogue and the replay
//! reconstructs the same view from a recorded snapshot, so both run this one
//! implementation: the acceptance-adaptive one-lane controller, measured shape
//! fallback, cohort mask and `prune_padding`.
use super::*;

/// The catalogue fields [`SelectionCatalog::select`] reads.
pub(crate) struct SelectionCatalog<'a> {
    pub(crate) graphs: &'a [NamedSpecGraph],
    pub(crate) host_staged_engram: bool,
    /// The default prior rung. A replay supplies the recorded value, so the
    /// replay and recorded decision cannot disagree about what "prior" meant.
    pub(crate) prior_packed: usize,
    /// Set when this call owns a ledger decision: candidate diagnostics are
    /// emitted under it. `None` on the replay call and inside an outer
    /// decision that records its own candidates.
    pub(crate) decision_id: Option<u64>,
}

impl SelectionCatalog<'_> {
    pub(crate) fn select(
        &self,
        lanes: &[ServingLane],
        policy: &VerificationPolicy,
        costs: Option<&RoundCosts>,
        prior_pin: Option<usize>,
        now: std::time::Instant,
    ) -> Result<(RoundPlan, f64, Option<u64>)> {
        self.select_with_width_one(lanes, policy, costs, prior_pin, now, false)
    }

    pub(crate) fn select_with_width_one(
        &self,
        lanes: &[ServingLane],
        policy: &VerificationPolicy,
        costs: Option<&RoundCosts>,
        prior_pin: Option<usize>,
        now: std::time::Instant,
        force_width_one: bool,
    ) -> Result<(RoundPlan, f64, Option<u64>)> {
        policy.validate().map_err(anyhow::Error::new)?;
        if lanes.is_empty() {
            bail!("a speculative wave needs at least one lane");
        }
        let width_one = force_width_one || lanes.iter().any(ServingLane::width_one);
        let mut live_inline = [0usize; 64];
        let mut live_heap = Vec::new();
        let live: &[usize] = if lanes.len() <= live_inline.len() {
            let mut n = 0usize;
            for (index, lane) in lanes.iter().enumerate() {
                if !lane.lane.is_finished() {
                    live_inline[n] = index;
                    n += 1;
                }
            }
            &live_inline[..n]
        } else {
            live_heap.extend(
                lanes
                    .iter()
                    .enumerate()
                    .filter_map(|(index, lane)| (!lane.lane.is_finished()).then_some(index)),
            );
            &live_heap
        };
        if live.is_empty() {
            bail!("a speculative wave needs at least one live lane");
        }
        for &index in live {
            let lane = &lanes[index];
            if !lane.has_legal_transition() {
                bail!(
                    "live lane {index} has no legal transition (budget, context or pending state)"
                );
            }
        }
        // The mask is priced against the boot's measured round table, so it is
        // a serving decision (`plan_with_costs`). The fixed-width compatibility
        // entry point (`plan_with_policy`, no costs) keeps the full-cohort
        // plan its tests pin.
        let masked_cohort = live.len() > 1 && policy.adaptive && !width_one && costs.is_some();
        // A masked cohort may fit a budget smaller than the live count: the
        // mask is what consumes `P`, not every live lane. The unmasked paths
        // still need one pending row per lane.
        if policy.max_verification_tokens != 0
            && policy.max_verification_tokens < live.len()
            && !masked_cohort
        {
            return Err(anyhow::Error::new(PolicyRefusal::BudgetTooSmall {
                budget: policy.max_verification_tokens,
                lanes: live.len(),
            }));
        }
        let max_width = if width_one || policy.draft_tokens == 0 {
            1
        } else {
            policy
                .draft_tokens
                .saturating_add(1)
                .min(MAX_SPECULATIVE_WIDTH)
        };

        // The reference's per-round cohort mask (ported in `mtp_cohort`):
        // every captured shape prices its own mask of up to `shape.batch`
        // lanes, and the lanes outside the mask are not submitted this round
        // (`scheduler/rounds.rs:296-436`, `utility.rs:123-144`). A mask of one
        // is still a packed round for that lane; the one-lane path below keeps
        // the measured width chooser.
        if masked_cohort {
            let Some(priced) = self.select_cohort(lanes, live, policy, costs, now) else {
                return Err(anyhow::Error::new(PolicyRefusal::NoCapturedGraph {
                    lanes: lanes.len(),
                    live: live.len(),
                    drafts: policy.draft_tokens,
                    budget: policy.max_verification_tokens,
                }));
            };
            return Ok(priced);
        }

        // Flare's `prune_padding` rule: a captured shape wider than the cohort
        // is padding, and a smaller captured batch that already fits the cohort
        // makes it strictly worse. `graphs` is sorted by batch, so the first
        // batch that yields a candidate is the narrowest one that can run; every
        // later, wider batch is a padded shape and must not be selected. Running
        // a padded speculative capture is not a capacity win: on the real DSV41
        // package `packed-speculative4x8` with two lanes tripped a device-side
        // scatter index assert (`CUDA_ERROR_ASSERT`), while the exact
        // `packed-speculative2x8` ran.
        let measured_width_choice =
            costs.is_some() && policy.adaptive && live.len() == 1 && !width_one;
        // Whether this wave can launch `named` at all. A shape that fails here
        // is not a candidate, so it cannot be the incumbent either.
        let can_launch = |named: &NamedSpecGraph| {
            named.graph.batch >= lanes.len()
                && (if width_one {
                    named.graph.width == 1
                } else {
                    named.graph.width <= max_width
                })
                // The host can place a pending Engram row only when the packed
                // order is one position per lane (width one) or there is one
                // lane. A wide multi-lane packed round's draft positions are
                // generated inside the captured program; without the
                // reference's `engram_<layer>_requests` mailbox they cannot be
                // staged, so keep the cohort on the width-one continuation.
                && !(self.host_staged_engram && live.len() > 1 && named.graph.width > 1)
                && (policy.max_verification_tokens == 0
                    || named.graph.packed <= policy.max_verification_tokens)
                && named.graph.packed >= live.len()
        };
        // Feasible emitted extent, including the pending position. The paid
        // graph can be wider at a request or context boundary.
        let rung_width = |named: &NamedSpecGraph| -> usize {
            mtp::lane_ceiling(&lanes[live[0]].lane, &lanes[live[0]].limits, &named.graph)
                .min(policy.draft_tokens.saturating_add(1))
                .min(named.graph.width)
                .min(named.graph.packed.max(1))
        };
        // Prefer the matched client-rate calibration to a prediction from the
        // depths the current chooser offered. A recorded pin wins during replay;
        // an infeasible calibration leaves the ordinary controller in charge.
        let calibration = costs
            .filter(|_| measured_width_choice && policy.draft_tokens == 7)
            .and_then(|c| c.calibrated_one_lane);
        let pinned = prior_pin.or(calibration.map(usize::from)).and_then(|p| {
            self.graphs.iter().find(|named| {
                is_prior_rung_at(&named.graph, p)
                    && (prior_pin.is_some()
                        || named.name == ember_core::payload2::ONE_LANE_CALIBRATED_GRAPH)
                    && can_launch(named)
            })
        });
        let controller = if measured_width_choice && prior_pin.is_none() && pinned.is_none() {
            let costs = costs.expect("the measured width choice prices a cost table");
            let max_p = self
                .graphs
                .iter()
                .filter(|g| {
                    g.graph.batch == 1
                        && g.graph.packed <= crate::mtp_width::MAX_WIDTH
                        && can_launch(g)
                        && rung_width(g) > 1
                })
                .map(|g| g.graph.packed)
                .max()
                .unwrap_or(0);
            let fresh = lanes[live[0]].lane.generated <= 1;
            let eval_extents = |extents: &mut [usize]| {
                for named in self
                    .graphs
                    .iter()
                    .filter(|g| g.graph.batch == 1 && can_launch(g))
                {
                    let p = named.graph.packed;
                    let extent = rung_width(named);
                    if extent > 1 && p < extents.len() {
                        extents[p] = extents[p].max(extent);
                    }
                }
                let choice = costs
                    .width_estimate()
                    .choose_extents(&extents[..=max_p], fresh);
                let chosen_extent = choice.map(|c| extents[c.width]);
                (choice, chosen_extent)
            };
            let (choice, chosen_extent) = if max_p <= 8 {
                let mut extents = [0usize; 9];
                eval_extents(&mut extents)
            } else {
                let mut extents = [0usize; crate::mtp_width::MAX_WIDTH + 1];
                eval_extents(&mut extents)
            };
            Some((choice, costs, chosen_extent))
        } else {
            None
        };
        let forced_width = controller.as_ref().and_then(|(choice, _, chosen_extent)| {
            choice
                .zip(*chosen_extent)
                .map(|(c, extent)| (c.width, extent))
        });
        let forced_name = pinned.map(|named| named.name.as_str());
        let mut best: Option<Candidate<'_>> = None;
        let mut narrowest_batch: Option<usize> = None;
        for (index, named) in self.graphs.iter().enumerate() {
            if !can_launch(named) {
                if let Some(decision_id) = self.decision_id {
                    let reason = launch_ineligible_reason(
                        named,
                        lanes.len(),
                        live.len(),
                        width_one,
                        max_width,
                        policy,
                        self.host_staged_engram,
                    );
                    emit_ineligible(decision_id, index, named, reason, costs, now);
                }
                continue;
            }
            if forced_width.is_some_and(|(p, extent)| {
                named.graph.batch != 1 || named.graph.packed != p || rung_width(named) != extent
            }) {
                continue;
            }
            if forced_name.is_some_and(|name| named.name != name) {
                continue;
            }
            // One lane on a measured-cost plan is the case the reference's
            // width choice owns: price every captured shape by its own fresh
            // window — the rounds it served and their wall time — and the
            // lane's per-depth forecast. Two or more lanes took the cohort
            // mask path above. A shape below
            // `ROUND_COST_MIN_SAMPLES` fresh rounds stays an exploration
            // candidate (`duration = None`, `rate = None`), so one cold or
            // noisy round never prices it.
            let prepared = if let (Some(costs), true) = (costs, measured_width_choice) {
                let (lengths, value) = cost_width(named, &lanes[live[0]], policy)?;
                let window = costs.fresh_window_at(now, &named.name);
                let samples = window.map_or(0, |window| window.samples);
                let measured = window.filter(|_| samples >= ROUND_COST_MIN_SAMPLES);
                let duration = measured.and_then(|_| costs.median_at(now, &named.name));
                let rate = measured.map(|window| window.rate());
                (lengths, value, duration, samples, rate)
            } else {
                let prepared = if width_one {
                    fixed_lengths(named, lanes, policy)?
                } else if policy.adaptive {
                    adaptive_lengths(named, lanes, policy)?
                } else {
                    fixed_lengths(named, lanes, policy)?
                };
                let Some((lengths, value)) = prepared else {
                    continue;
                };
                (lengths, value, None, 0, None)
            };
            let (lengths, value, duration, samples, rate) = prepared;
            if best.is_some() && batch_is_padded(named.graph.batch, narrowest_batch) {
                break;
            }
            if best.is_none() {
                narrowest_batch = Some(named.graph.batch);
            }
            let candidate = Candidate {
                named,
                lengths,
                value,
                cost: (live.len() + named.graph.packed) as f32,
                width: named.graph.width,
                packed: named.graph.packed,
                device_prefix: named.device_prefix,
                duration,
                samples,
                rate,
            };
            if let Some(decision_id) = self.decision_id {
                let choice = controller
                    .as_ref()
                    .and_then(|(choice, _, _)| *choice)
                    .filter(|choice| choice.width == candidate.packed);
                trace_candidate(
                    decision_id,
                    index,
                    named,
                    &candidate,
                    choice,
                    rung_width(named),
                    costs,
                    now,
                );
            }
            let better = if measured_width_choice {
                best.as_ref()
                    .is_none_or(|current| candidate.better_than_cost(current))
            } else {
                best.as_ref().is_none_or(|current| {
                    candidate.better_than(current, policy.adaptive, width_one)
                })
            };
            if better {
                best = Some(candidate);
            }
        }
        let Some(candidate) = best else {
            return Err(anyhow::Error::new(PolicyRefusal::NoCapturedGraph {
                lanes: lanes.len(),
                live: live.len(),
                drafts: policy.draft_tokens,
                budget: policy.max_verification_tokens,
            }));
        };
        let total_rows = candidate.lengths.iter().flatten().copied().sum::<usize>();
        let mut plan = RoundPlan {
            named: candidate.named.clone(),
            lengths: candidate.lengths,
            submitted: if live_heap.is_empty() {
                live.to_vec()
            } else {
                live_heap
            },
            total_rows,
            width_reason: None,
            probe: false,
            ledger_decision: self.decision_id,
        };
        if let Some((Some(choice), costs, _)) = controller.as_ref() {
            if plan.named.graph.packed == choice.width {
                plan.width_reason = Some(choice.reason);
            }
            if width_trace_enabled() {
                emit_width_trace(width_trace_line(
                    &plan.named.name,
                    choice,
                    costs.width_estimate(),
                ));
            }
        }
        // Freeze the probe bit with the cold, calibrating or recensored choice.
        let width_probe = matches!(
            plan.width_reason,
            Some(
                crate::mtp_width::WidthReason::StartWide
                    | crate::mtp_width::WidthReason::CostCalibration
                    | crate::mtp_width::WidthReason::Recensor
            )
        );
        plan.probe = measured_width_choice && (candidate.duration.is_none() || width_probe);
        Ok((plan, candidate.value, candidate.duration))
    }

    /// Price every captured shape's own cohort mask and keep the best.
    ///
    /// This is the reference's `packed_round_candidates` / `select_plan`
    /// pair (`scheduler/rounds.rs:296-436`, `scheduler/policy.rs:1087-1145`):
    /// for each shape, `best_cohort` keeps up to `shape.batch` lanes by their
    /// own expected yield, the packed rows are allocated inside that mask, and
    /// the shape is priced by expected tokens per measured millisecond. A shape
    /// below [`ROUND_COST_MIN_SAMPLES`] fresh rounds is the reference's
    /// optimistic exploration candidate. `submitted` is the mask; a lane
    /// outside it keeps its sidecar and the next round may choose it.
    fn select_cohort(
        &self,
        lanes: &[ServingLane],
        live: &[usize],
        policy: &VerificationPolicy,
        costs: Option<&RoundCosts>,
        now: std::time::Instant,
    ) -> Option<(RoundPlan, f64, Option<u64>)> {
        let max_width = policy
            .draft_tokens
            .saturating_add(1)
            .min(MAX_SPECULATIVE_WIDTH);
        let max_drafts = max_width.saturating_sub(1);
        let mut forecast_curves = CurveCache::empty();
        let mut survival_curves = CurveCache::empty();
        // Rank compact choices. Only the winner needs an owned graph and a
        // submission plan indexed by the original (possibly sparse) lanes.
        let mut best: Option<(&NamedSpecGraph, crate::mtp_cohort::Choice, Option<u64>)> = None;
        // A shape narrower than the lanes at the wait bound could not hold
        // them all; the next round would force the same set again.
        let forced = live
            .iter()
            .filter(|&&index| lanes[index].skipped >= crate::mtp_cohort::MAX_COHORT_SKIP_ROUNDS)
            .count();
        // `prune_padding`: a captured batch wider than the live cohort is
        // padding once a narrower batch can hold it. gb202's 4-row graph with
        // two lanes tripped the device scatter index; the exact 2-row ran.
        let mut narrowest_live_batch: Option<usize> = None;
        for named in self.graphs {
            let graph = &named.graph;
            // A width-one shape verifies no draft, so it is not a packed mask
            // candidate. The reference still runs it as a speculative round
            // that absorbs the MTP feedback (`policy.rs:280-289`); Ember runs
            // it as its own boundary (`serve::LegacyKind::WidthOne`).
            // The host-staged Engram gate is the same rule as `can_launch`: a
            // wide multi-lane packed round's draft positions are device-owned,
            // and the host cannot place their rows.
            if narrowest_live_batch.is_some_and(|narrowest| graph.batch > narrowest) {
                break;
            }
            if graph.width <= 1
                || graph.drafts == 0
                || graph.width > max_width
                || graph.batch == 0
                || graph.batch < forced
                || self.host_staged_engram
                || (policy.max_verification_tokens != 0
                    && graph.packed > policy.max_verification_tokens)
            {
                continue;
            }
            if narrowest_live_batch.is_none() && graph.batch >= live.len() {
                narrowest_live_batch = Some(graph.batch);
            }
            // A device-prefix graph prices the confidence forecast; a
            // host-allocated graph prices accepted survival
            // (`rounds.rs:133-139`). Materialize each curve family at most once
            // per `select_cohort` call, and only if an eligible graph needs it.
            let cache = if named.device_prefix {
                forecast_curves.get_or_populate(lanes, live, max_drafts, true);
                &forecast_curves
            } else {
                survival_curves.get_or_populate(lanes, live, max_drafts, false);
                &survival_curves
            };
            let make_input = |(position, &index): (usize, &usize)| {
                let lane = &lanes[index];
                let ceiling = mtp::lane_ceiling(&lane.lane, &lane.limits, graph)
                    .min(policy.draft_tokens.saturating_add(1))
                    .min(graph.width)
                    .min(graph.packed.max(1));
                crate::mtp_cohort::LaneInput {
                    position,
                    ceiling,
                    survival: cache.as_slice(position),
                    skipped: lane.skipped,
                }
            };
            let empty_input = crate::mtp_cohort::LaneInput {
                position: 0,
                ceiling: 0,
                survival: &[],
                skipped: 0,
            };
            let mut inline_inputs = [empty_input; 64];
            let mut heap_inputs = Vec::new();
            let inputs: &[crate::mtp_cohort::LaneInput<'_>] = if live.len() <= inline_inputs.len() {
                for (slot, pair) in inline_inputs.iter_mut().zip(live.iter().enumerate()) {
                    *slot = make_input(pair);
                }
                &inline_inputs[..live.len()]
            } else {
                heap_inputs.extend(live.iter().enumerate().map(make_input));
                &heap_inputs
            };
            let shape = crate::mtp_cohort::ShapeInput {
                batch: graph.batch,
                width: graph.width,
                packed: graph.packed,
                device_prefix: named.device_prefix,
                // The one-lane path's three-sample gate: below it a shape is
                // still the exploration candidate, so one cold round never
                // prices it. The median is the nine-round cost ring.
                duration_us: costs.and_then(|costs| {
                    costs
                        .fresh_window_and_median_at(now, &named.name)
                        .filter(|&(samples, _)| samples >= ROUND_COST_MIN_SAMPLES)
                        .and_then(|(_, median)| median)
                }),
            };
            let Some(choice) = crate::mtp_cohort::choose(
                &shape,
                inputs,
                f64::from(policy.alpha),
                OUTPUT_TOKEN_VALUE,
                DECODE_AGE_PRICE,
            ) else {
                continue;
            };
            let better = best.as_ref().is_none_or(|(other, incumbent, _)| {
                choice
                    .rate
                    .compare(incumbent.rate)
                    .then_with(|| choice.mask.count_ones().cmp(&incumbent.mask.count_ones()))
                    .then_with(|| other.graph.batch.cmp(&graph.batch))
                    .then_with(|| other.name.cmp(&named.name))
                    .is_gt()
            });
            if better {
                best = Some((named, choice, shape.duration_us));
            }
        }
        let (named, choice, duration) = best?;
        let mut lengths = vec![None; lanes.len()];
        let mut submitted = Vec::with_capacity(choice.mask.count_ones() as usize);
        let mut total_rows = 0;
        for (&index, length) in live.iter().zip(choice.lengths) {
            if length > 0 {
                lengths[index] = Some(length);
                submitted.push(index);
                total_rows += length;
            }
        }
        let plan = RoundPlan {
            named: named.clone(),
            lengths,
            submitted,
            total_rows,
            width_reason: None,
            probe: costs.is_some() && duration.is_none(),
            ledger_decision: self.decision_id,
        };
        Some((plan, choice.expected_tokens, duration))
    }
}

enum CurveStorage {
    Empty,
    Small { len: [u8; 8], buf: [[f64; 7]; 8] },
    Medium { len: [u8; 32], buf: [[f64; 7]; 32] },
    Wide { len: [u8; 64], buf: [[f64; 7]; 64] },
    Heap(Vec<Vec<f64>>),
}

struct CurveCache {
    storage: CurveStorage,
}

impl CurveCache {
    fn empty() -> Self {
        Self {
            storage: CurveStorage::Empty,
        }
    }

    fn get_or_populate(
        &mut self,
        lanes: &[ServingLane],
        live: &[usize],
        max_drafts: usize,
        device_prefix: bool,
    ) {
        if !matches!(self.storage, CurveStorage::Empty) {
            return;
        }
        let iter_for = |index: usize| {
            if device_prefix {
                lanes[index].forecast.curve_iter()
            } else {
                lanes[index].survival.curve_iter()
            }
        };
        if max_drafts <= 7 && live.len() <= 8 {
            self.storage = CurveStorage::Small {
                len: [0u8; 8],
                buf: [[0.0f64; 7]; 8],
            };
            if let CurveStorage::Small { len, buf } = &mut self.storage {
                for (pos, &index) in live.iter().enumerate() {
                    let mut count = 0usize;
                    for val in iter_for(index).take(max_drafts) {
                        buf[pos][count] = val;
                        count += 1;
                    }
                    len[pos] = count as u8;
                }
            }
        } else if max_drafts <= 7 && live.len() <= 32 {
            self.storage = CurveStorage::Medium {
                len: [0u8; 32],
                buf: [[0.0f64; 7]; 32],
            };
            if let CurveStorage::Medium { len, buf } = &mut self.storage {
                for (pos, &index) in live.iter().enumerate() {
                    let mut count = 0usize;
                    for val in iter_for(index).take(max_drafts) {
                        buf[pos][count] = val;
                        count += 1;
                    }
                    len[pos] = count as u8;
                }
            }
        } else if max_drafts <= 7 && live.len() <= 64 {
            self.storage = CurveStorage::Wide {
                len: [0u8; 64],
                buf: [[0.0f64; 7]; 64],
            };
            if let CurveStorage::Wide { len, buf } = &mut self.storage {
                for (pos, &index) in live.iter().enumerate() {
                    let mut count = 0usize;
                    for val in iter_for(index).take(max_drafts) {
                        buf[pos][count] = val;
                        count += 1;
                    }
                    len[pos] = count as u8;
                }
            }
        } else {
            self.storage = CurveStorage::Heap(
                live.iter()
                    .map(|&index| iter_for(index).take(max_drafts).collect())
                    .collect(),
            );
        }
    }

    fn as_slice(&self, pos: usize) -> &[f64] {
        match &self.storage {
            CurveStorage::Empty => &[],
            CurveStorage::Small { len, buf } => &buf[pos][..usize::from(len[pos])],
            CurveStorage::Medium { len, buf } => &buf[pos][..usize::from(len[pos])],
            CurveStorage::Wide { len, buf } => &buf[pos][..usize::from(len[pos])],
            CurveStorage::Heap(heap) => heap[pos].as_slice(),
        }
    }
}

/// The first live-lane count on which the historical guard allows the
/// configured dense cover seed to price the alternative. The serving module
/// re-exports this one definition; the selector kernel and the legacy guard
/// must never drift to two constants.
pub(crate) const COHORT_PLAN_MIN_LANES: usize = 8;

/// The dense step's measured/seed alternative, frozen before a legacy choice.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DenseAlternative {
    /// `RateWindow::rate()` at this lane count.
    pub(crate) measured_rate: Option<f64>,
    /// `EMBER_TRACE_BATCH` at the boundary (the seed fallback is trace-gated
    /// above the historical floor).
    pub(crate) trace: bool,
}

/// The legacy narrow-lane decision with the exact round it priced.
pub(crate) enum LegacyChoice {
    Dense,
    WidthOne(RoundPlan, f64, Option<u64>),
    Packed(RoundPlan, f64, Option<u64>),
}

pub(crate) fn legacy_choice(
    catalog: &SelectionCatalog,
    costs: &RoundCosts,
    lanes: &[ServingLane],
    policy: &VerificationPolicy,
    live: usize,
    alternative: DenseAlternative,
    seed_us: impl FnOnce() -> Option<u64>,
    prior_pin: Option<usize>,
    now: std::time::Instant,
) -> LegacyChoice {
    let Ok((width_one, _, _)) =
        catalog.select_with_width_one(lanes, policy, Some(costs), None, now, true)
    else {
        return LegacyChoice::Dense;
    };
    // The width-one continuation is the fallback this rule compares against,
    // not an exploration probe even when its cost window is cold.
    let mut width_one = width_one;
    width_one.probe = false;
    if lanes.iter().any(ServingLane::width_one) {
        return LegacyChoice::WidthOne(width_one, 0.0, None);
    }
    let Ok((plan, expected, duration)) = catalog.select(lanes, policy, Some(costs), prior_pin, now)
    else {
        return LegacyChoice::WidthOne(width_one, 0.0, None);
    };
    if plan.submitted.is_empty() {
        return LegacyChoice::WidthOne(width_one, 0.0, None);
    }
    let rate = |micros: u64, tokens: f64| {
        if micros == 0 {
            0.0
        } else {
            tokens * 1_000_000.0 / micros as f64
        }
    };
    let width_one_rate = costs
        .fresh_window_and_median_at(now, &width_one.named.name)
        .filter(|&(samples, _)| samples >= ROUND_COST_MIN_SAMPLES)
        .and_then(|(_, median)| median)
        .map(|micros| rate(micros, width_one.submitted.len() as f64));
    let dense_rate = alternative.measured_rate.or_else(|| {
        if live >= COHORT_PLAN_MIN_LANES && (width_one_rate.is_none() || alternative.trace) {
            seed_us().map(|micros| rate(micros, live as f64))
        } else {
            None
        }
    });
    let packed_wins =
        crate::mtp_cohort::packed_cohort_wins(expected, duration, width_one_rate.or(dense_rate));
    if packed_wins {
        LegacyChoice::Packed(plan, expected, duration)
    } else {
        LegacyChoice::WidthOne(width_one, 0.0, None)
    }
}

/// One group of a deterministic fallback partition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SelectionGroupKind {
    Dense,
    WidthOne,
}

#[derive(Clone, Debug)]
pub(crate) struct SelectionGroup {
    pub(crate) kind: SelectionGroupKind,
    pub(crate) positions: Vec<usize>,
    pub(crate) plan: Option<RoundPlan>,
}

impl SelectionGroup {
    #[cfg(test)]
    pub(crate) fn kind_name(&self) -> &'static str {
        match self.kind {
            SelectionGroupKind::Dense => "dense",
            SelectionGroupKind::WidthOne => "width_one",
        }
    }
}

fn width_one_chunk(
    catalog: &SelectionCatalog,
    remaining: usize,
    max_verification_tokens: usize,
) -> Option<(usize, NamedSpecGraph)> {
    catalog
        .graphs
        .iter()
        .filter(|named| named.graph.width == 1)
        .filter(|named| {
            max_verification_tokens == 0 || named.graph.packed <= max_verification_tokens
        })
        .map(|named| {
            let packed = if named.device_prefix {
                usize::MAX
            } else {
                named.graph.packed
            };
            (named.graph.batch.min(packed).min(remaining), named)
        })
        .filter(|(take, _)| *take > 0)
        .max_by_key(|(take, named)| (*take, usize::MAX - named.graph.batch))
        .map(|(take, named)| (take, named.clone()))
}

fn width_one_groups(
    catalog: &SelectionCatalog,
    positions: &[usize],
    policy: &VerificationPolicy,
) -> Option<Vec<SelectionGroup>> {
    let mut groups = Vec::new();
    let mut start = 0usize;
    while start < positions.len() {
        let remaining = positions.len() - start;
        let (take, named) = width_one_chunk(catalog, remaining, policy.max_verification_tokens)?;
        groups.push(SelectionGroup {
            kind: SelectionGroupKind::WidthOne,
            positions: positions[start..start + take].to_vec(),
            plan: Some(RoundPlan {
                named,
                lengths: vec![Some(1); take],
                submitted: (0..take).collect(),
                total_rows: take,
                width_reason: None,
                probe: false,
                ledger_decision: None,
            }),
        });
        start += take;
    }
    Some(groups)
}

/// The sidecar-preserving deterministic partition. `sidecar[i]` is the lane's
/// exact `Live::mtp.is_some()` at the boundary; `cover_only` is the
/// would-be-dense width-one cover, whose `lanes` are the sidecar lanes only.
pub(crate) fn partition_groups(
    catalog: &SelectionCatalog,
    sidecar: &[bool],
    policy: &VerificationPolicy,
    cover_only: bool,
) -> Option<Vec<SelectionGroup>> {
    let mut groups = Vec::new();
    let dense: Vec<usize> = (0..sidecar.len())
        .filter(|&position| !cover_only && !sidecar[position])
        .collect();
    if !dense.is_empty() {
        groups.push(SelectionGroup {
            kind: SelectionGroupKind::Dense,
            positions: dense,
            plan: None,
        });
    }
    let spec: Vec<usize> = (0..sidecar.len())
        .filter(|&position| sidecar[position])
        .collect();
    if !spec.is_empty() {
        groups.extend(width_one_groups(catalog, &spec, policy)?);
    }
    (!groups.is_empty()).then_some(groups)
}

fn window_snapshot(
    window: Option<RoundWindow>,
) -> Option<crate::planner_ledger::select::MtpWindow> {
    window.map(|window| crate::planner_ledger::select::MtpWindow {
        samples: window.samples,
        micros: window.micros,
        tokens: window.tokens,
    })
}

fn launch_ineligible_reason(
    named: &NamedSpecGraph,
    lanes: usize,
    live: usize,
    width_one: bool,
    max_width: usize,
    policy: &VerificationPolicy,
    host_staged_engram: bool,
) -> Option<&'static str> {
    if named.graph.batch < lanes {
        Some("batch_below_wave")
    } else if width_one && named.graph.width != 1 {
        Some("not_width_one")
    } else if !width_one && named.graph.width > max_width {
        Some("width_above_draft_ceiling")
    } else if host_staged_engram && live > 1 && named.graph.width > 1 {
        Some("host_staged_engram_rows")
    } else if policy.max_verification_tokens != 0
        && named.graph.packed > policy.max_verification_tokens
    {
        Some("packed_above_budget")
    } else if named.graph.packed < live {
        Some("packed_below_live")
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_ineligible(
    decision_id: u64,
    index: usize,
    named: &NamedSpecGraph,
    reason: Option<&'static str>,
    costs: Option<&RoundCosts>,
    now: std::time::Instant,
) {
    let candidate = crate::planner_ledger::select::MtpCandidate {
        decision_id,
        index,
        name: named.name.clone(),
        batch: named.graph.batch,
        width: named.graph.width,
        packed: named.graph.packed,
        drafts: named.graph.drafts,
        device_prefix: named.device_prefix,
        eligible: false,
        ineligible_reason: reason.map(str::to_string),
        ceiling: 0,
        lengths: Vec::new(),
        value_bits: 0,
        expected_tokens_bits: 0,
        duration_us: None,
        samples: costs
            .and_then(|costs| costs.fresh_window_at(now, &named.name))
            .map_or(0, |window| window.samples),
        rate_bits: 0,
        rank_rate_bits: 0,
        class: 0,
        fresh_window: window_snapshot(
            costs.and_then(|costs| costs.fresh_window_at(now, &named.name)),
        ),
        rank_window: window_snapshot(
            costs.and_then(|costs| costs.rank_window_at(now, &named.name)),
        ),
        median_us: costs.and_then(|costs| costs.median_at(now, &named.name)),
        switch: None,
        width_choice: None,
    };
    crate::planner_ledger::select::emit_candidate(&candidate);
}

#[allow(clippy::too_many_arguments)]
fn trace_candidate(
    decision_id: u64,
    index: usize,
    named: &NamedSpecGraph,
    candidate: &Candidate<'_>,
    width_choice: Option<crate::mtp_width::WidthChoice>,
    ceiling: usize,
    costs: Option<&RoundCosts>,
    now: std::time::Instant,
) {
    let rank_window = costs.and_then(|costs| costs.rank_window_at(now, &named.name));
    let candidate_event = crate::planner_ledger::select::MtpCandidate {
        decision_id,
        index,
        name: named.name.clone(),
        batch: named.graph.batch,
        width: named.graph.width,
        packed: named.graph.packed,
        drafts: named.graph.drafts,
        device_prefix: named.device_prefix,
        eligible: true,
        ineligible_reason: None,
        ceiling,
        lengths: candidate
            .lengths
            .iter()
            .map(|length| length.unwrap_or(0))
            .collect(),
        value_bits: candidate.value.to_bits(),
        expected_tokens_bits: candidate.value.to_bits(),
        duration_us: candidate.duration,
        samples: candidate.samples,
        rate_bits: candidate.rate.unwrap_or(0.0).to_bits(),
        rank_rate_bits: rank_window
            .filter(|_| candidate.duration.is_some())
            .map_or(0.0, |window| window.rate())
            .to_bits(),
        class: 0,
        fresh_window: window_snapshot(
            costs.and_then(|costs| costs.fresh_window_at(now, &named.name)),
        ),
        rank_window: window_snapshot(rank_window),
        median_us: costs.and_then(|costs| costs.median_at(now, &named.name)),
        switch: None,
        width_choice: width_choice.map(|choice| {
            crate::planner_ledger::select::MtpWidthChoiceSnapshot {
                width: choice.width,
                expected_bits: u64::from(choice.expected.to_bits()),
                score_bits: u64::from(choice.score.to_bits()),
                reason: choice.reason.as_str().to_string(),
            }
        }),
    };
    crate::planner_ledger::select::emit_candidate(&candidate_event);
}

#[cfg(test)]
mod width_one_select_tests {
    use super::*;

    #[test]
    fn select_with_width_one_matches_pinned_lane_clone() {
        let catalog = crate::mtp_serve::packed_device_catalog(&[
            "speculative1x1",
            "speculative2x1",
            "speculative4x1",
            "packed-speculative4x8-drafts7-tokens16",
        ]);
        let now = std::time::Instant::now();
        let mut costs = RoundCosts::new();
        for g in catalog.graphs() {
            for _ in 0..ROUND_COST_MIN_SAMPLES {
                costs.observe_at(now, &g.name, 900, g.graph.batch * 2, RoundKind::Steady);
            }
        }
        let admission = Record {
            generation: 1,
            sequence: 1,
            consumed: 32,
            generated: 1,
            sampled: 10,
            status: 1,
            error: 0,
            emitted: 1,
            offered: 0,
            accepted: 0,
            copy_mask: 0,
            draft_cursor: -1,
            width: 1,
            tokens: vec![10, -1, -1, -1, -1, -1, -1, -1],
        };
        let lanes: Vec<ServingLane> = (0..4)
            .map(|_| {
                let mut l = ServingLane::from_admission_record(
                    &admission,
                    1,
                    32,
                    10,
                    256,
                    512,
                    vec![2],
                    EosPolicy::default(),
                    1000,
                    false,
                    false,
                )
                .unwrap();
                l.lane.text = vec![10; 256];
                l
            })
            .collect();
        let mut pinned = lanes.clone();
        for lane in &mut pinned {
            lane.force_width_one = true;
        }
        let view = SelectionCatalog {
            graphs: catalog.graphs(),
            host_staged_engram: false,
            prior_packed: 3,
            decision_id: None,
        };
        let policy = VerificationPolicy {
            adaptive: true,
            draft_tokens: 7,
            max_verification_tokens: 0,
            alpha: 1.0,
        };
        let (plan_fast, val_fast, dur_fast) = view
            .select_with_width_one(&lanes, &policy, Some(&costs), None, now, true)
            .unwrap();
        let (plan_ref, val_ref, dur_ref) = view
            .select(&pinned, &policy, Some(&costs), None, now)
            .unwrap();
        assert_eq!(plan_fast.named.name, plan_ref.named.name);
        assert_eq!(plan_fast.lengths, plan_ref.lengths);
        assert_eq!(plan_fast.submitted, plan_ref.submitted);
        assert_eq!(plan_fast.total_rows, plan_ref.total_rows);
        assert_eq!(val_fast.to_bits(), val_ref.to_bits());
        assert_eq!(dur_fast, dur_ref);
    }

    #[test]
    fn curve_cache_matches_direct_iter_across_storage_tiers() {
        let admission = Record {
            generation: 1,
            sequence: 1,
            consumed: 32,
            generated: 1,
            sampled: 10,
            status: 1,
            error: 0,
            emitted: 1,
            offered: 0,
            accepted: 0,
            copy_mask: 0,
            draft_cursor: -1,
            width: 1,
            tokens: vec![10, -1, -1, -1, -1, -1, -1, -1],
        };
        let lanes: Vec<ServingLane> = (0..66)
            .map(|i| {
                let mut l = ServingLane::from_admission_record(
                    &admission,
                    1,
                    32,
                    10,
                    256,
                    512,
                    vec![2],
                    EosPolicy::default(),
                    1000,
                    false,
                    false,
                )
                .unwrap();
                l.forecast.observe_round(7, i % 8, true, 1, None);
                l.survival.observe_round(7, (i + 3) % 8, true, 1, None);
                l
            })
            .collect();
        for n in [4usize, 8, 16, 32, 64, 66] {
            let live: Vec<usize> = (0..n).collect();
            for device_prefix in [true, false] {
                for max_drafts in [3usize, 7] {
                    let mut cache = CurveCache::empty();
                    cache.get_or_populate(&lanes, &live, max_drafts, device_prefix);
                    for (pos, &idx) in live.iter().enumerate() {
                        let expected: Vec<f64> = if device_prefix {
                            lanes[idx].forecast.curve_iter().take(max_drafts).collect()
                        } else {
                            lanes[idx].survival.curve_iter().take(max_drafts).collect()
                        };
                        assert_eq!(
                            cache.as_slice(pos),
                            expected.as_slice(),
                            "n={n} device_prefix={device_prefix} max_drafts={max_drafts} pos={pos}"
                        );
                    }
                }
            }
        }
    }
}
