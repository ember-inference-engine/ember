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
    /// Validated SA tail extension depth from
    /// [`SpeculativeCatalog::sa_extension_depth`] (`0` on non-SA catalogues and
    /// on recorded replays whose `policy.draft_tokens` already carries the
    /// validated boot depth).
    pub(crate) sa_extension_depth: usize,
}

impl SelectionCatalog<'_> {
    #[inline]
    pub(crate) fn policy_max_width(&self, policy: &VerificationPolicy, width_one: bool) -> usize {
        if width_one || policy.draft_tokens == 0 {
            1
        } else {
            policy
                .draft_tokens
                .saturating_add(1)
                .saturating_add(self.sa_extension_depth)
                .min(MAX_SPECULATIVE_WIDTH)
        }
    }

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
        let mut width_one = force_width_one;
        let mut indices = crate::mtp_cohort::InlineBuf::<usize, 64>::filled(lanes.len(), 0);
        let mut count = 0;
        for (index, lane) in lanes.iter().enumerate() {
            // Finished slots keep their grammar and retry state but never launch.
            if lane.lane.is_finished() {
                continue;
            }
            if !lane.has_legal_transition() {
                bail!(
                    "live lane {index} has no legal transition (budget, context or pending state)"
                );
            }
            width_one |= lane.width_one();
            indices[count] = index;
            count += 1;
        }
        let live = &indices[..count];
        if live.is_empty() {
            bail!("a speculative wave needs at least one live lane");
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
        let max_width = self.policy_max_width(policy, width_one);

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
                    named.graph.width <= max_width && named.graph.drafts <= policy.draft_tokens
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
        const INLINE_B1: usize = 16;
        let mut b1_stack = [0usize; INLINE_B1];
        let mut b1_len = 0usize;
        let mut b1_heap: Vec<usize> = Vec::new();
        let controller = if measured_width_choice && prior_pin.is_none() && pinned.is_none() {
            let costs = costs.expect("the measured width choice prices a cost table");
            let mut max_p = 0usize;
            let mut extents_small = [0usize; 9];
            let mut extents_wide: Option<[usize; crate::mtp_width::MAX_WIDTH + 1]> = None;
            for (idx, g) in self.graphs.iter().enumerate() {
                if g.graph.batch != 1 || !can_launch(g) {
                    continue;
                }
                if b1_heap.is_empty() && b1_len < INLINE_B1 {
                    b1_stack[b1_len] = idx;
                    b1_len += 1;
                } else {
                    if b1_heap.is_empty() {
                        b1_heap.reserve(INLINE_B1 + 8);
                        b1_heap.extend_from_slice(&b1_stack[..b1_len]);
                    }
                    b1_heap.push(idx);
                }
                let p = g.graph.packed;
                if p <= crate::mtp_width::MAX_WIDTH {
                    let extent = rung_width(g);
                    if extent > 1 {
                        if p > max_p {
                            max_p = p;
                        }
                        if p < extents_small.len() && extents_wide.is_none() {
                            extents_small[p] = extents_small[p].max(extent);
                        } else {
                            let wide = extents_wide.get_or_insert_with(|| {
                                let mut full = [0usize; crate::mtp_width::MAX_WIDTH + 1];
                                full[..extents_small.len()].copy_from_slice(&extents_small);
                                full
                            });
                            wide[p] = wide[p].max(extent);
                        }
                    }
                }
            }
            let fresh = lanes[live[0]].lane.generated <= 1;
            let extents: &[usize] = match extents_wide.as_ref() {
                Some(wide) => &wide[..=max_p],
                None => &extents_small[..=max_p],
            };
            let choice = costs.width_estimate().choose_extents(extents, fresh);
            let chosen_extent = choice.map(|c| extents[c.width]);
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
        let fast_b1_only = forced_width.is_some() && self.decision_id.is_none();
        let b1_indices: &[usize] = if b1_heap.is_empty() {
            &b1_stack[..b1_len]
        } else {
            &b1_heap
        };
        let mut iter_pos = 0usize;
        let iter_len = if fast_b1_only {
            b1_indices.len()
        } else {
            self.graphs.len()
        };
        while iter_pos < iter_len {
            let index = if fast_b1_only {
                b1_indices[iter_pos]
            } else {
                iter_pos
            };
            iter_pos += 1;
            let named = &self.graphs[index];
            if !fast_b1_only && !can_launch(named) {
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
                let (single_lengths, value) = cost_width(named, &lanes[live[0]], policy)?;
                let lengths = if lanes.len() == 1 {
                    single_lengths
                } else {
                    let mut expanded = vec![None; lanes.len()];
                    expanded[live[0]] = single_lengths.into_iter().next().flatten();
                    expanded
                };
                let fresh = costs.fresh_window_with_median_at(now, &named.name);
                let samples = fresh.map_or(0, |(window, _)| window.samples);
                let measured = fresh.filter(|_| samples >= ROUND_COST_MIN_SAMPLES);
                let duration = measured.and_then(|(_, median)| median);
                let rate = measured.map(|(window, _)| window.rate());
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
        let submitted = match indices {
            crate::mtp_cohort::InlineBuf::Heap(mut vec) => {
                vec.truncate(count);
                vec
            }
            crate::mtp_cohort::InlineBuf::Inline { buf, .. } => buf[..count].to_vec(),
        };
        let mut plan = RoundPlan {
            named: candidate.named.clone(),
            lengths: candidate.lengths,
            submitted,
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
        if self.host_staged_engram {
            return None;
        }
        if live.len() > crate::mtp_cohort::LaneMask::CAPACITY {
            return self.select_cohort_wide_fallback(lanes, live, policy, costs, now);
        }
        let max_width = self.policy_max_width(policy, false);
        let max_drafts = max_width.saturating_sub(1);
        let mut base_ceilings = crate::mtp_cohort::InlineBuf::<
            usize,
            { crate::mtp_cohort::INLINE_WAVE_LANES },
        >::filled(live.len(), 0);
        let mut skipped = crate::mtp_cohort::InlineBuf::<
            u32,
            { crate::mtp_cohort::INLINE_WAVE_LANES },
        >::filled(live.len(), 0);
        // A shape narrower than the lanes at the wait bound could not hold
        // them all; the next round would force the same set again.
        let mut forced = 0usize;
        let mut any_ceiling = false;
        for (pos, &index) in live.iter().enumerate() {
            let lane = &lanes[index];
            let skip = lane.skipped;
            if skip >= crate::mtp_cohort::MAX_COHORT_SKIP_ROUNDS {
                forced += 1;
            }
            let base = if lane.lane.is_finished() || lane.lane.pending.is_none() {
                0
            } else {
                let remaining = lane.lane.remaining(&lane.limits);
                let by_context = lane
                    .limits
                    .context_tokens
                    .saturating_sub(lane.lane.consumed);
                let c = remaining.min(by_context).min(max_width);
                if c == 0 {
                    0
                } else if lane.lane.grammar || lane.lane.stop_strings.iter().any(|s| !s.is_empty())
                {
                    1
                } else {
                    c
                }
            };
            base_ceilings[pos] = base;
            skipped[pos] = skip;
            any_ceiling |= base > 0;
        }
        if !any_ceiling {
            return None;
        }
        // Identify which curve families the eligible slice of the catalogue
        // actually references so single-family catalogues (all DSV4.1 packs)
        // never materialize the unused family, and collect eligible graph
        // indices into contiguous per-batch runs ordered by ascending `packed`.
        // Sweeping batch runs descending establishes the full-wave incumbent
        // first so smaller batches prune in O(1), while ascending `packed`
        // inside each batch keeps `CohortFamily` incremental scans monotonic
        // and aligns with `RoundCosts`'s cursor order.
        let mut need_forecast = false;
        let mut need_survival = false;
        let mut narrowest_live_batch: Option<usize> = None;
        let mut elig_stack = [0u16; 128];
        let mut elig_len = 0usize;
        let mut elig_heap: Vec<usize> = Vec::new();
        let mut runs_stack = [(0usize, 0usize, 0usize, true); 16];
        let mut runs_len = 0usize;
        let mut runs_heap: Vec<(usize, usize, usize, bool)> = Vec::new();
        let mut prev_packed = 0usize;
        for (idx, named) in self.graphs.iter().enumerate() {
            let graph = &named.graph;
            if narrowest_live_batch.is_some_and(|narrowest| graph.batch > narrowest) {
                break;
            }
            if graph.width <= 1
                || graph.drafts == 0
                || graph.drafts > policy.draft_tokens
                || graph.width > max_width
                || graph.batch == 0
                || graph.batch < forced
                || (policy.max_verification_tokens != 0
                    && graph.packed > policy.max_verification_tokens)
            {
                continue;
            }
            if narrowest_live_batch.is_none() && graph.batch >= live.len() {
                narrowest_live_batch = Some(graph.batch);
            }
            if named.device_prefix {
                need_forecast = true;
            } else {
                need_survival = true;
            }
            let pos = if elig_heap.is_empty() {
                if elig_len < elig_stack.len() && idx <= usize::from(u16::MAX) {
                    let p = elig_len;
                    elig_stack[p] = idx as u16;
                    elig_len += 1;
                    p
                } else {
                    elig_heap.reserve(self.graphs.len());
                    elig_heap.extend(elig_stack[..elig_len].iter().map(|&v| usize::from(v)));
                    let p = elig_heap.len();
                    elig_heap.push(idx);
                    p
                }
            } else {
                let p = elig_heap.len();
                elig_heap.push(idx);
                p
            };
            if runs_heap.is_empty() {
                if runs_len > 0 && runs_stack[runs_len - 1].0 == graph.batch {
                    runs_stack[runs_len - 1].2 = pos + 1;
                    if graph.packed < prev_packed {
                        runs_stack[runs_len - 1].3 = false;
                    }
                } else if runs_len < runs_stack.len() {
                    runs_stack[runs_len] = (graph.batch, pos, pos + 1, true);
                    runs_len += 1;
                } else {
                    runs_heap.extend_from_slice(&runs_stack);
                    runs_heap.push((graph.batch, pos, pos + 1, true));
                }
            } else if let Some(last) = runs_heap.last_mut().filter(|r| r.0 == graph.batch) {
                last.2 = pos + 1;
                if graph.packed < prev_packed {
                    last.3 = false;
                }
            } else {
                runs_heap.push((graph.batch, pos, pos + 1, true));
            }
            prev_packed = graph.packed;
        }
        if !need_forecast && !need_survival {
            return None;
        }
        let batch_runs: &[(usize, usize, usize, bool)] = if runs_heap.is_empty() {
            &runs_stack[..runs_len]
        } else {
            &runs_heap
        };
        if elig_heap.is_empty() {
            for &(_batch, start, end, sorted) in batch_runs {
                if !sorted {
                    let slice = &mut elig_stack[start..end];
                    if slice.len() <= 32 {
                        for i in 1..slice.len() {
                            let cur = slice[i];
                            let cur_packed = self.graphs[usize::from(cur)].graph.packed;
                            let mut j = i;
                            while j > 0
                                && self.graphs[usize::from(slice[j - 1])].graph.packed > cur_packed
                            {
                                slice[j] = slice[j - 1];
                                j -= 1;
                            }
                            slice[j] = cur;
                        }
                    } else {
                        slice.sort_unstable_by_key(|&i| {
                            (self.graphs[usize::from(i)].graph.packed, i)
                        });
                    }
                }
            }
        } else {
            for &(_batch, start, end, sorted) in batch_runs {
                if !sorted {
                    let slice = &mut elig_heap[start..end];
                    if slice.len() <= 32 {
                        for i in 1..slice.len() {
                            let cur = slice[i];
                            let cur_packed = self.graphs[cur].graph.packed;
                            let mut j = i;
                            while j > 0 && self.graphs[slice[j - 1]].graph.packed > cur_packed {
                                slice[j] = slice[j - 1];
                                j -= 1;
                            }
                            slice[j] = cur;
                        }
                    } else {
                        slice.sort_unstable_by_key(|&i| (self.graphs[i].graph.packed, i));
                    }
                }
            }
        }
        let mut best_lengths = crate::mtp_cohort::InlineBuf::<
            usize,
            { crate::mtp_cohort::INLINE_WAVE_LANES },
        >::filled(live.len(), 0);
        let cost_clock = costs.map(|c| c.fresh_clock(now));
        let use_stack_elig = elig_heap.is_empty();
        let elig_stack_ref = &elig_stack[..elig_len];
        let elig_heap_ref = &elig_heap[..];
        let chosen = crate::mtp_cohort::with_cohort_families(
            live.len(),
            max_drafts,
            f64::from(policy.alpha),
            OUTPUT_TOKEN_VALUE,
            DECODE_AGE_PRICE,
            &base_ceilings,
            &skipped,
            need_forecast,
            need_survival,
            |pos, dst| lanes[live[pos]].forecast.fill_curve_into(dst),
            |pos, dst| lanes[live[pos]].survival.fill_curve_into(dst),
            |mut forecast_family, mut survival_family| {
                // Rank compact summaries; only a candidate that beats the
                // incumbent writes into `best_lengths`, and only the final
                // winner allocates `RoundPlan`.
                let mut best: Option<(
                    &NamedSpecGraph,
                    crate::mtp_cohort::ChoiceSummary,
                    Option<u64>,
                )> = None;
                let mut cost_cursor = 0usize;
                for &(_batch, start, end, _) in batch_runs.iter().rev() {
                    for pos in start..end {
                        let idx = if use_stack_elig {
                            usize::from(elig_stack_ref[pos])
                        } else {
                            elig_heap_ref[pos]
                        };
                        let named = &self.graphs[idx];
                        let graph = &named.graph;
                        // The one-lane path's three-sample gate: below it a shape is
                        // still the exploration candidate, so one cold round never
                        // prices it. The median is the nine-round cost ring.
                        let duration_us = costs.zip(cost_clock).and_then(|(costs, clock)| {
                            costs
                                .fresh_window_and_median_cursor_clock(
                                    clock,
                                    &named.name,
                                    &mut cost_cursor,
                                )
                                .filter(|&(samples, _)| samples >= ROUND_COST_MIN_SAMPLES)
                                .and_then(|(_, median)| median)
                        });
                        // An unmeasured exploration incumbent (`duration_ns == 0`)
                        // strictly outranks every measured shape in `ValueRate::compare`.
                        if duration_us.unwrap_or(0) > 0
                            && best
                                .as_ref()
                                .is_some_and(|(_, incumbent, _)| incumbent.rate.duration_ns == 0)
                        {
                            continue;
                        }
                        let cap = graph
                            .width
                            .min(graph.drafts.saturating_add(1))
                            .min(graph.packed.max(1));
                        let family = if named.device_prefix {
                            forecast_family
                                .as_deref_mut()
                                .expect("forecast family prepared for device-prefix graph")
                        } else {
                            survival_family
                                .as_deref_mut()
                                .expect("survival family prepared for host-allocated graph")
                        };
                        if let (Some(micros), Some((_, incumbent, _))) =
                            (duration_us, best.as_ref())
                        {
                            if family.upper_bound_cannot_beat(
                                graph.batch,
                                cap,
                                graph.packed,
                                micros,
                                incumbent.rate,
                            ) {
                                continue;
                            }
                        }
                        let Some(summary) =
                            family.eval_shape(graph.batch, cap, graph.packed, duration_us)
                        else {
                            continue;
                        };
                        let better = best.as_ref().is_none_or(|(other, incumbent, _)| {
                            summary
                                .rate
                                .compare(incumbent.rate)
                                .then_with(|| summary.active_count.cmp(&incumbent.active_count))
                                .then_with(|| other.graph.batch.cmp(&graph.batch))
                                .then_with(|| other.name.cmp(&named.name))
                                .is_gt()
                        });
                        if better {
                            family.write_last_lengths(named.device_prefix, &mut best_lengths);
                            best = Some((named, summary, duration_us));
                        }
                    }
                }
                best
            },
        );
        let (named, summary, duration) = chosen?;
        let mut lengths = vec![None; lanes.len()];
        let mut submitted = Vec::with_capacity(summary.active_count as usize);
        let mut total_rows = 0;
        for (&index, &length) in live.iter().zip(best_lengths.iter()) {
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
        Some((plan, summary.expected_tokens, duration))
    }

    /// Reference path retained for waves exceeding `LaneMask::CAPACITY` (512)
    /// and for differential parity tests against [`Self::select_cohort`].
    fn select_cohort_wide_fallback(
        &self,
        lanes: &[ServingLane],
        live: &[usize],
        policy: &VerificationPolicy,
        costs: Option<&RoundCosts>,
        now: std::time::Instant,
    ) -> Option<(RoundPlan, f64, Option<u64>)> {
        let max_width = self.policy_max_width(policy, false);
        let max_drafts = max_width.saturating_sub(1);
        let mut forecast_curves = CurveCache::empty();
        let mut survival_curves = CurveCache::empty();
        let mut best: Option<(&NamedSpecGraph, crate::mtp_cohort::Choice, Option<u64>)> = None;
        let forced = live
            .iter()
            .filter(|&&index| lanes[index].skipped >= crate::mtp_cohort::MAX_COHORT_SKIP_ROUNDS)
            .count();
        let mut narrowest_live_batch: Option<usize> = None;
        for named in self.graphs {
            let graph = &named.graph;
            if narrowest_live_batch.is_some_and(|narrowest| graph.batch > narrowest) {
                break;
            }
            if graph.width <= 1
                || graph.drafts == 0
                || graph.drafts > policy.draft_tokens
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
                    .min(max_width)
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

/// The reference's #823 measured-window rule over already-seeded sidecar
/// lanes. This is the code production runs below the wide floor and the code a
/// replay runs from the recorded lanes/costs, so a divergent price shows up as
/// a divergent choice rather than a re-implementation gap.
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
    if lanes
        .iter()
        .any(|lane| !lane.lane.is_finished() && lane.width_one())
    {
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
    } else if !width_one
        && (named.graph.width > max_width || named.graph.drafts > policy.draft_tokens)
    {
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
    let fresh = costs.and_then(|costs| costs.fresh_window_with_median_at(now, &named.name));
    let fresh_window = fresh.map(|(window, _)| window);
    let median_us = match fresh {
        Some((_, median)) => median,
        None => costs.and_then(|costs| costs.median_at(now, &named.name)),
    };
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
        samples: fresh_window.map_or(0, |window| window.samples),
        rate_bits: 0,
        rank_rate_bits: 0,
        class: 0,
        fresh_window: window_snapshot(fresh_window),
        rank_window: window_snapshot(
            costs.and_then(|costs| costs.rank_window_at(now, &named.name)),
        ),
        median_us,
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
            sa_extension_depth: catalog.sa_extension_depth(),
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

    #[test]
    fn select_cohort_matches_wide_fallback_bit_exact_across_catalogues_and_states() {
        let names: Vec<_> = include_str!("../../../../fixtures/mtp-catalogue-72a332e7.txt")
            .lines()
            .filter(|name| name.starts_with("packed-speculative"))
            .collect();
        let dev_catalog = packed_device_catalog(&names);
        let mut mixed_graphs: Vec<NamedSpecGraph> = dev_catalog.graphs.to_vec();
        for (i, g) in mixed_graphs.iter_mut().enumerate() {
            if i % 3 == 0 {
                g.device_prefix = false;
            }
        }
        let now = std::time::Instant::now();
        let mut warm_costs = RoundCosts::new();
        for (i, named) in dev_catalog.graphs.iter().enumerate() {
            let us = 5_000 + 100 * named.graph.packed as u64 + (i as u64 % 5) * 37;
            for _ in 0..ROUND_COST_MIN_SAMPLES {
                warm_costs.observe_at(now, &named.name, us, 4, RoundKind::Steady);
            }
        }
        let mut partial_costs = RoundCosts::new();
        for (i, named) in dev_catalog.graphs.iter().enumerate() {
            if i % 2 == 0 {
                let us = 4_800 + 95 * named.graph.packed as u64;
                for _ in 0..ROUND_COST_MIN_SAMPLES {
                    partial_costs.observe_at(now, &named.name, us, 4, RoundKind::Steady);
                }
            }
        }
        let mut small_wins_costs = RoundCosts::new();
        for named in dev_catalog.graphs.iter() {
            // Make smaller batches disproportionately fast so batch-descending
            // upper-bound pruning must NOT reject genuine smaller-batch winners.
            let us = if named.graph.batch <= 4 {
                500 + 25 * named.graph.packed as u64
            } else {
                12_000 + 400 * named.graph.packed as u64
            };
            for _ in 0..ROUND_COST_MIN_SAMPLES {
                small_wins_costs.observe_at(now, &named.name, us, 4, RoundKind::Steady);
            }
        }
        let empty_costs = RoundCosts::new();

        for (cat_idx, graphs) in [dev_catalog.graphs.as_ref(), mixed_graphs.as_slice()]
            .into_iter()
            .enumerate()
        {
            for host_staged_engram in [false, true] {
                let selection = SelectionCatalog {
                    graphs,
                    host_staged_engram,
                    prior_packed: ROUND_COST_PRIOR_PACKED,
                    decision_id: None,
                    sa_extension_depth: 0,
                };
                for &(n, alpha, skip_mode, sparse, budget) in &[
                    (2usize, 1.0f32, 0u8, false, 0usize),
                    (4, 0.6, 1, true, 32),
                    (8, 1.0, 2, false, 64),
                    (16, 0.6, 1, true, 128),
                    (32, 0.0, 0, false, 128),
                    (32, 1.0, 0, false, 128),
                    (32, 0.6, 1, false, 65),
                    (64, 1.3, 2, false, 128),
                    (72, 0.6, 1, false, 128),
                ] {
                    let admission = ember_core::mtp::Record {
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
                    let mut lanes = Vec::with_capacity(n + usize::from(sparse) * 2);
                    for i in 0..n {
                        let max_tokens = 3 + (i % 7);
                        let mut l = ServingLane::from_admission_record(
                            &admission,
                            1,
                            32,
                            10,
                            max_tokens,
                            512,
                            vec![2],
                            EosPolicy::default(),
                            1000,
                            false,
                            i % 13 == 0,
                        )
                        .unwrap();
                        l.forecast.observe_round(7, i % 8, i % 2 == 0, 1, None);
                        l.survival
                            .observe_round(7, (i + 3) % 8, i % 3 == 0, 1, None);
                        l.skipped = match skip_mode {
                            0 => 0,
                            1 => (i % 3) as u32,
                            _ => {
                                if i == 0 {
                                    crate::mtp_cohort::MAX_COHORT_SKIP_ROUNDS
                                } else {
                                    0
                                }
                            }
                        };
                        lanes.push(l);
                        if sparse && i == 1 {
                            let finished = ServingLane::from_admission_record(
                                &admission,
                                1,
                                32,
                                2,
                                1,
                                512,
                                vec![2],
                                EosPolicy::default(),
                                1000,
                                false,
                                false,
                            )
                            .unwrap();
                            assert!(finished.lane.is_finished());
                            lanes.push(finished);
                        }
                    }
                    let live: Vec<usize> = lanes
                        .iter()
                        .enumerate()
                        .filter_map(|(i, l)| (!l.lane.is_finished()).then_some(i))
                        .collect();
                    let policy = VerificationPolicy {
                        draft_tokens: 7,
                        adaptive: true,
                        max_verification_tokens: budget,
                        alpha,
                    };
                    for costs in [&warm_costs, &partial_costs, &small_wins_costs, &empty_costs] {
                        let got = selection.select_cohort(&lanes, &live, &policy, Some(costs), now);
                        let exp = selection.select_cohort_wide_fallback(
                            &lanes,
                            &live,
                            &policy,
                            Some(costs),
                            now,
                        );
                        match (got, exp) {
                            (Some((gp, ge, gd)), Some((ep, ee, ed))) => {
                                assert_eq!(
                                    gp.named.name, ep.named.name,
                                    "cat={cat_idx} n={n} alpha={alpha} skip={skip_mode}"
                                );
                                assert_eq!(gp.lengths, ep.lengths);
                                assert_eq!(gp.submitted, ep.submitted);
                                assert_eq!(gp.total_rows, ep.total_rows);
                                assert_eq!(gp.probe, ep.probe);
                                assert_eq!(ge.to_bits(), ee.to_bits());
                                assert_eq!(gd, ed);
                            }
                            (None, None) => {}
                            _ => panic!("presence mismatch cat={cat_idx} n={n} alpha={alpha}"),
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn measured_single_live_lane_expands_lengths_across_finished_peers() {
        let catalog = packed_device_catalog(&[
            "packed-speculative1x8-drafts7-tokens8",
            "packed-speculative2x8-drafts7-tokens8",
            "packed-speculative2x8-drafts7-tokens16",
        ]);
        let selection = SelectionCatalog {
            graphs: &catalog.graphs,
            host_staged_engram: false,
            prior_packed: ROUND_COST_PRIOR_PACKED,
            decision_id: None,
            sa_extension_depth: 0,
        };
        let policy = VerificationPolicy {
            draft_tokens: 7,
            adaptive: true,
            max_verification_tokens: 16,
            alpha: 1.0,
        };
        let costs = RoundCosts::new();
        let now = std::time::Instant::now();

        let make_lane = |first: u32, max_tokens: usize| {
            let admission = ember_core::mtp::Record {
                generation: 1,
                sequence: 1,
                consumed: 32,
                generated: 1,
                sampled: i64::from(first),
                status: 1,
                error: 0,
                emitted: 1,
                offered: 0,
                accepted: 0,
                copy_mask: 0,
                draft_cursor: -1,
                width: 1,
                tokens: vec![i64::from(first), -1, -1, -1, -1, -1, -1, -1],
            };
            ServingLane::from_admission_record(
                &admission,
                1,
                32,
                first,
                max_tokens,
                512,
                vec![2],
                EosPolicy::default(),
                1000,
                false,
                false,
            )
            .unwrap()
        };

        // [finished, live]: live index 1 must map to `lengths[1]` with `lengths[0] == None`.
        let finished_first = vec![make_lane(2, 1), make_lane(10, 16)];
        assert!(finished_first[0].lane.is_finished());
        assert!(!finished_first[1].lane.is_finished());
        let (plan_second, _, _) = selection
            .select(&finished_first, &policy, Some(&costs), None, now)
            .unwrap();
        assert_eq!(plan_second.submitted, vec![1]);
        assert_eq!(plan_second.lengths.len(), 2);
        assert_eq!(plan_second.lengths[0], None);
        assert_eq!(plan_second.lengths[1], Some(plan_second.total_rows));
        assert!(plan_second.total_rows >= 2);

        // [live, finished]: live index 0 must map to `lengths[0]` with `lengths[1] == None`.
        let live_first = vec![make_lane(10, 16), make_lane(2, 1)];
        let (plan_first, _, _) = selection
            .select(&live_first, &policy, Some(&costs), None, now)
            .unwrap();
        assert_eq!(plan_first.submitted, vec![0]);
        assert_eq!(plan_first.lengths.len(), 2);
        assert_eq!(plan_first.lengths[0], Some(plan_first.total_rows));
        assert_eq!(plan_first.lengths[1], None);
        assert!(plan_first.total_rows >= 2);

        // Single-lane wave keeps exact 1-element lengths without padding.
        let single = vec![make_lane(10, 16)];
        let (plan_single, _, _) = selection
            .select(&single, &policy, Some(&costs), None, now)
            .unwrap();
        assert_eq!(plan_single.submitted, vec![0]);
        assert_eq!(plan_single.lengths, vec![Some(plan_single.total_rows)]);
    }
}
