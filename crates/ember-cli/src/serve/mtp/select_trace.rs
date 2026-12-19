//! Non-wave selection kernels and their planner-ledger boundary stamps.
//!
//! The legacy/padded and deterministic/cover routers live here so they share
//! the replay's kernels (`mtp_serve::legacy_choice`, `partition_groups`) and
//! the exact pre-decision snapshots are recorded at the boundary, not inferred
//! from a selected graph name afterwards.
use super::*;

impl Serving {
    /// Record a legacy boundary whose gates choose the dense step before any
    /// plan is priced. The replay re-derives the same gate from these facts.
    fn trace_legacy_dense(&self, live: &[Live], now: std::time::Instant) {
        if !crate::planner_ledger::enabled() {
            return;
        }
        let empty: Vec<crate::mtp_serve::NamedSpecGraph> = Vec::new();
        let graphs = self
            .mtp_catalog
            .as_ref()
            .map_or(empty.as_slice(), |catalog| catalog.planning_graphs());
        let view = crate::mtp_serve::SelectionCatalog {
            graphs,
            host_staged_engram: self
                .mtp_catalog
                .as_ref()
                .is_some_and(crate::mtp_serve::SpeculativeCatalog::host_staged_engram),
            prior_packed: crate::mtp_serve::ROUND_COST_PRIOR_PACKED,
            decision_id: None,
            sa_extension_depth: self
                .mtp_catalog
                .as_ref()
                .map_or(0, crate::mtp_serve::SpeculativeCatalog::sa_extension_depth),
        };
        let trace = crate::planner_ledger::select::SelectTrace::next(
            crate::planner_ledger::select::context(),
        );
        let mask_limit = self.mtp_costs.cohort_mask_limit;
        let route = crate::planner_ledger::select::PlanRouteFacts {
            site: "legacy",
            branch: "legacy_decision",
            role: "primary",
            live: Some(live.len()),
            mask_limit,
            wide_floor: self.wide_planning_floor(mask_limit, live),
            c4: self.c4_policy_applies(live),
            wide: false,
            deterministic: self.deterministic,
            dense_decode: self.dense_decode,
            no_sidecar: live.iter().any(|lane| lane.mtp.is_none()),
            sidecar: live.iter().map(|lane| lane.mtp.is_some()).collect(),
            pinned: Vec::new(),
            dense: crate::planner_ledger::select::MtpDenseSnapshot {
                lane: live.len(),
                us: None,
                window: None,
                measured_rate_bits: None,
                rate_bits: None,
                trace: false,
            },
            forecast_prior: self.spec_forecast_prior(live.len()),
        };
        let input = crate::planner_ledger::select::build_input(
            trace.decision_id,
            &view,
            &[],
            &self.mtp_policy,
            None,
            None,
            now,
            &route,
        );
        crate::planner_ledger::select::emit_input(&input);
        let select = crate::planner_ledger::select::MtpSelect {
            decision_id: trace.decision_id,
            site: "legacy".to_string(),
            branch: "legacy_decision".to_string(),
            submitted: false,
            reason: Some("dense".to_string()),
            plan: None,
        };
        crate::planner_ledger::select::emit_select(&select, "primary");
    }

    /// The historical narrow-lane decision, with the exact round it priced.
    ///
    /// This is the #823 measured-window rule. The serving path calls it only
    /// on the **leader**, at one instant frozen for the legacy decision, and
    /// the plan carries its graph, mask and lengths to every rank. It never runs
    /// on a follower, so the 30 s TTL of one rank's table cannot make it take
    /// a packed round its peers do not.
    ///
    /// `mtp_serve::legacy_choice` is the whole selector kernel; this method
    /// only freezes its inputs, records them when the ledger is on, and maps
    /// the chosen plan back to the executor's decision type.
    pub(super) fn legacy_decision_at(
        &self,
        live: &[Live],
        now: std::time::Instant,
    ) -> LegacyDecision {
        let dense = |serving: &Serving| {
            serving.trace_legacy_dense(live, now);
            LegacyDecision::Dense
        };
        if live.len() > self.mtp_costs.cohort_mask_limit {
            return dense(self);
        }
        if live.len() < 2 || !self.mtp_policy.adaptive || self.mtp_policy.draft_tokens == 0 {
            return dense(self);
        }
        let Some(catalog) = self.mtp_catalog.as_ref() else {
            return dense(self);
        };
        let active: Vec<&Live> = live.iter().filter(|lane| !lane.done).collect();
        if active.len() < 2 {
            return dense(self);
        }
        // A lane without a sidecar needs the dense path.
        if active.iter().any(|lane| lane.mtp.is_none()) {
            return dense(self);
        }
        let prior = self.spec_forecast_prior(active.len());
        let mut lanes: Vec<crate::mtp_serve::ServingLane> = Vec::with_capacity(active.len());
        for lane in &active {
            let Some(mut serving) = lane
                .mtp
                .as_ref()
                .map(crate::mtp_serve::ServingLane::clone_for_planning)
            else {
                return LegacyDecision::Dense;
            };
            serving.seed_forecast(prior, serving.lane.generated as u32);
            lanes.push(serving);
        }
        let costs = self.serial_round_costs();
        let alternative = crate::mtp_serve::DenseAlternative {
            measured_rate: self
                .mtp_costs
                .dense
                .get(active.len())
                .and_then(crate::mtp_serve::RateWindow::rate)
                .map(f64::from),
            trace: self.trace_batch,
        };
        let ledger = crate::planner_ledger::enabled();
        let seed_us = ledger.then(|| self.dense_step_price_us(active.len()));
        let catalog_view = crate::mtp_serve::SelectionCatalog {
            graphs: catalog.planning_graphs(),
            host_staged_engram: catalog.host_staged_engram(),
            prior_packed: crate::mtp_serve::ROUND_COST_PRIOR_PACKED,
            decision_id: None,
            sa_extension_depth: catalog.sa_extension_depth(),
        };
        // Freeze the boundary's routing facts and every selector input before
        // the kernel runs. The replay reruns this same kernel on this record.
        let decision_id = if ledger {
            let trace = crate::planner_ledger::select::SelectTrace::next(
                crate::planner_ledger::select::context(),
            );
            let mask_limit = self.mtp_costs.cohort_mask_limit;
            let route = crate::planner_ledger::select::PlanRouteFacts {
                site: "legacy",
                branch: "legacy_decision",
                role: "primary",
                live: Some(live.len()),
                mask_limit,
                wide_floor: self.wide_planning_floor(mask_limit, live),
                c4: self.c4_policy_applies(live),
                wide: false,
                deterministic: self.deterministic,
                dense_decode: self.dense_decode,
                no_sidecar: active.iter().any(|lane| lane.mtp.is_none()),
                sidecar: live.iter().map(|lane| lane.mtp.is_some()).collect(),
                pinned: lanes
                    .iter()
                    .enumerate()
                    .filter(|(_, lane)| lane.width_one())
                    .map(|(position, _)| u32::try_from(position).unwrap_or(u32::MAX))
                    .collect(),
                dense: crate::planner_ledger::select::MtpDenseSnapshot {
                    lane: active.len(),
                    us: seed_us.flatten(),
                    window: None,
                    measured_rate_bits: alternative.measured_rate.map(f64::to_bits),
                    rate_bits: None,
                    trace: alternative.trace,
                },
                forecast_prior: prior,
            };
            let input = crate::planner_ledger::select::build_input(
                trace.decision_id,
                &catalog_view,
                &lanes,
                &self.mtp_policy,
                Some(&costs),
                None,
                now,
                &route,
            );
            crate::planner_ledger::select::emit_input(&input);
            Some(trace.decision_id)
        } else {
            None
        };
        let choice = crate::planner_ledger::select::suppress_trace(|| {
            crate::mtp_serve::legacy_choice(
                &catalog_view,
                &costs,
                &lanes,
                &self.mtp_policy,
                active.len(),
                alternative,
                // Ledger on: the eager snapshot value is the exact one the
                // input records. Ledger off: compute lazily, exactly as the
                // historical guard did, and only when its condition holds.
                || seed_us.unwrap_or_else(|| self.dense_step_price_us(active.len())),
                None,
                now,
            )
        });
        // Write the diagnostic only when the boot asked for it. The tokens are
        // the same decision facts the untraced path always printed.
        if alternative.trace {
            let (packed_name, expected, duration, packed_rate) = match &choice {
                crate::mtp_serve::LegacyChoice::Packed(plan, expected, duration) => (
                    plan.named.name.clone(),
                    *expected,
                    *duration,
                    duration.map(|micros| {
                        if micros == 0 {
                            0.0
                        } else {
                            expected * 1_000_000.0 / micros as f64
                        }
                    }),
                ),
                _ => ("none".to_string(), 0.0, None, None),
            };
            let width_one_name = match &choice {
                crate::mtp_serve::LegacyChoice::WidthOne(plan, _, _) => plan.named.name.clone(),
                _ => "none".to_string(),
            };
            let rate = |micros: u64, tokens: f64| {
                if micros == 0 {
                    0.0
                } else {
                    tokens * 1_000_000.0 / micros as f64
                }
            };
            let width_one_rate = costs
                .fresh_window_at(now, &width_one_name)
                .filter(|window| window.samples >= crate::mtp_serve::ROUND_COST_MIN_SAMPLES)
                .and_then(|_| costs.median_at(now, &width_one_name))
                .map(|micros| rate(micros, 1.0));
            let dense_rate = alternative.measured_rate.or_else(|| {
                if active.len() >= COHORT_PLAN_MIN_LANES
                    && (width_one_rate.is_none() || alternative.trace)
                {
                    seed_us
                        .flatten()
                        .map(|micros| rate(micros, active.len() as f64))
                } else {
                    None
                }
            });
            let packed_samples = costs
                .fresh_window_at(now, &packed_name)
                .map_or(0, |window| window.samples);
            let verdict = match &choice {
                crate::mtp_serve::LegacyChoice::Packed(..) => "packed",
                crate::mtp_serve::LegacyChoice::WidthOne(..) => "width-one",
                crate::mtp_serve::LegacyChoice::Dense => "dense",
            };
            serve_out!(
                "[ batch ] spec guard graph {} lanes {} expected {:.2} expected_lane {:.2} \
                 packed_us {} packed_tok_s {:.2} packed_samples {} width_one {} \
                 width_one_tok_s {:.2} dense_tok_s {:.2} exploration={} verdict={}",
                packed_name,
                lanes.len(),
                expected,
                expected / lanes.len().max(1) as f64,
                duration.unwrap_or(0),
                packed_rate.unwrap_or(0.0),
                packed_samples,
                width_one_name,
                width_one_rate.unwrap_or(0.0),
                dense_rate.unwrap_or(0.0),
                u8::from(duration.is_none()),
                verdict
            );
        }
        if ledger {
            let id = decision_id.expect("recorded legacy decision id");
            let select = match &choice {
                crate::mtp_serve::LegacyChoice::Dense => crate::planner_ledger::select::MtpSelect {
                    decision_id: id,
                    site: "legacy".to_string(),
                    branch: "legacy_decision".to_string(),
                    submitted: false,
                    reason: Some("dense".to_string()),
                    plan: None,
                },
                crate::mtp_serve::LegacyChoice::WidthOne(plan, value, duration) => {
                    crate::planner_ledger::select::MtpSelect {
                        decision_id: id,
                        site: "legacy".to_string(),
                        branch: "legacy_decision".to_string(),
                        submitted: true,
                        reason: Some("width_one".to_string()),
                        plan: Some(crate::planner_ledger::select::selected_plan(
                            plan, *value, *duration, None,
                        )),
                    }
                }
                crate::mtp_serve::LegacyChoice::Packed(plan, value, duration) => {
                    crate::planner_ledger::select::MtpSelect {
                        decision_id: id,
                        site: "legacy".to_string(),
                        branch: "legacy_decision".to_string(),
                        submitted: true,
                        reason: Some("packed".to_string()),
                        plan: Some(crate::planner_ledger::select::selected_plan(
                            plan, *value, *duration, None,
                        )),
                    }
                }
            };
            crate::planner_ledger::select::emit_select(&select, "primary");
        }
        match choice {
            crate::mtp_serve::LegacyChoice::Dense => LegacyDecision::Dense,
            crate::mtp_serve::LegacyChoice::WidthOne(mut plan, _, _) => {
                plan.ledger_decision = decision_id;
                LegacyDecision::WidthOne(plan)
            }
            crate::mtp_serve::LegacyChoice::Packed(mut plan, _, _) => {
                plan.ledger_decision = decision_id;
                LegacyDecision::Packed(plan)
            }
        }
    }
}

impl Serving {
    /// The sidecar-preserving deterministic partition, shared by production
    /// and the replay. `cover` selects the would-be-dense width-one cover.
    pub(crate) fn partition_cohort_plan(&self, live: &[Live], cover: bool) -> CohortPlan {
        // One 64-lane stack array per partition for C1–C64 waves; waves wider
        // than `INLINE_WAVE_LANES` spill cleanly to heap, and only a traced
        // decision materializes the Vec the JSON snapshot needs.
        let mut stack = [false; crate::mtp_cohort::INLINE_WAVE_LANES];
        let mut heap: Vec<bool> = Vec::new();
        let sidecar: &[bool] = if live.len() <= stack.len() {
            for (slot, lane) in stack.iter_mut().zip(live) {
                *slot = lane.mtp.is_some();
            }
            &stack[..live.len()]
        } else {
            heap.extend(live.iter().map(|lane| lane.mtp.is_some()));
            &heap
        };
        let empty: Vec<crate::mtp_serve::NamedSpecGraph> = Vec::new();
        let graphs = self
            .mtp_catalog
            .as_ref()
            .map_or(empty.as_slice(), |catalog| catalog.planning_graphs());
        let view = crate::mtp_serve::SelectionCatalog {
            graphs,
            host_staged_engram: self
                .mtp_catalog
                .as_ref()
                .is_some_and(crate::mtp_serve::SpeculativeCatalog::host_staged_engram),
            prior_packed: crate::mtp_serve::ROUND_COST_PRIOR_PACKED,
            decision_id: None,
            sa_extension_depth: self
                .mtp_catalog
                .as_ref()
                .map_or(0, crate::mtp_serve::SpeculativeCatalog::sa_extension_depth),
        };
        let ledger = crate::planner_ledger::enabled();
        let decision_id = if ledger {
            let trace = crate::planner_ledger::select::SelectTrace::next(
                crate::planner_ledger::select::context(),
            );
            let mask_limit = self.mtp_costs.cohort_mask_limit;
            let route_sidecar = sidecar.to_vec();
            let route = crate::planner_ledger::select::PlanRouteFacts {
                site: if cover { "cover" } else { "deterministic" },
                branch: if cover {
                    "deterministic_cover"
                } else {
                    "deterministic"
                },
                role: "primary",
                live: Some(live.len()),
                mask_limit,
                wide_floor: self.wide_planning_floor(mask_limit, live),
                c4: self.c4_policy_applies(live),
                wide: false,
                deterministic: self.deterministic,
                dense_decode: self.dense_decode,
                no_sidecar: sidecar.iter().any(|present| !*present),
                sidecar: route_sidecar,
                pinned: live
                    .iter()
                    .enumerate()
                    .filter(|(_, lane)| {
                        lane.mtp
                            .as_ref()
                            .is_some_and(crate::mtp_serve::ServingLane::width_one)
                    })
                    .map(|(position, _)| u32::try_from(position).unwrap_or(u32::MAX))
                    .collect(),
                dense: crate::planner_ledger::select::MtpDenseSnapshot {
                    lane: live.len(),
                    us: None,
                    window: None,
                    measured_rate_bits: None,
                    rate_bits: None,
                    trace: false,
                },
                forecast_prior: self.spec_forecast_prior(live.len()),
            };
            let lanes: Vec<crate::mtp_serve::ServingLane> = live
                .iter()
                .filter_map(|lane| {
                    lane.mtp
                        .as_ref()
                        .map(crate::mtp_serve::ServingLane::clone_for_planning)
                })
                .collect();
            let input = crate::planner_ledger::select::build_input(
                trace.decision_id,
                &view,
                &lanes,
                &self.mtp_policy,
                None,
                None,
                std::time::Instant::now(),
                &route,
            );
            crate::planner_ledger::select::emit_input(&input);
            Some(trace.decision_id)
        } else {
            None
        };
        let groups = crate::mtp_serve::partition_groups(&view, sidecar, &self.mtp_policy, cover);
        // Cover lanes are the sidecar subset in live order; a deterministic
        // partition indexes the full live wave.
        let lanes: Vec<CohortLane> = if cover {
            live.iter()
                .filter(|lane| lane.mtp.is_some())
                .map(|lane| CohortLane {
                    slot: lane.slot,
                    generation: cohort_generation(lane),
                    speculable: true,
                })
                .collect()
        } else {
            live.iter()
                .map(|lane| CohortLane {
                    slot: lane.slot,
                    generation: cohort_generation(lane),
                    speculable: lane.mtp.is_some(),
                })
                .collect()
        };
        let mut next_cover_row = 0;
        let mut cohort_groups: Vec<CohortGroup> = Vec::new();
        if let Some(groups) = groups {
            for group in groups {
                let mut plan = group.plan;
                let mut positions = group.positions;
                // Width-one chunks consume the filtered sidecar lanes in order.
                if cover {
                    for row in &mut positions {
                        *row = next_cover_row;
                        next_cover_row += 1;
                    }
                }
                if let Some(plan) = plan.as_mut() {
                    plan.ledger_decision = decision_id;
                }
                let kind = match group.kind {
                    crate::mtp_serve::SelectionGroupKind::Dense => CohortKind::Dense,
                    crate::mtp_serve::SelectionGroupKind::WidthOne => CohortKind::WidthOne,
                };
                cohort_groups.push(CohortGroup {
                    kind,
                    lanes: positions,
                    spec: plan,
                });
            }
        }
        if cohort_groups.is_empty() && !cover {
            cohort_groups.push(CohortGroup {
                kind: CohortKind::Dense,
                lanes: (0..lanes.len()).collect(),
                spec: None,
            });
        }
        if let Some(id) = decision_id {
            let all_dense = cohort_groups
                .iter()
                .all(|group| group.kind == CohortKind::Dense);
            let mut groups: Vec<crate::planner_ledger::select::MtpSelectedGroup> = Vec::new();
            let mut mask = crate::mtp_cohort::LaneMask::EMPTY;
            let mut lengths = vec![0usize; lanes.len()];
            let mut submitted: Vec<usize> = Vec::new();
            let mut total_rows = 0usize;
            for group in &cohort_groups {
                let positions = &group.lanes;
                let group_lengths: Vec<_> = match &group.spec {
                    Some(plan) => plan.lengths.iter().map(|v| v.unwrap_or(0)).collect(),
                    None => vec![1; positions.len()],
                };
                let rows = group_lengths.iter().sum::<usize>();
                let group_mask = crate::planner_ledger::select::lane_mask_from_positions(positions);
                mask |= group_mask;
                total_rows += rows;
                for (row, &position) in positions.iter().enumerate() {
                    if let Some(length) = group_lengths.get(row) {
                        lengths[position] = *length;
                    }
                }
                let submitted_positions = if group.spec.is_some() {
                    submitted.extend_from_slice(positions);
                    positions.clone()
                } else {
                    Vec::new()
                };
                groups.push(crate::planner_ledger::select::MtpSelectedGroup {
                    kind: match group.kind {
                        CohortKind::Dense => "dense".to_string(),
                        CohortKind::Packed => "packed".to_string(),
                        CohortKind::WidthOne => "width_one".to_string(),
                    },
                    graph: group.spec.as_ref().map(|p| p.named.name.clone()),
                    mask: group_mask,
                    lengths: group_lengths,
                    submitted: submitted_positions,
                    total_rows: rows,
                });
            }
            let first = groups.first();
            let select = crate::planner_ledger::select::MtpSelect {
                decision_id: id,
                site: if cover { "cover" } else { "deterministic" }.to_string(),
                branch: if cover {
                    "deterministic_cover"
                } else {
                    "deterministic"
                }
                .to_string(),
                submitted: !all_dense,
                reason: Some(if all_dense { "dense" } else { "partition" }.to_string()),
                plan: if all_dense {
                    None
                } else {
                    Some(crate::planner_ledger::select::MtpSelectedPlan {
                        kind: first
                            .map(|group| group.kind.clone())
                            .unwrap_or_else(|| "dense".to_string()),
                        graph: first.and_then(|group| group.graph.clone()),
                        mask,
                        lengths,
                        submitted,
                        total_rows,
                        value_bits: 0,
                        expected_bits: 0,
                        duration_us: None,
                        rate_bits: 0,
                        groups,
                    })
                },
            };
            crate::planner_ledger::select::emit_select(&select, "primary");
        }
        CohortPlan {
            lanes,
            groups: cohort_groups,
            priced: false,
            pricing_trace: None,
            device_window: false,
        }
    }
}
