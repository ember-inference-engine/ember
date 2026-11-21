//! Cover/plan report/submit, retirement, restore/demote and begin/vote wave; moved out of `serve.rs` unchanged (wave 0).
use super::*;

/// The next step's plan, submitted while the current speculative round is on
/// the device.
///
/// The host-boundary redesign runs the board rendezvous and the plan decision
/// in the round's own device window. That is legal because the report the plan
/// decides from is boundary state, not the round's outcome: lane membership,
/// pages, prefixes and arms are fixed before the launch, while the timing
/// tables and acceptance are allowed to lag one round. The plan is installed
/// when it is prepared so the successor's own round plan reads the installed
/// world tables; the next boundary consumes it without a second rendezvous.
///
/// The record is kept only while the facts it was decided from still hold.
/// [`Serving::submit_step_plan`] uses it when the step, generation, live slots
/// and page-exhaustion set match, and otherwise drops it and submits a fresh
/// board round. A dropped projection costs one plan, never a different plan:
/// the board key it consumed was read by every rank at prepare time, so the
/// next key is the next step on every rank. If a rank cannot reach the
/// prepare, it also does not consume that key; the world then asks for
/// different keys and the board aborts the wave typed rather than pairing two
/// cohorts. The path fails closed; it does not fall back to a local plan.
pub(crate) struct PreparedStepPlan {
    pub(crate) plan: std::sync::Arc<crate::launch_plan::StepPlan>,
    pub(crate) step: u64,
    pub(crate) generation: u64,
    /// Live physical slots, in admission order, that the report priced.
    pub(crate) slots: Vec<i64>,
    /// The page-exhaustion decision the report carried.
    pub(crate) pool_exhausted: std::collections::BTreeSet<i64>,
}

impl Serving {
    /// The package's decode graph for this many lanes: the smallest declared
    /// `decodeN` with `N >= lanes`, else the largest. A `decode1` walk bakes one
    /// lane; running it with `live_rows > 1` leaves every lane after the first
    /// uncomputed, which showed up as a lane repeating its first token.
    pub(crate) fn decode_graph_for(&self, lanes: usize) -> Option<String> {
        decode_graph_for(&self.contracts.model, lanes)
    }

    /// The graph a prefetched dense step launches. A padded policy uses the
    /// covering width from [`padded_launch_graph`], which ignores
    /// `--decode-exclude-widths`; the cover prefetches its single-launch cover
    /// (a decomposition has no one graph to enqueue ahead of the step, so the
    /// prefetch is skipped); every other wave uses the exact-lane lookup.
    pub(crate) fn dense_prelaunch_graph(&self, lanes: usize) -> Option<String> {
        if self.decode_wave.cover() {
            let launches = self.cover_launches(lanes);
            return match launches.as_slice() {
                [one] => decode_graph_for(&self.contracts.model, one.width),
                _ => None,
            };
        }
        if !self.decode_wave.padded() {
            return self.decode_graph_for(lanes);
        }
        padded_launch_graph(
            &self.contracts.model,
            lanes,
            self.decode_wave,
            &self.decode_exclude,
        )
    }

    /// The cover launches for `lanes` live rows from the current cost table.
    pub(crate) fn cover_launches(&self, lanes: usize) -> Vec<crate::decode_cover::CoverLaunch> {
        cover_launches_with(
            &self.contracts.model,
            lanes,
            &self.decode_exclude,
            &self.decode_costs,
        )
    }

    /// The world gate's batch fingerprint for `lives` live rows.
    ///
    /// It carries the facts the launch plan depends on: the total lane count,
    /// the dense launch group list the package's `decodeN` ladder selects, and
    /// the physical request slots the wave stages. Two ranks that admit 32 and
    /// 31 lanes therefore compute different fingerprints even when both are
    /// legal batches, and two ranks that hold the same *count* over different
    /// slots (one lane replaced by another) are different shapes too — the
    /// slot set is what decides which request row a launch writes, not the
    /// lane count.
    pub(crate) fn wave_fingerprint(&self, lives: &[Live]) -> Result<BatchFingerprint> {
        let lanes = lives.len();
        // A per-lane wave launches `decode1` once per lane; vote that shape so
        // the gate compares the plan the rank will actually run, not the
        // `decodeN` ladder the batched arm would have used.
        let planned = self
            .current_plan
            .as_ref()
            .map(|plan| plan.groups())
            .unwrap_or_default();
        let planned = if self.decode_wave.per_lane() {
            Vec::new()
        } else if self.decode_wave.padded() {
            if planned.len() == 1 {
                planned
            } else {
                Vec::new()
            }
        } else if self.decode_wave.cover() {
            // A padded cover's widths sum above the lane count (16 over 5
            // rows), so the partition check is the plan's rows matching this
            // rank's slots, not their sum. A plan that does not name a staged
            // row cannot be voted: the step fails typed instead of voting a
            // locally priced shape.
            match self.planned_cover_launches(lives) {
                Some(Ok(launches)) => launches.iter().map(|launch| launch.width).collect(),
                Some(Err(error)) => return Err(error.into()),
                None => Vec::new(),
            }
        } else if planned.iter().sum::<usize>() == lanes {
            planned
        } else {
            Vec::new()
        };
        // The plan's cover is the world's; the local policy is only the
        // pre-plan (admission) vote and the single path.
        let groups = if !planned.is_empty() {
            planned
        } else if self.decode_wave.per_lane() {
            vec![1; lanes]
        } else if self.decode_wave.cover() {
            // Only a boot with no step plan prices here: the admission vote
            // before the first plan of a wave, and a single-path request. The
            // table is the seed table, so this vote is a boot-time constant on
            // every rank.
            self.cover_launches(lanes)
                .iter()
                .map(|launch| launch.width)
                .collect()
        } else {
            decode_graph_groups_with(
                &self.contracts.model,
                lanes,
                self.decode_wave,
                &self.decode_exclude,
            )
        };
        let slots: Vec<i64> = lives.iter().map(|lane| lane.slot).collect();
        Ok(BatchFingerprint::new_with_slots(lanes, &groups, &slots))
    }

    /// Whether this rank owns the timing-derived inputs of a step.
    ///
    /// Dense/speculative costs and acceptance are measured from launches, and
    /// a launch's wall time is rank-local. Only rank 0 observes; every rank
    /// receives the leader's table in the step plan.
    pub(crate) fn is_leader(&self) -> bool {
        self.rank == 0
    }

    /// The cover this rank would launch for `lives` (plus the joining lanes a
    /// cover must also name), as the plan's groups. Empty for `serial`/`per-lane`,
    /// where each lane is its own launch and the policy is boot-wide.
    ///
    /// `cover` names widths *and* rows: one padded group per launch the cost
    /// table chose, so a `decode16` over 5 live rows reports `width 16` with 5
    /// slots and a decomposition reports its exact groups. A joining lane can
    /// finish its prefill inside this boundary and take part in the decode; it
    /// is in the report's lane set, so the cover names it too and the plan does
    /// not have to fall back to a rank-local shape for it. `plan_cover` keeps
    /// the leader's list after the lane/retire decision, and
    /// `StepPlan::cover_launches` is what the decode path stages — a follower's
    /// local table never decides a gated launch.
    pub(crate) fn planned_cover(
        &self,
        lives: &[Live],
        joining: &[Live],
    ) -> Vec<crate::launch_plan::CoverGroup> {
        use crate::launch_plan::CoverGroup;
        if lives.is_empty() && joining.is_empty()
            || !matches!(
                self.decode_wave,
                DecodeWave::Batched | DecodeWave::Padded | DecodeWave::Cover
            )
        {
            return Vec::new();
        }
        let mut slots: Vec<i64> = lives.iter().map(|lane| lane.slot).collect();
        if self.decode_wave.cover() {
            slots.extend(joining.iter().map(|lane| lane.slot));
        }
        if self.decode_wave.padded() || self.decode_wave.cover() {
            slots.sort_unstable();
        }
        if self.decode_wave.cover() {
            let launches = self.cover_launches(slots.len());
            if launches.iter().map(|launch| launch.live).sum::<usize>() != slots.len() {
                return Vec::new();
            }
            let mut cover = Vec::with_capacity(launches.len());
            let mut start = 0usize;
            for launch in launches {
                let end = start.saturating_add(launch.live);
                cover.push(CoverGroup {
                    slots: slots[start..end].to_vec(),
                    width: launch.width,
                });
                start = end;
            }
            return cover;
        }
        let sizes = decode_graph_groups_with(
            &self.contracts.model,
            lives.len(),
            self.decode_wave,
            &self.decode_exclude,
        );
        if self.decode_wave.padded() {
            let Some(&width) = sizes.first() else {
                return Vec::new();
            };
            return vec![CoverGroup { slots, width }];
        }
        if sizes.iter().sum::<usize>() != slots.len() {
            return Vec::new();
        }
        let mut cover = Vec::with_capacity(sizes.len());
        let mut start = 0usize;
        for width in sizes {
            let end = start.saturating_add(width);
            cover.push(CoverGroup {
                slots: slots[start..end].to_vec(),
                width,
            });
            start = end;
        }
        cover
    }

    /// Build this rank's step report. Every field is either a world input the
    /// plan will AND/min, or a leader-only timing table.
    ///
    /// `prices_prefill` is true only for a report submitted **before** the
    /// prefills it prices (the wave start). A boundary report is submitted
    /// after its joiners' prefills, so it prices none.
    pub(crate) fn plan_report(
        &mut self,
        lives: &[Live],
        joining: &[Live],
        step: u64,
        prices_prefill: bool,
        pool_exhausted: &std::collections::BTreeSet<i64>,
    ) -> crate::launch_plan::StepReport {
        use crate::launch_plan::{LaneReport, StepReport};
        // A lane this rank cannot fund takes no successor launch and is not
        // prefetched: the plan ends it (on every rank) at this boundary.
        let eligible: Vec<&Live> = lives
            .iter()
            .filter(|lane| dense_lane_survives_next(lane) && !pool_exhausted.contains(&lane.slot))
            .collect();
        let prefetch_graph = if eligible.is_empty() {
            None
        } else {
            self.dense_prelaunch_graph(eligible.len())
        };
        let prefetch_allowed = prefetch_graph
            .as_deref()
            .is_some_and(|graph| self.dense_lookahead_possible(&eligible, graph));
        let arm_cohort = (lives.len() + joining.len()).max(1);
        // A report that prices a prefill chooses the arm those prefills run:
        // the leader's table, steered by the probe cadence. A report that
        // prices none is a decode step, and its aggregate arm is the floor of
        // the lanes' own arms. The per-lane truth is reported in each
        // `LaneReport`: `live.mtp` is the sidecar the lane's own prefill
        // installed, and the speculative rounds read the state block that
        // prefill wrote, so a dense-prefilled lane is `Dense` and a
        // spec-prefilled lane is `Speculative` even when a dense joiner makes
        // the cohort mixed. No lane may inherit an arm from
        // the measured tables that its prefill did not write.
        let (arm, arm_reason) = if prices_prefill {
            match self.arm_for(arm_cohort).map(|(mut arm, mut reason)| {
                // Only a wave-start report precedes the prefills it prices, so
                // only it may charge the cadence; a follower never probes and
                // the leader's pick travels in the plan.
                if self.is_leader() {
                    if let Some(sample) = self.mtp_costs.take_probe(arm_cohort, arm) {
                        arm = sample;
                        reason = match sample {
                            crate::mtp_serve::SpecArm::Speculative => {
                                crate::mtp_serve::ArmReason::ProbeSpeculative
                            }
                            crate::mtp_serve::SpecArm::Dense => {
                                crate::mtp_serve::ArmReason::ProbeDense
                            }
                        };
                    }
                }
                (arm, reason)
            }) {
                Some((arm, reason)) => (Some(arm), Some(reason)),
                None => (None, None),
            }
        } else if self.mtp_catalog.is_some() {
            // The decode lanes were already prefilled. Their sidecars are the
            // one fact that says which arm their state block was written for;
            // the measured tables price a *future* prefill, not this step.
            // `Dense` unless the step is one lone sidecar lane.
            let speculative = wave_runs_spec(lives);
            (
                Some(if speculative {
                    crate::mtp_serve::SpecArm::Speculative
                } else {
                    crate::mtp_serve::SpecArm::Dense
                }),
                Some(crate::mtp_serve::ArmReason::Prefilled),
            )
        } else {
            (None, None)
        };
        // What each lane's own launch will run. A report that prices a prefill
        // says what arm those prefills take; a decode report reads the sidecar
        // its prefill installed, and a joining lane has already been prefilled
        // when its boundary report is submitted, so its sidecar is the fact.
        let lane_arm = |lane: &Live| {
            if self.mtp_catalog.is_none() {
                None
            } else if prices_prefill {
                arm
            } else {
                // A staged MTP ladder was selected through the speculative
                // branch of `prefill_stage_ladder`; its sidecar is installed
                // when the last rung runs. Reporting it dense here would let a
                // restored join's first decode step inherit the dense floor
                // and never launch a speculative round. `state_arm` keeps the
                // prefill fact after `demote_dense_wave` drops the sidecar for
                // the decode arm: the lane runs dense but its state block is
                // still the speculative prefill's.
                Some(
                    if lane.mtp.is_some()
                        || lane.mtp_prefill.is_some()
                        || lane.state_arm == StateArm::Speculative
                    {
                        crate::mtp_serve::SpecArm::Speculative
                    } else {
                        crate::mtp_serve::SpecArm::Dense
                    },
                )
            }
        };
        // The MTP state a staged ladder will restore, in the shape the plan
        // agrees across ranks.
        let mtp_state = |lane: &Live| {
            lane.mtp_prefill.as_ref().map(|state| {
                let (start, end) = state
                    .reports
                    .get(state.next)
                    .map(|report| (report.prompt_start, report.prompt_end))
                    .unwrap_or((state.prompt_len, state.prompt_len));
                crate::launch_plan::MtpState {
                    state_slot: state.state_slot,
                    execution_rows: state.execution_rows,
                    engram_rows: state.engram_rows.get(state.next).copied().unwrap_or(0),
                    positions: (start, end),
                }
            })
        };
        // The ladder's own span, which the plan adjusted before staging. A
        // completed lane keeps the admission field (the two agree for a dense
        // restore).
        let lane_prefix = |lane: &Live| {
            lane.mtp_prefill
                .as_ref()
                .map_or(lane.resume.prefix_len, |state| state.resume.prefix_len)
        };
        let mut lanes = std::collections::BTreeMap::new();
        let mut ready_decode = 0;
        for lane in lives {
            ready_decode += usize::from(!lane.done && lane.pending >= 0);
            lanes.insert(
                lane.slot,
                LaneReport {
                    live: true,
                    retire: lane.gone,
                    lost: lane.failure.is_some(),
                    pool_exhausted: pool_exhausted.contains(&lane.slot),
                    prefix_len: lane_prefix(lane),
                    prefetch: prefetch_allowed
                        && dense_lane_survives_next(lane)
                        && !pool_exhausted.contains(&lane.slot),
                    arm: lane_arm(lane),
                },
            );
        }
        // A joining lane is not in this decode step yet, but its presence (and
        // a disconnect it already observed) must be world-agreed now: the plan
        // either keeps prefilling it on every rank or retires it on every rank.
        for lane in joining {
            lanes.entry(lane.slot).or_insert(LaneReport {
                live: true,
                retire: lane.gone,
                lost: lane.failure.is_some(),
                // A joining lane is still prefilling on its admission lease;
                // growth starts at the boundary after it enters the decode set.
                pool_exhausted: false,
                prefix_len: lane_prefix(lane),
                prefetch: false,
                arm: lane_arm(lane),
            });
        }
        // A dense boot has no timing table to plan: the fields stay `None` so
        // the per-step plan carries no ~38 KiB cost-table copy on the common
        // path. An MTP boot is the only producer, and only its leader's table
        // is read. The report carries the leader's **live** table
        // (`measured_round_costs`), which the plan installs on every rank as
        // the world table; a rank's own copy is never a plan input.
        let (costs, round_costs, acceptance) = if self.mtp_catalog.is_some() {
            (
                Some(self.mtp_costs.with_width_model(&self.mtp_round_costs)),
                Some(self.measured_round_costs.clone()),
                Some(self.mtp_acceptance),
            )
        } else {
            (None, None, None)
        };
        // A wave-start report is the only one that precedes the prefills it
        // prices, so it is the step-0 report: it also carries the restore each
        // lane actually reserved. The plan decides the restore from those
        // reservations in the same round that plans step 0, so admission never
        // takes a second, differently keyed rendezvous.
        //
        // Every later boundary report carries the lanes **it admitted**, for
        // the same reason: a joining lane's reservation is the input the plan
        // agrees on (or demotes), and its ladder is already staged from it. A
        // missing entry would read as a miss and demote a world-wide hit.
        let admission = {
            let mut report = crate::launch_plan::AdmissionReport::default();
            if prices_prefill {
                for lane in lives {
                    // The physical request slot, not the position in this
                    // vector: the step-0 plan retires a gone lane before the
                    // demotion, and a position would shift every later lane's
                    // key.
                    let key = crate::launch_plan::LaneKey::new(self.generation, lane.slot as usize);
                    let prefix = lane_prefix(lane);
                    report.hits.insert(key, (prefix > 0).then_some(prefix));
                    report.mtp.insert(key, mtp_state(lane));
                }
            }
            for lane in joining {
                let key = crate::launch_plan::LaneKey::new(self.generation, lane.slot as usize);
                let prefix = lane_prefix(lane);
                report.hits.insert(key, (prefix > 0).then_some(prefix));
                report.mtp.insert(key, mtp_state(lane));
            }
            report
        };
        // A joining lane's next rung is the unit the step plan prices. The
        // report carries the whole prompt and the restored span so the leader
        // can classify the lane and name the exact window every rank stages;
        // an empty ladder is `next: None` and the plan only decides that the
        // lane is ready.
        let mut prefill = std::collections::BTreeMap::new();
        for lane in joining {
            // One staging shape for both ladders: a dense `PrefillState` and a
            // staged MTP ladder each expose the next rung's absolute window.
            // An MTP lane that already completed its ladder has no staged
            // state and reports `launched` from its sidecar's install.
            let window = |report: &crate::contract_stage::Report| {
                let tokens = report.prompt_end.saturating_sub(report.prompt_start);
                crate::launch_plan::PrefillWindow {
                    start: report.prompt_start,
                    end: report.prompt_end,
                    cost_us: crate::continuous::prefill_launch_cost_us(tokens),
                }
            };
            let mut ahead = [None; crate::launch_plan::PREFILL_AHEAD_RUNGS];
            let (next, launched) = if let Some(state) = lane.mtp_prefill.as_ref() {
                (state.reports.get(state.next).map(window), state.next)
            } else {
                // The dense ladder also names the rungs behind the next one,
                // so the plan can order a slice of consecutive rungs.
                if let Some(state) = lane.prefill.as_ref() {
                    for (slot, report) in ahead
                        .iter_mut()
                        .zip(state.reports.iter().skip(state.next + 1))
                    {
                        *slot = Some(window(report));
                    }
                }
                (
                    lane.prefill
                        .as_ref()
                        .and_then(|state| state.reports.get(state.next))
                        .map(window),
                    lane.prefill.as_ref().map_or(0, |state| state.next) + lane.mtp_launches,
                )
            };
            prefill.insert(
                lane.slot,
                crate::launch_plan::PrefillReport {
                    prompt_len: lane.ids.len(),
                    prefix_len: lane_prefix(lane),
                    next,
                    ahead,
                    launched,
                    mtp: mtp_state(lane),
                    held: lane.holds_world_fact(),
                    waited_us: u64::try_from(lane.started.elapsed().as_micros())
                        .unwrap_or(u64::MAX),
                },
            );
        }
        // Every rank publishes its ordered wide-lane facts so the plan can
        // vote the partition on identical order, identity and ceilings, not on
        // the leader's set alone. A joiner is not in this decode set: the plan
        // asks for one fallback round after the ladder lands, and that round
        // reports the actual lanes. A prefill-pricing report publishes the
        // boot's mask mode but no wide facts (it runs no decode step).
        let mask_limit = if self.mtp_catalog.is_some()
            && self.mtp_policy.adaptive
            && self.mtp_policy.draft_tokens != 0
        {
            self.mtp_costs.cohort_mask_limit
        } else {
            0
        };
        // The opt-in profile is a separate complete-decision range: only its
        // explicit priced widths. It never lifts `mask_limit`, so widths one
        // to four keep the shipped legacy mask and every unpriced width
        // (including five to seven) takes the stock ordinary dense path with
        // its stock admission rule, not a mask-wide dense wrapper.
        let profile_wide = self.wide_profile_contains(lives.len());
        // Include a lone lane: every rank must admit the leader's carried
        // speculative length before staging. Above every carried range no
        // mask/profile vote is needed.
        let wide = if ((1..=mask_limit).contains(&lives.len()) || profile_wide) && !prices_prefill {
            Some(crate::launch_plan::WideReport {
                lanes: lives
                    .iter()
                    .map(|lane| crate::launch_plan::WideLaneReport {
                        slot: lane.slot,
                        generation: super::mtp::cohort_generation(lane),
                        speculable: lane.mtp.is_some(),
                        width_one: lane
                            .mtp
                            .as_ref()
                            .is_some_and(crate::mtp_serve::ServingLane::width_one),
                        ceiling: super::mtp::cohort_lane_ceiling(lane, &self.mtp_policy),
                    })
                    .collect(),
            })
        } else {
            None
        };
        // The `< 8` legacy decision is a multi-lane rule; a lone lane's round
        // is `spec_round`, validated against the same ordered facts. A profile
        // boot never carries it at five to seven lanes: that range is the
        // profile's ordinary-dense decision.
        let legacy_round = if self.is_leader()
            && wide.is_some()
            && lives.len() >= 2
            && lives.len() < super::mtp::COHORT_PLAN_MIN_LANES
            && !profile_wide
            && joining.is_empty()
        {
            self.legacy_round_plan(lives, std::time::Instant::now())
                .map(std::sync::Arc::new)
        } else {
            None
        };
        let wide_width = profile_wide
            || (self.mtp_wide_profile.is_none()
                && (super::mtp::COHORT_PLAN_MIN_LANES..=mask_limit).contains(&lives.len()));
        StepReport {
            generation: self.generation,
            step,
            lanes,
            prefetch_allowed,
            prefetch_graph,
            cover: self.planned_cover(lives, joining),
            costs,
            round_costs,
            spec_round: self.spec_report_round(lives, joining),
            wide_round: (self.is_leader()
                && wide.is_some()
                && wide_width
                && joining.is_empty()
                && pool_exhausted.is_empty()
                && lives
                    .iter()
                    .all(|l| !l.gone && !l.done && l.failure.is_none()))
            .then(|| {
                self.projected_wide
                    .as_ref()
                    .filter(|(generation, next, plan)| {
                        *generation == self.generation && *next == step && plan.matches(lives)
                    })
                    .map(|(_, _, plan)| std::sync::Arc::clone(plan))
                    .or_else(|| self.wide_cohort_plan(lives).map(std::sync::Arc::new))
            })
            .flatten(),
            legacy_round,
            wide,
            fallback_round: false,
            mask_limit,
            wide_profile: self.wide_profile_tag(),
            ready_decode: if prices_prefill && joining.is_empty() {
                0 // These rows still have to prefill.
            } else {
                ready_decode
            },
            prefill_priced: prices_prefill,
            acceptance,
            backing_pages: self.backed_pages(),
            arm,
            arm_reason,
            arm_cohort: Some(arm_cohort),
            admission,
            // The facts travel with the lane, not in a serving-wide slot-keyed
            // set: a lane that leaves before the plan cannot retire the next
            // request that reuses its slot.
            restore_refused: lives
                .iter()
                .chain(joining.iter())
                .filter(|lane| lane.sink.holds(LaneFact::RestoreRefused))
                .map(|lane| lane.slot)
                .collect(),
            checkpoints_refused: lives
                .iter()
                .chain(joining.iter())
                .filter(|lane| lane.sink.holds(LaneFact::CheckpointRefused))
                .map(|lane| lane.slot)
                .collect(),
            prefill,
        }
    }

    /// The one speculative round the leader will stage at this step.
    ///
    /// Only the leader decides it, from its live table (`measured_round_costs`)
    /// and the lane's own state; the plan carries the graph, width and lengths
    /// to every rank, so a follower's table or sidecar cannot name a different
    /// rung. This is the **decision**, not the staged path's eligibility: a
    /// frame the boot probe found outcome-dependent, a lane pinned to width
    /// one, and a lane whose widest rung does not fit its remaining budget all
    /// still have a legal round the grouped serial path runs. Only a lane the
    /// planner has no legal round for (a finished lane, a joiner, no captured
    /// shape) returns `None`; the mask then fails closed before a rank prices
    /// its own substitute. The pipeline checks the frame and pin facts
    /// separately in [`Self::spec_pipeline_round_refusal`].
    fn spec_report_round(
        &self,
        lives: &[Live],
        joining: &[Live],
    ) -> Option<crate::mtp_serve::RoundPlan> {
        if !self.is_leader() || !joining.is_empty() || lives.len() != 1 {
            return None;
        }
        let lane = &lives[0];
        if lane.gone || lane.done || lane.failure.is_some() {
            return None;
        }
        let catalog = self.mtp_catalog.as_ref()?;
        self.spec_round_plan_for(catalog, lane, &self.measured_round_costs)
            .ok()
    }

    /// Submit this rank's report and install the world's plan. One rendezvous
    /// per step inside a world; the pure planner on a single rank.
    pub(crate) fn submit_step_plan(
        &mut self,
        lives: &[Live],
        joining: &[Live],
        step: u64,
        prefill: bool,
        pool_exhausted: &std::collections::BTreeSet<i64>,
    ) -> Result<std::sync::Arc<crate::launch_plan::StepPlan>> {
        // The speculative round staged its successor's plan while the round was
        // on the device. Install that one when the facts it priced still hold:
        // same step, same wave, same ordered live slots, same page-exhaustion
        // decision, and no joiner (a joiner was not in the report). Anything
        // else drops the projection and takes a fresh board round; every rank
        // read the projection's key at prepare time, so the fresh round still
        // uses the next key on every rank.
        let prices_prefill = prefill && joining.is_empty();
        self.spec_prepared_step_used = false;
        if !prices_prefill && joining.is_empty() {
            if let Some(prepared) = self.prepared_step_plan.take() {
                let slots: Vec<i64> = lives.iter().map(|lane| lane.slot).collect();
                let usable = prepared.step == step
                    && prepared.generation == self.generation
                    && prepared.slots == slots
                    && prepared.pool_exhausted == *pool_exhausted
                    && prepared.plan.step == step
                    // The plan priced its round from the lane state before the
                    // previous round committed; a round the commit has made
                    // too long must be re-priced by a fresh board. The plan
                    // can carry a round with no staged frame, so the check
                    // reads the plan, not only `spec_staged`.
                    && self.prepared_step_plan_fits(&prepared.plan, lives);
                if usable {
                    // `prepare_step_plan` installed this plan and its tables
                    // when it decided it; re-installing would print the plan
                    // trace twice and re-broadcast nothing. The stager took
                    // the plan's lone-lane round to stage the successor while
                    // the previous round was on the device; this boundary must
                    // name it again, or the masked lone-lane guard reads no
                    // carried round and aborts the world.
                    self.spec_round = prepared.plan.spec_round.clone();
                    self.spec_prepared_step_used = true;
                    self.stretch_step = 0;
                    self.stretch_steps = prepared.plan.stretch_steps.max(1);
                    return Ok(prepared.plan);
                }
                if std::env::var("EMBER_TRACE_PLAN").is_ok() {
                    serve_out!(
                        "[  plan  ] rank {} discarded the prepared step {} for step {} \
                         (wave {} slots {:?} exhausted {:?})",
                        self.rank,
                        prepared.step,
                        step,
                        self.generation,
                        slots,
                        pool_exhausted,
                    );
                }
            }
        }
        // One ordered plan stream per wave: a cohort no front tagged would take
        // a plan key the tagged wave never reaches, and the board (which keys
        // rounds by ordinal only) would pair two different cohorts. Refuse it
        // before the key is consumed.
        if let Some(refusal) =
            untagged_cohort_refusal(self.rank_world().as_deref(), self.generation)
        {
            return Err(refusal.into());
        }
        // Only a plan submitted before a prefill can price that prefill, and
        // the wave-start report is the only one: it names the slots it prices.
        // A boundary plan is submitted after its joiners' prefills, so it
        // prices none and must not let a later request inherit its arm from a
        // reused slot.
        let report = self.plan_report(lives, joining, step, prices_prefill, pool_exhausted);
        self.projected_wide = None;
        self.planned_prefill_slots = if prices_prefill {
            lives.iter().map(|lane| lane.slot).collect()
        } else {
            std::collections::BTreeSet::new()
        };
        self.plan_seq = self.plan_seq.wrapping_add(1);
        let key = self.plan_seq;
        let plan = match self.rank_world() {
            Some(world) => world.plan_step(self.rank, key, report)?,
            None => std::sync::Arc::new(crate::launch_plan::plan_step(&[report])),
        };
        // The decision is shared, so every rank sees the same typed refusal.
        // Fail the step before any launch rather than install a plan whose
        // cover the decode path would have to price locally.
        if let Some(failure) = plan.failure.clone() {
            return Err(anyhow::Error::new(failure).context(format!("launch plan step {step}")));
        }
        self.install_step_plan(&plan);
        // A new boundary starts its own decode-step ordinal; a prepared plan
        // installed during the previous round does not touch it.
        self.stretch_step = 0;
        self.stretch_steps = plan.stretch_steps.max(1);
        Ok(plan)
    }

    /// Submit the one fallback plan round the boundary plan asks for.
    ///
    /// A report cannot know the decode set its step will launch when it
    /// carries joiners or a retirement (a joiner can land its last rung in
    /// this boundary, and a retired lane is gone before the decode), or when
    /// it is a wave-start report that priced prefills. Rather than trim the
    /// already-priced partition (an unpriced graph/length change) or let each
    /// rank re-price locally, every rank enters this round at the plan's
    /// flag. The leader prices the **actual** lanes at the instant each
    /// decision freezes; the plan carries that partition verbatim.
    ///
    /// A changing boundary can skip this board if enough rows are already
    /// decoding to rule out any narrow outcome. The fallback report itself
    /// cannot request another round.
    pub(crate) fn submit_fallback_plan(
        &mut self,
        lives: &[Live],
        step: u64,
    ) -> Result<std::sync::Arc<crate::launch_plan::StepPlan>> {
        if let Some(refusal) =
            untagged_cohort_refusal(self.rank_world().as_deref(), self.generation)
        {
            return Err(refusal.into());
        }
        let mut report =
            self.plan_report(lives, &[], step, false, &std::collections::BTreeSet::new());
        report.fallback_round = true;
        self.plan_seq = self.plan_seq.wrapping_add(1);
        let key = self.plan_seq;
        let plan = match self.rank_world() {
            Some(world) => world.plan_step(self.rank, key, report)?,
            None => std::sync::Arc::new(crate::launch_plan::plan_step(&[report])),
        };
        if let Some(failure) = plan.failure.clone() {
            return Err(
                anyhow::Error::new(failure).context(format!("fallback launch plan step {step}"))
            );
        }
        // The fallback plan's cover/prefetch/wide decision is for the actual
        // post-join/post-retire rows, so it must be the plan the decode path,
        // `wave_fingerprint` and the dense Cover executor read. Install it
        // fully, but keep the outer stretch ordinal fields: the fallback plan
        // prices one decode step, not the boundary's whole stretch.
        let stretch_step = self.stretch_step;
        let stretch_steps = self.stretch_steps;
        self.install_step_plan(&plan);
        self.stretch_step = stretch_step;
        self.stretch_steps = stretch_steps;
        self.fallback_round = false;
        Ok(plan)
    }

    /// Submit the next step's plan while the current speculative round runs,
    /// and install it for that successor's own round plan.
    ///
    /// The report is boundary state — membership, prefixes, arms, pages — not
    /// this round's completion record, so it can be decided without waiting
    /// for the sync. The timing tables and acceptance it carries are the
    /// leader's last broadcast, which lags this round by one step; that is the
    /// same lag the board already has, and the next fresh board round carries
    /// the new sample.
    ///
    /// The projection covers exactly `lives`; it cannot include an unobserved
    /// admission. A membership change discards it. Preparing the CPU plan
    /// does not authorize an upload to a frame the current launch still reads.
    pub(crate) fn prepare_step_plan(
        &mut self,
        lives: &[Live],
        step: u64,
        pool_exhausted: &std::collections::BTreeSet<i64>,
    ) -> Result<std::sync::Arc<crate::launch_plan::StepPlan>> {
        if let Some(refusal) =
            untagged_cohort_refusal(self.rank_world().as_deref(), self.generation)
        {
            return Err(refusal.into());
        }
        let report = self.plan_report(lives, &[], step, false, pool_exhausted);
        self.plan_seq = self.plan_seq.wrapping_add(1);
        let key = self.plan_seq;
        let plan = match self.rank_world() {
            Some(world) => world.plan_step(self.rank, key, report)?,
            None => std::sync::Arc::new(crate::launch_plan::plan_step(&[report])),
        };
        if let Some(failure) = plan.failure.clone() {
            return Err(anyhow::Error::new(failure).context(format!("launch plan step {step}")));
        }
        self.install_step_plan(&plan);
        self.planned_prefill_slots.clear();
        if self.spec_inflight {
            self.spec_boundary_prepares = self.spec_boundary_prepares.saturating_add(1);
        }
        self.spec_prepared_step_used = false;
        self.prepared_step_plan = Some(PreparedStepPlan {
            plan: std::sync::Arc::clone(&plan),
            step,
            generation: self.generation,
            slots: lives.iter().map(|lane| lane.slot).collect(),
            pool_exhausted: pool_exhausted.clone(),
        });
        Ok(plan)
    }

    /// Install the world-agreed tables and plan the decode path reads.
    fn install_step_plan(&mut self, plan: &std::sync::Arc<crate::launch_plan::StepPlan>) {
        if let Some(costs) = plan.costs {
            self.mtp_costs = costs;
        }
        if let Some(round_costs) = plan.round_costs.clone() {
            self.mtp_round_costs = round_costs;
        }
        self.spec_round = plan.spec_round.clone();
        // The wide partition is a one-step decision carried by the plan; a
        // plan that names none clears the previous boundary's.
        self.wide_round = plan.wide_round.clone();
        self.legacy_round = plan.legacy_round.clone();
        self.fallback_round = plan.fallback_round;
        if let Some(acceptance) = plan.acceptance {
            self.mtp_acceptance = acceptance;
        }
        if std::env::var("EMBER_TRACE_PLAN").is_ok() {
            // The plan is the ordered launch list a receipt reads: graph names,
            // rows, checkpoints and the successor. Printed once per rank so a
            // divergence is visible as four different lines, not as a gate
            // timeout.
            let launches = plan.launches(|width| decode_graph_for(&self.contracts.model, width));
            serve_out!(
                "[  plan  ] rank {} wave {} step {} lanes {:?} prefixes {:?} retire {:?} \
                 arm {:?} arms {:?} reason {} launches {launches:?} work {:?}",
                self.rank,
                plan.generation,
                plan.step,
                plan.lanes,
                plan.prefixes,
                plan.retire,
                plan.arm,
                plan.arms,
                plan.arm_reason
                    .map_or("none", crate::mtp_serve::ArmReason::as_str),
                plan.work,
            );
        }
        self.current_plan = Some(std::sync::Arc::clone(plan));
    }

    /// Gather the wave's client state, then submit step 0.
    ///
    /// The order is the invariant: `start_batch_streams` commits each SSE
    /// header and observes a client that already hung up. That `gone` fact is
    /// a report input, so the step-0 plan can retire the lane on every rank
    /// before any rank stages its prefill. Submitting the plan first let the
    /// gone rank skip the lane's ladder while its peers ran `init1`/`restore1`
    /// and the suffix; the peers then waited at a launch gate the gone rank
    /// would never reach (the replay-5 split).
    pub(crate) fn submit_wave_step_zero(
        &mut self,
        lives: &mut [Live],
    ) -> Result<std::sync::Arc<crate::launch_plan::StepPlan>> {
        start_batch_streams(lives, self.sse_keepalive);
        self.submit_step_plan(lives, &[], 0, true, &std::collections::BTreeSet::new())
    }

    /// End every lane the plan retired at this boundary. A lane is retired
    /// when it is not in the plan's live set (one rank finished or lost it) or
    /// when a rank reported a client event for it. The callback runs before
    /// the step's launches, so no rank launches a shape another cannot pair.
    ///
    /// This applies with a prefetch in flight too. The in-flight launch was
    /// emitted under the previous plan and cannot be undone, but a lane it
    /// names is fenced by `finish_lane` (`fence_prefetch_naming` waits on that
    /// launch's event before the lane's pages are returned), and every launch
    /// ordered by *this* plan already excludes the lane. Deferring the
    /// on `dense_inflight.is_none()` kept a lane one rank lost alive
    /// on its peers for the whole steady state, because a prefetch is in flight
    /// on every step: the plan's cover was then rejected and the gate aborted
    /// the world.
    ///
    /// A lane one rank lost is answered with the typed `lane_retired` frame on
    /// the ranks that still hold it. A lane whose restore/init row one rank
    /// refused is retired on every rank with the rank-independent
    /// [`WorldRestoreRefused`]; the refused rank ran the same suffix launches
    /// its peers ran but published none of their output. A lane the
    /// pool could not fund is ended at length on every rank with
    /// `ember.finish_detail: "kv_pool_pages_exhausted"`; its siblings keep
    /// decoding. A client event is none of these: there is no one to answer, so
    /// the lane finalizes without a terminal error.
    pub(crate) fn retire_planned_lanes(
        &mut self,
        lanes: &mut Vec<Live>,
        first_error: &mut Option<anyhow::Error>,
        plan: &crate::launch_plan::StepPlan,
    ) {
        let mut keep = Vec::with_capacity(lanes.len());
        for mut lane in std::mem::take(lanes) {
            if plan.retires(lane.slot) || !plan.launches_lane(lane.slot) {
                match plan.retire_reason(lane.slot) {
                    Some(crate::launch_plan::RetireReason::Lost) if lane.failure.is_none() => {
                        lane.failure = Some(anyhow::Error::new(LaneRetired::new(lane.slot)));
                    }
                    // One rank read its restore/init row back as another
                    // request's. The refusing rank kept its ladder lockstep and
                    // suppressed the refused state's output, but a suffix rung
                    // on that state can still leave a lane-local failure (a
                    // sampler that published nothing, for example). The world
                    // decision is the answer: it replaces any such local
                    // failure, so every rank writes the same terminal bytes.
                    Some(crate::launch_plan::RetireReason::RestoreRefused) => {
                        lane.failure =
                            Some(anyhow::Error::new(WorldRestoreRefused { slot: lane.slot }));
                        // The world refused this lane's restore, so the
                        // checkpoint it read cannot stay advertised on any
                        // rank. Losing it on the refusing rank alone would let
                        // that rank report a shorter surviving ancestor while
                        // its peers report the longer hit; the plan requires
                        // equal spans. Invalidate the chain everywhere. The
                        // entry is pinned by this lane, so the whole chain is
                        // poisoned now and removed when the lane releases.
                        self.invalidate_prefix_entry(
                            lane.resume.prefix_slot,
                            "the world refused the lane's restore",
                        );
                    }
                    // The world's pool could not fund this lane's next page.
                    // done-not-stopped is the renderer's "length" arm; the
                    // detail names the cause on the buffered and SSE bodies.
                    Some(crate::launch_plan::RetireReason::PoolExhausted)
                        if lane.failure.is_none() =>
                    {
                        lane.stopped = false;
                        lane.finish_detail = Some("kv_pool_pages_exhausted");
                        self.metrics.kv_pool_growth_ended =
                            self.metrics.kv_pool_growth_ended.saturating_add(1);
                        serve_err!(
                            "[  warn  ] KV pool. lane slot {} ends at length: the world cannot \
                             fund its next page ({} pages leased on this rank)",
                            lane.slot,
                            lane.pages.len()
                        );
                    }
                    // The plan's client event is world-wide: the request has no
                    // reader left, on every rank. The rank that observed the
                    // hang-up writes nothing; a peer that did not observe it
                    // used to write a truncated success tail, and the world
                    // front compared those bytes as a lane divergence. Mark the
                    // lane gone so the finalizer suppresses the tail on every
                    // rank, exactly like the observing rank.
                    Some(crate::launch_plan::RetireReason::Client) => {
                        lane.gone = true;
                    }
                    _ => {}
                }
                // The plan is the authority for this lane: whatever rank-local
                // fact it carried has now been applied (a retirement cannot be
                // carried past this point), so the finalizer may write the one
                // rank-independent answer.
                lane.sink.release_all();
                lane.done = true;
                if let Some(held) = self.finish_lane(lane, first_error) {
                    keep.push(held);
                }
            } else {
                keep.push(lane);
            }
        }
        *lanes = keep;
    }

    /// Apply the step plan's checkpoint decision and clear the refusals it
    /// already carries.
    ///
    /// The reporting rank dropped its own `cache_boundary` when it read the
    /// refused row; every other rank drops it here, at the next ordered step
    /// plan, before the lane's finalizer can publish the entry. The metric is
    /// counted once per rank: a rank that already suppressed locally has a
    /// zero boundary and is skipped. A refused snapshot that moved a reuse
    /// hit's own row also poisons that entry here, but the poison path holds
    /// its lease while the lane still reads it: the entry is dropped only when
    /// the lane releases, so no page returns to the pool under a live launch.
    pub(crate) fn apply_planned_refusals(
        &mut self,
        plan: &crate::launch_plan::StepPlan,
        lives: &mut [Live],
        joining: &mut [Live],
    ) {
        for &slot in &plan.checkpoints_refused {
            for lane in lives.iter_mut().chain(joining.iter_mut()) {
                if lane.slot != slot {
                    continue;
                }
                // Every rank clears the boundary the plan suppressed, not only
                // the rank that read the refused row. That rank already dropped
                // its own boundary and counted the refusal when it observed it;
                // a peer still names it and counts it here, once.
                let peer_named_it = lane.cache_boundary != 0;
                lane.cache_boundary = 0;
                // A peer refused the split snapshot that may have written this
                // hit's own row. Mark the entry unusable on this rank too, in
                // the same step plan, so no admission can select it. The
                // invalidation only poisons it while the lane still holds a
                // read lease (`invalidate_prefix_entry`): dropping the entry
                // here would return its prefix pages to the pool under a live
                // launch and zero the tag the next decode checks. The lane's
                // release retires the poisoned entry.
                if lane.resume.prefix_len > 0 {
                    self.invalidate_reused_row(
                        lane.resume.prefix_slot,
                        lane.resume.snapshot_slot,
                        "a peer refused the split snapshot writing its reused row",
                    );
                }
                lane.sink.release(LaneFact::CheckpointRefused);
                if peer_named_it {
                    self.metrics.prefix_refused_snapshots =
                        self.metrics.prefix_refused_snapshots.saturating_add(1);
                    let total = self.metrics.prefix_refused_snapshots;
                    self.note_prefix_refusal(format!(
                        "[  warn  ] Prefix.  lane {slot} suppressed its snapshot checkpoint \
                         because a peer refused one; no rank stores it \
                         (ember_prefix_refused_snapshots_total={total})"
                    ));
                }
            }
        }
        // A restore refusal is a retirement: the plan has spoken, so the lane
        // is released to write its one rank-independent terminal frame in
        // `retire_planned_lanes`. The boundary is dropped here as well so a
        // finalizer reached later can never store the refused snapshot.
        for &slot in &plan.restore_refused {
            for lane in lives
                .iter_mut()
                .chain(joining.iter_mut())
                .filter(|lane| lane.slot == slot)
            {
                lane.cache_boundary = 0;
                lane.sink.release(LaneFact::RestoreRefused);
            }
        }
    }

    /// The plan's cover, when it partitions the current live set in the order
    /// the decode path stages it. `None` keeps the local policy's groups.
    pub(crate) fn planned_groups(&self, live: &[Live]) -> Option<Vec<usize>> {
        let plan = self.current_plan.as_ref()?;
        if plan.cover.is_empty() {
            return None;
        }
        let slots: Vec<i64> = live.iter().map(|lane| lane.slot).collect();
        let planned: Vec<i64> = plan
            .cover
            .iter()
            .flat_map(|group| group.slots.iter().copied())
            .collect();
        if planned != slots {
            return None;
        }
        if self.decode_wave.padded() {
            return plan.cover.first().map(|group| vec![group.width]);
        }
        let groups = plan.groups();
        (groups.iter().sum::<usize>() == live.len()).then_some(groups)
    }

    /// The plan's cover as launch records for this rank's staged rows.
    ///
    /// The cover path stages ascending physical slots. `None` means this rank
    /// has no step plan (the single path); a plan that exists but whose cover
    /// does not name a staged row is [`CoverFailure`], not a local re-pricing.
    pub(crate) fn planned_cover_launches(
        &self,
        live: &[Live],
    ) -> Option<Result<Vec<crate::decode_cover::CoverLaunch>, crate::launch_plan::CoverFailure>>
    {
        let plan = self.current_plan.as_ref()?;
        let mut slots: Vec<i64> = live.iter().map(|lane| lane.slot).collect();
        slots.sort_unstable();
        Some(plan.cover_launches(&slots))
    }

    /// The cover launches the dense decode path stages for `live`.
    ///
    /// One function, so the plan and the boot table are never read from two
    /// places: a plan names the rows and widths, and only a boot with no step
    /// plan (the single path) prices the seed table. A plan whose cover does
    /// not name a staged row fails the step typed instead of falling back to
    /// this rank's table.
    pub(crate) fn dense_cover_launches(
        &self,
        live: &[Live],
    ) -> Result<Vec<crate::decode_cover::CoverLaunch>, crate::launch_plan::CoverFailure> {
        match self.planned_cover_launches(live) {
            Some(planned) => planned,
            None => Ok(self.cover_launches(live.len())),
        }
    }

    /// The installed world, or the one a four-rank test injected.
    ///
    /// Production reads the process-global `rank_group::installed()` exactly as
    /// before. The test seam exists because a four-rank serving test cannot
    /// install that singleton without changing every other test in the binary.
    pub(crate) fn rank_world(&self) -> Option<std::sync::Arc<crate::rank_group::RankWorld>> {
        #[cfg(test)]
        if let Some(world) = &self.test_world {
            return Some(Arc::clone(world));
        }
        crate::rank_group::installed()
    }

    /// Publish this rank's liveness at a plan-boundary-visible seam.
    ///
    /// A rank that is admitting or prefilling a large cohort cannot submit its
    /// step/admission report; the plan board now waits for progress rather
    /// than a clock. Every call proves this rank is alive, so its peers keep
    /// the boundary open instead of failing the wave after 30 s. A rank that
    /// stops calling this (a dead device, a panicked thread) is what the
    /// no-progress bound still catches.
    pub(crate) fn note_plan_progress(&self) {
        if let Some(world) = self.rank_world() {
            world.progress(self.rank);
        }
    }

    /// Apply one state-transfer launch's verdict to the lane.
    ///
    /// A local boot (or a one-device world) keeps the rank-local decision:
    /// a recoverable static-slice restore refills, every other refusal ends
    /// the lane. A cross-rank world carries the refusal in this rank's **next
    /// step report** instead of taking a second rendezvous:
    ///
    /// * an init/restore refusal does **not** stop this rank's ladder. The
    ///   rank keeps running exactly the launches the current plan names, so
    ///   its launch sequence stays lockstep with its peers, and records
    ///   [`LaneFact::RestoreRefused`] on the lane's sink. That hold gates
    ///   every client-visible route the lane has (delta, final body, terminal
    ///   error, completion choice and usage), so the remaining rungs stage and
    ///   launch but publish nothing. The fact is a field of the lane, and the
    ///   next step plan retires the lane on every rank with
    ///   [`crate::launch_plan::RetireReason::RestoreRefused`]. No rank decodes
    ///   or publishes the refused state, the siblings keep their own steps,
    ///   and the world refusal wins over any suffix-local failure the refused
    ///   state produced.
    /// * a snapshot refusal drops this rank's checkpoint boundary immediately
    ///   and reports the lane. The next step plan suppresses the checkpoint on
    ///   every rank before the lane's finalizer, so `prefix_store` cannot
    ///   publish an entry a peer refused; the ladder continues and the turn
    ///   loses its checkpoint, not its answer. The entry a
    ///   reuse hit moved is poisoned, but its lease is held: the lane may
    ///   still decode from its pages, and the entry is dropped only when the
    ///   lane's release retires it.
    ///
    /// Both decisions travel in the step plan every rank already enters. There
    /// is no admission board a rank can reach before or after a peer's step
    /// round, and no rank-local refusal can change the launch sequence.
    pub(crate) fn apply_state_transfer_decision(
        &mut self,
        live: &mut Live,
        cohort: usize,
        report: &crate::contract_stage::Report,
        kind: u64,
        refusal: Option<StateTransferRefusal>,
    ) -> Result<TransferDecision> {
        let cross_rank = self.rank_world().is_some_and(|world| world.degree() > 1);
        if let Some(refusal) = refusal {
            if !self.world || !cross_rank {
                let action = self.refuse_batch_state_transfer(live, report, kind, refusal)?;
                if action == BatchTransferAction::Replan {
                    // Re-stage after the decision, outside this launch's state:
                    // a refusal ends the old ladder and the replacement starts
                    // at token 0.
                    self.prefill_stage_ladder(live, cohort)?;
                }
                return Ok(TransferDecision::Stop);
            }
        }
        if self.world && cross_rank {
            if kind == crate::contract_stage::kind::SNAPSHOT {
                if let Some(refusal) = refusal {
                    // A checkpoint no rank may store. `0` is the existing
                    // "this turn has no checkpoint" boundary: neither
                    // `prefix_store` nor the hit extension can name the row.
                    // A later accepted snapshot may set a fresh boundary.
                    live.cache_boundary = 0;
                    // A reuse hit's split snapshot may have rewritten the
                    // entry's own row. Mark the entry unusable now, but do not
                    // release its pages: the lane keeps decoding from its
                    // staged prefix pages, and `invalidate_prefix_entry`
                    // poisons a live reader instead of dropping its lease. The
                    // next step plan carries the same invalidation to every
                    // peer; each lane's release retires the poisoned entry
                    // when the lane ends.
                    if live.resume.prefix_len > 0 {
                        self.invalidate_reused_row(
                            live.resume.prefix_slot,
                            live.resume.snapshot_slot,
                            "a split snapshot writing its reused row was refused",
                        );
                    }
                    live.sink.hold(LaneFact::CheckpointRefused);
                    self.metrics.prefix_refused_snapshots =
                        self.metrics.prefix_refused_snapshots.saturating_add(1);
                    let total = self.metrics.prefix_refused_snapshots;
                    self.note_prefix_refusal(format!(
                        "[  warn  ] Prefix.  lane {} refused a snapshot checkpoint: \
                         {refusal}; the next step plan suppresses it on every rank \
                         (ember_prefix_refused_snapshots_total={total})",
                        live.slot
                    ));
                }
                return Ok(TransferDecision::Continue);
            }
            if let Some(refusal) = refusal {
                // The lane's state is not this request's, but the launch
                // sequence is: stopping here would make this rank skip a rung
                // its peers run (the gate then times out at the suffix). Keep
                // the ladder lockstep, publish nothing from the refused state
                // (the sink's hold gates every route), and let the next step
                // plan retire the lane on every rank.
                if live.sink.hold(LaneFact::RestoreRefused) {
                    if live.resume.prefix_len > 0 {
                        self.metrics.prefix_refused_restores += 1;
                        self.invalidate_prefix_entry(
                            live.resume.prefix_slot,
                            "refused restore completion record",
                        );
                    }
                    let what = if kind == crate::contract_stage::kind::INIT {
                        "init"
                    } else {
                        "restore"
                    };
                    serve_err!(
                        "[  warn  ] Prefix.  lane {} refused a {what} state transfer: \
                         {refusal}; the next step plan retires the lane on every rank \
                         (ember_prefix_refused_restores_total={})",
                        live.slot,
                        self.metrics.prefix_refused_restores
                    );
                }
                return Ok(TransferDecision::Continue);
            }
        }
        Ok(TransferDecision::Continue)
    }

    /// Write one refused-checkpoint line, retaining it for a CPU test.
    pub(crate) fn note_prefix_refusal(&mut self, line: String) {
        #[cfg(test)]
        self.prefix_refusal_log.push(line.clone());
        serve_err!("{line}");
    }

    /// Count one world miss: a join's reserved hit this rank demoted to a full
    /// prefill because the world did not agree on the span.
    ///
    /// This is the session cache's silent performance cliff. It is a
    /// transition, counted where the demotion actually runs
    /// ([`Self::demote_wave_hit`] and [`Self::apply_planned_restage`] after a
    /// successful [`Self::restage_demoted_join`]), not where a plan names it: a
    /// lane a rank never named is retired `Lost` and never prefills, and a
    /// re-stage deferred by the in-flight dense step keeps the same decision on
    /// two boundaries. Counting the plan would count both twice.
    /// 3286). One boot-log line every [`SESSION_WORLD_MISS_LOG_EVERY`]
    /// occurrences keeps the default log quiet while a one-shot replay still
    /// reports the total.
    pub(crate) fn note_world_miss(&mut self, slot: i64) {
        let before = self.metrics.session_world_misses;
        self.metrics.session_world_misses = before.saturating_add(1);
        let total = self.metrics.session_world_misses;
        crate::serve_log::trace_world_miss(self.rank, self.generation, slot, total);
        // One line per N occurrences, even when one wave crosses more than one
        // boundary: compare the bucket before and after this join's count.
        if total / SESSION_WORLD_MISS_LOG_EVERY != before / SESSION_WORLD_MISS_LOG_EVERY {
            serve_out!(
                "[ session ] world miss: 1 request that a rank could restore ran a full \
                 prefill because the world did not agree (total {total} world misses)"
            );
        }
    }

    /// Apply the admission plan to the lanes this rank admitted: a lane the
    /// world refused is demoted to a fresh miss before any prefill launch.
    /// Every rank executes the resulting restore, not the one its own cache
    /// offered.
    pub(crate) fn apply_wave_restore(
        &mut self,
        mut lives: Vec<Live>,
        plan: &crate::launch_plan::AdmissionPlan,
    ) -> std::result::Result<Vec<Live>, (anyhow::Error, Vec<Live>)> {
        use crate::launch_plan::LaneKey;
        let mut index = 0usize;
        while index < lives.len() {
            // A demoted hit takes a fresh admission and a full page window;
            // publish it per lane before the next plan round can wait.
            self.note_plan_progress();
            let slot = lives[index].slot;
            // The plan's key is the physical slot, which survives the
            // step-0 retirement of a sibling; the vector position does not.
            let decision = plan.restore(LaneKey::new(self.generation, slot as usize));
            let current =
                (lives[index].resume.prefix_len > 0).then_some(lives[index].resume.prefix_len);
            match (decision, current) {
                (Some(Some(len)), Some(current)) if len == current => {
                    index += 1;
                }
                (Some(Some(len)), None) => {
                    // The plan may only name a restore every rank reserved. A
                    // rank without it is a planning bug, and launching either
                    // ladder would corrupt the world: fail typed before any
                    // prefill.
                    let error = anyhow::anyhow!(
                        "the admission plan ordered a {len}-token restore for lane {slot} \
                         but this rank reserved none"
                    );
                    return Err((error, lives));
                }
                (None | Some(None), None) => {
                    index += 1;
                }
                (None | Some(None) | Some(Some(_)), Some(_)) => {
                    let lane = lives.remove(index);
                    match self.demote_wave_hit(lane, &mut lives) {
                        Ok(lane) => {
                            lives.insert(index, lane);
                            index += 1;
                        }
                        Err(error) => return Err((error, lives)),
                    }
                }
            }
        }
        Ok(lives)
    }

    /// Turn a reserved hit into the miss every rank will run: return the source
    /// pin and the snapshot row, take a fresh admission with `allow_hit=false`
    /// and lease the fresh window. Called before any prefill launch, so no
    /// device state has read the old restore.
    ///
    /// The fresh admission is keyed by the lane's **physical slot** (`lane.slot`),
    /// not by its position in `lives`: retirement leaves holes, and the epoch
    /// this admission issues must advance the row the device gates, never a
    /// sibling's.
    pub(crate) fn demote_wave_hit(
        &mut self,
        mut lane: Live,
        siblings: &mut [Live],
    ) -> Result<Live> {
        let slot = lane.slot as usize;
        self.prefix_abandon(
            lane.prefix_ticket.take(),
            lane.resume.prefix_slot,
            lane.resume.snapshot_slot,
        );
        let page_base = lane.resume.page_base;
        let admission = self
            .prefix_admit(
                PrefixRoute::ChatCompletions,
                siblings,
                slot,
                &lane.ids,
                lane.budget,
                lane.streaming,
                lane.reasoning_expected,
                &[],
                false,
                PrefixOwnership::Batch {
                    lane: slot,
                    max_batch: self.max_batch,
                    page_rebinding_measured: true,
                },
                page_base,
                false,
            )
            .map_err(|PrefixNoRow| anyhow::Error::new(SnapshotCapacity))?;
        lane.resume = admission.resume;
        lane.checkpoint_arm = admission.checkpoint_arm;
        lane.prefill_cohort = 1;
        lane.prefix_ticket = admission.ticket;
        lane.prefix_view = admission.view;
        lane.cache_boundary = 0;
        lane.prefix_tag = 0;
        lane.pages.clear();
        lane.pool_lease = None;
        if self.kv_pool.is_none() {
            let ceiling = self.lane_page_ceiling(slot);
            let ids = std::mem::take(&mut lane.ids);
            let leased =
                self.lease_admission(siblings, &ids, lane.budget, &mut lane.resume, ceiling);
            lane.ids = ids;
            leased?;
        }
        self.note_world_miss(lane.slot);
        Ok(lane)
    }

    /// Name the wave every following gated launch belongs to.
    ///
    /// The gate compares this generation with the peers' at every barrier, so a
    /// rank that is still in wave N when a peer has moved to wave N+1 fails
    /// typed instead of pairing the two. Untagged dispatches (a direct client
    /// on a rank's own port) use [`UNTAGGED_WAVE`]: every rank that serves such
    /// a request carries the same generation, so the ordinal still separates
    /// them.
    pub(crate) fn begin_wave(&mut self, generation: u64) {
        // The wave names every gated launch and every step plan key. A plan
        // from the previous wave is not valid for the new one.
        self.generation = generation;
        self.current_plan = None;
        // A new wave has no previous round to inherit a decode gap from.
        if let Some(trace) = self.round_trace.as_mut() {
            trace.reset();
        }
        // A launch's graph is consumed by its drain; a fenced launch's entry
        // would otherwise outlive the wave it was named for.
        self.dense_launch_graphs.clear();
        // A wave that aborted between a read and its commit leaves the
        // post-sync guard half-open. The next wave starts a fresh round.
        self.spec_post_sync_tail = PostSyncTail::default();
        self.spec_next_step = None;
        self.spec_prepared_step_used = false;
        // No launch in this wave will run a successor staged for the previous
        // one. Fence it here: the armed Engram ticket must leave the delivery
        // FIFO head and the serving stream must be ordered after its queued
        // H2D copies before the new wave stages anything over those planes.
        self.abandon_prepared_successor();
        // A fenced successor's host bytes outlive the copies a previous wave
        // queued. Reap the ones the staging event proves consumed; the rest
        // stay owned until a later boundary or the drop.
        self.reap_fenced_specs();
        // A round the previous wave's plan named is not valid for this one;
        // the new wave's step-0 plan names its own (or none).
        self.spec_round = None;
        self.wide_round = None;
        self.legacy_round = None;
        self.fallback_round = false;
        self.stretch_step = 0;
        self.stretch_steps = 1;
        self.projected_wide = None;
        // A refused row belongs to the lane that read it. A wave starts with
        // fresh lanes, so its step-0 report cannot inherit a previous wave's
        // fact: the facts live on the `Live`, not in a serving-wide set.
        // A CPU replay has no world and no launch gate; the same call is a
        // no-op on a real context without a gate attached.
        #[cfg(test)]
        if self.s.session.is_none() {
            return;
        }
        self.s.cuda.set_launch_generation(generation);
    }

    /// Vote on one wave's admitted/refused set at the world gate before any
    /// launch. Every rank calls this exactly once per wave; a rank that refused
    /// or admitted a different cohort votes a different fingerprint and gets the
    /// typed `ShapeMismatch` immediately. A rank that skips the vote (or makes
    /// one its peers do not) shifts its launch ordinal and gets the typed
    /// `IdentityMismatch` at the next barrier. Outside a world the gate is
    /// absent and this is a no-op.
    pub(crate) fn vote_wave(&mut self, fingerprint: BatchFingerprint) -> Result<()> {
        // A cohort no front tagged has no peers in the world's ordered launch
        // stream: its vote can never pair, and the gate parks until the
        // deadline and poisons every rank. Refuse before any
        // entry, on every boot, so the decision is testable without a device.
        if let Some(refusal) =
            untagged_cohort_refusal(self.rank_world().as_deref(), self.generation)
        {
            return Err(refusal.into());
        }
        // A CPU replay has no world and no launch gate; the same call is a no-op
        // on a real context without a gate attached. SIM4 installs a
        // thread-local hook so the replay drives the real gate and records the
        // vote in the rank's ordered launch sequence.
        #[cfg(test)]
        if self.s.session.is_none() {
            if let Some(result) = crate::serve::sim4::gate_vote(self, fingerprint) {
                return result;
            }
            return Ok(());
        }
        self.s.cuda.wait_launch_gate("vote", fingerprint)
    }

    /// Vote the cohort a settlement leaves behind before the step can launch.
    ///
    /// [`Self::decode_step_ready`] votes a changed live set before its first
    /// launch, but the prefetched path returns into
    /// [`Self::drain_dense_inflight`] before that vote, and the drain's
    /// successor prefetch launches under `launch_fingerprint`. Without this, a
    /// rank-local `-1` settles one lane and then prefetches N-1 rows under the
    /// old N-lane fingerprint: a peer that still holds the lane prefetches N
    /// rows under the same fingerprint, so the gate sees one shape while the
    /// ranks run different cohorts.
    pub(crate) fn vote_settled_cohort(&mut self, live: &[Live]) -> Result<()> {
        let fingerprint = self.wave_fingerprint(live)?;
        if self.launch_fingerprint != Some(fingerprint) {
            self.vote_wave(fingerprint)?;
            self.launch_fingerprint = Some(fingerprint);
        }
        Ok(())
    }

    /// Vote a pre-cohort failure before returning it. A rank that fails before
    /// the admission vote must still meet its peers at the gate: if they
    /// admitted a cohort, the refused(0) shape is a typed mismatch and the world
    /// fails closed instead of leaving them to wait out the launch deadline.
    /// If every rank failed the same way, the refusal vote releases and the
    /// failure stays lane-local.
    pub(crate) fn fail_before_wave_admission(&mut self, error: anyhow::Error) -> BatchFailure {
        match self.vote_wave(BatchFingerprint::refused(0)) {
            Ok(()) => BatchFailure::Lane(error),
            Err(gate) => BatchFailure::Wave(gate.context(format!(
                "a peer reached wave admission while this rank failed first: {error:#}"
            ))),
        }
    }
}
