//! Width-one cover for a package with no dense decode graphs.
//!
//! A package exported speculative-only (`ignition export --mtp-only`) declares
//! no `decode`/`decodeN` graph. Every step the scheduler would have run dense
//! (a lane past the cohort mask, a lane without a sidecar, a boundary that
//! carried no wide plan, the legacy/wide planners' dense groups) reaches
//! [`Serving::decode_dense_wave`]; on such a package that entry runs the lanes
//! through the reference's `speculative{B}x1` instead, the mechanism upstream
//! helios uses for an mtp-only catalog (`docs/design/mtp-only-packages.md`).
//! A host-stop lane is not pinned to this cover: it speculates at full width
//! on the priced wide round (`!ServingLane::width_one_graph`).
use super::*;

/// The typed failure a lane without draft state gets on a package that has no
/// dense graph to step it. Admission routes every servable request to the
/// speculative arm, so this names a lane that lost its sidecar, never a
/// request the boot accepted and then could not run.
fn stranded_lane_error(slot: i64) -> anyhow::Error {
    anyhow::anyhow!(
        "slot {slot} has no draft state, and this package has no dense decode graphs to \
         step it (it was exported for speculative decoding only)"
    )
}

/// Why a wave runs the unpriced cover instead of one priced wide round: the
/// `[ round ]` line's `cover=` token (`round_trace.rs`). The first matching
/// reason wins, in the order the wide gate (`plan_wide_round`, the step plan's
/// `wide_round`) refuses them.
pub(crate) fn cover_reason(live: &[Live], mask_limit: usize, wide_floor: usize) -> &'static str {
    if live.iter().any(|lane| lane.mtp.is_none()) {
        "no_sidecar"
    } else if live.iter().any(|lane| {
        lane.mtp
            .as_ref()
            .is_some_and(crate::mtp_serve::ServingLane::width_one_graph)
    }) {
        "graph_pin"
    } else if live.len() > mask_limit {
        "over_mask"
    } else if live.len() == 1 {
        "lone"
    } else if live.len() < wide_floor {
        "below_floor"
    } else {
        "unplanned"
    }
}

impl Serving {
    /// [`cover_reason`] for this boot's cohort mask and wide-planning floor.
    pub(in crate::serve) fn wave_cover_reason(&self, live: &[Live]) -> &'static str {
        let mask_limit = self.mtp_costs.cohort_mask_limit;
        cover_reason(live, mask_limit, self.wide_planning_floor(mask_limit, live))
    }

    /// Whether a lane structurally pins its round to width one: a lane with
    /// no speculative sidecar or a sidecar already pinned to width one (a
    /// grammar, the serial `suppressed_retry` rule, or `force_width_one`).
    /// Host-stop lanes are not pinned and speculate at full width.
    ///
    /// `ServingLane::width_one` is the one predicate the serial partition
    /// reads, so the pin is world-replicated lane state, not a per-rank guess.
    pub(crate) fn lane_pins_spec_width_one(lane: &Live) -> bool {
        lane.mtp
            .as_ref()
            .is_none_or(crate::mtp_serve::ServingLane::width_one)
    }

    /// The cover one would-be-dense step runs on a package with no dense
    /// decode graphs: width-one groups over every lane that carries a sidecar,
    /// in wave order (which every rank shares), plus the positions of the lanes
    /// that carry none. The plan's lanes are the sidecar lanes only; it is
    /// unpriced, so no wide dispatch is reported for it.
    ///
    /// `None` when no width-one graph can hold the sidecar lanes.
    pub(crate) fn width_one_cover_plan(&self, live: &[Live]) -> Option<(CohortPlan, Vec<usize>)> {
        let stranded: Vec<usize> = (0..live.len())
            .filter(|&position| live[position].mtp.is_none())
            .collect();
        // The same partition kernel a replay runs: sidecar lanes keep their
        // width-one continuations, dense lanes are reported as stranded.
        let plan = self.partition_cohort_plan(live, true);
        // With a catalogue, an empty sidecar subset is a valid empty cover:
        // the caller must finish the stranded lanes individually.
        if plan.groups.is_empty() && (!plan.lanes.is_empty() || self.mtp_catalog.is_none()) {
            return None;
        }
        Some((plan, stranded))
    }

    /// Run one would-be-dense step at width one (`decode_dense_wave` on a
    /// package with no dense decode graphs). A lane with no sidecar finishes
    /// with a typed failure instead of reaching a launch that does not exist.
    pub(in crate::serve) fn decode_width_one_cover(
        &mut self,
        live: &mut Vec<Live>,
        trace_step: i64,
    ) -> Result<Vec<Live>> {
        let Some((plan, stranded)) = self.width_one_cover_plan(live) else {
            anyhow::bail!(
                "this package has no dense decode graphs, and no speculative width-one graph \
                 covers {} lane(s)",
                live.len()
            );
        };
        let mut done = Vec::with_capacity(stranded.len());
        if !stranded.is_empty() {
            let mut keep = Vec::with_capacity(live.len() - stranded.len());
            for (position, mut lane) in std::mem::take(live).into_iter().enumerate() {
                if stranded.contains(&position) {
                    lane.failure = Some(stranded_lane_error(lane.slot));
                    lane.stopped = true;
                    lane.done = true;
                    done.push(lane);
                } else {
                    keep.push(lane);
                }
            }
            *live = keep;
        }
        if live.is_empty() {
            return Ok(done);
        }
        let result = self.run_width_one_groups(live, trace_step, &plan);
        if done.is_empty() {
            return result;
        }
        match result {
            Ok(mut finished) => {
                done.append(&mut finished);
                Ok(done)
            }
            Err(error) => {
                // Only the outer wave abort may release these requests' pages,
                // snapshot reservations and client sinks after a failed step.
                live.append(&mut done);
                Err(error)
            }
        }
    }

    fn run_width_one_groups(
        &mut self,
        live: &mut Vec<Live>,
        trace_step: i64,
        plan: &CohortPlan,
    ) -> Result<Vec<Live>> {
        // SIM4: the CPU replay has no device round. The cover's one carried
        // group runs through the real gate and the production commit with a
        // scripted pending-only completion row.
        #[cfg(test)]
        if self.scripted.is_some() && crate::serve::sim4::active() {
            return crate::serve::sim4::replay_width_one_cover(self, live, trace_step, plan);
        }
        self.decode_cohort_plan(live, trace_step, plan)
    }
}
