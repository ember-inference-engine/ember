//! Decode dispatch agreement. A CUDA exec and its staged frame are not interchangeable.
use super::*;
use crate::rank_group::{DegradeReason, DenseInputs, StageIntent, StageWork};
use std::sync::Arc;

impl Serving {
    /// The decode-stage vote. `Some(reason)` when every rank degrades this
    /// step to the dense (or width-one) launch.
    pub(super) fn agree_decode_before_staging(
        &mut self,
        live: &mut [Live],
        trace_step: i64,
        fingerprint: BatchFingerprint,
        pipeline: bool,
    ) -> Result<Option<DegradeReason>> {
        if !self.mtp {
            return Ok(None);
        }
        let Some(world) = self.rank_world().filter(|world| world.degree() > 1) else {
            return Ok(None);
        };
        let work = if let Some(wide) = &self.wide_round {
            if !wide.matches(live) {
                StageWork::Unavailable
            } else if matches!(wide.groups.as_slice(), [group] if group.kind == CohortKind::Dense) {
                StageWork::Dense
            } else {
                StageWork::Wide(Arc::clone(wide))
            }
        } else if let Some(legacy) = &self.legacy_round {
            if !legacy.matches(live) {
                StageWork::Unavailable
            } else if legacy.kind == LegacyKind::Dense {
                StageWork::Dense
            } else {
                StageWork::Legacy(Arc::clone(legacy))
            }
        } else if wave_runs_spec(live) {
            let lane = &live[0];
            // A prepared C1 successor can be the next graph even after the
            // planner's copy has been consumed. Vote what will actually run.
            let staged = self.spec_staged.as_ref().filter(|staged| {
                pipeline && self.staged_boundary_of(staged, lane) == mtp::StagedBoundary::Launch
            });
            let plan = if let Some(staged) = staged {
                Some(&staged.plan)
            } else {
                // The serial C1 tail normally prices here. Freeze its result:
                // a second read after the vote could cross the cost-table TTL.
                if self.spec_round.is_none() {
                    self.spec_round = self.mtp_catalog.as_ref().and_then(|catalog| {
                        self.spec_round_plan_for(catalog, lane, &self.mtp_round_costs)
                            .ok()
                    });
                }
                self.spec_round.as_ref()
            };
            match plan {
                Some(plan) => StageWork::Single {
                    plan: plan.clone(),
                    pipeline,
                },
                None => StageWork::Unavailable,
            }
        } else if live.len() > 1 && self.current_plan.as_ref().is_some_and(|p| p.masked_decode) {
            StageWork::Unavailable
        } else {
            StageWork::Dense
        };
        let ordinal = self.next_gate_ordinal();
        let intent = StageIntent {
            wave: self.generation,
            ordinal,
            step: trace_step,
            rows: live
                .iter()
                .map(|l| (l.slot, mtp::cohort_generation(l)))
                .collect(),
            dense_fingerprint: fingerprint,
            work,
            pipeline_refusal: self.spec_queue.pipeline_refusal,
        };
        let degraded = world.agree_decode_step(self.rank, intent, || {
            // Never discard a readback. Dense lookahead is drained before this
            // boundary; a spec launch must already have read and committed its
            // completion. Queued H2D for an *unlaunched* successor is allowed.
            anyhow::ensure!(
                self.dense_inflight.is_none()
                    && !self.spec_inflight
                    && self.spec_inflight_round.is_none()
                    && self.spec_queue.round.is_none()
                    && !self.abandoned_launch,
                "cannot degrade an in-flight decode"
            );
            anyhow::ensure!(
                !live.iter().any(Live::needs_packed_mask),
                "rank disagreement cannot degrade a packed DSML group to dense sampling"
            );
            Ok(DenseInputs {
                dense_cover: self
                    .current_plan
                    .as_ref()
                    .map_or_else(crate::launch_plan::SharedSlice::empty, |p| p.cover.clone()),
                submission: self.submission,
                mode: self.decode_wave,
                width_one: !self.dense_decode,
                lanes: live
                    .iter()
                    .map(|l| {
                        let steps = u32::try_from(lane_committed_tokens(l)).unwrap_or(u32::MAX);
                        l.dense_input_row(steps, 0)
                    })
                    .collect(),
            })
        })?;
        self.acct_stage_board();
        if degraded.is_some() {
            self.abandon_staged_spec_round()?;
            if self.spec_post_sync_tail.has_read() {
                self.spec_post_sync_tail.finish_without_successor()?;
            }
            self.prepared_step_plan = None;
            self.projected_wide = None;
            self.spec_round = None;
            self.legacy_round = None;
            self.wide_round = None;
            // A dense package's dense step cannot update a draft cursor, so
            // the sidecars go, a lone one included. A package with no dense
            // decode graphs steps the degraded wave on the width-one cover
            // (`decode_width_one_cover`), which needs them: a lane without
            // one would finish with the stranded-lane error (#998 c53032).
            if self.dense_decode {
                // A deferred publication reads the sidecar's usage.
                self.settle_owed_publications(live)?;
                mtp::demote_cohort_dense(live);
            }
        }
        Ok(degraded)
    }

    /// The raw launch-gate entry this rank's next launch will take.
    pub(super) fn next_gate_ordinal(&self) -> u64 {
        #[cfg(test)]
        if self.s.session.is_none() {
            return crate::serve::sim4::next_gate_ordinal();
        }
        self.s.cuda.next_gate_ordinal()
    }
}
