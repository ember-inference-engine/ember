//! CPU pre-staging agreement for one tensor-parallel decode step.
//!
//! Before staging, every rank reports the complete work it intends to launch.
//! One [`PlanBoard`] round compares identity, rows, dense fingerprint and work.
//! On a work disagreement (or any `Unavailable`) a second round compares the
//! exact dense inputs: equal inputs make the dense step the same computation on
//! every rank, so all ranks run it; every other difference fails the world
//! closed before a launch. The raw launch gate stays strict.

use super::RankWorld;
use crate::launch_plan::{CoverGroup, PlanBoard};
use ember_cuda::BatchFingerprint;
use std::sync::atomic::Ordering;
use std::sync::Arc;

/// The complete executable work one rank intends for one decode step.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum StageWork {
    Wide(Arc<crate::serve::CohortPlan>),
    Legacy(Arc<crate::serve::LegacyRound>),
    Single {
        plan: crate::mtp_serve::RoundPlan,
        pipeline: bool,
    },
    Dense,
    /// No locally executable speculative plan. Not a dense choice: even when
    /// every rank reports it, the exact dense inputs must agree in round two.
    Unavailable,
}

impl StageWork {
    fn label(&self, dense: Option<&DenseInputs>) -> String {
        let dense = || {
            dense
                .filter(|inputs| !inputs.dense_cover.is_empty())
                .map(|inputs| {
                    inputs
                        .dense_cover
                        .iter()
                        .map(|group| format!("decode{}", group.width))
                        .collect::<Vec<_>>()
                        .join(",")
                })
                .unwrap_or_else(|| "dense".to_string())
        };
        match self {
            Self::Wide(plan) => {
                let names: Vec<String> = plan
                    .groups
                    .iter()
                    .filter_map(|group| group.spec.as_ref())
                    .map(|spec| spec.named.name.clone())
                    .collect();
                if names.is_empty() {
                    dense()
                } else {
                    names.join(",")
                }
            }
            Self::Legacy(round) => match (round.kind, round.plan.as_ref()) {
                (crate::serve::LegacyKind::Dense, _) | (_, None) => dense(),
                (_, Some(plan)) => plan.named.name.clone(),
            },
            Self::Single { plan, pipeline } => {
                if *pipeline {
                    format!("{} (pipelined)", plan.named.name)
                } else {
                    plan.named.name.clone()
                }
            }
            Self::Dense => dense(),
            Self::Unavailable => "no executable speculative graph".to_string(),
        }
    }

    /// Complete equality; the shared plan allocation is the fast path.
    fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Wide(left), Self::Wide(right)) => Arc::ptr_eq(left, right) || left == right,
            (Self::Legacy(left), Self::Legacy(right)) => Arc::ptr_eq(left, right) || left == right,
            _ => self == other,
        }
    }
}

/// One rank's pre-staging intent for one decode step.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct StageIntent {
    pub wave: u64,
    /// The serving loop's step identity (`trace_step`).
    pub step: i64,
    /// The raw launch-gate entry the step's first launch will take.
    pub ordinal: u64,
    /// Ordered `(physical request slot, request generation)` rows.
    pub rows: Vec<(i64, i64)>,
    pub dense_fingerprint: BatchFingerprint,
    pub work: StageWork,
}

/// The exact dense staging facts, built only when the fast vote cannot launch.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DenseInputs {
    pub lanes: Vec<crate::contract_stage::BatchLane>,
    pub submission: i64,
    pub mode: crate::serve::DecodeWave,
    pub dense_cover: Vec<CoverGroup>,
}

/// One rank's report for one agreement round. The board clones the `Arc`, never
/// the rows, pages or cover.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum StageReport {
    Intent(Arc<StageIntent>),
    Dense {
        intent: Arc<StageIntent>,
        inputs: Arc<DenseInputs>,
    },
}

impl StageReport {
    fn intent(&self) -> &Arc<StageIntent> {
        match self {
            Self::Intent(intent) | Self::Dense { intent, .. } => intent,
        }
    }
}

/// The one immutable decision of an agreement round.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum StageVerdict {
    Launch,
    NeedDense,
    Dense,
    Conflict(String),
}

pub(super) type StageBoard = PlanBoard<StageReport, StageVerdict>;

/// Decide one round from every rank's reports, in rank order. The board calls
/// this once per round under its lock, so the one degrade line cannot duplicate.
pub(super) fn decide_stage(reports: &[StageReport]) -> StageVerdict {
    match reports.first() {
        Some(StageReport::Intent(_)) => decide_fast(reports),
        Some(StageReport::Dense { .. }) => decide_dense(reports),
        None => StageVerdict::Conflict("decode stage agreement: no rank reported".into()),
    }
}

fn same_shape(left: &StageIntent, right: &StageIntent) -> bool {
    (left.wave, left.step, left.ordinal) == (right.wave, right.step, right.ordinal)
        && left.rows == right.rows
        && left.dense_fingerprint == right.dense_fingerprint
}

fn decide_fast(reports: &[StageReport]) -> StageVerdict {
    let reference = reports[0].intent();
    for (rank, report) in reports.iter().enumerate().skip(1) {
        if !matches!(report, StageReport::Intent(_)) || !same_shape(reference, report.intent()) {
            return StageVerdict::Conflict(format!(
                "decode stage agreement: wave {} step {} entry {}: rank {rank} has a different \
                 key, ordered rows or dense shape",
                reference.wave, reference.step, reference.ordinal
            ));
        }
    }
    let all_same = reports
        .iter()
        .all(|report| report.intent().work.same(&reference.work));
    if all_same && !matches!(reference.work, StageWork::Unavailable) {
        StageVerdict::Launch
    } else {
        StageVerdict::NeedDense
    }
}

fn decide_dense(reports: &[StageReport]) -> StageVerdict {
    let StageReport::Dense {
        intent: reference,
        inputs: reference_inputs,
    } = &reports[0]
    else {
        return StageVerdict::Conflict("decode stage agreement: rank 0 has no dense inputs".into());
    };
    for (rank, report) in reports.iter().enumerate() {
        let StageReport::Dense { intent, inputs } = report else {
            return StageVerdict::Conflict(format!(
                "decode stage agreement: rank {rank} has no dense inputs"
            ));
        };
        if !same_shape(intent, reference) {
            return StageVerdict::Conflict(format!(
                "decode stage agreement: rank {rank} changed its key, rows or dense shape between \
                 the fast and dense rounds"
            ));
        }
        if !dense_matches_rows(intent, inputs) || inputs != reference_inputs {
            return StageVerdict::Conflict(format!(
                "decode stage agreement: wave {} step {} entry {}: rank {rank} dense inputs \
                 differ from rank 0",
                reference.wave, reference.step, reference.ordinal
            ));
        }
    }
    // All inputs now match; both work descriptions can use rank zero's cover.
    let other_rank = reports
        .iter()
        .position(|report| !report.intent().work.same(&reference.work))
        .unwrap_or(0);
    ember_core::log::line(
        ember_core::log::Stream::Err,
        format_args!(
            "[  warn  ] Gate degrade.  wave {} step {} entry {}: rank 0 intended '{}', rank {} \
             intended '{}'; every rank launches the dense step",
            reference.wave,
            reference.step,
            reference.ordinal,
            reference.work.label(Some(reference_inputs)),
            other_rank,
            reports[other_rank]
                .intent()
                .work
                .label(Some(reference_inputs))
        ),
    );
    StageVerdict::Dense
}

fn dense_matches_rows(intent: &StageIntent, inputs: &DenseInputs) -> bool {
    inputs.lanes.len() == intent.rows.len()
        && inputs
            .lanes
            .iter()
            .zip(&intent.rows)
            .all(|(lane, (slot, generation))| lane.slot == *slot && lane.generation == *generation)
}

impl RankWorld {
    /// Agree one decode step before any rank stages it. `true` means every rank
    /// must run the dense step; a mismatch aborts the world closed.
    pub(crate) fn agree_decode_step<F>(
        &self,
        rank: usize,
        intent: StageIntent,
        dense_inputs: F,
    ) -> anyhow::Result<bool>
    where
        F: FnOnce() -> anyhow::Result<DenseInputs>,
    {
        if rank >= self.degree() {
            anyhow::bail!("rank {rank} is outside the {}-rank world", self.degree());
        }
        let intent = Arc::new(intent);
        let report = StageReport::Intent(Arc::clone(&intent));
        let key = self.next_stage_key(rank);
        match self.stage_agreement.report(rank, key, report) {
            Ok(verdict) => match verdict.as_ref() {
                StageVerdict::Launch => return Ok(false),
                StageVerdict::NeedDense => {}
                StageVerdict::Conflict(reason) => return self.fail_stage(rank, reason.clone()),
                StageVerdict::Dense => {
                    return self.fail_stage(rank, "fast round decided dense".into());
                }
            },
            Err(error) => {
                return self.fail_stage(rank, format!("decode stage agreement: {error:#}"));
            }
        }

        let inputs = match dense_inputs() {
            Ok(inputs) => inputs,
            Err(error) => return self.fail_stage(rank, format!("dense inputs: {error:#}")),
        };
        let report = StageReport::Dense {
            intent,
            inputs: Arc::new(inputs),
        };
        let key = self.next_stage_key(rank);
        match self.stage_agreement.report(rank, key, report) {
            Ok(verdict) => match verdict.as_ref() {
                StageVerdict::Dense => Ok(true),
                StageVerdict::Conflict(reason) => self.fail_stage(rank, reason.clone()),
                StageVerdict::Launch | StageVerdict::NeedDense => {
                    self.fail_stage(rank, "dense round returned a non-dense verdict".into())
                }
            },
            Err(error) => self.fail_stage(rank, format!("decode stage agreement: {error:#}")),
        }
    }

    /// Agree whether every rank launches its next speculative round behind the
    /// one still on the device. One fast round, no dense fallback: `true` only
    /// when every rank reports the same running round and that it can prepare
    /// a successor ([`StageWork::Single`]); a rank that cannot reports
    /// [`StageWork::Unavailable`] and no rank queues. A rank that queued alone
    /// would wait in the strict launch gate while its peers wait for it in the
    /// next step's agreement, so the decision is the world's or nobody's.
    pub(crate) fn agree_queued_launch(
        &self,
        rank: usize,
        intent: StageIntent,
    ) -> anyhow::Result<bool> {
        if rank >= self.degree() {
            anyhow::bail!("rank {rank} is outside the {}-rank world", self.degree());
        }
        let report = StageReport::Intent(Arc::new(intent));
        let key = self.next_stage_key(rank);
        match self.stage_agreement.report(rank, key, report) {
            Ok(verdict) => match verdict.as_ref() {
                StageVerdict::Launch => Ok(true),
                StageVerdict::NeedDense => Ok(false),
                StageVerdict::Conflict(reason) => self.fail_stage(rank, reason.clone()),
                StageVerdict::Dense => self.fail_stage(rank, "fast round decided dense".into()),
            },
            Err(error) => self.fail_stage(rank, format!("queued launch agreement: {error:#}")),
        }
    }

    /// All ranks advance their own counter by one per round, so the board sees
    /// contiguous keys; the real identity travels in the report.
    fn next_stage_key(&self, rank: usize) -> u64 {
        self.stage_keys[rank].fetch_add(1, Ordering::Relaxed) + 1
    }

    fn fail_stage(&self, rank: usize, reason: String) -> anyhow::Result<bool> {
        self.abort(rank, reason.as_str());
        anyhow::bail!(
            "the rank world aborted: {}",
            self.abort_reason()
                .unwrap_or_else(|| format!("rank {rank}: {reason}"))
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn intent(wave: u64, step: i64, ordinal: u64, rows: usize, work: StageWork) -> StageIntent {
        let slots: Vec<i64> = (0..rows as i64).collect();
        StageIntent {
            wave,
            step,
            ordinal,
            rows: slots.iter().map(|slot| (*slot, 1)).collect(),
            dense_fingerprint: BatchFingerprint::new_with_slots(rows, &[rows], &slots),
            work,
        }
    }

    fn dense_inputs(rows: usize) -> DenseInputs {
        DenseInputs {
            lanes: (0..rows)
                .map(|slot| crate::contract_stage::BatchLane {
                    slot: slot as i64,
                    state_slot: slot as i64 + 1,
                    generation: 1,
                    consumed: 4,
                    pending: 7,
                    tokens: vec![7],
                    pages: vec![1, 2, 3],
                    sampling: ember_core::stage::Sampling {
                        seed: 0,
                        temperature: 0.0,
                        top_p: 1.0,
                        min_p: 0.0,
                        repeat_penalty: 1.0,
                        presence_penalty: 0.0,
                        frequency_penalty: 0.0,
                        top_k: -1,
                    },
                    budget: 16,
                })
                .collect(),
            submission: 1,
            mode: crate::serve::DecodeWave::Cover,
            dense_cover: vec![CoverGroup {
                slots: (0..rows as i64).collect(),
                width: rows,
            }],
        }
    }

    #[test]
    fn different_dense_inputs_fail_closed() {
        let world =
            RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5)).expect("a world");
        let results = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..2usize)
                .map(|rank| {
                    let world = Arc::clone(&world);
                    scope.spawn(move || {
                        let work = if rank == 0 {
                            StageWork::Dense
                        } else {
                            StageWork::Unavailable
                        };
                        world.agree_decode_step(rank, intent(9, 1, 30, 2, work), || {
                            let mut inputs = dense_inputs(2);
                            if rank == 1 {
                                inputs.lanes[0].pages.push(99);
                            }
                            Ok(inputs)
                        })
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("a rank thread"))
                .collect::<Vec<_>>()
        });
        assert!(results.iter().all(Result::is_err), "{results:?}");
        assert!(
            world
                .abort_reason()
                .expect("the world aborts")
                .contains("dense inputs differ"),
            "{:?}",
            world.abort_reason()
        );
    }

    #[test]
    fn a_wrong_step_identity_fails_closed() {
        let world =
            RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5)).expect("a world");
        let results = std::thread::scope(|scope| {
            let handles: Vec<_> = [1i64, 2]
                .into_iter()
                .enumerate()
                .map(|(rank, step)| {
                    let world = Arc::clone(&world);
                    scope.spawn(move || {
                        world.agree_decode_step(
                            rank,
                            intent(9, step, 30 + rank as u64, 2, StageWork::Dense),
                            || panic!("a key mismatch must fail before dense inputs"),
                        )
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("a rank thread"))
                .collect::<Vec<_>>()
        });
        assert!(results.iter().all(Result::is_err), "{results:?}");
        let reason = world.abort_reason().expect("the world aborts");
        assert!(reason.contains("decode stage agreement"), "{reason}");
        assert!(reason.contains("wave 9"), "{reason}");
    }

    /// The queue decision is the world's: one rank that cannot prepare a
    /// successor stops every rank from queueing, and ranks that name different
    /// running rounds fail closed instead of launching.
    #[test]
    fn one_rank_that_cannot_queue_stops_every_rank() {
        let vote = |work: fn(usize) -> StageWork, rows: fn(usize) -> usize| {
            let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
                .expect("a world");
            let results = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..4usize)
                    .map(|rank| {
                        let world = Arc::clone(&world);
                        scope.spawn(move || {
                            world
                                .agree_queued_launch(rank, intent(9, 1, 30, rows(rank), work(rank)))
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|handle| handle.join().expect("a rank thread"))
                    .collect::<Vec<_>>()
            });
            (results, world.abort_reason())
        };
        let (all, abort) = vote(|_| StageWork::Dense, |_| 1);
        assert!(all.iter().all(|r| matches!(r, Ok(true))), "{all:?}");
        assert!(abort.is_none());
        let (one_cannot, abort) = vote(
            |rank| {
                if rank == 2 {
                    StageWork::Unavailable
                } else {
                    StageWork::Dense
                }
            },
            |_| 1,
        );
        assert!(
            one_cannot.iter().all(|r| matches!(r, Ok(false))),
            "{one_cannot:?}"
        );
        assert!(abort.is_none(), "a refusal is not a fault: {abort:?}");
        let (nobody, _) = vote(|_| StageWork::Unavailable, |_| 1);
        assert!(nobody.iter().all(|r| matches!(r, Ok(false))), "{nobody:?}");
        let (split, abort) = vote(|_| StageWork::Dense, |rank| 1 + rank % 2);
        assert!(split.iter().all(Result::is_err), "{split:?}");
        assert!(abort.expect("the world aborts").contains("ordered rows"));
    }
}
