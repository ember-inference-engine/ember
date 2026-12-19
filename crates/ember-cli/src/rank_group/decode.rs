//! CPU pre-staging agreement for one tensor-parallel decode step.
//!
//! Before staging, every rank reports the complete work it intends to launch.
//! One [`PlanBoard`] round compares identity, rows, dense fingerprint and work.
//! On a work disagreement (or any `Unavailable`) a second round compares the
//! exact dense inputs: equal inputs make the dense step the same computation on
//! every rank, so all ranks run it; every other difference fails the world
//! closed before a launch. On a package with no dense decode graphs that step
//! is the width-one cover (`speculative{B}x1`), which keeps every sidecar. The
//! raw launch gate stays strict. A round that times out is a wave failure
//! ([`PlanTimeout`]) exactly as the step plan's is: the board drops the
//! undecided round and the world keeps serving.

use super::RankWorld;
use crate::launch_plan::{CoverGroup, PlanBoard, PlanTimeout};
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
            if dense.is_some_and(|inputs| inputs.width_one) {
                return "width-one cover".to_string();
            }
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

const STAGE_ROWS_INLINE: usize = 8;

/// Inline stack storage for up to 8 `(slot, generation)` decode-stage rows
/// (covering C=1..C=8 without a separate heap allocation while keeping
/// `StageIntent` compact for C=1), spilling to a `Vec` for wider waves.
#[derive(Clone, Debug, Eq)]
pub(crate) enum StageRows {
    Inline {
        len: u8,
        buf: [(i64, i64); STAGE_ROWS_INLINE],
    },
    Spill(Vec<(i64, i64)>),
}

impl StageRows {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[(i64, i64)] {
        match self {
            Self::Inline { len, buf } => &buf[..usize::from(*len)],
            Self::Spill(vec) => vec.as_slice(),
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => usize::from(*len),
            Self::Spill(vec) => vec.len(),
        }
    }
}

impl PartialEq for StageRows {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<'a> IntoIterator for &'a StageRows {
    type Item = &'a (i64, i64);
    type IntoIter = std::slice::Iter<'a, (i64, i64)>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl FromIterator<(i64, i64)> for StageRows {
    fn from_iter<T: IntoIterator<Item = (i64, i64)>>(iter: T) -> Self {
        let mut iter = iter.into_iter();
        let (lower, _) = iter.size_hint();
        if lower > STAGE_ROWS_INLINE {
            return Self::Spill(iter.collect());
        }
        let mut buf = [(0i64, 0i64); STAGE_ROWS_INLINE];
        let mut len = 0usize;
        while let Some(item) = iter.next() {
            if len < STAGE_ROWS_INLINE {
                buf[len] = item;
                len += 1;
            } else {
                let mut vec = Vec::with_capacity(STAGE_ROWS_INLINE + 1 + iter.size_hint().0);
                vec.extend_from_slice(&buf);
                vec.push(item);
                vec.extend(iter);
                return Self::Spill(vec);
            }
        }
        Self::Inline {
            len: len as u8,
            buf,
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
    pub rows: StageRows,
    pub dense_fingerprint: BatchFingerprint,
    pub work: StageWork,
    /// Why this rank did not ask to pipeline its lone speculative round, if it
    /// refused. Not compared: it explains a [`DegradeReason::PipelineSplit`]
    /// on the degrade line, which names the refusing rank's code.
    pub pipeline_refusal: Option<crate::serve::QueueRefusal>,
}

/// Why the decode-stage vote degraded a step: how the first rank whose work
/// differed from rank 0's differed. The vote is an assertion; every input it
/// compares is meant to be world-agreed, so each reason names a class of
/// rank-local decision that leaked into it (`docs/rank-local-decisions-998.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum DegradeReason {
    /// The same lone-lane round, pipelined on one rank and serial on another.
    PipelineSplit,
    /// The same kind of speculative work with a different round or partition.
    RoundSplit,
    /// A rank had no executable speculative plan for the step.
    NoSpeculativeRound,
    /// Different kinds of work (wide, legacy, lone-lane or dense).
    WorkSplit,
}

impl DegradeReason {
    /// Every reason; the metrics exporter emits each one.
    pub(crate) const ALL: [Self; 4] = [
        Self::PipelineSplit,
        Self::RoundSplit,
        Self::NoSpeculativeRound,
        Self::WorkSplit,
    ];

    /// The stable, whitespace-free token the degrade line, the request record
    /// and the per-reason counter carry.
    pub(crate) fn token(self) -> &'static str {
        match self {
            Self::PipelineSplit => "pipeline_split",
            Self::RoundSplit => "round_split",
            Self::NoSpeculativeRound => "no_speculative_round",
            Self::WorkSplit => "work_split",
        }
    }

    fn of(reference: &StageWork, other: &StageWork) -> Self {
        match (reference, other) {
            (StageWork::Unavailable, _) | (_, StageWork::Unavailable) => Self::NoSpeculativeRound,
            (
                StageWork::Single {
                    plan: left,
                    pipeline: left_pipeline,
                },
                StageWork::Single {
                    plan: right,
                    pipeline: right_pipeline,
                },
            ) if left == right && left_pipeline != right_pipeline => Self::PipelineSplit,
            (StageWork::Wide(_), StageWork::Wide(_))
            | (StageWork::Legacy(_), StageWork::Legacy(_))
            | (StageWork::Single { .. }, StageWork::Single { .. }) => Self::RoundSplit,
            _ => Self::WorkSplit,
        }
    }
}

/// The exact dense staging facts, built only when the fast vote cannot launch.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DenseInputs {
    pub lanes: Vec<crate::contract_stage::BatchLane>,
    pub submission: i64,
    pub mode: crate::serve::DecodeWave,
    pub dense_cover: crate::launch_plan::SharedSlice<CoverGroup>,
    /// The package has no dense decode graph: the degraded step runs the
    /// width-one cover and keeps the sidecars (`docs/design/mtp-only-packages.md`).
    pub width_one: bool,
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
    /// One rank's verdict on the completion header of the MTP restore named by
    /// `key`. Every rank submits the same key; the reducer returns the AND.
    /// The variant is checked before [`StageReport::intent`] so a restore round
    /// can never be read as a decode intent.
    Restore {
        key: super::RestoreVoteKey,
        valid: bool,
    },
}

impl StageReport {
    fn intent(&self) -> &Arc<StageIntent> {
        match self {
            Self::Intent(intent) | Self::Dense { intent, .. } => intent,
            // Every caller checks the variant first; reaching this is a bug in
            // the reducer, not a rank-local input.
            Self::Restore { .. } => {
                unreachable!("a restore validation report carries no decode intent")
            }
        }
    }
}

/// The one immutable decision of an agreement round.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum StageVerdict {
    Launch,
    NeedDense,
    Dense(DegradeReason),
    /// The world's AND on one restore header's validity.
    Restore(bool),
    Conflict(String),
}

pub(super) type StageBoard = PlanBoard<StageReport, StageVerdict>;

/// Decide one round from every rank's reports, in rank order. The board calls
/// this once per round under its lock, so the one degrade line cannot duplicate.
pub(super) fn decide_stage(reports: &[StageReport]) -> StageVerdict {
    match reports.first() {
        Some(StageReport::Intent(_)) => decide_fast(reports),
        Some(StageReport::Dense { .. }) => decide_dense(reports),
        Some(StageReport::Restore { .. }) => decide_restore(reports),
        None => StageVerdict::Conflict("decode stage agreement: no rank reported".into()),
    }
}

/// Reduce one restore-header round: every rank must name the same restore
/// identity and the verdict is the conjunction of their local `valid` bits.
/// A mixed round or a key mismatch is a terminal conflict; the callers fail the
/// stage board closed rather than pairing different restores.
fn decide_restore(reports: &[StageReport]) -> StageVerdict {
    let Some(StageReport::Restore {
        key: reference_key, ..
    }) = reports.first()
    else {
        unreachable!("decide_restore is called only for a restore round");
    };
    let mut readable = true;
    for (rank, report) in reports.iter().enumerate() {
        let StageReport::Restore { key, valid } = report else {
            return StageVerdict::Conflict(format!(
                "restore header agreement: rank {rank} reported a decode stage, not the restore"
            ));
        };
        if key != reference_key {
            return StageVerdict::Conflict(format!(
                "restore header agreement: rank {rank} validated {key:?}, expected {reference_key:?}"
            ));
        }
        readable &= valid;
    }
    StageVerdict::Restore(readable)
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
    if matches!(reference.work, StageWork::Unavailable) {
        return StageVerdict::NeedDense;
    }
    let all_same = reports
        .iter()
        .skip(1)
        .all(|report| report.intent().work.same(&reference.work));
    if all_same {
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
    let other = reports[other_rank].intent();
    let reason = DegradeReason::of(&reference.work, &other.work);
    // On a pipelining split, name the serial side's refusal code: that is the
    // rank-local decision its peers did not take.
    let refusal = match (reason, &reference.work) {
        (
            DegradeReason::PipelineSplit,
            StageWork::Single {
                pipeline: false, ..
            },
        ) => Some((0, reference.pipeline_refusal)),
        (DegradeReason::PipelineSplit, _) => Some((other_rank, other.pipeline_refusal)),
        _ => None,
    }
    .map(|(rank, code)| {
        format!(
            " refusal=rank{rank}:{}",
            code.map_or("none", crate::serve::QueueRefusal::token)
        )
    })
    .unwrap_or_default();
    ember_core::log::line(
        ember_core::log::Stream::Err,
        format_args!(
            "[  warn  ] Gate degrade.  wave {} step {} entry {}: rank 0 intended '{}', rank {} \
             intended '{}'; every rank launches the {} reason={}{refusal}",
            reference.wave,
            reference.step,
            reference.ordinal,
            reference.work.label(Some(reference_inputs)),
            other_rank,
            other.work.label(Some(reference_inputs)),
            if reference_inputs.width_one {
                "width-one cover"
            } else {
                "dense step"
            },
            reason.token(),
        ),
    );
    StageVerdict::Dense(reason)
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
    /// Agree one decode step before any rank stages it. `Some(reason)` means
    /// every rank must run the dense step, for the same counted reason; a
    /// work, row or dense-input mismatch aborts the world closed.
    ///
    /// A board round timeout is not a mismatch: nothing is staged yet, and the
    /// board keeps the timed-out key as a wave-scoped [`PlanTimeout`], so that
    /// error is returned typed (with context) instead of aborting. The caller
    /// classifies it through `serve::admission::wave_failure_aborts_world`,
    /// which exempts `PlanTimeout` exactly as it does for the step plan.
    pub(crate) fn agree_decode_step<F>(
        &self,
        rank: usize,
        intent: StageIntent,
        dense_inputs: F,
    ) -> anyhow::Result<Option<DegradeReason>>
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
                StageVerdict::Launch => return Ok(None),
                StageVerdict::NeedDense => {}
                StageVerdict::Conflict(reason) => return self.fail_stage(rank, reason.clone()),
                StageVerdict::Dense(_) => {
                    return self.fail_stage(rank, "fast round decided dense".into());
                }
                StageVerdict::Restore(_) => {
                    return self
                        .fail_stage(rank, "a decode round returned a restore verdict".into());
                }
            },
            Err(error) => {
                return self.stage_error(rank, "decode stage agreement", error);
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
                StageVerdict::Dense(reason) => Ok(Some(*reason)),
                StageVerdict::Conflict(reason) => self.fail_stage(rank, reason.clone()),
                StageVerdict::Launch | StageVerdict::NeedDense => {
                    self.fail_stage(rank, "dense round returned a non-dense verdict".into())
                }
                StageVerdict::Restore(_) => {
                    self.fail_stage(rank, "a dense round returned a restore verdict".into())
                }
            },
            Err(error) => self.stage_error(rank, "decode stage agreement", error),
        }
    }

    /// Agree one MTP restore's completion-header validity before its suffix.
    ///
    /// This is the existing stage board, not a second synchronisation
    /// algorithm: every rank submits [`StageReport::Restore`] under its
    /// contiguous stage key, the reducer requires one identical restore
    /// identity and returns the conjunction of the local `valid` bits. A
    /// mismatched variant or identity is a terminal conflict (`fail_stage`);
    /// a missing rank is the board's existing wave-scoped [`PlanTimeout`].
    ///
    /// A false result is not an error and not a world abort: every rank learns
    /// the same false answer before its next graph, stops that lane's ladder,
    /// and the next step plan retires only that lane through `RestoreRefused`.
    pub(crate) fn agree_restore_header(
        &self,
        rank: usize,
        key: super::RestoreVoteKey,
        valid: bool,
    ) -> anyhow::Result<bool> {
        if rank >= self.degree() {
            anyhow::bail!("rank {rank} is outside the {}-rank world", self.degree());
        }
        let report = StageReport::Restore { key, valid };
        let key = self.next_stage_key(rank);
        match self.stage_agreement.report(rank, key, report) {
            Ok(verdict) => match verdict.as_ref() {
                StageVerdict::Restore(valid) => Ok(*valid),
                StageVerdict::Conflict(reason) => self.fail_stage(rank, reason.clone()),
                StageVerdict::Launch | StageVerdict::NeedDense | StageVerdict::Dense(_) => self
                    .fail_stage(
                        rank,
                        "a restore-header round returned a decode verdict".into(),
                    ),
            },
            Err(error) => self.stage_error(rank, "restore header agreement", error),
        }
    }

    /// Agree whether every rank launches its next speculative round behind the
    /// one still on the device. One fast round, no dense fallback: `true` only
    /// when every rank reports the same running round and that it can prepare
    /// a successor ([`StageWork::Single`]); a rank that cannot reports
    /// [`StageWork::Unavailable`] and no rank queues. A rank that queued alone
    /// would wait in the strict launch gate while its peers wait for it in the
    /// next step's agreement, so the decision is the world's or nobody's.
    ///
    /// A board round timeout is wave-scoped: it is returned typed, not turned
    /// into a world abort, so the caller can fence the pending round and fail
    /// only that wave.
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
                StageVerdict::Dense(_) => self.fail_stage(rank, "fast round decided dense".into()),
                StageVerdict::Restore(_) => self.fail_stage(
                    rank,
                    "a queued-launch round returned a restore verdict".into(),
                ),
            },
            Err(error) => self.stage_error(rank, "queued launch agreement", error),
        }
    }

    /// All ranks advance their own counter by one per round, so the board sees
    /// contiguous keys; the real identity travels in the report.
    fn next_stage_key(&self, rank: usize) -> u64 {
        self.stage_keys[rank].0.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// One failed [`PlanBoard::report`] on the stage board. A [`PlanTimeout`]
    /// is the board's wave-scoped answer, not a desync: it dropped the
    /// undecided round and hands the same typed failure to every rank that
    /// reaches the key. Return it (context preserves the downcast) so the
    /// caller's `serve::admission::wave_failure_aborts_world` fails only the
    /// wave, matching the step plan. Every other board error, including the
    /// consume-phase abort already recorded in `PlanBoard::aborted`, still
    /// fails the world closed through [`Self::fail_stage`].
    fn stage_error<T>(
        &self,
        rank: usize,
        what: &'static str,
        error: anyhow::Error,
    ) -> anyhow::Result<T> {
        if error.downcast_ref::<PlanTimeout>().is_some() {
            return Err(error.context(what));
        }
        self.fail_stage(rank, format!("{what}: {error:#}"))
    }

    /// Fail the stage board and the world: a verdict conflict, a mismatched
    /// dense round, an error building dense inputs, or a board abort that is
    /// not a wave-scoped [`PlanTimeout`].
    fn fail_stage<T>(&self, rank: usize, reason: String) -> anyhow::Result<T> {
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
            pipeline_refusal: None,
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
            width_one: false,
            dense_cover: crate::launch_plan::SharedSlice::from([CoverGroup {
                slots: (0..rows as i64).collect(),
                width: rows,
            }]),
        }
    }

    /// Equal dense inputs degrade every rank for the same counted reason: a
    /// rank without an executable speculative plan is not a work split.
    #[test]
    fn a_degrade_carries_the_same_reason_to_every_rank() {
        let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
            .expect("a world");
        let results = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4usize)
                .map(|rank| {
                    let world = Arc::clone(&world);
                    scope.spawn(move || {
                        let work = if rank == 3 {
                            StageWork::Unavailable
                        } else {
                            StageWork::Dense
                        };
                        world.agree_decode_step(rank, intent(9, 1, 30, 2, work), || {
                            Ok(dense_inputs(2))
                        })
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("a rank thread"))
                .collect::<Vec<_>>()
        });
        assert!(
            results
                .iter()
                .all(|r| matches!(r, Ok(Some(DegradeReason::NoSpeculativeRound)))),
            "{results:?}"
        );
        assert!(world.abort_reason().is_none());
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

    /// A decode-stage round nobody completes is a wave failure, not a world
    /// abort. Rank 0 reports key 1 alone; the board's no-progress deadline
    /// drops the undecided round and rank 0 answers a typed `PlanTimeout`.
    /// Ranks 1-3 reach the same key (each advanced its `next_stage_key`
    /// exactly once) and answer the same typed failure. Key 2 is then a fresh
    /// round: all four ranks report together and every rank reads `Launch`.
    ///
    /// Before the fix every `Err` from `stage_agreement.report` went through
    /// `fail_stage` -> `RankWorld::abort`, so rank 0's timeout aborted the
    /// world: the first error did not downcast to `PlanTimeout`, the abort
    /// reason was set, and key 2 could never stage. The test fails on the
    /// first `PlanTimeout` downcast assertion.
    #[test]
    fn a_stage_timeout_fails_one_wave_and_the_next_round_stages() {
        let world = RankWorld::new(vec![0, 1, 2, 3]).expect("a four-rank test world");
        world.stage_agreement.expire_progress_deadline_at(1, None);
        let timed_out = world
            .agree_decode_step(0, intent(9, 1, 30, 2, StageWork::Dense), || {
                panic!("a timed-out fast round must not build dense inputs")
            })
            .expect_err("ranks 1-3 never reach stage round 1");
        assert_eq!(
            timed_out.downcast_ref::<PlanTimeout>().map(|err| err.key),
            Some(1),
            "{timed_out:#}"
        );
        assert!(
            world.abort_reason().is_none(),
            "a stage wave timeout must not abort the world: {:?}",
            world.abort_reason()
        );
        for rank in 1..4usize {
            let late = world
                .agree_decode_step(rank, intent(9, 1, 30, 2, StageWork::Dense), || {
                    panic!("the failed stage round must not ask for dense inputs")
                })
                .expect_err("the stage round already failed");
            assert_eq!(
                late.downcast_ref::<PlanTimeout>().map(|err| err.key),
                Some(1),
                "{late:#}"
            );
            assert_eq!(
                late.to_string(),
                timed_out.to_string(),
                "every rank answers the same bytes for one stage wave"
            );
        }
        assert!(world.abort_reason().is_none());

        let results = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4usize)
                .map(|rank| {
                    let world = Arc::clone(&world);
                    scope.spawn(move || {
                        world.agree_decode_step(rank, intent(9, 2, 30, 2, StageWork::Dense), || {
                            panic!("key 2 launches on the fast vote")
                        })
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("a rank thread"))
                .collect::<Vec<_>>()
        });
        assert!(
            results.iter().all(|result| matches!(result, Ok(None))),
            "every rank stages key 2: {results:?}"
        );
        assert!(world.abort_reason().is_none());
    }

    /// The queued-launch vote follows the same rule: a wave-scoped stage
    /// timeout is answered typed and does not abort the world. Rank 0 reports
    /// key 1 alone and times out; ranks 1-3 take the same key and the same
    /// `PlanTimeout`; key 2 then queues on every rank (`Ok(true)`).
    ///
    /// Before the fix the timed-out report was formatted into `fail_stage`,
    /// which called `RankWorld::abort`: rank 0 aborted the world, the late
    /// ranks read "the rank world aborted" instead of a timeout, and key 2
    /// could not queue. The test fails on the first `PlanTimeout` downcast.
    #[test]
    fn a_stage_timeout_fails_one_queued_wave_and_the_next_round_queues() {
        let world = RankWorld::new(vec![0, 1, 2, 3]).expect("a four-rank test world");
        // Rank 0 checks this deadline only after submitting its key-1 report.
        // The recovery vote uses the same board with the normal serving deadline.
        world.stage_agreement.expire_progress_deadline_at(1, None);
        let timed_out = world
            .agree_queued_launch(0, intent(9, 1, 30, 1, StageWork::Dense))
            .expect_err("ranks 1-3 never reach queued round 1");
        assert_eq!(
            timed_out.downcast_ref::<PlanTimeout>().map(|err| err.key),
            Some(1),
            "{timed_out:#}"
        );
        assert!(
            world.abort_reason().is_none(),
            "a queued wave timeout must not abort the world: {:?}",
            world.abort_reason()
        );
        let expected = format!("{timed_out:#}");
        for rank in 1..4usize {
            let late = world
                .agree_queued_launch(rank, intent(9, 1, 30, 1, StageWork::Dense))
                .expect_err("the queued round already failed");
            assert_eq!(
                late.downcast_ref::<PlanTimeout>().map(|err| err.key),
                Some(1),
                "{late:#}"
            );
            assert_eq!(
                format!("{late:#}"),
                expected,
                "every rank answers the same bytes for one queued wave"
            );
        }
        assert!(world.abort_reason().is_none());

        let results = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4usize)
                .map(|rank| {
                    let world = Arc::clone(&world);
                    scope.spawn(move || {
                        world.agree_queued_launch(rank, intent(9, 2, 30, 1, StageWork::Dense))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("a rank thread"))
                .collect::<Vec<_>>()
        });
        assert!(
            results.iter().all(|result| matches!(result, Ok(true))),
            "every rank queues key 2: {results:?}"
        );
        assert!(world.abort_reason().is_none());
    }

    #[test]
    fn stage_rows_inline_and_spill_equality_and_iteration() {
        let empty: StageRows = std::iter::empty().collect();
        assert!(matches!(empty, StageRows::Inline { len: 0, .. }));
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.as_slice(), &[]);

        let inline8: StageRows = (0..8i64).map(|s| (s, s + 10)).collect();
        assert!(matches!(inline8, StageRows::Inline { len: 8, .. }));
        assert_eq!(inline8.len(), 8);

        // Exact-size iterator above 8 goes directly to Spill.
        let spill9: StageRows = (0..9i64).map(|s| (s, s + 10)).collect();
        assert!(matches!(spill9, StageRows::Spill(_)));
        assert_eq!(spill9.len(), 9);
        assert_eq!(spill9.as_slice()[8], (8, 18));

        // Unknown-size iterator (size_hint().0 == 0) promotes cleanly on the 9th item.
        let promoted: StageRows = (0..40i64).filter(|_| true).map(|s| (s, s * 2)).collect();
        assert!(matches!(promoted, StageRows::Spill(_)));
        assert_eq!(promoted.len(), 40);
        let expected: Vec<(i64, i64)> = (0..40i64).map(|s| (s, s * 2)).collect();
        assert_eq!(promoted.as_slice(), expected.as_slice());

        // Cross-representation equality compares active slices only.
        let spill_small = StageRows::Spill(vec![(0, 10), (1, 11)]);
        let inline_small: StageRows = [(0, 10), (1, 11)].into_iter().collect();
        assert_eq!(spill_small, inline_small);
        assert_eq!(
            (&inline_small).into_iter().copied().collect::<Vec<_>>(),
            vec![(0, 10), (1, 11)]
        );
    }
}
