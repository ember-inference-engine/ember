//! The narrow-lane legacy decision the step plan carries: the historical
//! `cohort_step` verdict with the exact `RoundPlan` it priced. Moved out of
//! `mtp.rs` under the source-file limit; items keep their `serve::mtp` paths
//! through the parent's re-export.
use super::*;

/// The historical `cohort_step` decision **with the exact round it priced**.
///
/// The serving path no longer calls a bare cohort-step predicate: the
/// leader carries this decision into the step plan, so a follower cannot
/// re-price the same lanes from a table whose 30 s TTL expired between its
/// `fresh_window` and `median` reads. `Packed` is the reference's partial mask;
/// lanes outside `submitted` are skipped for this boundary and keep their
/// sidecars.
#[derive(Debug)]
pub(super) enum LegacyDecision {
    Dense,
    WidthOne(crate::mtp_serve::RoundPlan),
    Packed(crate::mtp_serve::RoundPlan),
}

impl LegacyDecision {
    #[cfg(test)]
    pub(super) fn step(&self) -> CohortStep {
        match self {
            Self::Dense => CohortStep::Dense,
            Self::WidthOne(_) => CohortStep::WidthOne,
            Self::Packed(_) => CohortStep::Packed,
        }
    }
}

/// A narrow-lane legacy decision carried by the step plan.
///
/// Unlike the #841 [`CohortPlan`], this is the **original full-live**
/// [`RoundPlan`], including `None` lengths for lanes outside the reference's
/// partial mask and its submission order. The executor passes it to
/// `decode_spec_group` with every live lane, exactly as the historical grouped
/// path did, so an unsubmitted lane still reaches `LaneCommit::Idle`, increments
/// its `skipped` counter and receives the round's forecast seeding. It is not a
/// compact partition and never adds a residual launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LegacyKind {
    Dense,
    WidthOne,
    Packed,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LegacyRound {
    /// The ordered lane identity the round was priced for, in admission order.
    pub lanes: Vec<CohortLane>,
    pub kind: LegacyKind,
    /// The original full-live round; absent only for [`LegacyKind::Dense`].
    pub plan: Option<crate::mtp_serve::RoundPlan>,
    /// The selection that carried this round, including a dense fallback with
    /// no `RoundPlan`. `None` records an unlinked decision, never a guess.
    pub ledger_decision: Option<u64>,
}

impl LegacyRound {
    /// Whether the carried round still addresses this boundary's live lanes in
    /// the same order and identity. A changed set takes the world fallback
    /// round (or fails closed before a rank-local substitute).
    pub(crate) fn matches(&self, live: &[Live]) -> bool {
        self.lanes.len() == live.len()
            && self.lanes.iter().zip(live).all(|(planned, lane)| {
                !lane.done
                    && lane.slot == planned.slot
                    && cohort_generation(lane) == planned.generation
                    && planned.speculable == lane.mtp.is_some()
            })
    }

    pub(super) fn lane_meta(live: &[Live]) -> Vec<CohortLane> {
        live.iter()
            .map(|lane| CohortLane {
                slot: lane.slot,
                generation: cohort_generation(lane),
                speculable: lane.mtp.is_some(),
            })
            .collect()
    }
}
