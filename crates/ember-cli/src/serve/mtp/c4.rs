//! Eligibility shared by reporting and executing the four-request plan.
use super::*;

impl Serving {
    /// The report and the executor must agree about which plan family owns a
    /// four-lane wave. The C4 policy is the one case below the historical
    /// eight/five floor; it is also the only case that lowers the floor, so a
    /// report that names a `wide_round` and the launch boundary that executes
    /// it share this answer.
    pub(in crate::serve) fn wide_planning_floor(&self, mask_limit: usize, live: &[Live]) -> usize {
        let floor = cohort_plan_min_lanes(mask_limit, self.mtp_costs.wide_cohort);
        if floor > crate::mtp_cohort::round::C4_POLICY_LANES
            && mask_limit >= crate::mtp_cohort::round::C4_POLICY_LANES
            && self.c4_policy_applies(live)
        {
            crate::mtp_cohort::round::C4_POLICY_LANES
        } else {
            floor
        }
    }

    /// Whether the C4 policy owns this exact wave.
    ///
    /// The verifier and B4 reserving capability (on `W = 8` catalogues strictly
    /// the exact `B4/W8/P8/D7` capture, i.e.
    /// `(packed, drafts) == (C4_POLICY_MIN_PACKED_ROWS, 7)`; on non-`W8`
    /// catalogues at `W >= C4_POLICY_MIN_WIDTH`—Export 2+ `W = 6 / D = 5`,
    /// intermediate `W = 7 / D = 6`, or wider `W > 8`—any device-prefix B4
    /// reserving rung with `P >= C4_POLICY_MIN_PACKED_ROWS` within the
    /// verification budget and exact `drafts == (W - 1).min(P - 1)`) are
    /// resolved at boot. This adds the per-wave gates: exactly four live lanes,
    /// mask/adaptive/draft enabled, a captured four-row draft-bearing rung
    /// (`width >= C4_POLICY_MIN_WIDTH`) that the boot can launch, and four
    /// lawful lanes (sidecar installed, not pinned to width one, one legal
    /// transition).
    pub(in crate::serve) fn c4_policy_applies(&self, live: &[Live]) -> bool {
        use crate::mtp_cohort::round::C4_POLICY_LANES;
        live.len() == C4_POLICY_LANES
            && self.mtp_costs.c4_policy
            && self.mtp_costs.cohort_mask_limit >= C4_POLICY_LANES
            && self.mtp_policy.adaptive
            && self.mtp_policy.draft_tokens > 0
            && self.c4_rung_available()
            && live.iter().all(|lane| {
                lane.mtp
                    .as_ref()
                    .is_some_and(|sidecar| !sidecar.width_one())
                    && cohort_lane_ceiling(lane, &self.mtp_policy) > 0
            })
    }

    /// A captured exact four-row draft-bearing rung (`width >= 6`, covering
    /// Export 2+ `W = 6 / D = 5`, `W = 8 / D = 7`, and wider `W > 8` ladders)
    /// the C4 planner can launch under this boot's width and row budget.
    /// Keeping this check here, before the floor moves, means a package without
    /// the rung keeps its historical plan instead of entering a wide report it
    /// cannot price.
    fn c4_rung_available(&self) -> bool {
        let Some(catalog) = self.mtp_catalog.as_ref() else {
            return false;
        };
        let budget = self.mtp_policy.max_verification_tokens;
        let max_width = self
            .mtp_policy
            .draft_tokens
            .saturating_add(1)
            .min(crate::mtp_serve::MAX_SPECULATIVE_WIDTH);
        !catalog.host_staged_engram()
            && catalog.planning_graphs().iter().any(|named| {
                let graph = named.graph;
                crate::mtp_cohort::round::c4_rung_launchable(
                    graph.batch,
                    graph.width,
                    graph.drafts,
                    graph.packed,
                    max_width,
                    budget,
                )
            })
    }
}
