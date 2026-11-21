use super::{cohort_lane_ceiling, Live, Serving};

impl Serving {
    /// Build the pure planner's `WaveInput` for one leader decision and run
    /// `decide` inside its borrow. Two inline curves per lane, no heap
    /// allocation per request per round; shapes stay in catalogue order so a
    /// profile's resolved graph indices and `Group::shape` mean the same slice.
    pub(super) fn with_cohort_wave<R>(
        &self,
        live: &[Live],
        now: std::time::Instant,
        measure: bool,
        decide: impl FnOnce(&crate::mtp_cohort::round::WaveInput<'_, '_>) -> R,
    ) -> Option<R> {
        use crate::mtp_cohort::round::{WaveInput, WaveLane, WaveShape};
        let catalog = self.mtp_catalog.as_ref()?;
        if live.is_empty() || live.len() > crate::mtp_serve::MAX_COHORT_LANES {
            return None;
        }
        let policy = &self.mtp_policy;
        // Two inline curves per lane, not two heap allocations per request per round.
        // A profiled decision uses this request's observed acceptance before
        // its confidence forecast. Fresh requests get the same multi-lane
        // prior as narrow masking, without mutating state while ranks vote.
        use crate::mtp_cohort::round::MAX_DEPTHS;
        let curve = |p: &crate::mtp_serve::AcceptanceProfile| -> [f64; MAX_DEPTHS] {
            let mut values = p.curve_iter();
            std::array::from_fn(|_| values.next().unwrap_or(0.0))
        };
        let curves: Vec<_> = live
            .iter()
            .map(|lane| {
                let Some(sidecar) = &lane.mtp else {
                    return ([0.0; MAX_DEPTHS], [0.0; MAX_DEPTHS]);
                };
                let survival = curve(&sidecar.survival);
                let forecast = if sidecar.survival.rounds() > 0
                    && (!measure || sidecar.forecast.rounds() == 0)
                {
                    survival
                } else if !measure && sidecar.forecast.rounds() == 0 {
                    let prior = self.spec_forecast_prior(live.len());
                    std::array::from_fn(|i| f64::from(prior.get(i).copied().unwrap_or(0.0)))
                } else {
                    curve(&sidecar.forecast)
                };
                (forecast, survival)
            })
            .collect();
        let lanes: Vec<WaveLane<'_>> = live
            .iter()
            .enumerate()
            .map(|(position, lane)| WaveLane {
                ceiling: cohort_lane_ceiling(lane, policy),
                forecast: &curves[position].0,
                survival: &curves[position].1,
                skipped: lane.mtp.as_ref().map_or(0, |sidecar| sidecar.skipped),
                width_one: lane
                    .mtp
                    .as_ref()
                    .is_some_and(crate::mtp_serve::ServingLane::width_one),
                speculable: lane.mtp.is_some(),
            })
            .collect();
        // The leader prices from its live table; only its report carries the
        // decision, so no follower re-reads a TTL or re-ranks the selected
        // graph. A shape the policy cannot launch (a verification width past
        // the requested drafts, a packed extent past the budget, a host-staged
        // Engram wave's device-owned draft rows) is not a candidate.
        let costs = &self.measured_round_costs;
        let max_width = policy.draft_tokens.saturating_add(1);
        // One entry per captured graph, in catalogue order: `Group::shape`
        // indexes the leader's catalogue when the plan is translated, so the
        // entries a policy filter rejects stay in the list as zero-row
        // placeholders. Filtering the list would shift every later shape and
        // launch a graph the planner never priced.
        let shapes: Vec<WaveShape> = catalog
            .graphs
            .iter()
            .map(|named| {
                let graph = named.graph;
                let launchable = graph.batch != 0
                    && (policy.max_verification_tokens == 0
                        || graph.packed <= policy.max_verification_tokens)
                    && if graph.width == 1 {
                        named.device_prefix || graph.packed >= graph.batch
                    } else {
                        graph.drafts > 0
                            && graph.width <= max_width
                            && graph.packed >= graph.batch
                            && !catalog.host_staged_engram()
                    };
                if !launchable {
                    return WaveShape {
                        batch: 0,
                        width: 0,
                        packed: 0,
                        device_prefix: false,
                        measured_us: None,
                    };
                }
                let window = measure
                    .then(|| costs.fresh_window_at(now, &named.name))
                    .flatten();
                let measured_us = window
                    .filter(|window| window.samples >= crate::mtp_serve::ROUND_COST_MIN_SAMPLES)
                    .and_then(|_| costs.median_at(now, &named.name));
                WaveShape {
                    batch: graph.batch,
                    width: graph.width,
                    packed: graph.packed,
                    device_prefix: named.device_prefix,
                    measured_us,
                }
            })
            .collect();
        // One whole-wave dense step per lane count. A measured dense arm window
        // is the actual rate and wins; a boot that never ran a dense step at
        // this width falls back to
        // the legal cover's seed step time, summed over the launches the boot
        // would stage. The seed is the package's identified receipt table, not
        // an invented fit or a graph-width lookup; an unmeasured packed shape
        // still sorts as an exploration candidate above it.
        let dense_us: Vec<Option<u64>> = if measure {
            (0..=live.len())
                .map(|lanes| self.dense_step_price_us(lanes))
                .collect()
        } else {
            Vec::new()
        };
        let input = WaveInput {
            lanes: &lanes,
            shapes: &shapes,
            dense_us: &dense_us,
            // A measured packed plan may run the
            // low-acceptance lanes dense in the same boundary. The dense group
            // is priced and executed as true dense work; it is never a
            // width-one stand-in.
            allow_dense_complement: true,
            alpha: f64::from(policy.alpha),
            output_token_value: crate::mtp_serve::OUTPUT_TOKEN_VALUE,
            decode_age_price: crate::mtp_serve::DECODE_AGE_PRICE,
            force_after: crate::mtp_cohort::MAX_COHORT_SKIP_ROUNDS,
        };
        Some(decide(&input))
    }
}
