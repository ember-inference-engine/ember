use super::{cohort_lanes, CohortGroup, CohortKind, CohortPlan, Live, RoundPlan, Serving};
use crate::mtp_cohort::round::online::OnlineWide;
use std::time::Instant;

impl Serving {
    pub(super) fn online_cohort_plan(
        &self,
        live: &[Live],
        now: Instant,
        online: &OnlineWide,
    ) -> Option<CohortPlan> {
        let n = live.len();
        let named = self.mtp_catalog.as_ref()?.graphs().get(online.graph(n)?)?;
        let mut lengths = [0u8; 32];
        let mut total = 0usize;
        let mut ready = 0usize;
        let mut pinned = false;
        for (lane, length) in live.iter().zip(&mut lengths) {
            let Some(sidecar) = lane.mtp.as_ref() else {
                continue;
            };
            pinned |= sidecar.width_one();
            let ceiling =
                ember_core::mtp::lane_ceiling(&sidecar.lane, &sidecar.limits, &named.graph);
            if ceiling == 0 {
                return None;
            }
            *length = ceiling as u8;
            total += ceiling;
            ready += 1;
        }
        let report = |action: &str| {
            if crate::serve_log::trace_batch_enabled() {
                serve_out!(
                    "[wide-choice] n={n} ready={ready} action={action} graph={}",
                    named.name
                );
            }
        };
        if pinned {
            report("pinned");
            return Some(self.deterministic_cohort_plan(live));
        }
        // A dense step retires its sidecars permanently. If the full wave is
        // worth probing/serving, keep new arrivals current on width one until
        // older dense requests retire; never invent state for those requests.
        let capacity = if ready == n {
            total.min(named.graph.packed)
        } else {
            named.graph.packed
        };
        if ready == 0 || !online.prefer_packed(now, n, capacity) {
            report(if ready == 0 {
                "no-sidecars"
            } else {
                "measured-dense-or-calibration"
            });
            return Some(self.ordinary_dense_cohort_plan(live));
        }
        if ready < n {
            report("mixed-preserve");
            return Some(self.deterministic_cohort_plan(live));
        }
        report("packed");
        Some(CohortPlan {
            lanes: cohort_lanes(live),
            groups: vec![CohortGroup {
                kind: CohortKind::Packed,
                lanes: (0..n).collect(),
                spec: Some(RoundPlan {
                    named: named.clone(),
                    submitted: (0..n).collect(),
                    lengths: lengths[..n]
                        .iter()
                        .map(|&len| Some(usize::from(len)))
                        .collect(),
                    total_rows: total,
                }),
            }],
            priced: true,
        })
    }
}
