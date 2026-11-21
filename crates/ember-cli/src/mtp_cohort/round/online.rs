//! Boot-local comparison of a single packed launch with an ordinary dense step.
//! A capture with 16 rows occupied by 9 requests is not a price for 16 requests.
use std::time::Instant;

use crate::mtp_serve::{
    CohortSample, RateWindow, RoundKind, SpeculativeCatalog, VerificationPolicy,
    ROUND_COST_MIN_SAMPLES, ROUND_COST_TTL,
};

const TARGETS: [&str; 3] = [
    "packed-speculative8x8-drafts7-tokens64",
    "packed-speculative16x8-drafts7-tokens128",
    "packed-speculative32x8-drafts7-tokens128",
];
const FIRST: usize = 8;

#[derive(Default, Clone)]
struct Prices {
    dense: RateWindow,
    packed: RateWindow,
    last_packed: Option<Instant>,
}

pub(crate) struct OnlineWide {
    graphs: [usize; TARGETS.len()],
    prices: Vec<Prices>,
}

impl OnlineWide {
    pub(crate) fn new(catalog: &SpeculativeCatalog, policy: &VerificationPolicy) -> Option<Self> {
        if catalog.host_staged_engram() || !policy.adaptive || policy.draft_tokens < 7 {
            return None;
        }
        let mut graphs = [0; TARGETS.len()];
        let mut max = 0;
        for (slot, name) in graphs.iter_mut().zip(TARGETS) {
            let Some(index) = catalog.graphs().iter().position(|g| {
                g.name == name
                    // Exact host lengths fit at P=B*W. Below that (B32/P128)
                    // this rule requires the device's packed-prefix allocator.
                    && (g.device_prefix || g.graph.packed >= g.graph.batch * g.graph.width)
                    && (policy.max_verification_tokens == 0
                        || g.graph.packed <= policy.max_verification_tokens)
            }) else {
                break;
            };
            let batch = catalog.graphs()[index].graph.batch;
            // A pinned row or an intervening join still needs a continuation.
            if !catalog
                .graphs()
                .iter()
                .any(|g| g.graph.width == 1 && g.graph.batch == batch)
            {
                break;
            }
            *slot = index;
            max = batch;
        }
        if max < FIRST {
            return None;
        }
        Some(Self {
            graphs,
            prices: vec![Prices::default(); max - FIRST + 1],
        })
    }

    pub(crate) fn max_lanes(&self) -> usize {
        FIRST - 1 + self.prices.len()
    }

    fn bucket(&self, n: usize) -> Option<usize> {
        (FIRST..=self.max_lanes())
            .contains(&n)
            .then(|| (n.next_power_of_two() / FIRST).ilog2() as usize)
    }

    pub(crate) fn graph(&self, n: usize) -> Option<usize> {
        Some(self.graphs[self.bucket(n)?])
    }

    pub(crate) fn observe_dense(&mut self, n: usize, us: u64, kind: RoundKind) {
        if kind == RoundKind::Steady && us != 0 && (FIRST..=self.max_lanes()).contains(&n) {
            self.prices[n - FIRST]
                .dense
                .push(CohortSample::new(n, n, us));
        }
    }

    pub(crate) fn observe_packed(
        &mut self,
        now: Instant,
        name: &str,
        n: usize,
        emitted: usize,
        us: u64,
        kind: RoundKind,
    ) {
        let Some(bucket) = self.bucket(n) else { return };
        if name != TARGETS[bucket] || kind != RoundKind::Steady || us == 0 || emitted == 0 {
            return;
        }
        let price = &mut self.prices[n - FIRST];
        if !fresh(price.last_packed, now) {
            price.packed = RateWindow::default();
        }
        price.last_packed = Some(now);
        price.packed.push(CohortSample::new(n, emitted, us));
    }

    /// `capacity` is the sum of current legal ceilings, capped by paid rows.
    /// Compare total emitted tokens / total wall; a tie is not a reason to speculate.
    pub(crate) fn prefer_packed(&self, now: Instant, n: usize, capacity: usize) -> bool {
        if capacity <= n || !(FIRST..=self.max_lanes()).contains(&n) {
            return false;
        }
        let price = &self.prices[n - FIRST];
        if !fresh(price.last_packed, now) || price.packed.len() < ROUND_COST_MIN_SAMPLES {
            return true;
        }
        // Dense demotes the wave, so probe packed first. A subsequent eligible
        // wave can exploit the result once ordinary dense has supplied a price.
        if price.dense.len() < ROUND_COST_MIN_SAMPLES {
            return false;
        }
        let (emitted, packed_us, k) = price.packed.totals();
        let (dense_tokens, dense_us, _) = price.dense.totals();
        u128::from(emitted.min((capacity * k) as u64)) * u128::from(dense_us)
            > u128::from(dense_tokens) * u128::from(packed_us)
    }
}

fn fresh(last: Option<Instant>, now: Instant) -> bool {
    last.is_some_and(|t| now.saturating_duration_since(t) <= ROUND_COST_TTL)
}
