//! Scored evidence for the crowded pricing correction.
//!
//! Verification supplies a device confidence row and the host forecast that
//! priced it. The same row yields two independent corrections: the per-slot
//! estimates that calibrate a later forecast at one generation, and the paired
//! device/host curves that teach the packed-surplus model how concentrated the
//! two sides are. A row is folded into both, but the pair is built from the
//! factors and forecasts in force *before* this row is learned, so it cannot
//! leak its own outcome back into its price.

use super::super::depth_history::discount_factor;
use super::{
    Curve, Estimate, FactorCounts, Feedback, Pair, Pricing, Request, RoundCalibration, SmallF32, D,
};

const FACTOR_CAP: f64 = 2.0;

impl Estimate {
    /// Fold one observation into a bounded running mean.
    ///
    /// The new observation has unit mass: the weight grows to `cap`, and each
    /// mean moves by exactly `1/weight` of its distance to the sample. Keeping
    /// the weight means a generation reset and a reused slot start cold without
    /// the caller having to reconstruct older evidence.
    fn observe(&mut self, actual: f64, predicted: f64, cap: f64) {
        self.weight = (self.weight + 1.0).min(cap);
        self.actual += (actual - self.actual) / self.weight;
        self.predicted += (predicted - self.predicted) / self.weight;
    }

    /// The acceptance multiplier and whether the upper bound truncated it.
    ///
    /// An estimate with no predicted mass carries no ratio; a real one is
    /// clamped so a tiny or single-sample ratio cannot invert or explode the
    /// allocation.
    fn factor(self) -> (f64, bool) {
        if self.predicted > 1e-6 {
            let raw = self.actual / self.predicted;
            (raw.clamp(0.0, FACTOR_CAP), raw > FACTOR_CAP)
        } else {
            (1.0, false)
        }
    }
}

impl Pricing {
    fn request_for(&self, slot: usize, generation: i64) -> Option<&Request> {
        self.requests
            .get(slot)
            .and_then(Option::as_ref)
            .filter(|request| request.generation == generation)
    }

    fn factor_at(&self, request: Option<&Request>, depth: usize) -> (f64, bool) {
        let estimate = match request {
            Some(request)
                if request
                    .estimates
                    .get(depth)
                    .is_some_and(|estimate| estimate.weight > 0.0) =>
            {
                request.estimates[depth]
            }
            _ => self.population_estimate(depth),
        };
        estimate.factor()
    }

    /// Per-depth factors for one physical slot and request generation.
    ///
    /// A slot only owns evidence for the generation that wrote it. Any other
    /// generation, and any depth this slot has not verified yet, falls back to
    /// the population estimate for that depth.
    #[cfg(test)]
    pub(super) fn factors(&self, slot: usize, generation: i64, depths: usize) -> Curve {
        let request = self.request_for(slot, generation);
        (0..depths)
            .map(|depth| self.factor_at(request, depth).0)
            .collect()
    }

    /// Precompute per-depth population multipliers once per wave so wide cohorts
    /// do not repeat the same `actual / predicted` divisions on every lane.
    #[inline]
    pub(crate) fn population_factors(&self, depths: usize) -> [(f64, bool); D] {
        let depths = depths.min(D);
        let mut out = [(1.0, false); D];
        for (depth, slot) in out.iter_mut().enumerate().take(depths) {
            *slot = self.population_estimate(depth).factor();
        }
        out
    }

    /// Calibrate a mean forecast directly into `out`, up to `out.len().min(D)`,
    /// reusing precomputed [`Self::population_factors`] for the wave.
    #[inline]
    pub(crate) fn correct_into_with_pop(
        &self,
        slot: usize,
        generation: i64,
        out: &mut [f64],
        counts: Option<&mut FactorCounts>,
        pop_factors: &[(f64, bool); D],
        mean: impl Fn(usize) -> f64,
    ) {
        let depths = out.len().min(D);
        let req_estimates = self
            .request_for(slot, generation)
            .map(|request| request.estimates.as_slice());
        let mut minimum: f64 = 1.0;
        let mut hits = 0usize;
        for (depth, dst) in out[..depths].iter_mut().enumerate() {
            let (factor, hit) = match req_estimates.and_then(|est| est.get(depth)) {
                Some(estimate) if estimate.weight > 0.0 => estimate.factor(),
                _ => pop_factors[depth],
            };
            minimum = minimum.min(mean(depth) * factor);
            *dst = minimum;
            hits += usize::from(hit);
        }
        if let Some(counts) = counts {
            counts.reads += depths;
            counts.hits += hits;
        }
    }

    /// Calibrate a mean forecast directly into `out`, up to `out.len().min(D)`.
    ///
    /// Each depth is multiplied by its own factor before the running minimum
    /// from one. Correcting before the minimum is what keeps a locally
    /// over-confident depth from lifting a later, cheaper depth above it.
    pub(crate) fn correct_into(
        &self,
        slot: usize,
        generation: i64,
        out: &mut [f64],
        counts: Option<&mut FactorCounts>,
        mean: impl Fn(usize) -> f64,
    ) {
        let depths = out.len().min(D);
        let request = self.request_for(slot, generation);
        let mut minimum: f64 = 1.0;
        let corrections = out[..depths].iter_mut().enumerate().map(|(depth, dst)| {
            let (factor, hit) = self.factor_at(request, depth);
            minimum = minimum.min(mean(depth) * factor);
            *dst = minimum;
            hit
        });
        if let Some(counts) = counts {
            counts.reads += depths;
            counts.hits += corrections.filter(|&hit| hit).count();
        } else {
            corrections.for_each(drop);
        }
    }

    /// Calibrate a mean forecast with the factors for this slot and generation.
    ///
    /// Each depth is multiplied by its own factor before the running minimum
    /// from one. Correcting before the minimum is what keeps a locally
    /// over-confident depth from lifting a later, cheaper depth above it.
    pub(crate) fn correct(
        &self,
        slot: usize,
        generation: i64,
        depths: usize,
        counts: Option<&mut FactorCounts>,
        mean: impl Fn(usize) -> f64,
    ) -> Curve {
        let depths = depths.min(D);
        let mut curve = vec![0.0; depths];
        self.correct_into(slot, generation, &mut curve, counts, mean);
        curve
    }

    /// Fold one committed confidence row into the calibration state.
    ///
    /// The row's pair is the pre-update device prefix and host forecast,
    /// calibrated by the factors this row would have been priced with. Only
    /// verified depths (`observed`) learn a target; the remaining confidence
    /// depths are still part of the paired shape because the allocator priced
    /// that whole device prefix.
    pub(crate) fn observe(
        &mut self,
        round: &mut RoundCalibration,
        slot: usize,
        generation: i64,
        forecast: &super::super::AcceptanceProfile,
        row: Feedback<'_>,
    ) {
        if row.confidence.is_empty() {
            return;
        }

        // The confidence product is accumulated in f32: this is the device
        // forecast the row was captured with, not a derived f64 approximation.
        // Only the captured prefix exists; the rest of the wire pair stays zero
        // rather than inventing a curve past the physical packet's depth.
        let pair_depth = row.confidence.len().min(D);
        let mut cumulative = [0.0f32; D];
        let mut prefix = 1.0f32;
        for (dst, &confidence) in cumulative[..pair_depth]
            .iter_mut()
            .zip(row.confidence.iter())
        {
            prefix *= confidence;
            *dst = prefix;
        }

        // Build the paired curves before the estimates absorb this row. Both
        // sides run a minimum from one, so a correction can only lower the
        // probability the surplus model sees at a later depth.
        let mut pair = Pair {
            depth: pair_depth,
            actual: SmallF32::with_capacity(pair_depth),
            host: SmallF32::with_capacity(pair_depth),
        };
        let mut device = 1.0f64;
        let mut host = 1.0f64;
        {
            let request = self.request_for(slot, generation);
            for (depth, &prefix) in cumulative[..pair_depth].iter().enumerate() {
                let (factor, _) = self.factor_at(request, depth);
                device = device.min(f64::from(prefix) * factor);
                host = host.min(forecast.mean_at(depth) * factor);
                pair.actual.push(device as f32);
                pair.host.push(host as f32);
            }
        }

        // A reused slot never inherits another request's evidence. The new
        // request starts with this row's timestamp at every depth so a depth
        // first verified later ages from this row instead of from zero.
        if self.requests.len() <= slot {
            self.requests.resize_with(slot + 1, || None);
        }
        match &mut self.requests[slot] {
            Some(request) if request.generation == generation => {
                if request.estimates.len() < pair_depth {
                    request.estimates.resize(pair_depth, Estimate::default());
                    request.at.resize(pair_depth, request.first_at);
                }
            }
            Some(request) => {
                request.generation = generation;
                request.first_at = row.generated_before;
                request.estimates.clear();
                request.estimates.resize(pair_depth, Estimate::default());
                request.at.clear();
                request.at.resize(pair_depth, row.generated_before);
            }
            entry @ None => {
                *entry = Some(Request {
                    generation,
                    first_at: row.generated_before,
                    estimates: vec![Estimate::default(); pair_depth],
                    at: vec![row.generated_before; pair_depth],
                });
            }
        }
        let request = self.requests[slot]
            .as_mut()
            .expect("a request was just initialized for this slot");
        round.ensure_len(pair_depth);
        let round_aggregates = round.as_mut_slice();

        let verified = row.observed.min(pair_depth);
        for (depth, &prefix) in cumulative[..verified].iter().enumerate() {
            let target = match row.survival.and_then(|row| row.get(depth)) {
                Some(&survival) => f64::from(survival),
                None if depth < row.accepted => 1.0,
                None => 0.0,
            };
            let predicted = f64::from(prefix);
            let estimate = &mut request.estimates[depth];

            if estimate.weight == 0.0 {
                // A cold depth starts from the device prefix and the
                // population's current correction, with two observations of
                // prior confidence. This row is then the third.
                let (population_factor, _) =
                    Pricing::population_estimate_from(&self.population, depth).factor();
                estimate.predicted = predicted.max(0.05);
                estimate.actual = (estimate.predicted * population_factor).min(1.0);
                estimate.weight = 2.0;
            }

            // Even a just-seeded depth has aged since the request recorded
            // its timestamp. A depth first verified several launches into the
            // generation must not keep the full cold seed.
            let age = row.generated_before.saturating_sub(request.at[depth]);
            estimate.weight *= discount_factor(age);

            estimate.observe(target, predicted, 32.0);
            request.at[depth] = row.generated_before;

            let aggregate = &mut round_aggregates[depth];
            aggregate.0 += target;
            aggregate.1 += predicted;
            aggregate.2 += 1;
        }

        // The shallow history is the scalar prefix pair. Deeper histories keep
        // the whole paired curve only when there is more than one depth to
        // price. Record exact added/evicted deltas into any initialized tables
        // so `factor()` merges only the changed entries instead of re-sorting
        // the entire ring every round.
        let a0 = pair.actual[0];
        let h0 = pair.host[0];
        let evicted_one = self.one.push((a0, h0));
        let evicted_deep = if pair_depth > 1 {
            self.deep.push(pair)
        } else {
            None
        };
        let tables = self.tables.get_mut();
        if let Some(first) = tables.first_mut() {
            first.record_one(
                (f64::from(a0), f64::from(h0)),
                evicted_one.map(|(a, h)| (f64::from(a), f64::from(h))),
            );
        }
        if pair_depth > 1 && tables.len() > 1 {
            let added_pair = &self.deep.entries[self.deep.last_pushed_index()];
            let max_affected = added_pair
                .depth
                .max(evicted_deep.as_ref().map_or(0, |p| p.depth));
            for (offset, table) in tables
                .iter_mut()
                .enumerate()
                .skip(1)
                .take(max_affected.saturating_sub(1))
            {
                let depth = offset + 1;
                let added = (added_pair.depth >= depth)
                    .then(|| (&added_pair.actual[..depth], &added_pair.host[..depth]));
                let evicted = evicted_deep
                    .as_ref()
                    .filter(|p| p.depth >= depth)
                    .map(|p| (&p.actual[..depth], &p.host[..depth]));
                table.record_deep(added, evicted);
            }
        }
    }

    /// Apply this round's scored evidence to the global population estimates.
    ///
    /// Each observed depth contributes one vote, averaged across the slots
    /// that verified it this round. A depth no lane verified is censored, not
    /// a failure, and does not move the population.
    pub(crate) fn finish(&mut self, round: RoundCalibration) {
        let aggregates = round.as_slice();
        self.ensure_population(aggregates.len());
        for (estimate, &(actual, predicted, count)) in
            self.population.iter_mut().zip(aggregates.iter())
        {
            if count == 0 {
                continue;
            }
            let samples = count as f64;
            estimate.observe(actual / samples, predicted / samples, 64.0);
        }
    }
}
