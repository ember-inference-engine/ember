//! Online measured prefill and state-transfer rung wall costs for the
//! continuous joiner scheduler.
//!
//! The legacy static table in [`crate::continuous::prefill_launch_cost_us`]
//! prices non-prefill state transfers (`init`, `restore`, `snapshot`, `resume`)
//! at 36 ms and narrow prefills at 36–89 ms. On faster GPUs that over-pricing
//! exhausts the boundary stall budget on two state-transfer launches (~0.5 ms
//! real work), spilling short ladders across 3–4 decode rounds.
//!
//! [`PrefillCostTracker`] records rank-local wall times (µs) per rung token
//! bucket on real device launches (disabled in `--deterministic` and CPU-only
//! replays). The leader snapshots the medians into [`PrefillRungCosts`] on its
//! [`super::StepReport`], so every rank evaluates `plan_work` from the exact
//! same leader-owned table while falling back to the static table for any
//! unmeasured bucket.

/// Bucket count: bucket 0 is zero-token state transfers (`init`, `restore`,
/// `snapshot`, `resume`); buckets `1..=6` cover prompt widths up to
/// `128, 256, 512, 1024, 2048, 4096` tokens.
pub(crate) const PREFILL_COST_BUCKETS: usize = 7;

/// Upper token bound for each bucket (index 0 is zero-token state transfers).
const BUCKET_MAX_TOKENS: [usize; PREFILL_COST_BUCKETS] = [0, 128, 256, 512, 1024, 2048, 4096];

/// Sliding window depth per bucket for outlier-resistant medians.
const WINDOW_SAMPLES: usize = 16;

/// Conservative floor (µs) for `WorldAdmission`'s short-turn admission cadence
/// so fast GPUs refill wide C32/C64 waves smoothly without admitting an
/// unbounded serial host burst in one boundary.
pub(crate) const MIN_JOIN_TURN_COST_US: u64 = 8_000;

#[inline]
fn bucket_for(tokens: usize) -> Option<usize> {
    if tokens == 0 {
        return Some(0);
    }
    for (idx, &max_tokens) in BUCKET_MAX_TOKENS.iter().enumerate().skip(1) {
        if tokens <= max_tokens {
            return Some(idx);
        }
    }
    None
}

/// Leader-owned snapshot of median rung wall times (µs) per bucket.
///
/// A zero entry means that bucket has not been observed yet; [`Self::price_us`]
/// falls back to a wider measured prefill bucket (capped by `fallback_us`) or
/// directly to `fallback_us`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PrefillRungCosts {
    medians_us: [u64; PREFILL_COST_BUCKETS],
}

impl PrefillRungCosts {
    /// Construct a snapshot directly from bucket medians (zero = unmeasured).
    #[cfg(test)]
    pub(crate) const fn from_medians(medians_us: [u64; PREFILL_COST_BUCKETS]) -> Self {
        Self { medians_us }
    }

    /// Resolve the modeled stall cost (µs) for a rung staging `tokens` prompt
    /// tokens, falling back to `fallback_us` when unmeasured.
    #[must_use]
    pub(crate) fn price_us(&self, tokens: usize, fallback_us: u64) -> u64 {
        if tokens == 0 {
            let state = self.medians_us[0];
            return if state > 0 { state } else { fallback_us };
        }
        if let Some(idx) = bucket_for(tokens) {
            let direct = self.medians_us[idx];
            if direct > 0 {
                return direct;
            }
            // A wider prefill rung does at least as much work as a narrower
            // one, so its measured median is a conservative upper bound until
            // the narrower bucket is observed directly.
            for &wider in &self.medians_us[(idx + 1)..] {
                if wider > 0 {
                    return wider.min(fallback_us).max(1);
                }
            }
            return fallback_us;
        }
        // `tokens > 4096`: extrapolate from measured 2048 -> 4096 buckets when
        // available, else scale linearly from 4096, else fall back.
        let last = self.medians_us[PREFILL_COST_BUCKETS - 1];
        if last == 0 {
            return fallback_us;
        }
        let last_width = BUCKET_MAX_TOKENS[PREFILL_COST_BUCKETS - 1];
        let prev = self.medians_us[PREFILL_COST_BUCKETS - 2];
        let prev_width = BUCKET_MAX_TOKENS[PREFILL_COST_BUCKETS - 2];
        if prev > 0 && last > prev {
            let extra = u128::try_from(tokens - last_width).unwrap_or(u128::MAX);
            let slope = u128::from(last - prev);
            let span = u128::try_from(last_width - prev_width).unwrap_or(1);
            let add = u64::try_from(extra.saturating_mul(slope) / span).unwrap_or(u64::MAX);
            last.saturating_add(add)
        } else {
            let scaled = (u128::from(last).saturating_mul(tokens as u128))
                .div_ceil(u128::try_from(last_width).unwrap_or(1));
            u64::try_from(scaled).unwrap_or(u64::MAX).max(1)
        }
    }

    /// Short-turn admission cost (µs) for `WorldAdmission`'s busy join limit:
    /// two state transfers (`init`/`restore` + `snapshot`) plus the narrowest
    /// measured prefill bucket (`<= 1024`), clamped below by
    /// [`MIN_JOIN_TURN_COST_US`]. Returns `None` until at least one prefill
    /// bucket in `1..=1024` has been measured.
    #[must_use]
    pub(crate) fn join_turn_cost_us(&self) -> Option<u64> {
        let narrow_prefill = self.medians_us[1..=4].iter().copied().find(|&us| us > 0)?;
        let state = if self.medians_us[0] > 0 {
            self.medians_us[0]
        } else {
            1_000
        };
        let total = state.saturating_mul(2).saturating_add(narrow_prefill);
        Some(total.max(MIN_JOIN_TURN_COST_US))
    }
}

#[derive(Clone, Debug)]
struct BucketWindow {
    samples: [u64; WINDOW_SAMPLES],
    len: u8,
    cursor: u8,
    median_us: u64,
}

impl Default for BucketWindow {
    fn default() -> Self {
        Self {
            samples: [0; WINDOW_SAMPLES],
            len: 0,
            cursor: 0,
            median_us: 0,
        }
    }
}

impl BucketWindow {
    fn observe(&mut self, wall_us: u64) {
        let sample = wall_us.max(1);
        let idx = usize::from(self.cursor);
        self.samples[idx] = sample;
        self.cursor = ((idx + 1) % WINDOW_SAMPLES) as u8;
        if usize::from(self.len) < WINDOW_SAMPLES {
            self.len += 1;
        }
        let n = usize::from(self.len);
        let mut sorted = [0u64; WINDOW_SAMPLES];
        sorted[..n].copy_from_slice(&self.samples[..n]);
        sorted[..n].sort_unstable();
        // Lower-middle median: a single cold upload spike on sample 1 is
        // immediately shed on sample 2, while odd counts pick the exact median.
        self.median_us = sorted[(n - 1) / 2];
    }
}

/// Rank-local rolling median tracker for prefill and state-transfer rung walls.
#[derive(Clone, Debug, Default)]
pub(crate) struct PrefillCostTracker {
    buckets: [BucketWindow; PREFILL_COST_BUCKETS],
}

impl PrefillCostTracker {
    /// Record one completed device rung's wall duration (µs) for `tokens`
    /// staged prompt tokens (`0` for state transfers).
    pub(crate) fn observe(&mut self, tokens: usize, wall_us: u64) {
        if let Some(idx) = bucket_for(tokens) {
            self.buckets[idx].observe(wall_us);
        }
    }

    /// Snapshot the current bucket medians in O(1) without sorting or allocating.
    #[must_use]
    pub(crate) fn snapshot(&self) -> PrefillRungCosts {
        let mut medians_us = [0u64; PREFILL_COST_BUCKETS];
        for (dst, bucket) in medians_us.iter_mut().zip(&self.buckets) {
            *dst = bucket.median_us;
        }
        PrefillRungCosts { medians_us }
    }

    /// Convenience shortcut to [`PrefillRungCosts::join_turn_cost_us`].
    #[must_use]
    pub(crate) fn join_turn_cost_us(&self) -> Option<u64> {
        self.snapshot().join_turn_cost_us()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unmeasured_costs_fall_back_verbatim() {
        let empty = PrefillRungCosts::default();
        assert_eq!(empty.price_us(0, 36_000), 36_000);
        assert_eq!(empty.price_us(128, 36_000), 36_000);
        assert_eq!(empty.price_us(512, 64_000), 64_000);
        assert_eq!(empty.price_us(8192, 517_000), 517_000);
        assert_eq!(empty.join_turn_cost_us(), None);
    }

    #[test]
    fn tracker_sheds_single_cold_spike_and_bounds_narrow_by_wider() {
        let mut tracker = PrefillCostTracker::default();
        tracker.observe(0, 400);
        // Cold first launch spike at 1024 tokens, then steady 18 ms launches.
        tracker.observe(1024, 140_000);
        tracker.observe(1024, 18_000);
        tracker.observe(1024, 18_500);
        let snap = tracker.snapshot();
        assert_eq!(snap.price_us(0, 36_000), 400);
        assert_eq!(snap.price_us(1024, 89_000), 18_500);
        // Narrower unmeasured bucket uses wider measured upper bound (18.5 ms < 64 ms).
        assert_eq!(snap.price_us(256, 64_000), 18_500);
        // Wider unmeasured bucket never under-prices from narrower bucket.
        assert_eq!(snap.price_us(2048, 139_000), 139_000);
        // Join turn cost = 2 * 400 + 18_500 = 19_300 (>= 8_000 floor).
        assert_eq!(snap.join_turn_cost_us(), Some(19_300));
    }

    #[test]
    fn join_turn_cost_respects_floor_and_extrapolation_above_4096() {
        let mut tracker = PrefillCostTracker::default();
        tracker.observe(0, 300);
        tracker.observe(128, 4_000);
        tracker.observe(2048, 40_000);
        tracker.observe(4096, 70_000);
        let snap = tracker.snapshot();
        // 2 * 300 + 4_000 = 4_600 -> clamped to MIN_JOIN_TURN_COST_US (8_000).
        assert_eq!(snap.join_turn_cost_us(), Some(MIN_JOIN_TURN_COST_US));
        // Extrapolation above 4096 uses 2048 -> 4096 slope (30_000 / 2048).
        assert_eq!(snap.price_us(6144, 391_000), 100_000);
    }
}
