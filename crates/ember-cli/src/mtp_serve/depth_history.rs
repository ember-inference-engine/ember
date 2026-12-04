//! Per-depth acceptance histories for speculative decoding.
//!
//! Each draft depth carries a [`PrefixEstimate`]: a running mean with a
//! recency weight. The weight starts small, grows by one observation at a time
//! up to a hard cap, and decays with a 128-token half-life. [`AcceptanceProfile`]
//! keeps one estimate per draft depth and folds verified rounds and confidence
//! rows into them.
//!
//! This is Ember's implementation of the acceptance curve the reference
//! scheduler reads (`helios/src/scheduler/speculation.rs:59-87`, Apache-2.0;
//! see NOTICE). The expression, the snapshot contract and the tests are
//! Ember's; the EWMA shape, the `0.5^(depth+1)` prior and the 128-token
//! half-life are behavior the package and the recorded ledger require, not
//! translated source. [`AcceptanceProfileSnapshot`] is the stable recorded
//! form: the shipping replay restores its raw bit patterns directly and derives
//! the curve with this estimator, so no earlier runtime type converts the state
//! and a replay never starts from decimal text.

use serde::{Deserialize, Serialize};

/// The weight of a freshly seeded estimate.
const INITIAL_WEIGHT: f64 = 2.0;

/// The most weight a single prefix estimate may hold.
const MAX_WEIGHT: f64 = 128.0;

/// Generated tokens after which an estimate's weight has halved.
const DISCOUNT_HALF_LIFE: f64 = 128.0;

/// Adjacent rounds usually advance by only a few tokens. Cache the factor,
/// not the discounted weight: each depth retains its own evidence and age.
pub(super) fn discount_factor(age: u32) -> f64 {
    fn compute(age: u32) -> f64 {
        // Replay compares raw bits. Use the same exp2 on this host for both
        // paths, rather than rounded constants or an iterated product.
        (-f64::from(age) / DISCOUNT_HALF_LIFE).exp2()
    }
    const N: usize = 32;
    static RECENT: std::sync::LazyLock<[f64; N]> =
        std::sync::LazyLock::new(|| std::array::from_fn(|age| compute(age as u32)));
    if age < N as u32 {
        RECENT[age as usize]
    } else {
        compute(age)
    }
}

/// Per-depth survival for a multi-lane packed round on agent text.
///
pub(crate) const MULTI_LANE_AGENT_TEXT_PRIOR: [f32; super::MAX_SPECULATIVE_DRAFTS] = {
    const HEAD: [f32; 7] = [
        0.8488995, 0.72063037, 0.61174276, 0.5193081, 0.44084042, 0.3742292, 0.31768298,
    ];
    let mut prior = [0.0f32; super::MAX_SPECULATIVE_DRAFTS];
    let mut p = 1.0f64;
    let mut depth = 0usize;
    while depth < super::MAX_SPECULATIVE_DRAFTS {
        p *= 0.8488995_f64;
        prior[depth] = if depth < HEAD.len() {
            HEAD[depth]
        } else {
            p as f32
        };
        depth += 1;
    }
    prior
};

/// One depth's acceptance mean and the weight of the evidence behind it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrefixEstimate {
    mean: f64,
    weight: f64,
    observed_at: u32,
}

impl PrefixEstimate {
    /// Seed an estimate at `mean` with two observations at `observed_at`.
    #[must_use]
    pub const fn new(mean: f64, observed_at: u32) -> Self {
        Self {
            mean,
            weight: INITIAL_WEIGHT,
            observed_at,
        }
    }

    /// The weight remaining at `generated`, before taking a new observation.
    fn discounted_weight(&self, generated: u32) -> f64 {
        self.weight * discount_factor(generated.saturating_sub(self.observed_at))
    }

    /// Fold one observation taken at `generated` into the estimate.
    pub fn observe(&mut self, value: f64, generated: u32) {
        debug_assert!(value.is_finite() && (0.0..=1.0).contains(&value));
        let weight = (self.discounted_weight(generated) + 1.0).min(MAX_WEIGHT);
        self.mean += (value - self.mean) / weight;
        self.weight = weight;
        self.observed_at = generated;
    }

    /// The estimate's raw mean.
    #[must_use]
    pub fn mean(&self) -> f64 {
        self.mean
    }
}

const INLINE_PREFIXES: usize = 7;

fn cold_mean(depth: usize) -> f64 {
    f64::from(0.5_f32.powi(depth as i32 + 1))
}

fn cold_estimate(depth: usize, observed_at: u32) -> PrefixEstimate {
    PrefixEstimate::new(cold_mean(depth), observed_at)
}

#[derive(Clone, Debug)]
enum InlinePrefixes {
    Inline {
        len: u8,
        buf: [PrefixEstimate; INLINE_PREFIXES],
    },
    Heap(Vec<PrefixEstimate>),
}

impl InlinePrefixes {
    const fn empty() -> Self {
        Self::Inline {
            len: 0,
            buf: [PrefixEstimate::new(0.0, 0); INLINE_PREFIXES],
        }
    }

    fn as_slice(&self) -> &[PrefixEstimate] {
        match self {
            Self::Inline { len, buf } => &buf[..usize::from(*len)],
            Self::Heap(vec) => vec.as_slice(),
        }
    }

    fn as_mut_slice(&mut self) -> &mut [PrefixEstimate] {
        match self {
            Self::Inline { len, buf } => &mut buf[..usize::from(*len)],
            Self::Heap(vec) => vec.as_mut_slice(),
        }
    }

    fn get(&self, depth: usize) -> Option<PrefixEstimate> {
        self.as_slice().get(depth).copied()
    }

    fn materialize_to(&mut self, needed: usize, cold_at: u32) {
        match self {
            Self::Inline { len, buf } => {
                let cur = usize::from(*len);
                if needed <= cur {
                    return;
                }
                if needed <= INLINE_PREFIXES {
                    for (depth, slot) in buf.iter_mut().enumerate().take(needed).skip(cur) {
                        *slot = cold_estimate(depth, cold_at);
                    }
                    *len = needed as u8;
                } else {
                    let mut vec = Vec::with_capacity(needed);
                    vec.extend_from_slice(&buf[..cur]);
                    for depth in cur..needed {
                        vec.push(cold_estimate(depth, cold_at));
                    }
                    *self = Self::Heap(vec);
                }
            }
            Self::Heap(vec) => {
                let cur = vec.len();
                if needed > cur {
                    vec.reserve(needed - cur);
                    for depth in cur..needed {
                        vec.push(cold_estimate(depth, cold_at));
                    }
                }
            }
        }
    }
}

/// Acceptance estimates for the `T-1` draft depths, zero-indexed.
#[derive(Clone, Debug)]
pub struct AcceptanceProfile {
    depths: InlinePrefixes,
    logical_len: usize,
    cold_at: u32,
    rounds: u64,
}

impl PartialEq for AcceptanceProfile {
    fn eq(&self, other: &Self) -> bool {
        self.rounds == other.rounds
            && self.logical_len == other.logical_len
            && (0..self.logical_len).all(|d| self.estimate_at(d) == other.estimate_at(d))
    }
}

impl Default for AcceptanceProfile {
    fn default() -> Self {
        Self::new(super::MAX_SPECULATIVE_DRAFTS + 1)
    }
}

impl AcceptanceProfile {
    /// A profile for `token_capacity` tokens: `T-1` depths, each seeded with
    /// the half-per-depth prior `2^-(depth+1)`.
    ///
    /// The prior is generated in `f32`, the width the recorded ledger and the
    /// population prior use, then widened for the estimator. That keeps a
    /// restored/new profile's cold curve bit-identical to the one the recorded
    /// producer held, including `f32`'s underflow past its subnormal range;
    /// computing the chain in `f64` would carry a different prior at very
    /// large capacities even though legal graphs stay at width eight.
    #[must_use]
    pub fn new(token_capacity: usize) -> Self {
        Self {
            depths: InlinePrefixes::empty(),
            logical_len: token_capacity.saturating_sub(1),
            cold_at: 0,
            rounds: 0,
        }
    }

    /// A profile whose depth priors are `prior`, observed at `generated`.
    #[must_use]
    pub fn from_prior_at(prior: &[f32], generated: u32) -> Self {
        let logical_len = prior.len();
        let mut trimmed_len = logical_len;
        while trimmed_len > 0
            && prior[trimmed_len - 1].to_bits() == 0.5_f32.powi(trimmed_len as i32).to_bits()
        {
            trimmed_len -= 1;
        }
        let depths = if trimmed_len <= INLINE_PREFIXES {
            let mut buf = [PrefixEstimate::new(0.0, 0); INLINE_PREFIXES];
            for (dst, &mean) in buf.iter_mut().zip(&prior[..trimmed_len]) {
                *dst = PrefixEstimate::new(f64::from(mean), generated);
            }
            InlinePrefixes::Inline {
                len: trimmed_len as u8,
                buf,
            }
        } else {
            InlinePrefixes::Heap(
                prior[..trimmed_len]
                    .iter()
                    .map(|&mean| PrefixEstimate::new(f64::from(mean), generated))
                    .collect(),
            )
        };
        Self {
            depths,
            logical_len,
            cold_at: generated,
            rounds: 0,
        }
    }

    fn estimate_at(&self, depth: usize) -> PrefixEstimate {
        debug_assert!(depth < self.logical_len);
        self.depths
            .get(depth)
            .unwrap_or_else(|| cold_estimate(depth, self.cold_at))
    }

    /// The number of observed rounds.
    #[must_use]
    pub fn rounds(&self) -> u64 {
        self.rounds
    }

    /// The exact state a planner decision read.
    pub(crate) fn snapshot(&self) -> AcceptanceProfileSnapshot {
        AcceptanceProfileSnapshot {
            prefixes: (0..self.logical_len)
                .map(|depth| {
                    let estimate = self.estimate_at(depth);
                    PrefixEstimateSnapshot {
                        mean_bits: estimate.mean.to_bits(),
                        weight_bits: estimate.weight.to_bits(),
                        observed_at: estimate.observed_at,
                    }
                })
                .collect(),
            rounds: self.rounds,
        }
    }

    /// Restore a recorded profile from its exact bit snapshot.
    ///
    /// The snapshot is the stable public ledger schema
    /// ([`AcceptanceProfileSnapshot`]); only the recorded bits, weights and
    /// observation positions are consumed. No token text or request identity
    /// is involved, and no decimal round-trip can move a bit.
    #[cfg(test)]
    pub(crate) fn from_snapshot(snapshot: &AcceptanceProfileSnapshot) -> Self {
        let logical_len = snapshot.prefixes.len();
        let to_estimate = |prefix: &PrefixEstimateSnapshot| PrefixEstimate {
            mean: f64::from_bits(prefix.mean_bits),
            weight: f64::from_bits(prefix.weight_bits),
            observed_at: prefix.observed_at,
        };
        let depths = if logical_len <= INLINE_PREFIXES {
            let mut buf = [PrefixEstimate::new(0.0, 0); INLINE_PREFIXES];
            for (dst, src) in buf.iter_mut().zip(&snapshot.prefixes) {
                *dst = to_estimate(src);
            }
            InlinePrefixes::Inline {
                len: logical_len as u8,
                buf,
            }
        } else {
            InlinePrefixes::Heap(snapshot.prefixes.iter().map(to_estimate).collect())
        };
        Self {
            depths,
            logical_len,
            cold_at: 0,
            rounds: snapshot.rounds,
        }
    }

    /// Monotone mean acceptance, one value per depth.
    ///
    /// Each element is the running minimum of the raw means at and before that
    /// depth, starting from an initial bound of one.
    #[must_use]
    pub(crate) fn curve(&self) -> Vec<f64> {
        self.curve_iter().collect()
    }

    /// The monotone mean acceptance curve as a lazy iterator.
    pub(crate) fn curve_iter(&self) -> impl Iterator<Item = f64> + '_ {
        (0..self.logical_len).scan(1.0_f64, |minimum, depth| {
            *minimum = (*minimum).min(self.estimate_at(depth).mean());
            Some(*minimum)
        })
    }

    /// The raw mean at a zero-based `depth`, or zero when out of range.
    #[must_use]
    pub(crate) fn mean_at(&self, depth: usize) -> f64 {
        if depth >= self.logical_len {
            0.0
        } else {
            self.estimate_at(depth).mean()
        }
    }

    /// Expected accepted tokens for a wave of `width` tokens.
    ///
    /// The monotone acceptance curve is folded up to the first `width-1`
    /// depths, raising each value to `alpha`. A zero-width wave accepts nothing;
    /// a one-token wave accepts one.
    #[must_use]
    pub(crate) fn expected_tokens(&self, width: usize, alpha: f32) -> f64 {
        if width == 0 {
            return 0.0;
        }
        let alpha = f64::from(alpha);
        let mut draft_yield = 0.0;
        for probability in self.curve_iter().take(width - 1) {
            draft_yield += probability.powf(alpha);
        }
        1.0 + draft_yield
    }

    /// Observe per-token marginal confidences at `generated`.
    ///
    /// The marginal products are accumulated in `f32` and fed to the first
    /// `min(planned-1, depth capacity)` depths. The round is counted even when
    /// no depth is updated.
    pub(crate) fn observe_confidence(
        &mut self,
        confidence: &[f32],
        planned: usize,
        generated: u32,
    ) {
        let limit = planned
            .saturating_sub(1)
            .min(self.logical_len)
            .min(confidence.len());
        self.depths.materialize_to(limit, self.cold_at);
        let mut cumulative = 1.0_f32;
        for (estimate, &marginal) in self
            .depths
            .as_mut_slice()
            .iter_mut()
            .zip(confidence)
            .take(limit)
        {
            cumulative *= marginal;
            estimate.observe(f64::from(cumulative), generated);
        }
        self.rounds = self.rounds.saturating_add(1);
    }

    /// Observe one verified round at `generated`.
    ///
    /// A rejected round observes every offered depth; an accepted round
    /// observes the accepted prefix. At each observed degree a finite value in
    /// `0..=1` from `survival` replaces the binary accepted indicator; a
    /// missing or invalid row entry falls back to that indicator. An empty
    /// offer is ignored.
    pub(crate) fn observe_round(
        &mut self,
        offered: usize,
        accepted: usize,
        rejected: bool,
        generated: u32,
        survival: Option<&[f32]>,
    ) {
        if offered == 0 {
            return;
        }
        let accepted = accepted.min(offered);
        let observed = if rejected { offered } else { accepted };
        let observed = observed.min(self.logical_len);
        self.depths.materialize_to(observed, self.cold_at);
        for (index, estimate) in self
            .depths
            .as_mut_slice()
            .iter_mut()
            .take(observed)
            .enumerate()
        {
            let binary = if index < accepted { 1.0 } else { 0.0 };
            let value = survival
                .and_then(|row| row.get(index))
                .copied()
                .filter(|value| value.is_finite() && (0.0..=1.0).contains(value))
                .map_or(binary, f64::from);
            estimate.observe(value, generated);
        }
        self.rounds = self.rounds.saturating_add(1);
    }

    /// Fold the same cumulative confidence products into a population prior.
    ///
    /// Each entry moves toward the depth's cumulative marginal product with a
    /// `1/64` gain, entirely in `f32`.
    pub(crate) fn observe_population(prior: &mut [f32], confidence: &[f32], planned: usize) {
        let limit = planned
            .saturating_sub(1)
            .min(prior.len())
            .min(confidence.len());
        let mut cumulative = 1.0_f32;
        for (slot, &marginal) in prior.iter_mut().zip(confidence).take(limit) {
            cumulative *= marginal;
            *slot += (cumulative - *slot) / 64.0;
        }
    }
}

/// Serializable form of one [`PrefixEstimate`].
///
/// The weight is evidence, not a cache: a replay that dropped it would price
/// the next observation differently. Both values travel as their raw bit
/// patterns so a recorded decision's input is exact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PrefixEstimateSnapshot {
    pub(crate) mean_bits: u64,
    pub(crate) weight_bits: u64,
    pub(crate) observed_at: u32,
}

/// Serializable form of [`AcceptanceProfile`]: the EWMA means, weights and
/// observation positions are the whole selection input, so all are preserved.
///
/// This is the recorded-state contract the shipping replay and the independent
/// derivation both consume. Its field names and numbers are the ledger's; the
/// implementation below only restores them.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct AcceptanceProfileSnapshot {
    pub(crate) prefixes: Vec<PrefixEstimateSnapshot>,
    pub(crate) rounds: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recent_and_stale_observations_use_the_exact_decay() {
        for age in (0..=256).chain([1024, 130_817, 137_600, u32::MAX]) {
            let expected = (-f64::from(age) / 128.0).exp2();
            assert_eq!(
                discount_factor(age).to_bits(),
                expected.to_bits(),
                "age {age}"
            );
        }
    }

    #[test]
    fn acceptance_profile_stays_inline_for_narrow_horizons() {
        let mut profile = AcceptanceProfile::new(128);
        assert!(matches!(
            profile.depths,
            InlinePrefixes::Inline { len: 0, .. }
        ));
        profile.observe_round(7, 4, true, 16, None);
        profile.observe_confidence(&[0.9f32; 7], 8, 32);
        assert!(matches!(
            profile.depths,
            InlinePrefixes::Inline { len: 7, .. }
        ));

        let restored = AcceptanceProfile::from_snapshot(&profile.snapshot());
        assert_eq!(restored, profile);
        assert_eq!(
            restored
                .curve()
                .into_iter()
                .map(f64::to_bits)
                .collect::<Vec<_>>(),
            profile
                .curve()
                .into_iter()
                .map(f64::to_bits)
                .collect::<Vec<_>>()
        );

        let mut prior: Vec<f32> = (0_i32..127).map(|d| 0.5_f32.powi(d + 1)).collect();
        for slot in prior.iter_mut().take(7) {
            *slot = 0.8;
        }
        let mut from_prior = AcceptanceProfile::from_prior_at(&prior, 42);
        assert!(matches!(
            from_prior.depths,
            InlinePrefixes::Inline { len: 7, .. }
        ));
        for (depth, &val) in prior.iter().enumerate() {
            assert_eq!(
                from_prior.mean_at(depth).to_bits(),
                f64::from(val).to_bits(),
                "depth {depth}"
            );
        }
        from_prior.observe_round(5, 3, true, 99, None);
        assert!(matches!(
            from_prior.depths,
            InlinePrefixes::Inline { len: 7, .. }
        ));
        let restored_prior = AcceptanceProfile::from_snapshot(&from_prior.snapshot());
        assert_eq!(restored_prior, from_prior);
    }

    #[test]
    fn acceptance_profile_spills_and_matches_exact_bits_at_wide_capacities() {
        for capacity in [128usize, 257] {
            let mut profile = AcceptanceProfile::new(capacity);
            let snap_cold = profile.snapshot();
            let restored_cold = AcceptanceProfile::from_snapshot(&snap_cold);
            assert_eq!(profile, restored_cold);
            assert_eq!(
                profile
                    .curve()
                    .into_iter()
                    .map(f64::to_bits)
                    .collect::<Vec<_>>(),
                restored_cold
                    .curve()
                    .into_iter()
                    .map(f64::to_bits)
                    .collect::<Vec<_>>()
            );

            let offered = (capacity - 1).min(128);
            profile.observe_round(offered, offered / 2, true, 64, None);
            assert!(matches!(profile.depths, InlinePrefixes::Heap(_)));
            let conf = vec![0.95f32; offered];
            profile.observe_confidence(&conf, offered + 1, 128);

            let snap = profile.snapshot();
            assert_eq!(snap.prefixes.len(), capacity - 1);
            let restored = AcceptanceProfile::from_snapshot(&snap);
            assert_eq!(restored, profile);
            assert_eq!(
                restored.expected_tokens(capacity, 0.7).to_bits(),
                profile.expected_tokens(capacity, 0.7).to_bits()
            );
            for depth in 0..capacity {
                assert_eq!(
                    restored.mean_at(depth).to_bits(),
                    profile.mean_at(depth).to_bits(),
                    "capacity {capacity} depth {depth}"
                );
            }
        }
    }
}
