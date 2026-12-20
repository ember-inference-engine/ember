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
/// The recorded yield is 87 emitted tokens over 18 packed one-lane P32 rounds
/// (76 offered / 69 accepted / 87 emitted), 4.8333 emitted tokens at 7 drafts.
const MULTI_LANE_AGENT_TEXT_PRIOR_INIT: [f32; super::MAX_SPECULATIVE_DRAFTS] = {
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

/// A flat per-position `p` solving `1 + sum(p^k, k=1..=7) = 4.8333` is
/// `p = 0.8488995`; each value is `p^depth` at draft depths 1..=7, extended
/// smoothly by `0.8488995^(depth + 1)` up to `MAX_SPECULATIVE_DRAFTS`.
/// Receipt: `david/ember#603` c35721, the main arm of `receipts/gpu-multi-lane-5`.
///
/// Exposed as a `static` rather than a `const` so `&MULTI_LANE_AGENT_TEXT_PRIOR`
/// has a single canonical address across every compilation unit, guaranteeing the
/// O(1) pointer-identity fast path in [`AcceptanceProfile::from_prior_at`].
pub(crate) static MULTI_LANE_AGENT_TEXT_PRIOR: [f32; super::MAX_SPECULATIVE_DRAFTS] =
    MULTI_LANE_AGENT_TEXT_PRIOR_INIT;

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

/// Exact binary64 representations of `f64::from(0.5_f32.powi(depth + 1))`
/// for the first 16 draft depths (`2^-1` through `2^-16`).
const COLD_MEANS: [f64; 16] = [
    0.5,
    0.25,
    0.125,
    0.0625,
    0.03125,
    0.015625,
    0.0078125,
    0.00390625,
    0.001953125,
    0.0009765625,
    0.00048828125,
    0.000244140625,
    0.0001220703125,
    0.00006103515625,
    0.000030517578125,
    0.0000152587890625,
];

/// Exact binary64 widenings of [`MULTI_LANE_AGENT_TEXT_PRIOR`], enabling
/// inline zero-allocation seeding for multi-lane cohorts without spilling a
/// 127-depth `Vec<PrefixEstimate>` onto the heap per lane.
const MULTI_LANE_AGENT_TEXT_MEANS: [f64; super::MAX_SPECULATIVE_DRAFTS] = {
    let mut means = [0.0f64; super::MAX_SPECULATIVE_DRAFTS];
    let mut depth = 0usize;
    while depth < super::MAX_SPECULATIVE_DRAFTS {
        means[depth] = MULTI_LANE_AGENT_TEXT_PRIOR_INIT[depth] as f64;
        depth += 1;
    }
    means
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ColdPrior {
    Half,
    MultiLaneAgentText,
}

impl ColdPrior {
    #[inline]
    fn mean(self, depth: usize) -> f64 {
        match self {
            Self::Half => half_cold_mean(depth),
            Self::MultiLaneAgentText => MULTI_LANE_AGENT_TEXT_MEANS
                .get(depth)
                .copied()
                .unwrap_or_else(|| half_cold_mean(depth)),
        }
    }

    #[inline]
    fn estimate(self, depth: usize, observed_at: u32) -> PrefixEstimate {
        PrefixEstimate::new(self.mean(depth), observed_at)
    }

    #[inline]
    fn means_slice(self) -> &'static [f64] {
        match self {
            Self::Half => &COLD_MEANS,
            Self::MultiLaneAgentText => &MULTI_LANE_AGENT_TEXT_MEANS,
        }
    }
}

#[inline]
fn half_cold_mean(depth: usize) -> f64 {
    if let Some(&mean) = COLD_MEANS.get(depth) {
        mean
    } else {
        f64::from(0.5_f32.powi(depth as i32 + 1))
    }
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

    fn materialize_to(&mut self, needed: usize, cold_at: u32, cold_prior: ColdPrior) {
        match self {
            Self::Inline { len, buf } => {
                let cur = usize::from(*len);
                if needed <= cur {
                    return;
                }
                if needed <= INLINE_PREFIXES {
                    for (depth, slot) in buf.iter_mut().enumerate().take(needed).skip(cur) {
                        *slot = cold_prior.estimate(depth, cold_at);
                    }
                    *len = needed as u8;
                } else {
                    let mut vec = Vec::with_capacity(needed);
                    vec.extend_from_slice(&buf[..cur]);
                    for depth in cur..needed {
                        vec.push(cold_prior.estimate(depth, cold_at));
                    }
                    *self = Self::Heap(vec);
                }
            }
            Self::Heap(vec) => {
                let cur = vec.len();
                if needed > cur {
                    vec.reserve(needed - cur);
                    for depth in cur..needed {
                        vec.push(cold_prior.estimate(depth, cold_at));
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
    cold_prior: ColdPrior,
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
            cold_prior: ColdPrior::Half,
            rounds: 0,
        }
    }

    /// A profile whose depth priors are `prior`, observed at `generated`.
    #[must_use]
    pub fn from_prior_at(prior: &[f32], generated: u32) -> Self {
        let logical_len = prior.len();
        if logical_len == MULTI_LANE_AGENT_TEXT_PRIOR.len()
            && std::ptr::eq(prior.as_ptr(), MULTI_LANE_AGENT_TEXT_PRIOR.as_ptr())
        {
            return Self {
                depths: InlinePrefixes::empty(),
                logical_len,
                cold_at: generated,
                cold_prior: ColdPrior::MultiLaneAgentText,
                rounds: 0,
            };
        }
        let (trimmed_len, cold_prior) = if logical_len > 0
            && logical_len <= MULTI_LANE_AGENT_TEXT_PRIOR.len()
            && prior[logical_len - 1].to_bits()
                == MULTI_LANE_AGENT_TEXT_PRIOR[logical_len - 1].to_bits()
        {
            let mut len = logical_len;
            while len > 0
                && prior[len - 1].to_bits() == MULTI_LANE_AGENT_TEXT_PRIOR[len - 1].to_bits()
            {
                len -= 1;
            }
            (len, ColdPrior::MultiLaneAgentText)
        } else {
            let mut len = logical_len;
            while len > 0 && prior[len - 1].to_bits() == 0.5_f32.powi(len as i32).to_bits() {
                len -= 1;
            }
            (len, ColdPrior::Half)
        };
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
            cold_prior,
            rounds: 0,
        }
    }

    fn estimate_at(&self, depth: usize) -> PrefixEstimate {
        debug_assert!(depth < self.logical_len);
        self.depths
            .get(depth)
            .unwrap_or_else(|| self.cold_prior.estimate(depth, self.cold_at))
    }

    /// The number of observed rounds.
    #[must_use]
    pub fn rounds(&self) -> u64 {
        self.rounds
    }

    /// Serialize the exact [`AcceptanceProfileSnapshot`] JSON without
    /// allocating an intermediate `Vec<PrefixEstimateSnapshot>`.
    ///
    /// For the common `cold_at == 0` cold suffix (`0..=128`), emits a single
    /// pre-formatted byte slice in one write for both `Half` and
    /// `MultiLaneAgentText` priors.
    pub(crate) fn write_snapshot_json<W: std::io::Write + ?Sized>(
        &self,
        out: &mut W,
    ) -> std::io::Result<()> {
        use crate::planner_ledger::json_wire::{write_u32, write_u64};
        const COLD_TABLE_MAX: usize = 128;
        struct ColdZeroTable {
            bytes: Vec<u8>,
            offsets: [usize; COLD_TABLE_MAX + 1],
        }
        fn build_cold_zero_table(prior: ColdPrior) -> ColdZeroTable {
            let mut bytes = Vec::with_capacity(COLD_TABLE_MAX * 76);
            let mut offsets = [0usize; COLD_TABLE_MAX + 1];
            for (depth, slot) in offsets.iter_mut().enumerate().take(COLD_TABLE_MAX) {
                *slot = bytes.len();
                let est = prior.estimate(depth, 0);
                bytes.extend_from_slice(b",{\"mean_bits\":");
                let _ = write_u64(&mut bytes, est.mean.to_bits());
                bytes.extend_from_slice(b",\"weight_bits\":");
                let _ = write_u64(&mut bytes, est.weight.to_bits());
                bytes.extend_from_slice(b",\"observed_at\":0}");
            }
            offsets[COLD_TABLE_MAX] = bytes.len();
            ColdZeroTable { bytes, offsets }
        }
        static COLD_HALF_ZERO: std::sync::LazyLock<ColdZeroTable> =
            std::sync::LazyLock::new(|| build_cold_zero_table(ColdPrior::Half));
        static COLD_AGENT_ZERO: std::sync::LazyLock<ColdZeroTable> =
            std::sync::LazyLock::new(|| build_cold_zero_table(ColdPrior::MultiLaneAgentText));

        out.write_all(b"{\"prefixes\":[")?;
        let slice = self.depths.as_slice();
        let warm = slice.len().min(self.logical_len);
        for (idx, estimate) in slice[..warm].iter().enumerate() {
            if idx > 0 {
                out.write_all(b",")?;
            }
            out.write_all(b"{\"mean_bits\":")?;
            write_u64(out, estimate.mean.to_bits())?;
            out.write_all(b",\"weight_bits\":")?;
            write_u64(out, estimate.weight.to_bits())?;
            out.write_all(b",\"observed_at\":")?;
            write_u32(out, estimate.observed_at)?;
            out.write_all(b"}")?;
        }
        if warm < self.logical_len {
            if self.cold_at == 0 {
                let table = match self.cold_prior {
                    ColdPrior::Half => &*COLD_HALF_ZERO,
                    ColdPrior::MultiLaneAgentText => &*COLD_AGENT_ZERO,
                };
                let cached_end = self.logical_len.min(COLD_TABLE_MAX);
                if warm < cached_end {
                    let start = table.offsets[warm] + usize::from(warm == 0);
                    let end = table.offsets[cached_end];
                    out.write_all(&table.bytes[start..end])?;
                }
                for depth in cached_end.max(warm)..self.logical_len {
                    if depth > 0 {
                        out.write_all(b",")?;
                    }
                    let estimate = self.cold_prior.estimate(depth, 0);
                    out.write_all(b"{\"mean_bits\":")?;
                    write_u64(out, estimate.mean.to_bits())?;
                    out.write_all(b",\"weight_bits\":")?;
                    write_u64(out, estimate.weight.to_bits())?;
                    out.write_all(b",\"observed_at\":0}")?;
                }
            } else {
                for depth in warm..self.logical_len {
                    if depth > 0 {
                        out.write_all(b",")?;
                    }
                    let estimate = self.cold_prior.estimate(depth, self.cold_at);
                    out.write_all(b"{\"mean_bits\":")?;
                    write_u64(out, estimate.mean.to_bits())?;
                    out.write_all(b",\"weight_bits\":")?;
                    write_u64(out, estimate.weight.to_bits())?;
                    out.write_all(b",\"observed_at\":")?;
                    write_u32(out, estimate.observed_at)?;
                    out.write_all(b"}")?;
                }
            }
        }
        out.write_all(b"],\"rounds\":")?;
        write_u64(out, self.rounds)?;
        out.write_all(b"}")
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
    pub(crate) fn from_snapshot(snapshot: &AcceptanceProfileSnapshot) -> Self {
        let logical_len = snapshot.prefixes.len();
        let initial_weight_bits = INITIAL_WEIGHT.to_bits();
        let (trimmed_len, cold_at, cold_prior) = if let Some(last) = snapshot.prefixes.last() {
            if last.weight_bits == initial_weight_bits {
                let last_obs = last.observed_at;
                let matches_prior = |prior: ColdPrior, depth: usize, p: &PrefixEstimateSnapshot| {
                    p.weight_bits == initial_weight_bits
                        && p.observed_at == last_obs
                        && p.mean_bits == prior.mean(depth).to_bits()
                };
                if logical_len <= MULTI_LANE_AGENT_TEXT_MEANS.len()
                    && last.mean_bits == MULTI_LANE_AGENT_TEXT_MEANS[logical_len - 1].to_bits()
                {
                    let mut len = logical_len;
                    while len > 0
                        && matches_prior(
                            ColdPrior::MultiLaneAgentText,
                            len - 1,
                            &snapshot.prefixes[len - 1],
                        )
                    {
                        len -= 1;
                    }
                    (len, last_obs, ColdPrior::MultiLaneAgentText)
                } else if last.mean_bits == ColdPrior::Half.mean(logical_len - 1).to_bits() {
                    let mut len = logical_len;
                    while len > 0
                        && matches_prior(ColdPrior::Half, len - 1, &snapshot.prefixes[len - 1])
                    {
                        len -= 1;
                    }
                    (len, last_obs, ColdPrior::Half)
                } else {
                    (logical_len, 0, ColdPrior::Half)
                }
            } else {
                (logical_len, 0, ColdPrior::Half)
            }
        } else {
            (0, 0, ColdPrior::Half)
        };
        let to_estimate = |prefix: &PrefixEstimateSnapshot| PrefixEstimate {
            mean: f64::from_bits(prefix.mean_bits),
            weight: f64::from_bits(prefix.weight_bits),
            observed_at: prefix.observed_at,
        };
        let depths = if trimmed_len <= INLINE_PREFIXES {
            let mut buf = [PrefixEstimate::new(0.0, 0); INLINE_PREFIXES];
            for (dst, src) in buf.iter_mut().zip(&snapshot.prefixes[..trimmed_len]) {
                *dst = to_estimate(src);
            }
            InlinePrefixes::Inline {
                len: trimmed_len as u8,
                buf,
            }
        } else {
            InlinePrefixes::Heap(
                snapshot.prefixes[..trimmed_len]
                    .iter()
                    .map(to_estimate)
                    .collect(),
            )
        };
        Self {
            depths,
            logical_len,
            cold_at,
            cold_prior,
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

    /// Fill `dst` with up to `min(dst.len(), self.logical_len)` values of the
    /// monotone mean acceptance curve, returning the number of depths written.
    ///
    /// Bit-identical to `self.curve_iter().take(dst.len())` while resolving
    /// inline-vs-heap storage once per lane and copying cold priors directly.
    #[inline]
    pub(crate) fn fill_curve_into(&self, dst: &mut [f64]) -> usize {
        let count = dst.len().min(self.logical_len);
        if count == 0 {
            return 0;
        }
        let slice = self.depths.as_slice();
        if slice.is_empty() {
            let cold_slice = self.cold_prior.means_slice();
            let cached = count.min(cold_slice.len());
            dst[..cached].copy_from_slice(&cold_slice[..cached]);
            for (offset, slot) in dst[cached..count].iter_mut().enumerate() {
                *slot = self.cold_prior.mean(cached + offset);
            }
            return count;
        }
        let warm = slice.len().min(count);
        let mut minimum = 1.0_f64;
        for (slot, est) in dst[..warm].iter_mut().zip(&slice[..warm]) {
            minimum = minimum.min(est.mean);
            *slot = minimum;
        }
        for (offset, slot) in dst[warm..count].iter_mut().enumerate() {
            minimum = minimum.min(self.cold_prior.mean(warm + offset));
            *slot = minimum;
        }
        count
    }

    /// Fill `dst` with up to `min(dst.len(), self.logical_len)` raw means
    /// (matching `self.mean_at(depth)` bit-for-bit, zero-filling past
    /// `self.logical_len`), resolving inline-vs-heap storage once per lane.
    #[inline]
    pub(crate) fn fill_raw_means_into(&self, dst: &mut [f64]) {
        let count = dst.len().min(self.logical_len);
        let slice = self.depths.as_slice();
        let warm = slice.len().min(count);
        for (slot, est) in dst[..warm].iter_mut().zip(&slice[..warm]) {
            *slot = est.mean;
        }
        if warm < count {
            let cold_slice = self.cold_prior.means_slice();
            let cold_cached = count.min(cold_slice.len());
            if warm < cold_cached {
                dst[warm..cold_cached].copy_from_slice(&cold_slice[warm..cold_cached]);
            }
            for (offset, slot) in dst[cold_cached.max(warm)..count].iter_mut().enumerate() {
                *slot = self.cold_prior.mean(cold_cached.max(warm) + offset);
            }
        }
        dst[count..].fill(0.0);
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
        let count = (width - 1).min(self.logical_len);
        if count == 0 {
            return 1.0;
        }
        let alpha = f64::from(alpha);
        let slice = self.depths.as_slice();
        let warm = slice.len().min(count);
        let mut minimum = 1.0_f64;
        let mut draft_yield = 0.0;
        let cold_slice = self.cold_prior.means_slice();
        let cached_cold = count.min(cold_slice.len());
        if alpha == 1.0 {
            for est in &slice[..warm] {
                minimum = minimum.min(est.mean);
                draft_yield += minimum;
            }
            if warm < cached_cold {
                for &raw in &cold_slice[warm..cached_cold] {
                    minimum = minimum.min(raw);
                    draft_yield += minimum;
                }
            }
            for depth in cached_cold.max(warm)..count {
                minimum = minimum.min(self.cold_prior.mean(depth));
                draft_yield += minimum;
            }
        } else {
            for est in &slice[..warm] {
                minimum = minimum.min(est.mean);
                draft_yield += minimum.powf(alpha);
            }
            if warm < cached_cold {
                for &raw in &cold_slice[warm..cached_cold] {
                    minimum = minimum.min(raw);
                    draft_yield += minimum.powf(alpha);
                }
            }
            for depth in cached_cold.max(warm)..count {
                minimum = minimum.min(self.cold_prior.mean(depth));
                draft_yield += minimum.powf(alpha);
            }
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
        self.depths
            .materialize_to(limit, self.cold_at, self.cold_prior);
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
        self.depths
            .materialize_to(observed, self.cold_at, self.cold_prior);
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

    #[test]
    fn fill_curve_into_matches_curve_iter_bits_for_cold_warm_and_wide_profiles() {
        let mut partial = AcceptanceProfile::new(24);
        partial.observe_round(4, 2, true, 10, None);
        let mut full = AcceptanceProfile::from_prior_at(&[0.9, 0.95, 0.4, 0.6, 0.2, 0.1, 0.05], 5);
        full.observe_confidence(&[0.8, 0.7, 0.9, 0.5, 0.4, 0.3, 0.2], 8, 20);
        let mut wide = AcceptanceProfile::new(140);
        wide.observe_round(18, 9, true, 30, None);
        let profiles = [
            AcceptanceProfile::new(1),
            AcceptanceProfile::new(8),
            AcceptanceProfile::new(32),
            partial,
            full,
            wide,
        ];
        for profile in &profiles {
            let expected: Vec<u64> = profile.curve_iter().map(f64::to_bits).collect();
            for dst_len in [0usize, 1, 3, 7, 16, 24, 40, 150] {
                let mut buf = vec![f64::NAN; dst_len];
                let written = profile.fill_curve_into(&mut buf);
                assert_eq!(written, dst_len.min(expected.len()));
                let got: Vec<u64> = buf[..written].iter().map(|&v| v.to_bits()).collect();
                assert_eq!(got, expected[..written], "dst_len={dst_len}");
            }
        }
    }

    #[test]
    fn expected_tokens_and_raw_means_match_reference_bits() {
        let mut partial = AcceptanceProfile::new(24);
        partial.observe_round(4, 2, true, 10, None);
        let mut full = AcceptanceProfile::from_prior_at(&[0.9, 0.95, 0.4, 0.6, 0.2, 0.1, 0.05], 5);
        full.observe_confidence(&[0.8, 0.7, 0.9, 0.5, 0.4, 0.3, 0.2], 8, 20);
        let mut wide = AcceptanceProfile::new(140);
        wide.observe_round(18, 9, true, 30, None);
        let profiles = [
            AcceptanceProfile::new(1),
            AcceptanceProfile::new(8),
            AcceptanceProfile::new(128),
            partial,
            full,
            wide,
        ];
        for profile in &profiles {
            for alpha in [0.0f32, 0.6, 1.0, 1.3] {
                for width in [0usize, 1, 2, 5, 8, 16, 40, 150] {
                    let expected = if width == 0 {
                        0.0
                    } else {
                        let a = f64::from(alpha);
                        let mut sum = 0.0;
                        for p in profile.curve_iter().take(width - 1) {
                            sum += p.powf(a);
                        }
                        1.0 + sum
                    };
                    assert_eq!(
                        profile.expected_tokens(width, alpha).to_bits(),
                        expected.to_bits(),
                        "width={width} alpha={alpha}"
                    );
                }
            }
            for dst_len in [0usize, 1, 7, 16, 40, 150] {
                let mut raw = vec![f64::NAN; dst_len];
                profile.fill_raw_means_into(&mut raw);
                for (depth, &got) in raw.iter().enumerate() {
                    assert_eq!(
                        got.to_bits(),
                        profile.mean_at(depth).to_bits(),
                        "dst_len={dst_len} depth={depth}"
                    );
                }
            }
        }
    }

    #[test]
    fn write_snapshot_json_matches_serde_byte_for_byte() {
        let mut warm_inline = AcceptanceProfile::new(128);
        warm_inline.observe_round(7, 4, true, 16, None);
        warm_inline.observe_confidence(&[0.9f32; 7], 8, 32);

        let mut cold_nonzero = AcceptanceProfile::from_prior_at(&[0.85, 0.72, 0.61], 19);
        cold_nonzero.observe_round(2, 1, true, 25, None);

        let mut warm_heap = AcceptanceProfile::new(145);
        warm_heap.observe_round(12, 6, true, 40, None);

        let cases = [
            AcceptanceProfile::new(1),
            AcceptanceProfile::new(2),
            AcceptanceProfile::new(8),
            AcceptanceProfile::new(128),
            AcceptanceProfile::new(140),
            warm_inline,
            cold_nonzero,
            warm_heap,
        ];
        for (idx, profile) in cases.iter().enumerate() {
            let expected = serde_json::to_vec(&profile.snapshot()).unwrap();
            let mut got = Vec::new();
            profile.write_snapshot_json(&mut got).unwrap();
            assert_eq!(got, expected, "profile case {idx}");
        }
    }

    #[test]
    fn multi_lane_agent_text_prior_stays_inline_and_matches_heap_reference_bit_for_bit() {
        // Strictly monotone decreasing in (0, 1) so empty-slice `fill_curve_into`
        // can copy `MULTI_LANE_AGENT_TEXT_MEANS` directly.
        for depth in 0..MULTI_LANE_AGENT_TEXT_MEANS.len() {
            assert!(
                MULTI_LANE_AGENT_TEXT_MEANS[depth] < 1.0
                    && MULTI_LANE_AGENT_TEXT_MEANS[depth] >= 0.0,
                "depth {depth} out of [0, 1)"
            );
            if depth > 0 {
                assert!(
                    MULTI_LANE_AGENT_TEXT_MEANS[depth] <= MULTI_LANE_AGENT_TEXT_MEANS[depth - 1],
                    "non-monotone at depth {depth}"
                );
            }
        }

        // Reference heap-materialized profile matching legacy `from_prior_at`.
        let make_reference = |prior: &[f32], generated: u32| AcceptanceProfile {
            depths: InlinePrefixes::Heap(
                prior
                    .iter()
                    .map(|&m| PrefixEstimate::new(f64::from(m), generated))
                    .collect(),
            ),
            logical_len: prior.len(),
            cold_at: generated,
            cold_prior: ColdPrior::Half,
            rounds: 0,
        };

        for generated in [0u32, 17, 1024] {
            let mut inline =
                AcceptanceProfile::from_prior_at(&MULTI_LANE_AGENT_TEXT_PRIOR, generated);
            assert!(matches!(
                inline.depths,
                InlinePrefixes::Inline { len: 0, .. }
            ));
            assert_eq!(inline.cold_prior, ColdPrior::MultiLaneAgentText);

            // Cloned slice with the same bytes also stays inline (`len == 0`).
            let copied_vec = MULTI_LANE_AGENT_TEXT_PRIOR.to_vec();
            let from_copy = AcceptanceProfile::from_prior_at(&copied_vec, generated);
            assert!(matches!(
                from_copy.depths,
                InlinePrefixes::Inline { len: 0, .. }
            ));
            assert_eq!(from_copy, inline);

            let mut reference = make_reference(&MULTI_LANE_AGENT_TEXT_PRIOR, generated);
            assert_eq!(inline, reference);

            // Verify curve, fill_curve_into, fill_raw_means_into, expected_tokens, and JSON snapshot.
            let check_parity = |a: &AcceptanceProfile, b: &AcceptanceProfile, label: &str| {
                assert_eq!(a, b, "{label}: PartialEq");
                assert_eq!(a.snapshot(), b.snapshot(), "{label}: snapshot");
                let mut json_a = Vec::new();
                let mut json_b = Vec::new();
                a.write_snapshot_json(&mut json_a).unwrap();
                b.write_snapshot_json(&mut json_b).unwrap();
                assert_eq!(json_a, json_b, "{label}: write_snapshot_json");
                assert_eq!(
                    json_a,
                    serde_json::to_vec(&b.snapshot()).unwrap(),
                    "{label}: serde parity"
                );
                for dst_len in [0usize, 1, 7, 16, 64, 127, 140] {
                    let mut ca = vec![f64::NAN; dst_len];
                    let mut cb = vec![f64::NAN; dst_len];
                    assert_eq!(a.fill_curve_into(&mut ca), b.fill_curve_into(&mut cb));
                    assert_eq!(
                        ca.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        cb.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "{label}: fill_curve_into dst_len={dst_len}"
                    );
                    let mut ra = vec![f64::NAN; dst_len];
                    let mut rb = vec![f64::NAN; dst_len];
                    a.fill_raw_means_into(&mut ra);
                    b.fill_raw_means_into(&mut rb);
                    assert_eq!(
                        ra.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        rb.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "{label}: fill_raw_means_into dst_len={dst_len}"
                    );
                }
                for alpha in [0.6f32, 1.0, 1.25] {
                    for width in [0usize, 1, 2, 8, 16, 64, 128] {
                        assert_eq!(
                            a.expected_tokens(width, alpha).to_bits(),
                            b.expected_tokens(width, alpha).to_bits(),
                            "{label}: expected_tokens width={width} alpha={alpha}"
                        );
                    }
                }
            };

            check_parity(&inline, &reference, "cold_agent_prior");

            // Narrow observations (<= 7 drafts) must stay 100% inline and match bit-for-bit.
            inline.observe_confidence(
                &[0.92, 0.88, 0.81, 0.77, 0.70, 0.65, 0.60],
                8,
                generated + 4,
            );
            reference.observe_confidence(
                &[0.92, 0.88, 0.81, 0.77, 0.70, 0.65, 0.60],
                8,
                generated + 4,
            );
            assert!(matches!(
                inline.depths,
                InlinePrefixes::Inline { len: 7, .. }
            ));
            check_parity(&inline, &reference, "warm_inline_agent_prior");

            // Population prior mutated on depths 0..7 also stays inline!
            let mut pop_prior = MULTI_LANE_AGENT_TEXT_PRIOR.to_vec();
            AcceptanceProfile::observe_population(&mut pop_prior, &[0.95, 0.9, 0.85, 0.8], 5);
            let from_pop = AcceptanceProfile::from_prior_at(&pop_prior, generated + 8);
            let ref_pop = make_reference(&pop_prior, generated + 8);
            assert!(matches!(
                from_pop.depths,
                InlinePrefixes::Inline { len, .. } if len <= INLINE_PREFIXES as u8
            ));
            check_parity(&from_pop, &ref_pop, "population_mutated_agent_prior");

            // Wide observation (> 7 drafts) spills cleanly while keeping agent cold priors.
            inline.observe_round(15, 9, true, generated + 12, None);
            reference.observe_round(15, 9, true, generated + 12, None);
            assert!(matches!(inline.depths, InlinePrefixes::Heap(_)));
            check_parity(&inline, &reference, "wide_spilled_agent_prior");
        }
    }

    #[test]
    #[ignore = "CPU release microbenchmark: run with --release -- --ignored --nocapture"]
    fn bench_agent_prior_inline_vs_legacy_heap_c128_to_c1024() {
        use std::hint::black_box;
        use std::time::Instant;

        for batch in [128usize, 512, 1024] {
            let iters = if batch >= 1024 { 200 } else { 500 };

            let t0 = Instant::now();
            for iter in 0..iters {
                let mut profiles = Vec::with_capacity(batch);
                for lane in 0..batch {
                    let generated = (iter + lane) as u32;
                    let p = AcceptanceProfile {
                        depths: InlinePrefixes::Heap(
                            MULTI_LANE_AGENT_TEXT_PRIOR
                                .iter()
                                .map(|&m| PrefixEstimate::new(f64::from(m), generated))
                                .collect(),
                        ),
                        logical_len: MULTI_LANE_AGENT_TEXT_PRIOR.len(),
                        cold_at: generated,
                        cold_prior: ColdPrior::Half,
                        rounds: 0,
                    };
                    profiles.push(p.clone());
                }
                black_box(&profiles);
            }
            let legacy_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            let t1 = Instant::now();
            for iter in 0..iters {
                let mut profiles = Vec::with_capacity(batch);
                for lane in 0..batch {
                    let generated = (iter + lane) as u32;
                    let p = AcceptanceProfile::from_prior_at(
                        black_box(&MULTI_LANE_AGENT_TEXT_PRIOR),
                        generated,
                    );
                    profiles.push(p.clone());
                }
                black_box(&profiles);
            }
            let inline_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

            eprintln!(
                "[bench_agent_prior_inline] C={batch:>4}: legacy_heap={legacy_us:>7.2} us/wave | inline={inline_us:>7.2} us/wave | speedup={:.2}x",
                legacy_us / inline_us.max(1e-9)
            );
        }
    }

    #[test]
    fn from_snapshot_trims_cold_suffixes_inline_and_agent_zero_json_matches_serde() {
        let mut cases: Vec<(&str, AcceptanceProfile, bool)> = Vec::new();

        cases.push(("cold_half_zero", AcceptanceProfile::new(128), true));

        let mut warm_half = AcceptanceProfile::new(128);
        warm_half.observe_confidence(&[0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3], 8, 5);
        cases.push(("warm_half_inline", warm_half, true));

        cases.push((
            "cold_agent_zero",
            AcceptanceProfile::from_prior_at(&MULTI_LANE_AGENT_TEXT_PRIOR, 0),
            true,
        ));
        cases.push((
            "cold_agent_nonzero",
            AcceptanceProfile::from_prior_at(&MULTI_LANE_AGENT_TEXT_PRIOR, 37),
            true,
        ));

        let mut warm_agent_zero = AcceptanceProfile::from_prior_at(&MULTI_LANE_AGENT_TEXT_PRIOR, 0);
        warm_agent_zero.observe_confidence(&[0.95, 0.88, 0.81, 0.74, 0.66, 0.58, 0.50], 8, 9);
        cases.push(("warm_agent_zero_inline", warm_agent_zero, true));

        let mut warm_agent_nz = AcceptanceProfile::from_prior_at(&MULTI_LANE_AGENT_TEXT_PRIOR, 37);
        warm_agent_nz.observe_round(7, 5, true, 41, None);
        cases.push(("warm_agent_nonzero_inline", warm_agent_nz, true));

        let mut spilled_agent = AcceptanceProfile::from_prior_at(&MULTI_LANE_AGENT_TEXT_PRIOR, 0);
        spilled_agent.observe_round(15, 11, true, 12, None);
        cases.push(("spilled_agent_heap", spilled_agent, false));

        let custom_prior = [0.6f32; 16];
        cases.push((
            "custom_tail_heap",
            AcceptanceProfile::from_prior_at(&custom_prior, 0),
            false,
        ));

        for (label, mut original, expect_inline) in cases {
            let snap = original.snapshot();
            let mut restored = AcceptanceProfile::from_snapshot(&snap);
            assert_eq!(
                matches!(restored.depths, InlinePrefixes::Inline { .. }),
                expect_inline,
                "{label}: inline storage expectation"
            );
            assert_eq!(restored, original, "{label}: restored equality");
            assert_eq!(restored.snapshot(), snap, "{label}: snapshot round-trip");

            let serde_bytes = serde_json::to_vec(&snap).unwrap();
            let mut orig_bytes = Vec::new();
            let mut rest_bytes = Vec::new();
            original.write_snapshot_json(&mut orig_bytes).unwrap();
            restored.write_snapshot_json(&mut rest_bytes).unwrap();
            assert_eq!(orig_bytes, serde_bytes, "{label}: original json parity");
            assert_eq!(rest_bytes, serde_bytes, "{label}: restored json parity");

            // Further observations after restore must evolve identically.
            original.observe_confidence(&[0.85, 0.75, 0.65, 0.55], 5, 64);
            restored.observe_confidence(&[0.85, 0.75, 0.65, 0.55], 5, 64);
            original.observe_round(12, 8, true, 72, None);
            restored.observe_round(12, 8, true, 72, None);
            assert_eq!(
                restored.snapshot(),
                original.snapshot(),
                "{label}: post-observe snapshot parity"
            );
            for width in [1usize, 8, 16, 128] {
                assert_eq!(
                    restored.expected_tokens(width, 1.0).to_bits(),
                    original.expected_tokens(width, 1.0).to_bits(),
                    "{label}: expected_tokens width={width}"
                );
            }
        }

        let empty_snap = AcceptanceProfileSnapshot {
            prefixes: Vec::new(),
            rounds: 4,
        };
        let empty = AcceptanceProfile::from_snapshot(&empty_snap);
        assert!(matches!(
            empty.depths,
            InlinePrefixes::Inline { len: 0, .. }
        ));
        assert_eq!(empty.snapshot(), empty_snap);
    }
}
