//! Device-prefix pricing. Verification calibrates the drafter; paired confidence
//! curves estimate the separate gain from letting the graph allocate scarce rows.
mod calibration;
#[cfg(test)]
mod history_fingerprint;
mod surplus;
use super::MAX_SPECULATIVE_DRAFTS;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use surplus::Table;

const D: usize = MAX_SPECULATIVE_DRAFTS;
const HISTORY: usize = 256;
const INLINE_DEPTHS: usize = 7;
type Curve = Vec<f64>;

/// Lane-depth factors used to build the primary decision's forecast curves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FactorCounts {
    pub hits: usize,
    pub reads: usize,
}

/// Compact depth vector that keeps `W <= 8` (`<= 7` drafts) inline on the
/// stack/struct without heap allocation, spilling to `Vec` for wider horizons.
#[derive(Clone, Debug, Serialize, Deserialize)]
enum SmallF32 {
    Inline { len: u8, buf: [f32; INLINE_DEPTHS] },
    Heap(Vec<f32>),
}

impl Default for SmallF32 {
    fn default() -> Self {
        Self::Inline {
            len: 0,
            buf: [0.0; INLINE_DEPTHS],
        }
    }
}

impl SmallF32 {
    fn with_capacity(cap: usize) -> Self {
        if cap <= INLINE_DEPTHS {
            Self::default()
        } else {
            Self::Heap(Vec::with_capacity(cap))
        }
    }

    #[allow(dead_code)]
    fn from_slice(values: &[f32]) -> Self {
        if values.len() <= INLINE_DEPTHS {
            let mut buf = [0.0; INLINE_DEPTHS];
            buf[..values.len()].copy_from_slice(values);
            Self::Inline {
                len: values.len() as u8,
                buf,
            }
        } else {
            Self::Heap(values.to_vec())
        }
    }

    fn as_slice(&self) -> &[f32] {
        match self {
            Self::Inline { len, buf } => &buf[..usize::from(*len)],
            Self::Heap(vec) => vec.as_slice(),
        }
    }

    #[allow(dead_code)]
    fn len(&self) -> usize {
        self.as_slice().len()
    }

    #[allow(dead_code)]
    fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }

    fn push(&mut self, value: f32) {
        match self {
            Self::Inline { len, buf } => {
                let idx = usize::from(*len);
                if idx < INLINE_DEPTHS {
                    buf[idx] = value;
                    *len += 1;
                } else {
                    let mut vec = Vec::with_capacity(INLINE_DEPTHS + 1);
                    vec.extend_from_slice(&buf[..idx]);
                    vec.push(value);
                    *self = Self::Heap(vec);
                }
            }
            Self::Heap(vec) => vec.push(value),
        }
    }
}

impl std::ops::Deref for SmallF32 {
    type Target = [f32];

    fn deref(&self) -> &[f32] {
        self.as_slice()
    }
}

impl<I: std::slice::SliceIndex<[f32]>> std::ops::Index<I> for SmallF32 {
    type Output = I::Output;

    fn index(&self, index: I) -> &Self::Output {
        &self.as_slice()[index]
    }
}

impl FromIterator<f32> for SmallF32 {
    fn from_iter<T: IntoIterator<Item = f32>>(iter: T) -> Self {
        let iter = iter.into_iter();
        let (lower, _) = iter.size_hint();
        let mut out = Self::with_capacity(lower);
        for value in iter {
            out.push(value);
        }
        out
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub(super) struct Estimate {
    actual: f64,
    predicted: f64,
    weight: f64,
}

#[derive(Debug, Serialize, Deserialize)]
struct Request {
    generation: i64,
    first_at: u32,
    estimates: Vec<Estimate>,
    at: Vec<u32>,
}

enum RoundCalibrationStorage {
    Inline {
        len: u8,
        buf: [(f64, f64, usize); INLINE_DEPTHS],
    },
    Heap(Vec<(f64, f64, usize)>),
}

impl Default for RoundCalibrationStorage {
    fn default() -> Self {
        Self::Inline {
            len: 0,
            buf: [(0.0, 0.0, 0); INLINE_DEPTHS],
        }
    }
}

#[derive(Default)]
pub(crate) struct RoundCalibration(RoundCalibrationStorage);

impl RoundCalibration {
    pub(super) fn ensure_len(&mut self, n: usize) {
        match &mut self.0 {
            RoundCalibrationStorage::Inline { len, buf } => {
                if n <= INLINE_DEPTHS {
                    let cur = usize::from(*len);
                    if n > cur {
                        buf[cur..n].fill((0.0, 0.0, 0));
                        *len = n as u8;
                    }
                } else {
                    let cur = usize::from(*len);
                    let mut vec = Vec::with_capacity(n);
                    vec.extend_from_slice(&buf[..cur]);
                    vec.resize(n, (0.0, 0.0, 0));
                    self.0 = RoundCalibrationStorage::Heap(vec);
                }
            }
            RoundCalibrationStorage::Heap(vec) => {
                if vec.len() < n {
                    vec.resize(n, (0.0, 0.0, 0));
                }
            }
        }
    }

    pub(super) fn as_slice(&self) -> &[(f64, f64, usize)] {
        match &self.0 {
            RoundCalibrationStorage::Inline { len, buf } => &buf[..usize::from(*len)],
            RoundCalibrationStorage::Heap(vec) => vec.as_slice(),
        }
    }

    pub(super) fn as_mut_slice(&mut self) -> &mut [(f64, f64, usize)] {
        match &mut self.0 {
            RoundCalibrationStorage::Inline { len, buf } => &mut buf[..usize::from(*len)],
            RoundCalibrationStorage::Heap(vec) => vec.as_mut_slice(),
        }
    }
}

/// One committed compact confidence row, paired with the verification extent of
/// its physical slot. `survival` is the validated optional completion sidecar.
pub(crate) struct Feedback<'a> {
    pub confidence: &'a [f32],
    pub survival: Option<&'a [f32]>,
    pub observed: usize,
    pub accepted: usize,
    pub generated_before: u32,
}

#[derive(Debug, Default)]
struct Ring<T> {
    entries: Vec<T>,
    next: usize,
}

impl<T> Ring<T> {
    fn push(&mut self, value: T) -> Option<T> {
        if self.entries.len() < HISTORY {
            self.entries.push(value);
            None
        } else {
            let evicted = std::mem::replace(&mut self.entries[self.next], value);
            self.next = (self.next + 1) % HISTORY;
            Some(evicted)
        }
    }

    fn last_pushed_index(&self) -> usize {
        if self.entries.len() < HISTORY || self.next == 0 {
            self.entries.len() - 1
        } else {
            self.next - 1
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Pair {
    depth: usize,
    actual: SmallF32,
    host: SmallF32,
}

/// Owned by the planner rank only. Reused slots never inherit request evidence.
#[derive(Debug, Default)]
pub(crate) struct Pricing {
    population: Vec<Estimate>,
    requests: Vec<Option<Request>>,
    one: Ring<(f32, f32)>,
    deep: Ring<Pair>,
    // Reuse storage and sort only the depths that an actual candidate queries.
    tables: RefCell<Vec<Table>>,
}

impl Pricing {
    fn default_population_estimate(depth: usize) -> Estimate {
        let prior = 0.5f64.powi(depth as i32 + 1);
        Estimate {
            actual: prior,
            predicted: prior,
            weight: 4.,
        }
    }

    pub(super) fn population_estimate_from(population: &[Estimate], depth: usize) -> Estimate {
        population
            .get(depth)
            .copied()
            .unwrap_or_else(|| Self::default_population_estimate(depth))
    }

    fn population_estimate(&self, depth: usize) -> Estimate {
        Self::population_estimate_from(&self.population, depth)
    }

    fn ensure_population(&mut self, len: usize) {
        while self.population.len() < len {
            let depth = self.population.len();
            self.population
                .push(Self::default_population_estimate(depth));
        }
    }
}

/// One planner rank's exact calibration state before a wave decision.
///
/// Every float travels as its bit pattern: `serde_json` must not round a
/// recorded `f64`/`f32` through a decimal, or a replay would start from a
/// different input. Only observations and ring cursors are serialized: replay
/// rebuilds cumulative masses on demand, just like a cold pricing query.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct PricingSnapshot {
    population: Vec<EstimateBits>,
    requests: Vec<Option<RequestBits>>,
    one_entries: Vec<(u32, u32)>,
    one_next: usize,
    deep_entries: Vec<PairBits>,
    deep_next: usize,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct EstimateBits {
    actual_bits: u64,
    predicted_bits: u64,
    weight_bits: u64,
}

impl EstimateBits {
    #[cfg(test)]
    fn of(estimate: Estimate) -> Self {
        Self {
            actual_bits: estimate.actual.to_bits(),
            predicted_bits: estimate.predicted.to_bits(),
            weight_bits: estimate.weight.to_bits(),
        }
    }

    fn to_estimate(self) -> Estimate {
        Estimate {
            actual: f64::from_bits(self.actual_bits),
            predicted: f64::from_bits(self.predicted_bits),
            weight: f64::from_bits(self.weight_bits),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct RequestBits {
    generation: i64,
    #[serde(default)]
    first_at: u32,
    estimates: Vec<EstimateBits>,
    at: Vec<u32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct PairBits {
    depth: usize,
    actual_bits: Vec<u32>,
    host_bits: Vec<u32>,
}

impl PairBits {
    #[cfg(test)]
    fn of(pair: &Pair) -> Self {
        Self {
            depth: pair.depth,
            actual_bits: pair.actual.iter().copied().map(f32::to_bits).collect(),
            host_bits: pair.host.iter().copied().map(f32::to_bits).collect(),
        }
    }

    fn to_pair(&self) -> Pair {
        Pair {
            depth: self.depth,
            actual: self
                .actual_bits
                .iter()
                .copied()
                .map(f32::from_bits)
                .collect(),
            host: self.host_bits.iter().copied().map(f32::from_bits).collect(),
        }
    }
}

impl PricingSnapshot {
    /// Rebuild the exact calibration a recorded decision used.
    pub(crate) fn to_pricing(&self) -> Pricing {
        Pricing::from_snapshot(self)
    }
}

impl Pricing {
    /// Serialize the exact [`PricingSnapshot`] JSON directly into `out`
    /// without allocating intermediate snapshot vectors.
    pub(crate) fn write_snapshot_json<W: std::io::Write + ?Sized>(
        &self,
        out: &mut W,
    ) -> std::io::Result<()> {
        use crate::planner_ledger::json_wire::{write_i64, write_u32, write_u64, write_usize};
        let write_estimate = |out: &mut W, est: Estimate| -> std::io::Result<()> {
            out.write_all(b"{\"actual_bits\":")?;
            write_u64(out, est.actual.to_bits())?;
            out.write_all(b",\"predicted_bits\":")?;
            write_u64(out, est.predicted.to_bits())?;
            out.write_all(b",\"weight_bits\":")?;
            write_u64(out, est.weight.to_bits())?;
            out.write_all(b"}")
        };
        out.write_all(b"{\"population\":[")?;
        for (idx, &est) in self.population.iter().enumerate() {
            if idx > 0 {
                out.write_all(b",")?;
            }
            write_estimate(out, est)?;
        }
        out.write_all(b"],\"requests\":[")?;
        for (idx, entry) in self.requests.iter().enumerate() {
            if idx > 0 {
                out.write_all(b",")?;
            }
            match entry {
                None => out.write_all(b"null")?,
                Some(request) => {
                    out.write_all(b"{\"generation\":")?;
                    write_i64(out, request.generation)?;
                    out.write_all(b",\"first_at\":")?;
                    write_u32(out, request.first_at)?;
                    out.write_all(b",\"estimates\":[")?;
                    for (e_idx, &est) in request.estimates.iter().enumerate() {
                        if e_idx > 0 {
                            out.write_all(b",")?;
                        }
                        write_estimate(out, est)?;
                    }
                    out.write_all(b"],\"at\":[")?;
                    for (a_idx, &at) in request.at.iter().enumerate() {
                        if a_idx > 0 {
                            out.write_all(b",")?;
                        }
                        write_u32(out, at)?;
                    }
                    out.write_all(b"]}")?;
                }
            }
        }
        out.write_all(b"],\"one_entries\":[")?;
        for (idx, &(actual, host)) in self.one.entries.iter().enumerate() {
            if idx > 0 {
                out.write_all(b",")?;
            }
            out.write_all(b"[")?;
            write_u32(out, actual.to_bits())?;
            out.write_all(b",")?;
            write_u32(out, host.to_bits())?;
            out.write_all(b"]")?;
        }
        out.write_all(b"],\"one_next\":")?;
        write_usize(out, self.one.next)?;
        out.write_all(b",\"deep_entries\":[")?;
        for (idx, pair) in self.deep.entries.iter().enumerate() {
            if idx > 0 {
                out.write_all(b",")?;
            }
            out.write_all(b"{\"depth\":")?;
            write_usize(out, pair.depth)?;
            out.write_all(b",\"actual_bits\":[")?;
            for (v_idx, &v) in pair.actual.iter().enumerate() {
                if v_idx > 0 {
                    out.write_all(b",")?;
                }
                write_u32(out, v.to_bits())?;
            }
            out.write_all(b"],\"host_bits\":[")?;
            for (v_idx, &v) in pair.host.iter().enumerate() {
                if v_idx > 0 {
                    out.write_all(b",")?;
                }
                write_u32(out, v.to_bits())?;
            }
            out.write_all(b"]}")?;
        }
        out.write_all(b"],\"deep_next\":")?;
        write_usize(out, self.deep.next)?;
        out.write_all(b"}")
    }

    /// The exact state a wave decision reads, for the planner ledger.
    #[cfg(test)]
    pub(crate) fn snapshot(&self) -> PricingSnapshot {
        PricingSnapshot {
            population: self
                .population
                .iter()
                .copied()
                .map(EstimateBits::of)
                .collect(),
            requests: self
                .requests
                .iter()
                .map(|entry| {
                    entry.as_ref().map(|request| RequestBits {
                        generation: request.generation,
                        first_at: request.first_at,
                        estimates: request
                            .estimates
                            .iter()
                            .copied()
                            .map(EstimateBits::of)
                            .collect(),
                        at: request.at.clone(),
                    })
                })
                .collect(),
            one_entries: self
                .one
                .entries
                .iter()
                .map(|&(actual, host)| (actual.to_bits(), host.to_bits()))
                .collect(),
            one_next: self.one.next,
            deep_entries: self.deep.entries.iter().map(PairBits::of).collect(),
            deep_next: self.deep.next,
        }
    }

    /// [`Self::snapshot`]'s inverse: the calibration tables are derived state
    /// and start cold, as they do on a booking rank.
    pub(crate) fn from_snapshot(snapshot: &PricingSnapshot) -> Self {
        Self {
            population: snapshot
                .population
                .iter()
                .copied()
                .map(EstimateBits::to_estimate)
                .collect(),
            requests: snapshot
                .requests
                .iter()
                .map(|entry| {
                    entry.as_ref().map(|request| Request {
                        generation: request.generation,
                        first_at: request.first_at,
                        estimates: request
                            .estimates
                            .iter()
                            .copied()
                            .map(EstimateBits::to_estimate)
                            .collect(),
                        at: request.at.clone(),
                    })
                })
                .collect(),
            one: Ring {
                entries: snapshot
                    .one_entries
                    .iter()
                    .map(|&(actual, host)| (f32::from_bits(actual), f32::from_bits(host)))
                    .collect(),
                next: snapshot.one_next,
            },
            deep: Ring {
                entries: snapshot
                    .deep_entries
                    .iter()
                    .map(|pair| pair.to_pair())
                    .collect(),
                next: snapshot.deep_next,
            },
            tables: RefCell::default(),
        }
    }

    /// Only a planner with a verified device-prefix draft graph can learn
    /// from its confidence rows. A confidence buffer alone is not an allocator.
    pub(crate) fn for_boot(
        leader: bool,
        confidence: bool,
        catalog: Option<&super::SpeculativeCatalog>,
    ) -> Option<Box<Self>> {
        (leader
            && confidence
            && catalog.is_some_and(|c| {
                c.planning_graphs()
                    .iter()
                    .any(|g| g.device_prefix && g.graph.drafts > 0)
            }))
        .then(Box::default)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mtp_serve::AcceptanceProfile;

    fn near(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-6, "{a} != {b}");
    }

    #[test]
    fn crowded_cap_counts_only_ratios_actually_truncated_for_this_generation() {
        let est = |actual, predicted| Estimate {
            actual,
            predicted,
            weight: 1.0,
        };
        let pricing = Pricing {
            population: vec![est(0.5, 0.25), est(1., 0.25), est(1., 1e-6)],
            requests: vec![Some(Request {
                generation: 7,
                first_at: 0,
                estimates: vec![est(0.75, 0.25), Estimate::default()],
                at: vec![0; 2],
            })],
            ..Default::default()
        };
        for (generation, hits) in [(7, 2), (8, 1)] {
            let mut counts = FactorCounts::default();
            let traced = pricing.correct(0, generation, 3, Some(&mut counts), |_| 0.25);
            assert_eq!(traced, [0.5, 0.5, 0.25]);
            assert_eq!(traced, pricing.correct(0, generation, 3, None, |_| 0.25));
            assert_eq!(counts, FactorCounts { hits, reads: 3 });
        }
    }

    #[test]
    fn crowded_calibration_uses_the_observed_depths_and_one_population_vote() {
        let mut p = Pricing::default();
        let host = AcceptanceProfile::from_prior_at(&[0.5, 0.25], 0);
        let observe = |p: &mut Pricing, round: &mut RoundCalibration, slot, actual, at| {
            p.observe(
                round,
                slot,
                42,
                &host,
                Feedback {
                    confidence: &[0.5, 0.5],
                    survival: Some(&[actual]),
                    observed: 1,
                    accepted: 0,
                    generated_before: at,
                },
            );
        };
        let mut round = RoundCalibration::default();
        observe(&mut p, &mut round, 0, 0., 0);
        observe(&mut p, &mut round, 1, 1., 0);
        p.finish(round);
        near(p.population[0].weight, 5.);
        near(p.population[1].weight, 4.); // censored, not a failure
        near(p.factors(0, 42, 2)[0], 2. / 3.);
        near(p.factors(1, 42, 2)[0], 4. / 3.);
        near(p.factors(0, 43, 2)[0], 1.); // reused slot gets population
        near(p.factors(0, 42, 2)[1], 1.);
        let mut round = RoundCalibration::default();
        observe(&mut p, &mut round, 0, 1., 128);
        p.finish(round);
        near(p.factors(0, 42, 2)[0], 1.2); // previous weight 3 decayed to 1.5
        near(p.factors(0, 43, 2)[0], 7. / 6.);
    }

    #[test]
    fn crowded_two_lane_surplus_changes_the_rung_without_a_dense_step() {
        use crate::mtp_cohort::round::{plan_wide_round, WaveInput, WaveLane, WaveShape};
        let mut p = Pricing::default();
        let host = AcceptanceProfile::from_prior_at(&[0.5, 0.5], 0);
        let mut round = RoundCalibration::default();
        for (i, easy_or_hard) in [0.9, 0.1, 0.9, 0.1].into_iter().enumerate() {
            p.observe(
                &mut round,
                i,
                1,
                &host,
                Feedback {
                    confidence: &[easy_or_hard, 1.],
                    survival: None,
                    observed: 0,
                    accepted: 0,
                    generated_before: 0,
                },
            );
        }
        p.finish(round);
        near(p.factor(1, 2, 1, 1.), 1.4);
        near(p.factor(1, 2, 1, 0.6), 1.24);
        let lane = WaveLane {
            forecast: &[0.5],
            survival: &[0.5],
            ceiling: 2,
            skipped: 0,
            width_one: false,
            speculable: true,
        };
        let packed = WaveShape {
            batch: 2,
            width: 2,
            packed: 3,
            drafts: 1,
            device_prefix: true,
            measured_us: Some(100),
            samples: 8,
            seeded_from: None,
        };
        let shapes = [
            packed,
            WaveShape {
                packed: 4,
                measured_us: Some(115),
                ..packed
            },
        ];
        let input = WaveInput {
            pricing: None,
            lanes: &[lane; 2],
            shapes: &shapes,
            dense_us: &[None; 3],
            allow_dense_complement: false,
            alpha: 1.,
            output_token_value: 1.,
            decode_age_price: 0.,
            force_after: 2,
        };
        assert_eq!(plan_wide_round(&input, 4).unwrap().groups[0].shape, Some(1));
        let priced = plan_wide_round(
            &WaveInput {
                pricing: Some(&p),
                ..input
            },
            4,
        )
        .unwrap();
        assert_eq!(priced.groups[0].shape, Some(0));
        near(priced.expected_tokens, 2.7); // 2 pending + 0.50 * 1.4
        assert_eq!(priced.groups[0].lengths, [2, 2]); // device still trims

        for _ in 0..HISTORY {
            p.observe(
                &mut RoundCalibration::default(),
                0,
                1,
                &host,
                Feedback {
                    confidence: &[0.5],
                    survival: None,
                    observed: 0,
                    accepted: 0,
                    generated_before: 1,
                },
            );
        }
        near(p.factor(1, 2, 1, 1.), 1.);
        near(p.factor(7, 2, 2, 1.), 1.4); // depth two survives W2 churn
        near(p.factor(7, 2, 4, 1.), 1.); // no extrapolation to depth seven
        near(p.factor(2, 1, 1, 1.), 1.);
    }

    /// The DSV4.1 export names its `T <= 7` rungs `drafts{T-1}` at width
    /// eight (#998 c92303). Such a rung never offers past `D`, so its surplus
    /// is priced from the depth-`D` population, not the depth-seven one its
    /// width would imply.
    #[test]
    fn a_narrow_drafts_rung_prices_its_surplus_at_its_own_depth() {
        use crate::mtp_cohort::round::{
            plan_round, plan_wide_round, WaveInput, WaveLane, WaveShape,
        };
        let mut p = Pricing::default();
        let host = AcceptanceProfile::from_prior_at(&[0.5, 0.5], 0);
        let mut round = RoundCalibration::default();
        for (i, easy_or_hard) in [0.9, 0.1, 0.9, 0.1].into_iter().enumerate() {
            p.observe(
                &mut round,
                i,
                1,
                &host,
                Feedback {
                    confidence: &[easy_or_hard, 1.],
                    survival: None,
                    observed: 0,
                    accepted: 0,
                    generated_before: 0,
                },
            );
        }
        p.finish(round);
        for _ in 0..HISTORY {
            p.observe(
                &mut RoundCalibration::default(),
                0,
                1,
                &host,
                Feedback {
                    confidence: &[0.5],
                    survival: None,
                    observed: 0,
                    accepted: 0,
                    generated_before: 1,
                },
            );
        }
        // Two lanes, two surplus rows: depth one has no concentration value,
        // the deeper population does.
        near(p.factor(1, 2, 2, 1.), 1.);
        near(p.factor(7, 2, 2, 1.), 1.4);
        let lane = WaveLane {
            forecast: &[0.5, 0.25],
            survival: &[0.5, 0.25],
            ceiling: 3,
            skipped: 0,
            width_one: false,
            speculable: true,
        };
        let expected = |drafts: usize, pricing: Option<&Pricing>| {
            let shapes = [WaveShape {
                batch: 2,
                width: 8,
                packed: 4,
                drafts,
                device_prefix: true,
                measured_us: Some(100),
                samples: 8,
                seeded_from: None,
            }];
            let input = WaveInput {
                pricing,
                lanes: &[lane; 2],
                shapes: &shapes,
                dense_us: &[None; 3],
                allow_dense_complement: false,
                alpha: 1.,
                output_token_value: 1.,
                decode_age_price: 0.,
                force_after: 2,
            };
            // The full-wave chooser and the cohort planner price separately.
            [
                plan_wide_round(&input, 4).unwrap().expected_tokens,
                plan_round(&input).unwrap().expected_tokens,
            ]
        };
        for (narrow, unpriced) in expected(1, Some(&p)).into_iter().zip(expected(1, None)) {
            // `packed-speculative2x8-drafts1-tokens4`: unchanged by pricing.
            near(narrow, unpriced);
        }
        for (deep, unpriced) in expected(7, Some(&p)).into_iter().zip(expected(7, None)) {
            // `packed-speculative2x8-drafts7-tokens4`: the depth-seven
            // population still lifts it.
            assert!(deep > unpriced + 0.1, "{deep} vs {unpriced}");
        }
    }

    #[test]
    fn incremental_surplus_tables_are_bit_exact_with_cold_rebuild() {
        let mut p = Pricing::default();
        let host = AcceptanceProfile::from_prior_at(&[0.85, 0.7, 0.55, 0.4, 0.3, 0.2, 0.1], 0);
        let mut rng: u64 = 0xA5A5_5A5A_1234_5678;
        let mut next_f32 = || -> f32 {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            match (rng >> 61) as u8 {
                0 => 1.0,
                1 => 0.0,
                _ => ((rng >> 40) as f32) * (1.0 / ((1u32 << 24) as f32)),
            }
        };

        // Phase 1: 320 rounds past HISTORY (256) wrap with mixed depths 1..=7.
        for round_idx in 0..320usize {
            let mut cal = RoundCalibration::default();
            for lane in 0..4 {
                let len = match (round_idx + lane) % 5 {
                    0 => 1,
                    1 => 2,
                    2 => 4,
                    _ => 7,
                };
                let conf: Vec<f32> = (0..len).map(|_| next_f32()).collect();
                p.observe(
                    &mut cal,
                    lane,
                    1,
                    &host,
                    Feedback {
                        confidence: &conf,
                        survival: None,
                        observed: len.min(3),
                        accepted: len.min(2),
                        generated_before: (round_idx * 2) as u32,
                    },
                );
            }
            p.finish(cal);

            // Every 5th round (and all rounds around the 256 wrap) compare
            // bit-for-bit against a cold snapshot rebuild across every depth.
            if round_idx % 5 == 0 || (250..=265).contains(&round_idx) {
                let cold = Pricing::from_snapshot(&p.snapshot());
                for depth in 1..=7 {
                    for &(lanes, budget, alpha) in
                        &[(2, 1, 1.0), (4, 3, 0.8), (8, 12, 1.0), (16, 20, 0.6)]
                    {
                        let inc = p.factor(depth, lanes, budget, alpha);
                        let exp = cold.factor(depth, lanes, budget, alpha);
                        assert_eq!(
                            inc.to_bits(),
                            exp.to_bits(),
                            "round={round_idx} depth={depth} lanes={lanes} budget={budget}: {inc} != {exp}"
                        );
                    }
                }
            }
        }

        // Phase 2: 80 unqueried rounds (> MAX_INCREMENTAL_OPS) then verify
        // fallback rebuild stays bit-exact, followed by 260 shallow-only rounds
        // that evict deep history.
        for extra in 0..80usize {
            let mut cal = RoundCalibration::default();
            let conf = [next_f32(); 7];
            p.observe(
                &mut cal,
                0,
                1,
                &host,
                Feedback {
                    confidence: &conf,
                    survival: None,
                    observed: 2,
                    accepted: 1,
                    generated_before: (700 + extra) as u32,
                },
            );
            p.finish(cal);
        }
        let cold = Pricing::from_snapshot(&p.snapshot());
        for depth in 1..=7 {
            assert_eq!(
                p.factor(depth, 8, 12, 1.0).to_bits(),
                cold.factor(depth, 8, 12, 1.0).to_bits()
            );
        }

        for extra in 0..260usize {
            let mut cal = RoundCalibration::default();
            let conf = [next_f32(), next_f32()];
            p.observe(
                &mut cal,
                0,
                1,
                &host,
                Feedback {
                    confidence: &conf,
                    survival: None,
                    observed: 1,
                    accepted: 1,
                    generated_before: (900 + extra) as u32,
                },
            );
            p.finish(cal);
        }
        let cold = Pricing::from_snapshot(&p.snapshot());
        for depth in 1..=7 {
            assert_eq!(
                p.factor(depth, 8, 12, 1.0).to_bits(),
                cold.factor(depth, 8, 12, 1.0).to_bits()
            );
        }
    }

    #[test]
    fn write_snapshot_json_and_pop_factors_match_reference_exact() {
        let mut p = Pricing::default();
        let mut empty_got = Vec::new();
        p.write_snapshot_json(&mut empty_got).unwrap();
        assert_eq!(empty_got, serde_json::to_vec(&p.snapshot()).unwrap());

        let host = AcceptanceProfile::from_prior_at(&[0.85, 0.72, 0.61, 0.50, 0.40, 0.30, 0.20], 0);
        for round in 0..12usize {
            let mut cal = RoundCalibration::default();
            for slot in [0usize, 2, 5] {
                p.observe(
                    &mut cal,
                    slot,
                    100 + slot as i64,
                    &host,
                    Feedback {
                        confidence: &[0.9, 0.85, 0.8, 0.7, 0.6, 0.5, 0.4],
                        survival: None,
                        observed: 7,
                        accepted: round % 8,
                        generated_before: (round * 3) as u32,
                    },
                );
            }
            p.finish(cal);
        }
        let mut got = Vec::new();
        p.write_snapshot_json(&mut got).unwrap();
        assert_eq!(got, serde_json::to_vec(&p.snapshot()).unwrap());

        let pop = p.population_factors(7);
        for (slot, generation) in [(0, 100), (1, 101), (2, 999), (5, 105)] {
            let mut ref_out = [0.0f64; 7];
            let mut fast_out = [0.0f64; 7];
            let mut ref_counts = FactorCounts::default();
            let mut fast_counts = FactorCounts::default();
            p.correct_into(slot, generation, &mut ref_out, Some(&mut ref_counts), |d| {
                host.mean_at(d)
            });
            let mut raw = [0.0f64; 7];
            host.fill_raw_means_into(&mut raw);
            p.correct_into_with_pop(
                slot,
                generation,
                &mut fast_out,
                Some(&mut fast_counts),
                &pop,
                |d| raw[d],
            );
            assert_eq!(
                fast_out.map(f64::to_bits),
                ref_out.map(f64::to_bits),
                "slot={slot} gen={generation}"
            );
            assert_eq!(fast_counts, ref_counts);
        }
    }
}
