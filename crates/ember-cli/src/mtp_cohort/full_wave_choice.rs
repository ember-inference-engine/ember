//! Pick one full-wave packed launch for the wide cohort family.
//!
//! A full wave covers every live lane in a single packed group. The legal
//! catalogue is restricted to the smallest batch that can hold the cohort;
//! within it the rows of the tightest-batch rungs are allocated by confidence,
//! cold rungs are learned before any of them is priced, and a measured rung
//! must beat the dense cover to keep the wave.
//!
//! This is Ember's production full-wave choice. It is a complete, allocation-
//! free sweep at a fixed wave width: every candidate operates on stack arrays
//! and only the selected plan's two vectors are allocated. The selector ranks
//! a rung by the plain token count its row allocation delivers divided by the
//! fresh median wall of the whole launch, not by a per-lane score.

use super::round::{
    Group, GroupKind, WaveInput, WaveLane, WavePlan, WaveShape, MAX_DEPTHS, MAX_WAVE_LANES,
};

/// The most marginal draft slots one lane can offer (`MAX_WIDTH - 1`).
const MAX_STEPS: usize = MAX_DEPTHS;

/// Clamped token probabilities, indexed as `lane * steps + depth`.
struct FlatTables<'a> {
    live: usize,
    steps: usize,
    alpha: f64,
    forecast_plain: &'a [f64],
    survival_plain: &'a [f64],
}

impl<'a> FlatTables<'a> {
    fn plain(&self, lane: usize, device_prefix: bool) -> &[f64] {
        let base = lane * self.steps;
        let buf = if device_prefix {
            self.forecast_plain
        } else {
            self.survival_plain
        };
        &buf[base..base + self.steps]
    }
}

/// One marginal draft slot and its invariant confidence rank.
#[derive(Clone, Copy)]
struct Rank {
    /// IEEE-754 bits of the clamped non-negative finite powered score in `[0.0, 1.0]`.
    powered_bits: u64,
    /// `(depth << 8) | lane` tie-breaker (shallower depth first, then earlier lane).
    tie: u16,
}

impl Rank {
    const ZERO: Self = Self {
        powered_bits: 0,
        tie: 0,
    };

    #[inline]
    fn lane(self) -> usize {
        (self.tie & 0xFF) as usize
    }

    #[inline]
    fn depth(self) -> usize {
        (self.tie >> 8) as usize
    }
}

/// The two curve-family orders a rung may need. Each is built on the first
/// binding rung that reads it; a nonbinding family never pays for a sort.
struct Ranked<'a> {
    forecast_buf: &'a mut [Rank],
    survival_buf: &'a mut [Rank],
    forecast_ready: bool,
    survival_ready: bool,
}

impl<'a> Ranked<'a> {
    fn new(forecast_buf: &'a mut [Rank], survival_buf: &'a mut [Rank]) -> Self {
        Self {
            forecast_buf,
            survival_buf,
            forecast_ready: false,
            survival_ready: false,
        }
    }

    fn order(&mut self, tables: &FlatTables<'_>, device_prefix: bool) -> &[Rank] {
        let total = tables.live * tables.steps;
        let (buf, ready) = if device_prefix {
            (&mut self.forecast_buf[..total], &mut self.forecast_ready)
        } else {
            (&mut self.survival_buf[..total], &mut self.survival_ready)
        };
        if !*ready {
            let mut cursor = 0usize;
            if tables.alpha == 1.0 {
                for lane in 0..tables.live {
                    for (depth, &probability) in
                        tables.plain(lane, device_prefix).iter().enumerate()
                    {
                        buf[cursor] = Rank {
                            powered_bits: probability.to_bits(),
                            tie: ((depth as u16) << 8) | (lane as u16),
                        };
                        cursor += 1;
                    }
                }
            } else {
                for lane in 0..tables.live {
                    for (depth, &probability) in
                        tables.plain(lane, device_prefix).iter().enumerate()
                    {
                        // Keep zero-confidence slots at +0 even for alpha=0.
                        let powered = if probability <= 0.0 {
                            0.0
                        } else {
                            probability.powf(tables.alpha)
                        };
                        buf[cursor] = Rank {
                            powered_bits: powered.to_bits(),
                            tie: ((depth as u16) << 8) | (lane as u16),
                        };
                        cursor += 1;
                    }
                }
            }
            buf.sort_unstable_by(|left, right| {
                right
                    .powered_bits
                    .cmp(&left.powered_bits)
                    .then_with(|| left.tie.cmp(&right.tie))
            });
            *ready = true;
        }
        buf
    }
}

/// The row allocation one shape produces. Every lane starts with one pending
/// token; extra rows are selected globally from the allowable (lane, depth)
/// slots, then counted per lane for the plain-token sum.
struct Layout {
    counts: [usize; MAX_WAVE_LANES],
    max_len: [usize; MAX_WAVE_LANES],
    plain_tokens: f64,
    binding: bool,
}

impl Layout {
    fn new() -> Self {
        Self {
            counts: [1; MAX_WAVE_LANES],
            max_len: [0; MAX_WAVE_LANES],
            plain_tokens: 0.0,
            binding: false,
        }
    }

    /// Fill one shape's row allocation. The scan is bounded by the shape's
    /// live lanes and the invariant family order, never by an unbounded graph
    /// extent, and no candidate build allocates or sorts here.
    fn fill(
        &mut self,
        lanes: &[WaveLane<'_>],
        shape: &WaveShape,
        tables: &FlatTables<'_>,
        ranks: &mut Ranked<'_>,
    ) {
        let live = lanes.len();
        let mut max_rows = 0usize;
        let mut all_full_depth = true;
        for (position, lane) in lanes.iter().enumerate() {
            let max_len = lane.ceiling.min(shape.width).min(shape.packed);
            self.max_len[position] = max_len;
            self.counts[position] = 1;
            all_full_depth &= max_len > tables.steps;
            max_rows = max_rows.saturating_add(max_len);
        }
        self.binding = max_rows > shape.packed;

        if self.binding {
            // The contract takes the globally highest `P - live` legal slots.
            // A per-lane frontier is wrong when a curve is not monotone: a
            // deeper slot can outrank a shallower one elsewhere, and the
            // selected depths are counted per lane rather than assumed to be
            // a prefix. Filtering the invariant order by this rung's legal
            // depths yields the same sequence a per-rung sort would.
            let order = ranks.order(tables, shape.device_prefix);
            let mut extra = shape.packed.saturating_sub(live);
            if all_full_depth {
                let take = extra.min(order.len());
                for slot in &order[..take] {
                    self.counts[slot.lane()] += 1;
                }
            } else {
                for slot in order {
                    if extra == 0 {
                        break;
                    }
                    let lane = slot.lane();
                    let hit = usize::from(slot.depth() < self.max_len[lane].saturating_sub(1));
                    self.counts[lane] += hit;
                    extra -= hit;
                }
            }
        } else {
            for position in 0..live {
                self.counts[position] = self.max_len[position];
            }
        }

        // Price the first `count - 1` plain marginals in lane order. Alpha
        // chose which rows to reserve; it never re-prices the reported yield.
        let mut plain_tokens = 0.0;
        for position in 0..live {
            let plain = tables.plain(position, shape.device_prefix);
            // Sum the accepted prefix first, then add the pending token: the
            // documented `1 + sum(depths)` association, not a running add
            // that threads the one through every marginal.
            let mut accepted = 0.0;
            for &prob in &plain[..self.counts[position].saturating_sub(1)] {
                accepted += prob;
            }
            plain_tokens += accepted + 1.0;
        }
        self.plain_tokens = plain_tokens;
    }
}

/// One cold rung under consideration for the next discovery round.
#[derive(Clone, Copy)]
struct Cold {
    index: usize,
    samples: usize,
    expected_tokens: f64,
}

/// One priced rung under consideration for the measured family.
#[derive(Clone, Copy)]
struct Priced {
    index: usize,
    expected_tokens: f64,
    serial_us: u64,
    rate: f64,
}

struct ScratchBufs<'a> {
    forecast_plain: &'a mut [f64],
    survival_plain: &'a mut [f64],
    forecast_rank: &'a mut [Rank],
    survival_rank: &'a mut [Rank],
}

pub(crate) fn choose(
    input: &super::round::WaveInput<'_, '_>,
    budget: usize,
) -> Option<super::round::WavePlan> {
    let lanes = input.lanes;
    let live = lanes.len();
    if !(2..=MAX_WAVE_LANES).contains(&live) {
        return None;
    }
    if !input.alpha.is_finite() || input.alpha < 0.0 {
        return None;
    }
    // A full wave has no dense or width-one lane to fall back on inside the
    // packed group, so every lane must be a positive, speculative lane that
    // is not pinned to the width-one graph.
    if lanes
        .iter()
        .any(|lane| lane.ceiling == 0 || !lane.speculable || lane.width_one)
    {
        return None;
    }

    let dense_us = dense_price(input, live);
    let Some(batch) = tightest_batch(input.shapes, live, budget) else {
        return dense_us.map(|serial_us| dense_plan(live, serial_us));
    };

    // Precompute only the curve families actually referenced by legal shapes at
    // `batch` (e.g. DSV4.1 wide captures are all `device_prefix: true`, so the
    // survival family needs neither stack zeroing nor clamping).
    let mut steps = 0usize;
    let mut need_forecast = false;
    let mut need_survival = false;
    for shape in input.shapes {
        if shape.batch == batch && legal_shape(shape, live, budget) {
            steps = steps.max(shape.width.saturating_sub(1));
            if shape.device_prefix {
                need_forecast = true;
            } else {
                need_survival = true;
            }
        }
    }
    let steps = steps.min(MAX_STEPS);
    let total = live * steps;

    if total == 0 || (!need_forecast && !need_survival) {
        return choose_with_scratch(
            input,
            budget,
            batch,
            steps,
            dense_us,
            ScratchBufs {
                forecast_plain: &mut [],
                survival_plain: &mut [],
                forecast_rank: &mut [],
                survival_rank: &mut [],
            },
        );
    }

    if need_forecast != need_survival {
        let dev = need_forecast;
        if total <= 64 {
            choose_single_family_stack::<64>(input, budget, batch, steps, total, dense_us, dev)
        } else if total <= 128 {
            choose_single_family_stack::<128>(input, budget, batch, steps, total, dense_us, dev)
        } else if total <= 256 {
            choose_single_family_stack::<256>(input, budget, batch, steps, total, dense_us, dev)
        } else if total <= 448 {
            choose_single_family_stack::<448>(input, budget, batch, steps, total, dense_us, dev)
        } else {
            let mut plain = vec![0.0f64; total];
            let mut rank = vec![Rank::ZERO; total];
            let bufs = if dev {
                ScratchBufs {
                    forecast_plain: &mut plain,
                    survival_plain: &mut [],
                    forecast_rank: &mut rank,
                    survival_rank: &mut [],
                }
            } else {
                ScratchBufs {
                    forecast_plain: &mut [],
                    survival_plain: &mut plain,
                    forecast_rank: &mut [],
                    survival_rank: &mut rank,
                }
            };
            choose_with_scratch(input, budget, batch, steps, dense_us, bufs)
        }
    } else if total <= 64 {
        choose_dual_family_stack::<64>(input, budget, batch, steps, total, dense_us)
    } else if total <= 128 {
        choose_dual_family_stack::<128>(input, budget, batch, steps, total, dense_us)
    } else if total <= 256 {
        choose_dual_family_stack::<256>(input, budget, batch, steps, total, dense_us)
    } else if total <= 448 {
        choose_dual_family_stack::<448>(input, budget, batch, steps, total, dense_us)
    } else {
        let mut forecast_plain = vec![0.0f64; total];
        let mut survival_plain = vec![0.0f64; total];
        let mut forecast_rank = vec![Rank::ZERO; total];
        let mut survival_rank = vec![Rank::ZERO; total];
        choose_with_scratch(
            input,
            budget,
            batch,
            steps,
            dense_us,
            ScratchBufs {
                forecast_plain: &mut forecast_plain,
                survival_plain: &mut survival_plain,
                forecast_rank: &mut forecast_rank,
                survival_rank: &mut survival_rank,
            },
        )
    }
}

#[inline(never)]
fn choose_single_family_stack<const N: usize>(
    input: &super::round::WaveInput<'_, '_>,
    budget: usize,
    batch: usize,
    steps: usize,
    total: usize,
    dense_us: Option<u64>,
    device_prefix: bool,
) -> Option<super::round::WavePlan> {
    let mut plain = [0.0f64; N];
    let mut rank = [Rank::ZERO; N];
    let bufs = if device_prefix {
        ScratchBufs {
            forecast_plain: &mut plain[..total],
            survival_plain: &mut [],
            forecast_rank: &mut rank[..total],
            survival_rank: &mut [],
        }
    } else {
        ScratchBufs {
            forecast_plain: &mut [],
            survival_plain: &mut plain[..total],
            forecast_rank: &mut [],
            survival_rank: &mut rank[..total],
        }
    };
    choose_with_scratch(input, budget, batch, steps, dense_us, bufs)
}

#[inline(never)]
fn choose_dual_family_stack<const N: usize>(
    input: &super::round::WaveInput<'_, '_>,
    budget: usize,
    batch: usize,
    steps: usize,
    total: usize,
    dense_us: Option<u64>,
) -> Option<super::round::WavePlan> {
    let mut forecast_plain = [0.0f64; N];
    let mut survival_plain = [0.0f64; N];
    let mut forecast_rank = [Rank::ZERO; N];
    let mut survival_rank = [Rank::ZERO; N];
    choose_with_scratch(
        input,
        budget,
        batch,
        steps,
        dense_us,
        ScratchBufs {
            forecast_plain: &mut forecast_plain[..total],
            survival_plain: &mut survival_plain[..total],
            forecast_rank: &mut forecast_rank[..total],
            survival_rank: &mut survival_rank[..total],
        },
    )
}

fn choose_with_scratch(
    input: &super::round::WaveInput<'_, '_>,
    budget: usize,
    batch: usize,
    steps: usize,
    dense_us: Option<u64>,
    bufs: ScratchBufs<'_>,
) -> Option<super::round::WavePlan> {
    let lanes = input.lanes;
    let live = lanes.len();
    if !bufs.forecast_plain.is_empty() {
        for (position, lane) in lanes.iter().enumerate() {
            let base = position * steps;
            for depth in 0..steps {
                bufs.forecast_plain[base + depth] = plain_probability(lane.forecast, depth);
            }
        }
    }
    if !bufs.survival_plain.is_empty() {
        for (position, lane) in lanes.iter().enumerate() {
            let base = position * steps;
            for depth in 0..steps {
                bufs.survival_plain[base + depth] = plain_probability(lane.survival, depth);
            }
        }
    }
    let tables = FlatTables {
        live,
        steps,
        alpha: input.alpha,
        forecast_plain: bufs.forecast_plain,
        survival_plain: bufs.survival_plain,
    };
    let mut ranks = Ranked::new(bufs.forecast_rank, bufs.survival_rank);

    let mut layout = Layout::new();
    let mut cold: Option<Cold> = None;
    let mut priced: Option<Priced> = None;

    for (index, shape) in input.shapes.iter().enumerate() {
        if shape.batch != batch || !legal_shape(shape, live, budget) {
            continue;
        }
        layout.fill(lanes, shape, &tables, &mut ranks);
        // The concentration correction prices a cold rung too: exploration
        // compares corrected expected totals when its sample counts tie.
        let (_, expected_tokens) = priced_yield(input, shape, &layout, live);

        let Some(serial_us) = shape.measured_us.filter(|&micros| micros > 0) else {
            // `None` and zero both mean "no divisor": the rung is the next
            // exploration probe. Rotate through every cold rung before this
            // family can be priced; a wider corrected yield only breaks a
            // sample tie, and catalogue order breaks a yield tie.
            let better = cold.is_none_or(|best| {
                shape.samples < best.samples
                    || (shape.samples == best.samples
                        && (expected_tokens > best.expected_tokens
                            || (expected_tokens == best.expected_tokens && index < best.index)))
            });
            if better {
                cold = Some(Cold {
                    index,
                    samples: shape.samples,
                    expected_tokens,
                });
            }
            continue;
        };

        let rate = expected_tokens * 1_000_000.0 / serial_us as f64;
        let better = priced.is_none_or(|best| {
            rate > best.rate
                || (rate == best.rate
                    && (expected_tokens > best.expected_tokens
                        || (expected_tokens == best.expected_tokens
                            && (serial_us < best.serial_us
                                || (serial_us == best.serial_us && index < best.index)))))
        });
        if better {
            priced = Some(Priced {
                index,
                expected_tokens,
                serial_us,
                rate,
            });
        }
    }

    if let Some(cold) = cold {
        return Some(packed_plan(input, &tables, &mut ranks, cold.index, None));
    }
    let Some(priced) = priced else {
        // The tight-batch filter only yields batches with at least one legal
        // shape, but keep the dense cover rule explicit for empty catalogues.
        return dense_us.map(|serial_us| dense_plan(live, serial_us));
    };
    match dense_us {
        Some(dense_us)
            if priced.expected_tokens * dense_us as f64 > live as f64 * priced.serial_us as f64 =>
        {
            Some(packed_plan(
                input,
                &tables,
                &mut ranks,
                priced.index,
                Some(priced.serial_us),
            ))
        }
        // A positive dense price wins ties: the packed wave must be strictly
        // cheaper before it displaces the measured cover.
        Some(dense_us) => Some(dense_plan(live, dense_us)),
        None => Some(packed_plan(
            input,
            &tables,
            &mut ranks,
            priced.index,
            Some(priced.serial_us),
        )),
    }
}

fn plain_probability(curve: &[f64], depth: usize) -> f64 {
    let Some(&probability) = curve.get(depth) else {
        return 0.0;
    };
    if probability.is_nan() {
        0.0
    } else {
        probability.clamp(0.0, 1.0)
    }
}

fn tightest_batch(shapes: &[WaveShape], live: usize, budget: usize) -> Option<usize> {
    let mut best = None;
    for shape in shapes {
        if !legal_shape(shape, live, budget) {
            continue;
        }
        best = Some(best.map_or(shape.batch, |batch: usize| batch.min(shape.batch)));
    }
    best
}

fn legal_shape(shape: &WaveShape, live: usize, budget: usize) -> bool {
    shape.batch >= live
        && (2..=super::round::MAX_SHAPE_WIDTH).contains(&shape.width)
        && shape.packed >= shape.batch
        && shape.packed > live
        && (budget == 0 || shape.packed <= budget)
}

fn dense_price(input: &WaveInput<'_, '_>, live: usize) -> Option<u64> {
    input
        .dense_us
        .get(live)
        .copied()
        .flatten()
        .filter(|&micros| micros > 0)
}

/// Device-prefix staged ceilings are what the captured program receives; host
/// allocation stages the exact counts instead.
fn packed_plan(
    input: &WaveInput<'_, '_>,
    tables: &FlatTables<'_>,
    ranks: &mut Ranked<'_>,
    index: usize,
    serial_us: Option<u64>,
) -> WavePlan {
    let shape = &input.shapes[index];
    let lanes = input.lanes;
    let live = lanes.len();
    let mut layout = Layout::new();
    layout.fill(lanes, shape, tables, ranks);
    let (factor, expected_tokens) = priced_yield(input, shape, &layout, live);

    let mut lengths = Vec::with_capacity(live);
    for position in 0..live {
        lengths.push(if shape.device_prefix {
            layout.max_len[position]
        } else {
            layout.counts[position]
        });
    }

    #[cfg(not(test))]
    let _ = (serial_us, expected_tokens);
    #[cfg(test)]
    let rate = serial_us.map_or(0.0, |micros| expected_tokens * 1_000_000.0 / micros as f64);
    WavePlan {
        groups: vec![Group {
            kind: GroupKind::Packed,
            shape: Some(index),
            mask: lane_mask(live),
            lengths,
            surplus: factor,
            probe: serial_us.is_none(),
            #[cfg(test)]
            expected_tokens,
            #[cfg(test)]
            duration_us: serial_us,
        }],
        #[cfg(test)]
        expected_tokens,
        #[cfg(test)]
        serial_us,
        #[cfg(test)]
        rate,
        #[cfg(test)]
        exploration: serial_us.is_none(),
        #[cfg(test)]
        dense: false,
    }
}

fn dense_plan(live: usize, serial_us: u64) -> WavePlan {
    #[cfg(not(test))]
    let _ = serial_us;
    #[cfg(test)]
    let expected_tokens = live as f64;
    #[cfg(test)]
    let rate = expected_tokens * 1_000_000.0 / serial_us as f64;
    WavePlan {
        groups: vec![Group {
            kind: GroupKind::Dense,
            shape: None,
            mask: lane_mask(live),
            lengths: vec![1; live],
            surplus: 1.0,
            probe: false,
            #[cfg(test)]
            expected_tokens,
            #[cfg(test)]
            duration_us: Some(serial_us),
        }],
        #[cfg(test)]
        expected_tokens,
        #[cfg(test)]
        serial_us: Some(serial_us),
        #[cfg(test)]
        rate,
        #[cfg(test)]
        exploration: false,
        #[cfg(test)]
        dense: true,
    }
}

/// The row cap applies only to a binding device-prefix rung: its staged
/// ceilings may sum past `P`, so the correction scales the expected draft
/// tokens (never the pending token) and the cap keeps the claim inside `P`.
fn priced_yield(
    input: &WaveInput<'_, '_>,
    shape: &WaveShape,
    layout: &Layout,
    live: usize,
) -> (f64, f64) {
    let binding = shape.device_prefix && layout.binding;
    if !binding {
        return (1.0, layout.plain_tokens);
    }
    let Some(pricing) = input.pricing else {
        return (1.0, layout.plain_tokens);
    };
    let factor = pricing.factor(shape.drafts, live, shape.packed - live, input.alpha);
    let pending = live as f64;
    let expected_tokens =
        pending + ((layout.plain_tokens - pending) * factor).min((shape.packed - live) as f64);
    (factor, expected_tokens)
}

fn lane_mask(live: usize) -> u64 {
    if live >= MAX_WAVE_LANES {
        u64::MAX
    } else {
        (1u64 << live) - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(
        batch: usize,
        width: usize,
        packed: usize,
        device_prefix: bool,
        measured_us: Option<u64>,
        samples: usize,
    ) -> WaveShape {
        WaveShape {
            batch,
            width,
            packed,
            drafts: width.saturating_sub(1),
            device_prefix,
            measured_us,
            samples,
            seeded_from: None,
        }
    }

    fn flat(probability: f64) -> [f64; MAX_DEPTHS] {
        [probability; MAX_DEPTHS]
    }

    fn decay(probability: f64) -> [f64; MAX_DEPTHS] {
        let mut curve = [0.0; MAX_DEPTHS];
        for (depth, value) in curve.iter_mut().enumerate() {
            *value = probability.powi(depth as i32 + 1);
        }
        curve
    }

    fn lane<'a>(curve: &'a [f64; MAX_DEPTHS]) -> WaveLane<'a> {
        WaveLane {
            ceiling: 8,
            forecast: curve,
            survival: curve,
            skipped: 0,
            width_one: false,
            speculable: true,
        }
    }

    fn input<'a, 'curve>(
        lanes: &'a [WaveLane<'curve>],
        shapes: &'a [WaveShape],
        dense_us: &'a [Option<u64>],
    ) -> WaveInput<'a, 'curve> {
        WaveInput {
            pricing: None,
            lanes,
            shapes,
            dense_us,
            allow_dense_complement: true,
            alpha: 1.0,
            output_token_value: 64.0,
            decode_age_price: 0.1,
            force_after: 2,
        }
    }

    /// A full wave takes every live lane on the tightest captured batch, and
    /// stages each lane's full legal ceiling for a device-prefix graph.
    #[test]
    fn a_full_wave_takes_every_lane_on_the_tightest_batch() {
        let curve = decay(0.5);
        let lanes = [lane(&curve); 4];
        let shapes = [
            shape(4, 8, 32, true, Some(1_000), 8),
            shape(8, 8, 64, true, Some(900), 8),
        ];
        let dense = [None, None, None, None, Some(2_000)];
        let plan = choose(&input(&lanes, &shapes, &dense), 0).expect("a full wave plans");
        assert!(!plan.dense);
        assert_eq!(plan.groups.len(), 1);
        assert_eq!(plan.groups[0].kind, GroupKind::Packed);
        assert_eq!(plan.groups[0].shape, Some(0));
        assert_eq!(plan.groups[0].mask, 0b1111);
        assert_eq!(plan.groups[0].lengths, vec![8; 4]);
        assert!((plan.expected_tokens - 4.0 * 1.992_187_5).abs() < 1e-9);
    }

    /// A measured packed wave must be strictly faster than the dense cover.
    /// An exact tie keeps the cover.
    #[test]
    fn a_measured_tie_keeps_the_dense_cover() {
        let curve = flat(0.0);
        let lanes = [lane(&curve); 2];
        let shapes = [shape(2, 8, 3, true, Some(1_000), 8)];
        let dense = [None, None, Some(1_000)];
        let plan = choose(&input(&lanes, &shapes, &dense), 0).expect("the cover plans");
        assert!(plan.dense);
        assert_eq!(plan.groups[0].kind, GroupKind::Dense);
        assert_eq!(plan.expected_tokens, 2.0);
        assert_eq!(plan.serial_us, Some(1_000));
    }

    /// An unmeasured rung is the next discovery probe even when a sibling is
    /// already measured.
    #[test]
    fn a_cold_rung_is_learned_before_a_measured_rung() {
        let curve = flat(0.5);
        let lanes = [lane(&curve); 2];
        let shapes = [
            shape(2, 8, 8, true, Some(1_000), 8),
            shape(2, 8, 8, true, None, 0),
        ];
        let dense = [None, None, Some(1_000)];
        let plan = choose(&input(&lanes, &shapes, &dense), 0).expect("the probe plans");
        assert!(plan.exploration);
        assert_eq!(plan.groups[0].shape, Some(1));
        assert_eq!(plan.serial_us, None);
    }

    /// Discovery rotates to the least-sampled rung before a cold family can be
    /// priced; equal sample counts prefer the larger corrected yield.
    #[test]
    fn cold_discovery_rotates_and_breaks_ties_by_yield() {
        let curve = flat(0.5);
        let lanes = [lane(&curve); 2];
        let shapes = [
            shape(2, 8, 8, true, None, 2),
            shape(2, 8, 8, true, None, 2),
            shape(2, 8, 5, true, None, 0),
        ];
        let dense = [None, None, Some(1_000)];
        let picked = choose(&input(&lanes, &shapes, &dense), 0).expect("the probe plans");
        assert_eq!(picked.groups[0].shape, Some(2), "the unsampled rung runs");

        let equal = [
            shape(2, 8, 8, true, None, 3),
            shape(2, 8, 12, true, None, 3),
        ];
        let picked = choose(&input(&lanes, &equal, &dense), 0).expect("the probe plans");
        assert_eq!(
            picked.groups[0].shape,
            Some(1),
            "at equal samples the rung with more priced rows wins"
        );
    }

    /// A mixed or pinned wave has no single full-wave packed launch; the
    /// caller's sidecar-preserving cover owns it.
    #[test]
    fn a_pinned_or_dense_lane_refuses_the_full_wave() {
        let curve = flat(0.5);
        let mut lanes = [lane(&curve); 2];
        for lane in &mut lanes {
            lane.width_one = true;
        }
        let shapes = [shape(2, 8, 8, true, Some(1_000), 8)];
        let dense = [None, None, Some(1_000)];
        assert!(choose(&input(&lanes, &shapes, &dense), 0).is_none());

        let mut lanes = [lane(&curve); 2];
        lanes[1].speculable = false;
        assert!(choose(&input(&lanes, &shapes, &dense), 0).is_none());
    }

    /// A host-allocated shape stages the allocation itself: the best marginal
    /// rows go to the steeper curve and the total is exactly `P`.
    #[test]
    fn a_host_allocation_stages_the_priced_rows() {
        let flat_curve = flat(0.2);
        let steep_curve = flat(0.8);
        let lanes = [
            WaveLane {
                ceiling: 8,
                forecast: &flat_curve,
                survival: &flat_curve,
                skipped: 0,
                width_one: false,
                speculable: true,
            },
            WaveLane {
                ceiling: 8,
                forecast: &steep_curve,
                survival: &steep_curve,
                skipped: 0,
                width_one: false,
                speculable: true,
            },
        ];
        let shapes = [shape(2, 8, 5, false, Some(1_000), 8)];
        let dense = [None, None, Some(1_000)];
        let plan = choose(&input(&lanes, &shapes, &dense), 0).expect("the allocation plans");
        assert_eq!(plan.groups[0].lengths.iter().sum::<usize>(), 5);
        assert!(plan.groups[0].lengths[1] > plan.groups[0].lengths[0]);
        assert_eq!(plan.groups[0].surplus, 1.0);
    }

    /// A device-prefix shape still stages every ceiling, but prices only the
    /// rows inside `P`; the pending rows are never capped away.
    #[test]
    fn a_device_prefix_shape_prices_inside_its_rows() {
        let curve = flat(0.9);
        let lanes = [lane(&curve); 2];
        let shapes = [shape(2, 8, 3, true, Some(1_000), 8)];
        let dense = [None, None, Some(1_000)];
        let plan = choose(&input(&lanes, &shapes, &dense), 0).expect("the rung plans");
        assert_eq!(plan.groups[0].lengths, vec![3, 3]);
        // Two pending rows plus the best one of the four legal draft slots.
        assert!((plan.expected_tokens - 2.9).abs() < 1e-9);
    }

    /// A captured capacity that cannot hold one pending row per lane is not a
    /// full-wave rung; only the dense cover remains.
    #[test]
    fn a_capacity_below_the_live_count_takes_the_cover() {
        let curve = flat(0.5);
        let lanes = [lane(&curve); 2];
        let shapes = [shape(2, 8, 2, true, Some(1_000), 8)];
        let dense = [None, None, Some(4_000)];
        let plan = choose(&input(&lanes, &shapes, &dense), 0).expect("the cover plans");
        assert!(plan.dense);
        assert_eq!(plan.serial_us, Some(4_000));
    }

    #[test]
    fn single_family_tiers_match_dual_family_across_batch_sizes() {
        for n in [4usize, 16, 32, 64] {
            let forecasts: Vec<[f64; 7]> = (0..n)
                .map(|i| {
                    let mut c = [0.0; 7];
                    let mut p = 0.35 + 0.55 * ((i * 5 + 1) % n) as f64 / n as f64;
                    for slot in &mut c {
                        *slot = p;
                        p *= 0.87;
                    }
                    c
                })
                .collect();
            let survivals: Vec<[f64; 7]> = (0..n)
                .map(|i| {
                    let mut c = [0.0; 7];
                    let mut p = 0.30 + 0.60 * ((i * 9 + 2) % n) as f64 / n as f64;
                    for slot in &mut c {
                        *slot = p;
                        p *= 0.84;
                    }
                    c
                })
                .collect();
            let lanes: Vec<WaveLane<'_>> = (0..n)
                .map(|i| WaveLane {
                    ceiling: 3 + (i % 6),
                    forecast: &forecasts[i],
                    survival: &survivals[i],
                    skipped: (i % 4) as u32,
                    width_one: false,
                    speculable: true,
                })
                .collect();
            let mut dense = vec![None; n + 1];
            dense[n] = Some(6_000);
            for device_prefix in [true, false] {
                let single_shapes = [
                    shape(n, 8, n * 2, device_prefix, Some(7_000), 8),
                    shape(n, 8, n * 4, device_prefix, Some(8_500), 8),
                ];
                let dual_shapes = [
                    single_shapes[0],
                    single_shapes[1],
                    // Legal opposite-family shape priced far slower so it forces dual-family
                    // scratch allocation without altering the winning single-family choice.
                    shape(n, 8, n * 2, !device_prefix, Some(900_000), 8),
                ];
                let got =
                    choose(&input(&lanes, &single_shapes, &dense), 0).expect("single family plans");
                let expected =
                    choose(&input(&lanes, &dual_shapes, &dense), 0).expect("dual family plans");
                assert_eq!(got.dense, expected.dense, "n={n} dev={device_prefix}");
                assert_eq!(
                    got.serial_us, expected.serial_us,
                    "n={n} dev={device_prefix}"
                );
                assert_eq!(
                    got.expected_tokens.to_bits(),
                    expected.expected_tokens.to_bits(),
                    "n={n} dev={device_prefix}"
                );
                assert_eq!(
                    got.groups[0].lengths, expected.groups[0].lengths,
                    "n={n} dev={device_prefix}"
                );
            }
        }
    }
}
