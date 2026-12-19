//! Frozen differential for the production full-wave selector.
//!
//! The 8,192 seeded boundaries below are the exact generator the pre-switch
//! equivalence test ran against the legacy `plan_wide_round`. That run is the
//! source of [`LEGACY_FINGERPRINT`]: a stable fold over every refusal, plan
//! price bit, group kind, graph index, mask, staged length, surplus bit and
//! launch wall. The production selector now lives in
//! [`super::full_wave_choice::choose`], so this test does not compare the
//! selector with itself: it pins the aggregate to the decisions a genuinely
//! separate legacy build produced on the same inputs.
use super::full_wave_choice::choose;
use super::round::{GroupKind, WaveInput, WaveLane, WavePlan, WaveShape};

/// FNV-1a over the complete ordered decision stream. Generated from the
/// pre-switch `plan_wide_round` at `df24fb67c353` on the seeded cases below.
/// The matching re-derived arm in the same run produced this exact value.
const LEGACY_FINGERPRINT: u64 = 0x48e5_69e0_896a_e56b;

struct Draw(u64);

impl Draw {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }

    fn probability(&mut self) -> f32 {
        self.below(65537) as f32 / 65536.
    }
}

fn fold(state: &mut u64, value: u64) {
    *state ^= value;
    *state = state.wrapping_mul(0x100_0000_01b3);
}

fn fold_usize(state: &mut u64, value: usize) {
    fold(state, value as u64);
}

fn fold_opt_usize(state: &mut u64, value: Option<usize>) {
    fold(state, value.is_some() as u64);
    if let Some(value) = value {
        fold_usize(state, value);
    }
}

fn fold_opt_u64(state: &mut u64, value: Option<u64>) {
    fold(state, value.is_some() as u64);
    if let Some(value) = value {
        fold(state, value);
    }
}

/// Fold one decision in the order the planner ledger compares it: refusal,
/// price, complete ordered groups, graph, mask, lengths and walls.
fn fold_plan(state: &mut u64, plan: Option<&WavePlan>) {
    fold(state, plan.is_some() as u64);
    let Some(plan) = plan else {
        return;
    };
    fold(state, plan.expected_tokens.to_bits());
    fold_opt_u64(state, plan.serial_us);
    fold(state, plan.rate.to_bits());
    fold(state, plan.exploration as u64);
    fold(state, plan.dense as u64);
    fold_usize(state, plan.groups.len());
    for group in &plan.groups {
        let kind = match group.kind {
            GroupKind::Dense => 0,
            GroupKind::WidthOne => 1,
            GroupKind::Packed => 2,
        };
        fold(state, kind);
        fold_opt_usize(state, group.shape);
        fold(state, group.mask.low_u64());
        fold_usize(state, group.lengths.len());
        for &length in &group.lengths {
            fold_usize(state, length);
        }
        fold(state, group.surplus.to_bits());
        fold(state, group.expected_tokens.to_bits());
        fold_opt_u64(state, group.duration_us);
    }
}

#[test]
fn the_production_full_wave_reproduces_the_legacy_seeded_decisions() {
    use crate::mtp_serve::crowded::{Feedback, Pricing, RoundCalibration};
    use crate::mtp_serve::AcceptanceProfile;

    let mut draw = Draw(0x9f853e0c);
    let mut pricing = Pricing::default();
    for round in 0..32 {
        let mut calibration = RoundCalibration::default();
        for slot in 0..8 {
            let confidence = [draw.probability(); 7];
            pricing.observe(
                &mut calibration,
                slot,
                17,
                &AcceptanceProfile::default(),
                Feedback {
                    confidence: &confidence,
                    survival: None,
                    observed: 7,
                    accepted: draw.below(8),
                    generated_before: round * 2,
                },
            );
        }
        pricing.finish(calibration);
    }
    let mut state = 0xcbf2_9ce4_8422_2325u64;
    let mut decisions = 0usize;
    for case in 0..8192 {
        let n = 1 + draw.below(64);
        let curve = |draw: &mut Draw| {
            std::array::from_fn::<_, 7, _>(|_| match draw.below(13) {
                0 => f64::NAN,
                1 => -1.,
                2 => 1.,
                3 => 0.,
                _ => draw.below(65537) as f64 / 65537.,
            })
        };
        let profiles: Vec<_> = (0..n)
            .map(|_| (curve(&mut draw), curve(&mut draw)))
            .collect();
        let lanes: Vec<_> = profiles
            .iter()
            .enumerate()
            .map(|(i, (f, s))| WaveLane {
                ceiling: 1 + draw.below(10),
                forecast: f,
                survival: s,
                skipped: draw.below(8) as u32,
                width_one: i == 0 && case % 53 == 0,
                speculable: i != 0 || case % 47 != 0,
            })
            .collect();
        let mut shapes: Vec<_> = (0..12)
            .map(|_| {
                let batch = match draw.below(4) {
                    0 => n.saturating_sub(1),
                    1 => n + 1,
                    _ => n,
                };
                let samples = draw.below(12);
                let packed = batch + draw.below(n * 7 + 1);
                // `9` exercised the legacy `> MAX_SHAPE_WIDTH` rejection;
                // preserve the exact PRNG draw order and map it past `128`.
                let width = {
                    let w = 1 + draw.below(9);
                    if w == 9 {
                        ember_core::mtp::MAX_RECORD_TOKENS + 1
                    } else {
                        w
                    }
                };
                WaveShape {
                    batch,
                    packed,
                    width,
                    drafts: width - 1,
                    device_prefix: draw.below(2) == 0,
                    measured_us: (samples >= 3 || case % 3 == 0)
                        .then(|| 1 + draw.below(20_000) as u64),
                    samples,
                    seeded_from: None,
                }
            })
            .collect();
        if case % 7 == 0 {
            shapes.push(shapes[0]);
        }
        let mut dense = vec![None; n + 1];
        dense[n] = (case % 4 != 0).then(|| draw.below(25_000) as u64);
        let input = WaveInput {
            lanes: &lanes,
            shapes: &shapes,
            dense_us: &dense,
            pricing: (case % 2 == 0).then_some(&pricing),
            allow_dense_complement: true,
            alpha: [0., 0.6, 1., 2.][case % 4],
            output_token_value: 64.,
            decode_age_price: 0.1,
            force_after: 8,
        };
        let budget = if case % 2 == 0 {
            0
        } else {
            draw.below(n * 8 + 1)
        };
        fold_plan(&mut state, choose(&input, budget).as_ref());
        decisions += 1;
    }
    assert_eq!(decisions, 8192);
    assert_eq!(
        state, LEGACY_FINGERPRINT,
        "the production full-wave selector diverged from the legacy build"
    );
}
