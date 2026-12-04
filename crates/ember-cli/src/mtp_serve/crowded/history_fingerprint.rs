//! Differential receipt for the adaptive calibration that snapshots alone cannot test.
use super::{Feedback, Pricing, RoundCalibration};
use crate::mtp_serve::AcceptanceProfile;
use sha2::{Digest, Sha256};

const D: usize = 7;

#[test]
fn scored_histories_preserve_curve_and_surplus_bits() {
    let mut seed = 0x7324_8ab1_u32;
    let mut draw = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let mut p = Pricing::default();
    let mut hash = Sha256::new();
    for round_index in 0..512 {
        let mut round = RoundCalibration::default();
        for slot in 0..4 {
            let depth = (draw() as usize) % (D + 1);
            let generation = (round_index / (9 + slot as u32)) as i64;
            let mut probabilities =
                || std::array::from_fn::<_, D, _>(|_| (draw() % 1025) as f32 / 1024.0);
            let confidence = probabilities();
            let prior = probabilities();
            let survival = probabilities();
            let host = AcceptanceProfile::from_prior_at(&prior, 0);
            let observed = draw() as usize % (depth + 1);
            let accepted = draw() as usize % (observed + 1);
            p.observe(
                &mut round,
                slot,
                generation,
                &host,
                Feedback {
                    confidence: &confidence[..depth],
                    survival: (draw() & 1 == 0).then_some(&survival[..observed]),
                    observed,
                    accepted,
                    generated_before: round_index * 17,
                },
            );
            for value in p.correct(slot, generation, D, None, |d| f64::from(prior[d])) {
                hash.update(value.to_bits().to_le_bytes());
            }
        }
        p.finish(round);
        let lanes = 2 + draw() as usize % 31;
        for depth in 1..=D {
            let budget = 1 + draw() as usize % (lanes * depth);
            let alpha = f64::from(draw() % 2049) / 1024.0;
            hash.update(
                p.factor(depth, lanes, budget, alpha)
                    .to_bits()
                    .to_le_bytes(),
            );
        }
    }
    // Computed by the original pricing implementation at df24fb67c353,
    // before installing the independent estimator and surplus calculation.
    assert_eq!(
        format!("{:x}", hash.finalize()),
        "a355faafc69be095ac305bfb80a7df3fe0721fb0abfcaac85dc6ceee94e460af"
    );
}
