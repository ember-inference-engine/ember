use super::round::{plan_wide_round, WaveInput, WaveLane, WaveShape};
use super::MAX_COHORT_SKIP_ROUNDS;
use crate::mtp_serve::{
    packed_device_catalog, seeded_dense_fallback, SpecSampler, VerificationPolicy,
    DECODE_AGE_PRICE, OUTPUT_TOKEN_VALUE,
};
use ember_core::mtp::SpecGraph;

const C32_PACKED_US: u64 = 33_490;
const C32_DENSE_US: u64 = 18_140;
const NATIVE_CURVE: [f64; 7] = [0.756, 0.55, 0.274, 0.0, 0.0, 0.0, 0.0];
fn graph(name: &str) -> SpecGraph {
    SpecGraph::from_name(name).unwrap_or_else(|| panic!("{name:?} is a signed catalogue name"))
}

/// One cold shape per signed name, with a scenario wall only where named.
fn wide_shapes(names: &[&str], measured: &[(&str, u64)]) -> Vec<WaveShape> {
    names
        .iter()
        .map(|name| {
            let graph = graph(name);
            let measured_us = measured
                .iter()
                .find_map(|&(candidate, micros)| (candidate == *name).then_some(micros));
            WaveShape {
                batch: graph.batch,
                width: graph.width,
                packed: graph.packed,
                drafts: graph.drafts,
                device_prefix: graph.width > 1,
                measured_us,
                samples: measured_us.map_or(0, |_| crate::mtp_serve::ROUND_COST_MIN_SAMPLES),
                seeded_from: None,
            }
        })
        .collect()
}

fn wide_plan(
    live: usize,
    names: &[&str],
    curve: &[f64; 7],
    dense_us: u64,
    measured: &[(&str, u64)],
    budget: usize,
) -> super::round::WavePlan {
    let shapes = wide_shapes(names, measured);
    let lanes: Vec<WaveLane<'_>> = (0..live)
        .map(|_| WaveLane {
            ceiling: 8,
            forecast: curve,
            survival: curve,
            skipped: 0,
            width_one: false,
            speculable: true,
        })
        .collect();
    let mut dense = vec![None; live + 1];
    dense[live] = Some(dense_us);
    plan_wide_round(
        &WaveInput {
            pricing: None,
            lanes: &lanes,
            shapes: &shapes,
            dense_us: &dense,
            allow_dense_complement: true,
            alpha: 0.6,
            output_token_value: OUTPUT_TOKEN_VALUE,
            decode_age_price: DECODE_AGE_PRICE,
            force_after: MAX_COHORT_SKIP_ROUNDS,
        },
        budget,
    )
    .expect("a complete wide plan")
}

/// The least-sampled cold rung is the probe, even when a wider-yield sibling
/// has more fresh samples. This is the rotation that learns every rung instead
/// of staying on the first measured one.
#[test]
fn discovery_rotates_to_the_least_sampled_cold_rung() {
    let shapes = [
        WaveShape {
            batch: 32,
            width: 8,
            packed: 128,
            drafts: 7,
            device_prefix: true,
            measured_us: Some(C32_PACKED_US),
            samples: crate::mtp_serve::ROUND_COST_MIN_SAMPLES,
            seeded_from: None,
        },
        WaveShape {
            batch: 32,
            width: 8,
            packed: 108,
            drafts: 7,
            device_prefix: true,
            measured_us: None,
            samples: 2,
            seeded_from: None,
        },
        WaveShape {
            batch: 32,
            width: 8,
            packed: 91,
            drafts: 7,
            device_prefix: true,
            measured_us: None,
            samples: 0,
            seeded_from: None,
        },
    ];
    let lanes: Vec<WaveLane<'_>> = (0..32)
        .map(|_| WaveLane {
            ceiling: 8,
            forecast: &NATIVE_CURVE,
            survival: &NATIVE_CURVE,
            skipped: 0,
            width_one: false,
            speculable: true,
        })
        .collect();
    let mut dense = vec![None; 33];
    dense[32] = Some(C32_DENSE_US);
    let plan = plan_wide_round(
        &WaveInput {
            pricing: None,
            lanes: &lanes,
            shapes: &shapes,
            dense_us: &dense,
            allow_dense_complement: true,
            alpha: 0.6,
            output_token_value: OUTPUT_TOKEN_VALUE,
            decode_age_price: DECODE_AGE_PRICE,
            force_after: MAX_COHORT_SKIP_ROUNDS,
        },
        128,
    )
    .expect("a discovery plan");
    assert_eq!(plan.groups[0].shape, Some(2));
    assert!(plan.exploration);
}

const HF555_RUNGS: [(usize, &[usize]); 9] = [
    (1, &[2, 3, 4, 6, 8]),
    (2, &[3, 4, 5, 7, 11, 16]),
    (4, &[5, 6, 8, 10, 13, 20, 25, 32]),
    (6, &[7, 11, 14, 18, 23, 29, 37, 48]),
    (8, &[9, 12, 15, 19, 24, 31, 39, 50, 64]),
    (12, &[13, 17, 21, 27, 35, 45, 58, 75, 96]),
    (16, &[17, 22, 28, 36, 47, 61, 78, 100, 128]),
    (24, &[25, 38, 57, 85, 128]),
    (32, &[33, 46, 65, 91, 128]),
];

fn hf555_ops() -> Vec<String> {
    HF555_RUNGS
        .iter()
        .flat_map(|&(batch, rungs)| {
            std::iter::once(format!("speculative{batch}x1")).chain(
                rungs
                    .iter()
                    .map(move |p| format!("packed-speculative{batch}x8-drafts7-tokens{p}")),
            )
        })
        .collect()
}

#[test]
fn packed_256_catalog_qualifies_and_prices_the_full_64_lane_mask() {
    let mut ops = hf555_ops();
    ops.retain(|op| !op.starts_with("packed-speculative32x"));
    ops.push("speculative64x1".into());
    for (batch, rungs) in [
        (32, &[33, 43, 55, 71, 92, 119, 153, 198, 256][..]),
        (64, &[65, 92, 129, 182, 256][..]),
    ] {
        ops.extend(
            rungs
                .iter()
                .map(|p| format!("packed-speculative{batch}x8-drafts7-tokens{p}")),
        );
    }
    let mut names: Vec<_> = ops.iter().map(String::as_str).collect();
    let catalog = packed_device_catalog(&names).with_sampler(SpecSampler::VocabularyUnfiltered);
    let policy = VerificationPolicy::for_catalog(&catalog);
    assert_eq!(policy.max_verification_tokens, 256);
    let (costs, _) = seeded_dense_fallback(&policy, Some(&catalog));
    assert_eq!(costs.cohort_mask_limit, 64);
    let plan = wide_plan(
        64,
        &names,
        &NATIVE_CURVE,
        C32_DENSE_US,
        &[],
        policy.max_verification_tokens,
    );
    let group = &plan.groups[0];
    assert_eq!(group.mask, u64::MAX);
    assert_eq!(
        names[group.shape.unwrap()],
        "packed-speculative64x8-drafts7-tokens256"
    );

    // A broken B64 ladder does not take the qualified B16/B32 path with it.
    names.retain(|&name| name != "speculative64x1");
    let incomplete = packed_device_catalog(&names).with_sampler(SpecSampler::VocabularyUnfiltered);
    assert_eq!(
        seeded_dense_fallback(&policy, Some(&incomplete))
            .0
            .cohort_mask_limit,
        32
    );
}
