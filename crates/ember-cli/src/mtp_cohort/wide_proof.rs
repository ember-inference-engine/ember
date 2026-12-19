//! CPU planner proofs for the package-gated wide family: full extracted Wave-6
//! catalogue in `fixtures/mtp-catalogue-72a332e7.txt` (names only, not a
//! verified deployment; `docs/622` §10). Scenarios: c45205 C32 (2.58 tok/lane,
//! 33,490 vs 18,140 µs) and c37670 C16 (1.43593 tok/lane, 35,134/18,803 µs;
//! 40.8701 vs 53.1833 tok/lane/s). Only measured rungs get a scenario wall; no
//! B<32 per-rung timings; production `plan_wide_round` prices.
use super::round::{plan_wide_round, GroupKind, WaveInput, WaveLane, WaveShape};
use super::{DEFAULT_COHORT_MASK_LIMIT, MAX_COHORT_SKIP_ROUNDS};
use crate::mtp_serve::{
    packed_device_catalog, seeded_dense_fallback, SpecSampler, VerificationPolicy,
    DECODE_AGE_PRICE, OUTPUT_TOKEN_VALUE,
};
use crate::serve::{cohort_plan_min_lanes, WIDE_COHORT_PLAN_MIN_LANES};
use ember_core::mtp::{is_speculative_name, SpecGraph};

const CATALOGUE: &str = include_str!("../../../../fixtures/mtp-catalogue-72a332e7.txt");
const C32_PACKED_US: u64 = 33_490;
const C32_DENSE_US: u64 = 18_140;
const C16_PACKED_US: u64 = 35_134;
const C16_DENSE_US: u64 = 18_803;
const C16_TOKENS_PER_LANE: f64 = 1.43593;
// 1 + 1.58 = 2.58 tokens/lane; 1 + 0.43593 = the c37670 yield.
const NATIVE_CURVE: [f64; 7] = [0.756, 0.55, 0.274, 0.0, 0.0, 0.0, 0.0];
const C37670_CURVE: [f64; 7] = [0.30, 0.10, 0.03593, 0.0, 0.0, 0.0, 0.0];
/// The nine captured B32 verification rungs, manifest order.
const B32_RUNGS: [&str; 9] = [
    "packed-speculative32x8-drafts7-tokens128",
    "packed-speculative32x8-drafts7-tokens108",
    "packed-speculative32x8-drafts7-tokens91",
    "packed-speculative32x8-drafts7-tokens77",
    "packed-speculative32x8-drafts7-tokens65",
    "packed-speculative32x8-drafts7-tokens55",
    "packed-speculative32x8-drafts7-tokens46",
    "packed-speculative32x8-drafts7-tokens39",
    "packed-speculative32x8-drafts7-tokens33",
];

/// Every B32 rung measured at a losing wall; callers override the rungs a
/// scenario prices.
fn b32_walls() -> Vec<(&'static str, u64)> {
    B32_RUNGS.iter().map(|&name| (name, 60_000)).collect()
}

fn graph(name: &str) -> SpecGraph {
    SpecGraph::from_name(name).unwrap_or_else(|| panic!("{name:?} is a signed catalogue name"))
}

fn names() -> Vec<&'static str> {
    CATALOGUE
        .lines()
        .filter(|line| !line.starts_with('#') && is_speculative_name(line))
        .collect()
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

/// Isolate one selector call; catalogue parsing and forecast construction are
/// outside the timer. The rung walls and per-lane curves here are synthetic.
#[test]
#[ignore = "CPU timing fixture"]
fn full_wave_selection_cost() {
    use std::{hint::black_box, time::Instant};

    let names = names();
    let walls: Vec<_> = names
        .iter()
        .map(|&name| (name, 4_000 + graph(name).packed as u64 * 50))
        .collect();
    let shapes = wide_shapes(&names, &walls);
    for live in [4, 8, 16, 32] {
        let curves: Vec<[f64; 7]> = (0..live)
            .map(|i| {
                let p = 0.55 + (i % 13) as f64 * 0.03;
                std::array::from_fn(|depth| p.powi(depth as i32 + 1))
            })
            .collect();
        let lanes: Vec<_> = curves
            .iter()
            .map(|curve| WaveLane {
                ceiling: 8,
                forecast: curve,
                survival: curve,
                skipped: 0,
                width_one: false,
                speculable: true,
            })
            .collect();
        let mut dense = vec![None; live + 1];
        dense[live] = Some(10_000);
        for alpha in [1.0, f64::from(0.6_f32)] {
            let input = WaveInput {
                pricing: None,
                lanes: &lanes,
                shapes: &shapes,
                dense_us: &dense,
                allow_dense_complement: true,
                alpha,
                output_token_value: OUTPUT_TOKEN_VALUE,
                decode_age_price: DECODE_AGE_PRICE,
                force_after: MAX_COHORT_SKIP_ROUNDS,
            };
            let select = || plan_wide_round(black_box(&input), 128).unwrap();
            for _ in 0..64 {
                black_box(select());
            }
            let start = Instant::now();
            for _ in 0..2048 {
                black_box(select());
            }
            let ns = start.elapsed().as_nanos() / 2048;
            let plan = select();
            eprintln!("live={live} alpha={alpha:.1} ns={ns} plan={plan:?}");
        }
    }
}

fn picked<'a>(plan: &super::round::WavePlan, names: &'a [&str]) -> &'a str {
    names[plan.groups[0].shape.expect("a packed shape")]
}

/// Cold full catalogue: the wide family picks one tightest-batch covering
/// rung, never several launches or more than the 128 captured physical rows.
#[test]
fn c32_cold_full_catalogue_stays_inside_the_128_row_budget() {
    let names = names();
    let cold = wide_plan(32, &names, &NATIVE_CURVE, C32_DENSE_US, &[], 128);
    assert_eq!(cold.groups.len(), 1);
    assert_eq!(cold.groups[0].kind, GroupKind::Packed);
    let rung = picked(&cold, &names);
    assert_eq!(rung, "packed-speculative32x8-drafts7-tokens128");
    assert_eq!((graph(rung).batch, graph(rung).packed), (32, 128));
    assert_eq!(cold.groups[0].mask.count_ones(), 32);
    assert!(cold.groups[0]
        .lengths
        .iter()
        .all(|&rows| (1..=8).contains(&rows)));
    assert!(
        cold.exploration && cold.serial_us.is_none(),
        "cold: one exploration rung, no invented median"
    );

    // Once the family is learned, c45205's pooled B32 wall prices the rung
    // against dense. Every non-picked B32 rung carries a losing wall, so the
    // full catalogue is priced, not a narrowed one.
    let mut walls = b32_walls();
    walls[0].1 = C32_PACKED_US;
    let priced = wide_plan(32, &names, &NATIVE_CURVE, C32_DENSE_US, &walls, 128);
    assert_eq!(picked(&priced, &names), B32_RUNGS[0]);
    assert_eq!(priced.serial_us, Some(C32_PACKED_US));
    assert!((priced.rate / 32.0 - 77.037_921_767_691_86).abs() < 1e-9);

    // Two faster full-batch rungs: P91 yields fewer tokens but its faster wall
    // prices better than P128, and both beat dense. The selected rung must be
    // P91, not the higher-yield P128.
    let mut walls = b32_walls();
    walls[0].1 = C32_PACKED_US;
    walls[2].1 = 28_000;
    let rate_order = wide_plan(32, &names, &NATIVE_CURVE, C32_DENSE_US, &walls, 128);
    assert_eq!(picked(&rate_order, &names), B32_RUNGS[2]);
    assert_eq!(rate_order.serial_us, Some(28_000));
    assert!((rate_order.rate / 32.0 - 79.287_946_428_571_43).abs() < 1e-9);
    assert!(
        priced.rate.min(rate_order.rate) / 32.0 > 1e6 / C32_DENSE_US as f64,
        "both selected packed rates must beat dense decode32"
    );
}

/// A fresh wall on one rung must not end discovery: every other legal rung at
/// the covering batch is still cold, so the next boundary probes the
/// least-sampled rung. The probe is a full-wave packed launch, never the dense
/// fallback, so it cannot demote the wave before the family is priced.
#[test]
fn one_measured_rung_does_not_end_cold_rung_discovery() {
    let names = names();
    let plan = wide_plan(
        32,
        &names,
        &NATIVE_CURVE,
        C32_DENSE_US,
        &[("packed-speculative32x8-drafts7-tokens128", C32_PACKED_US)],
        128,
    );
    let rung = picked(&plan, &names);
    assert_eq!(plan.groups[0].kind, GroupKind::Packed);
    assert_eq!(graph(rung).batch, 32);
    assert_ne!(rung, "packed-speculative32x8-drafts7-tokens128");
    assert!(
        plan.exploration && plan.serial_us.is_none(),
        "a cold covering rung is a discovery round, not a priced winner or dense"
    );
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

/// After every covering rung is measured, the best measured rate takes the
/// family: a faster smaller-P rung beats the higher-yield P128, and a family
/// whose every measured rung loses to dense runs dense.
#[test]
fn a_learned_family_prices_every_measured_rung_against_dense() {
    let names = names();
    let mut measured = b32_walls();
    measured[2].1 = 28_000;
    measured[0].1 = C32_PACKED_US;
    let plan = wide_plan(32, &names, &NATIVE_CURVE, C32_DENSE_US, &measured, 128);
    assert!(!plan.exploration);
    assert_eq!(picked(&plan, &names), B32_RUNGS[2]);
    assert_eq!(plan.serial_us, Some(28_000));

    let slow = b32_walls();
    let losing = wide_plan(32, &names, &NATIVE_CURVE, C32_DENSE_US, &slow, 128);
    assert!(losing.dense);
    assert_eq!(losing.serial_us, Some(C32_DENSE_US));
    assert_eq!(
        (losing.groups.len(), losing.groups[0].kind),
        (1, GroupKind::Dense)
    );
}

/// c37670's true C16 and its per-lane costs transferred to C32 (labeled
/// counterfactual: its B16 packed wall/yield, the Wave-6 dense walls). The
/// cold family picks one covering rung; a measured family containing only that
/// rung prices both cases dense.
#[test]
fn c37670_c16_and_the_c32_transfer_stay_on_the_dense_graph() {
    let names = names();
    for (live, dense_us, dense_lane_rate, decode) in [
        (16, C16_DENSE_US, 53.183_002_712_333_135, "decode16"),
        (32, C32_DENSE_US, 55.126_791_620_727_67, "decode32"),
    ] {
        let cold = wide_plan(live, &names, &C37670_CURVE, dense_us, &[], 128);
        let rung = picked(&cold, &names).to_string();
        assert_eq!(graph(rung.as_str()).batch, live);
        // Price the full covering family: the explored rung carries c37670's
        // wall and every other covering rung a losing one. The point is the
        // packed-vs-dense comparison, not further discovery.
        let batch = graph(rung.as_str()).batch;
        let mut walls: Vec<(&str, u64)> = names
            .iter()
            .filter(|name| graph(name).batch == batch)
            .map(|&name| (name, 200_000))
            .collect();
        for wall in &mut walls {
            if wall.0 == rung.as_str() {
                wall.1 = C16_PACKED_US;
            }
        }
        let plan = wide_plan(live, &names, &C37670_CURVE, dense_us, &walls, 128);
        assert!(plan.dense && plan.serial_us == Some(dense_us));
        assert_eq!(
            (plan.groups.len(), plan.groups[0].kind),
            (1, GroupKind::Dense)
        );
        assert!((plan.rate / live as f64 - dense_lane_rate).abs() < 1e-9);
        let packed = live as f64 * C16_TOKENS_PER_LANE * 1e6 / C16_PACKED_US as f64;
        assert!(plan.rate > packed);
        assert!(CATALOGUE.lines().any(|line| line == decode));
    }
}

/// The package gate requires both the verified ladder and verifier.
#[test]
fn default_cap_is_package_bound() {
    let real = packed_device_catalog(&names());
    let policy = VerificationPolicy {
        draft_tokens: 7,
        adaptive: true,
        max_verification_tokens: 128,
        alpha: 0.6,
    };
    let narrow = seeded_dense_fallback(&policy, Some(&real))
        .0
        .cohort_mask_limit;
    assert_eq!(narrow, DEFAULT_COHORT_MASK_LIMIT);
    let real = real.with_sampler(SpecSampler::VocabularyUnfiltered);
    let wide = seeded_dense_fallback(&policy, Some(&real))
        .0
        .cohort_mask_limit;
    assert_eq!(wide, 32);
    assert_eq!(cohort_plan_min_lanes(narrow, false), 8);
    assert_eq!(
        cohort_plan_min_lanes(wide, true),
        WIDE_COHORT_PLAN_MIN_LANES
    );
}

/// Upstream `packed_speculative_shapes(32, 8, 128, 64)` at hyperflare-inference
/// `74618652` (#555 batch ladder 1/2/4/6/8/12/16/24/32): the same 64-graph
/// budget as the registered inventories, spread over nine batches, so B8/16/32
/// keep fewer rungs (a subset of the c46188 ones).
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

/// The #555 export's speculative operations: one width-one continuation and
/// the packed W8/D7 rungs per batch.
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

/// The wide rank-0 operation names in the verified `92cba9e4` envelope
/// (sha256 8f36cd41…). B32 crosses P128 without capturing that exact rung.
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

/// Resolve the actual rank-0 inventories (builder #998 c50037) with their
/// observed verifier (c49923), plus the #555 ladder the next export carries
/// when re-locked to upstream main.
#[test]
fn registered_inventory_defaults() {
    let hf555 = hf555_ops();
    assert_eq!(hf555.len(), 64 + 9);
    for case in [
        "auto",
        "missing-wide",
        "gap",
        "missing-c4",
        "gathered",
        "host",
    ] {
        for package in ["official", "candidate", "hf555"] {
            let mut ops: Vec<&str> = if package == "hf555" {
                hf555.iter().map(String::as_str).collect()
            } else {
                include_str!("../../../../fixtures/mtp-wide-registered.tsv")
                    .lines()
                    .filter_map(|line| line.split_once('\t'))
                    .filter_map(|(label, op)| (label == package).then_some(op))
                    .collect()
            };
            if package != "hf555" {
                assert_eq!(ops.len(), 70);
            }
            match case {
                "missing-wide" => {
                    ops.retain(|&op| op != "packed-speculative16x8-drafts7-tokens128");
                }
                "missing-c4" => ops.retain(|&op| op != "packed-speculative4x8-drafts7-tokens8"),
                "gap" => ops.retain(|&op| {
                    op != "packed-speculative32x8-drafts7-tokens55"
                        && op != "packed-speculative32x8-drafts7-tokens65"
                }),
                _ => {}
            }
            let catalog = packed_device_catalog(&ops)
                .with_sampler(if case == "gathered" {
                    SpecSampler::GatheredLogits
                } else {
                    SpecSampler::VocabularyUnfiltered
                })
                .with_host_staged_engram(case == "host");
            let policy = VerificationPolicy {
                draft_tokens: 7,
                adaptive: true,
                max_verification_tokens: 128,
                alpha: 0.6,
            };
            let (costs, reason) = seeded_dense_fallback(&policy, Some(&catalog));
            let (cap, c4) = match case {
                "auto" => (32, true),
                "missing-wide" | "gap" => (4, true),
                "missing-c4" => (32, false),
                "host" | "gathered" => (4, false),
                _ => unreachable!(),
            };
            assert_eq!(
                (costs.cohort_mask_limit, costs.c4_policy),
                (cap, c4),
                "{package} {case}: {reason}"
            );
            assert_eq!(costs.wide_cohort, cap > 4);
            if case == "missing-wide" {
                assert_eq!(reason.to_string(), "missing: B16/W8/P128");
            }
            if case == "gap" {
                assert!(
                    reason.to_string().starts_with("gap: B32/W8/P46.."),
                    "{package}: {reason}"
                );
            }
            eprintln!(
                "{package} {case}: wide cohort cap {cap} ({reason}); four-request policy {c4}"
            );
        }
    }
}
