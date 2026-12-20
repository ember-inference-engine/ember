//! CPU tests for the unmeasured-rung seed prices and the bounded probe share.
//!
//! These are synthetic catalogues: the #542 shape list, today's official
//! `1a828e72` rung names as the measured set, and plausible walls. They are
//! unit tests of [`super::wave_shapes`] and [`super::seed_unmeasured`] driving
//! the real planners; no test claims a device receipt.

use std::time::{Duration, Instant};

use ember_core::mtp::SpecGraph;

use super::*;
use crate::mtp_cohort::round::{
    plan_c4_round, plan_round, plan_wide_round, GroupKind, WaveInput, WaveLane, WavePlan,
    MAX_DEPTHS,
};
use crate::mtp_cohort::{LaneMask, MAX_COHORT_SKIP_ROUNDS};
use crate::mtp_serve::{
    RoundCosts, RoundKind, VerificationPolicy, DECODE_AGE_PRICE, OUTPUT_TOKEN_VALUE,
    ROUND_COST_MIN_SAMPLES, ROUND_COST_PROBE_PERIOD,
};

/// #542's packed catalogue: `(batch, tokens{P})`.
const PACKED_542: &[(usize, &[usize])] = &[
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

/// Today's official `1a828e72` packed rungs, the measured set in the tests.
const PACKED_TODAY: &[(usize, &[usize])] = &[
    (1, &[2, 3, 4, 5, 6, 7, 8]),
    (2, &[3, 4, 5, 6, 7, 8, 9, 11, 13, 16]),
    (4, &[5, 6, 7, 8, 10, 11, 13, 16, 20, 25, 28, 32]),
    (8, &[9, 10, 12, 15, 19, 24, 27, 31, 39, 44, 50, 64]),
    (
        16,
        &[17, 19, 22, 28, 32, 36, 41, 47, 54, 61, 78, 88, 100, 128],
    ),
    (32, &[33, 39, 46, 55, 65, 77, 91, 108, 128]),
];

/// #542 declares a width-one continuation for every capacity.
const WIDTH_ONE_542: &[usize] = &[1, 2, 4, 6, 8, 12, 16, 24, 32];
/// Today's continuation ladder is the power-of-two capacities.
const WIDTH_ONE_TODAY: &[usize] = &[1, 2, 4, 8, 16, 32];

fn packed_name(batch: usize, packed: usize) -> String {
    format!("packed-speculative{batch}x8-drafts7-tokens{packed}")
}

fn width_one_name(batch: usize) -> String {
    format!("speculative{batch}x1")
}

fn catalogue(packed: &[(usize, &[usize])], width_one: &[usize]) -> Vec<String> {
    let mut names = Vec::new();
    for &(batch, rungs) in packed {
        if width_one.contains(&batch) {
            names.push(width_one_name(batch));
        }
        names.extend(rungs.iter().map(|&p| packed_name(batch, p)));
    }
    names
}

fn names_542() -> Vec<String> {
    catalogue(PACKED_542, WIDTH_ONE_542)
}

fn names_today() -> Vec<String> {
    catalogue(PACKED_TODAY, WIDTH_ONE_TODAY)
}

fn graph(name: &str) -> SpecGraph {
    SpecGraph::from_name(name).unwrap_or_else(|| panic!("{name:?} is a catalogue name"))
}

/// A plausible whole-round wall: draft-bearing rungs pay per packed row, a
/// width-one continuation pays per pending row.
fn wall(graph: &SpecGraph) -> u64 {
    if graph.width == 1 {
        1_000 + 400 * graph.batch as u64
    } else {
        2_000 + 80 * graph.packed as u64
    }
}

fn dense_wall(lanes: usize) -> u64 {
    1_000 + 140 * lanes as u64
}

fn policy() -> VerificationPolicy {
    VerificationPolicy {
        draft_tokens: 7,
        adaptive: true,
        max_verification_tokens: 0,
        alpha: 1.0,
    }
}

/// A warm table: every name in `names` has exactly the three probes that make
/// it measured, at its plausible wall.
fn warm(names: &[String]) -> (RoundCosts, Instant) {
    let now = Instant::now();
    let mut costs = RoundCosts::new();
    for name in names {
        let micros = wall(&graph(name));
        for _ in 0..ROUND_COST_MIN_SAMPLES {
            costs.observe_at(now, name, micros, 4, RoundKind::Steady);
        }
    }
    (costs, now)
}

fn build_shapes(names: &[String], costs: &RoundCosts, now: Instant, probe: bool) -> Vec<WaveShape> {
    let graphs: Vec<SpecGraph> = names.iter().map(|name| graph(name)).collect();
    wave_shapes(
        names
            .iter()
            .zip(&graphs)
            .map(|(name, graph)| (name.as_str(), graph, graph.width > 1)),
        false,
        &policy(),
        0,
        costs,
        now,
        probe,
    )
}

/// Cumulative survival, depth 0 first: `curve[d] = p^(d + 1)`.
fn curve(probability: f64, depth: usize) -> Vec<f64> {
    (0..depth)
        .map(|position| probability.powi(position as i32 + 1))
        .collect()
}

fn wave_lanes<'a>(curve: &'a [f64], live: usize, ceiling: usize) -> Vec<WaveLane<'a>> {
    (0..live)
        .map(|_| WaveLane {
            ceiling,
            forecast: curve,
            survival: curve,
            skipped: 0,
            width_one: false,
            speculable: true,
        })
        .collect()
}

fn wave_input<'a, 'curve>(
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
        output_token_value: OUTPUT_TOKEN_VALUE,
        decode_age_price: DECODE_AGE_PRICE,
        force_after: MAX_COHORT_SKIP_ROUNDS,
    }
}

fn index_of(names: &[String], name: &str) -> usize {
    names
        .iter()
        .position(|candidate| candidate == name)
        .unwrap_or_else(|| panic!("{name:?} is in the catalogue"))
}

fn assert_seed(shapes: &[WaveShape], names: &[String], cold: &str, from: &str) {
    let shape = &shapes[index_of(names, cold)];
    assert_eq!(
        shape.seeded_from,
        Some(index_of(names, from)),
        "{cold} must seed from {from}"
    );
    assert_eq!(
        shape.measured_us,
        shapes[index_of(names, from)].measured_us,
        "{cold} carries the neighbour's wall"
    );
}

#[derive(Clone, Copy, Debug)]
struct RoundRecord {
    /// The decision's probe flag, from the same clock the boot reads.
    probe: bool,
    /// The selected packed rung had no wall of its own at plan time.
    explored: bool,
    picked: Option<usize>,
}

/// One C6/C12 wide boundary per round, over the real `RoundCosts` and the real
/// `wave_shapes`. Each committed packed round is recorded at its wall, exactly
/// as `Serving::record_serial_spec_round` records a group.
fn wide_rounds(live: usize, rounds: usize) -> (Vec<String>, Vec<RoundRecord>) {
    let names = names_542();
    let graphs: Vec<SpecGraph> = names.iter().map(|name| graph(name)).collect();
    let today = names_today();
    let (mut costs, now) = warm(&today);
    let curve = curve(0.9, MAX_DEPTHS);
    let lanes = wave_lanes(&curve, live, 8);
    let mut dense = vec![None; live + 1];
    dense[live] = Some(dense_wall(live));
    let policy = policy();
    let mut clock = now;
    let mut records = Vec::new();
    for _ in 0..rounds {
        let probe = costs.rounds != 0 && costs.rounds.is_multiple_of(ROUND_COST_PROBE_PERIOD);
        let shapes = wave_shapes(
            names
                .iter()
                .zip(&graphs)
                .map(|(name, graph)| (name.as_str(), graph, graph.width > 1)),
            false,
            &policy,
            0,
            &costs,
            clock,
            probe,
        );
        let input = wave_input(&lanes, &shapes, &dense);
        let plan = plan_wide_round(&input, 0).expect("the catalogue covers the wave");
        let picked = plan
            .groups
            .iter()
            .find(|group| group.kind == GroupKind::Packed)
            .and_then(|group| group.shape);
        let explored = picked.is_some_and(|index| shapes[index].measured_us.is_none());
        if let Some(index) = picked {
            costs.observe_at(
                clock,
                &names[index],
                wall(&graphs[index]),
                4,
                RoundKind::Steady,
            );
        }
        records.push(RoundRecord {
            probe,
            explored,
            picked,
        });
        clock += Duration::from_millis(10);
    }
    (names, records)
}

/// One C4 complete-partition boundary per round; a packed round records its
/// graph and its wall.
fn cohort_rounds(live: usize, rounds: usize) -> Vec<RoundRecord> {
    let names = names_542();
    let graphs: Vec<SpecGraph> = names.iter().map(|name| graph(name)).collect();
    let today = names_today();
    let (mut costs, now) = warm(&today);
    let curve = curve(0.9, MAX_DEPTHS);
    let lanes = wave_lanes(&curve, live, 8);
    let mut dense = vec![None; live + 1];
    dense[live] = Some(dense_wall(live));
    let policy = policy();
    let mut clock = now;
    let mut records = Vec::new();
    for _ in 0..rounds {
        let probe = costs.rounds != 0 && costs.rounds.is_multiple_of(ROUND_COST_PROBE_PERIOD);
        let shapes = wave_shapes(
            names
                .iter()
                .zip(&graphs)
                .map(|(name, graph)| (name.as_str(), graph, graph.width > 1)),
            false,
            &policy,
            0,
            &costs,
            clock,
            probe,
        );
        let input = wave_input(&lanes, &shapes, &dense);
        let plan = plan_round(&input).expect("the catalogue plans a complete partition");
        let picked = plan
            .groups
            .iter()
            .find(|group| group.kind == GroupKind::Packed)
            .and_then(|group| group.shape);
        let explored = plan.exploration;
        if let Some(index) = picked {
            costs.observe_at(
                clock,
                &names[index],
                wall(&graphs[index]),
                4,
                RoundKind::Steady,
            );
        }
        records.push(RoundRecord {
            probe,
            explored,
            picked,
        });
        clock += Duration::from_millis(10);
    }
    records
}

/// A cold batch's rungs are priced from the documented neighbour: the same
/// batch's nearest extent, else the nearest measured batch on either side.
#[test]
fn a_cold_batch_seeds_from_the_documented_neighbour() {
    let names = names_542();
    let today = names_today();
    let (costs, now) = warm(&today);
    let shapes = build_shapes(&names, &costs, now, false);

    // Every rung today's catalogue does not have is priced from a neighbour;
    // no seed is chained and no seed is the rung's own wall.
    for (index, shape) in shapes.iter().enumerate() {
        let name = &names[index];
        if today.contains(name) {
            assert!(shape.measured_us.is_some(), "{name} is warmed");
            assert!(shape.seeded_from.is_none(), "{name} has its own wall");
            continue;
        }
        let from = shape
            .seeded_from
            .unwrap_or_else(|| panic!("{name} has a measured neighbour"));
        assert_eq!(shapes[from].seeded_from, None, "{name} seeds from a seed");
        assert_eq!(
            shapes[from].samples, ROUND_COST_MIN_SAMPLES,
            "{name} seeds from a measured rung"
        );
        assert_eq!(
            shape.measured_us, shapes[from].measured_us,
            "{name} copies the neighbour's median"
        );
    }

    // A measured rung in the cold batch itself wins over a nearer adjacent
    // batch: the same-batch rule comes before the cross-batch rule.
    let mut partial = costs.clone();
    let extra = "packed-speculative6x8-drafts7-tokens23";
    for _ in 0..ROUND_COST_MIN_SAMPLES {
        partial.observe_at(now, extra, wall(&graph(extra)), 4, RoundKind::Steady);
    }
    let partial_shapes = build_shapes(&names, &partial, now, false);
    assert_seed(
        &partial_shapes,
        &names,
        "packed-speculative6x8-drafts7-tokens18",
        extra,
    );

    // Same batch first: an equal extent, then the batch's nearest extent.
    assert_seed(
        &shapes,
        &names,
        "packed-speculative6x8-drafts7-tokens7",
        "packed-speculative4x8-drafts7-tokens8",
    );
    assert_seed(
        &shapes,
        &names,
        "packed-speculative6x8-drafts7-tokens11",
        "packed-speculative8x8-drafts7-tokens12",
    );
    // No B6 extent: each side's nearest extent, then the larger extent
    // (conservative), then the nearer batch.
    assert_seed(
        &shapes,
        &names,
        "packed-speculative6x8-drafts7-tokens14",
        "packed-speculative8x8-drafts7-tokens15",
    );
    assert_seed(
        &shapes,
        &names,
        "packed-speculative6x8-drafts7-tokens18",
        "packed-speculative8x8-drafts7-tokens19",
    );
    assert_seed(
        &shapes,
        &names,
        "packed-speculative6x8-drafts7-tokens48",
        "packed-speculative8x8-drafts7-tokens50",
    );
    // An exact extent at the adjacent batch wins (distance zero).
    assert_seed(
        &shapes,
        &names,
        "packed-speculative12x8-drafts7-tokens13",
        "packed-speculative8x8-drafts7-tokens12",
    );
    assert_seed(
        &shapes,
        &names,
        "packed-speculative12x8-drafts7-tokens96",
        "packed-speculative16x8-drafts7-tokens100",
    );
    // Both sides hold the same extent: the nearer batch, then the lower one.
    assert_seed(
        &shapes,
        &names,
        "packed-speculative24x8-drafts7-tokens128",
        "packed-speculative16x8-drafts7-tokens128",
    );
    assert_seed(
        &shapes,
        &names,
        "packed-speculative24x8-drafts7-tokens38",
        "packed-speculative16x8-drafts7-tokens36",
    );
    // A width-one continuation only seeds from another width-one shape; the
    // two adjacent continuations are equidistant, so the larger capacity wins.
    assert_seed(&shapes, &names, "speculative6x1", "speculative8x1");
    assert_seed(&shapes, &names, "speculative12x1", "speculative16x1");
    assert_seed(&shapes, &names, "speculative24x1", "speculative32x1");
}

/// A probe round removes every seed, so the least-sampled-first rule sees the
/// cold rungs exactly as it did before the seed prices existed.
#[test]
fn a_probe_round_leaves_every_cold_rung_unmeasured() {
    let names = names_542();
    let today = names_today();
    let (costs, now) = warm(&today);
    let shapes = build_shapes(&names, &costs, now, true);
    for (index, shape) in shapes.iter().enumerate() {
        assert!(
            shape.seeded_from.is_none(),
            "{} is not seeded",
            names[index]
        );
        assert_eq!(
            shape.measured_us.is_some(),
            today.contains(&names[index]),
            "{} keeps only its own wall",
            names[index]
        );
    }
}

/// Rule 1's conservative tie: two measured extents at equal distance, take the
/// larger; a nearer extent otherwise.
#[test]
fn same_batch_extent_ties_take_the_larger_extent() {
    let shape = |packed: usize, measured_us: Option<u64>| WaveShape {
        batch: 2,
        width: 8,
        packed,
        drafts: 7,
        device_prefix: true,
        measured_us,
        samples: measured_us.map_or(0, |_| ROUND_COST_MIN_SAMPLES),
        seeded_from: None,
    };
    let mut shapes = [
        shape(10, Some(1_000)),
        shape(16, Some(1_500)),
        shape(13, None),
        shape(12, None),
    ];
    seed_unmeasured(&mut shapes, false);
    assert_eq!(
        shapes[2].seeded_from,
        Some(1),
        "the larger extent breaks the tie"
    );
    assert_eq!(shapes[2].measured_us, Some(1_500));
    assert_eq!(shapes[3].seeded_from, Some(0), "the nearer extent wins");
    assert_eq!(shapes[3].measured_us, Some(1_000));
}

/// At C6 and C12 the covering batch is entirely new on a #542 package. Over
/// 160 consecutive boundaries, exploration of a cold rung happens only on the
/// one-in-sixteen probe rounds — at most ten of them — and a seeded price still
/// wins the remaining rounds.
#[test]
fn seeded_prices_bound_exploration_to_probe_rounds() {
    for live in [6usize, 12] {
        let (names, records) = wide_rounds(live, 160);
        let explored = records.iter().filter(|record| record.explored).count();
        assert!(
            explored <= 10,
            "C{live}: {explored} of 160 wide rounds explored a cold rung"
        );
        for (round, record) in records.iter().enumerate() {
            if record.explored {
                assert!(
                    record.probe,
                    "C{live}: round {round} explored off the probe clock"
                );
            }
        }
        // The path is live, not inert: a seeded rung wins a non-probe round.
        assert!(
            records
                .iter()
                .any(|record| !record.probe && !record.explored && record.picked.is_some()),
            "C{live}: no seeded rung ever wins"
        );
        // Every explored rung belongs to the covering batch: C6 -> B6, C12 -> B12.
        let covering = if live == 6 { 6 } else { 12 };
        for record in records.iter().filter(|record| record.explored) {
            let index = record
                .picked
                .expect("an exploration round runs a packed rung");
            let graph = graph(&names[index]);
            assert_eq!(
                graph.batch, covering,
                "C{live}: explored a rung outside the covering batch"
            );
        }
    }
}

/// The complete-partition planner at four lanes: no cold rung is explored off
/// a probe round once the seeds exist, and the seeds still price a winner.
#[test]
fn the_complete_partition_bounds_exploration_at_c4() {
    let records = cohort_rounds(4, 160);
    let explored = records.iter().filter(|record| record.explored).count();
    assert!(explored <= 10, "{explored} of 160 C4 rounds explored");
    for (round, record) in records.iter().enumerate() {
        if record.explored {
            assert!(
                record.probe,
                "C4: round {round} explored off the probe clock"
            );
        }
    }
    assert!(
        records
            .iter()
            .any(|record| !record.probe && !record.explored && record.picked.is_some()),
        "C4: no seeded or measured rung ever wins"
    );
}

/// The official C4 policy is a capacity choice, not a price choice: the seeded
/// prices never change the rung it selects.
#[test]
fn the_c4_policy_ignores_seeded_prices() {
    let names = names_542();
    let today = names_today();
    let (costs, now) = warm(&today);
    let seeded = build_shapes(&names, &costs, now, false);
    let probe_only = build_shapes(&names, &costs, now, true);
    let curve = curve(0.9, MAX_DEPTHS);
    let lanes = wave_lanes(&curve, 4, 8);
    let mut dense = vec![None; 5];
    dense[4] = Some(dense_wall(4));
    let chosen = |shapes: &[WaveShape]| {
        let plan = plan_c4_round(&wave_input(&lanes, shapes, &dense), 0)
            .expect("the B4/W8/P8 rung is captured");
        plan.groups[0].shape.expect("one packed group")
    };
    let four = index_of(&names, "packed-speculative4x8-drafts7-tokens8");
    assert_eq!(chosen(&seeded), four);
    assert_eq!(chosen(&probe_only), four);
    assert!(seeded[four].seeded_from.is_none());
}

/// A boot with nothing measured seeds nothing and keeps today's plan exactly;
/// every round is still an exploration candidate.
#[test]
fn a_cold_boot_is_unchanged() {
    let names = names_542();
    let graphs: Vec<SpecGraph> = names.iter().map(|name| graph(name)).collect();
    let costs = RoundCosts::new();
    let now = Instant::now();
    let shapes = build_shapes(&names, &costs, now, false);
    assert!(
        shapes
            .iter()
            .all(|shape| shape.measured_us.is_none() && shape.seeded_from.is_none()),
        "a cold table invents no wall"
    );
    let curve = curve(0.9, MAX_DEPTHS);
    let lanes = wave_lanes(&curve, 6, 8);
    let mut dense = vec![None; 7];
    dense[6] = Some(dense_wall(6));
    // The hand-built geometry the old boundary construction produced for the
    // same catalogue: same fields, no price and no seed.
    let raw: Vec<WaveShape> = names
        .iter()
        .zip(&graphs)
        .map(|(_, capture)| WaveShape {
            batch: capture.batch,
            width: capture.width,
            packed: capture.packed,
            drafts: capture.drafts,
            device_prefix: capture.width > 1,
            measured_us: None,
            samples: 0,
            seeded_from: None,
        })
        .collect();
    let signature = |plan: &WavePlan| -> Vec<(GroupKind, Option<usize>, LaneMask, Vec<usize>)> {
        plan.groups
            .iter()
            .map(|group| (group.kind, group.shape, group.mask, group.lengths.clone()))
            .collect()
    };
    let seeded_plan = plan_wide_round(&wave_input(&lanes, &shapes, &dense), 0)
        .expect("a cold covering rung plans");
    let raw_plan =
        plan_wide_round(&wave_input(&lanes, &raw, &dense), 0).expect("a cold covering rung plans");
    assert_eq!(signature(&seeded_plan), signature(&raw_plan));
    assert!(seeded_plan.exploration, "a cold rung is a discovery round");

    // 160 cold boundaries: nothing is recorded, so every round explores.
    let mut explored = 0usize;
    for _ in 0..160 {
        let shapes = build_shapes(&names, &costs, now, false);
        let plan = plan_wide_round(&wave_input(&lanes, &shapes, &dense), 0)
            .expect("a cold covering rung plans");
        assert!(plan.exploration, "a cold boot always explores");
        let picked = plan.groups[0].shape.expect("one packed group");
        assert!(shapes[picked].measured_us.is_none());
        explored += usize::from(plan.exploration);
    }
    assert_eq!(explored, 160, "a cold boot explores every round as before");
}

/// The safety invariant: a seeded wall competes on price but cannot unlock the
/// optional dense complement that demotes a sidecar. The same wall marked as a
/// real measurement does unlock it, so the test has teeth.
#[test]
fn a_seeded_wall_never_demotes_a_sidecar() {
    let names = [
        "speculative4x1".to_string(),
        "packed-speculative2x8-drafts7-tokens16".to_string(),
    ];
    let graphs: Vec<SpecGraph> = names.iter().map(|name| graph(name)).collect();
    let shape = |index: usize, measured_us: Option<u64>, seeded_from: Option<usize>| WaveShape {
        batch: graphs[index].batch,
        width: graphs[index].width,
        packed: graphs[index].packed,
        drafts: graphs[index].drafts,
        device_prefix: graphs[index].width > 1,
        measured_us,
        samples: measured_us.map_or(0, |_| ROUND_COST_MIN_SAMPLES),
        seeded_from,
    };
    // All four lanes are at a one-token ceiling, so packing them costs two
    // launches of two rows while demoting two lanes to one dense step is
    // cheaper. The width-one continuation is priced out, which is exactly the
    // complement the gate must refuse for a seeded wall.
    let curve = curve(0.9, MAX_DEPTHS);
    let lanes = wave_lanes(&curve, 4, 1);
    let mut dense = vec![None; 5];
    dense[1] = Some(30);
    dense[2] = Some(50);
    dense[3] = Some(120);
    dense[4] = Some(400);
    let measured_width_one = shape(0, Some(10_000), None);
    let seeded = [measured_width_one, shape(1, Some(150), Some(0))];
    let plan = plan_round(&wave_input(&lanes, &seeded, &dense)).expect("a complete partition");
    assert!(
        plan.groups
            .iter()
            .all(|group| group.kind == GroupKind::Packed),
        "a seeded wall keeps every sidecar on packed launches"
    );
    assert_eq!(
        plan.groups
            .iter()
            .map(|group| group.mask.count_ones())
            .sum::<u32>(),
        4
    );

    // The same wall as a real measurement does unlock the complement: a dense
    // group demotes two sidecars beside the packed prefix.
    let mut measured = seeded;
    measured[1].seeded_from = None;
    let plan = plan_round(&wave_input(&lanes, &measured, &dense)).expect("a complete partition");
    assert_eq!(plan.groups.len(), 2, "a real measurement may demote lanes");
    assert!(plan
        .groups
        .iter()
        .any(|group| group.kind == GroupKind::Dense && group.mask != 0b1111));
    assert!(plan
        .groups
        .iter()
        .any(|group| group.kind == GroupKind::Packed));
}

#[test]
fn wave_shapes_include_sa_extension_depth_in_policy_width() {
    let sa_verifier = SpecGraph {
        batch: 1,
        drafts: 5,
        width: 16,
        packed: 16,
    };
    let policy = VerificationPolicy {
        draft_tokens: 5,
        adaptive: true,
        max_verification_tokens: 16,
        alpha: 1.0,
    };
    let costs = RoundCosts::new();
    let now = Instant::now();
    let graphs = [("packed-verify1x16-drafts5-tokens16", &sa_verifier, true)];
    let raw = wave_shapes(
        graphs.iter().copied(),
        false,
        &policy,
        0,
        &costs,
        now,
        false,
    );
    assert_eq!(raw.len(), 1);
    assert_eq!(
        (raw[0].batch, raw[0].width),
        (EMPTY_WAVE_SHAPE.batch, EMPTY_WAVE_SHAPE.width),
        "without the SA extension a D=5 policy rejects the W=16 verifier"
    );
    let extended = wave_shapes(
        graphs.iter().copied(),
        false,
        &policy,
        10,
        &costs,
        now,
        false,
    );
    assert_eq!(
        (extended[0].batch, extended[0].width, extended[0].packed),
        (1, 16, 16)
    );
    let mut slice = [EMPTY_WAVE_SHAPE; 1];
    assert_eq!(
        wave_shapes_slice(
            graphs.iter().copied(),
            false,
            &policy,
            10,
            &costs,
            now,
            false,
            &mut slice,
        ),
        Some(1)
    );
    assert_eq!(slice[0].width, 16);
    assert_eq!(policy_max_width(&policy, 10), 16);
}

#[test]
fn wave_shapes_slice_and_large_catalogue_match_wave_shapes() {
    let names = names_542();
    let graphs: Vec<SpecGraph> = names.iter().map(|name| graph(name)).collect();
    let (costs, now) = warm(&names_today());
    let via_vec = build_shapes(&names, &costs, now, false);
    let mut stack = [EMPTY_WAVE_SHAPE; INLINE_SHAPES];
    let len = wave_shapes_slice(
        names
            .iter()
            .zip(&graphs)
            .map(|(name, graph)| (name.as_str(), graph, graph.width > 1)),
        false,
        &policy(),
        0,
        &costs,
        now,
        false,
        &mut stack,
    )
    .expect("542 catalogue fits inside INLINE_SHAPES");
    assert_eq!(len, via_vec.len());
    for (a, b) in stack[..len].iter().zip(&via_vec) {
        assert_eq!(
            (
                a.batch,
                a.width,
                a.packed,
                a.device_prefix,
                a.measured_us,
                a.samples,
                a.seeded_from,
            ),
            (
                b.batch,
                b.width,
                b.packed,
                b.device_prefix,
                b.measured_us,
                b.samples,
                b.seeded_from,
            )
        );
    }

    // Overflow past INLINE_SHAPES falls back to heap vectors with identical
    // seeding semantics.
    let mut big: Vec<WaveShape> = Vec::with_capacity(INLINE_SHAPES + 16);
    for idx in 0..(INLINE_SHAPES + 16) {
        let batch = (idx % 16) + 1;
        let width = if idx % 5 == 0 { 1 } else { 8 };
        let packed = if width == 1 {
            batch
        } else {
            batch + (idx / 16) * 4 + 1
        };
        let measured = if idx % 7 == 0 {
            Some(1_000 + (idx as u64) * 13)
        } else {
            None
        };
        big.push(WaveShape {
            batch,
            width,
            packed,
            drafts: width - 1,
            device_prefix: width > 1,
            measured_us: measured,
            samples: measured.map_or(0, |_| ROUND_COST_MIN_SAMPLES),
            seeded_from: None,
        });
    }
    let mut seeded = big.clone();
    seed_unmeasured(&mut seeded, false);
    for (idx, shape) in seeded.iter().enumerate() {
        if big[idx].measured_us.is_some() {
            assert_eq!(shape.seeded_from, None);
            assert_eq!(shape.measured_us, big[idx].measured_us);
        } else {
            let from = shape.seeded_from.expect("every cold shape finds a donor");
            assert!(big[from].measured_us.is_some(), "never chains off a seed");
            assert_eq!(big[from].width == 1, shape.width == 1);
            assert_eq!(shape.measured_us, big[from].measured_us);
        }
    }
}
