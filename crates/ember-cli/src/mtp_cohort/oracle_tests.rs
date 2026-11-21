//! Differential test on the real-agent 8/16/32 boundaries.
//!
//! the reference oracle drives Helios's `RequestScheduler` at
//! spark-local-inference `972e28e4` and `6f2bd112` through the deterministic
//! pool of 26 real segments from 12 source sessions
//! (recorded sessions). Both revisions take the same decision on all
//! twelve boundaries. `fixtures/decisions.jsonl` is the compact form of that
//! run: the decision, and the state Helios actually exposed at the boundary.
//!
//! `slots[].survival` and `slots[].forecast` are the scheduler's *modeled*
//! acceptance curves (raw survival and its device-prefix forecast, alpha not
//! applied). They are not a prose-vs-tool acceptance measurement: the 26
//! segments are a scenario assembled from the measured per-slot multi-lane
//! stream (`fixtures/multilane-per-slot-B.tsv`), and `next_accepted` /
//! `next_offered` are held out from the decision and priced separately.
//! The reference round itself is acceptance-independent: all twelve decisions
//! are `Speculative` width-one rounds with one token on every live lane and
//! no lane left out, so the reference wall is the width-one graph for the
//! boundary width.
//!
//! `plan_round` must return a complete partition of the same lanes: every
//! live lane advances in the round and all-lane tokens per serial
//! microsecond are not below the width-one reference or the whole-wave dense
//! cover. That is the no-starvation and no-regression contract. Both sides
//! are priced on the common fixed cost table, whose measured rows cover
//! dense/width-one 1-8 and packed through B8, with extrapolated dense and
//! width-one 16/32 and fitted packed B16/B32. The printed table is the
//! per-boundary prediction; the test reports which boundaries win and which
//! only match instead of imposing a win quota.

use super::round::*;
use super::MAX_COHORT_SKIP_ROUNDS;
use serde::Deserialize;

#[derive(Deserialize)]
struct Costs {
    dense: Vec<Dense>,
    width1: Vec<Price>,
    packed: Vec<Price>,
}

#[derive(Deserialize)]
struct Dense {
    lanes: usize,
    us: u64,
}

#[derive(Deserialize)]
struct Price {
    batch: usize,
    #[serde(default)]
    packed: usize,
    us: u64,
}

#[derive(Deserialize)]
struct Decision {
    kind: String,
    batch: usize,
    token_capacity: usize,
    packed: usize,
    lanes: Vec<[usize; 3]>,
    left_out: Vec<usize>,
}

#[derive(Deserialize)]
struct Slot {
    lane: usize,
    remaining: usize,
    survival: Vec<f64>,
    forecast: Vec<f64>,
    next_offered: usize,
    next_accepted: usize,
}

#[derive(Deserialize)]
struct Boundary {
    id: String,
    width: usize,
    alpha: f64,
    estimated_us: f64,
    decision: Decision,
    slots: Vec<Slot>,
    traces: Vec<String>,
    turns: Vec<usize>,
    primed: bool,
    valid_lanes: bool,
}

const COSTS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../fixtures/multi-lane/costs.json"
));
const DECISIONS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../fixtures/multi-lane/decisions.jsonl"
));

#[test]
fn wide_agent_boundaries_price_service_to_every_lane_against_helios() {
    compare_boundaries(false);
}

#[test]
#[ignore = "release-only host timing, not a speed or correctness gate"]
fn time_wide_agent_boundaries() {
    compare_boundaries(true);
}

fn compare_boundaries(time_planner: bool) {
    let costs: Costs = serde_json::from_str(COSTS).expect("cost fixture schema");
    let shapes: Vec<WaveShape> = costs
        .width1
        .iter()
        .map(|shape| WaveShape {
            batch: shape.batch,
            width: 1,
            packed: shape.batch,
            device_prefix: false,
            // Fixed-price differential: both sides use the common cost table,
            // including the extrapolated wide rows; no row is claimed as a
            // fresh device measurement here.
            measured_us: Some(shape.us),
        })
        .chain(costs.packed.iter().map(|shape| WaveShape {
            batch: shape.batch,
            width: 8,
            packed: shape.packed,
            device_prefix: true,
            measured_us: Some(shape.us),
        }))
        .collect();
    let mut dense = [None; 65];
    for row in &costs.dense {
        dense[row.lanes] = Some(row.us);
    }

    let mut counts = [0usize; 3];
    let mut beats_reference = 0usize;
    let mut mixed_rounds = 0usize;
    for line in DECISIONS.lines() {
        let boundary: Boundary = serde_json::from_str(line).expect("decision fixture schema");
        let n = boundary.width;
        let index = [8usize, 16, 32]
            .iter()
            .position(|width| *width == n)
            .expect("fixture covers 8/16/32");
        counts[index] += 1;
        assert!(boundary.primed && boundary.valid_lanes, "{}", boundary.id);
        assert_eq!(boundary.slots.len(), n, "{}", boundary.id);
        assert_eq!(boundary.traces.len(), n, "{}", boundary.id);
        assert_eq!(boundary.turns.len(), n, "{}", boundary.id);

        // The reference round: width-one on every live lane, nothing left out.
        let decision = &boundary.decision;
        assert_eq!(decision.kind, "Speculative", "{}", boundary.id);
        assert_eq!(decision.token_capacity, 1, "{}", boundary.id);
        assert_eq!(decision.batch, n, "{}", boundary.id);
        // The scheduler encodes a speculative candidate's packed extent as
        // batch * capacity, so a width-one round carries `packed = W`.
        assert_eq!(decision.packed, n, "{}", boundary.id);
        assert!(decision.left_out.is_empty(), "{}", boundary.id);
        assert_eq!(decision.lanes.len(), n, "{}", boundary.id);
        let mut reference_tokens = 0usize;
        for (lane, entry) in decision.lanes.iter().enumerate() {
            assert_eq!(entry[0], lane, "{}", boundary.id);
            assert_eq!(
                entry[1], 1,
                "{}: reference lane {lane} not width-one",
                boundary.id
            );
            reference_tokens += 1;
        }

        let lanes: Vec<WaveLane<'_>> = boundary
            .slots
            .iter()
            .enumerate()
            .map(|(position, slot)| {
                assert_eq!(slot.lane, position, "{}", boundary.id);
                assert!(
                    slot.remaining > 0,
                    "{}: slot {position} has no output left",
                    boundary.id
                );
                assert!(slot.survival.len() >= 7, "{}", boundary.id);
                assert!(slot.forecast.len() >= 7, "{}", boundary.id);
                assert!(
                    slot.next_accepted <= slot.next_offered,
                    "{}: measured next-round acceptance is censored at the offer",
                    boundary.id
                );
                WaveLane {
                    ceiling: slot.remaining.min(8),
                    forecast: &slot.forecast,
                    survival: &slot.survival,
                    skipped: 0,
                    width_one: false,
                    speculable: true,
                }
            })
            .collect();

        let input = WaveInput {
            lanes: &lanes,
            shapes: &shapes,
            dense_us: &dense[..=n],
            allow_dense_complement: true,
            alpha: boundary.alpha,
            output_token_value: crate::mtp_serve::OUTPUT_TOKEN_VALUE,
            decode_age_price: crate::mtp_serve::DECODE_AGE_PRICE,
            force_after: MAX_COHORT_SKIP_ROUNDS,
        };
        if time_planner {
            use std::{hint::black_box, time::Instant};
            for _ in 0..32 {
                black_box(plan_round(black_box(&input)).unwrap());
            }
            let start = Instant::now();
            for _ in 0..256 {
                black_box(plan_round(black_box(&input)).unwrap());
            }
            eprintln!(
                "{}: {:.3} us/plan",
                boundary.id,
                start.elapsed().as_secs_f64() * 1e6 / 256.0
            );
        }
        let plan = plan_round(&input).expect("the captured catalogue covers the boundary");

        let mut served = 0u64;
        let mut wall = 0u64;
        let mut packed = 0usize;
        let mut residual = 0usize;
        let mut held_out_tokens = Some(0usize);
        for group in &plan.groups {
            assert_eq!(served & group.mask, 0, "{}: lane served twice", boundary.id);
            served |= group.mask;
            wall += group
                .duration_us
                .expect("every shape is in the common fixed price table");
            // Apply the next recorded offer/accept observation only after the
            // plan is chosen. If a device would trim its ceilings inside P,
            // the host does not know its allocation: do not invent a yield.
            let known_rows = group.shape.is_none_or(|i| {
                !shapes[i].device_prefix || group.lengths.iter().sum::<usize>() <= shapes[i].packed
            });
            held_out_tokens = held_out_tokens.filter(|_| known_rows).map(|tokens| {
                tokens
                    + group
                        .lengths
                        .iter()
                        .zip(&boundary.slots)
                        .map(|(&len, slot)| len.min(1 + slot.next_accepted))
                        .sum::<usize>()
            });
            if group.kind == GroupKind::Packed {
                packed += 1;
            } else {
                residual += 1;
            }
        }
        assert_eq!(served, (1u64 << n) - 1, "{}: lane omitted", boundary.id);
        assert!(plan.expected_tokens >= n as f64, "{}", boundary.id);
        assert!(wall > 0, "{}", boundary.id);
        mixed_rounds += usize::from(packed > 0 && residual > 0);

        let total_rate = plan.expected_tokens * 1_000_000.0 / wall as f64;
        assert!(
            (total_rate - plan.rate).abs() <= plan.rate.abs() * 1e-9 + 1e-9,
            "{}: planner rate is all-lane tokens over the serial wall",
            boundary.id
        );
        let rate = total_rate / n as f64;
        let width_one = costs
            .width1
            .iter()
            .find(|shape| shape.batch == decision.batch)
            .expect("the reference shape is in the shared catalogue");
        assert!(
            (boundary.estimated_us - width_one.us as f64).abs() < 1e-6,
            "{}: Helios's recorded wall is its width-one graph",
            boundary.id
        );
        let reference = 1_000_000.0 * reference_tokens as f64 / (n as f64 * width_one.us as f64);
        let dense =
            1_000_000.0 / dense[n].expect("dense cover is in the common price table") as f64;
        assert!(
            rate + 1e-9 >= reference,
            "{}: {rate:.2} tok/s/lane loses to Helios width-one {reference:.2}",
            boundary.id
        );
        assert!(
            rate + 1e-9 >= dense,
            "{}: {rate:.2} tok/s/lane loses to the dense cover {dense:.2}",
            boundary.id
        );
        if rate > reference + 1e-9 {
            beats_reference += 1;
        }
        eprintln!(
            "{}: next-observation tokens {:?}, rate {:?} tok/s/lane (scenario, not device)",
            boundary.id,
            held_out_tokens,
            held_out_tokens.map(|tokens| tokens as f64 * 1e6 / (n as f64 * wall as f64))
        );
        eprintln!(
            "{} W{}: Helios w1 B{} {} tok/{} us {:.2} tok/s/lane; Ember {:.3} tok/{} us {:.2} tok/s/lane, groups {:?}",
            boundary.id,
            n,
            decision.batch,
            reference_tokens,
            width_one.us,
            reference,
            plan.expected_tokens,
            wall,
            rate,
            plan.groups
                .iter()
                .map(|group| (
                    group.kind,
                    group.shape.map(|shape| (shapes[shape].batch, shapes[shape].packed)),
                    group.mask.count_ones(),
                    group.duration_us,
                ))
                .collect::<Vec<_>>()
        );
    }
    assert_eq!(counts, [4, 4, 4], "four boundaries per width");
    eprintln!(
        "differential: {beats_reference} of 12 recorded boundaries win over the width-one reference, {} match it; {mixed_rounds} boundaries select a packed plus residual round",
        12 - beats_reference
    );
}
