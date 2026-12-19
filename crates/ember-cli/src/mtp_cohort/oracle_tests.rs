//! Differential test on the real-agent 8/16/32 boundaries.
//!
//! `tools/multi-lane/oracle` drives Helios's `RequestScheduler` at
//! spark-local-inference `972e28e4` and `6f2bd112` through the deterministic
//! pool of 26 real segments from 12 source sessions
//! (`tools/agent-replay/traces`). Both revisions take the same decision on all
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
    "/../../tools/multi-lane/oracle/fixtures/costs.json"
));
const DECISIONS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tools/multi-lane/oracle/fixtures/decisions.jsonl"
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
            drafts: 0,
            device_prefix: false,
            // Fixed-price differential: both sides use the common cost table,
            // including the extrapolated wide rows; no row is claimed as a
            // fresh device measurement here.
            measured_us: Some(shape.us),
            samples: crate::mtp_serve::ROUND_COST_MIN_SAMPLES,
            seeded_from: None,
        })
        .chain(costs.packed.iter().map(|shape| WaveShape {
            batch: shape.batch,
            width: 8,
            packed: shape.packed,
            drafts: 7,
            device_prefix: true,
            measured_us: Some(shape.us),
            samples: crate::mtp_serve::ROUND_COST_MIN_SAMPLES,
            seeded_from: None,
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
            pricing: None,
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

        let mut served = crate::mtp_cohort::LaneMask::EMPTY;
        let mut wall = 0u64;
        let mut packed = 0usize;
        let mut residual = 0usize;
        let mut held_out_tokens = Some(0usize);
        for group in &plan.groups {
            assert!(
                !served.intersects(group.mask),
                "{}: lane served twice",
                boundary.id
            );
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

/// Independent naive O(N^2) width-one cover DP computing optimal `(wall, groups)`
/// for every lane count `0..=n` without plateau compaction or boundary pruning.
fn naive_width_one_dp(shapes: &[WaveShape], n: usize) -> Vec<Option<(u64, usize)>> {
    let mut single: Vec<Option<u64>> = vec![None; n + 1];
    for (c, slot) in single.iter_mut().enumerate().skip(1) {
        let mut best: Option<u64> = None;
        for shape in shapes {
            if shape.width != 1 || shape.batch == 0 {
                continue;
            }
            let Some(us) = shape.measured_us.filter(|&u| u > 0) else {
                continue;
            };
            let limit = shape.batch.min(shape.packed);
            if limit >= c {
                best = Some(best.map_or(us, |cur| cur.min(us)));
            }
        }
        *slot = best;
    }
    let mut dp: Vec<Option<(u64, usize)>> = vec![None; n + 1];
    dp[0] = Some((0, 0));
    for count in 1..=n {
        let mut best: Option<(u64, usize)> = None;
        for chunk in 1..=count {
            let (Some(step_us), Some((prev_us, prev_groups))) = (single[chunk], dp[count - chunk])
            else {
                continue;
            };
            let cand = (prev_us.saturating_add(step_us), prev_groups + 1);
            if best.is_none_or(|cur| cand.0 < cur.0 || (cand.0 == cur.0 && cand.1 < cur.1)) {
                best = Some(cand);
            }
        }
        dp[count] = best;
    }
    dp
}

/// Independent naive O(N^2) residual-cost table computing the minimum wall for
/// `(base_dense, remaining_sidecar)` across every optional dense demotion `extra`.
fn naive_remainder_min_wall(
    dense_us: &[Option<u64>],
    w1_dp: &[Option<(u64, usize)>],
    base_dense: usize,
    remaining_sidecar: usize,
    allow_dense_complement: bool,
) -> Option<(u64, usize)> {
    let max_extra = if allow_dense_complement {
        remaining_sidecar
    } else {
        0
    };
    let mut best: Option<(u64, usize)> = None;
    for extra in 0..=max_extra {
        let d_count = base_dense + extra;
        let w_count = remaining_sidecar - extra;
        let d_wall = if d_count == 0 {
            Some(0u64)
        } else {
            dense_us.get(d_count).copied().flatten().filter(|&u| u > 0)
        };
        let w_wall = if w_count == 0 {
            Some(0u64)
        } else {
            w1_dp[w_count].map(|(us, _)| us)
        };
        if let (Some(dw), Some(ww)) = (d_wall, w_wall) {
            let total = dw.saturating_add(ww);
            if best.is_none_or(|(bw, be)| total < bw || (total == bw && extra < be)) {
                best = Some((total, extra));
            }
        }
    }
    best
}

/// Real-captured-curve DP4-EP4 C512/C1024/C2048 (`live = 128, 256, 512`) wide-path
/// differential oracle exercising `round.rs`'s `WideRoundScratch` TLS path (`n > 64`)
/// directly on recorded `decisions.jsonl` slot curves and `costs.json` pricing.
#[test]
fn wide_agent_boundaries_c512_to_c2048_wide_path_matches_independent_oracle() {
    let costs: Costs = serde_json::from_str(COSTS).expect("cost fixture schema");
    let boundaries: Vec<Boundary> = DECISIONS
        .lines()
        .map(|line| serde_json::from_str(line).expect("decision fixture schema"))
        .collect();
    let captured_slots: Vec<&Slot> = boundaries.iter().flat_map(|b| b.slots.iter()).collect();
    assert!(
        captured_slots.len() >= 224,
        "expected >= 224 real captured slots across 12 boundaries, got {}",
        captured_slots.len()
    );

    // Base shapes from `costs.json` plus extrapolated wide DP4-EP4 rungs (B=64/128/256/512)
    // grounded in the measured 32-lane slope from `costs.json`.
    let w1_32 = costs
        .width1
        .iter()
        .find(|p| p.batch == 32)
        .expect("w1 B32 in costs.json")
        .us;
    let d32 = costs
        .dense
        .iter()
        .find(|d| d.lanes == 32)
        .expect("dense 32 in costs.json")
        .us;
    let mut shapes: Vec<WaveShape> = costs
        .width1
        .iter()
        .map(|shape| WaveShape {
            batch: shape.batch,
            width: 1,
            packed: shape.batch,
            drafts: 0,
            device_prefix: false,
            measured_us: Some(shape.us),
            samples: crate::mtp_serve::ROUND_COST_MIN_SAMPLES,
            seeded_from: None,
        })
        .chain(costs.packed.iter().map(|shape| WaveShape {
            batch: shape.batch,
            width: 8,
            packed: shape.packed,
            drafts: 7,
            device_prefix: true,
            measured_us: Some(shape.us),
            samples: crate::mtp_serve::ROUND_COST_MIN_SAMPLES,
            seeded_from: None,
        }))
        .collect();
    for &batch in &[64usize, 128, 256, 512] {
        let scale = (batch / 32) as u64;
        shapes.push(WaveShape {
            batch,
            width: 1,
            packed: batch,
            drafts: 0,
            device_prefix: false,
            measured_us: Some(w1_32 + (scale - 1) * (w1_32 / 2)),
            samples: crate::mtp_serve::ROUND_COST_MIN_SAMPLES,
            seeded_from: None,
        });
        for &(mult_num, mult_den, dur_num, dur_den) in &[
            (2usize, 1usize, 11u64, 10u64),
            (4, 1, 14, 10),
            (6, 1, 18, 10),
        ] {
            let packed = (batch * mult_num) / mult_den;
            let base_us = w1_32 + (scale - 1) * (w1_32 / 2);
            shapes.push(WaveShape {
                batch,
                width: 8,
                packed,
                drafts: 7,
                device_prefix: true,
                measured_us: Some((base_us * dur_num) / dur_den),
                samples: crate::mtp_serve::ROUND_COST_MIN_SAMPLES,
                seeded_from: None,
            });
            shapes.push(WaveShape {
                batch,
                width: 8,
                packed,
                drafts: 7,
                device_prefix: false,
                measured_us: Some((base_us * (dur_num + 1)) / dur_den),
                samples: crate::mtp_serve::ROUND_COST_MIN_SAMPLES,
                seeded_from: None,
            });
        }
    }

    let mut dense = vec![None; MAX_WAVE_LANES + 1];
    for row in &costs.dense {
        dense[row.lanes] = Some(row.us);
    }
    for (n, slot) in dense.iter_mut().enumerate().skip(1) {
        if slot.is_none() {
            let scaled = (d32 * n as u64).div_ceil(32).max(1);
            *slot = Some(scaled);
        }
    }

    for &live in &[128usize, 256, 512] {
        assert!(
            live > crate::mtp_cohort::mask::INLINE_WAVE_LANES,
            "live={live} must exercise round.rs wide TLS path (>64 lanes)"
        );
        // Tile real captured agent curves across both unpinned waves (whole-wave dense
        // eligible) and mixed pinned + mandatory-dense waves (sidecar continuation
        // required). `width_one && !speculable` is an illegal pinned-without-sidecar
        // lane, so keep mandatory-dense lanes disjoint from `width_one` pins.
        for &with_pinned in &[false, true] {
            let lanes: Vec<WaveLane<'_>> = (0..live)
                .map(|i| {
                    let slot = captured_slots[(i * 7 + live) % captured_slots.len()];
                    let speculable = i % 41 != 0;
                    WaveLane {
                        ceiling: slot.remaining.min(8),
                        forecast: &slot.forecast,
                        survival: &slot.survival,
                        skipped: if i % 29 == 0 { 2 } else { 0 },
                        width_one: with_pinned && speculable && i % 37 == 0,
                        speculable,
                    }
                })
                .collect();
            let pinned_count = lanes.iter().filter(|l| l.width_one).count();
            let w1_dp = naive_width_one_dp(&shapes, live);

            for &allow_dense_complement in &[false, true] {
                let input = WaveInput {
                    pricing: None,
                    lanes: &lanes,
                    shapes: &shapes,
                    dense_us: &dense[..=live],
                    allow_dense_complement,
                    alpha: 1.0,
                    output_token_value: crate::mtp_serve::OUTPUT_TOKEN_VALUE,
                    decode_age_price: crate::mtp_serve::DECODE_AGE_PRICE,
                    force_after: MAX_COHORT_SKIP_ROUNDS,
                };
                let plan =
                    plan_round(&input).expect("wide real-curve boundary must produce a plan");

                let mut served = crate::mtp_cohort::LaneMask::EMPTY;
                let mut wall = 0u64;
                let mut dense_lanes = 0usize;
                let mut w1_lanes = 0usize;
                let mut residual_wall = 0u64;
                for group in &plan.groups {
                    assert!(
                        !served.intersects(group.mask),
                        "live={live}: lane served twice"
                    );
                    served |= group.mask;
                    let g_us = group.duration_us.expect("measured wide catalogue");
                    wall += g_us;
                    match group.kind {
                        GroupKind::Dense => {
                            dense_lanes += group.mask.count_ones() as usize;
                            residual_wall += g_us;
                        }
                        GroupKind::WidthOne => {
                            w1_lanes += group.mask.count_ones() as usize;
                            residual_wall += g_us;
                        }
                        GroupKind::Packed => {}
                    }
                }
                assert_eq!(
                    served.count_ones() as usize,
                    live,
                    "live={live}: complete partition required"
                );
                assert_eq!(plan.serial_us, Some(wall));
                assert!(plan.expected_tokens >= live as f64);

                // Verify residual optimality against the independent O(N^2) remainder oracle
                // whenever a packed group is chosen (whole-wave dense covers demote all lanes).
                let base_dense = lanes.iter().filter(|l| !l.speculable).count();
                if plan.groups.iter().any(|g| g.kind == GroupKind::Packed) {
                    let remaining_sidecar = dense_lanes
                        .saturating_sub(base_dense)
                        .saturating_add(w1_lanes);
                    // Pinned width-one lanes cannot be demoted into the optional dense
                    // complement; only non-pinned unpacked lanes are eligible.
                    let eligible_demote = remaining_sidecar.saturating_sub(pinned_count);
                    let mut oracle_res_wall = None;
                    let max_extra = if allow_dense_complement {
                        eligible_demote
                    } else {
                        0
                    };
                    for extra in 0..=max_extra {
                        let d_count = base_dense + extra;
                        let w_count = remaining_sidecar - extra;
                        let d_wall = if d_count == 0 {
                            Some(0u64)
                        } else {
                            dense[d_count].filter(|&u| u > 0)
                        };
                        let w_wall = if w_count == 0 {
                            Some(0u64)
                        } else {
                            w1_dp[w_count].map(|(us, _)| us)
                        };
                        if let (Some(dw), Some(ww)) = (d_wall, w_wall) {
                            let total = dw.saturating_add(ww);
                            if oracle_res_wall.is_none_or(|best| total < best) {
                                oracle_res_wall = Some(total);
                            }
                        }
                    }
                    let oracle_res_wall = oracle_res_wall.expect("oracle residual wall must exist");
                    assert_eq!(
                        residual_wall, oracle_res_wall,
                        "live={live} pinned={pinned_count} allow_dense={allow_dense_complement}: residual_wall={residual_wall} != oracle={oracle_res_wall}"
                    );
                }

                // No-regression against whole-wave dense cover (when no lane is pinned
                // to width-one) and against sidecar continuation.
                if pinned_count == 0 {
                    let dense_rate = 1_000_000.0 * live as f64 / dense[live].unwrap() as f64;
                    assert!(
                        plan.rate + 1e-6 >= dense_rate,
                        "live={live}: plan rate {:.2} lost to whole-wave dense {:.2}",
                        plan.rate,
                        dense_rate
                    );
                }
                if let Some((cont_wall, _)) = naive_remainder_min_wall(
                    &dense[..=live],
                    &w1_dp,
                    base_dense,
                    live - base_dense,
                    false,
                ) {
                    let cont_rate = 1_000_000.0 * live as f64 / cont_wall as f64;
                    assert!(
                        plan.rate + 1e-6 >= cont_rate,
                        "live={live}: plan rate {:.2} lost to continuation {:.2}",
                        plan.rate,
                        cont_rate
                    );
                }
            }
        }
    }
}

/// Unconditional (debug + release) monotonicity and optimality oracle for
/// `WidthOneView::wall_raw` and `RemainderView`'s plateau solver (`#2276 rev=8788` Note 3).
///
/// The plateau solver in `RemainderView::fill` assumes `wall_raw[r] <= wall_raw[r + 1]`;
/// `round.rs` checks that invariant with `debug_assert!`, which compiles out in release.
/// This test probes `plan_round` directly on `width_one` waves of every size `1..=N` and
/// asserts unconditionally (in both debug and `--release`) that:
/// 1. `wall_raw[r]` is monotonically non-decreasing across `1..=N`,
/// 2. `wall_raw[r]` matches the independent naive O(N^2) width-one DP at every `r`, and
/// 3. mixed dense + width-one residuals selected by `plan_round` match the naive O(N^2)
///    remainder oracle across non-monotone, gapped, sparse, and saturating `u64::MAX` shapes.
#[test]
fn width_one_wall_raw_is_monotone_and_matches_naive_dp_unconditionally() {
    let mk_w1 = |batch: usize, packed: usize, us: u64| WaveShape {
        batch,
        width: 1,
        packed,
        drafts: 0,
        device_prefix: false,
        measured_us: Some(us),
        samples: crate::mtp_serve::ROUND_COST_MIN_SAMPLES,
        seeded_from: None,
    };

    let costs: Costs = serde_json::from_str(COSTS).expect("cost fixture schema");
    let real_w1: Vec<WaveShape> = costs
        .width1
        .iter()
        .map(|s| mk_w1(s.batch, s.batch, s.us))
        .collect();

    let suites: [(&str, usize, Vec<WaveShape>, Vec<Option<u64>>); 4] = [
        (
            "real_costs_json_n64",
            64,
            real_w1,
            (0..=64)
                .map(|c| {
                    if c == 0 {
                        None
                    } else {
                        Some(2_000 + (c as u64) * 90)
                    }
                })
                .collect(),
        ),
        (
            "non_monotone_and_gapped_n96",
            96,
            vec![
                mk_w1(1, 1, 500),
                mk_w1(4, 4, 900),
                // Larger batch strictly cheaper than batch=4 -> creates wide flat plateau.
                mk_w1(16, 16, 700),
                mk_w1(32, 24, 1_100),
                mk_w1(64, 64, 1_050),
            ],
            (0..=96)
                .map(|c| {
                    if c == 0 || c % 11 == 0 {
                        None
                    } else {
                        Some(if c <= 16 {
                            650 + (c as u64) * 20
                        } else if c <= 48 {
                            1_400
                        } else {
                            950 + (c as u64) * 15
                        })
                    }
                })
                .collect(),
        ),
        (
            "saturating_u64_max_n32",
            32,
            vec![
                mk_w1(1, 1, u64::MAX / 3),
                mk_w1(5, 5, u64::MAX / 2),
                mk_w1(12, 12, u64::MAX - 10),
            ],
            (0..=32)
                .map(|c| {
                    if c == 0 {
                        None
                    } else {
                        Some(u64::MAX.saturating_sub((32 - c) as u64 * 100))
                    }
                })
                .collect(),
        ),
        (
            "wide_dp4_ep4_c512_n132",
            132,
            vec![
                mk_w1(1, 1, 120),
                mk_w1(8, 8, 220),
                mk_w1(32, 32, 410),
                mk_w1(64, 64, 590),
                mk_w1(128, 128, 840),
            ],
            (0..=132)
                .map(|c| {
                    if c == 0 {
                        None
                    } else {
                        Some(100 + (c as u64) * 7)
                    }
                })
                .collect(),
        ),
    ];

    for (name, max_n, shapes, dense_us) in suites {
        let oracle_dp = naive_width_one_dp(&shapes, max_n);
        let mut prev_wall = 0u64;
        for (r, oracle_slot) in oracle_dp.iter().enumerate().skip(1) {
            let lanes = vec![
                WaveLane {
                    ceiling: 1,
                    forecast: &[],
                    survival: &[],
                    skipped: 0,
                    width_one: true,
                    speculable: true,
                };
                r
            ];
            let input = WaveInput {
                pricing: None,
                lanes: &lanes,
                shapes: &shapes,
                dense_us: &vec![None; r + 1],
                allow_dense_complement: false,
                alpha: 1.0,
                output_token_value: crate::mtp_serve::OUTPUT_TOKEN_VALUE,
                decode_age_price: crate::mtp_serve::DECODE_AGE_PRICE,
                force_after: MAX_COHORT_SKIP_ROUNDS,
            };
            let plan = plan_round(&input)
                .unwrap_or_else(|| panic!("{name}: expected width-one plan for r={r}"));
            let wall = plan
                .serial_us
                .unwrap_or_else(|| panic!("{name}: expected measured wall for r={r}"));
            let (oracle_wall, oracle_groups) = (*oracle_slot)
                .unwrap_or_else(|| panic!("{name}: naive DP missing solution for r={r}"));
            assert!(
                wall >= prev_wall,
                "{name}: WidthOne wall_raw regressed at r={r}: wall={wall} < prev={prev_wall}"
            );
            assert_eq!(
                wall, oracle_wall,
                "{name}: WidthOne wall mismatch at r={r} (got {wall}, oracle {oracle_wall})"
            );
            // Under non-saturating durations (`wall < u64::MAX`), group counts also
            // match the exhaustive O(N^2) DP identically. Once durations saturate to
            // `u64::MAX`, `WidthOneView`'s plateau-boundary reduction preserves exact
            // monotone `wall_raw` while a non-boundary chunk can tie at `u64::MAX`
            // with fewer groups when `groups[rem]` is non-monotone.
            if wall < u64::MAX {
                assert_eq!(
                    plan.groups.len(),
                    oracle_groups,
                    "{name}: WidthOne group count mismatch at r={r}"
                );
            }
            prev_wall = wall;
        }

        // Cross-check the residual plateau solver (`allow_dense_complement = true`) directly
        // against the naive O(N^2) remainder oracle on a wave with a pinned packed prefix +
        // mixed non-speculable dense & sidecar lanes.
        let sample_n = max_n;
        let base_dense = sample_n / 6;
        let mut mixed_shapes = shapes.clone();
        mixed_shapes.push(WaveShape {
            batch: (sample_n / 4).max(2),
            width: 4,
            packed: ((sample_n / 4).max(2)) * 2,
            drafts: 3,
            device_prefix: true,
            measured_us: Some(1),
            samples: crate::mtp_serve::ROUND_COST_MIN_SAMPLES,
            seeded_from: None,
        });
        let high_curve = [0.95, 0.90, 0.85];
        let lanes: Vec<WaveLane<'_>> = (0..sample_n)
            .map(|i| WaveLane {
                ceiling: 4,
                forecast: &high_curve,
                survival: &high_curve,
                skipped: 0,
                width_one: false,
                speculable: i >= base_dense,
            })
            .collect();
        let input = WaveInput {
            pricing: None,
            lanes: &lanes,
            shapes: &mixed_shapes,
            dense_us: &dense_us[..=sample_n],
            allow_dense_complement: true,
            alpha: 1.0,
            output_token_value: crate::mtp_serve::OUTPUT_TOKEN_VALUE,
            decode_age_price: crate::mtp_serve::DECODE_AGE_PRICE,
            force_after: MAX_COHORT_SKIP_ROUNDS,
        };
        let plan = plan_round(&input)
            .unwrap_or_else(|| panic!("{name}: mixed residual wave must return a plan"));
        let mut dense_count = 0usize;
        let mut w1_count = 0usize;
        let mut actual_res_wall = 0u64;
        for g in &plan.groups {
            match g.kind {
                GroupKind::Dense => {
                    dense_count += g.mask.count_ones() as usize;
                    actual_res_wall = actual_res_wall.saturating_add(g.duration_us.unwrap());
                }
                GroupKind::WidthOne => {
                    w1_count += g.mask.count_ones() as usize;
                    actual_res_wall = actual_res_wall.saturating_add(g.duration_us.unwrap());
                }
                GroupKind::Packed => {}
            }
        }
        if plan.groups.iter().any(|g| g.kind == GroupKind::Packed) {
            let rem_sidecar = dense_count.saturating_sub(base_dense) + w1_count;
            let (oracle_res_wall, _) =
                naive_remainder_min_wall(&dense_us, &oracle_dp, base_dense, rem_sidecar, true)
                    .unwrap_or_else(|| panic!("{name}: naive remainder oracle must exist"));
            assert_eq!(
                actual_res_wall, oracle_res_wall,
                "{name}: RemainderView plateau wall ({actual_res_wall}) != naive O(N^2) oracle ({oracle_res_wall}) for base_dense={base_dense}, rem_sidecar={rem_sidecar}"
            );
        }
    }
}
