use super::*;

fn curve(probability: f64, depth: usize) -> Vec<f64> {
    (0..depth)
        .map(|position| probability.powi(position as i32 + 1))
        .collect()
}

fn lane(ceiling: usize, probability: f64) -> Vec<f64> {
    curve(probability, ceiling)
}

fn shape(batch: usize, width: usize, packed: usize, device_prefix: bool) -> ShapeInput {
    ShapeInput {
        batch,
        width,
        packed,
        device_prefix,
        duration_us: Some(29_430),
    }
}

/// The reference keeps the higher-yield lane; a lower slot wins an exact
/// tie (`utility.rs:132`).
#[test]
fn the_mask_keeps_the_higher_yield_lane() {
    let low = lane(8, 0.125);
    let high = lane(8, 0.75);
    let inputs = [
        LaneInput {
            position: 0,
            ceiling: 8,
            survival: &low,
            skipped: 0,
        },
        LaneInput {
            position: 1,
            ceiling: 8,
            survival: &high,
            skipped: 0,
        },
    ];
    let choice = choose(&shape(1, 8, 8, true), &inputs, 1.0, 64.0, 0.1).unwrap();
    assert_eq!(choice.mask, 0b10, "the high-yield lane is the cohort");
    assert_eq!(choice.lengths, vec![0, 8]);
}

/// A lane at the wait bound outranks a much better forecast, so a narrow
/// shape cannot pin it out; `plan_cohort` additionally refuses a shape too
/// narrow to hold every forced lane.
#[test]
fn a_lane_at_the_skip_bound_is_forced_into_the_mask() {
    let low = lane(8, 0.05);
    let high = lane(8, 0.90);
    let inputs = [
        LaneInput {
            position: 0,
            ceiling: 8,
            survival: &low,
            skipped: MAX_COHORT_SKIP_ROUNDS,
        },
        LaneInput {
            position: 1,
            ceiling: 8,
            survival: &high,
            skipped: 0,
        },
    ];
    let narrow = choose(&shape(1, 8, 8, true), &inputs, 1.0, 64.0, 0.1).unwrap();
    assert_eq!(
        narrow.mask, 0b01,
        "the starved lane takes the one-row shape"
    );
    let wide = choose(&shape(2, 8, 16, true), &inputs, 1.0, 64.0, 0.1).unwrap();
    assert_eq!(wide.mask, 0b11, "a shape that can hold both keeps both");
}

/// A lane left out for enough rounds rises above a slightly better lane;
/// this is the anti-starvation term, not a second yield model.
#[test]
fn a_skipped_lane_overtakes_a_near_tie() {
    let first = curve(0.60, 8);
    let second = curve(0.55, 8);
    let inputs = [
        LaneInput {
            position: 0,
            ceiling: 8,
            survival: &first,
            skipped: 0,
        },
        LaneInput {
            position: 1,
            ceiling: 8,
            survival: &second,
            skipped: 40,
        },
    ];
    let choice = choose(&shape(1, 8, 8, true), &inputs, 1.0, 64.0, 0.1).unwrap();
    assert_eq!(choice.mask, 0b10);
}

/// A device-prefix graph stages the full legal ceiling even when the
/// ceilings overflow `P`; the captured program trims by confidence.
#[test]
fn a_device_prefix_shape_stages_the_ceiling() {
    let first = curve(0.5, 8);
    let second = curve(0.5, 8);
    let inputs = [
        LaneInput {
            position: 0,
            ceiling: 8,
            survival: &first,
            skipped: 0,
        },
        LaneInput {
            position: 1,
            ceiling: 8,
            survival: &second,
            skipped: 0,
        },
    ];
    let choice = choose(&shape(2, 8, 8, true), &inputs, 1.0, 64.0, 0.1).unwrap();
    assert_eq!(choice.lengths, vec![8, 8]);
}

/// A device-prefix shape is priced by the `P` rows it verifies, not by the
/// staged ceilings: four lanes at ceiling 8 on a seven-row graph expect at
/// most seven tokens. Before this the c34735 boundaries priced
/// `packed-speculative4x8-drafts7-tokens7` at 11.79 expected tokens.
#[test]
fn a_device_prefix_shape_is_priced_inside_its_rows() {
    let curves: Vec<Vec<f64>> = (0..4).map(|_| curve(0.9, 8)).collect();
    let inputs: Vec<LaneInput<'_>> = curves
        .iter()
        .enumerate()
        .map(|(position, survival)| LaneInput {
            position,
            ceiling: 8,
            survival,
            skipped: 0,
        })
        .collect();
    let narrow = choose(&shape(4, 8, 7, true), &inputs, 1.0, 64.0, 0.1).unwrap();
    assert_eq!(
        narrow.lengths,
        vec![8, 8, 8, 8],
        "the ceiling is still staged"
    );
    // four pending rows plus the three best draft positions (0.9 each)
    assert!(
        (narrow.expected_tokens - 6.7).abs() < 1e-9,
        "expected {}",
        narrow.expected_tokens
    );
    let wide = choose(&shape(4, 8, 32, true), &inputs, 1.0, 64.0, 0.1).unwrap();
    assert!(
        wide.rate.compare(narrow.rate).is_gt(),
        "at equal cost the shape that verifies more rows is worth more"
    );
}

/// A host-allocated shape distributes the free rows by marginal survival,
/// not by lane order.
#[test]
fn a_host_allocation_prefers_the_steeper_curve() {
    let flat = curve(0.25, 8);
    let steep = curve(0.75, 8);
    let inputs = [
        LaneInput {
            position: 0,
            ceiling: 8,
            survival: &flat,
            skipped: 0,
        },
        LaneInput {
            position: 1,
            ceiling: 8,
            survival: &steep,
            skipped: 0,
        },
    ];
    let choice = choose(&shape(2, 8, 10, false), &inputs, 1.0, 64.0, 0.1).unwrap();
    assert!(
        choice.lengths[1] > choice.lengths[0],
        "the steeper curve gets the larger prefix: {:?}",
        choice.lengths
    );
    assert_eq!(choice.lengths.iter().sum::<usize>(), 10);
}

/// A shape smaller than the live cohort keeps a mask of its own size; the
/// caller submits that mask and leaves the others to the next round.
#[test]
fn a_narrow_shape_masks_a_subset_of_the_wave() {
    let curves: Vec<Vec<f64>> = (0..4).map(|_| curve(0.5, 8)).collect();
    let inputs: Vec<LaneInput<'_>> = curves
        .iter()
        .enumerate()
        .map(|(position, survival)| LaneInput {
            position,
            ceiling: 8,
            survival,
            skipped: 0,
        })
        .collect();
    let choice = choose(&shape(3, 8, 24, true), &inputs, 1.0, 64.0, 0.1).unwrap();
    assert_eq!(choice.mask.count_ones(), 3);
    assert_eq!(
        choice.lengths.iter().filter(|length| **length > 0).count(),
        3
    );
}

/// One fixture row's four physical slots, in slot order.
#[derive(Clone, Copy, Debug)]
struct FixtureLane {
    ceiling: usize,
    emitted: usize,
    offered: usize,
    accepted: usize,
}

fn fixture_rounds() -> Vec<(u64, u64, [FixtureLane; 4])> {
    let fixture = include_str!("../../../../fixtures/multilane-c33726-lanes4.tsv");
    let mut rounds = Vec::new();
    for line in fixture.lines() {
        if line.starts_with('#') || line.starts_with("round\t") || line.is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split('\t').collect();
        assert_eq!(fields.len(), 19, "fixture row: {line}");
        let round = fields[0].parse().expect("round id");
        let us = fields[1].parse().expect("round time");
        let lanes: usize = fields[2].parse().expect("lane count");
        assert_eq!(lanes, 4, "the fixture is the four-lane table");
        let mut slots = [FixtureLane {
            ceiling: 0,
            emitted: 0,
            offered: 0,
            accepted: 0,
        }; 4];
        for (slot, value) in slots.iter_mut().enumerate() {
            let base = 3 + 4 * slot;
            *value = FixtureLane {
                ceiling: fields[base].parse().expect("ceiling"),
                emitted: fields[base + 1].parse().expect("emitted"),
                offered: fields[base + 2].parse().expect("offered"),
                accepted: fields[base + 3].parse().expect("accepted"),
            };
        }
        rounds.push((round, us, slots));
    }
    rounds
}

/// The CPU replay of the 14 per-slot rounds posted in david/ember#603
/// comment 34432. The policy consumes only the rounds **before** the one it
/// prices: each lane's `AcceptanceProfile` is observed after the round it
/// committed, exactly as serving does (`serve/mtp.rs` commit loop). The
/// table and the aggregate are the receipt; the assertions pin the
/// population the mask actually selected.
///
/// Emitted per masked lane is the like-for-like figure against c33726's
/// 2.68 and hyperflare's 4.45 (both are `emitted`). Accepted per masked
/// lane is reported separately because it is a different denominator.
#[test]
fn the_c33726_replay_prices_the_four_lane_population() {
    let mut profiles: [crate::mtp_serve::AcceptanceProfile; 4] =
        std::array::from_fn(|_| crate::mtp_serve::AcceptanceProfile::default());
    let mut generated = [0u32; 4];
    let mut masked = 0usize;
    let mut emitted = 0usize;
    let mut accepted = 0usize;
    let mut expected = 0.0f64;
    let mut masks = [0usize; 5];
    // Measured whole-round medians for the smaller shapes, comment 34432.
    const MEDIANS: [u64; 5] = [0, 12_578, 19_959, 27_509, 29_430];
    for (round, us, slots) in fixture_rounds() {
        let curves: Vec<Vec<f64>> = profiles.iter().map(|profile| profile.curve()).collect();
        let inputs: Vec<LaneInput<'_>> = slots
            .iter()
            .enumerate()
            .map(|(position, lane)| LaneInput {
                position,
                ceiling: lane.ceiling,
                survival: curves[position].as_slice(),
                skipped: 0,
            })
            .collect();
        let mut best: Option<Choice> = None;
        for (batch, &median) in MEDIANS.iter().enumerate().skip(1) {
            let shape = ShapeInput {
                batch,
                width: 8,
                packed: batch * 8,
                device_prefix: true,
                duration_us: Some(if batch == 4 { us } else { median }),
            };
            let Some(choice) = choose(&shape, &inputs, 1.0, 64.0, 0.1) else {
                continue;
            };
            let better = best.as_ref().is_none_or(|current| {
                let ordering = choice.rate.compare(current.rate);
                ordering.is_gt()
                    || (ordering.is_eq() && choice.mask.count_ones() > current.mask.count_ones())
            });
            if better {
                best = Some(choice);
            }
        }
        let chosen = best.expect("a shape prices the fixture round");
        masks[chosen.mask.count_ones() as usize] += 1;
        expected += chosen.expected_tokens;
        for (slot, lane) in slots.iter().enumerate() {
            if !chosen.mask.contains(slot) {
                continue;
            }
            masked += 1;
            emitted += lane.emitted;
            accepted += lane.accepted;
            // The lane ran this round, so it observes it; a masked-out
            // lane did not run and learns nothing from the record.
            let generated_after = generated[slot] + lane.emitted as u32;
            profiles[slot].observe_round(
                lane.offered,
                lane.accepted,
                lane.emitted > lane.accepted,
                generated_after,
                None,
            );
            generated[slot] = generated_after;
        }
        let _ = round;
    }
    assert_eq!(masked, 56, "four lanes over fourteen rounds");
    assert_eq!(masks, [0, 0, 0, 0, 14], "the mask kept all four lanes");
    let expected_per_lane = expected / masked as f64;
    let emitted_per_lane = emitted as f64 / masked as f64;
    let accepted_per_lane = accepted as f64 / masked as f64;
    assert!(
        expected_per_lane > 3.8,
        "expected {expected_per_lane:.3} tokens per masked lane"
    );
    assert!(
        (expected_per_lane - 4.124).abs() < 0.02,
        "the replay's expected yield is pinned: {expected_per_lane:.3}"
    );
    assert!(
        emitted_per_lane > 3.8,
        "emitted {emitted_per_lane:.3} tokens per masked lane"
    );
    assert!(
        (accepted_per_lane - 3.732).abs() < 0.01,
        "accepted {accepted_per_lane:.3} tokens per masked lane"
    );
    assert!(
        (emitted_per_lane - 4.732).abs() < 0.01,
        "emitted {emitted_per_lane:.3} tokens per masked lane"
    );
}

#[test]
fn an_unmeasured_shape_is_the_exploration_round() {
    assert!(
        packed_cohort_wins(5.0, None, Some(400.0)),
        "a shape with no measured round is the optimistic candidate"
    );
    assert!(
        packed_cohort_wins(500.0, Some(1_000), Some(400.0)),
        "a measured shape above the dense rate packs"
    );
    assert!(
        !packed_cohort_wins(300.0, Some(1_000_000), Some(400.0)),
        "a measured shape below the dense rate keeps main's plan"
    );
    assert!(
        !packed_cohort_wins(900.0, Some(1_000), None),
        "no measured dense step cannot be outbid"
    );
}

/// The full `MULTI-LANE PER-SLOT` recording (david/ember#603 c34432,
/// `partb/lane-rounds-B.json` on `multilane-traces-603`), replayed through
/// the price the guard applies. The fixture carries every round's actual
/// graph, wall time and per-slot emitted/offered/accepted rows; the replay
/// observes a lane only after its round committed, exactly as serving does.
///
/// The dense step is the A arm's 90.9 tok/s per lane at C4 (11,000 µs);
/// using that one step for every cohort is the conservative choice for a
/// packed win. The price must pack each cohort on at least 90 % of its
/// boundaries, and on the packed steady rounds its predicted tokens per
/// measured microsecond must sit within 15 % of the tokens those rounds
/// actually emitted (david/ember#603 COHORT MASK 3). The `alpha = 0.6`
/// score priced them 14-21 % high.
#[test]
fn the_per_slot_replay_packs_each_cohort_within_15_percent_of_its_yield() {
    use crate::mtp_serve::{AcceptanceProfile, RoundCosts, RoundKind};

    /// The A arm's C4 dense step: 90.9 tok/s per lane = 11,000 µs
    /// (comment 34432).
    const DENSE_US: u64 = 11_000;
    let fixture = include_str!("../../../../fixtures/multilane-per-slot-B.tsv");
    let mut profiles: [AcceptanceProfile; 4] =
        std::array::from_fn(|_| AcceptanceProfile::default());
    let mut generated = [0u32; 4];
    let mut costs = RoundCosts::new();
    let mut now = std::time::Instant::now();
    let mut boundaries = [0usize; 5];
    let mut packed = [0usize; 5];
    let mut expected_sum = [0.0f64; 5];
    let mut emitted_sum = [0usize; 5];
    let mut packed_micros = [0u64; 5];
    for line in fixture.lines() {
        if line.starts_with('#') || line.starts_with("round\t") || line.is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split('\t').collect();
        assert_eq!(fields.len(), 21, "fixture row: {line}");
        let lanes: usize = fields[1].parse().expect("lane count");
        let micros = fields[2].parse::<f64>().expect("round time").round() as u64;
        let kind = if fields[3] == "build" {
            RoundKind::Build
        } else {
            RoundKind::Steady
        };
        let graph = fields[4];
        let mut rows = Vec::new();
        for lane in 0..4 {
            let base = 5 + 4 * lane;
            if fields[base] == "-" {
                continue;
            }
            rows.push((
                fields[base].parse::<usize>().expect("slot"),
                fields[base + 1].parse::<usize>().expect("length"),
                fields[base + 2].parse::<usize>().expect("emitted"),
                fields[base + 3].parse::<usize>().expect("accepted"),
            ));
        }
        assert_eq!(rows.len(), lanes, "fixture lane rows: {line}");
        if lanes > 1 {
            let curves: Vec<Vec<f64>> = rows
                .iter()
                .map(|(slot, _, _, _)| profiles[*slot].curve())
                .collect();
            let inputs: Vec<LaneInput<'_>> = rows
                .iter()
                .enumerate()
                .map(|(position, (_, length, _, _))| LaneInput {
                    position,
                    ceiling: *length,
                    survival: curves[position].as_slice(),
                    skipped: 0,
                })
                .collect();
            let shape = ShapeInput {
                batch: graph
                    .strip_prefix("packed-speculative")
                    .and_then(|rest| rest.split('x').next())
                    .and_then(|batch| batch.parse().ok())
                    .expect("a packed graph names its batch"),
                width: 8,
                packed: graph
                    .rsplit("-tokens")
                    .next()
                    .and_then(|packed| packed.parse().ok())
                    .expect("a packed graph names its packed extent"),
                device_prefix: true,
                duration_us: costs
                    .fresh_window_at(now, graph)
                    .filter(|window| window.samples >= crate::mtp_serve::ROUND_COST_MIN_SAMPLES)
                    .and_then(|_| costs.median_at(now, graph)),
            };
            let choice = choose(&shape, &inputs, 0.6, 64.0, 0.1).expect("the recorded shape plans");
            assert_eq!(
                choice.mask.count_ones() as usize,
                lanes,
                "the recorded round's mask kept every lane"
            );
            let dense_rate = lanes as f64 * 1_000_000.0 / DENSE_US as f64;
            boundaries[lanes] += 1;
            if packed_cohort_wins(choice.expected_tokens, shape.duration_us, Some(dense_rate)) {
                packed[lanes] += 1;
                // A graph-capture round is not a steady rate sample: the
                // guard still packs it (the shape is unmeasured), but the
                // replay's per-lane prediction must not price the capture.
                if kind != RoundKind::Build {
                    expected_sum[lanes] += choice.expected_tokens;
                    emitted_sum[lanes] += rows.iter().map(|row| row.2).sum::<usize>();
                    packed_micros[lanes] += micros;
                }
            }
        }
        // The recorded round committed on every lane it names.
        let mut emitted = 0usize;
        for (slot, length, lane_emitted, accepted) in rows {
            emitted += lane_emitted;
            let generated_after = generated[slot] + lane_emitted as u32;
            profiles[slot].observe_round(
                length.saturating_sub(1),
                accepted,
                lane_emitted > accepted,
                generated_after,
                None,
            );
            generated[slot] = generated_after;
        }
        now += std::time::Duration::from_micros(micros);
        costs.observe_at(now, graph, micros, emitted, kind);
    }
    for lanes in 2..=4 {
        assert!(boundaries[lanes] > 0, "cohort {lanes} has boundaries");
        assert!(
            packed[lanes] * 100 >= boundaries[lanes] * 90,
            "cohort {lanes} packs {}/{} boundaries",
            packed[lanes],
            boundaries[lanes]
        );
        let predicted =
            expected_sum[lanes] / packed_micros[lanes] as f64 * 1_000_000.0 / lanes as f64;
        let measured =
            emitted_sum[lanes] as f64 / packed_micros[lanes] as f64 * 1_000_000.0 / lanes as f64;
        let dense_per_lane = 1_000_000.0 / DENSE_US as f64;
        eprintln!(
            "C{lanes}: packed {}/{}; predicted {predicted:.1}, recorded {measured:.1} tok/s/lane",
            packed[lanes], boundaries[lanes]
        );
        assert!(
            predicted > dense_per_lane,
            "cohort {lanes}: {predicted:.1} tok/s/lane predicted against \
             {dense_per_lane:.1} dense"
        );
        assert!(
            (predicted - measured).abs() <= 0.15 * measured,
            "cohort {lanes}: {predicted:.1} tok/s/lane predicted against {measured:.1} \
             measured on the same rounds"
        );
    }
}

#[test]
fn expected_tokens_and_choose_unit_alpha_and_heap_fallback_parity() {
    // Bit-exact `powf(1.0)` equivalence across edge f64 values.
    let edge_curve = [0.0f64, -0.0, 0.25, 0.5, 0.999999, 1.0];
    let mut ref_sum = 0.0f64;
    for &p in &edge_curve {
        ref_sum += p.powf(1.0);
    }
    assert_eq!(
        expected_tokens(&edge_curve, edge_curve.len() + 1, 1.0).to_bits(),
        (1.0 + ref_sum).to_bits()
    );
    assert!(expected_tokens(&[f64::NAN], 2, 1.0).is_nan());

    // Exercise both inline (`<= 64` lanes, `<= 256` drafts) and heap fallback
    // (`70` lane slots > 64 with lanes `64..70` inactive so `u64` mask bits stay
    // in `0..64`, plus `448` drafts > 256) at alpha = 1.0 and alpha = 0.75.
    for &(n_lanes, alpha) in &[
        (32usize, 1.0f64),
        (32, 0.75),
        (64, 1.0),
        (70, 1.0),
        (70, 0.75),
    ] {
        let curves: Vec<Vec<f64>> = (0..n_lanes)
            .map(|i| {
                let base = (0.95 - (i as f64) * 0.008).max(0.05);
                (1..=7).map(|d| base.powi(d)).collect()
            })
            .collect();
        let lanes: Vec<LaneInput<'_>> = curves
            .iter()
            .enumerate()
            .map(|(i, c)| LaneInput {
                position: i,
                ceiling: if i < 64 { 8 } else { 0 },
                survival: c.as_slice(),
                skipped: (i % 4) as u32,
            })
            .collect();
        let shape = ShapeInput {
            batch: 64.min(n_lanes),
            width: 8,
            packed: 96,
            device_prefix: false,
            duration_us: Some(15_000),
        };
        let choice = choose(&shape, &lanes, alpha, 1.0, 0.001).expect("choice");
        assert_eq!(choice.lengths.len(), n_lanes);
        let total_rows: usize = choice.lengths.iter().sum();
        assert_eq!(total_rows, shape.packed);
        assert!(choice.expected_tokens > 0.0);
    }
}

#[test]
fn f64_total_key_matches_total_cmp_across_all_special_values() {
    let values = [
        f64::from_bits(0xFFFF_FFFF_FFFF_FFFF),
        f64::from_bits(0xFFF8_0000_0000_0001),
        f64::NEG_INFINITY,
        -1e308,
        -1.0,
        -0.5,
        -f64::MIN_POSITIVE,
        -f64::from_bits(1),
        -0.0,
        0.0,
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        0.25,
        0.5,
        1.0,
        1e308,
        f64::INFINITY,
        f64::from_bits(0x7FF8_0000_0000_0001),
        f64::from_bits(0x7FFF_FFFF_FFFF_FFFF),
    ];
    for &a in &values {
        for &b in &values {
            assert_eq!(
                f64_total_key(a).cmp(&f64_total_key(b)),
                a.total_cmp(&b),
                "total key mismatch for {a:?} vs {b:?}"
            );
        }
    }
}

#[test]
fn cohort_family_matches_choose_bit_exact_across_catalogue_and_edge_cases() {
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        rng
    };
    let catalogue_shapes: Vec<(usize, usize, usize)> =
        include_str!("../../../../fixtures/mtp-catalogue-72a332e7.txt")
            .lines()
            .filter_map(ember_core::mtp::SpecGraph::from_name)
            .filter(|g| g.width > 1 && g.drafts > 0)
            .map(|g| (g.batch, g.width, g.packed))
            .collect();

    for &(n_lanes, alpha, skip_mode) in &[
        (2usize, 1.0f64, 0u8),
        (4, 0.6, 1),
        (8, 1.0, 2),
        (16, 0.0, 1),
        (32, 0.6, 0),
        (32, 1.0, 1),
        (64, 1.5, 2),
        (72, 0.6, 1),
    ] {
        let max_drafts = 7usize;
        let curves: Vec<Vec<f64>> = (0..n_lanes)
            .map(|lane| {
                // Mix full-length curves, short curves, ties, 0.0, 1.0, and non-monotone shapes.
                let len = if lane % 9 == 0 { 3 } else { max_drafts };
                (0..len)
                    .map(|_| match next_u64() % 11 {
                        0 => 0.0,
                        1 => 1.0,
                        2 | 3 => 0.5,
                        v => (v as f64) * 0.09,
                    })
                    .collect()
            })
            .collect();
        let base_ceilings: Vec<usize> = (0..n_lanes)
            .map(|i| match i % 10 {
                0 => 0,
                1 => 1,
                _ => 2 + (i % 7),
            })
            .collect();
        let skipped: Vec<u32> = (0..n_lanes)
            .map(|i| match skip_mode {
                0 => 0,
                1 => (i % 3) as u32,
                _ => {
                    if i % 5 == 0 {
                        MAX_COHORT_SKIP_ROUNDS + 1
                    } else {
                        0
                    }
                }
            })
            .collect();
        let mut got_lengths = vec![0usize; n_lanes];
        for device_prefix in [true, false] {
            with_cohort_families(
                n_lanes,
                max_drafts,
                alpha,
                64.0,
                0.1,
                &base_ceilings,
                &skipped,
                device_prefix,
                !device_prefix,
                |pos, dst| {
                    let n = curves[pos].len().min(dst.len());
                    dst[..n].copy_from_slice(&curves[pos][..n]);
                    n
                },
                |pos, dst| {
                    let n = curves[pos].len().min(dst.len());
                    dst[..n].copy_from_slice(&curves[pos][..n]);
                    n
                },
                |f_fam, s_fam| {
                    let family = if device_prefix {
                        f_fam.unwrap()
                    } else {
                        s_fam.unwrap()
                    };
                    for (idx, &(batch, width, packed)) in catalogue_shapes.iter().enumerate() {
                        let duration_us = if idx % 17 == 0 {
                            None
                        } else {
                            Some(5_000 + 113 * (packed as u64) + (idx as u64) * 7)
                        };
                        let cap = width.min(packed.max(1));
                        let got = family.eval_shape(batch, cap, packed, duration_us);
                        let lane_inputs: Vec<LaneInput<'_>> = (0..n_lanes)
                            .map(|pos| LaneInput {
                                position: pos,
                                ceiling: base_ceilings[pos].min(cap),
                                survival: &curves[pos],
                                skipped: skipped[pos],
                            })
                            .collect();
                        let shape = ShapeInput {
                            batch,
                            width,
                            packed,
                            device_prefix,
                            duration_us,
                        };
                        let exp = choose(&shape, &lane_inputs, alpha, 64.0, 0.1);
                        match (got, exp) {
                            (Some(summary), Some(choice)) => {
                                family.write_last_lengths(device_prefix, &mut got_lengths);
                                assert_eq!(
                                    summary.mask, choice.mask,
                                    "mask mismatch n={n_lanes} alpha={alpha} dev={device_prefix} B={batch} P={packed}"
                                );
                                assert_eq!(
                                    got_lengths, choice.lengths,
                                    "lengths mismatch n={n_lanes} alpha={alpha} dev={device_prefix} B={batch} P={packed}"
                                );
                                assert_eq!(
                                    summary.expected_tokens.to_bits(),
                                    choice.expected_tokens.to_bits(),
                                    "expected_tokens bits mismatch n={n_lanes} alpha={alpha} dev={device_prefix} B={batch} P={packed}"
                                );
                                assert_eq!(summary.rate.duration_ns, choice.rate.duration_ns);
                                assert_eq!(
                                    summary.rate.score.to_bits(),
                                    choice.rate.score.to_bits(),
                                    "score bits mismatch n={n_lanes} alpha={alpha} dev={device_prefix} B={batch} P={packed}"
                                );
                            }
                            (None, None) => {}
                            _ => panic!(
                                "presence mismatch n={n_lanes} alpha={alpha} dev={device_prefix} B={batch} P={packed}"
                            ),
                        }
                    }
                },
            );
        }
    }
}

#[test]
fn f64_total_key_bijection_and_monotone_fast_path_match_reference() {
    let samples = [
        f64::NEG_INFINITY,
        -f64::MAX,
        -1.0,
        -f64::MIN_POSITIVE,
        f64::from_bits((1u64 << 63) | 1),
        -0.0,
        0.0,
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        0.5,
        1.0,
        64.0,
        f64::MAX,
        f64::INFINITY,
        f64::NAN,
        f64::from_bits(0xfff8_0000_0000_0001),
    ];
    for &v in &samples {
        let key = f64_total_key(v);
        assert_eq!(f64_from_total_key(key).to_bits(), v.to_bits());
    }
    assert_eq!(f64_total_key(f64::INFINITY), POS_INF_TOTAL_KEY);
    for &a in &samples {
        for &b in &samples {
            assert_eq!(
                f64_total_key(a).cmp(&f64_total_key(b)),
                a.total_cmp(&b),
                "order mismatch for {a:?} vs {b:?}"
            );
        }
    }

    // Verify ordered/monotone depth-major `ensure_ranked` fast path and
    // `fast_unit` power-of-two `output_token_value == 64.0` summation match
    // `choose` bit-for-bit on C32 with mixed ceilings and ties.
    let n_lanes = 32usize;
    let max_drafts = 7usize;
    let base_ceilings: Vec<usize> = (0..n_lanes).map(|i| 2 + i % 7).collect();
    let skipped = vec![0u32; n_lanes];
    let curve = [0.5_f64, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125];
    let mut got_lengths = vec![0usize; n_lanes];
    with_cohort_families(
        n_lanes,
        max_drafts,
        1.0,
        64.0,
        0.1,
        &base_ceilings,
        &skipped,
        true,
        false,
        |_pos, dst| {
            let n = curve.len().min(dst.len());
            dst[..n].copy_from_slice(&curve[..n]);
            n
        },
        |_pos, _dst| 0,
        |f_fam, _| {
            let family = f_fam.unwrap();
            for &(batch, packed) in &[
                (32, 32),
                (32, 33),
                (32, 39),
                (32, 65),
                (32, 128),
                (32, 256),
                (16, 32),
                (8, 24),
                (4, 13),
                (1, 5),
            ] {
                let cap = 8.min(packed.max(1));
                let duration_us = Some(5_000 + 100 * packed as u64);
                let got = family
                    .eval_shape(batch, cap, packed, duration_us)
                    .expect("shape evaluates");
                family.write_last_lengths(true, &mut got_lengths);
                let lane_inputs: Vec<LaneInput<'_>> = (0..n_lanes)
                    .map(|pos| LaneInput {
                        position: pos,
                        ceiling: base_ceilings[pos].min(cap),
                        survival: &curve,
                        skipped: 0,
                    })
                    .collect();
                let exp = choose(
                    &ShapeInput {
                        batch,
                        width: 8,
                        packed,
                        device_prefix: true,
                        duration_us,
                    },
                    &lane_inputs,
                    1.0,
                    64.0,
                    0.1,
                )
                .expect("reference evaluates");
                assert_eq!(got.mask, exp.mask);
                assert_eq!(got.active_count, exp.mask.count_ones());
                assert_eq!(got_lengths, exp.lengths);
                assert_eq!(got.expected_tokens.to_bits(), exp.expected_tokens.to_bits());
                assert_eq!(got.rate.score.to_bits(), exp.rate.score.to_bits());
            }
        },
    );
}

/// Verbatim pre-change `choose` reference oracle for randomized differential testing.
fn legacy_choose_reference(
    shape: &ShapeInput,
    lanes: &[LaneInput<'_>],
    alpha: f64,
    output_token_value: f64,
    decode_age_price: f64,
) -> Option<Choice> {
    if lanes.is_empty() || shape.batch == 0 || shape.width == 0 {
        return None;
    }
    #[derive(Clone, Copy)]
    struct Offer {
        lane: usize,
        ceiling: usize,
        verified: usize,
        wait: f64,
        priority: f64,
    }
    let wall_ms = shape.duration_us.unwrap_or(0) as f64 / 1_000.0;
    let age_price_per_wait = decode_age_price * wall_ms;
    let unit_alpha = alpha == 1.0;
    let mut offers: Vec<Offer> = Vec::with_capacity(lanes.len());
    for (i, lane) in lanes.iter().enumerate() {
        let ceiling = lane.ceiling.min(shape.width);
        if ceiling == 0 {
            continue;
        }
        let wait = f64::from(lane.skipped);
        let priority = if lane.skipped < MAX_COHORT_SKIP_ROUNDS {
            let yield_at_ceiling = expected_tokens(lane.survival, ceiling, alpha);
            output_token_value * yield_at_ceiling + decode_age_price * (wall_ms * wait)
        } else {
            f64::INFINITY
        };
        offers.push(Offer {
            lane: i,
            ceiling,
            verified: ceiling,
            wait,
            priority,
        });
    }
    if offers.is_empty() {
        return None;
    }
    offers.sort_unstable_by(|a, b| {
        b.priority
            .total_cmp(&a.priority)
            .then_with(|| lanes[a.lane].position.cmp(&lanes[b.lane].position))
            .then_with(|| a.lane.cmp(&b.lane))
    });
    offers.truncate(shape.batch);
    let rows = offers.iter().map(|o| o.ceiling).sum::<usize>();
    if shape.packed <= offers.len() {
        for o in &mut offers {
            o.verified = 1;
        }
    } else if rows > shape.packed {
        let mut drafts: Vec<(f64, usize, usize, usize)> = Vec::with_capacity(rows - offers.len());
        for (offer, o) in offers.iter_mut().enumerate() {
            o.verified = 1;
            let curve = lanes[o.lane].survival;
            for depth in 0..o.ceiling - 1 {
                let raw = curve.get(depth).copied().unwrap_or(0.0);
                let marginal = if unit_alpha { raw } else { raw.powf(alpha) };
                drafts.push((marginal, depth, o.lane, offer));
            }
        }
        let available = shape.packed.saturating_sub(offers.len());
        drafts.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        for &(_, _, _, offer) in drafts.iter().take(available) {
            offers[offer].verified += 1;
        }
    }
    let mut lengths = vec![0; lanes.len()];
    let mut mask = LaneMask::EMPTY;
    let mut expected_tokens_sum = 0.0;
    let mut value = 0.0;
    for o in &offers {
        mask.set(o.lane);
        lengths[o.lane] = if shape.device_prefix {
            o.ceiling
        } else {
            o.verified
        };
        let curve = lanes[o.lane].survival;
        let expected_one = expected_tokens(curve, o.verified, 1.0);
        expected_tokens_sum += expected_one;
        value += if o.priority.is_infinite() {
            o.priority
        } else {
            let ranked = if unit_alpha {
                expected_one
            } else {
                expected_tokens(curve, o.verified, alpha)
            };
            output_token_value * ranked + age_price_per_wait * o.wait
        };
    }
    Some(Choice {
        mask,
        lengths,
        expected_tokens: expected_tokens_sum,
        rate: ValueRate::new(
            shape.duration_us.unwrap_or(0).saturating_mul(1_000),
            value,
            decode_age_price,
        ),
    })
}

#[test]
fn wide_cohort_family_and_choose_match_verbatim_reference_c4_to_c512() {
    let mut rng: u64 = 0x5EED_C0DE_2048_1213;
    let mut next_u64 = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    for &n_lanes in &[4usize, 16, 32, 64, 65, 128, 256, 512] {
        let max_drafts = 7usize;
        let mut forecast_curves: Vec<[f64; 7]> = Vec::with_capacity(n_lanes);
        let mut survival_curves: Vec<[f64; 7]> = Vec::with_capacity(n_lanes);
        let mut base_ceilings = Vec::with_capacity(n_lanes);
        let mut skipped = Vec::with_capacity(n_lanes);
        for i in 0..n_lanes {
            let p_f = ((next_u64() % 19) as f64) / 20.0;
            let p_s = ((next_u64() % 19) as f64) / 20.0;
            let mut fc = [0.0f64; 7];
            let mut sc = [0.0f64; 7];
            let mut acc_f = 1.0;
            let mut acc_s = 1.0;
            for d in 0..7 {
                acc_f *= p_f;
                acc_s *= p_s;
                fc[d] = if (i + d) % 47 == 0 {
                    0.0
                } else if (i + d) % 89 == 0 {
                    1.0
                } else {
                    acc_f
                };
                sc[d] = if (i + d) % 53 == 0 { 0.0 } else { acc_s };
            }
            forecast_curves.push(fc);
            survival_curves.push(sc);
            base_ceilings.push(if i % 23 == 0 {
                0
            } else {
                1 + (next_u64() as usize % 8)
            });
            skipped.push(match next_u64() % 7 {
                0 => MAX_COHORT_SKIP_ROUNDS,
                1 => 1,
                _ => 0,
            });
        }

        let shapes: Vec<(usize, usize, usize, bool, Option<u64>)> = vec![
            // Small partial cohorts first (exercise local small-cohort path before `ensure_ranked`)
            (1, 8, 5, true, Some(1_100)),
            (4, 5, 11, false, Some(2_200)),
            (8, 8, 24, true, Some(3_300)),
            (16, 8, 48, false, Some(4_400)),
            (32, 8, 96, true, Some(6_500)),
            (64, 8, 192, false, Some(9_000)),
            // Full-wave and wide shapes (exercise wide TLS `ensure_ranked` and incremental resume)
            (n_lanes, 8, n_lanes, true, Some(10_000)),
            (n_lanes, 8, (n_lanes * 3) / 2, true, Some(12_000)),
            (n_lanes, 8, n_lanes * 3, false, Some(16_000)),
            (n_lanes, 8, n_lanes * 5, true, Some(22_000)),
            (n_lanes, 8, n_lanes * 8, false, None),
        ];

        for &alpha in &[0.0_f64, 0.5, 1.0, 1.75] {
            for &(need_f, need_s) in &[(true, false), (false, true), (true, true)] {
                let mut got_lengths = vec![0usize; n_lanes];
                with_cohort_families(
                    n_lanes,
                    max_drafts,
                    alpha,
                    64.0,
                    0.1,
                    &base_ceilings,
                    &skipped,
                    need_f,
                    need_s,
                    |pos, dst| {
                        let c = &forecast_curves[pos];
                        let n = c.len().min(dst.len());
                        dst[..n].copy_from_slice(&c[..n]);
                        n
                    },
                    |pos, dst| {
                        let c = &survival_curves[pos];
                        let n = c.len().min(dst.len());
                        dst[..n].copy_from_slice(&c[..n]);
                        n
                    },
                    |mut f_fam, mut s_fam| {
                        for &(batch, width, packed, dev, dur) in &shapes {
                            if (dev && !need_f) || (!dev && !need_s) {
                                continue;
                            }
                            let cap = width.min(max_drafts + 1).min(packed.max(1));
                            let fam = if dev {
                                f_fam.as_deref_mut().unwrap()
                            } else {
                                s_fam.as_deref_mut().unwrap()
                            };
                            let got = fam.eval_shape(batch, cap, packed, dur);
                            let curves = if dev {
                                &forecast_curves
                            } else {
                                &survival_curves
                            };
                            let lane_inputs: Vec<LaneInput<'_>> = (0..n_lanes)
                                .map(|pos| LaneInput {
                                    position: pos,
                                    ceiling: base_ceilings[pos].min(cap),
                                    survival: &curves[pos],
                                    skipped: skipped[pos],
                                })
                                .collect();
                            let shape_in = ShapeInput {
                                batch,
                                width,
                                packed,
                                device_prefix: dev,
                                duration_us: dur,
                            };
                            let exp =
                                legacy_choose_reference(&shape_in, &lane_inputs, alpha, 64.0, 0.1);
                            let got_choose = choose(&shape_in, &lane_inputs, alpha, 64.0, 0.1);
                            match (got, exp, got_choose) {
                                (Some(g), Some(e), Some(gc)) => {
                                    fam.write_last_lengths(dev, &mut got_lengths);
                                    assert_eq!(
                                        g.mask, e.mask,
                                        "n={n_lanes} a={alpha} B={batch} P={packed}"
                                    );
                                    assert_eq!(g.active_count, e.mask.count_ones());
                                    assert_eq!(got_lengths, e.lengths);
                                    assert_eq!(
                                        g.expected_tokens.to_bits(),
                                        e.expected_tokens.to_bits(),
                                        "expected_tokens mismatch n={n_lanes} a={alpha} B={batch} P={packed}"
                                    );
                                    assert_eq!(
                                        g.rate.score.to_bits(),
                                        e.rate.score.to_bits(),
                                        "rate mismatch n={n_lanes} a={alpha} B={batch} P={packed}"
                                    );
                                    assert_eq!(gc.mask, e.mask);
                                    assert_eq!(gc.lengths, e.lengths);
                                    assert_eq!(
                                        gc.expected_tokens.to_bits(),
                                        e.expected_tokens.to_bits()
                                    );
                                    assert_eq!(gc.rate.score.to_bits(), e.rate.score.to_bits());
                                }
                                (None, None, None) => {}
                                _ => panic!(
                                    "presence mismatch n={n_lanes} a={alpha} B={batch} P={packed}"
                                ),
                            }
                        }
                    },
                );
            }
        }
    }
}

#[test]
fn wide_cohort_tls_reuses_buffers_and_handles_reentrancy() {
    let n_lanes = 256usize;
    let max_drafts = 7usize;
    let base_ceilings = vec![8usize; n_lanes];
    let skipped = vec![0u32; n_lanes];
    let curves: Vec<[f64; 7]> = (0..n_lanes)
        .map(|i| {
            let p = 0.2 + ((i % 15) as f64) * 0.05;
            [
                p,
                p * p,
                p.powi(3),
                p.powi(4),
                p.powi(5),
                p.powi(6),
                p.powi(7),
            ]
        })
        .collect();

    // Warm up TLS buffers at n=256 (dual family + wide rank + wide choose).
    let run_wide = || -> (usize, usize, u64) {
        with_cohort_families(
            n_lanes,
            max_drafts,
            1.0,
            64.0,
            0.1,
            &base_ceilings,
            &skipped,
            true,
            true,
            |pos, dst| {
                dst.copy_from_slice(&curves[pos]);
                7
            },
            |pos, dst| {
                dst.copy_from_slice(&curves[(pos + 3) % n_lanes]);
                7
            },
            |f_fam, s_fam| {
                let f = f_fam.unwrap();
                let s = s_fam.unwrap();
                let sum_f = f.eval_shape(256, 8, 768, Some(15_000)).unwrap();
                let sum_s = s.eval_shape(256, 8, 768, Some(16_000)).unwrap();
                (
                    f.plain_prefix.as_ptr() as usize,
                    s.plain_prefix.as_ptr() as usize,
                    sum_f.expected_tokens.to_bits() ^ sum_s.expected_tokens.to_bits(),
                )
            },
        )
    };
    let (f_ptr_1, s_ptr_1, hash_1) = run_wide();
    let (f_ptr_2, s_ptr_2, hash_2) = run_wide();
    assert_eq!(
        f_ptr_1, f_ptr_2,
        "forecast TLS plain_prefix must be reused without realloc"
    );
    assert_eq!(
        s_ptr_1, s_ptr_2,
        "survival TLS plain_prefix must be reused without realloc"
    );
    assert_eq!(hash_1, hash_2);

    // Verify re-entrant `with_cohort_families` + `choose` inside an active TLS borrow
    // degrades cleanly to local scratch without panicking and matches bit-for-bit.
    let nested_hash = with_cohort_families(
        n_lanes,
        max_drafts,
        1.0,
        64.0,
        0.1,
        &base_ceilings,
        &skipped,
        true,
        true,
        |pos, dst| {
            dst.copy_from_slice(&curves[pos]);
            7
        },
        |pos, dst| {
            dst.copy_from_slice(&curves[(pos + 3) % n_lanes]);
            7
        },
        |_, _| {
            let (_, _, inner_hash) = run_wide();
            let lane_inputs: Vec<LaneInput<'_>> = (0..n_lanes)
                .map(|pos| LaneInput {
                    position: pos,
                    ceiling: 8,
                    survival: &curves[pos],
                    skipped: 0,
                })
                .collect();
            let shape_in = ShapeInput {
                batch: 256,
                width: 8,
                packed: 768,
                device_prefix: true,
                duration_us: Some(15_000),
            };
            let c1 = choose(&shape_in, &lane_inputs, 0.75, 64.0, 0.1).unwrap();
            let c2 = legacy_choose_reference(&shape_in, &lane_inputs, 0.75, 64.0, 0.1).unwrap();
            assert_eq!(c1.expected_tokens.to_bits(), c2.expected_tokens.to_bits());
            assert_eq!(c1.rate.score.to_bits(), c2.rate.score.to_bits());
            inner_hash
        },
    );
    assert_eq!(nested_hash, hash_1);
}

#[test]
#[ignore = "release-only host microbenchmark for copied-binary A/B verification"]
fn bench_mtp_cohort_c64_to_c512_scaling() {
    use std::hint::black_box;
    use std::time::Instant;

    fn fnv_mix(h: u64, x: u64) -> u64 {
        (h ^ x).wrapping_mul(0x1000_0000_01b3)
    }

    let make_curves = |n: usize| -> Vec<[f64; 7]> {
        let mut rng = 0xCAFE_BABE_1234_5678u64 ^ (n as u64);
        (0..n)
            .map(|_| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let p = 0.25 + ((rng % 70) as f64) / 100.0;
                [
                    p,
                    p * p,
                    p.powi(3),
                    p.powi(4),
                    p.powi(5),
                    p.powi(6),
                    p.powi(7),
                ]
            })
            .collect()
    };

    let run_family_case = |label: &str,
                           n_lanes: usize,
                           dual: bool,
                           alpha: f64,
                           shapes: &[(usize, usize, bool)],
                           iters: usize| {
        let fc = make_curves(n_lanes);
        let sc = make_curves(n_lanes);
        let ceilings = vec![8usize; n_lanes];
        let skipped = vec![0u32; n_lanes];
        let eval_once = || -> u64 {
            with_cohort_families(
                n_lanes,
                7,
                alpha,
                64.0,
                0.1,
                &ceilings,
                &skipped,
                true,
                dual,
                |pos, dst| {
                    dst.copy_from_slice(&fc[pos]);
                    7
                },
                |pos, dst| {
                    dst.copy_from_slice(&sc[pos]);
                    7
                },
                |mut f_fam, mut s_fam| {
                    let mut h = 0xcbf2_9ce4_8422_2325u64;
                    for &(batch, packed, dev) in shapes {
                        let fam = if dev {
                            f_fam.as_deref_mut().unwrap()
                        } else {
                            s_fam.as_deref_mut().unwrap()
                        };
                        if let Some(s) = fam.eval_shape(batch, 8, packed, Some(12_000)) {
                            h = fnv_mix(h, s.expected_tokens.to_bits());
                            h = fnv_mix(h, s.rate.score.to_bits());
                            h = fnv_mix(h, u64::from(s.active_count));
                        }
                    }
                    h
                },
            )
        };
        let hash = eval_once();
        for _ in 0..32 {
            black_box(eval_once());
        }
        let start = Instant::now();
        let mut acc = 0u64;
        for _ in 0..iters {
            acc ^= black_box(eval_once());
        }
        let us = start.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!("BENCH {label}: {us:.3} us/wave hash=0x{hash:016x} sink=0x{acc:016x}");
    };

    run_family_case(
        "dual_c32_sweep",
        32,
        true,
        1.0,
        &[
            (32, 64, true),
            (32, 128, true),
            (32, 64, false),
            (32, 128, false),
        ],
        4_000,
    );
    run_family_case(
        "dual_c64_sweep",
        64,
        true,
        1.0,
        &[
            (64, 128, true),
            (64, 256, true),
            (64, 128, false),
            (64, 256, false),
        ],
        2_000,
    );
    run_family_case(
        "single_c128_sweep",
        128,
        false,
        1.0,
        &[(128, 256, true), (128, 512, true), (128, 768, true)],
        2_000,
    );
    run_family_case(
        "single_c256_sweep",
        256,
        false,
        1.0,
        &[(256, 512, true), (256, 1024, true), (256, 1536, true)],
        1_000,
    );
    run_family_case(
        "single_c512_sweep",
        512,
        false,
        1.0,
        &[(512, 1024, true), (512, 2048, true), (512, 3072, true)],
        600,
    );
    run_family_case(
        "dual_c256_sweep",
        256,
        true,
        1.0,
        &[
            (256, 512, true),
            (256, 1024, true),
            (256, 512, false),
            (256, 1024, false),
        ],
        800,
    );
    run_family_case(
        "partial_b32_of_c512",
        512,
        false,
        1.0,
        &[(32, 96, true), (32, 128, true)],
        1_500,
    );
    // Benchmark `choose` wide non-unit alpha (3x powf -> 1x cached + TLS).
    let fc512 = make_curves(512);
    let lane_inputs: Vec<LaneInput<'_>> = (0..512)
        .map(|pos| LaneInput {
            position: pos,
            ceiling: 8,
            survival: &fc512[pos],
            skipped: 0,
        })
        .collect();
    let shape_in = ShapeInput {
        batch: 512,
        width: 8,
        packed: 1536,
        device_prefix: true,
        duration_us: Some(18_000),
    };
    let c_once = choose(&shape_in, &lane_inputs, 0.75, 64.0, 0.1).unwrap();
    let c_hash = fnv_mix(
        c_once.expected_tokens.to_bits(),
        c_once.rate.score.to_bits(),
    );
    for _ in 0..32 {
        black_box(choose(&shape_in, &lane_inputs, 0.75, 64.0, 0.1));
    }
    let start = Instant::now();
    let mut sink = 0u64;
    for _ in 0..600 {
        let c = black_box(choose(&shape_in, &lane_inputs, 0.75, 64.0, 0.1)).unwrap();
        sink ^= c.expected_tokens.to_bits();
    }
    let us = start.elapsed().as_secs_f64() * 1e6 / 600.0;
    eprintln!(
        "BENCH choose_c512_pow_alpha: {us:.3} us/wave hash=0x{c_hash:016x} sink=0x{sink:016x}"
    );
}
