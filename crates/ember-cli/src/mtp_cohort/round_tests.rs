//! Deterministic property tests for the bounded whole-wave round planner.
//!
//! These are unit tests of the pure planner (`super`), not of the serving
//! boundary. Every timing is a fixture input; no test claims a device receipt.

use super::*;

fn curve(probability: f64, depth: usize) -> Vec<f64> {
    (0..depth)
        .map(|position| probability.powi(position as i32 + 1))
        .collect()
}

fn repeated_curves(probability: f64, depth: usize, lanes: usize) -> Vec<Vec<f64>> {
    (0..lanes).map(|_| curve(probability, depth)).collect()
}

/// One lane's expected emitted tokens at `depth` verification rows:
/// `1 + sum(p^k, k=1..depth-1)`.
fn expected(probability: f64, depth: usize) -> f64 {
    1.0 + (1..depth)
        .map(|position| probability.powi(position as i32))
        .sum::<f64>()
}

fn wave_lane<'a>(curve: &'a [f64], ceiling: usize) -> WaveLane<'a> {
    WaveLane {
        ceiling,
        forecast: curve,
        survival: curve,
        skipped: 0,
        width_one: false,
        speculable: true,
    }
}

fn lanes<'a>(curves: &'a [Vec<f64>], ceiling: usize) -> Vec<WaveLane<'a>> {
    curves
        .iter()
        .map(|curve| wave_lane(curve.as_slice(), ceiling))
        .collect()
}

fn shape(
    batch: usize,
    width: usize,
    packed: usize,
    device_prefix: bool,
    measured_us: Option<u64>,
) -> WaveShape {
    WaveShape {
        batch,
        width,
        packed,
        drafts: width.saturating_sub(1),
        device_prefix,
        measured_us,
        samples: measured_us.map_or(0, |_| crate::mtp_serve::ROUND_COST_MIN_SAMPLES),
        seeded_from: None,
    }
}

fn no_dense(lanes: usize) -> Vec<Option<u64>> {
    vec![None; lanes + 1]
}

fn input<'a, 'curve>(
    lanes: &'a [WaveLane<'curve>],
    shapes: &'a [WaveShape],
    dense_us: &'a [Option<u64>],
    allow_dense_complement: bool,
) -> WaveInput<'a, 'curve> {
    WaveInput {
        pricing: None,
        lanes,
        shapes,
        dense_us,
        allow_dense_complement,
        alpha: 1.0,
        output_token_value: 64.0,
        decode_age_price: 0.1,
        force_after: MAX_COHORT_SKIP_ROUNDS,
    }
}

fn input_with_alpha<'a, 'curve>(
    lanes: &'a [WaveLane<'curve>],
    shapes: &'a [WaveShape],
    dense_us: &'a [Option<u64>],
    allow_dense_complement: bool,
    alpha: f64,
) -> WaveInput<'a, 'curve> {
    WaveInput {
        alpha,
        ..input(lanes, shapes, dense_us, allow_dense_complement)
    }
}

fn coverage(groups: &[Group]) -> LaneMask {
    groups
        .iter()
        .fold(LaneMask::EMPTY, |mask, group| mask | group.mask)
}

/// Eight, sixteen and thirty-two live lanes all get one complete packed
/// partition: no lane is left out, and the price is the sum of the groups' own
/// measured walls. These are the widths nobody has designed (the ticket's
/// 8/16/32), and this pins the all-lane denominator.
#[test]
fn a_complete_sweep_prices_eight_sixteen_and_thirty_two_lanes() {
    for lanes in [8usize, 16, 32] {
        let base = curve(0.9, 8);
        let curves: Vec<Vec<f64>> = (0..lanes).map(|_| base.clone()).collect();
        let wave: Vec<WaveLane<'_>> = curves
            .iter()
            .map(|curve| wave_lane(curve.as_slice(), 8))
            .collect();
        let shapes = [
            shape(8, 8, 64, true, Some(10_000)),
            shape(8, 1, 8, true, Some(5_000)),
        ];
        let dense = no_dense(lanes);
        let plan =
            plan_round(&input(&wave, &shapes, &dense, false)).expect("a complete partition plans");
        assert!(!plan.dense);
        assert_eq!(plan.groups.len(), lanes / 8);
        let mut mask = LaneMask::EMPTY;
        for group in &plan.groups {
            assert_eq!(group.kind, GroupKind::Packed);
            assert_eq!(group.shape, Some(0));
            mask |= group.mask;
        }
        assert_eq!(mask, (1u64 << lanes) - 1, "{lanes} lanes covered once");
        let per_lane = expected(0.9, 8);
        assert!((plan.expected_tokens - lanes as f64 * per_lane).abs() < 1e-9);
        assert_eq!(plan.serial_us, Some((lanes / 8) as u64 * 10_000));
        assert!(!plan.exploration);
    }
}

/// The local subset price is not the wave price: a one-row shape serves the
/// best lane at 935 tok/s locally, but its width-one remainder drags the whole
/// wave below the four-row shape's 666 tok/s. The complete sweep must take the
/// wider shape.
#[test]
fn the_plan_prices_every_lane_not_the_fastest_subset() {
    let curves = [curve(0.9, 8), curve(0.4, 8), curve(0.4, 8), curve(0.4, 8)];
    let wave = lanes(&curves, 8);
    let shapes = [
        shape(1, 8, 8, true, Some(6_000)),
        shape(4, 8, 32, true, Some(10_000)),
        shape(4, 1, 4, true, Some(8_000)),
    ];
    let dense = no_dense(4);
    let plan = plan_round(&input(&wave, &shapes, &dense, true)).expect("a plan");
    assert_eq!(plan.groups.len(), 1, "{:?}", plan.groups);
    assert_eq!(plan.groups[0].kind, GroupKind::Packed);
    assert_eq!(plan.groups[0].shape, Some(1));
    assert_eq!(plan.groups[0].mask, 0b1111);
    let high = expected(0.9, 8);
    let low = expected(0.4, 8);
    let narrow_local = high * 1e6 / 6_000.0;
    let narrow_wave = (high + 3.0) * 1e6 / (6_000.0 + 8_000.0);
    let wide_wave = (high + 3.0 * low) * 1e6 / 10_000.0;
    assert!(
        narrow_local > narrow_wave,
        "the fastest local subset is not the wave price"
    );
    assert!(
        wide_wave > narrow_wave,
        "the wider shape prices the whole wave"
    );
    assert!((plan.expected_tokens - (high + 3.0 * low)).abs() < 1e-9);
    assert!((plan.rate - wide_wave).abs() < 1e-6);
}

/// Two accepting lanes pack into one two-row shape; the two low-acceptance
/// lanes continue at width one. Packing all four would run a second group for
/// 2.22 tokens, so the complete mixed plan wins on total serial wall.
#[test]
fn a_mixed_cohort_packs_the_accepting_pair_and_continues_the_rest() {
    let curves = [curve(0.9, 8), curve(0.9, 8), curve(0.1, 8), curve(0.1, 8)];
    let wave = lanes(&curves, 8);
    let shapes = [
        shape(2, 8, 8, true, Some(12_000)),
        shape(2, 1, 2, true, Some(7_000)),
    ];
    let dense = no_dense(4);
    let plan = plan_round(&input(&wave, &shapes, &dense, true)).expect("a plan");
    assert!(!plan.dense);
    assert_eq!(plan.groups.len(), 2, "{:?}", plan.groups);
    assert_eq!(plan.groups[0].kind, GroupKind::Packed);
    assert_eq!(plan.groups[0].mask, 0b0011);
    assert_eq!(plan.groups[1].kind, GroupKind::WidthOne);
    assert_eq!(plan.groups[1].mask, 0b1100);
    let high_pair = 2.0 * expected(0.9, 4);
    assert!((plan.groups[0].expected_tokens - high_pair).abs() < 1e-9);
    assert!((plan.expected_tokens - (high_pair + 2.0)).abs() < 1e-9);
    assert_eq!(plan.serial_us, Some(19_000));
    assert!((plan.rate - (high_pair + 2.0) * 1e6 / 19_000.0).abs() < 1e-6);
}

/// The wait bound is the packed priority's first term: a lane that has waited
/// two rounds goes into the cohort ahead of every better forecast, even one
/// whose curve never accepts. The complete partition already guarantees it
/// advances; the forced prefix gives it the speculative round.
#[test]
fn a_lane_at_the_wait_bound_goes_first_in_the_packed_cohort() {
    let curves = [curve(0.0, 8), curve(0.9, 8), curve(0.05, 8), curve(0.05, 8)];
    let mut wave = lanes(&curves, 8);
    wave[0].skipped = MAX_COHORT_SKIP_ROUNDS;
    let shapes = [
        shape(2, 8, 16, true, Some(20_000)),
        shape(4, 1, 4, true, Some(18_000)),
    ];
    let dense = no_dense(4);
    let plan = plan_round(&input(&wave, &shapes, &dense, true)).expect("a plan");
    assert_eq!(plan.groups.len(), 2, "{:?}", plan.groups);
    assert_eq!(plan.groups[0].kind, GroupKind::Packed);
    assert_eq!(plan.groups[0].mask, 0b0011);
    assert!(
        plan.groups[0].mask.contains(0),
        "the starved lane is in the cohort"
    );
    assert_eq!(plan.groups[1].kind, GroupKind::WidthOne);
    assert_eq!(plan.groups[1].mask, 0b1100);
    let packed = expected(0.0, 8) + expected(0.9, 8);
    assert!((plan.groups[0].expected_tokens - packed).abs() < 1e-9);
    assert!((plan.expected_tokens - (packed + 2.0)).abs() < 1e-9);
    assert_eq!(plan.serial_us, Some(38_000));
}

/// A short packed prefix leaves the forced lanes beyond it on the width-one
/// continuation, never in the optional dense complement. The complement's tail
/// is bounded by the forced count, so a demotion cannot drop a starved lane's
/// sidecar.
#[test]
fn a_short_packed_prefix_keeps_forced_lanes_out_of_the_dense_complement() {
    let curves = repeated_curves(0.0, 8, 4);
    let mut wave = lanes(&curves, 8);
    for lane in &mut wave[..3] {
        lane.skipped = MAX_COHORT_SKIP_ROUNDS;
    }
    let shapes = [
        shape(2, 8, 16, true, Some(10_000)),
        shape(2, 1, 2, true, Some(1_000)),
    ];
    let mut dense = no_dense(4);
    dense[1] = Some(1_000);
    let wave_input = input(&wave, &shapes, &dense, true);
    let stats = Stats::of(&wave_input);
    let width_one = WidthOne::new(&wave_input, 4);
    let groups = with_scratch(&wave_input, |scratch| {
        build_groups(
            &wave_input,
            stats,
            &width_one,
            Candidate::Packed {
                primary: 0,
                count: 1,
                extra_dense: 1,
            },
            scratch,
        )
    })
    .expect("a short packed prefix still builds");
    assert_eq!(groups.len(), 3, "{groups:?}");
    assert_eq!(groups[0].kind, GroupKind::Dense);
    assert_eq!(groups[0].mask, 0b1000, "only the unforced tail is demoted");
    assert_eq!(groups[1].kind, GroupKind::Packed);
    assert_eq!(groups[1].mask, 0b0001);
    assert_eq!(groups[2].kind, GroupKind::WidthOne);
    assert_eq!(groups[2].mask, 0b0110, "the forced lanes stay at width one");
    assert_eq!(coverage(&groups), 0b1111);
}

/// The deliberate whole-wave dense step wins when the measured packed shape is
/// slower per emitted token. It carries every lane, so it is the real demotion
/// decision, not a substitute width-one round.
#[test]
fn the_whole_wave_dense_step_wins_when_packing_prices_below_it() {
    let curves = repeated_curves(0.1, 8, 4);
    let wave = lanes(&curves, 8);
    let shapes = [
        shape(4, 1, 4, true, Some(9_000)),
        shape(4, 8, 32, true, Some(26_760)),
    ];
    let mut dense = no_dense(4);
    dense[4] = Some(8_780);
    let plan = plan_round(&input(&wave, &shapes, &dense, true)).expect("a plan");
    assert!(plan.dense);
    assert_eq!(plan.groups.len(), 1);
    assert_eq!(plan.groups[0].kind, GroupKind::Dense);
    assert_eq!(plan.groups[0].mask, 0b1111);
    assert_eq!(plan.groups[0].lengths, vec![1, 1, 1, 1]);
    assert_eq!(plan.expected_tokens, 4.0);
    assert_eq!(plan.serial_us, Some(8_780));
    assert!((plan.rate - 4.0 * 1e6 / 8_780.0).abs() < 1e-6);

    // A wave with no sidecar at all has only the deliberate dense plan.
    let curves = repeated_curves(0.5, 8, 2);
    let mut wave = lanes(&curves, 8);
    for lane in &mut wave {
        lane.speculable = false;
    }
    let shapes = [
        shape(2, 8, 16, true, Some(10_000)),
        shape(2, 1, 2, true, Some(8_000)),
    ];
    let mut dense = no_dense(2);
    dense[2] = Some(8_780);
    let plan = plan_round(&input(&wave, &shapes, &dense, true)).expect("a plan");
    assert!(plan.dense);
    assert_eq!(plan.groups.len(), 1);
    assert_eq!(plan.groups[0].kind, GroupKind::Dense);
    assert_eq!(plan.groups[0].mask, 0b11);
    assert_eq!(plan.expected_tokens, 2.0);
}

/// A device-prefix shape is priced inside its `P` rows even though it stages
/// every lane's ceiling; four lanes on a seven-row graph expect
/// `4 pending + 3 accepted drafts`.
#[test]
fn a_device_prefix_group_is_priced_inside_its_rows() {
    let curves = repeated_curves(0.9, 8, 4);
    let wave = lanes(&curves, 8);
    let shapes = [shape(4, 8, 7, true, Some(26_760))];
    let dense = no_dense(4);
    let plan = plan_round(&input(&wave, &shapes, &dense, true)).expect("a plan");
    assert_eq!(plan.groups.len(), 1);
    assert_eq!(plan.groups[0].kind, GroupKind::Packed);
    assert_eq!(plan.groups[0].mask, 0b1111);
    // The lane ceiling is capped by `P`, so a seven-row graph stages seven
    // rows per lane; the priced rows inside `P` are `[2, 2, 2, 1]`.
    assert_eq!(plan.groups[0].lengths, vec![7, 7, 7, 7]);
    assert!((plan.groups[0].expected_tokens - 6.7).abs() < 1e-9);
    assert_eq!(plan.expected_tokens, plan.groups[0].expected_tokens);
}

/// A host-allocated shape stages the allocation, not the ceiling: the steeper
/// curve gets eight rows and the flatter one two out of ten.
#[test]
fn a_host_allocated_group_stages_the_allocation() {
    let curves = [curve(0.25, 8), curve(0.75, 8)];
    let wave = lanes(&curves, 8);
    let shapes = [shape(2, 8, 10, false, Some(10_000))];
    let dense = no_dense(2);
    let plan = plan_round(&input(&wave, &shapes, &dense, true)).expect("a plan");
    assert_eq!(plan.groups.len(), 1);
    assert_eq!(plan.groups[0].kind, GroupKind::Packed);
    assert_eq!(plan.groups[0].lengths, vec![2, 8]);
    assert_eq!(plan.groups[0].lengths.iter().sum::<usize>(), 10);
    let priced = expected(0.25, 2) + expected(0.75, 8);
    assert!((plan.groups[0].expected_tokens - priced).abs() < 1e-9);
}

/// A device-prefix shape ranks lanes from `forecast` and a host-allocated shape
/// ranks them from `survival`; the same two lanes therefore put different lanes
/// first in the packed order.
#[test]
fn per_lane_forecast_and_survival_are_separate_inputs() {
    let forecast = [curve(0.9, 8), curve(0.1, 8)];
    let survival = [curve(0.1, 8), curve(0.9, 8)];
    let wave = [
        WaveLane {
            ceiling: 8,
            forecast: forecast[0].as_slice(),
            survival: survival[0].as_slice(),
            skipped: 0,
            width_one: false,
            speculable: true,
        },
        WaveLane {
            ceiling: 8,
            forecast: forecast[1].as_slice(),
            survival: survival[1].as_slice(),
            skipped: 0,
            width_one: false,
            speculable: true,
        },
    ];
    let device_shapes = [
        shape(1, 8, 8, true, Some(6_000)),
        shape(2, 1, 2, true, Some(7_000)),
    ];
    let host_shapes = [
        shape(1, 8, 8, false, Some(6_000)),
        shape(2, 1, 2, true, Some(7_000)),
    ];
    let dense = no_dense(2);
    let device =
        plan_round(&input(&wave, &device_shapes, &dense, true)).expect("a device-prefix plan");
    let host =
        plan_round(&input(&wave, &host_shapes, &dense, true)).expect("a host-allocated plan");
    assert_eq!(device.groups[0].kind, GroupKind::Packed);
    assert_eq!(device.groups[0].mask, 0b01, "device forecast picks lane 0");
    assert_eq!(host.groups[0].kind, GroupKind::Packed);
    assert_eq!(host.groups[0].mask, 0b10, "survival picks lane 1");
}

/// A shape below the sample gate is the reference's optimistic exploration
/// candidate: `None` and a zero measurement both mean "no divisor", so the
/// plan is chosen to be measured next round and reports no serial wall.
#[test]
fn an_unmeasured_shape_is_the_exploration_candidate() {
    let curves = repeated_curves(0.1, 8, 4);
    let wave = lanes(&curves, 8);
    let dense = no_dense(4);
    for measured in [None, Some(0)] {
        let shapes = [
            shape(4, 1, 4, true, Some(8_000)),
            shape(4, 8, 32, true, measured),
        ];
        let plan = plan_round(&input(&wave, &shapes, &dense, true)).expect("a plan");
        assert!(plan.exploration);
        assert_eq!(plan.serial_us, None);
        assert_eq!(plan.rate, 0.0);
        assert_eq!(plan.groups.len(), 1);
        assert_eq!(plan.groups[0].kind, GroupKind::Packed);
        assert_eq!(plan.groups[0].shape, Some(1));
        assert!((plan.expected_tokens - 4.0 * expected(0.1, 8)).abs() < 1e-9);
    }
}

/// Pinned lanes are width-one groups; the wide siblings still pack. The whole
/// partition covers all four lanes and prices the pinned lane's own one-token
/// launch.
#[test]
fn pinned_lanes_continue_at_width_one_while_wide_lanes_pack() {
    let curves = repeated_curves(0.9, 8, 4);
    let mut wave = lanes(&curves, 8);
    wave[0].width_one = true;
    let shapes = [
        shape(3, 8, 24, true, Some(10_000)),
        shape(1, 1, 1, true, Some(7_000)),
        shape(3, 1, 3, true, Some(8_000)),
    ];
    let dense = no_dense(4);
    let plan = plan_round(&input(&wave, &shapes, &dense, true)).expect("a plan");
    assert!(!plan.dense);
    assert_eq!(plan.groups.len(), 2, "{:?}", plan.groups);
    assert_eq!(plan.groups[0].kind, GroupKind::Packed);
    assert_eq!(plan.groups[0].mask, 0b1110);
    assert_eq!(plan.groups[1].kind, GroupKind::WidthOne);
    assert_eq!(plan.groups[1].mask, 0b0001);
    let tokens = 3.0 * expected(0.9, 8) + 1.0;
    assert!((plan.expected_tokens - tokens).abs() < 1e-9);
    assert_eq!(plan.serial_us, Some(17_000));
}

/// The pinned fraction is priced in a packed round. Four pinned lanes carry a
/// 15 ms width-one launch whether or not the four wide lanes pack; omitting it
/// prices the packed round at 10 ms and makes a 25 ms partition look twice as
/// fast as the 15 ms all-lane continuation.
#[test]
fn the_pinned_fraction_is_priced_in_a_packed_round() {
    let curves = repeated_curves(0.1, 8, 8);
    let mut wave = lanes(&curves, 8);
    for lane in &mut wave[..4] {
        lane.width_one = true;
    }
    let shapes = [
        shape(4, 8, 32, true, Some(10_000)),
        shape(8, 1, 8, true, Some(15_000)),
    ];
    let dense = no_dense(8);
    let plan = plan_round(&input(&wave, &shapes, &dense, true)).expect("a plan");
    assert!(!plan.dense);
    assert_eq!(plan.groups.len(), 1, "{:?}", plan.groups);
    assert_eq!(plan.groups[0].kind, GroupKind::WidthOne);
    assert_eq!(plan.groups[0].mask, 0xff);
    assert_eq!(plan.expected_tokens, 8.0);
    assert_eq!(plan.serial_us, Some(15_000));
    assert!((plan.rate - 8.0 * 1e6 / 15_000.0).abs() < 1e-6);
}

/// A wave with pinned and no-sidecar lanes but no packable lane still gets a
/// complete plan: the no-sidecar lane runs dense, the pinned lane and the wide
/// lanes continue at width one. The planner must not return `None` merely
/// because no packed shape exists.
#[test]
fn a_pinned_plus_dense_only_wave_is_complete_without_a_packed_shape() {
    let curves = repeated_curves(0.5, 8, 4);
    let mut wave = lanes(&curves, 8);
    wave[0].width_one = true;
    wave[1].speculable = false;
    let shapes = [shape(2, 1, 2, true, Some(5_000))];
    let mut dense = no_dense(4);
    dense[1] = Some(3_000);
    let plan = plan_round(&input(&wave, &shapes, &dense, true)).expect("a plan");
    assert!(!plan.dense);
    assert_eq!(plan.groups.len(), 3, "{:?}", plan.groups);
    assert_eq!(plan.groups[0].kind, GroupKind::Dense);
    assert_eq!(plan.groups[0].mask, 0b0010);
    assert_eq!(plan.groups[1].kind, GroupKind::WidthOne);
    assert_eq!(plan.groups[1].mask, 0b0101);
    assert_eq!(plan.groups[2].kind, GroupKind::WidthOne);
    assert_eq!(plan.groups[2].mask, 0b1000);
    assert_eq!(coverage(&plan.groups), 0b1111);
    assert_eq!(plan.expected_tokens, 4.0);
    assert_eq!(plan.serial_us, Some(13_000));
    assert!(!plan.exploration);
}

/// Lanes with no sidecar are a physically required dense complement; the
/// planner prices them, not the caller. The all-lane denominator is what makes
/// 7 packed + 1 dense cost 840 tok/s rather than the 982 tok/s a seven-lane
/// pre-split would claim.
#[test]
fn a_required_dense_complement_is_priced_in_the_all_lane_ratio() {
    let curves = repeated_curves(0.9, 8, 8);
    let mut wave = lanes(&curves, 8);
    wave[7].speculable = false;
    let shapes = [
        shape(8, 8, 64, true, Some(40_000)),
        shape(8, 1, 8, true, Some(12_000)),
    ];
    let mut dense = no_dense(8);
    dense[1] = Some(8_000);
    dense[8] = Some(30_000);
    let plan = plan_round(&input(&wave, &shapes, &dense, false)).expect("a plan");
    assert!(!plan.dense);
    assert_eq!(plan.groups.len(), 2, "{:?}", plan.groups);
    assert_eq!(plan.groups[0].kind, GroupKind::Dense);
    assert_eq!(plan.groups[0].mask, 1 << 7);
    assert_eq!(plan.groups[1].kind, GroupKind::Packed);
    assert_eq!(plan.groups[1].mask, 0x7f);
    let packed = 7.0 * expected(0.9, 8);
    assert!((plan.expected_tokens - (packed + 1.0)).abs() < 1e-9);
    assert_eq!(plan.serial_us, Some(48_000));
    let pre_split = packed * 1e6 / 40_000.0;
    assert!(
        plan.rate < pre_split,
        "all-lane ratio {} must undercut the seven-lane {pre_split}",
        plan.rate
    );
}

/// An optional dense complement is priced against width-one continuation; a
/// denser plan that demotes two packable lanes' sidecars wins here only because
/// its dense variant is measured. Once the packed shape is cold, the optional
/// demotion disappears and the continuation plan is kept.
#[test]
fn an_optional_dense_complement_needs_a_measured_packed_part() {
    let curves = [curve(0.9, 8), curve(0.9, 8), curve(0.1, 8), curve(0.1, 8)];
    let wave = lanes(&curves, 8);
    let shapes = [
        shape(2, 8, 8, true, Some(12_000)),
        shape(4, 1, 4, true, Some(10_000)),
    ];
    let mut dense = no_dense(4);
    dense[2] = Some(7_000);
    dense[4] = Some(30_000);
    let measured = plan_round(&input(&wave, &shapes, &dense, true)).expect("a plan");
    assert_eq!(measured.groups.len(), 2, "{:?}", measured.groups);
    assert_eq!(measured.groups[0].kind, GroupKind::Dense);
    assert_eq!(measured.groups[0].mask, 0b1100);
    assert_eq!(measured.groups[1].kind, GroupKind::Packed);
    assert_eq!(measured.groups[1].mask, 0b0011);
    let tokens = 2.0 * expected(0.9, 4) + 2.0;
    assert!((measured.expected_tokens - tokens).abs() < 1e-9);
    assert_eq!(measured.serial_us, Some(19_000));

    let cold_shapes = [
        shape(2, 8, 8, true, None),
        shape(4, 1, 4, true, Some(10_000)),
    ];
    let cold = plan_round(&input(&wave, &cold_shapes, &dense, true)).expect("a plan");
    assert!(cold.exploration);
    assert!(
        cold.groups
            .iter()
            .all(|group| group.kind != GroupKind::Dense),
        "a cold packed probe must not demote sidecars: {:?}",
        cold.groups
    );
    assert_eq!(cold.serial_us, None);

    // Without `allow_dense_complement` the same measured packed shape leaves
    // the remainder at width one instead of demoting it.
    let plan = plan_round(&input(&wave, &shapes, &dense, false)).expect("a plan");
    assert_eq!(plan.groups.len(), 2, "{:?}", plan.groups);
    assert_eq!(plan.groups[0].kind, GroupKind::Packed);
    assert_eq!(plan.groups[1].kind, GroupKind::WidthOne);
    assert_eq!(plan.serial_us, Some(22_000));
}

/// A pinned lane without a sidecar cannot run either group kind; the planner
/// refuses instead of inventing a silent dense wave.
#[test]
fn a_pinned_lane_without_a_sidecar_is_refused() {
    let curves = repeated_curves(0.5, 8, 2);
    let mut wave = lanes(&curves, 8);
    wave[0].width_one = true;
    wave[0].speculable = false;
    let shapes = [shape(2, 1, 2, true, Some(8_000))];
    let dense = no_dense(2);
    assert!(plan_round(&input(&wave, &shapes, &dense, true)).is_none());
}

/// The width-one residual is a cheapest whole-count decomposition, not a greedy
/// full-batch chunk plus a remainder. Five rows cost 6 ms and eight rows 10 ms:
/// nine lanes cost 12 ms as 5 + 4, where greedy 8 + 1 costs 16 ms. An
/// unmeasured same-batch sibling cannot shadow the measured graph.
#[test]
fn width_one_chunks_the_cheapest_measured_decomposition() {
    let curves = repeated_curves(0.5, 8, 9);
    let wave = lanes(&curves, 8);
    let shapes = [
        shape(5, 1, 5, true, None),
        shape(5, 1, 5, true, Some(6_000)),
        shape(8, 1, 8, true, Some(10_000)),
    ];
    let dense = no_dense(9);
    let plan = plan_round(&input(&wave, &shapes, &dense, true)).expect("a plan");
    assert_eq!(plan.groups.len(), 2, "{:?}", plan.groups);
    assert_eq!(plan.groups[0].mask.count_ones(), 5);
    assert_eq!(plan.groups[1].mask.count_ones(), 4);
    assert_eq!(coverage(&plan.groups), (1u64 << 9) - 1);
    assert_eq!(plan.expected_tokens, 9.0);
    assert_eq!(plan.serial_us, Some(12_000));
    assert_eq!(plan.groups[0].shape, Some(1));
    assert_eq!(plan.groups[1].shape, Some(1));
}

/// Invalid captured shapes are refused before the sweep: a width outside the
/// ABI, a zero batch, a packed extent below the batch, and a zero width. An
/// oversized packed extent and a saturated measured wall then saturate instead
/// of panicking. The valid width-one sibling still covers the wave.
#[test]
fn invalid_or_oversized_shapes_are_refused_without_panicking() {
    let curves = repeated_curves(0.5, 8, 4);
    let wave = lanes(&curves, 8);
    let shapes = [
        shape(4, super::MAX_SHAPE_WIDTH + 1, 512, true, Some(1_000)),
        shape(0, 8, 64, true, Some(1_000)),
        shape(4, 8, 2, true, Some(1_000)),
        shape(4, 0, 4, true, Some(1_000)),
        shape(4, 1, 4, true, Some(8_000)),
    ];
    let dense = no_dense(4);
    let plan = plan_round(&input(&wave, &shapes, &dense, true)).expect("a plan");
    assert_eq!(plan.groups.len(), 1, "{:?}", plan.groups);
    assert_eq!(plan.groups[0].kind, GroupKind::WidthOne);
    assert_eq!(plan.groups[0].shape, Some(4));
    assert_eq!(plan.serial_us, Some(8_000));
    assert_eq!(plan.expected_tokens, 4.0);

    let shapes = [shape(4, 8, usize::MAX, true, Some(u64::MAX))];
    let plan = plan_round(&input(&wave, &shapes, &dense, true)).expect("a plan");
    assert_eq!(coverage(&plan.groups), 0b1111);
    assert_eq!(plan.serial_us, Some(u64::MAX));
    assert!(plan.rate.is_finite());
    assert!(plan.expected_tokens.is_finite());
    assert_eq!(plan.expected_tokens, 4.0 * expected(0.5, 8));
}

/// Curves outside `[0, 1]` and NaN are clamped before they can make a token
/// count or a rate non-finite. Non-finite ranking parameters and an empty wave
/// are refused, so the caller's deterministic fallback owns them.
#[test]
fn invalid_inputs_are_clamped_or_refused() {
    let hostile = [f64::NAN, -1.0, 2.0, 0.5];
    let flat = [0.5; 4];
    let curves = [
        hostile.as_slice(),
        flat.as_slice(),
        flat.as_slice(),
        flat.as_slice(),
    ];
    let wave: Vec<WaveLane<'_>> = curves.iter().map(|curve| wave_lane(curve, 4)).collect();
    let shapes = [shape(4, 8, 16, true, Some(10_000))];
    let dense = no_dense(4);
    let plan = plan_round(&input(&wave, &shapes, &dense, true)).expect("a plan");
    assert!(plan.expected_tokens.is_finite());
    assert!(plan.expected_tokens >= 4.0);
    assert!(plan.rate.is_finite());
    for group in &plan.groups {
        assert!(group.expected_tokens.is_finite());
    }

    let curves = repeated_curves(0.5, 8, 1);
    let wave = lanes(&curves, 8);
    let shapes = [shape(1, 1, 1, true, Some(5_000))];
    let dense = no_dense(1);
    let valid = input(&wave, &shapes, &dense, true);
    assert!(plan_round(&valid).is_some());
    for alpha in [f64::NAN, f64::INFINITY, -1.0] {
        assert!(plan_round(&WaveInput { alpha, ..valid }).is_none());
    }
    for output_token_value in [f64::NAN, f64::NEG_INFINITY, -1.0] {
        assert!(plan_round(&WaveInput {
            output_token_value,
            ..valid
        })
        .is_none());
    }
    for decode_age_price in [f64::NAN, f64::INFINITY, -1.0] {
        assert!(plan_round(&WaveInput {
            decode_age_price,
            ..valid
        })
        .is_none());
    }
    let empty: [WaveLane<'_>; 0] = [];
    assert!(plan_round(&input(&empty, &shapes, &[], true)).is_none());
}

/// `alpha` orders the packed lanes, but the reported token count is the plain
/// survival sum and the row allocation inside `P` is unchanged: raising every
/// probability to the same exponent cannot reorder the marginal slots. With
/// `alpha = 1` the two flat lanes pack; with `alpha = 3` the concentrated lane
/// outranks them and takes the second packed seat.
#[test]
fn alpha_ranks_the_packed_lanes_but_does_not_price_the_round() {
    let flat = curve(0.6, 8);
    let concentrated = [0.8, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02];
    let curves = [flat.as_slice(), flat.as_slice(), concentrated.as_slice()];
    let wave: Vec<WaveLane<'_>> = curves.iter().map(|curve| wave_lane(curve, 8)).collect();
    let shapes = [
        shape(2, 3, 6, true, Some(10_000)),
        shape(2, 1, 2, true, Some(5_000)),
    ];
    let dense = no_dense(3);
    let plain_flat = expected(0.6, 3);
    let plain_concentrated = expected(0.8, 2) + 0.02;
    let one_input = input_with_alpha(&wave, &shapes, &dense, true, 1.0);
    let three_input = input_with_alpha(&wave, &shapes, &dense, true, 3.0);

    let one_pair = with_scratch(&one_input, |one_scratch| {
        assert_eq!(packed_order(&shapes[0], &one_input, one_scratch), 3);
        assert_eq!(&one_scratch.order[..3], &[0, 1, 2]);
        fill_group(&shapes[0], &one_input, &[0, 1], one_scratch).expect("a flat pair")
    });
    let three_pair = with_scratch(&three_input, |three_scratch| {
        assert_eq!(packed_order(&shapes[0], &three_input, three_scratch), 3);
        assert_eq!(&three_scratch.order[..3], &[2, 0, 1]);
        // The same selected pair prices the same plain tokens under both exponents.
        fill_group(&shapes[0], &three_input, &[0, 1], three_scratch).expect("a flat pair")
    });
    assert!(
        (one_pair - 2.0 * plain_flat).abs() < 1e-9,
        "one pair {one_pair} against {}",
        2.0 * plain_flat
    );
    assert!((three_pair - 2.0 * plain_flat).abs() < 1e-9);

    let one = plan_round(&one_input).expect("an alpha-1 plan");
    let three = plan_round(&three_input).expect("an alpha-3 plan");
    assert_eq!(one.groups.len(), 2, "{:?}", one.groups);
    assert_eq!(one.groups[0].kind, GroupKind::Packed);
    assert_eq!(one.groups[0].mask, 0b011, "alpha 1 packs both flat lanes");
    assert_eq!(one.groups[1].kind, GroupKind::WidthOne);
    assert_eq!(one.groups[1].mask, 0b100);
    assert_eq!(three.groups.len(), 2, "{:?}", three.groups);
    assert_eq!(three.groups[0].kind, GroupKind::Packed);
    assert_eq!(
        three.groups[0].mask, 0b101,
        "alpha 3 packs the concentrated lane first"
    );
    assert_eq!(three.groups[1].kind, GroupKind::WidthOne);
    assert_eq!(three.groups[1].mask, 0b010);
    assert!((one.expected_tokens - (2.0 * plain_flat + 1.0)).abs() < 1e-9);
    assert!((three.expected_tokens - (plain_concentrated + plain_flat + 1.0)).abs() < 1e-9);
    assert_eq!(one.serial_us, Some(15_000));
    assert_eq!(three.serial_us, Some(15_000));
    assert!((one.rate - one.expected_tokens * 1e6 / 15_000.0).abs() < 1e-6);
    assert!((three.rate - three.expected_tokens * 1e6 / 15_000.0).abs() < 1e-6);
}

/// The prefix family is bounded, so the returned plan is not a global optimum.
/// Here `A + B` is the planner's prefix order, but `B + C` emits more tokens in
/// the same `P` rows. The test pins both prices: the plan is `A + B`, and the
/// non-prefix `B + C` is better. This is the documented limitation, not a
/// property the planner claims.
#[test]
fn the_prefix_family_is_bounded_and_not_globally_optimal() {
    let a = [0.7, 0.7, 0.7, 0.7];
    let b = [0.99, 0.0, 0.0, 0.0];
    let c = [0.8, 0.0, 0.0, 0.0];
    let curves = [a.as_slice(), b.as_slice(), c.as_slice()];
    let wave: Vec<WaveLane<'_>> = curves.iter().map(|curve| wave_lane(curve, 8)).collect();
    let shapes = [
        shape(2, 8, 4, true, Some(10_000)),
        shape(1, 1, 1, true, Some(3_000)),
    ];
    let dense = no_dense(3);
    let plan = plan_round(&input(&wave, &shapes, &dense, true)).expect("a plan");
    assert_eq!(plan.groups.len(), 2, "{:?}", plan.groups);
    assert_eq!(plan.groups[0].kind, GroupKind::Packed);
    assert_eq!(plan.groups[0].mask, 0b011, "the planner packs A + B");
    let prefix = expected(0.7, 2) + expected(0.99, 2);
    assert!((plan.groups[0].expected_tokens - prefix).abs() < 1e-9);
    assert!((plan.expected_tokens - (prefix + 1.0)).abs() < 1e-9);
    assert_eq!(plan.serial_us, Some(13_000));

    let wave_input = input(&wave, &shapes, &dense, true);
    let non_prefix = with_scratch(&wave_input, |scratch| {
        fill_group(&shapes[0], &wave_input, &[1, 2], scratch)
    })
    .expect("B + C is a legal group");
    let non_prefix_tokens = expected(0.99, 2) + expected(0.8, 2);
    assert!((non_prefix - non_prefix_tokens).abs() < 1e-9);
    assert!(
        non_prefix > plan.groups[0].expected_tokens + 1e-9,
        "a non-prefix subset emits more: {non_prefix} against {}",
        plan.groups[0].expected_tokens
    );
}

fn next(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *seed
}

fn unit(seed: &mut u64) -> f64 {
    (next(seed) >> 11) as f64 / (1u64 << 53) as f64
}

/// A deterministic sweep of wide mixed waves: every plan is a complete
/// partition, every pinned lane is width one, every no-sidecar lane is dense,
/// packed lengths fit their graph, and the reported price is exactly the sum of
/// the groups. The plan is also at least as good as the measured dense and
/// all-width-one baselines when those are legal.
#[test]
fn a_bounded_sweep_keeps_a_complete_partition_at_every_width() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    for scenario in 0..6usize {
        let n = [8usize, 16, 32][scenario % 3];
        let curves: Vec<Vec<f64>> = (0..n)
            .map(|_| {
                let probability = 0.3 + 0.65 * unit(&mut seed);
                (0..MAX_DEPTHS)
                    .map(|depth| probability.powi(depth as i32 + 1))
                    .collect()
            })
            .collect();
        let mut wave: Vec<WaveLane<'_>> = curves
            .iter()
            .enumerate()
            .map(|(position, curve)| WaveLane {
                ceiling: 1 + (next(&mut seed) as usize % 8),
                forecast: curve.as_slice(),
                survival: curve.as_slice(),
                skipped: (next(&mut seed) % 5) as u32,
                width_one: position % 13 == 0,
                speculable: position % 11 != 0 || position % 13 == 0,
            })
            .collect();
        // The first lane is pinned and must stay speculable.
        wave[0].speculable = true;
        wave[n - 1].speculable = false;
        let mut shapes = Vec::new();
        for batch in [1usize, 2, 4, 8] {
            let packed = batch * (2 + next(&mut seed) as usize % 7);
            let micros = 4_000 + 600 * batch as u64 + 100 * packed as u64 + next(&mut seed) % 500;
            shapes.push(WaveShape {
                batch,
                width: 8,
                packed,
                drafts: 7,
                device_prefix: next(&mut seed).is_multiple_of(2),
                measured_us: Some(micros),
                samples: crate::mtp_serve::ROUND_COST_MIN_SAMPLES,
                seeded_from: None,
            });
            shapes.push(WaveShape {
                batch,
                width: 1,
                packed: batch,
                drafts: 0,
                device_prefix: true,
                measured_us: Some(2_000 + 300 * batch as u64),
                samples: crate::mtp_serve::ROUND_COST_MIN_SAMPLES,
                seeded_from: None,
            });
        }
        if scenario % 2 == 0 {
            shapes.push(WaveShape {
                batch: 4,
                width: 8,
                packed: 32,
                drafts: 7,
                device_prefix: true,
                measured_us: None,
                samples: 0,
                seeded_from: None,
            });
        }
        let dense: Vec<Option<u64>> = (0..=n)
            .map(|lanes| (lanes > 0).then(|| 1_000 + 800 * lanes as u64))
            .collect();
        let alpha = [1.0, 0.6, 2.0][scenario % 3];
        let input = input_with_alpha(&wave, &shapes, &dense, scenario % 2 == 0, alpha);
        let plan = plan_round(&input).expect("every generated wave has a complete plan");

        assert_eq!(
            coverage(&plan.groups),
            (1u64 << n) - 1,
            "scenario {scenario}"
        );
        assert!(plan.expected_tokens + 1e-9 >= n as f64);
        let tokens: f64 = plan.groups.iter().map(|group| group.expected_tokens).sum();
        assert!((plan.expected_tokens - tokens).abs() < 1e-9);
        let mut serial = Some(0u64);
        for group in &plan.groups {
            serial = match (serial, group.duration_us) {
                (Some(total), Some(step)) => Some(total.saturating_add(step)),
                _ => None,
            };
            let lanes = group.mask.count_ones() as usize;
            assert_eq!(
                lanes,
                group.lengths.iter().filter(|&&length| length > 0).count()
            );
            match group.kind {
                GroupKind::Dense => {
                    assert_eq!(group.shape, None);
                    assert!(group.lengths.iter().all(|&length| length <= 1));
                    for (position, lane) in wave.iter().enumerate() {
                        if group.mask.contains(position) {
                            assert!(!lane.width_one);
                        }
                    }
                }
                GroupKind::WidthOne => {
                    assert!(group.shape.is_some());
                    for (position, lane) in wave.iter().enumerate() {
                        if group.mask.contains(position) {
                            assert!(lane.speculable);
                        }
                    }
                }
                GroupKind::Packed => {
                    let index = group.shape.expect("a packed group names its graph");
                    let graph = shapes[index];
                    assert!(lanes <= graph.batch);
                    for (position, lane) in wave.iter().enumerate() {
                        if group.mask.contains(position) {
                            assert!(lane.speculable);
                            assert!(!lane.width_one);
                        }
                    }
                    if !graph.device_prefix {
                        let rows: usize = (0..n)
                            .filter(|&position| group.mask.contains(position))
                            .map(|position| group.lengths[position])
                            .sum();
                        assert!(rows <= graph.packed);
                    }
                }
            }
        }
        assert_eq!(plan.serial_us, serial);
        assert_eq!(plan.exploration, serial.is_none());
        match serial {
            Some(micros) if micros > 0 => {
                let rate = plan.expected_tokens * 1e6 / micros as f64;
                assert!((plan.rate - rate).abs() <= 1e-9 * rate.abs().max(1.0));
            }
            _ => assert_eq!(plan.rate, 0.0),
        }
        for (position, lane) in wave.iter().enumerate() {
            if lane.width_one {
                assert!(
                    plan.groups.iter().any(|group| {
                        group.kind == GroupKind::WidthOne && group.mask.contains(position)
                    }),
                    "pinned lane {position} at width one"
                );
            }
            if !lane.speculable {
                assert!(
                    plan.groups.iter().any(|group| {
                        group.kind == GroupKind::Dense && group.mask.contains(position)
                    }),
                    "no-sidecar lane {position} dense"
                );
            }
            // The optional dense complement never demotes a forced lane. The
            // deliberate whole-wave dense baseline demotes every lane by
            // design, so it is not covered by this rule.
            if !plan.dense
                && lane.speculable
                && !lane.width_one
                && lane.skipped >= MAX_COHORT_SKIP_ROUNDS
            {
                assert!(
                    !plan.groups.iter().any(|group| {
                        group.kind == GroupKind::Dense && group.mask.contains(position)
                    }),
                    "scenario {scenario}: forced lane {position} was demoted"
                );
            }
        }
        if !plan.exploration {
            if let Some(micros) = dense[n] {
                assert!(
                    plan.rate + 1e-6 >= n as f64 * 1e6 / micros as f64,
                    "scenario {scenario}: cheaper than the measured dense cover"
                );
            }
            if wave.iter().all(|lane| lane.speculable) {
                let width_one = WidthOne::new(&input, n);
                if let Some(micros) = width_one.wall(n) {
                    assert!(
                        plan.rate + 1e-6 >= n as f64 * 1e6 / micros as f64,
                        "scenario {scenario}: cheaper than the all-width-one cover"
                    );
                }
            }
        }
        let again = plan_round(&input).expect("the same wave plans again");
        assert_eq!(format!("{plan:?}"), format!("{again:?}"));
    }
}

// The official C4 arm owns the exact four-row width-8 shape and the rung. These
// tests exercise the pure chooser; they do not claim a device receipt or a
// native P.

/// Four lawful lanes with a cold P8 rung, a measured P13 and a measured P20:
/// the policy takes P8 even though both wider rungs carry a wall. This is the
/// boundary against #1004's measured-rate ranking (which would compare walls
/// and could take a wider rung) and against the forecast P20 the shipping
/// masked-cohort planner mostly chose in the measured C4 trace.
#[test]
fn c4_policy_takes_the_cold_eight_row_rung_over_measured_wider_rungs() {
    let curves = repeated_curves(0.5, 7, 4);
    let lanes = lanes(&curves, 8);
    let shapes = [
        shape(4, 8, 20, true, Some(14_000)),
        shape(4, 8, 8, true, None),
        shape(4, 8, 13, true, Some(12_300)),
        shape(8, 8, 50, true, None),
    ];
    let plan = plan_c4_round(&input(&lanes, &shapes, &no_dense(4), true), 128)
        .expect("the C4 policy plans four lawful lanes");
    assert_eq!(plan.groups.len(), 1);
    assert_eq!(plan.groups[0].kind, GroupKind::Packed);
    assert_eq!(plan.groups[0].shape, Some(1), "the cold P8 rung");
    assert_eq!(plan.groups[0].mask.count_ones(), 4);
    assert!(!plan.dense);
    // The P20 wall is faster in raw tokens and is still not the choice: the
    // policy is structural, not a served-rate rank.
    assert!(shapes[0].measured_us.is_some());
}

/// No captured P>=8: the policy takes the largest short rung, not the wider
/// batch and not a padded four-row shape. The captured width must be the
/// observed width-8 arm; an exact tie takes the earlier catalogue entry.
#[test]
fn c4_policy_prefers_the_smallest_reserving_rung_and_the_width_eight_capture() {
    let curves = repeated_curves(0.5, 7, 4);
    let lanes = lanes(&curves, 8);
    let only_short = [
        shape(4, 8, 5, true, None),
        shape(4, 8, 7, true, None),
        shape(8, 8, 24, true, None),
    ];
    let plan = plan_c4_round(&input(&lanes, &only_short, &no_dense(4), true), 128)
        .expect("a short legal rung still plans");
    assert_eq!(
        plan.groups[0].shape,
        Some(1),
        "P7 is the largest short rung"
    );

    let reserving = [
        shape(4, 8, 13, true, None),
        shape(4, 8, 8, true, None),
        shape(4, 8, 20, true, None),
    ];
    let plan = plan_c4_round(&input(&lanes, &reserving, &no_dense(4), true), 128)
        .expect("the smallest reserving rung plans");
    assert_eq!(plan.groups[0].shape, Some(1), "P8 is the smallest >= 8");

    let narrow = [shape(4, 4, 8, true, None)];
    assert!(
        plan_c4_round(&input(&lanes, &narrow, &no_dense(4), true), 128).is_none(),
        "a width-4 capture is not the observed width-8 arm"
    );
    let tied = [shape(4, 8, 8, true, None), shape(4, 8, 8, true, None)];
    let plan = plan_c4_round(&input(&lanes, &tied, &no_dense(4), true), 128)
        .expect("an equal-P tie plans");
    assert_eq!(
        plan.groups[0].shape,
        Some(0),
        "the earlier entry wins the tie"
    );
}

/// Only an exact four-row, four-lane wave is the policy's. Three or five
/// lanes, a padded wider batch, a mixed population, a budget below the
/// smallest rung and an invalid ranking parameter all return `None` so the
/// caller keeps its existing plan.
#[test]
fn c4_policy_refuses_every_wave_it_does_not_own() {
    let curves = repeated_curves(0.5, 7, 4);
    let shapes = [
        shape(4, 8, 8, true, None),
        shape(4, 8, 20, true, Some(14_000)),
        shape(8, 8, 50, true, None),
    ];
    for count in [1usize, 3, 5] {
        let many = repeated_curves(0.5, 7, count);
        let wave_lanes = lanes(&many, 8);
        assert!(
            plan_c4_round(&input(&wave_lanes, &shapes, &no_dense(count), true), 128).is_none(),
            "{count} lanes is not the C4 wave"
        );
    }
    let lanes = lanes(&curves, 8);
    let padded = [shape(8, 8, 50, true, None)];
    assert!(
        plan_c4_round(&input(&lanes, &padded, &no_dense(4), true), 128).is_none(),
        "a padded eight-row batch is not the exact four-row capture"
    );
    let mut pinned = lanes.clone();
    pinned[2].width_one = true;
    assert!(
        plan_c4_round(&input(&pinned, &shapes, &no_dense(4), true), 128).is_none(),
        "a pinned lane keeps the historical plan"
    );
    let mut no_sidecar = lanes.clone();
    no_sidecar[0].speculable = false;
    assert!(
        plan_c4_round(&input(&no_sidecar, &shapes, &no_dense(4), true), 128).is_none(),
        "a lane without a sidecar keeps the historical plan"
    );
    let mut no_ceiling = lanes.clone();
    no_ceiling[3].ceiling = 0;
    assert!(
        plan_c4_round(&input(&no_ceiling, &shapes, &no_dense(4), true), 128).is_none(),
        "a lane with no legal transition is not lawful"
    );
    assert!(
        plan_c4_round(&input(&lanes, &shapes, &no_dense(4), true), 7).is_none(),
        "a row budget below the smallest captured rung has no plan"
    );
}

/// P8 is an eight-row physical budget, not a per-lane promise. A
/// host-allocated rung's four further rows are allocated by the forecast and
/// sum to `P`; a device-prefix rung stages the legal ceiling and its captured
/// program trims inside `P`, so the same graph is eligible without claiming a
/// per-lane draft.
#[test]
fn c4_policy_keeps_the_host_allocation_and_signed_trim_separate() {
    let curves = repeated_curves(0.5, 7, 4);
    let lanes = lanes(&curves, 8);
    let host = [shape(4, 8, 8, false, None)];
    let plan = plan_c4_round(&input(&lanes, &host, &no_dense(4), true), 128)
        .expect("the host-allocated P8 rung plans");
    let lengths = &plan.groups[0].lengths;
    assert_eq!(lengths.iter().sum::<usize>(), 8, "P8 is eight staged rows");
    assert!(
        lengths.iter().all(|&rows| rows >= 1),
        "one pending row each"
    );

    let device = [shape(4, 8, 8, true, None)];
    let plan = plan_c4_round(&input(&lanes, &device, &no_dense(4), true), 128)
        .expect("the device-prefix P8 rung plans");
    assert_eq!(
        plan.groups[0].lengths,
        [8, 8, 8, 8],
        "a signed shape stages the legal ceiling; the device trims inside P"
    );
}

/// The policy is not a dense comparison. Even an absurdly cheap dense cover
/// does not displace the chosen full-wave packed rung: the arm exists to make
/// the C4 shape deterministic, not to re-price every round.
#[test]
fn c4_policy_does_not_rank_the_dense_cover() {
    let curves = repeated_curves(0.5, 7, 4);
    let lanes = lanes(&curves, 8);
    let shapes = [shape(4, 8, 8, true, None)];
    let mut dense = [None; 5];
    dense[4] = Some(1);
    let plan = plan_c4_round(&input(&lanes, &shapes, &dense, true), 128)
        .expect("the C4 plan is not a dense candidate");
    assert_eq!(plan.groups[0].kind, GroupKind::Packed);
    assert!(!plan.dense);
}

/// Slice 3 (`docs/history/step-law-roof-998.md`): `plan_round` covers 128,
/// 256, and 512 live lanes across packed, width-one (`step > 255`), and dense
/// paths with zero overlaps and zero 8-bit `Slot::tie` or `WidthOne::step`
/// truncation.
#[test]
fn plan_round_partitions_128_256_and_512_lanes_with_exact_mask_and_width_one_steps() {
    for &live in &[128usize, 256, 320, 512] {
        let curves: Vec<Vec<f64>> = (0..live)
            .map(|lane| {
                let base = if lane >= 256 { 0.90 } else { 0.40 };
                curve(base, 8)
            })
            .collect();
        let wave: Vec<WaveLane<'_>> = curves.iter().map(|c| wave_lane(c.as_slice(), 8)).collect();
        let shapes = [
            shape(live, 8, live * 4, false, Some(22_000)),
            shape(live, 1, live, true, Some(18_000)),
        ];
        let dense = no_dense(live);
        let plan =
            plan_round(&input(&wave, &shapes, &dense, false)).expect("wide wave plans cleanly");
        assert_eq!(coverage(&plan.groups), LaneMask::all(live));
        assert_eq!(plan.groups.len(), 1);
        assert_eq!(plan.groups[0].kind, GroupKind::Packed);
        assert_eq!(plan.groups[0].lengths.iter().sum::<usize>(), live * 4);
        if live > 256 {
            let high_rows: usize = plan.groups[0].lengths[256..].iter().sum();
            let low_rows: usize = plan.groups[0].lengths[..256].iter().sum();
            assert!(
                high_rows as f64 / (live - 256) as f64 > low_rows as f64 / 256.0 + 1.0,
                "Slot::tie must preserve lanes >= 256"
            );
        }

        // Also exercise `WidthOne::step > 255` (all lanes pinned to width one).
        let pinned_wave: Vec<WaveLane<'_>> = curves
            .iter()
            .map(|c| WaveLane {
                width_one: true,
                ..wave_lane(c.as_slice(), 8)
            })
            .collect();
        let w1_plan = plan_round(&input(&pinned_wave, &shapes, &dense, false))
            .expect("pinned 512-lane wave plans width-one without u8 step wrap");
        assert_eq!(coverage(&w1_plan.groups), LaneMask::all(live));
        assert_eq!(w1_plan.groups.len(), 1);
        assert_eq!(w1_plan.groups[0].kind, GroupKind::WidthOne);
        assert_eq!(w1_plan.groups[0].mask.count_ones() as usize, live);
    }
}

#[test]
fn c4_policy_plans_export2_w6_reserving_rung_and_prefers_wider_width_on_equal_packed() {
    let curves = repeated_curves(0.65, 5, 4);
    let wave_lanes = lanes(&curves, 6);
    let w6_shapes = [
        shape(4, 6, 5, true, None),
        shape(4, 6, 8, true, None),
        shape(4, 6, 13, true, Some(11_000)),
    ];
    let plan = plan_c4_round(&input(&wave_lanes, &w6_shapes, &no_dense(4), true), 256)
        .expect("Export 2+ W=6/D=5 C4 reserving rung plans");
    assert_eq!(plan.groups.len(), 1);
    assert_eq!(plan.groups[0].kind, GroupKind::Packed);
    assert_eq!(plan.groups[0].shape, Some(1), "P8 is the smallest >= 8");
    assert_eq!(plan.groups[0].lengths, [6, 6, 6, 6]);

    // On a mixed [1, 6, 8] catalogue with equal P=8 rungs, prefer the wider W=8 capture.
    let curves8 = repeated_curves(0.65, 7, 4);
    let wave_lanes8 = lanes(&curves8, 8);
    let mixed_shapes = [shape(4, 6, 8, true, None), shape(4, 8, 8, true, None)];
    let mixed_plan = plan_c4_round(&input(&wave_lanes8, &mixed_shapes, &no_dense(4), true), 256)
        .expect("mixed W=6/W=8 catalogue plans");
    assert_eq!(
        mixed_plan.groups[0].shape,
        Some(1),
        "W=8 wins over W=6 at equal P=8"
    );
}
