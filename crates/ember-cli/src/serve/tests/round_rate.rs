//! The decode-round rate: measured rounds over the spans they summed.

use super::*;

/// The default lookahead drain is untimed unless the step trace or a
/// calibration store asks (`drain_prefetched_step` passes `elapsed = 0`). It
/// must still record its width and token, but stay out of the rate's numerator:
/// the gauge divides measured rounds by the spans it summed, so counting an
/// untimed drain would read up to 2x high on the default dense arm.
#[test]
fn an_unmeasured_prefetch_drain_does_not_inflate_the_round_rate() {
    let mut serving = replay_serving(false, &[], false);
    // The event probe lets the real drain run without a device or row readback.
    serving.dense_inflight = Some(DenseInflight {
        event: Some(DenseEvent::probe(Default::default())),
        ..armed_successor(0)
    });
    serving.decode_step(&mut Vec::new(), 1).expect("drain");
    assert_eq!(serving.metrics.decode_lanes.count, 1, "the drain's width");
    assert_eq!(serving.metrics.round_tokens.count, 1, "its token");
    assert_eq!(
        serving.metrics.decode_rounds, 0,
        "an untimed drain is not a rate sample"
    );
    assert_eq!(decode_rounds_per_second(&serving.metrics), 0.0);
    // A measured launch is the only thing the rate divides.
    serving.observe_dense_step(1, 2, 2_000, None);
    assert_eq!(serving.metrics.decode_rounds, 1);
    let rate = decode_rounds_per_second(&serving.metrics);
    assert!((rate - 500.0).abs() < 1e-9, "{rate}");
}
