//! The boot seam for the carried one-lane dense window.
//!
//! The policy and store tests are unit tests beside `mtp_calibration`; this
//! drives the serving-side chain they cannot: a dense observation on a
//! `Serving` writes the sidecar through `record_mtp_calibration`, the next
//! boot loads it, and the loaded window makes the first one-lane admission the
//! speculative probe.

use super::*;

#[test]
fn a_prefetch_drain_after_a_build_keeps_request_two_on_calibration_dense() {
    use crate::mtp_serve::{ArmReason, RoundKind, SpecArm};

    let mut serving = replay_serving(false, &[], false);
    serving.mtp = true;
    serving.mtp_costs.observe_dense(1, 6_800, RoundKind::Build);
    // The request's last prefetched launch still drains after its lane exits.
    // The event probe lets the real drain run without a device or row readback.
    serving.dense_inflight = Some(DenseInflight {
        event: Some(DenseEvent::probe(Default::default())),
        ..armed_successor(0)
    });
    serving.decode_step(&mut Vec::new(), 1).expect("drain");

    assert_eq!(serving.metrics.decode_lanes.count, 1);
    assert_eq!(
        serving.mtp_costs.arm(1, Some(2.0)),
        (SpecArm::Dense, ArmReason::CalibrateDense)
    );
}

#[test]
fn traced_drains_do_not_reprice_a_steady_launch_without_a_store() {
    use crate::mtp_serve::RoundKind;

    let mut serving = replay_serving(false, &[], false);
    for lanes in [1, 4] {
        serving.observe_dense_step(lanes, 0, 6_800, Some(RoundKind::Steady));
        // A traced drain has a real duration even when calibration is off.
        serving.observe_dense_step(lanes, 1, 1_000, None);
        assert_eq!(
            serving.mtp_costs.dense_totals(lanes),
            Some((lanes as u64, 6_800, 1)),
            "the arm must still price the launch alone at width {lanes}"
        );
    }
}

#[test]
fn a_dense_observation_seeds_the_next_boots_first_request() {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "ember-arm-calibration-seam-{}-{}.json",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_file(&path);

    let mut serving = replay_serving(false, &[], false);
    serving.rank = 0;
    serving.mtp_calibration = Some(crate::mtp_calibration::Store::new(
        path.clone(),
        "package",
        "card",
    ));
    // One dense window the writer accepts: MIN_SAMPLES lane-1 steady steps.
    for _ in 0..crate::mtp_calibration::MIN_SAMPLES {
        serving
            .mtp_costs
            .observe_dense(1, 6_800, crate::mtp_serve::RoundKind::Steady);
    }
    serving.record_mtp_calibration();

    let mut store = crate::mtp_calibration::Store::new(path.clone(), "package", "card");
    let prior = store
        .load()
        .expect("the dense observation wrote a readable sidecar");
    assert_eq!(prior.samples, crate::mtp_calibration::MIN_SAMPLES as u64);

    let mut policy = crate::mtp_serve::DenseFallbackPolicy::default();
    assert!(
        policy.seed_dense_prior(prior.tokens, prior.micros),
        "a cold arm accepts the carried window"
    );
    let (arm, reason) = policy.arm(1, Some(2.0));
    assert_eq!(
        arm,
        crate::mtp_serve::SpecArm::Speculative,
        "the first one-lane admission takes the speculative probe"
    );
    assert_eq!(reason, crate::mtp_serve::ArmReason::ProbeSpeculative);

    let _ = std::fs::remove_file(&path);
}

/// The real boundary loop, with the scripted decode standing in for the
/// device: one served request writes the sidecar, and the next boot's
/// `mtp_calibration::boot` seeds its arm from that file.
///
/// The served path is `handle_batch` -> `decode_step`, so this covers the
/// accounting seam the device uses rather than the store's unit API. Before
/// the dense cost moved into `observe_dense_step`, a pipelined request only
/// launched its first step and drained the rest; the policy saw one sample
/// (or none, when the first step built the graph), never
/// `MIN_SAMPLES`, and the file was never written.
#[test]
fn a_served_request_writes_the_sidecar_the_next_boot_loads() {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "ember-arm-calibration-serve-{}-{}.json",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_file(&path);

    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = ["h", "i", "h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().expect("a char")])
        .collect();
    let body = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4,
    });
    let reply = super::publication::batch_chat_reply(&tokens, body, "", |serving| {
        serving.mtp = true;
        serving.mtp_calibration = Some(crate::mtp_calibration::Store::new(
            path.clone(),
            "package",
            "card",
        ));
        // A C1 dense step takes ~6.8 ms; a zero-cost stub would not be a
        // valid rate sample.
        serving.scripted_dense_us = 6_800;
    });
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");

    let mut store = crate::mtp_calibration::Store::new(path.clone(), "package", "card");
    let prior = store
        .load()
        .expect("the served dense steps wrote the sidecar");
    assert!(
        prior.samples >= crate::mtp_calibration::MIN_SAMPLES as u64,
        "the window holds the request's steady steps, got {}",
        prior.samples
    );

    // The next boot reads the same file through the function `serve/run.rs`
    // calls, and its policy serves the first one-lane admission speculatively.
    let mut next = replay_serving(false, &[], false);
    let installed = crate::mtp_calibration::boot(
        Some(path.clone()),
        "package",
        Some("card"),
        &mut next.mtp_costs,
    );
    assert!(
        installed.is_some(),
        "the boot keeps the store to write this boot's window"
    );
    assert_eq!(
        next.mtp_costs.arm(1, Some(2.0)),
        (
            crate::mtp_serve::SpecArm::Speculative,
            crate::mtp_serve::ArmReason::ProbeSpeculative
        ),
        "the carried window makes the first one-lane admission the probe"
    );

    let _ = std::fs::remove_file(&path);
}
