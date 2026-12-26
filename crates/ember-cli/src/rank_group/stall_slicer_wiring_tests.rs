//! Unit tests for coordinator-side live wiring of [`StallBoundedPrefillSlicer`]
//! (`#2758`) into DP4-EP4 lockstep wave election and `CoexecItlPacer`.

use std::sync::{Arc, Mutex};

use super::{decision_executes_prefill, should_force_accept_stall_coexec};
use crate::dp_ep_schedule::{
    ElectedDpEpPrefill, DP_EP_QOS_BACKGROUND_ONLY_PREFILL, DP_EP_QOS_INTERACTIVE_DECODE,
    DP_EP_QOS_INTERACTIVE_PREFILL,
};
use crate::prefill_policy::stall_slicer::{
    StallSliceDecision, StallSliceReason, DEFAULT_STARVATION_OVERRIDE_STEPS,
};
use crate::rank_group::duration_staging::PendingDurationSlot;
use crate::rank_group::{
    decide_dp_ep_step, DpEpGraphDurationTracker, DpEpPrefillCandidate, DpEpRankAction,
    DpEpRankStepReport, DpEpStepDecision, DpEpStepKind,
};

fn mk_tbo_rank(
    tracker: Option<Arc<Mutex<DpEpGraphDurationTracker>>>,
    decode_lanes: usize,
) -> DpEpRankStepReport {
    DpEpRankStepReport {
        generation: 1,
        continuous: true,
        ep_hetero_recv_tokens: 8_192,
        ep_max_local_tokens: 1_023,
        ep_tbo_hetero_recv_tokens: 8_192,
        ep_prefill_tbo_min_tokens: 1_024,
        ep_coexec_prefill_max_tokens: 4_096,
        zero_live_full_main_graph: Some(Arc::from("speculative1x1")),
        zero_live_full_main_two_strip_graph: Some(Arc::from("terminal_prefill1024")),
        zero_live_encoder_graph: Some(Arc::from("prefill256")),
        zero_live_encoder_two_strip_graph: Some(Arc::from("prefill1024")),
        decode_lanes,
        decode_tokens: decode_lanes,
        decode_graph: (decode_lanes > 0).then(|| format!("decode{decode_lanes}")),
        dp_ep_graph_durations: tracker,
        ..Default::default()
    }
}

fn attach_4k_prefill_with_coexec(r: &mut DpEpRankStepReport, kv_ctx: usize) {
    r.prefill_candidates.push(DpEpPrefillCandidate {
        graph: "prefill4096".into(),
        capacity: 4_096,
        tokens: 4_096,
        complete: false,
        native: true,
    });
    r.prefill_candidate_waits.push(1);
    for (cap, name) in [
        (512usize, "coexec_prefill512"),
        (1024, "coexec_prefill1024"),
        (2048, "coexec_prefill2048"),
        (4096, "coexec_prefill4096"),
    ] {
        r.coexec_prefill_candidates.push(DpEpPrefillCandidate {
            graph: name.into(),
            capacity: cap,
            tokens: cap,
            complete: true,
            native: true,
        });
        r.coexec_prefill_candidate_waits.push(1);
        r.coexec_prefill_candidate_kv_contexts.push(kv_ctx);
    }
}

#[test]
fn normal_only_waves_calibrate_slicer_once_per_step_without_altering_decisions() {
    let tracker = Arc::new(Mutex::new(DpEpGraphDurationTracker::default()));
    let mut reports = vec![
        mk_tbo_rank(Some(Arc::clone(&tracker)), 4),
        mk_tbo_rank(Some(Arc::clone(&tracker)), 4),
        mk_tbo_rank(Some(Arc::clone(&tracker)), 4),
        mk_tbo_rank(Some(Arc::clone(&tracker)), 4),
    ];
    for r in &mut reports {
        r.world_step = 7;
    }

    // Pure Normal decode step (`qos_flags == 0`).
    let dec = decide_dp_ep_step(&reports);
    assert_eq!(dec.kind, DpEpStepKind::Decode);
    assert_eq!(
        tracker
            .lock()
            .unwrap()
            .stall_slicer_snapshot()
            .decisions_total,
        0
    );

    // All 4 ranks report the completed wave wall time; only the first sample
    // for `(generation=1, world_step=7)` is ingested (zero 4x EMA inflation).
    {
        let mut g = tracker.lock().unwrap();
        g.record_stall_step_us(1, 7, 6_000);
        g.record_stall_step_us(1, 7, 99_000);
        g.record_stall_step_us(1, 7, 99_000);
    }
    let snap = tracker.lock().unwrap().stall_slicer_snapshot();
    // 16 fleet decode lanes -> concurrency bucket 1 (`5..=32`).
    assert_eq!(snap.decode_base_ema_us_by_c[1], 6_000);
}

#[test]
fn pure_prefill_with_zero_active_decoders_incurs_zero_stall_slicer_tax() {
    let tracker = Arc::new(Mutex::new(DpEpGraphDurationTracker::default()));
    let mut reports = vec![
        mk_tbo_rank(Some(Arc::clone(&tracker)), 0),
        mk_tbo_rank(Some(Arc::clone(&tracker)), 0),
        mk_tbo_rank(Some(Arc::clone(&tracker)), 0),
        mk_tbo_rank(Some(Arc::clone(&tracker)), 0),
    ];
    attach_4k_prefill_with_coexec(&mut reports[0], 100_000);
    reports[0].qos_flags = DP_EP_QOS_BACKGROUND_ONLY_PREFILL;

    let dec = decide_dp_ep_step(&reports);
    assert!(
        matches!(dec.kind, DpEpStepKind::Prefill | DpEpStepKind::HeteroMain),
        "pure prefill must run full prefill4096 wave, got {:?}",
        dec.kind
    );
    if dec.kind == DpEpStepKind::Prefill {
        assert_eq!(dec.graph, "prefill4096");
    } else {
        assert_eq!(
            dec.per_rank_actions[0],
            DpEpRankAction::Prefill("prefill4096".into())
        );
    }
    assert_eq!(
        tracker
            .lock()
            .unwrap()
            .stall_slicer_snapshot()
            .decisions_total,
        0
    );
}

#[test]
fn interactive_decode_clamps_coexec_prefill_rung_inside_15ms_envelope() {
    let tracker = Arc::new(Mutex::new(DpEpGraphDurationTracker::default()));
    {
        let mut g = tracker.lock().unwrap();
        // Seed live decode duration at 5 ms (`decode1`) and fast short-KV coexec.
        g.record("decode1", 5_000, true);
        g.record_coexec_context("coexec_prefill512", 4_096, 512, 8_200, Some(5_000));
        g.record_coexec_context("coexec_prefill1024", 4_096, 1_024, 11_500, Some(5_000));
        g.record_coexec_context("coexec_prefill2048", 4_096, 2_048, 18_500, Some(5_000));
        g.record_coexec_context("coexec_prefill4096", 4_096, 4_096, 33_000, Some(5_000));
        // Calibrate closed-loop stall slicer: 5 ms base decode + ~6.5 us/tok at <8k KV.
        g.stall_slicer_mut().observe_decode_step_us(1, 5_000, true);
        g.stall_slicer_mut()
            .observe_coexec_step_us(1, 1_024, 4_096, 11_656, true);
    }

    let mut reports = vec![
        mk_tbo_rank(Some(Arc::clone(&tracker)), 0),
        mk_tbo_rank(Some(Arc::clone(&tracker)), 1),
        mk_tbo_rank(Some(Arc::clone(&tracker)), 0),
        mk_tbo_rank(Some(Arc::clone(&tracker)), 0),
    ];
    attach_4k_prefill_with_coexec(&mut reports[0], 4_096);
    reports[1].qos_flags = DP_EP_QOS_INTERACTIVE_DECODE;

    // Effective interactive budget = 15_000 * 0.88 = 13_200 us; available = 8_200 us;
    // at 6.5 us/tok -> ~1_261 tokens -> chooses `coexec_prefill1024` (NOT 2048/4096,
    // and NOT falling back to un-sliced `prefill4096`).
    let dec = decide_dp_ep_step(&reports);
    assert_eq!(dec.kind, DpEpStepKind::HeteroMain);
    assert_eq!(
        dec.per_rank_actions[0],
        DpEpRankAction::Prefill("coexec_prefill1024".into()),
        "interactive ITL envelope must clamp 4096-token background prefill to coexec_prefill1024"
    );
    assert_eq!(
        dec.per_rank_actions[1],
        DpEpRankAction::Decode("decode1".into())
    );

    let snap = tracker.lock().unwrap().stall_slicer_snapshot();
    assert_eq!(snap.clamped_steps, 1);
    assert_eq!(snap.yields_for_interactive_itl, 0);
}

#[test]
fn interactive_decode_preempts_heavy_deep_kv_prefill_then_grants_starvation_floor_and_resets() {
    let tracker = Arc::new(Mutex::new(DpEpGraphDurationTracker::default()));
    {
        let mut g = tracker.lock().unwrap();
        g.record("decode1", 11_000, true);
        g.record_coexec_context("coexec_prefill512", 110_000, 512, 26_000, Some(11_000));
        g.record_coexec_context("coexec_prefill2048", 110_000, 2_048, 69_000, Some(11_000));
        // Calibrate stall slicer: 11 ms decode baseline + 30 us/tok at >96k KV.
        // Remaining interactive headroom = 13_200 - 11_000 = 2_200 us -> ~73 tokens < 512 min rung.
        g.stall_slicer_mut().observe_decode_step_us(1, 11_000, true);
        g.stall_slicer_mut()
            .observe_coexec_step_us(1, 512, 110_000, 26_360, true);
    }

    let make_reports = |step: u64| {
        let mut reports = vec![
            mk_tbo_rank(Some(Arc::clone(&tracker)), 0),
            mk_tbo_rank(Some(Arc::clone(&tracker)), 1),
            mk_tbo_rank(Some(Arc::clone(&tracker)), 0),
            mk_tbo_rank(Some(Arc::clone(&tracker)), 0),
        ];
        attach_4k_prefill_with_coexec(&mut reports[0], 110_000);
        reports[1].qos_flags = DP_EP_QOS_INTERACTIVE_DECODE;
        for r in &mut reports {
            r.world_step = step;
        }
        reports
    };

    // First 16 consecutive steps must yield heavy prefill to interactive decode
    // (`Decode` or decode-only `HeteroMain` with `ZeroLive` peers), protecting
    // `<15 ms` interactive ITL from a 26–69 ms deep-KV prefill stall.
    for step in 0..u64::from(DEFAULT_STARVATION_OVERRIDE_STEPS) {
        let dec = decide_dp_ep_step(&make_reports(step));
        assert!(
            !decision_executes_prefill(&dec),
            "step {step} must yield heavy deep-KV prefill to interactive decode, got {dec:?}"
        );
        if dec.kind == DpEpStepKind::HeteroMain {
            assert_eq!(
                dec.per_rank_actions[1],
                DpEpRankAction::Decode("decode1".into())
            );
        }
    }

    // Step 16 hits `starvation_override_steps` -> grants minimum floor slice
    // (`coexec_prefill512`, NOT `coexec_prefill2048`/`4096`) and resets streak!
    let override_dec =
        decide_dp_ep_step(&make_reports(u64::from(DEFAULT_STARVATION_OVERRIDE_STEPS)));
    assert_eq!(override_dec.kind, DpEpStepKind::HeteroMain);
    assert_eq!(
        override_dec.per_rank_actions[0],
        DpEpRankAction::Prefill("coexec_prefill512".into()),
        "starvation override must grant minimum signed floor rung coexec_prefill512"
    );

    // Next chunk (step 17) must yield again because `stall_yield_streak` reset
    // to 0 after the floor slice executed.
    let next_dec = decide_dp_ep_step(&make_reports(
        u64::from(DEFAULT_STARVATION_OVERRIDE_STEPS) + 1,
    ));
    assert!(
        !decision_executes_prefill(&next_dec),
        "post-floor chunk must resume yielding to interactive decode, got {next_dec:?}"
    );

    let snap = tracker.lock().unwrap().stall_slicer_snapshot();
    assert_eq!(
        snap.yields_for_interactive_itl,
        u64::from(DEFAULT_STARVATION_OVERRIDE_STEPS) + 1
    );
    assert_eq!(snap.starvation_overrides, 1);
}

#[test]
fn interactive_prefill_bypasses_stall_yield_for_immediate_ttft() {
    let tracker = Arc::new(Mutex::new(DpEpGraphDurationTracker::default()));
    {
        let mut g = tracker.lock().unwrap();
        g.stall_slicer_mut().observe_decode_step_us(1, 12_000, true);
        g.stall_slicer_mut()
            .observe_coexec_step_us(1, 512, 110_000, 28_000, true);
    }
    let mut reports = vec![
        mk_tbo_rank(Some(Arc::clone(&tracker)), 0),
        mk_tbo_rank(Some(Arc::clone(&tracker)), 1),
        mk_tbo_rank(Some(Arc::clone(&tracker)), 0),
        mk_tbo_rank(Some(Arc::clone(&tracker)), 0),
    ];
    attach_4k_prefill_with_coexec(&mut reports[0], 110_000);
    reports[0].qos_flags = DP_EP_QOS_INTERACTIVE_PREFILL;
    reports[1].qos_flags = DP_EP_QOS_INTERACTIVE_DECODE;

    let dec = decide_dp_ep_step(&reports);
    assert_ne!(
        dec.kind,
        DpEpStepKind::Decode,
        "an interactive prefill must never be yielded by the background stall slicer"
    );
    assert_eq!(
        tracker
            .lock()
            .unwrap()
            .stall_slicer_snapshot()
            .yields_for_interactive_itl,
        0
    );
}

#[test]
fn background_only_prefill_clamps_to_45ms_envelope_without_yielding() {
    let tracker = Arc::new(Mutex::new(DpEpGraphDurationTracker::default()));
    {
        let mut g = tracker.lock().unwrap();
        g.record("decode16", 12_000, true);
        g.record_coexec_context("coexec_prefill512", 100_000, 512, 26_000, Some(12_000));
        g.record_coexec_context("coexec_prefill1024", 100_000, 1_024, 41_000, Some(12_000));
        g.record_coexec_context("coexec_prefill2048", 100_000, 2_048, 70_000, Some(12_000));
        g.record_coexec_context("coexec_prefill4096", 100_000, 4_096, 128_000, Some(12_000));
        g.stall_slicer_mut()
            .observe_decode_step_us(16, 12_000, false);
        g.stall_slicer_mut()
            .observe_coexec_step_us(16, 1_024, 100_000, 40_672, false);
    }

    let mut reports = vec![
        mk_tbo_rank(Some(Arc::clone(&tracker)), 0),
        mk_tbo_rank(Some(Arc::clone(&tracker)), 16),
        mk_tbo_rank(Some(Arc::clone(&tracker)), 0),
        mk_tbo_rank(Some(Arc::clone(&tracker)), 0),
    ];
    attach_4k_prefill_with_coexec(&mut reports[0], 100_000);
    reports[0].qos_flags = DP_EP_QOS_BACKGROUND_ONLY_PREFILL;

    // 45_000 * 0.88 = 39_600 us; available = 27_600 us at ~28 us/tok -> ~985 tokens ->
    // clamps cleanly to `coexec_prefill512` (never yields on non-interactive decode).
    let dec = decide_dp_ep_step(&reports);
    assert_eq!(dec.kind, DpEpStepKind::HeteroMain);
    assert_eq!(
        dec.per_rank_actions[0],
        DpEpRankAction::Prefill("coexec_prefill512".into())
    );
    let snap = tracker.lock().unwrap().stall_slicer_snapshot();
    assert_eq!(snap.yields_for_interactive_itl, 0);
    assert_eq!(snap.clamped_steps, 1);
}

#[test]
fn lock_free_staged_stall_samples_reduce_true_fleet_max_not_fastest_rank() {
    let slots: Arc<[PendingDurationSlot]> = (0..4)
        .map(|_| PendingDurationSlot::new())
        .collect::<Vec<_>>()
        .into();
    let tracker = Arc::new(Mutex::new(DpEpGraphDurationTracker::with_staged(
        Arc::clone(&slots),
    )));
    let mut reports = vec![
        mk_tbo_rank(Some(Arc::clone(&tracker)), 4),
        mk_tbo_rank(Some(Arc::clone(&tracker)), 4),
        mk_tbo_rank(Some(Arc::clone(&tracker)), 4),
        mk_tbo_rank(Some(Arc::clone(&tracker)), 4),
    ];
    for r in &mut reports {
        r.world_step = 11;
    }

    let dec = decide_dp_ep_step(&reports);
    assert_eq!(dec.kind, DpEpStepKind::Decode);

    // All 4 ranks publish lock-free wall durations (rank 0 fastest at 4.0 ms,
    // rank 2 slowest lockstep bottleneck at 11.5 ms).
    slots[0].push_stall(1, 11, 4_000);
    slots[1].push_stall(1, 11, 6_200);
    slots[2].push_stall(1, 11, 11_500);
    slots[3].push_stall(1, 11, 5_800);

    // Next coordinator step drains all 4 lock-free slots once and folds `max`.
    for r in &mut reports {
        r.world_step = 12;
    }
    let _ = decide_dp_ep_step(&reports);
    let snap = tracker.lock().unwrap().stall_slicer_snapshot();
    assert_eq!(
        snap.decode_base_ema_us_by_c[1], 11_500,
        "coordinator must fold true lockstep max (11_500 us) rather than fastest rank (4_000 us)"
    );
}

#[test]
fn mid_wave_coexec_duration_drain_does_not_steal_sibling_stall_slots_before_barrier() {
    let slots: Arc<[PendingDurationSlot]> = (0..4)
        .map(|_| PendingDurationSlot::new())
        .collect::<Vec<_>>()
        .into();
    let tracker = Arc::new(Mutex::new(DpEpGraphDurationTracker::with_staged(
        Arc::clone(&slots),
    )));
    let mut reports = vec![
        mk_tbo_rank(Some(Arc::clone(&tracker)), 4),
        mk_tbo_rank(Some(Arc::clone(&tracker)), 4),
        mk_tbo_rank(Some(Arc::clone(&tracker)), 4),
        mk_tbo_rank(Some(Arc::clone(&tracker)), 4),
    ];
    for r in &mut reports {
        r.world_step = 21;
    }
    let _ = decide_dp_ep_step(&reports);

    // Faster sibling rank 1 publishes its wave wall time before slower rank 0 finishes.
    slots[1].push_stall(1, 21, 5_000);
    // Mid-wave graph-duration drain (e.g. from `record_dp_ep_coexec_duration_us`)
    // must NOT drain stall slots or stamp `last_observed_stall_step` prematurely.
    tracker.lock().unwrap().drain_staged();
    // Slower bottleneck rank 0 finishes and publishes 14_200 us before the next barrier.
    slots[0].push_stall(1, 21, 14_200);

    for r in &mut reports {
        r.world_step = 22;
    }
    let _ = decide_dp_ep_step(&reports);
    let snap = tracker.lock().unwrap().stall_slicer_snapshot();
    assert_eq!(
        snap.decode_base_ema_us_by_c[1], 14_200,
        "mid-wave drain_staged must leave stall slots intact for lockstep barrier max-reduction"
    );
}

#[test]
fn should_force_accept_stall_coexec_guards_reason_packed_and_cap() {
    let single = ElectedDpEpPrefill::Single {
        graph: "prefill4096".into(),
        capacity: 4_096,
        complete: false,
        local_live_tokens: vec![4_096, 0, 0, 0],
    };
    let packed = ElectedDpEpPrefill::Packed {
        graph: "packed-terminal-prefill-b4-w256-p1024".into(),
        local_live_tokens: vec![1_024, 0, 0, 0],
    };
    let coexec_512 = DpEpStepDecision {
        kind: DpEpStepKind::HeteroMain,
        generation: 1,
        world_step: 1,
        graph: "hetero:coexec_prefill512|decode1".into(),
        per_rank_actions: vec![
            DpEpRankAction::Prefill("coexec_prefill512".into()),
            DpEpRankAction::Decode("decode1".into()),
        ],
        local_live_tokens: vec![512, 1],
        active_ranks: vec![true, true],
        fingerprint: ember_cuda::BatchFingerprint::unshaped(),
        split_midpoint_verify: None,
        hetero_parked_decode: 0,
        fleet_live_lanes: 1,
        hetero_split: None,
        cp_prefill: None,
    };
    let clamped_512 = StallSliceDecision {
        allowed_tokens: 512,
        chosen_rung: Some(512),
        target_envelope_us: 15_000,
        predicted_step_us: 12_000,
        kv_bucket: 0,
        reason: StallSliceReason::ClampedToEnvelope,
    };
    let within_full = StallSliceDecision {
        reason: StallSliceReason::WithinEnvelopeFull,
        ..clamped_512
    };
    let clamped_256 = StallSliceDecision {
        allowed_tokens: 256,
        chosen_rung: Some(256),
        ..clamped_512
    };

    assert!(should_force_accept_stall_coexec(
        &single,
        &coexec_512,
        Some(clamped_512)
    ));
    assert!(!should_force_accept_stall_coexec(
        &single,
        &coexec_512,
        Some(within_full)
    ));
    assert!(!should_force_accept_stall_coexec(
        &packed,
        &coexec_512,
        Some(clamped_512)
    ));
    assert!(!should_force_accept_stall_coexec(
        &single,
        &coexec_512,
        Some(clamped_256)
    ));
}
