use super::*;

const COEXEC_RUNGS: [usize; 6] = [128, 256, 512, 1_024, 2_048, 4_096];

#[test]
fn zero_decode_lanes_bypass_keeps_full_prefill_width() {
    let mut slicer = StallBoundedPrefillSlicer::default();
    let d = slicer.plan_slice(
        StallSliceRequest {
            active_decode_lanes: 0,
            interactive_active: false,
            pending_prefill_tokens: 8_192,
            kv_context_tokens: 100_000,
            prefill_wait_steps: 0,
        },
        &[256, 512, 1_024, 2_048, 4_096, 8_192],
    );
    assert_eq!(d.reason, StallSliceReason::PurePrefillFullWidth);
    assert_eq!(d.allowed_tokens, 8_192);
    assert_eq!(d.chosen_rung, Some(8_192));
    assert_eq!(slicer.snapshot().pure_prefill_steps, 1);
}

#[test]
fn interactive_lane_enforces_15ms_itl_envelope_and_snaps_to_signed_rung() {
    let mut slicer = StallBoundedPrefillSlicer::default();
    // Calibrate decode baseline at 6.0 ms (C=32 bucket) and shallow co-exec cost at 10 us/tok.
    for _ in 0..8 {
        slicer.observe_decode_step_us(32, 6_000, true);
    }
    // 10 us/tok * 512 = 5,120 us + 6,000 us = 11,120 us.
    for _ in 0..6 {
        slicer.observe_coexec_step_us(32, 512, 4_096, 11_120, true);
    }

    // Effective budget = 15,000 * 0.88 = 13,200 us -> ~7,200 us headroom -> ~720 tok -> snaps to 512 rung!
    let d = slicer.plan_slice(
        StallSliceRequest {
            active_decode_lanes: 32,
            interactive_active: true,
            pending_prefill_tokens: 4_096,
            kv_context_tokens: 4_096,
            prefill_wait_steps: 0,
        },
        &COEXEC_RUNGS,
    );
    assert_eq!(d.reason, StallSliceReason::ClampedToEnvelope);
    assert_eq!(d.chosen_rung, Some(512));
    assert_eq!(d.allowed_tokens, 512);
    assert!(
        d.predicted_step_us <= DEFAULT_INTERACTIVE_ITL_TARGET_US,
        "predicted {} us exceeded 15 ms SLA",
        d.predicted_step_us
    );
}

#[test]
fn deep_kv_context_128k_shrinks_slice_relative_to_shallow_4k_context() {
    let mut slicer = StallBoundedPrefillSlicer::default();
    for _ in 0..8 {
        slicer.observe_decode_step_us(16, 5_000, true);
    }
    // Shallow 4k context: cheap (~6 us/tok).
    for _ in 0..4 {
        slicer.observe_coexec_step_us(16, 1_024, 4_096, 11_144, true);
    }
    // Deep 128k context: heavy (~32 us/tok).
    for _ in 0..4 {
        slicer.observe_coexec_step_us(16, 256, 128_000, 13_192, true);
    }

    let shallow = slicer.plan_slice(
        StallSliceRequest {
            active_decode_lanes: 16,
            interactive_active: true,
            pending_prefill_tokens: 4_096,
            kv_context_tokens: 4_096,
            prefill_wait_steps: 0,
        },
        &COEXEC_RUNGS,
    );
    let deep = slicer.plan_slice(
        StallSliceRequest {
            active_decode_lanes: 16,
            interactive_active: true,
            pending_prefill_tokens: 4_096,
            kv_context_tokens: 128_000,
            prefill_wait_steps: 0,
        },
        &COEXEC_RUNGS,
    );

    assert_eq!(shallow.kv_bucket, 0);
    assert_eq!(deep.kv_bucket, 3);
    assert!(
        deep.allowed_tokens < shallow.allowed_tokens,
        "deep 128k slice ({}) must be strictly smaller than shallow 4k slice ({})",
        deep.allowed_tokens,
        shallow.allowed_tokens
    );
    assert!(deep.allowed_tokens <= 256);
}

#[test]
fn fast_attack_spike_immediately_clamps_and_slow_decay_recovers_cleanly() {
    let mut slicer = StallBoundedPrefillSlicer::default();
    for _ in 0..8 {
        slicer.observe_decode_step_us(8, 5_000, true);
    }
    let before = slicer.plan_slice(
        StallSliceRequest {
            active_decode_lanes: 8,
            interactive_active: true,
            pending_prefill_tokens: 4_096,
            kv_context_tokens: 2_048,
            prefill_wait_steps: 0,
        },
        &COEXEC_RUNGS,
    );
    assert!(before.allowed_tokens >= 1_024);

    // Inject a sudden 28 ms spike at 1,024 tokens -> fast-attack immediately clamps!
    slicer.observe_coexec_step_us(8, 1_024, 2_048, 28_000, true);
    let during_spike = slicer.plan_slice(
        StallSliceRequest {
            active_decode_lanes: 8,
            interactive_active: true,
            pending_prefill_tokens: 4_096,
            kv_context_tokens: 2_048,
            prefill_wait_steps: 0,
        },
        &COEXEC_RUNGS,
    );
    assert!(
        during_spike.allowed_tokens < before.allowed_tokens,
        "spike should clamp immediately: before={}, during={}",
        before.allowed_tokens,
        during_spike.allowed_tokens
    );
    assert_eq!(slicer.snapshot().envelope_violations, 1);

    // After 40 calm steps back at normal cost, envelope slowly decays and recovers width.
    for _ in 0..40 {
        slicer.observe_coexec_step_us(8, 256, 2_048, 6_600, true);
    }
    let recovered = slicer.plan_slice(
        StallSliceRequest {
            active_decode_lanes: 8,
            interactive_active: true,
            pending_prefill_tokens: 4_096,
            kv_context_tokens: 2_048,
            prefill_wait_steps: 0,
        },
        &COEXEC_RUNGS,
    );
    assert!(
        recovered.allowed_tokens > during_spike.allowed_tokens,
        "recovered ({}) should rise above clamped spike ({})",
        recovered.allowed_tokens,
        during_spike.allowed_tokens
    );
}

#[test]
fn starvation_override_guarantees_forward_progress_even_when_decode_saturates_envelope() {
    let mut slicer = StallBoundedPrefillSlicer::default();
    // Saturate decode baseline right at 13.5 ms (above 88% of 15 ms = 13.2 ms) in C=128 bucket.
    for _ in 0..10 {
        slicer.observe_decode_step_us(128, 13_500, true);
    }

    // While wait_steps < starvation_override_steps (16), prefill yields to interactive decode.
    let yielded = slicer.plan_slice(
        StallSliceRequest {
            active_decode_lanes: 128,
            interactive_active: true,
            pending_prefill_tokens: 4_096,
            kv_context_tokens: 64_000,
            prefill_wait_steps: 5,
        },
        &COEXEC_RUNGS,
    );
    assert_eq!(yielded.reason, StallSliceReason::YieldToInteractiveDecode);
    assert_eq!(yielded.allowed_tokens, 0);
    assert_eq!(yielded.chosen_rung, None);

    // Once wait_steps reaches starvation_override_steps, admit minimum floor rung (128).
    let rescued = slicer.plan_slice(
        StallSliceRequest {
            active_decode_lanes: 128,
            interactive_active: true,
            pending_prefill_tokens: 4_096,
            kv_context_tokens: 64_000,
            prefill_wait_steps: DEFAULT_STARVATION_OVERRIDE_STEPS,
        },
        &COEXEC_RUNGS,
    );
    assert_eq!(rescued.reason, StallSliceReason::StarvationOverrideFloor);
    assert_eq!(rescued.allowed_tokens, 128);
    assert_eq!(rescued.chosen_rung, Some(128));
    assert_eq!(slicer.snapshot().starvation_overrides, 1);
}

#[test]
fn mixed_240_agent_storm_simulation_holds_interactive_itl_under_15ms_p99() {
    let mut slicer = StallBoundedPrefillSlicer::default();
    let mut remaining_storm_tokens = 128_000usize;
    let mut wait_steps = 0u32;
    let mut itl_samples_us = Vec::with_capacity(200);

    // Plant model: decode base = 6.2 ms, 128k-context prefill cost = 24 us/tok.
    let true_decode_us = 6_200u64;
    let true_prefill_us_per_tok = 24u64;

    for _step in 0..200 {
        let kv_depth = 128_000 - remaining_storm_tokens;
        let decision = slicer.plan_slice(
            StallSliceRequest {
                active_decode_lanes: 240,
                interactive_active: true,
                pending_prefill_tokens: remaining_storm_tokens,
                kv_context_tokens: kv_depth,
                prefill_wait_steps: wait_steps,
            },
            &COEXEC_RUNGS,
        );
        if decision.allowed_tokens == 0 {
            wait_steps += 1;
            itl_samples_us.push(true_decode_us);
            slicer.observe_decode_step_us(240, true_decode_us, true);
        } else {
            wait_steps = 0;
            let step_us =
                true_decode_us + (decision.allowed_tokens as u64) * true_prefill_us_per_tok;
            itl_samples_us.push(step_us);
            slicer.observe_coexec_step_us(240, decision.allowed_tokens, kv_depth, step_us, true);
            remaining_storm_tokens = remaining_storm_tokens.saturating_sub(decision.allowed_tokens);
            if remaining_storm_tokens == 0 {
                // Next 128k storm arrival immediately enters the queue.
                remaining_storm_tokens = 128_000;
            }
        }
    }

    // After 5-step warm-up, steady-state p99 ITL MUST stay <= 15 ms AND storm drains continuously!
    let mut steady: Vec<u64> = itl_samples_us[5..].to_vec();
    steady.sort_unstable();
    let p99 = steady[(steady.len() * 99) / 100];
    assert!(
        p99 <= DEFAULT_INTERACTIVE_ITL_TARGET_US,
        "steady-state interactive p99 ITL ({p99} us) exceeded 15 ms target!"
    );
    assert!(
        slicer.snapshot().clamped_steps > 100,
        "expected continuous background prefill drain under clamped co-exec"
    );
}

#[test]
fn config_validation_and_snapshot_metrics_fail_closed() {
    let bad = StallSliceConfig {
        interactive_itl_target_us: 100,
        ..StallSliceConfig::default()
    };
    assert!(StallBoundedPrefillSlicer::new(bad).is_err());

    let bad_alpha = StallSliceConfig {
        ema_alpha: f64::NAN,
        ..StallSliceConfig::default()
    };
    assert!(StallBoundedPrefillSlicer::new(bad_alpha).is_err());

    let mut slicer = StallBoundedPrefillSlicer::default();
    // Zero-duration / zero-token observations are safe no-ops.
    slicer.observe_decode_step_us(16, 0, true);
    slicer.observe_coexec_step_us(16, 0, 4_096, 10_000, true);
    slicer.observe_coexec_step_us(16, 256, 4_096, 0, true);
    let snap = slicer.snapshot();
    assert_eq!(snap.decisions_total, 0);
    assert_eq!(snap.envelope_violations, 0);
    assert!(snap.bucket_ns_per_token[0] < snap.bucket_ns_per_token[3]);
}

#[test]
fn short_prompts_below_min_rung_select_min_rung_and_zero_pending_short_circuits() {
    let mut slicer = StallBoundedPrefillSlicer::default();
    // 1. pending == 0 short-circuits cleanly even when starvation_override_steps is reached.
    let empty = slicer.plan_slice(
        StallSliceRequest {
            active_decode_lanes: 200,
            interactive_active: true,
            pending_prefill_tokens: 0,
            kv_context_tokens: 64_000,
            prefill_wait_steps: 99,
        },
        &COEXEC_RUNGS,
    );
    assert_eq!(empty.reason, StallSliceReason::NothingPending);
    assert_eq!(empty.allowed_tokens, 0);
    assert_eq!(empty.chosen_rung, None);

    // 2. Short prompt (64 tokens < smallest rung 128) in PurePrefillFullWidth picks rung 128.
    let short_pure = slicer.plan_slice(
        StallSliceRequest {
            active_decode_lanes: 0,
            interactive_active: false,
            pending_prefill_tokens: 64,
            kv_context_tokens: 0,
            prefill_wait_steps: 0,
        },
        &COEXEC_RUNGS,
    );
    assert_eq!(short_pure.reason, StallSliceReason::PurePrefillFullWidth);
    assert_eq!(short_pure.chosen_rung, Some(128));
    assert_eq!(short_pure.allowed_tokens, 64);

    // 3. Short prompt (64 tokens < min rung 128) under interactive decode where safe budget >= 512
    //    MUST pick smallest covering rung (128), NOT `None`!
    let short_coexec = slicer.plan_slice(
        StallSliceRequest {
            active_decode_lanes: 4,
            interactive_active: true,
            pending_prefill_tokens: 64,
            kv_context_tokens: 4_096,
            prefill_wait_steps: 0,
        },
        &COEXEC_RUNGS,
    );
    assert_eq!(short_coexec.reason, StallSliceReason::WithinEnvelopeFull);
    assert_eq!(short_coexec.chosen_rung, Some(128));
    assert_eq!(short_coexec.allowed_tokens, 64);
}

#[test]
fn concurrency_buckets_and_regime_envelopes_prevent_cross_regime_poisoning() {
    let mut slicer = StallBoundedPrefillSlicer::default();
    // 1. Run sustained C=200 background-only co-exec waves at 38 ms (legal under 45 ms background SLA).
    for _ in 0..20 {
        slicer.observe_decode_step_us(200, 12_500, false);
        slicer.observe_coexec_step_us(200, 1_024, 32_768, 38_000, false);
    }
    let snap = slicer.snapshot();
    assert!(
        snap.background_upper_envelope_us > 30_000,
        "background envelope should reflect 38 ms chunks"
    );
    assert!(
        snap.interactive_upper_envelope_us < 10_000,
        "interactive envelope must remain unpoisoned by background-only chunks"
    );

    // 2. Concurrency drops sharply to C=1 with an interactive arrival:
    //    MUST use C=1 bucket (~3.2 ms) & clean interactive envelope -> immediate full/wide slice,
    //    NOT falsely yielded by stale C=200 decode base or 38 ms background envelope!
    let c1_interactive = slicer.plan_slice(
        StallSliceRequest {
            active_decode_lanes: 1,
            interactive_active: true,
            pending_prefill_tokens: 512,
            kv_context_tokens: 4_096,
            prefill_wait_steps: 0,
        },
        &COEXEC_RUNGS,
    );
    assert_eq!(
        c1_interactive.reason,
        StallSliceReason::WithinEnvelopeFull,
        "C=1 interactive arrival must not be poisoned by prior C=200 38 ms background chunks"
    );
    assert_eq!(c1_interactive.allowed_tokens, 512);
    assert_eq!(c1_interactive.chosen_rung, Some(512));
}

#[test]
fn coordinator_fleet_lockstep_plan_aggregates_all_ranks_into_one_shared_decision() {
    let mut coordinator = StallBoundedPrefillSlicer::default();
    coordinator.observe_fleet_step_us(16, 0, 0, &[4_800, 5_100, 5_400, 4_900], true);
    assert_eq!(coordinator.snapshot().decode_base_ema_us_by_c[1], 5_400);

    let per_rank = [
        StallSliceRequest {
            active_decode_lanes: 4,
            interactive_active: true,
            pending_prefill_tokens: 0,
            kv_context_tokens: 0,
            prefill_wait_steps: 0,
        },
        StallSliceRequest {
            active_decode_lanes: 4,
            interactive_active: false,
            pending_prefill_tokens: 2_048,
            kv_context_tokens: 100_000,
            prefill_wait_steps: 0,
        },
        StallSliceRequest {
            active_decode_lanes: 4,
            interactive_active: false,
            pending_prefill_tokens: 512,
            kv_context_tokens: 4_096,
            prefill_wait_steps: 0,
        },
        StallSliceRequest {
            active_decode_lanes: 4,
            interactive_active: false,
            pending_prefill_tokens: 0,
            kv_context_tokens: 0,
            prefill_wait_steps: 0,
        },
    ];
    let fleet_decision = coordinator.plan_fleet_lockstep_slice(&per_rank, &COEXEC_RUNGS);
    // Coordinator sees interactive_active = true (from rank 0) and worst-case kv_bucket = 3 (from rank 1),
    // emitting one single canonical decision for all 4 ranks to broadcast identically.
    assert_eq!(
        fleet_decision.target_envelope_us,
        DEFAULT_INTERACTIVE_ITL_TARGET_US
    );
    assert_eq!(fleet_decision.kv_bucket, 3);
    assert!(fleet_decision.chosen_rung.is_some());
    assert!(fleet_decision.allowed_tokens <= 512);
}
