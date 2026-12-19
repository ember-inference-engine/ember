//! Unit and live-swarm context-ramp regression tests for bucket-wide
//! multiplicative context-drift tracking and monotonic rung-cost envelopes in
//! [`super::DpEpSplitWorldController`] (`Refs #2516`).

use super::*;

fn make_b64_bids(delta_from_128: [f64; 5]) -> Vec<DpEpSplitMidpointBid> {
    let mut packeds = [0usize; MAX_DP_EP_SPLIT_RUNGS];
    packeds[..6].copy_from_slice(&[128, 157, 192, 256, 314, 384]);
    let mut expected_at = [0.0f64; MAX_DP_EP_SPLIT_RUNGS];
    expected_at[0] = 74.0;
    for i in 0..5 {
        expected_at[i + 1] = expected_at[0] + delta_from_128[i];
    }
    let mut delta_e = [0.0f64; MAX_DP_EP_SPLIT_PAIRS];
    for u in 0..6 {
        for v in (u + 1)..6 {
            delta_e[pair_index(u, v)] = (expected_at[v] - expected_at[u]).max(0.0);
        }
    }
    let mut bid = DpEpSplitMidpointBid::idle(64, 384, true);
    bid.submitted_lanes = 64;
    bid.total_ceiling = 384;
    bid.first_draft_floor = 128;
    bid.rung_count = 6;
    bid.packeds = packeds;
    bid.expected_at = expected_at;
    bid.delta_e = delta_e;
    vec![bid; 4]
}

fn record_fleet_step(
    world: &mut DpEpSplitWorldController,
    step: u64,
    batch: usize,
    packed: usize,
    lanes_per_rank: usize,
    emitted_per_rank: usize,
    wall_us: u64,
) {
    for r in 0..4 {
        world.record_outcome(
            r,
            DpEpSplitRankOutcome {
                world_step: step,
                batch,
                packed,
                submitted_lanes: lanes_per_rank,
                emitted_tokens: emitted_per_rank,
                wall_us,
                steady: true,
            },
        );
    }
}

fn calibrate_b64_short_ctx(
    world: &mut DpEpSplitWorldController,
    bids: &[DpEpSplitMidpointBid],
    step: &mut u64,
) {
    // 16k-context Export #1 B=64 latencies (us): 34, 37, 40, 46, 52, 58 ms.
    let short_wall = |p: usize| -> u64 {
        match p {
            128 => 34_000,
            157 => 37_000,
            192 => 40_000,
            256 => 46_000,
            314 => 52_000,
            384 => 58_000,
            _ => 60_000,
        }
    };
    let short_emit = |p: usize| -> usize {
        match p {
            128 => 74,
            157 => 76,
            192 => 78,
            256 => 80,
            314 => 81,
            384 => 82,
            _ => 74,
        }
    };
    for _ in 0..(6 * SPLIT_COST_PROBE_SAMPLES) {
        let d = world.elect(bids, *step);
        assert_eq!(d.reason, SplitVerifyReason::CostCalibration);
        record_fleet_step(
            world,
            *step,
            64,
            d.packed,
            64,
            short_emit(d.packed),
            short_wall(d.packed),
        );
        *step += 1;
    }
}

#[test]
fn kv_context_growth_scales_stale_wider_rungs_and_prevents_inversion_cascade() {
    let mut world = DpEpSplitWorldController::new(4);
    // Low-gain regime: wider rungs add +2..+8 tok/rank, well below the cost of
    // stepping up from 128 at both 16k and 150k context.
    let bids = make_b64_bids([2.0, 4.0, 6.0, 7.0, 8.0]);
    let lb = spec_load_bucket(256, 64, 4);
    let mut step = 1u64;
    calibrate_b64_short_ctx(&mut world, &bids, &mut step);

    // Steady exploitation at 16k settles cleanly on p=128.
    for _ in 0..4 {
        let d = world.elect(&bids, step);
        assert_eq!(d.packed, 128);
        assert_eq!(d.reason, SplitVerifyReason::Dinkelbach);
        record_fleet_step(&mut world, step, 64, d.packed, 64, 74, 34_000);
        step += 1;
    }
    let bi = world.bucket_index(64, lb).unwrap();
    assert!((world.buckets[bi].drift_scale - 1.0).abs() < 1e-6);

    // Context grows to 150k: p=128 rises 34 ms -> 60 ms (1.765x). Without
    // shared drift scaling, stale p=157..384 (37..58 ms) all invert below
    // 60 ms and trigger a 12-round cascade of wasted 83..118 ms launches.
    for round in 0..20 {
        let d = world.elect(&bids, step);
        assert_eq!(
            d.packed, 128,
            "round {round}: KV context growth on active p=128 must not invert stale wider rungs (got p={})",
            d.packed
        );
        assert_eq!(d.reason, SplitVerifyReason::Dinkelbach);
        record_fleet_step(&mut world, step, 64, d.packed, 64, 74, 60_000);
        step += 1;
    }

    let bi = world.bucket_index(64, lb).unwrap();
    let bucket = &world.buckets[bi];
    let expected_drift = 60_000.0 / 34_000.0;
    assert!(
        (bucket.drift_scale - expected_drift).abs() < 1e-3,
        "expected drift_scale ~{expected_drift:.4}, got {:.4}",
        bucket.drift_scale
    );
    // Every stale wider rung is co-scaled above p=128 (60 ms): p=256 ~81.2 ms, p=384 ~102.4 ms.
    let pos_128 = bucket.rung_index(128).unwrap();
    let pos_256 = bucket.rung_index(256).unwrap();
    let pos_384 = bucket.rung_index(384).unwrap();
    let est_128 = bucket.estimated_total_us_at(pos_128, 128);
    let est_256 = bucket.estimated_total_us_at(pos_256, 256);
    let est_384 = bucket.estimated_total_us_at(pos_384, 384);
    assert!((est_128 - 60_000.0).abs() < 200.0, "est_128={est_128:.1}");
    assert!(
        est_256 > 79_000.0 && est_256 < 83_000.0,
        "est_256={est_256:.1}"
    );
    assert!(
        est_384 > 100_000.0 && est_384 < 105_000.0,
        "est_384={est_384:.1}"
    );
    // Retrospective chained-wave audit agrees p=128 stays optimal (stream chaining preserved).
    let packeds = [128, 157, 192, 256, 314, 384];
    assert!(
        !bucket.calibrated_dinkelbach_prefers_wider_iter(
            &packeds,
            384,
            128,
            bids.iter(),
            256,
            64,
            384,
            128,
        ),
        "drift-scaled retrospective audit must not falsely break chaining on p=128"
    );
}

#[test]
fn kv_context_shrinkage_recovers_wider_rung_without_stale_inflation() {
    let mut world = DpEpSplitWorldController::new(4);
    let low_bids = make_b64_bids([2.0, 4.0, 6.0, 7.0, 8.0]);
    let lb = spec_load_bucket(256, 64, 4);
    let mut step = 1u64;
    calibrate_b64_short_ctx(&mut world, &low_bids, &mut step);

    // Ramp up to 150k context (`drift_scale ~ 1.765`).
    for _ in 0..6 {
        let d = world.elect(&low_bids, step);
        assert_eq!(d.packed, 128);
        record_fleet_step(&mut world, step, 64, 128, 64, 74, 60_000);
        step += 1;
    }
    let bi = world.bucket_index(64, lb).unwrap();
    assert!(world.buckets[bi].drift_scale > 1.7);

    // Long sessions finish; fresh 16k sessions drop p=128 back to 34 ms.
    for _ in 0..4 {
        let d = world.elect(&low_bids, step);
        assert_eq!(d.packed, 128);
        record_fleet_step(&mut world, step, 64, 128, 64, 74, 34_000);
        step += 1;
    }
    let bi = world.bucket_index(64, lb).unwrap();
    assert!(
        (world.buckets[bi].drift_scale - 1.0).abs() < 1e-3,
        "expected drift_scale to return to 1.0 after context shrink, got {:.4}",
        world.buckets[bi].drift_scale
    );

    // A high-confidence wave (+24 tok/rank at p=192) now sees p=192 back at 40 ms
    // (+6 ms over 34 ms -> threshold ~13 tok/rank) and upgrades immediately.
    let high_bids = make_b64_bids([12.0, 24.0, 25.0, 26.0, 26.0]);
    let d = world.elect(&high_bids, step);
    assert_eq!(
        d.packed, 192,
        "after context shrinks back to 16k, high-confidence wave must upgrade to p=192"
    );
}

#[test]
fn single_round_host_jitter_spike_leaves_drift_and_norm_unperturbed() {
    let mut world = DpEpSplitWorldController::new(4);
    let bids = make_b64_bids([2.0, 4.0, 6.0, 7.0, 8.0]);
    let lb = spec_load_bucket(256, 64, 4);
    let mut step = 1u64;
    calibrate_b64_short_ctx(&mut world, &bids, &mut step);

    for _ in 0..3 {
        let d = world.elect(&bids, step);
        assert_eq!(d.packed, 128);
        record_fleet_step(&mut world, step, 64, 128, 64, 74, 34_000);
        step += 1;
    }

    // One-round 95 ms OS/GC jitter spike followed by normal 34 ms rounds.
    let d_spike = world.elect(&bids, step);
    assert_eq!(d_spike.packed, 128);
    record_fleet_step(&mut world, step, 64, 128, 64, 74, 95_000);
    step += 1;

    let bi = world.bucket_index(64, lb).unwrap();
    assert!(
        (world.buckets[bi].drift_scale - 1.0).abs() < 1e-6,
        "1-round jitter spike must not move 3-sample median drift_scale: {:.4}",
        world.buckets[bi].drift_scale
    );
    let pos_128 = world.buckets[bi].rung_index(128).unwrap();
    assert!(
        (world.buckets[bi].rungs[pos_128].1.norm_median - 34_000.0).abs() < 1.0,
        "1-round jitter spike must not pollute norm_median"
    );

    let d_after = world.elect(&bids, step);
    assert_eq!(d_after.packed, 128);
    assert_eq!(d_after.reason, SplitVerifyReason::Dinkelbach);
}

#[test]
fn monotonic_envelope_prevents_negative_cost_upgrade_from_calibration_noise() {
    let mut world = DpEpSplitWorldController::new(4);
    let mut packeds = [0usize; MAX_DP_EP_SPLIT_RUNGS];
    packeds[..2].copy_from_slice(&[128, 192]);
    let mut bid = DpEpSplitMidpointBid::idle(64, 192, true);
    bid.submitted_lanes = 64;
    bid.total_ceiling = 192;
    bid.first_draft_floor = 128;
    bid.rung_count = 2;
    bid.packeds = packeds;
    bid.expected_at[0] = 74.0;
    bid.expected_at[1] = 74.0; // zero marginal token gain!
    let zero_gain_bids = vec![bid.clone(); 4];
    let mut step = 1u64;

    // Slight calibration noise inverts p=192 (40 ms) slightly below p=128 (41 ms).
    for _ in 0..(2 * SPLIT_COST_PROBE_SAMPLES) {
        let d = world.elect(&zero_gain_bids, step);
        let wall = if d.packed == 128 { 41_000 } else { 40_000 };
        record_fleet_step(&mut world, step, 64, d.packed, 64, 74, wall);
        step += 1;
    }

    // With zero marginal token gain, monotonic clamping (`t_192 >= t_128`) keeps
    // `dt == 0.0` so `0.0 - lambda * 0.0 > 0.0` is false -> stays on p=128!
    let d_zero = world.elect(&zero_gain_bids, step);
    assert_eq!(
        d_zero.packed, 128,
        "zero-gain round must not upgrade on noisy inverted wall measurement"
    );

    // Positive gain (`+1.0` tok/rank) STILL upgrades immediately when `t_192 <= t_128`.
    let mut pos_bid = bid;
    pos_bid.expected_at[1] = 75.0;
    pos_bid.delta_e[pair_index(0, 1)] = 1.0;
    let pos_bids = vec![pos_bid; 4];
    let d_pos = world.elect(&pos_bids, step);
    assert_eq!(
        d_pos.packed, 192,
        "positive-gain round must still upgrade when wider rung is at least as fast"
    );
}

#[test]
fn refresh_probe_reanchors_steeper_wider_rung_without_corrupting_drift_scale() {
    let mut world = DpEpSplitWorldController::new(4);
    let bids = make_b64_bids([2.0, 4.0, 6.0, 7.0, 8.0]);
    let lb = spec_load_bucket(256, 64, 4);
    let mut step = 1u64;
    calibrate_b64_short_ctx(&mut world, &bids, &mut step);

    // Run until periodic refresh triggers while at 150k context (`p=128 = 60 ms`).
    let mut refreshed_packed = None;
    for _ in 0..(REFRESH_INTERVAL_STEPS + 4) {
        let d = world.elect(&bids, step);
        if d.reason == SplitVerifyReason::CostCalibration {
            refreshed_packed = Some(d.packed);
            // Measure a steeper long-context latency on the refreshed rung (118 ms).
            record_fleet_step(&mut world, step, 64, d.packed, 64, 82, 118_000);
            break;
        }
        assert_eq!(d.packed, 128);
        record_fleet_step(&mut world, step, 64, d.packed, 64, 74, 60_000);
        step += 1;
    }
    let rp = refreshed_packed.expect("periodic refresh must fire");
    let bi = world.bucket_index(64, lb).unwrap();
    let bucket = &world.buckets[bi];
    let expected_drift = 60_000.0 / 34_000.0;
    assert!(
        (bucket.drift_scale - expected_drift).abs() < 1e-3,
        "refresh probe on steeper rung {rp} must not corrupt drift_scale: got {:.4} vs {:.4}",
        bucket.drift_scale,
        expected_drift
    );
    let pos_rp = bucket.rung_index(rp).unwrap();
    let est_rp = bucket.estimated_total_us_at(pos_rp, rp);
    assert!(
        est_rp > 110_000.0 && est_rp < 120_000.0,
        "refreshed rung {rp} must re-anchor near 118 ms (80/20 blend), got {est_rp:.1}"
    );
}

#[test]
fn live_swarm_b64_context_ramp_avoids_stale_inversion_and_lifts_throughput() {
    // End-to-end 180-round simulation mirroring live c4b6b40f8 B=64 context growth
    // (16k -> 150k tokens) across 6 rungs [128, 157, 192, 256, 314, 384].
    // Compare drift-tracked controller vs legacy raw-median baseline (where drift
    // is pinned at 1.0 and raw wall medians drift out of sync across rungs).
    let low_bids = make_b64_bids([2.0, 4.0, 6.0, 7.0, 8.0]);
    let true_wall = |p: usize, frac: f64| -> u64 {
        let short = match p {
            128 => 34_000.0,
            157 => 37_000.0,
            192 => 40_000.0,
            256 => 46_000.0,
            314 => 52_000.0,
            384 => 58_000.0,
            _ => 60_000.0,
        };
        let long = match p {
            128 => 60_000.0,
            157 => 67_500.0,
            192 => 73_400.0,
            256 => 83_300.0,
            314 => 94_000.0,
            384 => 118_200.0,
            _ => 120_000.0,
        };
        (short + (long - short) * frac).round() as u64
    };
    let true_emit = |p: usize| -> usize {
        match p {
            128 => 74,
            157 => 76,
            192 => 78,
            256 => 80,
            314 => 81,
            384 => 82,
            _ => 74,
        }
    };

    let mut drift_world = DpEpSplitWorldController::new(4);
    let mut step = 1u64;
    calibrate_b64_short_ctx(&mut drift_world, &low_bids, &mut step);

    let mut drift_toks = 0u64;
    let mut drift_us = 0u64;
    let mut drift_dinkelbach_wide = 0usize;
    for r in 0..180usize {
        let frac = (r as f64 / 120.0).min(1.0);
        let d = drift_world.elect(&low_bids, step);
        let w = true_wall(d.packed, frac);
        let e = true_emit(d.packed);
        if d.reason == SplitVerifyReason::Dinkelbach && d.packed >= 256 {
            drift_dinkelbach_wide += 1;
        }
        drift_toks += (e * 4) as u64;
        drift_us += w;
        record_fleet_step(&mut drift_world, step, 64, d.packed, 64, e, w);
        step += 1;
    }

    // Seed warm short-context 5-sample medians on the legacy baseline (mirroring
    // a bucket warmed up at short context before the multi-turn ramp to 150k,
    // where overturning each rung's 5-sample median takes 3 wasted rounds).
    let packeds = [128usize, 157, 192, 256, 314, 384];
    let mut legacy_rings = [RungTiming::default(); 6];
    for (i, &p) in packeds.iter().enumerate() {
        for _ in 0..WALL_RING_CAPACITY {
            legacy_rings[i].push_wall(true_wall(p, 0.0));
        }
    }
    let mut legacy_toks = 0u64;
    let mut legacy_us = 0u64;
    let mut legacy_wide = 0usize;
    let mut rate = WorldRate {
        tokens: 296.0 * 4.0,
        micros: 34_000.0 * 4.0,
    };
    let expected = [296.0, 304.0, 312.0, 320.0, 324.0, 328.0];
    for r in 0..180usize {
        let frac = (r as f64 / 120.0).min(1.0);
        let lambda = rate.rate();
        let mut chosen = 0usize;
        for u in 0..6 {
            chosen = u;
            if u + 1 >= 6 {
                break;
            }
            let t_u = legacy_rings[u].median_wall_us().unwrap() as f64;
            let mut up = false;
            for v in (u + 1)..6 {
                let t_v = legacy_rings[v].median_wall_us().unwrap() as f64;
                if (expected[v] - expected[u]) - lambda * (t_v - t_u) > 0.0 {
                    up = true;
                    break;
                }
            }
            if !up {
                break;
            }
        }
        let p = packeds[chosen];
        let w = true_wall(p, frac);
        let e = true_emit(p);
        if p >= 256 {
            legacy_wide += 1;
        }
        legacy_toks += (e * 4) as u64;
        legacy_us += w;
        legacy_rings[chosen].push_wall(w);
        rate.observe(e * 4, w);
    }

    let drift_tps = (drift_toks as f64) * 1e6 / (drift_us as f64);
    let legacy_tps = (legacy_toks as f64) * 1e6 / (legacy_us as f64);
    eprintln!(
        "B=64 16k->150k context ramp A/B (180 rounds): legacy={legacy_tps:.1} tok/s (wide_cascade={legacy_wide}) vs drift={drift_tps:.1} tok/s (dinkelbach_wide={drift_dinkelbach_wide})"
    );
    assert_eq!(
        drift_dinkelbach_wide, 0,
        "drift-tracked controller must trigger 0 false wide-rung Dinkelbach cascades"
    );
    assert!(
        legacy_wide >= 9,
        "expected legacy unscaled median to suffer multi-rung inversion cascade (got {legacy_wide})"
    );
    assert!(
        drift_tps > legacy_tps * 1.02,
        "expected >2% net throughput gain over legacy inversion cascade: drift={drift_tps:.1} vs legacy={legacy_tps:.1}"
    );
}

#[test]
fn alternating_rungs_gradual_context_ramp_tracks_drift_without_blind_spot() {
    // Alternating p=128 and p=192 every single round under a gradual +3%/round
    // KV-context ramp must still advance `drift_scale` continuously so unvisited
    // wider rungs (`p=256..384`) never fall behind and invert.
    let mut world = DpEpSplitWorldController::new(4);
    let low_bids = make_b64_bids([2.0, 4.0, 6.0, 7.0, 8.0]);
    let high_192_bids = make_b64_bids([3.0, 26.0, 27.0, 27.5, 28.0]);
    let lb = spec_load_bucket(256, 64, 4);
    let mut step = 1u64;
    calibrate_b64_short_ctx(&mut world, &low_bids, &mut step);

    for r in 0..20usize {
        let factor = 1.0 + 0.03 * (r + 1) as f64;
        let bids = if r % 2 == 0 {
            &low_bids
        } else {
            &high_192_bids
        };
        let d = world.elect(bids, step);
        assert!(
            d.packed <= 192 || d.reason == SplitVerifyReason::CostCalibration,
            "step {step} (factor {factor:.2}) must not false-upgrade to stale p={} ({:?})",
            d.packed,
            d.reason
        );
        let base_us = match d.packed {
            128 => 34_000.0,
            157 => 37_000.0,
            192 => 40_000.0,
            256 => 46_000.0,
            314 => 52_000.0,
            _ => 58_000.0,
        };
        let emit = if d.packed >= 192 { 100 } else { 74 };
        record_fleet_step(
            &mut world,
            step,
            64,
            d.packed,
            64,
            emit,
            (base_us * factor).round() as u64,
        );
        step += 1;
    }

    let bi = world.bucket_index(64, lb).unwrap();
    let bucket = &world.buckets[bi];
    assert!(
        bucket.drift_scale > 1.45,
        "alternating-rung gradual ramp (+60%) must advance drift_scale > 1.45, got {:.3}",
        bucket.drift_scale
    );
    let pos_256 = bucket.rung_index(256).unwrap();
    let est_256 = bucket.estimated_total_us_at(pos_256, 256);
    assert!(
        est_256 > 65_000.0,
        "unvisited p=256 must track gradual ramp above 65 ms, got {est_256:.1}"
    );
}
