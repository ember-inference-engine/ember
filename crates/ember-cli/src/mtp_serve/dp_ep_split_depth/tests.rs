use super::*;
use crate::mtp_serve::split_depth::{SplitDepthController, SplitLaneInput};

fn make_active_bid(
    local: &SplitDepthController,
    batch: usize,
    packeds: &[usize],
    lanes: &[SplitLaneInput<'_>],
) -> DpEpSplitMidpointBid {
    let max_packed = *packeds.last().unwrap();
    let (expected_at, delta_e) = local.causal_rung_matrix(lanes, packeds);
    DpEpSplitMidpointBid::active(batch, max_packed, lanes, packeds, expected_at, delta_e)
}

fn seed_c1_timings(ctrl: &mut DpEpSplitWorldController, walls: [(usize, u64); 3]) {
    let mut step = 1u64;
    for &(p, wall) in &walls {
        for _ in 0..SPLIT_COST_PROBE_SAMPLES {
            for rank in 0..4 {
                ctrl.record_outcome(
                    rank,
                    DpEpSplitRankOutcome {
                        world_step: step,
                        batch: 1,
                        packed: p,
                        submitted_lanes: usize::from(rank == 0),
                        emitted_tokens: if rank == 0 { (p / 2).max(1) } else { 0 },
                        wall_us: wall,
                        steady: true,
                    },
                );
            }
            step += 1;
        }
    }
}

#[test]
fn wall_median_tracks_partial_and_wrapped_rings() {
    let mut timing = RungTiming::default();
    assert_eq!(timing.median_wall_us(), None);
    let samples = [42, 14, 7, 35, 21, 14, 21, 70, 1, 63, 63, 7];
    for (i, &wall) in samples.iter().enumerate() {
        timing.push_wall(wall);
        let end = i + 1;
        let mut window = samples[end.saturating_sub(WALL_RING_CAPACITY)..end].to_vec();
        window.sort_unstable();
        assert_eq!(timing.median_wall_us(), Some(window[window.len() / 2]));
    }
}

#[test]
fn split_rate_charges_steady_rounds_with_zero_accounted_ids() {
    let mut ctrl = DpEpSplitWorldController::new(1);
    let mut obs = DpEpSplitRankOutcome {
        world_step: 1,
        batch: 1,
        packed: 8,
        submitted_lanes: 1,
        emitted_tokens: 0,
        wall_us: 100,
        steady: true,
    };
    ctrl.record_outcome(0, obs);
    assert_eq!(ctrl.rate_for(1, 1).unwrap().tokens, 0.0);
    obs.world_step += 1;
    obs.emitted_tokens = 4;
    ctrl.record_outcome(0, obs);
    let after_progress = ctrl.rate_for(1, 1).unwrap().rate();
    obs.world_step += 1;
    obs.emitted_tokens = 0;
    ctrl.record_outcome(0, obs);
    assert!(ctrl.rate_for(1, 1).unwrap().rate() < after_progress);
}

#[test]
fn c1_dp_ep_split_selects_p2_p4_p8_from_round_confidence_with_3_idle_peers() {
    let local = SplitDepthController::new();
    let mut world = DpEpSplitWorldController::new(4);
    let packeds = [2usize, 4, 8];
    // Realistic C1 split total walls: P2=11.0ms, P4=12.6ms, P8=15.5ms.
    seed_c1_timings(&mut world, [(2, 11_000), (4, 12_600), (8, 15_500)]);
    // Anchor lambda at ~0.00028 tok/us (~4.3 tok / 15.5 ms).
    for step in 100..120u64 {
        for rank in 0..4 {
            world.record_outcome(
                rank,
                DpEpSplitRankOutcome {
                    world_step: step,
                    batch: 1,
                    packed: 8,
                    submitted_lanes: usize::from(rank == 0),
                    emitted_tokens: if rank == 0 { 4 } else { 0 },
                    wall_us: 15_500,
                    steady: true,
                },
            );
        }
    }

    // Low confidence on draft 0 & 1 -> stop at P2 (saves 4.5 ms vs P8!).
    let low_conf = [0.20f32, 0.15, 0.99, 0.99, 0.99, 0.99, 0.99];
    let low_lane = [SplitLaneInput {
        slot: 0,
        generation: 1,
        ceiling: 8,
        confidence: &low_conf,
    }];
    let low_bids = [
        make_active_bid(&local, 1, &packeds, &low_lane),
        DpEpSplitMidpointBid::idle(1, 8, true),
        DpEpSplitMidpointBid::idle(1, 8, true),
        DpEpSplitMidpointBid::idle(1, 8, true),
    ];
    let d_low = world.elect(&low_bids, 1);
    assert_eq!(
        d_low.packed, 2,
        "low draft confidence should stop at P2: {d_low:?}"
    );
    assert_eq!(d_low.reason, SplitVerifyReason::Dinkelbach);

    // Strong drafts 0..2 then cliff at draft 3 -> stop at P4!
    let mid_conf = [0.95f32, 0.92, 0.88, 0.10, 0.99, 0.99, 0.99];
    let mid_lane = [SplitLaneInput {
        slot: 0,
        generation: 1,
        ceiling: 8,
        confidence: &mid_conf,
    }];
    let mid_bids = [
        make_active_bid(&local, 1, &packeds, &mid_lane),
        DpEpSplitMidpointBid::idle(1, 8, true),
        DpEpSplitMidpointBid::idle(1, 8, true),
        DpEpSplitMidpointBid::idle(1, 8, true),
    ];
    let d_mid = world.elect(&mid_bids, 2);
    assert_eq!(d_mid.packed, 4, "mid cliff should stop at P4: {d_mid:?}");
    assert_eq!(d_mid.reason, SplitVerifyReason::Dinkelbach);

    // High confidence across drafts 0..3 -> upgrade to P8!
    let high_conf = [0.97f32, 0.96, 0.95, 0.94, 0.93, 0.92, 0.91];
    let high_lane = [SplitLaneInput {
        slot: 0,
        generation: 1,
        ceiling: 8,
        confidence: &high_conf,
    }];
    let high_bids = [
        make_active_bid(&local, 1, &packeds, &high_lane),
        DpEpSplitMidpointBid::idle(1, 8, true),
        DpEpSplitMidpointBid::idle(1, 8, true),
        DpEpSplitMidpointBid::idle(1, 8, true),
    ];
    let d_high = world.elect(&high_bids, 3);
    assert_eq!(
        d_high.packed, 8,
        "high confidence should elect P8: {d_high:?}"
    );
    assert_eq!(d_high.reason, SplitVerifyReason::Dinkelbach);
}

#[test]
fn causal_filtration_invariance_holds_across_all_four_dp_ep_ranks() {
    // Prove mathematically on CPU that `{P_t = P_u}` is strictly invariant
    // to arbitrary adversarial mutation of every un-admitted deeper
    // confidence `d >= L_{r,i}(P_u)` across all 4 independent DP ranks.
    let local = SplitDepthController::new();
    let mut world = DpEpSplitWorldController::new(4);
    let packeds = [2usize, 4, 8];
    seed_c1_timings(&mut world, [(2, 11_000), (4, 13_000), (8, 16_500)]);

    // At C1 stopping at P2 (`L=2`): only `c[0]` (admitted) and `c[1]`
    // (immediate frontier) belong to `\mathcal{F}_2`; `c[2..7]` must NEVER
    // affect stopping at P2.
    for tail_val in [0.0f32, 0.5, 1.0] {
        let conf = [
            0.35f32, 0.15, tail_val, tail_val, tail_val, tail_val, tail_val,
        ];
        let lane = [SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 8,
            confidence: &conf,
        }];
        let bids = [
            make_active_bid(&local, 1, &packeds, &lane),
            DpEpSplitMidpointBid::idle(1, 8, true),
            DpEpSplitMidpointBid::idle(1, 8, true),
            DpEpSplitMidpointBid::idle(1, 8, true),
        ];
        let d = world.elect(&bids, 10);
        assert_eq!(d.packed, 2, "tail={tail_val} leaked past F_2: {d:?}");
    }

    // At C1 stopping at P4 (`L=4`): `c[4..7]` must NEVER affect stopping at P4.
    for tail_val in [0.0f32, 0.5, 1.0] {
        let conf = [0.95f32, 0.90, 0.85, 0.08, tail_val, tail_val, tail_val];
        let lane = [SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 8,
            confidence: &conf,
        }];
        let bids = [
            make_active_bid(&local, 1, &packeds, &lane),
            DpEpSplitMidpointBid::idle(1, 8, true),
            DpEpSplitMidpointBid::idle(1, 8, true),
            DpEpSplitMidpointBid::idle(1, 8, true),
        ];
        let d = world.elect(&bids, 11);
        assert_eq!(d.packed, 4, "tail={tail_val} leaked past F_4: {d:?}");
    }

    // Multi-rank B4 (`packeds = [5, 13, 32]`, 4 active lanes per rank -> kept `[13, 32]`):
    // Verify when stopping at P13 (`L_i <= 4` on each lane, here uniform conf so
    // each of 4 lanes gets L_i = 3 or 4, max admitted index <= 3), mutating
    // `c[4..7]` across ALL 4 ranks leaves P13 strictly unchanged.
    let b4_packeds = [5usize, 13, 32];
    let mut step = 200u64;
    for &(p, wall) in &[(13usize, 18_000u64), (32, 26_000)] {
        for _ in 0..SPLIT_COST_PROBE_SAMPLES {
            for rank in 0..4 {
                world.record_outcome(
                    rank,
                    DpEpSplitRankOutcome {
                        world_step: step,
                        batch: 4,
                        packed: p,
                        submitted_lanes: 4,
                        emitted_tokens: if p == 13 { 10 } else { 12 },
                        wall_us: wall,
                        steady: true,
                    },
                );
            }
            step += 1;
        }
    }
    for tail_val in [0.0f32, 1.0] {
        let conf = [0.70f32, 0.45, 0.10, 0.05, tail_val, tail_val, tail_val];
        let lanes: Vec<SplitLaneInput<'_>> = (0..4)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 8,
                confidence: &conf,
            })
            .collect();
        let bids: Vec<_> = (0..4)
            .map(|_| make_active_bid(&local, 4, &b4_packeds, &lanes))
            .collect();
        let d = world.elect(&bids, 20);
        assert_eq!(
            d.packed, 13,
            "multi-rank B4 tail={tail_val} leaked past F_13: {d:?}"
        );
    }
}

#[test]
fn c64_and_p256_catalog_filter_prunes_b_plus_1_and_probes_widest_first() {
    let local = SplitDepthController::new();
    let mut world = DpEpSplitWorldController::new(4);

    // C64 B=16 (`[17, 28, 47, 78, 128]`), 16 lanes/rank -> min_packed = 32 ->
    // prunes `17` and `28`, probes `128`, `78`, `47` (2 steady samples each).
    let packeds = [17usize, 28, 47, 78, 128];
    let conf = [0.85f32; 7];
    let lanes: Vec<SplitLaneInput<'_>> = (0..16)
        .map(|slot| SplitLaneInput {
            slot,
            generation: 1,
            ceiling: 8,
            confidence: &conf,
        })
        .collect();
    let bids: Vec<_> = (0..4)
        .map(|_| make_active_bid(&local, 16, &packeds, &lanes))
        .collect();

    let mut probed = Vec::new();
    for step in 1..=6u64 {
        let d = world.elect(&bids, step);
        assert_eq!(d.reason, SplitVerifyReason::CostCalibration);
        probed.push(d.packed);
        for rank in 0..4 {
            world.record_outcome(
                rank,
                DpEpSplitRankOutcome {
                    world_step: step,
                    batch: 16,
                    packed: d.packed,
                    submitted_lanes: 16,
                    emitted_tokens: 48,
                    wall_us: match d.packed {
                        47 => 25_000,
                        78 => 33_000,
                        128 => 49_000,
                        _ => unreachable!(),
                    },
                    steady: true,
                },
            );
        }
    }
    assert_eq!(probed, vec![128, 128, 78, 78, 47, 47]);
    assert_eq!(world.steady_samples(16, 17, 4), 0);
    assert_eq!(world.steady_samples(16, 28, 4), 0);
    assert_eq!(world.median_wall_us(16, 47, 4), Some(25_000));
    assert_eq!(world.median_wall_us(16, 78, 4), Some(33_000));
    assert_eq!(world.median_wall_us(16, 128, 4), Some(49_000));

    // C256 B=64 on C64 (`[65, 128]`), 64 lanes/rank -> min_packed = 128 ->
    // `65` pruned, single candidate `128`, zero wasted `65` probes.
    let b64_c64 = [65usize, 128];
    let lanes64: Vec<SplitLaneInput<'_>> = (0..64)
        .map(|slot| SplitLaneInput {
            slot,
            generation: 1,
            ceiling: 8,
            confidence: &conf,
        })
        .collect();
    let bids64: Vec<_> = (0..4)
        .map(|_| make_active_bid(&local, 64, &b64_c64, &lanes64))
        .collect();
    let d64 = world.elect(&bids64, 1);
    assert_eq!(d64.packed, 128);
    assert_eq!(d64.reason, SplitVerifyReason::SingleCandidate);

    // C256 B=64 on P256 (`[65, 129, 256]`), 64 lanes/rank -> `129 >= 128`
    // kept alongside `256`!
    let b64_p256 = [65usize, 129, 256];
    let bids64_p256: Vec<_> = (0..4)
        .map(|_| make_active_bid(&local, 64, &b64_p256, &lanes64))
        .collect();
    let d_p256 = world.elect(&bids64_p256, 2);
    assert_eq!(d_p256.packed, 256);
    assert_eq!(d_p256.reason, SplitVerifyReason::CostCalibration);
}

#[test]
fn masked_c64_election_uses_maximum_rank_local_first_draft_floor() {
    let local = SplitDepthController::new();
    let mut world = DpEpSplitWorldController::new(4);
    let packeds = [9, 24, 64];
    let bids = |confidence: &[f32], peer_lanes: usize| {
        let lane = |slot, ceiling| SplitLaneInput {
            slot,
            generation: 1,
            ceiling,
            confidence,
        };
        let saturated: [_; 8] = std::array::from_fn(|i| lane(i, if i == 0 { 8 } else { 1 }));
        let peer: Vec<_> = (0..peer_lanes).map(|i| lane(i, 4)).collect();
        [
            make_active_bid(&local, 8, &packeds, &saturated),
            make_active_bid(&local, 8, &packeds, &peer),
            DpEpSplitMidpointBid::idle(8, 64, true),
            DpEpSplitMidpointBid::idle(8, 64, true),
        ]
    };

    // Rank floors are 8+1 and 4+4, not max(8,4) + max(1,4).
    // Probe P9 and P24, but not P64: P24 covers both ceilings (15, 16).
    let low = bids(&[0.01; 7], 4);
    let high = bids(&[0.99; 7], 4);
    let mut step = 1;
    for (packed, wall_us) in [(24, 22_000), (9, 20_000)] {
        for _ in 0..SPLIT_COST_PROBE_SAMPLES {
            for input in [&low, &high] {
                let d = world.elect(input, step);
                assert_eq!(
                    (d.packed, d.reason),
                    (packed, SplitVerifyReason::CostCalibration)
                );
            }
            for (rank, b) in low.iter().enumerate() {
                world.record_outcome(
                    rank,
                    DpEpSplitRankOutcome {
                        world_step: step,
                        batch: 8,
                        packed,
                        submitted_lanes: b.submitted_lanes,
                        emitted_tokens: b.submitted_lanes,
                        wall_us,
                        steady: true,
                    },
                );
            }
            step += 1;
        }
    }
    for (input, packed) in [(&low, 9), (&high, 24)] {
        let d = world.elect(input, step);
        assert_eq!(
            (d.packed, d.reason),
            (packed, SplitVerifyReason::Dinkelbach)
        );
        step += 1;
    }

    // A fifth drafting peer lane raises its floor to 10, ruling out P9
    // even when all the draft confidences are low.
    let d = world.elect(&bids(&[0.01; 7], 5), step);
    assert_eq!((d.packed, d.reason), (24, SplitVerifyReason::CeilingCap));
}

#[test]
fn non_monotone_wider_faster_rung_and_ineligible_fallback_behave_safely() {
    let local = SplitDepthController::new();
    let mut world = DpEpSplitWorldController::new(4);
    let packeds = [2usize, 4, 8];
    // Suppose P8 is measured faster than P4 (e.g. better kernel tile at P8):
    // Dinkelbach must upgrade past P4 to P8 even on modest confidence.
    seed_c1_timings(&mut world, [(2, 11_000), (4, 15_000), (8, 13_500)]);
    let conf = [0.92f32, 0.88, 0.80, 0.25, 0.10, 0.10, 0.10];
    let lane = [SplitLaneInput {
        slot: 0,
        generation: 1,
        ceiling: 8,
        confidence: &conf,
    }];
    let bids = [
        make_active_bid(&local, 1, &packeds, &lane),
        DpEpSplitMidpointBid::idle(1, 8, true),
        DpEpSplitMidpointBid::idle(1, 8, true),
        DpEpSplitMidpointBid::idle(1, 8, true),
    ];
    let d = world.elect(&bids, 1);
    assert_eq!(d.packed, 8, "faster wider rung must beat slower P4: {d:?}");

    // Any ineligible rank forces all 4 ranks onto the pre-elected `max_packed`.
    let fallback_bids = [
        make_active_bid(&local, 1, &packeds, &lane),
        DpEpSplitMidpointBid::fallback(1, 8),
        DpEpSplitMidpointBid::idle(1, 8, true),
        DpEpSplitMidpointBid::idle(1, 8, true),
    ];
    let df = world.elect(&fallback_bids, 2);
    assert_eq!(df.packed, 8);
    assert_eq!(df.reason, SplitVerifyReason::WorldElected);
}

#[test]
fn four_rank_midpoint_board_agrees_concurrently_and_aborts_cleanly() {
    let progress = ProgressClock::new(4);
    let state = Arc::new(DpEpSplitMidpointState::new(
        4,
        Duration::from_secs(5),
        Arc::clone(&progress),
    ));
    let local = SplitDepthController::new();
    let packeds = [2usize, 4, 8];
    {
        let mut ctrl = state.controller().lock().unwrap();
        seed_c1_timings(&mut ctrl, [(2, 11_000), (4, 12_600), (8, 15_500)]);
    }

    let conf = [0.15f32, 0.10, 0.90, 0.90, 0.90, 0.90, 0.90];
    let handles: Vec<_> = (0..4)
        .map(|rank| {
            let s = Arc::clone(&state);
            let l = local.clone();
            std::thread::spawn(move || {
                let bid = if rank == 0 {
                    let lane = [SplitLaneInput {
                        slot: 0,
                        generation: 1,
                        ceiling: 8,
                        confidence: &conf,
                    }];
                    make_active_bid(&l, 1, &packeds, &lane)
                } else {
                    DpEpSplitMidpointBid::idle(1, 8, true)
                };
                let d = s.agree(rank, bid).expect("agreed");
                assert_eq!(s.take_rank_agreed(rank), Some((1, d.packed)));
                assert_eq!(s.take_rank_agreed(rank), None);
                d
            })
        })
        .collect();
    let decisions: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert!(decisions.iter().all(|d| d.packed == 2));

    // Abort wakes waiting peers immediately without hanging.
    let s_wait = Arc::clone(&state);
    let waiter =
        std::thread::spawn(move || s_wait.agree(0, DpEpSplitMidpointBid::idle(1, 8, true)));
    std::thread::sleep(Duration::from_millis(10));
    state.abort(1, "phase-1 proposal failed");
    assert!(waiter.join().unwrap().is_err());
}

#[test]
fn single_active_rank_matches_split_depth_controller_on_64_confidence_curves() {
    use crate::mtp_serve::NamedSpecGraph;
    let mut local = SplitDepthController::new();
    let mut world = DpEpSplitWorldController::new(4);
    let packeds = [2usize, 4, 8];
    let graphs: Vec<NamedSpecGraph> = packeds
        .iter()
        .map(|&p| NamedSpecGraph {
            name: format!("packed-verify1x8-drafts7-tokens{p}"),
            graph: ember_core::mtp::SpecGraph {
                batch: 1,
                width: 8,
                drafts: 7,
                packed: p,
            },
            device_prefix: true,
            draft_bindings: false,
            state_rows_per_request: 8,
            draft_cursor_lag: None,
        })
        .collect();
    let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();

    // Seed identical timings (`draft=3000, mid=0, verify={8000,9600,12500}` ->
    // total `{11000, 12600, 15500}`) and identical rate `lambda = 4.0 / 15500`
    // into both controllers.
    let mut step = 1u64;
    for &(p, total) in &[(2usize, 11_000u64), (4, 12_600), (8, 15_500)] {
        for _ in 0..SPLIT_COST_PROBE_SAMPLES {
            local.observe_round_with_host(1, p, 3_000, 0, total - 3_000, 0, true, 4, &[]);
            for rank in 0..4 {
                world.record_outcome(
                    rank,
                    DpEpSplitRankOutcome {
                        world_step: step,
                        batch: 1,
                        packed: p,
                        submitted_lanes: usize::from(rank == 0),
                        emitted_tokens: if rank == 0 { 4 } else { 0 },
                        wall_us: total,
                        steady: true,
                    },
                );
            }
            step += 1;
        }
    }
    // Stabilize both `rates` identically on the same `(emitted=4, total=15500)`.
    for s in 0..20u64 {
        local.observe_round_with_host(1, 8, 3_000, 0, 12_500, 0, true, 4, &[]);
        for rank in 0..4 {
            world.record_outcome(
                rank,
                DpEpSplitRankOutcome {
                    world_step: 100 + s,
                    batch: 1,
                    packed: 8,
                    submitted_lanes: usize::from(rank == 0),
                    emitted_tokens: if rank == 0 { 4 } else { 0 },
                    wall_us: 15_500,
                    steady: true,
                },
            );
        }
    }

    let mut rng: u64 = 0x5eed_cafe_1234_5678;
    let mut next_f32 = || {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((rng >> 40) as f32) / ((1u32 << 24) as f32)
    };
    let mut seen = [0usize; 3];
    for i in 0..64u64 {
        let conf: [f32; 7] = std::array::from_fn(|_| next_f32());
        let lane = [SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 8,
            confidence: &conf,
        }];
        let tp_choice = local.choose_verify_graph(1, &lane, &refs);
        let bids = [
            make_active_bid(&local, 1, &packeds, &lane),
            DpEpSplitMidpointBid::idle(1, 8, true),
            DpEpSplitMidpointBid::idle(1, 8, true),
            DpEpSplitMidpointBid::idle(1, 8, true),
        ];
        // Keep `steps_since_refresh` below threshold during parity sweep.
        world.clear_refresh_counters();
        let dp_choice = world.elect(&bids, 1 + i);
        assert_eq!(
            dp_choice.packed, tp_choice.packed,
            "curve {i} ({conf:?}): dp={dp_choice:?} vs tp={tp_choice:?}"
        );
        match dp_choice.packed {
            2 => seen[0] += 1,
            4 => seen[1] += 1,
            8 => seen[2] += 1,
            other => panic!("unexpected packed {other}"),
        }
    }
    assert!(
        seen.iter().all(|&c| c > 0),
        "parity sweep should exercise all three C1 rungs (P2, P4, P8): {seen:?}"
    );
}

#[test]
fn periodic_refresh_stays_causal_and_adapts_to_context_growth() {
    let local = SplitDepthController::new();
    let mut world = DpEpSplitWorldController::new(4);
    let packeds = [2usize, 4, 8];
    seed_c1_timings(&mut world, [(2, 11_000), (4, 12_500), (8, 15_000)]);

    // Drive `REFRESH_INTERVAL_STEPS - 1` rounds on P8 so P2/P4 grow stale.
    let high_conf = [0.97f32; 7];
    let low_conf = [0.10f32; 7];
    let high_lane = [SplitLaneInput {
        slot: 0,
        generation: 1,
        ceiling: 8,
        confidence: &high_conf,
    }];
    let low_lane = [SplitLaneInput {
        slot: 0,
        generation: 1,
        ceiling: 8,
        confidence: &low_conf,
    }];
    let high_bids = [
        make_active_bid(&local, 1, &packeds, &high_lane),
        DpEpSplitMidpointBid::idle(1, 8, true),
        DpEpSplitMidpointBid::idle(1, 8, true),
        DpEpSplitMidpointBid::idle(1, 8, true),
    ];
    let low_bids = [
        make_active_bid(&local, 1, &packeds, &low_lane),
        DpEpSplitMidpointBid::idle(1, 8, true),
        DpEpSplitMidpointBid::idle(1, 8, true),
        DpEpSplitMidpointBid::idle(1, 8, true),
    ];
    for step in 1..REFRESH_INTERVAL_STEPS {
        let d = world.elect(&high_bids, step);
        assert_eq!(d.packed, 8);
        assert_eq!(d.reason, SplitVerifyReason::Dinkelbach);
    }

    // On the exact refresh tick, both `high_bids` and `low_bids` MUST probe
    // the exact same stalest rung (zero dependence on round `t`'s drafts!).
    let mut world_clone = world.clone();
    let r_high = world.elect(&high_bids, REFRESH_INTERVAL_STEPS);
    let r_low = world_clone.elect(&low_bids, REFRESH_INTERVAL_STEPS);
    assert_eq!(r_high.reason, SplitVerifyReason::CostCalibration);
    assert_eq!(r_low.reason, SplitVerifyReason::CostCalibration);
    assert_eq!(
        r_high.packed, r_low.packed,
        "refresh tick must be strictly causal and independent of round t confidence"
    );
    assert_ne!(
        r_high.packed, 8,
        "refresh must probe a stale non-winning rung"
    );

    // Record new longer-context wall timings for P8 (15 ms -> 24 ms) across
    // 3 steady steps and verify the 5-sample median flips cleanly.
    for s in 0..3u64 {
        for rank in 0..4 {
            world.record_outcome(
                rank,
                DpEpSplitRankOutcome {
                    world_step: 500 + s,
                    batch: 1,
                    packed: 8,
                    submitted_lanes: usize::from(rank == 0),
                    emitted_tokens: if rank == 0 { 4 } else { 0 },
                    wall_us: 24_000,
                    steady: true,
                },
            );
        }
    }
    assert_eq!(world.median_wall_us(1, 8, 1), Some(24_000));
}

#[test]
fn dominated_rung_backs_off_refresh_causally_and_resets_on_regime_shift() {
    let local = SplitDepthController::new();
    let mut world = DpEpSplitWorldController::new(4);
    // Simulate C256-like 2-rung family (`P=129` heavily dominated by `P=256`).
    let packeds = [129usize, 256];
    let mut step = 1u64;
    for &(p, emitted, wall) in &[(129usize, 110usize, 80_000u64), (256, 210, 90_000)] {
        for _ in 0..SPLIT_COST_PROBE_SAMPLES {
            for rank in 0..4 {
                world.record_outcome(
                    rank,
                    DpEpSplitRankOutcome {
                        world_step: step,
                        batch: 64,
                        packed: p,
                        submitted_lanes: 64,
                        emitted_tokens: emitted,
                        wall_us: wall,
                        steady: true,
                    },
                );
            }
            step += 1;
        }
    }
    let high_conf = [0.92f32; 7];
    let lanes: Vec<SplitLaneInput<'_>> = (0..64)
        .map(|slot| SplitLaneInput {
            slot,
            generation: 1,
            ceiling: 8,
            confidence: &high_conf,
        })
        .collect();
    let bids = [
        make_active_bid(&local, 64, &packeds, &lanes),
        make_active_bid(&local, 64, &packeds, &lanes),
        make_active_bid(&local, 64, &packeds, &lanes),
        make_active_bid(&local, 64, &packeds, &lanes),
    ];

    // Steps 1..63 exploit P=256; step 64 fires the first periodic refresh on P=129.
    for s in 1..REFRESH_INTERVAL_STEPS {
        let d = world.elect(&bids, s);
        assert_eq!(d.packed, 256);
        assert_eq!(d.reason, SplitVerifyReason::Dinkelbach);
    }
    let first_refresh = world.elect(&bids, REFRESH_INTERVAL_STEPS);
    assert_eq!(first_refresh.packed, 129);
    assert_eq!(first_refresh.reason, SplitVerifyReason::CostCalibration);

    // Record dominated steady outcome for P=129 (110/80ms << 0.85 * 210/90ms).
    for rank in 0..4 {
        world.record_outcome(
            rank,
            DpEpSplitRankOutcome {
                world_step: 200,
                batch: 64,
                packed: 129,
                submitted_lanes: 64,
                emitted_tokens: 110,
                wall_us: 80_000,
                steady: true,
            },
        );
    }

    // Next 64 steps (`65..=128`) MUST NOT re-probe P=129 (backed off to 128 steps!),
    // and the 64-step tick at step 128 must reset `steps_since_refresh` to 0 so
    // `elect()` does not rescan `rungs` on every subsequent step.
    for s in (REFRESH_INTERVAL_STEPS + 1)..=(REFRESH_INTERVAL_STEPS * 2) {
        let d = world.elect(&bids, s);
        assert_eq!(
            d.packed, 256,
            "dominated rung must back off at step {s}, got {d:?}"
        );
        assert_eq!(d.reason, SplitVerifyReason::Dinkelbach);
    }
    assert_eq!(
        world.steps_since_refresh_for(64, 4),
        Some(0),
        "refresh counter must reset on the 64-step tick even when all rungs are backed off"
    );

    // At step `64 + 128 = 192`, P=129 becomes due again and refreshes causally.
    for s in (REFRESH_INTERVAL_STEPS * 2 + 1)..(REFRESH_INTERVAL_STEPS * 3) {
        assert_eq!(world.elect(&bids, s).packed, 256);
    }
    let second_refresh = world.elect(&bids, REFRESH_INTERVAL_STEPS * 3);
    assert_eq!(second_refresh.packed, 129);
    assert_eq!(second_refresh.reason, SplitVerifyReason::CostCalibration);

    // Regime shift: if `best_rung_rate` slows down so P=129 is no longer dominated,
    // backoff resets immediately and P=129 is due after `REFRESH_INTERVAL_STEPS` (64).
    for s in 0..40u64 {
        for rank in 0..4 {
            world.record_outcome(
                rank,
                DpEpSplitRankOutcome {
                    world_step: 400 + s,
                    batch: 64,
                    packed: 256,
                    submitted_lanes: 64,
                    emitted_tokens: 100,
                    wall_us: 120_000,
                    steady: true,
                },
            );
        }
    }
    let next_step = REFRESH_INTERVAL_STEPS * 4;
    for s in (REFRESH_INTERVAL_STEPS * 3 + 1)..next_step {
        let _ = world.elect(&bids, s);
    }
    let reset_refresh = world.elect(&bids, next_step);
    assert_eq!(reset_refresh.packed, 129);
    assert_eq!(reset_refresh.reason, SplitVerifyReason::CostCalibration);
}

#[test]
fn dinkelbach_exploitation_never_increments_backoff_and_backed_off_rung_does_not_starve_stale_sibling(
) {
    let local = SplitDepthController::new();
    let mut world = DpEpSplitWorldController::new(4);
    let packeds = [47usize, 78, 128];
    let mut step = 1u64;
    for &(p, emitted, wall) in &[
        (47usize, 24usize, 20_500u64),
        (78, 52, 25_000),
        (128, 90, 33_000),
    ] {
        for _ in 0..SPLIT_COST_PROBE_SAMPLES {
            for rank in 0..4 {
                world.record_outcome(
                    rank,
                    DpEpSplitRankOutcome {
                        world_step: step,
                        batch: 16,
                        packed: p,
                        submitted_lanes: 16,
                        emitted_tokens: emitted,
                        wall_us: wall,
                        steady: true,
                    },
                );
            }
            step += 1;
        }
    }
    let high_conf = [0.92f32; 7];
    let low_conf = [0.20f32; 7];
    let mk_bids = |conf: &[f32; 7]| {
        let lanes: Vec<SplitLaneInput<'_>> = (0..16)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 8,
                confidence: conf,
            })
            .collect();
        [
            make_active_bid(&local, 16, &packeds, &lanes),
            make_active_bid(&local, 16, &packeds, &lanes),
            make_active_bid(&local, 16, &packeds, &lanes),
            make_active_bid(&local, 16, &packeds, &lanes),
        ]
    };
    let high_bids = mk_bids(&high_conf);
    let low_bids = mk_bids(&low_conf);

    // Repeated low-confidence Dinkelbach exploitation on P=47 must NEVER
    // bump its refresh backoff shift, even though low-confidence P=47 emits
    // at < 0.85x of high-confidence P=128's rate.
    for s in 1..=10u64 {
        let d = world.elect(&low_bids, s);
        assert_eq!(d.packed, 47);
        assert_eq!(d.reason, SplitVerifyReason::Dinkelbach);
        for rank in 0..4 {
            world.record_outcome(
                rank,
                DpEpSplitRankOutcome {
                    world_step: 100 + s,
                    batch: 16,
                    packed: 47,
                    submitted_lanes: 16,
                    emitted_tokens: 24,
                    wall_us: 20_500,
                    steady: true,
                },
            );
        }
    }
    assert_eq!(
        world.rung_mut(16, 47, 4).unwrap().refresh_backoff_shift,
        0,
        "Dinkelbach exploitation must never increment refresh_backoff_shift"
    );

    // When P=47 is the stalest rung overall (`last = 1`) and is backed off
    // (`shift = 2`, interval = 256), a due un-backed-off sibling P=78
    // (`last = 5`, age >= 64) must still be refreshed via fallback rather
    // than being starved behind P=47.
    world.rung_mut(16, 47, 4).unwrap().refresh_backoff_shift = 2;
    world.rung_mut(16, 47, 4).unwrap().last_used_step = 1;
    world.rung_mut(16, 78, 4).unwrap().last_used_step = 5;
    world.clear_refresh_counters();
    for s in 11..(11 + REFRESH_INTERVAL_STEPS - 1) {
        let d = world.elect(&high_bids, s);
        assert_eq!(d.packed, 128);
        assert_eq!(d.reason, SplitVerifyReason::Dinkelbach);
    }
    let tick_step = 11 + REFRESH_INTERVAL_STEPS - 1;
    let refresh = world.elect(&high_bids, tick_step);
    assert_eq!(
        (refresh.packed, refresh.reason),
        (78, SplitVerifyReason::CostCalibration),
        "backed-off stalest P=47 must not starve due sibling P=78"
    );

    // If P=47 is still backed off (`last = 1, age < 256`) and P=78 is fresh
    // (`age < 64`), the next 64-step tick must NOT falsely probe active P=128
    // or fresh P=78.
    world.rung_mut(16, 78, 4).unwrap().last_used_step = tick_step + 40;
    for s in (tick_step + 1)..=(tick_step + REFRESH_INTERVAL_STEPS) {
        let d = world.elect(&high_bids, s);
        assert_eq!(
            (d.packed, d.reason),
            (128, SplitVerifyReason::Dinkelbach),
            "backed-off P=47 must not force a probe on fresh siblings at step {s}"
        );
    }
}

#[test]
fn flat_buckets_preserve_mru_switching_ols_fallback_and_pending_dedup() {
    let local = SplitDepthController::new();
    let mut world = DpEpSplitWorldController::new(4);

    // Interleave two distinct `(batch, load_bucket)` buckets (`(1, 1)` and
    // `(16, 4)`), exercising `last_bucket` MRU misses, sorted insertion,
    // OLS interpolation (0 -> 1 -> 2 measured rungs), and duplicate/aborted
    // pending outcome filtering.
    let c1_packeds = [2usize, 4, 8];
    let c1_conf = [0.85f32, 0.72, 0.55, 0.30, 0.20, 0.15, 0.10];
    let c1_lane = [SplitLaneInput {
        slot: 0,
        generation: 1,
        ceiling: 8,
        confidence: &c1_conf,
    }];
    let c1_bids = [
        make_active_bid(&local, 1, &c1_packeds, &c1_lane),
        DpEpSplitMidpointBid::idle(1, 8, true),
        DpEpSplitMidpointBid::idle(1, 8, true),
        DpEpSplitMidpointBid::idle(1, 8, true),
    ];

    // 0 measured rungs: cold linear fallback `12_000 + 300 * P`.
    let d0 = world.elect(&c1_bids, 1);
    assert_eq!(d0.packed, 8);
    assert_eq!(d0.reason, SplitVerifyReason::CostCalibration);
    assert_eq!(
        d0.estimated_us.to_bits(),
        (12_000.0f64 + 300.0 * 8.0).to_bits()
    );

    // Partial aborted step 10 + duplicate rank report on step 12 must not
    // corrupt step 12's completion or leak unbounded pending entries.
    world.record_outcome(
        0,
        DpEpSplitRankOutcome {
            world_step: 10,
            batch: 1,
            packed: 8,
            submitted_lanes: 1,
            emitted_tokens: 4,
            wall_us: 15_000,
            steady: true,
        },
    );
    for _ in 0..SPLIT_COST_PROBE_SAMPLES {
        let step = 12 + world.steady_samples(1, 8, 1);
        for rank in [0usize, 0, 1, 2, 3] {
            world.record_outcome(
                rank,
                DpEpSplitRankOutcome {
                    world_step: step,
                    batch: 1,
                    packed: 8,
                    submitted_lanes: usize::from(rank == 0),
                    emitted_tokens: if rank == 0 { 4 } else { 0 },
                    wall_us: 15_000,
                    steady: true,
                },
            );
        }
    }
    assert_eq!(world.steady_samples(1, 8, 1), 2);
    assert_eq!(world.median_wall_us(1, 8, 1), Some(15_000));
    assert!(world.pending_outcomes.is_empty());

    // 1 measured rung (`P=8 -> 15_000`): next calibration probes `P=4` with
    // single-point fallback `15_000 * (0.6 + 0.4 * 4 / 8) = 12_000`.
    let d1 = world.elect(&c1_bids, 2);
    assert_eq!(d1.packed, 4);
    assert_eq!(d1.reason, SplitVerifyReason::CostCalibration);
    assert_eq!(
        d1.estimated_us.to_bits(),
        (15_000.0f64 * (0.6 + 0.4 * (4.0 / 8.0))).to_bits()
    );

    // Interleave a `(16, 4)` bucket outcome before finishing `(1, 1)`.
    for s in 20..22u64 {
        for rank in 0..4 {
            world.record_outcome(
                rank,
                DpEpSplitRankOutcome {
                    world_step: s,
                    batch: 16,
                    packed: 128,
                    submitted_lanes: 16,
                    emitted_tokens: 48,
                    wall_us: 40_000,
                    steady: true,
                },
            );
        }
    }
    assert_eq!(world.median_wall_us(16, 128, 4), Some(40_000));
    assert_eq!(world.median_wall_us(1, 8, 1), Some(15_000));

    // Measure `P=4 -> 12_000` on `(1, 1)` -> 2 measured rungs (`(4, 12_000)`
    // and `(8, 15_000)`), so `P=2` OLS fallback gives exact `10_500`.
    for s in 30..32u64 {
        for rank in 0..4 {
            world.record_outcome(
                rank,
                DpEpSplitRankOutcome {
                    world_step: s,
                    batch: 1,
                    packed: 4,
                    submitted_lanes: usize::from(rank == 0),
                    emitted_tokens: if rank == 0 { 2 } else { 0 },
                    wall_us: 12_000,
                    steady: true,
                },
            );
        }
    }
    let d2 = world.elect(&c1_bids, 3);
    assert_eq!(d2.packed, 2);
    assert_eq!(d2.reason, SplitVerifyReason::CostCalibration);
    assert_eq!(d2.estimated_us.to_bits(), 10_500.0f64.to_bits());
}

#[test]
#[ignore = "CPU microbenchmark; run with --release -- --ignored --nocapture"]
fn dp_ep_split_midpoint_cpu_cost() {
    let local = SplitDepthController::new();
    let mut world = DpEpSplitWorldController::new(4);
    let c1_packeds = [2usize, 4, 8];
    seed_c1_timings(&mut world, [(2, 11_000), (4, 12_600), (8, 15_500)]);
    let c1_conf = [0.85f32, 0.72, 0.55, 0.30, 0.20, 0.15, 0.10];
    let c1_lane = [SplitLaneInput {
        slot: 0,
        generation: 1,
        ceiling: 8,
        confidence: &c1_conf,
    }];
    let iters = 20_000u64;
    let t0 = std::time::Instant::now();
    let mut sink = 0usize;
    for step in 1..=iters {
        let bids = [
            make_active_bid(&local, 1, &c1_packeds, &c1_lane),
            DpEpSplitMidpointBid::idle(1, 8, true),
            DpEpSplitMidpointBid::idle(1, 8, true),
            DpEpSplitMidpointBid::idle(1, 8, true),
        ];
        sink ^= world.elect(&bids, step).packed;
    }
    let c1_ns = t0.elapsed().as_nanos() as f64 / iters as f64;
    eprintln!("dp_ep_split_midpoint C1 (1 active lane, 3 rungs): {c1_ns:.1} ns/step (sink={sink})");

    // C64: 4 ranks x 16 lanes, 5 rungs `[17, 28, 47, 78, 128]`.
    let c64_packeds = [17usize, 28, 47, 78, 128];
    let mut step_id = 10_000u64;
    for &(p, w) in &[(47usize, 25_000u64), (78, 33_000), (128, 49_000)] {
        for _ in 0..SPLIT_COST_PROBE_SAMPLES {
            for r in 0..4 {
                world.record_outcome(
                    r,
                    DpEpSplitRankOutcome {
                        world_step: step_id,
                        batch: 16,
                        packed: p,
                        submitted_lanes: 16,
                        emitted_tokens: 48,
                        wall_us: w,
                        steady: true,
                    },
                );
            }
            step_id += 1;
        }
    }
    let c64_lanes: Vec<SplitLaneInput<'_>> = (0..16)
        .map(|slot| SplitLaneInput {
            slot,
            generation: 1,
            ceiling: 8,
            confidence: &c1_conf,
        })
        .collect();
    let c64_iters = 5_000u64;
    let t1 = std::time::Instant::now();
    for step in 1..=c64_iters {
        let bids = [
            make_active_bid(&local, 16, &c64_packeds, &c64_lanes),
            make_active_bid(&local, 16, &c64_packeds, &c64_lanes),
            make_active_bid(&local, 16, &c64_packeds, &c64_lanes),
            make_active_bid(&local, 16, &c64_packeds, &c64_lanes),
        ];
        sink ^= world.elect(&bids, step).packed;
    }
    let c64_ns = t1.elapsed().as_nanos() as f64 / c64_iters as f64;
    eprintln!(
        "dp_ep_split_midpoint C64 (4x16 lanes, 5 rungs, all 4 ranks + elect): {c64_ns:.1} ns/step (sink={sink})"
    );
}

#[test]
fn prune_dp_ep_split_rungs_retains_widest_eligible_rung_when_cap_lies_between_rungs() {
    let packeds = [128usize, 136, 256];
    // `max_packed = 200` lies strictly between `136` and `256`, while
    // `min_packed = 180` exceeds `136`: must retain `136` (`kept_len == 1`)
    // so pre-Phase-1 bypass and `elect` both select the widest legal rung
    // under budget instead of returning `kept_len == 0`.
    let (kept, kept_len) = prune_dp_ep_split_rungs(&packeds, 100, 180, 600, 200);
    assert_eq!(kept_len, 1);
    assert_eq!(packeds[kept[0]], 136);

    // When no rung fits `[max_rank_lanes, max_packed]`, `kept_len` remains 0.
    let (_, empty_len) = prune_dp_ep_split_rungs(&packeds, 220, 220, 600, 200);
    assert_eq!(empty_len, 0);

    // Exact-cap behavior when `max_packed` matches an entry in `packeds` is unchanged.
    let (exact_kept, exact_len) = prune_dp_ep_split_rungs(&packeds, 100, 200, 600, 256);
    assert_eq!(exact_len, 1);
    assert_eq!(packeds[exact_kept[0]], 256);
}

#[test]
fn high_budget_twelve_rung_batch_elects_midpoint_without_truncation() {
    let local = SplitDepthController::new();
    let mut world = DpEpSplitWorldController::new(4);
    let packeds = [
        257usize, 305, 363, 432, 513, 610, 725, 862, 1024, 1219, 1449, 2048,
    ];
    assert_eq!(packeds.len(), MAX_DP_EP_SPLIT_RUNGS);
    assert_eq!(
        pair_index(MAX_DP_EP_SPLIT_RUNGS - 2, MAX_DP_EP_SPLIT_RUNGS - 1),
        MAX_DP_EP_SPLIT_PAIRS - 1
    );
    let (kept, kept_len) = prune_dp_ep_split_rungs(&packeds, 256, 257, 2048, 2048);
    assert_eq!(kept_len, 12);
    assert_eq!(kept[11], 11);

    let mut step_id = 1u64;
    for (i, &p) in packeds.iter().enumerate() {
        let wall_us = 20_000 + (i as u64) * 4_500;
        for _ in 0..SPLIT_COST_PROBE_SAMPLES {
            for r in 0..4 {
                world.record_outcome(
                    r,
                    DpEpSplitRankOutcome {
                        world_step: step_id,
                        batch: 256,
                        packed: p,
                        submitted_lanes: 256,
                        emitted_tokens: 320,
                        wall_us,
                        steady: true,
                    },
                );
            }
            step_id += 1;
        }
    }
    let conf = [0.20f32, 0.10, 0.05, 0.05, 0.05, 0.05, 0.05];
    let lanes: Vec<SplitLaneInput<'_>> = (0..256)
        .map(|slot| SplitLaneInput {
            slot,
            generation: 1,
            ceiling: 8,
            confidence: &conf,
        })
        .collect();
    let bids = [
        make_active_bid(&local, 256, &packeds, &lanes),
        make_active_bid(&local, 256, &packeds, &lanes),
        make_active_bid(&local, 256, &packeds, &lanes),
        make_active_bid(&local, 256, &packeds, &lanes),
    ];
    let decision = world.elect(&bids, step_id);
    assert!(
        packeds.contains(&decision.packed) && decision.packed < 2048,
        "12-rung batch must elect an interior midpoint rung, got {decision:?}"
    );
}

#[test]
fn causal_rung_yield_calibration_promotes_underpredicted_c256_395v_and_stops_before_512v() {
    let mut world = DpEpSplitWorldController::new(4);
    let packeds = [182usize, 305, 395, 512];

    // Construct C256 (`B=64`, 60 lanes/rank) bids where the raw model
    // predicts `expected = [167, 235, 255, 295]` per rank (so raw
    // `delta_e(305 -> 395) = 20/rank = 80 fleet` is below `lambda * dt ≈ 113`),
    // whereas realized execution delivers `[167, 236, 288, 286]` per rank at
    // `[113.6, 157.9, 176.8, 196.0] ms` (matching the C256 receipt).
    let make_bid = || {
        let mut b = DpEpSplitMidpointBid::idle(64, 512, true);
        b.submitted_lanes = 60;
        b.total_ceiling = 480;
        b.first_draft_floor = 120;
        b.rung_count = 4;
        b.packeds[..4].copy_from_slice(&packeds);
        let exp = [167.0f64, 235.0, 255.0, 295.0];
        b.expected_at[..4].copy_from_slice(&exp);
        for u in 0..4 {
            for v in (u + 1)..4 {
                b.delta_e[pair_index(u, v)] = exp[v] - exp[u];
            }
        }
        b
    };
    let bids = [make_bid(), make_bid(), make_bid(), make_bid()];
    let realized = |packed: usize| -> (usize, u64) {
        match packed {
            182 => (167, 113_600),
            305 => (236, 157_900),
            395 => (288, 176_800),
            512 => (286, 196_000),
            _ => unreachable!(),
        }
    };

    // Run the initial causal calibration probes (2 per rung, widest to narrowest).
    let mut step = 1u64;
    for _ in 0..(packeds.len() * SPLIT_COST_PROBE_SAMPLES) {
        let d = world.elect(&bids, step);
        assert_eq!(d.reason, SplitVerifyReason::CostCalibration);
        let (emitted, wall_us) = realized(d.packed);
        // Deliberately use a different outer `world_step` (`step * 10`) to
        // prove calibration pairs cleanly without requiring `step_key == world_step`.
        for r in 0..4 {
            world.record_outcome(
                r,
                DpEpSplitRankOutcome {
                    world_step: step * 10,
                    batch: 64,
                    packed: d.packed,
                    submitted_lanes: 60,
                    emitted_tokens: emitted,
                    wall_us,
                    steady: true,
                },
            );
        }
        step += 1;
    }

    // First steady Dinkelbach election must pick `395` (`6,513 tok/s`),
    // upgrading past `305` (`5,970 tok/s`) without over-promoting to `512`
    // (`5,837 tok/s`).
    let steady = world.elect(&bids, step);
    assert_eq!(steady.reason, SplitVerifyReason::Dinkelbach);
    assert_eq!(
        steady.packed, 395,
        "causal yield calibration must elect 395v over 305v and stop before 512v, got {steady:?}"
    );
}

#[test]
fn causal_yield_calibration_bias_ignores_unadmitted_expected_at() {
    let mut world = DpEpSplitWorldController::new(4);
    let packeds = [36usize, 47, 78, 128];
    let make_bid = |future_exp_78: f64, future_exp_128: f64| {
        let mut b = DpEpSplitMidpointBid::idle(16, 128, true);
        b.submitted_lanes = 16;
        b.total_ceiling = 128;
        b.first_draft_floor = 32;
        b.rung_count = 4;
        b.packeds[..4].copy_from_slice(&packeds);
        b.expected_at[..4].copy_from_slice(&[34.0, 44.0, future_exp_78, future_exp_128]);
        // Keep strictly causal `delta_e` fixed while perturbing un-admitted `expected_at[2..4]`.
        b.delta_e[pair_index(0, 1)] = 10.0;
        b.delta_e[pair_index(0, 2)] = 16.0;
        b.delta_e[pair_index(0, 3)] = 20.0;
        b.delta_e[pair_index(1, 2)] = 6.0;
        b.delta_e[pair_index(1, 3)] = 10.0;
        b.delta_e[pair_index(2, 3)] = 4.0;
        b
    };
    let cal_bids: [DpEpSplitMidpointBid; 4] = std::array::from_fn(|_| make_bid(50.0, 54.0));
    let realized = |packed: usize| -> (usize, u64) {
        match packed {
            36 => (34, 24_000),
            47 => (44, 30_000),
            78 => (66, 36_000),
            128 => (67, 45_000),
            _ => unreachable!(),
        }
    };
    let mut step = 1u64;
    for _ in 0..(packeds.len() * SPLIT_COST_PROBE_SAMPLES) {
        let d = world.elect(&cal_bids, step);
        let (emitted, wall_us) = realized(d.packed);
        for r in 0..4 {
            world.record_outcome(
                r,
                DpEpSplitRankOutcome {
                    world_step: step,
                    batch: 16,
                    packed: d.packed,
                    submitted_lanes: 16,
                    emitted_tokens: emitted,
                    wall_us,
                    steady: true,
                },
            );
        }
        step += 1;
    }
    // Perturbing un-admitted `expected_at[2..4]` must never alter the stopping decision
    // at rung 1 (`packed = 47`), while keeping rung `78` promoted after 2 probes.
    let low_future: [DpEpSplitMidpointBid; 4] = std::array::from_fn(|_| make_bid(1.0, 1.0));
    let high_future: [DpEpSplitMidpointBid; 4] = std::array::from_fn(|_| make_bid(500.0, 500.0));
    let d_low = world.elect(&low_future, step);
    world.clear_refresh_counters();
    let d_high = world.elect(&high_future, step + 1);
    assert_eq!(d_low.packed, 78);
    assert_eq!(d_high.packed, 78);
}

#[test]
fn zero_raw_delta_never_upgrades_or_trips_chain_audit_from_yield_variance() {
    let mut world = DpEpSplitWorldController::new(4);
    let packeds = [128usize, 192];
    let make_bid = |exp_128: f64, exp_192: f64, delta: f64| {
        let mut b = DpEpSplitMidpointBid::idle(64, 192, true);
        b.submitted_lanes = 64;
        b.total_ceiling = 512;
        b.first_draft_floor = 128;
        b.rung_count = 2;
        b.packeds[..2].copy_from_slice(&packeds);
        b.expected_at[..2].copy_from_slice(&[exp_128, exp_192]);
        b.delta_e[pair_index(0, 1)] = delta;
        b
    };
    // Calibrate `192` with higher realized-vs-predicted yield (`440 / 400`)
    // than `128` (`340 / 360`) while `192` is strictly slower (`45 ms` vs `41 ms`).
    let cal_bids: [DpEpSplitMidpointBid; 4] = std::array::from_fn(|_| make_bid(90.0, 100.0, 10.0));
    let mut step = 1u64;
    for _ in 0..(packeds.len() * SPLIT_COST_PROBE_SAMPLES) {
        let d = world.elect(&cal_bids, step);
        let (emitted, wall_us) = match d.packed {
            192 => (110, 45_000),
            128 => (85, 41_000),
            _ => unreachable!(),
        };
        for r in 0..4 {
            world.record_outcome(
                r,
                DpEpSplitRankOutcome {
                    world_step: step,
                    batch: 64,
                    packed: d.packed,
                    submitted_lanes: 64,
                    emitted_tokens: emitted,
                    wall_us,
                    steady: true,
                },
            );
        }
        step += 1;
    }

    // Zero marginal drafts beyond `p = 128` (`raw_delta == 0.0`): rung-to-rung
    // yield variance `exp_u * (yield_192 - yield_128)` (~40.0 tok > lambda * dt ~36.3 tok)
    // must not fabricate phantom token gain to upgrade `elect()` or trip chained audits.
    let zero_gain_bids: [DpEpSplitMidpointBid; 4] =
        std::array::from_fn(|_| make_bid(100.0, 100.0, 0.0));
    let d = world.elect(&zero_gain_bids, step);
    assert_eq!(
        d.packed, 128,
        "zero raw_delta must not upgrade to slower p=192"
    );
    assert_eq!(d.reason, SplitVerifyReason::Dinkelbach);

    let lb = spec_load_bucket(256, 64, 4);
    let bidx = world.bucket_index(64, lb).expect("calibrated bucket");
    assert!(
        !world.buckets[bidx].calibrated_dinkelbach_prefers_wider_iter(
            &packeds,
            192,
            128,
            zero_gain_bids.iter(),
            256,
            64,
            512,
            128,
        ),
        "zero raw_delta must not trigger chained-audit wider-rung disagreement"
    );
}

#[test]
fn periodic_refresh_scopes_best_rate_to_eligible_kept_rungs() {
    let mut world = DpEpSplitWorldController::new(4);
    let packeds = [192usize, 256, 384, 512];
    let make_bid = |max_packed: usize| {
        let mut b = DpEpSplitMidpointBid::idle(128, max_packed, true);
        b.submitted_lanes = 128;
        b.total_ceiling = 1024;
        b.first_draft_floor = 256;
        b.rung_count = 4;
        b.packeds[..4].copy_from_slice(&packeds);
        b.expected_at[..4].copy_from_slice(&[192.0, 256.0, 340.0, 460.0]);
        b.delta_e[pair_index(0, 1)] = 64.0;
        b.delta_e[pair_index(0, 2)] = 148.0;
        b.delta_e[pair_index(0, 3)] = 268.0;
        b.delta_e[pair_index(1, 2)] = 84.0;
        b.delta_e[pair_index(1, 3)] = 204.0;
        b.delta_e[pair_index(2, 3)] = 120.0;
        b
    };
    let full_bids: [DpEpSplitMidpointBid; 4] = std::array::from_fn(|_| make_bid(512));
    let lb = spec_load_bucket(512, 128, 4);
    let mut step = 1u64;
    for _ in 0..(packeds.len() * SPLIT_COST_PROBE_SAMPLES) {
        let d = world.elect(&full_bids, step);
        let (emitted, wall_us) = match d.packed {
            512 => (500, 100_000), // 20.0 tok/ms fleet rate when available
            384 => (250, 100_000), // 10.0 tok/ms
            256 => (240, 100_000), // 9.6 tok/ms (within 0.85x of 384, < 0.85x of 512)
            _ => (180, 100_000),
        };
        for r in 0..4 {
            world.record_outcome(
                r,
                DpEpSplitRankOutcome {
                    world_step: step,
                    batch: 128,
                    packed: d.packed,
                    submitted_lanes: 128,
                    emitted_tokens: emitted,
                    wall_us,
                    steady: true,
                },
            );
        }
        step += 1;
    }
    // Mark `256` backed off relative to `512` and stale by exactly one refresh interval.
    world.rung_mut(128, 256, lb).unwrap().refresh_backoff_shift = 2;
    world.rung_mut(128, 256, lb).unwrap().last_used_step = step;
    world.rung_mut(128, 384, lb).unwrap().last_used_step = step + REFRESH_INTERVAL_STEPS;
    world.clear_refresh_counters();

    // Cap eligible rungs at `384` (excluding `512`): `256` (9.6 tok/ms) is within 0.85x of
    // the best *eligible* rung `384` (10.0 tok/ms), so its backoff shift must reset to 0 and
    // it must refresh right on the 64-step tick instead of waiting 256 steps behind frozen `512`.
    let capped_bids: [DpEpSplitMidpointBid; 4] = std::array::from_fn(|_| make_bid(384));
    for offset in 1..REFRESH_INTERVAL_STEPS {
        let d = world.elect(&capped_bids, step + offset);
        assert_ne!(d.reason, SplitVerifyReason::CostCalibration);
    }
    let tick = world.elect(&capped_bids, step + REFRESH_INTERVAL_STEPS);
    assert_eq!(tick.reason, SplitVerifyReason::CostCalibration);
    assert_eq!(tick.packed, 256);
    assert_eq!(
        world.rung_mut(128, 256, lb).unwrap().refresh_backoff_shift,
        0
    );
}

#[test]
fn periodic_refresh_recovers_from_inflated_warm_wall_and_stale_yield_in_one_probe() {
    let mut world = DpEpSplitWorldController::new(4);
    let packeds = [157usize, 192];
    let make_bid = |exp_157: f64, exp_192: f64| {
        let mut b = DpEpSplitMidpointBid::idle(32, 192, true);
        b.submitted_lanes = 30;
        b.total_ceiling = 240;
        b.first_draft_floor = 60;
        b.rung_count = 2;
        b.packeds[..2].copy_from_slice(&packeds);
        b.expected_at[..2].copy_from_slice(&[exp_157, exp_192]);
        b.delta_e[pair_index(0, 1)] = exp_192 - exp_157;
        b
    };
    // Per-rank: 157 emits 120 tok (480 fleet), 192 adds +5.5 tok/rank (+22 fleet = 502).
    // Under a warm host stall: 157 = 99.15 ms, 192 = 105.14 ms (+5.99 ms -> lambda*dT = 29 > 22)
    // plus stale depressed warm yield (440 vs pred 502) keeps 157 winning until refresh.
    let bids: [DpEpSplitMidpointBid; 4] = std::array::from_fn(|_| make_bid(120.0, 125.5));
    let lb = spec_load_bucket(120, 32, 4);
    let mut step = 1u64;
    for _ in 0..(packeds.len() * SPLIT_COST_PROBE_SAMPLES) {
        let d = world.elect(&bids, step);
        let (emitted, wall_us) = match d.packed {
            157 => (120, 99_150),
            192 => (110, 105_140),
            _ => unreachable!(),
        };
        for r in 0..4 {
            world.record_outcome(
                r,
                DpEpSplitRankOutcome {
                    world_step: step,
                    batch: 32,
                    packed: d.packed,
                    submitted_lanes: 30,
                    emitted_tokens: emitted,
                    wall_us,
                    steady: true,
                },
            );
        }
        step += 1;
    }
    for _ in 0..(REFRESH_INTERVAL_STEPS - 1) {
        let d = world.elect(&bids, step);
        assert_eq!(d.packed, 157);
        for r in 0..4 {
            world.record_outcome(
                r,
                DpEpSplitRankOutcome {
                    world_step: step,
                    batch: 32,
                    packed: d.packed,
                    submitted_lanes: 30,
                    emitted_tokens: 120,
                    wall_us: 100_160,
                    steady: true,
                },
            );
        }
        step += 1;
    }
    // Periodic refresh fires on the stale 192 rung with true steady window timing (102.91 ms)
    // and true steady emission (126 tok/rank = 504 fleet).
    let refresh = world.elect(&bids, step);
    assert_eq!(refresh.reason, SplitVerifyReason::CostCalibration);
    assert_eq!(refresh.packed, 192);
    for r in 0..4 {
        world.record_outcome(
            r,
            DpEpSplitRankOutcome {
                world_step: step,
                batch: 32,
                packed: refresh.packed,
                submitted_lanes: 30,
                emitted_tokens: 126,
                wall_us: 102_910,
                steady: true,
            },
        );
    }
    step += 1;

    let stats_192 = world.rung_mut(32, 192, lb).unwrap();
    assert_eq!(stats_192.median_wall_us(), Some(103_356));
    let next = world.elect(&bids, step);
    assert_eq!(
        next.packed, 192,
        "one steady refresh must overturn warm wall spike and promote 192 immediately"
    );
}

#[test]
fn refresh_backoff_caps_at_256_steps_inside_short_saturated_windows() {
    let mut world = DpEpSplitWorldController::new(4);
    let mut packeds = [0usize; MAX_DP_EP_SPLIT_RUNGS];
    packeds[..2].copy_from_slice(&[512, 768]);
    let mut delta_e = [0.0f64; MAX_DP_EP_SPLIT_PAIRS];
    delta_e[pair_index(0, 1)] = 10.0;
    let mut bid = DpEpSplitMidpointBid::idle(128, 768, true);
    bid.submitted_lanes = 128;
    bid.total_ceiling = 1024;
    bid.first_draft_floor = 256;
    bid.rung_count = 2;
    bid.packeds = packeds;
    bid.delta_e = delta_e;
    let bids = vec![bid; 4];
    let lb = spec_load_bucket(512, 128, 4);
    let mut step = 1u64;
    for &(p, emitted, wall) in &[(768usize, 400usize, 260_000u64), (512, 480, 200_000)] {
        for _ in 0..SPLIT_COST_PROBE_SAMPLES {
            for r in 0..4 {
                world.record_outcome(
                    r,
                    DpEpSplitRankOutcome {
                        world_step: step,
                        batch: 128,
                        packed: p,
                        submitted_lanes: 128,
                        emitted_tokens: emitted,
                        wall_us: wall,
                        steady: true,
                    },
                );
            }
            step += 1;
        }
    }
    let mut refresh_steps = Vec::new();
    for s in 1..=900u64 {
        let d = world.elect(&bids, s);
        let (emitted, wall) = if d.packed == 768 {
            refresh_steps.push(s);
            (400, 260_000)
        } else {
            (480, 200_000)
        };
        for r in 0..4 {
            world.record_outcome(
                r,
                DpEpSplitRankOutcome {
                    world_step: 1000 + s,
                    batch: 128,
                    packed: d.packed,
                    submitted_lanes: 128,
                    emitted_tokens: emitted,
                    wall_us: wall,
                    steady: true,
                },
            );
        }
    }
    assert_eq!(
        world.rung_mut(128, 768, lb).unwrap().refresh_backoff_shift,
        MAX_REFRESH_BACKOFF_SHIFT
    );
    assert_eq!(MAX_REFRESH_BACKOFF_SHIFT, 2);
    assert_eq!(refresh_steps, vec![64, 192, 448, 704]);
}

#[test]
fn dp_ep_split_chain_warms_up_chains_15_waves_audits_and_falls_back_on_disagreement() {
    let mut world = DpEpSplitWorldController::new(4);
    let rungs = [384usize, 512, 1024, 2048];
    let mut packeds = [0usize; MAX_DP_EP_SPLIT_RUNGS];
    packeds[..4].copy_from_slice(&rungs);

    let make_bid =
        |submitted: usize, ceiling: usize, floor: usize, d01: f64, d12: f64, d23: f64| {
            let mut delta_e = [0.0f64; MAX_DP_EP_SPLIT_PAIRS];
            delta_e[pair_index(0, 1)] = d01;
            delta_e[pair_index(0, 2)] = d01 + d12;
            delta_e[pair_index(0, 3)] = d01 + d12 + d23;
            delta_e[pair_index(1, 2)] = d12;
            delta_e[pair_index(1, 3)] = d12 + d23;
            delta_e[pair_index(2, 3)] = d23;
            let mut expected_at = [0.0f64; MAX_DP_EP_SPLIT_RUNGS];
            expected_at[0] = submitted as f64 * 1.4;
            expected_at[1] = expected_at[0] + d01;
            expected_at[2] = expected_at[1] + d12;
            expected_at[3] = expected_at[2] + d23;
            let mut bid = DpEpSplitMidpointBid::idle(256, 2048, true);
            bid.submitted_lanes = submitted;
            bid.total_ceiling = ceiling;
            bid.first_draft_floor = floor;
            bid.rung_count = 4;
            bid.packeds = packeds;
            bid.expected_at = expected_at;
            bid.delta_e = delta_e;
            bid
        };

    // 3 active ranks (0..3), 1 idle rank (rank 3, 0 live lanes -> active_mask = 0b0111).
    let active_mask = 0b0111u64;
    let steady_bids = vec![
        make_bid(256, 2048, 384, 90.0, 140.0, 12.0),
        make_bid(256, 2048, 384, 90.0, 140.0, 12.0),
        make_bid(256, 2048, 384, 90.0, 140.0, 12.0),
        DpEpSplitMidpointBid::idle(256, 2048, true),
    ];
    // Calibrate all 4 rungs cleanly so 1024 is strictly optimal (`2048` adds too much latency
    // for only +12 tok/rank).
    let mut step = 1u64;
    for &(p, emitted, wall) in &[
        (384usize, 360usize, 80_000u64),
        (512, 450, 95_000),
        (1024, 590, 115_000),
        (2048, 602, 220_000),
    ] {
        for _ in 0..SPLIT_COST_PROBE_SAMPLES {
            for r in 0..4 {
                world.record_outcome(
                    r,
                    DpEpSplitRankOutcome {
                        world_step: step,
                        batch: 256,
                        packed: p,
                        submitted_lanes: if r < 3 { 256 } else { 0 },
                        emitted_tokens: if r < 3 { emitted } else { 0 },
                        wall_us: wall,
                        steady: true,
                    },
                );
            }
            step += 1;
        }
    }
    world.clear_refresh_counters();

    // Warmup requires `SPLIT_CHAIN_WARMUP_STREAK` (3) identical non-probe elections.
    for w in 0..SPLIT_CHAIN_WARMUP_STREAK {
        assert_eq!(
            world.predict_chained_packed(256, 768, active_mask, &rungs, 256, 384, 2048, 2048),
            None,
            "must not chain before warmup streak {w}"
        );
        let d = world.elect(&steady_bids, step);
        assert_eq!(d.packed, 1024);
        assert_eq!(d.reason, SplitVerifyReason::Dinkelbach);
        step += 1;
    }

    // Next `SPLIT_CHAIN_AUDIT_INTERVAL` (15) waves chain back-to-back with retrospective bids
    // submitted by active ranks 0..3 only (idle rank 3 automatically filled).
    for c in 0..SPLIT_CHAIN_AUDIT_INTERVAL {
        let pred =
            world.predict_chained_packed(256, 768, active_mask, &rungs, 256, 384, 2048, 2048);
        assert_eq!(pred, Some(1024), "chained wave {c} must predict 1024");
        assert_eq!(
            world.in_flight_chain_rungs(256, 1024),
            Some((4, 2048, packeds)),
            "in_flight_chain_rungs must expose exact canonical ladder"
        );
        assert_eq!(world.in_flight_chain_rungs(256, 512), None);
        for (r, bid) in steady_bids.iter().enumerate().take(3) {
            world.record_chained_bid(r, bid.clone());
        }
    }

    // Wave 16 forces a periodic midpoint re-audit (`None`).
    assert_eq!(
        world.predict_chained_packed(256, 768, active_mask, &rungs, 256, 384, 2048, 2048),
        None,
        "wave after SPLIT_CHAIN_AUDIT_INTERVAL must force periodic midpoint audit"
    );
    assert_eq!(world.in_flight_chain_rungs(256, 1024), None);

    // One midpoint audit re-arms chaining; then a confidence collapse (0.5x marginal gain)
    // on the retrospective bid immediately triggers fallback on the following wave.
    assert_eq!(world.elect(&steady_bids, step).packed, 1024);
    step += 1;
    assert_eq!(
        world.predict_chained_packed(256, 768, active_mask, &rungs, 256, 384, 2048, 2048),
        Some(1024)
    );
    let collapsed = make_bid(256, 2048, 384, 15.0, 20.0, 2.0);
    for r in 0..3 {
        world.record_chained_bid(r, collapsed.clone());
    }
    assert_eq!(
        world.predict_chained_packed(256, 768, active_mask, &rungs, 256, 384, 2048, 2048),
        None,
        "confidence collapse must trigger immediate fallback to midpoint"
    );
    let (chained_waves, fallbacks) = world.chain_stats();
    assert_eq!(chained_waves, u64::from(SPLIT_CHAIN_AUDIT_INTERVAL) + 1);
    assert_eq!(fallbacks, 1);

    // Re-settle, then verify missing active-rank retrospective bid fails closed.
    for _ in 0..SPLIT_CHAIN_WARMUP_STREAK {
        assert_eq!(world.elect(&steady_bids, step).packed, 1024);
        step += 1;
    }
    assert_eq!(
        world.predict_chained_packed(256, 768, active_mask, &rungs, 256, 384, 2048, 2048),
        Some(1024)
    );
    // Only ranks 0 and 1 report; active rank 2 missing -> fail closed.
    world.record_chained_bid(0, steady_bids[0].clone());
    world.record_chained_bid(1, steady_bids[1].clone());
    assert_eq!(
        world.predict_chained_packed(256, 768, active_mask, &rungs, 256, 384, 2048, 2048),
        None,
        "missing active rank retrospective bid must fail closed"
    );
    assert_eq!(world.chain_stats().1, 2);

    // Re-settle and verify periodic `REFRESH_INTERVAL_STEPS` is never skipped by chaining.
    world.clear_refresh_counters();
    for _ in 0..SPLIT_CHAIN_WARMUP_STREAK {
        assert_eq!(world.elect(&steady_bids, step).packed, 1024);
        step += 1;
    }
    let lb = spec_load_bucket(768, 256, 4);
    let bi = world.bucket_index(256, lb).unwrap();
    world.buckets[bi].steps_since_refresh = REFRESH_INTERVAL_STEPS - 1;
    assert_eq!(
        world.predict_chained_packed(256, 768, active_mask, &rungs, 256, 384, 2048, 2048),
        None,
        "chaining must never skip a scheduled CostCalibration refresh tick"
    );
}

#[test]
fn dp_ep_split_chain_offcard_midpoint_elision_ab_c64_to_c2048() {
    // Off-card deterministic A/B quantifying eliminated DP-EP midpoint syncs/barriers
    // across C64..C2048 (4 ranks) over 120 steady + 15%-churn waves including a mid-run
    // confidence regime shift at wave 60.
    let configs: &[(&str, usize, [usize; 4], [u64; 4])] = &[
        (
            "C64-b16",
            16,
            [32, 48, 80, 128],
            [26_000, 30_000, 36_000, 58_000],
        ),
        (
            "C256-b64",
            64,
            [96, 128, 256, 512],
            [42_000, 48_000, 62_000, 118_000],
        ),
        (
            "C512-b128",
            128,
            [192, 256, 512, 1024],
            [62_000, 72_000, 96_000, 190_000],
        ),
        (
            "C1024-b256",
            256,
            [384, 512, 1024, 2048],
            [88_000, 104_000, 138_000, 275_000],
        ),
        (
            "C2048-b512",
            512,
            [768, 1024, 2048, 4096],
            [140_000, 165_000, 220_000, 440_000],
        ),
    ];
    for &(label, batch, rungs, walls) in configs {
        let mut world = DpEpSplitWorldController::new(4);
        let mut packeds = [0usize; MAX_DP_EP_SPLIT_RUNGS];
        packeds[..4].copy_from_slice(&rungs);
        let max_p = rungs[3];

        let mut step = 1u64;
        for (ri, (&p, &w)) in rungs.iter().zip(walls.iter()).enumerate() {
            let emitted = match ri {
                0 => batch + batch / 2,
                1 => batch * 2,
                2 => batch * 3,
                _ => batch * 3 + batch / 16,
            };
            for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                for r in 0..4 {
                    world.record_outcome(
                        r,
                        DpEpSplitRankOutcome {
                            world_step: step,
                            batch,
                            packed: p,
                            submitted_lanes: batch,
                            emitted_tokens: emitted,
                            wall_us: w,
                            steady: true,
                        },
                    );
                }
                step += 1;
            }
        }
        world.clear_refresh_counters();

        let build_bids = |high_conf: bool| -> Vec<DpEpSplitMidpointBid> {
            let (d01, d12, d23) = if high_conf {
                (batch as f64 * 0.5, batch as f64 * 1.0, batch as f64 * 0.06)
            } else {
                (
                    batch as f64 * 0.08,
                    batch as f64 * 0.06,
                    batch as f64 * 0.02,
                )
            };
            let mut delta_e = [0.0f64; MAX_DP_EP_SPLIT_PAIRS];
            delta_e[pair_index(0, 1)] = d01;
            delta_e[pair_index(0, 2)] = d01 + d12;
            delta_e[pair_index(0, 3)] = d01 + d12 + d23;
            delta_e[pair_index(1, 2)] = d12;
            delta_e[pair_index(1, 3)] = d12 + d23;
            delta_e[pair_index(2, 3)] = d23;
            let mut expected_at = [0.0f64; MAX_DP_EP_SPLIT_RUNGS];
            expected_at[0] = batch as f64 * 1.4;
            expected_at[1] = expected_at[0] + d01;
            expected_at[2] = expected_at[1] + d12;
            expected_at[3] = expected_at[2] + d23;
            let mut bid = DpEpSplitMidpointBid::idle(batch, max_p, true);
            bid.submitted_lanes = batch;
            bid.total_ceiling = max_p;
            bid.first_draft_floor = rungs[0];
            bid.rung_count = 4;
            bid.packeds = packeds;
            bid.expected_at = expected_at;
            bid.delta_e = delta_e;
            vec![bid; 4]
        };

        let total_waves = 120usize;
        let mut midpoint_barriers = 0usize;
        let mut chained = 0usize;
        for wave in 0..total_waves {
            let high_conf = wave < 60;
            let bids = build_bids(high_conf);
            if let Some(_settled) = world.predict_chained_packed(
                batch,
                batch * 4,
                0b1111,
                &rungs,
                batch,
                rungs[0],
                max_p,
                max_p,
            ) {
                chained += 1;
                for (r, bid) in bids.into_iter().enumerate() {
                    world.record_chained_bid(r, bid);
                }
            } else {
                midpoint_barriers += 1;
                let _ = world.elect(&bids, step);
                step += 1;
            }
        }
        let elision_pct = 100.0 * chained as f64 / total_waves as f64;
        let (_, fallbacks) = world.chain_stats();
        println!(
            "DpEpSplitChain A/B [{label}]: baseline_midpoints={total_waves} -> chained_midpoints={midpoint_barriers} (chained={chained}/{total_waves}, elision={elision_pct:.1}%, regime_fallbacks={fallbacks})"
        );
        assert!(
            elision_pct >= 80.0,
            "{label} expected >=80% midpoint barrier elision across 120 waves with regime shift, got {elision_pct:.1}%"
        );
        assert!(
            fallbacks >= 1,
            "{label} must detect the wave-60 regime shift via retrospective audit"
        );
    }
}

#[test]
fn dp_ep_split_midpoint_abort_resets_settled_chain_state() {
    let progress = ProgressClock::new(4);
    let state = DpEpSplitMidpointState::new(4, Duration::from_secs(1), progress);
    let rungs = [128usize, 256, 384, 512];
    let batch = 64usize;
    let max_p = 512usize;

    let make_bid = |lanes: usize| {
        let mut bid = DpEpSplitMidpointBid {
            batch,
            max_packed: max_p,
            submitted_lanes: lanes,
            total_ceiling: lanes * 8,
            first_draft_floor: lanes * 2,
            eligible: true,
            rung_count: rungs.len(),
            packeds: [0; MAX_DP_EP_SPLIT_RUNGS],
            expected_at: [0.0; MAX_DP_EP_SPLIT_RUNGS],
            delta_e: [0.0; MAX_DP_EP_SPLIT_PAIRS],
            step_key: 0,
            controller: None,
        };
        bid.packeds[..rungs.len()].copy_from_slice(&rungs);
        for (u, &p) in rungs.iter().enumerate() {
            bid.expected_at[u] = lanes as f64 * (1.0 + 0.5 * (p as f64 / lanes as f64));
        }
        for u in 0..rungs.len() {
            for v in (u + 1)..rungs.len() {
                bid.delta_e[pair_index(u, v)] = (bid.expected_at[v] - bid.expected_at[u]).max(0.0);
            }
        }
        bid
    };

    // Seed rung timings so the controller exits CostCalibration into RateOptimal,
    // then warm up until the multi-rung bucket settles and `predict_chained_packed` chains.
    let mut step = 1u64;
    let walls = [12_000u64, 15_000, 19_000, 26_000];
    {
        let mut ctrl = state.controller.lock().unwrap();
        for (ri, (&p, &w)) in rungs.iter().zip(walls.iter()).enumerate() {
            let emitted = match ri {
                0 => batch + batch / 2,
                1 => batch * 2,
                2 => batch * 3,
                _ => batch * 3 + batch / 16,
            };
            for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                for r in 0..4 {
                    ctrl.record_outcome(
                        r,
                        DpEpSplitRankOutcome {
                            world_step: step,
                            batch,
                            packed: p,
                            submitted_lanes: batch,
                            emitted_tokens: emitted,
                            wall_us: w,
                            steady: true,
                        },
                    );
                }
                step += 1;
            }
        }
        ctrl.clear_refresh_counters();
    }
    for _ in 0..SPLIT_CHAIN_WARMUP_STREAK + 6 {
        let bids = [
            make_bid(batch),
            make_bid(batch),
            make_bid(batch),
            make_bid(batch),
        ];
        let decision = {
            let mut ctrl = state.controller.lock().unwrap();
            ctrl.elect(&bids, step)
        };
        let _ = decision;
        step += 1;
    }
    assert!(
        state
            .predict_chained_packed(
                batch,
                batch * 4,
                0b1111,
                &rungs,
                batch,
                batch * 2,
                max_p,
                max_p
            )
            .is_some(),
        "settled DP-EP split bucket must chain before abort"
    );

    // Abort must immediately clear `SplitChainState` (settled/streak/baseline/in_flight)
    // so a subsequent `predict_chained_packed` returns `None` instead of reusing a stale
    // pre-abort settled signature.
    state.abort(0, "simulated world abort");
    assert!(
        state
            .predict_chained_packed(
                batch,
                batch * 4,
                0b1111,
                &rungs,
                batch,
                batch * 2,
                max_p,
                max_p
            )
            .is_none(),
        "post-abort predict_chained_packed must return None and re-enter midpoint election"
    );
}

#[test]
fn chained_waves_update_live_telemetry_yield_and_escape_saturated_p512_to_p768() {
    // Models the live 4x225 B=256 scenario inside load_bucket=4 (769..1024 fleet lanes):
    // - `P=512` settles at L=195/rank (`fleet_lanes=780`) when marginal gain to `P=768`
    //   is still below the Dinkelbach upgrade threshold (`~145 ms` vs `~190 ms`).
    // - As concurrency ramps to L=225/rank (`fleet_lanes=900`, STILL load_bucket=4),
    //   `P=512` saturates (~496/512 rows/rank = ~3,420 tok/s/rank) while `P=768` gains
    //   surplus throughput (~695 tok/rank in 190 ms = ~3,658 tok/s/rank, +7.0%).
    // - Chained waves must keep `steady_samples`, `wall_ring`, `rate`, and `yield_scale`
    //   continuously updated via `record_outcome` + `record_chained_bid`, break out of the
    //   stale `P=512` chain immediately on the calibrated Dinkelbach upgrade check, and
    //   elect `P=768`.
    let mut world = DpEpSplitWorldController::new(4);
    let rungs = [512usize, 768, 1024];
    let mut packeds = [0usize; MAX_DP_EP_SPLIT_RUNGS];
    packeds[..3].copy_from_slice(&rungs);
    let active_mask = 0b1111u64;
    let lb = spec_load_bucket(780, 256, 4);
    assert_eq!(lb, spec_load_bucket(900, 256, 4));

    // Calibrate all 3 rungs at L=195/rank: P512=145ms (440 tok/rank -> 3,034 tok/s/rank),
    // P768=190ms (550 tok/rank -> 2,895 tok/s/rank), P1024=245ms (590 tok/rank).
    let mut step = 1u64;
    for &(p, wall, emitted) in &[
        (512usize, 145_000u64, 440usize),
        (768, 190_000, 550),
        (1024, 245_000, 590),
    ] {
        for _ in 0..SPLIT_COST_PROBE_SAMPLES {
            for r in 0..4 {
                world.record_outcome(
                    r,
                    DpEpSplitRankOutcome {
                        world_step: step,
                        batch: 256,
                        packed: p,
                        submitted_lanes: 195,
                        emitted_tokens: emitted,
                        wall_us: wall,
                        steady: true,
                    },
                );
            }
            step += 1;
        }
    }
    world.clear_refresh_counters();

    let build_bid = |lanes: usize, exp512: f64, d512_768: f64, d768_1024: f64| {
        let mut expected_at = [0.0f64; MAX_DP_EP_SPLIT_RUNGS];
        expected_at[0] = exp512;
        expected_at[1] = exp512 + d512_768;
        expected_at[2] = expected_at[1] + d768_1024;
        let mut delta_e = [0.0f64; MAX_DP_EP_SPLIT_PAIRS];
        delta_e[pair_index(0, 1)] = d512_768;
        delta_e[pair_index(0, 2)] = d512_768 + d768_1024;
        delta_e[pair_index(1, 2)] = d768_1024;
        let mut bid = DpEpSplitMidpointBid::idle(256, 1024, true);
        bid.submitted_lanes = lanes;
        bid.total_ceiling = lanes * 6;
        bid.first_draft_floor = lanes * 2;
        bid.rung_count = 3;
        bid.packeds = packeds;
        bid.expected_at = expected_at;
        bid.delta_e = delta_e;
        bid
    };

    // Warm up at L=195/rank where d512->768 = 110 tok/rank < lambda * 45ms (~136 tok/rank).
    let low_load_bids = vec![build_bid(195, 440.0, 110.0, 40.0); 4];
    for _ in 0..SPLIT_CHAIN_WARMUP_STREAK {
        let d = world.elect(&low_load_bids, step);
        assert_eq!(d.packed, 512);
        for r in 0..4 {
            world.record_outcome(
                r,
                DpEpSplitRankOutcome {
                    world_step: step,
                    batch: 256,
                    packed: 512,
                    submitted_lanes: 195,
                    emitted_tokens: 440,
                    wall_us: 145_000,
                    steady: true,
                },
            );
        }
        step += 1;
    }

    // Chained steady waves at L=195 must stay chained and keep updating telemetry + yield_scale.
    let samples_before = world.steady_samples(256, 512, lb);
    for c in 0..4u64 {
        assert_eq!(
            world.predict_chained_packed(256, 780, active_mask, &rungs, 195, 390, 1170, 1024),
            Some(512),
            "steady chained wave {c} must keep P=512"
        );
        for (r, bid) in low_load_bids.iter().enumerate() {
            world.record_chained_bid(r, bid.clone());
        }
        for r in 0..4 {
            world.record_outcome(
                r,
                DpEpSplitRankOutcome {
                    world_step: step,
                    batch: 256,
                    packed: 512,
                    submitted_lanes: 195,
                    emitted_tokens: 452,
                    wall_us: 146_000,
                    steady: true,
                },
            );
        }
        step += 1;
    }
    assert_eq!(
        world.steady_samples(256, 512, lb),
        samples_before + 4,
        "every chained wave must record steady wall/rate samples"
    );
    assert_eq!(
        world.median_wall_us(256, 512, lb),
        Some(146_000),
        "chained outcomes must refresh median wall_us"
    );
    assert!(
        world.rung_mut(256, 512, lb).unwrap().yield_scale() > 1.0,
        "chained outcomes must keep yield_scale live using retrospective bids"
    );

    // Now load ramps to L=225/rank (`fleet_lanes=900`, still load_bucket=4):
    // P=512 is 97%-saturated (`496` tok/rank) while P=768 offers `+199` tok/rank
    // (1.81x base_gain — below the crude 2.0x surge heuristic, yet strictly beating
    // `lambda * 44ms` under calibrated Dinkelbach).
    let sat_bids = vec![build_bid(225, 496.0, 199.0, 65.0); 4];
    assert_eq!(
        world.predict_chained_packed(256, 900, active_mask, &rungs, 225, 450, 1350, 1024),
        Some(512),
        "first wave of saturation executes current settled chain"
    );
    for (r, bid) in sat_bids.iter().enumerate() {
        world.record_chained_bid(r, bid.clone());
    }
    for r in 0..4 {
        world.record_outcome(
            r,
            DpEpSplitRankOutcome {
                world_step: step,
                batch: 256,
                packed: 512,
                submitted_lanes: 225,
                emitted_tokens: 496,
                wall_us: 146_000,
                steady: true,
            },
        );
    }
    step += 1;

    // Very next wave must break out of the stale P=512 chain immediately and elect P=768.
    assert_eq!(
        world.predict_chained_packed(256, 900, active_mask, &rungs, 225, 450, 1350, 1024),
        None,
        "calibrated Dinkelbach audit must break stale P=512 chain immediately on saturation"
    );
    let upgraded = world.elect(&sat_bids, step);
    assert_eq!(
        upgraded.packed, 768,
        "midpoint election must escape saturated P=512 up to P=768"
    );
}

#[test]
fn lockfree_chain_snapshot_seqlock_concurrent_readers_never_observe_torn_rungs() {
    use std::sync::atomic::AtomicBool;
    let progress = ProgressClock::new(4);
    let state = Arc::new(DpEpSplitMidpointState::new(
        4,
        Duration::from_secs(1),
        progress,
    ));
    let rungs = [256usize, 512, 768, 1024];
    let batch = 256usize;
    let max_p = 1024usize;
    let bid = {
        let mut b = DpEpSplitMidpointBid {
            eligible: true,
            batch,
            max_packed: max_p,
            submitted_lanes: 128,
            total_ceiling: 1024,
            first_draft_floor: 256,
            rung_count: rungs.len(),
            packeds: [0; MAX_DP_EP_SPLIT_RUNGS],
            expected_at: [0.0; MAX_DP_EP_SPLIT_RUNGS],
            delta_e: [0.0; MAX_DP_EP_SPLIT_PAIRS],
            step_key: 0,
            controller: None,
        };
        b.packeds[..4].copy_from_slice(&rungs);
        b.expected_at[..4].copy_from_slice(&[240.0, 380.0, 405.0, 415.0]);
        b.delta_e[pair_index(0, 1)] = 140.0;
        b.delta_e[pair_index(0, 2)] = 165.0;
        b.delta_e[pair_index(0, 3)] = 175.0;
        b.delta_e[pair_index(1, 2)] = 25.0;
        b.delta_e[pair_index(1, 3)] = 35.0;
        b.delta_e[pair_index(2, 3)] = 10.0;
        b
    };
    let bids = [bid.clone(), bid.clone(), bid.clone(), bid.clone()];
    let mut step = 1u64;
    {
        let mut w = state.controller.lock().unwrap();
        for (&p, &wall) in rungs.iter().zip(&[70_000u64, 95_000, 145_000, 210_000]) {
            for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                for r in 0..4 {
                    w.record_outcome(
                        r,
                        DpEpSplitRankOutcome {
                            world_step: step,
                            batch,
                            packed: p,
                            submitted_lanes: 128,
                            emitted_tokens: 350,
                            wall_us: wall,
                            steady: true,
                        },
                    );
                }
                step += 1;
            }
        }
        w.clear_refresh_counters();
        for _ in 0..SPLIT_CHAIN_WARMUP_STREAK + 1 {
            let _ = w.elect(&bids, step);
            step += 1;
        }
    }

    let ready = Arc::new(std::sync::Barrier::new(5));
    let stop = Arc::new(AtomicBool::new(false));
    let readers_sampled = Arc::new(AtomicUsize::new(0));
    let mut readers = Vec::new();
    for _ in 0..4 {
        let st = Arc::clone(&state);
        let done = Arc::clone(&stop);
        let bar = Arc::clone(&ready);
        let sampled = Arc::clone(&readers_sampled);
        readers.push(std::thread::spawn(move || {
            bar.wait();
            let mut seen_some = 0usize;
            let mut seen_none = 0usize;
            let mut reported = false;
            while !done.load(Ordering::Acquire) {
                match st.in_flight_chain_rungs(batch, 512) {
                    Some((rc, mp, ps)) => {
                        assert_eq!(rc, 4);
                        assert_eq!(mp, max_p);
                        assert_eq!(&ps[..4], &rungs);
                        seen_some += 1;
                    }
                    None => {
                        seen_none += 1;
                    }
                }
                assert_eq!(st.in_flight_chain_rungs(batch, 768), None);
                if !reported {
                    reported = true;
                    sampled.fetch_add(1, Ordering::Release);
                }
            }
            (seen_some, seen_none)
        }));
    }

    ready.wait();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut iter = 0usize;
    while iter < 1_000
        || (readers_sampled.load(Ordering::Acquire) < 4 && std::time::Instant::now() < deadline)
    {
        {
            let mut w = state.controller.lock().unwrap();
            for b in &mut w.buckets {
                b.steps_since_refresh = 0;
                b.chain.chained_since_audit = 0;
            }
        }
        let p = state.predict_chained_packed(batch, 512, 0b1111, &rungs, 128, 256, 1024, max_p);
        assert_eq!(p, Some(512));
        assert_eq!(
            state
                .in_flight_chain_rungs(batch, 512)
                .map(|(rc, mp, ps)| (rc, mp, ps[..4].to_vec())),
            Some((4, max_p, rungs.to_vec()))
        );
        for (r, b) in bids.iter().enumerate() {
            state.record_chained_bid(r, b.clone());
        }
        state.audit_in_flight_chain();
        assert_eq!(state.in_flight_chain_rungs(batch, 512), None);
        iter += 1;
    }

    stop.store(true, Ordering::Release);
    for h in readers {
        let (s, n) = h.join().unwrap();
        assert!(s + n > 0);
    }
}

#[test]
#[ignore = "CPU microbenchmark; run with --release -- --ignored --nocapture"]
fn split_depth_and_dp_ep_perf_bench() {
    use crate::mtp_serve::split_depth::SplitLaneOutcome;
    use crate::mtp_serve::NamedSpecGraph;
    use ember_core::mtp::SpecGraph;

    fn bench5<F: FnMut() -> u64>(label: &str, iters: usize, mut f: F) {
        // Warmup
        let mut sink = 0u64;
        for _ in 0..(iters / 10).max(5) {
            sink ^= std::hint::black_box(f());
        }
        let mut runs = [0.0f64; 5];
        for slot in &mut runs {
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                sink ^= std::hint::black_box(f());
            }
            *slot = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        }
        runs.sort_by(|a, b| a.total_cmp(b));
        eprintln!(
            "BENCH {:48} median={:8.3} us  runs=[{:.2}, {:.2}, {:.2}, {:.2}, {:.2}] (sink={sink})",
            label, runs[2], runs[0], runs[1], runs[2], runs[3], runs[4]
        );
    }

    let make_verifiers = |batch: usize, packeds: &[usize]| -> Vec<NamedSpecGraph> {
        packeds
            .iter()
            .map(|&packed| NamedSpecGraph {
                name: format!("packed-verify{batch}x8-drafts7-tokens{packed}"),
                graph: SpecGraph {
                    batch,
                    drafts: 7,
                    width: 8,
                    packed,
                },
                device_prefix: true,
                draft_bindings: false,
                state_rows_per_request: 8,
                draft_cursor_lag: Some(0),
            })
            .collect()
    };

    let make_confs = |n: usize, zero_half: bool| -> Vec<[f32; 7]> {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        (0..n)
            .map(|i| {
                let mut c = [0.0f32; 7];
                for (d, slot) in c.iter_mut().enumerate() {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    if zero_half && i % 2 == 0 && d >= 2 {
                        *slot = 0.0;
                    } else if i % 17 == 0 {
                        *slot = 0.85;
                    } else {
                        *slot = 0.25 + ((x & 0xffff) as f32 / 65535.0) * 0.73;
                    }
                }
                c
            })
            .collect()
    };

    // Train a warm SplitDepthController with 2,048 populated slots (simulating post-peak server).
    let mut warm_ctrl = SplitDepthController::new();
    let train_confs = make_confs(2048, false);
    let init_outcomes: Vec<SplitLaneOutcome<'_>> = (0..2048)
        .map(|s| SplitLaneOutcome {
            slot: s,
            generation: 1,
            offered: 7,
            accepted: (s % 7) + 1,
            confidence: &train_confs[s],
            survival: None,
        })
        .collect();
    for _ in 0..4 {
        warm_ctrl.observe_round(64, 256, 1_200, 60, 14_000, true, 160, &init_outcomes);
    }

    // 1. causal_rung_matrix across L=16, 64, 256, 512, and zero-tail L=256
    for (label, n, packeds, zero_half, iters) in [
        (
            "causal_rung_matrix L=16 K=5",
            16usize,
            &[17usize, 28, 47, 78, 128][..],
            false,
            2000usize,
        ),
        (
            "causal_rung_matrix L=64 K=7",
            64,
            &[65, 128, 192, 256, 320, 384, 512],
            false,
            500,
        ),
        (
            "causal_rung_matrix L=256 K=10",
            256,
            &[257, 384, 512, 640, 768, 1024, 1280, 1536, 1792, 2048],
            false,
            100,
        ),
        (
            "causal_rung_matrix L=512 K=8",
            512,
            &[512, 768, 1024, 1536, 2048, 2560, 3072, 4096],
            false,
            40,
        ),
        (
            "causal_rung_matrix L=256 K=8 zero_tail",
            256,
            &[256, 384, 512, 768, 1024, 1280, 1536, 2048],
            true,
            120,
        ),
    ] {
        let confs = make_confs(n, zero_half);
        let lanes: Vec<SplitLaneInput<'_>> = (0..n)
            .map(|i| SplitLaneInput {
                slot: i,
                generation: 1,
                ceiling: 8,
                confidence: &confs[i],
            })
            .collect();
        bench5(label, iters, || {
            let (e, d) = warm_ctrl.causal_rung_matrix_with_floor(&lanes, packeds, Some(0));
            e[0].to_bits() ^ d[0].to_bits() ^ d[packeds.len()].to_bits()
        });
    }

    // 2. choose_verify_graph (Dinkelbach stopping rule + CeilingCap)
    for (label, n, packeds, ceiling, iters) in [
        (
            "choose_verify_graph L=64 K=7 dinkelbach",
            64usize,
            &[64usize, 128, 192, 256, 320, 384, 512][..],
            8usize,
            600usize,
        ),
        (
            "choose_verify_graph L=256 K=8 dinkelbach",
            256,
            &[256, 384, 512, 768, 1024, 1280, 1536, 2048],
            8,
            120,
        ),
        (
            "choose_verify_graph L=512 K=8 dinkelbach",
            512,
            &[512, 768, 1024, 1536, 2048, 2560, 3072, 4096],
            8,
            60,
        ),
        (
            "choose_verify_graph L=256 CeilingCap",
            256,
            &[256, 512, 1024, 2048],
            1,
            500,
        ),
        (
            "choose_verify_graph L=256 SingleCand P=1024",
            256,
            &[1024],
            8,
            300,
        ),
    ] {
        let mut ctrl = warm_ctrl.clone();
        let graphs = make_verifiers(n, packeds);
        let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();
        for (i, &p) in packeds.iter().enumerate() {
            let v_us = 10_000 + (i as u64) * 8_000;
            for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                ctrl.observe_round(n, p, 1_200, 60, v_us, true, n * 3, &[]);
            }
        }
        let confs = make_confs(n, false);
        let lanes: Vec<SplitLaneInput<'_>> = (0..n)
            .map(|i| SplitLaneInput {
                slot: i,
                generation: 1,
                ceiling,
                confidence: &confs[i],
            })
            .collect();
        bench5(label, iters, || {
            let c = ctrl.choose_verify_graph(n, &lanes, &refs);
            (c.packed as u64) ^ c.expected_emitted.to_bits()
        });
    }

    // 3. observe_round_with_host after 2,048 peak populated slots
    for (label, active_n, iters) in [
        (
            "observe_round_with_host active=16 peak=2048",
            16usize,
            400usize,
        ),
        ("observe_round_with_host active=64 peak=2048", 64, 400),
        ("observe_round_with_host active=256 peak=2048", 256, 200),
    ] {
        let mut ctrl = warm_ctrl.clone();
        let confs = make_confs(active_n, false);
        let outcomes: Vec<SplitLaneOutcome<'_>> = (0..active_n)
            .map(|i| SplitLaneOutcome {
                slot: i,
                generation: 1,
                offered: 7,
                accepted: (i % 6) + 1,
                confidence: &confs[i],
                survival: None,
            })
            .collect();
        bench5(label, iters, || {
            ctrl.observe_round_with_host(
                active_n,
                active_n * 4,
                1_200,
                60,
                14_000,
                100,
                true,
                active_n * 3,
                &outcomes,
            );
            ctrl.estimated_total_us(active_n, active_n * 4).to_bits()
        });
    }

    // 4. DpEpSplitWorldController & DpEpSplitMidpointState chain audit + lock-free rungs check
    {
        let progress = ProgressClock::new(4);
        let state = DpEpSplitMidpointState::new(4, Duration::from_secs(1), progress);
        let rungs = [256usize, 512, 768, 1024];
        let batch = 256usize;
        let max_p = 1024usize;
        let bid = {
            let mut b = DpEpSplitMidpointBid {
                eligible: true,
                batch,
                max_packed: max_p,
                submitted_lanes: 128,
                total_ceiling: 1024,
                first_draft_floor: 256,
                rung_count: rungs.len(),
                packeds: [0; MAX_DP_EP_SPLIT_RUNGS],
                expected_at: [0.0; MAX_DP_EP_SPLIT_RUNGS],
                delta_e: [0.0; MAX_DP_EP_SPLIT_PAIRS],
                step_key: 0,
                controller: None,
            };
            b.packeds[..4].copy_from_slice(&rungs);
            b.expected_at[..4].copy_from_slice(&[240.0, 380.0, 405.0, 415.0]);
            b.delta_e[pair_index(0, 1)] = 140.0;
            b.delta_e[pair_index(0, 2)] = 165.0;
            b.delta_e[pair_index(0, 3)] = 175.0;
            b.delta_e[pair_index(1, 2)] = 25.0;
            b.delta_e[pair_index(1, 3)] = 35.0;
            b.delta_e[pair_index(2, 3)] = 10.0;
            b
        };
        let bids = [bid.clone(), bid.clone(), bid.clone(), bid.clone()];
        let mut step = 1u64;
        {
            let mut w = state.controller.lock().unwrap();
            for (&p, &wall) in rungs.iter().zip(&[70_000u64, 95_000, 145_000, 210_000]) {
                for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                    for r in 0..4 {
                        w.record_outcome(
                            r,
                            DpEpSplitRankOutcome {
                                world_step: step,
                                batch,
                                packed: p,
                                submitted_lanes: 128,
                                emitted_tokens: 350,
                                wall_us: wall,
                                steady: true,
                            },
                        );
                    }
                    step += 1;
                }
            }
            w.clear_refresh_counters();
            for _ in 0..SPLIT_CHAIN_WARMUP_STREAK + 1 {
                let _ = w.elect(&bids, step);
                step += 1;
            }
        }

        bench5(
            "dp_ep in_flight_chain_rungs (no chain active)",
            50_000,
            || u64::from(state.in_flight_chain_rungs(batch, 512).is_some()),
        );

        bench5("dp_ep predict+record_4+audit chained cycle", 5_000, || {
            // Keep refresh & audit counters steady for tight cycle benchmark
            {
                let mut w = state.controller.lock().unwrap();
                for b in &mut w.buckets {
                    b.steps_since_refresh = 0;
                    b.chain.chained_since_audit = 0;
                }
            }
            let p = state
                .predict_chained_packed(batch, 512, 0b1111, &rungs, 128, 256, 1024, max_p)
                .unwrap_or(0);
            let hit = u64::from(state.in_flight_chain_rungs(batch, p).is_some());
            for (r, b) in bids.iter().enumerate() {
                state.record_chained_bid(r, b.clone());
            }
            state.audit_in_flight_chain();
            (p as u64) ^ hit
        });
    }
}
