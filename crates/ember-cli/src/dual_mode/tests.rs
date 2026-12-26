use super::*;
use ember_core::{EpCodec, EpExpertLayout};

fn digest(seed: u8) -> BlockDigest {
    let mut out = [0u8; 16];
    out[0] = seed;
    out[15] = seed.wrapping_mul(31).wrapping_add(7);
    out
}

fn dual_contract(narrow_lanes: usize) -> ParallelismContract {
    ParallelismContract::dp_ep(
        4,
        EpCodec::Mxfp8,
        EpCodec::Mxfp8,
        EpExpertLayout::Interleaved,
        false,
    )
    .unwrap()
    .with_dp_ep_narrow_lanes(narrow_lanes)
    .unwrap()
}

fn exec_row(name: &str, batch_capacity: u64, token_capacity: u64) -> ExecutionGraphRow {
    ExecutionGraphRow {
        name: name.to_string(),
        kind: "speculative".to_string(),
        sampling_mode: "stochastic".to_string(),
        batch_capacity,
        token_capacity,
        packed_token_capacity: token_capacity,
        prefill_capacity: 0,
        draft_tokens: None,
        verify_tokens: None,
        speculation_enabled: Some(true),
        draft_source: 1,
        confidence_width: 0,
        estimated_duration_ns: 0,
        input_bindings: Vec::new(),
        tuned_bindings: Vec::new(),
    }
}

#[test]
fn from_contract_caps_dp4_n32_narrow_ceiling_at_c16_while_keeping_n24_unchanged() {
    let p32 = DualModePolicy::from_contract(&dual_contract(32)).unwrap();
    assert_eq!(p32.enter_max_lanes, 16);
    assert_eq!(p32.leave_above_lanes, 16);
    let mut ctrl = DualModeController::new(p32);
    assert_eq!(
        ctrl.observe(DualModeObservation {
            active_lanes: 16,
            active_fleet_pages: 2_000,
            pages_per_rank: 80_000,
            min_peer_free_pages: 70_000,
            pending_mirror_pages: 0,
        }),
        ModeAction::Stay(ExecutionMode::Narrow)
    );
    assert_eq!(
        ctrl.observe(DualModeObservation {
            active_lanes: 17,
            active_fleet_pages: 2_200,
            pages_per_rank: 80_000,
            min_peer_free_pages: 70_000,
            pending_mirror_pages: 0,
        }),
        ModeAction::WidenImmediate {
            reason: TransitionReason::LaneCountExceedsNarrowCap,
        }
    );

    let p24 = DualModePolicy::from_contract(&dual_contract(24)).unwrap();
    assert_eq!(p24.enter_max_lanes, 24);
    assert_eq!(p24.leave_above_lanes, 24);

    let p64 = DualModePolicy::from_contract(&dual_contract(64)).unwrap();
    assert_eq!(p64.enter_max_lanes, 64);
    assert_eq!(p64.leave_above_lanes, 64);
}

#[test]
fn controller_widens_immediately_and_narrows_with_hysteresis_and_abort() {
    let policy = DualModePolicy::from_contract(&dual_contract(24)).unwrap();
    assert_eq!(policy.enter_max_lanes, 24);
    assert_eq!(policy.leave_above_lanes, 24);
    let mut ctrl = DualModeController::new(policy);
    assert_eq!(ctrl.mode(), ExecutionMode::Narrow);

    // Up to 24 active lanes stays Narrow.
    assert_eq!(
        ctrl.observe(DualModeObservation {
            active_lanes: 24,
            active_fleet_pages: 4_000,
            pages_per_rank: 80_000,
            min_peer_free_pages: 70_000,
            pending_mirror_pages: 0,
        }),
        ModeAction::Stay(ExecutionMode::Narrow)
    );

    // 25th active lane widens immediately with zero dwell.
    assert_eq!(
        ctrl.observe(DualModeObservation {
            active_lanes: 25,
            active_fleet_pages: 4_200,
            pages_per_rank: 80_000,
            min_peer_free_pages: 70_000,
            pending_mirror_pages: 0,
        }),
        ModeAction::WidenImmediate {
            reason: TransitionReason::LaneCountExceedsNarrowCap,
        }
    );
    assert_eq!(ctrl.mode(), ExecutionMode::Wide);

    // Dropping to 20 lanes is inside the signed capacity, so it returns to
    // Narrow after the 3-round dwell instead of staying Wide forever.
    for _ in 0..2 {
        assert_eq!(
            ctrl.observe(DualModeObservation {
                active_lanes: 20,
                active_fleet_pages: 3_000,
                pages_per_rank: 80_000,
                min_peer_free_pages: 70_000,
                pending_mirror_pages: 600,
            }),
            ModeAction::Stay(ExecutionMode::Wide)
        );
    }
    assert_eq!(
        ctrl.observe(DualModeObservation {
            active_lanes: 20,
            active_fleet_pages: 3_000,
            pages_per_rank: 80_000,
            min_peer_free_pages: 70_000,
            pending_mirror_pages: 600,
        }),
        ModeAction::BeginNarrowMirror {
            target_lanes: 20,
            reason: TransitionReason::LowLoadDwellSatisfied,
        }
    );
    // A fresh burst before the mirror completes still aborts with zero pause.
    assert_eq!(
        ctrl.observe(DualModeObservation {
            active_lanes: 40,
            active_fleet_pages: 6_000,
            pages_per_rank: 80_000,
            min_peer_free_pages: 70_000,
            pending_mirror_pages: 600,
        }),
        ModeAction::AbortNarrowMirror {
            reason: TransitionReason::BurstResumedDuringMirror,
        }
    );
    assert!(!ctrl.mirror_in_flight());
    assert_eq!(ctrl.mode(), ExecutionMode::Wide);

    // Dropping to 8 lanes waits for 3 dwell rounds, then starts overlapped Phase 1 mirror.
    for _ in 0..2 {
        assert_eq!(
            ctrl.observe(DualModeObservation {
                active_lanes: 8,
                active_fleet_pages: 1_000,
                pages_per_rank: 80_000,
                min_peer_free_pages: 70_000,
                pending_mirror_pages: 250,
            }),
            ModeAction::Stay(ExecutionMode::Wide)
        );
    }
    assert_eq!(
        ctrl.observe(DualModeObservation {
            active_lanes: 8,
            active_fleet_pages: 1_000,
            pages_per_rank: 80_000,
            min_peer_free_pages: 70_000,
            pending_mirror_pages: 250,
        }),
        ModeAction::BeginNarrowMirror {
            target_lanes: 8,
            reason: TransitionReason::LowLoadDwellSatisfied,
        }
    );
    assert!(ctrl.mirror_in_flight());

    // A sudden burst during Phase 1 aborts cleanly without ever pausing Wide decode.
    assert_eq!(
        ctrl.observe(DualModeObservation {
            active_lanes: 40,
            active_fleet_pages: 6_000,
            pages_per_rank: 80_000,
            min_peer_free_pages: 70_000,
            pending_mirror_pages: 120,
        }),
        ModeAction::AbortNarrowMirror {
            reason: TransitionReason::BurstResumedDuringMirror,
        }
    );
    assert!(!ctrl.mirror_in_flight());
    assert_eq!(ctrl.mode(), ExecutionMode::Wide);

    // Once the burst drains, 3 dwell rounds start Phase 1 and pending==0 commits Narrow.
    for _ in 0..2 {
        assert_eq!(
            ctrl.observe(DualModeObservation {
                active_lanes: 4,
                active_fleet_pages: 500,
                pages_per_rank: 80_000,
                min_peer_free_pages: 70_000,
                pending_mirror_pages: 90,
            }),
            ModeAction::Stay(ExecutionMode::Wide)
        );
    }
    assert_eq!(
        ctrl.observe(DualModeObservation {
            active_lanes: 4,
            active_fleet_pages: 500,
            pages_per_rank: 80_000,
            min_peer_free_pages: 70_000,
            pending_mirror_pages: 90,
        }),
        ModeAction::BeginNarrowMirror {
            target_lanes: 4,
            reason: TransitionReason::LowLoadDwellSatisfied,
        }
    );
    // While Phase 1 copies are still running, Wide keeps decoding.
    assert_eq!(
        ctrl.observe(DualModeObservation {
            active_lanes: 4,
            active_fleet_pages: 500,
            pages_per_rank: 80_000,
            min_peer_free_pages: 70_000,
            pending_mirror_pages: 20,
        }),
        ModeAction::Stay(ExecutionMode::Wide)
    );
    // Phase 1 completes -> CommitNarrow flips cleanly to Narrow.
    assert_eq!(
        ctrl.observe(DualModeObservation {
            active_lanes: 4,
            active_fleet_pages: 500,
            pages_per_rank: 80_000,
            min_peer_free_pages: 70_000,
            pending_mirror_pages: 0,
        }),
        ModeAction::CommitNarrow {
            reason: TransitionReason::LowLoadDwellSatisfied,
        }
    );
    assert_eq!(ctrl.mode(), ExecutionMode::Narrow);
    assert_eq!(ctrl.stats().narrow_to_wide, 1);
    assert_eq!(ctrl.stats().wide_to_narrow, 1);
    assert_eq!(ctrl.stats().mirror_aborts, 2);
}

#[test]
fn wide_to_narrow_return_uses_the_signed_capacity_not_a_fixed_16_lane_gap() {
    // A burst widened a 24-lane package and then drained to 20 lanes. The
    // package can serve 20 lanes Narrow, so the return must not be pinned
    // to the old 16-lane ceiling.
    let policy = DualModePolicy::from_contract(&dual_contract(24)).unwrap();
    assert_eq!(policy.enter_max_lanes, 24);
    let mut ctrl = DualModeController::new(policy);
    assert_eq!(ctrl.mode(), ExecutionMode::Narrow);
    assert_eq!(
        ctrl.observe(DualModeObservation {
            active_lanes: 25,
            active_fleet_pages: 4_200,
            pages_per_rank: 80_000,
            min_peer_free_pages: 70_000,
            pending_mirror_pages: 0,
        }),
        ModeAction::WidenImmediate {
            reason: TransitionReason::LaneCountExceedsNarrowCap,
        }
    );
    for expected in [
        ModeAction::Stay(ExecutionMode::Wide),
        ModeAction::Stay(ExecutionMode::Wide),
        ModeAction::CommitNarrow {
            reason: TransitionReason::LowLoadDwellSatisfied,
        },
    ] {
        assert_eq!(
            ctrl.observe(DualModeObservation {
                active_lanes: 20,
                active_fleet_pages: 3_000,
                pages_per_rank: 80_000,
                min_peer_free_pages: 70_000,
                pending_mirror_pages: 0,
            }),
            expected
        );
    }
    assert_eq!(ctrl.mode(), ExecutionMode::Narrow);
    // At the capacity boundary Narrow is kept; one lane over widens now.
    assert_eq!(
        ctrl.observe(DualModeObservation {
            active_lanes: 24,
            active_fleet_pages: 3_600,
            pages_per_rank: 80_000,
            min_peer_free_pages: 70_000,
            pending_mirror_pages: 0,
        }),
        ModeAction::Stay(ExecutionMode::Narrow)
    );
    assert_eq!(
        ctrl.observe(DualModeObservation {
            active_lanes: 25,
            active_fleet_pages: 3_700,
            pages_per_rank: 80_000,
            min_peer_free_pages: 70_000,
            pending_mirror_pages: 0,
        }),
        ModeAction::WidenImmediate {
            reason: TransitionReason::LaneCountExceedsNarrowCap,
        }
    );
}

#[test]
fn narrow_entry_ceiling_follows_small_signed_capacities() {
    // The entry ceiling is the signed narrow capacity, not a hard-coded 24:
    // an 8-lane package enters at 8 and never at 9.
    let policy = DualModePolicy::from_contract(&dual_contract(8)).unwrap();
    assert_eq!(policy.enter_max_lanes, 8);
    assert_eq!(policy.leave_above_lanes, 8);
    let mut ctrl = DualModeController::new(policy);
    assert_eq!(
        ctrl.observe(DualModeObservation {
            active_lanes: 9,
            active_fleet_pages: 1_500,
            pages_per_rank: 80_000,
            min_peer_free_pages: 70_000,
            pending_mirror_pages: 0,
        }),
        ModeAction::WidenImmediate {
            reason: TransitionReason::LaneCountExceedsNarrowCap,
        }
    );
    for _ in 0..5 {
        assert_eq!(
            ctrl.observe(DualModeObservation {
                active_lanes: 9,
                active_fleet_pages: 1_500,
                pages_per_rank: 80_000,
                min_peer_free_pages: 70_000,
                pending_mirror_pages: 0,
            }),
            ModeAction::Stay(ExecutionMode::Wide)
        );
    }
}

#[test]
fn every_forced_widen_records_its_cause_and_only_counts_a_transition() {
    let cases = [
        TransitionReason::ToolMaskRequiresWide,
        TransitionReason::HostReturnRequiresWide,
        TransitionReason::NarrowGraphClassMissing,
        TransitionReason::PeerHeadroomExhausted,
        TransitionReason::HeavyColdPrefillBurst,
    ];
    for reason in cases {
        let mut ctrl =
            DualModeController::new(DualModePolicy::from_contract(&dual_contract(24)).unwrap());
        assert_eq!(ctrl.mode(), ExecutionMode::Narrow);
        ctrl.force_widen_because(reason);
        assert_eq!(ctrl.mode(), ExecutionMode::Wide);
        assert_eq!(ctrl.stats().narrow_to_wide, 1);
        assert_eq!(ctrl.stats().last_widen_reason, Some(reason));
        let bucket = match reason {
            TransitionReason::ToolMaskRequiresWide => ctrl.stats().widen_tool_mask,
            TransitionReason::HostReturnRequiresWide => ctrl.stats().widen_host_return,
            TransitionReason::NarrowGraphClassMissing => ctrl.stats().widen_graph_class,
            TransitionReason::PeerHeadroomExhausted => ctrl.stats().widen_peer_headroom,
            TransitionReason::HeavyColdPrefillBurst => ctrl.stats().widen_cold_prefill,
            other => panic!("unexpected widen reason {other:?}"),
        };
        assert_eq!(bucket, 1);
        // A second force while already Wide is not a transition and adds no count.
        ctrl.force_widen_because(reason);
        assert_eq!(ctrl.stats().narrow_to_wide, 1);
    }
    assert_eq!(
        TransitionReason::NarrowGraphClassMissing.as_str(),
        "narrow_graph_class_missing"
    );
    assert_eq!(
        TransitionReason::HeavyColdPrefillBurst.as_str(),
        "heavy_cold_prefill_burst"
    );
}

#[test]
fn observed_widen_records_reason_and_fleet_observation() {
    let policy = DualModePolicy::from_contract(&dual_contract(24)).unwrap();
    let mut ctrl = DualModeController::new(policy);
    let obs = DualModeObservation {
        active_lanes: 25,
        active_fleet_pages: 4_200,
        pages_per_rank: 80_000,
        min_peer_free_pages: 70_000,
        pending_mirror_pages: 0,
    };
    assert_eq!(
        ctrl.observe(obs),
        ModeAction::WidenImmediate {
            reason: TransitionReason::LaneCountExceedsNarrowCap,
        }
    );
    assert_eq!(ctrl.stats().narrow_to_wide, 1);
    assert_eq!(ctrl.stats().widen_lane_count, 1);
    assert_eq!(ctrl.stats().widen_kv_budget, 0);
    assert_eq!(
        ctrl.stats().last_widen_reason,
        Some(TransitionReason::LaneCountExceedsNarrowCap)
    );
    assert_eq!(ctrl.last_observation(), Some(obs));
}

#[test]
fn long_context_kv_pressure_auto_widens_even_at_low_concurrency() {
    let policy = DualModePolicy::from_contract(&dual_contract(24)).unwrap();
    let mut ctrl = DualModeController::new(policy);

    // 8 long-context sessions using 42,000 fleet pages (> 50% of 80,000 pages/rank)
    // automatically widen to unlock 4x independent KV capacity.
    assert_eq!(
        ctrl.observe(DualModeObservation {
            active_lanes: 8,
            active_fleet_pages: 42_000,
            pages_per_rank: 80_000,
            min_peer_free_pages: 38_000,
            pending_mirror_pages: 0,
        }),
        ModeAction::WidenImmediate {
            reason: TransitionReason::KvBudgetExceedsNarrowCap,
        }
    );
    assert_eq!(ctrl.mode(), ExecutionMode::Wide);
    assert_eq!(ctrl.stats().widen_kv_budget, 1);
    assert_eq!(ctrl.stats().widen_lane_count, 0);
    assert_eq!(
        ctrl.stats().last_widen_reason,
        Some(TransitionReason::KvBudgetExceedsNarrowCap)
    );
}

#[test]
fn narrow_to_wide_is_zero_copy_balanced_and_preserves_prefix_cache() {
    let lanes: Vec<NarrowLaneSnapshot> = (0..10)
        .map(|i| NarrowLaneSnapshot {
            lane_id: 100 + i as u64,
            narrow_slot: i,
            home_rank_hint: Some(i % 4),
            whole_blocks: 32,
            consumed_tokens: 32 * 128 + 17,
        })
        .collect();

    let plan = plan_narrow_to_wide(&lanes, 4, 64).unwrap();
    assert_eq!(plan.p2p_bytes, 0);
    assert_eq!(plan.pause_us, 0);
    assert_eq!(plan.per_rank_lanes, vec![3, 3, 2, 2]);
    assert_eq!(plan.assignments.len(), 10);
    assert_eq!(plan.releases.len(), 30);
    assert!(plan.releases.iter().all(|r| r.retain_prefix_blocks == 32));
    // Every home_rank_hint was balanced so every lane kept its hinted rank.
    for (lane, assign) in lanes.iter().zip(plan.assignments.iter()) {
        assert_eq!(Some(assign.owner_rank), lane.home_rank_hint);
        assert_eq!(assign.owner_slot, lane.narrow_slot);
    }
}

#[test]
fn wide_to_narrow_deconflicts_slots_dedups_shared_prefixes_and_preserves_cursors() {
    // Shared 10-block system prefix already resident on all 4 ranks (e.g. from earlier Narrow work).
    let shared: Vec<BlockDigest> = (1..=10).map(digest).collect();
    let peer_cached: Vec<BTreeSet<BlockDigest>> =
        (0..4).map(|_| shared.iter().copied().collect()).collect();

    // 4 active lanes across 4 DP ranks — ALL FOUR happen to occupy physical slot 0 on their own rank!
    let mut lanes = Vec::new();
    for rank in 0..4usize {
        let mut digests = shared.clone();
        digests.push(digest(50 + rank as u8));
        digests.push(digest(60 + rank as u8));
        let consumed: usize = 12 * 128 + if rank == 2 { 0 } else { 37 }; // rank 2 is exact page multiple
        let pages_len = consumed.div_ceil(128);
        lanes.push(WideLaneSnapshot {
            lane_id: 1_000 + rank as u64,
            owner_rank: rank,
            owner_slot: 0,
            consumed_tokens: consumed,
            pending_token: Some(9_000 + rank as u32), // preserves rejected-draft cursor
            penalties_active: rank == 1,              // only lane 1 carries a penalty histogram
            block_digests: digests,
            page_ids: (0..pages_len as u32)
                .map(|p| (rank as u32) * 100 + p)
                .collect(),
        });
    }

    let geom = TransferGeometry::default();
    let plan = plan_wide_to_narrow(&lanes, 4, &peer_cached, &[1000; 4], 577, geom).unwrap();

    // Slot 0 kept in place on rank 0; ranks 1, 2, 3 relocated to distinct free slots (1, 2, 3).
    let assigned_slots: BTreeSet<usize> = plan.cursors.iter().map(|c| c.narrow_slot).collect();
    assert_eq!(assigned_slots.len(), 4);
    assert_eq!(plan.cursors[0].narrow_slot, 0);
    assert_eq!(plan.local_slot_moves.len(), 3);
    assert!(plan.local_slot_moves.iter().all(|m| {
        m.from_slot == 0 && m.to_slot != 0 && m.state_bytes == DEFAULT_STATE_ROW_BYTES
    }));
    assert_eq!(
        plan.local_slot_moves
            .iter()
            .filter(|m| m.histogram_bytes == DEFAULT_ADMISSION_HISTOGRAM_BYTES)
            .count(),
        1
    );

    // Every lane's pending_token and consumed_tokens cursor is preserved verbatim.
    let slot_by_lane: BTreeMap<u64, usize> = plan
        .cursors
        .iter()
        .map(|c| (c.lane_id, c.narrow_slot))
        .collect();
    for (lane, cursor) in lanes.iter().zip(plan.cursors.iter()) {
        assert_eq!(cursor.lane_id, lane.lane_id);
        assert_eq!(cursor.consumed_tokens, lane.consumed_tokens);
        assert_eq!(cursor.pending_token, lane.pending_token);
    }

    // Prefix dedup: 4 lanes * 3 peers * 10 shared blocks = 120 whole pages bound from SessionCache!
    assert_eq!(plan.prefix_reused_pages, 120);
    assert_eq!(plan.phase1_cached_page_binds.len(), 120);
    // Only the 2 unique suffix blocks per lane * 3 peers * 4 lanes = 24 whole pages copied in Phase 1.
    assert_eq!(plan.phase1_page_copies.len(), 24);
    // Phase 2 tail pages: 3 non-aligned lanes * 3 peers = 9 tail pages (rank 2 has no tail).
    assert_eq!(plan.phase2_tail_page_copies.len(), 9);

    // Completeness invariant: on every peer rank, every logical block `0..page_ids.len()`
    // is accounted for in EXACTLY ONE of cached-bind, phase-1 copy, or phase-2 tail copy.
    for lane in &lanes {
        for dst_rank in 0..4 {
            if dst_rank == lane.owner_rank {
                continue;
            }
            let mut covered: Vec<usize> = Vec::new();
            for bind in &plan.phase1_cached_page_binds {
                if bind.lane_id == lane.lane_id && bind.dst_rank == dst_rank {
                    assert_eq!(bind.block_digest, lane.block_digests[bind.block_index]);
                    covered.push(bind.block_index);
                }
            }
            for copy in plan
                .phase1_page_copies
                .iter()
                .chain(plan.phase2_tail_page_copies.iter())
            {
                if copy.lane_id == lane.lane_id && copy.dst_rank == dst_rank {
                    covered.push(copy.block_index);
                }
            }
            covered.sort_unstable();
            let expected: Vec<usize> = (0..lane.page_ids.len()).collect();
            assert_eq!(
                covered, expected,
                "incomplete or overlapping block coverage for lane {} on peer rank {}",
                lane.lane_id, dst_rank
            );
        }
    }

    // Phase 2b state rows: 4 lanes * 3 peers = 12 state rows, only 3 carry histogram bytes,
    // and every copy reads the post-2a `src_slot == dst_slot == narrow_slot`.
    assert_eq!(plan.phase2_state_copies.len(), 12);
    for copy in &plan.phase2_state_copies {
        let narrow_slot = slot_by_lane[&copy.lane_id];
        assert_eq!(copy.src_slot, narrow_slot);
        assert_eq!(copy.dst_slot, narrow_slot);
    }
    assert_eq!(
        plan.phase2_state_copies
            .iter()
            .filter(|s| s.histogram_bytes == DEFAULT_ADMISSION_HISTOGRAM_BYTES)
            .count(),
        3
    );
    // Phase 2c sampler-slot restores cover EVERY rank for every lane (4*4 = 16:
    // 4*3 peers + 3 relocated owners + 1 in-place owner on rank 0 slot 0) so
    // `_admission_copy`/`_admission_finish` aligns `row_generations`, sampling
    // params, remaining budget, penalties, and Philox RNG counters across all W ranks.
    assert_eq!(plan.phase2_sampler_restores.len(), 16);
    assert_eq!(
        plan.phase2_sampler_restores
            .iter()
            .filter(|r| r.relocated_owner)
            .count(),
        3
    );
    assert!(
        plan.phase2_sampler_restores
            .iter()
            .any(|r| r.rank == 0 && r.lane_id == 1_000 && r.narrow_slot == 0 && !r.relocated_owner),
        "in-place owner rank 0 slot 0 must also run Phase-2c restore* to align Philox RNG"
    );
    // Flip boundary pause is sub-millisecond (< 400 us at 48 GB/s PCIe Gen5 P2P!).
    assert!(
        plan.phase2_estimated_us < 400,
        "expected <400 us flip pause, got {} us",
        plan.phase2_estimated_us
    );
}

#[test]
fn wide_to_narrow_phase2a_before_phase2b_is_race_free_under_adversarial_copy_order() {
    // Multi-lane collision graph across 4 ranks:
    // Rank 0: slot 0 (lane 10, stays 0), slot 1 (lane 11, stays 1)
    // Rank 1: slot 0 (lane 20, collides -> moves 0 -> 2, penalties on), slot 3 (lane 21, stays 3)
    // Rank 2: slot 1 (lane 30, collides -> moves 1 -> 4), slot 0 (lane 31, collides -> moves 0 -> 5)
    // Rank 3: slot 3 (lane 40, collides -> moves 3 -> 6, penalties on)
    let specs = [
        (10u64, 0usize, 0usize, false),
        (11, 0, 1, false),
        (20, 1, 0, true),
        (21, 1, 3, false),
        (30, 2, 1, false),
        (31, 2, 0, false),
        (40, 3, 3, true),
    ];
    let lanes: Vec<WideLaneSnapshot> = specs
        .iter()
        .map(
            |&(lane_id, owner_rank, owner_slot, penalties_active)| WideLaneSnapshot {
                lane_id,
                owner_rank,
                owner_slot,
                consumed_tokens: 150,
                pending_token: Some(lane_id as u32),
                penalties_active,
                block_digests: vec![digest(lane_id as u8)],
                page_ids: vec![lane_id as u32, lane_id as u32 + 100],
            },
        )
        .collect();

    let empty_cache = vec![BTreeSet::new(); 4];
    let plan = plan_wide_to_narrow(
        &lanes,
        4,
        &empty_cache,
        &[100; 4],
        16,
        TransferGeometry::default(),
    )
    .unwrap();

    // Phase 2a targets are strictly disjoint from all initial `owner_slot`s.
    let initial_slots: BTreeSet<usize> = lanes.iter().map(|l| l.owner_slot).collect();
    for mv in &plan.local_slot_moves {
        assert!(
            !initial_slots.contains(&mv.to_slot),
            "Phase 2a move {:?} wrote into an initial owner_slot",
            mv
        );
    }

    // Phase 2b read set and write set across `(rank, slot)` are strictly disjoint, and
    // every write target `(dst_rank, dst_slot)` is unique.
    let mut reads = BTreeSet::new();
    let mut writes = BTreeSet::new();
    for copy in &plan.phase2_state_copies {
        assert_eq!(copy.src_slot, copy.dst_slot);
        reads.insert((copy.src_rank, copy.src_slot));
        assert!(
            writes.insert((copy.dst_rank, copy.dst_slot)),
            "duplicate Phase 2b write to rank {} slot {}",
            copy.dst_rank,
            copy.dst_slot
        );
    }
    assert!(
        reads.is_disjoint(&writes),
        "Phase 2b read/write hazard on {:?}",
        reads.intersection(&writes).collect::<Vec<_>>()
    );

    // Execute full slot-memory simulation in both forward and reversed order.
    for reverse in [false, true] {
        let mut state_mem: Vec<Vec<Option<u64>>> = vec![vec![None; 16]; 4];
        let mut hist_mem: Vec<Vec<Option<u64>>> = vec![vec![None; 16]; 4];
        for lane in &lanes {
            state_mem[lane.owner_rank][lane.owner_slot] = Some(lane.lane_id);
            if lane.penalties_active {
                hist_mem[lane.owner_rank][lane.owner_slot] = Some(lane.lane_id * 10);
            }
        }

        // Phase 2a: intra-rank local slot moves (must never clobber an occupied slot).
        let mut moves = plan.local_slot_moves.clone();
        if reverse {
            moves.reverse();
        }
        for mv in moves {
            assert!(
                state_mem[mv.rank][mv.to_slot].is_none(),
                "Phase 2a move clobbered rank {} slot {}",
                mv.rank,
                mv.to_slot
            );
            let val = state_mem[mv.rank][mv.from_slot].expect("source state populated");
            assert_eq!(val, mv.lane_id);
            state_mem[mv.rank][mv.to_slot] = Some(val);
            if mv.histogram_bytes > 0 {
                let h = hist_mem[mv.rank][mv.from_slot].expect("source histogram populated");
                hist_mem[mv.rank][mv.to_slot] = Some(h);
            }
        }

        // Phase 2b: inter-rank P2P state + histogram copies after Phase 2a barrier.
        let mut copies = plan.phase2_state_copies.clone();
        if reverse {
            copies.reverse();
        }
        for copy in copies {
            let val = state_mem[copy.src_rank][copy.src_slot].expect("post-2a source state");
            assert_eq!(val, copy.lane_id);
            state_mem[copy.dst_rank][copy.dst_slot] = Some(val);
            if copy.histogram_bytes > 0 {
                let h = hist_mem[copy.src_rank][copy.src_slot].expect("post-2a source hist");
                hist_mem[copy.dst_rank][copy.dst_slot] = Some(h);
            }
        }

        // After Phase 2b, all 4 ranks hold identical uncorrupted state and histogram rows.
        for cursor in &plan.cursors {
            let lane = lanes.iter().find(|l| l.lane_id == cursor.lane_id).unwrap();
            for rank in 0..4 {
                assert_eq!(
                    state_mem[rank][cursor.narrow_slot],
                    Some(lane.lane_id),
                    "rank {rank} narrow_slot {} mismatch (reverse={reverse})",
                    cursor.narrow_slot
                );
                if lane.penalties_active {
                    assert_eq!(
                        hist_mem[rank][cursor.narrow_slot],
                        Some(lane.lane_id * 10),
                        "rank {rank} narrow_slot {} histogram mismatch (reverse={reverse})",
                        cursor.narrow_slot
                    );
                }
            }
        }
    }

    // Duplicate `(owner_rank, owner_slot)` fails closed in `plan_wide_to_narrow`.
    let dup_wide = vec![
        WideLaneSnapshot {
            lane_id: 1,
            owner_rank: 2,
            owner_slot: 4,
            consumed_tokens: 128,
            pending_token: None,
            penalties_active: false,
            block_digests: vec![digest(1)],
            page_ids: vec![10],
        },
        WideLaneSnapshot {
            lane_id: 2,
            owner_rank: 2,
            owner_slot: 4,
            consumed_tokens: 128,
            pending_token: None,
            penalties_active: false,
            block_digests: vec![digest(2)],
            page_ids: vec![11],
        },
    ];
    assert_eq!(
        plan_wide_to_narrow(
            &dup_wide,
            4,
            &empty_cache,
            &[100; 4],
            16,
            TransferGeometry::default(),
        )
        .unwrap_err(),
        DualModeError::DuplicateOwnerSlot {
            rank: 2,
            slot: 4,
            first_lane_id: 1,
            second_lane_id: 2,
        }
    );

    // Duplicate `narrow_slot` fails closed in `plan_narrow_to_wide`.
    let dup_narrow = vec![
        NarrowLaneSnapshot {
            lane_id: 1,
            narrow_slot: 3,
            home_rank_hint: Some(0),
            whole_blocks: 1,
            consumed_tokens: 128,
        },
        NarrowLaneSnapshot {
            lane_id: 2,
            narrow_slot: 3,
            home_rank_hint: Some(1),
            whole_blocks: 1,
            consumed_tokens: 128,
        },
    ];
    assert_eq!(
        plan_narrow_to_wide(&dup_narrow, 4, 64).unwrap_err(),
        DualModeError::DuplicateNarrowSlot {
            slot: 3,
            first_lane_id: 1,
            second_lane_id: 2,
        }
    );
}

#[test]
fn wide_to_narrow_refuses_fail_closed_when_peer_kv_exhausted() {
    let lane = WideLaneSnapshot {
        lane_id: 7,
        owner_rank: 0,
        owner_slot: 0,
        consumed_tokens: 10 * 128 + 12,
        pending_token: Some(42),
        penalties_active: false,
        block_digests: (1..=10).map(digest).collect(),
        page_ids: (0..11).collect(),
    };
    let empty_cache = vec![BTreeSet::new(); 4];
    // Rank 2 only has 5 free pages, needs 11 (10 whole + 1 tail).
    let err = plan_wide_to_narrow(
        &[lane],
        4,
        &empty_cache,
        &[100, 100, 5, 100],
        577,
        TransferGeometry::default(),
    )
    .unwrap_err();
    assert_eq!(
        err,
        DualModeError::PeerKvExhausted {
            rank: 2,
            needed: 11,
            available: 5,
        }
    );
}

#[test]
fn burst_and_return_checkpoint_hydration_reuses_shared_prefix_and_respects_exactness_cap() {
    // Agent A parked a 16,384-token (128-block) conversation on Rank 3 during a Wide burst.
    // The first 40 blocks are a shared repo/system prefix already cached on all 4 ranks.
    let blocks: Vec<BlockDigest> = (0u8..128).map(digest).collect();
    let peer_cached: Vec<BTreeSet<BlockDigest>> = (0..4)
        .map(|_| blocks[..40].iter().copied().collect())
        .collect();
    let cp = ParkedCheckpoint {
        checkpoint_id: 42,
        owner_rank: 3,
        parked_tokens: 128 * 128,
        block_digests: blocks.clone(),
        tail_tokens: Vec::new(),
        page_ids: (0..128).collect(),
        has_snapshot_row: true,
    };

    // Returning turn adds 200 new tokens (total 129 blocks + 72 tokens) -> hits all 128 parked blocks!
    let mut prompt = blocks.clone();
    prompt.push(digest(200));
    let plan = plan_checkpoint_hydration(
        &prompt,
        128 * 128 + 200,
        std::slice::from_ref(&cp),
        4,
        &peer_cached,
        &[5_000; 4],
        TransferGeometry::default(),
    )
    .unwrap()
    .expect("checkpoint hit");

    assert_eq!(plan.source_rank, 3);
    assert_eq!(plan.hit_blocks, 128);
    assert_eq!(plan.hit_tokens, 16_384);
    // 40 shared blocks * 3 peers = 120 reused (bound from SessionCache); 88 unique blocks * 3 peers = 264 copied.
    assert_eq!(plan.prefix_reused_pages, 120);
    assert_eq!(plan.cached_page_binds.len(), 120);
    assert_eq!(plan.page_copies.len(), 264);
    for dst_rank in 0..4 {
        if dst_rank == plan.source_rank {
            continue;
        }
        let mut covered: Vec<usize> = plan
            .cached_page_binds
            .iter()
            .filter(|b| b.dst_rank == dst_rank)
            .map(|b| b.block_index)
            .chain(
                plan.page_copies
                    .iter()
                    .filter(|c| c.dst_rank == dst_rank)
                    .map(|c| c.block_index),
            )
            .collect();
        covered.sort_unstable();
        assert_eq!(covered, (0..128).collect::<Vec<_>>());
    }
    assert_eq!(plan.snapshot_copies, 3);
    // Total hydration over 48 GB/s PCIe Gen5 P2P is ~0.82 ms (vs multi-second cold prefill!).
    assert!(
        plan.estimated_us < 1_500,
        "expected <1.5 ms hydration, got {} us",
        plan.estimated_us
    );

    // Exactness cap: a snapshot-sealed checkpoint whose `parked_tokens == prompt_tokens`
    // cannot be truncated to 127 blocks (its SWA/DSpark snapshot row is sealed at 128
    // blocks and needs >= 1 suffix token for prefill/sampling), so it returns `None`.
    let exact_sealed = plan_checkpoint_hydration(
        &blocks,
        128 * 128,
        std::slice::from_ref(&cp),
        4,
        &peer_cached,
        &[5_000; 4],
        TransferGeometry::default(),
    )
    .unwrap();
    assert!(exact_sealed.is_none());

    // A shorter prompt that matches only a proper prefix of a snapshot-sealed
    // checkpoint must likewise NOT restore that checkpoint's mismatched snapshot row.
    let partial_sealed = plan_checkpoint_hydration(
        &blocks[..64],
        64 * 128 + 32,
        std::slice::from_ref(&cp),
        4,
        &peer_cached,
        &[5_000; 4],
        TransferGeometry::default(),
    )
    .unwrap();
    assert!(partial_sealed.is_none());

    // Without a snapshot row (KV-only prefix), exact-boundary prompts trim to 127 blocks
    // so >= 1 token remains for prefill/sampling.
    let kv_only_cp = ParkedCheckpoint {
        has_snapshot_row: false,
        ..cp
    };
    let exact_plan = plan_checkpoint_hydration(
        &blocks,
        128 * 128,
        &[kv_only_cp],
        4,
        &peer_cached,
        &[5_000; 4],
        TransferGeometry::default(),
    )
    .unwrap()
    .expect("kv-only exact-boundary hit");
    assert_eq!(exact_plan.hit_blocks, 127);
    assert_eq!(exact_plan.hit_tokens, 127 * 128);
}

#[test]
fn exact_continue_and_reply_continue_non_page_aligned_hydration_verifies_tail_and_headroom() {
    let geom = TransferGeometry {
        page_tokens: 16,
        ..Default::default()
    };
    let prompt_ids: Vec<u32> = (0..52u32).map(|i| 1000 + i).collect();
    let blocks: Vec<BlockDigest> = vec![digest(10), digest(11), digest(12)]; // 3 whole blocks = 48 tokens
    let aligned_cp = ParkedCheckpoint {
        checkpoint_id: 1,
        owner_rank: 1,
        parked_tokens: 32,
        block_digests: blocks[..2].to_vec(),
        tail_tokens: Vec::new(),
        page_ids: vec![10, 11],
        has_snapshot_row: true,
    };
    // Non-page-aligned `--reply-continue` checkpoint at 40 tokens (2 whole blocks + 8 tail tokens).
    let reply_cp = ParkedCheckpoint {
        checkpoint_id: 2,
        owner_rank: 2,
        parked_tokens: 40,
        block_digests: blocks[..2].to_vec(),
        tail_tokens: prompt_ids[32..40].to_vec(),
        page_ids: vec![20, 21], // whole pages only; tail lives inside snapshot_row
        has_snapshot_row: true,
    };
    // All peers already have the 2 whole blocks in `PeerBlockCache`.
    let peer_cached: Vec<BTreeSet<BlockDigest>> = (0..4)
        .map(|_| blocks[..2].iter().copied().collect())
        .collect();

    // 1. With `prompt_token_ids`, the 40-token reply checkpoint beats the 32-token aligned one
    // and transfers ZERO KV pages (only the 1 snapshot row per peer!).
    let plan = plan_checkpoint_hydration_exact(
        &blocks,
        prompt_ids.len(),
        Some(&prompt_ids),
        &[aligned_cp.clone(), reply_cp.clone()],
        4,
        &peer_cached,
        &[1; 4], // exactly 1 free page per peer for `restore*` tail unpacking
        geom,
    )
    .unwrap()
    .expect("non-page-aligned reply checkpoint must hydrate");
    assert_eq!(plan.checkpoint_id, 2);
    assert_eq!(plan.source_rank, 2);
    assert_eq!(plan.hit_blocks, 2);
    assert_eq!(plan.hit_tokens, 40);
    assert_eq!(plan.page_copies.len(), 0);
    assert_eq!(plan.cached_page_binds.len(), 6); // 2 blocks * 3 peers
    assert_eq!(plan.snapshot_copies, 3);

    // 2. Zero free pages on a peer rejects the non-aligned checkpoint because `restore*`
    // needs 1 fresh page to unpack the partial tail!
    let err = plan_checkpoint_hydration_exact(
        &blocks,
        prompt_ids.len(),
        Some(&prompt_ids),
        std::slice::from_ref(&reply_cp),
        4,
        &peer_cached,
        &[0, 1, 1, 1],
        geom,
    )
    .expect_err("peer 0 lacks the 1 tail unpack page");
    assert_eq!(
        err,
        DualModeError::PeerKvExhausted {
            rank: 0,
            needed: 1,
            available: 0,
        }
    );

    // 3. Tail divergence skips `reply_cp` and falls back cleanly to `aligned_cp` (32 tokens).
    let mut diverged_ids = prompt_ids.clone();
    diverged_ids[35] ^= 0x5555;
    let fallback = plan_checkpoint_hydration_exact(
        &blocks,
        diverged_ids.len(),
        Some(&diverged_ids),
        &[aligned_cp.clone(), reply_cp.clone()],
        4,
        &peer_cached,
        &[4; 4],
        geom,
    )
    .unwrap()
    .expect("tail mismatch must fall back to aligned checkpoint");
    assert_eq!(fallback.checkpoint_id, 1);
    assert_eq!(fallback.hit_tokens, 32);

    // 4. Legacy `plan_checkpoint_hydration` (`prompt_token_ids = None`) skips non-aligned
    // `reply_cp` without erroring `InconsistentLanePages` and matches `aligned_cp`.
    let legacy = plan_checkpoint_hydration(
        &blocks,
        prompt_ids.len(),
        &[aligned_cp, reply_cp],
        4,
        &peer_cached,
        &[4; 4],
        geom,
    )
    .unwrap()
    .expect("legacy lookup must match aligned without erroring on non-aligned");
    assert_eq!(legacy.checkpoint_id, 1);
    assert_eq!(legacy.hit_tokens, 32);
}

#[test]
fn narrow_catalog_partition_validates_split_pairing_and_lane_coverage() {
    let contract = dual_contract(24);
    let graphs = vec![
        exec_row("packed-proposal16x8-drafts7", 16, 16),
        exec_row("packed-verify16x8-drafts7-tokens64", 16, 64),
        exec_row("narrow-packed-proposal1x8-drafts7", 1, 1),
        exec_row("narrow-packed-verify1x8-drafts7-tokens8", 1, 8),
        exec_row("narrow-packed-proposal8x8-drafts7", 8, 8),
        exec_row("narrow-packed-verify8x8-drafts7-tokens32", 8, 32),
        exec_row("narrow-packed-proposal24x8-drafts7", 24, 24),
        exec_row("narrow-packed-verify24x8-drafts7-tokens96", 24, 96),
        exec_row("narrow-speculative24x1", 24, 24),
        exec_row("narrow-terminal_prefill4096", 1, 4096),
    ];
    let part = NarrowCatalogPartition::from_execution_graphs(&graphs, &contract).unwrap();
    assert_eq!(part.wide_graph_count, 2);
    assert_eq!(part.narrow_graph_count(), 8);
    assert_eq!(part.narrow_proposals.len(), 3);
    assert_eq!(part.narrow_verifiers.len(), 3);
    assert_eq!(part.narrow_verifier_count(), 3);
    assert_eq!(part.narrow_width1_graphs.len(), 1);
    assert_eq!(part.narrow_prefill_graphs.len(), 1);
    assert_eq!(part.narrow_max_batch, 24);
    assert!(part.summary().contains("max_batch=24"));
    assert_eq!(part.to_json()["narrow_graphs"], 8);

    // Missing `-drafts{D}` fails closed (catches drift from ABI-6 `SplitSpecGraph` naming).
    let legacy_bad = vec![
        exec_row("narrow-packed-proposal24x8", 24, 24),
        exec_row("narrow-packed-verify24x8-tokens96", 24, 96),
    ];
    assert!(NarrowCatalogPartition::from_execution_graphs(&legacy_bad, &contract).is_err());

    // Mismatched draft count between proposal and verifier fails closed.
    let draft_mismatch = vec![
        exec_row("narrow-packed-proposal24x8-drafts7", 24, 24),
        exec_row("narrow-packed-verify24x8-drafts5-tokens96", 24, 96),
    ];
    assert!(NarrowCatalogPartition::from_execution_graphs(&draft_mismatch, &contract).is_err());

    // Missing verifier for a narrow proposal fails closed.
    let orphan = vec![
        exec_row("narrow-packed-proposal24x8-drafts7", 24, 24),
        exec_row("narrow-packed-proposal1x8-drafts7", 1, 1),
        exec_row("narrow-packed-verify1x8-drafts7-tokens8", 1, 8),
    ];
    assert!(NarrowCatalogPartition::from_execution_graphs(&orphan, &contract).is_err());

    // Narrow max batch below declared `dp_ep_narrow_lanes` fails closed.
    let under_cap = vec![
        exec_row("narrow-packed-proposal8x8-drafts7", 8, 8),
        exec_row("narrow-packed-verify8x8-drafts7-tokens32", 8, 32),
    ];
    assert!(NarrowCatalogPartition::from_execution_graphs(&under_cap, &contract).is_err());
}

#[test]
fn plan_checkpoint_hydration_lazy_cached_tie_break_matches_reference_oracle() {
    let geom = TransferGeometry {
        page_tokens: 4,
        ..TransferGeometry::dsv41_gen4_measured()
    };
    let d = |v: u8| -> BlockDigest { [v; 16] };
    let head = [d(1), d(2), d(3), d(4)];
    let prompt_blocks = [d(1), d(2), d(3), d(4), d(5), d(6)];
    let prompt_ids: Vec<u32> = (0..26u32).collect(); // 6 whole blocks + 2 tail tokens

    // Peer sets: rank 2 misses the most head blocks (so owning on rank 2 minimizes
    // `missing_across_peers` across the other 3 ranks!).
    let peer_sets: Vec<BTreeSet<BlockDigest>> = vec![
        [d(1), d(2), d(3), d(4)].into_iter().collect(),
        [d(1), d(2), d(3)].into_iter().collect(),
        [d(1)].into_iter().collect(),
        [d(1), d(2), d(3), d(4)].into_iter().collect(),
    ];
    let free = [100usize; 4];

    // 1. All `!has_snapshot_row` tie at 4 blocks (16 tokens): rank 2 wins on lowest
    //    `missing_across_peers`, and lower `checkpoint_id` wins on same rank.
    let tied_nosnap = vec![
        ParkedCheckpoint {
            checkpoint_id: 10,
            owner_rank: 0,
            parked_tokens: 20,
            block_digests: vec![head[0], head[1], head[2], head[3], d(90)],
            tail_tokens: Vec::new(),
            page_ids: vec![0, 1, 2, 3, 4],
            has_snapshot_row: false,
        },
        ParkedCheckpoint {
            checkpoint_id: 20,
            owner_rank: 2,
            parked_tokens: 20,
            block_digests: vec![head[0], head[1], head[2], head[3], d(91)],
            tail_tokens: Vec::new(),
            page_ids: vec![0, 1, 2, 3, 4],
            has_snapshot_row: false,
        },
        ParkedCheckpoint {
            checkpoint_id: 5,
            owner_rank: 2,
            parked_tokens: 20,
            block_digests: vec![head[0], head[1], head[2], head[3], d(92)],
            tail_tokens: Vec::new(),
            page_ids: vec![0, 1, 2, 3, 4],
            has_snapshot_row: false,
        },
    ];
    let p = plan_checkpoint_hydration_exact_with_full_hit(
        &prompt_blocks,
        prompt_ids.len(),
        Some(&prompt_ids),
        &tied_nosnap,
        4,
        &peer_sets,
        &free,
        geom,
        true,
    )
    .unwrap()
    .unwrap();
    assert_eq!(p.checkpoint_id, 5);
    assert_eq!(p.source_rank, 2);
    assert_eq!(p.hit_tokens, 16);

    // 2. Mixed snapshot with partial tail (18 tokens = 4*4 + 2) beats `!has_snapshot_row`
    //    4-block match (16 tokens), while 5-block `!has_snapshot_row` (20 tokens) beats 18.
    let mut mixed = tied_nosnap.clone();
    mixed.push(ParkedCheckpoint {
        checkpoint_id: 30,
        owner_rank: 3,
        parked_tokens: 18,
        block_digests: head.to_vec(),
        tail_tokens: vec![16, 17],
        page_ids: vec![0, 1, 2, 3],
        has_snapshot_row: true,
    });
    // Shorter interior-mismatching snapshot with matching tail & last block must be skipped.
    mixed.push(ParkedCheckpoint {
        checkpoint_id: 31,
        owner_rank: 1,
        parked_tokens: 22,
        block_digests: vec![head[0], d(99), head[2], head[3], d(5)],
        tail_tokens: vec![20, 21],
        page_ids: vec![0, 1, 2, 3, 4],
        has_snapshot_row: true,
    });
    let p_snap = plan_checkpoint_hydration_exact_with_full_hit(
        &prompt_blocks,
        prompt_ids.len(),
        Some(&prompt_ids),
        &mixed,
        4,
        &peer_sets,
        &free,
        geom,
        true,
    )
    .unwrap()
    .unwrap();
    assert_eq!(p_snap.checkpoint_id, 30);
    assert_eq!(p_snap.hit_tokens, 18);

    mixed.push(ParkedCheckpoint {
        checkpoint_id: 40,
        owner_rank: 0,
        parked_tokens: 24,
        block_digests: vec![head[0], head[1], head[2], head[3], d(5), d(99)],
        tail_tokens: Vec::new(),
        page_ids: vec![0, 1, 2, 3, 4, 5],
        has_snapshot_row: false,
    });
    let p_longer = plan_checkpoint_hydration_exact_with_full_hit(
        &prompt_blocks,
        prompt_ids.len(),
        Some(&prompt_ids),
        &mixed,
        4,
        &peer_sets,
        &free,
        geom,
        true,
    )
    .unwrap()
    .unwrap();
    assert_eq!(p_longer.checkpoint_id, 40);
    assert_eq!(p_longer.hit_tokens, 20);

    // 3. Invalid trailing checkpoint still raises `InvalidOwnerRank` even after earlier match.
    mixed.push(ParkedCheckpoint {
        checkpoint_id: 99,
        owner_rank: 4,
        parked_tokens: 4,
        block_digests: vec![d(1)],
        tail_tokens: Vec::new(),
        page_ids: vec![0],
        has_snapshot_row: true,
    });
    assert!(matches!(
        plan_checkpoint_hydration_exact_with_full_hit(
            &prompt_blocks,
            prompt_ids.len(),
            Some(&prompt_ids),
            &mixed,
            4,
            &peer_sets,
            &free,
            geom,
            true,
        ),
        Err(DualModeError::InvalidOwnerRank {
            lane_id: 99,
            owner_rank: 4,
            world_size: 4
        })
    ));
}

fn bench_digest_u64(v: u64) -> BlockDigest {
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&v.to_le_bytes());
    out[8..].copy_from_slice(&v.wrapping_mul(0x9e37_79b9_7f4a_7c15).to_le_bytes());
    out
}

fn fnv_u64(mut h: u64, v: u64) -> u64 {
    for b in v.to_le_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h
}

fn fingerprint_wide_to_narrow(plan: &WideToNarrowPlan) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    h = fnv_u64(h, plan.cursors.len() as u64);
    for c in &plan.cursors {
        h = fnv_u64(h, c.lane_id);
        h = fnv_u64(h, c.owner_rank as u64);
        h = fnv_u64(h, c.narrow_slot as u64);
        h = fnv_u64(h, c.consumed_tokens as u64);
        h = fnv_u64(h, u64::from(c.pending_token.unwrap_or(u32::MAX)));
    }
    h = fnv_u64(h, plan.local_slot_moves.len() as u64);
    for m in &plan.local_slot_moves {
        h = fnv_u64(h, m.rank as u64);
        h = fnv_u64(h, m.lane_id);
        h = fnv_u64(h, m.from_slot as u64);
        h = fnv_u64(h, m.to_slot as u64);
        h = fnv_u64(h, m.histogram_bytes as u64);
    }
    h = fnv_u64(h, plan.phase1_cached_page_binds.len() as u64);
    for b in &plan.phase1_cached_page_binds {
        h = fnv_u64(h, b.lane_id);
        h = fnv_u64(h, b.dst_rank as u64);
        h = fnv_u64(h, b.block_index as u64);
        h = fnv_u64(
            h,
            u64::from_le_bytes(b.block_digest[..8].try_into().unwrap()),
        );
    }
    h = fnv_u64(h, plan.phase1_page_copies.len() as u64);
    for c in &plan.phase1_page_copies {
        h = fnv_u64(h, c.lane_id);
        h = fnv_u64(h, c.src_rank as u64);
        h = fnv_u64(h, c.dst_rank as u64);
        h = fnv_u64(h, c.block_index as u64);
        h = fnv_u64(h, u64::from(c.src_page_id));
    }
    h = fnv_u64(h, plan.phase2_tail_page_copies.len() as u64);
    for c in &plan.phase2_tail_page_copies {
        h = fnv_u64(h, c.lane_id);
        h = fnv_u64(h, c.dst_rank as u64);
        h = fnv_u64(h, u64::from(c.src_page_id));
    }
    h = fnv_u64(h, plan.phase2_state_copies.len() as u64);
    for s in &plan.phase2_state_copies {
        h = fnv_u64(h, s.lane_id);
        h = fnv_u64(h, s.dst_rank as u64);
        h = fnv_u64(h, s.src_slot as u64);
        h = fnv_u64(h, s.dst_slot as u64);
        h = fnv_u64(h, s.histogram_bytes as u64);
    }
    h = fnv_u64(h, plan.phase2_sampler_restores.len() as u64);
    for r in &plan.phase2_sampler_restores {
        h = fnv_u64(h, r.rank as u64);
        h = fnv_u64(h, r.lane_id);
        h = fnv_u64(h, r.narrow_slot as u64);
        h = fnv_u64(h, u64::from(r.relocated_owner));
    }
    h = fnv_u64(h, plan.prefix_reused_pages as u64);
    for &p in &plan.peer_pages_allocated {
        h = fnv_u64(h, p as u64);
    }
    h = fnv_u64(h, plan.phase1_total_bytes);
    h = fnv_u64(h, plan.phase1_bottleneck_bytes);
    h = fnv_u64(h, plan.phase1_estimated_us);
    h = fnv_u64(h, plan.phase2_total_bytes);
    h = fnv_u64(h, plan.phase2_bottleneck_bytes);
    fnv_u64(h, plan.phase2_estimated_us)
}

fn fingerprint_narrow_to_wide(plan: &NarrowToWidePlan) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for a in &plan.assignments {
        h = fnv_u64(h, a.lane_id);
        h = fnv_u64(h, a.owner_rank as u64);
        h = fnv_u64(h, a.owner_slot as u64);
    }
    for r in &plan.releases {
        h = fnv_u64(h, r.rank as u64);
        h = fnv_u64(h, r.lane_id);
        h = fnv_u64(h, r.retain_prefix_blocks as u64);
    }
    for &c in &plan.per_rank_lanes {
        h = fnv_u64(h, c as u64);
    }
    h
}

fn build_wide_bench_fixture(
    n_lanes: usize,
    world_size: usize,
    whole_blocks: usize,
    cache_hit_pct: usize,
) -> (
    Vec<WideLaneSnapshot>,
    Vec<BTreeSet<BlockDigest>>,
    Vec<usize>,
) {
    let per_rank = n_lanes / world_size;
    let mut lanes = Vec::with_capacity(n_lanes);
    let mut peer_sets = vec![BTreeSet::new(); world_size];
    // Deliberately unsorted across ranks/slots with 75% slot collision across ranks.
    for i in 0..n_lanes {
        let idx = (i * 37 + 11) % n_lanes;
        let owner_rank = idx % world_size;
        let owner_slot = idx / world_size;
        let lane_id = 10_000 + idx as u64;
        let has_tail = idx.is_multiple_of(2);
        let consumed_tokens = whole_blocks * DEFAULT_PAGE_TOKENS + usize::from(has_tail) * 37;
        let mut digests = Vec::with_capacity(whole_blocks);
        for b in 0..whole_blocks {
            let d = if b < (whole_blocks * cache_hit_pct) / 100 {
                // Shared prefix blocks cached on peers
                let sd = bench_digest_u64(1 + (b as u64) + ((idx % 4) as u64) * 64);
                for set in &mut peer_sets {
                    set.insert(sd);
                }
                sd
            } else {
                bench_digest_u64(100_000 + (idx as u64) * 1024 + b as u64)
            };
            digests.push(d);
        }
        let page_count = whole_blocks + usize::from(has_tail);
        let page_ids = (0..page_count).map(|p| (idx * 64 + p + 1) as u32).collect();
        lanes.push(WideLaneSnapshot {
            lane_id,
            owner_rank,
            owner_slot,
            consumed_tokens,
            pending_token: Some((idx as u32) + 5),
            penalties_active: idx.is_multiple_of(3),
            block_digests: digests,
            page_ids,
        });
    }
    debug_assert!(per_rank * world_size == n_lanes);
    let free = vec![n_lanes * (whole_blocks + 2); world_size];
    (lanes, peer_sets, free)
}

#[test]
#[ignore = "microbenchmark for copied-binary 3-run A/B comparison of dual-mode transition planners"]
fn bench_dual_mode_plan_transitions() {
    use std::hint::black_box;
    use std::time::Instant;

    let geom = TransferGeometry::default();
    let cases: &[(&str, usize, usize, usize, usize, usize)] = &[
        ("w2n_c64_b16_hit50", 64, 4, 16, 50, 2_000),
        ("w2n_c256_b8_hit50", 256, 4, 8, 50, 500),
        ("w2n_c512_b2_hit0", 512, 4, 2, 0, 400),
        ("w2n_c512_b16_hit0", 512, 4, 16, 0, 200),
    ];

    for &(label, n_lanes, world, blocks, hit_pct, iters) in cases {
        let (lanes, peer_sets, free) = build_wide_bench_fixture(n_lanes, world, blocks, hit_pct);
        let mut last_fp = 0u64;
        for _ in 0..5 {
            let p = plan_wide_to_narrow(&lanes, world, &peer_sets, &free, n_lanes, geom).unwrap();
            last_fp = fingerprint_wide_to_narrow(&p);
            black_box(p);
        }
        let t0 = Instant::now();
        let mut sink = 0u64;
        for _ in 0..iters {
            let p = plan_wide_to_narrow(
                black_box(&lanes),
                world,
                black_box(&peer_sets),
                black_box(&free),
                n_lanes,
                geom,
            )
            .unwrap();
            sink = sink.wrapping_add(
                (p.phase1_page_copies.len() as u64)
                    ^ p.phase1_total_bytes
                    ^ (p.local_slot_moves.len() as u64),
            );
            black_box(p);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        black_box(sink);
        eprintln!("BENCH {label} us={us:.4} hash={last_fp:016x}");
    }

    // plan_narrow_to_wide at C512 (DP4)
    let n_lanes = 512usize;
    let narrow_lanes: Vec<NarrowLaneSnapshot> = (0..n_lanes)
        .map(|i| {
            let idx = (i * 41 + 7) % n_lanes;
            NarrowLaneSnapshot {
                lane_id: 20_000 + idx as u64,
                narrow_slot: idx,
                whole_blocks: 8 + (idx % 16),
                consumed_tokens: (8 + (idx % 16)) * DEFAULT_PAGE_TOKENS + 32,
                home_rank_hint: if idx.is_multiple_of(3) {
                    Some(idx % 4)
                } else {
                    None
                },
            }
        })
        .collect();
    let mut last_n2w_fp = 0u64;
    for _ in 0..10 {
        let p = plan_narrow_to_wide(&narrow_lanes, 4, 128).unwrap();
        last_n2w_fp = fingerprint_narrow_to_wide(&p);
        black_box(p);
    }
    let iters_n2w = 4_000usize;
    let t0 = Instant::now();
    let mut sink = 0u64;
    for _ in 0..iters_n2w {
        let p = plan_narrow_to_wide(black_box(&narrow_lanes), 4, 128).unwrap();
        sink = sink.wrapping_add(p.assignments.len() as u64 ^ p.releases.len() as u64);
        black_box(p);
    }
    let us = t0.elapsed().as_secs_f64() * 1e6 / iters_n2w as f64;
    black_box(sink);
    eprintln!("BENCH n2w_c512_dp4 us={us:.4} hash={last_n2w_fp:016x}");
}

/// Verbatim pre-optimization `plan_narrow_to_wide` oracle (`BTreeSet`/`BTreeMap`).
fn legacy_plan_narrow_to_wide(
    lanes: &[NarrowLaneSnapshot],
    world_size: usize,
    max_lanes_per_rank: usize,
) -> Result<NarrowToWidePlan, DualModeError> {
    if world_size < 2 {
        return Err(DualModeError::InvalidWorldSize(world_size));
    }
    if max_lanes_per_rank == 0 || lanes.len() > world_size.saturating_mul(max_lanes_per_rank) {
        return Err(DualModeError::WideCapacityExceeded {
            lanes: lanes.len(),
            world_size,
            max_per_rank: max_lanes_per_rank,
        });
    }

    let mut seen_ids = BTreeSet::new();
    let mut seen_slots: BTreeMap<usize, u64> = BTreeMap::new();
    for lane in lanes {
        if !seen_ids.insert(lane.lane_id) {
            return Err(DualModeError::DuplicateLane(lane.lane_id));
        }
        if let Some(first_lane_id) = seen_slots.insert(lane.narrow_slot, lane.lane_id) {
            return Err(DualModeError::DuplicateNarrowSlot {
                slot: lane.narrow_slot,
                first_lane_id,
                second_lane_id: lane.lane_id,
            });
        }
    }

    let base = lanes.len() / world_size;
    let extra = lanes.len() % world_size;
    let mut per_rank_lanes = vec![0usize; world_size];
    let mut over_base_used = 0usize;
    let mut owner_by_index: Vec<Option<usize>> = vec![None; lanes.len()];

    for (idx, lane) in lanes.iter().enumerate() {
        let Some(hint) = lane.home_rank_hint.filter(|&r| r < world_size) else {
            continue;
        };
        if per_rank_lanes[hint] < base {
            per_rank_lanes[hint] += 1;
            owner_by_index[idx] = Some(hint);
        } else if per_rank_lanes[hint] == base && over_base_used < extra {
            per_rank_lanes[hint] += 1;
            over_base_used += 1;
            owner_by_index[idx] = Some(hint);
        }
    }

    for owner_slot in &mut owner_by_index {
        if owner_slot.is_some() {
            continue;
        }
        let target = (0..world_size)
            .min_by_key(|&r| (per_rank_lanes[r], r))
            .expect("world_size >= 2");
        per_rank_lanes[target] += 1;
        *owner_slot = Some(target);
    }

    let mut assignments = Vec::with_capacity(lanes.len());
    let mut releases = Vec::with_capacity(lanes.len().saturating_mul(world_size - 1));
    for (lane, owner) in lanes.iter().zip(owner_by_index.into_iter()) {
        let owner_rank = owner.expect("every lane assigned");
        assignments.push(WideLaneOwnership {
            lane_id: lane.lane_id,
            owner_rank,
            owner_slot: lane.narrow_slot,
        });
        for rank in 0..world_size {
            if rank != owner_rank {
                releases.push(MirrorRelease {
                    rank,
                    lane_id: lane.lane_id,
                    retain_prefix_blocks: lane.whole_blocks,
                });
            }
        }
    }

    Ok(NarrowToWidePlan {
        assignments,
        releases,
        per_rank_lanes,
        p2p_bytes: 0,
        pause_us: 0,
    })
}

/// Verbatim pre-optimization `plan_wide_to_narrow` oracle (`BTreeSet`/`BTreeMap` + linear scan).
fn legacy_plan_wide_to_narrow<S>(
    lanes: &[WideLaneSnapshot],
    world_size: usize,
    peer_cached_blocks: &[S],
    rank_free_pages: &[usize],
    rank_slot_capacity: usize,
    geometry: TransferGeometry,
) -> Result<WideToNarrowPlan, DualModeError>
where
    S: std::borrow::Borrow<BTreeSet<BlockDigest>>,
{
    if world_size < 2 {
        return Err(DualModeError::InvalidWorldSize(world_size));
    }
    geometry.validate()?;
    if peer_cached_blocks.len() != world_size {
        return Err(DualModeError::WorldVectorMismatch {
            actual: peer_cached_blocks.len(),
            world_size,
        });
    }
    if rank_free_pages.len() != world_size {
        return Err(DualModeError::WorldVectorMismatch {
            actual: rank_free_pages.len(),
            world_size,
        });
    }
    if lanes.len() > rank_slot_capacity {
        return Err(DualModeError::NarrowSlotCapacityExceeded {
            lanes: lanes.len(),
            capacity: rank_slot_capacity,
        });
    }

    let mut seen_ids = BTreeSet::new();
    let mut seen_rank_slots: BTreeMap<(usize, usize), u64> = BTreeMap::new();
    for lane in lanes {
        if !seen_ids.insert(lane.lane_id) {
            return Err(DualModeError::DuplicateLane(lane.lane_id));
        }
        if lane.owner_rank >= world_size {
            return Err(DualModeError::InvalidOwnerRank {
                lane_id: lane.lane_id,
                owner_rank: lane.owner_rank,
                world_size,
            });
        }
        if lane.owner_slot >= rank_slot_capacity {
            return Err(DualModeError::InvalidSlot {
                lane_id: lane.lane_id,
                slot: lane.owner_slot,
                capacity: rank_slot_capacity,
            });
        }
        if let Some(first_lane_id) =
            seen_rank_slots.insert((lane.owner_rank, lane.owner_slot), lane.lane_id)
        {
            return Err(DualModeError::DuplicateOwnerSlot {
                rank: lane.owner_rank,
                slot: lane.owner_slot,
                first_lane_id,
                second_lane_id: lane.lane_id,
            });
        }
        let expected_pages = lane.consumed_tokens.div_ceil(geometry.page_tokens);
        let expected_blocks = lane.consumed_tokens / geometry.page_tokens;
        if lane.page_ids.len() != expected_pages || lane.block_digests.len() != expected_blocks {
            return Err(DualModeError::InconsistentLanePages {
                lane_id: lane.lane_id,
                consumed_tokens: lane.consumed_tokens,
                expected_pages,
                actual_pages: lane.page_ids.len(),
                expected_blocks,
                actual_blocks: lane.block_digests.len(),
            });
        }
    }

    let mut order: Vec<usize> = (0..lanes.len()).collect();
    order.sort_by_key(|&i| (lanes[i].owner_rank, lanes[i].owner_slot, lanes[i].lane_id));

    let mut assigned_slots: BTreeSet<usize> = BTreeSet::new();
    let mut narrow_slot_for: Vec<Option<usize>> = vec![None; lanes.len()];
    for &idx in &order {
        let slot = lanes[idx].owner_slot;
        if assigned_slots.insert(slot) {
            narrow_slot_for[idx] = Some(slot);
        }
    }

    let mut local_slot_moves = Vec::new();
    for &idx in &order {
        if narrow_slot_for[idx].is_some() {
            continue;
        }
        let chosen = (0..rank_slot_capacity)
            .find(|s| !assigned_slots.contains(s))
            .ok_or(DualModeError::NarrowSlotCapacityExceeded {
                lanes: lanes.len(),
                capacity: rank_slot_capacity,
            })?;
        assigned_slots.insert(chosen);
        narrow_slot_for[idx] = Some(chosen);
        let lane = &lanes[idx];
        let hist_bytes = if lane.penalties_active {
            geometry.histogram_bytes
        } else {
            0
        };
        local_slot_moves.push(LocalSlotMove {
            rank: lane.owner_rank,
            lane_id: lane.lane_id,
            from_slot: lane.owner_slot,
            to_slot: chosen,
            state_bytes: geometry.state_row_bytes,
            histogram_bytes: hist_bytes,
        });
    }

    let mut cursors = Vec::with_capacity(lanes.len());
    let mut phase1_cached_page_binds = Vec::new();
    let mut phase1_page_copies = Vec::new();
    let mut phase1_page_copy_digests = Vec::new();
    let mut phase2_tail_page_copies = Vec::new();
    let mut phase2_state_copies = Vec::new();
    let mut phase2_sampler_restores = Vec::new();
    let mut prefix_reused_pages = 0usize;
    let mut peer_pages_allocated = vec![0usize; world_size];
    let mut phase1_tx = vec![0u64; world_size];
    let mut phase1_rx = vec![0u64; world_size];
    let mut phase2_tx = vec![0u64; world_size];
    let mut phase2_rx = vec![0u64; world_size];
    let mut phase1_total_bytes = 0u64;
    let mut phase2_total_bytes = 0u64;

    for &idx in &order {
        let lane = &lanes[idx];
        let narrow_slot = narrow_slot_for[idx].expect("every lane assigned a narrow slot");
        cursors.push(NarrowLaneCursor {
            lane_id: lane.lane_id,
            owner_rank: lane.owner_rank,
            narrow_slot,
            consumed_tokens: lane.consumed_tokens,
            pending_token: lane.pending_token,
        });
        phase2_sampler_restores.push(SamplerRestoreSlot {
            rank: lane.owner_rank,
            lane_id: lane.lane_id,
            narrow_slot,
            consumed_tokens: lane.consumed_tokens,
            relocated_owner: narrow_slot != lane.owner_slot,
        });
        let whole_pages = lane.consumed_tokens / geometry.page_tokens;
        let has_tail_page = !lane.consumed_tokens.is_multiple_of(geometry.page_tokens);
        let hist_bytes = if lane.penalties_active {
            geometry.histogram_bytes
        } else {
            0
        };
        for dst_rank in 0..world_size {
            if dst_rank == lane.owner_rank {
                continue;
            }
            for block_index in 0..whole_pages {
                let block_digest = lane.block_digests[block_index];
                if peer_cached_blocks[dst_rank]
                    .borrow()
                    .contains(&block_digest)
                {
                    phase1_cached_page_binds.push(PeerCachedPageBind {
                        lane_id: lane.lane_id,
                        dst_rank,
                        block_index,
                        block_digest,
                    });
                    prefix_reused_pages += 1;
                    continue;
                }
                phase1_page_copies.push(PeerPageCopy {
                    lane_id: lane.lane_id,
                    src_rank: lane.owner_rank,
                    dst_rank,
                    block_index,
                    src_page_id: lane.page_ids[block_index],
                    bytes: geometry.page_bytes,
                });
                phase1_page_copy_digests.push(block_digest);
                peer_pages_allocated[dst_rank] += 1;
                let b = geometry.page_bytes as u64;
                phase1_tx[lane.owner_rank] += b;
                phase1_rx[dst_rank] += b;
                phase1_total_bytes += b;
            }
            if has_tail_page {
                phase2_tail_page_copies.push(PeerPageCopy {
                    lane_id: lane.lane_id,
                    src_rank: lane.owner_rank,
                    dst_rank,
                    block_index: whole_pages,
                    src_page_id: lane.page_ids[whole_pages],
                    bytes: geometry.page_bytes,
                });
                peer_pages_allocated[dst_rank] += 1;
                let b = geometry.page_bytes as u64;
                phase2_tx[lane.owner_rank] += b;
                phase2_rx[dst_rank] += b;
                phase2_total_bytes += b;
            }
            phase2_state_copies.push(PeerStateCopy {
                lane_id: lane.lane_id,
                src_rank: lane.owner_rank,
                dst_rank,
                src_slot: narrow_slot,
                dst_slot: narrow_slot,
                state_bytes: geometry.state_row_bytes,
                histogram_bytes: hist_bytes,
            });
            phase2_sampler_restores.push(SamplerRestoreSlot {
                rank: dst_rank,
                lane_id: lane.lane_id,
                narrow_slot,
                consumed_tokens: lane.consumed_tokens,
                relocated_owner: false,
            });
            let state_b = (geometry.state_row_bytes + hist_bytes) as u64;
            phase2_tx[lane.owner_rank] += state_b;
            phase2_rx[dst_rank] += state_b;
            phase2_total_bytes += state_b;
        }
    }

    for (rank, (&needed, &available)) in peer_pages_allocated
        .iter()
        .zip(rank_free_pages.iter())
        .enumerate()
    {
        if needed > available {
            return Err(DualModeError::PeerKvExhausted {
                rank,
                needed,
                available,
            });
        }
    }

    let phase1_bottleneck_bytes = phase1_tx
        .iter()
        .chain(phase1_rx.iter())
        .copied()
        .max()
        .unwrap_or(0);
    let phase2_bottleneck_bytes = phase2_tx
        .iter()
        .chain(phase2_rx.iter())
        .copied()
        .max()
        .unwrap_or(0);

    Ok(WideToNarrowPlan {
        cursors,
        local_slot_moves,
        phase1_cached_page_binds,
        phase1_page_copies,
        phase1_page_copy_digests,
        phase2_tail_page_copies,
        phase2_state_copies,
        phase2_sampler_restores,
        prefix_reused_pages,
        peer_pages_allocated,
        phase1_total_bytes,
        phase1_bottleneck_bytes,
        phase1_estimated_us: geometry.bytes_to_us(phase1_bottleneck_bytes),
        phase2_total_bytes,
        phase2_bottleneck_bytes,
        phase2_estimated_us: geometry.bytes_to_us(phase2_bottleneck_bytes),
    })
}

#[test]
fn differential_parity_dual_mode_planners_match_legacy_across_regimes_and_errors() {
    let geom = TransferGeometry::default();
    let mut rng = 0x1234_5678_9abc_def0u64;
    let mut next_u64 = || -> u64 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        rng
    };

    // 1. Randomized valid fleets spanning inline/heap LaneIdSet, inline/heap SlotBitset (>512),
    //    inline/heap/sparse DenseSlotIndex, world_size in {2, 4, 8, 12}, 0..100% cache hits,
    //    and extreme lane IDs (0 and u64::MAX).
    for &(world, n_lanes, cap, hit_pct, sparse_slots) in &[
        (2usize, 0usize, 16usize, 0usize, false),
        (4, 1, 64, 50, false),
        (4, 64, 64, 50, false),
        (4, 65, 65, 100, false),
        (4, 256, 256, 50, false),
        (4, 512, 512, 0, false),
        (8, 540, 540, 25, false),     // > 512 lanes -> SlotBitset::Heap
        (12, 72, 72, 50, false),      // > 8 ranks -> RankBytes::Heap
        (4, 24, 1_000_000, 50, true), // sparse slots >= n and > DENSE_SLOT_LIMIT
    ] {
        let mut lanes = Vec::with_capacity(n_lanes);
        let mut peer_sets = vec![BTreeSet::new(); world];
        let mut used_rank_slots = BTreeSet::new();
        for i in 0..n_lanes {
            let rank = (next_u64() as usize) % world;
            let mut slot = if sparse_slots && i.is_multiple_of(3) {
                cap - 1 - (i % 7)
            } else {
                (next_u64() as usize) % cap.min(n_lanes.max(1))
            };
            while !used_rank_slots.insert((rank, slot)) {
                slot = (slot + 1) % cap;
            }
            let lane_id = match i {
                0 => 0,
                1 => u64::MAX,
                _ => 100 + (i as u64) * 17,
            };
            let whole = (next_u64() as usize) % 6;
            let has_tail = (next_u64() & 1) == 0;
            let consumed_tokens =
                whole * geom.page_tokens + usize::from(has_tail) * ((i % 127) + 1);
            let mut digests = Vec::with_capacity(whole);
            for b in 0..whole {
                let d = if (next_u64() as usize) % 100 < hit_pct {
                    let sd = bench_digest_u64(1 + ((b + i) as u64 % 8));
                    peer_sets[(rank + 1) % world].insert(sd);
                    sd
                } else {
                    bench_digest_u64(50_000 + (i as u64) * 32 + b as u64)
                };
                digests.push(d);
            }
            let page_ids = (0..whole + usize::from(has_tail))
                .map(|p| (i * 16 + p) as u32)
                .collect();
            lanes.push(WideLaneSnapshot {
                lane_id,
                owner_rank: rank,
                owner_slot: slot,
                consumed_tokens,
                pending_token: ((next_u64() & 1) == 0).then_some(i as u32),
                penalties_active: (next_u64() & 1) == 0,
                block_digests: digests,
                page_ids,
            });
        }
        let free = vec![n_lanes * 8 + 16; world];
        let opt = plan_wide_to_narrow(&lanes, world, &peer_sets, &free, cap, geom);
        let legacy = legacy_plan_wide_to_narrow(&lanes, world, &peer_sets, &free, cap, geom);
        assert_eq!(
            opt, legacy,
            "plan_wide_to_narrow mismatch world={world} n={n_lanes} cap={cap}"
        );

        // Also verify already-sorted input path matches legacy bit-for-bit.
        let mut sorted_lanes = lanes.clone();
        sorted_lanes.sort_by_key(|l| (l.owner_rank, l.owner_slot, l.lane_id));
        let opt_s = plan_wide_to_narrow(&sorted_lanes, world, &peer_sets, &free, cap, geom);
        let leg_s = legacy_plan_wide_to_narrow(&sorted_lanes, world, &peer_sets, &free, cap, geom);
        assert_eq!(opt_s, leg_s, "sorted plan_wide_to_narrow mismatch");

        // Narrow -> Wide parity (including sparse high narrow_slot > DENSE_SLOT_LIMIT).
        let narrow: Vec<NarrowLaneSnapshot> = (0..n_lanes)
            .map(|i| NarrowLaneSnapshot {
                lane_id: match i {
                    0 => 0,
                    1 => u64::MAX,
                    _ => 500 + (i as u64) * 13,
                },
                narrow_slot: if sparse_slots {
                    DENSE_SLOT_LIMIT + i * 3
                } else {
                    (i * 37 + 5) % n_lanes.max(1)
                },
                whole_blocks: i % 8,
                consumed_tokens: (i % 8) * geom.page_tokens + 11,
                home_rank_hint: match i % 5 {
                    0 => Some(i % world),
                    1 => Some(world + 3), // out-of-range hint ignored
                    _ => None,
                },
            })
            .collect();
        let max_per_rank = n_lanes.div_ceil(world).max(1);
        let opt_n2w = plan_narrow_to_wide(&narrow, world, max_per_rank);
        let leg_n2w = legacy_plan_narrow_to_wide(&narrow, world, max_per_rank);
        assert_eq!(
            opt_n2w, leg_n2w,
            "plan_narrow_to_wide mismatch world={world} n={n_lanes}"
        );
    }

    // 2. Error-path and precedence parity across every validation error variant.
    let peer_empty = vec![BTreeSet::new(); 4];
    let free_ok = vec![1024usize; 4];
    let mk_lane = |lane_id: u64, owner_rank: usize, owner_slot: usize| WideLaneSnapshot {
        lane_id,
        owner_rank,
        owner_slot,
        consumed_tokens: geom.page_tokens,
        pending_token: None,
        penalties_active: false,
        block_digests: vec![bench_digest_u64(lane_id)],
        page_ids: vec![1],
    };

    // Duplicate lane_id = 0 takes precedence over invalid owner_rank on the duplicate lane.
    let dup_zero = vec![mk_lane(0, 0, 0), mk_lane(0, 99, 99)];
    assert_eq!(
        plan_wide_to_narrow(&dup_zero, 4, &peer_empty, &free_ok, 16, geom),
        legacy_plan_wide_to_narrow(&dup_zero, 4, &peer_empty, &free_ok, 16, geom)
    );
    // Duplicate (owner_rank, owner_slot) in dense, sparse (>DENSE_SLOT_LIMIT), and overflow regimes.
    let dup_rs = vec![mk_lane(10, 1, 3), mk_lane(20, 1, 3)];
    for cap in [16usize, 100_000, usize::MAX] {
        assert_eq!(
            plan_wide_to_narrow(&dup_rs, 4, &peer_empty, &free_ok, cap, geom),
            legacy_plan_wide_to_narrow(&dup_rs, 4, &peer_empty, &free_ok, cap, geom),
            "dup_rs mismatch cap={cap}"
        );
    }
    // PeerKvExhausted reports exact lowest exhausted rank.
    let low_free = vec![100, 0, 0, 100];
    let two = vec![mk_lane(1, 0, 0), mk_lane(2, 1, 0)];
    assert_eq!(
        plan_wide_to_narrow(&two, 4, &peer_empty, &low_free, 16, geom),
        legacy_plan_wide_to_narrow(&two, 4, &peer_empty, &low_free, 16, geom)
    );
    // Duplicate narrow slot in both dense and sparse (> DENSE_SLOT_LIMIT) regimes.
    for slot in [7usize, DENSE_SLOT_LIMIT + 77] {
        let dup_ns = vec![
            NarrowLaneSnapshot {
                lane_id: 1,
                narrow_slot: slot,
                home_rank_hint: None,
                whole_blocks: 1,
                consumed_tokens: 128,
            },
            NarrowLaneSnapshot {
                lane_id: 2,
                narrow_slot: slot,
                home_rank_hint: None,
                whole_blocks: 1,
                consumed_tokens: 128,
            },
        ];
        assert_eq!(
            plan_narrow_to_wide(&dup_ns, 4, 8),
            legacy_plan_narrow_to_wide(&dup_ns, 4, 8),
            "dup_ns mismatch slot={slot}"
        );
    }
    // Duplicate lane_id = 0 in plan_narrow_to_wide.
    let dup_n2w_zero = vec![
        NarrowLaneSnapshot {
            lane_id: 0,
            narrow_slot: 0,
            home_rank_hint: None,
            whole_blocks: 1,
            consumed_tokens: 128,
        },
        NarrowLaneSnapshot {
            lane_id: 0,
            narrow_slot: 1,
            home_rank_hint: None,
            whole_blocks: 1,
            consumed_tokens: 128,
        },
    ];
    assert_eq!(
        plan_narrow_to_wide(&dup_n2w_zero, 4, 8),
        legacy_plan_narrow_to_wide(&dup_n2w_zero, 4, 8)
    );
}

#[test]
fn narrow_catalog_partition_accepts_sa_extended_verifiers_and_rejects_conflicting_widths() {
    let contract = dual_contract(1);
    let mk = |name: &str, batch: u64, width: u64, packed: u64, drafts: u64| {
        let mut row = exec_row(name, batch, width);
        row.packed_token_capacity = packed;
        row.draft_tokens = Some(drafts);
        row.verify_tokens = Some(width);
        row
    };
    let ok = vec![
        mk("narrow-packed-proposal1x6-drafts5", 1, 6, 1, 5),
        mk("narrow-packed-verify1x16-drafts5-tokens6", 1, 16, 6, 5),
        mk("narrow-packed-verify1x16-drafts5-tokens16", 1, 16, 16, 5),
    ];
    let part = NarrowCatalogPartition::from_execution_graphs(&ok, &contract)
        .expect("SA-extended narrow proposal/verify pair must validate");
    assert_eq!(part.narrow_max_batch, 1);

    let conflict = vec![
        mk("narrow-packed-proposal1x6-drafts5", 1, 6, 1, 5),
        mk("narrow-packed-verify1x6-drafts5-tokens6", 1, 6, 6, 5),
        mk("narrow-packed-verify1x16-drafts5-tokens16", 1, 16, 16, 5),
    ];
    assert!(
        NarrowCatalogPartition::from_execution_graphs(&conflict, &contract).is_err(),
        "conflicting narrow verifier widths for (B=1, D=5) must fail closed"
    );
}
