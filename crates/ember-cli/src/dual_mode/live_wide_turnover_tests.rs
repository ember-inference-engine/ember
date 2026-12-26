use super::*;
use crate::dual_mode::DualModePolicy;

fn mk_lane(
    lane_id: u64,
    owner_rank: usize,
    slot: usize,
    consumed_tokens: usize,
    is_prefill: bool,
) -> DualModeLaneReport {
    let page_tokens = crate::dual_mode::DEFAULT_PAGE_TOKENS;
    let whole_blocks = consumed_tokens / page_tokens;
    let needed_pages = consumed_tokens.div_ceil(page_tokens);
    let digests: Vec<BlockDigest> = (0..whole_blocks)
        .map(|b| {
            let mut d = [0u8; 16];
            d[..8].copy_from_slice(&lane_id.to_le_bytes());
            d[8..].copy_from_slice(&(b as u64).to_le_bytes());
            d
        })
        .collect();
    DualModeLaneReport {
        lane_id,
        owner_rank,
        slot,
        narrow_slot: None,
        generation: (lane_id & 0xffff) as i64,
        consumed_tokens,
        pending_token: Some(42),
        penalties_active: false,
        sampling: Some(ember_core::stage::Sampling::default()),
        budget: 16,
        eos_count: 1,
        grammar_mask: None,
        is_prefill,
        next_narrow_prefill: None,
        next_narrow_resume: None,
        next_wide_prefill_graph: None,
        mirrored_on_peers: false,
        is_spec_ready: !is_prefill,
        is_dense_ready: false,
        spec_ceiling: 8,
        width_one: false,
        mask: None,
        block_digests: Arc::from(digests.into_boxed_slice()),
        page_ids: (0..needed_pages as u32)
            .map(|p| (owner_rank as u32) * 100 + p)
            .collect(),
    }
}

fn mk_reports(
    dm: &Arc<DualModeWorldState>,
    lanes_by_rank: [Vec<DualModeLaneReport>; 4],
    phase1_ready: bool,
) -> Vec<DualModeRankReport> {
    lanes_by_rank
        .into_iter()
        .enumerate()
        .map(|(rank, lanes)| DualModeRankReport {
            generation: 1,
            world_step: 1,
            rank,
            active_pages: lanes.iter().map(|l| l.page_ids.len()).sum(),
            owned_lane_count: lanes.len(),
            lanes,
            new_joins: Vec::new(),
            retired_lanes: Vec::new(),
            free_pages: 4_096,
            reclaimable_pages: 0,
            pages_per_rank: 8_192,
            page_tokens: crate::dual_mode::DEFAULT_PAGE_TOKENS,
            lookahead_tokens: 1,
            slot_capacity: 64,
            deferred_joins: 0,
            continuous: true,
            phase1_ready,
            cached_blocks: Arc::new(BTreeSet::new()),
            narrow_menu: Arc::new(NarrowGraphMenu::default()),
            mask_requires_wide: false,
            mirror_kv_exhausted: false,
            sharded_kv_exhausted_lanes: Vec::new(),
            sharded_logical_pages: BTreeMap::new(),
            sharded_kv_host_vmm_blocked: false,
            exact_resume_enabled: false,
            pending_host_returns: 0,
            owned_prefill_work: Vec::new(),
            prefill_chunk_tokens: 0,
            submission: 0,
            epoch_sync: None,
            dual_mode: Some(Arc::clone(dm)),
        })
        .collect()
}

#[test]
fn wide_to_narrow_survives_sub_threshold_newcomer_and_transient_prefill_without_abort() {
    let mut policy = DualModePolicy::for_narrow_lanes(4, 6);
    policy.enter_max_lanes = 4;
    policy.enter_dwell_rounds = 4;
    let dm = Arc::new(DualModeWorldState::new(policy));
    dm.force_widen();
    assert_eq!(dm.active_mode(), ExecutionMode::Wide);

    let l1 = mk_lane(1, 0, 0, 300, false);
    let l2_prefill = mk_lane(2, 1, 0, 256, true);
    let l2_ready = mk_lane(2, 1, 0, 300, false);
    // Sub-threshold newcomer arriving during Phase 1 on rank 2, colliding on slot 0!
    let l3_newcomer_prefill = mk_lane(3, 2, 0, 256, true);
    let l3_newcomer_ready = mk_lane(3, 2, 0, 300, false);

    // Rounds 1..=3: transient prefill on rank 1 must NOT freeze `low_load_dwell`!
    for step in 1..=3 {
        let reports = mk_reports(
            &dm,
            [vec![l1.clone()], vec![l2_prefill.clone()], vec![], vec![]],
            false,
        );
        assert!(
            matches!(
                decide_dual_mode_step(&reports),
                DualModeStepDecision::RunWideStep { .. }
            ),
            "step {step} should still be dwelling"
        );
    }
    assert!(
        dm.needs_wide_transition_snapshot(),
        "dwell reached enter_dwell_rounds - 1 despite transient prefill"
    );

    // Round 4: `BeginPhase1Mirror` launches for decode-ready `l1` while `l2` is still prefilling.
    let reports = mk_reports(
        &dm,
        [vec![l1.clone()], vec![l2_prefill.clone()], vec![], vec![]],
        false,
    );
    match decide_dual_mode_step(&reports) {
        DualModeStepDecision::BeginPhase1Mirror { plan, .. } => {
            assert_eq!(plan.cursors.len(), 1);
            assert_eq!(plan.cursors[0].lane_id, 1);
        }
        other => panic!("expected BeginPhase1Mirror for decode-ready l1, got {other:?}"),
    }
    assert!(dm.mirror_in_flight());

    // Round 5: `l2` finishes prefill AND newcomer `l3` arrives while Phase 1 is in flight
    // (total active = 3 <= enter_max_lanes = 4): MUST NOT abort Phase 1!
    let reports = mk_reports(
        &dm,
        [
            vec![l1.clone()],
            vec![l2_ready.clone()],
            vec![l3_newcomer_prefill.clone()],
            vec![],
        ],
        false,
    );
    assert!(matches!(
        decide_dual_mode_step(&reports),
        DualModeStepDecision::RunWideStep { .. }
    ));
    assert!(dm.mirror_in_flight());
    assert_eq!(dm.health_snapshot().stats.mirror_aborts, 0);

    // Round 6: Phase 1 ready while newcomer `l3` is still prefilling -> stay Wide 1 round,
    // do NOT abort!
    let reports = mk_reports(
        &dm,
        [
            vec![l1.clone()],
            vec![l2_ready.clone()],
            vec![l3_newcomer_prefill],
            vec![],
        ],
        true,
    );
    assert!(matches!(
        decide_dual_mode_step(&reports),
        DualModeStepDecision::RunWideStep { .. }
    ));
    assert!(dm.mirror_in_flight());
    assert_eq!(dm.health_snapshot().stats.mirror_aborts, 0);

    // Round 7: Phase 1 ready and all 3 lanes decode-ready -> `CommitWideToNarrow` re-plans
    // collision-free narrow slots across `[l1, l2, l3]` with ZERO mirror aborts!
    let reports = mk_reports(
        &dm,
        [vec![l1], vec![l2_ready], vec![l3_newcomer_ready], vec![]],
        true,
    );
    match decide_dual_mode_step(&reports) {
        DualModeStepDecision::CommitWideToNarrow {
            plan, live_lanes, ..
        } => {
            assert_eq!(live_lanes.len(), 3);
            assert_eq!(plan.cursors.len(), 3);
            let slots: BTreeSet<usize> = plan.cursors.iter().map(|c| c.narrow_slot).collect();
            assert_eq!(
                slots.len(),
                3,
                "all three lanes must get disjoint narrow slots"
            );
        }
        other => panic!("expected CommitWideToNarrow with replanned newcomer, got {other:?}"),
    }
    assert_eq!(dm.active_mode(), ExecutionMode::Narrow);
    assert_eq!(dm.health_snapshot().stats.mirror_aborts, 0);
    assert_eq!(dm.health_snapshot().stats.wide_to_narrow, 1);
}

#[test]
fn wide_to_narrow_defers_when_all_lanes_prefilling_and_aborts_only_on_true_burst() {
    let mut policy = DualModePolicy::for_narrow_lanes(4, 6);
    policy.enter_max_lanes = 2;
    policy.enter_dwell_rounds = 3;
    let dm = Arc::new(DualModeWorldState::new(policy));
    dm.force_widen();

    let p1 = mk_lane(10, 0, 0, 256, true);
    let r1 = mk_lane(10, 0, 0, 300, false);

    // Dwell 3 rounds while the sole lane is prefilling: round 3 defers mirror start
    // without resetting dwell or recording a mirror abort.
    for _ in 0..3 {
        let reports = mk_reports(&dm, [vec![p1.clone()], vec![], vec![], vec![]], false);
        assert!(matches!(
            decide_dual_mode_step(&reports),
            DualModeStepDecision::RunWideStep { .. }
        ));
    }
    assert!(!dm.mirror_in_flight());
    assert_eq!(dm.health_snapshot().stats.mirror_starts, 0);
    assert_eq!(dm.health_snapshot().stats.mirror_aborts, 0);
    assert!(dm.needs_wide_transition_snapshot());

    // The very next round once `r1` finishes prefill launches `BeginPhase1Mirror` immediately.
    let reports = mk_reports(&dm, [vec![r1.clone()], vec![], vec![], vec![]], false);
    assert!(matches!(
        decide_dual_mode_step(&reports),
        DualModeStepDecision::BeginPhase1Mirror { .. }
    ));
    assert!(dm.mirror_in_flight());

    // True burst (> enter_max_lanes = 2) during Phase 1 MUST still abort cleanly!
    let r2 = mk_lane(11, 1, 0, 300, false);
    let r3 = mk_lane(12, 2, 0, 300, false);
    let burst = mk_reports(&dm, [vec![r1], vec![r2], vec![r3], vec![]], false);
    match decide_dual_mode_step(&burst) {
        DualModeStepDecision::AbortPhase1Mirror { reason, .. } => {
            assert_eq!(reason, TransitionReason::BurstResumedDuringMirror);
        }
        other => panic!("expected AbortPhase1Mirror on true burst, got {other:?}"),
    }
    assert!(!dm.mirror_in_flight());
    assert_eq!(dm.health_snapshot().stats.mirror_aborts, 1);
}

#[test]
fn parked_checkpoint_cap_covers_c2048_fleet_within_bounded_host_ram() {
    // C2048 DP4-EP4: 4 ranks × (512 resident GPU snapshot rows + 512 active lanes) with 2× headroom.
    const C2048_FLEET_RESIDENT_AND_HEADROOM: usize = 4 * (512 + 512);
    const PER_RECORD_32K_BYTES: usize = std::mem::size_of::<ParkedCheckpointRecord>()
        + 256 * (std::mem::size_of::<BlockDigest>() + std::mem::size_of::<u32>())
        + 128 * std::mem::size_of::<u32>();
    const {
        assert!(MAX_PARKED_CHECKPOINTS >= C2048_FLEET_RESIDENT_AND_HEADROOM);
        assert!(std::mem::size_of::<ParkedCheckpointRecord>() <= 256);
        assert!(MAX_PARKED_CHECKPOINTS * PER_RECORD_32K_BYTES < 96 * 1024 * 1024);
    }
}

#[test]
fn narrow_join_upgrades_shorter_owner_local_prefix_to_longer_cross_rank_checkpoint_and_keeps_ties_local(
) {
    let policy = DualModePolicy::for_narrow_lanes(4, 32);
    let dm = Arc::new(DualModeWorldState::new(policy));
    let page_tokens = 128usize;
    let prompt: Vec<u32> = (0..640u32).map(|i| 1000 + i).collect();
    let blocks: Vec<BlockDigest> = (0..5u8).map(|i| [i + 1; 16]).collect();

    // Rank 0 parks a 512-token (4-block) session checkpoint.
    dm.register_parked_checkpoint(
        0,
        512,
        blocks[..4].to_vec(),
        Vec::new(),
        vec![10, 11, 12, 13],
        Some(12),
    );

    let mk_join_reports =
        |owner_local_prefix_len: usize, owner_free_pages: usize| -> Vec<DualModeRankReport> {
            let menu = Arc::new(NarrowGraphMenu {
                has_narrow_prefill: true,
                resume_graphs: vec![(4, "narrow-resume4".to_string())],
                ..Default::default()
            });
            let owner_cached: Arc<BTreeSet<BlockDigest>> = Arc::new(
                blocks[..owner_local_prefix_len / page_tokens]
                    .iter()
                    .copied()
                    .collect(),
            );
            let empty_cached = Arc::new(BTreeSet::new());
            (0..4usize)
                .map(|rank| {
                    let mut rep = DualModeRankReport {
                        generation: 1,
                        world_step: 1,
                        rank,
                        lanes: Vec::new(),
                        owned_lane_count: 0,
                        new_joins: Vec::new(),
                        retired_lanes: Vec::new(),
                        active_pages: 0,
                        free_pages: if rank == 1 { owner_free_pages } else { 256 },
                        reclaimable_pages: 0,
                        pages_per_rank: 1024,
                        page_tokens,
                        lookahead_tokens: 8,
                        slot_capacity: 64,
                        deferred_joins: 0,
                        continuous: true,
                        phase1_ready: false,
                        submission: 1,
                        cached_blocks: if rank == 1 {
                            Arc::clone(&owner_cached)
                        } else {
                            Arc::clone(&empty_cached)
                        },
                        narrow_menu: Arc::clone(&menu),
                        mask_requires_wide: false,
                        mirror_kv_exhausted: false,
                        sharded_kv_exhausted_lanes: Vec::new(),
                        sharded_logical_pages: BTreeMap::new(),
                        sharded_kv_host_vmm_blocked: false,
                        exact_resume_enabled: true,
                        pending_host_returns: 0,
                        owned_prefill_work: Vec::new(),
                        prefill_chunk_tokens: 0,
                        epoch_sync: None,
                        dual_mode: Some(Arc::clone(&dm)),
                    };
                    if rank == 1 {
                        let whole = owner_local_prefix_len / page_tokens;
                        rep.new_joins.push(NarrowJoinAnnouncement {
                            lane_id: dual_mode_lane_id(1, 42),
                            owner_rank: 1,
                            owner_local_slot: 0,
                            generation: 1,
                            prompt_tokens: Arc::new(prompt.clone()),
                            prompt_blocks: Arc::from(blocks.as_slice()),
                            owner_local_prefix_len,
                            owner_local_snapshot_row: (owner_local_prefix_len > 0).then_some(5),
                            owner_local_prefix_pages: (0..whole as u32).map(|p| 30 + p).collect(),
                            owner_exact_resume: false,
                            sampling: ember_core::stage::Sampling::default(),
                            budget: 64,
                            eos_count: 1,
                            penalties_active: false,
                            is_mtp: true,
                            has_narrow_prefill: true,
                            grammar_mask: None,
                        });
                    }
                    rep
                })
                .collect()
        };

    // Case 1: Rank 1 has shorter local hit (`shared_head` = 256 tokens, 2 blocks) and
    // even `0` free pool pages (its own `lane.pages` are pre-allocated). Must upgrade to
    // Rank 0's 512-token parked checkpoint AND strip owner binds/copies for blocks `< 2`!
    let reports_upgrade = mk_join_reports(256, 0);
    match decide_dual_mode_step(&reports_upgrade) {
        DualModeStepDecision::NarrowJoin { assignments, .. } => {
            assert_eq!(assignments.len(), 1);
            let hyd = assignments[0]
                .hydration
                .as_ref()
                .expect("must upgrade to cross-rank checkpoint");
            assert_eq!(hyd.source_rank, 0);
            assert_eq!(hyd.hit_tokens, 512);
            assert_eq!(assignments[0].hydration_src_snapshot_row, Some(12));
            assert!(
                hyd.cached_page_binds
                    .iter()
                    .all(|b| !(b.dst_rank == 1 && b.block_index < 2)),
                "owner shared local blocks 0..2 must be stripped from cached_page_binds"
            );
            assert!(
                hyd.page_copies
                    .iter()
                    .all(|c| !(c.dst_rank == 1 && c.block_index < 2)),
                "owner shared local blocks 0..2 must be stripped from page_copies"
            );
            let owner_copies: Vec<usize> = hyd
                .page_copies
                .iter()
                .filter(|c| c.dst_rank == 1)
                .map(|c| c.block_index)
                .collect();
            assert_eq!(
                owner_copies,
                vec![2, 3],
                "owner rank must only P2P-copy suffix blocks 2..4"
            );
        }
        other => panic!("expected NarrowJoin upgrade, got {other:?}"),
    }

    // Case 2: Equal-length tie (`owner_local_prefix_len == 512 == parked 512`) keeps
    // owner-local hydration (`source_rank == 1`) instead of bouncing cross-rank.
    let reports_tie = mk_join_reports(512, 256);
    match decide_dual_mode_step(&reports_tie) {
        DualModeStepDecision::NarrowJoin { assignments, .. } => {
            let hyd = assignments[0]
                .hydration
                .as_ref()
                .expect("tie must keep owner-local hydration");
            assert_eq!(hyd.source_rank, 1);
            assert_eq!(hyd.hit_tokens, 512);
            assert_eq!(assignments[0].hydration_src_snapshot_row, Some(5));
        }
        other => panic!("expected NarrowJoin tie-keep-local, got {other:?}"),
    }
}

#[test]
fn narrow_step_fingerprint_and_decide_dual_mode_step_cover_inline_and_spill_cohorts() {
    // Verify stack-inline (<= 64) and heap-spill (> 64) narrow fingerprints
    // match `narrow_step_fingerprint` bit-for-bit.
    for count in [1usize, 16, 32, 64, 65, 96] {
        let slots: Vec<usize> = (0..count).map(|i| (i * 3) % 128).collect();
        let direct = narrow_step_fingerprint(
            3,
            42,
            "narrow-packed-verify32x8-drafts7-tokens128",
            &slots,
            count * 4,
        );
        let iter_fp = narrow_step_fingerprint_from_slots(
            3,
            42,
            "narrow-packed-verify32x8-drafts7-tokens128",
            slots.iter().copied(),
            count * 4,
        );
        assert_eq!(direct, iter_fp, "fingerprint mismatch at count={count}");
    }

    // Verify `select_split` single-pass tie-breaking matches exact min_by_key / max_by_key.
    let menu = NarrowGraphMenu {
        split_pairs: vec![
            NarrowSplitMenuEntry {
                batch: 4,
                proposal_width: 8,
                width: 8,
                drafts: 7,
                packed: 16,
                proposal_graph: "p4a".to_string(),
                verify_graph: "v4a".to_string(),
            },
            NarrowSplitMenuEntry {
                batch: 4,
                proposal_width: 8,
                width: 8,
                drafts: 7,
                packed: 16,
                proposal_graph: "p4b".to_string(),
                verify_graph: "v4b".to_string(),
            },
            NarrowSplitMenuEntry {
                batch: 8,
                proposal_width: 8,
                width: 8,
                drafts: 7,
                packed: 32,
                proposal_graph: "p8a".to_string(),
                verify_graph: "v8a".to_string(),
            },
            NarrowSplitMenuEntry {
                batch: 8,
                proposal_width: 8,
                width: 8,
                drafts: 7,
                packed: 32,
                proposal_graph: "p8b".to_string(),
                verify_graph: "v8b".to_string(),
            },
        ],
        ..Default::default()
    };
    assert_eq!(
        menu.select_split(4, 16).map(|e| e.verify_graph.as_str()),
        Some("v4a"),
        "covering tie keeps first lexicographic verify_graph"
    );
    assert_eq!(
        menu.select_split(16, 128).map(|e| e.verify_graph.as_str()),
        Some("v8b"),
        "fallback max_by_key tie keeps last entry matching Iterator::max_by_key"
    );

    // Verify unsorted narrow lanes across 4 ranks sort deterministically and
    // emit bit-exact `NarrowSpeculative` for both C16 (inline) and C65 (spill).
    for total in [16usize, 65usize] {
        let policy = DualModePolicy::for_narrow_lanes(4, 96);
        let dm = Arc::new(DualModeWorldState::new(policy));
        dm.note_narrow_prefill_step();
        assert_eq!(dm.narrow_prefill_streak(), 1);
        let shared_menu = Arc::new(NarrowGraphMenu {
            split_pairs: vec![NarrowSplitMenuEntry {
                batch: 96,
                proposal_width: 8,
                width: 8,
                drafts: 7,
                packed: 256,
                proposal_graph: "narrow-packed-proposal96x8-drafts7".to_string(),
                verify_graph: "narrow-packed-verify96x8-drafts7-tokens256".to_string(),
            }],
            ..Default::default()
        });
        let mut lanes_by_rank: [Vec<DualModeLaneReport>; 4] = Default::default();
        for i in (0..total).rev() {
            let rank = i % 4;
            let mut lane = mk_lane(dual_mode_lane_id(rank, (i + 1) as u64), rank, i, 256, false);
            lane.narrow_slot = Some(i);
            lane.mirrored_on_peers = true;
            lane.is_spec_ready = true;
            lane.spec_ceiling = 6;
            lanes_by_rank[rank].push(lane);
        }
        let mut reports = mk_reports(&dm, lanes_by_rank, false);
        for r in &mut reports {
            r.slot_capacity = 96;
            r.narrow_menu = Arc::clone(&shared_menu);
        }
        match decide_dual_mode_step(&reports) {
            DualModeStepDecision::NarrowSpeculative {
                proposal_graph,
                verify_graph,
                cohort,
                total_rows,
                bypass_midpoint,
                fingerprint,
                ..
            } => {
                assert_eq!(
                    proposal_graph.as_deref(),
                    Some("narrow-packed-proposal96x8-drafts7")
                );
                assert_eq!(verify_graph, "narrow-packed-verify96x8-drafts7-tokens256");
                assert_eq!(cohort.len(), total);
                assert_eq!(total_rows, total * 6);
                assert!(bypass_midpoint);
                let slots: Vec<usize> = cohort.iter().map(|c| c.narrow_slot).collect();
                let expected_slots: Vec<usize> = (0..total).collect();
                assert_eq!(slots, expected_slots);
                assert_eq!(
                    fingerprint,
                    narrow_step_fingerprint(3, 1, &verify_graph, &slots, total_rows)
                );
                assert_eq!(
                    dm.narrow_prefill_streak(),
                    0,
                    "speculative decode step must reset lock-free narrow_prefill_streak"
                );
            }
            other => panic!("expected NarrowSpeculative for total={total}, got {other:?}"),
        }
    }
}

#[test]
fn dual_mode_widens_immediately_when_deferred_siblings_exceed_narrow_cap() {
    let policy = DualModePolicy::for_narrow_lanes(4, 32);
    let dm = Arc::new(DualModeWorldState::new(policy));
    let mut lanes_by_rank: [Vec<DualModeLaneReport>; 4] = Default::default();
    for (rank, lanes) in lanes_by_rank.iter_mut().enumerate() {
        lanes.push(mk_lane(dual_mode_lane_id(rank, 1), rank, 0, 256, true));
    }
    let mut reports = mk_reports(&dm, lanes_by_rank, false);
    for r in &mut reports {
        r.deferred_joins = 127;
    }
    match decide_dual_mode_step(&reports) {
        DualModeStepDecision::WidenImmediate { .. } => {}
        other => panic!(
            "4 active pioneers + 508 deferred siblings must widen out of Narrow, got {other:?}"
        ),
    }
    assert_eq!(dm.active_mode(), crate::dual_mode::ExecutionMode::Wide);
}

/// Verbatim pre-optimization `plan_owner_local_prefix_hydration` oracle for
/// differential parity testing.
fn legacy_plan_owner_local_prefix_hydration(
    ann: &NarrowJoinAnnouncement,
    world_size: usize,
    peer_cached: &[&BTreeSet<BlockDigest>],
    peer_free: &[usize],
    geometry: TransferGeometry,
    allow_exact_resume: bool,
) -> Option<(CheckpointHydrationPlan, Option<usize>)> {
    let hit_tokens = ann.owner_local_prefix_len;
    let is_exact_full = hit_tokens == ann.prompt_tokens.len();
    if hit_tokens == 0
        || hit_tokens > ann.prompt_tokens.len()
        || (is_exact_full && !allow_exact_resume)
    {
        return None;
    }
    let page_tokens = geometry.page_tokens.max(1);
    let hit_blocks = hit_tokens / page_tokens;
    let needs_tail_page = !hit_tokens.is_multiple_of(page_tokens);
    let src_row = ann.owner_local_snapshot_row;
    if (needs_tail_page || hit_blocks == 0 || is_exact_full) && src_row.is_none() {
        return None;
    }
    if ann.owner_local_prefix_pages.len() < hit_blocks || ann.prompt_blocks.len() < hit_blocks {
        return None;
    }
    let mut cached_page_binds = Vec::new();
    let mut page_copies = Vec::new();
    let mut prefix_reused_pages = 0usize;
    let mut peer_needed = vec![0usize; world_size];
    let mut total_tx = 0u64;
    let mut rx_per_peer = vec![0u64; world_size];
    let mut snapshot_copies = 0usize;

    for dst_rank in 0..world_size {
        if dst_rank == ann.owner_rank {
            continue;
        }
        let peer_set = peer_cached[dst_rank];
        for block_index in 0..hit_blocks {
            let block_digest = ann.prompt_blocks[block_index];
            if peer_set.contains(&block_digest) {
                cached_page_binds.push(PeerCachedPageBind {
                    lane_id: ann.lane_id,
                    dst_rank,
                    block_index,
                    block_digest,
                });
                prefix_reused_pages += 1;
            } else {
                page_copies.push(PeerPageCopy {
                    lane_id: ann.lane_id,
                    src_rank: ann.owner_rank,
                    dst_rank,
                    block_index,
                    src_page_id: ann.owner_local_prefix_pages[block_index],
                    bytes: geometry.page_bytes,
                });
                peer_needed[dst_rank] += 1;
                let pb = geometry.page_bytes as u64;
                total_tx = total_tx.saturating_add(pb);
                rx_per_peer[dst_rank] = rx_per_peer[dst_rank].saturating_add(pb);
            }
        }
        if needs_tail_page {
            peer_needed[dst_rank] += 1;
        }
        if src_row.is_some() {
            snapshot_copies += 1;
            let sb = geometry.state_row_bytes as u64;
            total_tx = total_tx.saturating_add(sb);
            rx_per_peer[dst_rank] = rx_per_peer[dst_rank].saturating_add(sb);
        }
        if peer_needed[dst_rank] > peer_free[dst_rank] {
            return None;
        }
    }

    let max_peer_rx = rx_per_peer.into_iter().max().unwrap_or(0);
    let bottleneck_bytes = max_peer_rx.max(total_tx);
    let estimated_us = geometry.bytes_to_us(bottleneck_bytes);
    Some((
        CheckpointHydrationPlan {
            checkpoint_id: ann.lane_id,
            source_rank: ann.owner_rank,
            hit_blocks,
            hit_tokens,
            prefix_reused_pages,
            cached_page_binds,
            page_copies,
            snapshot_copies,
            total_bytes: total_tx,
            bottleneck_bytes,
            estimated_us,
        },
        src_row,
    ))
}

#[test]
fn dense_slot_bitset_lane_tables_hydration_and_packed_prefill_match_legacy_oracles() {
    // 1. DenseSlotBitset vs BTreeSet across inline (<=512), heap (>512), and
    //    synthetic usize::MAX pigeonhole-bounded limits.
    let mut rng = 0x517c_c1b7_2722_0a95u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    for &(cap, n_used, n_joins) in &[
        (16usize, 8usize, 12usize),
        (64, 40, 30),
        (512, 300, 250),
        (600, 350, 280),
        (usize::MAX, 20, 40),
    ] {
        let mut ref_used = BTreeSet::new();
        let bitset_limit = cap.min(n_used.saturating_add(n_joins));
        let mut fast = DenseSlotBitset::new(bitset_limit);
        for _ in 0..n_used {
            let s = (next() as usize) % cap.min(700);
            ref_used.insert(s);
            fast.mark_used(s);
        }
        for step in 0..n_joins {
            let expected = (0..cap).find(|s| !ref_used.contains(s));
            let got = fast.alloc_lowest_free();
            assert_eq!(got, expected, "cap={cap} step={step}");
            if let Some(s) = expected {
                ref_used.insert(s);
            }
        }
    }

    // 2. LaneIdSet and LaneSlotMap across 0, u64::MAX, inline (<=32), and heap (>32).
    for &count in &[0usize, 1, 16, 32, 33, 128, 512] {
        let mut set = LaneIdSet::with_expected(count);
        let mut map = LaneSlotMap::with_expected(count);
        let mut ref_map = BTreeMap::new();
        for i in 0..count {
            let id = match i {
                0 => 0u64,
                1 => u64::MAX,
                _ => next(),
            };
            let slot = i * 3 + 1;
            set.insert(id);
            map.insert(id, slot);
            ref_map.insert(id, slot);
        }
        for (&id, &slot) in &ref_map {
            assert!(set.contains(id));
            assert_eq!(map.get(id), Some(slot));
        }
        for _ in 0..64 {
            let probe = next();
            assert_eq!(set.contains(probe), ref_map.contains_key(&probe));
            assert_eq!(map.get(probe), ref_map.get(&probe).copied());
        }
    }

    // 3. plan_owner_local_prefix_hydration exact parity across empty/partial/full
    //    peer caches, tail pages, exact-resume, and tight peer headroom.
    let geom = TransferGeometry {
        page_tokens: 128,
        page_bytes: 512 * 1024,
        state_row_bytes: 16 * 1024 * 1024,
        histogram_bytes: 64 * 1024,
        peer_bandwidth_gb_s: 20.0,
    };
    for &world_size in &[2usize, 4, 8, 20] {
        let blocks: Vec<BlockDigest> = (0..48usize)
            .map(|b| {
                let mut d = [0u8; 16];
                d[..8].copy_from_slice(&(b as u64 + 1).to_le_bytes());
                d
            })
            .collect();
        let pages: Vec<u32> = (0..48u32).map(|i| 100 + i).collect();
        for &(hit_tokens, prompt_len, src_row, hit_pct, tight_rank) in &[
            (4096usize, 8192usize, None, 0usize, None),
            (4096, 8192, Some(2), 50, None),
            (4160, 8192, Some(3), 100, None),
            (4096, 4096, Some(1), 25, None),
            (4096, 8192, Some(1), 0, Some(world_size - 1)),
            (4096, 8192, Some(1), 50, Some(1)),
            (64, 128, Some(0), 0, None),
            (64, 128, None, 0, None),
        ] {
            let ann = NarrowJoinAnnouncement {
                lane_id: 77,
                owner_rank: 0,
                owner_local_slot: 0,
                generation: 1,
                prompt_tokens: Arc::new(vec![1u32; prompt_len]),
                prompt_blocks: Arc::from(blocks.as_slice()),
                owner_local_prefix_len: hit_tokens,
                owner_local_snapshot_row: src_row,
                owner_local_prefix_pages: pages.clone(),
                owner_exact_resume: false,
                sampling: ember_core::stage::Sampling::default(),
                budget: 64,
                eos_count: 1,
                penalties_active: false,
                is_mtp: false,
                has_narrow_prefill: true,
                grammar_mask: None,
            };
            let peer_sets: Vec<BTreeSet<BlockDigest>> = (0..world_size)
                .map(|r| {
                    let mut s = BTreeSet::new();
                    if hit_pct > 0 && r > 0 {
                        for (bi, &d) in blocks.iter().enumerate() {
                            if (bi * 100) / blocks.len() < hit_pct {
                                s.insert(d);
                            }
                        }
                    }
                    s
                })
                .collect();
            let peer_refs: Vec<&BTreeSet<BlockDigest>> = peer_sets.iter().collect();
            let mut peer_free = vec![256usize; world_size];
            if let Some(tr) = tight_rank {
                peer_free[tr] = 4;
            }
            for allow_exact in [false, true] {
                let got = plan_owner_local_prefix_hydration(
                    &ann,
                    world_size,
                    &peer_refs,
                    &peer_free,
                    geom,
                    allow_exact,
                );
                let expected = legacy_plan_owner_local_prefix_hydration(
                    &ann,
                    world_size,
                    &peer_refs,
                    &peer_free,
                    geom,
                    allow_exact,
                );
                assert_eq!(
                    got.is_some(),
                    expected.is_some(),
                    "w={world_size} hit={hit_tokens} pct={hit_pct} tight={tight_rank:?}"
                );
                if let (Some((gp, gr)), Some((ep, er))) = (got, expected) {
                    assert_eq!(gr, er);
                    assert_eq!(gp.checkpoint_id, ep.checkpoint_id);
                    assert_eq!(gp.source_rank, ep.source_rank);
                    assert_eq!(gp.hit_blocks, ep.hit_blocks);
                    assert_eq!(gp.hit_tokens, ep.hit_tokens);
                    assert_eq!(gp.prefix_reused_pages, ep.prefix_reused_pages);
                    assert_eq!(gp.cached_page_binds, ep.cached_page_binds);
                    assert_eq!(gp.page_copies, ep.page_copies);
                    assert_eq!(gp.snapshot_copies, ep.snapshot_copies);
                    assert_eq!(gp.total_bytes, ep.total_bytes);
                    assert_eq!(gp.bottleneck_bytes, ep.bottleneck_bytes);
                    assert_eq!(gp.estimated_us, ep.estimated_us);
                }
            }
        }
    }

    // 4. Shared-sampling group assignment parity in select_narrow_packed_prefill
    //    across 128 lanes with mixed None/shared/distinct sampling profiles.
    let menu = NarrowGraphMenu {
        prefill_shared_sampling: true,
        prefill_batches: vec![crate::prefill_batch::BatchGraph {
            name: "narrow-terminal_packed_prefill-b16-w256-p4096".to_string(),
            batch: 16,
            tokens: 4096,
            max_query_tokens: 256,
            encoder_twin: None,
            speculation_enabled: Some(false),
        }],
        ..Default::default()
    };
    let mut owned_lanes = Vec::with_capacity(128);
    for i in 0..128usize {
        let mut l = mk_lane(i as u64 + 1, i % 4, i / 4, 0, true);
        l.narrow_slot = Some(i);
        l.next_narrow_prefill = Some(NarrowPrefillRungInfo {
            graph: "narrow-terminal_prefill256".to_string(),
            prompt_start: 0,
            prompt_end: 256,
            complete: true,
            sample: true,
            is_mtp: false,
            packable: true,
            chain_tail: Vec::new(),
        });
        l.budget = match i % 5 {
            0..=2 => 128,
            3 => 256,
            _ => 512,
        };
        l.sampling = if i % 11 == 0 {
            None
        } else {
            Some(ember_core::stage::Sampling {
                temperature: match i % 3 {
                    0 => 0.0,
                    1 => 0.7,
                    _ => 1.0,
                },
                ..Default::default()
            })
        };
        owned_lanes.push(l);
    }
    let lane_refs: Vec<&DualModeLaneReport> = owned_lanes.iter().collect();
    let got = select_narrow_packed_prefill(&menu, &lane_refs, 1, 7)
        .expect("must select packed prefill cohort");
    // Verify exact settings_group equivalence against O(N^2) reference.
    let mut legacy_groups = Vec::with_capacity(lane_refs.len());
    for pos in 0..lane_refs.len() {
        let lane = lane_refs[pos];
        let mut g = pos as u64;
        if let Some(ref sampling) = lane.sampling {
            for (ep, other) in lane_refs[..pos].iter().enumerate() {
                if let Some(ref os) = other.sampling {
                    if sampling.same_distribution(os) && lane.budget == other.budget {
                        g = ep as u64;
                        break;
                    }
                }
            }
        }
        legacy_groups.push(g);
    }
    let mut fast_reps: Vec<(usize, &ember_core::stage::Sampling, u32)> = Vec::new();
    let mut fast_groups = Vec::with_capacity(lane_refs.len());
    for (pos, &lane) in lane_refs.iter().enumerate() {
        let mut g = pos as u64;
        if let Some(ref sampling) = lane.sampling {
            let mut found = false;
            for &(rp, rs, rb) in &fast_reps {
                if lane.budget == rb && sampling.same_distribution(rs) {
                    g = rp as u64;
                    found = true;
                    break;
                }
            }
            if !found {
                fast_reps.push((pos, sampling, lane.budget));
            }
        }
        fast_groups.push(g);
    }
    assert_eq!(fast_groups, legacy_groups);
    match got {
        DualModeStepDecision::NarrowPackedPrefill { lanes, .. } => {
            assert!(lanes.len() >= 2);
        }
        other => panic!("expected NarrowPackedPrefill, got {other:?}"),
    }
}

#[test]
#[ignore = "A/B microbenchmark: run with --release -- --ignored --nocapture --test-threads=1"]
fn bench_dual_mode_live_hot_paths() {
    use std::hint::black_box;
    use std::time::Instant;

    let geom = TransferGeometry {
        page_tokens: 128,
        page_bytes: 512 * 1024,
        state_row_bytes: 16 * 1024 * 1024,
        histogram_bytes: 64 * 1024,
        peer_bandwidth_gb_s: 20.0,
    };
    let blocks: Vec<BlockDigest> = (0..64usize)
        .map(|b| {
            let mut d = [0u8; 16];
            d[..8].copy_from_slice(&(b as u64 + 1).to_le_bytes());
            d
        })
        .collect();
    let pages: Vec<u32> = (0..64u32).map(|i| 100 + i).collect();
    let ann = NarrowJoinAnnouncement {
        lane_id: 42,
        owner_rank: 0,
        owner_local_slot: 0,
        generation: 1,
        prompt_tokens: Arc::new(vec![1u32; 8192]),
        prompt_blocks: Arc::from(blocks.as_slice()),
        owner_local_prefix_len: 8192,
        owner_local_snapshot_row: Some(1),
        owner_local_prefix_pages: pages,
        owner_exact_resume: false,
        sampling: ember_core::stage::Sampling::default(),
        budget: 64,
        eos_count: 1,
        penalties_active: false,
        is_mtp: false,
        has_narrow_prefill: true,
        grammar_mask: None,
    };
    let empty_sets: Vec<BTreeSet<BlockDigest>> = (0..4).map(|_| BTreeSet::new()).collect();
    let empty_refs: Vec<&BTreeSet<BlockDigest>> = empty_sets.iter().collect();
    let peer_free = [512usize; 4];

    let mut checksum = 0usize;
    let t0 = Instant::now();
    for _ in 0..50_000 {
        let (p, _) = plan_owner_local_prefix_hydration(
            black_box(&ann),
            4,
            black_box(&empty_refs),
            black_box(&peer_free),
            geom,
            true,
        )
        .unwrap();
        checksum = checksum.wrapping_add(p.page_copies.len());
    }
    let hyd_us = t0.elapsed().as_secs_f64() * 1e6 / 50_000.0;

    // Narrow join burst with 64 existing lanes + 64 joining lanes across 4 ranks.
    let policy = DualModePolicy::for_narrow_lanes(4, 256);
    let dm = Arc::new(DualModeWorldState::new(policy));
    let mut lanes_by_rank: [Vec<DualModeLaneReport>; 4] = Default::default();
    for i in 0..64usize {
        let r = i % 4;
        let mut l = mk_lane(dual_mode_lane_id(r, (i + 1) as u64), r, i / 4, 256, false);
        l.narrow_slot = Some(i * 2);
        lanes_by_rank[r].push(l);
    }
    let mut reports = mk_reports(&dm, lanes_by_rank, false);
    for (r, report) in reports.iter_mut().enumerate().take(4) {
        report.slot_capacity = 256;
        report.free_pages = 8192;
        for j in 0..16usize {
            let lid = dual_mode_lane_id(r, (1000 + r * 16 + j) as u64);
            report.new_joins.push(NarrowJoinAnnouncement {
                lane_id: lid,
                owner_rank: r,
                owner_local_slot: 32 + j,
                generation: 1,
                prompt_tokens: Arc::new(vec![7u32; 512]),
                prompt_blocks: Arc::from(&blocks[..4]),
                owner_local_prefix_len: 0,
                owner_local_snapshot_row: None,
                owner_local_prefix_pages: Vec::new(),
                owner_exact_resume: false,
                sampling: ember_core::stage::Sampling::default(),
                budget: 64,
                eos_count: 1,
                penalties_active: false,
                is_mtp: false,
                has_narrow_prefill: true,
                grammar_mask: None,
            });
        }
    }
    let t1 = Instant::now();
    for _ in 0..2_000 {
        if let DualModeStepDecision::NarrowJoin { assignments, .. } =
            decide_dual_mode_step(black_box(&reports))
        {
            checksum =
                checksum.wrapping_add(assignments.iter().map(|a| a.narrow_slot).sum::<usize>());
        }
    }
    let join_us = t1.elapsed().as_secs_f64() * 1e6 / 2_000.0;

    // Shared-sampling packed prefill selection at N=128 lanes.
    let menu = NarrowGraphMenu {
        prefill_shared_sampling: true,
        prefill_batches: vec![crate::prefill_batch::BatchGraph {
            name: "narrow-terminal_packed_prefill-b16-w256-p4096".to_string(),
            batch: 16,
            tokens: 4096,
            max_query_tokens: 256,
            encoder_twin: None,
            speculation_enabled: Some(false),
        }],
        ..Default::default()
    };
    let mut pack_lanes = Vec::with_capacity(128);
    for i in 0..128usize {
        let mut l = mk_lane(i as u64 + 1, i % 4, i / 4, 0, true);
        l.narrow_slot = Some(i);
        l.next_narrow_prefill = Some(NarrowPrefillRungInfo {
            graph: "narrow-terminal_prefill256".to_string(),
            prompt_start: 0,
            prompt_end: 256,
            complete: true,
            sample: true,
            is_mtp: false,
            packable: true,
            chain_tail: Vec::new(),
        });
        l.budget = 128;
        l.sampling = Some(ember_core::stage::Sampling::default());
        pack_lanes.push(l);
    }
    let pack_refs: Vec<&DualModeLaneReport> = pack_lanes.iter().collect();
    let t2 = Instant::now();
    for _ in 0..2_000 {
        if let Some(DualModeStepDecision::NarrowPackedPrefill { lanes, .. }) =
            select_narrow_packed_prefill(black_box(&menu), black_box(&pack_refs), 1, 7)
        {
            checksum = checksum.wrapping_add(lanes.len());
        }
    }
    let pack_us = t2.elapsed().as_secs_f64() * 1e6 / 2_000.0;

    println!(
        "BENCH dual_mode_live hyd_8k_cold={hyd_us:.3}us join64_c128={join_us:.3}us pack_shared128={pack_us:.3}us chk={checksum}"
    );
}

fn mk_cold_join(
    owner_rank: usize,
    uid: u64,
    prompt: Vec<u32>,
    owner_local_prefix_len: usize,
    page_tokens: usize,
) -> NarrowJoinAnnouncement {
    let blocks: Vec<BlockDigest> = prompt
        .chunks_exact(page_tokens)
        .enumerate()
        .map(|(idx, chunk)| {
            let mut d = [0u8; 16];
            let h = hash_uncached_tail(chunk, 0);
            d[..8].copy_from_slice(&h.to_le_bytes());
            d[8..].copy_from_slice(&(idx as u64).to_le_bytes());
            d
        })
        .collect();
    NarrowJoinAnnouncement {
        lane_id: dual_mode_lane_id(owner_rank, uid),
        owner_rank,
        owner_local_slot: 0,
        generation: 1,
        prompt_tokens: Arc::new(prompt),
        prompt_blocks: Arc::from(blocks.into_boxed_slice()),
        owner_local_prefix_len,
        owner_local_snapshot_row: (owner_local_prefix_len > 0).then_some(0),
        owner_local_prefix_pages: (0..(owner_local_prefix_len / page_tokens))
            .map(|p| p as u32)
            .collect(),
        owner_exact_resume: false,
        sampling: ember_core::stage::Sampling::default(),
        budget: 64,
        eos_count: 1,
        penalties_active: false,
        is_mtp: true,
        has_narrow_prefill: true,
        grammar_mask: None,
    }
}

#[test]
fn narrow_escalates_heavy_distinct_cold_joins_and_preserves_c1_stampede_and_warm() {
    let page_tokens = crate::dual_mode::DEFAULT_PAGE_TOKENS;
    let policy = DualModePolicy::for_narrow_lanes(4, 16);

    // 1. C1 long cold prompt (64k on rank 0) -> stays Narrow (NarrowJoin).
    let dm_c1 = Arc::new(DualModeWorldState::new(policy));
    let mut c1_reports = mk_reports(&dm_c1, [vec![], vec![], vec![], vec![]], false);
    for r in &mut c1_reports {
        r.prefill_chunk_tokens = 4_096;
    }
    c1_reports[0]
        .new_joins
        .push(mk_cold_join(0, 1, (0..65_536u32).collect(), 0, page_tokens));
    assert!(
        matches!(
            decide_dual_mode_step(&c1_reports),
            DualModeStepDecision::NarrowJoin { .. }
        ),
        "C1 long cold prompt must stay Narrow"
    );
    assert_eq!(dm_c1.active_mode(), ExecutionMode::Narrow);

    // 2. Identical 32k cold stampede across all 4 ranks -> deduplicates -> stays Narrow.
    let dm_stampede = Arc::new(DualModeWorldState::new(policy));
    let mut stampede_reports = mk_reports(&dm_stampede, [vec![], vec![], vec![], vec![]], false);
    let shared_prompt: Vec<u32> = (0..32_768u32).collect();
    for (rank, r) in stampede_reports.iter_mut().enumerate() {
        r.prefill_chunk_tokens = 4_096;
        r.new_joins.push(mk_cold_join(
            rank,
            rank as u64 + 10,
            shared_prompt.clone(),
            0,
            page_tokens,
        ));
    }
    assert!(
        matches!(
            decide_dual_mode_step(&stampede_reports),
            DualModeStepDecision::NarrowJoin { .. }
        ),
        "identical cold stampede must deduplicate and stay Narrow"
    );
    assert_eq!(dm_stampede.active_mode(), ExecutionMode::Narrow);

    // 3. Four distinct 16k cold prompts sharing a 1,280-token system preamble
    //    (parallelizable = 3 * 16,384 = 49,152 >= 2 * 4 * 4,096 = 32,768)
    //    -> immediately widens with HeavyColdPrefillBurst BEFORE NarrowJoin!
    let dm_burst = Arc::new(DualModeWorldState::new(policy));
    let mut burst_reports = mk_reports(&dm_burst, [vec![], vec![], vec![], vec![]], false);
    let preamble: Vec<u32> = (0..1_280u32).collect();
    for (rank, r) in burst_reports.iter_mut().enumerate() {
        r.prefill_chunk_tokens = 4_096;
        let mut prompt = preamble.clone();
        prompt.extend((0..15_104u32).map(|i| 100_000 + (rank as u32) * 50_000 + i));
        r.new_joins
            .push(mk_cold_join(rank, rank as u64 + 20, prompt, 0, page_tokens));
    }
    match decide_dual_mode_step(&burst_reports) {
        DualModeStepDecision::WidenImmediate { reason, .. } => {
            assert_eq!(reason, TransitionReason::HeavyColdPrefillBurst);
        }
        other => panic!("expected WidenImmediate(HeavyColdPrefillBurst), got {other:?}"),
    }
    assert_eq!(dm_burst.active_mode(), ExecutionMode::Wide);
    let snap = dm_burst.health_snapshot();
    assert_eq!(snap.stats.widen_cold_prefill, 1);
    assert_eq!(
        snap.stats.last_widen_reason,
        Some(TransitionReason::HeavyColdPrefillBurst)
    );
    assert_eq!(
        snap.to_json()["transitions"]["widen_by_reason"]["heavy_cold_prefill_burst"],
        1
    );

    // 4. Four distinct 32k prompts that are WARM locally (31,488 cached,
    //    only 1,280 uncached each -> parallelizable = 3,840 << 32,768) -> Narrow.
    let dm_warm = Arc::new(DualModeWorldState::new(policy));
    let mut warm_reports = mk_reports(&dm_warm, [vec![], vec![], vec![], vec![]], false);
    for (rank, r) in warm_reports.iter_mut().enumerate() {
        r.prefill_chunk_tokens = 4_096;
        let prompt: Vec<u32> = (0..32_768u32)
            .map(|i| 200_000 + (rank as u32) * 50_000 + i)
            .collect();
        r.new_joins.push(mk_cold_join(
            rank,
            rank as u64 + 30,
            prompt,
            31_488,
            page_tokens,
        ));
    }
    assert!(
        matches!(
            decide_dual_mode_step(&warm_reports),
            DualModeStepDecision::NarrowJoin { .. }
        ),
        "warm multi-turn delta burst must stay Narrow"
    );
    assert_eq!(dm_warm.active_mode(), ExecutionMode::Narrow);

    // 5. Cross-rank parked warm hits: 4 distinct 32k prompts arrive with
    //    owner_local_prefix_len == 0, but each matches a 31,488-token
    //    checkpoint parked on `(rank + 1) % 4` -> post-hydration uncached
    //    is 1,280/rank (parallelizable = 3,840 << 32,768) -> stays Narrow!
    let dm_parked = Arc::new(DualModeWorldState::new(policy));
    let mut parked_reports = mk_reports(&dm_parked, [vec![], vec![], vec![], vec![]], false);
    for (rank, rep) in parked_reports.iter_mut().enumerate() {
        let prompt: Vec<u32> = (0..32_768u32)
            .map(|i| 300_000 + (rank as u32) * 50_000 + i)
            .collect();
        let join = mk_cold_join(rank, rank as u64 + 40, prompt, 0, page_tokens);
        let parked_rank = (rank + 1) % 4;
        let cached_blocks = 31_488 / page_tokens;
        let _ = dm_parked.register_parked_checkpoint(
            parked_rank,
            31_488,
            join.prompt_blocks[..cached_blocks].to_vec(),
            Vec::new(),
            (0..cached_blocks as u32).collect(),
            Some(rank),
        );
        rep.prefill_chunk_tokens = 4_096;
        rep.new_joins.push(join);
    }
    assert!(
        matches!(
            decide_dual_mode_step(&parked_reports),
            DualModeStepDecision::NarrowJoin { .. }
        ),
        "cross-rank parked warm hits must subtract hydrated prefix and stay Narrow"
    );
    assert_eq!(dm_parked.active_mode(), ExecutionMode::Narrow);
}

#[test]
fn narrow_escalates_midflight_enrolled_plus_joins_and_wide_holds_until_prefill_drains() {
    let mut policy = DualModePolicy::for_narrow_lanes(4, 16);
    policy.enter_dwell_rounds = 1;
    let dm = Arc::new(DualModeWorldState::new(policy));

    // 0. Already-enrolled multi-owner heavy prefill lanes (total_joins == 0)
    //    widen before launching serial NarrowPrefill.
    let dm_enrolled = Arc::new(DualModeWorldState::new(policy));
    let enrolled_lanes: [Vec<DualModeLaneReport>; 4] = std::array::from_fn(|r| {
        let mut l = mk_lane(dual_mode_lane_id(r, 90 + r as u64), r, 0, 128, true);
        l.narrow_slot = Some(r);
        vec![l]
    });
    let mut enrolled_reports = mk_reports(&dm_enrolled, enrolled_lanes, false);
    for (r, rep) in enrolled_reports.iter_mut().enumerate() {
        rep.prefill_chunk_tokens = 4_096;
        rep.owned_prefill_work.push(OwnedPrefillWork {
            uncached_tail_hash: 0x7000 + r as u64,
            uncached_tokens: 16_384,
        });
    }
    match decide_dual_mode_step(&enrolled_reports) {
        DualModeStepDecision::WidenImmediate { reason, .. } => {
            assert_eq!(reason, TransitionReason::HeavyColdPrefillBurst);
        }
        other => panic!("expected enrolled prefill HeavyColdPrefillBurst widen, got {other:?}"),
    }

    // 1. Mid-flight escalation: rank 0 already has an enrolled prefill lane
    //    with 24k remaining; ranks 1..3 join with distinct 16k cold prompts
    //    -> parallelizable = 48k >= 32,768 -> WidenImmediate(HeavyColdPrefillBurst).
    let mut r0_lane = mk_lane(dual_mode_lane_id(0, 1), 0, 0, 4_096, true);
    r0_lane.narrow_slot = Some(0);
    let mut reports = mk_reports(&dm, [vec![r0_lane], vec![], vec![], vec![]], false);
    reports[0].prefill_chunk_tokens = 4_096;
    reports[0].owned_prefill_work.push(OwnedPrefillWork {
        uncached_tail_hash: 0xaaaa,
        uncached_tokens: 24_576,
    });
    for (rank, rep) in reports.iter_mut().enumerate().skip(1) {
        rep.prefill_chunk_tokens = 4_096;
        let prompt: Vec<u32> = (0..16_384u32)
            .map(|i| 400_000 + (rank as u32) * 50_000 + i)
            .collect();
        rep.new_joins.push(mk_cold_join(
            rank,
            rank as u64 + 50,
            prompt,
            0,
            crate::dual_mode::DEFAULT_PAGE_TOKENS,
        ));
    }
    match decide_dual_mode_step(&reports) {
        DualModeStepDecision::WidenImmediate { reason, .. } => {
            assert_eq!(reason, TransitionReason::HeavyColdPrefillBurst);
        }
        other => panic!("expected mid-flight HeavyColdPrefillBurst widen, got {other:?}"),
    }
    assert_eq!(dm.active_mode(), ExecutionMode::Wide);

    // 2. While still prefilling in Wide (`observed_lanes = 4 <= enter_max_lanes`),
    //    heavy cold prefill suppresses Wide -> Narrow dwell / mirror start.
    let wide_prefill_lanes: [Vec<DualModeLaneReport>; 4] = std::array::from_fn(|r| {
        vec![mk_lane(
            dual_mode_lane_id(r, 100 + r as u64),
            r,
            0,
            4_096,
            true,
        )]
    });
    let mut wide_reports = mk_reports(&dm, wide_prefill_lanes, false);
    for (r, rep) in wide_reports.iter_mut().enumerate() {
        rep.prefill_chunk_tokens = 4_096;
        rep.owned_prefill_work.push(OwnedPrefillWork {
            uncached_tail_hash: 0x1000 + r as u64,
            uncached_tokens: 16_384,
        });
    }
    for _ in 0..3 {
        assert!(
            matches!(
                decide_dual_mode_step(&wide_reports),
                DualModeStepDecision::RunWideStep { .. }
            ),
            "Wide must stay in Wide while heavy distinct cold prefill is active"
        );
        assert!(!dm.mirror_in_flight());
    }

    // 3. Once cold prefill finishes (lanes become decode-ready, no prefill work),
    //    Wide immediately begins narrowing back to Narrow TP4.
    let wide_decode_lanes: [Vec<DualModeLaneReport>; 4] = std::array::from_fn(|r| {
        let mut l = mk_lane(dual_mode_lane_id(r, 100 + r as u64), r, 0, 16_384, false);
        l.is_spec_ready = true;
        vec![l]
    });
    let mut decode_reports = mk_reports(&dm, wide_decode_lanes, false);
    for rep in &mut decode_reports {
        rep.prefill_chunk_tokens = 4_096;
    }
    assert!(
        matches!(
            decide_dual_mode_step(&decode_reports),
            DualModeStepDecision::BeginPhase1Mirror { .. }
        ),
        "once cold prefill completes, Wide must smoothly initiate Narrow return"
    );

    // 4. If a fresh heavy distinct cold burst hits mid-mirror in Wide,
    //    Phase-1 mirror aborts cleanly with HeavyColdPrefillBurst.
    for (r, rep) in decode_reports.iter_mut().enumerate() {
        rep.owned_prefill_work.push(OwnedPrefillWork {
            uncached_tail_hash: 0x2000 + r as u64,
            uncached_tokens: 16_384,
        });
    }
    match decide_dual_mode_step(&decode_reports) {
        DualModeStepDecision::AbortPhase1Mirror { reason, .. } => {
            assert_eq!(reason, TransitionReason::HeavyColdPrefillBurst);
        }
        other => panic!("expected AbortPhase1Mirror(HeavyColdPrefillBurst), got {other:?}"),
    }
    assert!(!dm.mirror_in_flight());
}

#[test]
fn four_rank_narrow_sa_exchange_and_verify_agreement_converge_identically() {
    let sync = Arc::new(DualModeCohortSync::new(4, Duration::from_secs(5), None));
    let mut handles = Vec::new();
    for rank in 0..4usize {
        let sync = Arc::clone(&sync);
        handles.push(std::thread::spawn(move || {
            let owned = match rank {
                0 => vec![crate::mtp_serve::sa_tail::NarrowSaOwnedRow {
                    row_idx: 0,
                    slot: 0,
                    generation: 1,
                    legal_phase2_ceiling: 16,
                    sa_hazard: 0.9,
                    sa_diverged_hazard: 0.31,
                    sa_agree_len: ember_core::SUFFIX_AGREE_SINGLE,
                    sa_tokens: vec![10, 11, 12, 13],
                }],
                2 => vec![crate::mtp_serve::sa_tail::NarrowSaOwnedRow {
                    row_idx: 1,
                    slot: 1,
                    generation: 2,
                    legal_phase2_ceiling: 14,
                    sa_hazard: 0.85,
                    sa_diverged_hazard: 0.31,
                    sa_agree_len: ember_core::SUFFIX_AGREE_SINGLE,
                    sa_tokens: vec![20, 21, 22],
                }],
                _ => Vec::new(),
            };
            let agreed = sync
                .agree_narrow_sa_midpoint(rank, 2, 5, 10, owned, |batch| {
                    assert_eq!(rank, 0);
                    assert_eq!(batch.rows.len(), 2);
                    Ok((32, vec![4, 3], vec![10, 9]))
                })
                .unwrap();
            assert_eq!(agreed.batch.rows.len(), 2);
            assert_eq!(
                agreed.batch.rows[0].as_ref().unwrap().sa_tokens,
                vec![10, 11, 12, 13]
            );
            assert_eq!(
                agreed.batch.rows[1].as_ref().unwrap().sa_tokens,
                vec![20, 21, 22]
            );
            assert_eq!(agreed.packed, 32);
            assert_eq!(agreed.sa_lens, vec![4, 3]);
            assert_eq!(agreed.prefix_limits, vec![10, 9]);
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn narrow_sa_split_decision_clamps_phase1_desired_to_proposal_width_while_selecting_sa_verifier() {
    // Reproduces Narrow SA package (`D=5, E=10, W_prop=6,
    // W_verify=16`) where `VerificationPolicy` sets `spec_ceiling = 16`.
    // Phase-1 `desired_tokens` MUST clamp to `proposal_width` (6) so
    // `narrow-packed-proposal{B}x6-drafts5` (`paged_batch.py:426`) never
    // rejects rows and Narrow SA triggers, while `select_split` still picks
    // the `tokens16` fallback verifier for `C=1`.
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        4, 32,
    )));
    let sa_menu = Arc::new(NarrowGraphMenu {
        split_pairs: vec![
            NarrowSplitMenuEntry {
                batch: 1,
                proposal_width: 6,
                width: 16,
                drafts: 5,
                packed: 6,
                proposal_graph: "narrow-packed-proposal1x6-drafts5".to_string(),
                verify_graph: "narrow-packed-verify1x16-drafts5-tokens6".to_string(),
            },
            NarrowSplitMenuEntry {
                batch: 1,
                proposal_width: 6,
                width: 16,
                drafts: 5,
                packed: 16,
                proposal_graph: "narrow-packed-proposal1x6-drafts5".to_string(),
                verify_graph: "narrow-packed-verify1x16-drafts5-tokens16".to_string(),
            },
        ],
        ..Default::default()
    });
    let mut l0 = mk_lane(dual_mode_lane_id(0, 1), 0, 0, 128, true);
    l0.narrow_slot = Some(0);
    l0.is_spec_ready = true;
    l0.spec_ceiling = 16;
    let lanes_by_rank: [Vec<DualModeLaneReport>; 4] = [vec![l0], vec![], vec![], vec![]];
    let mut reports = mk_reports(&dm, lanes_by_rank, false);
    for rep in &mut reports {
        rep.narrow_menu = Arc::clone(&sa_menu);
    }
    match decide_dual_mode_step(&reports) {
        DualModeStepDecision::NarrowSpeculative {
            proposal_graph,
            verify_graph,
            cohort,
            total_rows,
            ..
        } => {
            assert_eq!(
                proposal_graph.as_deref(),
                Some("narrow-packed-proposal1x6-drafts5")
            );
            assert_eq!(verify_graph, "narrow-packed-verify1x16-drafts5-tokens16");
            assert_eq!(cohort.len(), 1);
            assert_eq!(cohort[0].desired_tokens, 6);
            assert_eq!(total_rows, 6);
        }
        other => panic!("expected NarrowSpeculative with SA verifier, got {other:?}"),
    }
}
