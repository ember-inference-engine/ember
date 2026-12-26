use super::*;
use crate::dual_mode::live::Phase2SyncReport;
use crate::dual_mode::runtime::DualModeWorldState;
use crate::dual_mode::DualModePolicy;
use crate::mtp_serve::NamedSpecGraph;
use ember_core::completion::RecordHeader;
use ember_core::mtp::{EosPolicy, Lane, Limits, Record, SpecGraph};

#[test]
fn narrow_restage_keeps_the_admission_chunk_clamped_by_narrow_capacity() {
    // A continuous join is capped by --admission-prefill-chunk ...
    assert_eq!(
        narrow_prefill_chunk(Some(8192), 2048, 8192, 2048),
        Some(2048)
    );
    // ... and an operator that raises the join cap gets it back.
    assert_eq!(
        narrow_prefill_chunk(Some(8192), 4096, 8192, 4096),
        Some(4096)
    );
    // The initial wave was staged by the boot chunk; keep its wider rung.
    assert_eq!(
        narrow_prefill_chunk(Some(8192), 2048, 8192, 8192),
        Some(8192)
    );
    // A window only the boot chunk can produce is still the initial wave.
    assert_eq!(
        narrow_prefill_chunk(Some(8192), 2048, 8192, 3072),
        Some(8192)
    );
    // The package's widest serial narrow rung always wins over either cap.
    assert_eq!(
        narrow_prefill_chunk(Some(1024), 2048, 8192, 2048),
        Some(1024)
    );
    assert_eq!(narrow_prefill_chunk(Some(512), 2048, 8192, 8192), Some(512));
    // A package with no serial narrow prefill keeps the uncapped ladder.
    assert_eq!(narrow_prefill_chunk(None, 2048, 8192, 2048), None);
    // Defensive: a zero chunk is never staged as a zero-token cap.
    assert_eq!(narrow_prefill_chunk(Some(8192), 0, 0, 0), Some(1));
}

#[test]
fn narrow_restage_cap_reads_the_narrow_rungs_and_the_staged_window() {
    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    let mut s = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig {
            page_tokens: 16,
            ..Default::default()
        },
        0,
        &world,
    );
    s.page_tokens = 16;
    s.admission_prefill_chunk = 2048;
    s.prefill_chunk = 8192;
    assert_eq!(s.narrow_prefill_cap(2048), None);

    for cap in [128u64, 256, 512, 1024, 2048, 4096, 8192] {
        s.contracts.model.graphs.push(ember_core::GraphContract {
            name: format!("narrow-prefill{cap}"),
            kind: 4,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: Vec::new(),
        });
    }
    assert_eq!(s.narrow_prefill_cap(2048), Some(2048));
    assert_eq!(s.narrow_prefill_cap(8192), Some(8192));

    // A package whose narrow rungs stop at 4,096 caps both cases there.
    s.contracts
        .model
        .graphs
        .retain(|g| g.name != "narrow-prefill8192");
    assert_eq!(s.narrow_prefill_cap(2048), Some(2048));
    assert_eq!(s.narrow_prefill_cap(8192), Some(4096));
}

#[test]
fn rebase_sidecar_after_restore_commits_post_restore_round_and_adjusts_min_tokens() {
    let verify_named = NamedSpecGraph {
        name: "narrow-packed-verify1x8-drafts7-tokens8".to_string(),
        graph: SpecGraph {
            batch: 1,
            width: 8,
            drafts: 7,
            packed: 8,
        },
        draft_bindings: false,
        state_rows_per_request: 1,
        draft_cursor_lag: Some(0),
        device_prefix: true,
    };
    let mut limits = Limits {
        max_new_tokens: 64,
        context_tokens: 4096,
        eos_ids: vec![1],
        eos: EosPolicy::new(false, 20),
        lag_tokens: Some(0),
        vocab: 129_280,
    };
    verify_named.apply_commit_lag(&mut limits);
    let lane = Lane::from_planning_state(
        77,
        300,
        312,
        12,
        12,
        Some(42),
        None,
        false,
        Vec::new(),
        Some(10),
    );
    let mut sidecar = crate::mtp_serve::ServingLane {
        lane,
        limits,
        host_stop: false,
        host_stopped: false,
        skipped: 0,
        force_width_one: false,
        ledger_committed: false,
        acceptance: Default::default(),
        forecast: Default::default(),
        survival: Default::default(),
    };

    // Relocated owner ran `restore*` at consumed=312 with remaining_budget=52 and a
    // strictly bumped generation 78 (> 77), resetting device `generated` to 0 while
    // keeping prior billed usage = 12.
    rebase_sidecar_after_restore(&mut sidecar, 52, 78);
    assert_eq!(sidecar.lane.generation, 78);
    assert_eq!(sidecar.lane.generated, 0);
    assert_eq!(sidecar.lane.usage, 12);
    assert_eq!(sidecar.limits.max_new_tokens, 52);
    assert_eq!(sidecar.limits.eos.min_tokens, 8);
    assert_eq!(ember_core::mtp::device_eos_count(&sidecar.limits), 0);

    let record = Record {
        generation: 78,
        sequence: 25,
        consumed: 316,
        generated: 4,
        sampled: 99,
        status: 1,
        error: 0,
        width: 8,
        offered: 7,
        accepted: 3,
        emitted: 4,
        copy_mask: 0,
        draft_cursor: 316,
        tokens: ember_core::mtp::padded_tokens(8, &[42, 55, 66, 99]),
    };
    let outcome = sidecar
        .commit_plain_typed(&verify_named.graph, 8, &record, 99)
        .expect("rebased relocated owner sidecar must commit without GeneratedDelta");
    assert_eq!(outcome.publish.published, vec![42, 55, 66, 99]);
    assert_eq!(sidecar.lane.generated, 4);
    assert_eq!(sidecar.lane.usage, 16);
    assert_eq!(sidecar.lane.consumed, 316);
}

#[test]
fn restore_header_fast_device_refusal_matches_only_landed_status3() {
    let base_header = RecordHeader {
        generation: 301,
        sequence: 42,
        consumed: 310,
        generated: 0,
        sampled: -1,
        status: 3,
        error: 72,
        reserved: 0,
    };
    let landed_refusal = Ok(base_header);
    assert_eq!(
        restore_header_fast_device_refusal(&landed_refusal, 301, 42),
        Some((3, 72))
    );
    // Stale generation or sequence from an earlier launch must NOT fast-fail.
    assert_eq!(
        restore_header_fast_device_refusal(&landed_refusal, 301, 43),
        None
    );
    assert_eq!(
        restore_header_fast_device_refusal(&landed_refusal, 302, 42),
        None
    );
    // Healthy status 2 is not a refusal.
    let healthy = Ok(RecordHeader {
        status: 2,
        error: 0,
        ..base_header
    });
    assert_eq!(restore_header_fast_device_refusal(&healthy, 301, 42), None);
    // Decode error is not a fast device refusal (must still settle).
    let err = Err(anyhow::anyhow!("zeroed header"));
    assert_eq!(restore_header_fast_device_refusal(&err, 301, 42), None);
}

#[test]
fn transfer_snapshot_row_allocator_skips_live_reserved_and_aliased_pages_and_releases() {
    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    let mut serving = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig::default(),
        0,
        &world,
    );
    serving.max_batch = 64;
    serving.state_block_rows = 1;
    serving.slot_lo = 65;
    serving.slot_hi = 68;
    serving.snapshot_row_lo = 65;
    // Row 65 aliases KV pages 98000..98100; row 66 aliases 97900..98000;
    // row 67 aliases 97800..97900; row 68 aliases 97700..97800.
    serving.snapshot_pages = vec![
        98_000..98_100,
        97_900..98_000,
        97_800..97_900,
        97_700..97_800,
    ];
    // Pre-reserve row 65; protect KV page 97950 (collides with row 66's alias!).
    serving.reserved_snapshots.insert(65);
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        4, 24,
    )));
    let mut epoch = DualModeEpochState::new(dm, NarrowGraphMenu::default());

    let row = serving
        .alloc_dual_mode_transfer_snapshot_row(&[], &mut epoch, &[97_950], Some(577))
        .expect("must skip reserved row 65 and aliased row 66, picking row 67");
    assert_eq!(row, 67);
    assert!(serving.reserved_snapshots.contains(&67));

    let row2 = serving
        .alloc_dual_mode_transfer_snapshot_row(&[], &mut epoch, &[97_950], Some(577))
        .expect("second allocation picks row 68");
    assert_eq!(row2, 68);
    assert!(serving.reserved_snapshots.contains(&68));

    // Exhaustion fails closed.
    let err = serving
        .alloc_dual_mode_transfer_snapshot_row(&[], &mut epoch, &[97_950], Some(577))
        .expect_err("no remaining alias-safe free row must fail closed");
    assert!(format!("{err:#}").contains("no conflict-free transfer snapshot row"));

    // Release returns ONLY our temporary rows, leaving pre-existing row 65 reserved.
    serving.release_dual_mode_transfer_snapshot_rows(&[row, row2]);
    assert!(serving.reserved_snapshots.contains(&65));
    assert!(!serving.reserved_snapshots.contains(&67));
    assert!(!serving.reserved_snapshots.contains(&68));
}

#[test]
fn phase2_sync_exchanges_snapshot_rows_and_max_submission_across_four_ranks() {
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        4, 24,
    )));
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4usize)
            .map(|r| {
                let dm = Arc::clone(&dm);
                scope.spawn(move || {
                    let report =
                        Phase2SyncReport::new(vec![(100 + r as u64, 65 + r)], 10 + (r as i64) * 3);
                    dm.exchange_phase2_sync(r, report).expect("phase2 sync")
                })
            })
            .collect();
        for h in handles {
            let batch = h.join().expect("rank joined");
            assert_eq!(batch.max_submission, 19);
            assert_eq!(batch.snapshot_rows.len(), 4);
            for r in 0..4usize {
                assert_eq!(batch.snapshot_rows.get(&(100 + r as u64)), Some(&(65 + r)));
            }
        }
    });
}

#[test]
fn commit_rank_phase2_restores_in_place_owner_and_rebases_sidecar_for_philox_alignment() {
    let world = crate::rank_group::RankWorld::new(vec![0, 1]).expect("2-rank world");
    let contract = ember_core::ParallelismContract::dp_ep(
        2,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpExpertLayout::Interleaved,
        false,
    )
    .expect("DP2-EP2 contract")
    .with_dp_ep_narrow_lanes(8)
    .expect("narrow lanes");
    world
        .install_parallelism(contract)
        .expect("install DP-EP parallelism");
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 8,
    )));

    // Single lane owned by rank 0 at slot 0: stays IN PLACE (`narrow_slot == owner_slot == 0`)!
    let lane_gen = 42i64;
    let lane_uid = 42u64;
    let lane_id = dual_mode_lane_id(0, lane_uid);
    let restored_gen = dm.alloc_slot_epoch(0, lane_gen);
    assert!(
        restored_gen > lane_gen,
        "in-place restore epoch must strictly advance Generation[0]"
    );
    let snap = crate::dual_mode::WideLaneSnapshot {
        lane_id,
        owner_rank: 0,
        owner_slot: 0,
        consumed_tokens: 28,
        pending_token: Some(99),
        penalties_active: false,
        block_digests: vec![[0xaa; 16]],
        page_ids: vec![1, 2],
    };
    let geom = crate::dual_mode::TransferGeometry {
        page_tokens: 16,
        ..Default::default()
    };
    let empty_cache = vec![BTreeSet::new(); 2];
    let plan = crate::dual_mode::plan_wide_to_narrow(&[snap], 2, &empty_cache, &[64; 2], 8, geom)
        .expect("plan");
    // Verify rank 0 stays in place (`local_slot_moves` empty) AND is still in `phase2_sampler_restores`.
    assert!(plan.local_slot_moves.is_empty());
    assert_eq!(plan.phase2_sampler_restores.len(), 2);
    assert!(plan
        .phase2_sampler_restores
        .iter()
        .any(|sr| sr.rank == 0 && sr.lane_id == lane_id && !sr.relocated_owner));
    assert!(plan
        .phase2_sampler_restores
        .iter()
        .any(|sr| sr.rank == 1 && sr.lane_id == lane_id && !sr.relocated_owner));

    let live_commit = LiveCommitLane {
        lane_id,
        owner_rank: 0,
        owner_slot: 0,
        consumed_tokens: 28,
        pending_token: Some(99),
        penalties_active: false,
        block_digests: Arc::from([[0xaa; 16]]),
        page_ids: vec![1, 2],
    };
    let meta = NarrowSamplerMeta {
        lane_id,
        generation: restored_gen,
        sampling: ember_core::stage::Sampling::default(),
        budget: 52,
        eos_count: 0,
        grammar_mask: None,
    };

    let make_serving = |rank: usize, world: &Arc<crate::rank_group::RankWorld>| {
        let mut s = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig::default(),
            rank,
            world,
        );
        s.generation = 1;
        s.max_batch = 8;
        s.state_block_rows = 1;
        s.slot_lo = 9;
        s.slot_hi = 16;
        s.snapshot_row_lo = 9;
        s.page_tokens = 16;
        for (name, kind) in [
            ("snapshot1", crate::contract_stage::kind::SNAPSHOT),
            ("restore1", crate::contract_stage::kind::RESTORE),
        ] {
            s.contracts.model.graphs.push(ember_core::GraphContract {
                name: name.to_string(),
                kind,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                pending_token: None,
                inputs: Vec::new(),
            });
        }
        s
    };

    let (sub0, seed0, rebased_stats, sub1, seed1, mirror_gen1, slot_gen1) =
        std::thread::scope(|scope| {
            let h0 = scope.spawn(|| {
                let mut s0 = make_serving(0, &world);
                let mut limits = Limits {
                    max_new_tokens: 64,
                    context_tokens: 4096,
                    eos_ids: vec![1],
                    eos: EosPolicy::new(false, 20),
                    lag_tokens: Some(0),
                    vocab: 129_280,
                };
                let verify_named = NamedSpecGraph {
                    name: "narrow-packed-verify1x8-drafts7-tokens8".to_string(),
                    graph: SpecGraph {
                        batch: 1,
                        width: 8,
                        drafts: 7,
                        packed: 8,
                    },
                    draft_bindings: false,
                    state_rows_per_request: 1,
                    draft_cursor_lag: Some(0),
                    device_prefix: true,
                };
                verify_named.apply_commit_lag(&mut limits);
                let mtp_lane = Lane::from_planning_state(
                    lane_gen,
                    16,
                    28,
                    12,
                    12,
                    Some(99),
                    None,
                    false,
                    Vec::new(),
                    Some(10),
                );
                let sidecar = crate::mtp_serve::ServingLane {
                    lane: mtp_lane,
                    limits,
                    host_stop: false,
                    host_stopped: false,
                    skipped: 0,
                    force_width_one: false,
                    ledger_committed: false,
                    acceptance: Default::default(),
                    forecast: Default::default(),
                    survival: Default::default(),
                };
                let (conn, _client) = crate::serve::tests::deferred_pair();
                let mut live0 = crate::serve::tests::test_live(conn);
                live0.lane_uid = lane_uid;
                live0.slot = 0;
                live0.state_slot = s0.live_state_slot(0);
                live0.resume.generation = lane_gen;
                live0.ids = Arc::new((0..16u32).collect());
                live0.budget = 64;
                live0.pages = vec![1, 2];
                live0.generated = 12;
                live0.pending = 99;
                live0.mtp = Some(sidecar);

                let mut e0 = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
                let mut lives0 = vec![live0];
                s0.commit_rank_phase2(
                    &mut e0,
                    None,
                    &plan,
                    std::slice::from_ref(&live_commit),
                    std::slice::from_ref(&meta),
                    &mut lives0,
                )
                .expect("rank 0 phase2");
                let rebased = lives0[0].mtp.as_ref().expect("owner sidecar");
                (
                    s0.submission,
                    e0.pending_seed_by_lane.get(&lane_id).copied(),
                    (
                        lives0[0].resume.generation,
                        rebased.lane.generation,
                        s0.generations.get(&0).copied(),
                        rebased.lane.generated,
                        rebased.lane.usage,
                        rebased.limits.max_new_tokens,
                        rebased.limits.eos.min_tokens,
                    ),
                )
            });
            let h1 = scope.spawn(|| {
                let mut s1 = make_serving(1, &world);
                let mut e1 = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
                let mut lives1: Vec<Live> = Vec::new();
                s1.commit_rank_phase2(
                    &mut e1,
                    None,
                    &plan,
                    std::slice::from_ref(&live_commit),
                    std::slice::from_ref(&meta),
                    &mut lives1,
                )
                .expect("rank 1 phase2");
                (
                    s1.submission,
                    e1.pending_seed_by_lane.get(&lane_id).copied(),
                    e1.mirrors.get(&lane_id).map(|m| m.generation),
                    s1.generations.get(&0).copied(),
                )
            });
            let (sub0, seed0, stats) = h0.join().expect("rank 0 thread");
            let (sub1, seed1, mirror_gen1, slot_gen1) = h1.join().expect("rank 1 thread");
            (sub0, seed0, stats, sub1, seed1, mirror_gen1, slot_gen1)
        });

    // Both ranks synced their submission sequence cleanly, seeded `request_pending_token`,
    // bumped `Generation[0]` to `restored_gen`, and rank 0's in-place owner rebased its MTP
    // sidecar to match Phase-2c `restore*`!
    assert_eq!(sub0, sub1);
    assert!(sub0 >= 2, "owner must run both snapshot1 and restore1");
    assert_eq!(seed0, Some(99));
    assert_eq!(seed1, Some(99));
    assert_eq!(
        rebased_stats,
        (restored_gen, restored_gen, Some(restored_gen), 0, 12, 52, 8)
    );
    assert_eq!(mirror_gen1, Some(restored_gen));
    assert_eq!(slot_gen1, Some(restored_gen));
}

#[test]
fn wide_steady_build_dual_mode_report_skips_cache_index_and_lane_snapshots() {
    use crate::dual_mode::{DualModeObservation, DualModePolicy, ExecutionMode};
    use crate::prefix_cache::{PackageIdentity, PrefixIdentity, RenderIdentity, StateArm};
    use crate::serve::CachedPrefix;

    let world = Arc::new(
        crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1, 2, 3],
            std::time::Duration::from_secs(5),
        )
        .expect("4-rank world"),
    );
    let mut policy = DualModePolicy::for_narrow_lanes(4, 24);
    policy.enter_max_lanes = 16;
    policy.enter_dwell_rounds = 4;
    let dm = Arc::new(DualModeWorldState::new(policy));
    dm.force_widen();
    assert_eq!(dm.active_mode(), ExecutionMode::Wide);

    let mut s = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig::default(),
        0,
        &world,
    );
    s.page_tokens = 16;
    s.max_batch = 64;
    for i in 0..24u64 {
        let tokens: Vec<u32> = (0..64u32).map(|k| (i as u32) * 100 + k).collect();
        let pages: Vec<i32> = (0..4i32).map(|p| (i as i32) * 8 + p).collect();
        s.cached.push_back(CachedPrefix {
            key: PackageIdentity::new(PrefixIdentity {
                tokens: tokens.into(),
                render: RenderIdentity {
                    style: 0,
                    thinking: false,
                },
                images: Vec::new(),
                page_tokens: 16,
            }),
            slot: i as i64,
            page_base: 0,
            pages,
            lease: None,
            stored_pages: 4,
            page_count: 4,
            snapshot_pages: 0..0,
            in_use: false,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: None,
            writer: None,
            seq: i + 1,
            last_used: i + 1,
            last_active_ms: 0,
            arm: StateArm::Speculative,
            chain: None,
            link: None,
        });
    }

    let mut _clients = Vec::new();
    let mut lives: Vec<Live> = (0..24usize)
        .map(|i| {
            let (conn, client) = crate::serve::tests::deferred_pair();
            _clients.push(client);
            let mut l = crate::serve::tests::test_live(conn);
            l.slot = i as i64;
            l.lane_uid = (i + 1) as u64;
            l.resume.generation = (i + 1) as i64;
            l.ids = Arc::new((0..48u32).map(|k| 10_000 + (i as u32) * 64 + k).collect());
            l.pages = vec![(i as i32) * 4, (i as i32) * 4 + 1, (i as i32) * 4 + 2];
            l
        })
        .collect();
    let mut epoch = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());

    // Steady Wide report (24 local lanes > enter_max_lanes, dwell=0): skips
    // `refresh_cached` AND elides per-lane `DualModeLaneReport` allocation
    // while keeping `owned_lane_count()` and `active_pages` exact.
    let report_wide = s
        .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
        .expect("steady wide report");
    assert!(report_wide.lanes.is_empty());
    assert_eq!(report_wide.owned_lane_count(), 24);
    assert_eq!(report_wide.active_pages, 72);
    assert!(report_wide.cached_blocks.is_empty());
    assert_eq!(epoch.digests.full_index_rebuilds(), 0);

    // Advance dwell to `enter_dwell_rounds - 1` (3) and drop to 2 local lanes:
    // boundary report MUST materialize full `cached_blocks` and per-lane snapshots!
    for _ in 0..3 {
        let _ = dm.observe_wave(DualModeObservation {
            active_lanes: 2,
            active_fleet_pages: 6,
            pages_per_rank: 4096,
            min_peer_free_pages: 4000,
            pending_mirror_pages: 1,
        });
    }
    assert!(dm.needs_wide_transition_snapshot());
    lives.truncate(2);
    let report_boundary = s
        .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
        .expect("boundary wide report");
    assert_eq!(report_boundary.lanes.len(), 2);
    assert_eq!(report_boundary.active_pages, 6);
    assert_eq!(epoch.digests.full_index_rebuilds(), 1);
    assert!(!report_boundary.cached_blocks.is_empty());
    assert!(report_boundary
        .lanes
        .iter()
        .all(|l| { l.block_digests.len() == 3 && l.page_ids.len() == 3 && l.sampling.is_some() }));
}

fn make_dp_ep_world(degree: usize) -> Arc<crate::rank_group::RankWorld> {
    let world = crate::rank_group::RankWorld::new((0..degree as i32).collect()).expect("world");
    let contract = ember_core::ParallelismContract::dp_ep(
        degree,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpExpertLayout::Interleaved,
        false,
    )
    .expect("DP-EP contract")
    .with_dp_ep_narrow_lanes(8)
    .expect("narrow lanes");
    world
        .install_parallelism(contract)
        .expect("install DP-EP parallelism");
    world
}

fn make_cross_rank_test_serving(
    world: &Arc<crate::rank_group::RankWorld>,
    rank: usize,
    mtp: bool,
    exact_continue: bool,
    has_narrow_prefill: bool,
) -> Serving {
    let mut s = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig {
            page_tokens: 16,
            mtp,
            ..Default::default()
        },
        rank,
        world,
    );
    s.generation = 1;
    s.page_tokens = 16;
    s.max_batch = 4;
    s.state_block_rows = 1;
    s.slot_lo = 9;
    s.slot_hi = 15;
    s.snapshot_row_lo = 9;
    s.next_slot = 9;
    s.prefix_cache = true;
    s.session_cache = true;
    s.exact_resume = true;
    s.exact_continue = exact_continue;
    s.reply_continue = exact_continue && mtp;
    let mut graphs = vec![("resume1", crate::contract_stage::kind::RESUME)];
    if has_narrow_prefill {
        graphs.push(("narrow-prefill256", crate::contract_stage::kind::PREFILL));
        graphs.push((
            "narrow-terminal_prefill256",
            crate::contract_stage::kind::TERMINAL_PREFILL,
        ));
    }
    for (name, kind) in graphs {
        if !s.contracts.model.graphs.iter().any(|g| g.name == name) {
            s.contracts.model.graphs.push(ember_core::GraphContract {
                name: name.to_string(),
                kind,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                pending_token: None,
                inputs: Vec::new(),
            });
        }
    }
    s
}

fn make_shared_head_local_miss_lane(
    serving: &mut Serving,
    lane_uid: u64,
    prompt: &[u32],
    session_boundary: usize,
    snapshot_slot: i64,
    cold_reply_head: bool,
) -> (Live, std::net::TcpStream) {
    let (conn, client) = crate::serve::tests::deferred_pair();
    let mut live = crate::serve::tests::test_live(conn);
    live.lane_uid = lane_uid;
    live.slot = 0;
    live.state_slot = serving.live_state_slot(0);
    live.ids = Arc::new(prompt.to_vec());
    live.budget = 32;
    live.sampling = ember_core::stage::Sampling {
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        ..Default::default()
    };
    live.session_boundary = session_boundary;
    live.exact_end_ok = false;
    live.cold_reply_head = cold_reply_head;
    live.cache_boundary = 0;
    live.resume = crate::contract_stage::Resume {
        generation: 1,
        prefix_len: 0,
        prefix_slot: 0,
        snapshot_slot,
        page_base: 0,
    };
    serving.reserved_snapshots.insert(snapshot_slot);
    let pages_needed = prompt.len().div_ceil(serving.page_tokens).max(1);
    let lease = serving
        .kv_pool
        .as_ref()
        .expect("pooled kv")
        .lease(pages_needed)
        .expect("lease");
    live.pages = lease.pages().iter().map(|&p| p as i32).collect();
    live.pool_lease = Some(lease);
    (live, client)
}

fn seed_cross_rank_source_cache(
    serving: &mut Serving,
    assignment: &NarrowJoinAssignment,
    pages: &[i32],
) {
    let hyd = assignment
        .hydration
        .as_ref()
        .expect("cross-rank assignment requires hydration");
    let slot = assignment
        .hydration_src_snapshot_row
        .expect("cross-rank assignment requires source snapshot row") as i64;
    let stored_pages = hyd.hit_blocks;
    let page_vec = if pages.is_empty() {
        (1..=stored_pages as i32).collect()
    } else {
        pages.to_vec()
    };
    serving.cached.push_back(crate::serve::CachedPrefix {
        key: crate::prefix_cache::PackageIdentity::new(crate::prefix_cache::PrefixIdentity {
            tokens: assignment.announcement.prompt_tokens[..hyd.hit_tokens].into(),
            render: crate::prefix_cache::RenderIdentity {
                style: 0,
                thinking: false,
            },
            images: Vec::new(),
            page_tokens: serving.page_tokens as u32,
        }),
        slot,
        page_base: 0,
        stored_pages,
        page_count: stored_pages,
        pages: page_vec,
        lease: None,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        last_used: 1,
        last_active_ms: 0,
        seq: 1,
        arm: crate::prefix_cache::StateArm::Speculative,
        writer: None,
        chain: None,
        link: None,
        host_origin: None,
    });
}

fn make_cross_rank_assignment(
    owner_rank: usize,
    source_rank: usize,
    lane_uid: u64,
    prompt: &[u32],
    hit_tokens: usize,
    src_row: usize,
    is_mtp: bool,
    has_narrow_prefill: bool,
) -> NarrowJoinAssignment {
    let page_tokens = 16usize;
    let chain = crate::session_cache::BlockChain::new(page_tokens, [0u8; 32], prompt);
    let lane_id = dual_mode_lane_id(owner_rank, lane_uid);
    let hit_blocks = hit_tokens / page_tokens;
    let page_copies = (0..hit_blocks)
        .map(|b| crate::dual_mode::PeerPageCopy {
            lane_id,
            src_rank: source_rank,
            dst_rank: owner_rank,
            block_index: b,
            src_page_id: (b + 1) as u32,
            bytes: 64,
        })
        .collect();
    NarrowJoinAssignment {
        announcement: NarrowJoinAnnouncement {
            lane_id,
            owner_rank,
            owner_local_slot: 0,
            generation: 1,
            prompt_tokens: Arc::new(prompt.to_vec()),
            prompt_blocks: Arc::from(chain.hashes().to_vec().into_boxed_slice()),
            owner_local_prefix_len: 0,
            owner_local_snapshot_row: None,
            owner_local_prefix_pages: Vec::new(),
            owner_exact_resume: false,
            sampling: ember_core::stage::Sampling::default(),
            budget: 32,
            eos_count: 1,
            penalties_active: false,
            is_mtp,
            has_narrow_prefill,
            grammar_mask: None,
        },
        narrow_slot: 1,
        narrow_generation: 5,
        hydration: Some(crate::dual_mode::CheckpointHydrationPlan {
            checkpoint_id: lane_id,
            source_rank,
            hit_blocks,
            hit_tokens,
            prefix_reused_pages: 0,
            cached_page_binds: Vec::new(),
            page_copies,
            snapshot_copies: 1,
            total_bytes: 256,
            bottleneck_bytes: 256,
            estimated_us: 10,
        }),
        hydration_src_snapshot_row: Some(src_row),
    }
}

#[test]
fn cross_rank_hydrated_shared_head_mtp_turn_never_publishes_phantom_prefix() {
    for has_narrow_prefill in [true, false] {
        let world = make_dp_ep_world(2);
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            2, 4,
        )));
        // Prompt: 32-token page-aligned shared head + 8-token private task suffix (`40` tokens).
        let prompt: Vec<u32> = (0..40u32).map(|i| 500 + i).collect();
        let assignment =
            make_cross_rank_assignment(1, 0, 77, &prompt, 32, 9, true, has_narrow_prefill);

        let (
            staged_has_snapshot,
            cache_boundary_after_join,
            mtp_boundary_after_join,
            early_published,
            cached_after_publish,
        ) = std::thread::scope(|scope| {
            let h0 = scope.spawn(|| {
                let mut s0 =
                    make_cross_rank_test_serving(&world, 0, true, false, has_narrow_prefill);
                seed_cross_rank_source_cache(&mut s0, &assignment, &[]);
                let mut e0 = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
                let mut lives0 = Vec::new();
                s0.apply_narrow_joins(&mut e0, std::slice::from_ref(&assignment), &mut lives0)
                    .expect("rank 0 apply_narrow_joins");
            });
            let h1 = scope.spawn(|| {
                let mut s1 =
                    make_cross_rank_test_serving(&world, 1, true, false, has_narrow_prefill);
                let (live1, _client) =
                    make_shared_head_local_miss_lane(&mut s1, 77, &prompt, 32, 10, true);
                let mut e1 = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
                let mut lives1 = vec![live1];
                s1.apply_narrow_joins(&mut e1, std::slice::from_ref(&assignment), &mut lives1)
                    .expect("rank 1 apply_narrow_joins");
                let lane = &mut lives1[0];
                if has_narrow_prefill {
                    assert!(
                        lane.mtp_prefill.is_some(),
                        "MTP arm test must stage mtp_prefill, not fall back to dense"
                    );
                }
                let staged_has_snapshot = lane
                    .mtp_prefill
                    .as_ref()
                    .is_some_and(|st| st.reports.iter().any(|r| r.boundary.is_some()));
                let cache_boundary_after_join = lane.cache_boundary;
                let mtp_boundary_after_join = lane.mtp_prefill.as_ref().map(|st| st.cache_boundary);
                // Simulate suffix prefill completion (`install_mtp_prefill` copies
                // `state.cache_boundary` into `live.cache_boundary` and drops `mtp_prefill`).
                if let Some(st) = lane.mtp_prefill.take() {
                    lane.cache_boundary = st.cache_boundary;
                }
                lane.state_arm = crate::prefix_cache::StateArm::Speculative;
                let early = s1.publish_early_prefill_prefix(lane);
                s1.publish_lane_prefix(lane);
                let cached_entries: Vec<(i64, usize)> =
                    s1.cached.iter().map(|e| (e.slot, e.key.span())).collect();
                (
                    staged_has_snapshot,
                    cache_boundary_after_join,
                    mtp_boundary_after_join,
                    early,
                    cached_entries,
                )
            });
            h0.join().expect("rank 0");
            h1.join().expect("rank 1")
        });

        assert!(
            !staged_has_snapshot,
            "has_narrow_prefill={has_narrow_prefill}: non-exact-continue shared_head turn stages zero snapshot1 rung"
        );
        assert_eq!(
            cache_boundary_after_join, 0,
            "has_narrow_prefill={has_narrow_prefill}: cross-rank hydration without a snapshot must leave lane.cache_boundary = 0"
        );
        if let Some(b) = mtp_boundary_after_join {
            assert_eq!(
                b, 0,
                "has_narrow_prefill={has_narrow_prefill}: cross-rank hydration without a snapshot must reset mtp_prefill.cache_boundary = 0"
            );
        }
        assert!(
            !early_published,
            "has_narrow_prefill={has_narrow_prefill}: early publication must not mint a phantom CachedPrefix"
        );
        assert!(
            !cached_after_publish.iter().any(|&(slot, _)| slot == 10),
            "has_narrow_prefill={has_narrow_prefill}: finalizer must not publish a phantom CachedPrefix for unwritten snapshot_slot 10: {cached_after_publish:?}"
        );
        if has_narrow_prefill {
            assert_eq!(cached_after_publish.len(), 1);
            assert_eq!(cached_after_publish[0].1, 32);
        } else {
            assert!(cached_after_publish.is_empty());
        }
    }
}

#[test]
fn cross_rank_hydrated_shared_head_exact_continue_restores_exact_end_and_keeps_boundary_zero_until_snapshot(
) {
    let world = make_dp_ep_world(2);
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 4,
    )));
    let prompt: Vec<u32> = (0..40u32).map(|i| 600 + i).collect();
    let assignment = make_cross_rank_assignment(1, 0, 78, &prompt, 32, 9, true, true);

    let (
        exact_end_after,
        cold_reply_after,
        staged_snapshot_boundary,
        lane_boundary_before_snap,
        mtp_boundary_before_snap,
        cached_if_cut_before_snap,
        published_after_snap,
    ) = std::thread::scope(|scope| {
        let h0 = scope.spawn(|| {
            let mut s0 = make_cross_rank_test_serving(&world, 0, true, true, true);
            seed_cross_rank_source_cache(&mut s0, &assignment, &[]);
            let mut e0 = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
            let mut lives0 = Vec::new();
            s0.apply_narrow_joins(&mut e0, std::slice::from_ref(&assignment), &mut lives0)
                .expect("rank 0 apply_narrow_joins");
        });
        let h1 = scope.spawn(|| {
            let mut s1 = make_cross_rank_test_serving(&world, 1, true, true, true);
            let (live1, _client) =
                make_shared_head_local_miss_lane(&mut s1, 78, &prompt, 32, 10, true);
            let mut e1 = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
            let mut lives1 = vec![live1];
            s1.apply_narrow_joins(&mut e1, std::slice::from_ref(&assignment), &mut lives1)
                .expect("rank 1 apply_narrow_joins");
            let lane = &mut lives1[0];
            let exact_end_after = lane.exact_end_ok;
            let cold_reply_after = lane.cold_reply_head;
            let staged_snapshot_boundary = lane
                .mtp_prefill
                .as_ref()
                .and_then(|st| st.reports.iter().find_map(|r| r.boundary));
            let lane_boundary_before_snap = lane.cache_boundary;
            let mtp_boundary_before_snap = lane
                .mtp_prefill
                .as_ref()
                .map(|st| st.cache_boundary)
                .expect("mtp_prefill staged");

            // Case A: client disconnects / lane cuts BEFORE trailing `snapshot1(40 -> 10)` runs.
            // `cache_boundary` is 0, so unwritten slot 10 must NOT publish any phantom entry;
            // only the genuinely snapshotted hydrated prefix row (`!= 10`, span 32) is resident.
            let saved_mtp = lane.mtp_prefill.take();
            lane.cache_boundary = mtp_boundary_before_snap;
            lane.state_arm = crate::prefix_cache::StateArm::Speculative;
            let _ = s1.publish_early_prefill_prefix(lane);
            let cached_if_cut_before_snap: Vec<(i64, usize)> =
                s1.cached.iter().map(|e| (e.slot, e.key.span())).collect();

            // Case B: genuine trailing `snapshot1(40 -> 10)` executes and advances `cache_boundary`
            // to `40`, then finalizer publishes `(slot=10, span=40)` chained onto the hydrated row.
            if let Some(mut st) = saved_mtp {
                if let Some(boundary) = st.reports.iter().find_map(|r| r.boundary) {
                    st.cache_boundary = st.cache_boundary.max(boundary);
                }
                lane.cache_boundary = st.cache_boundary;
            }
            lane.early_prefix_attempted = false;
            s1.publish_lane_prefix(lane);
            let published_after_snap = s1
                .cached
                .iter()
                .map(|e| (e.slot, e.key.span()))
                .collect::<Vec<_>>();
            (
                exact_end_after,
                cold_reply_after,
                staged_snapshot_boundary,
                lane_boundary_before_snap,
                mtp_boundary_before_snap,
                cached_if_cut_before_snap,
                published_after_snap,
            )
        });
        h0.join().expect("rank 0");
        h1.join().expect("rank 1")
    });

    assert!(
        exact_end_after && !cold_reply_after,
        "cross-rank hydration at >= session_boundary must restore exact_end_ok so prompt-end snapshot + reply-continue stay active"
    );
    assert_eq!(
        staged_snapshot_boundary,
        Some(40),
        "exact-continue turn must stage a genuine prompt-end snapshot1 at prompt_len=40"
    );
    assert_eq!(lane_boundary_before_snap, 0);
    assert_eq!(mtp_boundary_before_snap, 0);
    assert!(
        !cached_if_cut_before_snap.iter().any(|&(slot, _)| slot == 10),
        "cutting before the staged snapshot1 runs must never publish unwritten slot 10: {cached_if_cut_before_snap:?}"
    );
    assert_eq!(cached_if_cut_before_snap.len(), 1);
    assert_eq!(cached_if_cut_before_snap[0].1, 32);
    assert!(
        published_after_snap.contains(&(10, 40))
            && published_after_snap.contains(&cached_if_cut_before_snap[0]),
        "once snapshot1 writes row 10 at span 40, both hydrated parent (32) and child (10, 40) must stay resident: {published_after_snap:?}"
    );
}

#[test]
fn cross_rank_hydrated_exact_narrow_resume_seals_snapshot_and_publishes_parent_checkpoint() {
    let world = make_dp_ep_world(2);
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 4,
    )));
    let prompt: Vec<u32> = (0..40u32).map(|i| 700 + i).collect();
    // Exact full-prompt cross-rank hydration (`hit_tokens == prompt.len() == 40`)
    // entering `narrow-resume1` (`use_narrow_resume == true`).
    let assignment = make_cross_rank_assignment(1, 0, 79, &prompt, 40, 9, true, true);
    let resume_menu = NarrowGraphMenu {
        resume_graphs: vec![(1, "narrow-resume1".to_string())],
        ..Default::default()
    };

    let (
        exact_end_after,
        lane_boundary_after_join,
        mtp_boundary_after_join,
        published_entries,
        stamped_writer,
        expected_writer,
    ) = std::thread::scope(|scope| {
        let menu0 = resume_menu.clone();
        let h0 = scope.spawn(|| {
            let mut s0 = make_cross_rank_test_serving(&world, 0, true, true, true);
            seed_cross_rank_source_cache(&mut s0, &assignment, &[]);
            let mut e0 = DualModeEpochState::new(Arc::clone(&dm), menu0);
            let mut lives0 = Vec::new();
            s0.apply_narrow_joins(&mut e0, std::slice::from_ref(&assignment), &mut lives0)
                .expect("rank 0 apply_narrow_joins");
        });
        let menu1 = resume_menu;
        let h1 = scope.spawn(|| {
            let mut s1 = make_cross_rank_test_serving(&world, 1, true, true, true);
            let (live1, _client) =
                make_shared_head_local_miss_lane(&mut s1, 79, &prompt, 32, 10, true);
            let mut e1 = DualModeEpochState::new(Arc::clone(&dm), menu1);
            let mut lives1 = vec![live1];
            s1.apply_narrow_joins(&mut e1, std::slice::from_ref(&assignment), &mut lives1)
                .expect("rank 1 apply_narrow_joins");
            let lane = &mut lives1[0];
            let exact_end_after = lane.exact_end_ok;
            let lane_boundary_after_join = lane.cache_boundary;
            let mtp_boundary_after_join = lane
                .mtp_prefill
                .as_ref()
                .map(|st| st.cache_boundary)
                .expect("mtp_prefill staged");
            let expected_writer = Some((lane.slot, lane.resume.generation));
            // Simulate decode-end publication after `narrow-resume1` completes.
            lane.state_arm = crate::prefix_cache::StateArm::Speculative;
            s1.publish_lane_prefix(lane);
            let published_entries = s1
                .cached
                .iter()
                .map(|e| (e.slot, e.key.span()))
                .collect::<Vec<_>>();
            let stamped_writer = s1
                .cached
                .iter()
                .find(|e| e.slot == 10)
                .and_then(|e| e.writer);
            (
                exact_end_after,
                lane_boundary_after_join,
                mtp_boundary_after_join,
                published_entries,
                stamped_writer,
                expected_writer,
            )
        });
        h0.join().expect("rank 0");
        h1.join().expect("rank 1")
    });

    assert!(
        exact_end_after,
        "cross-rank exact hydration must restore exact_end_ok for reply-continue"
    );
    assert_eq!(
        lane_boundary_after_join, 40,
        "NarrowJoin post-restore snapshot1 must advance lane.cache_boundary to prompt_len=40"
    );
    assert_eq!(
        mtp_boundary_after_join, 40,
        "NarrowJoin post-restore snapshot1 must advance mtp_prefill.cache_boundary to prompt_len=40"
    );
    assert_eq!(
        published_entries,
        vec![(10, 40)],
        "owner rank must publish its locally sealed prompt checkpoint (slot=10, span=40) so reply-continue finds its exact parent"
    );
    assert_eq!(
        stamped_writer, expected_writer,
        "published snapshot row must carry the owner lane's exact Cacheguard writer stamp"
    );
}

#[test]
fn cross_rank_hydrated_shared_head_dense_arm_never_publishes_phantom_prefix() {
    let world = make_dp_ep_world(2);
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 4,
    )));
    let prompt: Vec<u32> = (0..40u32).map(|i| 700 + i).collect();
    let assignment = make_cross_rank_assignment(1, 0, 79, &prompt, 32, 9, false, true);

    let (
        is_dense_staged,
        staged_has_snapshot,
        cache_boundary_after_join,
        early_published,
        cached_after_publish,
    ) = std::thread::scope(|scope| {
        let h0 = scope.spawn(|| {
            let mut s0 = make_cross_rank_test_serving(&world, 0, false, false, true);
            seed_cross_rank_source_cache(&mut s0, &assignment, &[]);
            let mut e0 = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
            let mut lives0 = Vec::new();
            s0.apply_narrow_joins(&mut e0, std::slice::from_ref(&assignment), &mut lives0)
                .expect("rank 0 apply_narrow_joins");
        });
        let h1 = scope.spawn(|| {
            let mut s1 = make_cross_rank_test_serving(&world, 1, false, false, true);
            let (live1, _client) =
                make_shared_head_local_miss_lane(&mut s1, 79, &prompt, 32, 10, false);
            let mut e1 = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
            let mut lives1 = vec![live1];
            s1.apply_narrow_joins(&mut e1, std::slice::from_ref(&assignment), &mut lives1)
                .expect("rank 1 apply_narrow_joins");
            let lane = &mut lives1[0];
            let is_dense_staged = lane.prefill.is_some() && lane.mtp_prefill.is_none();
            let staged_has_snapshot = lane
                .prefill
                .as_ref()
                .is_some_and(|st| st.reports.iter().any(|r| r.boundary.is_some()));
            let cache_boundary_after_join = lane.cache_boundary;
            // Suffix prefill finishes without running any snapshot rung.
            lane.prefill = None;
            lane.state_arm = crate::prefix_cache::StateArm::Dense;
            let early = s1.publish_early_prefill_prefix(lane);
            s1.publish_lane_prefix(lane);
            let cached_after: Vec<(i64, usize)> =
                s1.cached.iter().map(|e| (e.slot, e.key.span())).collect();
            (
                is_dense_staged,
                staged_has_snapshot,
                cache_boundary_after_join,
                early,
                cached_after,
            )
        });
        h0.join().expect("rank 0");
        h1.join().expect("rank 1")
    });

    assert!(is_dense_staged, "lane must stage on the dense arm");
    assert!(
        !staged_has_snapshot,
        "dense shared_head hit stages zero snapshot"
    );
    assert_eq!(
        cache_boundary_after_join, 0,
        "dense-arm cross-rank hydration without a snapshot must keep lane.cache_boundary = 0"
    );
    assert!(
        !early_published,
        "dense-arm early publication must not mint a phantom CachedPrefix"
    );
    assert!(
        !cached_after_publish.iter().any(|&(slot, _)| slot == 10),
        "dense-arm finalizer must not publish a phantom CachedPrefix for unwritten snapshot_slot 10: {cached_after_publish:?}"
    );
    assert_eq!(cached_after_publish.len(), 1);
    assert_eq!(cached_after_publish[0].1, 32);
}

#[test]
fn internal_self_test_cache_bypass_stays_wide_without_narrow_hydration() {
    for mtp in [false, true] {
        let world = make_dp_ep_world(2);
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            2, 4,
        )));
        let sync = world.dp_ep_epoch_sync();
        let sync0 = Arc::clone(&sync);
        let sync1 = Arc::clone(&sync);
        let prompt: Vec<u32> = (0..40u32).map(|i| 800 + i).collect();

        let (new_joins, graphs, prefix_len, slot, generation, early, cached, suppressed) =
            std::thread::scope(|scope| {
                let h0 = scope.spawn(|| {
                    let s0 = make_cross_rank_test_serving(&world, 0, mtp, false, true);
                    let mut e0 =
                        DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
                    let report = s0
                        .build_dual_mode_report(&mut e0, &mut [], 0, true, false, Vec::new())
                        .expect("rank 0 report");
                    let decision = dm.agree_step(0, report, sync0).expect("rank 0 decision");
                    assert!(matches!(
                        decision.as_ref(),
                        DualModeStepDecision::WidenImmediate { .. }
                    ));
                });
                let h1 = scope.spawn(|| {
                    let mut s1 = make_cross_rank_test_serving(&world, 1, mtp, false, true);
                    let (mut live1, _client) =
                        make_shared_head_local_miss_lane(&mut s1, 80, &prompt, 32, 10, false);
                    live1.prefix_view = Some(PrefixDecisionView {
                        decision: "bypass",
                        reason: "user_opt_out",
                    });
                    s1.prefill_begin_with_cap(&mut live1, None, 1)
                        .expect("token-zero wide prefill");
                    let mut e1 =
                        DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
                    let mut lives1 = vec![live1];
                    let report = s1
                        .build_dual_mode_report(&mut e1, &mut lives1, 0, true, false, Vec::new())
                        .expect("rank 1 report");
                    let new_joins = report.new_joins.len();
                    let decision = dm.agree_step(1, report, sync1).expect("rank 1 decision");
                    assert!(matches!(
                        decision.as_ref(),
                        DualModeStepDecision::WidenImmediate { .. }
                    ));

                    // The production planner widened before assignment: the
                    // original token-zero ladder is untouched, not restaged
                    // against a local or cross-rank checkpoint.
                    let lane = &mut lives1[0];
                    let graphs = lane
                        .prefill
                        .as_ref()
                        .map(|state| &state.reports)
                        .or_else(|| lane.mtp_prefill.as_ref().map(|state| &state.reports))
                        .expect("wide prefill")
                        .iter()
                        .map(|report| report.graph.clone())
                        .collect::<Vec<_>>();
                    let prefix_len = lane.resume.prefix_len;
                    let slot = lane.slot;
                    let generation = lane.resume.generation;
                    lane.prefill = None;
                    lane.mtp_prefill = None;
                    lane.state_arm = crate::prefix_cache::StateArm::staged(mtp);
                    let early = s1.publish_early_prefill_prefix(lane);
                    s1.publish_lane_prefix(lane);
                    (
                        new_joins,
                        graphs,
                        prefix_len,
                        slot,
                        generation,
                        early,
                        s1.cached.len(),
                        s1.metrics
                            .session_store_suppressed
                            .get("test_bypass")
                            .copied(),
                    )
                });
                h0.join().expect("rank 0");
                h1.join().expect("rank 1")
            });

        assert_eq!(new_joins, 0, "mtp={mtp}: no narrow announcement");
        assert_eq!(prefix_len, 0, "mtp={mtp}: no checkpoint may be read");
        assert_eq!((slot, generation), (0, 1), "mtp={mtp}: no narrow restage");
        assert!(
            graphs
                .iter()
                .all(|graph| !graph.starts_with("restore") && !graph.starts_with("resume")),
            "mtp={mtp}: cacheless wide ladder contains a cache read: {graphs:?}"
        );
        assert!(!early, "mtp={mtp}: early store must stay suppressed");
        assert_eq!(cached, 0, "mtp={mtp}: no entry may publish");
        assert_eq!(
            suppressed,
            Some(1),
            "mtp={mtp}: final store must be suppressed"
        );
    }
}

#[test]
fn owner_local_virtual_overflow_hit_materializes_physical_row_without_oob_or_racy_recopy() {
    use crate::dual_mode::live::DualModeStepDecision;
    use crate::dual_mode::transfer::test_vram::MockVramPeerBackend;
    use crate::dual_mode::transfer::{PeerRankMemory, PeerRowPool};
    use crate::serve::snapshot_overflow::{RowCopyProbe, SnapshotOverflow};
    use crate::session::KvPlane;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct OverflowToMockVramProbe {
        vram: Arc<MockVramPeerBackend>,
        owner_ctx: u64,
        pool_base: u64,
        tier_base: u64,
        overflow_rows: Vec<u8>,
        copies: Arc<AtomicUsize>,
    }

    impl RowCopyProbe for OverflowToMockVramProbe {
        fn pool_base(&self) -> u64 {
            self.pool_base
        }

        fn copy_row(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
            self.copies.fetch_add(1, Ordering::SeqCst);
            let off = usize::try_from(src.checked_sub(self.tier_base).expect("src in overflow"))
                .expect("offset fits usize");
            let slice = &self.overflow_rows[off..off + bytes];
            self.vram.write_bytes(self.owner_ctx, dst, slice);
            Ok(())
        }
    }

    let world = make_dp_ep_world(2);
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 4,
    )));
    // Physical state pool has `rows = 17` (`0..=16`): live slots 1..=8, hot ring 9..=15,
    // carved overflow scratch row 16, and virtual overflow rows starting at `17` (17, 18, ...).
    let row_stride = 128usize;
    for r in 0..2usize {
        let base = ((r as u64) + 1) << 36;
        dm.register_peer_memory(PeerRankMemory {
            rank: r,
            context: 0xE000 + r as u64,
            kv_planes: vec![KvPlane::single_segment(base + 0x0100_0000, 64, 128)],
            state_pool: PeerRowPool {
                base_va: base + 0x2000_0000,
                row_stride: row_stride as u64,
                rows: 17,
            },
            state_block_rows: 1,
            histogram_pool: None,
        })
        .expect("register peer memory");
    }
    let table = dm.peer_memory_table().expect("peer table");
    let vram = Arc::new(MockVramPeerBackend::from_memory(&table));
    dm.install_test_backend(Arc::clone(&vram));

    let owner_pool_base = table.rank_memory(0).unwrap().state_pool.base_va;
    let owner_ctx = table.rank_memory(0).unwrap().context;
    let tier_va = 0x7000_0000_0000u64;
    // Virtual row 17 -> 0x11, virtual row 18 -> 0x5A (simulating host-overflow row 578 > rows=577).
    let mut overflow_bytes = vec![0x11u8; 4 * row_stride];
    overflow_bytes[row_stride..2 * row_stride].fill(0x5A);
    let copies = Arc::new(AtomicUsize::new(0));

    // Seed Rank 0's KV pages 0..2 so peer P2P page copies have known bytes.
    for p in 0..2u32 {
        let (va, ctx, len) = table.kv_run_va(0, 0, p, 1).unwrap();
        vram.write_bytes(ctx, va, &vec![0xA0 + p as u8; len]);
    }

    let prompt: Vec<u32> = (0..48u32).map(|i| 800 + i).collect();
    let epoch_sync = world.dp_ep_epoch_sync();
    let (announced_row, peer_restored_bytes, owner_prefix_slot_after, copy_count) =
        std::thread::scope(|scope| {
            let dm0 = Arc::clone(&dm);
            let w0 = Arc::clone(&world);
            let sync0 = Arc::clone(&epoch_sync);
            let vram0 = Arc::clone(&vram);
            let copies0 = Arc::clone(&copies);
            let p0 = prompt.clone();
            let h0 = scope.spawn(move || {
                let mut s0 = make_cross_rank_test_serving(&w0, 0, true, true, true);
                let mut tier = SnapshotOverflow::new(4, 4, 16, &[16], row_stride as u64)
                    .expect("overflow tier");
                tier.attach_va(tier_va);
                s0.reserved_snapshots.insert(16);
                s0.overflow = Some(tier);
                let probe0 = std::rc::Rc::new(OverflowToMockVramProbe {
                    vram: vram0,
                    owner_ctx,
                    pool_base: owner_pool_base,
                    tier_base: tier_va,
                    overflow_rows: overflow_bytes,
                    copies: Arc::clone(&copies0),
                });
                s0.row_copy_probe = Some(probe0);

                let (conn, _client) = crate::serve::tests::deferred_pair();
                let mut live = crate::serve::tests::test_live(conn);
                live.lane_uid = 91;
                live.slot = 0;
                live.state_slot = s0.live_state_slot(0);
                live.ids = Arc::new(p0);
                live.budget = 32;
                live.sampling = ember_core::stage::Sampling {
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    ..Default::default()
                };
                live.pages = vec![0, 1, 2];
                // Local reply-continue hit at non-page-aligned span 40 on VIRTUAL overflow row 18
                // (>= state_pool.rows = 17), with reserved physical destination ring row 10.
                live.resume = crate::contract_stage::Resume {
                    generation: 1,
                    prefix_len: 40,
                    prefix_slot: 18,
                    snapshot_slot: 10,
                    page_base: 0,
                };
                live.cache_boundary = 40;
                s0.reserved_snapshots.insert(10);

                let mut e0 = DualModeEpochState::new(
                    Arc::clone(&dm0),
                    NarrowGraphMenu {
                        has_narrow_prefill: true,
                        ..Default::default()
                    },
                );
                let mut lives0 = vec![live];
                let rep0 = s0
                    .build_dual_mode_report(&mut e0, &mut lives0, 0, true, false, Vec::new())
                    .expect("rank 0 report");
                let announced = rep0.new_joins[0].owner_local_snapshot_row;
                let dec0 = dm0.agree_step(0, rep0, sync0).expect("agree_step rank 0");
                match dec0.as_ref() {
                    DualModeStepDecision::NarrowJoin { assignments, .. } => {
                        s0.apply_narrow_joins(&mut e0, assignments, &mut lives0)
                            .expect("rank 0 apply_narrow_joins");
                        assert!(
                            lives0[0].mtp_prefill.is_some(),
                            "owner overflow test must stage mtp_prefill to exercise stage_overflow_restore"
                        );
                    }
                    other => panic!("expected NarrowJoin on rank 0, got {other:?}"),
                }
                (
                    announced,
                    lives0[0].resume.prefix_slot,
                    copies0.load(Ordering::SeqCst),
                )
            });

            let dm1 = Arc::clone(&dm);
            let w1 = Arc::clone(&world);
            let sync1 = Arc::clone(&epoch_sync);
            let vram1 = Arc::clone(&vram);
            let table1 = Arc::clone(&table);
            let h1 = scope.spawn(move || {
                let mut s1 = make_cross_rank_test_serving(&w1, 1, true, true, true);
                let mut e1 = DualModeEpochState::new(
                    Arc::clone(&dm1),
                    NarrowGraphMenu {
                        has_narrow_prefill: true,
                        ..Default::default()
                    },
                );
                let mut lives1 = Vec::new();
                let rep1 = s1
                    .build_dual_mode_report(&mut e1, &mut lives1, 0, true, false, Vec::new())
                    .expect("rank 1 report");
                let dec1 = dm1.agree_step(1, rep1, sync1).expect("agree_step rank 1");
                match dec1.as_ref() {
                    DualModeStepDecision::NarrowJoin { assignments, .. } => {
                        let ns = assignments[0].narrow_slot;
                        s1.apply_narrow_joins(&mut e1, assignments, &mut lives1)
                            .expect("rank 1 apply_narrow_joins must not fail OOB on virtual slot");
                        let (va, ctx, len) = table1.live_state_row_va(1, ns).unwrap();
                        vram1.read_bytes(ctx, va, len)
                    }
                    other => panic!("expected NarrowJoin on rank 1, got {other:?}"),
                }
            });

            let (announced, prefix_after, copies) = h0.join().expect("rank 0");
            let peer_bytes = h1.join().expect("rank 1");
            (announced, peer_bytes, prefix_after, copies)
        });

    assert_eq!(
        announced_row,
        Some(10),
        "virtual overflow row 18 must materialize into physical snapshot_slot 10 before agree_step"
    );
    assert_eq!(
        peer_restored_bytes,
        vec![0x5Au8; row_stride],
        "peer rank must P2P-copy and restore the exact bytes of virtual overflow row 18"
    );
    assert_eq!(
        owner_prefix_slot_after, 18,
        "owner lane must keep virtual prefix_slot=18 for the finalizer's cache release"
    );
    assert_eq!(
        copy_count, 1,
        "overflow row must be copied ONCE in build_dual_mode_report, never re-copied during restage_owner_lane_for_narrow while peers P2P-read it"
    );

    // Fallback: when a virtual overflow hit has no physical ring destination row (`snapshot_slot = 0`),
    // `build_dual_mode_report` must NOT advertise the virtual slot and `agree_step` must widen cleanly.
    let dm_fb = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 4,
    )));
    let mut s_fb = make_cross_rank_test_serving(&world, 0, true, true, true);
    let mut tier_fb =
        SnapshotOverflow::new(4, 4, 16, &[16], row_stride as u64).expect("overflow tier");
    tier_fb.attach_va(tier_va);
    s_fb.overflow = Some(tier_fb);
    let (conn, _client) = crate::serve::tests::deferred_pair();
    let mut live_fb = crate::serve::tests::test_live(conn);
    live_fb.lane_uid = 92;
    live_fb.ids = Arc::new(prompt);
    live_fb.pages = vec![0, 1, 2];
    live_fb.resume = crate::contract_stage::Resume {
        generation: 1,
        prefix_len: 32,
        prefix_slot: 18,
        snapshot_slot: 0,
        page_base: 0,
    };
    let mut e_fb = DualModeEpochState::new(Arc::clone(&dm_fb), NarrowGraphMenu::default());
    let mut lives_fb = vec![live_fb];
    let rep_fb = s_fb
        .build_dual_mode_report(&mut e_fb, &mut lives_fb, 0, true, false, Vec::new())
        .expect("fallback report");
    assert_eq!(rep_fb.new_joins[0].owner_local_snapshot_row, None);
    assert!(
        rep_fb.new_joins[0].owner_local_prefix_pages.is_empty(),
        "unmaterializable virtual overflow hit must force clean WidenImmediate even for page-aligned spans"
    );
}

#[test]
fn post_wide_to_narrow_rebase_preserves_cumulative_generated_and_grows_owner_pages() {
    // Regression for C32 narrow speculative `device error 6` (`INVALID_SPECULATION`):
    // Phase-2c `restore1` resets device `generated_tokens[slot]` to `0` and
    // `rebase_sidecar_after_restore` resets `sidecar.lane.generated = 0` while preserving
    // `consumed` and `usage`. After Narrow Round 1 commits, `commit_mtp_outcome` must NOT
    // collapse `live.generated` down to the post-restore counter, and `lane_committed` /
    // `grow_decode_pages` must fund `consumed + max_width` so Owner never leaves a page-table
    // tail `-1` (which fails `PreparedBatch.validate()` with error 32 and zeroes sibling
    // `query_lengths`, surfacing as `device error 6` on every sibling slot).
    let world = make_dp_ep_world(4);
    let mut serving = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig {
            page_tokens: 128,
            ..Default::default()
        },
        0,
        &world,
    );
    serving.page_tokens = 128;
    serving.kv_pool = Some(ember_core::PagePool::new(256));
    serving.backed = Some(crate::serve::BackedPages {
        pages: 256,
        page_bytes: 1024,
    });
    let mut narrow_inputs: Vec<ember_core::ContractInput> = crate::mtp_serve::REQUIRED_INPUTS
        .iter()
        .filter(|r| matches!(r.source, 15 | 2 | 3 | 4 | 6 | 29) || r.buffer == "page_tables")
        .map(|r| ember_core::ContractInput {
            name: r.buffer.to_string(),
            source: r.source,
            indexing: r.indexing,
            value_offset: 0,
            padding: r.padding,
            tensor: None,
        })
        .collect();
    narrow_inputs.push(ember_core::ContractInput {
        name: ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER.to_string(),
        source: ember_core::contract::SPECULATIVE_PREFIX_LIMIT,
        indexing: 2,
        value_offset: 0,
        padding: 0,
        tensor: None,
    });
    let mut narrow_model = serving.contracts.model.clone();
    narrow_model.version = 6;
    narrow_model.cache = ember_core::CacheContract {
        page_tokens: 128,
        page_tables: vec![ember_core::PageTableView {
            buffer: "page_tables".to_string(),
            page_offset: 0,
        }],
        regions: 1,
    };
    narrow_model.graphs = [
        "narrow-packed-proposal24x8-drafts7",
        "narrow-packed-verify24x8-drafts7-tokens25",
        "narrow-speculative24x1",
    ]
    .iter()
    .map(|name| ember_core::GraphContract {
        name: (*name).to_string(),
        kind: crate::contract_stage::kind::SPECULATIVE,
        state_rows_per_request: 2,
        draft_cursor_lag: Some(0),
        pending_token: None,
        inputs: narrow_inputs.clone(),
    })
    .collect();
    let narrow_cat = match crate::mtp_serve::SpeculativeCatalog::classify_narrow(&narrow_model) {
        crate::mtp_serve::PackageEligibility::Eligible(c) => {
            c.with_sampler(crate::mtp_serve::SpecSampler::VocabularyUnfiltered)
        }
        other => panic!("expected Eligible narrow catalog, got {other:?}"),
    };
    serving.narrow_mtp_catalog = Some(narrow_cat);

    let prompt_len = 18_311usize;
    let wide_emitted = 240usize;
    let wide_consumed = prompt_len + wide_emitted; // 18_551 = 145 * 128 - 9
    let budget = 256u32;

    let verify_named = NamedSpecGraph {
        name: "narrow-packed-verify24x8-drafts7-tokens25".to_string(),
        graph: SpecGraph {
            batch: 24,
            width: 8,
            drafts: 7,
            packed: 25,
        },
        draft_bindings: false,
        state_rows_per_request: 2,
        draft_cursor_lag: Some(0),
        device_prefix: true,
    };
    let mut limits = Limits {
        max_new_tokens: budget as usize,
        context_tokens: 32_768,
        eos_ids: vec![1],
        eos: EosPolicy::new(false, 0),
        lag_tokens: Some(0),
        vocab: 129_280,
    };
    verify_named.apply_commit_lag(&mut limits);
    let mtp_lane = Lane::from_planning_state(
        5,
        prompt_len,
        wide_consumed,
        wide_emitted,
        wide_emitted,
        Some(42),
        None,
        false,
        Vec::new(),
        Some(10),
    );
    let mut sidecar = crate::mtp_serve::ServingLane {
        lane: mtp_lane,
        limits,
        host_stop: false,
        host_stopped: false,
        skipped: 0,
        force_width_one: false,
        ledger_committed: false,
        acceptance: Default::default(),
        forecast: Default::default(),
        survival: Default::default(),
    };
    sidecar.lane.text = vec![7u32; wide_emitted];

    // Simulate `CommitWideToNarrow` Phase-2c `restore1` rebasing the sidecar.
    let remaining_budget = (budget as usize).saturating_sub(wide_emitted); // 16
    rebase_sidecar_after_restore(&mut sidecar, remaining_budget, 6);
    assert_eq!(sidecar.lane.generated, 0);
    assert_eq!(sidecar.lane.consumed, wide_consumed);
    assert_eq!(sidecar.lane.usage, wide_emitted);

    let (conn, _client) = crate::serve::tests::deferred_pair();
    let mut live = crate::serve::tests::test_live(conn);
    live.slot = 8;
    live.ids = Arc::new(vec![1u32; prompt_len]);
    live.budget = budget;
    live.steps = 48; // 48 Wide speculative rounds << 240 emitted tokens
    live.generated = wide_emitted;
    live.pending = 42;
    live.out = vec![7u32; wide_emitted];
    let initial_pages = (wide_consumed + 8).div_ceil(128); // 145 (covers 18_559 <= 18_560)
    assert_eq!(initial_pages, 145);
    let lease = serving
        .kv_pool
        .as_ref()
        .expect("kv pool")
        .lease(initial_pages)
        .expect("initial 145 pages");
    live.pages = lease.pages().iter().map(|&p| p as i32).collect();
    live.pool_lease = Some(lease);
    live.mtp = Some(sidecar);

    // Narrow Round 1 emits 2 tokens (`consumed = 18_553`), crossing the next
    // page boundary for lookahead (`18_553 + 8 = 18_561 > 145 * 128 = 18_560` -> needs 146 pages!).
    let record1 = Record {
        generation: 6,
        sequence: 20,
        consumed: (wide_consumed + 2) as i64,
        generated: 2,
        sampled: 99,
        status: 1,
        error: 0,
        width: 8,
        offered: 7,
        accepted: 1,
        emitted: 2,
        copy_mask: 0,
        draft_cursor: (wide_consumed + 2) as i64,
        tokens: ember_core::mtp::padded_tokens(8, &[42, 99]),
    };
    let outcome1 = live
        .mtp
        .as_mut()
        .expect("sidecar")
        .commit_plain_typed(&verify_named.graph, 8, &record1, 99)
        .expect("narrow round 1 commit");
    crate::serve::lanes::commit_mtp_outcome(&mut live, &outcome1, 1, &verify_named.name, false)
        .expect("commit_mtp_outcome");

    assert_eq!(
        live.mtp.as_ref().expect("sidecar").lane.generated,
        2,
        "sidecar.lane.generated must stay the post-restore device counter for GeneratedDelta checks"
    );
    assert_eq!(
        live.generated,
        wide_emitted + 2,
        "commit_mtp_outcome must keep cumulative live.generated after restore rebase, not collapse to 2"
    );
    assert!(
        crate::serve::width::lane_committed(&live) >= wide_emitted + 2,
        "lane_committed must reflect cumulative consumed tokens past prompt, got {}",
        crate::serve::width::lane_committed(&live)
    );
    assert_eq!(
        serving.lane_pages_needed(&live),
        146,
        "lane_pages_needed must fund (18_553 + 8).div_ceil(128) = 146 pages"
    );

    let mut lives = vec![live];
    let exhausted = serving.grow_decode_pages(&mut lives);
    assert!(
        exhausted.is_empty(),
        "kv pool has headroom to grow page 146"
    );
    assert_eq!(
        lives[0].pages.len(),
        146,
        "grow_decode_pages must lease page 146 before Narrow Round 2 so page_tables[slot, 145] != -1"
    );
    // Belt-and-suspenders: even if `live.generated` were stale/reset to the post-restore
    // device counter, `lane_committed` must still read `sidecar.lane.consumed - ids.len()`.
    lives[0].generated = 2;
    assert_eq!(
        crate::serve::width::lane_committed(&lives[0]),
        wide_emitted + 2
    );
    assert_eq!(serving.lane_pages_needed(&lives[0]), 146);
}

#[test]
fn wide_to_narrow_and_narrow_join_align_owner_and_peer_generation_above_prior_epoch() {
    // Bug #2 regression: when a Wide lane on slot 0 (with `old_gen = 5`) migrates or joins
    // onto a fresh `narrow_slot` whose `dm.slot_epochs[narrow_slot] == 0`, `live.rs` must pass
    // the lane's prior generation as `min_existing` to `dm.alloc_slot_epoch(...)` so BOTH Owner
    // and Peers restore with the exact same strictly-greater generation (`6`), rather than
    // Peers restoring `1` while Owner rejects `1 <= 5` and restores `6`.
    let world = crate::rank_group::RankWorld::new(vec![0, 1]).expect("2-rank world");
    let contract = ember_core::ParallelismContract::dp_ep(
        2,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpExpertLayout::Interleaved,
        false,
    )
    .expect("DP2-EP2")
    .with_dp_ep_narrow_lanes(4)
    .expect("narrow lanes");
    world
        .install_parallelism(contract)
        .expect("install parallelism");
    let mut policy = DualModePolicy::for_narrow_lanes(2, 4);
    policy.enter_dwell_rounds = 1;
    policy.min_free_pages_per_peer = 0;
    let dm = Arc::new(DualModeWorldState::new(policy));
    let epoch_sync = world.dp_ep_epoch_sync();
    let test_menu = Arc::new(NarrowGraphMenu {
        width1_graphs: vec![(4, "narrow-speculative4x1".to_string())],
        has_narrow_prefill: true,
        ..Default::default()
    });
    let make_rank_report =
        |rank: usize, phase1_ready: bool| crate::dual_mode::live::DualModeRankReport {
            rank,
            free_pages: 256,
            pages_per_rank: 256,
            page_tokens: 16,
            lookahead_tokens: 8,
            slot_capacity: 8,
            phase1_ready,
            narrow_menu: Arc::clone(&test_menu),
            ..Default::default()
        };

    let make_lane_report =
        |rank: usize, uid: u64, slot: usize, gen: i64| crate::dual_mode::live::DualModeLaneReport {
            lane_id: dual_mode_lane_id(rank, uid),
            owner_rank: rank,
            slot,
            narrow_slot: None,
            generation: gen,
            consumed_tokens: 16,
            pending_token: Some(77),
            penalties_active: false,
            sampling: Some(ember_core::stage::Sampling::default()),
            budget: 64,
            eos_count: 1,
            grammar_mask: None,
            is_prefill: false,
            next_narrow_prefill: None,
            next_narrow_resume: None,
            next_wide_prefill_graph: None,
            mirrored_on_peers: false,
            is_spec_ready: true,
            is_dense_ready: false,
            spec_ceiling: 8,
            width_one: false,
            mask: None,
            block_digests: Arc::from([[uid as u8; 16]]),
            page_ids: vec![1],
        };

    // First widen the world (`> 4` lanes -> 5 lanes total).
    let widen_dec = std::thread::scope(|scope| {
        let h0 = scope.spawn(|| {
            let mut r = make_rank_report(0, false);
            r.lanes = (0..3)
                .map(|i| make_lane_report(0, 10 + i as u64, i, 5))
                .collect();
            dm.agree_step(0, r, Arc::clone(&epoch_sync)).unwrap()
        });
        let h1 = scope.spawn(|| {
            let mut r = make_rank_report(1, false);
            r.lanes = (0..2)
                .map(|i| make_lane_report(1, 20 + i as u64, i, 4))
                .collect();
            dm.agree_step(1, r, Arc::clone(&epoch_sync)).unwrap()
        });
        (h0.join().unwrap(), h1.join().unwrap())
    });
    assert!(matches!(
        widen_dec.0.as_ref(),
        DualModeStepDecision::WidenImmediate { .. }
    ));

    // Now drop to 2 active lanes (one on Rank 0 slot 0 gen=5, one on Rank 1 slot 0 gen=4).
    // One of them must relocate to fresh `narrow_slot = 1` (`slot_epochs[1] == 0`).
    let mut commit_decision = None;
    let mut phase1_ready = false;
    for _ in 0..6 {
        let (d0, _) = std::thread::scope(|scope| {
            let h0 = scope.spawn(|| {
                let mut r = make_rank_report(0, phase1_ready);
                r.lanes = vec![make_lane_report(0, 10, 0, 5)];
                dm.agree_step(0, r, Arc::clone(&epoch_sync)).unwrap()
            });
            let h1 = scope.spawn(|| {
                let mut r = make_rank_report(1, phase1_ready);
                r.lanes = vec![make_lane_report(1, 20, 0, 4)];
                dm.agree_step(1, r, Arc::clone(&epoch_sync)).unwrap()
            });
            (h0.join().unwrap(), h1.join().unwrap())
        });
        match d0.as_ref() {
            DualModeStepDecision::BeginPhase1Mirror { .. } => {
                phase1_ready = true;
            }
            DualModeStepDecision::CommitWideToNarrow { .. } => {
                commit_decision = Some(d0);
                break;
            }
            _ => {}
        }
    }
    let dec = commit_decision.expect("expected CommitWideToNarrow decision");
    let DualModeStepDecision::CommitWideToNarrow {
        plan,
        live_lanes,
        sampler_meta,
        ..
    } = dec.as_ref()
    else {
        unreachable!()
    };
    let lane0_id = dual_mode_lane_id(0, 10);
    let lane1_id = dual_mode_lane_id(1, 20);
    let meta0 = sampler_meta
        .iter()
        .find(|m| m.lane_id == lane0_id)
        .expect("lane0 meta");
    let meta1 = sampler_meta
        .iter()
        .find(|m| m.lane_id == lane1_id)
        .expect("lane1 meta");
    assert!(
        meta0.generation > 5,
        "CommitWideToNarrow meta0.generation ({}) must strictly exceed prior gen 5",
        meta0.generation
    );
    assert!(
        meta1.generation > 4,
        "CommitWideToNarrow meta1.generation ({}) must strictly exceed prior gen 4",
        meta1.generation
    );

    // Run `commit_rank_phase2` on both ranks and verify Owner and Peer agree on exact generation!
    let make_serving = |rank: usize| {
        let mut s = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig {
                page_tokens: 16,
                ..Default::default()
            },
            rank,
            &world,
        );
        s.generation = 1;
        s.max_batch = 8;
        s.page_tokens = 16;
        s.state_block_rows = 1;
        s.slot_lo = 40;
        s.slot_hi = 63;
        s.snapshot_row_lo = 40;
        for (name, kind) in [
            ("snapshot1", crate::contract_stage::kind::SNAPSHOT),
            ("restore1", crate::contract_stage::kind::RESTORE),
        ] {
            s.contracts.model.graphs.push(ember_core::GraphContract {
                name: name.to_string(),
                kind,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                pending_token: None,
                inputs: Vec::new(),
            });
        }
        s
    };
    let ((r0_own_gen, r0_peer1_gen), (r1_own_gen, r1_peer0_gen)) = std::thread::scope(|scope| {
        let h0 = scope.spawn(|| {
            let mut s0 = make_serving(0);
            let (conn, _c) = crate::serve::tests::deferred_pair();
            let mut live0 = crate::serve::tests::test_live(conn);
            live0.lane_uid = 10;
            live0.slot = 0;
            live0.state_slot = s0.live_state_slot(0);
            live0.resume.generation = 5;
            live0.ids = Arc::new(vec![1u32; 16]);
            live0.pages = vec![1];
            live0.pending = 77;
            let mut e0 = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
            let mut lives0 = vec![live0];
            s0.commit_rank_phase2(&mut e0, None, plan, live_lanes, sampler_meta, &mut lives0)
                .expect("rank 0 phase2");
            (
                lives0[0].resume.generation,
                e0.mirrors.get(&lane1_id).map(|m| m.generation),
            )
        });
        let h1 = scope.spawn(|| {
            let mut s1 = make_serving(1);
            let (conn, _c) = crate::serve::tests::deferred_pair();
            let mut live1 = crate::serve::tests::test_live(conn);
            live1.lane_uid = 20;
            live1.slot = 0;
            live1.state_slot = s1.live_state_slot(0);
            live1.resume.generation = 4;
            live1.ids = Arc::new(vec![1u32; 16]);
            live1.pages = vec![1];
            live1.pending = 77;
            let mut e1 = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
            let mut lives1 = vec![live1];
            s1.commit_rank_phase2(&mut e1, None, plan, live_lanes, sampler_meta, &mut lives1)
                .expect("rank 1 phase2");
            (
                lives1[0].resume.generation,
                e1.mirrors.get(&lane0_id).map(|m| m.generation),
            )
        });
        (h0.join().unwrap(), h1.join().unwrap())
    });
    assert_eq!(
        Some(r0_own_gen),
        r1_peer0_gen,
        "lane 0 owner generation ({r0_own_gen}) must equal peer mirror generation ({r1_peer0_gen:?})"
    );
    assert_eq!(
        Some(r1_own_gen),
        r0_peer1_gen,
        "lane 1 owner generation ({r1_own_gen}) must equal peer mirror generation ({r0_peer1_gen:?})"
    );

    // Also verify `NarrowJoin` advances strictly past `announcement.generation` on a fresh narrow slot.
    let join_dec = std::thread::scope(|scope| {
        let h0 = scope.spawn(|| {
            let mut r = make_rank_report(0, false);
            r.lanes = vec![crate::dual_mode::live::DualModeLaneReport {
                narrow_slot: Some(0),
                mirrored_on_peers: true,
                ..make_lane_report(0, 10, 0, r0_own_gen)
            }];
            r.new_joins.push(NarrowJoinAnnouncement {
                lane_id: dual_mode_lane_id(0, 30),
                owner_rank: 0,
                owner_local_slot: 0,
                generation: 9,
                prompt_tokens: Arc::new(vec![1u32; 16]),
                prompt_blocks: Arc::from([]),
                owner_local_prefix_len: 0,
                owner_local_snapshot_row: None,
                owner_local_prefix_pages: Vec::new(),
                owner_exact_resume: false,
                sampling: ember_core::stage::Sampling::default(),
                budget: 32,
                eos_count: 1,
                penalties_active: false,
                is_mtp: true,
                has_narrow_prefill: true,
                grammar_mask: None,
            });
            dm.agree_step(0, r, Arc::clone(&epoch_sync)).unwrap()
        });
        let h1 = scope.spawn(|| {
            let mut r = make_rank_report(1, false);
            r.lanes = vec![crate::dual_mode::live::DualModeLaneReport {
                narrow_slot: Some(1),
                mirrored_on_peers: true,
                ..make_lane_report(1, 20, 1, r1_own_gen)
            }];
            dm.agree_step(1, r, Arc::clone(&epoch_sync)).unwrap()
        });
        (h0.join().unwrap(), h1.join().unwrap())
    });
    match join_dec.0.as_ref() {
        DualModeStepDecision::NarrowJoin { assignments, .. } => {
            assert_eq!(assignments.len(), 1);
            assert!(
                assignments[0].narrow_generation > 9,
                "NarrowJoin narrow_generation ({}) must strictly exceed announcement.generation 9",
                assignments[0].narrow_generation
            );
        }
        other => panic!("expected NarrowJoin, got {other:?}"),
    }

    // Also verify `NarrowMirrorSingleLane` advances strictly past `lane.generation` on a fresh slot.
    let mirror_dec = std::thread::scope(|scope| {
        let h0 = scope.spawn(|| {
            let mut r = make_rank_report(0, false);
            r.lanes = vec![
                crate::dual_mode::live::DualModeLaneReport {
                    narrow_slot: Some(0),
                    mirrored_on_peers: true,
                    ..make_lane_report(0, 10, 0, r0_own_gen)
                },
                crate::dual_mode::live::DualModeLaneReport {
                    narrow_slot: Some(3),
                    mirrored_on_peers: false,
                    ..make_lane_report(0, 40, 3, 12)
                },
            ];
            dm.agree_step(0, r, Arc::clone(&epoch_sync)).unwrap()
        });
        let h1 = scope.spawn(|| {
            let mut r = make_rank_report(1, false);
            r.lanes = vec![crate::dual_mode::live::DualModeLaneReport {
                narrow_slot: Some(1),
                mirrored_on_peers: true,
                ..make_lane_report(1, 20, 1, r1_own_gen)
            }];
            dm.agree_step(1, r, Arc::clone(&epoch_sync)).unwrap()
        });
        (h0.join().unwrap(), h1.join().unwrap())
    });
    match mirror_dec.0.as_ref() {
        DualModeStepDecision::NarrowMirrorSingleLane { sampler_meta, .. } => {
            assert!(
                sampler_meta.generation > 12,
                "NarrowMirrorSingleLane generation ({}) must strictly exceed lane.generation 12",
                sampler_meta.generation
            );
        }
        other => panic!("expected NarrowMirrorSingleLane, got {other:?}"),
    }
}

#[test]
fn build_narrow_graph_menu_disables_packed_mask_split_verifiers_when_masks_absent() {
    // Bug #3 regression (`EMBER_MTP_SPLIT=0` control `c103475`):
    // When a package declares `packed_grammar_mask` (zero-initialized on device) and
    // `self.packed_masks` is `None`, launching `narrow-packed-verify*` reads an all-zero mask
    // and fails with `device error 1` (`INVALID_DISTRIBUTION`). `build_narrow_graph_menu` must
    // exclude split pairs when `packed_grammar_mask` is declared but `packed_masks` is `None`,
    // while keeping `width1_graphs` usable and keeping split pairs whenever masks are active
    // or the package does not declare `packed_grammar_mask`.
    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    let mut serving = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig {
            page_tokens: 128,
            ..Default::default()
        },
        0,
        &world,
    );
    let mut narrow_inputs: Vec<ember_core::ContractInput> = crate::mtp_serve::REQUIRED_INPUTS
        .iter()
        .filter(|r| matches!(r.source, 15 | 2 | 3 | 4 | 6 | 29) || r.buffer == "page_tables")
        .map(|r| ember_core::ContractInput {
            name: r.buffer.to_string(),
            source: r.source,
            indexing: r.indexing,
            value_offset: 0,
            padding: r.padding,
            tensor: None,
        })
        .collect();
    narrow_inputs.push(ember_core::ContractInput {
        name: ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER.to_string(),
        source: ember_core::contract::SPECULATIVE_PREFIX_LIMIT,
        indexing: 2,
        value_offset: 0,
        padding: 0,
        tensor: None,
    });
    let mut narrow_model = serving.contracts.model.clone();
    narrow_model.version = 6;
    narrow_model.cache = ember_core::CacheContract {
        page_tokens: 128,
        page_tables: vec![ember_core::PageTableView {
            buffer: "page_tables".to_string(),
            page_offset: 0,
        }],
        regions: 1,
    };
    narrow_model.graphs = [
        "narrow-packed-proposal24x8-drafts7",
        "narrow-packed-verify24x8-drafts7-tokens25",
        "narrow-speculative24x1",
    ]
    .iter()
    .map(|name| ember_core::GraphContract {
        name: (*name).to_string(),
        kind: crate::contract_stage::kind::SPECULATIVE,
        state_rows_per_request: 2,
        draft_cursor_lag: Some(0),
        pending_token: None,
        inputs: narrow_inputs.clone(),
    })
    .collect();
    let narrow_cat = match crate::mtp_serve::SpeculativeCatalog::classify_narrow(&narrow_model) {
        crate::mtp_serve::PackageEligibility::Eligible(c) => {
            c.with_sampler(crate::mtp_serve::SpecSampler::VocabularyUnfiltered)
        }
        other => panic!("expected Eligible narrow catalog, got {other:?}"),
    };
    serving.narrow_mtp_catalog = Some(narrow_cat);
    serving.packed_masks = None;

    // 1. Package without `packed_grammar_mask`: split pairs stay enabled even with `packed_masks = None`.
    let menu_unmasked_pkg = serving.build_narrow_graph_menu();
    assert_eq!(menu_unmasked_pkg.split_pairs.len(), 1);
    assert_eq!(menu_unmasked_pkg.width1_graphs.len(), 1);

    // 2. Package WITH `packed_grammar_mask` buffer declared and `packed_masks = None` (`EMBER_MTP_SPLIT=0`):
    //    split pairs MUST be excluded, while `width1_graphs` remains available.
    let plan = ember_core::LoadPlan {
        reservations: Vec::new(),
        allocations: Vec::new(),
        model_bytes: 0,
        stored_bytes: 0,
        modules: 0,
        kernels: 0,
        graphs: 0,
        concurrency: 0,
        state_pool_bytes: 0,
        scheduler_buffers: 1,
        buffers: vec![ember_core::plan::BufferBinding {
            name: "packed_grammar_mask".to_string(),
            capacity: 64 * 8 * 4040 * 4,
            dtype: "u32".to_string(),
            shape: vec![64, 8, 4040],
            device: Some("scratch".to_string()),
            offset: Some(0),
            arena_selector: None,
        }],
        violations: Vec::new(),
        notes: Vec::new(),
    };
    serving.plan_override = Some(plan);
    let menu_masks_off = serving.build_narrow_graph_menu();
    assert!(
        menu_masks_off.split_pairs.is_empty(),
        "narrow split verifiers reading packed_grammar_mask must be excluded when packed_masks is None"
    );
    assert_eq!(
        menu_masks_off.width1_graphs.len(),
        1,
        "width-1 narrow speculative fallback must remain available"
    );

    // 3. Package WITH `packed_grammar_mask` AND `packed_masks = Some(...)`: split pairs active!
    let words = usize::try_from(serving.tokenizer.id_space().div_ceil(32).max(1)).unwrap();
    let layout = crate::packed_mask_contract::Layout {
        drafts_va: 0x1000,
        mask_va: 0x2000,
        batch: 64,
        depth: 7,
        width: 8,
        words,
    };
    serving.packed_masks = crate::serve::mtp::packed_mask::PackedMasks::for_boot(
        Some(layout),
        true,
        &serving.tokenizer,
    )
    .expect("construct PackedMasks");
    let menu_masks_on = serving.build_narrow_graph_menu();
    assert_eq!(
        menu_masks_on.split_pairs.len(),
        1,
        "narrow split verifiers must stay enabled when packed_masks is active"
    );
}

#[allow(clippy::too_many_arguments)]
fn make_transfer_test_cached_entry(
    slot: i64,
    seq: u64,
    last_used: u64,
    tokens: Vec<u32>,
    pages: Vec<i32>,
    lease: Option<ember_core::PageLease>,
    parent: Option<i64>,
    reply: bool,
) -> crate::serve::CachedPrefix {
    use crate::prefix_cache::{PackageIdentity, PrefixIdentity, RenderIdentity, StateArm};
    let stored_pages = pages.len();
    crate::serve::CachedPrefix {
        key: PackageIdentity::new(PrefixIdentity {
            tokens: tokens.into(),
            render: RenderIdentity {
                style: 0,
                thinking: false,
            },
            images: Vec::new(),
            page_tokens: 16,
        }),
        slot,
        page_base: 0,
        pages,
        lease,
        stored_pages,
        page_count: stored_pages.max(1),
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: None,
        writer: None,
        seq,
        last_used,
        last_active_ms: 0,
        arm: StateArm::Speculative,
        chain: None,
        link: Some(crate::serve::ChainLink {
            parent,
            reply,
            stored_alloc: seq,
            stored_turns: seq,
            had_child: false,
            shared_or_forked: false,
            reused: false,
        }),
    }
}

#[test]
fn transfer_snapshot_row_demotes_parent_hot_rows_to_overflow_and_prunes_parked_checkpoints() {
    use crate::serve::snapshot_overflow::{RowCopyProbe, SnapshotOverflow};
    use std::sync::Mutex;

    struct RecordingProbe {
        pool_base: u64,
        copies: Arc<Mutex<Vec<(u64, u64, usize)>>>,
    }
    impl RowCopyProbe for RecordingProbe {
        fn pool_base(&self) -> u64 {
            self.pool_base
        }
        fn copy_row(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
            self.copies.lock().unwrap().push((dst, src, bytes));
            Ok(())
        }
    }

    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    let mut serving = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig {
            page_tokens: 16,
            ..Default::default()
        },
        0,
        &world,
    );
    serving.page_tokens = 16;
    serving.max_batch = 64;
    serving.state_block_rows = 1;
    // Hot ring [65..=68], carved reply transfer row 69, virtual overflow rows 70..=77.
    serving.slot_lo = 65;
    serving.slot_hi = 68;
    serving.snapshot_row_lo = 65;
    serving.snapshot_pages = vec![0..0; 5];
    serving.reserved_snapshots.insert(69);
    let mut tier = SnapshotOverflow::new(8, 8, 69, &[69], 64).expect("overflow tier");
    tier.attach_va(0x5000_0000);
    serving.overflow = Some(tier);
    let copies = Arc::new(Mutex::new(Vec::new()));
    serving.row_copy_probe = Some(std::rc::Rc::new(RecordingProbe {
        pool_base: 0x1000_0000,
        copies: Arc::clone(&copies),
    }));

    // C256 steady-state shape: EVERY hot-tier row 65..=68 holds an exact checkpoint
    // whose `--reply-continue` reply leaf resides in the overflow tier (70..=73).
    // Thus 0 free hot rows exist and 100% of hot rows are in `parent_slots`.
    for (idx, hot_slot) in (65..=68i64).enumerate() {
        let base_tok = (idx as u32 + 1) * 1000;
        let prompt_toks: Vec<u32> = (0..32u32).map(|k| base_tok + k).collect();
        let reply_toks: Vec<u32> = (0..40u32).map(|k| base_tok + k).collect();
        let mut parent = make_transfer_test_cached_entry(
            hot_slot,
            (idx as u64) * 2 + 1,
            (idx as u64 + 1) * 10,
            prompt_toks,
            vec![(idx as i32) * 4, (idx as i32) * 4 + 1],
            None,
            None,
            false,
        );
        // Pin row 65 (`in_use = true`) to verify pinned hot parents are never demoted.
        if hot_slot == 65 {
            parent.in_use = true;
        }
        let reply_child = make_transfer_test_cached_entry(
            70 + idx as i64,
            (idx as u64) * 2 + 2,
            (idx as u64 + 1) * 10 + 1,
            reply_toks,
            vec![(idx as i32) * 4, (idx as i32) * 4 + 1],
            None,
            Some(hot_slot),
            true,
        );
        serving.cached.push_back(parent);
        serving.cached.push_back(reply_child);
    }

    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        4, 24,
    )));
    let mut epoch = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
    serving.sync_parked_checkpoints_to_dual_mode(&mut epoch);
    assert_eq!(
        dm.parked_checkpoint_count(),
        8,
        "all 4 hot rows and 4 backed virtual overflow rows initially parked in DualModeWorldState"
    );

    // 1. First transfer allocation must demote LRU idle hot parent 66 (skipping pinned 65)
    //    into free overflow row 74, rekey child 71's parent to 74, keep all 8 entries intact,
    //    retire physical row 66, and publish virtual row 74 in DualModeWorldState.
    let row1 = serving
        .alloc_dual_mode_transfer_snapshot_row(&[], &mut epoch, &[], Some(70))
        .expect("saturated hot parent ring with overflow must demote LRU idle parent row 66");
    assert_eq!(row1, 66);
    assert!(serving.reserved_snapshots.contains(&66));
    assert_eq!(
        serving.cached.len(),
        8,
        "demotion preserves every cached checkpoint without eviction"
    );
    assert_eq!(
        copies.lock().unwrap().len(),
        1,
        "overflow_copy must run once to demote hot row 66"
    );
    let demoted_parent = serving
        .cached
        .iter()
        .find(|e| e.seq == 3)
        .expect("demoted parent retained");
    assert_eq!(
        demoted_parent.slot, 74,
        "hot row 66 moved to first free overflow slot 74"
    );
    let rekeyed_child = serving
        .cached
        .iter()
        .find(|e| e.slot == 71)
        .expect("reply child retained");
    assert_eq!(
        rekeyed_child.parent_slot(),
        Some(74),
        "overflow reply child must be rekeyed to parent's new virtual slot 74"
    );
    assert_eq!(
        dm.try_retire_parked_slot_for_eviction(0, 66),
        crate::dual_mode::checkpoint_index::EvictionRetireOutcome::NotRegistered,
        "demoted physical hot row 66 must be retired from DualModeWorldState"
    );
    assert_eq!(dm.parked_checkpoint_count(), 8);

    // 2. Burst of 2 more allocations demotes 67 and 68 in LRU order.
    let row2 = serving
        .alloc_dual_mode_transfer_snapshot_row(&[], &mut epoch, &[], Some(70))
        .expect("second allocation demotes hot parent 67");
    let row3 = serving
        .alloc_dual_mode_transfer_snapshot_row(&[], &mut epoch, &[], Some(70))
        .expect("third allocation demotes hot parent 68");
    assert_eq!((row2, row3), (67, 68));
    assert_eq!(serving.cached.len(), 8);
    assert_eq!(
        dm.try_retire_parked_slot_for_eviction(0, 67),
        crate::dual_mode::checkpoint_index::EvictionRetireOutcome::NotRegistered
    );
    assert_eq!(
        dm.try_retire_parked_slot_for_eviction(0, 68),
        crate::dual_mode::checkpoint_index::EvictionRetireOutcome::NotRegistered
    );
    assert_eq!(dm.parked_checkpoint_count(), 8);

    // 3. Only pinned row 65 remains: 4th allocation must fail closed without touching row 65.
    let err = serving
        .alloc_dual_mode_transfer_snapshot_row(&[], &mut epoch, &[], Some(70))
        .expect_err("pinned hot row 65 must never be demoted or evicted");
    assert!(format!("{err:#}").contains("no conflict-free transfer snapshot row"));
    assert!(serving.cached.iter().any(|e| e.slot == 65 && e.in_use));

    serving.release_dual_mode_transfer_snapshot_rows(&[row1, row2, row3]);
    assert!(serving.reserved_snapshots.contains(&69));
    assert!(!serving.reserved_snapshots.contains(&66));
    assert!(!serving.reserved_snapshots.contains(&67));
    assert!(!serving.reserved_snapshots.contains(&68));
}

#[test]
fn transfer_snapshot_row_reclaims_interior_and_outside_reply_pair_without_overflow() {
    let world = crate::rank_group::RankWorld::new(vec![0, 1]).expect("world");
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 8,
    )));
    let mut epoch = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());

    // Subcase A: Interior merge without overflow when the sole leaf is pinned (`in_use`).
    {
        let mut s = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig {
                page_tokens: 16,
                ..Default::default()
            },
            0,
            &world,
        );
        s.page_tokens = 16;
        s.max_batch = 64;
        s.state_block_rows = 1;
        s.slot_lo = 65;
        s.slot_hi = 68;
        s.snapshot_row_lo = 65;
        s.snapshot_pages = vec![0..0; 4];
        let pool = ember_core::PagePool::new(32);
        let l65 = pool.lease(1).unwrap();
        let l66 = pool.lease(1).unwrap();
        let l67 = pool.lease(1).unwrap();
        let l68 = pool.lease(1).unwrap();
        let p65 = l65.pages()[0] as i32;
        let p66 = l66.pages()[0] as i32;
        let p67 = l67.pages()[0] as i32;
        let p68 = l68.pages()[0] as i32;
        s.kv_pool = Some(pool);

        // Chain: head(65) -> branch_root(66) -> interior(67, idle) -> leaf(68, in_use).
        s.cached.push_back(make_transfer_test_cached_entry(
            65,
            1,
            1,
            (0..16).collect(),
            vec![p65],
            Some(l65),
            None,
            false,
        ));
        s.cached.push_back(make_transfer_test_cached_entry(
            66,
            2,
            2,
            (0..32).collect(),
            vec![p65, p66],
            Some(l66),
            Some(65),
            false,
        ));
        s.cached.push_back(make_transfer_test_cached_entry(
            67,
            3,
            3,
            (0..48).collect(),
            vec![p65, p66, p67],
            Some(l67),
            Some(66),
            false,
        ));
        let mut leaf = make_transfer_test_cached_entry(
            68,
            4,
            4,
            (0..64).collect(),
            vec![p65, p66, p67, p68],
            Some(l68),
            Some(67),
            false,
        );
        leaf.in_use = true;
        s.cached.push_back(leaf);

        let row = s
            .alloc_dual_mode_transfer_snapshot_row(&[], &mut epoch, &[], Some(69))
            .expect("must merge idle interior 67 into pinned leaf 68");
        assert_eq!(row, 67);
        let surviving_leaf = s
            .cached
            .iter()
            .find(|e| e.slot == 68)
            .expect("pinned leaf preserved");
        assert_eq!(
            surviving_leaf.parent_slot(),
            Some(66),
            "merged leaf must relink to interior's parent 66"
        );
        assert_eq!(
            surviving_leaf.lease.as_ref().unwrap().pages().len(),
            2,
            "merged leaf must absorb interior 67's KV page lease"
        );
    }

    // Subcase B: Outside reply leaf pair (overflow disabled/unavailable, hot parent's sole
    // child is an idle reply leaf outside `[65..=66]`).
    {
        let mut s = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig {
                page_tokens: 16,
                ..Default::default()
            },
            0,
            &world,
        );
        s.page_tokens = 16;
        s.max_batch = 64;
        s.state_block_rows = 1;
        s.slot_lo = 65;
        s.slot_hi = 66;
        s.snapshot_row_lo = 65;
        s.snapshot_pages = vec![0..0; 2];
        s.reserved_snapshots.insert(65);
        s.cached.push_back(make_transfer_test_cached_entry(
            66,
            1,
            10,
            (0..32).collect(),
            vec![0, 1],
            None,
            None,
            false,
        ));
        s.cached.push_back(make_transfer_test_cached_entry(
            70,
            2,
            11,
            (0..40).collect(),
            vec![0, 1],
            None,
            Some(66),
            true,
        ));

        let row = s
            .alloc_dual_mode_transfer_snapshot_row(&[], &mut epoch, &[], Some(67))
            .expect("must retire outside reply leaf 70 and reclaim parent hot row 66");
        assert_eq!(row, 66);
        assert!(s.cached.is_empty());
    }

    // Subcase C: Reply leaf in hot ring is displaced before an older exact leaf.
    {
        let mut s = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig {
                page_tokens: 16,
                ..Default::default()
            },
            0,
            &world,
        );
        s.page_tokens = 16;
        s.max_batch = 64;
        s.state_block_rows = 1;
        s.slot_lo = 65;
        s.slot_hi = 66;
        s.snapshot_row_lo = 65;
        s.snapshot_pages = vec![0..0; 2];
        s.cached.push_back(make_transfer_test_cached_entry(
            65,
            1,
            1,
            (0..32).collect(),
            vec![0, 1],
            None,
            None,
            false,
        ));
        s.cached.push_back(make_transfer_test_cached_entry(
            66,
            2,
            99,
            (0..40).collect(),
            vec![2, 3],
            None,
            None,
            true,
        ));

        let row = s
            .alloc_dual_mode_transfer_snapshot_row(&[], &mut epoch, &[], Some(67))
            .expect("must prefer reply leaf 66 over exact leaf 65");
        assert_eq!(row, 66);
        assert!(s.cached.iter().any(|e| e.slot == 65));
    }
}

#[test]
fn transfer_snapshot_row_demotes_inside_ring_bounds_even_when_lower_slot_is_free() {
    use crate::serve::snapshot_overflow::SnapshotOverflow;

    let world = crate::rank_group::RankWorld::new(vec![0, 1]).expect("world");
    let mut serving = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig {
            page_tokens: 16,
            ..Default::default()
        },
        0,
        &world,
    );
    serving.page_tokens = 16;
    serving.max_batch = 64;
    serving.state_block_rows = 1;
    // `slot_lo = 10` leaves rows 10..64 free outside `[ring_lo=65..=ring_hi=66]`.
    // A naive `demote_for_room()` would early-return on `free_ring_row() == Some(10)`.
    serving.slot_lo = 10;
    serving.slot_hi = 66;
    serving.snapshot_row_lo = 10;
    serving.snapshot_pages = vec![0..0; 58];
    serving.reserved_snapshots.insert(67);
    let mut tier = SnapshotOverflow::new(4, 4, 67, &[67], 64).expect("overflow tier");
    tier.attach_va(0x6000_0000);
    serving.overflow = Some(tier);

    for (idx, hot_slot) in (65..=66i64).enumerate() {
        let base_tok = (idx as u32 + 1) * 500;
        serving.cached.push_back(make_transfer_test_cached_entry(
            hot_slot,
            idx as u64 * 2 + 1,
            idx as u64 + 10,
            (0..32u32).map(|k| base_tok + k).collect(),
            vec![idx as i32 * 2, idx as i32 * 2 + 1],
            None,
            None,
            false,
        ));
        serving.cached.push_back(make_transfer_test_cached_entry(
            68 + idx as i64,
            idx as u64 * 2 + 2,
            idx as u64 + 20,
            (0..40u32).map(|k| base_tok + k).collect(),
            vec![idx as i32 * 2, idx as i32 * 2 + 1],
            None,
            Some(hot_slot),
            true,
        ));
    }

    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 8,
    )));
    let mut epoch = DualModeEpochState::new(dm, NarrowGraphMenu::default());
    let row = serving
        .alloc_dual_mode_transfer_snapshot_row(&[], &mut epoch, &[], Some(68))
        .expect("must demote inside [65..=66] despite free slot 10 below ring_lo");
    assert_eq!(row, 65);
    assert!(serving.reserved_snapshots.contains(&65));
}

#[test]
fn apply_narrow_joins_succeeds_under_c256_saturated_hot_parent_ring_with_overflow() {
    use crate::dual_mode::transfer::test_vram::MockVramPeerBackend;
    use crate::dual_mode::transfer::{PeerRankMemory, PeerRowPool};
    use crate::serve::snapshot_overflow::SnapshotOverflow;
    use crate::session::KvPlane;

    let world = make_dp_ep_world(2);
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 8,
    )));
    let row_stride = 128usize;
    // Physical state pool has rows 0..=16: live slots 1..=8, hot ring 9..=11,
    // carved transfer row 12, virtual overflow rows 13..=18 (above slot_hi=11).
    for r in 0..2usize {
        let base = ((r as u64) + 1) << 36;
        dm.register_peer_memory(PeerRankMemory {
            rank: r,
            context: 0xF000 + r as u64,
            kv_planes: vec![KvPlane::single_segment(base + 0x0100_0000, 64, 128)],
            state_pool: PeerRowPool {
                base_va: base + 0x2000_0000,
                row_stride: row_stride as u64,
                rows: 13,
            },
            state_block_rows: 1,
            histogram_pool: None,
        })
        .expect("register peer memory");
    }
    let table = dm.peer_memory_table().expect("peer table");
    let vram = Arc::new(MockVramPeerBackend::from_memory(&table));
    dm.install_test_backend(Arc::clone(&vram));

    // Stamp Rank 0's row 9 (`0xA9`) and Rank 1's row 10 (`0xB7`) as cross-rank hydration sources.
    let (r0_va, r0_ctx, _) = table.state_row_va(0, 9).unwrap();
    vram.write_bytes(r0_ctx, r0_va, &vec![0xA9u8; row_stride]);
    let (r1_va, r1_ctx, _) = table.state_row_va(1, 10).unwrap();
    vram.write_bytes(r1_ctx, r1_va, &vec![0xB7u8; row_stride]);

    let prompt0: Vec<u32> = (0..48u32).map(|i| 100 + i).collect();
    let prompt1: Vec<u32> = (0..48u32).map(|i| 200 + i).collect();
    // Rank 0 hydrates lane 0 from Rank 1 row 10 (needs a transfer row on Rank 0!).
    let mut assign0 = make_cross_rank_assignment(0, 1, 501, &prompt0, 32, 10, true, true);
    assign0.narrow_slot = 0;
    assign0.narrow_generation = 2;
    // Rank 1 hydrates lane 1 from Rank 0 row 9 (Rank 0 row 9 is concurrently read by Rank 1!).
    let mut assign1 = make_cross_rank_assignment(1, 0, 502, &prompt1, 32, 9, true, true);
    assign1.narrow_slot = 1;
    assign1.narrow_generation = 2;
    let assignments = vec![assign0, assign1];

    let (r0_restored, r1_restored, r0_cached_len) = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for r in 0..2usize {
            let dm = Arc::clone(&dm);
            let world = Arc::clone(&world);
            let table = Arc::clone(&table);
            let vram = Arc::clone(&vram);
            let assigns = assignments.clone();
            let my_prompt = if r == 0 {
                prompt0.clone()
            } else {
                prompt1.clone()
            };
            let my_uid = if r == 0 { 501 } else { 502 };
            handles.push(scope.spawn(move || {
                let mut s = make_cross_rank_test_serving(&world, r, true, true, true);
                s.slot_lo = 9;
                s.slot_hi = 11;
                s.snapshot_row_lo = 9;
                s.snapshot_pages = vec![0..0; 4];
                s.reserved_snapshots.insert(12);
                let mut tier =
                    SnapshotOverflow::new(6, 6, 12, &[12], row_stride as u64).expect("tier");
                tier.attach_va(0x7000_0000);
                s.overflow = Some(tier);

                // Saturate ALL 3 hot rows [9..=11] with parent exact checkpoints + overflow reply
                // children [13..=15], leaving 0 free hot rows and 0 non-parent hot rows.
                for (idx, hot_slot) in (9..=11i64).enumerate() {
                    let base_tok = (r as u32 + 1) * 10_000 + (idx as u32) * 100;
                    s.cached.push_back(make_transfer_test_cached_entry(
                        hot_slot,
                        (idx as u64) * 2 + 1,
                        (idx as u64 + 1) * 10,
                        (0..32u32).map(|k| base_tok + k).collect(),
                        vec![20 + idx as i32 * 2, 21 + idx as i32 * 2],
                        None,
                        None,
                        false,
                    ));
                    s.cached.push_back(make_transfer_test_cached_entry(
                        13 + idx as i64,
                        (idx as u64) * 2 + 2,
                        (idx as u64 + 1) * 10 + 1,
                        (0..40u32).map(|k| base_tok + k).collect(),
                        vec![20 + idx as i32 * 2, 21 + idx as i32 * 2],
                        None,
                        Some(hot_slot),
                        true,
                    ));
                }

                let (live, _client) =
                    make_shared_head_local_miss_lane(&mut s, my_uid, &my_prompt, 32, 12, false);
                let mut lives = vec![live];
                let mut epoch = DualModeEpochState::new(
                    Arc::clone(&dm),
                    NarrowGraphMenu {
                        has_narrow_prefill: true,
                        ..Default::default()
                    },
                );
                s.sync_parked_checkpoints_to_dual_mode(&mut epoch);
                s.apply_narrow_joins(&mut epoch, &assigns, &mut lives)
                    .expect("apply_narrow_joins must succeed on saturated hot parent ring");

                // Verify live state row received exact hydrated bytes from the sibling rank!
                let expected_slot = if r == 0 { 0usize } else { 1usize };
                let (dst_va, dst_ctx, len) = table.live_state_row_va(r, expected_slot).unwrap();
                let restored = vram.read_bytes(dst_ctx, dst_va, len);
                // On rank 0, row 9 (source for rank 1) must still be untouched at slot 9!
                if r == 0 {
                    assert!(
                        s.cached.iter().any(|e| e.slot == 9),
                        "source row 9 being read by rank 1 must not be demoted"
                    );
                }
                (restored, s.cached.len())
            }));
        }
        let (r0_bytes, r0_len) = handles.remove(0).join().expect("rank 0");
        let (r1_bytes, _) = handles.remove(0).join().expect("rank 1");
        (r0_bytes, r1_bytes, r0_len)
    });

    assert!(
        r0_restored.iter().all(|&b| b == 0xB7),
        "rank 0 must restore exact bytes 0xB7 from rank 1 row 10"
    );
    assert!(
        r1_restored.iter().all(|&b| b == 0xA9),
        "rank 1 must restore exact bytes 0xA9 from rank 0 row 9 without clobbering"
    );
    assert_eq!(r0_cached_len, 6, "no cached entries lost during demotion");
}

#[test]
fn transfer_snapshot_row_succeeds_when_both_hot_ring_and_overflow_tier_are_full() {
    use crate::serve::snapshot_overflow::SnapshotOverflow;

    let world = crate::rank_group::RankWorld::new(vec![0, 1]).expect("world");
    let mut serving = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig {
            page_tokens: 16,
            ..Default::default()
        },
        0,
        &world,
    );
    serving.page_tokens = 16;
    serving.max_batch = 64;
    serving.state_block_rows = 1;
    // 2 hot rows [65..=66], 1 carved transfer row 67, and ONLY 2 overflow rows [68..=69] —
    // BOTH tiers 100% full (every hot row is a parent of an overflow reply leaf).
    serving.slot_lo = 65;
    serving.slot_hi = 66;
    serving.snapshot_row_lo = 65;
    serving.snapshot_pages = vec![0..0; 3];
    serving.reserved_snapshots.insert(67);
    let mut tier = SnapshotOverflow::new(2, 2, 67, &[67], 64).expect("overflow tier");
    tier.attach_va(0x8000_0000);
    serving.overflow = Some(tier);

    for (idx, hot_slot) in (65..=66i64).enumerate() {
        let base_tok = (idx as u32 + 1) * 700;
        serving.cached.push_back(make_transfer_test_cached_entry(
            hot_slot,
            idx as u64 * 2 + 1,
            idx as u64 + 10,
            (0..32u32).map(|k| base_tok + k).collect(),
            vec![idx as i32 * 2, idx as i32 * 2 + 1],
            None,
            None,
            false,
        ));
        serving.cached.push_back(make_transfer_test_cached_entry(
            68 + idx as i64,
            idx as u64 * 2 + 2,
            idx as u64 + 20,
            (0..40u32).map(|k| base_tok + k).collect(),
            vec![idx as i32 * 2, idx as i32 * 2 + 1],
            None,
            Some(hot_slot),
            true,
        ));
    }

    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 8,
    )));
    let mut epoch = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
    serving.sync_parked_checkpoints_to_dual_mode(&mut epoch);
    assert_eq!(dm.parked_checkpoint_count(), 4);

    // Must retire the LRU overflow reply leaf (68), demote hot parent 65 into virtual slot 68,
    // reserve hot row 65, retire physical row 65, and keep surviving virtual/hot rows parked.
    let row = serving
        .alloc_dual_mode_transfer_snapshot_row(&[], &mut epoch, &[], Some(68))
        .expect(
            "full hot + full overflow must retire LRU overflow reply leaf and demote hot parent",
        );
    assert_eq!(row, 65);
    assert!(serving.reserved_snapshots.contains(&65));
    assert!(
        serving.cached.iter().any(|e| e.seq == 1 && e.slot == 68),
        "hot parent 65 must now reside in overflow virtual slot 68"
    );
    assert_eq!(
        dm.try_retire_parked_slot_for_eviction(0, 65),
        crate::dual_mode::checkpoint_index::EvictionRetireOutcome::NotRegistered,
        "demoted physical hot row 65 must be retired from parked checkpoints"
    );
    assert_eq!(dm.parked_checkpoint_count(), 3);
}

#[path = "dual_mode_step_narrow_tests.rs"]
mod narrow_tests;
