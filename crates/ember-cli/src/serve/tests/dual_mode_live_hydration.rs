use super::*;

#[test]
fn dual_mode_cross_rank_hydrated_owner_clears_ephemeral_prefix_fields_after_restore() {
    use crate::dual_mode::live::{
        dual_mode_lane_id, NarrowGraphMenu, NarrowJoinAnnouncement, NarrowJoinAssignment,
    };
    use crate::dual_mode::runtime::DualModeWorldState;
    use crate::dual_mode::{CheckpointHydrationPlan, DualModePolicy, PeerPageCopy};
    use crate::serve::dp_ep_wave::dual_mode_step::DualModeEpochState;

    // 2-rank world: rank 1 admits a request as a local cache MISS (`prefix_len == 0`),
    // cross-rank hydrates 32 tokens from rank 0's parked snapshot row 10, runs `restore1`,
    // and MUST reset `lane.resume.prefix_len = 0` and `lane.resume.prefix_slot = 0` so
    // `publish_lane_prefix` / `abandon_lane_prefix` settle its local MISS ticket cleanly!
    let world = crate::rank_group::RankWorld::new(vec![0, 1]).expect("2-rank world");
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 4,
    )));
    let lid = dual_mode_lane_id(1, 77);
    let assignment = NarrowJoinAssignment {
        announcement: NarrowJoinAnnouncement {
            lane_id: lid,
            owner_rank: 1,
            owner_local_slot: 0,
            generation: 1,
            prompt_tokens: Arc::new((0..48u32).collect()),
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
        },
        narrow_slot: 2,
        narrow_generation: 5,
        hydration: Some(CheckpointHydrationPlan {
            checkpoint_id: 99,
            source_rank: 0,
            hit_blocks: 2,
            hit_tokens: 32,
            prefix_reused_pages: 0,
            cached_page_binds: Vec::new(),
            page_copies: vec![
                PeerPageCopy {
                    lane_id: 99,
                    src_rank: 0,
                    dst_rank: 1,
                    block_index: 0,
                    src_page_id: 1,
                    bytes: 113_920,
                },
                PeerPageCopy {
                    lane_id: 99,
                    src_rank: 0,
                    dst_rank: 1,
                    block_index: 1,
                    src_page_id: 2,
                    bytes: 113_920,
                },
            ],
            snapshot_copies: 1,
            total_bytes: 3_271_680,
            bottleneck_bytes: 3_271_680,
            estimated_us: 122,
        }),
        hydration_src_snapshot_row: Some(10),
    };

    let make_rank = |rank: usize| {
        let mut s = sim4::sim::sim_serving(
            &SimConfig {
                page_tokens: 16,
                ..SimConfig::default()
            },
            rank,
            &world,
        );
        s.generation = 1;
        s.page_tokens = 16;
        s.max_batch = 4;
        s.state_block_rows = 4;
        s.slot_lo = 20;
        s.slot_hi = 28;
        s.contracts.model.graphs.push(synthetic_graph(
            "init1",
            crate::contract_stage::kind::INIT,
            1,
        ));
        s.contracts.model.graphs.push(synthetic_graph(
            "restore1",
            crate::contract_stage::kind::RESTORE,
            1,
        ));
        s.contracts.model.graphs.push(synthetic_graph(
            "prefill128",
            crate::contract_stage::kind::PREFILL,
            1,
        ));
        s.contracts.model.graphs.push(synthetic_graph(
            "narrow-prefill128",
            crate::contract_stage::kind::PREFILL,
            1,
        ));
        s.contracts.model.graphs.push(synthetic_graph(
            "narrow-terminal_prefill128",
            crate::contract_stage::kind::TERMINAL_PREFILL,
            1,
        ));
        s
    };

    let make_hooks = |rank: usize| Hooks {
        world: Arc::clone(&world),
        rank,
        ordinal: 0,
        launches: Arc::new(Mutex::new(Vec::new())),
        prefill_delay: Duration::ZERO,
        decode_delay: Arc::new(|_| Duration::ZERO),
        refuse_next_state: std::cell::Cell::new(false),
        perturbation: None,
        perturb_calls: std::cell::Cell::new(0),
        perturb_fired: Arc::new(AtomicBool::new(false)),
    };

    let (
        prefix_len_after,
        prefix_slot_after,
        slot_after,
        gen_after,
        suffix_start,
        unrelated_pinned,
    ) = std::thread::scope(|scope| {
        let h0 = scope.spawn(|| {
            let mut s0 = make_rank(0);
            s0.cached.push_back(crate::serve::CachedPrefix {
                key: crate::prefix_cache::PackageIdentity::new(
                    crate::prefix_cache::PrefixIdentity {
                        tokens: assignment.announcement.prompt_tokens[..32].into(),
                        render: crate::prefix_cache::RenderIdentity {
                            style: 0,
                            thinking: false,
                        },
                        images: Vec::new(),
                        page_tokens: 16,
                    },
                ),
                slot: 10,
                page_base: 0,
                stored_pages: 2,
                page_count: 2,
                pages: vec![1, 2],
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
            let mut e0 = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
            let mut lives0 = Vec::new();
            sim4::with_hooks(make_hooks(0), || {
                s0.apply_narrow_joins(&mut e0, std::slice::from_ref(&assignment), &mut lives0)
                    .expect("rank 0 apply_narrow_joins");
            });
        });
        let h1 = scope.spawn(|| {
            let mut s1 = make_rank(1);
            // Place an unrelated pinned `CachedPrefix` at slot 20 (the first transfer row).
            let mut unrelated = crate::serve::CachedPrefix {
                key: crate::prefix_cache::PackageIdentity::new(
                    crate::prefix_cache::PrefixIdentity {
                        tokens: (100..116u32).collect(),
                        render: crate::prefix_cache::RenderIdentity {
                            style: 0,
                            thinking: false,
                        },
                        images: Vec::new(),
                        page_tokens: 16,
                    },
                ),
                slot: 20,
                page_base: 0,
                stored_pages: 1,
                page_count: 1,
                pages: vec![0],
                lease: None,
                snapshot_pages: 0..0,
                in_use: true,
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
            };
            unrelated.claim_reader();
            s1.cached.push_back(unrelated);
            let (conn, _client) = crate::serve::tests::deferred_pair();
            let mut live1 = crate::serve::tests::test_live(conn);
            live1.lane_uid = 77;
            live1.slot = 0;
            live1.state_slot = s1.live_state_slot(0);
            live1.resume.generation = 1;
            live1.resume.prefix_len = 0;
            live1.resume.prefix_slot = 0;
            live1.ids = Arc::new((0..48u32).collect());
            live1.pages = vec![10, 11, 12];
            live1.budget = 32;
            let mut e1 = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
            let mut lives1 = vec![live1];
            sim4::with_hooks(make_hooks(1), || {
                s1.apply_narrow_joins(&mut e1, std::slice::from_ref(&assignment), &mut lives1)
                    .expect("rank 1 apply_narrow_joins");
            });
            let suffix_start = lives1[0]
                .mtp_prefill
                .as_ref()
                .and_then(|st| st.reports.get(st.next))
                .or_else(|| {
                    lives1[0]
                        .prefill
                        .as_ref()
                        .and_then(|st| st.reports.get(st.next))
                })
                .map(|r| r.prompt_start);
            // Abandoning the lane later must NOT release the unrelated CachedPrefix at row 20!
            s1.abandon_lane_prefix(&mut lives1[0]);
            let still_pinned = s1.cached[0].in_use && s1.cached[0].shared_readers == 1;
            (
                lives1[0].resume.prefix_len,
                lives1[0].resume.prefix_slot,
                lives1[0].slot,
                lives1[0].resume.generation,
                suffix_start,
                still_pinned,
            )
        });
        h0.join().expect("rank 0 thread");
        h1.join().expect("rank 1 thread")
    });

    assert_eq!(slot_after, 2, "owner must relocate to narrow_slot=2");
    assert_eq!(gen_after, 5, "owner must adopt narrow_generation=5");
    assert_eq!(
        prefix_len_after, 0,
        "cross-rank hydrated owner must clear ephemeral prefix_len after restore*"
    );
    assert_eq!(
        prefix_slot_after, 0,
        "cross-rank hydrated owner must clear ephemeral transfer prefix_slot after restore*"
    );
    assert_eq!(
        suffix_start,
        Some(32),
        "staged suffix prefill rung must still start at hit_tokens=32 after clearing ephemeral prefix fields"
    );
    assert!(
        unrelated_pinned,
        "abandon_lane_prefix after cross-rank hydration must not disturb an unrelated CachedPrefix entry"
    );
}

#[test]
fn dual_mode_steady_narrow_report_skips_transfer_clones_and_preserves_wide_meta() {
    use crate::dual_mode::live::{dual_mode_lane_id, NarrowGraphMenu};
    use crate::dual_mode::runtime::DualModeWorldState;
    use crate::dual_mode::DualModePolicy;
    use crate::serve::dp_ep_wave::dual_mode_step::DualModeEpochState;

    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        4, 8,
    )));
    let mut s = sim4::sim::sim_serving(
        &SimConfig {
            page_tokens: 16,
            ..SimConfig::default()
        },
        0,
        &world,
    );
    s.page_tokens = 16;

    let (conn, _client) = crate::serve::tests::deferred_pair();
    let mut live = crate::serve::tests::test_live(conn);
    live.lane_uid = 91;
    live.slot = 0;
    live.resume.generation = 2;
    live.ids = Arc::new((0..32u32).collect());
    live.pages = vec![5, 6];
    live.sampling.temperature = 0.6;
    let lid = dual_mode_lane_id(0, live.lane_uid);

    let mut epoch = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
    epoch.enrolled_lanes.insert(lid);
    epoch.mirrored_lanes.insert(lid);
    epoch.narrow_slots_by_lane.insert(lid, 0);

    // 1. Steady mirrored Narrow decode round: skips cloning `sampling`, `page_ids`, `block_digests`, `grammar_mask`.
    let mut lives = vec![live];
    let narrow_rep = s
        .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
        .expect("narrow report");
    assert_eq!(narrow_rep.lanes.len(), 1);
    assert!(narrow_rep.lanes[0].sampling.is_none());
    assert!(narrow_rep.lanes[0].page_ids.is_empty());
    assert!(narrow_rep.lanes[0].block_digests.is_empty());
    assert!(narrow_rep.lanes[0].grammar_mask.is_none());
    assert_eq!(narrow_rep.active_pages, 2);

    // 2. Un-mirrored Narrow lane (needs `NarrowMirrorSingleLane`) populates full transfer metadata.
    epoch.mirrored_lanes.remove(&lid);
    let unmirrored_rep = s
        .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
        .expect("unmirrored narrow report");
    assert!(unmirrored_rep.lanes[0].sampling.is_some());
    assert_eq!(unmirrored_rep.lanes[0].page_ids, vec![5, 6]);
    assert_eq!(unmirrored_rep.lanes[0].block_digests.len(), 2);

    // 3a. Pre-threshold steady Wide mode skips transfer clones.
    epoch.mirrored_lanes.insert(lid);
    dm.force_widen();
    assert!(!dm.needs_wide_transition_snapshot());
    let wide_steady_rep = s
        .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
        .expect("steady wide report");
    assert!(wide_steady_rep.lanes[0].sampling.is_none());
    assert!(wide_steady_rep.lanes[0].page_ids.is_empty());
    assert!(wide_steady_rep.lanes[0].block_digests.is_empty());

    // 3b. Wide transition boundary (`BeginPhase1Mirror` / `CommitWideToNarrow`) populates full transfer metadata.
    while !dm.needs_wide_transition_snapshot() {
        let _ = dm.observe_wave(crate::dual_mode::DualModeObservation {
            active_lanes: 1,
            active_fleet_pages: 2,
            pages_per_rank: 4096,
            min_peer_free_pages: 4000,
            pending_mirror_pages: 1,
        });
    }
    let wide_rep = s
        .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
        .expect("wide transition boundary report");
    assert!(wide_rep.lanes[0].sampling.is_some());
    assert_eq!(wide_rep.lanes[0].page_ids, vec![5, 6]);
    assert_eq!(wide_rep.lanes[0].block_digests.len(), 2);
}

#[test]
fn dual_mode_wide_to_narrow_commits_under_continuous_sub_threshold_turnover() {
    let _serial = fuzz_gate_serial();
    // Narrow cap = 2 (`enter_max_lanes = 2`, `leave_above_lanes = 2`).
    // Burst to C5 to force Wide mode, then keep 1 long anchor stream alive while
    // sending staggered sub-threshold turnover turns (<= 2 total concurrent) during
    // the Wide -> Narrow dwell and Phase-1 P2P window. The fleet must return to
    // Narrow cleanly with zero spurious newcomer mirror aborts.
    let harness = DualModeHarness::boot(DualModeHarnessOpts {
        narrow_lanes: Some(2),
        include_narrow_prefill: true,
        embed_narrow_graphs: true,
        max_batch: 8,
        continuous: true,
        mtp: true,
        decode_ms: 15,
        page_tokens: 16,
    });

    let port = harness.front_port;
    let anchor = std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(move || {
            http_post(
                port,
                "/v1/chat/completions",
                &chat_body(
                    "Long anchor agent turn staying active across burst and sub-threshold return.",
                    80,
                    true,
                ),
            )
        })
        .expect("spawn anchor");

    std::thread::sleep(Duration::from_millis(20));
    // Burst 4 short requests -> 5 active > 2 -> immediate Narrow -> Wide.
    let burst: Vec<_> = (0..4)
        .map(|i| {
            std::thread::Builder::new()
                .stack_size(16 * 1024 * 1024)
                .spawn(move || {
                    http_post(
                        port,
                        "/v1/chat/completions",
                        &chat_body(&format!("Burst turn {i} forcing Wide."), 2, false),
                    )
                })
                .expect("spawn burst")
        })
        .collect();
    for (i, h) in burst.into_iter().enumerate() {
        let (st, _, resp) = h.join().expect("burst join");
        assert_eq!(st, 200, "burst {i} failed: {resp}");
    }

    // While in Wide mode with only the 1 anchor active, fire 3 sequential
    // sub-threshold turns (total concurrency stays <= 2 = enter_max_lanes)
    // overlapping the dwell and Phase-1 P2P window.
    for i in 0..3 {
        let (st, _, resp) = http_post(
            port,
            "/v1/chat/completions",
            &chat_body(&format!("Sub-threshold returning turn {i}."), 4, false),
        );
        assert_eq!(st, 200, "sub-threshold turn {i} failed: {resp}");
        std::thread::sleep(Duration::from_millis(10));
    }

    let (st, _, anchor_resp) = anchor.join().expect("anchor join");
    assert_eq!(st, 200, "anchor failed: {anchor_resp}");
    assert!(
        anchor_resp.contains("data: [DONE]"),
        "anchor stream missing [DONE]: {anchor_resp}"
    );
    assert!(
        harness.world.abort_reason().is_none(),
        "world aborted under continuous turnover: {:?}",
        harness.world.abort_reason()
    );

    let logs = harness.snapshot_launches();
    assert_all_four_ranks_identical(&logs, "wide_to_narrow_continuous_turnover");
    let health = harness.health_json();
    assert!(
        health["dual_mode"]["stats"]["narrow_to_wide"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "expected Narrow -> Wide transition: {health}"
    );
    assert!(
        health["dual_mode"]["stats"]["wide_to_narrow"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "expected Wide -> Narrow return under sub-threshold turnover: {health}"
    );
    assert_eq!(
        health["dual_mode"]["stats"]["mirror_aborts"]
            .as_u64()
            .unwrap_or(u64::MAX),
        0,
        "sub-threshold newcomers must not trigger spurious Phase-1 mirror aborts: {health}"
    );

    harness.assert_sentinel_row0_intact();
    harness.shutdown();
}

#[test]
fn dual_mode_peer_block_cache_harvests_reuses_and_reclaims_warm_kv_pool_headroom() {
    use crate::dual_mode::live::{
        dual_mode_lane_id, DualModeOutcomeBatch, DualModeRankReport, DualModeStepDecision,
        NarrowGraphMenu, NarrowJoinAnnouncement,
    };
    use crate::dual_mode::runtime::{DualModeWorldState, NarrowStepOutcome};
    use crate::dual_mode::DualModePolicy;
    use crate::prefix_cache::{PackageIdentity, PrefixIdentity, RenderIdentity, StateArm};
    use crate::serve::dp_ep_wave::dual_mode_step::{DualModeEpochState, LiveMirror};
    use crate::session_cache::BlockChain;
    use ember_core::{KvHygiene, PagePool};
    use std::collections::BTreeSet;

    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        4, 8,
    )));
    let mut s = sim4::sim::sim_serving(
        &SimConfig {
            page_tokens: 16,
            ..SimConfig::default()
        },
        1, // follower rank 1
        &world,
    );
    s.page_tokens = 16;
    let pool = PagePool::with_hygiene(9, KvHygiene::Strict); // 8 usable pages (1..=8)
    s.kv_pool = Some(pool.clone());

    // 1. Seed a follower LiveMirror with 2 whole prompt blocks (32 tokens) + 1 partial tail (6 tokens)
    //    + 1 lookahead page = 4 leased pages total.
    let prompt: Vec<u32> = (0..38u32).map(|i| 100 + i).collect();
    let chain = BlockChain::new(16, [0u8; 32], &prompt);
    assert_eq!(chain.hashes().len(), 2);
    let mut pages = Vec::new();
    let mut leases = Vec::new();
    for _ in 0..4 {
        let lease = pool.lease(1).unwrap();
        pages.push(lease.pages()[0] as i32);
        leases.push(Some(lease));
    }
    assert_eq!(pool.free_pages(), 4);

    let lane_id = dual_mode_lane_id(0, 11);
    let mut epoch = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
    epoch.mirrors.insert(
        lane_id,
        LiveMirror {
            state_slot: 1,
            generation: 2,
            ids: Arc::new(prompt.clone()),
            sampling: ember_core::stage::Sampling::default(),
            budget: 32,
            eos_count: 0,
            consumed_tokens: 16, // 1 whole block consumed so far
            pending_token: -1,
            pages: pages.clone(),
            page_leases: leases,
            pinned_blocks: Vec::new(),
            prompt_blocks: Arc::from(chain.hashes().to_vec().into_boxed_slice()),
            block_digests: vec![chain.hashes()[0]],
            grammar_mask: None,
        },
    );

    // Finish step completes the remaining 22 tokens (crossing block 1) and retires cleanly:
    // blocks 0 and 1 harvest into `s.peer_block_cache`; partial tail + lookahead return to `kv_pool`!
    let finish_batch = DualModeOutcomeBatch {
        outcomes: vec![NarrowStepOutcome {
            lane_id,
            accepted_tokens: 22,
            new_pending_token: None,
            finished: true,
            newly_completed_blocks: Vec::new(),
            spec_offered: 0,
            spec_accepted: 0,
        }],
        grammar_masks: Vec::new(),
        max_submission: 5,
    };
    s.apply_mirror_outcomes(&mut epoch, &finish_batch);
    assert!(epoch.mirrors.is_empty());
    assert_eq!(s.peer_block_cache.len(), 2);
    assert_eq!(s.peer_block_cache.reclaimable_pages(), 2);
    assert_eq!(
        pool.free_pages(),
        6,
        "2 harvested whole blocks held in peer_block_cache; 2 partial/lookahead pages returned to pool"
    );
    assert_eq!(
        s.peer_block_cache.lookup_page(chain.hashes()[0]),
        Some(pages[0] as u32)
    );
    assert_eq!(
        s.peer_block_cache.lookup_page(chain.hashes()[1]),
        Some(pages[1] as u32)
    );

    // 2. Across a brand-new `DualModeEpochState` (simulating a `Done` idle gap between C1 turns),
    //    `build_dual_mode_report` still advertises the 2 harvested blocks AND reclaimable headroom!
    let mut epoch2 = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
    // Fill remaining 6 pool pages with an idle `SessionCache` entry so raw `pool.free_pages() == 0`!
    let idle_lease = pool.lease(6).unwrap();
    let idle_pages: Vec<i32> = idle_lease.pages().iter().map(|&p| p as i32).collect();
    assert_eq!(pool.free_pages(), 0);
    s.cached.push_back(crate::serve::CachedPrefix {
        key: PackageIdentity::new(PrefixIdentity {
            tokens: (0..96u32).map(|i| 5000 + i).collect(),
            render: RenderIdentity {
                style: 0,
                thinking: false,
            },
            images: Vec::new(),
            page_tokens: 16,
        }),
        slot: 20,
        page_base: 0,
        pages: idle_pages,
        lease: Some(idle_lease),
        stored_pages: 6,
        page_count: 6,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: None,
        writer: None,
        seq: 1,
        last_used: 1,
        last_active_ms: 0,
        arm: StateArm::Speculative,
        chain: None,
        link: None,
    });

    let mut lives = Vec::new();
    let rep1 = s
        .build_dual_mode_report(&mut epoch2, &mut lives, 0, true, false, Vec::new())
        .expect("report with warm caches");
    assert_eq!(rep1.free_pages, 0);
    assert_eq!(
        rep1.reclaimable_pages, 8,
        "2 peer_block_cache + 6 idle SessionCache pages must be reported as reclaimable"
    );
    assert!(rep1.cached_blocks.contains(&chain.hashes()[0]));
    assert!(rep1.cached_blocks.contains(&chain.hashes()[1]));

    // 3. Returning Turn 2 joins on Rank 0 with an owner-local prefix hit of 38 tokens while Rank 1
    //    has `free_pages == 0, reclaimable_pages == 8`: coordinator must NOT emit
    //    `PeerHeadroomExhausted`, and Rank 1 binds BOTH blocks with ZERO KV page P2P copies!
    let mut turn2 = prompt.clone();
    turn2.extend(900..906u32); // 44 tokens -> total_pages = ceil((44+1)/16) = 3 pages (2 bound + 1 fresh)
    let turn2_blocks = Arc::from(
        BlockChain::new(16, [0u8; 32], &turn2)
            .hashes()
            .to_vec()
            .into_boxed_slice(),
    );
    let ann = NarrowJoinAnnouncement {
        lane_id: dual_mode_lane_id(0, 12),
        owner_rank: 0,
        owner_local_slot: 0,
        generation: 1,
        prompt_tokens: Arc::new(turn2),
        prompt_blocks: turn2_blocks,
        owner_local_prefix_len: 38,
        owner_local_snapshot_row: Some(10),
        owner_local_prefix_pages: vec![1, 2],
        owner_exact_resume: false,
        sampling: ember_core::stage::Sampling::default(),
        budget: 32,
        eos_count: 0,
        penalties_active: false,
        is_mtp: true,
        has_narrow_prefill: true,
        grammar_mask: None,
    };
    let menu = Arc::new(NarrowGraphMenu::default());
    let epoch_sync = world.dp_ep_epoch_sync();
    let cached1 = Arc::clone(&rep1.cached_blocks);
    let decisions: Vec<_> = std::thread::scope(|scope| {
        (0..4usize)
            .map(|r| {
                let dm = Arc::clone(&dm);
                let epoch_sync = Arc::clone(&epoch_sync);
                let menu = Arc::clone(&menu);
                let ann = ann.clone();
                let cached1 = Arc::clone(&cached1);
                scope.spawn(move || {
                    let report = DualModeRankReport {
                        generation: 1,
                        rank: r,
                        new_joins: if r == 0 { vec![ann] } else { Vec::new() },
                        free_pages: if r == 1 { 0 } else { 64 },
                        reclaimable_pages: if r == 1 { 8 } else { 0 },
                        pages_per_rank: 64,
                        page_tokens: 16,
                        lookahead_tokens: 1,
                        slot_capacity: 8,
                        continuous: true,
                        cached_blocks: if r == 1 {
                            cached1
                        } else {
                            Arc::new(BTreeSet::new())
                        },
                        narrow_menu: menu,
                        ..Default::default()
                    };
                    dm.agree_step(r, report, epoch_sync).expect("agree_step")
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().expect("rank joined"))
            .collect()
    });
    match decisions[0].as_ref() {
        DualModeStepDecision::NarrowJoin { assignments, .. } => {
            assert_eq!(assignments.len(), 1);
            let hyd = assignments[0]
                .hydration
                .as_ref()
                .expect("owner-local prefix hydration present");
            assert_eq!(hyd.hit_blocks, 2);
            assert_eq!(hyd.hit_tokens, 38);
            // Rank 1 reused BOTH blocks from `peer_block_cache` -> 0 KV page P2P copies to Rank 1!
            assert_eq!(
                hyd.cached_page_binds
                    .iter()
                    .filter(|b| b.dst_rank == 1)
                    .count(),
                2
            );
            assert_eq!(
                hyd.page_copies.iter().filter(|c| c.dst_rank == 1).count(),
                0
            );
        }
        other => panic!("expected NarrowJoin with warm peer cache reuse, got {other:?}"),
    }

    // 4. `evict_idle_prefixes_until` reclaims unpinned `peer_block_cache` pages FIRST
    //    without touching `self.cached` until `peer_block_cache` is exhausted!
    assert_eq!(s.cached.len(), 1);
    let evicted_prefixes = s.evict_idle_prefixes_until(2);
    assert_eq!(
        evicted_prefixes, 0,
        "peer_block_cache must satisfy the 2-page demand before evicting SessionCache"
    );
    assert_eq!(s.peer_block_cache.len(), 0);
    assert_eq!(s.cached.len(), 1);
    assert_eq!(pool.free_pages(), 2);
}

#[test]
fn dual_mode_non_page_aligned_cross_rank_hydration_and_overflow_virtual_guard() {
    use crate::dual_mode::live::{
        dual_mode_lane_id, DualModeRankReport, DualModeStepDecision, NarrowGraphMenu,
        NarrowJoinAnnouncement,
    };
    use crate::dual_mode::runtime::DualModeWorldState;
    use crate::dual_mode::DualModePolicy;
    use crate::prefix_cache::{PackageIdentity, PrefixIdentity, RenderIdentity, StateArm};
    use crate::serve::dp_ep_wave::dual_mode_step::DualModeEpochState;
    use crate::session_cache::BlockChain;
    use std::collections::BTreeSet;

    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        4, 8,
    )));
    let mut s3 = sim4::sim::sim_serving(
        &SimConfig {
            page_tokens: 16,
            ..SimConfig::default()
        },
        3,
        &world,
    );
    s3.page_tokens = 16;

    // Seed Rank 3's SessionCache with a non-page-aligned `--reply-continue` checkpoint
    // (`40` tokens = 2 whole blocks + 8 tail tokens; `pages` holds the 2 whole pages only).
    let reply_tokens: Vec<u32> = (0..40u32).map(|i| 700 + i).collect();
    s3.cached.push_back(crate::serve::CachedPrefix {
        key: PackageIdentity::new(PrefixIdentity {
            tokens: reply_tokens.as_slice().into(),
            render: RenderIdentity {
                style: 0,
                thinking: false,
            },
            images: Vec::new(),
            page_tokens: 16,
        }),
        slot: 40,
        page_base: 0,
        pages: vec![20, 21],
        lease: None,
        stored_pages: 2,
        page_count: 3,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: None,
        writer: None,
        seq: 1,
        last_used: 1,
        last_active_ms: 0,
        arm: StateArm::Speculative,
        chain: None,
        link: None,
    });
    // Also seed a virtual-slot entry filtered by `is_virtual_slot` -> must NOT register.
    let mut epoch3 = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
    epoch3
        .digests
        .sync_parked_checkpoints_filtered(3, &s3.cached, 16, &dm, true, |slot| slot == 999);
    assert_eq!(dm.parked_checkpoint_count(), 1);
    // Marking slot 40 virtual prunes it immediately so peers never P2P-read an overflow row!
    epoch3
        .digests
        .sync_parked_checkpoints_filtered(3, &s3.cached, 16, &dm, true, |slot| slot == 40);
    // Force cache epoch bump via slot change to mirror overflow demotion.
    s3.cached[0].slot = 999;
    epoch3
        .digests
        .sync_parked_checkpoints_filtered(3, &s3.cached, 16, &dm, true, |slot| slot == 999);
    assert_eq!(
        dm.parked_checkpoint_count(),
        0,
        "virtual overflow snapshot rows must never remain advertised for GPU P2P"
    );

    // Restore physical GPU snapshot row 40 and re-sync.
    s3.cached[0].slot = 40;
    s3.sync_parked_checkpoints_to_dual_mode(&mut epoch3);
    assert_eq!(dm.parked_checkpoint_count(), 1);

    // Rank 0 receives a returning 52-token prompt sharing all 40 tokens (including the 8-token tail),
    // while Rank 1 & Rank 2 already have blocks 0..2 warm in `cached_blocks` (from PeerBlockCache).
    let mut turn_next = reply_tokens.clone();
    turn_next.extend(900..912u32);
    let chain_next = BlockChain::new(16, [0u8; 32], &turn_next);
    let warm_peer_blocks: Arc<BTreeSet<_>> = Arc::new(
        chain_next.hashes()[..2]
            .iter()
            .copied()
            .collect::<BTreeSet<_>>(),
    );
    let ann = NarrowJoinAnnouncement {
        lane_id: dual_mode_lane_id(0, 77),
        owner_rank: 0,
        owner_local_slot: 0,
        generation: 1,
        prompt_tokens: Arc::new(turn_next),
        prompt_blocks: Arc::from(chain_next.hashes().to_vec().into_boxed_slice()),
        owner_local_prefix_len: 0,
        owner_local_snapshot_row: None,
        owner_local_prefix_pages: Vec::new(),
        owner_exact_resume: false,
        sampling: ember_core::stage::Sampling::default(),
        budget: 32,
        eos_count: 0,
        penalties_active: false,
        is_mtp: true,
        has_narrow_prefill: true,
        grammar_mask: None,
    };
    let menu = Arc::new(NarrowGraphMenu::default());
    let epoch_sync = world.dp_ep_epoch_sync();
    let decisions: Vec<_> = std::thread::scope(|scope| {
        (0..4usize)
            .map(|r| {
                let dm = Arc::clone(&dm);
                let epoch_sync = Arc::clone(&epoch_sync);
                let menu = Arc::clone(&menu);
                let ann = ann.clone();
                let warm = Arc::clone(&warm_peer_blocks);
                scope.spawn(move || {
                    let report = DualModeRankReport {
                        generation: 1,
                        rank: r,
                        new_joins: if r == 0 { vec![ann] } else { Vec::new() },
                        free_pages: 64,
                        pages_per_rank: 64,
                        page_tokens: 16,
                        lookahead_tokens: 1,
                        slot_capacity: 8,
                        continuous: true,
                        cached_blocks: if r == 1 || r == 2 {
                            warm
                        } else {
                            Arc::new(BTreeSet::new())
                        },
                        narrow_menu: menu,
                        ..Default::default()
                    };
                    dm.agree_step(r, report, epoch_sync).expect("agree_step")
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().expect("rank joined"))
            .collect()
    });
    match decisions[0].as_ref() {
        DualModeStepDecision::NarrowJoin { assignments, .. } => {
            let hyd = assignments[0]
                .hydration
                .as_ref()
                .expect("non-page-aligned reply checkpoint on Rank 3 must hydrate cross-rank");
            assert_eq!(hyd.source_rank, 3);
            assert_eq!(hyd.hit_blocks, 2);
            assert_eq!(hyd.hit_tokens, 40);
            assert_eq!(assignments[0].hydration_src_snapshot_row, Some(40));
            // Ranks 1 & 2 bound both whole blocks locally; only Rank 0 needed 2 KV page P2P copies!
            assert_eq!(hyd.cached_page_binds.len(), 4);
            assert_eq!(hyd.page_copies.len(), 2);
            assert!(hyd.page_copies.iter().all(|c| c.dst_rank == 0));
            assert_eq!(hyd.snapshot_copies, 3);
        }
        other => panic!("expected NarrowJoin with exact-continue hydration, got {other:?}"),
    }
}

#[test]
fn dual_mode_terminal_first_prefill_bounded_interleaving_and_submission_sync() {
    use crate::dual_mode::live::{
        dual_mode_lane_id, DualModeLaneReport, DualModeRankReport, DualModeStepDecision,
        NarrowGraphMenu, NarrowPrefillRungInfo, NarrowSplitMenuEntry,
    };
    use crate::dual_mode::runtime::DualModeWorldState;
    use crate::dual_mode::DualModePolicy;

    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        4, 8,
    )));
    let menu = Arc::new(NarrowGraphMenu {
        split_pairs: vec![NarrowSplitMenuEntry {
            batch: 8,
            proposal_width: 8,
            width: 8,
            drafts: 7,
            packed: 32,
            proposal_graph: "narrow-packed-proposal8x8-drafts7".to_string(),
            verify_graph: "narrow-packed-verify8x8-drafts7-tokens32".to_string(),
        }],
        width1_graphs: vec![(8, "narrow-speculative8x1".to_string())],
        dense_graphs: vec![],
        resume_graphs: vec![],
        resume_shared_sampling: false,
        prefill_batches: vec![
            crate::prefill_batch::BatchGraph {
                name: "narrow-terminal_packed_prefill8x512".to_string(),
                batch: 8,
                tokens: 512,
                max_query_tokens: 512,
                encoder_twin: Some("narrow-packed_prefill8x512".to_string()),
                speculation_enabled: Some(true),
            },
            crate::prefill_batch::BatchGraph {
                name: "narrow-terminal_packed_prefill8x4096".to_string(),
                batch: 8,
                tokens: 4096,
                max_query_tokens: 4096,
                encoder_twin: Some("narrow-packed_prefill8x4096".to_string()),
                speculation_enabled: Some(true),
            },
        ],
        prefill_batch_require: false,
        prefill_shared_sampling: false,
        has_narrow_prefill: true,
    });

    let make_prefill_lane =
        |rank: usize, uid: u64, slot: usize, tokens: usize, sample: bool| DualModeLaneReport {
            lane_id: dual_mode_lane_id(rank, uid),
            owner_rank: rank,
            slot,
            narrow_slot: Some(slot),
            generation: 1,
            consumed_tokens: 1,
            pending_token: None,
            penalties_active: false,
            sampling: None,
            budget: 64,
            eos_count: 1,
            grammar_mask: None,
            is_prefill: true,
            next_narrow_prefill: Some(NarrowPrefillRungInfo {
                graph: if sample {
                    "narrow-terminal_prefill512".to_string()
                } else {
                    "narrow-prefill2048".to_string()
                },
                prompt_start: 0,
                prompt_end: tokens,
                complete: sample,
                sample,
                is_mtp: true,
                packable: true,
                chain_tail: Vec::new(),
            }),
            next_narrow_resume: None,
            next_wide_prefill_graph: None,
            mirrored_on_peers: true,
            is_spec_ready: false,
            is_dense_ready: false,
            spec_ceiling: 8,
            width_one: false,
            mask: None,
            block_digests: Arc::from([]),
            page_ids: Vec::new(),
        };
    let make_decode_lane = |rank: usize, uid: u64, slot: usize| DualModeLaneReport {
        lane_id: dual_mode_lane_id(rank, uid),
        owner_rank: rank,
        slot,
        narrow_slot: Some(slot),
        generation: 1,
        consumed_tokens: 128,
        pending_token: Some(42),
        penalties_active: false,
        sampling: None,
        budget: 64,
        eos_count: 1,
        grammar_mask: None,
        is_prefill: false,
        next_narrow_prefill: None,
        next_narrow_resume: None,
        next_wide_prefill_graph: None,
        mirrored_on_peers: true,
        is_spec_ready: true,
        is_dense_ready: false,
        spec_ceiling: 8,
        width_one: false,
        mask: None,
        block_digests: Arc::from([]),
        page_ids: Vec::new(),
    };

    let agree = |per_rank_lanes: [Vec<DualModeLaneReport>; 4], subs: [i64; 4]| {
        let epoch_sync = world.dp_ep_epoch_sync();
        let decisions: Vec<_> = std::thread::scope(|scope| {
            (0..4usize)
                .map(|r| {
                    let dm = Arc::clone(&dm);
                    let epoch_sync = Arc::clone(&epoch_sync);
                    let menu = Arc::clone(&menu);
                    let lanes = per_rank_lanes[r].clone();
                    let sub = subs[r];
                    scope.spawn(move || {
                        let report = DualModeRankReport {
                            generation: 1,
                            rank: r,
                            lanes,
                            free_pages: 64,
                            pages_per_rank: 64,
                            page_tokens: 16,
                            lookahead_tokens: 1,
                            slot_capacity: 8,
                            continuous: true,
                            submission: sub,
                            narrow_menu: menu,
                            ..Default::default()
                        };
                        dm.agree_step(r, report, epoch_sync).expect("agree_step")
                    })
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|h| h.join().expect("rank joined"))
                .collect()
        });
        decisions[0].clone()
    };

    // 1. Packed prefill prefers terminal cohort `[slot 1 (200), slot 2 (150)]` ahead of
    //    larger non-terminal cold cohort `[slot 0 (2048), slot 3 (2048)]` AND folds
    //    asymmetric Rank 0 `submission = 13` into `dm.world_submission() == 13`!
    let d1 = agree(
        [
            vec![make_prefill_lane(0, 1, 0, 2048, false)],
            vec![make_prefill_lane(1, 2, 1, 200, true)],
            vec![make_prefill_lane(2, 3, 2, 150, true)],
            vec![make_prefill_lane(3, 4, 3, 2048, false)],
        ],
        [13, 10, 10, 10],
    );
    assert_eq!(
        dm.world_submission(),
        13,
        "world_submission must synchronize asymmetric post-prefill snapshot1 increments"
    );
    match d1.as_ref() {
        DualModeStepDecision::NarrowPackedPrefill {
            graph,
            sample,
            lanes,
            ..
        } => {
            assert_eq!(graph, "narrow-terminal_packed_prefill8x512");
            assert!(*sample);
            let slots: Vec<usize> = lanes.iter().map(|l| l.narrow_slot).collect();
            assert_eq!(slots, vec![1, 2]);
        }
        other => panic!("expected terminal NarrowPackedPrefill first, got {other:?}"),
    }

    // 2. Single-lane fallback prefers shortest terminal suffix (`slot 2, 120 tok`) over
    //    longer terminal (`slot 1, 300 tok`) and non-terminal (`slot 0, 2048 tok`),
    //    hitting streak = 2 on this second consecutive prefill!
    let d2 = agree(
        [
            vec![make_prefill_lane(0, 1, 0, 2048, false)],
            vec![make_decode_lane(1, 9, 4)],
            vec![make_prefill_lane(2, 3, 2, 120, true)],
            vec![],
        ],
        [13, 13, 13, 13],
    );
    match d2.as_ref() {
        DualModeStepDecision::NarrowPrefill {
            narrow_slot, rung, ..
        } => {
            assert_eq!(*narrow_slot, 2);
            assert!(rung.sample);
        }
        other => panic!("expected shortest terminal NarrowPrefill, got {other:?}"),
    }

    // 3. After `NARROW_MAX_PREFILL_STREAK = 2` consecutive prefills while mirrored decoder
    //    `slot 4` is ready in continuous mode, step 3 MUST interleave `NarrowSpeculative`
    //    (resetting the prefill streak to 0), then step 4 resumes prefill!
    let d3 = agree(
        [
            vec![make_prefill_lane(0, 1, 0, 2048, false)],
            vec![make_decode_lane(1, 9, 4)],
            vec![],
            vec![],
        ],
        [14, 14, 14, 14],
    );
    assert!(
        matches!(d3.as_ref(), DualModeStepDecision::NarrowSpeculative { .. }),
        "step 3 must yield to mirrored NarrowSpeculative after streak=2, got {d3:?}"
    );
    let d4 = agree(
        [
            vec![make_prefill_lane(0, 1, 0, 2048, false)],
            vec![make_decode_lane(1, 9, 4)],
            vec![],
            vec![],
        ],
        [15, 15, 15, 15],
    );
    assert!(
        matches!(
            d4.as_ref(),
            DualModeStepDecision::NarrowPrefill { narrow_slot: 0, .. }
        ),
        "step 4 must resume cold prefill once decode interleaved, got {d4:?}"
    );
}

#[test]
fn dual_mode_pipelined_multi_join_burst_and_stack_fingerprint_preserve_vram_and_epochs() {
    use crate::dual_mode::live::{
        dual_mode_lane_id, narrow_step_fingerprint, NarrowGraphMenu, NarrowJoinAnnouncement,
        NarrowJoinAssignment,
    };
    use crate::dual_mode::runtime::DualModeWorldState;
    use crate::dual_mode::transfer::test_vram::MockVramPeerBackend;
    use crate::dual_mode::transfer::{PeerRankMemory, PeerRowPool};
    use crate::dual_mode::{
        CheckpointHydrationPlan, DualModePolicy, PeerPageCopy, TransferGeometry,
    };
    use crate::serve::dp_ep_wave::dual_mode_step::DualModeEpochState;
    use crate::session::KvPlane;
    use crate::session_cache::BlockChain;

    // 1. Stack-allocated `narrow_step_fingerprint` matches deterministically across
    //    both `<= 32` slots (stack fast path) and `> 32` slots (fallback).
    let fp_a = narrow_step_fingerprint(
        3,
        42,
        "narrow-packed-verify8x8-drafts7-tokens32",
        &[0, 1, 2, 3],
        16,
    );
    let fp_b = narrow_step_fingerprint(
        3,
        42,
        "narrow-packed-verify8x8-drafts7-tokens32",
        &[0, 1, 2, 3],
        16,
    );
    assert_eq!(fp_a, fp_b);
    let wide_slots: Vec<usize> = (0..40).collect();
    let fp_wide_a = narrow_step_fingerprint(3, 42, "narrow-decode40", &wide_slots, 40);
    let fp_wide_b = narrow_step_fingerprint(3, 42, "narrow-decode40", &wide_slots, 40);
    assert_eq!(fp_wide_a, fp_wide_b);

    // 2. 4-rank simultaneous multi-join burst: 2 hydrated returning turns (from Rank 3's
    //    distinct snapshot rows 10 and 11) + 2 fresh cold turns (`init1`), all executed in
    //    one pipelined `apply_narrow_joins` call with bit-exact `MockVramPeerBackend` verification!
    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        4, 8,
    )));
    for r in 0..4usize {
        let base = ((r as u64) + 1) << 36;
        let kv_planes = vec![KvPlane {
            va: base + 0x0100_0000,
            page_bytes: 64,
            pages: 128,
            ..Default::default()
        }];
        let mem = PeerRankMemory {
            rank: r,
            context: 0xF000 + r as u64,
            kv_planes,
            state_pool: PeerRowPool {
                base_va: base + 0x2000_0000,
                row_stride: 128,
                rows: 32,
            },
            state_block_rows: 1,
            histogram_pool: None,
        };
        let _ = dm.register_peer_memory(mem).unwrap();
    }
    let table = dm.peer_memory_table().expect("peer table frozen");
    let vram = Arc::new(MockVramPeerBackend::from_memory(&table));
    dm.install_test_backend(Arc::clone(&vram));

    // Seed Rank 3's 2 parked checkpoints: snap row 10 (KV page 20) and snap row 11 (KV page 21).
    let (kv0_va, kv0_ctx, kv_len) = table.kv_run_va(3, 0, 20, 1).unwrap();
    vram.write_bytes(kv0_ctx, kv0_va, &vec![0xA1u8; kv_len]);
    let (kv1_va, kv1_ctx, _) = table.kv_run_va(3, 0, 21, 1).unwrap();
    vram.write_bytes(kv1_ctx, kv1_va, &vec![0xB2u8; kv_len]);
    let (s0_va, s0_ctx, s_len) = table.state_row_va(3, 10).unwrap();
    vram.write_bytes(s0_ctx, s0_va, &vec![0x3Cu8; s_len]);
    let (s1_va, s1_ctx, _) = table.state_row_va(3, 11).unwrap();
    vram.write_bytes(s1_ctx, s1_va, &vec![0x6Eu8; s_len]);

    let p0: Vec<u32> = (0..24u32).map(|i| 100 + i).collect();
    let p1: Vec<u32> = (0..24u32).map(|i| 200 + i).collect();
    let p2: Vec<u32> = (0..20u32).map(|i| 300 + i).collect();
    let p3: Vec<u32> = (0..20u32).map(|i| 400 + i).collect();

    let make_hyd = |lane_id: u64, src_page: u32| CheckpointHydrationPlan {
        checkpoint_id: lane_id,
        source_rank: 3,
        hit_blocks: 1,
        hit_tokens: 16,
        cached_page_binds: Vec::new(),
        page_copies: (0..3usize)
            .map(|dst_rank| PeerPageCopy {
                lane_id,
                src_rank: 3,
                dst_rank,
                block_index: 0,
                src_page_id: src_page,
                bytes: 64,
            })
            .collect(),
        snapshot_copies: 3,
        prefix_reused_pages: 0,
        total_bytes: 3 * (64 + 128),
        bottleneck_bytes: 3 * (64 + 128),
        estimated_us: TransferGeometry::default().bytes_to_us(3 * (64 + 128)),
    };

    let make_ann = |owner_rank: usize, uid: u64, prompt: &[u32]| {
        let chain = BlockChain::new(16, [0u8; 32], prompt);
        NarrowJoinAnnouncement {
            lane_id: dual_mode_lane_id(owner_rank, uid),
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
            eos_count: 0,
            penalties_active: false,
            is_mtp: false,
            has_narrow_prefill: true,
            grammar_mask: None,
        }
    };

    let l0 = dual_mode_lane_id(0, 101);
    let l1 = dual_mode_lane_id(1, 102);
    let assignments = vec![
        NarrowJoinAssignment {
            announcement: make_ann(0, 101, &p0),
            narrow_slot: 0,
            narrow_generation: dm.alloc_slot_epoch(0, 1),
            hydration: Some(make_hyd(l0, 20)),
            hydration_src_snapshot_row: Some(10),
        },
        NarrowJoinAssignment {
            announcement: make_ann(1, 102, &p1),
            narrow_slot: 1,
            narrow_generation: dm.alloc_slot_epoch(1, 1),
            hydration: Some(make_hyd(l1, 21)),
            hydration_src_snapshot_row: Some(11),
        },
        NarrowJoinAssignment {
            announcement: make_ann(2, 103, &p2),
            narrow_slot: 2,
            narrow_generation: dm.alloc_slot_epoch(2, 1),
            hydration: None,
            hydration_src_snapshot_row: None,
        },
        NarrowJoinAssignment {
            announcement: make_ann(3, 104, &p3),
            narrow_slot: 3,
            narrow_generation: dm.alloc_slot_epoch(3, 1),
            hydration: None,
            hydration_src_snapshot_row: None,
        },
    ];

    let make_hooks = |rank: usize| Hooks {
        world: Arc::clone(&world),
        rank,
        ordinal: 0,
        launches: Arc::new(Mutex::new(Vec::new())),
        prefill_delay: Duration::ZERO,
        decode_delay: Arc::new(|_| Duration::ZERO),
        refuse_next_state: std::cell::Cell::new(false),
        perturbation: None,
        perturb_calls: std::cell::Cell::new(0),
        perturb_fired: Arc::new(AtomicBool::new(false)),
    };

    let subs: Vec<(i64, usize)> = std::thread::scope(|scope| {
        (0..4usize)
            .map(|r| {
                let world = Arc::clone(&world);
                let dm = Arc::clone(&dm);
                let assignments = assignments.clone();
                let prompts = [p0.clone(), p1.clone(), p2.clone(), p3.clone()];
                let hooks = make_hooks(r);
                scope.spawn(move || {
                    let mut s = sim4::sim::sim_serving(
                        &SimConfig {
                            page_tokens: 16,
                            ..SimConfig::default()
                        },
                        r,
                        &world,
                    );
                    s.generation = 1;
                    s.page_tokens = 16;
                    s.max_batch = 8;
                    s.state_block_rows = 1;
                    // Rank 2 exercises a 1-row snapshot ring (`12..=12`) to verify
                    // ring-exhaustion flush-and-retry across 2 simultaneous cross-rank
                    // hydrated joins; other ranks hold all transfer rows across the burst.
                    s.slot_lo = 12;
                    s.slot_hi = if r == 2 { 12 } else { 28 };
                    s.snapshot_row_lo = 12;
                    for (name, kind) in [
                        ("init1", crate::contract_stage::kind::INIT),
                        ("restore1", crate::contract_stage::kind::RESTORE),
                        ("prefill128", crate::contract_stage::kind::PREFILL),
                        ("narrow-prefill128", crate::contract_stage::kind::PREFILL),
                        (
                            "narrow-terminal_prefill128",
                            crate::contract_stage::kind::TERMINAL_PREFILL,
                        ),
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
                    let (conn, _client) = crate::serve::tests::deferred_pair();
                    let mut live = crate::serve::tests::test_live(conn);
                    live.lane_uid = 101 + r as u64;
                    live.slot = 0;
                    live.state_slot = s.live_state_slot(0);
                    live.resume.generation = 1;
                    live.ids = Arc::new(prompts[r].clone());
                    live.pages = vec![30 + r as i32, 40 + r as i32];
                    if r == 3 {
                        s.cached.push_back(make_test_cached_prefix(
                            10,
                            prompts[0][..16].to_vec(),
                            vec![20],
                            16,
                        ));
                        s.cached.push_back(make_test_cached_prefix(
                            11,
                            prompts[1][..16].to_vec(),
                            vec![21],
                            16,
                        ));
                    }
                    let mut lives = vec![live];
                    let mut epoch =
                        DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
                    sim4::with_hooks(hooks, || {
                        s.apply_narrow_joins(&mut epoch, &assignments, &mut lives)
                            .expect("pipelined multi-join burst succeeds");
                    });
                    assert_eq!(epoch.mirrors.len(), 3);
                    assert!(
                        s.reserved_snapshots.is_empty(),
                        "all transfer rows released"
                    );
                    (s.submission, epoch.mirrors.len())
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().expect("rank joined"))
            .collect()
    });
    assert!(subs
        .iter()
        .all(|&(sub, m)| sub == subs[0].0 && sub >= 4 && m == 3));
    // Verify bit-exact state-row restoration across all 4 GPUs for BOTH hydrated lanes (slots 0 & 1)!
    for r in 0..4usize {
        let (d0_va, d0_ctx, _) = table.live_state_row_va(r, 0).unwrap();
        assert_eq!(vram.read_bytes(d0_ctx, d0_va, s_len), vec![0x3Cu8; s_len]);
        let (d1_va, d1_ctx, _) = table.live_state_row_va(r, 1).unwrap();
        assert_eq!(vram.read_bytes(d1_ctx, d1_va, s_len), vec![0x6Eu8; s_len]);
    }
    // Verify bit-exact KV page hydration into owner pages (`30` on rank 0, `31` on rank 1)!
    let (r0_kv, r0_ctx, _) = table.kv_run_va(0, 0, 30, 1).unwrap();
    assert_eq!(vram.read_bytes(r0_ctx, r0_kv, kv_len), vec![0xA1u8; kv_len]);
    let (r1_kv, r1_ctx, _) = table.kv_run_va(1, 0, 31, 1).unwrap();
    assert_eq!(vram.read_bytes(r1_ctx, r1_kv, kv_len), vec![0xB2u8; kv_len]);
}

#[test]
fn dual_mode_live_narrow_prefill_chain_matches_unchained_parity_and_cuts_world_barriers() {
    let _serial = fuzz_gate_serial();
    // Build a multi-chunk prompt spanning ~6 narrow chunks (256 tokens/chunk)
    // while fitting cleanly inside the 128-page SIM4 KV pool (2,048 tokens).
    let long_prompt = "alpha beta gamma delta epsilon zeta eta theta ".repeat(32);
    let opts = DualModeHarnessOpts {
        narrow_lanes: Some(4),
        include_narrow_prefill: true,
        embed_narrow_graphs: true,
        max_batch: 4,
        continuous: true,
        mtp: true,
        decode_ms: 0,
        page_tokens: 16,
    };

    let run_once = |deterministic: bool| {
        let harness = DualModeHarness::boot_with_rank_setup(opts, false, move |_, s| {
            s.deterministic = deterministic;
            s.prefill_chunk = 256;
            s.kv_pool = Some(ember_core::page_pool::PagePool::new(512));
            s.world_pages = Some(512);
            s.contracts.model.graphs.retain(|g| {
                !matches!(
                    g.name.as_str(),
                    "prefill1024" | "prefill4096" | "terminal_prefill1024" | "terminal_prefill4096"
                )
            });
        });
        let mut wall_samples = Vec::with_capacity(5);
        let mut last_content = String::new();
        let mut first_prefills = Vec::new();
        let mut first_world_steps = 0u64;
        for iter in 0..5usize {
            let prompt = format!("req-{iter} {long_prompt}");
            let t0 = Instant::now();
            let (status, _, body) = http_post(
                harness.front_port,
                "/v1/chat/completions",
                &chat_body(&prompt, 8, false),
            );
            let wall_us = t0.elapsed().as_micros();
            assert_eq!(
                status, 200,
                "POST failed (det={deterministic}, iter={iter}): {body}"
            );
            assert!(
                harness.world.abort_reason().is_none(),
                "world aborted (det={deterministic}): {:?}",
                harness.world.abort_reason()
            );
            wall_samples.push(wall_us);
            let parsed: serde_json::Value =
                serde_json::from_str(&body).expect("valid JSON response");
            last_content = parsed["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("")
                .to_owned();
            if iter == 0 {
                let logs = harness.snapshot_launches();
                assert_all_four_ranks_identical(
                    &logs,
                    if deterministic {
                        "narrow_prefill_unchained"
                    } else {
                        "narrow_prefill_chained"
                    },
                );
                first_prefills = logs[0]
                    .iter()
                    .filter(|(_, _, g)| {
                        g.starts_with("narrow-prefill") || g.starts_with("narrow-terminal_prefill")
                    })
                    .map(|(_, _, g)| g.clone())
                    .collect();
                first_world_steps = harness
                    .world
                    .dual_mode()
                    .expect("dual mode")
                    .agreed_step_rounds();
            }
        }
        let logs = harness.snapshot_launches();
        assert_all_four_ranks_identical(
            &logs,
            if deterministic {
                "narrow_prefill_unchained_all"
            } else {
                "narrow_prefill_chained_all"
            },
        );
        let total_world_steps = harness
            .world
            .dual_mode()
            .expect("dual mode")
            .agreed_step_rounds();
        wall_samples.sort_unstable();
        let median_us = wall_samples[wall_samples.len() / 2];
        harness.assert_sentinel_row0_intact();
        harness.shutdown();
        eprintln!(
            "[narrow_prefill_chain_sim4] det={deterministic} first_chunks={} first_steps={first_world_steps} total_steps_5req={total_world_steps} median_us={median_us}",
            first_prefills.len()
        );
        (
            last_content,
            first_prefills,
            first_world_steps,
            total_world_steps,
        )
    };

    let (unchained_content, unchained_prefills, unchained_first_steps, unchained_total_steps) =
        run_once(true);
    let (chained_content, chained_prefills, chained_first_steps, chained_total_steps) =
        run_once(false);

    assert!(
        unchained_prefills.len() >= 4,
        "expected >= 4 narrow prefill chunks, got {:?}",
        unchained_prefills
    );
    assert_eq!(
        chained_prefills, unchained_prefills,
        "chained narrow prefill must execute the exact same narrow prefill graph sequence"
    );
    assert_eq!(
        chained_content, unchained_content,
        "chained narrow prefill must produce bit-identical completion content"
    );
    assert!(
        chained_first_steps + 3 <= unchained_first_steps,
        "expected chained narrow prefill to cut >= 3 world barriers on first request: \
         unchained_first_steps={unchained_first_steps}, chained_first_steps={chained_first_steps}, \
         chunks={}",
        unchained_prefills.len()
    );
    assert!(
        chained_total_steps + 20 <= unchained_total_steps,
        "expected chained narrow prefill to cut >= 20 world barriers across 5 requests: \
         unchained_total_steps={unchained_total_steps}, chained_total_steps={chained_total_steps}"
    );
}

#[test]
fn narrow_prefill_chain_interleaves_with_active_decoders_without_exceeding_streak() {
    use crate::dual_mode::live::{
        DualModeLaneReport, DualModeRankReport, DualModeStepDecision, NarrowGraphMenu,
        NarrowPrefillChainRung, NarrowPrefillRungInfo,
    };
    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    let dm = Arc::new(crate::dual_mode::runtime::DualModeWorldState::new(
        crate::dual_mode::DualModePolicy::for_narrow_lanes(4, 8),
    ));
    let menu = Arc::new(NarrowGraphMenu {
        dense_graphs: vec![
            (1, "narrow-decode1".to_owned()),
            (4, "narrow-decode4".to_owned()),
        ],
        ..Default::default()
    });

    let prefill_with_tail = |tail: Vec<NarrowPrefillChainRung>| DualModeLaneReport {
        lane_id: 1,
        owner_rank: 0,
        slot: 0,
        narrow_slot: Some(0),
        generation: 1,
        consumed_tokens: 0,
        pending_token: None,
        penalties_active: false,
        sampling: None,
        budget: 32,
        eos_count: 1,
        grammar_mask: None,
        is_prefill: true,
        next_narrow_prefill: Some(NarrowPrefillRungInfo {
            graph: "narrow-prefill4096".to_owned(),
            prompt_start: 0,
            prompt_end: 4096,
            complete: false,
            sample: false,
            is_mtp: true,
            packable: true,
            chain_tail: tail,
        }),
        next_narrow_resume: None,
        next_wide_prefill_graph: None,
        mirrored_on_peers: true,
        is_spec_ready: false,
        is_dense_ready: false,
        spec_ceiling: 8,
        width_one: false,
        mask: None,
        block_digests: Arc::from([]),
        page_ids: Vec::new(),
    };
    let active_decoder = DualModeLaneReport {
        lane_id: 2,
        owner_rank: 1,
        slot: 1,
        narrow_slot: Some(1),
        generation: 1,
        consumed_tokens: 128,
        pending_token: Some(42),
        penalties_active: false,
        sampling: None,
        budget: 32,
        eos_count: 1,
        grammar_mask: None,
        is_prefill: false,
        next_narrow_prefill: None,
        next_narrow_resume: None,
        next_wide_prefill_graph: None,
        mirrored_on_peers: true,
        is_spec_ready: false,
        is_dense_ready: true,
        spec_ceiling: 1,
        width_one: false,
        mask: None,
        block_digests: Arc::from([]),
        page_ids: Vec::new(),
    };

    let agree = |r0: Vec<DualModeLaneReport>, r1: Vec<DualModeLaneReport>| {
        let epoch_sync = world.dp_ep_epoch_sync();
        std::thread::scope(|scope| {
            let mut hs = Vec::new();
            for (r, lanes) in [(0, r0), (1, r1), (2, vec![]), (3, vec![])] {
                let dm = Arc::clone(&dm);
                let epoch_sync = Arc::clone(&epoch_sync);
                let menu = Arc::clone(&menu);
                hs.push(scope.spawn(move || {
                    let report = DualModeRankReport {
                        generation: 1,
                        rank: r,
                        lanes,
                        free_pages: 64,
                        pages_per_rank: 64,
                        page_tokens: 16,
                        lookahead_tokens: 1,
                        slot_capacity: 8,
                        continuous: true,
                        submission: 1,
                        narrow_menu: menu,
                        ..Default::default()
                    };
                    dm.agree_step(r, report, epoch_sync).unwrap()
                }));
            }
            hs.into_iter().next().unwrap().join().unwrap()
        })
    };

    // 1. With an active mirrored decoder and streak == 0, a 2-rung
    //    `[non-sample, terminal_tail]` suffix chains into ONE NarrowPrefill
    //    step and advances `narrow_prefill_streak` to 2 (NARROW_MAX_PREFILL_STREAK).
    let tail = vec![NarrowPrefillChainRung {
        graph: "narrow-terminal_prefill256".to_owned(),
        prompt_start: 4096,
        prompt_end: 4352,
        sample: true,
        is_mtp: true,
    }];
    let d1 = agree(
        vec![prefill_with_tail(tail.clone())],
        vec![active_decoder.clone()],
    );
    match d1.as_ref() {
        DualModeStepDecision::NarrowPrefill { chain, .. } => {
            assert_eq!(chain.len(), 1, "expected [chunk, terminal_tail] chain");
            assert!(chain[0].sample);
        }
        other => panic!("expected NarrowPrefill with tail chain, got {other:?}"),
    }
    assert_eq!(dm.narrow_prefill_streak(), 2);

    // 2. The very next step MUST interleave NarrowDecode (streak == 2 reached),
    //    guaranteeing zero decode starvation.
    let d2 = agree(vec![prefill_with_tail(tail)], vec![active_decoder.clone()]);
    assert!(
        matches!(d2.as_ref(), DualModeStepDecision::NarrowDecode { .. }),
        "expected NarrowDecode immediately after chained [chunk, tail], got {d2:?}"
    );
    assert_eq!(dm.narrow_prefill_streak(), 0);

    // 3. A heavy non-terminal Narrow chunk (`cp4_prefill4096`, 4096 tok, !sample,
    //    multi-chunk cold prompt) MUST yield NarrowDecode after ONE step instead
    //    of running 2 consecutive 4k+ chunks back-to-back.
    let heavy_cold = DualModeLaneReport {
        lane_id: 21,
        owner_rank: 0,
        slot: 0,
        narrow_slot: Some(0),
        generation: 1,
        consumed_tokens: 0,
        pending_token: None,
        penalties_active: false,
        sampling: None,
        budget: 64,
        eos_count: 1,
        grammar_mask: None,
        block_digests: Arc::from([]),
        page_ids: Vec::new(),
        is_prefill: true,
        is_spec_ready: false,
        is_dense_ready: false,
        spec_ceiling: 1,
        width_one: false,
        mirrored_on_peers: true,
        next_narrow_prefill: Some(NarrowPrefillRungInfo {
            graph: "cp4_prefill4096".to_owned(),
            prompt_start: 0,
            prompt_end: 4096,
            complete: false,
            sample: false,
            is_mtp: true,
            packable: false,
            chain_tail: vec![
                NarrowPrefillChainRung {
                    graph: "cp4_prefill4096".to_owned(),
                    prompt_start: 4096,
                    prompt_end: 8192,
                    sample: false,
                    is_mtp: true,
                },
                NarrowPrefillChainRung {
                    graph: "narrow-terminal_prefill256".to_owned(),
                    prompt_start: 8192,
                    prompt_end: 8448,
                    sample: true,
                    is_mtp: true,
                },
            ],
        }),
        next_narrow_resume: None,
        next_wide_prefill_graph: None,
        mask: None,
    };
    let d3 = agree(vec![heavy_cold.clone()], vec![active_decoder.clone()]);
    assert!(
        matches!(
            d3.as_ref(),
            DualModeStepDecision::NarrowPrefill { ref rung, ref chain, .. }
                if rung.graph == "cp4_prefill4096" && chain.is_empty()
        ),
        "step 1 must run a single unchained cp4_prefill4096 chunk, got {d3:?}"
    );
    assert_eq!(dm.narrow_prefill_streak(), 2);

    let d4 = agree(vec![heavy_cold.clone()], vec![active_decoder.clone()]);
    assert!(
        matches!(d4.as_ref(), DualModeStepDecision::NarrowDecode { .. }),
        "step 2 MUST interleave NarrowDecode immediately after one heavy non-terminal chunk, got {d4:?}"
    );
    assert_eq!(dm.narrow_prefill_streak(), 0);

    // 4. After a single lightweight terminal prefill (streak == 1), a heavy
    //    4096-token non-terminal chunk yields NarrowDecode first rather than
    //    stacking a heavy chunk onto streak == 1.
    let short_terminal = DualModeLaneReport {
        lane_id: 22,
        next_narrow_prefill: Some(NarrowPrefillRungInfo {
            graph: "narrow-terminal_prefill256".to_owned(),
            prompt_start: 0,
            prompt_end: 120,
            complete: true,
            sample: true,
            is_mtp: true,
            packable: false,
            chain_tail: Vec::new(),
        }),
        ..heavy_cold.clone()
    };
    let d5 = agree(vec![short_terminal], vec![active_decoder.clone()]);
    assert!(matches!(
        d5.as_ref(),
        DualModeStepDecision::NarrowPrefill { .. }
    ));
    assert_eq!(dm.narrow_prefill_streak(), 1);
    let d6 = agree(vec![heavy_cold], vec![active_decoder]);
    assert!(
        matches!(d6.as_ref(), DualModeStepDecision::NarrowDecode { .. }),
        "heavy non-terminal chunk must yield decode at streak == 1, got {d6:?}"
    );
    assert_eq!(dm.narrow_prefill_streak(), 0);
}

#[test]
fn dual_mode_narrow_client_disconnect_retires_mirrors_and_drains_early() {
    let _serial = fuzz_gate_serial();
    let harness = DualModeHarness::boot(DualModeHarnessOpts {
        narrow_lanes: Some(4),
        include_narrow_prefill: true,
        embed_narrow_graphs: true,
        max_batch: 8,
        continuous: true,
        mtp: true,
        decode_ms: 5,
        page_tokens: 16,
    });
    let front_port = harness.front_port;

    // Open 2 concurrent Narrow SSE streams with a large max_tokens budget, read
    // at least one SSE delta from each, and close both sockets abruptly.
    let clients: Vec<TcpStream> = (0..2)
        .map(|i| {
            let body = chat_body(&format!("Narrow stream disconnect case #{i}."), 256, true);
            std::thread::spawn(move || {
                let mut stream =
                    TcpStream::connect(("127.0.0.1", front_port)).expect("connect narrow SSE");
                stream
                    .set_read_timeout(Some(Duration::from_secs(10)))
                    .expect("set read timeout");
                let req = format!(
                    "POST /v1/chat/completions HTTP/1.1\r\n\
                     Host: 127.0.0.1:{front_port}\r\n\
                     Content-Type: application/json\r\n\
                     Content-Length: {}\r\n\
                     Connection: close\r\n\r\n\
                     {body}",
                    body.len()
                );
                stream.write_all(req.as_bytes()).expect("write narrow SSE");
                stream.flush().expect("flush narrow SSE");
                let mut received = String::new();
                let mut buf = [0u8; 4096];
                let deadline = Instant::now() + Duration::from_secs(10);
                while Instant::now() < deadline {
                    let n = stream.read(&mut buf).expect("read narrow delta");
                    assert!(n > 0, "unexpected EOF before delta: {received}");
                    received.push_str(&String::from_utf8_lossy(&buf[..n]));
                    if received.contains("data: {") {
                        assert!(received.starts_with("HTTP/1.1 200 OK"), "{received}");
                        return stream;
                    }
                }
                panic!("timed out waiting for narrow SSE delta: {received}");
            })
        })
        .collect::<Vec<_>>()
        .into_iter()
        .map(|h| h.join().expect("narrow SSE opened"))
        .collect();

    drop(clients);

    wait_until("narrow dual-mode epoch drains after disconnect", || {
        harness.world.dp_ep_active_epoch().is_none()
            && harness
                .world
                .dp_ep_router_snapshot()
                .is_some_and(|s| s.active_lanes.iter().all(|&n| n == 0))
    });

    let logs = harness.snapshot_launches();
    assert_all_four_ranks_identical(&logs, "narrow client disconnect");
    let narrow_decode_rounds = logs[0]
        .iter()
        .filter(|rec| {
            rec.2.contains("packed-verify")
                || rec.2.contains("speculative")
                || rec.2.contains("decode")
        })
        .count();
    assert!(
        narrow_decode_rounds > 0 && narrow_decode_rounds < 80,
        "expected cancelled 256-token Narrow streams to retire mirrors and stop early (got {narrow_decode_rounds} rounds)"
    );
    assert!(harness.world.abort_reason().is_none());

    // Confirm a follow-up Narrow request completes cleanly after mirror retirement.
    let (status, _, resp) = http_post(
        front_port,
        "/v1/chat/completions",
        &chat_body("Post-disconnect narrow check.", 6, true),
    );
    assert_eq!(status, 200, "post-disconnect narrow POST failed: {resp}");
    assert!(
        resp.contains("data: [DONE]"),
        "post-disconnect narrow stream missing [DONE]: {resp}"
    );
    harness.shutdown();
}

#[test]
fn narrow_split_menu_pairing_and_lookahead_support_sa_extended_verifiers() {
    use crate::dual_mode::live::{NarrowGraphMenu, NarrowSplitMenuEntry};
    use crate::serve::dp_ep_wave::dual_mode_step::{
        narrow_lookahead_tokens, narrow_split_proposal_matches_verify,
    };
    use ember_core::mtp::SplitSpecGraph;

    let prop_d5 = SplitSpecGraph::from_name("packed-proposal4x6-drafts5")
        .unwrap()
        .graph;
    let verify_sa = SplitSpecGraph::from_name("packed-verify4x16-drafts5-tokens64")
        .unwrap()
        .graph;
    let verify_std = SplitSpecGraph::from_name("packed-verify4x6-drafts5-tokens24")
        .unwrap()
        .graph;
    let prop_bad_width = SplitSpecGraph::from_name("packed-proposal4x7-drafts5")
        .unwrap()
        .graph;
    let verify_other_drafts = SplitSpecGraph::from_name("packed-verify4x16-drafts7-tokens64")
        .unwrap()
        .graph;

    assert!(narrow_split_proposal_matches_verify(prop_d5, verify_sa));
    assert!(narrow_split_proposal_matches_verify(prop_d5, verify_std));
    assert!(!narrow_split_proposal_matches_verify(
        prop_bad_width,
        verify_sa
    ));
    assert!(!narrow_split_proposal_matches_verify(
        prop_d5,
        verify_other_drafts
    ));

    let non_sa_menu = NarrowGraphMenu {
        split_pairs: vec![NarrowSplitMenuEntry {
            batch: 4,
            proposal_width: 6,
            width: 6,
            drafts: 5,
            packed: 24,
            proposal_graph: "narrow-packed-proposal4x6-drafts5".into(),
            verify_graph: "narrow-packed-verify4x6-drafts5-tokens24".into(),
        }],
        ..Default::default()
    };
    assert_eq!(narrow_lookahead_tokens(5, &non_sa_menu), 6);

    let sa_menu = NarrowGraphMenu {
        split_pairs: vec![NarrowSplitMenuEntry {
            batch: 4,
            proposal_width: 6,
            width: 16,
            drafts: 5,
            packed: 64,
            proposal_graph: "narrow-packed-proposal4x6-drafts5".into(),
            verify_graph: "narrow-packed-verify4x16-drafts5-tokens64".into(),
        }],
        ..Default::default()
    };
    assert_eq!(narrow_lookahead_tokens(5, &sa_menu), 16);
}
