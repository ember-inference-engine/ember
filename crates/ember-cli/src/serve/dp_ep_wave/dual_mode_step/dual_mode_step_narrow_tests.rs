use super::*;

#[test]
fn wide_steady_build_dual_mode_report_skips_idle_cache_scan_when_headroom_clear() {
    use crate::dual_mode::{DualModeObservation, DualModePolicy, ExecutionMode};
    use crate::prefix_cache::{PackageIdentity, PrefixIdentity, RenderIdentity, StateArm};
    use crate::serve::CachedPrefix;
    use ember_core::{KvHygiene, PagePool};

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
    policy.min_free_pages_per_peer = 8;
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

    // 32 usable pages (1..=32); lease 6 into an idle `CachedPrefix` entry so
    // `pool.free_pages() == 26 >= min_free_pages_per_peer + 1 (9)`.
    let pool = PagePool::with_hygiene(33, KvHygiene::Strict);
    s.kv_pool = Some(pool.clone());
    let idle_lease = pool.lease(6).expect("lease 6 idle cached pages");
    let idle_pages: Vec<i32> = idle_lease.pages().iter().map(|&p| p as i32).collect();
    s.cached.push_back(CachedPrefix {
        key: PackageIdentity::new(PrefixIdentity {
            tokens: (0..96u32).map(|k| 7_000 + k).collect(),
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

    let mut epoch = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
    let mut lives = Vec::new();

    // 1. Steady Wide with ample raw free pages (26 >= 9): skips `idle_cached_reclaimable_pages()`
    //    scan over `self.cached` (`reclaimable_pages == peer_block_cache.reclaimable_pages() == 0`).
    let rep_clear = s
        .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
        .expect("steady wide headroom clear");
    assert_eq!(rep_clear.free_pages, 26);
    assert_eq!(rep_clear.reclaimable_pages, 0);

    // 2. Steady Wide when raw free pages drop to threshold (8 < 9): MUST still
    //    scan `self.cached` so `observe_wave` sees true reclaimable headroom!
    let tight_lease = pool.lease(18).expect("tighten pool to 8 free pages");
    assert_eq!(pool.free_pages(), 8);
    let rep_tight = s
        .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
        .expect("steady wide tight headroom");
    assert_eq!(rep_tight.free_pages, 8);
    assert_eq!(rep_tight.reclaimable_pages, 6);
    drop(tight_lease);

    // 3. Boundary Wide (`want_wide_details == true`) with ample free pages: MUST
    //    report full `reclaimable_pages == 6` for `plan_wide_to_narrow`.
    for _ in 0..3 {
        let _ = dm.observe_wave(DualModeObservation {
            active_lanes: 2,
            active_fleet_pages: 6,
            pages_per_rank: 32,
            min_peer_free_pages: 26,
            pending_mirror_pages: 1,
        });
    }
    assert!(dm.needs_wide_transition_snapshot());
    let rep_boundary = s
        .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
        .expect("boundary wide report");
    assert_eq!(rep_boundary.free_pages, 26);
    assert_eq!(rep_boundary.reclaimable_pages, 6);
}

#[test]
fn dual_mode_policy_supports_narrow_32_lanes_and_p256_verify_ladder() {
    use crate::dual_mode::live::NarrowSplitMenuEntry;
    use crate::dual_mode::{DualModeObservation, DualModePolicy, ExecutionMode, ModeAction};

    let policy = DualModePolicy::for_narrow_lanes(4, 32);
    assert_eq!(policy.enter_max_lanes, 32);
    assert_eq!(policy.leave_above_lanes, 32);
    let dm = DualModeWorldState::new(policy);
    assert_eq!(dm.active_mode(), ExecutionMode::Narrow);

    // Full C32 fleet stays Narrow without widening.
    assert_eq!(
        dm.observe_wave(DualModeObservation {
            active_lanes: 32,
            active_fleet_pages: 512,
            pages_per_rank: 65_536,
            min_peer_free_pages: 60_000,
            pending_mirror_pages: 0,
        }),
        ModeAction::Stay(ExecutionMode::Narrow)
    );
    // 33rd lane widens immediately to Wide DP4-EP4.
    assert!(matches!(
        dm.observe_wave(DualModeObservation {
            active_lanes: 33,
            active_fleet_pages: 528,
            pages_per_rank: 65_536,
            min_peer_free_pages: 60_000,
            pending_mirror_pages: 0,
        }),
        ModeAction::WidenImmediate { .. }
    ));

    // Verify `NarrowGraphMenu::select_split` cleanly covers `B=32, P ∈ {33, 55, 92, 153, 256}`.
    let mut menu = NarrowGraphMenu::default();
    for packed in [33usize, 55, 92, 153, 256] {
        menu.split_pairs.push(NarrowSplitMenuEntry {
            batch: 32,
            proposal_width: 8,
            width: 8,
            drafts: 7,
            packed,
            proposal_graph: "narrow-packed-proposal32x8-drafts7".to_string(),
            verify_graph: format!("narrow-packed-verify32x8-drafts7-tokens{packed}"),
        });
    }

    let full = menu
        .select_split(32, 256)
        .expect("C32 P256 narrow split entry");
    assert_eq!(full.proposal_graph, "narrow-packed-proposal32x8-drafts7");
    assert_eq!(
        full.verify_graph,
        "narrow-packed-verify32x8-drafts7-tokens256"
    );

    let mid = menu
        .select_split(28, 150)
        .expect("C28 P153 narrow split entry");
    assert_eq!(
        mid.verify_graph,
        "narrow-packed-verify32x8-drafts7-tokens153"
    );
}

#[test]
fn cached_idle_reclaimable_pages_matches_full_scan_across_chain_mutations() {
    let world = crate::rank_group::RankWorld::new(vec![0, 1]).expect("world");
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 4,
    )));
    let mut serving = make_cross_rank_test_serving(&world, 0, true, true, true);
    let mut epoch = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());

    assert_eq!(epoch.cached_idle_reclaimable_pages(&serving), 0);
    assert_eq!(
        epoch.cached_idle_reclaimable_pages(&serving),
        serving.idle_cached_reclaimable_pages()
    );

    let pool = serving.kv_pool.as_ref().expect("kv pool").clone();
    let mk_entry = |slot: i64, parent_slot: Option<i64>, in_use: bool, pages: usize, tok: u32| {
        let lease = pool.lease(pages).expect("lease");
        let page_ids: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
        let mut entry = make_transfer_test_cached_entry(
            slot,
            slot as u64,
            0,
            vec![tok; pages * 16],
            page_ids,
            Some(lease),
            parent_slot,
            false,
        );
        entry.in_use = in_use;
        entry
    };

    serving.cached.push_back(mk_entry(10, None, false, 3, 1));
    serving.cached.push_back(mk_entry(11, Some(10), true, 2, 2));
    serving.cached.push_back(mk_entry(12, None, false, 4, 3));

    // Slot 11 is in_use and chains to parent 10 -> both 10 and 11 protected; only slot 12 (4 pages) is idle.
    assert_eq!(epoch.cached_idle_reclaimable_pages(&serving), 4);
    assert_eq!(
        epoch.cached_idle_reclaimable_pages(&serving),
        serving.idle_cached_reclaimable_pages()
    );
    // Repeated steady call returns cached exact count.
    assert_eq!(epoch.cached_idle_reclaimable_pages(&serving), 4);

    // Release reader on slot 11 -> all 3 entries (3 + 2 + 4 = 9 pages) become reclaimable immediately!
    serving.cached[1].in_use = false;
    assert_eq!(epoch.cached_idle_reclaimable_pages(&serving), 9);
    assert_eq!(
        epoch.cached_idle_reclaimable_pages(&serving),
        serving.idle_cached_reclaimable_pages()
    );
}

#[test]
fn narrow_resume_menu_and_build_report_wire_batched_narrow_resume_without_mirror_single_lane() {
    let world = crate::rank_group::RankWorld::new(vec![0, 1]).expect("world");
    let mut serving = make_cross_rank_test_serving(&world, 0, true, true, true);
    for (name, kind) in [
        ("restore1", crate::contract_stage::kind::RESTORE),
        ("resume1", crate::contract_stage::kind::RESUME),
        ("narrow-resume1", crate::contract_stage::kind::RESUME),
        ("narrow-resume4", crate::contract_stage::kind::RESUME),
        ("narrow-resume2", crate::contract_stage::kind::RESUME),
    ] {
        serving
            .contracts
            .model
            .graphs
            .push(ember_core::GraphContract {
                name: name.to_string(),
                kind,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                pending_token: None,
                inputs: Vec::new(),
            });
    }

    let menu = serving.build_narrow_graph_menu();
    assert_eq!(
        menu.resume_graphs,
        vec![
            (1, "narrow-resume1".to_string()),
            (2, "narrow-resume2".to_string()),
            (4, "narrow-resume4".to_string()),
        ]
    );
    assert_eq!(menu.select_resume(1), Some((1, "narrow-resume1")));
    assert_eq!(menu.select_resume(2), Some((2, "narrow-resume2")));
    assert_eq!(menu.select_resume(3), Some((4, "narrow-resume4")));
    assert_eq!(menu.select_resume(8), Some((4, "narrow-resume4")));

    // Verify `build_dual_mode_report` populates `owner_local_snapshot_row` for
    // an `owner_exact_resume` join when `menu.resume_graphs` is non-empty!
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 4,
    )));
    let mut epoch = DualModeEpochState::new(Arc::clone(&dm), menu);
    let (conn, _client) = crate::serve::tests::deferred_pair();
    let mut live = crate::serve::tests::test_live(conn);
    live.lane_uid = 77;
    live.slot = 0;
    live.state_slot = serving.live_state_slot(0);
    live.ids = Arc::new((0..32u32).collect());
    live.pages = vec![0, 1];
    live.resume = crate::contract_stage::Resume {
        generation: 1,
        prefix_len: 32,
        prefix_slot: 10,
        snapshot_slot: 11,
        page_base: 0,
    };
    live.mtp_prefill = Some(Box::new(crate::serve::MtpPrefillState {
        frame: ember_core::Frame {
            writes: Vec::new(),
            host: Vec::new(),
            launch_streams: vec![None; 2],
            launches: 2,
            unresolved: Vec::new(),
        },
        local_launches: Default::default(),
        reports: vec![
            crate::contract_stage::Report {
                graph: "restore1".to_string(),
                bytes: 0,
                skipped: Vec::new(),
                sample: false,
                pending_input: false,
                prompt_start: 0,
                prompt_end: 0,
                frame: 0,
                sequence: 1,
                boundary: None,
            },
            crate::contract_stage::Report {
                graph: "resume1".to_string(),
                bytes: 0,
                skipped: Vec::new(),
                sample: true,
                pending_input: false,
                prompt_start: 0,
                prompt_end: 0,
                frame: 1,
                sequence: 2,
                boundary: None,
            },
        ],
        next: 0,
        last_prefill: 1,
        slot: 0,
        state_slot: serving.live_state_slot(0),
        execution_rows: 1,
        prompt_len: 32,
        budget: 16,
        eos: ember_core::mtp::EosPolicy::default(),
        host_stop: false,
        resume: live.resume,
        cache_boundary: 0,
        admission: None,
        first_token: -1,
        published: None,
        whole_ladder: false,
        cohort: 1,
        hit_refused: false,
        refusal: None,
        media: false,
        engram_rows: vec![0, 0],
        prearmed: None,
        page_table_window_len: 0,
        virtual_transfers: Default::default(),
    }));
    let mut lives = vec![live];
    let report = serving
        .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
        .expect("build report before join");
    assert_eq!(report.new_joins.len(), 1);
    assert!(report.new_joins[0].owner_exact_resume);
    assert_eq!(
        report.new_joins[0].owner_local_snapshot_row,
        Some(10),
        "exact-resume join must export owner_local_snapshot_row when narrow-resume* is declared"
    );

    // Once `NarrowJoin` enrolls, mirrors, and skips `restore1` (`st.next = 1`),
    // `build_dual_mode_report` reports `next_narrow_resume == Some(true)` and
    // `is_prefill == false` (routing straight to lockstep `NarrowResume`!).
    let lid = dual_mode_lane_id(0, 77);
    epoch.enrolled_lanes.insert(lid);
    epoch.mirrored_lanes.insert(lid);
    epoch.narrow_slots_by_lane.insert(lid, 0);
    lives[0].mtp_prefill.as_mut().unwrap().next = 1;
    let report2 = serving
        .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
        .expect("build report after join");
    assert_eq!(report2.lanes.len(), 1);
    assert!(!report2.lanes[0].is_prefill);
    assert_eq!(report2.lanes[0].next_narrow_resume, Some(true));
    assert!(report2.lanes[0].mirrored_on_peers);
}

#[test]
fn c1_exact_resume_in_narrow_defers_local_resume_and_runs_lockstep_narrow_resume_across_all_ranks()
{
    use crate::dual_mode::live::DualModeStepDecision;
    use crate::serve::sim4;

    let world = make_dp_ep_world(4);
    let epoch_sync = world.dp_ep_epoch_sync();
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        4, 8,
    )));
    assert_eq!(dm.active_mode(), ExecutionMode::Narrow);

    let prompt: Vec<u32> = (0..32u32).map(|i| 100 + i).collect();
    let lane_uid = 404u64;
    let lid = dual_mode_lane_id(0, lane_uid);

    let per_rank: Vec<(Vec<String>, Option<u32>, Option<i64>, bool)> = std::thread::scope(
        |scope| {
            let handles: Vec<_> = (0..4usize)
            .map(|rank| {
                let world = Arc::clone(&world);
                let epoch_sync = Arc::clone(&epoch_sync);
                let dm = Arc::clone(&dm);
                let prompt = prompt.clone();
                scope.spawn(move || {
                    let launches = Arc::new(std::sync::Mutex::new(Vec::new()));
                    let hooks = sim4::Hooks {
                        world: Arc::clone(&world),
                        rank,
                        ordinal: 0,
                        launches: Arc::clone(&launches),
                        prefill_delay: std::time::Duration::ZERO,
                        decode_delay: Arc::new(|_| std::time::Duration::ZERO),
                        refuse_next_state: std::cell::Cell::new(false),
                        perturbation: None,
                        perturb_calls: std::cell::Cell::new(0),
                        perturb_fired: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                    };
                    sim4::with_hooks(hooks, || {
                        let mut s = make_cross_rank_test_serving(&world, rank, true, true, true);
                        s.submission = 20;
                        for (name, kind) in [
                            ("restore1", crate::contract_stage::kind::RESTORE),
                            ("resume1", crate::contract_stage::kind::RESUME),
                            ("narrow-resume1", crate::contract_stage::kind::RESUME),
                            ("narrow-resume2", crate::contract_stage::kind::RESUME),
                            ("narrow-resume4", crate::contract_stage::kind::RESUME),
                        ] {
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
                        let menu = s.build_narrow_graph_menu();
                        assert!(!menu.resume_graphs.is_empty());
                        let mut epoch = DualModeEpochState::new(Arc::clone(&dm), menu);
                        let mut lives = Vec::new();
                        let _client_keep = if rank == 0 {
                            let (conn, client) = crate::serve::tests::deferred_pair();
                            let mut live = crate::serve::tests::test_live(conn);
                            live.lane_uid = lane_uid;
                            live.slot = 0;
                            live.state_slot = s.live_state_slot(0);
                            live.ids = Arc::new(prompt);
                            live.budget = 32;
                            live.sampling = ember_core::stage::Sampling {
                                top_k: 0,
                                top_p: 1.0,
                                min_p: 0.0,
                                ..Default::default()
                            };
                            live.pages = vec![0, 1];
                            live.resume = crate::contract_stage::Resume {
                                generation: 1,
                                prefix_len: 32,
                                prefix_slot: 10,
                                snapshot_slot: 11,
                                page_base: 0,
                            };
                            s.prefill_begin_with_cap(&mut live, None, 1)
                                .expect("stage exact-resume MTP ladder on rank 0");
                            let st = live
                                .mtp_prefill
                                .as_ref()
                                .expect("rank 0 exact-resume must stage mtp_prefill");
                            assert_eq!(st.reports.len(), 2);
                            assert_eq!(st.reports[0].graph, "restore1");
                            assert_eq!(st.reports[1].graph, "resume1");
                            lives.push(live);
                            Some(client)
                        } else {
                            None
                        };

                        // Step 0: pre-join local-rung pass must defer the unenrolled lane.
                        s.advance_dp_ep_local_rungs_for_mode(&mut lives, Some(&epoch))
                            .expect("pre-join local rungs");
                        if rank == 0 {
                            assert_eq!(lives[0].mtp_prefill.as_ref().unwrap().next, 0);
                            assert!(lives[0].mtp.is_none());
                        }

                        // Step 1: `NarrowJoin` enrolls, mirrors, and executes `restore1` on
                        // all 4 ranks, advancing rank 0 `st.next` from 0 to 1 (`resume1`).
                        let rep1 = s
                            .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
                            .expect("build report 1");
                        let dec1 = dm
                            .agree_step(rank, rep1, Arc::clone(&epoch_sync))
                            .expect("agree_step 1");
                        let DualModeStepDecision::NarrowJoin { assignments, .. } = dec1.as_ref()
                        else {
                            panic!("rank {rank}: expected NarrowJoin, got {dec1:?}");
                        };
                        s.apply_narrow_joins(&mut epoch, assignments, &mut lives)
                            .expect("apply_narrow_joins");
                        if rank == 0 {
                            let st = lives[0]
                                .mtp_prefill
                                .as_ref()
                                .expect("rank 0 still awaits narrow-resume1");
                            assert_eq!(st.next, 1, "restore1 skipped; resume1 must still be pending");
                            assert!(
                                st.reports[1].sequence > 21,
                                "trailing resume1 sequence must stay strictly monotonic above restore1"
                            );
                            assert!(epoch.mirrored_lanes.contains(&lid));
                        } else {
                            let mirror = epoch.mirrors.get(&lid).expect("follower LiveMirror");
                            assert_eq!(mirror.consumed_tokens, 32);
                            assert_eq!(mirror.pending_token, -1);
                        }

                        // Step 2 (exact C1 regression check): the very next loop iteration's
                        // `advance_dp_ep_local_rungs_for_mode` MUST NOT hijack wide `resume1`
                        // on rank 0 while the lane is mirrored for lockstep `narrow-resume*`!
                        s.advance_dp_ep_local_rungs_for_mode(&mut lives, Some(&epoch))
                            .expect("post-join local rungs must defer narrow-resume");
                        if rank == 0 {
                            assert!(
                                lives[0].mtp.is_none(),
                                "wide resume1 must NOT hijack mirrored exact-resume lane on rank 0"
                            );
                            assert_eq!(
                                lives[0].mtp_prefill.as_ref().expect("mtp_prefill kept").next,
                                1
                            );
                        }

                        // Step 3: world agrees on lockstep `NarrowResume` (`narrow-resume1`) and
                        // executes it across all 4 ranks via the real LaunchGate, synchronizing
                        // token-1 `pending` onto every follower `LiveMirror`.
                        let rep2 = s
                            .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
                            .expect("build report 2");
                        let dec2 = dm
                            .agree_step(rank, rep2, Arc::clone(&epoch_sync))
                            .expect("agree_step 2");
                        let DualModeStepDecision::NarrowResume {
                            graph,
                            lanes,
                            fingerprint,
                            ..
                        } = dec2.as_ref()
                        else {
                            panic!("rank {rank}: expected NarrowResume, got {dec2:?}");
                        };
                        assert_eq!(graph, "narrow-resume1");
                        assert_eq!(lanes.len(), 1);
                        assert_eq!(lanes[0].lane_id, lid);
                        assert!(lanes[0].is_mtp);

                        let mut first_error = None;
                        s.run_narrow_resume_step(
                            &mut epoch,
                            &mut lives,
                            graph,
                            lanes,
                            *fingerprint,
                            &mut first_error,
                        )
                        .expect("run_narrow_resume_step");
                        assert!(first_error.is_none());

                        // Step 4: verify post-resume report is spec-ready with zero pending resume.
                        let rep3 = s
                            .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
                            .expect("build report 3");
                        let owner_pending = if rank == 0 {
                            assert!(lives[0].mtp_prefill.is_none());
                            assert_eq!(rep3.lanes.len(), 1);
                            assert!(rep3.lanes[0].is_spec_ready);
                            assert_eq!(rep3.lanes[0].next_narrow_resume, None);
                            assert!(rep3.lanes[0].mirrored_on_peers);
                            lives[0].mtp.as_ref().and_then(|m| m.lane.pending)
                        } else {
                            None
                        };
                        let mirror_pending = epoch.mirrors.get(&lid).map(|m| m.pending_token);
                        let collective_graphs: Vec<String> = launches
                            .lock()
                            .unwrap()
                            .iter()
                            .map(|(_, _, g)| g.clone())
                            .collect();
                        (
                            collective_graphs,
                            owner_pending,
                            mirror_pending,
                            rank == 0 && lives[0].mtp.is_some(),
                        )
                    })
                })
            })
            .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        },
    );

    // Zero wide `resume1` launches on any rank; exactly 4 rank-local `restore1` launches.
    let local_graphs = world.dp_ep_step_telemetry().recent_local_graphs;
    assert_eq!(
        local_graphs
            .iter()
            .filter(|g| g.as_str() == "resume1")
            .count(),
        0,
        "wide resume1 must never fire on rank 0 when narrow-resume* is active: {local_graphs:?}"
    );
    assert_eq!(
        local_graphs
            .iter()
            .filter(|g| g.as_str() == "restore1")
            .count(),
        4,
        "all 4 ranks must execute restore1 during NarrowJoin: {local_graphs:?}"
    );

    let owner_pending = per_rank[0]
        .1
        .expect("rank 0 must install MTP sidecar with token-1 pending");
    assert!(per_rank[0].3);
    for (rank, (graphs, _, mirror_pending, _)) in per_rank.iter().enumerate() {
        assert_eq!(
            graphs,
            &vec!["narrow-resume1".to_string()],
            "rank {rank} must launch lockstep narrow-resume1 through the LaunchGate"
        );
        if rank > 0 {
            assert_eq!(
                *mirror_pending,
                Some(i64::from(owner_pending)),
                "follower rank {rank} LiveMirror must receive token-1 pending from exchange_outcomes"
            );
        }
    }
}

#[test]
fn widen_immediate_after_narrow_join_drains_deferred_resume_with_monotonic_sequence() {
    let world = make_dp_ep_world(2);
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 4,
    )));
    let mut s = make_cross_rank_test_serving(&world, 0, true, true, true);
    s.submission = 40;
    for (name, kind) in [
        ("restore1", crate::contract_stage::kind::RESTORE),
        ("resume1", crate::contract_stage::kind::RESUME),
        ("narrow-resume1", crate::contract_stage::kind::RESUME),
    ] {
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
    let menu = s.build_narrow_graph_menu();
    let mut epoch = DualModeEpochState::new(Arc::clone(&dm), menu);
    let (conn, _client) = crate::serve::tests::deferred_pair();
    let mut live = crate::serve::tests::test_live(conn);
    live.lane_uid = 88;
    live.slot = 0;
    live.state_slot = s.live_state_slot(0);
    live.ids = Arc::new((0..32u32).collect());
    live.budget = 16;
    live.sampling = ember_core::stage::Sampling {
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        ..Default::default()
    };
    live.pages = vec![0, 1];
    live.resume = crate::contract_stage::Resume {
        generation: 1,
        prefix_len: 32,
        prefix_slot: 10,
        snapshot_slot: 11,
        page_base: 0,
    };
    s.prefill_begin_with_cap(&mut live, None, 1)
        .expect("stage exact-resume ladder");
    let lid = dual_mode_lane_id(0, 88);
    epoch.enrolled_lanes.insert(lid);
    epoch.mirrored_lanes.insert(lid);
    epoch.narrow_slots_by_lane.insert(lid, 0);

    // Simulate `NarrowJoin`'s `execute_rank_local_state_burst` running `restore1` at seq 41.
    s.submission = 41;
    s.skip_leading_owner_local_init_or_restore(&mut live);
    assert_eq!(live.mtp_prefill.as_ref().unwrap().next, 1);
    assert_eq!(
        live.mtp_prefill.as_ref().unwrap().reports[1].sequence,
        42,
        "trailing resume1 must be bumped strictly past restore1's submission sequence"
    );

    let mut lives = vec![live];
    // While Narrow, local rungs keep deferring `resume1`.
    s.advance_dp_ep_local_rungs_for_mode(&mut lives, Some(&epoch))
        .expect("narrow defer");
    assert!(lives[0].mtp.is_none());

    // `WidenImmediate` switches to Wide and clears narrow membership; local rungs now
    // drain wide `resume1` cleanly and keep `self.submission` synced.
    dm.force_widen();
    epoch.enrolled_lanes.clear();
    epoch.mirrored_lanes.clear();
    epoch.narrow_slots_by_lane.clear();
    s.advance_dp_ep_local_rungs_for_mode(&mut lives, Some(&epoch))
        .expect("wide drain");
    assert!(
        lives[0].mtp.is_some(),
        "WidenImmediate must drain deferred wide resume1 cleanly"
    );
    assert!(lives[0].mtp_prefill.is_none());
    assert!(s.submission >= 42);
}

#[test]
fn legacy_package_without_narrow_resume_does_not_defer_local_resume_or_emit_next_narrow_resume() {
    let world = make_dp_ep_world(2);
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 4,
    )));
    let mut s = make_cross_rank_test_serving(&world, 0, true, true, true);
    for (name, kind) in [
        ("restore1", crate::contract_stage::kind::RESTORE),
        ("resume1", crate::contract_stage::kind::RESUME),
    ] {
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
    let menu = s.build_narrow_graph_menu();
    assert!(menu.resume_graphs.is_empty());
    let mut epoch = DualModeEpochState::new(Arc::clone(&dm), menu);
    let (conn, _client) = crate::serve::tests::deferred_pair();
    let mut live = crate::serve::tests::test_live(conn);
    live.lane_uid = 99;
    live.slot = 0;
    live.state_slot = s.live_state_slot(0);
    live.ids = Arc::new((0..32u32).collect());
    live.budget = 16;
    live.sampling = ember_core::stage::Sampling {
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        ..Default::default()
    };
    live.pages = vec![0, 1];
    live.resume = crate::contract_stage::Resume {
        generation: 1,
        prefix_len: 32,
        prefix_slot: 10,
        snapshot_slot: 11,
        page_base: 0,
    };
    s.prefill_begin_with_cap(&mut live, None, 1)
        .expect("stage legacy exact-resume ladder");
    let lid = dual_mode_lane_id(0, 99);
    epoch.enrolled_lanes.insert(lid);
    epoch.mirrored_lanes.insert(lid);
    epoch.narrow_slots_by_lane.insert(lid, 0);
    s.skip_leading_owner_local_init_or_restore(&mut live);

    let mut lives = vec![live];
    // Report must NEVER emit `next_narrow_resume = Some(...)` when `resume_graphs` is empty.
    let rep = s
        .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
        .expect("build report on legacy package");
    assert_eq!(rep.lanes.len(), 1);
    assert_eq!(rep.lanes[0].next_narrow_resume, None);

    // Local rungs must NOT stall on a legacy package without `narrow-resume*`.
    s.advance_dp_ep_local_rungs_for_mode(&mut lives, Some(&epoch))
        .expect("legacy package drains resume1 locally");
    assert!(lives[0].mtp.is_some());
}

#[test]
fn cached_head_sig_tracks_front_insertion_prefix_seq_and_poison() {
    let world = crate::rank_group::RankWorld::new(vec![0, 1]).expect("2-rank world");
    let mut s = make_cross_rank_test_serving(&world, 0, true, true, true);
    let mk_entry = |slot: i64, len: usize| {
        make_transfer_test_cached_entry(
            slot,
            slot as u64,
            0,
            (0..len as u32).collect(),
            vec![0, 1],
            None,
            None,
            false,
        )
    };

    // Seed two entries `[slot 10 (front), slot 11 (back)]`.
    s.cached.push_back(mk_entry(10, 32));
    s.cached.push_back(mk_entry(11, 32));
    let sig0 = s.cached_head_sig();

    // Evict front (`slot 10`) and `push_front` a new entry (`slot 12`, same len 2, SAME back
    // `slot 11`): signature MUST change even though `cached.len()` and `cached.back()` did not!
    s.cached.pop_front();
    s.cached.push_front(mk_entry(12, 48));
    let sig1 = s.cached_head_sig();
    assert_ne!(
        sig0, sig1,
        "push_front with unchanged back and len must invalidate cached_head_sig"
    );

    // `prefix_seq` bump alone (e.g. LRU promotion or mid-deque update) must invalidate.
    s.prefix_seq = s.prefix_seq.wrapping_add(1);
    let sig2 = s.cached_head_sig();
    assert_ne!(
        sig1, sig2,
        "prefix_seq bump must invalidate cached_head_sig"
    );

    // Poisoning the front entry must invalidate.
    s.cached.front_mut().unwrap().poisoned = true;
    let sig3 = s.cached_head_sig();
    assert_ne!(
        sig2, sig3,
        "front entry poison must invalidate cached_head_sig"
    );
}

#[test]
fn commit_mirror_and_narrow_join_arm_dsml_owner_lanes_for_post_widen_width_one() {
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

    let tokenizer = Arc::new(
        ember_core::Tokenizer::from_json(
            r#"{"model":{"type":"BPE","vocab":{"<":0,"ĠinvokeĠname='run'>":1,"</":2,"Ġinvoke>":3,"Ġcalls>":4,"x":5}},"added_tokens":[{"id":6,"content":"｜DSML｜","special":false}]}"#
                .as_bytes(),
        )
        .unwrap(),
    );
    let mut dsml_cfg = ember_core::tool_parser::ParserConfig::new(
        ember_core::tool_parser::NativeToolFormat::Dsml {
            tag_separator: " ".into(),
        },
    );
    dsml_cfg.declared_tools = Some(vec!["run".into()]);
    let mask_layout = crate::packed_mask_contract::Layout {
        batch: 8,
        depth: 7,
        width: 8,
        words: 1,
        drafts_va: 4096,
        mask_va: 8192,
    };

    let make_serving = |rank: usize| {
        let mut s = make_cross_rank_test_serving(&world, rank, true, true, true);
        s.max_batch = 8;
        s.page_tokens = 16;
        s.state_block_rows = 1;
        s.slot_lo = 9;
        s.slot_hi = 16;
        s.snapshot_row_lo = 9;
        s.packed_masks = crate::serve::mtp::packed_mask::PackedMasks::for_boot_with_width_one(
            Some(mask_layout),
            true,
            true,
            &tokenizer,
        )
        .expect("packed_masks");
        for (name, kind) in [
            ("init1", crate::contract_stage::kind::INIT),
            ("snapshot1", crate::contract_stage::kind::SNAPSHOT),
            ("restore1", crate::contract_stage::kind::RESTORE),
        ] {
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
    };

    // --- Part A: CommitMirror (Wide -> Narrow) arms relocated/in-place DSML owner ---
    let lane_gen = 42i64;
    let lane_uid = 42u64;
    let lane_id = dual_mode_lane_id(0, lane_uid);
    let restored_gen = dm.alloc_slot_epoch(0, lane_gen);
    let snap = crate::dual_mode::WideLaneSnapshot {
        lane_id,
        owner_rank: 0,
        owner_slot: 0,
        consumed_tokens: 28,
        pending_token: Some(5),
        penalties_active: false,
        block_digests: vec![[0xaa; 16]],
        page_ids: vec![1, 2],
    };
    let geom = crate::dual_mode::TransferGeometry {
        page_tokens: 16,
        ..Default::default()
    };
    let plan = crate::dual_mode::plan_wide_to_narrow(
        &[snap],
        2,
        &vec![BTreeSet::new(); 2],
        &[64; 2],
        8,
        geom,
    )
    .expect("plan");
    let live_commit = LiveCommitLane {
        lane_id,
        owner_rank: 0,
        owner_slot: 0,
        consumed_tokens: 28,
        pending_token: Some(5),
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

    let (commit_armed, join_init_armed, join_restore_armed) = std::thread::scope(|scope| {
        let h0 = scope.spawn(|| {
            let mut s0 = make_serving(0);
            let mut limits = Limits {
                max_new_tokens: 64,
                context_tokens: 4096,
                eos_ids: vec![5],
                eos: EosPolicy::new(false, 20),
                lag_tokens: Some(0),
                vocab: 32,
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
                Some(5),
                None,
                false,
                Vec::new(),
                Some(10),
            );
            let sidecar = crate::mtp_serve::ServingLane {
                lane: mtp_lane,
                limits: limits.clone(),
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
            live0.pending = 5;
            live0.mtp = Some(sidecar);
            let mut native = crate::serve::native::NativeStream::new(dsml_cfg.clone(), "call_");
            native.mask = Some(
                crate::serve::mtp::packed_mask::MaskLane::new(&dsml_cfg, false, &[5], &[])
                    .unwrap(),
            );
            live0.native = Some(native);

            let mut e0 = DualModeEpochState::new(
                Arc::clone(&dm),
                NarrowGraphMenu {
                    has_narrow_prefill: true,
                    ..Default::default()
                },
            );
            let mut lives0 = vec![live0];
            assert!(
                !s0.packed_masks
                    .as_ref()
                    .unwrap()
                    .width_one_ready_for(&lives0),
                "pre-commit lane starts unarmed"
            );
            s0.commit_rank_phase2(
                &mut e0,
                None,
                &plan,
                std::slice::from_ref(&live_commit),
                std::slice::from_ref(&meta),
                &mut lives0,
            )
            .expect("rank 0 phase2");
            let commit_ready = s0
                .packed_masks
                .as_ref()
                .unwrap()
                .width_one_ready_for(&lives0);

            // --- Part B: NarrowJoin Init (slot 1) + Restore (slot 2) arm DSML owners ---
            let mk_join_live = |uid: u64, slot: i64, gen: i64, prefix_len: usize| {
                let (c, _cl) = crate::serve::tests::deferred_pair();
                let mut l = crate::serve::tests::test_live(c);
                l.lane_uid = uid;
                l.slot = slot;
                l.state_slot = s0.live_state_slot(slot);
                l.resume.generation = gen;
                l.resume.prefix_len = prefix_len;
                l.ids = Arc::new(vec![5u32; 32]);
                l.budget = 32;
                l.sampling = ember_core::stage::Sampling {
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    ..Default::default()
                };
                l.pages = vec![3, 4];
                let mut nat = crate::serve::native::NativeStream::new(dsml_cfg.clone(), "call_");
                nat.mask = Some(
                    crate::serve::mtp::packed_mask::MaskLane::new(&dsml_cfg, false, &[5], &[])
                        .unwrap(),
                );
                l.native = Some(nat);
                l
            };
            let join_init_uid = 101u64;
            let join_restore_uid = 102u64;
            let init_gen = 55i64;
            let restore_gen = 66i64;
            lives0.push(mk_join_live(join_init_uid, 1, 10, 0));
            lives0.push(mk_join_live(join_restore_uid, 2, 11, 16));

            let ann_init = NarrowJoinAnnouncement {
                lane_id: dual_mode_lane_id(0, join_init_uid),
                owner_rank: 0,
                owner_local_slot: 1,
                generation: 10,
                prompt_tokens: Arc::new(vec![5u32; 32]),
                prompt_blocks: Arc::from([]),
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
            let mut assign_restore = make_cross_rank_assignment(
                0,
                0,
                join_restore_uid,
                &[5u32; 32],
                16,
                10,
                true,
                true,
            );
            assign_restore.announcement.owner_local_slot = 2;
            assign_restore.announcement.generation = 11;
            assign_restore.announcement.owner_local_prefix_len = 16;
            assign_restore.announcement.owner_local_snapshot_row = Some(10);
            assign_restore.announcement.owner_local_prefix_pages = vec![3];
            assign_restore.announcement.eos_count = 0;
            assign_restore.narrow_slot = 2;
            assign_restore.narrow_generation = restore_gen;
            if let Some(ref mut h) = assign_restore.hydration {
                h.page_copies = vec![crate::dual_mode::PeerPageCopy {
                    lane_id: assign_restore.announcement.lane_id,
                    src_rank: 0,
                    dst_rank: 1,
                    block_index: 0,
                    src_page_id: 3,
                    bytes: 113_920,
                }];
            }
            let assigns = vec![
                crate::dual_mode::live::NarrowJoinAssignment {
                    announcement: ann_init,
                    narrow_slot: 1,
                    narrow_generation: init_gen,
                    hydration: None,
                    hydration_src_snapshot_row: None,
                },
                assign_restore,
            ];
            s0.apply_narrow_joins(&mut e0, &assigns, &mut lives0)
                .expect("rank 0 narrow joins");

            // Simulate narrow prefill completion -> WidenImmediate with zero extra restore:
            for (idx, expected_gen) in [(1usize, init_gen), (2usize, restore_gen)] {
                let sidecar = crate::mtp_serve::ServingLane {
                    lane: Lane::from_planning_state(
                        expected_gen,
                        32,
                        32,
                        0,
                        0,
                        Some(5),
                        None,
                        false,
                        Vec::new(),
                        Some(10),
                    ),
                    limits: limits.clone(),
                    host_stop: false,
                    host_stopped: false,
                    skipped: 0,
                    force_width_one: false,
                    ledger_committed: false,
                    acceptance: Default::default(),
                    forecast: Default::default(),
                    survival: Default::default(),
                };
                lives0[idx].mtp_prefill = None;
                lives0[idx].mtp = Some(sidecar);
            }
            let pm = s0.packed_masks.as_ref().unwrap();
            let init_ready = pm.is_width_one_armed(1, init_gen);
            let restore_ready = pm.is_width_one_armed(2, restore_gen);
            assert!(
                pm.width_one_ready_for(&lives0),
                "all 3 carried-over DSML lanes (CommitMirror + NarrowJoin Init + Restore) must be immediately width-1 ready after WidenImmediate"
            );
            (commit_ready, init_ready, restore_ready)
        });

        let h1 = scope.spawn(|| {
            let mut s1 = make_serving(1);
            let mut e1 = DualModeEpochState::new(
                Arc::clone(&dm),
                NarrowGraphMenu {
                    has_narrow_prefill: true,
                    ..Default::default()
                },
            );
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

            let ann_init = NarrowJoinAnnouncement {
                lane_id: dual_mode_lane_id(0, 101),
                owner_rank: 0,
                owner_local_slot: 1,
                generation: 10,
                prompt_tokens: Arc::new(vec![5u32; 32]),
                prompt_blocks: Arc::from([]),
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
            let mut assign_restore =
                make_cross_rank_assignment(0, 0, 102, &[5u32; 32], 16, 10, true, true);
            assign_restore.announcement.owner_local_slot = 2;
            assign_restore.announcement.generation = 11;
            assign_restore.announcement.owner_local_prefix_len = 16;
            assign_restore.announcement.owner_local_snapshot_row = Some(10);
            assign_restore.announcement.owner_local_prefix_pages = vec![3];
            assign_restore.announcement.eos_count = 0;
            assign_restore.narrow_slot = 2;
            assign_restore.narrow_generation = 66;
            if let Some(ref mut h) = assign_restore.hydration {
                h.page_copies = vec![crate::dual_mode::PeerPageCopy {
                    lane_id: assign_restore.announcement.lane_id,
                    src_rank: 0,
                    dst_rank: 1,
                    block_index: 0,
                    src_page_id: 3,
                    bytes: 113_920,
                }];
            }
            let assigns = vec![
                crate::dual_mode::live::NarrowJoinAssignment {
                    announcement: ann_init,
                    narrow_slot: 1,
                    narrow_generation: 55,
                    hydration: None,
                    hydration_src_snapshot_row: None,
                },
                assign_restore,
            ];
            s1.apply_narrow_joins(&mut e1, &assigns, &mut lives1)
                .expect("rank 1 narrow joins");
        });
        let res = h0.join().expect("rank 0 joined");
        h1.join().expect("rank 1 joined");
        res
    });
    assert!(commit_armed, "CommitMirror must arm owner DSML lane");
    assert!(join_init_armed, "NarrowJoin Init must arm owner DSML lane");
    assert!(
        join_restore_armed,
        "NarrowJoin Restore must arm owner DSML lane"
    );
}

#[test]
fn apply_narrow_joins_cross_rank_upgrade_preserves_local_parent_slot_shared_pages_and_chains_early_publish(
) {
    use crate::dual_mode::transfer::test_vram::MockVramPeerBackend;
    use crate::dual_mode::transfer::{PeerRankMemory, PeerRowPool};
    use crate::session::KvPlane;

    let world = make_dp_ep_world(2);
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 4,
    )));
    let page_tokens = 16usize;
    let prompt: Vec<u32> = (0..80u32).map(|i| 900 + i).collect(); // 5 blocks (80 tokens)
    let page_bytes = 64u64;
    let row_bytes = 128usize;

    // 2-rank synthetic peer memory table + MockVramPeerBackend to verify bit-exact
    // P2P into blocks 2..4 AND zero writes onto rank 1's shared local pages 0..2!
    let rank_mem = |rank: usize| {
        let base = ((rank as u64) + 1) << 36;
        PeerRankMemory {
            rank,
            context: 0xE000 + rank as u64,
            kv_planes: vec![KvPlane::single_segment(base + 0x0100_0000, page_bytes, 64)],
            state_pool: PeerRowPool {
                base_va: base + 0x2000_0000,
                row_stride: row_bytes as u64,
                rows: 32,
            },
            state_block_rows: 1,
            histogram_pool: None,
        }
    };
    let mem = dm
        .register_peer_memory(rank_mem(0))
        .expect("reg rank 0")
        .or_else(|| dm.register_peer_memory(rank_mem(1)).expect("reg rank 1"))
        .expect("peer memory table ready");
    let backend = Arc::new(MockVramPeerBackend::from_memory(&mem));
    dm.install_test_backend(Arc::clone(&backend));

    // Seed Rank 0's parked checkpoint at 64 tokens (blocks 0..4, pages 10..14, snapshot row 9).
    for b in 0..4u32 {
        let (va, ctx, len) = mem.kv_run_va(0, 0, 10 + b, 1).unwrap();
        backend.write_bytes(ctx, va, &vec![0xA0 + b as u8; len]);
    }
    let (s0_va, s0_ctx, s0_len) = mem.state_row_va(0, 9).unwrap();
    backend.write_bytes(s0_ctx, s0_va, &vec![0x5A; s0_len]);

    // Seed Rank 1's shared local parent `S0` (slot 10, 32 tokens = blocks 0..2, pages 0..2)
    // with distinct canary bytes (`0x11`, `0x22`) that MUST remain untouched!
    for (p, canary) in [(0u32, 0x11u8), (1u32, 0x22u8)] {
        let (va, ctx, len) = mem.kv_run_va(1, 0, p, 1).unwrap();
        backend.write_bytes(ctx, va, &vec![canary; len]);
    }

    // Build a cross-rank upgrade assignment: Rank 1 has `owner_local_prefix_len = 32`
    // (blocks 0..2), upgraded to Rank 0's 64-token checkpoint (blocks 0..4).
    // Include blocks 0..2 in `page_copies` too to prove `apply_narrow_joins` defense-in-depth
    // never overwrites `lane.pages[0..2]`!
    let mut assignment = make_cross_rank_assignment(1, 0, 88, &prompt, 64, 9, true, true);
    assignment.announcement.owner_local_prefix_len = 32;
    assignment.announcement.owner_local_snapshot_row = Some(10);
    assignment.announcement.owner_local_prefix_pages = vec![0, 1];
    if let Some(ref mut hyd) = assignment.hydration {
        for c in &mut hyd.page_copies {
            c.src_page_id = 10 + c.block_index as u32;
        }
    }

    let (
        prefix_len_after,
        prefix_slot_after,
        first_prefill_start,
        early_slot,
        chain_parent,
        parked_count_after_sync,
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
            let pool = s1.kv_pool.as_ref().expect("kv_pool").clone();
            // Seed local `CachedPrefix` parent `S0` (slot 10, 32 tokens = pages [0, 1]).
            let parent_lease = pool.lease(2).expect("lease 2 parent pages");
            let parent_pages: Vec<i32> = parent_lease.pages().iter().map(|&p| p as i32).collect();
            assert_eq!(parent_pages, vec![0, 1]);
            let mut parent_entry = make_transfer_test_cached_entry(
                10,
                1,
                0,
                prompt[..32].to_vec(),
                parent_pages.clone(),
                Some(parent_lease),
                None,
                false,
            );
            if let Some(boot) = s1.prefix_boot.as_ref() {
                if let Some(key) =
                    crate::serve::store_key(boot, &prompt[..32], false, &s1.render, 32)
                {
                    parent_entry.key = key;
                }
            }
            parent_entry.claim_reader();
            s1.cached.push_back(parent_entry);

            // Admit lane on Rank 1 hitting local `S0` (pages [0, 1] shared, [2, 3, 4] leased).
            let (conn, _client) = crate::serve::tests::deferred_pair();
            let mut live1 = crate::serve::tests::test_live(conn);
            live1.lane_uid = 88;
            live1.slot = 0;
            live1.state_slot = s1.live_state_slot(0);
            live1.ids = Arc::new(prompt.clone());
            live1.budget = 32;
            live1.sampling = ember_core::stage::Sampling {
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                ..Default::default()
            };
            live1.session_boundary = 32;
            live1.exact_end_ok = true;
            live1.state_arm = crate::prefix_cache::StateArm::Speculative;
            s1.reserved_snapshots.insert(11);
            let tail_lease = pool.lease(3).expect("lease 3 tail pages");
            let mut lane_pages = parent_pages;
            lane_pages.extend(tail_lease.pages().iter().map(|&p| p as i32));
            live1.pages = lane_pages; // [0, 1, 2, 3, 4]
            live1.pool_lease = Some(tail_lease);
            live1.resume = crate::contract_stage::Resume {
                generation: 1,
                prefix_len: 32,
                prefix_slot: 10,
                snapshot_slot: 11,
                page_base: 0,
            };
            live1.prefix_ticket = Some(s1.prefix_hook.grant_fresh());
            s1.prefill_begin_with_cap(&mut live1, None, 1)
                .expect("initial local-hit prefill ladder");

            let mut e1 = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
            let mut lives1 = vec![live1];
            s1.apply_narrow_joins(&mut e1, std::slice::from_ref(&assignment), &mut lives1)
                .expect("rank 1 apply_narrow_joins");

            let lane = &mut lives1[0];
            let prefix_len_after = lane.resume.prefix_len;
            let prefix_slot_after = lane.resume.prefix_slot;
            let first_prefill_start = lane
                .mtp_prefill
                .as_ref()
                .and_then(|st| st.reports.get(st.next))
                .map(|r| r.prompt_start)
                .expect("next prefill rung");

            // Simulate suffix prefill + trailing `snapshot*(80 -> 11)` completing, then call
            // `advance_dp_ep_local_rungs_for_mode` (triggers `publish_early_prefill_prefixes`!)
            // and `sync_parked_checkpoints_if_dirty` (zero-lag sync before next `agree_step`).
            let _ = lane.mtp_prefill.take();
            lane.cache_boundary = prompt.len();
            lane.state_arm = crate::prefix_cache::StateArm::Speculative;
            s1.advance_dp_ep_local_rungs_for_mode(&mut lives1, Some(&e1))
                .expect("local rungs + early prefix publish");
            s1.sync_parked_checkpoints_if_dirty(&mut e1);

            let early_slot = lives1[0].early_prefix_slot;
            let chain_parent = s1
                .cached
                .iter()
                .find(|e| e.slot == 11)
                .and_then(|e| e.parent_slot());
            let parked_count = dm.parked_checkpoint_count();

            // Verify finalizer cleanly releases the early pin and leaves `S0` + child `11` valid.
            s1.publish_lane_prefix(&mut lives1[0]);
            assert_eq!(lives1[0].early_prefix_slot, None);
            assert!(
                !s1.cached.iter().any(|e| e.slot == 11 && e.in_use),
                "early pin on slot 11 must release cleanly on finish"
            );
            (
                prefix_len_after,
                prefix_slot_after,
                first_prefill_start,
                early_slot,
                chain_parent,
                parked_count,
            )
        });
        h0.join().expect("rank 0");
        h1.join().expect("rank 1")
    });

    // Shared local `S0` pages `[0, 1]` on Rank 1 must retain exact original canaries (never overwritten!).
    for (p, canary) in [(0u32, 0x11u8), (1u32, 0x22u8)] {
        let (va, ctx, len) = mem.kv_run_va(1, 0, p, 1).unwrap();
        assert_eq!(
            backend.read_bytes(ctx, va, len),
            vec![canary; len],
            "shared local CachedPrefix page {p} must never be overwritten during cross-rank upgrade"
        );
    }
    // Exclusively leased suffix pages `[2, 3]` on Rank 1 must hold Rank 0's blocks 2..4 bit-exact!
    for b in 2..4u32 {
        let (va, ctx, len) = mem.kv_run_va(1, 0, b, 1).unwrap();
        assert_eq!(
            backend.read_bytes(ctx, va, len),
            vec![0xA0 + b as u8; len],
            "leased suffix page {b} must receive Rank 0's block {b} bit-exact"
        );
    }
    assert_eq!(
        prefix_len_after, 32,
        "local parent prefix_len must stay intact for pool_lease ownership"
    );
    assert_eq!(
        prefix_slot_after, 10,
        "local parent prefix_slot must stay intact for chain extension"
    );
    assert_eq!(
        first_prefill_start, 64,
        "upgraded prefill ladder must resume at cross-rank hit_tokens=64, skipping 32..64!"
    );
    assert_eq!(
        early_slot,
        Some(11),
        "advance_dp_ep_local_rungs_for_mode must publish early prefill checkpoint at slot 11"
    );
    assert_eq!(
        chain_parent,
        Some(10),
        "early-published slot 11 must chain cleanly onto local parent slot 10"
    );
    assert!(
        parked_count_after_sync >= 2,
        "sync_parked_checkpoints_if_dirty must immediately publish early checkpoint into DualModeWorldState"
    );
    let _ = page_tokens;
}

#[test]
fn steady_wide_dual_mode_bypass_skips_c128_c256_c512_and_runs_c64_or_mirror_in_flight() {
    use crate::dual_mode::{DualModePolicy, ExecutionMode};
    use crate::rank_group::{DpEpStepDecision, DpEpStepKind};

    let policy = DualModePolicy::for_narrow_lanes(4, 32);
    let enter_max = policy.enter_max_lanes;
    let dm = Arc::new(DualModeWorldState::new(policy));
    let epoch = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());

    let mk_spec = |toks: [usize; 4], fleet_live_lanes: usize| DpEpStepDecision {
        kind: DpEpStepKind::Speculative,
        generation: 1,
        world_step: 1,
        graph: "packed-verify128x8-drafts7-tokens512".into(),
        per_rank_actions: Vec::new(),
        local_live_tokens: toks.to_vec(),
        active_ranks: vec![true; 4],
        fingerprint: ember_cuda::BatchFingerprint::unshaped(),
        split_midpoint_verify: None,
        hetero_parked_decode: 0,
        fleet_live_lanes,
        hetero_split: None,
        cp_prefill: None,
    };

    // Fallback lower bound when `fleet_live_lanes == 0`, plus exact count when
    // narrowed packed-verify tokens clamp `local_live_tokens` (e.g. b16w8p47v at C64).
    let lb_c512 = wide_decision_fleet_lane_lower_bound(&mk_spec([512, 512, 512, 512], 0), 8);
    let lb_c256 = wide_decision_fleet_lane_lower_bound(&mk_spec([395, 395, 395, 395], 0), 8);
    let lb_c64_narrowed = wide_decision_fleet_lane_lower_bound(&mk_spec([47, 47, 47, 47], 64), 8);
    assert_eq!(lb_c512, 256);
    assert_eq!(lb_c256, 196);
    assert_eq!(lb_c64_narrowed, 64);

    // Narrow mode never skips even with high count.
    assert_eq!(dm.active_mode(), ExecutionMode::Narrow);
    assert!(!can_skip_steady_wide_dual_mode_turn(&epoch, lb_c512));

    // Switch to Wide via `observe_wave`: steady C64..C512 (`> 1.5 * enter_max`)
    // skip; `<= 1.5 * enter_max` (48 when `enter_max == 32`) enters dual_mode_step_turn.
    let _ = dm.observe_wave(crate::dual_mode::DualModeObservation {
        active_lanes: 256,
        active_fleet_pages: 4096,
        pages_per_rank: 65536,
        min_peer_free_pages: 60000,
        pending_mirror_pages: 0,
    });
    let bypass_floor = enter_max.saturating_add(enter_max / 2);
    assert_eq!(dm.active_mode(), ExecutionMode::Wide);
    assert!(can_skip_steady_wide_dual_mode_turn(&epoch, lb_c512));
    assert!(can_skip_steady_wide_dual_mode_turn(&epoch, lb_c256));
    assert!(can_skip_steady_wide_dual_mode_turn(&epoch, lb_c64_narrowed));
    assert!(can_skip_steady_wide_dual_mode_turn(
        &epoch,
        bypass_floor.saturating_add(1)
    ));
    assert!(
        !can_skip_steady_wide_dual_mode_turn(&epoch, bypass_floor),
        "threshold must stay strict so C1..1.5*enter_max always enters dual_mode_step_turn"
    );
    assert!(!can_skip_steady_wide_dual_mode_turn(&epoch, 0));

    // Non-decode/spec steps reset lower bound to 0 so dual-mode re-checks next round.
    let mut done = mk_spec([512, 512, 512, 512], 256);
    done.kind = DpEpStepKind::Done;
    assert_eq!(wide_decision_fleet_lane_lower_bound(&done, 8), 0);
}

#[test]
fn reset_low_load_dwell_clears_idle_dwell_without_clearing_active_mirror() {
    let mut policy = DualModePolicy::for_narrow_lanes(4, 32);
    policy.enter_dwell_rounds = 3;
    let mut ctrl = crate::dual_mode::DualModeController::new(policy);
    let wide_obs = crate::dual_mode::DualModeObservation {
        active_lanes: 64,
        active_fleet_pages: 64,
        pages_per_rank: 65_536,
        min_peer_free_pages: 60_000,
        pending_mirror_pages: 0,
    };
    let narrow_obs = crate::dual_mode::DualModeObservation {
        active_lanes: 8,
        pending_mirror_pages: 1,
        ..wide_obs
    };
    let _ = ctrl.observe(wide_obs);
    assert_eq!(ctrl.mode(), ExecutionMode::Wide);
    let _ = ctrl.observe(narrow_obs);
    let _ = ctrl.observe(narrow_obs);
    assert_eq!(ctrl.low_load_dwell(), 2);
    ctrl.reset_low_load_dwell();
    assert_eq!(ctrl.low_load_dwell(), 0);
    // Requires a full `enter_dwell_rounds` (3) streak again, not 1 leftover round.
    assert!(matches!(
        ctrl.observe(narrow_obs),
        crate::dual_mode::ModeAction::Stay(_)
    ));
    assert!(matches!(
        ctrl.observe(narrow_obs),
        crate::dual_mode::ModeAction::Stay(_)
    ));
    assert!(matches!(
        ctrl.observe(narrow_obs),
        crate::dual_mode::ModeAction::BeginNarrowMirror { .. }
    ));
    // Calling reset while a mirror is already in flight leaves `mirror_in_flight` intact.
    ctrl.reset_low_load_dwell();
    assert!(ctrl.mirror_in_flight());
}

#[test]
fn unique_active_lane_pages_deduplicates_shared_pages_and_skips_done_lanes() {
    let world = crate::rank_group::RankWorld::new(vec![0, 1]).expect("2-rank world");
    let mut s = make_cross_rank_test_serving(&world, 0, true, true, true);
    let prompt: Vec<u32> = (0..64).collect();
    let (mut shared_a, _pa) = make_shared_head_local_miss_lane(&mut s, 1, &prompt, 32, 8, false);
    shared_a.pages = vec![10, 11, 12, -1];
    let (mut shared_b, _pb) = make_shared_head_local_miss_lane(&mut s, 2, &prompt, 32, 8, false);
    shared_b.pages = vec![10, 11, 13];
    let (mut done_lane, _pc) = make_shared_head_local_miss_lane(&mut s, 3, &prompt, 32, 8, false);
    done_lane.pages = vec![99, 100];
    done_lane.done = true;
    assert_eq!(
        unique_active_lane_pages(&[shared_a, shared_b, done_lane]),
        4
    );
}

#[test]
fn cross_rank_narrow_join_binds_and_pins_source_rank_mirror_pages() {
    for exact_resume in [false, true] {
        let world = make_dp_ep_world(2);
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            2, 4,
        )));
        let prompt_len = if exact_resume { 48 } else { 64 };
        let prompt: Vec<u32> = (0..prompt_len as u32).map(|i| 900 + i).collect();
        let assignment = make_cross_rank_assignment(1, 0, 81, &prompt, 48, 9, true, true);
        let lane_id = assignment.announcement.lane_id;
        let prefix_digests = assignment.announcement.prompt_blocks[..3].to_vec();
        let source_pages = [11i32, 17, 23];
        let menu = if exact_resume {
            NarrowGraphMenu {
                resume_graphs: vec![(1, "narrow-resume1".to_string())],
                ..Default::default()
            }
        } else {
            NarrowGraphMenu::default()
        };

        std::thread::scope(|scope| {
            let menu0 = menu.clone();
            let dm0 = Arc::clone(&dm);
            let h0 = scope.spawn(|| {
                let mut s0 = make_cross_rank_test_serving(&world, 0, true, true, true);
                seed_cross_rank_source_cache(&mut s0, &assignment, &source_pages);
                let mut e0 = DualModeEpochState::new(dm0, menu0);
                let mut lives0 = Vec::new();
                s0.apply_narrow_joins(&mut e0, std::slice::from_ref(&assignment), &mut lives0)
                    .expect("source rank apply_narrow_joins");
                let mirror = e0
                    .mirrors
                    .get(&lane_id)
                    .expect("source rank must retain follower LiveMirror");
                assert_eq!(
                    &mirror.pages[..3],
                    &source_pages,
                    "source-rank mirror must bind cached KV pages instead of page 0 (exact_resume={exact_resume})"
                );
                assert!(
                    mirror.page_leases[..3].iter().all(Option::is_none),
                    "borrowed source-rank prefix blocks must not carry mirror-owned leases"
                );
                assert!(
                    s0.cached[0].in_use && s0.cached[0].shared_readers == 0,
                    "source checkpoint must retain exactly one mirror-lifetime reader pin (`in_use=true, shared_readers=0`) after join exit (exact_resume={exact_resume})"
                );
                let retire = crate::dual_mode::live::DualModeOutcomeBatch {
                    outcomes: vec![crate::dual_mode::runtime::NarrowStepOutcome {
                        lane_id,
                        accepted_tokens: 0,
                        new_pending_token: None,
                        finished: true,
                        newly_completed_blocks: Vec::new(),
                        spec_offered: 0,
                        spec_accepted: 0,
                    }],
                    grammar_masks: Vec::new(),
                    max_submission: s0.submission,
                };
                s0.apply_mirror_outcomes(&mut e0, &retire);
                assert!(
                    !s0.cached[0].in_use && s0.cached[0].shared_readers == 0,
                    "retiring source-rank mirror must release its lifetime reader pin"
                );
                for digest in &prefix_digests {
                    assert!(
                        s0.peer_block_cache.pin(*digest).is_none(),
                        "borrowed source prefix blocks must not be harvested into peer_block_cache"
                    );
                }
            });
            let dm1 = Arc::clone(&dm);
            let h1 = scope.spawn(|| {
                let mut s1 = make_cross_rank_test_serving(&world, 1, true, true, true);
                let (live1, _client) =
                    make_shared_head_local_miss_lane(&mut s1, 81, &prompt, 48, 10, true);
                let mut e1 = DualModeEpochState::new(dm1, menu);
                let mut lives1 = vec![live1];
                s1.apply_narrow_joins(&mut e1, std::slice::from_ref(&assignment), &mut lives1)
                    .expect("owner rank apply_narrow_joins");
            });
            h0.join().expect("rank 0 thread");
            h1.join().expect("rank 1 thread");
        });
    }
}

#[test]
fn cross_rank_narrow_join_source_mirror_fails_closed_when_snapshot_missing_or_reusing() {
    let world = make_dp_ep_world(2);
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 4,
    )));
    let prompt: Vec<u32> = (0..64u32).map(|i| 1100 + i).collect();
    let assignment = make_cross_rank_assignment(1, 0, 82, &prompt, 48, 9, true, true);

    let mut s_missing = make_cross_rank_test_serving(&world, 0, true, true, true);
    let mut e_missing = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
    let mut lives = Vec::new();
    assert!(
        s_missing
            .apply_narrow_joins(
                &mut e_missing,
                std::slice::from_ref(&assignment),
                &mut lives
            )
            .is_err(),
        "missing cached source snapshot row must fail closed instead of binding page 0"
    );

    let mut s_reusing = make_cross_rank_test_serving(&world, 0, true, true, true);
    seed_cross_rank_source_cache(&mut s_reusing, &assignment, &[11, 17, 23]);
    s_reusing.cached[0].row_reuse_inflight = true;
    let mut e_reusing = DualModeEpochState::new(dm, NarrowGraphMenu::default());
    assert!(
        s_reusing
            .apply_narrow_joins(
                &mut e_reusing,
                std::slice::from_ref(&assignment),
                &mut lives
            )
            .is_err(),
        "row_reuse_inflight source snapshot row must fail closed"
    );
    assert_eq!(s_reusing.cached[0].shared_readers, 0);
}

#[test]
fn narrow_join_cold_owner_skips_same_rank_parked_checkpoint_upgrade() {
    let world = make_dp_ep_world(2);
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 4,
    )));
    let prompt: Vec<u32> = (0..64u32).map(|i| 1300 + i).collect();
    let chain = crate::session_cache::BlockChain::new(16, [0u8; 32], &prompt);
    dm.register_parked_checkpoint(
        0,
        32,
        chain.hashes()[..2].to_vec(),
        Vec::new(),
        vec![5, 6],
        Some(9),
    );

    let sync = world.dp_ep_epoch_sync();
    std::thread::scope(|scope| {
        let h0 = scope.spawn(|| {
            let mut s0 = make_cross_rank_test_serving(&world, 0, true, true, true);
            let (live0, _client) =
                make_shared_head_local_miss_lane(&mut s0, 83, &prompt, 32, 10, true);
            let mut e0 = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
            let mut lives0 = vec![live0];
            let rep0 = s0
                .build_dual_mode_report(&mut e0, &mut lives0, 0, true, false, Vec::new())
                .expect("rank 0 report");
            let dec0 = dm
                .agree_step(0, rep0, Arc::clone(&sync))
                .expect("agree_step rank 0");
            match dec0.as_ref() {
                DualModeStepDecision::NarrowJoin { assignments, .. } => {
                    assert_eq!(assignments.len(), 1);
                    assert!(
                        assignments[0].hydration.is_none(),
                        "cold owner must not attach a same-rank parked checkpoint without local prefix binding"
                    );
                }
                other => panic!("expected NarrowJoin on rank 0, got {other:?}"),
            }
        });
        let h1 = scope.spawn(|| {
            let s1 = make_cross_rank_test_serving(&world, 1, true, true, true);
            let mut e1 = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
            let mut lives1 = Vec::new();
            let rep1 = s1
                .build_dual_mode_report(&mut e1, &mut lives1, 0, true, false, Vec::new())
                .expect("rank 1 report");
            let _ = dm
                .agree_step(1, rep1, Arc::clone(&sync))
                .expect("agree_step rank 1");
        });
        h0.join().expect("rank 0 thread");
        h1.join().expect("rank 1 thread");
    });
}

#[test]
fn narrow_join_intrawave_dedups_shared_checkpoint_kv_and_snapshot_p2p_copies() {
    use crate::dual_mode::transfer::test_vram::MockVramPeerBackend;
    use crate::dual_mode::transfer::{PeerRankMemory, PeerRowPool};
    use crate::dual_mode::PeerPageCopy;
    use crate::serve::tests::{pair, test_live};
    use crate::KvPlane;

    let world = make_dp_ep_world(3);
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        3, 8,
    )));
    let row_stride = 256usize;
    for r in 0..3usize {
        let base = ((r as u64) + 1) << 36;
        dm.register_peer_memory(PeerRankMemory {
            rank: r,
            context: 0xE000 + r as u64,
            kv_planes: vec![KvPlane::single_segment(base + 0x0100_0000, 64, 128)],
            state_pool: PeerRowPool {
                base_va: base + 0x2000_0000,
                row_stride: row_stride as u64,
                rows: 16,
            },
            state_block_rows: 1,
            histogram_pool: None,
        })
        .expect("register peer memory");
    }
    let table = dm.peer_memory_table().expect("peer table");
    let vram = Arc::new(MockVramPeerBackend::from_memory(&table));
    dm.install_test_backend(Arc::clone(&vram));
    let src_pages = [10i32, 11];
    for (idx, &p) in src_pages.iter().enumerate() {
        let (va, ctx, len) = table.kv_run_va(0, 0, p as u32, 1).unwrap();
        vram.write_bytes(ctx, va, &vec![0xA0 + idx as u8; len]);
    }
    let (r0_va, r0_ctx, _) = table.state_row_va(0, 9).unwrap();
    vram.write_bytes(r0_ctx, r0_va, &vec![0xC3u8; row_stride]);

    let prompt: Vec<u32> = (0..48u32).map(|i| 700 + i).collect();
    let mut a0 = make_cross_rank_assignment(0, 0, 601, &prompt, 32, 9, true, true);
    let mut a1 = make_cross_rank_assignment(2, 0, 602, &prompt, 32, 9, true, true);
    let mut a2 = make_cross_rank_assignment(1, 0, 603, &prompt, 32, 9, true, true);
    for (slot, a) in [&mut a0, &mut a1, &mut a2].into_iter().enumerate() {
        a.narrow_slot = slot;
        let hyd = a.hydration.as_mut().unwrap();
        hyd.page_copies.clear();
        for dst in 1..3usize {
            for (b, &sp) in src_pages.iter().enumerate() {
                hyd.page_copies.push(PeerPageCopy {
                    lane_id: a.announcement.lane_id,
                    src_rank: 0,
                    dst_rank: dst,
                    block_index: b,
                    src_page_id: sp as u32,
                    bytes: 64,
                });
            }
        }
    }
    let assignments = vec![a0, a1, a2];
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..3usize)
            .map(|r| {
                let dm_r = Arc::clone(&dm);
                let table_r = Arc::clone(&table);
                let vram_r = Arc::clone(&vram);
                let world_r = &world;
                let assigns = &assignments;
                let prompt_r = &prompt;
                scope.spawn(move || {
                    let mut s = make_cross_rank_test_serving(world_r, r, true, true, true);
                    s.slot_lo = 8;
                    s.slot_hi = 15;
                    if r == 0 {
                        seed_cross_rank_source_cache(&mut s, &assigns[0], &src_pages);
                    }
                    let mut lives = Vec::new();
                    let (uid, slot) = match r {
                        0 => (601, 0),
                        1 => (603, 2),
                        _ => (602, 1),
                    };
                    let mut live = test_live(pair().0);
                    live.lane_uid = uid;
                    live.slot = slot;
                    live.ids = prompt_r.clone().into();
                    live.pages = vec![40, 41, 42];
                    lives.push(live);
                    let mut epoch = DualModeEpochState::new(dm_r, NarrowGraphMenu::default());
                    s.apply_narrow_joins(&mut epoch, assigns, &mut lives)
                        .expect("apply_narrow_joins");
                    if r == 1 {
                        let m0 = &epoch.mirrors[&assigns[0].announcement.lane_id];
                        let m1 = &epoch.mirrors[&assigns[1].announcement.lane_id];
                        assert_eq!(&m0.pages[..2], &m1.pages[..2]);
                        assert!(m0.page_leases[..2].iter().all(Option::is_none));
                        assert!(m1.page_leases[..2].iter().all(Option::is_none));
                        for (b, &dst_p) in [40u32, 41].iter().enumerate() {
                            let (va, ctx, len) = table_r.kv_run_va(1, 0, dst_p, 1).unwrap();
                            assert_eq!(vram_r.read_bytes(ctx, va, len), vec![0xA0 + b as u8; len]);
                        }
                        for slot in 0..3usize {
                            let (va, ctx, len) = table_r.live_state_row_va(1, slot).unwrap();
                            assert_eq!(vram_r.read_bytes(ctx, va, len), vec![0xC3u8; len]);
                        }
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().expect("rank thread");
        }
    });
    assert_eq!(
        dm.health_snapshot().p2p_bytes_transferred,
        2 * (2 * 64 + row_stride as u64),
        "3 simultaneous followers must transfer the shared checkpoint KV pages and snapshot row only once per peer rank"
    );
}
