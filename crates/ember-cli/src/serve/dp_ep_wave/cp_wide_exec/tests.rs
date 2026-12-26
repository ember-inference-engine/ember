use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::super::prefill_select::FastU64Map;
use super::*;
use crate::rank_group::cp_prefill::CpPrefillTopology;
use crate::rank_group::DpEpStepKind;
use crate::serve::sim4::sim::{sim_serving, SimConfig};
use crate::serve::tests::{pair, pending_prefill_ladder, test_live};
use crate::serve::NetConn;

#[test]
fn warm_helper_mirrors_cover_reserve_before_reprobing() {
    for (mirrors, cold) in [(73, 0), (72, 0), (70, 2)] {
        assert_eq!(
            warm_helper_offer(64, 8, mirrors, cold, |_| panic!("redundant warm probe")),
            64
        );
    }
    assert_eq!(
        warm_helper_offer(64, 8, 70, 1, |target| {
            assert_eq!(target, 2);
            1
        }),
        63
    );
}

fn cp_world() -> Arc<RankWorld> {
    let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
        .expect("4-rank world");
    let contract = ember_core::ParallelismContract::dp_ep(
        4,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpExpertLayout::Interleaved,
        false,
    )
    .expect("dp_ep contract")
    .with_cp_prefill(Some(
        ember_core::CpPrefillContract::new(16_384, &[2, 4], true).expect("cp contract"),
    ))
    .expect("with cp");
    world.install_parallelism(contract).expect("install");
    world
}

fn seed_wide_cp_graphs(serving: &mut Serving) {
    let mk = |name: &str, kind: u64| ember_core::GraphContract {
        name: name.to_string(),
        kind,
        inputs: Vec::new(),
        draft_cursor_lag: None,
        pending_token: None,
        state_rows_per_request: 1,
    };
    serving.contracts.model.graphs = vec![
        mk("init1", crate::contract_stage::kind::INIT),
        mk("snapshot1", crate::contract_stage::kind::SNAPSHOT),
        mk("prefill4096", crate::contract_stage::kind::PREFILL),
        mk(
            "terminal_prefill4096",
            crate::contract_stage::kind::TERMINAL_PREFILL,
        ),
        mk("cp2_prefill4096", crate::contract_stage::kind::PREFILL),
        mk("cp2_prefill8192", crate::contract_stage::kind::PREFILL),
        mk("cp4_prefill4096", crate::contract_stage::kind::PREFILL),
        mk("cp4_prefill8192", crate::contract_stage::kind::PREFILL),
        mk("cp4_prefill16384", crate::contract_stage::kind::PREFILL),
    ];
}

fn make_cold_32k_lane(conn: std::net::TcpStream, uid: u64, slot: i64) -> Live {
    let mut lane = test_live(NetConn::new(conn));
    lane.lane_uid = uid;
    lane.slot = slot;
    lane.ids = Arc::new((0u32..32_768).collect());
    let mut st = pending_prefill_ladder(0, 32_768);
    let mk_rep = |graph: &str, start: usize, end: usize, sample: bool, seq: i64| {
        crate::contract_stage::Report {
            graph: graph.to_string(),
            bytes: 0,
            skipped: Vec::new(),
            sample,
            pending_input: false,
            prompt_start: start,
            prompt_end: end,
            frame: (seq as usize) % 16,
            sequence: seq,
            boundary: None,
        }
    };
    st.reports = vec![
        mk_rep("prefill4096", 0, 4096, false, 1),
        mk_rep("prefill4096", 4096, 8192, false, 2),
        mk_rep("prefill4096", 8192, 12288, false, 3),
        mk_rep("prefill4096", 12288, 16384, false, 4),
        mk_rep("prefill4096", 16384, 20480, false, 5),
        mk_rep("prefill4096", 20480, 24576, false, 6),
        mk_rep("prefill4096", 24576, 28672, false, 7),
        mk_rep("terminal_prefill4096", 28672, 32768, true, 8),
    ];
    st.next = 0;
    lane.prefill = Some(Box::new(st));
    lane
}

fn make_hooks(
    world: &Arc<RankWorld>,
    rank: usize,
) -> (
    crate::serve::sim4::Hooks,
    Arc<Mutex<Vec<(u64, u64, String)>>>,
) {
    let launches = Arc::new(Mutex::new(Vec::new()));
    let hooks = crate::serve::sim4::Hooks {
        world: Arc::clone(world),
        rank,
        ordinal: 0,
        launches: Arc::clone(&launches),
        prefill_delay: Duration::ZERO,
        decode_delay: Arc::new(|_| Duration::ZERO),
        refuse_next_state: std::cell::Cell::new(false),
        perturbation: None,
        perturb_calls: std::cell::Cell::new(0),
        perturb_fired: Arc::new(std::sync::atomic::AtomicBool::new(false)),
    };
    (hooks, launches)
}

#[test]
fn resolve_wide_cp_owner_span_coalesces_exact_fit_and_never_crosses_snapshot_or_terminal() {
    let world = cp_world();
    let cfg = SimConfig {
        official_contract: true,
        ..Default::default()
    };
    let mut serving = sim_serving(&cfg, 0, &world);
    seed_wide_cp_graphs(&mut serving);
    let idx = serving.dp_ep_graph_index();
    let (_peer, conn) = pair();
    let mut lane = make_cold_32k_lane(conn, 100, 0);

    let span16 = resolve_wide_cp_owner_span(&lane, "cp4_prefill16384", &idx)
        .expect("4 x 4096 coalesces to cp4_prefill16384");
    assert_eq!(
        (
            span16.prompt_start,
            span16.prompt_end,
            span16.consumed_reports
        ),
        (0, 16384, 4)
    );
    let span8 = resolve_wide_cp_owner_span(&lane, "cp2_prefill8192", &idx)
        .expect("2 x 4096 coalesces to cp2_prefill8192");
    assert_eq!(
        (span8.prompt_start, span8.prompt_end, span8.consumed_reports),
        (0, 8192, 2)
    );

    // Insert a dual-checkpoint `snapshot1` at boundary 4096: cp2_prefill8192 MUST fail closed,
    // while cp2_prefill4096 stays eligible without crossing snapshot1!
    lane.prefill.as_mut().unwrap().reports.insert(
        1,
        crate::contract_stage::Report {
            graph: "snapshot1".to_string(),
            bytes: 0,
            skipped: Vec::new(),
            sample: false,
            pending_input: false,
            prompt_start: 0,
            prompt_end: 0,
            frame: 0,
            sequence: 2,
            boundary: Some(4096),
        },
    );
    assert!(resolve_wide_cp_owner_span(&lane, "cp2_prefill8192", &idx).is_none());
    let span4 = resolve_wide_cp_owner_span(&lane, "cp2_prefill4096", &idx)
        .expect("1 x 4096 before snapshot1 stays eligible");
    assert_eq!(
        (span4.prompt_start, span4.prompt_end, span4.consumed_reports),
        (0, 4096, 1)
    );
}

#[test]
fn coexec_cp2_pair_splits_only_after_both_ranks_vote_and_joins_decode_gate() {
    use crate::contract_stage::kind;
    use crate::serve::tests::transfer_graph;

    const GRAPH: &str = "coexec_cp2_prefill1024";
    let contract = cp_world()
        .parallelism()
        .with_ep_hetero_recv_tokens(4096)
        .unwrap()
        .with_ep_coexec_prefill_max_tokens(4096)
        .unwrap();
    let cfg = SimConfig {
        official_contract: true,
        page_tokens: 128,
        ..Default::default()
    };
    for fail_helper in [false, true] {
        let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5)).unwrap();
        world.install_parallelism(contract).unwrap();
        std::thread::scope(|scope| {
            for rank in 0..4 {
                let (world, cfg) = (&world, &cfg);
                scope.spawn(move || {
                    let (hooks, launches) = make_hooks(world, rank);
                    crate::serve::sim4::with_hooks(hooks, || {
                        let mut srv = sim_serving(cfg, rank, world);
                        srv.begin_wave(1);
                        srv.contracts.model.graphs = vec![
                            transfer_graph("init1", kind::INIT),
                            transfer_graph("prefill4096", kind::PREFILL),
                            transfer_graph("terminal_prefill4096", kind::TERMINAL_PREFILL),
                            transfer_graph(GRAPH, kind::PREFILL),
                            transfer_graph("coexec_cp2_prefill1024-no-mtp", kind::PREFILL),
                            transfer_graph("decode1", kind::DECODE),
                        ];
                        let (_peer, conn) = pair();
                        let mut lives = if rank == 0 {
                            vec![make_cold_32k_lane(conn, 1000, 0)]
                        } else {
                            Vec::new()
                        };
                        let mut helpers = WideCpHelperPool::default();
                        let mut refused = BTreeSet::new();
                        let mut report = DpEpRankStepReport::default();
                        report.generation = 1;
                        report.continuous = true;
                        report.zero_live_encoder_graph = Some(Arc::from("prefill4096"));
                        report.zero_live_full_main_graph = Some(Arc::from("decode1"));
                        let mut seen = FastU64Map::default();
                        srv.kv_pool = Some(ember_core::PagePool::new(256));
                        if rank >= 2 {
                            report.decode_lanes = 1;
                            report.decode_graph = Some("decode1".into());
                        } else if rank == 0 {
                            let _ = srv.dp_ep_prefill_offers(
                                &lives,
                                &BTreeSet::new(),
                                &refused,
                                true,
                                contract.ep_hetero_recv_tokens,
                                &mut seen,
                                1,
                                &mut report,
                            );
                            assert!(report
                                .prefill_candidates
                                .iter()
                                .any(|c| { c.graph == "prefill4096" && c.native && !c.complete }));
                        }
                        srv.prepare_wide_cp_prefill_report(
                            world,
                            None,
                            &lives,
                            &refused,
                            &BTreeSet::new(),
                            &helpers,
                            &seen,
                            1,
                            0,
                            &mut report,
                        );
                        assert!(report.cp_prefill_enabled && !report.cp_helper_blocked);
                        let coexec = report.coexec_cp2.as_deref().expect("coexec_cp2 report");
                        assert_eq!(coexec.graphs, [GRAPH, "coexec_cp2_prefill1024-no-mtp"]);
                        assert!(report.cp2_prefill_candidates.is_empty());
                        if rank == 0 {
                            let [c] = coexec.candidates.as_slice() else {
                                panic!("one exact mixed CP2 offer expected");
                            };
                            assert_eq!(
                                (c.graph.as_str(), c.capacity, c.tokens),
                                (GRAPH, 1024, 1024)
                            );
                            assert!(c.complete);
                            assert_eq!(coexec.warm_needed_pages, [0]);
                        } else {
                            assert!(coexec.candidates.is_empty());
                        }
                        let (decision, _) = world.dp_ep_agree_step(rank, report).unwrap();
                        assert_eq!(decision.kind, DpEpStepKind::HeteroMain);
                        assert_eq!(decision.local_live_tokens, [512, 512, 1, 1]);
                        let plan = decision.cp_prefill.as_deref().expect("mixed pair");
                        assert_eq!(plan.graph, GRAPH);
                        assert_eq!(plan.per_rank_owner, [Some(0), Some(0), None, None]);
                        srv.launch_fingerprint = Some(decision.fingerprint);
                        srv.launch_gate_graph = Some(decision.graph.clone());
                        if rank >= 2 {
                            let action = &decision.per_rank_actions[rank];
                            assert_eq!(
                                action,
                                &crate::rank_group::DpEpRankAction::Decode("decode1".into())
                            );
                            srv.launch(0, action.graph()).unwrap();
                            return;
                        }
                        if rank == 1 && fail_helper {
                            // Headroom disappears between election and staging.
                            srv.kv_pool = Some(ember_core::PagePool::new(7));
                        }
                        srv.dp_ep_run_wide_cp_step(
                            world,
                            None,
                            plan,
                            decision.world_step,
                            &mut lives,
                            &mut helpers,
                            &mut refused,
                            &mut BTreeSet::new(),
                            PrefillSelectContext::continuous_with(&seen, 1),
                        )
                        .unwrap();
                        assert_eq!(launches.lock().unwrap()[0].2, decision.graph);
                        assert_eq!(refused.contains(GRAPH), fail_helper);
                        if rank == 0 {
                            let st = lives[0].prefill.as_ref().unwrap();
                            let next = &st.reports[st.next];
                            assert_eq!(next.graph, "prefill4096");
                            assert_eq!(next.prompt_start, if fail_helper { 0 } else { 1024 });
                            assert_eq!(next.prompt_end, 4096);
                            assert_eq!(st.next, usize::from(!fail_helper));
                            assert!(st.reports.windows(2).all(|w| w[0].sequence < w[1].sequence));
                        } else {
                            assert_eq!(
                                helpers.active_lease_pages(),
                                if fail_helper { 0 } else { 8 }
                            );
                        }
                        helpers.release_all(&mut srv, world);
                        let pool = srv.kv_pool.as_ref().unwrap();
                        assert_eq!(pool.free_pages(), pool.capacity());
                        if fail_helper {
                            let mut report = DpEpRankStepReport::default();
                            srv.prepare_wide_cp_prefill_report(
                                world,
                                None,
                                &lives,
                                &refused,
                                &BTreeSet::new(),
                                &helpers,
                                &seen,
                                2,
                                1,
                                &mut report,
                            );
                            let coexec = report.coexec_cp2.as_deref().expect("coexec_cp2 report");
                            assert_eq!(coexec.graphs, ["coexec_cp2_prefill1024-no-mtp"]);
                            assert!(coexec.candidates.is_empty());
                            assert!(coexec.warm_needed_pages.is_empty());
                        }
                    });
                    assert_eq!(launches.lock().unwrap().len(), 1);
                });
            }
        });
    }
}

#[test]
fn four_rank_live_wide_cp4_then_cp2_downshift_executes_lockstep_and_reclaims_all_kv_pages() {
    let world = cp_world();
    let cfg = SimConfig {
        official_contract: true,
        page_tokens: 128,
        ..Default::default()
    };

    // 3 lockstep Wide CP waves across 4 ranks:
    // - Step 1 (C=1 on Rank 0): CP4-EP4 `cp4_prefill16384` [0..16384) -> all 4 ranks mirror 16k.
    // - Step 2 (C=2: Rank 2 joins cold 32k!): seamless CP4 -> CP2 downshift!
    //   Pair {0,1} continues Rank 0 [16384..24576) on `cp2_prefill8192` (0 recompute!),
    //   while Pair {2,3} starts Rank 2 [0..8192) on `cp2_prefill8192` (Rank 3 releases old Rank 0 lease!).
    // - Step 3 (Rank 2 drops out / finishes): Rank 0 is at 24576 with mirror mask 0b0011:
    //   CP4 MUST fail closed (Ranks 2 & 3 dropped Rank 0's KV), so Pair {0,1} finishes
    //   [24576..28672) on `cp2_prefill4096` while Pair {2,3} runs zero-live!
    // - Cleanup: release_all returns 100% of helper KV pages to pool (`free_pages == capacity`).
    let outcomes: Vec<(Vec<String>, usize, usize, Option<(usize, usize)>)> =
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for rank in 0..4usize {
                let world_r = Arc::clone(&world);
                let cfg_r = cfg.clone();
                handles.push(scope.spawn(move || {
                    let (hooks, launches) = make_hooks(&world_r, rank);
                    let mut final_free = 0usize;
                    let mut pool_cap = 0usize;
                    let mut owner_next_span = None;
                    crate::serve::sim4::with_hooks(hooks, || {
                        let mut serving = sim_serving(&cfg_r, rank, &world_r);
                        serving.begin_wave(1);
                        seed_wide_cp_graphs(&mut serving);
                        let pool = ember_core::PagePool::new(512);
                        pool_cap = pool.capacity();
                        serving.kv_pool = Some(pool.clone());
                        let mut helpers = WideCpHelperPool::default();
                        let mut refused = BTreeSet::new();
                        let mut lives: Vec<Live> = Vec::new();
                        let mut first_seen: FastU64Map<u64> = FastU64Map::default();
                        let mut _peers = Vec::new();
                        if rank == 0 {
                            let (peer, conn) = pair();
                            _peers.push(peer);
                            lives.push(make_cold_32k_lane(conn, 1000, 0));
                            first_seen.insert(1000, 0);
                        }

                        for step in 1..=3u64 {
                            if step == 2 && rank == 2 {
                                // Prompt B arrives cold on Rank 2!
                                let (peer, conn) = pair();
                                _peers.push(peer);
                                lives.push(make_cold_32k_lane(conn, 2000, 0));
                                first_seen.insert(2000, 1);
                            }
                            if step == 3 && rank == 2 {
                                // Prompt B completes/leaves Rank 2 -> Rank 0 alone again.
                                lives.clear();
                            }

                            let mut report = DpEpRankStepReport::default();
                            report.generation = 1;
                            report.continuous = true;
                            let _ = serving.dp_ep_prefill_offers(
                                &lives,
                                &BTreeSet::new(),
                                &refused,
                                true,
                                8192,
                                &mut first_seen,
                                step,
                                &mut report,
                            );
                            serving.prepare_wide_cp_prefill_report(
                                &world_r,
                                None,
                                &lives,
                                &refused,
                                &BTreeSet::new(),
                                &helpers,
                                &first_seen,
                                step,
                                step.saturating_sub(1),
                                &mut report,
                            );

                            let (decision, _) = world_r
                                .dp_ep_agree_step(rank, report)
                                .expect("agree CP step");
                            let cp_plan = decision
                                .cp_prefill
                                .as_deref()
                                .expect("expected Wide CP plan");
                            match step {
                                1 => {
                                    assert_eq!(cp_plan.topology, CpPrefillTopology::Cp4AllRanks);
                                    assert_eq!(cp_plan.graph, "cp4_prefill16384");
                                }
                                2 => {
                                    assert_eq!(cp_plan.topology, CpPrefillTopology::Dp2Cp2Pairs);
                                    assert_eq!(cp_plan.graph, "cp2_prefill8192");
                                    assert_eq!(cp_plan.active_prompt_groups(), 2);
                                }
                                3 => {
                                    // CP4 MUST NOT fire on step 3 because Ranks 2 & 3 dropped Rank 0's KV!
                                    assert_eq!(cp_plan.topology, CpPrefillTopology::Dp2Cp2Pairs);
                                    assert_eq!(cp_plan.graph, "cp2_prefill4096");
                                    assert_eq!(cp_plan.active_prompt_groups(), 1);
                                }
                                _ => unreachable!(),
                            }

                            serving.launch_fingerprint = Some(decision.fingerprint);
                            serving.launch_gate_graph = None;
                            let ctx = PrefillSelectContext::continuous_with(&first_seen, step);
                            serving
                                .dp_ep_run_wide_cp_step(
                                    &world_r,
                                    None,
                                    cp_plan,
                                    decision.world_step,
                                    &mut lives,
                                    &mut helpers,
                                    &mut refused,
                                    &mut BTreeSet::new(),
                                    ctx,
                                )
                                .expect("wide CP step succeeds");

                            if step == 1 && rank > 0 {
                                assert_eq!(helpers.active_lease_pages(), 128);
                            }
                            if step == 2 && rank == 1 {
                                assert_eq!(helpers.active_lease_pages(), 192);
                            }
                            if step == 2 && rank == 3 {
                                assert_eq!(helpers.active_lease_pages(), 64);
                            }
                        }

                        if rank == 0 {
                            let st = lives[0].prefill.as_ref().unwrap();
                            assert_eq!(st.next, 7, "all 7 x 4096 non-terminal rungs consumed");
                            let term = &st.reports[st.next];
                            assert_eq!(term.graph, "terminal_prefill4096");
                            owner_next_span = Some((term.prompt_start, term.prompt_end));
                        }
                        helpers.release_all(&mut serving, &world_r);
                        assert_eq!(helpers.active_lease_pages(), 0);
                        final_free = pool.free_pages();
                    });
                    let graphs: Vec<String> = launches
                        .lock()
                        .unwrap()
                        .iter()
                        .map(|r| r.2.clone())
                        .collect();
                    (graphs, final_free, pool_cap, owner_next_span)
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("rank thread panicked"))
                .collect()
        });

    let expected_graphs = vec![
        "cp4_prefill16384".to_string(),
        "cp2_prefill8192".to_string(),
        "cp2_prefill4096".to_string(),
    ];
    for (rank, (graphs, free_after, cap, next_span)) in outcomes.into_iter().enumerate() {
        assert_eq!(
            graphs, expected_graphs,
            "rank {rank} lockstep launch sequence"
        );
        assert_eq!(
            free_after, cap,
            "rank {rank} leaked helper KV pages: free={free_after} != cap={cap}"
        );
        if rank == 0 {
            assert_eq!(next_span, Some((28_672, 32_768)));
        }
    }
    let tel = world.dp_ep_step_telemetry();
    assert_eq!(tel.cp4_prefill_steps, 1);
    assert_eq!(tel.cp2_prefill_steps, 2);
    assert_eq!(tel.cp_prefill_tokens, 16_384 + 16_384 + 4_096);
}

#[test]
fn helper_kv_exhaustion_triggers_lockstep_zero_live_fallback_without_corrupting_owner() {
    let world = cp_world();
    let cfg = SimConfig {
        official_contract: true,
        page_tokens: 128,
        ..Default::default()
    };
    let fp = crate::rank_group::dp_ep_step_fingerprint(
        6,
        1,
        "cp4_prefill16384",
        &[4096, 4096, 4096, 4096],
    );
    let plan = CpWavePlan {
        topology: CpPrefillTopology::Cp4AllRanks,
        graph: "cp4_prefill16384".to_string(),
        cp_group_size: 4,
        capacity: 16_384,
        zigzag: true,
        per_rank_owner: vec![Some(0); 4],
        per_rank_cp_rank: vec![0, 1, 2, 3],
        per_rank_chunk_tokens: vec![16_384; 4],
        per_rank_local_tokens: vec![4096; 4],
    };

    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for rank in 0..4usize {
            let world_r = Arc::clone(&world);
            let cfg_r = cfg.clone();
            let plan_r = plan.clone();
            handles.push(scope.spawn(move || {
                let (hooks, launches) = make_hooks(&world_r, rank);
                crate::serve::sim4::with_hooks(hooks, || {
                    let mut serving = sim_serving(&cfg_r, rank, &world_r);
                    serving.begin_wave(1);
                    seed_wide_cp_graphs(&mut serving);
                    // Rank 3 has only 16 KV pages (< 128 needed for 16384 tok): must fail closed
                    // in 2-phase vote so ALL 4 ranks fall back to zero-live and Rank 0's lane
                    // stays at `next == 0` untouched!
                    let cap = if rank == 3 { 16 } else { 512 };
                    let pool = ember_core::PagePool::new(cap);
                    serving.kv_pool = Some(pool.clone());
                    let mut helpers = WideCpHelperPool::default();
                    let mut refused = BTreeSet::new();
                    let mut lives = Vec::new();
                    let mut first_seen = FastU64Map::default();
                    let mut _peer = None;
                    if rank == 0 {
                        let (peer, conn) = pair();
                        _peer = Some(peer);
                        lives.push(make_cold_32k_lane(conn, 1000, 0));
                        first_seen.insert(1000, 0);
                    }
                    serving.launch_fingerprint = Some(fp);
                    serving.launch_gate_graph = None;
                    let ctx = PrefillSelectContext::continuous_with(&first_seen, 1);
                    serving
                        .dp_ep_run_wide_cp_step(
                            &world_r,
                            None,
                            &plan_r,
                            1,
                            &mut lives,
                            &mut helpers,
                            &mut refused,
                            &mut BTreeSet::new(),
                            ctx,
                        )
                        .expect("lockstep zero-live fallback succeeds");
                    assert!(refused.contains("cp4_prefill16384"));
                    assert_eq!(helpers.active_lease_pages(), 0);
                    assert_eq!(pool.free_pages(), cap, "zero KV pages leaked on rollback");
                    if rank == 0 {
                        assert_eq!(
                            lives[0].prefill.as_ref().unwrap().next,
                            0,
                            "owner lane must not advance when helper votes fallback"
                        );
                    }
                });
                assert_eq!(launches.lock().unwrap().len(), 1);
            }));
        }
        for h in handles {
            h.join().expect("rank thread panicked");
        }
    });
}

#[test]
fn release_all_preserves_owner_mirror_bit_for_cp2_continuation() {
    let world = cp_world();
    let cfg = SimConfig {
        official_contract: true,
        page_tokens: 128,
        ..Default::default()
    };
    let mut serving = sim_serving(&cfg, 0, &world);
    seed_wide_cp_graphs(&mut serving);
    let pool = ember_core::PagePool::new(256);
    serving.kv_pool = Some(pool.clone());

    // Rank 0 owns lane 1000 (mirrored across CP2 pair {0, 1}) AND also
    // holds a stale helper lease for Rank 2's lane 2000 (mirrored on {0, 2, 3}).
    world.cp_relay.record_committed_group(0, 1000, 1, 8_192, 2);
    world.cp_relay.record_committed_group(2, 2000, 1, 8_192, 4);
    assert!(world.cp_relay.can_run_cp_chunk(0, 1000, 1, 8_192, 2));
    assert!(world.cp_relay.can_run_cp_chunk(2, 2000, 1, 8_192, 4));

    let mut helpers = WideCpHelperPool::default();
    let helper_key = CpHelperLeaseKey {
        owner_rank: 2,
        lane_uid: 2000,
    };
    let chunk = CpOwnerChunk {
        lane_uid: 2000,
        ids: Arc::new((0u32..8_192).collect()),
        prompt_start: 0,
        prompt_end: 8_192,
        owner_generation: 1,
        sampling: ember_core::stage::Sampling::default(),
        budget: 64,
        eos_count: 1,
        execution_rows: 1,
        cohort_seq: 1,
        next_cp_lookahead: None,
        warm_hydration: None,
    };
    let pending = helpers
        .prepare_for_chunk(&mut serving, &world, None, &[], helper_key, &chunk)
        .expect("stage helper lease on rank 0");
    helpers
        .commit_pending(pending, 0, 8_192, 128, 1, None)
        .expect("commit helper lease");
    assert_eq!(helpers.active_lease_pages(), 64);

    // Releasing all helper leases on Rank 0 must reclaim all 64 helper pages
    // and clear Rank 0's bit on Rank 2's lane, while PRESERVING Rank 0's own
    // owner mirror bit on lane 1000 so CP2 continuation stays eligible!
    helpers.release_all(&mut serving, &world);
    assert_eq!(helpers.active_lease_pages(), 0);
    assert_eq!(pool.free_pages(), 256);
    assert!(
        !world.cp_relay.can_run_cp_chunk(2, 2000, 1, 8_192, 4),
        "rank 0 helper bit must be cleared on rank 2's lane"
    );
    assert!(
        world.cp_relay.can_run_cp_chunk(0, 1000, 1, 8_192, 2),
        "rank 0 owner mirror bit must stay intact for CP2 continuation"
    );
}

#[test]
fn tight_kv_pool_helper_enables_cp_continuation_by_delta_pages() {
    let world = cp_world();
    let cfg = SimConfig {
        official_contract: true,
        page_tokens: 128,
        ..Default::default()
    };
    let mut serving = sim_serving(&cfg, 1, &world);
    seed_wide_cp_graphs(&mut serving);
    // Total pool = 160 pages (128 pages held by chunk 0 of 16,384 tokens,
    // leaving 32 free pages — strictly less than cp.max_tokens/128 = 128,
    // yet exact headroom for a 4,096-token CP continuation delta!).
    let pool = ember_core::PagePool::new(160);
    serving.kv_pool = Some(pool.clone());

    let mut helpers = WideCpHelperPool::default();
    let key = CpHelperLeaseKey {
        owner_rank: 0,
        lane_uid: 1000,
    };
    let chunk0 = CpOwnerChunk {
        lane_uid: 1000,
        ids: Arc::new((0u32..32_768).collect()),
        prompt_start: 0,
        prompt_end: 16_384,
        owner_generation: 1,
        sampling: ember_core::stage::Sampling::default(),
        budget: 64,
        eos_count: 1,
        execution_rows: 1,
        cohort_seq: 1,
        next_cp_lookahead: None,
        warm_hydration: None,
    };
    let pending = helpers
        .prepare_for_chunk(&mut serving, &world, None, &[], key, &chunk0)
        .expect("stage 16k chunk 0");
    helpers
        .commit_pending(pending, 0, 16_384, 128, 1, None)
        .expect("commit 16k chunk 0");
    assert_eq!(pool.free_pages(), 32);

    let mut report = DpEpRankStepReport::default();
    report.generation = 1;
    report.continuous = true;
    serving.prepare_wide_cp_prefill_report(
        &world,
        None,
        &[],
        &BTreeSet::new(),
        &BTreeSet::new(),
        &helpers,
        &FastU64Map::default(),
        2,
        1,
        &mut report,
    );
    assert!(
        report.cp_prefill_enabled && !report.cp_helper_blocked,
        "helper with 32 free delta pages must remain helper-ready for 4096-token CP continuation"
    );

    // Both topologies must elect the fitting continuation rather than
    // agreeing to a 16K launch that will refuse during helper staging.
    for (group, mask) in [
        (4, ember_core::CP_GROUP_BIT_4),
        (2, ember_core::CP_GROUP_BIT_2),
    ] {
        let mut reports = vec![report.clone(); 4];
        for (rank, r) in reports.iter_mut().enumerate() {
            r.cp_group_sizes_mask = mask;
            r.cp_prefill_max_tokens = 16_384;
            if rank != 1 {
                r.cp_helper_delta_tokens = None;
            }
        }
        let owner = &mut reports[0];
        let candidates = if group == 4 {
            &mut owner.cp4_prefill_candidates
        } else {
            &mut owner.cp2_prefill_candidates
        };
        for tokens in [4096, 16_384] {
            candidates.push(DpEpPrefillCandidate {
                graph: format!("cp{group}_prefill{tokens}"),
                capacity: tokens,
                tokens,
                native: true,
                complete: false,
            });
        }
        let decision =
            crate::rank_group::cp_prefill::try_decide_cp_prefill(&reports, &[4096, 0, 0, 0], 1, 2)
                .expect("smaller continuation fits");
        assert_eq!(decision.graph, format!("cp{group}_prefill4096"));
    }

    // Once pool drops below 32 delta pages, mark helper blocked up front.
    let _extra = pool.lease(1).expect("consume 1 page -> 31 free");
    assert_eq!(pool.free_pages(), 31);
    let mut tight_report = DpEpRankStepReport::default();
    tight_report.generation = 1;
    tight_report.continuous = true;
    serving.prepare_wide_cp_prefill_report(
        &world,
        None,
        &[],
        &BTreeSet::new(),
        &BTreeSet::new(),
        &helpers,
        &FastU64Map::default(),
        3,
        2,
        &mut tight_report,
    );
    assert!(
        tight_report.cp_prefill_enabled && tight_report.cp_helper_blocked,
        "helper with 31 free pages (< 32 min delta) must set cp_helper_blocked up front"
    );
    helpers.release_all(&mut serving, &world);
}

#[test]
fn real_non_scripted_helper_path_executes_init_stage_launch_commit_and_metrics() {
    let world = cp_world();
    let cfg = SimConfig {
        official_contract: true,
        page_tokens: 128,
        ..Default::default()
    };
    let plan = CpWavePlan {
        topology: CpPrefillTopology::Cp4AllRanks,
        graph: "cp4_prefill4096".to_string(),
        cp_group_size: 4,
        capacity: 4_096,
        zigzag: true,
        per_rank_owner: vec![Some(0); 4],
        per_rank_cp_rank: vec![0, 1, 2, 3],
        per_rank_chunk_tokens: vec![4_096; 4],
        per_rank_local_tokens: vec![1_024; 4],
    };
    let fp = crate::rank_group::dp_ep_step_fingerprint(
        6,
        1,
        "cp4_prefill4096",
        &[1_024, 1_024, 1_024, 1_024],
    );

    // Run all 4 ranks with `serving.scripted = None` on helper ranks (1..4)
    // so the real non-scripted helper stage/init_with_prompt/vote/launch/
    // commit path (lines 1274-1522) executes end-to-end on CPU!
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for rank in 0..4usize {
            let world_r = Arc::clone(&world);
            let cfg_r = cfg.clone();
            let plan_r = plan.clone();
            handles.push(scope.spawn(move || {
                let (hooks, launches) = make_hooks(&world_r, rank);
                crate::serve::sim4::with_hooks(hooks, || {
                    let mut serving = sim_serving(&cfg_r, rank, &world_r);
                    serving.begin_wave(1);
                    seed_wide_cp_graphs(&mut serving);
                    let pool = ember_core::PagePool::new(256);
                    serving.kv_pool = Some(pool.clone());
                    if rank > 0 {
                        // Seeding `built` bypasses the test short-circuit so helper
                        // ranks execute the real `execute_rank_local_init_with_prompt` +
                        // staging + vote + `ensure_built` + `launch_with_engram` + drain +
                        // commit + metrics path while using `sim4` LaunchGate hooks.
                        serving.built.insert("cp4_prefill4096".to_string(), 42);
                    }
                    let mut helpers = WideCpHelperPool::default();
                    let mut refused = BTreeSet::new();
                    let mut lives = Vec::new();
                    let mut first_seen = FastU64Map::default();
                    let mut _peer = None;
                    if rank == 0 {
                        let (peer, conn) = pair();
                        _peer = Some(peer);
                        lives.push(make_cold_32k_lane(conn, 7000, 0));
                        first_seen.insert(7000, 0);
                    }
                    serving.launch_fingerprint = Some(fp);
                    serving.launch_gate_graph = None;
                    let ctx = PrefillSelectContext::continuous_with(&first_seen, 1);
                    serving
                        .dp_ep_run_wide_cp_step(
                            &world_r,
                            None,
                            &plan_r,
                            1,
                            &mut lives,
                            &mut helpers,
                            &mut refused,
                            &mut BTreeSet::new(),
                            ctx,
                        )
                        .expect("non-scripted helper CP step succeeds");

                    assert_eq!(
                        serving.prefill_launches, 1,
                        "rank {rank} must increment prefill_launches on real CP step"
                    );
                    if rank > 0 {
                        assert!(
                            serving.submission >= 2,
                            "rank {rank} real helper must advance submission across init1 + cp4_prefill4096"
                        );
                        assert_eq!(helpers.active_lease_pages(), 32);
                        assert_eq!(pool.free_pages(), 256 - 32);
                    }
                    helpers.release_all(&mut serving, &world_r);
                    assert_eq!(pool.free_pages(), 256);
                });
                let launched: Vec<String> = launches
                    .lock()
                    .unwrap()
                    .iter()
                    .map(|r| r.2.clone())
                    .collect();
                assert_eq!(
                    launched,
                    vec!["cp4_prefill4096".to_string()],
                    "rank {rank} must launch cp4_prefill4096 through LaunchGate"
                );
            }));
        }
        for h in handles {
            h.join().expect("rank thread panicked");
        }
    });
}

fn make_cached_prefix_with_lease(
    slot: i64,
    seq: u64,
    lease: ember_core::PageLease,
    in_use: bool,
) -> crate::serve::CachedPrefix {
    let pages: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
    let stored_pages = pages.len();
    crate::serve::CachedPrefix {
        key: crate::prefix_cache::PackageIdentity::new(crate::prefix_cache::PrefixIdentity {
            tokens: vec![slot as u32 + 1; stored_pages * 128].into(),
            render: crate::prefix_cache::RenderIdentity {
                style: 0,
                thinking: false,
            },
            images: Vec::new(),
            page_tokens: 128,
        }),
        slot,
        page_base: 0,
        pages,
        lease: Some(lease),
        stored_pages,
        page_count: stored_pages,
        snapshot_pages: 0..0,
        in_use,
        shared_readers: u32::from(in_use),
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: None,
        writer: None,
        seq,
        last_used: seq,
        last_active_ms: 0,
        arm: crate::prefix_cache::StateArm::Speculative,
        chain: None,
        link: None,
    }
}

#[test]
fn warm_prefix_cache_helper_reports_enabled_and_evicts_idle_prefixes_for_wide_cp4() {
    let world = cp_world();
    let cfg = SimConfig {
        official_contract: true,
        page_tokens: 128,
        ..Default::default()
    };
    // 1. Pinned vs idle warm prefix cache headroom check on a helper rank.
    let mut serving = sim_serving(&cfg, 3, &world);
    seed_wide_cp_graphs(&mut serving);
    let pool = ember_core::PagePool::new(256);
    serving.kv_pool = Some(pool.clone());
    let idle_a = pool.lease(128).expect("idle_a");
    let idle_b = pool.lease(128).expect("idle_b");
    assert_eq!(pool.free_pages(), 0, "warm cache fills 100% of raw VRAM");
    serving
        .cached
        .push_back(make_cached_prefix_with_lease(10, 1, idle_a, false));
    serving
        .cached
        .push_back(make_cached_prefix_with_lease(11, 2, idle_b, false));

    let helpers = WideCpHelperPool::default();
    let mut report = DpEpRankStepReport::default();
    report.generation = 1;
    report.continuous = true;
    serving.prepare_wide_cp_prefill_report(
        &world,
        None,
        &[],
        &BTreeSet::new(),
        &BTreeSet::new(),
        &helpers,
        &FastU64Map::default(),
        1,
        0,
        &mut report,
    );
    assert!(
        report.cp_prefill_enabled && !report.cp_helper_blocked,
        "helper with 0 raw free pages but 256 reclaimable idle prefix pages must stay helper-ready"
    );

    // Pinning both entries must fail closed (`cp_helper_blocked == true`).
    serving.cached[0].in_use = true;
    serving.cached[1].in_use = true;
    let mut pinned_report = DpEpRankStepReport::default();
    pinned_report.generation = 1;
    pinned_report.continuous = true;
    serving.prepare_wide_cp_prefill_report(
        &world,
        None,
        &[],
        &BTreeSet::new(),
        &BTreeSet::new(),
        &helpers,
        &FastU64Map::default(),
        2,
        1,
        &mut pinned_report,
    );
    assert!(
        pinned_report.cp_prefill_enabled && pinned_report.cp_helper_blocked,
        "helper with all cached pages pinned must fail closed (`cp_helper_blocked == true`)"
    );

    // Unpin and verify `alloc_helper_pages` evicts idle prefixes on demand
    // for a full 16,384-token (`128` pages) CP4 chunk without error!
    serving.cached[0].in_use = false;
    serving.cached[1].in_use = false;
    let (lease, pages) = alloc_helper_pages(&mut serving, None, 128)
        .expect("helper must reclaim idle cached prefixes on demand");
    assert_eq!(pages.len(), 128);
    assert_eq!(serving.cached.len(), 1, "only needed idle prefix evicted");
    drop(lease);
    serving.cached.clear();
    assert_eq!(pool.free_pages(), 256, "zero KV pages leaked");
}

#[test]
fn vmm_tiered_helper_counts_and_reclaims_vram_pages_without_counting_host_vmm() {
    let world = cp_world();
    let cfg = SimConfig {
        official_contract: true,
        page_tokens: 128,
        ..Default::default()
    };
    let mut serving = sim_serving(&cfg, 2, &world);
    seed_wide_cp_graphs(&mut serving);
    let pool = ember_core::PagePool::with_tiers(
        128,
        256,
        ember_core::KvHygiene::default(),
        ember_core::PageAllocPolicy::default(),
    );
    serving.kv_pool = Some(pool.clone());

    // Fill all 128 VRAM pages with 2 cached prefixes (`64` each) and park
    // an extra `64`-page Host-NUMA VMM prefix (`host_vmm_free == 192`).
    let vram_a = pool
        .lease_in_tier(ember_core::PageTier::Vram, 64)
        .expect("vram_a");
    let vram_b = pool
        .lease_in_tier(ember_core::PageTier::Vram, 64)
        .expect("vram_b");
    let host_c = pool
        .lease_in_tier(ember_core::PageTier::HostVmm, 64)
        .expect("host_c");
    assert_eq!(pool.tier_stats().vram_free, 0);
    assert_eq!(pool.tier_stats().host_vmm_free, 192);

    // Host-VMM entry is oldest (seq=1), VRAM entries are newer (seq=2, 3)
    // and initially pinned: Host-VMM free pages must NEVER fool headroom!
    serving
        .cached
        .push_back(make_cached_prefix_with_lease(20, 1, host_c, false));
    serving
        .cached
        .push_back(make_cached_prefix_with_lease(21, 2, vram_a, true));
    serving
        .cached
        .push_back(make_cached_prefix_with_lease(22, 3, vram_b, true));
    assert_eq!(
        helper_vram_headroom_pages(&serving, &pool, 32),
        0,
        "Host-VMM free pages must not count toward CP helper VRAM headroom"
    );

    // Unpin VRAM entries (both `in_use` and `shared_readers`): headroom
    // reports reclaimable VRAM pages, and `alloc_helper_pages` reclaims
    // VRAM pages directly while leaving the older Host-VMM entry intact.
    serving.cached[1].in_use = false;
    serving.cached[1].shared_readers = 0;
    serving.cached[2].in_use = false;
    serving.cached[2].shared_readers = 0;
    assert!(helper_vram_headroom_pages(&serving, &pool, 32) >= 32);
    let (lease, pages) = alloc_helper_pages(&mut serving, None, 64)
        .expect("VMM-tiered helper must reclaim idle VRAM pages past older Host-VMM entries");
    assert_eq!(pages.len(), 64);
    assert_eq!(
        pool.stats().refusals,
        0,
        "warm VRAM reclamation for CP helpers must never probe with doomed leases"
    );
    assert!(
        serving.cached.iter().any(|e| e.slot == 20),
        "older idle Host-VMM prefix (slot 20) must remain intact when reclaiming VRAM"
    );
    assert!(
        pages.iter().all(|&p| p >= 0 && (p as usize) < 128),
        "every leased CP helper page must stay strictly in VRAM tier (< 128)"
    );
    // Requesting more than remaining VRAM headroom fails closed cleanly
    // without probing the pool or moving `pool.stats().refusals`.
    assert!(alloc_helper_pages(&mut serving, None, 128).is_err());
    assert_eq!(pool.stats().refusals, 0);
    drop(lease);
    serving.cached.clear();
    assert_eq!(pool.tier_stats().vram_free, 128);
    assert_eq!(pool.tier_stats().host_vmm_free, 256);
}

fn make_cold_chunks_lane(conn: std::net::TcpStream, uid: u64, slot: i64, chunks_4k: usize) -> Live {
    assert!(chunks_4k >= 2);
    let total_tokens = chunks_4k * 4096;
    let mut lane = test_live(NetConn::new(conn));
    lane.lane_uid = uid;
    lane.slot = slot;
    lane.ids = Arc::new((0u32..total_tokens as u32).collect());
    let mut st = pending_prefill_ladder(0, total_tokens);
    st.reports = (0..chunks_4k)
        .map(|i| {
            let is_last = i + 1 == chunks_4k;
            crate::contract_stage::Report {
                graph: if is_last {
                    "terminal_prefill4096".to_string()
                } else {
                    "prefill4096".to_string()
                },
                bytes: 0,
                skipped: Vec::new(),
                sample: is_last,
                pending_input: false,
                prompt_start: i * 4096,
                prompt_end: (i + 1) * 4096,
                frame: (i + 1) % 16,
                sequence: (i + 1) as i64,
                boundary: None,
            }
        })
        .collect();
    st.next = 0;
    lane.prefill = Some(Box::new(st));
    lane
}

#[test]
fn resolve_wide_cp_owner_span_arms_next_cp_chunk_lookahead_with_stepdown_and_terminal_tail() {
    let world = cp_world();
    let cfg = SimConfig {
        official_contract: true,
        ..Default::default()
    };
    let mut serving = sim_serving(&cfg, 0, &world);
    seed_wide_cp_graphs(&mut serving);
    let idx = serving.dp_ep_graph_index();
    let (_peer, conn) = pair();
    // 48k cold prompt = 11 x prefill4096 + 1 x terminal_prefill4096.
    let mut lane = make_cold_chunks_lane(conn, 500, 0, 12);

    // Chunk 0 [0..16384) -> same-size next CP chunk cp4_prefill16384 [16384..32768).
    let s0 = resolve_wide_cp_owner_span(&lane, "cp4_prefill16384", &idx).expect("chunk 0");
    assert_eq!(
        s0.next_cp_lookahead,
        Some(("cp4_prefill16384".to_string(), 32_768))
    );
    let n0 = s0.next_rung.expect("chunk 0 next_rung");
    assert_eq!(
        (n0.graph.as_str(), n0.start, n0.end),
        ("cp4_prefill16384", 16_384, 32_768)
    );

    // Chunk 1 [16384..32768) -> 12k non-terminal left -> step-down to cp4_prefill8192 [32768..40960).
    lane.prefill.as_mut().unwrap().next = 4;
    let s1 = resolve_wide_cp_owner_span(&lane, "cp4_prefill16384", &idx).expect("chunk 1");
    assert_eq!(
        s1.next_cp_lookahead,
        Some(("cp4_prefill8192".to_string(), 40_960))
    );
    let n1 = s1.next_rung.expect("chunk 1 next_rung");
    assert_eq!(
        (n1.graph.as_str(), n1.start, n1.end),
        ("cp4_prefill8192", 32_768, 40_960)
    );

    // Chunk 2 [32768..40960) -> 4k non-terminal left -> step-down to cp4_prefill4096 [40960..45056).
    lane.prefill.as_mut().unwrap().next = 8;
    let s2 = resolve_wide_cp_owner_span(&lane, "cp4_prefill8192", &idx).expect("chunk 2");
    assert_eq!(
        s2.next_cp_lookahead,
        Some(("cp4_prefill4096".to_string(), 45_056))
    );
    let n2 = s2.next_rung.expect("chunk 2 next_rung");
    assert_eq!(
        (n2.graph.as_str(), n2.start, n2.end),
        ("cp4_prefill4096", 40_960, 45_056)
    );

    // Chunk 3 [40960..45056) -> only terminal_prefill4096 left -> next_cp_lookahead is None
    // while owner next_rung prearms terminal_prefill4096 [45056..49152).
    lane.prefill.as_mut().unwrap().next = 10;
    let s3 = resolve_wide_cp_owner_span(&lane, "cp4_prefill4096", &idx).expect("chunk 3");
    assert_eq!(s3.next_cp_lookahead, None);
    let n3 = s3.next_rung.expect("chunk 3 terminal next_rung");
    assert_eq!(
        (n3.graph.as_str(), n3.start, n3.end),
        ("terminal_prefill4096", 45_056, 49_152)
    );
}

#[test]
fn dp2_cp2_survives_interleaved_defer_cp_decode_waves_and_owner_snapshot1() {
    let world = cp_world();
    let cfg = SimConfig {
        official_contract: true,
        page_tokens: 128,
        ..Default::default()
    };

    // 4 ranks:
    // - Rank 0: cold 32k prompt with a mid-ladder `snapshot1` at boundary 8192.
    // - Rank 1: idle CP2 helper for Pair {0, 1}.
    // - Rank 2: parked active dense decode lane (`decode1`) so `defer_cp` fires after 1 CP chunk!
    // - Rank 3: idle.
    // Verify:
    //   Wave 1 (`prefill_streak=0`): `cp2_prefill8192` [0..8192) on {0, 1}.
    //   Wave 2 (`prefill_streak=1`): `defer_cp` elects `Decode` (`decode1`) on Rank 2;
    //     Rank 0 is paused at `snapshot1(boundary=8192)`; Rank 1 MUST retain its [0..8192) mirror!
    //   Local `snapshot1` completes on Rank 0 -> next report is `prefill4096 [8192..12288)`.
    //   Wave 3 (`prefill_streak=0`): `cp2_prefill8192` [8192..16384) CONTINUES on {0, 1}
    //     with zero recompute (`128` pages mirrored on Rank 1)!
    let outcomes: Vec<(Vec<(DpEpStepKind, String)>, usize, usize)> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for rank in 0..4usize {
            let world_r = Arc::clone(&world);
            let cfg_r = cfg.clone();
            handles.push(scope.spawn(move || {
                    let (hooks, _launches) = make_hooks(&world_r, rank);
                    let mut decisions = Vec::new();
                    let mut final_free = 0usize;
                    let mut pool_cap = 0usize;
                    crate::serve::sim4::with_hooks(hooks, || {
                        let mut serving = sim_serving(&cfg_r, rank, &world_r);
                        serving.begin_wave(1);
                        seed_wide_cp_graphs(&mut serving);
                        let pool = ember_core::PagePool::new(512);
                        pool_cap = pool.capacity();
                        serving.kv_pool = Some(pool.clone());
                        let mut helpers = WideCpHelperPool::default();
                        let mut refused = BTreeSet::new();
                        let mut lives: Vec<Live> = Vec::new();
                        let mut first_seen: FastU64Map<u64> = FastU64Map::default();
                        let mut _peers = Vec::new();
                        if rank == 0 {
                            let (peer, conn) = pair();
                            _peers.push(peer);
                            let mut lane = make_cold_32k_lane(conn, 9001, 0);
                            // Insert local `snapshot1` right at boundary 8192 (after 2 x 4096).
                            lane.prefill.as_mut().unwrap().reports.insert(
                                2,
                                crate::contract_stage::Report {
                                    graph: "snapshot1".to_string(),
                                    bytes: 0,
                                    skipped: Vec::new(),
                                    sample: false,
                                    pending_input: false,
                                    prompt_start: 0,
                                    prompt_end: 0,
                                    frame: 0,
                                    sequence: 3,
                                    boundary: Some(8_192),
                                },
                            );
                            lives.push(lane);
                            first_seen.insert(9001, 0);
                        }

                        let mut prefill_streak = 0usize;
                        let mut last_world_step = 0u64;
                        for step in 1..=3u64 {
                            if step == 3 && rank == 0 {
                                // Simulate owner-local `advance_dp_ep_local_rungs` executing `snapshot1`.
                                let st = lives[0].prefill.as_mut().unwrap();
                                assert_eq!(st.reports[st.next].graph, "snapshot1");
                                st.next += 1;
                            }
                            helpers.reconcile_and_prune(
                                &mut serving,
                                &world_r,
                                &lives,
                                last_world_step,
                            );
                            let mut report = DpEpRankStepReport::default();
                            report.generation = 1;
                            report.continuous = true;
                            report.prefill_streak = prefill_streak;
                            if rank == 2 {
                                report.decode_lanes = 1;
                                report.decode_tokens = 1;
                                report.decode_graph = Some("decode1".to_string());
                            }
                            let _ = serving.dp_ep_prefill_offers(
                                &lives,
                                &BTreeSet::new(),
                                &refused,
                                true,
                                8192,
                                &mut first_seen,
                                step,
                                &mut report,
                            );
                            serving.prepare_wide_cp_prefill_report(
                                &world_r,
                                None,
                                &lives,
                                &refused,
                                &BTreeSet::new(),
                                &helpers,
                                &first_seen,
                                step,
                                last_world_step,
                                &mut report,
                            );

                            let (decision, _) = world_r
                                .dp_ep_agree_step(rank, report)
                                .expect("agree wave");
                            last_world_step = decision.world_step;
                            decisions.push((decision.kind, decision.graph.clone()));
                            prefill_streak = decision.next_prefill_streak(prefill_streak);

                            if let Some(cp_plan) = decision.cp_prefill.as_deref() {
                                serving.launch_fingerprint = Some(decision.fingerprint);
                                serving.launch_gate_graph = None;
                                let ctx =
                                    PrefillSelectContext::continuous_with(&first_seen, step);
                                serving
                                    .dp_ep_run_wide_cp_step(
                                        &world_r,
                                        None,
                                        cp_plan,
                                        decision.world_step,
                                        &mut lives,
                                        &mut helpers,
                                        &mut refused,
                                        &mut BTreeSet::new(),
                                        ctx,
                                    )
                                    .expect("CP2 wave succeeds");
                            } else {
                                // Interleaved `defer_cp` decode wave: preserve helper mirrors!
                                helpers.reconcile_and_prune(
                                    &mut serving,
                                    &world_r,
                                    &lives,
                                    last_world_step,
                                );
                            }

                            if rank > 0 {
                                match step {
                                    1 => assert_eq!(helpers.active_lease_pages(), 64),
                                    2 => assert_eq!(
                                        helpers.active_lease_pages(),
                                        64,
                                        "rank {rank} helper MUST preserve [0..8192) mirror across defer_cp Decode wave!"
                                    ),
                                    3 => assert_eq!(
                                        helpers.active_lease_pages(),
                                        128,
                                        "rank {rank} helper MUST continue [8192..16384) on CP4 after Decode + snapshot1!"
                                    ),
                                    _ => unreachable!(),
                                }
                            }
                        }
                        helpers.release_all(&mut serving, &world_r);
                        assert_eq!(helpers.active_lease_pages(), 0);
                        final_free = pool.free_pages();
                    });
                    (decisions, final_free, pool_cap)
                }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("rank thread panicked"))
            .collect()
    });

    let expected = vec![
        (DpEpStepKind::Prefill, "cp4_prefill8192".to_string()),
        (DpEpStepKind::Decode, "decode1".to_string()),
        (DpEpStepKind::Prefill, "cp4_prefill8192".to_string()),
    ];
    for (rank, (decisions, free_after, cap)) in outcomes.into_iter().enumerate() {
        assert_eq!(decisions, expected, "rank {rank} wave sequence");
        assert_eq!(free_after, cap, "rank {rank} leaked KV pages");
    }
    let tel = world.dp_ep_step_telemetry();
    assert_eq!(tel.cp4_prefill_steps, 2);
    assert_eq!(tel.cp_prefill_tokens, 16_384);
}

#[test]
fn reconcile_and_prune_reclaims_on_owner_advance_slot_collision_decode_vram_pressure_and_ttl() {
    let world = cp_world();
    let cfg = SimConfig {
        official_contract: true,
        page_tokens: 128,
        ..Default::default()
    };
    let mut owner_srv = sim_serving(&cfg, 0, &world);
    let mut helper_srv = sim_serving(&cfg, 1, &world);
    seed_wide_cp_graphs(&mut owner_srv);
    seed_wide_cp_graphs(&mut helper_srv);
    let helper_pool = ember_core::PagePool::new(128);
    helper_srv.kv_pool = Some(helper_pool.clone());

    let key = CpHelperLeaseKey {
        owner_rank: 0,
        lane_uid: 4242,
    };
    let ids = Arc::new((0u32..32_768).collect::<Vec<_>>());
    let mk_prearmed = || {
        Some(PrearmedEngram::Gathered {
            graph: "cp2_prefill8192".to_string(),
            sequence: 2,
            pending: crate::engram_delivery::PendingPrefetch::for_window_test(
                8192, 8192, &ids, 8192, 16384,
            ),
        })
    };
    let seed_mirror =
        |helper_srv: &mut Serving, helpers: &mut WideCpHelperPool, world_step: u64| {
            world
                .cp_relay
                .record_committed_group_at_step(0, 4242, 1, 8_192, 2, world_step);
            let chunk = CpOwnerChunk {
                lane_uid: 4242,
                ids: Arc::clone(&ids),
                prompt_start: 0,
                prompt_end: 8_192,
                owner_generation: 1,
                sampling: ember_core::stage::Sampling::default(),
                budget: 32,
                eos_count: 1,
                execution_rows: 1,
                cohort_seq: 1,
                next_cp_lookahead: Some(("cp2_prefill8192".to_string(), 16_384)),
                warm_hydration: None,
            };
            let pending = helpers
                .prepare_for_chunk(helper_srv, &world, None, &[], key, &chunk)
                .expect("prepare helper");
            helpers
                .commit_pending(pending, 0, 8_192, 128, world_step, mk_prearmed())
                .expect("commit helper");
            assert_eq!(helpers.active_lease_pages(), 64);
            assert!(helpers.has_prearmed(key));
        };

    let mut owner_helpers = WideCpHelperPool::default();
    let mut helpers = WideCpHelperPool::default();

    // (a) `clear_prearmed()` drops dormant helper Engram arm while keeping KV mirror intact.
    seed_mirror(&mut helper_srv, &mut helpers, 10);
    helpers.clear_prearmed();
    assert!(!helpers.has_prearmed(key));
    assert_eq!(helpers.active_lease_pages(), 64);
    assert_eq!(helper_pool.free_pages(), 64);

    // (b) Owner advancing non-CP (8192 -> 12288) invalidates mirror -> helper reclaims 100%.
    let (_peer_o, conn_o) = pair();
    let mut owner_lane = make_cold_32k_lane(conn_o, 4242, 0);
    owner_lane.resume.generation = 1;
    owner_lane.prefill.as_mut().unwrap().next = 2; // prompt_start = 8192
    owner_helpers.reconcile_and_prune(&mut owner_srv, &world, &[owner_lane], 11);
    assert!(world.cp_relay.is_rank_mirrored(1, key));
    let (_peer_o2, conn_o2) = pair();
    let mut advanced_lane = make_cold_32k_lane(conn_o2, 4242, 0);
    advanced_lane.resume.generation = 1;
    advanced_lane.prefill.as_mut().unwrap().next = 3; // prompt_start = 12288 != 8192
    owner_helpers.reconcile_and_prune(&mut owner_srv, &world, &[advanced_lane], 12);
    assert!(!world.cp_relay.is_rank_mirrored(1, key));
    helpers.reconcile_and_prune(&mut helper_srv, &world, &[], 12);
    assert_eq!(helpers.active_lease_pages(), 0);
    assert_eq!(helper_pool.free_pages(), 128);

    // (c) Slot collision on helper rank immediately reclaims KV pages + drops prearmed.
    seed_mirror(&mut helper_srv, &mut helpers, 20);
    let (_peer_c, conn_c) = pair();
    let mut colliding_lane = test_live(NetConn::new(conn_c));
    colliding_lane.slot = 0; // helper scratch slot is 0
    helpers.reconcile_and_prune(&mut helper_srv, &world, &[colliding_lane], 21);
    assert_eq!(helpers.active_lease_pages(), 0);
    assert!(!helpers.has_prearmed(key));
    assert_eq!(helper_pool.free_pages(), 128);

    // (d) Decode VRAM pressure (`free < 64` with active decode lane) immediately reclaims.
    seed_mirror(&mut helper_srv, &mut helpers, 30);
    let extra = helper_pool.lease(1).expect("63 free < 64 decode reserve");
    let (_peer_d, conn_d) = pair();
    let mut decode_lane = test_live(NetConn::new(conn_d));
    decode_lane.slot = 7; // non-colliding slot, active decode (prefill == None)
    helpers.reconcile_and_prune(&mut helper_srv, &world, &[decode_lane], 31);
    assert_eq!(helpers.active_lease_pages(), 0);
    assert!(!helpers.has_prearmed(key));
    drop(extra);
    assert_eq!(helper_pool.free_pages(), 128);

    // (d2) A lane waiting on a deferred host-tier restore is not active
    // decode demand: it must not trip `decode_vram_tight` or prune the
    // helper mirror while headroom is below the 64-page decode reserve.
    seed_mirror(&mut helper_srv, &mut helpers, 40);
    let extra_pending = helper_pool
        .lease(1)
        .expect("63 free < 64 active decode reserve");
    let (_peer_p, conn_p) = pair();
    let mut pending_lane = test_live(NetConn::new(conn_p));
    pending_lane.slot = 7;
    pending_lane.resume.prefix_slot = crate::serve::HOST_RETURN_PENDING_SLOT;
    assert!(pending_lane.host_return_pending());
    helpers.reconcile_and_prune(&mut helper_srv, &world, &[pending_lane], 41);
    assert_eq!(
        helpers.active_lease_pages(),
        64,
        "pending host-return lane must not consume the active-decode VRAM reserve"
    );
    assert!(helpers.has_prearmed(key));
    drop(extra_pending);
    helpers.release_all(&mut helper_srv, &world);
    assert_eq!(helpers.active_lease_pages(), 0);
    assert_eq!(helper_pool.free_pages(), 128);

    // (e) Idle TTL: retained at `+CP_HELPER_IDLE_TTL_STEPS`, reclaimed at `+CP_HELPER_IDLE_TTL_STEPS + 1`.
    seed_mirror(&mut helper_srv, &mut helpers, 100);
    helpers.reconcile_and_prune(&mut helper_srv, &world, &[], 100 + CP_HELPER_IDLE_TTL_STEPS);
    assert_eq!(helpers.active_lease_pages(), 64);
    assert!(helpers.has_prearmed(key));
    helpers.reconcile_and_prune(
        &mut helper_srv,
        &world,
        &[],
        100 + CP_HELPER_IDLE_TTL_STEPS + 1,
    );
    assert_eq!(helpers.active_lease_pages(), 0);
    assert!(!helpers.has_prearmed(key));
    assert_eq!(helper_pool.free_pages(), 128);

    // (f) A fresh join can take scratch slot 0 during ingestion itself,
    // before the post-settle retry has a chance to reclaim the mirror.
    helper_srv.begin_wave(1);
    seed_mirror(&mut helper_srv, &mut helpers, 200);
    let (server, _client) = pair();
    let (tx, rx) = std::sync::mpsc::channel();
    let mut queue = crate::admission::Queue::new();
    let mut deferred = std::collections::VecDeque::new();
    let mut lives = Vec::new();
    let mut barriers = Vec::new();
    let mut ingest = |serving: &mut Serving, helpers: &mut WideCpHelperPool| {
        serving.ingest_dp_ep_joins_with_fleet(
            &world,
            &rx,
            &mut queue,
            &mut deferred,
            &mut lives,
            &mut barriers,
            true,
            helpers,
        );
    };
    ingest(&mut helper_srv, &mut helpers);
    assert_eq!(
        helpers.active_lease_pages(),
        64,
        "idle pass keeps the mirror"
    );
    tx.send(crate::serve::Job {
        stream: server.stream,
        request: Some((
            "POST".into(),
            "/v1/chat/completions".into(),
            serde_json::to_vec(&serde_json::json!({
                "messages": [{"role": "user", "content": "join"}],
                "max_tokens": 4,
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 0,
                "min_p": 0.0,
            }))
            .unwrap(),
            format!(
                "{}: {}\r\n",
                super::super::DP_EP_JOIN_HEADER,
                helper_srv.generation
            ),
        )),
        wave: None,
        wave_checked: true,
        permit: None,
        enqueued_at: std::time::Instant::now(),
    })
    .unwrap();
    ingest(&mut helper_srv, &mut helpers);
    assert_eq!(lives.len(), 1);
    assert_eq!(lives[0].slot, 0);
    assert_eq!(helpers.active_lease_pages(), 0);
    assert!(!helpers.has_prearmed(key));
    assert!(!world.cp_relay.is_rank_mirrored(1, key));
}

#[test]
fn helper_prearmed_engram_reuses_matching_cp_shard_and_clears_on_rollback() {
    let world = cp_world();
    let cfg = SimConfig {
        official_contract: true,
        page_tokens: 128,
        ..Default::default()
    };
    let mut helper_srv = sim_serving(&cfg, 1, &world);
    seed_wide_cp_graphs(&mut helper_srv);
    let pool = ember_core::PagePool::new(512);
    helper_srv.kv_pool = Some(pool.clone());

    let ids = Arc::new((0u32..32_768).collect::<Vec<_>>());
    let key = CpHelperLeaseKey {
        owner_rank: 0,
        lane_uid: 7777,
    };
    let cp_ctx = crate::engram_delivery::CpEngramContext {
        rank: 1,
        world_size: 4,
        contract: world.parallelism().cp_prefill.expect("cp contract"),
    };
    let cp4_shard =
        crate::engram_delivery::CpShardPlan::resolve(cp_ctx, "cp4_prefill16384", 16_384, 16_384);
    let cp2_shard =
        crate::engram_delivery::CpShardPlan::resolve(cp_ctx, "cp2_prefill8192", 8_192, 8_192);
    assert!(cp4_shard.is_some() && cp2_shard.is_some());
    let prearmed_cp4 = Some(PrearmedEngram::Gathered {
        graph: "cp4_prefill16384".to_string(),
        sequence: 2,
        pending: crate::engram_delivery::PendingPrefetch::for_window_test(
            16_384, 16_384, &ids, 16_384, 32_768,
        )
        .with_cp_shard_for_test(cp4_shard),
    });

    let mut helpers = WideCpHelperPool::default();
    let chunk0 = CpOwnerChunk {
        lane_uid: 7777,
        ids: Arc::clone(&ids),
        prompt_start: 0,
        prompt_end: 16_384,
        owner_generation: 1,
        sampling: ember_core::stage::Sampling::default(),
        budget: 32,
        eos_count: 1,
        execution_rows: 1,
        cohort_seq: 1,
        next_cp_lookahead: Some(("cp4_prefill16384".to_string(), 32_768)),
        warm_hydration: None,
    };
    let p0 = helpers
        .prepare_for_chunk(&mut helper_srv, &world, None, &[], key, &chunk0)
        .expect("chunk0 prepare");
    helpers
        .commit_pending(p0, 0, 16_384, 128, 1, prearmed_cp4)
        .expect("chunk0 commit");
    assert!(helpers.has_prearmed(key));

    // 1. Exact matching CP4 shard reuses the prearmed lookahead without re-gather.
    let mut taken = helpers.take_prearmed(key);
    assert!(!helpers.has_prearmed(key));
    let reused = upcast_engram::take_upcast_prearmed_pending(
        &mut taken, true, &ids, 16_384, 32_768, 16_384, cp4_shard,
    );
    assert!(
        reused.is_some(),
        "matching CP4 shard and window must hit prearmed Engram lookahead"
    );

    // 2. Topology downshift (CP4 prearmed vs CP2 expected shard) fails closed.
    let mut wrong_shard = Some(PrearmedEngram::Gathered {
        graph: "cp4_prefill16384".to_string(),
        sequence: 2,
        pending: crate::engram_delivery::PendingPrefetch::for_window_test(
            16_384, 16_384, &ids, 16_384, 32_768,
        )
        .with_cp_shard_for_test(cp4_shard),
    });
    assert!(
        upcast_engram::take_upcast_prearmed_pending(
            &mut wrong_shard,
            true,
            &ids,
            16_384,
            24_576,
            8_192,
            cp2_shard,
        )
        .is_none(),
        "mismatched CP shard must fail closed"
    );

    // 3. Rollback on continuation chunk returns delta pages and clears stale prearmed
    //    while preserving the committed 128-page prefix lease.
    helpers.slots.get_mut(&key).unwrap().prearmed = Some(PrearmedEngram::Gathered {
        graph: "cp4_prefill16384".to_string(),
        sequence: 2,
        pending: crate::engram_delivery::PendingPrefetch::for_window_test(
            16_384, 16_384, &ids, 16_384, 32_768,
        )
        .with_cp_shard_for_test(cp4_shard),
    });
    let chunk1 = CpOwnerChunk {
        lane_uid: 7777,
        ids: Arc::clone(&ids),
        prompt_start: 16_384,
        prompt_end: 32_768,
        owner_generation: 1,
        sampling: ember_core::stage::Sampling::default(),
        budget: 32,
        eos_count: 1,
        execution_rows: 1,
        cohort_seq: 2,
        next_cp_lookahead: None,
        warm_hydration: None,
    };
    let p1 = helpers
        .prepare_for_chunk(&mut helper_srv, &world, None, &[], key, &chunk1)
        .expect("chunk1 prepare");
    assert_eq!(pool.free_pages(), 512 - 256);
    helpers.rollback_pending(&mut helper_srv, p1);
    assert_eq!(pool.free_pages(), 512 - 128, "delta pages returned cleanly");
    assert_eq!(helpers.active_lease_pages(), 128, "prefix lease preserved");
    assert!(
        !helpers.has_prearmed(key),
        "stale prearm cleared on rollback"
    );

    helpers.release_all(&mut helper_srv, &world);
    assert_eq!(pool.free_pages(), 512);
}

#[test]
fn async_helper_prune_between_offer_and_agree_falls_back_transiently_without_blacklisting_cp_graph()
{
    use std::sync::Barrier;

    let world = cp_world();
    let cfg = SimConfig {
        official_contract: true,
        page_tokens: 128,
        ..Default::default()
    };

    // Synchronize threads so Rank 0 deterministically calls
    // `prepare_wide_cp_prefill_report` BEFORE Rank 3 prunes its mirror on
    // step 2 (`decode_vram_tight`), reproducing the exact cross-rank race
    // between owner offer and helper `reconcile_and_prune` before
    // `dp_ep_agree_step`.
    let step2_owner_offered = Arc::new(Barrier::new(4));
    let step2_helper_pruned = Arc::new(Barrier::new(4));

    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for rank in 0..4usize {
            let world_r = Arc::clone(&world);
            let cfg_r = cfg.clone();
            let offered_b = Arc::clone(&step2_owner_offered);
            let pruned_b = Arc::clone(&step2_helper_pruned);
            handles.push(scope.spawn(move || {
                let (hooks, _launches) = make_hooks(&world_r, rank);
                crate::serve::sim4::with_hooks(hooks, || {
                let mut serving = sim_serving(&cfg_r, rank, &world_r);
                serving.begin_wave(1);
                seed_wide_cp_graphs(&mut serving);
                // 192 pages per rank: enough for CP4 16k chunk 0 (128 pages)
                // plus 64 free pages, so leasing 1 extra page on Rank 3 with
                // a transient decode lane triggers `decode_vram_tight` (< 64).
                let pool = ember_core::PagePool::new(192);
                serving.kv_pool = Some(pool.clone());

                let mut lives = Vec::new();
                let mut _peers = Vec::new();
                if rank == 0 {
                    let (peer, conn) = pair();
                    _peers.push(peer);
                    lives.push(make_cold_32k_lane(conn, 9001, 0));
                }
                let mut helpers = WideCpHelperPool::default();
                let mut refused = BTreeSet::new();
                let mut warm_refused = BTreeSet::new();
                let mut first_seen = FastU64Map::default();
                let mut last_world_step = 0u64;
                let mut graphs_run = Vec::new();

                // Step 1: CP4 commits [0..16384) across Ranks {0, 1, 2, 3}.
                // Step 2: Rank 0 offers `cp4_prefill8192` at `prompt_start=16384`
                //         BEFORE Rank 3 hits `decode_vram_tight` and prunes its
                //         mirror before entering `dp_ep_agree_step`.
                //         -> Elected `cp4_prefill8192` MUST fall back via
                //            `TransientFallbackZeroLive` with `refused` EMPTY on
                //            all 4 ranks, while preserving Rank 1's intact mirror!
                // Step 3: Because Rank 1 kept its `[0..16384)` mirror and
                //         `cp2_prefill8192` / `cp4_prefill16384` were NOT
                //         blacklisted, `{0, 1}` immediately downshift cleanly to
                //         `cp2_prefill8192` for `[16384..24576)`!
                // Step 4: Owner offers past `CP_HELPER_IDLE_TTL_STEPS` ->
                //         offer-time TTL rejects continuation deterministically
                //         with zero candidates and empty `refused`.
                for step in 1u64..=3 {
                    if step != 2 {
                        helpers.reconcile_and_prune(
                            &mut serving,
                            &world_r,
                            &lives,
                            last_world_step,
                        );
                    }
                    let mut report = DpEpRankStepReport::default();
                    report.generation = 1;
                    report.continuous = true;
                    report.kv_capacity_pages = pool.capacity();
                    report.kv_free_pages = pool.free_pages();

                    if step == 2 {
                        if rank == 0 {
                            // Rank 0 prepares its report BEFORE Rank 3 prunes.
                            let _ = serving.dp_ep_prefill_offers(
                                &lives,
                                &BTreeSet::new(),
                                &refused,
                                true,
                                8192,
                                &mut first_seen,
                                step,
                                &mut report,
                            );
                            serving.prepare_wide_cp_prefill_report(
                                &world_r,
                                None,
                                &lives,
                                &refused,
                                &warm_refused,
                                &helpers,
                                &first_seen,
                                step,
                                last_world_step,
                                &mut report,
                            );
                            assert!(
                                report
                                    .cp4_prefill_candidates
                                    .iter()
                                    .any(|c| c.graph == "cp4_prefill8192"),
                                "Rank 0 must offer cp4_prefill8192 before Rank 3 prunes"
                            );
                        }
                        offered_b.wait();
                        if rank == 3 {
                            // Rank 3 hits transient `decode_vram_tight` and prunes
                            // its mirror, then its decode lane completes before
                            // `dp_ep_agree_step` so Rank 3 enters as idle helper!
                            let pressure = pool.lease(1).expect("63 free < 64 reserve");
                            let (_dp, dc) = pair();
                            let mut dec = test_live(NetConn::new(dc));
                            dec.slot = 7;
                            helpers.reconcile_and_prune(
                                &mut serving,
                                &world_r,
                                &[dec],
                                last_world_step,
                            );
                            drop(pressure);
                            assert_eq!(
                                helpers.active_lease_pages(),
                                0,
                                "Rank 3 must prune its mirror under decode VRAM pressure"
                            );
                        } else if rank != 0 {
                            helpers.reconcile_and_prune(
                                &mut serving,
                                &world_r,
                                &lives,
                                last_world_step,
                            );
                        }
                        pruned_b.wait();
                        if rank != 0 {
                            report.kv_free_pages = pool.free_pages();
                            let _ = serving.dp_ep_prefill_offers(
                                &lives,
                                &BTreeSet::new(),
                                &refused,
                                true,
                                8192,
                                &mut first_seen,
                                step,
                                &mut report,
                            );
                            serving.prepare_wide_cp_prefill_report(
                                &world_r,
                                None,
                                &lives,
                                &refused,
                                &warm_refused,
                                &helpers,
                                &first_seen,
                                step,
                                last_world_step,
                                &mut report,
                            );
                        }
                    } else {
                        let _ = serving.dp_ep_prefill_offers(
                            &lives,
                            &BTreeSet::new(),
                            &refused,
                            true,
                            8192,
                            &mut first_seen,
                            step,
                            &mut report,
                        );
                        serving.prepare_wide_cp_prefill_report(
                            &world_r,
                            None,
                            &lives,
                            &refused,
                            &warm_refused,
                            &helpers,
                            &first_seen,
                            step,
                            last_world_step,
                            &mut report,
                        );
                    }

                    let (decision, _) = world_r
                        .dp_ep_agree_step(rank, report)
                        .expect("agree CP wave");
                    last_world_step = decision.world_step;
                    let cp_plan = decision
                        .cp_prefill
                        .as_deref()
                        .expect("expected Wide CP wave");
                    graphs_run.push(cp_plan.graph.clone());

                    serving.launch_fingerprint = Some(decision.fingerprint);
                    serving.launch_gate_graph = None;
                    let ctx = PrefillSelectContext::continuous_with(&first_seen, step);
                    serving
                        .dp_ep_run_wide_cp_step(
                            &world_r,
                            None,
                            cp_plan,
                            decision.world_step,
                            &mut lives,
                            &mut helpers,
                            &mut refused,
                            &mut warm_refused,
                            ctx,
                        )
                        .expect("run Wide CP step");

                    assert!(
                        refused.is_empty(),
                        "rank {rank} step {step}: transient helper prune must NEVER poison refused_upcast ({refused:?})"
                    );
                    if step == 2 && rank == 1 {
                        assert_eq!(
                            helpers.active_lease_pages(),
                            128,
                            "Rank 1 must keep its intact [0..16384) mirror across TransientFallbackZeroLive"
                        );
                    }
                }

                assert_eq!(
                    graphs_run,
                    vec![
                        "cp4_prefill16384".to_string(),
                        "cp4_prefill8192".to_string(),
                        "cp2_prefill8192".to_string(),
                    ]
                );
                if rank == 0 {
                    // Step 1 committed 16384, Step 2 ran zero-live fallback,
                    // Step 3 downshifted cleanly to CP2 `[16384..24576)`!
                    let pf = lives[0].prefill.as_ref().unwrap();
                    assert_eq!(pf.reports[pf.next].prompt_start, 24_576);

                    // Offer-time TTL check rejects continuation past
                    // `CP_HELPER_IDLE_TTL_STEPS` deterministically.
                    let mut stale_report = DpEpRankStepReport::default();
                    stale_report.generation = 1;
                    stale_report.continuous = true;
                    serving.prepare_wide_cp_prefill_report(
                        &world_r,
                        None,
                        &lives,
                        &refused,
                        &warm_refused,
                        &helpers,
                        &first_seen,
                        100,
                        last_world_step + CP_HELPER_IDLE_TTL_STEPS + 1,
                        &mut stale_report,
                    );
                    assert!(stale_report.cp2_prefill_candidates.is_empty());
                    assert!(stale_report.cp4_prefill_candidates.is_empty());
                    assert!(refused.is_empty());
                } else if rank == 1 {
                    assert_eq!(
                        helpers.active_lease_pages(),
                        192,
                        "Rank 1 mirror advanced cleanly 128 -> 192 pages on CP2 downshift"
                    );
                }
                helpers.release_all(&mut serving, &world_r);
                assert_eq!(pool.free_pages(), 192);
                });
            }));
        }
        for h in handles {
            h.join().expect("rank thread clean");
        }
    });
}

#[test]
fn pending_host_return_lane_does_not_block_cp_helper_headroom() {
    let world = cp_world();
    let cfg = SimConfig {
        official_contract: true,
        page_tokens: 128,
        ..Default::default()
    };
    let mut srv = sim_serving(&cfg, 1, &world);
    seed_wide_cp_graphs(&mut srv);
    srv.kv_pool = Some(ember_core::PagePool::new(64));

    let (_peer, conn) = pair();
    let mut pending = test_live(NetConn::new(conn));
    pending.slot = 0;
    pending.resume.prefix_slot = crate::serve::HOST_RETURN_PENDING_SLOT;
    assert!(pending.host_return_pending());

    let helpers = WideCpHelperPool::default();
    let mut report = DpEpRankStepReport::default();
    report.generation = 1;
    report.continuous = true;
    srv.prepare_wide_cp_prefill_report(
        &world,
        None,
        &[pending],
        &BTreeSet::new(),
        &BTreeSet::new(),
        &helpers,
        &FastU64Map::default(),
        1,
        0,
        &mut report,
    );
    assert!(
        report.cp_prefill_enabled && !report.cp_helper_blocked,
        "pending host-return lane must not require a 64-page decode reserve"
    );
}

#[test]
fn decode_coexisting_wide_cp4_and_cp2_protect_decode_reserve_and_disjoint_slots() {
    let world = cp_world();
    let cfg = SimConfig {
        official_contract: true,
        page_tokens: 128,
        ..Default::default()
    };

    // 1. Unit check: helper with active parked decode lane requires
    //    `64 (8k chunk) + 64 (decode reserve) = 128` VRAM pages to enable CP.
    {
        let mut srv = sim_serving(&cfg, 1, &world);
        seed_wide_cp_graphs(&mut srv);
        let pool = ember_core::PagePool::new(128);
        srv.kv_pool = Some(pool.clone());
        let (_p, c) = pair();
        let mut dec = test_live(NetConn::new(c));
        dec.slot = 0;
        let helpers = WideCpHelperPool::default();

        let mut rep_ok = DpEpRankStepReport::default();
        rep_ok.generation = 1;
        rep_ok.continuous = true;
        rep_ok.decode_lanes = 1;
        srv.prepare_wide_cp_prefill_report(
            &world,
            None,
            &[dec],
            &BTreeSet::new(),
            &BTreeSet::new(),
            &helpers,
            &FastU64Map::default(),
            1,
            0,
            &mut rep_ok,
        );
        assert!(
            rep_ok.cp_prefill_enabled && !rep_ok.cp_helper_blocked,
            "helper with 128 free pages (>= 64 chunk + 64 decode reserve) must be helper-ready"
        );

        let _used = pool.lease(1).expect("127 free < 128 required");
        let (_p2, c2) = pair();
        let mut dec2 = test_live(NetConn::new(c2));
        dec2.slot = 0;
        let mut rep_tight = DpEpRankStepReport::default();
        rep_tight.generation = 1;
        rep_tight.continuous = true;
        rep_tight.decode_lanes = 1;
        srv.prepare_wide_cp_prefill_report(
            &world,
            None,
            &[dec2],
            &BTreeSet::new(),
            &BTreeSet::new(),
            &helpers,
            &FastU64Map::default(),
            2,
            1,
            &mut rep_tight,
        );
        assert!(
            rep_tight.cp_prefill_enabled && rep_tight.cp_helper_blocked,
            "helper with 127 free pages (< 64 chunk + 64 decode reserve) must set cp_helper_blocked"
        );

        // Candidate-holding rank with active parked decode and 127 free pages MUST
        // ALSO set `cp_helper_blocked = true` (preventing Priority 3 / `enc_live == 0`
        // from drafting it as a helper) while keeping `cp_prefill_enabled = true` so
        // it can still own CP when its helpers are ready.
        let (_p3, c3) = pair();
        let mut dec3 = test_live(NetConn::new(c3));
        dec3.slot = 0;
        let (_p4, c4) = pair();
        let cand_lane = make_cold_32k_lane(c4, 5099, 1);
        let mut rep_cand_tight = DpEpRankStepReport::default();
        rep_cand_tight.generation = 1;
        rep_cand_tight.continuous = true;
        rep_cand_tight.decode_lanes = 1;
        srv.prepare_wide_cp_prefill_report(
            &world,
            None,
            &[dec3, cand_lane],
            &BTreeSet::new(),
            &BTreeSet::new(),
            &helpers,
            &FastU64Map::default(),
            3,
            2,
            &mut rep_cand_tight,
        );
        assert!(
            rep_cand_tight.cp_prefill_enabled
                && !rep_cand_tight.cp4_prefill_candidates.is_empty()
                && rep_cand_tight.cp_helper_blocked,
            "VRAM-tight candidate-holding rank must stay CP-enabled as owner but set cp_helper_blocked"
        );
    }

    // 2. Full 4-rank lockstep: ALL 4 ranks hold live parked decode lanes on slot 0!
    //    - Wave 1 (lone prefill on Rank 0 slot 1): elects ITL-capped `cp4_prefill8192`
    //      (all 4 GPUs active, helpers allocate non-colliding slot 1, parked decode slot 0 untouched).
    //    - Wave 2 (`defer_cp`): yields `decode1` while all 3 helpers retain [0..8192).
    //    - Wave 3 (2nd cold prefill joins Rank 2 slot 1!): seamless `CP4 -> CP2` downshift
    //      to compact `cp2_prefill4096` (2,048 local tok/GPU across all 4 GPUs, -42% ITL!).
    let outcomes: Vec<(Vec<(DpEpStepKind, String)>, usize, usize)> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for rank in 0..4usize {
            let world_r = Arc::clone(&world);
            let cfg_r = cfg.clone();
            handles.push(scope.spawn(move || {
                    let (hooks, _launches) = make_hooks(&world_r, rank);
                    let mut decisions = Vec::new();
                    let mut final_free = 0usize;
                    let mut pool_cap = 0usize;
                    crate::serve::sim4::with_hooks(hooks, || {
                        let mut serving = sim_serving(&cfg_r, rank, &world_r);
                        serving.begin_wave(1);
                        seed_wide_cp_graphs(&mut serving);
                        let pool = ember_core::PagePool::new(512);
                        pool_cap = pool.capacity();
                        serving.kv_pool = Some(pool.clone());
                        let mut helpers = WideCpHelperPool::default();
                        let mut refused = BTreeSet::new();
                        let mut warm_refused = BTreeSet::new();
                        let mut first_seen = FastU64Map::default();
                        let mut lives = Vec::new();
                        let mut _peers = Vec::new();

                        // Every rank holds a real parked decode lane on slot 0.
                        let (dp, dc) = pair();
                        _peers.push(dp);
                        let mut dec_lane = test_live(NetConn::new(dc));
                        dec_lane.slot = 0;
                        lives.push(dec_lane);

                        if rank == 0 {
                            let (p0, c0) = pair();
                            _peers.push(p0);
                            lives.push(make_cold_32k_lane(c0, 5001, 1));
                            first_seen.insert(5001, 0);
                        }

                        let mut prefill_streak = 0usize;
                        let mut last_world_step = 0u64;
                        for step in 1..=3u64 {
                            if step == 3 && rank == 2 {
                                let (p2, c2) = pair();
                                _peers.push(p2);
                                lives.push(make_cold_32k_lane(c2, 5002, 1));
                                first_seen.insert(5002, 2);
                            }
                            helpers.reconcile_and_prune(
                                &mut serving,
                                &world_r,
                                &lives,
                                last_world_step,
                            );
                            let mut report = DpEpRankStepReport::default();
                            report.generation = 1;
                            report.continuous = true;
                            report.prefill_streak = prefill_streak;
                            report.decode_lanes = 1;
                            report.decode_tokens = 1;
                            report.decode_graph = Some("decode1".to_string());
                            let _ = serving.dp_ep_prefill_offers(
                                &lives,
                                &BTreeSet::new(),
                                &refused,
                                true,
                                8192,
                                &mut first_seen,
                                step,
                                &mut report,
                            );
                            serving.prepare_wide_cp_prefill_report(
                                &world_r,
                                None,
                                &lives,
                                &refused,
                                &warm_refused,
                                &helpers,
                                &first_seen,
                                step,
                                last_world_step,
                                &mut report,
                            );
                            assert!(
                                report.cp_prefill_enabled && !report.cp_helper_blocked,
                                "rank {rank} step {step} must be CP-enabled and helper-ready alongside parked decode lane"
                            );
                            let (decision, _) = world_r
                                .dp_ep_agree_step(rank, report)
                                .expect("agree wave");
                            last_world_step = decision.world_step;
                            decisions.push((decision.kind, decision.graph.clone()));
                            prefill_streak = decision.next_prefill_streak(prefill_streak);

                            if let Some(cp_plan) = decision.cp_prefill.as_deref() {
                                assert_eq!(decision.hetero_parked_decode, 4);
                                serving.launch_fingerprint = Some(decision.fingerprint);
                                serving.launch_gate_graph = None;
                                let ctx =
                                    PrefillSelectContext::continuous_with(&first_seen, step);
                                serving
                                    .dp_ep_run_wide_cp_step(
                                        &world_r,
                                        None,
                                        cp_plan,
                                        decision.world_step,
                                        &mut lives,
                                        &mut helpers,
                                        &mut refused,
                                        &mut warm_refused,
                                        ctx,
                                    )
                                    .expect("decode-coexisting CP step succeeds");
                                assert!(refused.is_empty());
                            } else {
                                helpers.reconcile_and_prune(
                                    &mut serving,
                                    &world_r,
                                    &lives,
                                    last_world_step,
                                );
                            }
                            // Parked decode lane on slot 0 is NEVER touched!
                            assert_eq!(lives[0].slot, 0);
                            assert!(lives[0].prefill.is_none());
                        }
                        if rank == 1 {
                            // 64 pages [0..8192) from CP4 Wave 1 + 32 pages [8192..12288) from CP2 Wave 3!
                            assert_eq!(helpers.active_lease_pages(), 96);
                        } else if rank == 3 {
                            // Released Rank 0's 64-page CP4 mirror and leased Rank 2's 32-page CP2 chunk!
                            assert_eq!(helpers.active_lease_pages(), 32);
                        }
                        helpers.release_all(&mut serving, &world_r);
                        final_free = pool.free_pages();
                    });
                    (decisions, final_free, pool_cap)
                }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("rank thread clean"))
            .collect()
    });

    let expected = vec![
        (DpEpStepKind::Prefill, "cp4_prefill8192".to_string()),
        (DpEpStepKind::Decode, "decode1".to_string()),
        (DpEpStepKind::Prefill, "cp2_prefill4096".to_string()),
    ];
    for (rank, (decisions, free_after, cap)) in outcomes.into_iter().enumerate() {
        assert_eq!(
            decisions, expected,
            "rank {rank} decode-coexisting wave sequence"
        );
        assert_eq!(free_after, cap, "rank {rank} leaked KV pages");
    }
}
