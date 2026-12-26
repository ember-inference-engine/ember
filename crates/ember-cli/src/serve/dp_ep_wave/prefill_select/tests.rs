use std::cell::RefCell;

use super::*;
use crate::serve::dp_ep_wave::dp_ep_audit_tests::{c64_packed_graphs, dp4_world};

type Phase2PrearmEvent = (u64, String, usize, usize);

thread_local! {
    static PHASE2_PREARM_LOG: RefCell<Option<Vec<Phase2PrearmEvent>>> = const { RefCell::new(None) };
}

pub(super) fn record_phase2_prearm(lane_uid: u64, graph: &str, start: usize, end: usize) {
    PHASE2_PREARM_LOG.with(|slot| {
        if let Some(events) = slot.borrow_mut().as_mut() {
            events.push((lane_uid, graph.to_owned(), start, end));
        }
    });
}

fn capture_phase2_prearms(f: impl FnOnce()) -> Vec<Phase2PrearmEvent> {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            PHASE2_PREARM_LOG.with(|slot| *slot.borrow_mut() = None);
        }
    }
    PHASE2_PREARM_LOG.with(|slot| *slot.borrow_mut() = Some(Vec::new()));
    let _reset = Reset;
    f();
    PHASE2_PREARM_LOG.with(|slot| slot.borrow_mut().take().unwrap_or_default())
}
use crate::serve::sim4::sim::{sim_serving, SimConfig};
use crate::serve::tests::{pair, pending_prefill_ladder, test_live};
use crate::serve::NetConn;

pub(in super::super) fn mk_multi_chunk_lane(
    conn: &std::net::TcpStream,
    uid: u64,
    slot: i64,
    chunks: &[(&str, usize, usize, bool)],
    next: usize,
) -> Live {
    let total_end = chunks.iter().map(|c| c.2).max().unwrap_or(0);
    let mut lane = test_live(NetConn::new(conn.try_clone().unwrap()));
    lane.lane_uid = uid;
    lane.slot = slot;
    lane.ids = vec![7; total_end].into();
    let mut st = pending_prefill_ladder(0, total_end.max(1));
    st.reports = chunks
        .iter()
        .enumerate()
        .map(|(i, &(graph, start, end, sample))| {
            let mut r = pending_prefill_ladder(start, end.max(start + 1))
                .reports
                .pop()
                .unwrap();
            r.graph = graph.to_string();
            r.prompt_start = start;
            r.prompt_end = end;
            r.sample = sample;
            r.sequence = (i + 1) as i64;
            r
        })
        .collect();
    st.next = next;
    lane.prefill = Some(Box::new(st));
    lane
}

#[test]
fn dp_ep_prefill_offers_tracks_max_waits_across_trigger_and_piggybacks() {
    let world = dp4_world();
    let cfg = SimConfig {
        official_contract: true,
        ..Default::default()
    };
    let mut serving = sim_serving(&cfg, 0, &world);
    serving.begin_wave(1);
    serving.prefill_batch = PrefillBatch::Auto;
    serving.prefill_batches = c64_packed_graphs();
    let (_peer, conn) = pair();
    let mk_lane = |uid: u64, slot: i64, graph: &str, toks: usize, sample: bool| {
        mk_multi_chunk_lane(&conn, uid, slot, &[(graph, 0, toks, sample)], 0)
    };

    // Two packable 64-tok lanes (forming a packed trigger) plus two
    // `prefill2048` EncoderOnly lanes where the younger lane sits FIRST in
    // `lives` order and the older lane sits SECOND.
    let lanes = vec![
        mk_lane(101, 0, "prefill128", 64, true),
        mk_lane(102, 1, "prefill128", 64, true),
        mk_lane(103, 2, "prefill2048", 2048, false),
        mk_lane(104, 3, "prefill2048", 1800, false),
    ];
    let refused = BTreeSet::new();
    let mut first_seen = FastU64Map::default();
    // Seed lane 104 (second in `lives`) as arriving at step 10, and lane
    // 103 (first in `lives`) as arriving much later at step 40.
    first_seen.insert(101, 10);
    first_seen.insert(102, 10);
    first_seen.insert(103, 40);
    first_seen.insert(104, 10);

    let mut r1 = DpEpRankStepReport::default();
    let p1 = serving.dp_ep_prefill_offers(
        &lanes,
        &refused,
        &refused,
        true,
        8192,
        &mut first_seen,
        45,
        &mut r1,
    );
    assert!(p1.trigger.is_some());
    assert_eq!(r1.packed_prefill_max_wait, 35);
    let enc_idx = r1
        .prefill_candidates
        .iter()
        .position(|c| c.native && c.graph == "prefill2048")
        .expect("hetero keeps single-lane candidates alongside packed trigger");
    // Max wait across matching native lanes must reflect older lane 104
    // (wait = 35), not younger lane 103 (wait = 5), and priced tokens must
    // match lane 104 (1800) which execution will run!
    assert_eq!(r1.prefill_candidate_waits[enc_idx], 35);
    assert_eq!(r1.prefill_candidates[enc_idx].tokens, 1800);

    // Piggyback-only rank (only 1 packable lane -> no trigger, piggyback
    // candidate only) must still report its lane's age in
    // `packed_prefill_max_wait`.
    let piggy_only = vec![mk_lane(201, 0, "prefill128", 64, true)];
    let mut piggy_seen = FastU64Map::default();
    piggy_seen.insert(201, 5);
    let mut r_piggy = DpEpRankStepReport::default();
    let p_piggy = serving.dp_ep_prefill_offers(
        &piggy_only,
        &refused,
        &refused,
        true,
        8192,
        &mut piggy_seen,
        45,
        &mut r_piggy,
    );
    assert!(p_piggy.trigger.is_none());
    assert!(!r_piggy.packed_prefill_candidates.is_empty());
    assert_eq!(r_piggy.packed_prefill_max_wait, 40);
}

#[test]
fn continuous_native_prefill_selection_prefers_in_progress_then_starved_then_srpt() {
    let world = dp4_world();
    let cfg = SimConfig {
        official_contract: true,
        ..Default::default()
    };
    let serving = sim_serving(&cfg, 0, &world);
    let (_peer, conn) = pair();

    // 1. Unstarved SRPT: shorter remaining prompt (lane 2: 2048 + 512 = 2560)
    //    beats longer remaining prompt (lane 1: 2048 + 2048 + 2048 = 6144),
    //    even though lane 1 sits earlier in `lives`.
    let long_cold = mk_multi_chunk_lane(
        &conn,
        1,
        0,
        &[
            ("init1", 0, 0, false),
            ("prefill2048", 0, 2048, false),
            ("prefill2048", 2048, 4096, false),
            ("terminal_prefill2048", 4096, 6144, true),
        ],
        1,
    );
    let short_cold = mk_multi_chunk_lane(
        &conn,
        2,
        1,
        &[
            ("init1", 0, 0, false),
            ("prefill2048", 0, 2000, false),
            ("terminal_prefill512", 2000, 2512, true),
        ],
        1,
    );
    let lanes = vec![long_cold, short_cold];
    let mut first_seen: FastU64Map<u64> = [(1, 10), (2, 12)].into_iter().collect();
    let ctx = PrefillSelectContext::continuous_with(&first_seen, 15);
    assert_eq!(
        select_best_native_prefill_lane(&lanes, "prefill2048", ctx),
        Some(1)
    );
    let (cands, waits) = serving.collect_dp_ep_prefill_candidates_with_waits(
        &lanes,
        &BTreeSet::new(),
        true,
        Some((&mut first_seen, 15)),
    );
    let pos = cands
        .iter()
        .position(|c| c.native && c.graph == "prefill2048")
        .unwrap();
    assert_eq!(
        cands[pos].tokens, 2000,
        "offer tokens must match SRPT winner"
    );
    assert_eq!(
        waits[pos], 5,
        "wait must reflect oldest lane (lane 1: 15-10)"
    );

    // Closed wave (`continuous = false`) preserves legacy first-match order.
    assert_eq!(
        select_best_native_prefill_lane(&lanes, "prefill2048", PrefillSelectContext::closed()),
        Some(0)
    );

    // 2. Starvation rescue beats SRPT: once long_cold crosses
    //    DP_EP_PREFILL_STARVE_STEPS (wait = 35 >= 32), long_cold wins over
    //    unstarved short_cold (wait = 5).
    first_seen.insert(1, 10);
    first_seen.insert(2, 40);
    let ctx_starved = PrefillSelectContext::continuous_with(&first_seen, 45);
    assert_eq!(
        select_best_native_prefill_lane(&lanes, "prefill2048", ctx_starved),
        Some(0)
    );

    // 3. In-progress multi-chunk lane (has already executed chunk 1, now at
    //    `next = 2` on chunk 2) finishes straight through ahead of even a
    //    starved not-yet-started lane; a warm restored lane whose `next = 1`
    //    only ran `restore1` (non-collective) is NOT treated as in-progress.
    let mut in_prog = mk_multi_chunk_lane(
        &conn,
        3,
        2,
        &[
            ("init1", 0, 0, false),
            ("prefill2048", 0, 2048, false),
            ("prefill2048", 2048, 3900, false),
            ("terminal_prefill512", 3900, 4200, true),
        ],
        2,
    );
    let warm_restored = mk_multi_chunk_lane(
        &conn,
        4,
        3,
        &[
            ("restore1", 0, 0, false),
            ("prefill2048", 16384, 18432, false),
            ("terminal_prefill2048", 18432, 20480, true),
        ],
        1,
    );
    assert!(
        !lane_prefill_progress(
            &warm_restored,
            next_prefill_report(&warm_restored).unwrap().0
        )
        .0
    );
    assert!(lane_prefill_progress(&in_prog, next_prefill_report(&in_prog).unwrap().0).0);

    first_seen.insert(3, 44);
    first_seen.insert(4, 44);
    let lanes_prog = vec![lanes[0].clone_for_select_test(&conn), warm_restored, {
        in_prog.slot = 2;
        in_prog
    }];
    let ctx_prog = PrefillSelectContext::continuous_with(&first_seen, 45);
    assert_eq!(
        select_best_native_prefill_lane(&lanes_prog, "prefill2048", ctx_prog),
        Some(2)
    );
    let (cands_prog, waits_prog) = serving.collect_dp_ep_prefill_candidates_with_waits(
        &lanes_prog,
        &BTreeSet::new(),
        true,
        Some((&mut first_seen, 45)),
    );
    let pos_prog = cands_prog
        .iter()
        .position(|c| c.native && c.graph == "prefill2048")
        .unwrap();
    assert_eq!(
        cands_prog[pos_prog].tokens,
        3900 - 2048,
        "offer tokens must match in-progress lane that execution runs"
    );
    assert_eq!(waits_prog[pos_prog], 35);
}

#[test]
fn production_prefill_epoch_step_and_wait_tracking_rescues_at_starve_threshold_and_clears_on_idle()
{
    use crate::rank_group::{DpEpStepKind, RankWorld};
    use std::sync::Arc;
    use std::time::Duration;

    let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
        .expect("four-rank world");
    world
        .install_parallelism(
            ember_core::ParallelismContract::dp_ep(
                4,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpExpertLayout::Interleaved,
                false,
            )
            .and_then(|c| c.with_ep_hetero_recv_tokens(8192))
            .expect("DP4-EP4 hetero contract"),
        )
        .expect("install DP4-EP4 hetero");

    let cfg = SimConfig {
        official_contract: true,
        ..Default::default()
    };
    let mut servings: Vec<_> = (0..4).map(|r| sim_serving(&cfg, r, &world)).collect();
    for s in &mut servings {
        s.begin_wave(1);
    }
    let (_peer, conn) = pair();
    let mut first_seen: Vec<FastU64Map<u64>> = vec![FastU64Map::default(); 4];
    let mut epoch_steps = [0u64; 4];
    let refused = BTreeSet::new();

    // Rank 0 carries a waiting EncoderOnly `prefill2048` lane from step 0
    // alongside continuously replenished fresh `terminal_prefill512`
    // FullMainOnly lanes on all 4 ranks (with active decode lanes).
    let enc_lane = mk_multi_chunk_lane(&conn, 9_000, 0, &[("prefill2048", 0, 2048, false)], 0);
    let mut rescued_at_step = None;

    for step in 0..36usize {
        let mut reports = Vec::with_capacity(4);
        for rank in 0..4 {
            let mut lanes = vec![mk_multi_chunk_lane(
                &conn,
                100 + (step as u64) * 4 + rank as u64,
                1,
                &[("terminal_prefill512", 0, 400, true)],
                0,
            )];
            if rank == 0 && rescued_at_step.is_none() {
                lanes.push(enc_lane.clone_for_select_test(&conn));
            }
            let mut report = DpEpRankStepReport::default();
            report.generation = 1;
            report.continuous = true;
            report.spec_lanes = 16;
            report.spec_graph = Some("packed-speculative16x8".into());
            report.spec_batch = 16;
            report.spec_width = 8;
            report.spec_packed = 128;
            report.spec_width_one_graph = Some("speculative16x1".into());
            report.zero_live_full_main_graph = Some("decode1".into());
            report.zero_live_encoder_graph = Some("prefill128".into());
            report.prefill_epoch_step = epoch_steps[rank];
            let _ = servings[rank].dp_ep_prefill_offers_or_clear(
                true,
                &lanes,
                &refused,
                &refused,
                true,
                8192,
                &mut first_seen[rank],
                epoch_steps[rank],
                &mut report,
            );
            if rank == 0 && step == DP_EP_PREFILL_STARVE_STEPS as usize {
                let enc_idx = report
                    .prefill_candidates
                    .iter()
                    .position(|c| c.native && c.graph == "prefill2048")
                    .expect("rank 0 still offers EncoderOnly prefill2048");
                assert_eq!(
                    report.prefill_candidate_waits[enc_idx],
                    DP_EP_PREFILL_STARVE_STEPS
                );
            }
            reports.push(report);
        }

        let decisions: Vec<_> = std::thread::scope(|scope| {
            let handles: Vec<_> = reports
                .into_iter()
                .enumerate()
                .map(|(rank, report)| {
                    let w = Arc::clone(&world);
                    scope.spawn(move || w.dp_ep_agree_step(rank, report).expect("agree").0)
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let d = &decisions[0];
        for epoch_step in &mut epoch_steps {
            Serving::advance_prefill_epoch_step(d, epoch_step);
        }
        assert_eq!(epoch_steps, [(step + 1) as u64; 4]);
        let ran_enc = matches!(d.kind, DpEpStepKind::Prefill if d.graph == "prefill2048")
            || matches!(
                d.kind,
                DpEpStepKind::HeteroMain if matches!(
                    d.per_rank_actions.first(),
                    Some(DpEpRankAction::Prefill(g)) if g == "prefill2048"
                )
            );
        if ran_enc && rescued_at_step.is_none() {
            rescued_at_step = Some(step);
        }
    }
    // Step 32 (`32 % 3 == 2`) is the fast slot; step 33 (`33 % 3 == 0`) is
    // the first rescue slot after reaching `DP_EP_PREFILL_STARVE_STEPS = 32`.
    assert_eq!(rescued_at_step, Some(33));
    assert!(!first_seen[0].is_empty());

    // When no prefill lanes remain (`has_prefill = false`), production
    // `dp_ep_prefill_offers_or_clear` clears `prefill_first_seen`.
    let mut idle_report = DpEpRankStepReport::default();
    let _ = servings[0].dp_ep_prefill_offers_or_clear(
        false,
        &[],
        &refused,
        &refused,
        true,
        8192,
        &mut first_seen[0],
        epoch_steps[0],
        &mut idle_report,
    );
    assert!(first_seen[0].is_empty());
}

trait SelectTestExt {
    fn clone_for_select_test(&self, conn: &std::net::TcpStream) -> Live;
}

impl SelectTestExt for Live {
    fn clone_for_select_test(&self, conn: &std::net::TcpStream) -> Live {
        let st = self.prefill.as_ref().expect("prefill state");
        let chunks: Vec<(&str, usize, usize, bool)> = st
            .reports
            .iter()
            .map(|r| (r.graph.as_str(), r.prompt_start, r.prompt_end, r.sample))
            .collect();
        mk_multi_chunk_lane(conn, self.lane_uid, self.slot, &chunks, st.next)
    }
}

#[test]
fn continuous_prefill_selection_prioritizes_active_pioneer_and_keeps_upcast_offer_launch_parity() {
    let world = dp4_world();
    let cfg = SimConfig {
        official_contract: true,
        ..Default::default()
    };
    let serving = sim_serving(&cfg, 0, &world);
    let (_peer, conn) = pair();

    // 1. Active shared-head pioneer (`remaining = 6144`) must outrank a shorter
    //    unstarved non-pioneer (`remaining = 2512`) so gated deferred siblings
    //    are not starved behind SRPT, while a starved non-pioneer (`wait >= 32`)
    //    still wins to preserve starvation freedom.
    let mut pioneer = mk_multi_chunk_lane(
        &conn,
        10,
        0,
        &[
            ("init1", 0, 0, false),
            ("prefill2048", 0, 2048, false),
            ("prefill2048", 2048, 4096, false),
            ("terminal_prefill2048", 4096, 6144, true),
        ],
        1,
    );
    pioneer.shared_head_pioneer = Some(crate::serve::SharedHeadKey {
        boundary: 4096,
        digest: 0x5a5a,
        arm: crate::prefix_cache::StateArm::Speculative,
        reasoning_expected: false,
    });
    let short_unshared = mk_multi_chunk_lane(
        &conn,
        11,
        1,
        &[
            ("init1", 0, 0, false),
            ("prefill2048", 0, 2000, false),
            ("terminal_prefill512", 2000, 2512, true),
        ],
        1,
    );
    let lanes = vec![pioneer, short_unshared];
    let mut first_seen: FastU64Map<u64> = [(10, 40), (11, 40)].into_iter().collect();
    let ctx_fresh = PrefillSelectContext::continuous_with(&first_seen, 45);
    assert_eq!(
        select_best_native_prefill_lane(&lanes, "prefill2048", ctx_fresh),
        Some(0),
        "active shared-head pioneer must outrank unstarved shorter prompt"
    );
    // Once short_unshared crosses DP_EP_PREFILL_STARVE_STEPS, starvation rescue wins.
    first_seen.insert(11, 5);
    let ctx_starved = PrefillSelectContext::continuous_with(&first_seen, 45);
    assert_eq!(
        select_best_native_prefill_lane(&lanes, "prefill2048", ctx_starved),
        Some(1),
        "starved non-pioneer must still beat unstarted pioneer"
    );

    // 2. Up-cast offer pricing and execution parity: two non-native `terminal_prefill*`
    //    lanes eligible to up-cast onto `terminal_prefill2048`:
    //    - lane 20: fresh 1000-tok `terminal_prefill1024` (more tokens!)
    //    - lane 21: shorter 220-tok `terminal_prefill256` (SRPT winner, and also
    //      in-progress or starved in continuous mode)
    //    In continuous mode, BOTH `collect_dp_ep_prefill_candidates_with_waits`
    //    and `select_best_upcast_prefill_lane` must select lane 21 (220 tokens),
    //    while closed waves (`!continuous`) keep max-tokens lane 20 (1000 tokens).
    let big_fresh =
        mk_multi_chunk_lane(&conn, 20, 0, &[("terminal_prefill1024", 0, 1000, true)], 0);
    let short_srpt = mk_multi_chunk_lane(&conn, 21, 1, &[("terminal_prefill256", 0, 220, true)], 0);
    let upcast_lanes = vec![big_fresh, short_srpt];
    let mut upcast_seen: FastU64Map<u64> = [(20, 10), (21, 10)].into_iter().collect();
    let upcast_ctx = PrefillSelectContext::continuous_with(&upcast_seen, 15);
    let selected_cont =
        serving.select_best_upcast_prefill_lane(&upcast_lanes, "terminal_prefill2048", upcast_ctx);
    assert_eq!(selected_cont, Some(1), "continuous upcast must follow SRPT");
    let (cands_cont, _) = serving.collect_dp_ep_prefill_candidates_with_waits(
        &upcast_lanes,
        &BTreeSet::new(),
        true,
        Some((&mut upcast_seen, 15)),
    );
    let upcast_offer = cands_cont
        .iter()
        .find(|c| !c.native && c.graph == "terminal_prefill2048")
        .expect("expected non-native upcast offer for terminal_prefill2048");
    assert_eq!(
        upcast_offer.tokens, 220,
        "continuous upcast offer tokens must match select_best_upcast_prefill_lane winner"
    );
    assert_eq!(
        serving.select_best_upcast_prefill_lane(
            &upcast_lanes,
            "terminal_prefill2048",
            PrefillSelectContext::closed(),
        ),
        Some(0),
        "closed-wave upcast must preserve largest-token selection"
    );
}

#[test]
fn packed_owner_native_skips_leading_non_collective_lane() {
    let world = dp4_world();
    let cfg = SimConfig {
        official_contract: true,
        ..Default::default()
    };
    let mut serving = sim_serving(&cfg, 0, &world);
    serving.begin_wave(1);
    serving.prefill_batch = PrefillBatch::Auto;
    serving.prefill_batches = c64_packed_graphs();
    let (_peer, conn) = pair();

    // Lane 0 sits on rank-local `init1` (non-collective), while lanes 1..2 are
    // packable collective `prefill128` lanes forming a packed trigger on a
    // homogeneous world (`hetero_cap == 0`).
    let lanes = vec![
        mk_multi_chunk_lane(&conn, 301, 0, &[("init1", 0, 0, false)], 0),
        mk_multi_chunk_lane(&conn, 302, 1, &[("prefill128", 0, 64, true)], 0),
        mk_multi_chunk_lane(&conn, 303, 2, &[("prefill128", 0, 80, true)], 0),
    ];
    let refused = BTreeSet::new();
    let mut first_seen = FastU64Map::default();
    let mut report = DpEpRankStepReport::default();
    let offers = serving.dp_ep_prefill_offers(
        &lanes,
        &refused,
        &refused,
        true,
        0,
        &mut first_seen,
        10,
        &mut report,
    );
    assert!(offers.trigger.is_some());
    assert_eq!(
        report.packed_owner_native,
        Some(("prefill128".to_string(), 64)),
        "leading non-collective init1 lane must not drop packed_owner_native to None"
    );
}

#[test]
fn prearm_hetero_phase2_engram_follows_upcast_selection_and_honors_refused_graphs() {
    let world = dp4_world();
    let cfg = SimConfig {
        official_contract: true,
        ..Default::default()
    };
    let mut serving = sim_serving(&cfg, 0, &world);
    serving.engram_mode = crate::engram_delivery::EngramMode::Full;
    serving.engram_delivery = Some(crate::engram_delivery::MailboxDelivery::empty_for_test());
    assert!(serving.engram_full());
    let (_peer, conn) = pair();

    // Only smaller packable `terminal_prefill*` lanes exist; none natively
    // matches `terminal_prefill2048`, so Phase-2 prearm must fall back to
    // `select_best_upcast_prefill_lane` and honor `refused_upcast`.
    let mut lanes = vec![
        mk_multi_chunk_lane(&conn, 20, 0, &[("terminal_prefill1024", 0, 1000, true)], 0),
        mk_multi_chunk_lane(&conn, 21, 1, &[("terminal_prefill256", 0, 220, true)], 0),
    ];
    let first_seen: FastU64Map<u64> = [(20, 10), (21, 10)].into_iter().collect();
    let ctx_cont = PrefillSelectContext::continuous_with(&first_seen, 15);
    let offers = PackedPrefillOffers::default();
    let mut refused = BTreeSet::new();
    let action = DpEpRankAction::Prefill("terminal_prefill2048".to_string());

    let armed_cont = capture_phase2_prearms(|| {
        serving.prearm_hetero_phase2_engram(&action, &mut lanes, &offers, &refused, ctx_cont);
    });
    assert_eq!(
        armed_cont,
        vec![(21, "terminal_prefill256".to_string(), 0, 220)],
        "continuous production prearm_hetero_phase2_engram must arm SRPT up-cast winner (220 tok)"
    );

    let armed_closed = capture_phase2_prearms(|| {
        serving.prearm_hetero_phase2_engram(
            &action,
            &mut lanes,
            &offers,
            &refused,
            PrefillSelectContext::closed(),
        );
    });
    assert_eq!(
        armed_closed,
        vec![(20, "terminal_prefill1024".to_string(), 0, 1000)],
        "closed production prearm_hetero_phase2_engram must arm largest-token up-cast winner (1000 tok)"
    );

    // Once the target graph is refused for up-cast, Phase-2 execution runs
    // zero-live so production prearm must NOT arm any lane.
    refused.insert("terminal_prefill2048".to_string());
    let armed_refused = capture_phase2_prearms(|| {
        serving.prearm_hetero_phase2_engram(&action, &mut lanes, &offers, &refused, ctx_cont);
    });
    assert!(
        armed_refused.is_empty(),
        "refused up-cast graph must suppress production Phase-2 Engram prearm"
    );
    refused.clear();

    // PackedPrefill action built from real `dp_ep_prefill_offers` arms every lane
    // in the offered packed cohort through the production wrapper.
    let mut packed_serving = sim_serving(&cfg, 0, &world);
    packed_serving.begin_wave(1);
    packed_serving.prefill_batch = PrefillBatch::Auto;
    packed_serving.prefill_batches = c64_packed_graphs();
    packed_serving.engram_mode = crate::engram_delivery::EngramMode::Full;
    packed_serving.engram_delivery =
        Some(crate::engram_delivery::MailboxDelivery::empty_for_test());
    let mut packed_lanes = vec![
        mk_multi_chunk_lane(&conn, 30, 0, &[("prefill128", 0, 80, true)], 0),
        mk_multi_chunk_lane(&conn, 31, 1, &[("prefill128", 0, 64, true)], 0),
    ];
    let mut packed_seen: FastU64Map<u64> = [(30, 10), (31, 10)].into_iter().collect();
    let mut packed_report = DpEpRankStepReport::default();
    let packed_offers = packed_serving.dp_ep_prefill_offers(
        &packed_lanes,
        &refused,
        &refused,
        true,
        8192,
        &mut packed_seen,
        15,
        &mut packed_report,
    );
    let packed_graph = packed_report
        .packed_prefill
        .as_ref()
        .expect("2 packable lanes produce a packed trigger")
        .graph
        .clone();
    let packed_action = DpEpRankAction::PackedPrefill(packed_graph.clone());
    let armed_packed = capture_phase2_prearms(|| {
        packed_serving.prearm_hetero_phase2_engram(
            &packed_action,
            &mut packed_lanes,
            &packed_offers,
            &refused,
            PrefillSelectContext::continuous_with(&packed_seen, 15),
        );
    });
    assert_eq!(
        armed_packed,
        vec![
            (30, packed_graph.clone(), 0, 80),
            (31, packed_graph.clone(), 0, 64),
        ],
        "PackedPrefill production prearm must arm ONE cohort gather targeting packed_graph in lane order"
    );

    // When every lane in the cohort already holds an exact matching admission
    // `PrearmedEngram::Gathered`, Phase-2 prearm must skip redundant cohort
    // gathering so Phase 2 stitches the existing per-lane buffers with 0 work.
    for lane in &mut packed_lanes {
        let ids = lane.ids.clone();
        let (rep_graph, rep_seq, rep_start, rep_end) = {
            let rep = &lane.prefill.as_ref().unwrap().reports[0];
            (
                rep.graph.clone(),
                rep.sequence,
                rep.prompt_start,
                rep.prompt_end,
            )
        };
        lane.prefill.as_mut().unwrap().prearmed = Some(crate::serve::PrearmedEngram::Gathered {
            graph: rep_graph,
            sequence: rep_seq,
            pending: crate::engram_delivery::PendingPrefetch::for_window_test(
                128,
                rep_end - rep_start,
                &ids,
                rep_start,
                rep_end,
            ),
        });
    }
    let armed_all_gathered = capture_phase2_prearms(|| {
        packed_serving.prearm_hetero_phase2_engram(
            &packed_action,
            &mut packed_lanes,
            &packed_offers,
            &refused,
            PrefillSelectContext::continuous_with(&packed_seen, 15),
        );
    });
    assert!(
        armed_all_gathered.is_empty(),
        "complete per-lane admission gathers must bypass redundant cohort prearm"
    );

    // When only ONE of the two lanes holds an admission gather (partial coverage,
    // where all-or-nothing stitching cannot succeed), Phase-2 prearm must arm
    // the single-slot cohort gather for `packed_graph`.
    packed_lanes[1].prefill.as_mut().unwrap().prearmed = None;
    let armed_partial = capture_phase2_prearms(|| {
        packed_serving.prearm_hetero_phase2_engram(
            &packed_action,
            &mut packed_lanes,
            &packed_offers,
            &refused,
            PrefillSelectContext::continuous_with(&packed_seen, 15),
        );
    });
    assert_eq!(
        armed_partial,
        vec![(30, packed_graph.clone(), 0, 80), (31, packed_graph, 0, 64),],
        "partial per-lane gathers must fall through to single-slot cohort prearm"
    );

    // Disabling `engram_full()` suppresses production prearming unconditionally.
    serving.engram_mode = crate::engram_delivery::EngramMode::Skip;
    let armed_skip = capture_phase2_prearms(|| {
        serving.prearm_hetero_phase2_engram(&action, &mut lanes, &offers, &refused, ctx_cont);
    });
    assert!(armed_skip.is_empty());
}

#[test]
fn end_to_end_continuous_upcast_offer_election_and_rung_launch_stay_in_parity() {
    use std::sync::Arc;
    use std::time::Duration;

    let world = dp4_world();
    let cfg = SimConfig {
        official_contract: true,
        ..Default::default()
    };

    // Ranks 0..2 carry native `terminal_prefill2048` (2000 tok each);
    // Rank 3 carries ONLY two smaller packable lanes eligible to up-cast
    // onto `terminal_prefill2048` (`lane_uid=40`: 1000 tok, `lane_uid=41`: 220 tok).
    // Offer pricing -> `elect_dp_ep_prefill` (`elect_fleet_single`) ->
    // `dp_ep_run_active_prefill_rung` must agree end-to-end on 220 tokens
    // (lane 41) for Rank 3, and refusing the graph must run zero-live.
    std::thread::scope(|scope| {
        for rank in 0..4 {
            let world = Arc::clone(&world);
            let cfg = cfg.clone();
            scope.spawn(move || {
                let mut serving = sim_serving(&cfg, rank, &world);
                serving.begin_wave(1);
                let (_peer, conn) = pair();
                let mut lanes = if rank < 3 {
                    vec![
                        mk_multi_chunk_lane(
                            &conn,
                            10 + rank as u64,
                            rank as i64,
                            &[("terminal_prefill2048", 0, 2000, true)],
                            0,
                        ),
                        mk_multi_chunk_lane(
                            &conn,
                            20 + rank as u64,
                            4 + rank as i64,
                            &[("terminal_prefill2048", 0, 2000, true)],
                            0,
                        ),
                    ]
                } else {
                    vec![
                        mk_multi_chunk_lane(
                            &conn,
                            40,
                            0,
                            &[("terminal_prefill1024", 0, 1000, true)],
                            0,
                        ),
                        mk_multi_chunk_lane(
                            &conn,
                            41,
                            1,
                            &[("terminal_prefill256", 0, 220, true)],
                            0,
                        ),
                    ]
                };
                for lane in &mut lanes {
                    lane.streaming = false;
                }
                let hooks = crate::serve::sim4::Hooks {
                    world: Arc::clone(&world),
                    rank,
                    ordinal: 0,
                    launches: Default::default(),
                    prefill_delay: Duration::ZERO,
                    decode_delay: Arc::new(|_| Duration::ZERO),
                    refuse_next_state: Default::default(),
                    perturbation: None,
                    perturb_calls: Default::default(),
                    perturb_fired: Default::default(),
                };
                crate::serve::sim4::with_hooks(hooks, || {
                    let mut refused = BTreeSet::new();
                    let mut first_seen: FastU64Map<u64> =
                        [(40, 10), (41, 10)].into_iter().collect();
                    let mut report = DpEpRankStepReport::default();
                    let _offers = serving.dp_ep_prefill_offers(
                        &lanes,
                        &refused,
                        &refused,
                        true,
                        0,
                        &mut first_seen,
                        15,
                        &mut report,
                    );
                    report.continuous = true;
                    report.generation = 1;
                    let (decision, plan) = world.dp_ep_agree_step(rank, report).unwrap();
                    assert_eq!(decision.graph, "terminal_prefill2048");
                    assert_eq!(
                        decision.local_live_tokens,
                        vec![2000, 2000, 2000, 220],
                        "elected plan tokens for up-cast Rank 3 must match SRPT lane 41 (220)"
                    );
                    assert!(!plan.unwrap().is_idle_participant);
                    serving.launch_fingerprint = Some(decision.fingerprint);
                    serving
                        .dp_ep_run_active_prefill_rung(
                            &mut lanes,
                            &decision.graph,
                            &mut refused,
                            PrefillSelectContext::continuous_with(&first_seen, 15),
                        )
                        .unwrap();
                    if rank == 3 {
                        assert!(
                            lanes[1].prefill.is_none(),
                            "up-cast launch must have completed SRPT lane 41 (220 tok)"
                        );
                        assert!(
                            lanes[0].prefill.is_some(),
                            "1000-tok lane 40 must remain pending after SRPT up-cast"
                        );
                        // Step 2: refuse up-cast onto `terminal_prefill2048`; offer
                        // pricing and rung launch must both drop Rank 3 to zero-live.
                        refused.insert("terminal_prefill2048".to_string());
                    }
                    let mut report2 = DpEpRankStepReport::default();
                    let _offers2 = serving.dp_ep_prefill_offers(
                        &lanes,
                        &refused,
                        &refused,
                        true,
                        0,
                        &mut first_seen,
                        16,
                        &mut report2,
                    );
                    report2.continuous = true;
                    report2.generation = 1;
                    let (decision2, plan2) = world.dp_ep_agree_step(rank, report2).unwrap();
                    assert_eq!(decision2.graph, "terminal_prefill2048");
                    assert_eq!(decision2.local_live_tokens, vec![2000, 2000, 2000, 0]);
                    serving.launch_fingerprint = Some(decision2.fingerprint);
                    if rank == 3 {
                        assert!(plan2.unwrap().is_idle_participant);
                    }
                    serving
                        .dp_ep_run_active_prefill_rung(
                            &mut lanes,
                            &decision2.graph,
                            &mut refused,
                            PrefillSelectContext::continuous_with(&first_seen, 16),
                        )
                        .unwrap();
                    if rank == 3 {
                        assert!(
                            lanes[0].prefill.is_some(),
                            "refused up-cast graph must run zero-live and leave lane 40 pending"
                        );
                    }
                });
            });
        }
    });
}

#[test]
fn prefill_select_o_n_prune_cache_and_early_out_match_legacy_reference_oracle() {
    // Verbatim pre-change reference implementations for bit-exact parity.
    fn legacy_lane_prefill_progress(
        lane: &Live,
        next_report: &crate::contract_stage::Report,
    ) -> (bool, usize) {
        let (reports, next) = if let Some(state) = lane.mtp_prefill.as_ref() {
            (state.reports.as_slice(), state.next)
        } else if let Some(state) = lane.prefill.as_ref() {
            (state.reports.as_slice(), state.next)
        } else {
            return (
                false,
                next_report
                    .prompt_end
                    .saturating_sub(next_report.prompt_start),
            );
        };
        let clamped_next = next.min(reports.len());
        let in_progress = clamped_next > 0
            && reports[..clamped_next]
                .iter()
                .any(|r| is_ep_collective_graph(&r.graph));
        let remaining: usize = reports[clamped_next..]
            .iter()
            .filter(|r| is_ep_collective_graph(&r.graph))
            .map(|r| r.prompt_end.saturating_sub(r.prompt_start))
            .sum();
        let remaining_tokens = if remaining > 0 {
            remaining
        } else {
            next_report
                .prompt_end
                .saturating_sub(next_report.prompt_start)
        };
        (in_progress, remaining_tokens)
    }

    fn legacy_select_best_native(
        lives: &[Live],
        graph: &str,
        ctx: PrefillSelectContext<'_>,
    ) -> Option<usize> {
        let mut best: Option<(NativeLaneRank, usize)> = None;
        for (idx, lane) in lives.iter().enumerate() {
            if lane.done {
                continue;
            }
            let Some((report, _)) = next_prefill_report(lane) else {
                continue;
            };
            if report.graph != graph {
                continue;
            }
            let (in_progress, remaining_tokens) = if ctx.continuous {
                legacy_lane_prefill_progress(lane, report)
            } else {
                (false, 0)
            };
            let is_pioneer = ctx.continuous && lane.active_shared_head_pioneer().is_some();
            let lane_wait = if ctx.continuous {
                ctx.lane_wait(lane.lane_uid)
            } else {
                0
            };
            let rank = native_prefill_lane_rank(
                in_progress,
                lane_wait,
                is_pioneer,
                remaining_tokens,
                lane.lane_uid,
                idx,
                ctx.continuous,
            );
            if best.is_none_or(|(cur, _)| rank > cur) {
                best = Some((rank, idx));
            }
        }
        best.map(|(_, idx)| idx)
    }

    fn legacy_collect_with_waits(
        serving: &Serving,
        lives: &[Live],
        refused_upcast: &BTreeSet<String>,
        continuous: bool,
        mut wait_tracker: Option<(&mut FastU64Map<u64>, u64)>,
    ) -> (Vec<DpEpPrefillCandidate>, Vec<u32>) {
        let mut out: Vec<DpEpPrefillCandidate> = Vec::new();
        let mut waits: Vec<u32> = Vec::new();
        let mut best_ranks: Vec<Option<NativeLaneRank>> = Vec::new();
        let mut expanded_max: Vec<usize> = Vec::new();
        let mut expanded_best_rank: Vec<Option<NativeLaneRank>> = Vec::new();
        let graph_index = serving.dp_ep_graph_index();
        for (idx, lane) in lives.iter().enumerate() {
            if lane.done {
                continue;
            }
            let Some((report, _)) = next_prefill_report(lane) else {
                continue;
            };
            let graph = report.graph.as_str();
            let meta = graph_index.resolve(graph);
            if !meta.is_collective {
                continue;
            }
            let lane_wait = if let Some((first_seen, epoch_step)) = wait_tracker.as_mut() {
                let seen = *first_seen.entry(lane.lane_uid).or_insert(*epoch_step);
                u32::try_from(epoch_step.saturating_sub(seen)).unwrap_or(u32::MAX)
            } else {
                0
            };
            let tokens = report.prompt_end.saturating_sub(report.prompt_start);
            let complete = meta.is_complete_prefill;
            let (in_progress, remaining_tokens) = if continuous {
                legacy_lane_prefill_progress(lane, report)
            } else {
                (false, 0)
            };
            let is_pioneer = continuous && lane.active_shared_head_pioneer().is_some();
            let rank = native_prefill_lane_rank(
                in_progress,
                lane_wait,
                is_pioneer,
                remaining_tokens,
                lane.lane_uid,
                idx,
                continuous,
            );
            let native_pos = if let Some(pos) = out.iter().position(|c| c.graph == graph) {
                if !out[pos].native {
                    out[pos].native = true;
                    out[pos].tokens = tokens;
                    waits[pos] = lane_wait;
                    best_ranks[pos] = Some(rank);
                } else {
                    waits[pos] = waits[pos].max(lane_wait);
                    if best_ranks[pos].is_none_or(|cur| rank > cur) {
                        out[pos].tokens = tokens;
                        best_ranks[pos] = Some(rank);
                    }
                }
                pos
            } else {
                out.push(DpEpPrefillCandidate {
                    graph: graph.to_owned(),
                    tokens,
                    capacity: meta.capacity,
                    native: true,
                    complete,
                });
                waits.push(lane_wait);
                best_ranks.push(Some(rank));
                expanded_max.push(0);
                expanded_best_rank.push(None);
                out.len() - 1
            };
            if tokens > 0
                && meta.is_prefill_kind
                && packed_prefill::lane_report_packable_fields(lane, report)
            {
                let already_covered = if continuous {
                    tokens <= meta.capacity
                        && expanded_best_rank[native_pos].is_some_and(|cur| cur >= rank)
                } else {
                    tokens <= meta.capacity && expanded_max[native_pos] >= tokens
                };
                if !already_covered {
                    graph_index.for_each_wide_upcast_target_meta(
                        graph,
                        meta.capacity,
                        meta.no_mtp,
                        meta.is_packed_or_piped,
                        tokens,
                        complete,
                        refused_upcast,
                        |target_graph, target_cap| {
                            if let Some(pos) = out.iter().position(|c| c.graph == target_graph) {
                                if !out[pos].native {
                                    if continuous {
                                        if best_ranks[pos].is_none_or(|cur| rank > cur) {
                                            out[pos].tokens = tokens;
                                            best_ranks[pos] = Some(rank);
                                        }
                                    } else {
                                        out[pos].tokens = out[pos].tokens.max(tokens);
                                    }
                                }
                            } else {
                                out.push(DpEpPrefillCandidate {
                                    graph: target_graph.to_owned(),
                                    tokens,
                                    capacity: target_cap,
                                    native: false,
                                    complete,
                                });
                                waits.push(0);
                                best_ranks.push(continuous.then_some(rank));
                                expanded_max.push(0);
                                expanded_best_rank.push(None);
                            }
                        },
                    );
                    if tokens <= meta.capacity {
                        expanded_max[native_pos] = expanded_max[native_pos].max(tokens);
                        if continuous && expanded_best_rank[native_pos].is_none_or(|cur| rank > cur)
                        {
                            expanded_best_rank[native_pos] = Some(rank);
                        }
                    }
                }
            }
        }
        (out, waits)
    }

    fn legacy_select_best_upcast(
        serving: &Serving,
        lives: &[Live],
        graph: &str,
        ctx: PrefillSelectContext<'_>,
    ) -> Option<usize> {
        let graph_index = serving.dp_ep_graph_index();
        let target_meta = graph_index.resolve(graph);
        let target_cap = target_meta.capacity;
        let target_complete = target_meta.is_complete_prefill;
        let target_no_mtp = target_meta.no_mtp;
        let mut best_continuous: Option<(NativeLaneRank, usize)> = None;
        let mut best_closed: Option<(usize, Reverse<usize>, usize)> = None;
        for (idx, lane) in lives.iter().enumerate() {
            if lane.done {
                continue;
            }
            let Some((report, _)) = next_prefill_report(lane) else {
                continue;
            };
            if !packed_prefill::lane_report_packable_fields(lane, report) {
                continue;
            }
            let meta = graph_index.resolve(&report.graph);
            if !meta.is_collective
                || !meta.is_prefill_kind
                || meta.is_packed_or_piped
                || meta.no_mtp != target_no_mtp
                || meta.is_complete_prefill != target_complete
            {
                continue;
            }
            let tokens = report.prompt_end.saturating_sub(report.prompt_start);
            if tokens == 0 || target_cap <= meta.capacity || target_cap < tokens {
                continue;
            }
            if ctx.continuous {
                let (in_progress, remaining_tokens) = legacy_lane_prefill_progress(lane, report);
                let is_pioneer = lane.active_shared_head_pioneer().is_some();
                let lane_wait = ctx.lane_wait(lane.lane_uid);
                let rank = native_prefill_lane_rank(
                    in_progress,
                    lane_wait,
                    is_pioneer,
                    remaining_tokens,
                    lane.lane_uid,
                    idx,
                    true,
                );
                if best_continuous.is_none_or(|(cur, _)| rank > cur) {
                    best_continuous = Some((rank, idx));
                }
            } else {
                let cand = (tokens, Reverse(idx), idx);
                if best_closed.is_none_or(|cur| cand > cur) {
                    best_closed = Some(cand);
                }
            }
        }
        if ctx.continuous {
            best_continuous.map(|(_, idx)| idx)
        } else {
            best_closed.map(|(_, _, idx)| idx)
        }
    }

    let world = dp4_world();
    let cfg = SimConfig {
        official_contract: true,
        ..Default::default()
    };
    let mut serving = sim_serving(&cfg, 0, &world);
    serving.begin_wave(1);
    let (_peer, conn) = pair();

    // Cover >4 distinct graphs (MRU cache eviction), non-collective init/restore,
    // multi-chunk in-progress, starved, pioneers, non-packable lanes, and done lanes.
    let graphs = [
        "init1",
        "restore1",
        "prefill128",
        "prefill256",
        "prefill1024",
        "prefill2048",
        "terminal_prefill256",
        "terminal_prefill1024",
        "terminal_prefill2048",
    ];
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    for trial in 0..12usize {
        let n = 24 + (trial % 4) * 16; // 24..72 lanes, well under FD limit
        let mut lanes = Vec::with_capacity(n);
        let mut first_seen_base = FastU64Map::default();
        let epoch_step = 100u64;
        for i in 0..n {
            let uid = 1_000 + (trial as u64) * 500 + (i as u64);
            let g = graphs[(next_u64() as usize) % graphs.len()];
            let chunks_cnt = 1 + (next_u64() as usize % 5);
            let mut chunks: Vec<(&str, usize, usize, bool)> = Vec::with_capacity(chunks_cnt);
            let mut cursor = 0usize;
            for c in 0..chunks_cnt {
                let cg = if c == 0 && (next_u64() % 5 == 0) {
                    "restore1"
                } else if c + 1 == chunks_cnt {
                    g
                } else {
                    "prefill1024"
                };
                let step_toks = if cg == "restore1" || cg == "init1" {
                    0
                } else {
                    16 + (next_u64() as usize % 200)
                };
                chunks.push((cg, cursor, cursor + step_toks, c + 1 == chunks_cnt));
                cursor += step_toks;
            }
            let next_idx = (next_u64() as usize) % chunks_cnt;
            let mut lane = mk_multi_chunk_lane(&conn, uid, i as i64, &chunks, next_idx);
            if next_u64().is_multiple_of(9) {
                lane.done = true;
            }
            if next_u64().is_multiple_of(7) {
                lane.had_images = true;
            }
            if next_u64().is_multiple_of(6) {
                lane.shared_head_pioneer = Some(crate::serve::lanes::SharedHeadKey {
                    boundary: 64,
                    digest: uid,
                    arm: crate::serve::StateArm::Speculative,
                    reasoning_expected: false,
                });
            }
            if next_u64() % 4 != 0 {
                let age = next_u64() % (u64::from(DP_EP_PREFILL_STARVE_STEPS) * 2 + 5);
                first_seen_base.insert(uid, epoch_step.saturating_sub(age));
            }
            lanes.push(lane);
        }
        // Add >64 stale UIDs to trigger prune_prefill_first_seen every trial.
        for s in 0..96u64 {
            first_seen_base.insert(900_000 + s, 10 + s);
        }

        // 1. Differential parity of prune_prefill_first_seen.
        let mut pruned_fast = first_seen_base.clone();
        let mut pruned_ref = first_seen_base.clone();
        prune_prefill_first_seen(&lanes, &mut pruned_fast);
        if pruned_ref.len() > lanes.len().saturating_add(64) {
            pruned_ref.retain(|uid, _| {
                lanes
                    .iter()
                    .any(|l| !l.done && l.lane_uid == *uid && next_prefill_report(l).is_some())
            });
        }
        assert_eq!(pruned_fast, pruned_ref, "trial={trial} prune mismatch");

        let mut refused = BTreeSet::new();
        if trial % 3 == 0 {
            refused.insert("terminal_prefill2048".to_string());
        }

        // 2. Differential parity of collect_dp_ep_prefill_candidates_with_waits,
        //    select_best_native_prefill_lane, and select_best_upcast_prefill_lane.
        for continuous in [false, true] {
            let mut seen_fast = pruned_fast.clone();
            let mut seen_ref = pruned_ref.clone();
            let got = serving.collect_dp_ep_prefill_candidates_with_waits(
                &lanes,
                &refused,
                continuous,
                Some((&mut seen_fast, epoch_step)),
            );
            let want = legacy_collect_with_waits(
                &serving,
                &lanes,
                &refused,
                continuous,
                Some((&mut seen_ref, epoch_step)),
            );
            assert_eq!(got, want, "trial={trial} continuous={continuous} collect");
            assert_eq!(
                seen_fast, seen_ref,
                "trial={trial} continuous={continuous} first_seen"
            );

            let ctx = if continuous {
                PrefillSelectContext::continuous_with(&seen_fast, epoch_step)
            } else {
                PrefillSelectContext::closed()
            };
            for &g in &graphs {
                assert_eq!(
                    select_best_native_prefill_lane(&lanes, g, ctx),
                    legacy_select_best_native(&lanes, g, ctx),
                    "trial={trial} continuous={continuous} native graph={g}"
                );
                assert_eq!(
                    serving.select_best_upcast_prefill_lane(&lanes, g, ctx),
                    legacy_select_best_upcast(&serving, &lanes, g, ctx),
                    "trial={trial} continuous={continuous} upcast graph={g}"
                );
            }
        }
    }
}

#[test]
#[ignore = "CPU release microbenchmark for prefill_select C256..C2048 (64..512 lanes/rank) scaling"]
fn bench_prefill_select_high_concurrency_scaling() {
    use std::hint::black_box;
    use std::time::Instant;

    let world = dp4_world();
    let cfg = SimConfig {
        official_contract: true,
        ..Default::default()
    };
    let mut serving = sim_serving(&cfg, 0, &world);
    serving.begin_wave(1);
    let (_peer, conn) = pair();
    let refused = BTreeSet::new();

    // DP4-EP4 per-rank lane counts: 64 (C256), 256 (C1024), 512 (C2048).
    for &(label, n_lanes, stale_uids, iters) in &[
        ("C256_R64", 64usize, 128usize, 2_000usize),
        ("C1024_R256", 256usize, 512usize, 600usize),
        ("C2048_R512", 512usize, 1_024usize, 300usize),
    ] {
        let mut lanes = Vec::with_capacity(n_lanes);
        let mut seed_seen = FastU64Map::with_capacity_and_hasher(
            n_lanes + stale_uids,
            BuildHasherDefault::default(),
        );
        let graphs = ["prefill1024", "terminal_prefill2048", "terminal_prefill256"];
        let multi_chunks: Vec<(&str, usize, usize, bool)> = (0..12)
            .map(|c| {
                let g = if c == 11 {
                    "terminal_prefill1024"
                } else {
                    "prefill1024"
                };
                (g, c * 1024, (c + 1) * 1024, c == 11)
            })
            .collect();
        for i in 0..n_lanes {
            let uid = 10_000 + i as u64;
            let lane = if i == 0 {
                // Lane 0 is an already-in-progress multi-chunk prompt.
                mk_multi_chunk_lane(&conn, uid, i as i64, &multi_chunks, 2)
            } else {
                let g = graphs[i % graphs.len()];
                if g == "prefill1024" {
                    mk_multi_chunk_lane(&conn, uid, i as i64, &multi_chunks, 0)
                } else {
                    let toks = 128 + (i % 128);
                    mk_multi_chunk_lane(&conn, uid, i as i64, &[(g, 0, toks, true)], 0)
                }
            };
            seed_seen.insert(uid, 100 - (i as u64 % 5));
            lanes.push(lane);
        }
        for s in 0..stale_uids {
            seed_seen.insert(900_000 + s as u64, 1);
        }

        // 1. Prune benchmark (simulating steady-state retired UID eviction).
        let mut prune_chk = 0u64;
        let t_prune = Instant::now();
        for _ in 0..iters {
            let mut m = seed_seen.clone();
            if m.len() > lanes.len().saturating_add(64) {
                let mut rep = DpEpRankStepReport::default();
                let _ = serving.dp_ep_prefill_offers(
                    black_box(&lanes),
                    &refused,
                    &refused,
                    true,
                    0,
                    &mut m,
                    105,
                    &mut rep,
                );
                prune_chk = prune_chk
                    .wrapping_add(m.len() as u64)
                    .wrapping_add(rep.prefill_candidates.len() as u64);
            }
        }
        let offers_prune_us = t_prune.elapsed().as_secs_f64() * 1e6 / iters as f64;

        // 2. Steady-state offer collection (no stale UIDs) + native/upcast selection.
        let mut steady_seen: FastU64Map<u64> = (0..n_lanes)
            .map(|i| (10_000 + i as u64, 100 - (i as u64 % 5)))
            .collect();
        let mut collect_chk = 0u64;
        let t_collect = Instant::now();
        for _ in 0..iters {
            let (cands, waits) = serving.collect_dp_ep_prefill_candidates_with_waits(
                black_box(&lanes),
                &refused,
                true,
                Some((&mut steady_seen, 105)),
            );
            let ctx = PrefillSelectContext::continuous_with(&steady_seen, 105);
            let nat = select_best_native_prefill_lane(black_box(&lanes), "prefill1024", ctx);
            let up = serving.select_best_upcast_prefill_lane(
                black_box(&lanes),
                "terminal_prefill2048",
                ctx,
            );
            collect_chk = collect_chk
                .wrapping_add(cands.iter().map(|c| c.tokens as u64).sum::<u64>())
                .wrapping_add(waits.iter().map(|&w| u64::from(w)).sum::<u64>())
                .wrapping_add(nat.unwrap_or(999) as u64)
                .wrapping_add(up.unwrap_or(999) as u64);
        }
        let collect_select_us = t_collect.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!(
            "BENCH_PREFILL_SELECT_{label} offers_prune_us={offers_prune_us:.2} collect_select_us={collect_select_us:.2} chk=({prune_chk},{collect_chk})"
        );
    }
}

#[test]
fn prune_prefill_first_seen_bounds_tls_scratch_after_spike() {
    reset_active_prefill_uids_scratch();
    // Simulate a transient high-capacity spike on `ACTIVE_PREFILL_UIDS`.
    let cap_before = ACTIVE_PREFILL_UIDS.with(|cell| {
        let mut set = cell.borrow_mut();
        set.reserve(16_384);
        let cap = set.capacity();
        assert!(cap > ACTIVE_PREFILL_UIDS_RETAIN_CAP * 2);
        cap
    });
    let (_peer, conn) = crate::serve::tests::pair();
    let lane = mk_multi_chunk_lane(&conn, 42, 0, &[("prefill1024", 0, 128, false)], 0);
    let lives = [lane];
    let mut first_seen: FastU64Map<u64> = (0..100u64).map(|uid| (uid, 1)).collect();
    prune_prefill_first_seen(&lives, &mut first_seen);
    assert_eq!(first_seen.len(), 1);
    assert!(first_seen.contains_key(&42));
    ACTIVE_PREFILL_UIDS.with(|cell| {
        let set = cell.borrow();
        let cap_after = set.capacity();
        // HashBrown rounds `shrink_to(cap)` up to the next power-of-two table capacity
        // (at most `2 * ACTIVE_PREFILL_UIDS_RETAIN_CAP`), strictly below the 16k+ spike.
        assert!(
            cap_after > 0
                && cap_after < cap_before
                && cap_after <= ACTIVE_PREFILL_UIDS_RETAIN_CAP * 2,
            "ACTIVE_PREFILL_UIDS capacity did not shrink after spike: before={cap_before}, after={cap_after}"
        );
    });
    reset_active_prefill_uids_scratch();
}

#[test]
fn coexec_terminal_prefill_prices_and_selects_only_whole_sampling_windows() {
    let world = dp4_world();
    let mut serving = sim_serving(
        &SimConfig {
            official_contract: true,
            ..Default::default()
        },
        0,
        &world,
    );
    serving.begin_wave(1);
    let (_peer, conn) = pair();
    let lanes = [
        mk_multi_chunk_lane(&conn, 1, 0, &[("terminal_prefill512", 0, 300, false)], 0),
        mk_multi_chunk_lane(&conn, 2, 1, &[("terminal_prefill512", 64, 464, true)], 0),
        mk_multi_chunk_lane(&conn, 3, 2, &[("terminal_prefill256", 0, 129, true)], 0),
        mk_multi_chunk_lane(&conn, 4, 3, &[("terminal_prefill256", 0, 128, true)], 0),
    ];
    let offers = |s: &Serving, cap, refused: &BTreeSet<String>| {
        s.collect_dp_ep_wave_prefill_offers_fused(
            &lanes, refused, true, false, cap, 0, false, false, 0, None,
        )
    };
    let none = BTreeSet::new();
    assert!(offers(&serving, 1024, &none).coexec.is_empty());
    for name in [
        "coexec_terminal_prefill1024",
        "coexec_terminal_prefill256-no-mtp",
        "coexec_terminal_prefill512",
        "coexec_terminal_prefill256",
    ] {
        serving
            .contracts
            .model
            .graphs
            .push(ember_core::GraphContract {
                name: name.to_owned(),
                kind: crate::contract_stage::kind::TERMINAL_PREFILL,
                inputs: Vec::new(),
                draft_cursor_lag: None,
                pending_token: None,
                state_rows_per_request: 1,
            });
    }
    let result = offers(&serving, 512, &none);
    assert_eq!(result.coexec_kv_contexts, [464, 129]);
    for (candidate, (idx, tokens, cap)) in result.coexec.iter().zip([(1, 400, 512), (2, 129, 256)])
    {
        assert_eq!(candidate.graph, format!("coexec_terminal_prefill{cap}"));
        assert_eq!((candidate.tokens, candidate.capacity), (tokens, cap));
        assert!(candidate.complete);
        assert_eq!(
            serving.select_active_prefill_lane(
                &lanes,
                &candidate.graph,
                &none,
                PrefillSelectContext::closed(),
            ),
            Some((idx, true))
        );
    }
    let refused = BTreeSet::from(["coexec_terminal_prefill512".to_owned()]);
    assert_eq!(offers(&serving, 512, &refused).coexec.len(), 1);
    assert_eq!(
        offers(&serving, 1024, &refused).coexec[0].graph,
        "coexec_terminal_prefill1024"
    );
    assert!(offers(&serving, 0, &none).coexec.is_empty());
}

#[test]
fn dp_ep_coexec_prefill_offer_and_execution_keep_exact_bucket_and_rank_parity() {
    let world = dp4_world();
    let cfg = SimConfig {
        official_contract: true,
        ..Default::default()
    };
    let mut serving = sim_serving(&cfg, 0, &world);
    serving.begin_wave(1);
    for name in [
        "coexec_prefill512",
        "coexec_prefill1024",
        "coexec_prefill2048",
    ] {
        serving
            .contracts
            .model
            .graphs
            .push(ember_core::GraphContract {
                name: name.to_string(),
                kind: crate::contract_stage::kind::PREFILL,
                inputs: Vec::new(),
                draft_cursor_lag: None,
                pending_token: None,
                state_rows_per_request: 1,
            });
    }

    let (_peer, conn) = pair();
    // Lane 0: short 512-tok non-terminal chunk (higher SRPT rank, remaining=640) -> maps to coexec_prefill512.
    // Lane 1: long 2000-tok non-terminal chunk (remaining=8000) -> maps to coexec_prefill2048.
    // Lane 2: terminal_prefill2048 (complete) -> must NOT enter coexec_prefill_candidates.
    let lanes = vec![
        mk_multi_chunk_lane(
            &conn,
            201,
            0,
            &[
                ("prefill512", 0, 512, false),
                ("terminal_prefill128", 512, 640, true),
            ],
            0,
        ),
        mk_multi_chunk_lane(
            &conn,
            202,
            1,
            &[
                ("prefill2048", 0, 2000, false),
                ("prefill2048", 2000, 4000, false),
                ("prefill2048", 4000, 6000, false),
                ("terminal_prefill2048", 6000, 8000, true),
            ],
            0,
        ),
        mk_multi_chunk_lane(&conn, 203, 2, &[("terminal_prefill2048", 0, 1500, true)], 0),
    ];

    let mut refused = BTreeSet::new();
    let mut first_seen: FastU64Map<u64> = [(201, 10), (202, 10), (203, 10)].into_iter().collect();
    let mut rep = DpEpRankStepReport::default();
    rep.ep_coexec_prefill_max_tokens = 2048;
    let _ = serving.dp_ep_prefill_offers(
        &lanes,
        &refused,
        &refused,
        true,
        8192,
        &mut first_seen,
        20,
        &mut rep,
    );

    // Lane 0 (512 tok, higher SRPT rank) maps to coexec_prefill512;
    // Lane 1 (2000 tok) emits sub-chunks 512/1024 AND covering 2048(2000),
    // so all 3 coexec buckets are offered with exact rank parity!
    assert_eq!(rep.coexec_prefill_candidates.len(), 3);
    let c512 = rep
        .coexec_prefill_candidates
        .iter()
        .find(|c| c.graph == "coexec_prefill512")
        .expect("coexec_prefill512 offered");
    assert_eq!(c512.tokens, 512);
    assert!(c512.complete);
    let c1024 = rep
        .coexec_prefill_candidates
        .iter()
        .find(|c| c.graph == "coexec_prefill1024")
        .expect("coexec_prefill1024 sub-chunk offered for 2000-tok lane");
    assert_eq!(c1024.tokens, 1024);
    assert!(c1024.complete);
    let c2048 = rep
        .coexec_prefill_candidates
        .iter()
        .find(|c| c.graph == "coexec_prefill2048")
        .expect("coexec_prefill2048 offered");
    assert_eq!(c2048.tokens, 2000);

    // Execution selection MUST match the exact priced lane per bucket (lane 0 for 512,
    // lane 1 for 1024 sub-chunk and 2048 whole-rung — never launching the higher-SRPT
    // 512-tok lane under coexec_prefill1024 or coexec_prefill2048!).
    let ctx = PrefillSelectContext::continuous_with(&first_seen, 20);
    assert_eq!(
        serving.select_active_prefill_lane(&lanes, "coexec_prefill512", &refused, ctx),
        Some((0, true))
    );
    assert_eq!(
        serving.select_active_prefill_lane(&lanes, "coexec_prefill1024", &refused, ctx),
        Some((1, true))
    );
    assert_eq!(
        serving.select_active_prefill_lane(&lanes, "coexec_prefill2048", &refused, ctx),
        Some((1, true))
    );

    // Refusing coexec_prefill512 falls forward identically in BOTH offer and execution to coexec_prefill1024
    // (lane 0 beats lane 1 on SRPT rank, so 1024 now prices lane 0's 512 tokens and selects lane 0!).
    refused.insert("coexec_prefill512".to_string());
    let mut rep2 = DpEpRankStepReport::default();
    rep2.ep_coexec_prefill_max_tokens = 2048;
    let _ = serving.dp_ep_prefill_offers(
        &lanes,
        &BTreeSet::new(),
        &refused,
        true,
        8192,
        &mut first_seen,
        20,
        &mut rep2,
    );
    assert!(
        rep2.coexec_prefill_candidates
            .iter()
            .any(|c| c.graph == "coexec_prefill1024" && c.tokens == 512),
        "refused coexec_prefill512 must fall forward to coexec_prefill1024: {:?}",
        rep2.coexec_prefill_candidates
    );
    let ctx2 = PrefillSelectContext::continuous_with(&first_seen, 20);
    assert_eq!(
        serving.select_active_prefill_lane(&lanes, "coexec_prefill512", &refused, ctx2),
        None
    );
    assert_eq!(
        serving.select_active_prefill_lane(&lanes, "coexec_prefill1024", &refused, ctx2),
        Some((0, true))
    );

    // 4096-tok cold prompt under coexec_max = 2048 still offers 512/1024/2048 sub-chunks
    // and prearms the exact sub-chunk Engram window (replacing a stale full-rung arm).
    let mut cold_4k = vec![mk_multi_chunk_lane(
        &conn,
        299,
        0,
        &[
            ("prefill4096", 0, 4096, false),
            ("terminal_prefill1024", 4096, 5120, true),
        ],
        0,
    )];
    let mut rep_4k = DpEpRankStepReport::default();
    rep_4k.ep_coexec_prefill_max_tokens = 2048;
    let mut seen_4k: FastU64Map<u64> = [(299, 10)].into_iter().collect();
    let _ = serving.dp_ep_prefill_offers(
        &cold_4k,
        &BTreeSet::new(),
        &BTreeSet::new(),
        true,
        8192,
        &mut seen_4k,
        20,
        &mut rep_4k,
    );
    let offered_4k: Vec<(&str, usize)> = rep_4k
        .coexec_prefill_candidates
        .iter()
        .map(|c| (c.graph.as_str(), c.tokens))
        .collect();
    assert_eq!(
        offered_4k,
        vec![
            ("coexec_prefill512", 512),
            ("coexec_prefill1024", 1024),
            ("coexec_prefill2048", 2048),
        ],
        "cold 4096-tok rung must emit 512/1024/2048 sub-chunks even when coexec_max == 2048"
    );

    // Phase-2 Engram prearming:
    // 1. Covering non-CP full-rung [0..4096) Gathered arm is PRESERVED without
    //    re-gathering because `upcast_engram` slices [0..1024) directly via zero-copy
    //    pinned DMA and retains [1024..4096) for subsequent sub-chunks / tail.
    serving.engram_delivery = Some(crate::engram_delivery::MailboxDelivery::empty_for_test());
    let ids_4k = cold_4k[0].ids.clone();
    cold_4k[0].prefill.as_mut().unwrap().prearmed = Some(crate::serve::PrearmedEngram::Gathered {
        graph: "prefill4096".to_string(),
        sequence: 1,
        pending: crate::engram_delivery::PendingPrefetch::for_window_test(
            4096, 4096, &ids_4k, 0, 4096,
        ),
    });
    let action_1024 = DpEpRankAction::Prefill("coexec_prefill1024".to_string());
    let empty_refused = BTreeSet::new();
    let ctx_4k = PrefillSelectContext::continuous_with(&seen_4k, 20);
    let events_cover = capture_phase2_prearms(|| {
        serving.prearm_hetero_phase2_engram(
            &action_1024,
            &mut cold_4k,
            &PackedPrefillOffers::default(),
            &empty_refused,
            ctx_4k,
        );
    });
    assert!(
        events_cover.is_empty(),
        "covering non-CP [0..4096) Gathered arm must be preserved for zero-re-gather prefix slicing"
    );
    assert!(cold_4k[0].prefill.as_ref().unwrap().prearmed.is_some());

    // 2. Non-covering [512..4096) Gathered arm or CP-sharded [0..4096) arm MUST fail
    //    closed and be replaced with exact [0..1024) sub-chunk gather.
    cold_4k[0].prefill.as_mut().unwrap().prearmed = Some(crate::serve::PrearmedEngram::Gathered {
        graph: "prefill4096".to_string(),
        sequence: 1,
        pending: crate::engram_delivery::PendingPrefetch::for_window_test(
            4096, 3584, &ids_4k, 512, 4096,
        ),
    });
    let events_mismatch = capture_phase2_prearms(|| {
        serving.prearm_hetero_phase2_engram(
            &action_1024,
            &mut cold_4k,
            &PackedPrefillOffers::default(),
            &empty_refused,
            ctx_4k,
        );
    });
    assert_eq!(
        events_mismatch,
        vec![(299, "coexec_prefill1024".to_string(), 0, 1024)],
        "Phase-2 prearm must replace non-covering [512..4096) arm with exact [0..1024) gather"
    );
    let cp_ctx = crate::engram_delivery::CpEngramContext {
        rank: 0,
        world_size: 4,
        contract: ember_core::CpPrefillContract::new(4096, &[4], true).unwrap(),
    };
    let cp_plan =
        crate::engram_delivery::CpShardPlan::resolve(cp_ctx, "cp4_prefill4096", 4096, 4096)
            .unwrap();
    cold_4k[0].prefill.as_mut().unwrap().prearmed = Some(crate::serve::PrearmedEngram::Gathered {
        graph: "cp4_prefill4096".to_string(),
        sequence: 1,
        pending: crate::engram_delivery::PendingPrefetch::for_window_test(
            4096, 4096, &ids_4k, 0, 4096,
        )
        .with_cp_shard_for_test(Some(cp_plan)),
    });
    let events_cp = capture_phase2_prearms(|| {
        serving.prearm_hetero_phase2_engram(
            &action_1024,
            &mut cold_4k,
            &PackedPrefillOffers::default(),
            &empty_refused,
            ctx_4k,
        );
    });
    assert_eq!(
        events_cp,
        vec![(299, "coexec_prefill1024".to_string(), 0, 1024)],
        "Phase-2 prearm must replace CP-sharded [0..4096) arm with exact [0..1024) gather"
    );

    // 3. Already-matching exact [0..1024) Gathered arm is preserved without re-gathering.
    cold_4k[0].prefill.as_mut().unwrap().prearmed = Some(crate::serve::PrearmedEngram::Gathered {
        graph: "coexec_prefill1024".to_string(),
        sequence: 1,
        pending: crate::engram_delivery::PendingPrefetch::for_window_test(
            1024, 1024, &ids_4k, 0, 1024,
        ),
    });
    let events_dup = capture_phase2_prearms(|| {
        serving.prearm_hetero_phase2_engram(
            &action_1024,
            &mut cold_4k,
            &PackedPrefillOffers::default(),
            &empty_refused,
            ctx_4k,
        );
    });
    assert!(
        events_dup.is_empty(),
        "already-matching [0..1024) Gathered arm must be preserved without re-gathering"
    );
}

#[test]
fn dp_ep_cp_prefill_offer_and_execution_keep_exact_bucket_and_rank_parity() {
    let world = dp4_world();
    let cfg = SimConfig {
        official_contract: true,
        ..Default::default()
    };
    let mut serving = sim_serving(&cfg, 0, &world);
    serving.begin_wave(1);
    for name in [
        "cp4_prefill4096",
        "cp4_prefill8192",
        "cp4_prefill16384",
        "cp2_prefill4096",
        "cp2_prefill8192",
    ] {
        serving
            .contracts
            .model
            .graphs
            .push(ember_core::GraphContract {
                name: name.to_string(),
                kind: crate::contract_stage::kind::PREFILL,
                inputs: Vec::new(),
                draft_cursor_lag: None,
                pending_token: None,
                state_rows_per_request: 1,
            });
    }

    let (_peer, conn) = pair();
    // Lane 0: 10,000 remaining tokens -> maps to cp4_prefill8192 & cp2_prefill8192.
    // Lane 1: 20,480 remaining tokens -> maps to cp4_prefill16384 & cp2_prefill8192.
    // Lane 2: 3,000 remaining terminal -> must NOT enter cp4 or cp2 candidates.
    let lanes = vec![
        mk_multi_chunk_lane(
            &conn,
            301,
            0,
            &[
                ("prefill4096", 0, 4096, false),
                ("prefill4096", 4096, 8192, false),
                ("terminal_prefill2048", 8192, 10_000, true),
            ],
            0,
        ),
        mk_multi_chunk_lane(
            &conn,
            302,
            1,
            &[
                ("prefill4096", 0, 4096, false),
                ("prefill4096", 4096, 8192, false),
                ("prefill4096", 8192, 12_288, false),
                ("prefill4096", 12_288, 16_384, false),
                ("terminal_prefill4096", 16_384, 20_480, true),
            ],
            0,
        ),
        mk_multi_chunk_lane(&conn, 303, 2, &[("terminal_prefill4096", 0, 3000, true)], 0),
    ];

    let mut refused = BTreeSet::new();
    let mut first_seen: FastU64Map<u64> = [(301, 10), (302, 10), (303, 10)].into_iter().collect();
    let mut rep = DpEpRankStepReport::default();
    rep.cp_prefill_max_tokens = 16_384;
    rep.cp_group_sizes_mask = ember_core::CP_GROUP_BIT_2 | ember_core::CP_GROUP_BIT_4;
    let _ = serving.dp_ep_prefill_offers(
        &lanes,
        &refused,
        &refused,
        true,
        8192,
        &mut first_seen,
        20,
        &mut rep,
    );

    assert!(rep
        .cp4_prefill_candidates
        .iter()
        .any(|c| c.graph == "cp4_prefill8192" && c.tokens == 8192));
    assert!(rep
        .cp4_prefill_candidates
        .iter()
        .any(|c| c.graph == "cp4_prefill16384" && c.tokens == 16_384));
    assert!(rep
        .cp2_prefill_candidates
        .iter()
        .any(|c| c.graph == "cp2_prefill8192" && c.tokens == 8192));

    // Lane 0 (10k remaining) and Lane 1 (20.48k remaining) both fit cp4_prefill8192;
    // SRPT (`native_prefill_lane_rank`) selects the shorter remaining lane 0 for 8192,
    // and lane 1 exclusively for cp4_prefill16384.
    let ctx = PrefillSelectContext::continuous_with(&first_seen, 20);
    assert_eq!(
        serving.select_active_prefill_lane(&lanes, "cp4_prefill8192", &refused, ctx),
        Some((0, true))
    );
    assert_eq!(
        serving.select_active_prefill_lane(&lanes, "cp4_prefill16384", &refused, ctx),
        Some((1, true))
    );

    // No ordinary CP2 catalog means the legacy single-rank selector
    // would otherwise accept any syntactically valid CP2 name.
    serving
        .contracts
        .model
        .graphs
        .retain(|g| !g.name.starts_with("cp2_prefill"));
    serving
        .contracts
        .model
        .graphs
        .push(crate::serve::tests::transfer_graph(
            "coexec_cp2_prefill4096",
            crate::contract_stage::kind::PREFILL,
        ));
    assert_eq!(
        serving.select_active_prefill_lane(&lanes, "coexec_cp2_prefill4096", &refused, ctx),
        None
    );

    // Refusing cp4_prefill16384 falls back cleanly to cp4_prefill8192 in BOTH offer & execution.
    refused.insert("cp4_prefill16384".to_string());
    assert_eq!(
        serving.select_active_prefill_lane(&lanes, "cp4_prefill16384", &refused, ctx),
        None
    );
    assert_eq!(
        serving.select_active_prefill_lane(&lanes, "cp4_prefill8192", &refused, ctx),
        Some((0, true))
    );
}

#[test]
fn narrow_cp4_upgrade_selects_widest_non_terminal_and_protects_terminal_and_media() {
    use crate::contract_stage::kind;
    use crate::serve::dp_ep_wave::graph_index::{DpEpGraphIndex, GraphTableStamp};
    use ember_core::{CpPrefillContract, EpCodec, EpExpertLayout, ParallelismContract};

    let graphs = vec![
        ember_core::GraphContract {
            name: "cp4_prefill4096".to_string(),
            kind: kind::PREFILL,
            inputs: Vec::new(),
            draft_cursor_lag: None,
            pending_token: None,
            state_rows_per_request: 1,
        },
        ember_core::GraphContract {
            name: "cp4_prefill8192".to_string(),
            kind: kind::PREFILL,
            inputs: Vec::new(),
            draft_cursor_lag: None,
            pending_token: None,
            state_rows_per_request: 1,
        },
        ember_core::GraphContract {
            name: "cp4_prefill16384".to_string(),
            kind: kind::PREFILL,
            inputs: Vec::new(),
            draft_cursor_lag: None,
            pending_token: None,
            state_rows_per_request: 1,
        },
        ember_core::GraphContract {
            name: "narrow-prefill4096".to_string(),
            kind: kind::PREFILL,
            inputs: Vec::new(),
            draft_cursor_lag: None,
            pending_token: None,
            state_rows_per_request: 1,
        },
        ember_core::GraphContract {
            name: "narrow-terminal_prefill4096".to_string(),
            kind: kind::TERMINAL_PREFILL,
            inputs: Vec::new(),
            draft_cursor_lag: None,
            pending_token: None,
            state_rows_per_request: 1,
        },
    ];
    let mut idx = DpEpGraphIndex::default();
    idx.rebuild(&graphs, GraphTableStamp::compute(&graphs));
    let parallelism = ParallelismContract::dp_ep(
        4,
        EpCodec::Mxfp8,
        EpCodec::Mxfp8,
        EpExpertLayout::Interleaved,
        false,
    )
    .unwrap()
    .with_cp_prefill(Some(CpPrefillContract::new(16_384, &[2, 4], true).unwrap()))
    .unwrap();
    let empty = BTreeSet::new();

    // 128k prompt picks cp4_prefill16384 (widest strictly < remaining).
    assert_eq!(
        select_narrow_cp4_upgrade(&parallelism, &idx, 131_072, false, false, false, &empty),
        Some(("cp4_prefill16384", 16_384))
    );
    // 16384 exact remaining MUST leave >=1 token for narrow-terminal_prefill -> picks cp4_prefill8192!
    assert_eq!(
        select_narrow_cp4_upgrade(&parallelism, &idx, 16_384, false, false, false, &empty),
        Some(("cp4_prefill8192", 8_192))
    );
    // 4096 exact remaining stays on narrow-terminal_prefill (returns None).
    assert_eq!(
        select_narrow_cp4_upgrade(&parallelism, &idx, 4_096, false, false, false, &empty),
        None
    );
    // Media and prompt-logprobs never upgrade.
    assert_eq!(
        select_narrow_cp4_upgrade(&parallelism, &idx, 131_072, false, true, false, &empty),
        None
    );
    assert_eq!(
        select_narrow_cp4_upgrade(&parallelism, &idx, 131_072, false, false, true, &empty),
        None
    );
}

/// Reference 4-pass naive oracle matching the pre-fusion `dp_ep_prefill_offers`
/// plus legacy `select_best_coexec_prefill_lane` and `select_best_cp_prefill_lane`.
fn legacy_four_pass_offers_oracle(
    serving: &Serving,
    lives: &[Live],
    refused_packed: &BTreeSet<String>,
    refused_upcasts: &BTreeSet<String>,
    continuous: bool,
    hetero_cap: usize,
    prefill_first_seen: &mut FastU64Map<u64>,
    prefill_epoch_step: u64,
    report: &mut DpEpRankStepReport,
) {
    let graph_index = serving.dp_ep_graph_index();
    prune_prefill_first_seen(lives, prefill_first_seen);
    let packed_ctx = if continuous {
        PrefillSelectContext::continuous_with(prefill_first_seen, prefill_epoch_step)
    } else {
        PrefillSelectContext::closed()
    };
    let packed =
        serving.dp_ep_packed_prefill_report_with_ctx(lives, refused_packed, continuous, packed_ctx);
    let want_single = packed.trigger.is_none() || (continuous && hetero_cap > 0);
    if want_single {
        let mut out: Vec<DpEpPrefillCandidate> = Vec::new();
        let mut waits: Vec<u32> = Vec::new();
        let mut best_ranks: Vec<Option<NativeLaneRank>> = Vec::new();
        for (idx, lane) in lives.iter().enumerate() {
            if lane.done {
                continue;
            }
            let Some((r, _)) = next_prefill_report(lane) else {
                continue;
            };
            let meta = graph_index.resolve(&r.graph);
            if !meta.is_collective {
                continue;
            }
            let tokens = r.prompt_end.saturating_sub(r.prompt_start);
            let seen = *prefill_first_seen
                .entry(lane.lane_uid)
                .or_insert(prefill_epoch_step);
            let lane_wait =
                u32::try_from(prefill_epoch_step.saturating_sub(seen)).unwrap_or(u32::MAX);
            let (in_progress, remaining_tokens) = if continuous {
                lane_prefill_progress(lane, r)
            } else {
                (false, 0)
            };
            let rank = native_prefill_lane_rank(
                in_progress,
                lane_wait,
                continuous && lane.active_shared_head_pioneer().is_some(),
                remaining_tokens,
                lane.lane_uid,
                idx,
                continuous,
            );
            let complete = meta.is_complete_prefill;
            if let Some(pos) = out.iter().position(|c| c.graph == r.graph) {
                if !out[pos].native {
                    out[pos].native = true;
                    out[pos].tokens = tokens;
                    waits[pos] = lane_wait;
                    best_ranks[pos] = Some(rank);
                } else {
                    waits[pos] = waits[pos].max(lane_wait);
                    if best_ranks[pos].is_none_or(|cur| rank > cur) {
                        out[pos].tokens = tokens;
                        best_ranks[pos] = Some(rank);
                    }
                }
            } else {
                out.push(DpEpPrefillCandidate {
                    graph: r.graph.clone(),
                    tokens,
                    capacity: meta.capacity,
                    native: true,
                    complete,
                });
                waits.push(lane_wait);
                best_ranks.push(Some(rank));
            }
            if tokens > 0
                && meta.is_prefill_kind
                && packed_prefill::lane_report_packable_fields(lane, r)
            {
                graph_index.for_each_wide_upcast_target_meta(
                    &r.graph,
                    meta.capacity,
                    meta.no_mtp,
                    meta.is_packed_or_piped,
                    tokens,
                    complete,
                    refused_upcasts,
                    |target_graph, target_cap| {
                        if let Some(pos) = out.iter().position(|c| c.graph == target_graph) {
                            if !out[pos].native {
                                if continuous {
                                    if best_ranks[pos].is_none_or(|cur| rank > cur) {
                                        out[pos].tokens = tokens;
                                        best_ranks[pos] = Some(rank);
                                    }
                                } else {
                                    out[pos].tokens = out[pos].tokens.max(tokens);
                                }
                            }
                        } else {
                            out.push(DpEpPrefillCandidate {
                                graph: target_graph.to_owned(),
                                tokens,
                                capacity: target_cap,
                                native: false,
                                complete,
                            });
                            waits.push(0);
                            best_ranks.push(continuous.then_some(rank));
                        }
                    },
                );
            }
        }
        report.prefill_candidates = out;
        report.prefill_candidate_waits = waits;
    } else if continuous {
        for lane in lives.iter().filter(|lane| !lane.done) {
            if next_prefill_report(lane)
                .is_some_and(|(r, _)| serving.is_dp_ep_collective_graph(&r.graph))
            {
                prefill_first_seen
                    .entry(lane.lane_uid)
                    .or_insert(prefill_epoch_step);
            }
        }
    }
    if !want_single && continuous && serving.prefill_batch == PrefillBatch::Auto {
        let first_graph = lives
            .iter()
            .filter(|lane| !lane.done)
            .filter_map(next_prefill_report)
            .find(|(r, _)| serving.is_dp_ep_collective_graph(&r.graph))
            .map(|(r, _)| r.graph.clone());
        if let Some(graph) = first_graph {
            let ctx = PrefillSelectContext::continuous_with(prefill_first_seen, prefill_epoch_step);
            if let Some(best_idx) = select_best_native_prefill_lane(lives, &graph, ctx) {
                if let Some((r, _)) = next_prefill_report(&lives[best_idx]) {
                    let n = r.prompt_end.saturating_sub(r.prompt_start);
                    if n > 0 {
                        report.packed_owner_native = Some((graph, n));
                    }
                }
            }
        }
    }
    let mut max_packed_wait = 0u32;
    for cohort in packed.trigger.iter().chain(packed.piggybacks.iter()) {
        for &idx in &cohort.lane_indices {
            if let Some(lane) = lives.get(idx) {
                let seen = *prefill_first_seen
                    .entry(lane.lane_uid)
                    .or_insert(prefill_epoch_step);
                let wait =
                    u32::try_from(prefill_epoch_step.saturating_sub(seen)).unwrap_or(u32::MAX);
                max_packed_wait = max_packed_wait.max(wait);
            }
        }
    }
    report.packed_prefill_max_wait = max_packed_wait;
    packed.write_report(report);

    let coexec_max = report.ep_coexec_prefill_max_tokens.max(
        serving
            .rank_world_ref()
            .map_or(0, |w| w.parallelism().ep_coexec_prefill_max_tokens),
    );
    let tbo_min = report.ep_prefill_tbo_min_tokens.max(
        serving
            .rank_world_ref()
            .map_or(0, |w| w.parallelism().ep_prefill_tbo_min_tokens),
    );
    if continuous && hetero_cap > 0 && coexec_max > 0 && graph_index.has_wide_coexec_prefills() {
        let mut out: Vec<DpEpPrefillCandidate> = Vec::new();
        let mut waits: Vec<u32> = Vec::new();
        let mut kv_contexts: Vec<usize> = Vec::new();
        let mut best_ranks: Vec<NativeLaneRank> = Vec::new();
        for (idx, lane) in lives.iter().enumerate() {
            if lane.done {
                continue;
            }
            let Some((r, _)) = next_prefill_report(lane) else {
                continue;
            };
            let meta = graph_index.resolve(&r.graph);
            let Some(effective_tokens) = coexec_effective_tokens(lane, r, meta, tbo_min) else {
                continue;
            };
            if !packed_prefill::lane_report_packable_fields(lane, r) {
                continue;
            }
            let seen = *prefill_first_seen
                .entry(lane.lane_uid)
                .or_insert(prefill_epoch_step);
            let lane_wait =
                u32::try_from(prefill_epoch_step.saturating_sub(seen)).unwrap_or(u32::MAX);
            let rank = native_prefill_lane_rank(
                lane_in_progress(lane),
                lane_wait,
                lane.active_shared_head_pioneer().is_some(),
                lane_remaining_tokens(lane, r),
                lane.lane_uid,
                idx,
                true,
            );
            graph_index.for_each_wide_coexec_prefill_for(
                effective_tokens,
                meta.no_mtp,
                coexec_max,
                refused_upcasts,
                |target_graph, target_cap, run_tokens| {
                    let kv_ctx = r.prompt_start.saturating_add(run_tokens);
                    if let Some(pos) = out.iter().position(|c| c.graph == target_graph) {
                        waits[pos] = waits[pos].max(lane_wait);
                        if rank > best_ranks[pos] {
                            out[pos].tokens = run_tokens;
                            kv_contexts[pos] = kv_ctx;
                            best_ranks[pos] = rank;
                        }
                    } else {
                        out.push(DpEpPrefillCandidate {
                            graph: target_graph.to_owned(),
                            tokens: run_tokens,
                            capacity: target_cap,
                            native: true,
                            complete: true,
                        });
                        waits.push(lane_wait);
                        kv_contexts.push(kv_ctx);
                        best_ranks.push(rank);
                    }
                },
            );
        }
        report.coexec_prefill_candidates = out;
        report.coexec_prefill_candidate_waits = waits;
        report.coexec_prefill_candidate_kv_contexts = kv_contexts;
    }

    let (cp_max, cp_mask) = {
        let world_cp = serving
            .rank_world_ref()
            .and_then(|w| w.parallelism().cp_prefill);
        let max_toks = report
            .cp_prefill_max_tokens
            .max(world_cp.map_or(0, |c| c.max_tokens));
        let mask = if report.cp_group_sizes_mask != 0 {
            report.cp_group_sizes_mask
        } else {
            world_cp.map_or(0, |c| c.group_sizes_mask)
        };
        (max_toks, mask)
    };
    let collect_cp_legacy = |cp_group: usize, seen_map: &mut FastU64Map<u64>| {
        let has_cp = match cp_group {
            4 => graph_index.has_wide_cp4_prefills(),
            2 => graph_index.has_wide_cp2_prefills(),
            _ => false,
        };
        if cp_max == 0 || !has_cp {
            return Vec::new();
        }
        let mut out: Vec<DpEpPrefillCandidate> = Vec::new();
        let mut best_ranks: Vec<NativeLaneRank> = Vec::new();
        for (idx, lane) in lives.iter().enumerate() {
            if lane.done {
                continue;
            }
            let Some((r, _)) = next_prefill_report(lane) else {
                continue;
            };
            if !packed_prefill::lane_report_packable_fields(lane, r) {
                continue;
            }
            let meta = graph_index.resolve(&r.graph);
            if !meta.is_collective
                || !meta.is_prefill_kind
                || meta.is_complete_prefill
                || meta.is_packed_or_piped
            {
                continue;
            }
            let remaining = lane_remaining_tokens(lane, r);
            let seen = *seen_map.entry(lane.lane_uid).or_insert(prefill_epoch_step);
            let lane_wait =
                u32::try_from(prefill_epoch_step.saturating_sub(seen)).unwrap_or(u32::MAX);
            let rank = native_prefill_lane_rank(
                lane_in_progress(lane),
                lane_wait,
                lane.active_shared_head_pioneer().is_some(),
                remaining,
                lane.lane_uid,
                idx,
                true,
            );
            graph_index.for_each_non_terminal_cp_prefill_for(
                cp_group,
                remaining,
                meta.no_mtp,
                cp_max,
                refused_upcasts,
                |target_graph, target_cap| {
                    if let Some(pos) = out.iter().position(|c| c.graph == target_graph) {
                        if rank > best_ranks[pos] {
                            out[pos].tokens = target_cap;
                            best_ranks[pos] = rank;
                        }
                    } else {
                        out.push(DpEpPrefillCandidate {
                            graph: target_graph.to_owned(),
                            capacity: target_cap,
                            tokens: target_cap,
                            complete: false,
                            native: true,
                        });
                        best_ranks.push(rank);
                    }
                },
            );
        }
        out
    };
    if cp_max > 0 && cp_mask != 0 {
        if (cp_mask & ember_core::CP_GROUP_BIT_4) != 0 {
            report.cp4_prefill_candidates = collect_cp_legacy(4, prefill_first_seen);
        }
        if (cp_mask & ember_core::CP_GROUP_BIT_2) != 0 {
            report.cp2_prefill_candidates = collect_cp_legacy(2, prefill_first_seen);
        }
    }
}

fn legacy_select_coexec_oracle(
    serving: &Serving,
    lives: &[Live],
    graph: &str,
    refused_upcast: &BTreeSet<String>,
    ctx: PrefillSelectContext<'_>,
) -> Option<usize> {
    let target_cap = crate::prefill_policy::coexec_prefill_capacity(graph)?;
    if target_cap == 0 {
        return None;
    }
    let target_no_mtp = graph.ends_with("-no-mtp");
    let graph_index = serving.dp_ep_graph_index();
    let enforce_bucket_parity = graph_index.has_wide_coexec_prefills();
    let tbo_min = serving
        .rank_world_ref()
        .map_or(0, |w| w.parallelism().ep_prefill_tbo_min_tokens);
    let mut best: Option<(NativeLaneRank, usize)> = None;
    for (idx, lane) in lives.iter().enumerate() {
        if lane.done {
            continue;
        }
        let Some((r, _)) = next_prefill_report(lane) else {
            continue;
        };
        let meta = graph_index.resolve(&r.graph);
        if meta.no_mtp != target_no_mtp {
            continue;
        }
        let Some(effective_tokens) = coexec_effective_tokens(lane, r, meta, tbo_min) else {
            continue;
        };
        if !packed_prefill::lane_report_packable_fields(lane, r) {
            continue;
        }
        if enforce_bucket_parity
            && graph_index
                .wide_coexec_prefill_run_tokens(
                    graph,
                    effective_tokens,
                    meta.no_mtp,
                    0,
                    refused_upcast,
                )
                .is_none()
        {
            continue;
        }
        let lane_wait = ctx.lane_wait(lane.lane_uid);
        let rank = native_prefill_lane_rank(
            lane_in_progress(lane),
            lane_wait,
            lane.active_shared_head_pioneer().is_some(),
            lane_remaining_tokens(lane, r),
            lane.lane_uid,
            idx,
            ctx.continuous,
        );
        if best.is_none_or(|(cur, _)| rank > cur) {
            best = Some((rank, idx));
        }
    }
    best.map(|(_, idx)| idx)
}

fn legacy_select_cp_oracle(
    serving: &Serving,
    lives: &[Live],
    graph: &str,
    cp_max: usize,
    refused_upcast: &BTreeSet<String>,
    ctx: PrefillSelectContext<'_>,
) -> Option<usize> {
    let (cp_group, target_cap) = crate::prefill_policy::cp_encoder_prefill_spec(graph)?;
    let target_no_mtp = graph.ends_with("-no-mtp");
    let graph_index = serving.dp_ep_graph_index();
    let enforce_bucket_parity = match cp_group {
        4 => graph_index.has_wide_cp4_prefills(),
        2 => graph_index.has_wide_cp2_prefills(),
        _ => false,
    };
    let mut best: Option<(NativeLaneRank, usize)> = None;
    for (idx, lane) in lives.iter().enumerate() {
        if lane.done {
            continue;
        }
        let Some((r, _)) = next_prefill_report(lane) else {
            continue;
        };
        if !packed_prefill::lane_report_packable_fields(lane, r) {
            continue;
        }
        let meta = graph_index.resolve(&r.graph);
        if !meta.is_collective
            || !meta.is_prefill_kind
            || meta.is_complete_prefill
            || meta.is_packed_or_piped
            || meta.no_mtp != target_no_mtp
        {
            continue;
        }
        let remaining = lane_remaining_tokens(lane, r);
        if remaining <= target_cap {
            continue;
        }
        if enforce_bucket_parity
            && !graph_index.has_non_terminal_cp_prefill(
                cp_group,
                graph,
                remaining,
                meta.no_mtp,
                cp_max,
                refused_upcast,
            )
        {
            continue;
        }
        let lane_wait = ctx.lane_wait(lane.lane_uid);
        let rank = native_prefill_lane_rank(
            lane_in_progress(lane),
            lane_wait,
            lane.active_shared_head_pioneer().is_some(),
            remaining,
            lane.lane_uid,
            idx,
            ctx.continuous,
        );
        if best.is_none_or(|(cur, _)| rank > cur) {
            best = Some((rank, idx));
        }
    }
    best.map(|(_, idx)| idx)
}

#[test]
fn fused_wave_prefill_offers_and_coexec_cp_selection_match_four_pass_oracle() {
    let world = dp4_world();
    let cfg = SimConfig {
        official_contract: true,
        ..Default::default()
    };
    let mut serving = sim_serving(&cfg, 0, &world);
    serving.begin_wave(1);
    serving.prefill_batch = PrefillBatch::Auto;
    serving.prefill_batches = c64_packed_graphs();
    let extra_graphs = [
        "prefill4096-no-mtp",
        "terminal_prefill4096-no-mtp",
        "coexec_prefill512",
        "coexec_prefill1024",
        "coexec_prefill2048",
        "coexec_prefill512-no-mtp",
        "coexec_prefill1024-no-mtp",
        "coexec_prefill2048-no-mtp",
        "cp4_prefill4096",
        "cp4_prefill8192",
        "cp4_prefill16384",
        "cp4_prefill4096-no-mtp",
        "cp4_prefill8192-no-mtp",
        "cp4_prefill16384-no-mtp",
        "cp2_prefill4096",
        "cp2_prefill8192",
        "cp2_prefill4096-no-mtp",
        "cp2_prefill8192-no-mtp",
    ];
    for name in extra_graphs {
        let kind = if name.starts_with("terminal_") {
            crate::contract_stage::kind::TERMINAL_PREFILL
        } else {
            crate::contract_stage::kind::PREFILL
        };
        serving
            .contracts
            .model
            .graphs
            .push(ember_core::GraphContract {
                name: name.to_string(),
                kind,
                inputs: Vec::new(),
                draft_cursor_lag: None,
                pending_token: None,
                state_rows_per_request: 1,
            });
    }

    let (_peer, conn) = pair();
    let mut rng = 0x517C_C1B7_2722_0A95u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    let coexec_probe = [
        "coexec_prefill512",
        "coexec_prefill1024",
        "coexec_prefill2048",
        "coexec_prefill512-no-mtp",
        "coexec_prefill1024-no-mtp",
        "coexec_prefill2048-no-mtp",
    ];
    let cp_probe = [
        "cp4_prefill4096",
        "cp4_prefill8192",
        "cp4_prefill16384",
        "cp4_prefill4096-no-mtp",
        "cp4_prefill8192-no-mtp",
        "cp4_prefill16384-no-mtp",
        "cp2_prefill4096",
        "cp2_prefill8192",
        "cp2_prefill4096-no-mtp",
        "cp2_prefill8192-no-mtp",
    ];
    // Boundary remaining lengths specifically stress strict `target_cap < remaining`
    // and saturation-threshold unlocking across ascending/descending/random orders.
    let boundary_totals = [
        64usize, 512, 1024, 2048, 4096, 4097, 8192, 8193, 12_288, 16_384, 16_385, 24_576,
    ];

    for trial in 0..24usize {
        let n = 16 + (trial % 4) * 12;
        let epoch_step = 200u64 + trial as u64;
        let mut lanes = Vec::with_capacity(n);
        let mut first_seen_base = FastU64Map::default();
        for i in 0..n {
            let uid = 50_000 + (trial as u64) * 1000 + i as u64;
            let no_mtp = next_u64().is_multiple_of(3);
            let total = boundary_totals[(next_u64() as usize) % boundary_totals.len()];
            let mut chunks: Vec<(&str, usize, usize, bool)> = Vec::new();
            if next_u64().is_multiple_of(5) {
                chunks.push(("restore1", 0, 0, false));
            }
            if total <= 128 && !no_mtp && next_u64().is_multiple_of(2) {
                chunks.push(("prefill128", 0, 64, true));
            } else {
                let mut cursor = 0usize;
                while cursor < total {
                    let rem = total - cursor;
                    let step = if rem <= 2048 {
                        rem
                    } else {
                        rem.min(match next_u64() % 3 {
                            0 => 1024,
                            1 => 2048,
                            _ => 4096,
                        })
                    };
                    let last = cursor + step == total;
                    let g = if last {
                        if no_mtp {
                            "terminal_prefill4096-no-mtp"
                        } else if step <= 256 {
                            "terminal_prefill256"
                        } else if step <= 2048 {
                            "terminal_prefill2048"
                        } else {
                            "terminal_prefill4096"
                        }
                    } else if no_mtp {
                        "prefill4096-no-mtp"
                    } else if step <= 1024 {
                        "prefill1024"
                    } else if step <= 2048 {
                        "prefill2048"
                    } else {
                        "prefill4096"
                    };
                    chunks.push((g, cursor, cursor + step, last));
                    cursor += step;
                }
            }
            let next_idx = if chunks.len() > 1 && next_u64().is_multiple_of(3) {
                1 + ((next_u64() as usize) % (chunks.len() - 1))
            } else {
                0
            };
            let mut lane = mk_multi_chunk_lane(&conn, uid, i as i64, &chunks, next_idx);
            if next_u64().is_multiple_of(11) {
                lane.done = true;
            }
            if next_u64().is_multiple_of(8) {
                lane.had_images = true;
            }
            if next_u64().is_multiple_of(7) {
                lane.shared_head_pioneer = Some(crate::serve::lanes::SharedHeadKey {
                    boundary: 64,
                    digest: uid,
                    arm: crate::serve::StateArm::Speculative,
                    reasoning_expected: false,
                });
            }
            if next_u64() % 4 != 0 {
                let age = next_u64() % (u64::from(DP_EP_PREFILL_STARVE_STEPS) * 2 + 5);
                first_seen_base.insert(uid, epoch_step.saturating_sub(age));
            }
            lanes.push(lane);
        }

        let mut refused_upcasts = BTreeSet::new();
        if trial % 3 == 0 {
            refused_upcasts.insert("coexec_prefill512".to_string());
            refused_upcasts.insert("cp4_prefill16384".to_string());
        }
        if trial % 4 == 1 {
            refused_upcasts.insert("cp2_prefill8192-no-mtp".to_string());
            refused_upcasts.insert("terminal_prefill2048".to_string());
        }
        let refused_packed = BTreeSet::new();

        for continuous in [false, true] {
            for hetero_cap in [0usize, 8192usize] {
                let mut seen_fast = first_seen_base.clone();
                let mut seen_ref = first_seen_base.clone();
                let mut rep_fast = DpEpRankStepReport::default();
                let mut rep_ref = DpEpRankStepReport::default();
                for rep in [&mut rep_fast, &mut rep_ref] {
                    rep.ep_coexec_prefill_max_tokens = 2048;
                    rep.cp_prefill_max_tokens = if trial % 5 == 0 { 8192 } else { 16_384 };
                    rep.cp_group_sizes_mask = match trial % 3 {
                        0 => ember_core::CP_GROUP_BIT_4 | ember_core::CP_GROUP_BIT_2,
                        1 => ember_core::CP_GROUP_BIT_4,
                        _ => ember_core::CP_GROUP_BIT_2,
                    };
                }
                let _ = serving.dp_ep_prefill_offers(
                    &lanes,
                    &refused_packed,
                    &refused_upcasts,
                    continuous,
                    hetero_cap,
                    &mut seen_fast,
                    epoch_step,
                    &mut rep_fast,
                );
                legacy_four_pass_offers_oracle(
                    &serving,
                    &lanes,
                    &refused_packed,
                    &refused_upcasts,
                    continuous,
                    hetero_cap,
                    &mut seen_ref,
                    epoch_step,
                    &mut rep_ref,
                );

                assert_eq!(
                    rep_fast.prefill_candidates, rep_ref.prefill_candidates,
                    "trial={trial} cont={continuous} hetero={hetero_cap} single candidates"
                );
                assert_eq!(
                    rep_fast.prefill_candidate_waits, rep_ref.prefill_candidate_waits,
                    "trial={trial} cont={continuous} hetero={hetero_cap} single waits"
                );
                assert_eq!(
                    rep_fast.coexec_prefill_candidates, rep_ref.coexec_prefill_candidates,
                    "trial={trial} cont={continuous} hetero={hetero_cap} coexec candidates"
                );
                assert_eq!(
                    rep_fast.coexec_prefill_candidate_waits, rep_ref.coexec_prefill_candidate_waits,
                    "trial={trial} cont={continuous} hetero={hetero_cap} coexec waits"
                );
                assert_eq!(
                    rep_fast.coexec_prefill_candidate_kv_contexts,
                    rep_ref.coexec_prefill_candidate_kv_contexts,
                    "trial={trial} cont={continuous} hetero={hetero_cap} coexec kv_contexts"
                );
                assert_eq!(
                    rep_fast.cp4_prefill_candidates, rep_ref.cp4_prefill_candidates,
                    "trial={trial} cont={continuous} hetero={hetero_cap} cp4 candidates"
                );
                assert_eq!(
                    rep_fast.cp2_prefill_candidates, rep_ref.cp2_prefill_candidates,
                    "trial={trial} cont={continuous} hetero={hetero_cap} cp2 candidates"
                );
                assert_eq!(
                    rep_fast.packed_owner_native, rep_ref.packed_owner_native,
                    "trial={trial} cont={continuous} hetero={hetero_cap} packed_owner_native"
                );
                assert_eq!(
                    rep_fast.packed_prefill_max_wait, rep_ref.packed_prefill_max_wait,
                    "trial={trial} cont={continuous} hetero={hetero_cap} packed_max_wait"
                );
                assert_eq!(
                    seen_fast, seen_ref,
                    "trial={trial} cont={continuous} hetero={hetero_cap} prefill_first_seen"
                );

                let ctx = if continuous {
                    PrefillSelectContext::continuous_with(&seen_fast, epoch_step)
                } else {
                    PrefillSelectContext::closed()
                };
                for &g in &coexec_probe {
                    assert_eq!(
                        serving.select_best_coexec_prefill_lane(&lanes, g, &refused_upcasts, ctx),
                        legacy_select_coexec_oracle(&serving, &lanes, g, &refused_upcasts, ctx),
                        "trial={trial} cont={continuous} coexec select {g}"
                    );
                }
                let cp_max = rep_fast.cp_prefill_max_tokens;
                for &g in &cp_probe {
                    assert_eq!(
                        serving.select_best_cp_prefill_lane(
                            &lanes,
                            g,
                            cp_max,
                            &refused_upcasts,
                            ctx
                        ),
                        legacy_select_cp_oracle(&serving, &lanes, g, cp_max, &refused_upcasts, ctx),
                        "trial={trial} cont={continuous} cp select {g}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "CPU release microbenchmark comparing fused single-pass vs legacy 4-pass dp_ep_prefill_offers and coexec/CP selection"]
fn bench_fused_dp_ep_prefill_offers_coexec_cp_vs_four_pass() {
    use std::hint::black_box;
    use std::time::Instant;

    let world = dp4_world();
    let cfg = SimConfig {
        official_contract: true,
        ..Default::default()
    };
    let mut serving = sim_serving(&cfg, 0, &world);
    serving.begin_wave(1);
    for name in [
        "coexec_prefill512",
        "coexec_prefill1024",
        "coexec_prefill2048",
        "cp4_prefill4096",
        "cp4_prefill8192",
        "cp4_prefill16384",
        "cp2_prefill4096",
        "cp2_prefill8192",
    ] {
        serving
            .contracts
            .model
            .graphs
            .push(ember_core::GraphContract {
                name: name.to_string(),
                kind: crate::contract_stage::kind::PREFILL,
                inputs: Vec::new(),
                draft_cursor_lag: None,
                pending_token: None,
                state_rows_per_request: 1,
            });
    }
    let (_peer, conn) = pair();
    let refused = BTreeSet::new();

    // 16-rung 32k prompt matching DeepSeek-V4.1 Export #1 long-context multi-chunk prefill.
    let long_chunks: Vec<(&str, usize, usize, bool)> = (0..16)
        .map(|c| {
            let g = if c == 15 {
                "terminal_prefill2048"
            } else {
                "prefill2048"
            };
            (g, c * 2048, (c + 1) * 2048, c == 15)
        })
        .collect();

    for &(label, n_lanes, iters) in &[
        ("C256_R64", 64usize, 4_000usize),
        ("C1024_R256", 256usize, 1_500usize),
        ("C2048_R512", 512usize, 800usize),
    ] {
        let mut lanes = Vec::with_capacity(n_lanes);
        let mut steady_seen =
            FastU64Map::with_capacity_and_hasher(n_lanes, BuildHasherDefault::default());
        for i in 0..n_lanes {
            let uid = 20_000 + i as u64;
            // Lane 0 is in-progress at rung 12/16; remaining lanes are queued multi-chunk prompts.
            let next_idx = if i == 0 { 12 } else { 0 };
            let lane = mk_multi_chunk_lane(&conn, uid, i as i64, &long_chunks, next_idx);
            steady_seen.insert(uid, 100 - (i as u64 % 5));
            lanes.push(lane);
        }

        let mut rep_fast = DpEpRankStepReport::default();
        rep_fast.ep_coexec_prefill_max_tokens = 2048;
        rep_fast.cp_prefill_max_tokens = 16_384;
        rep_fast.cp_group_sizes_mask = ember_core::CP_GROUP_BIT_4 | ember_core::CP_GROUP_BIT_2;
        let mut rep_ref = rep_fast.clone();
        let mut seen_a = steady_seen.clone();
        let mut seen_b = steady_seen.clone();
        let _ = serving.dp_ep_prefill_offers(
            &lanes,
            &refused,
            &refused,
            true,
            8192,
            &mut seen_a,
            105,
            &mut rep_fast,
        );
        legacy_four_pass_offers_oracle(
            &serving,
            &lanes,
            &refused,
            &refused,
            true,
            8192,
            &mut seen_b,
            105,
            &mut rep_ref,
        );
        assert_eq!(rep_fast.prefill_candidates, rep_ref.prefill_candidates);
        assert_eq!(
            rep_fast.coexec_prefill_candidates,
            rep_ref.coexec_prefill_candidates
        );
        assert_eq!(
            rep_fast.cp4_prefill_candidates,
            rep_ref.cp4_prefill_candidates
        );
        assert_eq!(
            rep_fast.cp2_prefill_candidates,
            rep_ref.cp2_prefill_candidates
        );
        assert_eq!(seen_a, seen_b);

        let mut chk_old = 0u64;
        let t_old = Instant::now();
        for _ in 0..iters {
            let mut rep = DpEpRankStepReport::default();
            rep.ep_coexec_prefill_max_tokens = 2048;
            rep.cp_prefill_max_tokens = 16_384;
            rep.cp_group_sizes_mask = ember_core::CP_GROUP_BIT_4 | ember_core::CP_GROUP_BIT_2;
            legacy_four_pass_offers_oracle(
                &serving,
                black_box(&lanes),
                &refused,
                &refused,
                true,
                8192,
                &mut seen_b,
                105,
                &mut rep,
            );
            let ctx = PrefillSelectContext::continuous_with(&seen_b, 105);
            let c_idx = legacy_select_coexec_oracle(
                &serving,
                black_box(&lanes),
                "coexec_prefill2048",
                &refused,
                ctx,
            );
            let p_idx = legacy_select_cp_oracle(
                &serving,
                black_box(&lanes),
                "cp4_prefill16384",
                16_384,
                &refused,
                ctx,
            );
            chk_old = chk_old
                .wrapping_add(rep.prefill_candidates.len() as u64)
                .wrapping_add(rep.coexec_prefill_candidates.len() as u64)
                .wrapping_add(rep.cp4_prefill_candidates.len() as u64)
                .wrapping_add(rep.cp2_prefill_candidates.len() as u64)
                .wrapping_add(c_idx.unwrap_or(999) as u64)
                .wrapping_add(p_idx.unwrap_or(999) as u64);
        }
        let old_us = t_old.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let mut chk_new = 0u64;
        let t_new = Instant::now();
        for _ in 0..iters {
            let mut rep = DpEpRankStepReport::default();
            rep.ep_coexec_prefill_max_tokens = 2048;
            rep.cp_prefill_max_tokens = 16_384;
            rep.cp_group_sizes_mask = ember_core::CP_GROUP_BIT_4 | ember_core::CP_GROUP_BIT_2;
            let _ = serving.dp_ep_prefill_offers(
                black_box(&lanes),
                &refused,
                &refused,
                true,
                8192,
                &mut seen_a,
                105,
                &mut rep,
            );
            let ctx = PrefillSelectContext::continuous_with(&seen_a, 105);
            let c_idx = serving.select_best_coexec_prefill_lane(
                black_box(&lanes),
                "coexec_prefill2048",
                &refused,
                ctx,
            );
            let p_idx = serving.select_best_cp_prefill_lane(
                black_box(&lanes),
                "cp4_prefill16384",
                16_384,
                &refused,
                ctx,
            );
            chk_new = chk_new
                .wrapping_add(rep.prefill_candidates.len() as u64)
                .wrapping_add(rep.coexec_prefill_candidates.len() as u64)
                .wrapping_add(rep.cp4_prefill_candidates.len() as u64)
                .wrapping_add(rep.cp2_prefill_candidates.len() as u64)
                .wrapping_add(c_idx.unwrap_or(999) as u64)
                .wrapping_add(p_idx.unwrap_or(999) as u64);
        }
        let new_us = t_new.elapsed().as_secs_f64() * 1e6 / iters as f64;
        assert_eq!(chk_old, chk_new);
        println!(
            "BENCH_FUSED_OFFERS_{label} old_4pass_us={old_us:.2} new_fused_us={new_us:.2} speedup={:.2}x chk={chk_new}",
            old_us / new_us
        );
    }
}

#[test]
fn interactive_priority_outranks_normal_and_background_with_anti_starvation() {
    let bg_fresh = native_prefill_lane_rank_with_priority(
        RequestPriority::Background,
        false,
        0,
        false,
        512,
        1,
        0,
        true,
    );
    let normal_long = native_prefill_lane_rank_with_priority(
        RequestPriority::Normal,
        false,
        0,
        false,
        32_768,
        2,
        1,
        true,
    );
    let normal_pioneer = native_prefill_lane_rank_with_priority(
        RequestPriority::Normal,
        false,
        10,
        true,
        512,
        3,
        2,
        true,
    );
    let bg_starved = native_prefill_lane_rank_with_priority(
        RequestPriority::Background,
        false,
        DP_EP_PREFILL_STARVE_STEPS,
        false,
        32_768,
        4,
        3,
        true,
    );
    let normal_finishing = native_prefill_lane_rank_with_priority(
        RequestPriority::Normal,
        true,
        10,
        true,
        4_096,
        5,
        4,
        true,
    );
    let interactive_finishing = native_prefill_lane_rank_with_priority(
        RequestPriority::Interactive,
        true,
        0,
        false,
        4_096,
        6,
        5,
        true,
    );
    let interactive_cold = native_prefill_lane_rank_with_priority(
        RequestPriority::Interactive,
        false,
        0,
        false,
        65_536,
        7,
        6,
        true,
    );

    assert!(
        normal_long > bg_fresh,
        "unstarved Normal must outrank Background even when Background is shorter"
    );
    assert!(
        interactive_cold > normal_pioneer && interactive_cold > normal_long,
        "unstarved Interactive must preempt unstarved Normal pioneers and SRPT for immediate TTFT"
    );
    assert!(
        bg_starved > interactive_cold && bg_starved > normal_long,
        "starved Normal/Background (>= DP_EP_PREFILL_STARVE_STEPS) must still be rescued under sustained Interactive arrivals"
    );
    assert!(
        interactive_finishing > normal_finishing,
        "finishing Interactive must outrank finishing Normal"
    );
}

#[test]
fn interactive_cold_storm_jump_ahead_vs_rescue_slot_across_native_packed_and_offers() {
    // 1. Comparator ordering: jump-ahead slot (`allow_interactive_jump = true`)
    //    lets fresh `Interactive` preempt BOTH starved `Background` and
    //    finishing-in-progress `Background`, while the 1-in-9 rescue slot
    //    (`allow_interactive_jump = false`) guarantees rescue.
    let bg_starved_jump = native_prefill_lane_rank_with_qos(
        RequestPriority::Background,
        false,
        DP_EP_PREFILL_STARVE_STEPS + 20,
        false,
        4_096,
        1,
        0,
        true,
        true,
    );
    let bg_finishing_jump = native_prefill_lane_rank_with_qos(
        RequestPriority::Background,
        true,
        10,
        false,
        512,
        2,
        1,
        true,
        true,
    );
    let interactive_fresh_jump = native_prefill_lane_rank_with_qos(
        RequestPriority::Interactive,
        false,
        0,
        false,
        4_096,
        3,
        2,
        true,
        true,
    );
    assert!(
        interactive_fresh_jump > bg_starved_jump && interactive_fresh_jump > bg_finishing_jump,
        "on jump-ahead waves, fresh Interactive must preempt starved and finishing Background lanes"
    );

    let bg_starved_rescue = native_prefill_lane_rank_with_qos(
        RequestPriority::Background,
        false,
        DP_EP_PREFILL_STARVE_STEPS + 20,
        false,
        4_096,
        1,
        0,
        true,
        false,
    );
    let interactive_fresh_rescue = native_prefill_lane_rank_with_qos(
        RequestPriority::Interactive,
        false,
        0,
        false,
        4_096,
        3,
        2,
        true,
        false,
    );
    assert!(
        bg_starved_rescue > interactive_fresh_rescue,
        "on 1-in-9 rescue waves, starved Background must preempt fresh Interactive"
    );

    // 2. End-to-end rank offer collection (`dp_ep_prefill_offers`) + fleet
    //    election (`elect_dp_ep_prefill`) + local native selection
    //    (`select_best_native_prefill_lane`) on a cold storm with starved
    //    Background lanes and one fresh Interactive lane.
    let world = dp4_world();
    let cfg = SimConfig {
        official_contract: true,
        ..Default::default()
    };
    let mut serving = sim_serving(&cfg, 0, &world);
    serving.begin_wave(1);
    serving.prefill_batch = PrefillBatch::Auto;
    serving.prefill_batches = c64_packed_graphs();
    let (_peer, conn) = pair();

    let mut bg_enc_0 = mk_multi_chunk_lane(&conn, 1001, 0, &[("prefill2048", 0, 2048, false)], 0);
    bg_enc_0.priority = RequestPriority::Background;
    let mut bg_enc_1 = mk_multi_chunk_lane(&conn, 1002, 1, &[("prefill2048", 0, 2048, false)], 0);
    bg_enc_1.priority = RequestPriority::Background;
    let mut bg_same_graph = mk_multi_chunk_lane(&conn, 1003, 2, &[("prefill128", 0, 100, true)], 0);
    bg_same_graph.priority = RequestPriority::Background;
    let mut interactive_lane =
        mk_multi_chunk_lane(&conn, 1004, 3, &[("prefill128", 0, 96, true)], 0);
    interactive_lane.priority = RequestPriority::Interactive;
    let lanes = vec![bg_enc_0, bg_enc_1, bg_same_graph, interactive_lane];

    let refused = BTreeSet::new();
    let mut first_seen = FastU64Map::default();
    // All Background lanes have been waiting 45 steps (starved >= 32), while
    // the Interactive lane just arrived at step 45 (`wait = 0`).
    first_seen.insert(1001, 0);
    first_seen.insert(1002, 0);
    first_seen.insert(1003, 0);
    first_seen.insert(1004, 45);

    // Step 45 (`45 % 9 == 0 != 7`, jump-ahead slot):
    let mut rep_jump = DpEpRankStepReport::default();
    rep_jump.continuous = true;
    rep_jump.prefill_epoch_step = 45;
    let offers_jump = serving.dp_ep_prefill_offers(
        &lanes,
        &refused,
        &refused,
        true,
        8_192,
        &mut first_seen,
        45,
        &mut rep_jump,
    );
    let native_128_idx = rep_jump
        .prefill_candidates
        .iter()
        .position(|c| c.native && c.graph == "prefill128")
        .expect("native prefill128 candidate");
    let native_2048_idx = rep_jump
        .prefill_candidates
        .iter()
        .position(|c| c.native && c.graph == "prefill2048")
        .expect("native prefill2048 candidate");
    assert!(
        crate::dp_ep_schedule::candidate_is_interactive(&rep_jump, native_128_idx),
        "native Interactive candidate bit must be set"
    );
    assert!(
        !crate::dp_ep_schedule::candidate_is_interactive(&rep_jump, native_2048_idx),
        "Background-only candidate bit must remain clear"
    );
    // Priced token count on `prefill128` must match Interactive lane 3 (96 tok),
    // and `select_best_native_prefill_lane` must choose lane 3 over starved lane 2.
    assert_eq!(rep_jump.prefill_candidates[native_128_idx].tokens, 96);
    assert_eq!(
        select_best_native_prefill_lane(
            &lanes,
            "prefill128",
            PrefillSelectContext::continuous_with(&first_seen, 45),
        ),
        Some(3),
        "jump-ahead slot must execute Interactive lane 3 ahead of starved Background lane 2"
    );
    // Packed trigger must pack Interactive lane 3 and stamp bit 0 of
    // `packed_prefill_interactive_mask`.
    let trigger_jump = offers_jump.trigger.as_ref().expect("packed trigger");
    assert!(
        trigger_jump.lane_indices.contains(&3),
        "packed trigger on jump-ahead slot must include Interactive lane 3"
    );
    assert!(
        crate::dp_ep_schedule::packed_trigger_is_interactive(&rep_jump),
        "packed_prefill_interactive_mask bit 0 must reflect Interactive trigger membership"
    );
    // End-to-end fleet election on `rep_jump` paired with a starved Background
    // sibling rank must elect Rank 0's Interactive-bearing offer on step 45.
    let mut bg_sibling = DpEpRankStepReport::default();
    bg_sibling.continuous = true;
    bg_sibling.prefill_epoch_step = 45;
    bg_sibling.prefill_candidates.push(DpEpPrefillCandidate {
        graph: "prefill2048".to_owned(),
        tokens: 2_048,
        capacity: 2_048,
        native: true,
        complete: false,
    });
    bg_sibling
        .prefill_candidate_waits
        .push(DP_EP_PREFILL_STARVE_STEPS + 30);
    let elected_jump =
        crate::dp_ep_schedule::elect_dp_ep_prefill(&[rep_jump.clone(), bg_sibling], 8_192)
            .expect("elected interactive jump offer");
    match elected_jump {
        crate::dp_ep_schedule::ElectedDpEpPrefill::Packed { graph, .. } => assert_eq!(
            graph.as_str(),
            trigger_jump.shape.graph.as_str(),
            "fleet election must elect Rank 0's Interactive-bearing packed cohort over starved Background sibling"
        ),
        other => panic!("expected Packed interactive cohort, got {other:?}"),
    }

    // Step 43 (`43 % 9 == 7`, 1-in-9 rescue slot):
    let mut rescue_seen = FastU64Map::default();
    rescue_seen.insert(1001, 0);
    rescue_seen.insert(1002, 0);
    rescue_seen.insert(1003, 0);
    rescue_seen.insert(1004, 43);
    assert_eq!(
        select_best_native_prefill_lane(
            &lanes,
            "prefill128",
            PrefillSelectContext::continuous_with(&rescue_seen, 43),
        ),
        Some(2),
        "1-in-9 rescue slot must rescue starved Background lane 2 ahead of fresh Interactive lane 3"
    );

    // 3. Per-candidate `coexec_prefill_candidate_interactive_mask` sets ONLY
    //    the bit(s) of coexec graphs backed by an Interactive lane (never
    //    leaking onto Background-only coexec graphs on the same rank).
    let mut coexec_serving = sim_serving(&cfg, 0, &world);
    coexec_serving.begin_wave(1);
    coexec_serving.prefill_batch = PrefillBatch::Off;
    coexec_serving.contracts.model.graphs.extend([
        ember_core::GraphContract {
            name: "coexec_prefill256".to_string(),
            kind: crate::contract_stage::kind::PREFILL,
            inputs: Vec::new(),
            draft_cursor_lag: None,
            pending_token: None,
            state_rows_per_request: 1,
        },
        ember_core::GraphContract {
            name: "coexec_prefill512".to_string(),
            kind: crate::contract_stage::kind::PREFILL,
            inputs: Vec::new(),
            draft_cursor_lag: None,
            pending_token: None,
            state_rows_per_request: 1,
        },
        ember_core::GraphContract {
            name: "coexec_terminal_prefill512".to_string(),
            kind: crate::contract_stage::kind::TERMINAL_PREFILL,
            inputs: Vec::new(),
            draft_cursor_lag: None,
            pending_token: None,
            state_rows_per_request: 1,
        },
    ]);
    let mut bg_long = mk_multi_chunk_lane(&conn, 2001, 0, &[("prefill2048", 0, 2048, false)], 0);
    bg_long.priority = RequestPriority::Background;
    let mut inter_term =
        mk_multi_chunk_lane(&conn, 2002, 1, &[("terminal_prefill512", 0, 350, true)], 0);
    inter_term.priority = RequestPriority::Interactive;
    let coexec_lanes = vec![bg_long, inter_term];
    let mut coexec_seen = FastU64Map::default();
    coexec_seen.insert(2001, 0);
    coexec_seen.insert(2002, 45);
    let mut rep_coexec = DpEpRankStepReport::default();
    rep_coexec.continuous = true;
    rep_coexec.ep_coexec_prefill_max_tokens = 512;
    let _ = coexec_serving.dp_ep_prefill_offers(
        &coexec_lanes,
        &refused,
        &refused,
        true,
        8_192,
        &mut coexec_seen,
        45,
        &mut rep_coexec,
    );
    let bg_coexec_idx = rep_coexec
        .coexec_prefill_candidates
        .iter()
        .position(|c| c.graph == "coexec_prefill256")
        .expect("Background coexec_prefill256 offer");
    let inter_coexec_idx = rep_coexec
        .coexec_prefill_candidates
        .iter()
        .position(|c| c.graph == "coexec_terminal_prefill512")
        .expect("Interactive coexec_terminal_prefill512 offer");
    assert!(
        !crate::dp_ep_schedule::coexec_candidate_is_interactive(&rep_coexec, bg_coexec_idx),
        "Background-only coexec_prefill256 must NOT have its interactive bit set"
    );
    assert!(
        crate::dp_ep_schedule::coexec_candidate_is_interactive(&rep_coexec, inter_coexec_idx),
        "Interactive coexec_terminal_prefill512 must have its interactive bit set"
    );
}
