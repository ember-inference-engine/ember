use super::*;
use std::sync::Arc;

mod self_test_join;
mod vision;

#[test]
fn spec_step_snapshot_partitions_keep_sparse_slot_generations() {
    let total_slots = (crate::dp_ep_spec_policy::MAX_INLINE_SPEC_LANES * 2) as i64;
    let slots = (0..total_slots).map(|n| (3 * n + 7, n + 1));
    let before: Vec<SpecStepSnapshot> = slots
        .clone()
        .filter(|&(_, generation)| generation % 4 != 0)
        .map(|(slot, generation)| {
            (
                slot,
                generation,
                generation as usize * 5,
                AcceptanceEstimate::observed(7, generation as usize % 8),
            )
        })
        .collect();
    let (inline, overflow) = before.split_at(crate::dp_ep_spec_policy::MAX_INLINE_SPEC_LANES);
    assert!(!overflow.is_empty());
    // Survivors and retirees interleave in `before`; each partition is
    // stable. Rollback sees the original, unpartitioned ready list.
    for partition in [Some(false), Some(true), None] {
        let mut prior = spec_step_snapshot_cursor(inline.iter().chain(overflow));
        for (slot, generation) in slots.clone() {
            if partition.is_some_and(|finished| finished != (generation % 3 == 0)) {
                continue;
            }
            assert_eq!(prior(slot, generation + 100), None);
            let expected = before
                .iter()
                .find(|entry| (entry.0, entry.1) == (slot, generation))
                .map(|entry| (entry.2, entry.3));
            assert_eq!(prior(slot, generation), expected);
        }
    }
}

pub(in crate::serve) fn dp4_world() -> Arc<RankWorld> {
    let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
        .expect("4-rank world");
    world
        .install_parallelism(
            ember_core::ParallelismContract::dp_ep(
                4,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpExpertLayout::Interleaved,
                false,
            )
            .expect("DP4-EP4 contract"),
        )
        .expect("install DP4-EP4");
    world
}

#[test]
fn dp_ep_single_prefill_prices_the_native_lane_that_runs() {
    use crate::dp_ep_schedule::{elect_dp_ep_prefill, ElectedDpEpPrefill};
    use crate::serve::sim4::sim::{sim_serving, SimConfig};
    use crate::serve::tests::{pair, pending_prefill_ladder, test_live};

    let world = dp4_world();
    let cfg = SimConfig {
        official_contract: true,
        ..SimConfig::default()
    };
    let serving = sim_serving(&cfg, 0, &world);
    let (_peer, conn) = pair();
    let lane = |graph: &str, tokens| {
        let mut lane = test_live(NetConn::new(conn.try_clone().unwrap()));
        lane.ids = vec![7; tokens].into();
        let mut state = pending_prefill_ladder(0, tokens);
        state.reports[0].graph = graph.into();
        state.reports[0].sample = graph.starts_with("terminal_");
        lane.prefill = Some(Box::new(state));
        lane
    };
    let report = |lanes: &[Live]| {
        let mut r = DpEpRankStepReport::default();
        r.continuous = true;
        r.prefill_candidates = serving.collect_dp_ep_prefill_candidates(lanes, &BTreeSet::new());
        r
    };

    // Both terminal windows exceed the packed query limit. Pricing the
    // queued 4096 instead of the runnable 3585 would win the world vote
    // over two 576-token encoder windows (115.0 vs 34.9 modeled ms).
    let reports = [
        report(&[
            lane("terminal_prefill4096", 3585),
            lane("terminal_prefill4096", 4096),
        ]),
        report(&[lane("prefill1024", 576)]),
        report(&[lane("prefill1024", 576)]),
        report(&[]),
    ];
    assert_eq!(
        elect_dp_ep_prefill(&reports, 0),
        Some(ElectedDpEpPrefill::Single {
            graph: "prefill1024".into(),
            capacity: 1024,
            complete: false,
            local_live_tokens: vec![0, 576, 576, 0],
        })
    );

    // An earlier, larger upcast must not inflate a later native offer.
    let mixed = report(&[lane("prefill1024", 576), lane("prefill4096", 128)]);
    assert!(mixed
        .prefill_candidates
        .iter()
        .any(|c| c.graph == "prefill4096" && c.native && c.tokens == 128));

    // Price only single-lane offers here. First establish that the signed
    // 512-token terminal rung really can bid for its 1024-token sibling.
    let terminal = [
        lane("terminal_prefill512", 500),
        lane("terminal_prefill1024", 480),
        lane("terminal_prefill1024", 1024),
    ];
    assert!(report(&terminal[..1])
        .prefill_candidates
        .iter()
        .any(|c| c.graph == "terminal_prefill1024" && !c.native && c.tokens == 500));

    // The first exact match displaces that upcast; the later full rung
    // waits. Only the second owner has work for the winning encoder graph.
    let reports = [
        report(&terminal),
        report(&[lane("prefill512", 512)]),
        report(&[]),
        report(&[]),
    ];
    assert!(reports[0]
        .prefill_candidates
        .iter()
        .any(|c| c.graph == "terminal_prefill1024" && c.native && c.tokens == 480));
    assert_eq!(
        elect_dp_ep_prefill(&reports, 0),
        Some(ElectedDpEpPrefill::Single {
            graph: "prefill512".into(),
            capacity: 512,
            complete: false,
            local_live_tokens: vec![0, 512, 0, 0],
        })
    );
}

#[test]
fn dp_ep_packed_offer_respects_signed_kind_and_shared_settings() {
    use crate::contract_stage::kind::TERMINAL_PREFILL;
    use crate::serve::tests::{
        pair, pending_prefill_ladder, replay_serving, test_live, transfer_graph,
    };

    const NATIVE: &str = "restore_named_prefill";
    const WIDE: &str = "terminal_packed_prefill4x512";
    const LARGER: &str = "terminal_packed_prefill8x1024";
    let mut serving = replay_serving(false, &[], false);
    serving.prefill_batch = PrefillBatch::Require;
    serving.prefill_batches = [(WIDE, 4, 512), (LARGER, 8, 1024)]
        .map(|(name, batch, tokens)| BatchGraph {
            name: name.into(),
            batch,
            tokens,
            max_query_tokens: tokens,
            encoder_twin: None,
            speculation_enabled: None,
        })
        .into();
    let (_peer, conn) = pair();
    let lanes = [2, 3].map(|budget| {
        let mut lane = test_live(NetConn::new(conn.try_clone().unwrap()));
        lane.budget = budget;
        lane.slot = budget as i64;
        lane.ids = vec![7; 32].into();
        let mut state = pending_prefill_ladder(0, 32);
        state.reports[0].graph = NATIVE.into();
        state.reports[0].sample = true;
        lane.prefill = Some(Box::new(state));
        lane
    });
    let refused = BTreeSet::new();
    // Each replacement of this scripted catalogue represents a different boot.
    let offer = |serving: &mut Serving| {
        serving.prefill_shared_sampling = packed_prefill::packed_graphs_bind_shared_sampling(
            &serving.prefill_batches,
            &serving.contracts.model.graphs,
        );
        serving.dp_ep_packed_prefill_report(&lanes, &refused, true)
    };
    serving.contracts.model.graphs.clear();
    assert!(
        !offer(&mut serving).has_any(),
        "empty catalog uses the name guard"
    );
    let mut larger = transfer_graph(LARGER, TERMINAL_PREFILL);
    larger.inputs.push(ember_core::ContractInput {
        name: "budget".into(),
        source: 25,
        indexing: 0,
        value_offset: 0,
        padding: 0,
        tensor: None,
    });
    serving.contracts.model.graphs = vec![
        transfer_graph(NATIVE, TERMINAL_PREFILL),
        transfer_graph(WIDE, TERMINAL_PREFILL),
        larger,
    ];
    let offers = offer(&mut serving);
    assert!(
        offers.trigger.is_none(),
        "a shared budget on the later wide candidate still separates sampling lanes"
    );
    assert_eq!(offers.for_graph(WIDE).unwrap().lane_indices, [0]);
    serving.contracts.model.graphs[2].inputs.clear();
    assert_eq!(offer(&mut serving).trigger.unwrap().lane_indices, [0, 1]);
}

const C64_PACKED_SHAPES: [(usize, usize); 10] = [
    (4, 512),
    (4, 1024),
    (8, 1024),
    (4, 2048),
    (8, 2048),
    (16, 2048),
    (4, 4096),
    (8, 4096),
    (16, 4096),
    (32, 4096),
];

pub(super) fn c64_packed_graphs() -> Vec<BatchGraph> {
    C64_PACKED_SHAPES
        .into_iter()
        .map(|(b, t)| BatchGraph {
            name: format!("terminal_packed_prefill{b}x{t}"),
            batch: b as u64,
            tokens: t as u64,
            max_query_tokens: BatchGraph::default_max_query_tokens(b as u64, t as u64),
            encoder_twin: Some(format!("packed_prefill{b}x{t}")),
            speculation_enabled: None,
        })
        .collect()
}

#[test]
fn dp_ep_cross_class_vote_serves_the_packed_owner_on_the_winning_single() {
    use crate::serve::sim4::{self, sim::SimConfig};
    use crate::serve::tests::{pair, pending_prefill_ladder, test_live};

    for batch_mode in [PrefillBatch::Require, PrefillBatch::Auto] {
        let world = dp4_world();
        std::thread::scope(|scope| {
            for (rank, windows) in [&[64, 64][..], &[128], &[128], &[]].into_iter().enumerate() {
                let world = Arc::clone(&world);
                scope.spawn(move || {
                    let cfg = SimConfig {
                        official_contract: true,
                        ..Default::default()
                    };
                    let mut serving = sim4::sim::sim_serving(&cfg, rank, &world);
                    serving.begin_wave(1);
                    serving.prefill_batch = batch_mode;
                    serving.prefill_batches = c64_packed_graphs();
                    let (_peer, conn) = pair();
                    let mut lanes: Vec<_> = windows
                        .iter()
                        .enumerate()
                        .map(|(slot, &n)| {
                            let mut lane = test_live(NetConn::new(conn.try_clone().unwrap()));
                            lane.slot = slot as i64;
                            lane.streaming = false;
                            lane.ids = vec![7; n].into();
                            let mut state = pending_prefill_ladder(0, n);
                            state.reports[0].graph = "prefill128".into();
                            state.reports[0].sample = true;
                            lane.prefill = Some(Box::new(state));
                            lane
                        })
                        .collect();
                    let hooks = sim4::Hooks {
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
                    sim4::with_hooks(hooks, || {
                        let mut refused = BTreeSet::new();
                        if rank == 0 && batch_mode == PrefillBatch::Auto {
                            for (continuous, cap) in [(false, 0), (true, 8192)] {
                                let mut report = DpEpRankStepReport::default();
                                let mut prefill_first_seen = prefill_select::FastU64Map::default();
                                let offers = serving.dp_ep_prefill_offers(
                                    &lanes,
                                    &refused,
                                    &refused,
                                    continuous,
                                    cap,
                                    &mut prefill_first_seen,
                                    0,
                                    &mut report,
                                );
                                assert!(offers.trigger.is_some());
                                assert!(report.packed_owner_native.is_none());
                            }
                        }
                        let mut prefill_first_seen = prefill_select::FastU64Map::default();
                        for step in 0..2 {
                            let mut report = DpEpRankStepReport::default();
                            let packed = serving.dp_ep_prefill_offers(
                                &lanes,
                                &refused,
                                &refused,
                                true,
                                0,
                                &mut prefill_first_seen,
                                step as u64,
                                &mut report,
                            );
                            report.continuous = true;
                            report.generation = 1;
                            let (d, plan) = world.dp_ep_agree_step(rank, report).unwrap();
                            let (graph, tokens) = match (step, batch_mode == PrefillBatch::Auto) {
                                (0, false) => ("prefill128", [0, 128, 128, 0]),
                                (0, true) => ("prefill128", [64, 128, 128, 0]),
                                (_, false) => ("terminal_packed_prefill4x512", [128, 0, 0, 0]),
                                (_, true) => ("prefill128", [64, 0, 0, 0]),
                            };
                            assert_eq!(d.graph, graph);
                            assert_eq!(d.local_live_tokens, tokens);
                            serving.launch_fingerprint = Some(d.fingerprint);
                            if plan.unwrap().is_idle_participant {
                                serving.launch_dp_ep_zero_live(&d.graph).unwrap();
                            } else if d.kind == DpEpStepKind::PackedPrefill {
                                serving
                                    .dp_ep_run_packed_prefill(
                                        &mut lanes,
                                        &d.graph,
                                        tokens[rank],
                                        &packed,
                                        &mut refused,
                                        PrefillSelectContext::continuous_with(
                                            &prefill_first_seen,
                                            (step + 1) as u64,
                                        ),
                                    )
                                    .unwrap();
                            } else {
                                serving
                                    .dp_ep_run_active_prefill_rung(
                                        &mut lanes,
                                        &d.graph,
                                        &mut refused,
                                        PrefillSelectContext::continuous_with(
                                            &prefill_first_seen,
                                            step as u64,
                                        ),
                                    )
                                    .unwrap();
                            }
                        }
                        assert!(refused.is_empty());
                        for lane in lanes {
                            assert!(lane.prefill.is_none());
                            assert_eq!(lane.out, [sim4::sim_token(lane.slot, 0)]);
                        }
                    });
                });
            }
        });
    }
}

#[test]
fn dp_ep_tightens_the_refilled_trigger_without_displacing_its_oldest_rows() {
    use crate::dp_ep_schedule::{elect_dp_ep_prefill, ElectedDpEpPrefill};
    use crate::serve::tests::{pair, pending_prefill_ladder, replay_serving, test_live};

    let mut serving = replay_serving(false, &[], false);
    serving.contracts.model.graphs.clear();
    serving.prefill_batch = PrefillBatch::Auto;
    serving.prefill_batches = c64_packed_graphs();
    let (_peer, conn) = pair();
    let mut lanes = Vec::new();
    for tokens in [128; 8].into_iter().chain([2048; 2]) {
        let mut lane = test_live(NetConn::new(conn.try_clone().unwrap()));
        lane.slot = lanes.len() as i64;
        lane.ids = vec![7; tokens].into();
        let mut state = pending_prefill_ladder(0, tokens);
        state.reports[0].graph = if tokens == 128 {
            "prefill128".into()
        } else {
            "terminal_prefill2048".into()
        };
        state.reports[0].sample = true;
        lane.prefill = Some(Box::new(state));
        lanes.push(lane);
    }

    // Closed waves still nominate the planner's long pair.
    let wide = "terminal_packed_prefill4x4096";
    let narrow = "terminal_packed_prefill8x1024";
    let closed = serving.dp_ep_packed_prefill_report(&lanes, &BTreeSet::new(), false);
    let planned = closed.trigger.unwrap();
    assert_eq!(planned.shape.graph, wide);
    assert_eq!(planned.lane_indices, [8, 9]);

    // After a first four-row refill, the old wide capture would again
    // take only the remaining short heads, not the long pair.
    let remaining = serving.dp_ep_packed_prefill_report(&lanes[4..], &BTreeSet::new(), true);
    assert_eq!(
        remaining.for_graph(wide).unwrap().lane_indices,
        [0, 1, 2, 3]
    );

    // At the first boundary 4x512 could advance the original four rows
    // more cheaply, but 8x1024 advances all eight at a higher token rate.
    for (round, (graph, rows, tokens)) in
        [(narrow, 8, 1024), (wide, 2, 4096)].into_iter().enumerate()
    {
        let offers = serving.dp_ep_packed_prefill_report(&lanes, &BTreeSet::new(), true);
        let mut reports = vec![DpEpRankStepReport::default(); 4];
        for report in &mut reports {
            report.continuous = true;
        }
        offers.write_report(&mut reports[0]);
        for hetero_cap in [0, 8192] {
            assert_eq!(
                elect_dp_ep_prefill(&reports, hetero_cap),
                Some(ElectedDpEpPrefill::Packed {
                    graph: graph.into(),
                    local_live_tokens: vec![tokens, 0, 0, 0],
                })
            );
        }
        if round == 0 {
            // The original offer remains executable. A sibling with two
            // long rows tips the fleet rate to a shared 8x2048 instead.
            assert_eq!(offers.for_graph(wide).unwrap().lane_indices, [0, 1, 2, 3]);
            let sibling = serving.dp_ep_packed_prefill_report(&lanes[8..], &BTreeSet::new(), true);
            sibling.write_report(&mut reports[1]);
            assert_eq!(
                elect_dp_ep_prefill(&reports, 0),
                Some(ElectedDpEpPrefill::Packed {
                    graph: "terminal_packed_prefill8x2048".into(),
                    local_live_tokens: vec![1024, 2048, 0, 0],
                })
            );
        }
        assert!(offers
            .for_graph(graph)
            .unwrap()
            .lane_indices
            .iter()
            .copied()
            .eq(0..rows));
        lanes.drain(..rows);
    }
    assert!(lanes.is_empty());
}

#[test]
fn dp_ep_packed_prefill_continuous_avoids_recipes159_width_tier_mix_poisoning() {
    use crate::serve::tests::{pair, pending_prefill_ladder, replay_serving, test_live};

    let mut serving = replay_serving(false, &[], false);
    serving.contracts.model.graphs.clear();
    serving.prefill_batch = PrefillBatch::Auto;
    serving.prefill_batches = [
        (2u64, 128u64, 256u64),
        (4, 128, 512),
        (8, 128, 1024),
        (16, 128, 1024),
        (16, 128, 2048),
        (8, 256, 2048),
        (4, 512, 2048),
        (2, 1024, 2048),
    ]
    .into_iter()
    .map(|(b, w, p)| BatchGraph {
        name: format!("packed-terminal-prefill-b{b}-w{w}-p{p}"),
        batch: b,
        tokens: p,
        max_query_tokens: w,
        encoder_twin: None,
        speculation_enabled: None,
    })
    .collect();

    let make_lanes = |toks: &[usize]| -> Vec<Live> {
        let (_peer, conn) = pair();
        toks.iter()
            .enumerate()
            .map(|(i, &tokens)| {
                let mut lane = test_live(NetConn::new(conn.try_clone().unwrap()));
                lane.slot = i as i64;
                lane.ids = vec![7; tokens].into();
                let mut state = pending_prefill_ladder(0, tokens);
                state.reports[0].graph = if tokens <= 128 {
                    "terminal_prefill128".into()
                } else {
                    "terminal_prefill1024".into()
                };
                state.reports[0].sample = true;
                lane.prefill = Some(Box::new(state));
                lane
            })
            .collect()
    };

    // 1. Short head + interleaved 900-tok turns: continuous refill keeps
    // lane 0 (80) first, pairs same-tier short turns so
    // `tighten_refilled_trigger` upgrades to `b8-w128-p1024` (7 lanes),
    // then wave 2 drains both 900-tok turns together in `b2-w1024-p2048`
    // (1,800 tok) — 2 waves total instead of 3.
    let mut lanes_short_head = make_lanes(&[80, 900, 80, 80, 80, 80, 80, 80, 900]);
    let wave1 = serving.dp_ep_packed_prefill_report(&lanes_short_head, &BTreeSet::new(), true);
    let trig1 = wave1.trigger.as_ref().expect("wave1 trigger");
    assert_eq!(trig1.shape.graph, "packed-terminal-prefill-b8-w128-p1024");
    assert_eq!(trig1.lane_indices, vec![0, 2, 3, 4, 5, 6, 7]);
    assert_eq!(trig1.shape.tokens, 560);
    for &idx in trig1.lane_indices.iter().rev() {
        lanes_short_head.remove(idx);
    }
    let wave2 = serving.dp_ep_packed_prefill_report(&lanes_short_head, &BTreeSet::new(), true);
    let trig2 = wave2.trigger.as_ref().expect("wave2 trigger");
    assert_eq!(trig2.shape.graph, "packed-terminal-prefill-b2-w1024-p2048");
    assert_eq!(trig2.lane_indices, vec![0, 1]);
    assert_eq!(trig2.shape.tokens, 1800);

    // 2. Long head (900) + 8 short turns + trailing 900-tok peer:
    // continuous refill pairs [0, 9] into `b2-w1024-p2048` (1,800 tok) on
    // wave 1 instead of mixing [0 (900), 1 (80)] and stranding index 9.
    let mut lanes_long_head = make_lanes(&[900, 80, 80, 80, 80, 80, 80, 80, 80, 900]);
    let wave1 = serving.dp_ep_packed_prefill_report(&lanes_long_head, &BTreeSet::new(), true);
    let trig1 = wave1.trigger.as_ref().expect("long-head wave1 trigger");
    assert_eq!(trig1.shape.graph, "packed-terminal-prefill-b2-w1024-p2048");
    assert_eq!(trig1.lane_indices, vec![0, 9]);
    assert_eq!(trig1.shape.tokens, 1800);
    for &idx in trig1.lane_indices.iter().rev() {
        lanes_long_head.remove(idx);
    }
    let wave2 = serving.dp_ep_packed_prefill_report(&lanes_long_head, &BTreeSet::new(), true);
    let trig2 = wave2.trigger.as_ref().expect("long-head wave2 trigger");
    assert_eq!(trig2.shape.graph, "packed-terminal-prefill-b8-w128-p1024");
    assert_eq!(trig2.lane_indices, vec![0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(trig2.shape.tokens, 640);

    // 3. Fixed-shape sibling piggyback intentionally fills paid `bg.batch`
    //    slots from `larger_peers` (already filtered by `bg.max_query_tokens`):
    //    on `b8-w256-p2048`, `[80, 80, 220, 220]` packs all 4 lanes `[0,1,2,3]`
    //    instead of stranding the two 220-tok lanes behind a `< 2` cutoff.
    let sibling_lanes = make_lanes(&[80, 80, 220, 220]);
    let sibling_offers =
        serving.dp_ep_packed_prefill_report(&sibling_lanes, &BTreeSet::new(), true);
    let w256 = sibling_offers
        .for_graph("packed-terminal-prefill-b8-w256-p2048")
        .expect("b8-w256-p2048 piggyback offer");
    assert_eq!(w256.lane_indices, vec![0, 1, 2, 3]);
    assert_eq!(w256.shape.tokens, 600);

    // 4. Legacy shape-derived C64 catalog stays on pure FIFO (zero blast radius).
    assert!(
        !crate::prefill_batch::PackedWidthTiers::build(&c64_packed_graphs()).any_multiple_tiers()
    );

    // 5. High-queue early exit (`N=512` lanes): precomputed tiers + early
    //    exit fill `b16-w128-p2048` cleanly without scanning past saturation.
    let wide_queue: Vec<usize> = (0..512)
        .map(|i| match i % 4 {
            0 | 1 => 80,
            2 => 400,
            _ => 900,
        })
        .collect();
    let wide_lanes = make_lanes(&wide_queue);
    let wide_offers = serving.dp_ep_packed_prefill_report(&wide_lanes, &BTreeSet::new(), true);
    let trig_wide = wide_offers.trigger.as_ref().expect("512-lane trigger");
    assert_eq!(
        trig_wide.shape.graph,
        "packed-terminal-prefill-b16-w128-p2048"
    );
    assert_eq!(trig_wide.lane_indices.len(), 16);
    assert!(trig_wide
        .lane_indices
        .iter()
        .all(|&idx| wide_queue[idx] == 80));
    assert_eq!(trig_wide.shape.tokens, 16 * 80);
}

#[test]
fn dp_ep_equal_token_rungs_sweep_skewed_owners_in_one_collective() {
    use crate::serve::sim4::{self, sim::SimConfig};
    use crate::serve::tests::{pair, pending_prefill_ladder, test_live};

    // A busy four-lane rank uses every token; its sibling uses only
    // 3/4 as many tokens but can require 8, 16 or 32 physical rows.
    let world = dp4_world();
    std::thread::scope(|scope| {
        for rank in 0..4 {
            let world = Arc::clone(&world);
            scope.spawn(move || {
                let cfg = SimConfig {
                    max_batch: 32,
                    terminal_prefill: true,
                    ..SimConfig::default()
                };
                let mut serving = sim4::sim::sim_serving(&cfg, rank, &world);
                serving.begin_wave(1);
                serving.prefill_batch = PrefillBatch::Auto;
                serving.prefill_batches = c64_packed_graphs();
                let hooks = sim4::Hooks {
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
                let (_server, conn) = pair();
                sim4::with_hooks(hooks, || {
                    for (b, t) in C64_PACKED_SHAPES {
                        let (rows, tokens) =
                            [(4, t / 4), (b, 3 * t / (4 * b)), (1, 48), (0, 0)][rank];
                        for sample in [false, true] {
                            let prefix = if sample { "terminal_" } else { "" };
                            let mut lives: Vec<_> = (0..rows)
                                .map(|slot| {
                                    let mut lane =
                                        test_live(NetConn::new(conn.try_clone().unwrap()));
                                    lane.streaming = false;
                                    lane.slot = slot as i64;
                                    lane.ids = vec![7; tokens].into();
                                    let mut state = pending_prefill_ladder(0, tokens);
                                    state.reports[0].graph = format!("{prefix}prefill1024");
                                    state.reports[0].sample = sample;
                                    lane.prefill = Some(Box::new(state));
                                    lane
                                })
                                .collect();
                            let mut refused = BTreeSet::new();
                            let mut report = DpEpRankStepReport::default();
                            report.generation = serving.generation;
                            let offers =
                                serving.dp_ep_packed_prefill_report(&lives, &refused, false);
                            offers.write_report(&mut report);
                            let (decision, plan) = world.dp_ep_agree_step(rank, report).unwrap();
                            assert_eq!(decision.kind, DpEpStepKind::PackedPrefill);
                            assert_eq!(decision.graph, format!("{prefix}packed_prefill{b}x{t}"));
                            assert_eq!(decision.local_live_tokens, [t, 3 * t / 4, 48, 0]);
                            serving.launch_fingerprint = Some(decision.fingerprint);
                            if plan.unwrap().is_idle_participant {
                                serving.launch_dp_ep_zero_live(&decision.graph).unwrap();
                            } else {
                                serving
                                    .dp_ep_run_packed_prefill(
                                        &mut lives,
                                        &decision.graph,
                                        decision.local_live_tokens[rank],
                                        &offers,
                                        &mut refused,
                                        PrefillSelectContext::closed(),
                                    )
                                    .unwrap();
                            }
                            for lane in lives {
                                assert!(
                                    lane.prefill.is_none(),
                                    "stranded slot {} on rank {rank}",
                                    lane.slot
                                );
                                let expected = sample.then(|| sim4::sim_token(lane.slot, 0));
                                assert_eq!(lane.out.as_slice(), expected.as_slice());
                            }
                        }
                    }
                });
            });
        }
    });
}

pub(in crate::serve) fn install_dsml_and_packed_masks(serving: &mut Serving) {
    let frontend = crate::chat_frontend::ChatFrontend::select(
        None,
        ember_core::dsml::BUILTIN_ASSISTANT_MARKER,
        Some(ember_core::dsml::BUILTIN_ENCODER_ASSET),
    );
    assert!(frontend.is_dsml(), "expected native DSML frontend");
    assert!(
        frontend.refusal().is_none(),
        "DSML frontend refused: {:?}",
        frontend.refusal()
    );
    serving.render.style = frontend.style;
    serving.chat = frontend;
    let layout = crate::packed_mask_contract::Layout {
        batch: 4,
        depth: 7,
        width: 8,
        words: serving.tokenizer.id_bound().div_ceil(32),
        drafts_va: 1024,
        mask_va: 4096,
    };
    serving.packed_masks = Some(
        crate::serve::mtp::packed_mask::PackedMasks::new(layout, Arc::clone(&serving.tokenizer))
            .expect("packed masks"),
    );
}

fn dsml_tool_request_body() -> Vec<u8> {
    serde_json::json!({
        "model": "deepseek-v4.1-flash",
        "messages": [{"role": "user", "content": "Check repo status."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run a shell command.",
                "parameters": {
                    "type": "object",
                    "properties": {"cmd": {"type": "string"}},
                    "required": ["cmd"]
                }
            }
        }],
        "tool_choice": "auto",
        "max_tokens": 8,
        "stream": false
    })
    .to_string()
    .into_bytes()
}

#[test]
fn dp_ep_width_one_spec_step_marks_a_waiting_dense_lane() {
    // A heterogeneous width-one speculative step is the same stall for a
    // ready dense lane as a fused speculative step: it did not run. Before
    // #998 the hetero arm did not advance the counter, so the next world
    // step was another speculative step instead of the due dense decode.
    assert_eq!(dense_wait_after_step(DenseWaitStep::Speculative, 1, 0), 1);
    assert_eq!(dense_wait_after_step(DenseWaitStep::SpecWidthOne, 1, 0), 1);
    assert_eq!(dense_wait_after_step(DenseWaitStep::SpecWidthOne, 1, 2), 3);
    // No ready dense lane: nothing waited, the count is unchanged.
    assert_eq!(dense_wait_after_step(DenseWaitStep::SpecWidthOne, 0, 2), 2);
    // A saturated count must stay positive: wrapping to 0 would clear the
    // due flag and starve the dense lane forever.
    assert_eq!(
        dense_wait_after_step(DenseWaitStep::SpecWidthOne, 1, usize::MAX),
        usize::MAX
    );
    assert_eq!(dense_wait_after_step(DenseWaitStep::Decode, 1, 3), 0);
}

#[test]
fn dp_ep_and_tp4_arm_signed_packed_dsml_masks_at_admission() {
    let dp_world = dp4_world();
    let tp_world = RankWorld::new(vec![0, 1, 2, 3]).expect("TP4 world");
    let cfg = crate::serve::sim4::sim::SimConfig {
        max_batch: 32,
        mtp: true,
        ..crate::serve::sim4::sim::SimConfig::default()
    };
    let body = dsml_tool_request_body();

    // A DP owner must carry the mask on both a continuous join and
    // an initial wave admission; its peers own different requests.
    let mut dp_serving = crate::serve::sim4::sim::sim_serving(&cfg, 0, &dp_world);
    dp_serving.defaults.top_p = 1.0;
    dp_serving.defaults.top_k = 0;
    install_dsml_and_packed_masks(&mut dp_serving);

    let (conn_one, _client_one) = crate::serve::tests::pair();
    let mut lives = Vec::new();
    let admitted_one = dp_serving
        .admit_one(
            conn_one.stream,
            "POST",
            "/v1/chat/completions",
            &body,
            "",
            0,
            &mut lives,
            false,
            None,
        )
        .expect("admit_one result");
    let BatchAdmission::Lane(lane_one) = admitted_one.expect("DP-EP admit_one lane") else {
        panic!("expected admitted lane from DP-EP admit_one");
    };
    assert!(
        lane_one.native.is_some(),
        "native DSML parser must remain active on DP-EP"
    );
    assert!(
        lane_one.needs_packed_mask(),
        "DP-EP admit_one lost the owner-local DSML mask"
    );

    let (mut conn_wave, _client_wave) = crate::serve::tests::pair();
    let prepared = prepare_batch_lane(
        &mut dp_serving,
        &mut conn_wave,
        "",
        &body,
        "/v1/chat/completions",
    )
    .expect("prepare DP-EP wave lane");
    let wave_lanes = dp_serving
        .admit_wave(vec![WaveCandidate {
            stamp: prepared.stamp,
            session: prepared.session,
            conn: conn_wave,
            req: prepared.req,
            input: prepared.input,
            reply: prepared.reply,
            ownership: PrefixOwnership::Batch {
                lane: 1,
                max_batch: cfg.max_batch,
                page_rebinding_measured: true,
            },
            page_base: dp_serving.pages_per_request(),
            enqueued_at: std::time::Instant::now(),
        }])
        .unwrap_or_else(|failure| panic!("DP-EP admit_wave failed: {:#}", failure.error));
    assert_eq!(wave_lanes.len(), 1);
    assert!(wave_lanes[0].native.is_some());
    assert!(
        wave_lanes[0].needs_packed_mask(),
        "DP-EP admit_wave lost the owner-local DSML mask"
    );

    // 2. TP4 control: with identical DSML + `packed_masks` on an MTP
    //    catalog, `admit_one` keeps arming the packed target mask.
    let mut tp_serving = crate::serve::sim4::sim::sim_serving(&cfg, 0, &tp_world);
    tp_serving.defaults.top_p = 1.0;
    tp_serving.defaults.top_k = 0;
    install_dsml_and_packed_masks(&mut tp_serving);
    let (conn_tp, _client_tp) = crate::serve::tests::pair();
    let mut tp_lives = Vec::new();
    let admitted_tp = tp_serving
        .admit_one(
            conn_tp.stream,
            "POST",
            "/v1/chat/completions",
            &body,
            "",
            0,
            &mut tp_lives,
            false,
            None,
        )
        .expect("TP4 admit_one result");
    let BatchAdmission::Lane(tp_lane) = admitted_tp.expect("TP4 admit_one lane") else {
        panic!("expected admitted lane from TP4 admit_one");
    };
    assert!(
        tp_lane.needs_packed_mask(),
        "TP4 admit_one must preserve split packed DSML masks"
    );
}

#[test]
fn dp_ep_continuous_join_bounds_dense_and_mtp_prefill_windows() {
    for mtp in [false, true] {
        let cfg = crate::serve::sim4::sim::SimConfig {
            mtp,
            ..Default::default()
        };
        let world = dp4_world();
        let mut serving = crate::serve::sim4::sim::sim_serving(&cfg, 0, &world);
        serving.admission_prefill_chunk = 1024;
        let (conn, _client) = crate::serve::tests::pair();
        let mut joins = VecDeque::from([DeferredDpEpJoin {
            payload: DeferredDpEpPayload::Raw(BatchRow {
                stream: conn.stream,
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                body: serde_json::to_vec(&serde_json::json!({
                    "messages": [{"role": "user", "content": "a b ".repeat(1500)}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "top_k": 0,
                    "min_p": 0.0,
                }))
                .unwrap(),
                headers: String::new(),
                enqueued_at: std::time::Instant::now(),
            }),
            _permit: None,
        }]);
        // An idle owner receiving a join in a running epoch, not an initial wave.
        let mut lives = Vec::new();
        crate::contract_stage::with_prefill_chunk_cap(Some(4096), || {
            assert_eq!(
                serving.admit_deferred_dp_ep_joins(&mut joins, &mut lives, &mut Vec::new()),
                1
            );
        });
        let lane = &lives[0];
        assert!(lane.ids.len() > serving.admission_prefill_chunk);
        let reports = if mtp {
            &lane
                .mtp_prefill
                .as_ref()
                .expect("MTP publisher ladder")
                .reports
        } else {
            &lane.prefill.as_ref().expect("dense ladder").reports
        };
        let mut covered = 0;
        for report in reports.iter().filter(|r| r.graph.starts_with("prefill")) {
            assert_eq!(report.prompt_start, covered);
            assert!(report.prompt_end - report.prompt_start <= serving.admission_prefill_chunk);
            covered = report.prompt_end;
        }
        assert_eq!(covered, lane.ids.len());
    }
}

#[test]
fn dp_ep_settle_retires_spec_lane_at_context_limit_instead_of_looping() {
    let dp_world = dp4_world();
    let cfg = crate::serve::sim4::sim::SimConfig {
        max_batch: 4,
        ..crate::serve::sim4::sim::SimConfig::default()
    };
    let mut serving = crate::serve::sim4::sim::sim_serving(&cfg, 0, &dp_world);
    let (conn, client) = crate::serve::tests::pair();
    let mut live = crate::serve::tests::test_live(conn);
    // Simulate a speculative lane whose prompt + accepted tokens reached
    // `context_tokens` (consumed == 16 == context_tokens) while output
    // budget still has remaining tokens (`max_new_tokens = 32`).
    let (mut sidecar, _) = crate::serve::tests::mtp_seam_lane(1, 12, 66, 32, 16);
    sidecar.lane.consumed = 16;
    sidecar.lane.pending = Some(66);
    assert!(sidecar.lane.remaining(&sidecar.limits) > 0);
    assert!(!sidecar.lane.is_finished());
    live.mtp = Some(sidecar);
    live.prefill = None;
    live.mtp_prefill = None;
    live.done = false;

    let mut lives = vec![live];
    let mut first_error = None;
    serving.settle_and_grow_dp_ep_lanes(&mut lives, &mut first_error);
    assert!(
        lives.is_empty(),
        "context-exhausted DP-EP spec lane must retire cleanly instead of spinning zero-live"
    );
    assert!(first_error.is_none(), "unexpected error: {first_error:?}");
    let reply = crate::serve::tests::read_reply(client);
    assert!(
        reply.contains("\"finish_reason\":\"length\""),
        "retired context-limit spec lane must emit finish_reason=length: {reply}"
    );
}

#[test]
fn wide_transfer_credit_excludes_idle_anchor_even_without_ring_mutation() {
    use crate::serve::continuations::PinBasis;
    use crate::serve::snapshot_overflow::SnapshotOverflow;
    use crate::serve::tests::{pooled_hit_serving, store_pooled_entry};

    for span in [1, 1024, 1025] {
        let mut serving = pooled_hit_serving(16, 9 + span);
        serving.slot_lo = 10;
        if span > 1 {
            serving.overflow = Some(SnapshotOverflow::new(2, 2, 4096, &[], 64).unwrap());
        }
        drop(store_pooled_entry(
            &mut serving,
            vec![7; 32],
            10,
            32,
            4,
            crate::prefix_cache::StateArm::Dense,
        ));
        let count = |s: &Serving| s.count_wide_rebalance_available_tx_rows(&[], None);
        assert_eq!(count(&serving), span as usize);
        let chain = serving.cached[0].chain.as_ref().unwrap();
        let key = (chain.domain(), *chain.hashes().last().unwrap());
        serving
            .continuations
            .create_or_append(
                &serde_json::json!({
                    "name": "wide-tx",
                    "messages": [{"role": "user", "content": "prefix"}],
                    "pinned": true,
                }),
                None,
                "",
                "",
                serving.cache_now_ms(),
                |_, _, _, _, _| PinBasis {
                    token_count: 32,
                    pin_keys: vec![key],
                },
            )
            .unwrap();
        assert_eq!(count(&serving), span as usize - 1);
        serving.reserved_snapshots.insert(10);
        assert_eq!(count(&serving), span as usize - 1);
        serving
            .continuations
            .delete("wide-tx", "", serving.cache_now_ms())
            .unwrap();
        assert_eq!(count(&serving), span as usize - 1);
        serving.reserved_snapshots.remove(&10);
        assert_eq!(count(&serving), span as usize);
    }
}

#[test]
fn router_idle_pages_follow_pin_replacement_and_reader_release() {
    use crate::serve::tests::{pooled_hit_serving, store_pooled_entry};
    let mut serving = pooled_hit_serving(16, 16);
    for (slot, span) in [(2, 32), (1, 64)] {
        drop(store_pooled_entry(
            &mut serving,
            vec![slot as u32; span],
            slot,
            span,
            8,
            crate::prefix_cache::StateArm::Dense,
        ));
    }
    let pin = |idx: usize| {
        let chain = serving.cached[idx].chain.as_ref().unwrap();
        Arc::new(std::collections::HashSet::from([(
            chain.domain(),
            *chain.hashes().last().unwrap(),
        )]))
    };
    let mut memo = IdlePrefixPages::default();
    assert_eq!(memo.get(&serving.cached, None), 6);
    let first = pin(0);
    assert_eq!(memo.get(&serving.cached, Some(Arc::clone(&first))), 2);
    assert_eq!(memo.get(&serving.cached, Some(first)), 2);
    assert_eq!(memo.get(&serving.cached, Some(pin(1))), 4);
    assert_eq!(memo.get(&serving.cached, None), 6);
    let key = memo.ring;
    serving
        .resident_chain_index
        .ensure_synced(&serving.cached, 16);
    serving
        .cached
        .mutate_metadata_at(0, &mut serving.resident_chain_index, |e| {
            e.last_active_ms += 1
        });
    assert_eq!(memo.get(&serving.cached, None), 6);
    assert_eq!(memo.ring, key);
    serving
        .cached
        .mutate_metadata_at(0, &mut serving.resident_chain_index, |e| e.claim_reader());
    assert_eq!(memo.get(&serving.cached, None), 2);
    serving
        .cached
        .mutate_metadata_at(0, &mut serving.resident_chain_index, |e| {
            e.release_reader();
        });
    assert_eq!(memo.get(&serving.cached, None), 6);
}

#[test]
fn reclaimable_idle_prefix_pages_excludes_in_use_and_live_subtree_ancestors() {
    let pool = ember_core::PagePool::new(64);
    let mk_entry = |slot: i64, parent: Option<i64>, pages: usize, in_use: bool| {
        let lease = pool.lease(pages).expect("lease");
        let mut entry = crate::serve::tests::cached(&[1, 2, 3, 4], slot, 0, pages);
        entry.lease = Some(lease);
        entry.in_use = in_use;
        entry.link = Some(super::super::cache::ChainLink {
            parent,
            reply: false,
            stored_alloc: 0,
            stored_turns: 0,
            had_child: false,
            shared_or_forked: false,
            reused: false,
        });
        entry
    };
    let mut ring = std::collections::VecDeque::new();
    // Root (slot 1, 10 pages, idle) -> Child A (slot 2, 5 pages, in_use) pins both!
    // Root (slot 3, 8 pages, idle) -> Child B (slot 4, 6 pages, idle) both reclaimable!
    ring.push_back(mk_entry(1, None, 10, false));
    ring.push_back(mk_entry(2, Some(1), 5, true));
    ring.push_back(mk_entry(3, None, 8, false));
    ring.push_back(mk_entry(4, Some(3), 6, false));
    assert_eq!(
        super::super::cache::idle_cached_reclaimable_pages_fast(&ring),
        14
    );
    // Once Child A releases `in_use`, all 29 pages become reclaimable.
    ring[1].in_use = false;
    assert_eq!(
        super::super::cache::idle_cached_reclaimable_pages_fast(&ring),
        29
    );
}

#[test]
fn reclaimable_idle_prefix_pages_matches_legacy_oracle_on_duplicates_chains_and_large_rings() {
    let pool = ember_core::PagePool::new(4096);
    let legacy_oracle = |cached: &std::collections::VecDeque<CachedPrefix>| -> usize {
        let mut blocked = super::super::cache::slots_with_live_subtree(cached);
        if blocked.is_empty() {
            cached
                .iter()
                .filter_map(|e| e.lease.as_ref().map(ember_core::PageLease::len))
                .sum()
        } else {
            blocked.sort_unstable();
            cached
                .iter()
                .filter(|e| blocked.binary_search(&e.slot).is_err())
                .filter_map(|e| e.lease.as_ref().map(ember_core::PageLease::len))
                .sum()
        }
    };
    let mk = |slot: i64, parent: Option<i64>, pages: usize, in_use: bool| {
        let lease = pool.lease(pages).expect("lease");
        let mut entry = crate::serve::tests::cached(&[1, 2, 3, 4], slot, 0, pages);
        entry.lease = Some(lease);
        entry.in_use = in_use;
        entry.link = Some(super::super::cache::ChainLink {
            parent,
            reply: false,
            stored_alloc: 0,
            stored_turns: 0,
            had_child: false,
            shared_or_forked: false,
            reused: false,
        });
        entry
    };

    // Case 1: duplicate slot where one copy is idle and the other is `in_use`,
    // plus an orphaned parent link and a 3-hop pinned chain.
    let mut ring = std::collections::VecDeque::new();
    ring.push_back(mk(5, None, 7, false));
    ring.push_back(mk(5, None, 3, true));
    ring.push_back(mk(10, None, 4, false));
    ring.push_back(mk(11, Some(10), 6, false));
    ring.push_back(mk(12, Some(11), 2, true));
    ring.push_back(mk(20, Some(999), 8, false));
    assert_eq!(
        super::super::cache::idle_cached_reclaimable_pages_fast(&ring),
        legacy_oracle(&ring)
    );
    assert_eq!(
        super::super::cache::idle_cached_reclaimable_pages_fast(&ring),
        8
    );

    // Case 2: 512-entry mixed chain ring with periodic pinned leaves.
    let mut big = std::collections::VecDeque::with_capacity(512);
    for i in 0..512i64 {
        let parent = if i % 4 == 0 { None } else { Some(i - 1) };
        let in_use = i % 16 == 15;
        big.push_back(mk(i, parent, 2, in_use));
    }
    assert_eq!(
        super::super::cache::idle_cached_reclaimable_pages_fast(&big),
        legacy_oracle(&big)
    );
}

#[test]
fn bounded_in_progress_prevents_giant_convoy_while_finishing_near_complete_tails() {
    use super::prefill_select::{
        select_best_native_prefill_lane, PrefillSelectContext,
        DP_EP_PREFILL_FINISH_THROUGH_MAX_TOKENS,
    };
    use crate::serve::tests::{pair, pending_prefill_ladder, test_live};
    use crate::serve::{SharedHeadKey, StateArm};

    let (_peer, conn) = pair();
    let mk_chunks = |uid: u64, slot: i64, chunks: usize, next: usize| -> Live {
        let total = chunks * 4_096;
        let mut lane = test_live(NetConn::new(conn.try_clone().unwrap()));
        lane.lane_uid = uid;
        lane.slot = slot;
        lane.ids = vec![7; total].into();
        let mut st = pending_prefill_ladder(0, total);
        let mut reports = Vec::with_capacity(chunks + 1);
        let mut init = pending_prefill_ladder(0, 1).reports.pop().unwrap();
        init.graph = "init1".into();
        init.prompt_start = 0;
        init.prompt_end = 0;
        init.sample = false;
        init.sequence = 1;
        reports.push(init);
        for i in 0..chunks {
            let is_last = i + 1 == chunks;
            let mut r = pending_prefill_ladder(i * 4_096, (i + 1) * 4_096)
                .reports
                .pop()
                .unwrap();
            r.graph = if is_last {
                "terminal_prefill4096".into()
            } else {
                "prefill4096".into()
            };
            r.prompt_start = i * 4_096;
            r.prompt_end = (i + 1) * 4_096;
            r.sample = is_last;
            r.sequence = (i + 2) as i64;
            reports.push(r);
        }
        st.reports = reports;
        st.next = next;
        lane.prefill = Some(Box::new(st));
        lane
    };

    // 1. A 134k giant (33 chunks, chunk 1 already done -> in_progress=true,
    //    remaining = 131,072 > 8,192) must yield to a shorter 3-chunk (12,288-tok)
    //    unstarted turn under SRPT instead of monopolizing 32 waves.
    let giant = mk_chunks(1, 0, 33, 2); // remaining = 32 * 4096 = 131,072
    let medium = mk_chunks(2, 1, 3, 1); // remaining = 3 * 4096 = 12,288
    let mut first_seen = prefill_select::FastU64Map::default();
    first_seen.insert(1, 10);
    first_seen.insert(2, 10);
    let lanes = vec![giant, medium];
    assert_eq!(
        select_best_native_prefill_lane(
            &lanes,
            "prefill4096",
            PrefillSelectContext::continuous_with(&first_seen, 20),
        ),
        Some(1),
        "in-progress 131k giant must yield to unstarted 12k turn under SRPT"
    );

    // 2. An active shared-head pioneer (32k) also preempts the 131k in-progress giant.
    let mut pioneer = mk_chunks(3, 2, 8, 1);
    pioneer.shared_head_pioneer = Some(SharedHeadKey {
        boundary: 16_384,
        digest: 0xCAFE,
        arm: StateArm::Dense,
        reasoning_expected: false,
    });
    first_seen.insert(3, 19);
    let lanes_pio = vec![mk_chunks(1, 0, 33, 2), pioneer];
    assert_eq!(
        select_best_native_prefill_lane(
            &lanes_pio,
            "prefill4096",
            PrefillSelectContext::continuous_with(&first_seen, 20),
        ),
        Some(1),
        "active shared-head pioneer must preempt 131k in-progress giant"
    );

    // 3. A finishing in-progress lane (<= 8,192 remaining tokens = 2 chunks)
    //    STILL finishes straight through ahead of even a starved unstarted turn.
    assert_eq!(DP_EP_PREFILL_FINISH_THROUGH_MAX_TOKENS, 8_192);
    let finishing = mk_chunks(4, 3, 3, 2); // remaining = 2 * 4096 = 8,192
    let starved_other = mk_chunks(5, 4, 4, 1); // wait = 40 >= 32
    first_seen.insert(4, 19);
    first_seen.insert(5, 0);
    let lanes_finish = vec![starved_other, finishing];
    assert_eq!(
        select_best_native_prefill_lane(
            &lanes_finish,
            "prefill4096",
            PrefillSelectContext::continuous_with(&first_seen, 40),
        ),
        Some(1),
        "nearly-done (<=8192 tok) in-progress lane must finish straight through"
    );

    // 4. Two equal-remaining giants keep the already-started one running
    //    (in_progress tie-breaker prevents chunk-by-chunk ping-pong).
    let started_giant = mk_chunks(6, 5, 17, 2); // remaining = 16 * 4096 = 65,536, in_progress=true
    let unstarted_giant = mk_chunks(7, 6, 16, 1); // remaining = 16 * 4096 = 65,536, in_progress=false
    first_seen.insert(6, 10);
    first_seen.insert(7, 10);
    let lanes_eq = vec![unstarted_giant, started_giant];
    assert_eq!(
        select_best_native_prefill_lane(
            &lanes_eq,
            "prefill4096",
            PrefillSelectContext::continuous_with(&first_seen, 20),
        ),
        Some(1),
        "equal-remaining in-progress giant keeps continuity without thrashing"
    );
}

#[test]
fn progress_credit_clears_giant_starvation_latch_while_guaranteeing_bounded_cadence() {
    use super::prefill_select::{
        credit_progressed_prefill_lanes, snapshot_aged_prefill_cursors,
        DP_EP_PREFILL_PROGRESS_COOLDOWN_STEPS,
    };
    use crate::dp_ep_schedule::DP_EP_PREFILL_STARVE_STEPS;
    use crate::serve::tests::{pair, pending_prefill_ladder, test_live};

    let (_peer, conn) = pair();
    let mk_two_chunk = |uid: u64, slot: i64| -> Live {
        let mut lane = test_live(NetConn::new(conn.try_clone().unwrap()));
        lane.lane_uid = uid;
        lane.slot = slot;
        lane.ids = vec![7; 8_192].into();
        let mut st = pending_prefill_ladder(0, 8_192);
        let mut r0 = pending_prefill_ladder(0, 4_096).reports.pop().unwrap();
        r0.graph = "prefill4096".into();
        r0.prompt_start = 0;
        r0.prompt_end = 4_096;
        r0.sample = false;
        r0.sequence = 1;
        let mut r1 = pending_prefill_ladder(4_096, 8_192).reports.pop().unwrap();
        r1.graph = "terminal_prefill4096".into();
        r1.prompt_start = 4_096;
        r1.prompt_end = 8_192;
        r1.sample = true;
        r1.sequence = 2;
        st.reports = vec![r0, r1];
        st.next = 0;
        lane.prefill = Some(Box::new(st));
        lane
    };

    let mut lives = vec![
        mk_two_chunk(10, 0), // starved giant that will execute chunk 1 (next 0->1)
        mk_two_chunk(11, 1), // starved peer that sits out this wave
        mk_two_chunk(12, 2), // starved giant that runs in-place coexec subchunk (prompt_start 0->512)
        mk_two_chunk(13, 3), // fresh lane (wait=5 < cooldown_floor) that runs chunk 1
        mk_two_chunk(14, 4), // starved lane that completes prefill completely
    ];
    let mut first_seen = prefill_select::FastU64Map::default();
    let offer_step = 50u64;
    first_seen.insert(10, 5); // wait = 45
    first_seen.insert(11, 5); // wait = 45
    first_seen.insert(12, 5); // wait = 45
    first_seen.insert(13, 45); // wait = 5 (unstarved)
    first_seen.insert(14, 5); // wait = 45

    let mut aged = Vec::new();
    snapshot_aged_prefill_cursors(&lives, &first_seen, offer_step, &mut aged);
    assert_eq!(aged.len(), 4, "fresh lane 13 must not be in aged snapshot");

    // Simulate wave execution at offer_step -> new_epoch_step = 51:
    lives[0].prefill.as_mut().unwrap().next = 1; // native chunk completed
    lives[2].prefill.as_mut().unwrap().reports[0].prompt_start = 512; // coexec subchunk
    lives[3].prefill.as_mut().unwrap().next = 1; // fresh lane chunk
    lives[4].prefill = None; // completed prefill

    let new_step = offer_step + 1;
    credit_progressed_prefill_lanes(&lives, &aged, &mut first_seen, new_step);

    let expected_wait =
        u64::from(DP_EP_PREFILL_STARVE_STEPS) - DP_EP_PREFILL_PROGRESS_COOLDOWN_STEPS;
    assert_eq!(
        new_step - first_seen[&10],
        expected_wait,
        "progressed giant drops to cooldown wait (< STARVE_STEPS) so packed/short waves drain"
    );
    assert_eq!(
        new_step - first_seen[&12],
        expected_wait,
        "in-place coexec/CP subchunk progress must also earn cooldown credit"
    );
    assert_eq!(
        new_step - first_seen[&11],
        46,
        "non-progressed starved peer must keep aging uninterrupted"
    );
    assert_eq!(
        new_step - first_seen[&13],
        6,
        "unstarved lane wait must not be altered"
    );
    assert!(
        !first_seen.contains_key(&14),
        "lane completing prefill must be removed cleanly"
    );
}

#[test]
fn continuous_packed_prefill_prioritizes_starved_high_slot_lanes_and_prevents_single_preemption() {
    use super::prefill_select::PrefillSelectContext;
    use crate::dp_ep_schedule::{
        elect_dp_ep_prefill, ElectedDpEpPrefill, DP_EP_PREFILL_STARVE_STEPS,
    };
    use crate::serve::tests::{pair, pending_prefill_ladder, replay_serving, test_live};
    use crate::serve::{SharedHeadKey, StateArm};

    let mut serving = replay_serving(false, &[], false);
    serving.contracts.model.graphs.clear();
    serving.prefill_batch = PrefillBatch::Auto;
    serving.prefill_batches = [
        (4u64, 128u64, 512u64),
        (8, 256, 2048),
        (8, 512, 4096),
        (4, 1024, 4096),
        (2, 2048, 4096),
    ]
    .into_iter()
    .map(|(b, w, p)| BatchGraph {
        name: format!("packed-terminal-prefill-b{b}-w{w}-p{p}"),
        batch: b,
        tokens: p,
        max_query_tokens: w,
        encoder_twin: None,
        speculation_enabled: None,
    })
    .collect();

    let (_peer, conn) = pair();
    let mk_term = |uid: u64, slot: i64, toks: usize| -> Live {
        let mut lane = test_live(NetConn::new(conn.try_clone().unwrap()));
        lane.lane_uid = uid;
        lane.slot = slot;
        lane.ids = vec![7; toks].into();
        let mut state = pending_prefill_ladder(0, toks);
        state.reports[0].graph = if toks <= 512 {
            "terminal_prefill512".into()
        } else {
            "terminal_prefill2048".into()
        };
        state.reports[0].sample = true;
        lane.prefill = Some(Box::new(state));
        lane
    };

    // Low slots 0..8 hold brand-new 300-tok turns (wait=0); high slots 8..16 hold
    // 8 STARVED 300-tok turns (wait=45 >= 32). Priority-ordered continuous packed
    // prefill MUST pack high slots 8..16 first (max_wait=45) so `single_rescue_preempts_packed`
    // never tears an 8-lane packed wave down to a 1-lane single prefill!
    let mut lanes = Vec::new();
    let mut first_seen = prefill_select::FastU64Map::default();
    let epoch_step = 50u64;
    for i in 0..16usize {
        let uid = 100 + i as u64;
        lanes.push(mk_term(uid, i as i64, 300));
        first_seen.insert(uid, if i < 8 { epoch_step } else { 5 });
    }
    let ctx = PrefillSelectContext::continuous_with(&first_seen, epoch_step);
    let offers = serving.dp_ep_packed_prefill_report_with_ctx(&lanes, &BTreeSet::new(), true, ctx);
    let trig = offers.trigger.as_ref().expect("packed trigger");
    assert_eq!(trig.shape.graph, "packed-terminal-prefill-b8-w512-p4096");
    assert_eq!(
        trig.lane_indices,
        vec![8, 9, 10, 11, 12, 13, 14, 15],
        "starved high-slot lanes must pack ahead of brand-new low-slot lanes"
    );

    // Verify lockstep election chooses the 8-lane packed wave rather than
    // preempting onto a 1-lane single prefill!
    let mut reports = vec![DpEpRankStepReport::default(); 4];
    for r in &mut reports {
        r.continuous = true;
        r.prefill_epoch_step = epoch_step;
    }
    offers.write_report(&mut reports[0]);
    reports[0].packed_prefill_max_wait = 45;
    reports[0].prefill_candidates.push(DpEpPrefillCandidate {
        graph: "terminal_prefill512".into(),
        capacity: 512,
        tokens: 300,
        complete: true,
        native: true,
    });
    reports[0].prefill_candidate_waits.push(45);
    assert!(reports[0].packed_prefill_max_wait >= DP_EP_PREFILL_STARVE_STEPS);
    assert_eq!(
        elect_dp_ep_prefill(&reports, 8192),
        Some(ElectedDpEpPrefill::Packed {
            graph: "packed-terminal-prefill-b8-w512-p4096".into(),
            local_live_tokens: vec![2400, 0, 0, 0],
        }),
        "starved packed wave (max_wait=45) must beat 1-lane single preemption"
    );

    // Also verify mixed-tier: 2 fresh 1,800-tok turns in low slots 0..2 (wait=0,
    // 3,600 tokens) plus 4 starved 400-tok turns in slots 2..6 (wait=40, 1,600
    // tokens) -> the 4 starved turns beat the higher-token fresh cohort cleanly
    // (`lane_indices=[2,3,4,5]`, exact-fit `b4-w1024-p4096`).
    let mut mixed = vec![
        mk_term(200, 0, 1800),
        mk_term(201, 1, 1800),
        mk_term(202, 2, 400),
        mk_term(203, 3, 400),
        mk_term(204, 4, 400),
        mk_term(205, 5, 400),
    ];
    let mut mixed_seen = prefill_select::FastU64Map::default();
    mixed_seen.insert(200, epoch_step);
    mixed_seen.insert(201, epoch_step);
    for uid in 202..=205 {
        mixed_seen.insert(uid, 10);
    }
    let mixed_ctx = PrefillSelectContext::continuous_with(&mixed_seen, epoch_step);
    let mixed_offers =
        serving.dp_ep_packed_prefill_report_with_ctx(&mixed, &BTreeSet::new(), true, mixed_ctx);
    let mixed_trig = mixed_offers.trigger.as_ref().expect("mixed trigger");
    assert_eq!(
        mixed_trig.shape.graph,
        "packed-terminal-prefill-b4-w1024-p4096"
    );
    assert_eq!(mixed_trig.lane_indices, vec![2, 3, 4, 5]);

    // And an active shared-head pioneer at high slot 5 (wait=0) packs ahead of
    // non-pioneer fresh turns of the same tier when unstarved!
    for uid in 202..=205 {
        mixed_seen.insert(uid, epoch_step);
    }
    mixed[5].shared_head_pioneer = Some(SharedHeadKey {
        boundary: 256,
        digest: 0xBEEF,
        arm: StateArm::Dense,
        reasoning_expected: false,
    });
    // Add 6 more fresh 400-tok turns so only 8 of 10 fit in b8-w512-p4096.
    for extra in 0..6usize {
        let uid = 210 + extra as u64;
        mixed.push(mk_term(uid, (6 + extra) as i64, 400));
        mixed_seen.insert(uid, epoch_step);
    }
    let pio_ctx = PrefillSelectContext::continuous_with(&mixed_seen, epoch_step);
    let pio_offers =
        serving.dp_ep_packed_prefill_report_with_ctx(&mixed, &BTreeSet::new(), true, pio_ctx);
    let pio_trig = pio_offers.trigger.as_ref().expect("pioneer trigger");
    assert!(
        pio_trig.lane_indices.contains(&5),
        "active shared-head pioneer at high slot must be included in packed cohort: {:?}",
        pio_trig.lane_indices
    );
}

#[test]
fn multi_wave_swarm_drains_short_turns_via_packed_prefill_without_giant_convoy_lockup() {
    use super::prefill_select::{
        credit_progressed_prefill_lanes, select_best_native_prefill_lane,
        snapshot_aged_prefill_cursors, PrefillSelectContext,
    };
    use crate::dp_ep_schedule::{elect_dp_ep_prefill, ElectedDpEpPrefill};
    use crate::serve::tests::{pair, pending_prefill_ladder, replay_serving, test_live};

    let mut serving = replay_serving(false, &[], false);
    serving.contracts.model.graphs.clear();
    serving.prefill_batch = PrefillBatch::Auto;
    serving.prefill_batches = [(8u64, 512u64, 4096u64), (4, 1024, 4096), (2, 2048, 4096)]
        .into_iter()
        .map(|(b, w, p)| BatchGraph {
            name: format!("packed-terminal-prefill-b{b}-w{w}-p{p}"),
            batch: b,
            tokens: p,
            max_query_tokens: w,
            encoder_twin: None,
            speculation_enabled: None,
        })
        .collect();

    let (_peer, conn) = pair();
    let mk_giant = |uid: u64, slot: i64, chunks: usize| -> Live {
        let total = chunks * 4_096;
        let mut lane = test_live(NetConn::new(conn.try_clone().unwrap()));
        lane.lane_uid = uid;
        lane.slot = slot;
        lane.ids = vec![7; total].into();
        let mut st = pending_prefill_ladder(0, total);
        st.reports = (0..chunks)
            .map(|i| {
                let is_last = i + 1 == chunks;
                let mut r = pending_prefill_ladder(i * 4_096, (i + 1) * 4_096)
                    .reports
                    .pop()
                    .unwrap();
                r.graph = if is_last {
                    "terminal_prefill4096".into()
                } else {
                    "prefill4096".into()
                };
                r.prompt_start = i * 4_096;
                r.prompt_end = (i + 1) * 4_096;
                r.sample = is_last;
                r.sequence = (i + 1) as i64;
                r
            })
            .collect();
        st.next = 0;
        lane.prefill = Some(Box::new(st));
        lane
    };
    let mk_short = |uid: u64, slot: i64, toks: usize| -> Live {
        let mut lane = test_live(NetConn::new(conn.try_clone().unwrap()));
        lane.lane_uid = uid;
        lane.slot = slot;
        lane.ids = vec![7; toks].into();
        let mut st = pending_prefill_ladder(0, toks);
        st.reports[0].graph = "terminal_prefill512".into();
        st.reports[0].sample = true;
        lane.prefill = Some(Box::new(st));
        lane
    };

    // Start at epoch_step = 32 with ONE starved 134k giant (33 chunks, wait=32)
    // plus 16 returning <512-tok turns arriving in slots 1..17 (wait=0).
    // Wave 0 rescues Chunk 1 of the giant -> progress credit drops giant wait to
    // 24 (< 32) -> Waves 1 and 2 IMMEDIATELY pack all 16 short turns in TWO
    // 8-lane `packed-terminal-prefill-b8-w512-p4096` waves instead of stalling
    // 32 consecutive waves behind the giant!
    let mut lives = Vec::new();
    let mut first_seen = prefill_select::FastU64Map::default();
    let mut epoch_step = 32u64;
    lives.push(mk_giant(1, 0, 33));
    first_seen.insert(1, 0); // giant wait = 32 (starved!)
    for i in 0..16usize {
        let uid = 100 + i as u64;
        lives.push(mk_short(uid, (i + 1) as i64, 300));
        first_seen.insert(uid, epoch_step);
    }

    let refused = BTreeSet::new();
    let mut aged = Vec::new();
    let mut packed_waves = 0usize;
    let mut short_completed_at: Vec<u64> = Vec::new();
    let mut giant_chunks_run = 0usize;

    for wave in 0..12u64 {
        let mut reports = vec![DpEpRankStepReport::default(); 4];
        for r in &mut reports {
            r.continuous = true;
            r.prefill_epoch_step = epoch_step;
        }
        let packed_offers = serving.dp_ep_prefill_offers(
            &lives,
            &refused,
            &refused,
            true,
            8192,
            &mut first_seen,
            epoch_step,
            &mut reports[0],
        );
        let elected = elect_dp_ep_prefill(&reports, 8192).expect("elected prefill");
        let offer_step = epoch_step;
        epoch_step += 1;
        snapshot_aged_prefill_cursors(&lives, &first_seen, offer_step, &mut aged);
        match elected {
            ElectedDpEpPrefill::Packed { graph, .. } => {
                packed_waves += 1;
                let cohort = packed_offers.for_graph(&graph).expect("cohort");
                for &idx in &cohort.lane_indices {
                    lives[idx].prefill = None;
                    short_completed_at.push(wave);
                }
            }
            ElectedDpEpPrefill::Single { graph, .. } => {
                let ctx = PrefillSelectContext::continuous_with(&first_seen, offer_step);
                let idx =
                    select_best_native_prefill_lane(&lives, &graph, ctx).expect("native lane");
                let st = lives[idx].prefill.as_mut().expect("prefill state");
                st.next += 1;
                if st.next >= st.reports.len() {
                    lives[idx].prefill = None;
                }
                if lives[idx].lane_uid == 1 {
                    giant_chunks_run += 1;
                }
            }
        }
        credit_progressed_prefill_lanes(&lives, &aged, &mut first_seen, epoch_step);
    }

    assert_eq!(
        short_completed_at.len(),
        16,
        "all 16 returning <512-tok turns must finish cleanly"
    );
    assert_eq!(
        packed_waves, 2,
        "all 16 <512-tok turns must drain in exactly 2 8-lane PackedPrefill waves"
    );
    assert!(
        short_completed_at.iter().all(|&w| w <= 2),
        "all 16 short turns must complete by wave 2 (got {:?}), not after a 32-wave giant convoy!",
        short_completed_at
    );
    assert_eq!(
        giant_chunks_run, 10,
        "after short turns drain in 2 packed waves, giant immediately resumes running every wave"
    );
}

#[test]
fn predict_dp_ep_next_packed_cohort_matches_wave_k_plus_1_with_priority_ctx_and_multi_chunk() {
    use crate::serve::dp_ep_wave::prefill_select::tests::mk_multi_chunk_lane;
    use crate::serve::sim4::sim::{sim_serving, SimConfig};
    use crate::serve::tests::pair;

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
    let refused = BTreeSet::new();

    // Exceed `c64_packed_graphs()` max batch so cohort 1 saturates the widest
    // packed graph and leaves waiting lanes for cohort 2.
    let max_packed_batch = serving
        .prefill_batches
        .iter()
        .map(|g| g.batch as usize)
        .max()
        .unwrap_or(16);
    let burst_len = max_packed_batch + 4;
    let mut burst: Vec<Live> = (0..burst_len)
        .map(|i| {
            mk_multi_chunk_lane(
                &conn,
                100 + i as u64,
                i as i64,
                &[("prefill128", 0, 64 + (i % 8) * 4, true)],
                0,
            )
        })
        .collect();
    let offers_w1 = serving.dp_ep_packed_prefill_report(&burst, &refused, true);
    let c1 = offers_w1
        .trigger
        .as_ref()
        .expect("burst exceeding max packed batch must trigger cohort 1");
    assert!(
        c1.lane_indices.len() >= 2 && c1.lane_indices.len() + 2 <= burst.len(),
        "cohort 1 ({}) must leave >= 2 remaining waiting lanes out of {} for cohort 2",
        c1.lane_indices.len(),
        burst.len()
    );

    // Legacy `predict_next_packed_cohort` scanning only `c1.lane_indices` returns None
    // on terminal cohorts; `predict_dp_ep_next_packed_cohort` predicts cohort 2 across
    // all remaining waiting lanes in `burst`.
    assert!(
        serving
            .predict_next_packed_cohort(&burst, &c1.lane_indices, &c1.lane_indices)
            .is_none(),
        "legacy self-only predictor misses remaining waiting lanes on terminal cohorts"
    );
    let predicted = serving
        .predict_dp_ep_next_packed_cohort(&burst, &c1.lane_indices, &refused, true)
        .expect("full-queue predictor must predict cohort 2 for remaining 4 waiting lanes");

    // Advance cohort 1's lanes to done-prefill and verify wave 2's real
    // `dp_ep_packed_prefill_report` produces the EXACT same graph and lane windows!
    for &idx in &c1.lane_indices {
        burst[idx].prefill = None;
    }
    let offers_w2 = serving.dp_ep_packed_prefill_report(&burst, &refused, true);
    let c2 = offers_w2
        .trigger
        .as_ref()
        .expect("remaining 4 lanes must trigger cohort 2");
    let want_windows: Vec<(usize, usize, usize)> = c2
        .lane_indices
        .iter()
        .map(|&idx| {
            let rep = &burst[idx].prefill.as_ref().unwrap().reports[0];
            (idx, rep.prompt_start, rep.prompt_end)
        })
        .collect();
    assert_eq!(predicted.graph, c2.shape.graph);
    assert_eq!(
        predicted.lane_windows, want_windows,
        "predicted cohort 2 must match wave 2 dp_ep_packed_prefill_report bit-for-bit"
    );

    // Priority-ordered continuous wave (`PrefillSelectContext::continuous_with`):
    // high-slot starved lanes rank ahead of fresh low-slot lanes, and wave k's
    // prediction with `ctx.next_epoch()` matches wave k+1's real priority-ordered
    // `dp_ep_packed_prefill_report_with_ctx` bit-for-bit!
    let mut prio_burst: Vec<Live> = (0..burst_len)
        .map(|i| {
            mk_multi_chunk_lane(
                &conn,
                300 + i as u64,
                i as i64,
                &[("prefill128", 0, 64 + ((burst_len - i) % 8) * 4, true)],
                0,
            )
        })
        .collect();
    let mut first_seen: prefill_select::FastU64Map<u64> = prefill_select::FastU64Map::default();
    for (i, lane) in prio_burst.iter().enumerate() {
        // High-slot tail lanes arrived much earlier (`seen = 0`) than fresh low-slot lanes (`seen = 40`).
        let seen = if i >= burst_len - 4 { 0 } else { 40 };
        first_seen.insert(lane.lane_uid, seen);
    }
    let ctx_w1 = PrefillSelectContext::continuous_with(&first_seen, 45);
    let p_offers_w1 =
        serving.dp_ep_packed_prefill_report_with_ctx(&prio_burst, &refused, true, ctx_w1);
    let pc1 = p_offers_w1
        .trigger
        .as_ref()
        .expect("priority burst wave 1 must trigger");
    let pred_p = serving
        .predict_dp_ep_next_packed_cohort_with_ctx(
            &prio_burst,
            &pc1.lane_indices,
            &refused,
            true,
            ctx_w1.next_epoch(),
        )
        .expect("priority-ordered predictor must predict cohort 2");
    for &idx in &pc1.lane_indices {
        prio_burst[idx].prefill = None;
    }
    let p_offers_w2 = serving.dp_ep_packed_prefill_report_with_ctx(
        &prio_burst,
        &refused,
        true,
        ctx_w1.next_epoch(),
    );
    let pc2 = p_offers_w2
        .trigger
        .as_ref()
        .expect("priority burst wave 2 must trigger");
    let want_prio_windows: Vec<(usize, usize, usize)> = pc2
        .lane_indices
        .iter()
        .map(|&idx| {
            let rep = &prio_burst[idx].prefill.as_ref().unwrap().reports[0];
            (idx, rep.prompt_start, rep.prompt_end)
        })
        .collect();
    assert_eq!(pred_p.graph, pc2.shape.graph);
    assert_eq!(
        pred_p.lane_windows, want_prio_windows,
        "priority-ordered cohort 2 prediction must match wave 2 dp_ep_packed_prefill_report_with_ctx bit-for-bit"
    );

    // Multi-chunk 2-rung lanes: advancing rung 0 predicts rung 1 (`[64..128)`),
    // including aged progress-cooldown parity under `PrefillSelectContext`.
    let multi: Vec<Live> = (0..4usize)
        .map(|i| {
            mk_multi_chunk_lane(
                &conn,
                200 + i as u64,
                i as i64,
                &[("prefill128", 0, 64, false), ("prefill128", 64, 128, true)],
                0,
            )
        })
        .collect();
    let multi_pred = serving
        .predict_dp_ep_next_packed_cohort(&multi, &[0, 1, 2, 3], &refused, true)
        .expect("multi-chunk lanes must predict rung 1 cohort");
    assert_eq!(
        multi_pred.lane_windows,
        vec![(0, 64, 128), (1, 64, 128), (2, 64, 128), (3, 64, 128)]
    );

    // Refused graph exclusion: blacklisting the predicted graph prevents stale prearming.
    let mut refused_multi = BTreeSet::new();
    refused_multi.insert(multi_pred.graph.clone());
    let after_refusal =
        serving.predict_dp_ep_next_packed_cohort(&multi, &[0, 1, 2, 3], &refused_multi, true);
    assert!(
        after_refusal
            .as_ref()
            .is_none_or(|p| p.graph != multi_pred.graph),
        "refused graph must never be predicted for next-cohort lookahead"
    );

    // A four-row graph must choose between four waiting 96-token tails
    // and two 64-token tails whose preceding chunks are still in flight.
    // Charging those chunks again would evict both advancing lanes.
    serving.prefill_batches.truncate(1);
    let mut competing: Vec<_> = (0..6)
        .map(|i| {
            let advancing = i >= 4;
            let end = if advancing { 128 } else { 160 };
            mk_multi_chunk_lane(
                &conn,
                400 + i,
                i as i64,
                &[("prefill128", 0, 64, false), ("prefill128", 64, end, true)],
                usize::from(!advancing),
            )
        })
        .collect();
    let seen = prefill_select::FastU64Map::default();
    let ctx = PrefillSelectContext::continuous_with(&seen, 1);
    let predicted = serving
        .predict_dp_ep_next_packed_cohort_with_ctx(&competing, &[4, 5], &refused, true, ctx)
        .expect("predict the four shortest tails");
    for lane in &mut competing[4..] {
        lane.prefill.as_mut().unwrap().next += 1;
    }
    let actual = serving
        .dp_ep_packed_prefill_report_with_ctx(&competing, &refused, true, ctx)
        .trigger
        .expect("the advanced lanes fit the next cohort");
    assert_eq!(actual.lane_indices, [0, 1, 4, 5]);
    assert_eq!(predicted.graph, actual.shape.graph);
    assert_eq!(
        predicted.lane_windows,
        [(0, 64, 160), (1, 64, 160), (4, 64, 128), (5, 64, 128)]
    );
}

#[test]
fn packed_only_waves_age_unselected_native_lanes() {
    use crate::dp_ep_schedule::DP_EP_PREFILL_STARVE_STEPS;
    use crate::serve::dp_ep_wave::prefill_select::tests::mk_multi_chunk_lane;
    use crate::serve::sim4::sim::{sim_serving, SimConfig};
    use crate::serve::tests::pair;
    use crate::serve::PrefillBatch;
    use std::collections::BTreeSet;

    let world = dp4_world();
    let cfg = SimConfig {
        official_contract: true,
        ..Default::default()
    };
    let mut serving = sim_serving(&cfg, 0, &world);
    serving.begin_wave(1);
    serving.prefill_batch = PrefillBatch::Auto;
    serving.prefill_batches = c64_packed_graphs();
    serving.prefill_batches.truncate(1); // Only 4x512: the long lane cannot piggyback.
    let (_peer, conn) = pair();
    let mut lanes = vec![
        mk_multi_chunk_lane(&conn, 301, 0, &[("prefill2048", 0, 2048, false)], 0),
        mk_multi_chunk_lane(&conn, 302, 1, &[("prefill128", 0, 64, true)], 0),
        mk_multi_chunk_lane(&conn, 303, 2, &[("prefill128", 0, 64, true)], 0),
    ];
    let refused = BTreeSet::new();
    let mut first_seen = prefill_select::FastU64Map::default();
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
    assert!(report.prefill_candidates.is_empty());

    // Once packing drains, the long lane has waited through a full
    // starvation interval and must beat a newly arrived shorter turn.
    lanes.truncate(1);
    lanes.push(mk_multi_chunk_lane(
        &conn,
        304,
        1,
        &[("prefill2048", 0, 1200, false)],
        0,
    ));
    let epoch = 10 + u64::from(DP_EP_PREFILL_STARVE_STEPS);
    let mut report = DpEpRankStepReport::default();
    serving.dp_ep_prefill_offers(
        &lanes,
        &refused,
        &refused,
        true,
        0,
        &mut first_seen,
        epoch,
        &mut report,
    );
    let pos = report
        .prefill_candidates
        .iter()
        .position(|c| c.graph == "prefill2048")
        .unwrap();
    assert_eq!(
        report.prefill_candidate_waits[pos],
        DP_EP_PREFILL_STARVE_STEPS
    );
    assert_eq!(report.prefill_candidates[pos].tokens, 2048);
    let ctx = PrefillSelectContext::continuous_with(&first_seen, epoch);
    assert_eq!(
        super::prefill_select::select_best_native_prefill_lane(&lanes, "prefill2048", ctx),
        Some(0)
    );
}
