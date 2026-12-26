//! Dense lookahead: the pooled session-cache successor, the join fence, and pooled spec page boundaries.
use super::*;

/// The fold's four-rank claim: the pooled page rule and the policy width
/// are computed on every rank, so the plan must turn them into one launch.
/// Four ranks hold the same pooled lane under `--session-cache on`, every
/// report allows the successor, the same plan names one `decode1` prefetch
/// on slot 0, and all four enter that launch with one identity and release.
/// A rank whose verdict differed would enter a launch its peers do not
/// (the #464 class); the plan's ANDed prefetch is what keeps that entry from
/// existing.
#[test]
fn four_ranks_agree_on_one_pooled_session_cache_prefetch() {
    use crate::launch_plan::{plan_step, LaunchKind, UNTAGGED_GENERATION};
    use ember_cuda::LaunchIdentity;

    const RANKS: usize = 4;
    let world =
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
            .expect("a four-rank test world");
    let model = lookahead_model();
    let mut reports = Vec::new();
    let mut fingerprints = Vec::new();
    for rank in 0..RANKS {
        let mut serving = replay_serving(false, &[], false);
        serving.world = true;
        serving.rank = rank;
        serving.generation = 30;
        serving.page_tokens = 128;
        serving.session_cache = true;
        serving.kv_pool = Some(PagePool::new(8));
        serving.decode_wave = DecodeWave::Cover;
        serving.contracts.model = model.clone();
        // A CPU replay has no CUDA session; this is the completion table a
        // device would publish (two frames and `frame_index`).
        serving.test_lookahead_session = Some((2, true));
        let mut live = pooled_session_lane(&mut serving, 253);
        let exhausted = serving.grow_planned_decode_pages(&mut live);
        assert!(exhausted.is_empty(), "rank {rank}: the boundary fits");
        fingerprints.push(
            serving
                .wave_fingerprint(&live)
                .expect("the cohort price is a boot constant"),
        );
        let report = serving.plan_report(&live, &[], 1, false, &exhausted);
        assert!(
            report.prefetch_allowed,
            "rank {rank}: the pooled session-cache report allows the successor"
        );
        let refs: Vec<&Live> = live.iter().collect();
        assert_eq!(
            serving.dense_lookahead_refusal(&refs, "decode1"),
            None,
            "rank {rank}: no refusal remains under the session cache"
        );
        assert_eq!(report.prefetch_graph.as_deref(), Some("decode1"));
        reports.push(report);
    }
    assert!(
        fingerprints.windows(2).all(|pair| pair[0] == pair[1]),
        "every rank votes the same cohort shape: {fingerprints:?}"
    );
    let plan = plan_step(&reports);
    let prefetch = plan.prefetch.as_ref().expect("one planned successor");
    assert_eq!(&*prefetch.graph, "decode1");
    assert_eq!(prefetch.slots, vec![0]);
    let launches = plan.launches(|width| decode_graph_for(&model, width));
    assert_eq!(
        launches
            .iter()
            .filter(|launch| launch.kind == LaunchKind::Prefetch)
            .count(),
        1,
        "one successor launch: {launches:?}"
    );
    assert_eq!(
        launches.len(),
        2,
        "one decode group and its successor: {launches:?}"
    );
    assert_eq!(plan.generation, 30);
    assert!(
        !untagged_cohort_in_world(RANKS, plan.generation),
        "the prefetch belongs to the tagged wave"
    );
    assert_ne!(plan.generation, UNTAGGED_GENERATION);
    // Every rank enters the plan's prefetch with the same identity — the
    // same graph, the same ordinal (all four entered the same ordered
    // launches) and the same cohort shape — and the barrier releases.
    let gate = world.gate();
    let shape = fingerprints[0];
    let identity = LaunchIdentity::new(plan.generation, 1, &prefetch.graph);
    std::thread::scope(|scope| {
        for rank in 0..RANKS {
            let gate = std::sync::Arc::clone(&gate);
            scope.spawn(move || {
                gate.wait(rank, identity, shape)
                    .expect("the planned successor is one launch on every rank")
            });
        }
    });
    assert!(!gate.is_aborted(), "the agreed launch pairs");
    assert!(world.abort_reason().is_none());
}

/// The page-crossing boundary is the fold's only remaining refusal under a
/// pooled session-cache boot, and it is a world fact: one rank whose lane
/// would need a third page reports `prefetch_allowed = false`, and the plan
/// drops the successor on all four ranks. Every rank then enters the same
/// decode entry, so no rank stages a launch its peers do not — the entry
/// that cannot pair (the #464 class) never exists.
#[test]
fn one_ranks_page_crossing_drops_the_prefetch_for_the_world() {
    use crate::launch_plan::{plan_step, LaunchKind};

    const RANKS: usize = 4;
    let model = lookahead_model();
    let mut reports = Vec::new();
    for rank in 0..RANKS {
        let mut serving = replay_serving(false, &[], false);
        serving.world = true;
        serving.rank = rank;
        serving.generation = 30;
        serving.page_tokens = 128;
        serving.session_cache = true;
        serving.kv_pool = Some(PagePool::new(8));
        serving.decode_wave = DecodeWave::Cover;
        serving.contracts.model = model.clone();
        serving.test_lookahead_session = Some((2, true));
        // Rank 3's lane has committed one step more: its successor writes
        // token 256 and needs the page this boundary has not grown.
        let steps = if rank == 3 { 254 } else { 253 };
        let mut live = pooled_session_lane(&mut serving, steps);
        let exhausted = serving.grow_planned_decode_pages(&mut live);
        assert!(exhausted.is_empty(), "rank {rank}: the boundary fits");
        let report = serving.plan_report(&live, &[], 1, false, &exhausted);
        assert_eq!(
            report.prefetch_allowed,
            rank != 3,
            "rank {rank}: only the page-crossing boundary refuses"
        );
        let refs: Vec<&Live> = live.iter().collect();
        assert_eq!(
            serving.dense_lookahead_refusal(&refs, "decode1"),
            (rank == 3).then_some("a pooled lane grows its page table at this boundary"),
            "rank {rank}: the pooled successor horizon is the only refusal"
        );
        reports.push(report);
    }
    let plan = plan_step(&reports);
    assert!(
        plan.prefetch.is_none(),
        "one rank's page crossing removes the successor for the world"
    );
    assert!(
        reports[3].lanes.values().all(|lane| !lane.prefetch),
        "the page-crossing rank reports no prefetchable lane"
    );
    assert!(
        reports[..3]
            .iter()
            .all(|report| report.lanes.values().all(|lane| lane.prefetch)),
        "the other ranks would prefetch on their own"
    );
    let launches: Vec<_> = plan
        .launches(|width| decode_graph_for(&model, width))
        .into_iter()
        .filter(|launch| launch.kind == LaunchKind::Decode)
        .collect();
    assert_eq!(
        launches.len(),
        1,
        "every rank still launches the decode step"
    );
}

/// The acceptance trace: one pooled lane under `--session-cache on` at the
/// widths replay 6 ran, the real report and plan at each boundary, and the
/// production schedule over a stub backend. The successor is planned on
/// every boundary except the page crossing, and the stub records the
/// prefetch *before* the drain. Run with `--nocapture` to read the line.
#[test]
fn the_session_cache_boundary_trace_plans_a_successor_prefetch() {
    let model = lookahead_model();
    let mut serving = replay_serving(false, &[], false);
    serving.generation = 30;
    serving.page_tokens = 128;
    serving.session_cache = true;
    serving.kv_pool = Some(PagePool::new(8));
    serving.decode_wave = DecodeWave::Cover;
    serving.contracts.model = model.clone();
    serving.test_lookahead_session = Some((2, true));
    let mut live = pooled_session_lane(&mut serving, 250);
    let mut planned = 0usize;
    let mut refused = 0usize;
    let mut order = Vec::new();
    for step in 0..6u64 {
        let exhausted = serving.grow_planned_decode_pages(&mut live);
        assert!(exhausted.is_empty(), "step {step}: the pool funds the step");
        let report = serving.plan_report(&live, &[], step, false, &exhausted);
        let plan = crate::launch_plan::plan_step(&[report]);
        match plan.prefetch.as_ref() {
            Some(prefetch) => {
                assert_eq!(&*prefetch.graph, "decode1");
                assert_eq!(prefetch.slots, vec![0]);
                planned += 1;
                if order.is_empty() {
                    // The stub backend runs the same loop production does,
                    // with the plan's decision, and records where the
                    // successor is enqueued relative to the drain. It owns
                    // its own lane: `Live` is not cloneable.
                    let mut stub_serving = replay_serving(false, &[], false);
                    stub_serving.kv_pool = Some(PagePool::new(8));
                    let stub_live = pooled_session_lane(&mut stub_serving, 250);
                    let mut backend = FakeDenseBackend::new(stub_serving, stub_live);
                    run_dense_schedule(&mut backend, 1, true).expect("one planned dense step");
                    order = backend.order.clone();
                }
            }
            None => refused += 1,
        }
        // The commit this boundary would run: one token per lane.
        live[0].steps = live[0].steps.saturating_add(1);
    }
    assert_eq!(
        order,
        vec![
            DenseStepAction::Launch(0),
            DenseStepAction::Prefetch,
            DenseStepAction::Drain(0),
        ],
        "the successor is enqueued before the drain"
    );
    assert_eq!((planned, refused), (5, 1), "5 of 6 boundaries prefetch");
    serve_out!(
        "[ trace ] --session-cache on pooled cover lane: {planned} planned successor launches, \
             {refused} page-crossing refusal over 6 boundaries; stub schedule {order:?}"
    );
}

/// The #508 vote-barrier abort, at the decision that produces it
/// (`#504` GAP497: "rank 3 waiting at wave 4 entry 1244 'vote'; rank states:
/// rank 0/1/2 at wave 4 entry 1243 'decode16'"). Fails on `ee0a9bd8`;
/// passes once the fence is `boundary_fences_join`.
///
/// `admission_join_active` is a rank-local sample of a live shared counter.
/// The wave loop assigns it at the top of this rank's iteration, before the
/// blocking boundary rendezvous, from `WorldAdmission::pending_joins()` —
/// which the front mutates asynchronously — and from this rank's own
/// `joining` vector. Its only *local* consumer was the boundary fence,
/// which took and discarded the armed successor; the same file forbids
/// exactly that when a live lane reads the launch (`prefill_joiner_turns`:
/// the fenced launch has already advanced the device pending page, so the
/// next decode would consume the discarded step's token). The plan ANDs the
/// *prefetch* half of the flag (`launch_plan::plan_prefetch`), so the world
/// agrees there is no successor this boundary; but the rank that was fenced
/// no longer had a step in flight, so it voted and launched synchronously
/// (gate entries) while its peers only drained (none). The next barrier then
/// paired one rank's entry against nothing and the 30 s deadline poisoned
/// the gate.
///
/// The guard below is the shipped `boundary_fences_join`; the wave loop is
/// not reachable from a CPU replay, so the test calls the same function the
/// loop does. Its `lives == 0` term keeps every rank's armed successor on a
/// boundary with a live lane, which is what makes the four entry lists
/// agree.
#[test]
fn a_join_sample_on_one_rank_must_not_shift_the_worlds_boundary_entries() {
    use crate::launch_plan::plan_step;

    const RANKS: usize = 4;
    let model = lookahead_model();
    let mut ranks = Vec::new();
    let mut reports = Vec::new();
    for rank in 0..RANKS {
        let mut serving = replay_serving(false, &[], false);
        serving.world = true;
        serving.rank = rank;
        serving.generation = 30;
        serving.page_tokens = 128;
        serving.session_cache = true;
        serving.kv_pool = Some(PagePool::new(8));
        serving.decode_wave = DecodeWave::Cover;
        serving.contracts.model = model.clone();
        serving.test_lookahead_session = Some((2, true));
        let mut live = pooled_session_lane(&mut serving, 253);
        // The #508 A/B arm: `ignore_eos`, so a drain waits first and issues
        // its successor after the wait.
        for lane in live.iter_mut() {
            lane.eos = EosPolicy::new(true, 0);
        }
        let exhausted = serving.grow_planned_decode_pages(&mut live);
        assert!(
            exhausted.is_empty(),
            "rank {rank}: the boundary funds the page"
        );
        // The front announced the cohort between rank 3's sample of
        // `pending_joins()` and its peers' (`docs/324` §7 / `docs/370` §4:
        // the inputs are sampled before the blocking boundary call).
        serving.admission_join_active = rank == 3;
        let report = serving.plan_report(&live, &[], 1, false, &exhausted);
        assert_eq!(
            report.prefetch_allowed,
            rank != 3,
            "rank {rank}: only the rank whose sample saw the announcement vetoes the successor"
        );
        // The successor every rank armed at the previous boundary.
        serving.dense_inflight = Some(armed_successor(live[0].slot));
        ranks.push((serving, live));
        reports.push(report);
    }
    let plan = plan_step(&reports);
    assert!(
        plan.prefetch.is_none(),
        "the world ANDs the join veto: no rank arms a successor this boundary"
    );

    // The boundary each rank then runs: the loop's guard, then
    // `decode_step`'s choice between the drain and a synchronous launch
    // (`decode_step_ready`), whose first entry is the cohort vote when this
    // rank's fingerprint is not the memo.
    let entries: Vec<Vec<&'static str>> = ranks
        .iter_mut()
        .map(|(serving, live)| {
            if boundary_fences_join(
                serving.admission_join_active,
                serving.dense_inflight.is_some(),
                live.len(),
            ) {
                serving.fence_all_inflight();
            }
            let Some(inflight) = serving.dense_inflight.as_ref() else {
                let mut out = Vec::new();
                let fingerprint = serving.wave_fingerprint(live).expect("the cohort price");
                if serving.launch_fingerprint != Some(fingerprint) {
                    out.push("vote");
                }
                out.extend(
                    dense_step_schedule(1, plan.prefetch.is_some())
                        .into_iter()
                        .filter_map(|action| match action {
                            DenseStepAction::Launch(_) => Some("Launch"),
                            DenseStepAction::Prefetch => Some("Prefetch"),
                            DenseStepAction::Drain(_) => None,
                        }),
                );
                return out;
            };
            let refs: Vec<&Live> = live.iter().collect();
            let facts = DenseDrainFacts {
                lanes: live.len(),
                pending_page_lane: live.iter().any(|lane| lane.eos != EosPolicy::default()),
                verify: crate::logits_gather::verify_enabled(),
                covers: inflight.covers(&refs),
            };
            let order = dense_drain_schedule(dense_prefetch_first(&facts));
            if plan.prefetch.is_some() && order.contains(&DenseDrainAction::Prefetch) {
                vec!["Prefetch"]
            } else {
                Vec::new()
            }
        })
        .collect();
    assert!(
        entries.windows(2).all(|window| window[0] == window[1]),
        "one rank's join sample shifts the world's gate entries: {entries:?}. The rank that \
             sampled the announcement drops the armed successor and takes a 'vote'/'Launch' its \
             peers do not; the next barrier pairs that entry against nothing and the launch gate \
             expires (the #508 vote-barrier abort). A rank-local fence is not a world decision."
    );
    assert!(
        ranks
            .iter()
            .all(|(serving, _)| serving.dense_inflight.is_some()),
        "an armed successor may not be discarded while a live lane reads it (docs/324 §7, \
             serve.rs:32882-32898): the fenced launch has already advanced the device pending \
             page, so the next decode would consume the discarded step's token"
    );
}

/// The join fence's decision boundaries: it may drop the armed successor
/// only when the join sample says one is coming **and** no live lane reads
/// the launch. A live lane keeps it (the sibling `prefill_joiner_turns`
/// rule); no sample or no launch means there is nothing to fence.
#[test]
fn the_join_fence_needs_an_empty_live_set_and_an_armed_launch() {
    assert!(boundary_fences_join(true, true, 0));
    assert!(
        !boundary_fences_join(true, true, 1),
        "a live lane reads the armed successor"
    );
    assert!(
        !boundary_fences_join(false, true, 0),
        "no join to make room for"
    );
    assert!(!boundary_fences_join(true, false, 0), "nothing is armed");
}

/// Two running lanes are a lookahead width, and a continuous join on that
/// wave must refuse the prefetch: the join's prefill stages the same inputs
/// a prefetched step reads.
#[test]
fn a_join_refuses_the_dense_lookahead_at_a_two_lane_width() {
    let mut facts = prefetch_facts();
    facts.lanes = 2;
    assert_eq!(
        dense_lookahead_verdict(&facts),
        None,
        "two running lanes are a default prefetch width"
    );
    facts.join_active = true;
    assert_eq!(
        dense_lookahead_verdict(&facts),
        Some("a continuous join is pending or prefilling")
    );
}

/// The prefetch still refuses every fact it cannot use. These are the
/// unchanged package requirements, not a companion-lane requirement.
#[test]
fn the_prefetch_predicate_still_refuses_unusable_package_facts() {
    let cases: [(DenseLookaheadFacts, &str); 15] = [
        (
            DenseLookaheadFacts {
                lanes: 0,
                ..prefetch_facts()
            },
            "no live lane",
        ),
        (
            DenseLookaheadFacts {
                join_active: true,
                ..prefetch_facts()
            },
            "a continuous join is pending or prefilling",
        ),
        (
            DenseLookaheadFacts {
                has_session: false,
                ..prefetch_facts()
            },
            "no CUDA session",
        ),
        (
            DenseLookaheadFacts {
                groups: 2,
                ..prefetch_facts()
            },
            "the decode policy stages more than one launch",
        ),
        (
            DenseLookaheadFacts {
                frames: Some(1),
                ..prefetch_facts()
            },
            "the completion table has one frame",
        ),
        (
            DenseLookaheadFacts {
                frames: None,
                ..prefetch_facts()
            },
            "no completion_records layout",
        ),
        (
            DenseLookaheadFacts {
                frame_index: false,
                ..prefetch_facts()
            },
            "no frame_index buffer",
        ),
        (
            DenseLookaheadFacts {
                pending_state_view: false,
                ..prefetch_facts()
            },
            "the decode graph has no pending-token state view",
        ),
        (
            DenseLookaheadFacts {
                consumes_pending_page: false,
                ..prefetch_facts()
            },
            "the decode graph does not consume the pending page",
        ),
        (
            DenseLookaheadFacts {
                hosts_pending_input: true,
                ..prefetch_facts()
            },
            "the decode graph hosts the pending token as an input",
        ),
        (
            DenseLookaheadFacts {
                logprob_lane: true,
                ..prefetch_facts()
            },
            "a lane requests logprobs",
        ),
        (
            DenseLookaheadFacts {
                grammar_lane: true,
                ..prefetch_facts()
            },
            "a lane has a grammar",
        ),
        (
            DenseLookaheadFacts {
                mtp_lane: true,
                ..prefetch_facts()
            },
            "a lane has an MTP sidecar",
        ),
        (
            DenseLookaheadFacts {
                logits_dump: true,
                ..prefetch_facts()
            },
            "the logits dump reads the stream",
        ),
        (
            DenseLookaheadFacts {
                graph_contract: false,
                ..prefetch_facts()
            },
            "the graph has no contract",
        ),
    ];
    for (facts, expected) in cases {
        assert_eq!(dense_lookahead_verdict(&facts), Some(expected), "{facts:?}");
    }
}

/// Eight lanes keep the exact-width ladder's 4+4 groups, and each group's
/// launch is followed by its drain: the groups, graphs and staged bytes are
/// identical to a full ladder's.
#[test]
fn eight_lanes_launch_four_plus_four_in_order() {
    let model = ember_core::ModelContract {
        version: 0,
        vocabulary: 0,
        vision: Default::default(),
        cache: Default::default(),
        frontend: Default::default(),
        audio: None,
        graphs: [1usize, 2, 4, 8, 16, 32]
            .iter()
            .map(|width| ember_core::GraphContract {
                pending_token: None,
                name: format!("decode{width}"),
                kind: 5,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            })
            .collect(),
    };
    let excluded = DecodeExclusions::parse("8").expect("an explicit exclusion");
    assert_eq!(
        dense_graph_groups_with(&model, 8, &excluded),
        vec![4, 4],
        "an explicit width-8 exclusion composes eight lanes from two decode4 groups"
    );
    assert_eq!(
        decode_graph_groups_with(&model, 8, DecodeWave::Batched, &excluded),
        vec![4, 4],
        "the serving path's wave composition is unchanged"
    );
    assert_eq!(
        decode_graph_groups_with(&model, 31, DecodeWave::Batched, &excluded),
        vec![16, 4, 4, 4, 2, 1],
        "a wide shrinking wave keeps its exact-width launches"
    );
    assert_eq!(
        decode_graph_groups_with(&model, 32, DecodeWave::Batched, &excluded),
        vec![32],
        "a full wave is still one decode32 launch"
    );
    assert_eq!(decode_graph_for(&model, 4).as_deref(), Some("decode4"));
    assert_eq!(
        dense_step_schedule(2, false),
        vec![
            DenseStepAction::Launch(0),
            DenseStepAction::Drain(0),
            DenseStepAction::Launch(1),
            DenseStepAction::Drain(1),
        ],
        "each group's launch is followed by its drain"
    );
}

/// A lane admitted after a prefetch has no row in it (`covers` is false),
/// so it is not committed from the earlier launch and joins at the next
/// step boundary as its own group.
#[test]
fn a_lane_admitted_after_a_prefetch_joins_the_next_step() {
    let (first_conn, _first_client) = pair();
    let mut first = test_live(first_conn);
    first.slot = 0;
    let (second_conn, _second_client) = pair();
    let mut second = test_live(second_conn);
    second.slot = 1;
    second.resume.generation = 2;
    let inflight = DenseInflight {
        sequence: 9,
        frame: 1,
        slots: vec![0],
        generations: vec![1],
        prefix_tags: vec![0],
        lease_tags: vec![0],
        event: None,
        timeline: None,
        engram: None,
        staged: None,
        plan_us: 0,
        stage_us: 0,
        build_us: 0,
        launch_us: 0,
    };
    assert_eq!(inflight.row_for(&first), Some(0));
    assert_eq!(
        inflight.row_for(&second),
        None,
        "the new lane has no row in the prefetched step"
    );
    assert!(inflight.covers(&[&first]));
    assert!(
        !inflight.covers(&[&first, &second]),
        "the prefetched step is not silently widened to the new cohort"
    );
}

/// The pooled lookahead refusal is the page-growth rule at the
/// successor's horizon, not every boundary: with `--session-cache on` the
/// pool is always present, and a lane crosses a page boundary once per
/// `page_tokens` steps. The prefetched step writes one token past this
/// boundary, so the boundary *before* the growth keeps the serial order;
/// the other 127 may prefetch.
#[test]
fn only_a_page_crossing_boundary_refuses_the_pooled_lookahead() {
    let (conn, _client) = pair();
    let pool = PagePool::new(4);
    let lease = pool.lease(2).expect("the lane's pages");
    let mut lane = test_live(conn);
    lane.slot = 0;
    lane.budget = 600;
    lane.pages = lease.pages().iter().map(|page| *page as i32).collect();
    lane.pool_lease = Some(lease);
    // `test_live` holds one prompt token; two owned pages hold 2 x 128.
    // The successor's token is `1 + steps + 1`; its row is that plus one.
    lane.ids = vec![1].into();
    lane.steps = 253;
    assert!(
        !pooled_lane_grows_page(&[&lane], 128),
        "1 + 253 + 2 = 256 tokens: the second page still covers the successor"
    );
    // 1 + 254 + 2 = 257: the third page is not owned yet, and the next
    // boundary's growth would come after this launch was staged.
    lane.steps = 254;
    assert!(pooled_lane_grows_page(&[&lane], 128));
    // One page per step is the same rule at a smaller page size.
    lane.steps = 13;
    assert!(!pooled_lane_grows_page(&[&lane], 8));
    lane.steps = 14;
    assert!(pooled_lane_grows_page(&[&lane], 8));
    // A static (unpooled) lane never grows its table.
    lane.pool_lease = None;
    lane.steps = 254;
    assert!(!pooled_lane_grows_page(&[&lane], 128));
    // A finished lane is not a growth hazard.
    lane.pool_lease = Some(pool.lease(1).expect("a spare page"));
    lane.done = true;
    assert!(!pooled_lane_grows_page(&[&lane], 128));
}

/// The finish path the ticket calls the whole risk: a lane stops on the
/// current step after the successor has already been enqueued. The fake
/// backend runs the production schedule loop; the successor is launched
/// before the drain, the drain commits N and finishes the lane, and the
/// prefetched N+1 is then discarded with no read, no commit and no
/// KV/state/next-request change.
#[test]
fn a_lane_that_finishes_on_the_prefetched_step_is_not_committed_again() {
    let (conn, _client) = pair();
    let pool = PagePool::new(4);
    let lease = pool.lease(2).expect("the lane's pages");
    let pages: Vec<i32> = lease.pages().iter().map(|page| *page as i32).collect();
    let mut lane = test_live(conn);
    lane.streaming = false;
    lane.slot = 0;
    lane.resume.generation = 7;
    lane.budget = 8;
    lane.pending = -1;
    lane.pages = pages.clone();
    lane.pool_lease = Some(lease);

    let mut serving = replay_serving(false, &[], false);
    serving.kv_pool = Some(pool.clone());
    serving.eos = vec![99];
    let mut backend = FakeDenseBackend::new(serving, vec![lane]);
    run_dense_schedule(&mut backend, 1, true).expect("one-lane schedule");

    assert_eq!(
        backend.order,
        vec![
            DenseStepAction::Launch(0),
            DenseStepAction::Prefetch,
            DenseStepAction::Drain(0),
        ],
        "the successor launch is issued before the drain"
    );
    assert_eq!(backend.commits, vec![(1, 0, 99)], "N commits exactly once");
    assert_eq!(backend.completion_reads, 1);
    assert!(backend.live.is_empty(), "the terminal removed the lane");
    assert_eq!(backend.done.len(), 1);
    let finished = backend.done.pop().expect("the finished lane");
    assert!(finished.stopped && finished.done);
    assert_eq!(finished.pending, 99);
    assert_eq!(finished.steps, 1);
    assert_eq!(finished.generated, 1);
    assert!(finished.out.is_empty(), "the terminal is not content");
    assert_eq!(finished.pages, pages, "KV pages still belong to the lane");
    assert_eq!(pool.free_pages(), 2, "no page was returned by the discard");

    let prefetched = backend
        .prefetched
        .clone()
        .expect("N+1 was enqueued before N committed");
    assert_eq!(prefetched.sequence, 2);
    let next = prefetched.inflight();
    assert_eq!(
        next.row_for(&finished),
        Some(0),
        "the prefetched launch still names the finished lane"
    );

    let reads = backend.completion_reads;
    let commits = backend.commits.clone();
    backend.drain(prefetched.clone()).expect("empty drain");
    assert_eq!(
        backend.completion_reads, reads,
        "a prefetched step with no live reader is not read"
    );
    assert_eq!(backend.commits, commits, "N+1 publishes no token");

    // A replacement request in the same physical slot is a new
    // generation. The stale N+1 row is neither read nor committed into it.
    let (new_conn, _new_client) = pair();
    let mut replacement = test_live(new_conn);
    replacement.streaming = false;
    replacement.slot = 0;
    replacement.resume.generation = 8;
    replacement.budget = 8;
    assert_eq!(next.row_for(&replacement), None);
    assert!(!next.covers(&[&replacement]));
    backend.live.push(replacement);
    backend.drain(prefetched).expect("stale drain");
    assert_eq!(
        backend.completion_reads, reads,
        "the stale row for the reused slot is not read"
    );
    assert_eq!(backend.commits, commits, "the stale row is not committed");
    let replacement = &backend.live[0];
    assert_eq!(replacement.pending, -1);
    assert_eq!(replacement.steps, 0);
    assert_eq!(replacement.generated, 0);
    assert!(replacement.out.is_empty());
    assert!(replacement.pool_lease.is_none());
    assert_eq!(pool.free_pages(), 2);
}

/// A pooled speculative lane may keep the one-lane pipeline until the staged
/// successor's page row would cross a page.
///
/// The boundary funds `ids + lane_committed + reserved`; the successor staged
/// during this round executes one more round, so its row needs one more
/// `reserved` width. The test puts the lane exactly at the two-round horizon:
/// two pages cover it, and one more committed token asks for a third page.
#[test]
fn a_pooled_spec_lane_keeps_the_pipeline_until_its_successor_crosses_a_page() {
    let mut serving = replay_serving(false, &[], false);
    let catalog = mtp_seam_catalog();
    let reserved = catalog.max_width();
    serving.page_tokens = 128;
    serving.mtp_catalog = Some(catalog);
    let (conn, _client) = pair();
    let pool = PagePool::new(8);
    let mut lane = test_live(conn);
    lane.slot = 0;
    lane.budget = 600;
    lane.pending = 0;
    lane.streaming = false;
    lane.ids = vec![1].into();
    lane.steps = 5;
    lane.generated = 2 * serving.page_tokens - 1 - 2 * reserved;
    lane.mtp = Some(mtp_test_sidecar());
    let lease = pool.lease(2).expect("two owned pages");
    lane.pages = lease.pages().iter().map(|page| *page as i32).collect();
    lane.pool_lease = Some(lease);
    assert_eq!(serving.pooled_spec_refusal(&lane), None);
    // One more committed token requires a third page.
    lane.generated += 1;
    assert_eq!(
        serving.pooled_spec_refusal(&lane),
        Some(QueueRefusal::PooledPage)
    );
    // A static lane never grows its table.
    lane.pool_lease = None;
    assert_eq!(serving.pooled_spec_refusal(&lane), None);
    serving.kv_pool = Some(pool);
    assert_eq!(
        serving.pooled_spec_refusal(&lane),
        Some(QueueRefusal::PooledNoLease)
    );
}

fn dense_inflight_fixture(
    slots: Vec<i64>,
    generations: Vec<i64>,
    prefix_tags: Vec<u64>,
    lease_tags: Vec<u64>,
) -> DenseInflight {
    DenseInflight {
        sequence: 11,
        frame: 0,
        slots,
        generations,
        prefix_tags,
        lease_tags,
        event: None,
        timeline: None,
        engram: None,
        staged: None,
        plan_us: 0,
        stage_us: 0,
        build_us: 0,
        launch_us: 0,
    }
}

fn live_with_identity(slot: i64, generation: i64) -> Live {
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.slot = slot;
    lane.resume.generation = generation;
    lane
}

#[test]
fn dense_row_map_matches_row_for_across_duplicates_unequal_vecs_extremes_and_rebuild() {
    // 1. Unsorted rows, unsorted exact duplicates (lowest row must win), same-slot
    // different-generation misses, holes, negative & i64::MIN/i64::MAX bounds.
    let inflight = dense_inflight_fixture(
        vec![50, 7, i64::MAX, 7, -1, i64::MIN, 7, 0, 50],
        vec![20, 10, i64::MAX, 11, -5, i64::MIN, 10, 0, 20],
        vec![0; 9],
        vec![0; 9],
    );
    let map = inflight.row_map();
    let queries = [
        (50, 20, Some(0)), // exact duplicate at rows 0 and 8 -> first-wins row 0
        (7, 10, Some(1)),  // exact duplicate at rows 1 and 6 -> first-wins row 1
        (7, 11, Some(3)),  // same slot, different generation -> row 3
        (7, 12, None),     // reused slot, unseen generation -> None
        (i64::MAX, i64::MAX, Some(2)),
        (-1, -5, Some(4)),
        (i64::MIN, i64::MIN, Some(5)),
        (0, 0, Some(7)),
        (99, 20, None), // hole
        (i64::MIN, i64::MAX, None),
    ];
    for (slot, gen, expected) in queries {
        let lane = live_with_identity(slot, gen);
        assert_eq!(map.row_for(&lane), expected, "slot={slot} gen={gen}");
        assert_eq!(map.row_for(&lane), inflight.row_for(&lane));
    }

    // 2. Unequal parallel vectors in BOTH directions: exact `.zip` truncation parity.
    let slots_longer =
        dense_inflight_fixture(vec![3, 1, 2, 99], vec![30, 10, 20], vec![0; 4], vec![0; 4]);
    let map_sl = slots_longer.row_map();
    for (slot, gen) in [(3, 30), (1, 10), (2, 20), (99, 0)] {
        let lane = live_with_identity(slot, gen);
        assert_eq!(map_sl.row_for(&lane), slots_longer.row_for(&lane));
    }
    assert_eq!(map_sl.row_for(&live_with_identity(99, 0)), None);

    let gens_longer =
        dense_inflight_fixture(vec![3, 1], vec![30, 10, 20, 40], vec![0; 2], vec![0; 2]);
    let map_gl = gens_longer.row_map();
    for (slot, gen) in [(3, 30), (1, 10), (0, 20), (2, 40)] {
        let lane = live_with_identity(slot, gen);
        assert_eq!(map_gl.row_for(&lane), gens_longer.row_for(&lane));
    }

    // 3. Empty inflight and `rebuild` transitions across Empty -> Inline -> Heap (>512) -> Inline -> Empty.
    let empty_inf = dense_inflight_fixture(Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut reusable = DenseRowMap::empty();
    assert_eq!(reusable.row_for(&live_with_identity(0, 0)), None);
    reusable.rebuild(&inflight);
    assert_eq!(reusable.row_for(&live_with_identity(7, 10)), Some(1));

    // >512 rows exercises the Heap storage fallback and retains capacity on subsequent rebuild.
    let big_n = 540usize;
    let big_slots: Vec<i64> = (0..big_n).rev().map(|i| i as i64 * 3).collect();
    let big_gens: Vec<i64> = (0..big_n).rev().map(|i| i as i64 + 100).collect();
    let big_inf = dense_inflight_fixture(big_slots, big_gens, vec![0; big_n], vec![0; big_n]);
    reusable.rebuild(&big_inf);
    for probe in [0usize, 1, 255, 512, 539] {
        let lane = live_with_identity((probe * 3) as i64, (probe + 100) as i64);
        assert_eq!(reusable.row_for(&lane), big_inf.row_for(&lane));
    }
    // Rebuild back to small inline count and then empty.
    reusable.rebuild(&slots_longer);
    assert_eq!(reusable.row_for(&live_with_identity(1, 10)), Some(1));
    assert_eq!(reusable.row_for(&live_with_identity(0, 100)), None);
    reusable.rebuild(&empty_inf);
    assert_eq!(reusable.row_for(&live_with_identity(1, 10)), None);
}

#[test]
fn dense_bulk_lookups_and_tag_checks_bypass_linear_row_for_with_zero_alloc_inline_map() {
    const LANES: usize = 64;
    const PAGE_TOKENS: usize = 16;
    // Unsorted launch rows to avoid accidental index == slot alignment.
    let slots: Vec<i64> = (0..LANES).rev().map(|i| (i as i64) * 2 + 1).collect();
    let gens: Vec<i64> = (0..LANES).rev().map(|i| (i as i64) + 10).collect();
    let prefix_tags: Vec<u64> = (0..LANES).map(|r| 1000 + r as u64).collect();
    let lease_tags: Vec<u64> = (0..LANES).map(|r| 2000 + r as u64).collect();
    let inflight = dense_inflight_fixture(slots, gens, prefix_tags, lease_tags);

    let mut live: Vec<Live> = (0..LANES)
        .map(|i| {
            let mut lane = live_with_identity((i as i64) * 2 + 1, (i as i64) + 10);
            lane.resume.prefix_len = PAGE_TOKENS; // 1 prefix page + 1 suffix page
            lane.pages = vec![(i * 2) as i32, (i * 2 + 1) as i32];
            lane
        })
        .collect();
    let live_refs: Vec<&Live> = live.iter().collect();

    // Direct `inflight.row_for` still increments the test counter.
    reset_row_for_lookups();
    assert_eq!(inflight.row_for(&live[0]), Some(LANES - 1));
    assert_eq!(row_for_lookup_count(), 1);

    // Every bulk helper and shared-map path must leave the linear counter at 0.
    reset_row_for_lookups();
    assert!(inflight.covers(&live_refs));
    drop(live_refs);
    assert_eq!(row_for_lookup_count(), 0);

    reset_row_for_lookups();
    assert!(inflight.covers_slice(&live));
    assert_eq!(row_for_lookup_count(), 0);

    reset_row_for_lookups();
    assert!(inflight.has_live_row(&live));
    assert_eq!(row_for_lookup_count(), 0);

    // Inline `<= 512` row_map build + in-place rebuild perform 0 heap allocations.
    let (allocs, mut row_map) =
        crate::serve::tests::alloc_probe::count_allocations(|| inflight.row_map());
    assert_eq!(
        allocs.allocations, 0,
        "inline DenseRowMap::new allocated {} bytes",
        allocs.bytes
    );
    let (rebuild_allocs, ()) =
        crate::serve::tests::alloc_probe::count_allocations(|| row_map.rebuild(&inflight));
    assert_eq!(
        rebuild_allocs.allocations, 0,
        "inline DenseRowMap::rebuild allocated {} bytes",
        rebuild_allocs.bytes
    );

    // Both 3-arg `collect_page_tag_checks` and hoisted `collect_page_tag_checks_with_map`
    // produce exact oracle checks/row_to_live with 0 linear `row_for` calls.
    reset_row_for_lookups();
    let (checks_iter, row_to_live) =
        collect_page_tag_checks(PAGE_TOKENS, &inflight, &live).expect("wrapper tag checks");
    let checks_wrapper: Vec<_> = checks_iter.collect();
    assert_eq!(row_for_lookup_count(), 0);

    reset_row_for_lookups();
    let (checks_shared_iter, row_to_live_shared) =
        collect_page_tag_checks_with_map(PAGE_TOKENS, &inflight, &row_map, &live)
            .expect("shared-map tag checks");
    let checks_shared: Vec<_> = checks_shared_iter.collect();
    assert_eq!(row_for_lookup_count(), 0);
    assert_eq!(checks_wrapper, checks_shared);
    assert_eq!(row_to_live, row_to_live_shared);
    assert_eq!(checks_shared.len(), LANES * 2);
    for (live_idx, lane) in live.iter().enumerate() {
        let expected_row = LANES - 1 - live_idx;
        assert_eq!(row_to_live[expected_row], Some(live_idx));
        assert_eq!(
            checks_shared[live_idx * 2],
            ember_core::PageTagCheck {
                row: expected_row,
                slot: lane.slot,
                page: lane.pages[0] as u64,
                expected: 1000 + expected_row as u64,
            }
        );
        assert_eq!(
            checks_shared[live_idx * 2 + 1],
            ember_core::PageTagCheck {
                row: expected_row,
                slot: lane.slot,
                page: lane.pages[1] as u64,
                expected: 2000 + expected_row as u64,
            }
        );
    }

    // Mutate one lane to a miss (generation mismatch) and verify first-lane-miss parity.
    live[0].resume.generation = 9999;
    assert!(!row_map.covers_slice(&live));
    assert!(!inflight.covers_slice(&live));
    assert!(row_map.has_live_row(&live));
}

#[test]
fn dense_empty_short_circuit_and_read_inflight_rows_use_row_map() {
    let inflight = dense_inflight_fixture(vec![4, 2], vec![40, 20], vec![0, 0], vec![0, 0]);
    let empty_live: [Live; 0] = [];
    let empty_refs: [&Live; 0] = [];
    let empty_map = DenseRowMap::empty();

    reset_row_for_lookups();
    assert!(empty_map.covers_slice(&empty_live));
    assert!(!empty_map.has_live_row(&empty_live));
    assert!(inflight.covers(&empty_refs));
    assert!(inflight.covers_slice(&empty_live));
    assert!(!inflight.has_live_row(&empty_live));
    assert_eq!(row_for_lookup_count(), 0);

    // Pin that `read_inflight_rows` routes both its stale closure and row loop
    // through `row_map.row_for(lane)` instead of linear `inflight.row_for(lane)`.
    let dense_src = include_str!("../../dense.rs");
    let fn_start = dense_src
        .find("pub(crate) fn read_inflight_rows(")
        .expect("read_inflight_rows present");
    let fn_end = dense_src[fn_start..]
        .find("pub(crate) fn fail_tag_mismatched_rows(")
        .expect("fail_tag_mismatched_rows follows");
    let body = &dense_src[fn_start..fn_start + fn_end];
    assert!(
        !body.contains("inflight.row_for("),
        "read_inflight_rows must not fall back to linear inflight.row_for"
    );
    assert_eq!(
        body.matches("row_map.row_for(lane)").count(),
        2,
        "read_inflight_rows must use row_map.row_for(lane) in both stale and row loops"
    );
}
