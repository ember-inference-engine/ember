//! The `admission` serve tests; moved out of `serve.rs` unchanged (wave 3).
use super::protocol::status_line;
use super::*;
/// The fold's four-rank claim: the pooled page rule and the policy width
/// are computed on every rank, so the plan must turn them into one launch.
/// Four ranks hold the same pooled lane under `--session-cache on`, every
/// report allows the successor, the same plan names one `decode1` prefetch
/// on slot 0, and all four enter that launch with one identity and release.
/// A rank whose verdict differed would enter a launch its peers do not
/// the plan's ANDed prefetch is what keeps that entry from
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
    assert_eq!(prefetch.graph, "decode1");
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
/// that cannot pair never exists.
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
/// widths the earlier replay ran, the real report and plan at each boundary, and the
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
                assert_eq!(prefetch.graph, "decode1");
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
                    run_dense_schedule(&mut backend, 1, true, false)
                        .expect("one planned dense step");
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

/// One armed successor: the record `prefetch_dense_successors` left at the
/// previous boundary. `event: None` is what a CPU replay's launch looks
/// like (there is no device to record one), which the fence drains with a
/// stream sync instead.
pub(crate) fn armed_successor(slot: i64) -> DenseInflight {
    DenseInflight {
        sequence: 9,
        frame: 1,
        slots: vec![slot],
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
    }
}

/// The same record with an event that never completes, for the idle-stop
/// fence test. `entered` is set by the event's first `query`.
#[cfg(test)]
pub(crate) fn armed_successor_blocking(
    slot: i64,
    entered: Arc<std::sync::atomic::AtomicBool>,
) -> DenseInflight {
    DenseInflight {
        event: Some(DenseEvent::blocking_probe(entered)),
        ..armed_successor(slot)
    }
}

/// [`armed_successor_blocking`] with the host staging frame an asynchronous
/// launch carries: the frame owns the sources of its `copy_htod_async`
/// calls, so a fence that drops the record frees them,
/// blocker 2). Three writes stand in for a decode block.
#[cfg(test)]
pub(crate) fn armed_successor_blocking_staged(
    slot: i64,
    entered: Arc<std::sync::atomic::AtomicBool>,
) -> DenseInflight {
    let writes = (0..3)
        .map(|index| ember_core::FrameWrite {
            launch: 0,
            buffer: format!("staged{index}"),
            offset: 0,
            alloc: None,
            data: Some(vec![index as u8; 8]),
            len: 8,
            addr: 0x1000 + 8 * index as u64,
            synchronous: false,
            stream: None,
        })
        .collect();
    DenseInflight {
        staged: Some(ember_core::Frame {
            writes,
            ..ember_core::Frame::default()
        }),
        ..armed_successor_blocking(slot, entered)
    }
}

/// The vote-barrier abort, at the decision that produces it
///  GAP497: "rank 3 waiting at wave 4 entry 1244 'vote'; rank states:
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
        // The A/B arm: `ignore_eos`, so a drain waits first and issues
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
        // `pending_joins()` and its peers' /:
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
                    dense_step_schedule(1, plan.prefetch.is_some(), false)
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
             expires. A rank-local fence is not a world decision."
    );
    assert!(
        ranks
            .iter()
            .all(|(serving, _)| serving.dense_inflight.is_some()),
        "an armed successor may not be discarded while a live lane reads it (serve.rs:32882-32898): the fenced launch has already advanced the device pending \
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

/// The share's count rides in the plan; a boundary whose turn list the
/// prefetch guard deferred launched no rung, so it keeps the pre-change one
/// step. A plan with no joining lane is one step too.
#[test]
fn a_deferred_prefill_turn_keeps_one_decode_step() {
    let work = crate::launch_plan::StepWork {
        decode_steps: 10,
        ..crate::launch_plan::StepWork::default()
    };
    assert_eq!(boundary_decode_steps(Some(&work), false), 10);
    assert_eq!(
        boundary_decode_steps(Some(&work), true),
        1,
        "no rung ran, so the share has nothing to price"
    );
    assert_eq!(boundary_decode_steps(None, false), 1);
    let zero = crate::launch_plan::StepWork::default();
    assert_eq!(
        boundary_decode_steps(Some(&zero), false),
        1,
        "a defaulted count is still today's step"
    );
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

/// Eight lanes keep the exact-width ladder's 4+4 groups. The default boot
/// keeps the base `Launch, Drain, Launch, Drain` order; the pipeline is
/// opt-in and launches both groups before the first drain only when
/// `EMBER_DENSE_PREFETCH` is set. The groups, graphs and staged bytes are
/// identical in both arms.
#[test]
fn eight_lanes_launch_four_plus_four_before_any_drain() {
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
    assert!(
        !dense_group_pipeline_choice(false, 2, Some(2)),
        "the default boot does not pipeline the 4+4 ladder"
    );
    assert!(
        dense_group_pipeline_choice(true, 2, Some(2)),
        "the opt-in pipelines a two-frame 4+4 ladder"
    );
    let pipeline = dense_step_schedule(2, false, true);
    assert_eq!(
        pipeline,
        vec![
            DenseStepAction::Launch(0),
            DenseStepAction::Launch(1),
            DenseStepAction::Drain(0),
            DenseStepAction::Drain(1),
        ]
    );
    let mut clock = FakeDenseClock::default();
    clock.run(&pipeline, 6_000);
    assert_eq!(
        clock.actions[0].0, clock.actions[1].0,
        "both group launches happen before the first readback"
    );
    assert_eq!(
        dense_step_schedule(2, false, false),
        vec![
            DenseStepAction::Launch(0),
            DenseStepAction::Drain(0),
            DenseStepAction::Launch(1),
            DenseStepAction::Drain(1),
        ],
        "the default keeps the sequential order"
    );
}

/// The group pipeline needs one frame per queued group; a 2-frame table
/// may pipeline 4+4 but not a three-group split, whose third group would
/// overwrite the first group's unread frame. It also needs the explicit
/// opt-in.
#[test]
fn the_group_pipeline_needs_one_frame_per_group() {
    assert!(!dense_pipeline_fits(2, 1), "a single group never pipelines");
    assert!(dense_pipeline_fits(2, 2));
    assert!(!dense_pipeline_fits(2, 3));
    assert!(dense_pipeline_fits(3, 3));
    assert!(dense_pipeline_fits(4, 3));
    assert!(!dense_group_pipeline_choice(false, 2, Some(2)));
    assert!(dense_group_pipeline_choice(true, 2, Some(2)));
    assert!(!dense_group_pipeline_choice(true, 0, Some(2)));
    assert!(!dense_group_pipeline_choice(true, 3, Some(2)));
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
    lane.ids = vec![1];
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
    run_dense_schedule(&mut backend, 1, true, false).expect("one-lane schedule");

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

/// Deterministic mode sorts a wave by request identity, not by socket
/// arrival. Two boots that receive the same cohort in different interleavings
/// must assign the same compact rows; identical requests are interchangeable.
#[test]
fn deterministic_order_is_a_function_of_the_request_set() {
    let row = |path: &str, body: &str| (path.to_string(), body.as_bytes().to_vec());
    let mut first = vec![
        row("/v1/chat/completions", "p0"),
        row("/v1/chat/completions", "p1"),
        row("/v1/chat/completions", "p2"),
        row("/v1/chat/completions", "p3"),
    ];
    let mut second = vec![
        row("/v1/chat/completions", "p3"),
        row("/v1/chat/completions", "p0"),
        row("/v1/chat/completions", "p2"),
        row("/v1/chat/completions", "p1"),
    ];
    deterministic_order(&mut first, |(path, body)| {
        deterministic_request_key(path, body)
    });
    deterministic_order(&mut second, |(path, body)| {
        deterministic_request_key(path, body)
    });
    assert_eq!(first, second);
    assert_ne!(
        deterministic_request_key("/v1/chat/completions", b"p0"),
        deterministic_request_key("/v1/chat/completions", b"p1")
    );
    // Duplicate bodies tie, and the sort is stable: their relative order is
    // the arrival order they already had, which is safe because the rows are
    // byte-identical requests.
    let mut duplicates = vec![
        row("/v1/chat/completions", "same"),
        row("/v1/chat/completions", "same"),
    ];
    deterministic_order(&mut duplicates, |(path, body)| {
        deterministic_request_key(path, body)
    });
    assert_eq!(duplicates.len(), 2);
}

/// Deterministic mode skips the mid-wave admission loop, so
/// a job pulled into `held` when the last lane drains must be requeued and
/// the loop must break. Before the fix the empty-lives branch continued
/// with `held` non-empty and spun forever without doing device work.
///
/// This drives the same decision `handle_batch` calls at that branch; a
/// full `handle_batch` run needs a CUDA session for its admitted lane, and
/// the wave driver is not constructed by the CPU replay harness.
#[test]
fn deterministic_empty_wave_requeues_held_jobs_instead_of_spinning() {
    let job = |server: NetConn, arrived| Job {
        stream: server.stream,
        request: Some((
            "POST".to_string(),
            "/v1/chat/completions".to_string(),
            br#"{"messages":[{"role":"user","content":"held"}]}"#.to_vec(),
            String::new(),
        )),
        enqueued_at: arrived,
        wave: None,
        wave_checked: false,
        permit: None,
    };
    let (arrivals, work) = std::sync::mpsc::channel();
    let arrived = std::time::Instant::now();
    arrivals
        .send(job(pair().0, arrived))
        .expect("the held job is on the work channel");
    let mut queue = crate::admission::Queue::new();
    let mut held = std::collections::VecDeque::new();
    pull_held_jobs(&mut held, &mut queue, &work, None);
    assert_eq!(held.len(), 1, "the channel job is held");
    assert!(
        drain_empty_wave(true, &mut held, true, &mut queue),
        "deterministic mode leaves the wave instead of continuing"
    );
    assert_eq!(
        queue.len(),
        1,
        "the held job is back in the admission queue, not stranded"
    );
    let (at, _job) = queue.pop_front().expect("the requeued job");
    assert_eq!(
        at, arrived,
        "the requeue preserves the job's original arrival stamp"
    );

    // Default mode keeps the old behaviour: held work is a reason to stay
    // in the loop for the next decode boundary.
    let (arrivals, work) = std::sync::mpsc::channel();
    arrivals
        .send(job(pair().0, std::time::Instant::now()))
        .expect("the held job is on the work channel");
    let mut queue = crate::admission::Queue::new();
    let mut held = std::collections::VecDeque::new();
    pull_held_jobs(&mut held, &mut queue, &work, None);
    assert_eq!(held.len(), 1, "the channel job is held");
    assert!(
        !drain_empty_wave(false, &mut held, true, &mut queue),
        "the default path still waits for the boundary to admit it"
    );
    assert_eq!(held.len(), 1, "the default path does not requeue early");
    assert!(queue.is_empty(), "the default path leaves the queue empty");
}

/// `--deterministic` forces settle 0; the hold it installs must keep the
/// tagged-wave gate alive long enough for the cohort the world front wrote,
/// without changing the admission decision that settle 0 already makes.
#[test]
fn a_deterministic_policy_holds_a_short_wave_for_the_cohort_wait() {
    let policy = crate::admission::Policy::new(0, DETERMINISTIC_HOLD_US);
    assert_eq!(policy.settle, std::time::Duration::ZERO);
    assert_eq!(
        policy.hold.max(std::time::Duration::from_millis(1)),
        std::time::Duration::from_secs(5)
    );
    // Settle zero still takes immediately: the raised hold cannot delay a
    // wave that is already queued, so admission is unchanged.
    let now = std::time::Instant::now();
    let mut queue = crate::admission::Queue::new();
    queue.push(now, 1u8);
    assert!(matches!(
        queue.next(now, 8, policy, true),
        crate::admission::Launch::Now { .. }
    ));
}

/// Precedence: no flag selects the plain ladder on every policy;
/// `none`/`-`/empty keep it; an explicit list is the diagnostic switch. The
/// boot lines must describe what the code does.
#[test]
fn decode_exclusion_precedence_and_boot_lines() {
    for wave in [
        DecodeWave::Serial,
        DecodeWave::PerLane,
        DecodeWave::Batched,
        DecodeWave::Padded,
    ] {
        let empty = resolve_decode_exclusions(None, wave).expect("no default");
        assert!(empty.is_empty(), "{wave:?} must default to no exclusion");
    }
    for list in ["none", "-", ""] {
        let resolved =
            resolve_decode_exclusions(Some(list), DecodeWave::Batched).expect("explicit");
        assert!(resolved.is_empty(), "`{list}` must disable the default");
    }
    assert_eq!(
        resolve_decode_exclusions(Some("16,8"), DecodeWave::Batched)
            .expect("an explicit list wins")
            .as_list(),
        "8,16"
    );

    let ladder = [1usize, 2, 4, 8, 16, 32];
    let eight = DecodeExclusions::parse("8").expect("an explicit list");
    assert_eq!(
        decode_exclusion_boot(&eight, &ladder, DecodeWave::Batched).expect("fits"),
        vec![DecodeExclusionBoot::Applied(
            "Decode wave.  excluded captured widths 8: W live rows run as the next \
                 smaller captured widths"
                .to_string()
        )]
    );
    // A width the package does not declare is warned about, not silently
    // accepted or refused (the greedy ladder simply never selects it).
    let undeclared = decode_exclusion_boot(
        &DecodeExclusions::parse("7").expect("a width list"),
        &ladder,
        DecodeWave::Batched,
    )
    .expect("warns");
    assert!(matches!(
        undeclared.first(),
        Some(DecodeExclusionBoot::Warn(text)) if text.contains("does not declare")
    ));
    assert!(matches!(
        undeclared.last(),
        Some(DecodeExclusionBoot::Applied(_))
    ));
    // Every declared width excluded: the boot refuses.
    let every = DecodeExclusions::parse("1,2,4,8,16,32").expect("a width list");
    let refusal = decode_exclusion_boot(&every, &ladder, DecodeWave::Batched)
        .expect_err("every captured width is excluded");
    assert!(refusal
        .to_string()
        .contains("excludes every captured decode width"));
    // Off-batched the launch does not group by width, but serial/per-lane
    // still filter the boot ladder; padded ignores the switch in both.
    let serial = decode_exclusion_boot(&eight, &ladder, DecodeWave::Serial).expect("warns");
    let text = match serial.as_slice() {
        [DecodeExclusionBoot::Warn(text)] => text,
        other => panic!("expected one serial warning, got {other:?}"),
    };
    assert!(text.contains("applies to the width-grouping policies"));
    assert!(text.contains("boot ladder omits the excluded graphs"));
    assert!(!text.contains("keeps the full ladder"));
    let padded = decode_exclusion_boot(&eight, &ladder, DecodeWave::Padded).expect("warns");
    let text = match padded.as_slice() {
        [DecodeExclusionBoot::Warn(text)] => text,
        other => panic!("expected one padded warning, got {other:?}"),
    };
    assert!(text.contains("boot ladder keeps every captured width"));
    // The cover applies the explicit list to both candidates.
    let cover = decode_exclusion_boot(&eight, &ladder, DecodeWave::Cover).expect("applies");
    let text = match cover.as_slice() {
        [DecodeExclusionBoot::Applied(text)] => text,
        other => panic!("expected one cover receipt, got {other:?}"),
    };
    assert!(text.contains("padded or decomposed"));
}

/// Every wave up to `max_batch` is covered by exact declared, non-excluded
/// groups that sum to the lane count, and `decode_graph_for` never names an
/// excluded graph. This is the exhaustive form of the PR's coverage claim.
#[test]
fn excluded_widths_cover_every_wave_exhaustively() {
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
    let declared = [1usize, 2, 4, 8, 16, 32];
    let sets = [
        DecodeExclusions::default(),
        DecodeExclusions::parse("8").expect("8"),
        DecodeExclusions::parse("16").expect("16"),
        DecodeExclusions::parse("8,16").expect("8,16"),
    ];
    for excluded in &sets {
        for lanes in 1..=32 {
            let groups = dense_graph_groups_with(&model, lanes, excluded);
            assert_eq!(
                groups.iter().sum::<usize>(),
                lanes,
                "groups {groups:?} must cover {lanes} lanes with {excluded:?}"
            );
            for group in groups {
                assert!(
                    declared.contains(&group),
                    "group {group} must be a declared captured width"
                );
                assert!(
                    !excluded.contains(group),
                    "group {group} must not be excluded"
                );
                assert!(group <= lanes, "group {group} exceeds the wave");
                let name = decode_graph_for(&model, group).expect("a covering graph");
                let width = name
                    .strip_prefix("decode")
                    .and_then(|suffix| suffix.parse::<usize>().ok())
                    .expect("a numeric decodeN graph");
                assert!(
                    !excluded.contains(width),
                    "decode_graph_for({group}) named excluded {name}"
                );
            }
        }
    }
}

/// Flare's dense policy: one launch per step, the smallest captured width
/// covering the live cohort, never the exact-width ladder. The dead tail is
/// what the capture's capacity rows cover (the stager writes them).
#[test]
fn padded_groups_use_one_covering_width_and_a_dead_tail() {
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
    // 27 live rows: decode32 with a 5-row dead tail.
    let groups = decode_graph_groups(&model, 27, DecodeWave::Padded);
    assert_eq!(groups, vec![32]);
    assert_eq!(groups[0] - 27, 5, "five dead rows");
    assert_eq!(
        decode_graph_for(&model, groups[0]).as_deref(),
        Some("decode32")
    );
    // Flare's measured widths: 17 -> 32, 13-15 -> 16, 5-7 -> 8, 3 -> 4.
    assert_eq!(
        decode_graph_groups(&model, 32, DecodeWave::Padded),
        vec![32]
    );
    assert_eq!(
        decode_graph_groups(&model, 17, DecodeWave::Padded),
        vec![32]
    );
    assert_eq!(
        decode_graph_groups(&model, 16, DecodeWave::Padded),
        vec![16]
    );
    assert_eq!(
        decode_graph_groups(&model, 13, DecodeWave::Padded),
        vec![16]
    );
    assert_eq!(decode_graph_groups(&model, 8, DecodeWave::Padded), vec![8]);
    assert_eq!(decode_graph_groups(&model, 5, DecodeWave::Padded), vec![8]);
    assert_eq!(decode_graph_groups(&model, 3, DecodeWave::Padded), vec![4]);
    assert_eq!(decode_graph_groups(&model, 1, DecodeWave::Padded), vec![1]);
    assert_eq!(
        decode_graph_groups(&model, 0, DecodeWave::Padded),
        Vec::<usize>::new()
    );
    // No captured width covers 33: keep the count so `decode_graph_for`
    // refuses by name instead of launching a narrower graph.
    assert_eq!(
        decode_graph_groups(&model, 33, DecodeWave::Padded),
        vec![33]
    );
    // The exact-width ladder is unchanged for the other arms.
    assert_eq!(
        decode_graph_groups(&model, 31, DecodeWave::Batched),
        vec![16, 8, 4, 2, 1]
    );
    assert_eq!(
        decode_graph_groups(&model, 27, DecodeWave::PerLane),
        vec![16, 8, 2, 1]
    );
}

/// The default cover: the seed table's cheapest launch per cohort,
/// which is one launch for every size from 3 to 32 on the DSV41 ladder.
/// It is also the launch's live count (a padded launch is wider than its
/// cohort), the world gate's width list, and the excluded-width behaviour.
#[test]
fn cover_groups_pick_the_cheapest_launch_per_cohort() {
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
    let costs = crate::decode_cover::CoverCosts::new();
    // The ticket's expected map (width 8 available): 3 -> 4, 5-7 -> 8,
    // 9-15 -> 16, 17-31 -> 32, each one launch.
    for (lanes, width) in [
        (1, 1),
        (2, 2),
        (3, 4),
        (4, 4),
        (5, 8),
        (6, 8),
        (7, 8),
        (8, 8),
        (9, 16),
        (10, 16),
        (12, 16),
        (14, 16),
        (15, 16),
        (16, 16),
        (17, 32),
        (18, 32),
        (24, 32),
        (31, 32),
        (32, 32),
    ] {
        assert_eq!(
            decode_graph_groups(&model, lanes, DecodeWave::Cover),
            vec![width],
            "{lanes} live lanes"
        );
        assert_eq!(
            cover_launches_with(&model, lanes, &DecodeExclusions::default(), &costs),
            vec![crate::decode_cover::CoverLaunch { width, live: lanes }],
            "a padded launch keeps the live count as its row count"
        );
    }
    // The launch path and the world-gate fingerprint consume one width
    // list; a mismatch between them would pair two ranks' different shapes.
    for lanes in 1..=32 {
        let widths = decode_graph_groups(&model, lanes, DecodeWave::Cover);
        let launches = cover_launches_with(&model, lanes, &DecodeExclusions::default(), &costs);
        assert_eq!(
            widths,
            launches
                .iter()
                .map(|launch| launch.width)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            launches.iter().map(|launch| launch.live).sum::<usize>(),
            lanes,
            "the cover fills the cohort with live rows"
        );
    }
    // With width 8 excluded — this base's default workaround — the measured
    // padded decode16 (14.71-15.88 ms at 5-8 live rows) beats `4+1` (15.16)
    // and `4+2` (16.05), so 5-16 run one decode16. The excluded width is
    // never part of a padded launch or a decomposition.
    let excluded = DecodeExclusions::parse("8").expect("8");
    for (lanes, widths) in [
        (5, vec![16]),
        (6, vec![16]),
        (7, vec![16]),
        (8, vec![16]),
        (9, vec![16]),
        (15, vec![16]),
        (17, vec![32]),
    ] {
        assert_eq!(
            decode_graph_groups_with(&model, lanes, DecodeWave::Cover, &excluded),
            widths,
            "{lanes} live lanes with width 8 excluded"
        );
    }
    for lanes in 1..=32 {
        let launches = cover_launches_with(&model, lanes, &excluded, &costs);
        assert!(
            launches.iter().all(|launch| launch.width != 8),
            "{lanes} live lanes must not launch the excluded width"
        );
    }
    // A package with no captured numeric width keeps one lane-count group,
    // exactly like the exact ladder, so `decode_graph_for` reaches its
    // legacy `decode*` graph.
    let legacy = ember_core::ModelContract {
        version: 0,
        vocabulary: 0,
        vision: Default::default(),
        cache: Default::default(),
        frontend: Default::default(),
        audio: None,
        graphs: ["init1", "decode_step"]
            .iter()
            .map(|name| ember_core::GraphContract {
                pending_token: None,
                name: (*name).to_string(),
                kind: 5,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            })
            .collect(),
    };
    assert_eq!(decode_graph_groups(&legacy, 5, DecodeWave::Cover), vec![5]);
    assert_eq!(decode_graph_for(&legacy, 5).as_deref(), Some("decode_step"));
    // A four-wide-only package cannot cover five or six lanes with declared
    // widths; the cover refuses rather than launching a lane-count group
    // the capture cannot sample.
    let four = ember_core::ModelContract {
        version: 0,
        vocabulary: 0,
        vision: Default::default(),
        cache: Default::default(),
        frontend: Default::default(),
        audio: None,
        graphs: ["decode4"]
            .iter()
            .map(|name| ember_core::GraphContract {
                pending_token: None,
                name: (*name).to_string(),
                kind: 5,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            })
            .collect(),
    };
    assert_eq!(decode_graph_groups(&four, 4, DecodeWave::Cover), vec![4]);
    assert_eq!(
        decode_graph_groups(&four, 5, DecodeWave::Cover),
        Vec::<usize>::new()
    );
    assert_eq!(
        decode_graph_groups(&four, 6, DecodeWave::Cover),
        Vec::<usize>::new()
    );
}

pub(crate) fn ladder(names: &[&str]) -> (Vec<String>, Vec<Option<(usize, usize)>>) {
    names
        .iter()
        .enumerate()
        .map(|(at, name)| {
            let window = name
                .starts_with("prefill")
                .then_some((at * 128, at * 128 + 128));
            ((*name).to_string(), window)
        })
        .unzip()
}

/// The batch path stages only the launches it executes: the decode tail of a
/// 512-token budget is dead work, and a snapshot has no reader when prefix
/// reuse is off. The prefill order and windows must survive both cuts.
#[test]
fn batch_ladders_drop_the_decode_tail_and_unread_snapshots() {
    let names = [
        "init1",
        "prefill512",
        "snapshot1",
        "decode1",
        "decode1",
        "decode1",
        "snapshot1",
    ];
    let (full, full_windows) = ladder(&names);

    let (reuse, reuse_windows) = batch_prefill_ladder(full.clone(), full_windows.clone(), true);
    assert_eq!(reuse, ["init1", "prefill512", "snapshot1"]);
    assert_eq!(reuse_windows, full_windows[..3].to_vec());

    let (off, off_windows) = batch_prefill_ladder(full, full_windows, false);
    assert_eq!(off, ["init1", "prefill512"]);
    assert_eq!(off_windows, vec![None, Some((128, 256))]);
}

/// A ladder with no decode launch is its own prefix, and a prompt-only
/// package keeps its windows unchanged when reuse is on.
#[test]
fn batch_ladders_without_a_decode_tail_are_unchanged() {
    let (names, windows) = ladder(&["init1", "prefill128", "snapshot1"]);
    assert_eq!(
        batch_prefill_ladder(names.clone(), windows.clone(), true),
        (names.clone(), windows.clone())
    );
    let (off_names, off_windows) = batch_prefill_ladder(names, windows, false);
    assert_eq!(off_names, ["init1", "prefill128"]);
    assert_eq!(off_windows, vec![None, Some((128, 256))]);
}

/// `plan_ladder` leaves the window list empty for the ordinary dense ladder,
/// meaning "derive each chunk from its graph bucket". That is not a
/// zero-launch ladder: an empty list must stay empty while the names survive.
#[test]
fn batch_ladders_keep_an_empty_window_list_empty() {
    let names = ["init1", "prefill512", "snapshot1", "decode1", "decode1"];
    let (kept, windows) = batch_prefill_ladder(
        names.iter().map(|name| (*name).to_string()).collect(),
        Vec::new(),
        false,
    );
    assert_eq!(kept, ["init1", "prefill512"]);
    assert!(windows.is_empty());
}

#[test]
fn a_wave_tag_needs_all_three_headers_and_a_lane_inside_the_wave() {
    let tag = WaveTag::parse(
        "POST /v1/chat/completions HTTP/1.1\r\n\
             X-Ember-Wave-Id: 7\r\nX-Ember-Wave-Lane: 2\r\nX-Ember-Wave-Lanes: 4\r\n",
    )
    .expect("a complete tag");
    assert_eq!(
        tag,
        WaveTag {
            id: 7,
            lane: 2,
            lanes: 4
        }
    );
    assert!(WaveTag::parse("X-Ember-Wave-Id: 7\r\nX-Ember-Wave-Lane: 2\r\n").is_none());
    assert!(WaveTag::parse(
        "X-Ember-Wave-Id: 7\r\nX-Ember-Wave-Lane: 4\r\nX-Ember-Wave-Lanes: 4\r\n"
    )
    .is_none());
    assert!(WaveTag::parse(
        "X-Ember-Wave-Id: 7\r\nX-Ember-Wave-Lane: 0\r\nX-Ember-Wave-Lanes: 0\r\n"
    )
    .is_none());
}

#[test]
fn the_wave_mode_defaults_to_cover_and_admits_the_batch() {
    assert_eq!(DecodeWave::default(), DecodeWave::Cover);
    assert_eq!(DecodeWave::Cover.wave_width(32), 32);
    assert!(DecodeWave::Cover.cover());
    assert_eq!(DecodeWave::PerLane.wave_width(32), 32);
    assert_eq!(DecodeWave::Batched.wave_width(32), 32);
    assert_eq!(DecodeWave::Padded.wave_width(32), 32);
    assert_eq!(DecodeWave::Serial.wave_width(32), 1);
    assert!(DecodeWave::PerLane.per_lane());
    assert!(!DecodeWave::Cover.per_lane());
    assert!(!DecodeWave::Batched.per_lane());
    assert!(!DecodeWave::Padded.per_lane());
    assert!(!DecodeWave::Serial.per_lane());
    assert!(DecodeWave::Padded.padded());
    assert!(!DecodeWave::Cover.padded(), "a cover may also decompose");
    assert!(!DecodeWave::Batched.padded());
    assert_eq!(DecodeWave::Cover.as_str(), "cover");
    assert_eq!(DecodeWave::Padded.as_str(), "padded");
    // A per-lane wave is bounded by the package's request slots, not by
    // the widest declared `decodeN`, because every launch is `decode1`.
    assert_eq!(batch_cap(16, None, 8), 8);
    assert_eq!(
        decode_wave_selection(true, DecodeWave::PerLane),
        DecodeWave::Batched,
        "the legacy alias selects the batched arm"
    );
    assert_eq!(
        decode_wave_selection(false, DecodeWave::Serial),
        DecodeWave::Serial
    );
}

#[test]
fn the_fanout_runs_the_highest_slot_first() {
    assert_eq!(fanout_order(&[0, 1]), vec![1, 0]);
    assert_eq!(fanout_order(&[0, 2]), vec![1, 0]);
    assert_eq!(fanout_order(&[0, 1, 2, 3]), vec![3, 2, 1, 0]);
    assert_eq!(fanout_order(&[]), Vec::<usize>::new());
}

#[test]
fn the_batch_cap_never_exceeds_the_widest_decode_graph() {
    assert_eq!(batch_cap(16, Some(4), 8), 4, "8 requested, decode4 binds 4");
    assert_eq!(batch_cap(16, Some(4), 2), 2);
    assert_eq!(batch_cap(4, Some(4), 8), 4, "request slots also cap");
    assert_eq!(
        batch_cap(16, None, 8),
        8,
        "non-numeric decode name: width unknown"
    );
    assert_eq!(batch_cap(16, Some(4), 0), 1, "always at least one lane");
}

pub(crate) fn model2_without_numeric() -> ember_core::ModelContract {
    ember_core::ModelContract {
        version: 0,
        vocabulary: 0,
        vision: Default::default(),
        cache: Default::default(),
        frontend: Default::default(),
        audio: None,
        graphs: vec![ember_core::GraphContract {
            pending_token: None,
            name: "decode_step".to_string(),
            kind: 5,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        }],
    }
}

/// A job keeps the instant it reached the channel: a request that waited
/// through a decode wave must not be restamped at pull time.
#[test]
fn a_job_keeps_its_enqueue_time_through_the_queue() {
    let (server, client) = pair();
    drop(client);
    let now = std::time::Instant::now();
    let job = Job {
        stream: server.stream,
        request: Some((
            "POST".to_string(),
            "/v1/chat/completions".to_string(),
            Vec::new(),
            String::new(),
        )),
        enqueued_at: now - std::time::Duration::from_millis(1),
        wave: None,
        wave_checked: false,
        permit: None,
    };
    let mut queue = crate::admission::Queue::new();
    queue.push(job.enqueued_at, job);
    match queue.next(now, 4, crate::admission::Policy::new(0, 0), false) {
        crate::admission::Launch::Now { items, waited, .. } => {
            assert_eq!(items.len(), 1);
            assert!(
                waited >= std::time::Duration::from_millis(1),
                "the hold sees the true arrival, not the pull: {waited:?}"
            );
        }
        other => panic!("expected a launch, got {other:?}"),
    }
}

pub(crate) fn queued_test_job(
    queue: &mut crate::admission::Queue<Job>,
    at: std::time::Instant,
    path: &str,
    wave: Option<WaveTag>,
) {
    let (server, client) = pair();
    drop(client);
    queue.push(
        at,
        Job {
            stream: server.stream,
            request: Some((
                "POST".to_string(),
                path.to_string(),
                Vec::new(),
                String::new(),
            )),
            enqueued_at: at,
            wave,
            wave_checked: true,
            permit: None,
        },
    );
}

/// A cohort the front announced as the next initial wave is not the
/// running wave's membership. Pulling its lanes into `held` let the running
/// wave answer them on failure (its abort owns every held job) and left the
/// front's `await_initial_started` waiting 600 s for a wave no rank could
/// enter. The initial cohort stays queued for its own dispatch.
#[test]
fn a_running_wave_does_not_pull_the_next_initial_cohort() {
    let base = std::time::Instant::now();
    let mut queue = crate::admission::Queue::new();
    queued_test_job(
        &mut queue,
        base,
        "/v1/chat/completions",
        Some(WaveTag {
            id: 4,
            lane: 0,
            lanes: 1,
        }),
    );
    queued_test_job(
        &mut queue,
        base + std::time::Duration::from_micros(10),
        "/v1/chat/completions",
        Some(WaveTag {
            id: 5,
            lane: 0,
            lanes: 1,
        }),
    );
    let (_tx, rx) = std::sync::mpsc::channel();
    let mut held = std::collections::VecDeque::new();
    pull_held_jobs(&mut held, &mut queue, &rx, Some(5));
    assert_eq!(
        held.iter()
            .map(|job| job.wave.expect("tagged").id)
            .collect::<Vec<_>>(),
        vec![4],
        "the running wave takes only its own lanes"
    );
    assert_eq!(queue.len(), 1, "the initial cohort stays queued");
    match take_queued_wave(&mut queue).expect("the initial cohort is still complete") {
        QueuedWave::Complete { tag, jobs, .. } => {
            assert_eq!(tag.id, 5);
            assert_eq!(jobs.len(), 1, "its lane was not consumed by wave 4");
        }
        other => panic!("expected the initial wave, got {other:?}"),
    }

    // No outstanding initial wave (all of them started): the pull is the
    // pre-change drain of every queued job.
    let mut queue = crate::admission::Queue::new();
    queued_test_job(
        &mut queue,
        base,
        "/v1/chat/completions",
        Some(WaveTag {
            id: 6,
            lane: 0,
            lanes: 1,
        }),
    );
    let mut held = std::collections::VecDeque::new();
    pull_held_jobs(&mut held, &mut queue, &rx, None);
    assert_eq!(held.len(), 1);
    assert!(queue.is_empty());
}

/// An untagged route queued in front of a wave cannot make the dispatcher
/// run ordinary admission over tagged lanes. The scan finds the group behind
/// the probe, the group is taken whole in lane order, and the probe stays
/// queued until the wave is dispatched.
#[test]
fn an_untagged_job_cannot_split_a_queued_wave() {
    let base = std::time::Instant::now();
    let mut queue = crate::admission::Queue::new();
    queued_test_job(&mut queue, base, "/health", None);
    queued_test_job(
        &mut queue,
        base + std::time::Duration::from_micros(10),
        "/v1/chat/completions",
        Some(WaveTag {
            id: 7,
            lane: 1,
            lanes: 2,
        }),
    );
    queued_test_job(
        &mut queue,
        base + std::time::Duration::from_micros(20),
        "/v1/chat/completions",
        Some(WaveTag {
            id: 7,
            lane: 0,
            lanes: 2,
        }),
    );
    match take_queued_wave(&mut queue).expect("a tagged wave is queued") {
        QueuedWave::Complete { tag, arrived, jobs } => {
            assert_eq!(tag.id, 7);
            assert_eq!(
                arrived,
                base + std::time::Duration::from_micros(10),
                "the wave's own oldest lane stamps the wait"
            );
            assert_eq!(
                jobs.iter()
                    .map(|job| job.wave.expect("still tagged").lane)
                    .collect::<Vec<_>>(),
                vec![0, 1],
                "the wave is taken in lane order, not queue order"
            );
        }
        other => panic!("expected a complete wave, got {other:?}"),
    }
    assert_eq!(queue.len(), 1, "the health probe is still queued");
    assert!(
        take_queued_wave(&mut queue).is_none(),
        "no tagged job remains, so ordinary admission is safe"
    );
    match queue.next(
        base + std::time::Duration::from_micros(30),
        4,
        crate::admission::Policy::new(0, 0),
        false,
    ) {
        crate::admission::Launch::Now { items, .. } => {
            assert_eq!(items.len(), 1);
            assert_eq!(
                items[0].request.as_ref().expect("a parsed request").1,
                "/health",
                "ordinary admission only sees the untagged job"
            );
        }
        other => panic!("expected the probe to launch, got {other:?}"),
    }
}

/// A short tagged group also blocks ordinary admission: the dispatcher must
/// wait for the missing lane (or abort the world), never let a probe pull
/// one tagged lane through `queue.next`.
#[test]
fn an_untagged_job_cannot_bypass_a_short_wave() {
    let base = std::time::Instant::now();
    let mut queue = crate::admission::Queue::new();
    queued_test_job(&mut queue, base, "/health", None);
    queued_test_job(
        &mut queue,
        base + std::time::Duration::from_micros(10),
        "/v1/chat/completions",
        Some(WaveTag {
            id: 9,
            lane: 0,
            lanes: 2,
        }),
    );
    match take_queued_wave(&mut queue).expect("a tagged wave is queued") {
        QueuedWave::Short { tag, present, .. } => {
            assert_eq!(tag.id, 9);
            assert_eq!(present, 1, "one of two lanes delivered");
        }
        other => panic!("expected a short wave, got {other:?}"),
    }
    assert_eq!(
        queue.len(),
        2,
        "a short wave leaves both the probe and its lane queued"
    );
}

/// One lane job as the poll front hands it off: the tag is already parsed
/// (the front sets `wave` and counts the lane in `WaveDelivery`).
pub(crate) fn fake_wave_job(tag: WaveTag) -> Job {
    let (server, client) = pair();
    drop(client);
    Job {
        stream: server.stream,
        request: Some((
            "POST".to_string(),
            "/v1/chat/completions".to_string(),
            Vec::new(),
            format!(
                "X-Ember-Wave-Id: {}\r\nX-Ember-Wave-Lane: {}\r\n\
                     X-Ember-Wave-Lanes: {}\r\n",
                tag.id, tag.lane, tag.lanes
            ),
        )),
        enqueued_at: std::time::Instant::now(),
        wave: Some(tag),
        wave_checked: true,
        permit: None,
    }
}

/// Deliver one fake lane exactly as the poll front does: put the job in
/// the rank's reader channel, then record the lane in the delivery count.
/// An accepted lane is therefore in the channel before `complete` flips.
pub(crate) fn deliver_fake_wave_lane(
    tx: &std::sync::mpsc::SyncSender<Job>,
    delivery: &WaveDelivery,
    tag: WaveTag,
) {
    tx.send(fake_wave_job(tag))
        .expect("the rank reader channel");
    delivery.observe(tag);
}

/// Spawn a real poll front whose `WaveDelivery` is visible to the test.
/// `pending` is owned by the calling test so the front can borrow it for
/// the thread's lifetime; a shared static would make parallel tests race
/// on one pending count.
pub(crate) fn spawn_pre_handoff_front(
    limit: std::sync::Arc<crate::accept::Limit>,
    read_timeout: std::time::Duration,
    capacity: usize,
    pending: &'static std::sync::atomic::AtomicUsize,
) -> (
    std::net::SocketAddr,
    std::sync::mpsc::Receiver<Job>,
    std::sync::Arc<WaveDelivery>,
) {
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (tx, work) = std::sync::mpsc::sync_channel(capacity);
    let delivery = std::sync::Arc::new(WaveDelivery::default());
    let config = front::FrontConfig {
        limit,
        read_timeout,
        pending_limit: capacity,
        pending,
        malformed_reads: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
        wave_delivery: std::sync::Arc::clone(&delivery),
        context_dead: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        graphs_ready: std::sync::Arc::new(GraphSeedStatus::complete()),
        metrics_snapshot: std::sync::Arc::new(front::MetricsSnapshot::default()),
        cors_origins: Vec::new(),
        lane_witness: Default::default(),
    };
    std::thread::spawn(move || {
        front::run_front(listener, tx, config, std::time::Instant::now()).expect("front runs");
    });
    (addr, work, delivery)
}

pub(crate) fn tagged_wave_request(id: u64, lane: usize, lanes: usize) -> String {
    format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n\
             Content-Type: application/json\r\n\
             X-Ember-Wave-Id: {id}\r\nX-Ember-Wave-Lane: {lane}\r\n\
             X-Ember-Wave-Lanes: {lanes}\r\nContent-Length: 2\r\n\r\n{{}}"
    )
}

pub(crate) fn wait_for_pre_handoff(mut condition: impl FnMut() -> bool, what: &str) {
    for _ in 0..600 {
        if condition() {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    panic!("timed out waiting for {what}");
}

/// The earlier check's scenario: the front has one permit, one partial lane
/// holds it, and the next lane of a two-lane wave is refused at accept.
/// The refusal must be attributed from the request header block and count
/// as a pre-handoff loss, so `await_announced_wave` returns `Lost` at once
/// instead of waiting out its liveness backstop and turning the per-lane
/// 429 into a late world stop.
#[test]
fn a_lane_refused_at_accept_is_a_pre_handoff_loss() {
    use std::io::{Read as _, Write as _};
    static PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let limit = std::sync::Arc::new(crate::accept::Limit::bounded(1).expect("limit"));
    let (addr, work, delivery) = spawn_pre_handoff_front(
        std::sync::Arc::clone(&limit),
        std::time::Duration::from_secs(5),
        8,
        &PENDING,
    );
    let tag = WaveTag {
        id: 71,
        lane: 0,
        lanes: 2,
    };
    let mut lane_zero = std::net::TcpStream::connect(addr).expect("lane 0 connect");
    lane_zero
        .write_all(tagged_wave_request(tag.id, 0, tag.lanes).as_bytes())
        .expect("lane 0 write");
    let job = work
        .recv_timeout(std::time::Duration::from_secs(3))
        .expect("lane 0 handoff");
    assert_eq!(job.wave, Some(tag), "the accepted lane keeps its wave tag");
    let mut queue = crate::admission::Queue::new();
    queue.push(std::time::Instant::now(), job);

    // A partial request takes the only accept permit. The front has
    // already released lane 0's permit, so this connection is admitted
    // and then holds the slot without completing a request.
    let mut holder = std::net::TcpStream::connect(addr).expect("holder connect");
    holder
        .write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n")
        .expect("partial holder");
    wait_for_pre_handoff(|| limit.active() == 1, "the holder to take the permit");
    assert_eq!(limit.active(), 1, "the partial lane holds the permit");

    let mut lane_one = std::net::TcpStream::connect(addr).expect("lane 1 connect");
    lane_one
        .set_read_timeout(Some(std::time::Duration::from_secs(3)))
        .expect("read timeout");
    lane_one
        .write_all(tagged_wave_request(tag.id, 1, tag.lanes).as_bytes())
        .expect("lane 1 write");
    let mut reply = String::new();
    lane_one.read_to_string(&mut reply).expect("the 429 reply");
    assert!(
        reply.starts_with("HTTP/1.1 429"),
        "the over-limit lane is refused at accept: {reply}"
    );

    let started = std::time::Instant::now();
    let mut metrics = Metrics::default();
    let outcome = await_announced_wave(
        &mut queue,
        &work,
        &mut metrics,
        &delivery,
        tag,
        std::time::Duration::from_secs(2),
    );
    assert_eq!(
        outcome,
        WaveWait::Lost { present: 1 },
        "the refused lane must be a typed loss, not a deadline"
    );
    assert!(
        started.elapsed() < std::time::Duration::from_secs(1),
        "the pre-handoff loss must not wait out the liveness backstop: {:?}",
        started.elapsed()
    );
    drop(holder);
    drop(lane_zero);
}

/// Malformed and read-deadline drops happen before `hand_off`, but both
/// keep the bytes that carry the wave tag. Each must complete the wave's
/// delivery count, or the dispatch wait would fall through to the 30 s
/// backstop after the front already disposed of the lane.
#[test]
fn malformed_and_timed_out_tagged_requests_are_pre_handoff_losses() {
    use std::io::{Read as _, Write as _};
    static PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let limit = std::sync::Arc::new(crate::accept::Limit::bounded(8).expect("limit"));
    let (addr, _work, delivery) =
        spawn_pre_handoff_front(limit, std::time::Duration::from_millis(100), 8, &PENDING);

    // A declared body over the 32 MiB cap is a typed malformed read, but
    // the header block still names wave 72's only lane.
    let mut malformed = std::net::TcpStream::connect(addr).expect("malformed connect");
    malformed
        .write_all(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n\
                  X-Ember-Wave-Id: 72\r\nX-Ember-Wave-Lane: 0\r\n\
                  X-Ember-Wave-Lanes: 1\r\nContent-Length: 67108865\r\n\r\n",
        )
        .expect("malformed write");
    wait_for_pre_handoff(|| delivery.is_complete(72), "the malformed lane loss");
    malformed
        .set_read_timeout(Some(std::time::Duration::from_secs(3)))
        .expect("read timeout");
    let mut reply = String::new();
    malformed.read_to_string(&mut reply).expect("the 413 reply");
    assert!(reply.starts_with("HTTP/1.1 413"), "{reply}");

    // A header block with the tag but no terminator is closed by the
    // front's read deadline; the partial buffer is the loss witness.
    let mut timed_out = std::net::TcpStream::connect(addr).expect("timeout connect");
    timed_out
        .write_all(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n\
                  X-Ember-Wave-Id: 73\r\nX-Ember-Wave-Lane: 0\r\n\
                  X-Ember-Wave-Lanes: 1\r\n",
        )
        .expect("partial timeout write");
    wait_for_pre_handoff(|| delivery.is_complete(73), "the read-deadline lane loss");
    drop(timed_out);
}

/// A 27-lane wave whose last four lanes reach rank 1 tens of milliseconds
/// after that rank's 1 ms hold must still launch the complete set on every
/// rank. This is the shape: the front writes every lane before it
/// reads any response, so the spread is a write/parse schedule, not a lost
/// lane. On the base rule (`arrived + hold`, then abort) this test fails
/// with `wave 41 delivered 23 of 27 lanes; refusing to launch a lane set
/// the world front did not form`.
#[test]
fn a_27_lane_wave_delivered_past_the_hold_launches_the_whole_set_on_every_rank() {
    const LANES: usize = 27;
    const RANKS: usize = 3;
    let base = std::time::Instant::now();
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let mut deliveries = Vec::new();
    let mut rank_threads = Vec::new();
    for rank in 0..RANKS {
        let (tx, work) = std::sync::mpsc::sync_channel(LANES);
        let delivery = std::sync::Arc::new(WaveDelivery::default());
        let first = WaveTag {
            id: 41,
            lane: 0,
            lanes: LANES,
        };
        let mut queue = crate::admission::Queue::new();
        queue.push(base, fake_wave_job(first));
        delivery.observe(first);
        let started = started_tx.clone();
        let rank_delivery = std::sync::Arc::clone(&delivery);
        rank_threads.push(std::thread::spawn(move || {
            let mut metrics = Metrics::default();
            let (tag, present) =
                match take_queued_wave(&mut queue).expect("a tagged wave is queued") {
                    QueuedWave::Short { tag, present, .. } => (tag, present),
                    other => panic!("rank {rank}: expected a short wave, got {other:?}"),
                };
            assert_eq!(present, 1, "rank {rank} sees only the first lane");
            started
                .send(())
                .expect("the rank reached the short-wave wait");
            let outcome = await_announced_wave(
                &mut queue,
                &work,
                &mut metrics,
                &rank_delivery,
                tag,
                WAVE_LANE_DEADLINE,
            );
            // The assertion text is the base failure: a hold-bound abort
            // reports the lanes that had arrived when the hold expired.
            assert_eq!(
                outcome,
                WaveWait::Ready,
                "wave {} delivered {} of {} lanes; refusing to launch a lane set the \
                     world front did not form",
                tag.id,
                match &outcome {
                    WaveWait::Lost { present }
                    | WaveWait::Deadline { present }
                    | WaveWait::Overfull { present } => *present,
                    _ => present,
                },
                tag.lanes
            );
            match take_queued_wave(&mut queue).expect("the complete wave") {
                QueuedWave::Complete { jobs, .. } => jobs
                    .into_iter()
                    .map(|job| job.wave.expect("a tagged job").lane)
                    .collect::<Vec<_>>(),
                other => panic!("rank {rank}: expected a complete wave, got {other:?}"),
            }
        }));
        deliveries.push((tx, delivery));
    }
    drop(started_tx);
    for _ in 0..RANKS {
        started_rx
            .recv()
            .expect("every rank is waiting on the short wave");
    }
    // Rank 1 is the loaded rank from the ticket: its last four lanes are
    // 20 ms apart, far beyond the 1 ms hold the old decision used.
    for (rank, (tx, delivery)) in deliveries.iter().enumerate() {
        for lane in 1..LANES {
            if rank == 1 && lane >= LANES - 4 {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            deliver_fake_wave_lane(
                tx,
                delivery,
                WaveTag {
                    id: 41,
                    lane,
                    lanes: LANES,
                },
            );
        }
    }
    let expected: Vec<usize> = (0..LANES).collect();
    let sets: Vec<Vec<usize>> = rank_threads
        .into_iter()
        .map(|thread| thread.join().expect("a fake rank thread"))
        .collect();
    for (rank, set) in sets.iter().enumerate() {
        assert_eq!(set, &expected, "rank {rank} launched a different lane set");
    }
}

/// A lane the rank front refused (a full queue, a closed socket) is a
/// genuine loss: once the front has handled every announced lane, a short
/// queue must fail closed immediately instead of launching a subset or
/// waiting out the liveness bound.
#[test]
fn a_lane_dropped_after_the_front_read_every_lane_is_a_typed_loss() {
    const LANES: usize = 27;
    let tag = WaveTag {
        id: 7,
        lane: 0,
        lanes: LANES,
    };
    let delivery = WaveDelivery::default();
    let mut queue = crate::admission::Queue::new();
    for lane in 0..LANES - 1 {
        let lane = WaveTag { lane, ..tag };
        queue.push(std::time::Instant::now(), fake_wave_job(lane));
        delivery.observe(lane);
    }
    // The front handled the last lane but refused it; no job exists for it.
    delivery.observe(WaveTag {
        lane: LANES - 1,
        ..tag
    });
    let (_tx, work) = std::sync::mpsc::sync_channel(1);
    let mut metrics = Metrics::default();
    let started = std::time::Instant::now();
    let outcome = await_announced_wave(
        &mut queue,
        &work,
        &mut metrics,
        &delivery,
        tag,
        WAVE_LANE_DEADLINE,
    );
    assert_eq!(outcome, WaveWait::Lost { present: LANES - 1 });
    assert!(
        started.elapsed() < std::time::Duration::from_secs(1),
        "a proven loss must not wait out the liveness bound: {:?}",
        started.elapsed()
    );
}

/// A front that dies mid-wave eventually trips the liveness backstop. The
/// rank still refuses to launch a subset; the bound is only a backstop,
/// not the delivery decision.
#[test]
fn an_unfinished_wave_hits_the_liveness_bound_without_launching_a_subset() {
    const LANES: usize = 27;
    let tag = WaveTag {
        id: 8,
        lane: 0,
        lanes: LANES,
    };
    let delivery = WaveDelivery::default();
    let mut queue = crate::admission::Queue::new();
    for lane in 0..LANES - 1 {
        let lane = WaveTag { lane, ..tag };
        queue.push(std::time::Instant::now(), fake_wave_job(lane));
        delivery.observe(lane);
    }
    let (_tx, work) = std::sync::mpsc::sync_channel(1);
    let mut metrics = Metrics::default();
    let started = std::time::Instant::now();
    let outcome = await_announced_wave(
        &mut queue,
        &work,
        &mut metrics,
        &delivery,
        tag,
        std::time::Duration::from_millis(30),
    );
    assert_eq!(outcome, WaveWait::Deadline { present: LANES - 1 });
    assert!(
        started.elapsed() >= std::time::Duration::from_millis(25),
        "the wait must honour its backstop: {:?}",
        started.elapsed()
    );
}

/// Two fronts sharing an id, or duplicate lane ids, can queue more lanes
/// than the announcement. No slicing rule can make that set safe.
#[test]
fn an_overfull_wave_is_refused_instead_of_sliced() {
    let tag = WaveTag {
        id: 9,
        lane: 0,
        lanes: 2,
    };
    let delivery = WaveDelivery::default();
    let mut queue = crate::admission::Queue::new();
    for lane in 0..3 {
        let lane = WaveTag { lane, ..tag };
        queue.push(std::time::Instant::now(), fake_wave_job(lane));
        delivery.observe(lane);
    }
    let (_tx, work) = std::sync::mpsc::sync_channel(1);
    let mut metrics = Metrics::default();
    let outcome = await_announced_wave(
        &mut queue,
        &work,
        &mut metrics,
        &delivery,
        tag,
        WAVE_LANE_DEADLINE,
    );
    assert_eq!(outcome, WaveWait::Overfull { present: 3 });
}

/// A dispatch loop can take the completed wave the instant the last lane
/// is sent. The handoff captures its wave entry before running the handoff
/// closure, and `forget` removes the map entry; the observation that lands
/// after the take increments the captured counters but must not recreate a
/// stale entry for the next dispatch.
#[test]
fn forgetting_a_taken_wave_cannot_race_its_last_handoff() {
    let delivery = std::sync::Arc::new(WaveDelivery::default());
    let tag = WaveTag {
        id: 12,
        lane: 0,
        lanes: 1,
    };
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let handoff = {
        let delivery = std::sync::Arc::clone(&delivery);
        std::thread::spawn(move || {
            delivery.handoff(tag, || {
                started_tx.send(()).expect("started");
                release_rx.recv().expect("release");
                true
            })
        })
    };
    started_rx.recv().expect("the handoff is in its closure");
    // The dispatch loop takes the wave and forgets it while the front is
    // still inside the handoff. The loop does not wait for the front.
    delivery.forget(12);
    release_tx.send(()).expect("release the handoff");
    assert!(handoff.join().expect("handoff thread"));
    assert!(
        !delivery.is_complete(12),
        "the taken wave stays forgotten; the late observation must not re-insert it"
    );
}

/// The liveness bound must be evaluable even while another thread owns the
/// delivery map. The old wait consulted `is_complete` (a blocking mutex)
/// before its deadline, so a front parked inside a handoff made the 30 s
/// backstop unreachable: the GPU wedge had no `[ FAIL ]` for minutes.
#[test]
fn a_wave_wait_fires_even_when_the_delivery_map_is_held() {
    let delivery = std::sync::Arc::new(WaveDelivery::default());
    let tag = WaveTag {
        id: 91,
        lane: 0,
        lanes: 2,
    };
    delivery.announce(tag);
    let (held_tx, held_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let holder = {
        let delivery = std::sync::Arc::clone(&delivery);
        std::thread::spawn(move || {
            let _guard = delivery.waves.lock().expect("delivery map");
            held_tx.send(()).expect("held");
            let _ = release_rx.recv();
        })
    };
    held_rx.recv().expect("the holder owns the map");
    let mut queue = crate::admission::Queue::new();
    let (_tx, work) = std::sync::mpsc::sync_channel(1);
    let mut metrics = Metrics::default();
    let started = std::time::Instant::now();
    let outcome = await_announced_wave(
        &mut queue,
        &work,
        &mut metrics,
        &delivery,
        tag,
        std::time::Duration::from_millis(50),
    );
    release_tx.send(()).expect("release");
    holder.join().expect("holder");
    assert_eq!(outcome, WaveWait::Deadline { present: 0 });
    assert!(
        started.elapsed() < std::time::Duration::from_secs(2),
        "the bound must fire while the map is held: {:?}",
        started.elapsed()
    );
}

/// The deployment replay's shape on a CPU world: 25 lanes whose declared bodies
/// are larger than a loopback buffer are announced to four rank fronts,
/// then the writer parks mid-body (a world front blocked in `write_all`
/// looks exactly like this from the rank). No lane ever reaches a handoff,
/// so the old idle dispatch waited in `work.recv()` forever. The announced
/// headers must arm the no-byte bound, `/health` must answer on each
/// front's own thread throughout, and the wait must end in a typed stall.
#[test]
fn a_large_lane_body_that_stops_arriving_is_a_typed_stall_and_health_answers() {
    use std::io::{Read as _, Write as _};
    const RANKS: usize = 4;
    const LANES: usize = 25;
    const DECLARED_BODY: usize = 8 << 20;
    const SENT_BODY: usize = 64 << 10;
    static PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let mut writers = Vec::with_capacity(RANKS);
    let mut ranks = Vec::with_capacity(RANKS);
    for _ in 0..RANKS {
        let (addr, work, delivery) = spawn_pre_handoff_front(
            std::sync::Arc::new(crate::accept::Limit::bounded(LANES + 4).expect("limit")),
            std::time::Duration::from_secs(5),
            LANES,
            &PENDING,
        );
        let (stop_tx, stop_rx) = std::sync::mpsc::channel();
        let writer = std::thread::spawn(move || {
            let mut held = Vec::with_capacity(LANES);
            for lane in 0..LANES {
                let Ok(mut stream) = std::net::TcpStream::connect(addr) else {
                    continue;
                };
                let head = format!(
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n\
                         Content-Type: application/json\r\n\
                         X-Ember-Wave-Id: 9001\r\nX-Ember-Wave-Lane: {lane}\r\n\
                         X-Ember-Wave-Lanes: {LANES}\r\n\
                         Content-Length: {DECLARED_BODY}\r\n\r\n"
                );
                if stream.write_all(head.as_bytes()).is_err() {
                    continue;
                }
                // The declared body is larger than any loopback buffer.
                // Writing only a prefix and then parking is what a front
                // blocked in `write_all` looks like from the rank.
                let _ = stream.write_all(&vec![b'x'; SENT_BODY]);
                held.push(stream);
            }
            let _ = stop_rx.recv();
            drop(held);
        });
        writers.push((stop_tx, writer));
        ranks.push((addr, work, delivery));
    }
    for (_, _, delivery) in &ranks {
        wait_for_pre_handoff(
            || delivery.announced(9001) == Some((LANES, 0)),
            "every announced lane to be visible before its body completes",
        );
    }
    // `/health` is answered by the front, not queued behind the wave.
    for (addr, _, _) in &ranks {
        let mut probe = std::net::TcpStream::connect(addr).expect("health connect");
        probe
            .set_read_timeout(Some(std::time::Duration::from_secs(2)))
            .expect("read timeout");
        probe
            .write_all(b"GET /health HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\r\n")
            .expect("health write");
        let mut reply = String::new();
        probe.read_to_string(&mut reply).expect("health reply");
        assert!(
            reply.starts_with("HTTP/1.1 200"),
            "the health probe must not wait on the wave: {reply}"
        );
        let body = reply.split_once("\r\n\r\n").expect("the reply body").1;
        let body: serde_json::Value = serde_json::from_str(body).expect("health JSON");
        assert_eq!(body["status"], "ok", "{reply}");
        assert_eq!(
            body["engram_warm"]["state"], "off",
            "this CPU world installs no warm: {reply}"
        );
    }
    // Not one lane was handed off, yet the announced set has a bound.
    for (_, work, delivery) in &ranks {
        let reason = match wait_for_idle_job(work, delivery, std::time::Duration::from_millis(150))
        {
            IdleWake::Stalled(reason) => reason,
            IdleWake::Job(_) => panic!("no lane body completed, so no job is due"),
            IdleWake::Shutdown => panic!("no shutdown was requested"),
            IdleWake::Disconnected => panic!("the front must stay open"),
        };
        assert!(reason.contains("wave 9001"), "{reason}");
        assert!(reason.contains("no byte"), "{reason}");
    }
    for (stop, writer) in writers {
        let _ = stop.send(());
        writer.join().expect("writer");
    }
}

/// A reader pool smaller than the wave is not a hang: a lane body is read
/// before the front needs a queue permit, and a lane the rank cannot accept
/// is a typed loss. The wave resolves promptly as `Lost`, never `Ready`
/// with a subset and never at the liveness bound.
#[test]
fn a_reader_pool_smaller_than_the_wave_is_a_typed_loss_not_a_hang() {
    use std::io::Write as _;
    const LANES: usize = 8;
    const KEPT: usize = 3;
    static PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let (addr, work, delivery) = spawn_pre_handoff_front(
        std::sync::Arc::new(crate::accept::Limit::bounded(KEPT).expect("limit")),
        std::time::Duration::from_secs(5),
        KEPT,
        &PENDING,
    );
    let body = vec![b'{'; 200 << 10];
    for lane in 0..LANES {
        let mut stream = std::net::TcpStream::connect(addr).expect("lane connect");
        let head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n\
                 Content-Type: application/json\r\n\
                 X-Ember-Wave-Id: 31\r\nX-Ember-Wave-Lane: {lane}\r\n\
                 X-Ember-Wave-Lanes: {LANES}\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        stream.write_all(head.as_bytes()).expect("lane head");
        // A full body is read even when the queue is already full; the
        // refusal happens after the read, never in place of it.
        stream.write_all(&body).expect("lane body");
    }
    wait_for_pre_handoff(|| delivery.is_complete(31), "every lane handled");
    let mut queue = crate::admission::Queue::new();
    let mut metrics = Metrics::default();
    let started = std::time::Instant::now();
    let outcome = await_announced_wave(
        &mut queue,
        &work,
        &mut metrics,
        &delivery,
        WaveTag {
            id: 31,
            lane: 0,
            lanes: LANES,
        },
        std::time::Duration::from_secs(2),
    );
    assert_eq!(
        outcome,
        WaveWait::Lost { present: KEPT },
        "the overflow lanes are losses, not a slow write"
    );
    assert!(
        started.elapsed() < std::time::Duration::from_secs(1),
        "a proven loss must resolve immediately: {:?}",
        started.elapsed()
    );
}

/// Malformed reads are counted once at ingest and never enter the admission
/// queue, so they cannot occupy a wave slot or raise `queued`.
#[test]
fn ingest_job_drops_malformed_without_a_wave_slot() {
    let (server, client) = pair();
    drop(client);
    let job = Job {
        stream: server.stream,
        request: None,
        enqueued_at: std::time::Instant::now(),
        wave: None,
        wave_checked: false,
        permit: None,
    };
    let mut queue = crate::admission::Queue::new();
    let mut metrics = Metrics::default();
    assert!(!ingest_job(&mut queue, &mut metrics, job));
    assert!(queue.is_empty(), "a malformed job never enters the queue");
    assert_eq!(metrics.errors, 1);
}

/// A request that arrives on the reader channel while a decode wave is
/// running never passes through `ingest_job`, so the pull seam must parse
/// its headers itself. Without that, the boundary sees an empty wave, the
/// coordinator returns no delta, and the job is parked outside the cohort.
#[test]
fn a_mid_wave_arrival_from_the_reader_channel_keeps_its_wave_tag() {
    let (tagged_server, tagged_client) = pair();
    drop(tagged_client);
    let (plain_server, plain_client) = pair();
    drop(plain_client);
    let (arrivals, work) = std::sync::mpsc::channel();
    arrivals
        .send(Job {
            stream: tagged_server.stream,
            request: Some((
                "POST".to_string(),
                "/v1/chat/completions".to_string(),
                Vec::new(),
                "POST /v1/chat/completions HTTP/1.1\r\n\
                     X-Ember-Wave-Id: 41\r\nX-Ember-Wave-Lane: 1\r\n\
                     X-Ember-Wave-Lanes: 2\r\n"
                    .to_string(),
            )),
            enqueued_at: std::time::Instant::now(),
            wave: None,
            wave_checked: false,
            permit: None,
        })
        .expect("the reader channel takes the tagged job");
    arrivals
        .send(Job {
            stream: plain_server.stream,
            request: Some((
                "GET".to_string(),
                "/health".to_string(),
                Vec::new(),
                String::new(),
            )),
            enqueued_at: std::time::Instant::now(),
            wave: None,
            wave_checked: false,
            permit: None,
        })
        .expect("the reader channel takes the untagged job");
    let mut queue = crate::admission::Queue::new();
    let mut held = std::collections::VecDeque::new();
    pull_held_jobs(&mut held, &mut queue, &work, None);
    assert_eq!(held.len(), 2, "both channel jobs are held");
    assert_eq!(
        held[0].wave,
        Some(WaveTag {
            id: 41,
            lane: 1,
            lanes: 2
        }),
        "a mid-wave arrival keeps the tag its headers name"
    );
    assert_eq!(held[1].wave, None, "an untagged job stays untagged");
    assert!(queue.is_empty(), "the empty queue contributes nothing");
}

/// The stub dispatcher: eight stamped jobs with a 70 us spread form `[4,4]`,
/// and each wave's `waited` is measured from the oldest job's stamp.
#[test]
fn stub_dispatcher_forms_four_and_four_from_stamped_jobs() {
    let base = std::time::Instant::now();
    let mut queue = crate::admission::Queue::new();
    let mut peers = Vec::new();
    for i in 0..8u64 {
        let (server, client) = pair();
        peers.push(client);
        queue.push(
            base + std::time::Duration::from_micros(i * 10),
            Job {
                stream: server.stream,
                request: Some((
                    "POST".to_string(),
                    "/v1/chat/completions".to_string(),
                    Vec::new(),
                    String::new(),
                )),
                enqueued_at: base + std::time::Duration::from_micros(i * 10),
                wave: None,
                wave_checked: false,
                permit: None,
            },
        );
    }
    let policy = crate::admission::Policy::fixed(2_000, 0);
    let mut waves = Vec::new();
    for _ in 0..2 {
        match queue.next(
            base + std::time::Duration::from_micros(70),
            4,
            policy,
            false,
        ) {
            crate::admission::Launch::Now { items, waited, .. } => {
                assert!(waited <= policy.hold);
                waves.push(items.len());
            }
            other => panic!("expected a launch, got {other:?}"),
        }
    }
    assert_eq!(waves, vec![4, 4]);
}

/// Queue overflow is a 429 with Retry-After and the structured body, written
/// before the owning thread sees the request.
#[test]
fn queue_overflow_is_a_429_with_retry_after() {
    let (mut server, client) = pair();
    let before = QUEUE_REJECTIONS.load(std::sync::atomic::Ordering::Relaxed);
    reject_queue_full(&mut server.stream, WireProtocol::Chat);
    drop(server);
    assert_eq!(
        QUEUE_REJECTIONS.load(std::sync::atomic::Ordering::Relaxed),
        before + 1
    );
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 429"), "{reply}");
    assert!(reply.contains("Retry-After: 1"), "{reply}");
    assert_eq!(json_body(&reply)["error"]["code"], "queue_full");
}

/// A plan-boundary timeout is a **retryable** refusal, not an internal
/// error. The acceptance replay counted 273 x HTTP 500 `internal_error`
/// from these waves; the world was alive and the wave published no
/// success, so the client can retry. The typed status is 503 with
/// `Retry-After`, and the typed cause survives the context layers the
/// wave path adds (the downcast searches the anyhow chain).
#[test]
fn a_plan_timeout_is_a_retryable_503_with_retry_after() {
    let error =
        anyhow::Error::new(crate::launch_plan::PlanTimeout { key: 30 }).context("wave 30 failed");
    let (status, body) = error_response(&error, false);
    assert_eq!(status, "503 Service Unavailable");
    let payload: serde_json::Value = serde_json::from_str(&body).expect("a JSON body");
    assert_eq!(
        payload["error"]["code"], "plan_boundary_timeout",
        "a timeout must not be reported as internal_error: {payload}"
    );
    assert_ne!(payload["error"]["code"], "internal_error");

    let (mut server, client) = pair();
    assert!(server.fail_for(WireProtocol::Chat, &error, false));
    drop(server);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 503"), "{reply}");
    assert!(reply.contains("Retry-After: 1"), "{reply}");
    assert_eq!(json_body(&reply)["error"]["code"], "plan_boundary_timeout");
}

/// The launch gate has its own 30 s fail-safe. A gate timeout is a world
/// abort, but its lanes still get the retryable service-unavailable shape
/// rather than the generic internal error: the wave published nothing and
/// the world is restarting. A shape/identity mismatch keeps the 500: that
/// is a real divergence, not a retryable liveness failure.
#[test]
fn a_launch_gate_timeout_is_a_retryable_503() {
    let at = ember_cuda::LaunchIdentity::new(3, 7, "decode1");
    let error = anyhow::Error::new(ember_cuda::LaunchGateError::TimedOut {
        waiting: 1,
        degree: 4,
        timeout: std::time::Duration::from_secs(30),
        rank: 2,
        at,
        states: vec![(0, Some(at)), (1, None), (2, Some(at)), (3, None)],
    })
    .context("wave 3 failed");
    let (status, body) = error_response(&error, false);
    assert_eq!(status, "503 Service Unavailable");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&body).expect("a JSON body")["error"]["code"],
        "launch_gate_timeout"
    );
    let (mut server, client) = pair();
    assert!(server.fail_for(WireProtocol::Chat, &error, false));
    drop(server);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 503"), "{reply}");
    assert!(reply.contains("Retry-After: 1"), "{reply}");

    let mismatch = ember_cuda::LaunchGateError::ShapeMismatch {
        expected: ember_cuda::BatchFingerprint::new(2, &[2]),
        actual: ember_cuda::BatchFingerprint::new(3, &[2, 1]),
        generation: 3,
    };
    let (status, body) = error_response(&anyhow::Error::new(mismatch), false);
    assert_eq!(status, "500 Internal Server Error");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&body).expect("a JSON body")["error"]["code"],
        "internal_error"
    );
}

/// Every other wave failure keeps the generic 500 and no Retry-After: this
/// is an exception for the typed recoverable round, not a blanket
/// "retry every wave".
#[test]
fn a_generic_wave_failure_keeps_the_internal_error() {
    let error = anyhow::anyhow!("the ranks staged different shapes");
    let (status, body) = error_response(&error, false);
    assert_eq!(status, "500 Internal Server Error");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&body).expect("a JSON body")["error"]["code"],
        "internal_error"
    );
    let (mut server, client) = pair();
    assert!(server.fail_for(WireProtocol::Chat, &error, false));
    drop(server);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 500"), "{reply}");
    assert!(!reply.contains("Retry-After:"), "{reply}");
}

/// The total pending bound covers the channel and the dispatch queue: two
/// slots, third refused, release admits again, and it never goes negative.
#[test]
fn the_total_pending_bound_counts_every_queued_job() {
    static TEST_PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let first = PendingPermit::acquire(&TEST_PENDING, 2).expect("first slot");
    let second = PendingPermit::acquire(&TEST_PENDING, 2).expect("second slot");
    assert!(
        PendingPermit::acquire(&TEST_PENDING, 2).is_none(),
        "third slot is refused"
    );
    drop(second);
    let readmitted =
        PendingPermit::acquire(&TEST_PENDING, 2).expect("a launched wave frees its slots");
    assert_eq!(TEST_PENDING.load(std::sync::atomic::Ordering::SeqCst), 2);
    drop(readmitted);
    drop(first);
    assert_eq!(
        TEST_PENDING.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "every permit returned its slot"
    );
}

/// A `Job` owns its pending slot: dropping the job, including one abandoned
/// in a held deque, returns it without any manual release.
#[test]
fn dropping_a_job_returns_its_pending_slot() {
    static TEST_PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let job = |server: NetConn| Job {
        stream: server.stream,
        request: Some((
            "POST".to_string(),
            "/v1/chat/completions".to_string(),
            Vec::new(),
            String::new(),
        )),
        enqueued_at: std::time::Instant::now(),
        wave: None,
        wave_checked: false,
        permit: Some(PendingPermit::acquire(&TEST_PENDING, 4).expect("slot")),
    };
    let held = job(pair().0);
    assert_eq!(TEST_PENDING.load(std::sync::atomic::Ordering::SeqCst), 1);
    drop(held);
    assert_eq!(
        TEST_PENDING.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "a dropped job returns its slot even without being dispatched"
    );

    // Three jobs abandoned together (an aborted `held` deque) release all
    // three: the abort path needs no per-job release loop.
    let mut abandoned: std::collections::VecDeque<Job> = std::collections::VecDeque::new();
    for _ in 0..3 {
        abandoned.push_back(job(pair().0));
    }
    assert_eq!(TEST_PENDING.load(std::sync::atomic::Ordering::SeqCst), 3);
    drop(abandoned);
    assert_eq!(
        TEST_PENDING.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "an abandoned wave's held queue releases every permit"
    );
}

/// A malformed read is answered exactly once (400) and is never sent to the
/// queue, so it cannot draw a second 429 or occupy a channel slot.
#[test]
fn a_malformed_read_is_answered_once_and_not_enqueued() {
    let (mut server, client) = pair();
    let counter = std::sync::atomic::AtomicU64::new(0);
    reject_malformed(
        &mut server.stream,
        &anyhow::anyhow!("bad headers"),
        &counter,
    );
    drop(server);
    let reply = read_reply(client);
    assert_eq!(
        reply.matches("HTTP/1.1").count(),
        1,
        "one status line: {reply}"
    );
    assert!(status_line(&reply).starts_with("HTTP/1.1 400"), "{reply}");
    assert!(
        !reply.contains("429"),
        "no second queue-full response: {reply}"
    );
    assert_eq!(counter.load(std::sync::atomic::Ordering::Relaxed), 1);
}

/// The per-lane default slice follows the backing, not the declared table
/// row. 8,208 backed pages over four lanes is 2,052 per lane; a 32-lane
/// boot that maps 65,536 pages gets 2,048 per lane (1,010 pages of 128k
/// between two such lanes), where the declared 8,192-entry row would have
/// handed out 256 and refused the request by construction.
#[test]
fn the_page_stride_follows_the_backing() {
    assert_eq!(pages_per_request_for(16384, 4, Some(8208)), 2052);
    assert_eq!(pages_per_request_for(16384, 4, None), 4096);
    assert_eq!(pages_per_request_for(16384, 4, Some(100)), 25);
    assert_eq!(pages_per_request_for(0, 4, Some(8208)), 2052);
    assert_eq!(pages_per_request_for(8192, 32, Some(65_536)), 2048);
    assert_eq!(lane_page_ceiling_for(Some(8208), 2052, 0), Some(8208));
    assert_eq!(lane_page_ceiling_for(Some(8208), 2052, 3), Some(8208));
    assert_eq!(lane_page_ceiling_for(None, 4096, 3), None);
}

/// The ticket's capacity proof at the admission seam: a 32-lane boot that
/// maps the 8 GiB pool (73,728 pages here) places 32 concurrent
/// 129,280-token windows (1,010 pages each, 32,320 total) without overlap.
/// The same window is placed at a one-lane boot. A request past the pool
/// gets the typed `context_limit` with the real page math, and a request
/// that only loses to a live lane waits instead of being refused.
#[test]
fn a_128k_window_fits_at_width_32_and_past_the_pool_it_is_typed() {
    const PAGE_TOKENS: u32 = 128;
    const PROMPT: usize = 131_072;
    const BUDGET: u32 = 256;
    const PAGES: usize = 1_010;
    const BACKED: u64 = 73_728;
    let empty = std::collections::VecDeque::new();

    // One lane gets the whole pool.
    match place_page_window(PAGE_TOKENS, PROMPT, BUDGET, Some(BACKED), &empty, &[]) {
        PagePlacement::Fit(0) => {}
        _ => panic!("a 128k window must start at page 0 when the pool is empty"),
    }

    // 32 lanes, each with the same request: every placement is disjoint and
    // inside the backing.
    let mut active: Vec<(i64, usize)> = Vec::new();
    for lane in 0..32 {
        match place_page_window(PAGE_TOKENS, PROMPT, BUDGET, Some(BACKED), &empty, &active) {
            PagePlacement::Fit(base) => {
                assert!(
                    base >= 0 && base as u64 + PAGES as u64 <= BACKED,
                    "lane {lane} base {base} is outside the backing"
                );
                active.push((base, PAGES));
            }
            _ => panic!("lane {lane} must be admitted at width 32"),
        }
    }
    let mut sorted = active.clone();
    sorted.sort_unstable();
    for pair in sorted.windows(2) {
        assert!(
            pair[0].0 + pair[0].1 as i64 <= pair[1].0,
            "windows overlap: {pair:?}"
        );
    }
    assert_eq!(sorted.last().copied(), Some((31_310, PAGES)));

    // Genuinely past the whole pool: 9,500,001 tokens need 74,219 pages,
    // more than the 73,728 this boot mapped. This is the typed refusal,
    // not a static-slice construction.
    match place_page_window(PAGE_TOKENS, 9_500_000, 1, Some(BACKED), &empty, &[]) {
        PagePlacement::TooLarge(e) => {
            let message = e.to_string();
            assert!(
                message.contains("needs 74219 pages of 128 tokens"),
                "{message}"
            );
            assert!(message.contains("mapped 73728 pages"), "{message}");
        }
        _ => panic!("an over-pool request must be refused"),
    }

    // The pool could hold it, but a live lane leaves no room: wait, do not
    // refuse. Once that lane finishes the same call fits at page 0.
    match place_page_window(
        PAGE_TOKENS,
        PROMPT,
        BUDGET,
        Some(2_000),
        &empty,
        &[(0, 1_500)],
    ) {
        PagePlacement::Wait => {}
        _ => panic!("a blocked window must wait for pages"),
    }
    match place_page_window(PAGE_TOKENS, PROMPT, BUDGET, Some(2_000), &empty, &[]) {
        PagePlacement::Fit(0) => {}
        _ => panic!("the same window fits once the live lane is gone"),
    }
}

pub(crate) fn backed_pages(pages: u64) -> BackedPages {
    BackedPages {
        pages,
        page_bytes: 32_768,
    }
}

/// The paged boot is opt-in and fails closed: each unsupported fact is refused
/// by name before the listener exists, and a valid boot fixes the capacity.
/// Speculation is not one of those facts: an `--mtp` boot takes the same pool.
#[test]
fn the_paged_boot_refuses_every_unstated_prerequisite_by_name() {
    let valid = || {
        kv_pool_boot(
            2_000,
            true,
            false,
            16,
            16,
            true,
            16_384,
            40_000,
            Some(backed_pages(8_208)),
        )
    };
    assert_eq!(
        valid(),
        Ok(Some(KvPoolBoot {
            capacity_pages: 2_000,
            page_tokens: 16,
            page_table_reach: 16_384,
        }))
    );
    assert_eq!(
        kv_pool_boot(0, true, false, 16, 16, true, 16_384, 0, None),
        Ok(None),
        "0 is the flag's default and means the legacy path"
    );
    let refuse = |requested, contract, prefix, cache, serving, table, reach, ctx, backed| {
        kv_pool_boot(
            requested, contract, prefix, cache, serving, table, reach, ctx, backed,
        )
        .expect_err("must refuse")
    };
    assert!(refuse(
        1,
        false,
        false,
        16,
        16,
        true,
        16_384,
        40_000,
        Some(backed_pages(8))
    )
    .contains("--contract"));
    assert!(refuse(
        1,
        true,
        false,
        0,
        0,
        true,
        16_384,
        40_000,
        Some(backed_pages(8))
    )
    .contains("cache.page_tokens"));
    assert!(refuse(
        1,
        true,
        false,
        16,
        32,
        true,
        16_384,
        40_000,
        Some(backed_pages(8))
    )
    .contains("page size disagrees"));
    assert!(refuse(
        1,
        true,
        false,
        16,
        16,
        false,
        16_384,
        40_000,
        Some(backed_pages(8))
    )
    .contains("page_tables"));
    assert!(refuse(1, true, false, 16, 16, true, 16_384, 40_000, None).contains("mapped none"));
    assert!(refuse(
        9_000,
        true,
        false,
        16,
        16,
        true,
        16_384,
        40_000,
        Some(backed_pages(8_208))
    )
    .contains("exceeds"));
    assert!(refuse(
        1,
        true,
        false,
        16,
        16,
        true,
        2_000,
        40_000,
        Some(backed_pages(8_208))
    )
    .contains("page_tables row holds 2000"));
}

/// Admission is all-or-nothing and names the shortfall. A request that fits
/// leases exactly its pages; a second one that needs more than remains is
/// refused without taking a partial slice, and a dropped lease returns the
/// pages (the cancellation path).
#[test]
fn a_pooled_admission_leases_its_window_and_refuses_with_the_shortfall() {
    let pool = PagePool::new(4);
    let admitted = kv_pool_lease_request(&pool, 16, 30, 1).expect("2 of 4 pages fit");
    assert_eq!(admitted.ids, vec![0, 1]);
    assert_eq!(admitted.lease.len(), 2);
    assert_eq!(pool.in_use(), 2);

    let refused =
        kv_pool_lease_request(&pool, 16, 40, 8).expect_err("3 pages do not fit the 2 that remain");
    assert_eq!(
        refused,
        KvPoolExhausted {
            wanted: 3,
            available: 2
        }
    );
    assert!(refused.to_string().contains("short by 1"), "{refused}");
    assert_eq!(pool.in_use(), 2, "the refusal took nothing");

    drop(admitted);
    assert_eq!(pool.free_pages(), 4, "a cancelled request leaked nothing");
}

/// The acceptance burst: eight short lanes never need the 40k x 8
/// reservation. The pool holds eight 249-page lanes, frees every burst and
/// yields the same ids next time; a ninth lane is refused, not aliased.
#[test]
fn an_eight_lane_short_burst_reuses_pages_inside_a_tenth_of_the_old_reservation() {
    let page_tokens = 16;
    let short_pages = page_count_for(page_tokens, 3_968, 1);
    assert_eq!(short_pages, 249);
    let pool = PagePool::new(8 * short_pages);
    let old_reservation_pages = page_count_for(page_tokens, 40_000, 1) * 8;
    assert!(
        old_reservation_pages > pool.capacity() * 10,
        "the old sizing would reserve {old_reservation_pages} pages for the same plan"
    );

    let mut peak = 0usize;
    let mut first_id = None;
    for round in 0..20 {
        let mut leases = Vec::new();
        for _ in 0..8 {
            leases.push(pool.lease(short_pages).expect("eight short lanes fit"));
        }
        peak = peak.max(pool.in_use());
        assert!(peak <= pool.capacity());
        assert_eq!(pool.free_pages(), 0, "8 lanes x 249 pages fills the pool");
        match &first_id {
            None => first_id = Some(leases[0].pages().to_vec()),
            Some(first) => assert_eq!(
                leases[0].pages(),
                first.as_slice(),
                "the same burst must reuse the same ids in round {round}"
            ),
        }
        let ninth = pool
            .lease(short_pages)
            .expect_err("a ninth lane does not fit");
        assert_eq!(ninth.available, 0);
        assert_eq!(ninth.wanted, short_pages);
        drop(leases);
        assert_eq!(pool.free_pages(), pool.capacity(), "round {round} leaked");
    }
    assert_eq!(peak, 8 * short_pages);
    assert!(peak * 10 <= old_reservation_pages);
    assert_eq!(pool.watermark(), peak);
}

/// The official reservation: fourteen 165k-token agent prompts with a 384k
/// `max_tokens` fit a real 73 728-page pool because each lane reserves its
/// prompt plus one answer page, not the whole answer window. The eager
/// reservation needed 60 060 pages for the same burst.
#[test]
fn fourteen_agent_lanes_fit_the_real_pool_at_384k_max_tokens() {
    let pool = PagePool::new(73_728);
    let needs = vec![pooled_admission_pages(128, 165_000, 384_000, 0, true); 14];
    assert!(
        needs.iter().all(|&need| need == 1_291),
        "prompt + one 128-token page: {needs:?}"
    );
    let leases = pool
        .lease_wave(&needs)
        .expect("fourteen quantum lanes fit the real pool");
    assert_eq!(leases.len(), 14);
    assert_eq!(pool.in_use(), 18_074);
    assert_eq!(pool.in_use(), 1_291 * 14);

    let eager = page_count_for(128, 165_000, 384_000);
    assert_eq!(
        eager, 4_290,
        "the old reservation reserved the whole window"
    );
    assert_eq!(eager * 14, 60_060);
    assert!(
        pool.in_use() < eager * 14,
        "the quantum rule reserves {} of {} eager pages",
        pool.in_use(),
        eager * 14
    );

    // The prompt floor is the pages the prompt alone occupies; quantum adds
    // exactly one page of answer.
    assert_eq!(
        pooled_admission_pages(128, 453_000, 384_000, 0, false),
        3_540
    );
    assert_eq!(
        pooled_admission_pages(128, 453_000, 384_000, 0, true),
        3_541
    );
    // A hit subtracts the pages its cached entry already owns.
    assert_eq!(
        pooled_admission_pages(128, 165_000, 384_000, 1_000, true),
        291
    );
    drop(leases);
}

/// The reservation question at the new omitted-limit rule: when the client
/// omits `max_tokens` the budget is the served window minus the prompt (the
/// declared context, 1,048,576 on the live package, lowered to the mapped KV).
/// The pooled chat path clamps the answer term to one page, so that budget
/// reserves prompt pages + 1 and the pool's lane count is unchanged; the static
/// path and the written-once-table arms reserve the whole window, which on a
/// boot that backs every page is the declared window (8,192 pages at 128
/// tokens) whatever the prompt.
#[test]
fn an_omitted_million_token_budget_reserves_one_answer_page_on_the_pooled_path() {
    const DECLARED: usize = 1_048_576;
    for prompt in [1_000usize, 165_000, 900_000] {
        let budget = (DECLARED - prompt) as u32;
        assert_eq!(
            pooled_admission_pages(128, prompt, budget, 0, true),
            prompt.div_ceil(128) + 1,
            "{prompt}: the pooled lease is prompt pages plus one answer page"
        );
        assert_eq!(
            page_count_for(128, prompt, budget),
            DECLARED / 128,
            "{prompt}: the static claim is the whole declared window"
        );
    }
    // The live pool is about 15.6M tokens (121,875 pages at 128 tokens). The
    // pooled arm still fits its 32-lane ceiling; the static arm's 8,192-page
    // claim admits 14 lanes.
    const POOL: usize = 121_875;
    let pooled = pooled_admission_pages(128, 165_000, (DECLARED - 165_000) as u32, 0, true);
    assert_eq!(pooled, 1_291);
    assert_eq!(14 * pooled, 18_074);
    assert_eq!(14 * (DECLARED / 128), 114_688);
    assert_eq!(
        POOL / (DECLARED / 128),
        14,
        "the static claim fits 14 lanes, not the 32-lane ceiling"
    );
    let pool = PagePool::new(POOL);
    let leases = pool
        .lease_wave(&vec![pooled; 32])
        .expect("the pooled arm still fits a 32-lane wave");
    assert_eq!(pool.in_use(), 32 * pooled);
    drop(leases);
}

/// The replay-8 boot's 124,143-page pool at the three owner prompt sizes
/// with the clients' 384k `max_tokens`. The quantum rule admits 96 / 66 / 35
/// lanes; the next lane is the first KV refusal. The eager full-window rule
/// would have admitted 28 / 25 / 18. `--max-batch 32` is a separate,
/// tighter ceiling at every size (tested below).
#[test]
fn the_replay_eight_pool_admits_96_66_35_lanes_at_384k_max_tokens() {
    const POOL: usize = 124_143;
    for (prompt, quantum, eager, eager_lanes, lanes) in [
        (165_000usize, 1_291usize, 4_290usize, 28usize, 96usize),
        (240_000, 1_876, 4_875, 25, 66),
        (453_000, 3_541, 6_540, 18, 35),
    ] {
        assert_eq!(
            pooled_admission_pages(128, prompt, 384_000, 0, true),
            quantum,
            "{prompt}: prompt plus one page"
        );
        assert_eq!(
            page_count_for(128, prompt, 384_000),
            eager,
            "{prompt}: the eager full-window lease"
        );
        assert_eq!(POOL / quantum, lanes, "{prompt}: quantum lanes in the pool");
        assert_eq!(
            POOL / eager,
            eager_lanes,
            "{prompt}: the pre-KVRESERVE full-window lanes"
        );
        assert!(
            (lanes + 1) * quantum > POOL,
            "{prompt}: lane {} is the first KV refusal",
            lanes + 1
        );

        let pool = PagePool::new(POOL);
        let leases = pool
            .lease_wave(&vec![quantum; lanes])
            .expect("the last legal quantum cohort fits");
        assert_eq!(pool.in_use(), lanes * quantum);
        drop(leases);
        let refused = pool
            .lease_wave(&vec![quantum; lanes + 1])
            .expect_err("one past the pool is a typed refusal");
        assert_eq!(refused.wanted, (lanes + 1) * quantum);
        assert_eq!(refused.available, POOL);
        assert_eq!(
            refused.shortfall(),
            (lanes + 1) * quantum - POOL,
            "{prompt}: the first refusal is short one more lane"
        );
    }
}

/// `--max-batch 32` binds before the pool at all three prompt sizes: 33
/// lanes still fit 124,143 pages, so lane 33 is a slot wait (the continuous
/// boundary returns `Wait`/`Retry`), not a `503 kv_pool_exhausted`. At 453k
/// the pool itself admits 35; the 36th lane would be the first KV refusal.
#[test]
fn the_batch_cap_binds_before_the_pool_at_the_replay_eight_defaults() {
    const POOL: usize = 124_143;
    for (_prompt, quantum) in [
        (165_000usize, 1_291usize),
        (240_000, 1_876),
        (453_000, 3_541),
    ] {
        let pool = PagePool::new(POOL);
        let leases = pool
            .lease_wave(&vec![quantum; 33])
            .expect("a 33rd lane fits the 124,143-page pool");
        assert_eq!(leases.len(), 33);
        drop(leases);
    }

    let pool = PagePool::new(POOL);
    assert!(pool.lease_wave(&vec![3_541; 35]).is_ok());
    assert_eq!(
        pool.lease_wave(&vec![3_541; 36])
            .expect_err("36 x 3,541 pages exceeds the pool")
            .shortfall(),
        36 * 3_541 - POOL
    );

    // The rank's slot check, not the pool, is what parks the 33rd lane.
    let mut lives = Vec::with_capacity(32);
    for slot in 0..32 {
        let (conn, _client) = pair();
        let mut lane = test_live(conn);
        lane.slot = slot;
        lives.push(lane);
    }
    assert_eq!(
        free_slot_for_lanes(&lives, 32),
        None,
        "a full 32-lane live set has no admission slot"
    );
    assert_eq!(free_slot_for_lanes(&lives[..31], 32), Some(31));
}

///  priced 96 resident 164k sessions at the same 124,143-page pool. A
/// 32-lane live set is inside that bound, not additive: cold lanes own their
/// prompt pages, and a warm lane's hit pins its entry plus one answer page.
/// The total is 96 / 66 / 35 sessions; the entries left beside 32 cold lanes
/// are 64 / 34 / 3, and beside 32 warm hits all 96 / 66 / 35 stay resident.
#[test]
fn thirty_two_live_lanes_fit_inside_the_96_66_35_session_bound() {
    const POOL: usize = 124_143;
    for (prompt, quantum, total) in [
        (164_000usize, 1_283usize, 96usize),
        (165_000, 1_291, 96),
        (240_000, 1_876, 66),
        (453_000, 3_541, 35),
    ] {
        let stored = prompt.div_ceil(128);
        assert_eq!(
            32 * quantum + (total - 32) * stored,
            total * stored + 32,
            "{prompt}: the live lanes are the same 32 sessions"
        );
        assert!(
            total * stored + 32 <= POOL,
            "{prompt}: {total} sessions plus 32 answer pages fit"
        );
        assert!(
            (total + 1) * stored + 32 > POOL,
            "{prompt}: session {} is the first capacity eviction",
            total + 1
        );
        assert_eq!(
            (POOL - 32 * quantum) / stored,
            total - 32,
            "{prompt}: cold lanes leave this many entries"
        );
        assert_eq!(32 + (POOL - 32 * quantum) / stored, total);
    }

    // The measured deployment: 36 sessions at the 164k median, 20 live at the
    // replay-8 peak, is 37.2 % of the pool and far from the 96 wall.
    let deployment_pages = 36 * 164_000usize.div_ceil(128) + 20;
    assert!(
        deployment_pages < POOL * 2 / 5,
        "36 x 1,282 + 20 = {deployment_pages} is 37.2% of the pool"
    );
}

/// A KV-pool refusal is the typed 503 the KVRESERVE arm promised; it never
/// carries `Retry-After` and never becomes the front's queue-full 429. The
/// 429 remains the queue bound's answer (`reject_queue_full`).
#[test]
fn a_pool_refusal_is_a_503_and_never_a_429_queue_full() {
    let error = anyhow::Error::new(KvPoolExhausted {
        wanted: 1_291,
        available: 1_290,
    });
    let (status, body) = error_response(&error, false);
    assert_eq!(status, "503 Service Unavailable");
    assert!(body.contains("\"kv_pool_exhausted\""), "{body}");
    assert!(!body.contains("queue_full"), "{body}");
    assert_eq!(retry_after_for(&error), None, "not the 429 contract");
}

/// A pooled lane leases its admission window and grows by exactly one page
/// when the next token crosses a page boundary, using the production
/// `PageLease::append` primitive so the ids keep one ownership epoch.
#[test]
fn a_pooled_lane_grows_one_page_at_a_boundary() {
    let pool = PagePool::new(8);
    let admitted = pooled_admission_pages(64, 60, 400, 0, true);
    assert_eq!(admitted, 2, "60 prompt tokens plus one 64-token page");
    let mut lease = pool.lease(admitted).expect("the admission window fits");
    let tag = lease.tag();
    let first = lease.pages().to_vec();
    assert_eq!(first.len(), 2);

    // Inside the reserved window no growth is due.
    assert_eq!(pages_through(64, 60 + 1), 1);
    assert_eq!(pages_through(64, 128), 2);
    assert_eq!(pages_through(64, 128 + 1), 3);
    let missing = pages_through(64, 128 + 1).saturating_sub(lease.len());
    assert_eq!(missing, 1, "the 129th token needs the third page");

    let mut tail = pool.lease(missing).expect("the pool grows one page");
    lease
        .append(&mut tail)
        .expect("append is the growth primitive");
    assert!(tail.is_empty(), "append moved every tail page");
    assert_eq!(lease.len(), 3);
    assert_eq!(
        lease.pages()[..2],
        first[..],
        "the prefix ids keep their order"
    );
    assert!(
        first.iter().all(|id| !lease.pages()[2..].contains(id)),
        "the appended page is disjoint from the admission pages"
    );
    assert_eq!(
        lease.tag(),
        tag,
        "append re-tags the tail to the admission lease's epoch"
    );
    assert_eq!(pool.in_use(), 3);
}

/// A pool refusal ends the lane that could not grow, never the wave: the
/// refused lease names the shortfall and takes nothing, a sibling's lease is
/// untouched, and the ended lane reports `finish_reason: "length"` with the
/// pool detail on the reply.
#[test]
fn pool_exhaustion_ends_a_lane_at_length_not_the_wave() {
    let pool = PagePool::new(2);
    let lane_lease = pool
        .lease(pooled_admission_pages(64, 60, 400, 0, true))
        .expect("the admission window fits");
    let before = lane_lease.pages().to_vec();
    assert_eq!(before.len(), 2);
    let refused = pool.lease(1).expect_err("the pool has no free page");
    assert_eq!(
        refused,
        KvPoolExhausted {
            wanted: 1,
            available: 0
        }
    );
    assert_eq!(
        lane_lease.pages(),
        before.as_slice(),
        "a refused growth leaves the sibling's lease untouched"
    );
    assert_eq!(pool.in_use(), 2);

    // The growth hook's end state is done but not stopped, which the reply
    // renderer maps to "length"; the extension block names the cause.
    let mut serving = replay_serving(false, &[], false);
    serving.kv_pool = Some(pool);
    let (conn, client) = pair();
    let mut lane = test_live(conn);
    lane.streaming = false;
    lane.done = true;
    lane.stopped = false;
    lane.finish_detail = Some("kv_pool_pages_exhausted");
    lane.pool_lease = Some(lane_lease);
    let mut first_error = None;
    assert!(
        serving.finish_lane(lane, &mut first_error).is_none(),
        "no pending world fact"
    );
    assert!(first_error.is_none(), "an exhausted lane is not a failure");

    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 200"), "{reply:?}");
    let body = json_body(&reply);
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    assert_eq!(
        body["ember"]["finish_detail"], "kv_pool_pages_exhausted",
        "the reply names why the lane ended early"
    );
}

/// The production growth hook, not a hand-built end state: a lane whose
/// next page the pool cannot fund is removed from the live set, marked
/// done-not-stopped, and named `kv_pool_pages_exhausted`; the hook returns
/// it so the wave finishes it without aborting its siblings.
#[test]
fn a_pool_exhausted_growth_hook_ends_only_that_lane() {
    let pool = PagePool::new(2);
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.kv_pool = Some(pool.clone());
    let lease = pool.lease(2).expect("the whole two-page pool");
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    // 32 prompt tokens at 16 tokens/page need page index 2 for the next
    // write; the lane owns two pages, so the hook asks for a third.
    lane.ids = vec![1; 32];
    lane.pages = lease.pages().iter().map(|page| *page as i32).collect();
    lane.pool_lease = Some(lease);
    lane.steps = 0;
    let mut live = vec![lane];

    let ended = serving.grow_decode_pages(&mut live);
    assert!(live.is_empty(), "the exhausted lane leaves the live set");
    assert_eq!(ended.len(), 1);
    assert!(ended[0].done, "the lane is finished");
    assert!(
        !ended[0].stopped,
        "not a model stop: the renderer maps it to length"
    );
    assert_eq!(
        ended[0].finish_detail,
        Some("kv_pool_pages_exhausted"),
        "the typed reason travels with the lane"
    );
    // The returned lane still holds its lease; dropping it at the lane
    // finalizer returns every page.
    drop(ended);
    assert_eq!(pool.free_pages(), 2, "the ended lane returns its lease");
}

/// growth exhaustion is a world decision. Four rank servings
/// hold the same two lanes with the same pool capacity; one rank's free
/// pages are spent by a resident prefix, so it cannot fund lane 1's next
/// page. Each rank reports its own growth verdict, the step plan ends lane 1
/// on all four at the same boundary, the client gets 200 + `length` + the
/// pool detail, and lane 0 keeps its grown page and decodes on every rank.
#[test]
fn a_pool_shortage_on_one_rank_ends_the_lane_on_all_four_and_the_sibling_decodes() {
    use crate::launch_plan::RetireReason;
    use crate::rank_group::RankWorld;
    use std::sync::Arc;

    const RANKS: usize = 4;
    let world = Arc::new(
        RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(10))
            .expect("a four-rank test world"),
    );
    // Rank -> (serving, lives, clients, resident hold). Capacity is 16 on
    // every rank; rank 1's hold leaves one free page where its peers leave
    // twelve, so it runs out of growth pages first.
    let mut servings = Vec::new();
    let mut lives: Vec<Vec<Live>> = Vec::new();
    let mut clients: Vec<Vec<TcpStream>> = Vec::new();
    let mut holds = Vec::new();
    for rank in 0..RANKS {
        let mut serving = replay_serving(false, &[], false);
        serving.page_tokens = 16;
        serving.max_tokens = 1_000_000;
        let pool = PagePool::new(16);
        let mut rank_lives = Vec::new();
        let mut rank_clients = Vec::new();
        for slot in 0..2i64 {
            let (conn, client) = pair();
            let mut lane = test_live(conn);
            lane.slot = slot;
            lane.ids = vec![1; 32];
            lane.budget = 4096;
            // Not the sampler's `-1` settle sentinel.
            lane.pending = 0;
            lane.streaming = false;
            // 32 prompt tokens + 16 committed steps = 48; the next token
            // crosses into page 3, so the lane owns two pages and asks for
            // one more.
            lane.steps = 15;
            let lease = pool.lease(2).expect("two admission pages");
            lane.pages = lease.pages().iter().map(|page| *page as i32).collect();
            lane.pool_lease = Some(lease);
            rank_lives.push(lane);
            rank_clients.push(client);
        }
        assert_eq!(pool.free_pages(), 12);
        let hold = if rank == 1 {
            Some(pool.lease(11).expect("the resident prefix keeps 11 pages"))
        } else {
            None
        };
        serving.kv_pool = Some(pool);
        servings.push(serving);
        lives.push(rank_lives);
        clients.push(rank_clients);
        holds.push(hold);
    }
    // One plan round: every rank grows what it can and reports the rest.
    let mut reports = Vec::new();
    for (rank, serving) in servings.iter_mut().enumerate() {
        let short = serving.grow_planned_decode_pages(&mut lives[rank]);
        assert_eq!(short.is_empty(), rank != 1, "rank {rank} growth verdict");
        if rank == 1 {
            assert_eq!(short.iter().copied().collect::<Vec<_>>(), vec![1]);
        }
        reports.push(serving.plan_report(&lives[rank], &[], 1, false, &short));
    }
    let plans: Vec<Arc<crate::launch_plan::StepPlan>> = {
        let mut threads = Vec::new();
        for (rank, report) in reports.into_iter().enumerate() {
            let world = Arc::clone(&world);
            threads.push(std::thread::spawn(move || {
                world.plan_step(rank, 7, report).expect("a world plan")
            }));
        }
        threads
            .into_iter()
            .map(|thread| thread.join().expect("a rank thread"))
            .collect()
    };
    for plan in &plans {
        assert_eq!(plan.lanes, vec![0], "only the funded lane launches");
        assert_eq!(
            plan.retire.get(&1),
            Some(&RetireReason::PoolExhausted),
            "the plan ends the lane on the whole world"
        );
        assert_eq!(plan.retire.len(), 1);
    }
    // Every rank applies the same plan: lane 1 ends at length, lane 0 keeps
    // its grown lease.
    for rank in 0..RANKS {
        let mut first_error = None;
        servings[rank].retire_planned_lanes(&mut lives[rank], &mut first_error, &plans[rank]);
        assert!(
            first_error.is_none(),
            "rank {rank} reported the end as a failure"
        );
        assert_eq!(lives[rank].len(), 1, "rank {rank} kept its sibling");
        assert_eq!(lives[rank][0].slot, 0);
        assert_eq!(
            lives[rank][0].pages.len(),
            3,
            "rank {rank} grew the sibling's page table"
        );
        let reply = read_reply(clients[rank].remove(1));
        assert!(
            status_line(&reply).starts_with("HTTP/1.1 200"),
            "rank {rank}: {reply:?}"
        );
        let body = json_body(&reply);
        assert_eq!(body["choices"][0]["finish_reason"], "length", "rank {rank}");
        assert_eq!(
            body["ember"]["finish_detail"], "kv_pool_pages_exhausted",
            "rank {rank}"
        );
        assert_eq!(
            servings[rank].metrics.kv_pool_growth_ended, 1,
            "rank {rank} counts the world's end"
        );
    }
    // The world never aborted: the gate has no failure, and the survivor
    // still owns a live lease on every rank.
    assert!(world.abort_reason().is_none());
    assert!(lives.iter().all(|rank| rank[0].pool_lease.is_some()));
    drop(holds); // the resident prefix's lease is not a lane end
}

/// Four ranks retire one lane with `RetireReason::Client`: the rank that
/// observed the hang-up writes nothing, so every peer must write nothing
/// too. A peer's truncated success tail is a lane divergence the world
/// front compares and aborts on.
#[test]
fn four_ranks_publish_the_same_bytes_for_a_client_retirement() {
    const RANKS: usize = 4;
    let plan = crate::launch_plan::StepPlan {
        retire: [(0, crate::launch_plan::RetireReason::Client)]
            .into_iter()
            .collect(),
        ..crate::launch_plan::StepPlan::default()
    };
    let responses: Arc<std::sync::Mutex<Vec<(usize, String)>>> =
        Arc::new(std::sync::Mutex::new(Vec::new()));
    std::thread::scope(|scope| {
        for rank in 0..RANKS {
            let plan = plan.clone();
            let responses = Arc::clone(&responses);
            scope.spawn(move || {
                let mut serving = replay_serving(false, &[], false);
                serving.world = true;
                serving.rank = rank;
                let (conn, client) = pair();
                let mut lane = test_live(conn);
                lane.slot = 0;
                // The rank that observed the hang-up; the peers did not.
                lane.gone = rank == 0;
                lane.done = true;
                let mut lives = vec![lane];
                let mut first_error = None;
                serving.retire_planned_lanes(&mut lives, &mut first_error, &plan);
                assert!(lives.is_empty(), "rank {rank}: the lane retires");
                assert!(first_error.is_none(), "rank {rank}: {first_error:#?}");
                drop(serving);
                responses.lock().unwrap().push((rank, read_reply(client)));
            });
        }
    });
    let responses = responses.lock().unwrap();
    let gone = &responses
        .iter()
        .find(|(rank, _)| *rank == 0)
        .expect("the observing rank")
        .1;
    assert!(gone.is_empty(), "the observing rank publishes no tail");
    for (rank, body) in responses.iter() {
        assert_eq!(
            body, gone,
            "rank {rank} published different terminal bytes for a Client retirement"
        );
    }
}

/// The successful chat body carries `ember.snapshot_slot` and
/// `ember.prefix`, both of which are this rank's admission bookkeeping.
/// The world plan owns the answer and usage; it has no row id. Four ranks
/// that sampled the same answer must publish the same bytes even when
/// their local rows and miss reasons differ.
#[test]
fn four_ranks_publish_the_same_bytes_for_rank_local_admission_diagnostics() {
    let (_tokenizer, ids) = replay_tokenizer();
    let answer: Vec<u32> = "hi".chars().map(|ch| ids[&ch]).collect();
    let prompt: Vec<u32> = "p".chars().map(|ch| ids[&ch]).collect();
    let mut bodies = Vec::new();
    for rank in 0..4usize {
        let mut serving = replay_serving(false, &[], false);
        serving.world = true;
        serving.rank = rank;
        let (conn, client) = pair();
        let mut lane = test_live(conn);
        lane.slot = 0;
        lane.streaming = false;
        lane.ids = prompt.clone();
        lane.out = answer.clone();
        lane.generated = answer.len();
        lane.stopped = true;
        lane.done = true;
        lane.budget = 8;
        lane.resume.prefix_len = 0;
        lane.resume.snapshot_slot = rank as i64;
        lane.prefix_view = Some(PrefixDecisionView {
            decision: "miss",
            reason: if rank == 0 { "page_window" } else { "identity" },
        });
        lane.req = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8
        });
        let mut first_error = None;
        assert!(
            serving.finish_lane(lane, &mut first_error).is_none(),
            "rank {rank}: a successful lane is finished"
        );
        assert!(first_error.is_none(), "rank {rank}: {first_error:#?}");
        let reply = read_reply(client);
        assert!(
            status_line(&reply).starts_with("HTTP/1.1 200"),
            "rank {rank}: {reply:?}"
        );
        bodies.push(reply);
    }
    let body_of = |reply: &str| {
        reply
            .split_once("\r\n\r\n")
            .map(|(_, body)| body.to_string())
            .expect("a complete response")
    };
    let first = body_of(&bodies[0]);
    assert_eq!(
        json_body(&bodies[0])["choices"][0]["message"]["content"],
        "hi"
    );
    for (rank, reply) in bodies.iter().enumerate() {
        let body = body_of(reply);
        assert!(
            crate::world_proxy::bodies_agree(body.as_bytes(), first.as_bytes()),
            "rank {rank} published a body the world front reads as a divergence: {body}"
        );
    }
}

/// A lane whose client left mid-step is held until the next plan names the
/// retirement. Finishing it here removed the slot from this rank's report
/// and turned the world's reason into `Lost`; the plan must see the lane
/// to say `Client` on every rank.
#[test]
fn a_client_gone_done_lane_waits_for_the_next_plan() {
    let (conn, client) = pair();
    let mut serving = replay_serving(false, &[], false);
    serving.world = true;
    let mut lane = test_live(conn);
    lane.slot = 0;
    lane.done = true;
    lane.gone = true;
    let mut first_error = None;
    let held = serving
        .finish_done_lane(lane, &mut first_error)
        .expect("the client-gone lane is held for the plan");
    assert!(held.done && held.gone);
    assert!(first_error.is_none(), "{first_error:#?}");
    drop(held);
    assert!(
        read_reply(client).is_empty(),
        "a held client-gone lane publishes no bytes"
    );
}

/// eviction is identical on every rank. The victim is a
/// pure function of the cache's `(last_used, seq, slot)` order and the free
/// target; the capacity is the world minimum (B1a) and every store,
/// restore and checkpoint is a plan decision, so four rank servings
/// with equal caches evict the same entry at the same boundary.
#[test]
fn four_ranks_evict_the_same_idle_prefix_at_the_same_boundary() {
    let mut servings = Vec::new();
    for _ in 0..4 {
        let mut serving = replay_serving(false, &[], false);
        serving.page_tokens = 16;
        let pool = PagePool::new(4);
        for (slot, last_used) in [(0i64, 3u64), (1, 1), (2, 2)] {
            let hold = pool.lease(1).expect("the entry's page");
            let mut entry = cached(&[1], slot, 0, 1);
            entry.last_used = last_used;
            entry.seq = last_used;
            entry.pages = hold.pages().iter().map(|page| *page as i32).collect();
            entry.stored_pages = hold.len();
            entry.lease = Some(hold);
            serving.cached.push_back(entry);
        }
        assert_eq!(pool.free_pages(), 1);
        serving.kv_pool = Some(pool);
        servings.push(serving);
    }
    let mut survivors = Vec::new();
    for serving in servings.iter_mut() {
        assert_eq!(
            serving.evict_idle_prefixes_until(2),
            1,
            "one idle entry funds the target"
        );
        assert_eq!(serving.kv_pool.as_ref().map(PagePool::free_pages), Some(2));
        survivors.push(
            serving
                .cached
                .iter()
                .map(|entry| entry.slot)
                .collect::<Vec<_>>(),
        );
    }
    assert_eq!(
        survivors[0],
        vec![0, 2],
        "the last-used entry is the victim"
    );
    assert!(
        survivors.iter().all(|slots| slots == &survivors[0]),
        "every rank keeps the same entries: {survivors:?}"
    );
}

/// A warm boot must reproduce the park's eviction order, not its file
/// order. The park writes `cached` in resident order, and resident order is
/// not the eviction order: a hit moves an entry to the front, while an
/// in-place extension advances `last_used` without moving it. The boot
/// renumbers the entries it still holds by the parked clock, so the first
/// idle eviction is the parked-oldest entry, as it was before the restart.
/// This pins the rank logic; `restore_warm_restart` feeds it each record's
/// parked `last_used` and boot `seq`.
#[test]
fn a_warm_boot_restores_the_parked_eviction_order() {
    let mut cache = std::collections::VecDeque::new();
    let mut restored = Vec::new();
    // (slot, boot seq, parked last_used). Admission order is the store's
    // file order (seq 1, 2, 3); the parked clock says slot 1 is oldest,
    // slot 2 next and slot 0 newest.
    for (slot, seq, parked) in [(0i64, 1u64, 100u64), (1, 2, 50), (2, 3, 75)] {
        let mut entry = cached(&[slot as u32 + 1], slot, 0, 1);
        entry.seq = seq;
        entry.last_used = 1_000 + seq;
        cache.push_back(entry);
        restored.push((parked, seq));
    }
    assert_eq!(
        idle_victim_index(&cache, 0).map(|index| cache[index].slot),
        Some(0),
        "without the parked rank, the file order makes the newest entry the victim"
    );
    assert_eq!(
        apply_parked_recency(&mut cache, 3, restored),
        3,
        "every admitted record is still resident"
    );
    assert_eq!(
        cache
            .iter()
            .map(|entry| (entry.last_used, entry.slot))
            .collect::<Vec<_>>(),
        vec![(3, 0), (1, 1), (2, 2)],
        "the parked clock becomes a boot-local rank"
    );
    // A record the ring reclaimed later in the pass is not a survivor; the
    // boot line must not count it as a restored session.
    assert_eq!(
        apply_parked_recency(&mut cache, 3, vec![(1, 99)]),
        0,
        "an admitted record that no longer owns a slot is not a survivor"
    );
    let mut keys: Vec<(u64, u64, i64)> = cache
        .iter()
        .map(|entry| (entry.last_used, entry.seq, entry.slot))
        .collect();
    keys.sort_unstable();
    assert_eq!(
        keys.iter().map(|(_, _, slot)| *slot).collect::<Vec<_>>(),
        vec![1, 2, 0],
        "eviction takes the parked-oldest entry first"
    );
    assert_eq!(
        idle_victim_index(&cache, 0).map(|index| cache[index].slot),
        Some(1)
    );
    // The restore pass advanced the boot clock once per admitted record.
    // A real next admission gets `last_used = 4`, above every rank, so it
    // cannot displace the parked order it just restored.
    let mut next = cached(&[9], 9, 0, 1);
    next.seq = 4;
    next.last_used = 4;
    cache.push_front(next);
    assert_eq!(
        idle_victim_index(&cache, 0).map(|index| cache[index].slot),
        Some(1),
        "a post-restore admission is newer than every restored rank"
    );
}

/// growth runs before the step plan while `self.cached` is
/// still live, so its idle-prefix eviction is real. The lane's next page is
/// funded by an idle entry's returned lease, not by a cache that a moved-out
/// `cached` made invisible.
#[test]
fn pool_growth_evicts_an_idle_prefix_at_the_plan_boundary() {
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = 16;
    let pool = PagePool::new(3);
    serving.kv_pool = Some(pool.clone());
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.slot = 0;
    lane.pending = 0;
    lane.ids = vec![1; 16];
    lane.steps = 16; // the 33rd token crosses into page 2
    let lease = pool.lease(2).expect("two admission pages");
    lane.pages = lease.pages().iter().map(|page| *page as i32).collect();
    lane.pool_lease = Some(lease);
    let mut live = vec![lane];
    // The idle entry owns the last page.
    let hold = pool.lease(1).expect("the idle prefix's page");
    let mut entry = cached(&[1, 2, 3], 9, 0, 1);
    entry.pages = hold.pages().iter().map(|page| *page as i32).collect();
    entry.stored_pages = hold.len();
    entry.lease = Some(hold);
    entry.last_used = 0;
    entry.seq = 0;
    serving.cached.push_back(entry);
    assert_eq!(pool.free_pages(), 0);

    let exhausted = serving.grow_planned_decode_pages(&mut live);
    assert!(exhausted.is_empty(), "idle eviction funded the page");
    assert!(serving.cached.is_empty(), "the idle entry was evicted");
    assert_eq!(live[0].pages.len(), 3, "the lane appended the freed page");
    assert_eq!(pool.free_pages(), 0);
}

/// At the replay-8 pool and a 453k prompt, a decode boundary that needs one
/// more page evicts one idle 164k session before it ends the lane: the
/// eviction is a cache loss (the next turn of that session prefills), not a
/// 503, a preemption, or a world abort.
#[test]
fn a_replay_eight_lane_evicts_an_idle_session_before_it_ends_at_length() {
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = 128;
    let pool = PagePool::new(124_143);
    serving.kv_pool = Some(pool.clone());
    // 31 sibling 453k lanes' admission pages + this lane's 3,541.
    let siblings = pool.lease(31 * 3_541).expect("the sibling lanes' pages");
    let lease = pool.lease(3_541).expect("the lane's admission window");
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.slot = 0;
    lane.pending = 0;
    lane.ids = vec![1; 453_000];
    lane.steps = 248; // the next token crosses into page 3,542
    lane.pages = lease.pages().iter().map(|page| *page as i32).collect();
    lane.pool_lease = Some(lease);
    // One idle 164k session (1,282 pages) and the rest of the pool held by
    // a lease no eviction can reclaim.
    let entry_lease = pool.lease(1_282).expect("the idle session's pages");
    let hold = pool.lease(9_549).expect("the rest of the pool");
    let mut entry = cached(&[1, 2, 3], 9, 0, 1_282);
    entry.key = test_boot(0x11, 128).key(vec![1; 164_096], test_render());
    entry.pages = entry_lease
        .pages()
        .iter()
        .map(|page| *page as i32)
        .collect();
    entry.stored_pages = 1_282;
    entry.lease = Some(entry_lease);
    entry.last_used = 0;
    entry.seq = 0;
    serving.cached.push_back(entry);
    assert_eq!(pool.free_pages(), 0);

    let mut live = vec![lane];
    let exhausted = serving.grow_planned_decode_pages(&mut live);
    assert!(exhausted.is_empty(), "the idle session funded the page");
    assert!(serving.cached.is_empty(), "one idle session was evicted");
    assert_eq!(live[0].pages.len(), 3_542, "the lane appended one page");
    assert_eq!(
        pool.free_pages(),
        1_281,
        "1,282 evicted pages minus the one the lane took"
    );
    drop(siblings);
    drop(hold);
}

/// With no idle session left to evict, the same boundary reports the lane
/// slot to the step plan instead of taking a page, evicting a pinned entry,
/// or failing the wave. `plan_step` makes the retirement a world decision;
/// the positive end state is pinned by
/// `pool_exhaustion_ends_a_lane_at_length_not_the_wave`.
#[test]
fn a_replay_eight_lane_with_no_idle_session_is_reported_for_world_retirement() {
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = 128;
    let pool = PagePool::new(124_143);
    serving.kv_pool = Some(pool.clone());
    let siblings = pool.lease(31 * 3_541).expect("the sibling lanes' pages");
    let lease = pool.lease(3_541).expect("the lane's admission window");
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.slot = 0;
    lane.pending = 0;
    lane.ids = vec![1; 453_000];
    lane.steps = 248;
    lane.pages = lease.pages().iter().map(|page| *page as i32).collect();
    lane.pool_lease = Some(lease);
    let hold = pool.lease(10_831).expect("every page no lane owns");
    assert_eq!(pool.free_pages(), 0);

    let mut live = vec![lane];
    let exhausted = serving.grow_planned_decode_pages(&mut live);
    assert_eq!(exhausted, std::collections::BTreeSet::from([0i64]));
    assert_eq!(live.len(), 1, "the hook does not drop the lane itself");
    assert_eq!(live[0].pages.len(), 3_541, "a refused growth takes no page");
    assert_eq!(pool.free_pages(), 0);
    drop(siblings);
    drop(hold);
}

/// a lane whose sampler left the settle sentinel publishes
/// no next token, so growth must neither evict for it nor spend the page the
/// decoding lane needs. Without the skip it would take the free page and
/// starve its sibling into a world-wide end.
#[test]
fn pool_growth_skips_a_lane_that_settles_before_the_step() {
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving
        .plan_override
        .as_mut()
        .expect("the replay plan")
        .buffers
        .push(ember_core::plan::BufferBinding {
            name: "request_pending_token".to_string(),
            capacity: 4,
            dtype: "int32".to_string(),
            shape: Vec::new(),
            device: None,
            offset: None,
            arena_selector: None,
        });
    let pool = PagePool::new(3);
    serving.kv_pool = Some(pool.clone());
    let mut live = Vec::new();
    for (slot, pending) in [(0i64, -1i64), (1, 0)] {
        let (conn, _client) = pair();
        let mut lane = test_live(conn);
        lane.slot = slot;
        lane.pending = pending;
        lane.ids = vec![1; 16];
        // 16 prompt tokens + 15 committed steps = 31; the next token is 32
        // and crosses into page 2.
        lane.steps = 15;
        let lease = pool.lease(1).expect("one admission page");
        lane.pages = lease.pages().iter().map(|page| *page as i32).collect();
        lane.pool_lease = Some(lease);
        live.push(lane);
    }
    assert_eq!(pool.free_pages(), 1);
    let exhausted = serving.grow_planned_decode_pages(&mut live);
    assert!(exhausted.is_empty(), "the decoding lane's page fit");
    assert_eq!(live[0].pages.len(), 1, "the settling lane did not grow");
    assert_eq!(live[1].pages.len(), 2, "the decoding lane grew one page");
    assert_eq!(pool.free_pages(), 0);
}

/// A lane the plan will retire for a client event or a local failure takes
/// no next step, so growth must not spend a page on it. Both skip branches
/// are exercised: the gone lane is first in the live set, so without the
/// filter it would take the one free page and starve the survivor.
#[test]
fn pool_growth_skips_lanes_the_plan_will_retire() {
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = 16;
    let pool = PagePool::new(4);
    serving.kv_pool = Some(pool.clone());
    let mut live = Vec::new();
    for slot in 0..3i64 {
        let (conn, _client) = pair();
        let mut lane = test_live(conn);
        lane.slot = slot;
        lane.pending = 0;
        lane.ids = vec![1; 16];
        lane.steps = 15; // the 32nd token crosses into page 2
        let lease = pool.lease(1).expect("one admission page");
        lane.pages = lease.pages().iter().map(|page| *page as i32).collect();
        lane.pool_lease = Some(lease);
        live.push(lane);
    }
    live[0].gone = true;
    live[1].failure = Some(anyhow::anyhow!("the lane was lost"));
    assert_eq!(pool.free_pages(), 1);
    let exhausted = serving.grow_planned_decode_pages(&mut live);
    assert!(exhausted.is_empty(), "the survivor's page fit");
    assert_eq!(live[0].pages.len(), 1, "the gone lane did not grow");
    assert_eq!(live[1].pages.len(), 1, "the failed lane did not grow");
    assert_eq!(live[2].pages.len(), 2, "the survivor grew one page");
    assert_eq!(pool.free_pages(), 0);
}

/// Pressure eviction is LRU over idle entries and never takes a pinned one:
/// a live request's restore source must survive, and a running request is
/// never preempted.
#[test]
fn idle_prefix_eviction_is_lru_and_never_takes_a_pinned_entry() {
    let mut entries = std::collections::VecDeque::new();
    for (slot, last_used) in [(0i64, 3u64), (1, 1), (2, 2)] {
        let mut entry = cached(&[1], slot, 0, 1);
        entry.last_used = last_used;
        entry.seq = last_used;
        entries.push_back(entry);
    }
    // The uniquely oldest entry is pinned: it must not be chosen at all.
    let mut pinned = cached(&[1], 9, 0, 1);
    pinned.last_used = 0;
    pinned.seq = 0;
    pinned.in_use = true;
    let pinned_slot = pinned.slot;
    entries.push_back(pinned);

    let mut order = Vec::new();
    while let Some(index) = idle_victim_index(&entries, 0) {
        let victim = entries.remove(index).expect("victim index is live");
        assert!(!victim.in_use, "a pinned entry is never an idle victim");
        assert_ne!(victim.slot, pinned_slot);
        order.push(victim.last_used);
    }
    assert_eq!(order, vec![1, 2, 3], "(last_used, seq, slot) LRU order");
    assert_eq!(entries.len(), 1, "the pinned entry is the sole survivor");
    assert!(entries[0].in_use);
}

/// The status surface names capacity, current use, the monotonic watermark and
/// the last/max per-request page counts, with or without a pool.
#[test]
fn the_status_surface_reports_pool_capacity_watermark_and_request_pages() {
    let pool = PagePool::new(8);
    let mut lease = pool.lease(3).expect("three pages");
    let body = metrics_body_with_pool(&Metrics::default(), Some(&pool));
    for expected in [
        "ember_kv_pool_capacity_pages 8",
        "ember_kv_pool_used_pages 3",
        "ember_kv_pool_free_pages 5",
        "ember_kv_pool_watermark_pages 3",
        "ember_kv_pool_request_pages_last 3",
        "ember_kv_pool_request_pages_max 3",
        "ember_kv_pool_requests_total 1",
        "ember_kv_pool_pages_leased_total 3",
        "ember_kv_pool_exhausted_total 0",
    ] {
        assert!(body.contains(expected), "missing {expected:?} in\n{body}");
    }
    lease.free().expect("free");
    let body = metrics_body_with_pool(&Metrics::default(), Some(&pool));
    assert!(body.contains("ember_kv_pool_used_pages 0"), "{body}");
    assert!(
        body.contains("ember_kv_pool_watermark_pages 3"),
        "the watermark is the run's peak, not the current use: {body}"
    );
    let off = metrics_body(&Metrics::default());
    assert!(
        !off.contains("ember_kv_pool"),
        "the default /metrics body must not gain pool series: {off}"
    );
}

/// A typed pool refusal that escapes a handler is a 503 with the stable public
/// code and the shortfall in the message.
#[test]
fn a_kv_pool_refusal_is_a_503_naming_the_shortfall() {
    let err = anyhow::Error::new(KvPoolExhausted {
        wanted: 10,
        available: 4,
    });
    let (status, body) = error_response(&err, false);
    assert_eq!(status, "503 Service Unavailable");
    assert!(body.contains("\"code\":\"kv_pool_exhausted\""), "{body}");
    assert!(body.contains("short by 6"), "{body}");
}

/// The logprob surface refusals are pre-admission `invalid_request` 400s,
/// and they are decided before the capability parse: on a template-replay
/// server with no logprob buffers the parse alone would answer
/// `logprobs_unavailable`, so the surface message winning is the regression
/// pin for the ordering.
#[test]
fn grammar_requests_are_refused_by_surface_then_capability() {
    let template = grammar_request_refusal(false, true, false).unwrap();
    assert_eq!(template.code(), "invalid_request");
    assert!(template.message().contains("--contract"));
    let missing = grammar_request_refusal(true, false, false).unwrap();
    assert_eq!(missing.code(), "grammar_unsupported");
    assert!(missing
        .message()
        .contains("unconstrained requests are still served"));
    let mtp = grammar_request_refusal(true, true, true).unwrap();
    assert_eq!(mtp.code(), "invalid_request");
    assert!(mtp.message().contains("--no-mtp"));
    assert!(grammar_request_refusal(true, true, false).is_none());
}

#[test]
fn logprob_surface_refusals_are_typed_400s_before_the_capability_parse() {
    let req = serde_json::json!({"logprobs": true});
    assert!(
        crate::logprobs_serve::parse_chat_logprobs(&req, None).is_err(),
        "the capability parse alone refuses a package with no logprob buffers"
    );
    let cases = [
        ("/v1/completions", true, false, "chat completions"),
        ("/v1/chat/completions", false, false, "--contract"),
        ("/v1/chat/completions", true, true, "--no-mtp"),
    ];
    for (path, contract, mtp, expected) in cases {
        let err = chat_input_logprobs_with_surface(
            path,
            &req,
            contract,
            mtp,
            None,
            &PromptLogprobSurface::Absent,
        )
        .err()
        .unwrap_or_else(|| panic!("{path}: logprobs must be refused"));
        let message = format!("{err:#}");
        assert!(
            message.contains(expected),
            "{path}: the surface refusal must win: {message}"
        );
        let (mut conn, client) = pair();
        let mut metrics = Metrics::default();
        reject_chat_input(&mut conn, &mut metrics, &err);
        drop(conn);
        let reply = read_reply(client);
        assert!(
            status_line(&reply).starts_with("HTTP/1.1 400"),
            "{path}: {reply}"
        );
        let body = json_body(&reply);
        assert_eq!(body["error"]["type"], "invalid_request_error", "{path}");
        assert_eq!(body["error"]["code"], "invalid_request", "{path}");
        assert_eq!(metrics.errors, 1, "{path}: the refusal is counted once");
    }

    // A request carrying no logprob control is not this seam's business.
    assert!(chat_input_logprobs_with_surface(
        "/v1/chat/completions",
        &serde_json::json!({}),
        true,
        false,
        None,
        &PromptLogprobSurface::Absent,
    )
    .is_ok());
}

pub(crate) fn prompt_buffer(
    name: &str,
    dtype: &str,
    shape: &[u64],
    capacity: u64,
) -> BufferBinding {
    BufferBinding {
        name: name.into(),
        capacity,
        dtype: dtype.into(),
        shape: shape.to_vec(),
        device: Some("stage".into()),
        offset: Some(0),
        arena_selector: None,
    }
}

pub(crate) fn prompt_graph(name: &str, source: u64) -> GraphContract {
    GraphContract {
        pending_token: None,
        name: name.into(),
        kind: SCORED_PREFILL_KIND,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: vec![ember_core::contract::ContractInput {
            name: PROMPT_TARGET_BUFFER.into(),
            source,
            indexing: 4,
            value_offset: 0,
            padding: 0,
            tensor: None,
        }],
    }
}

pub(crate) fn declared_prompt_surface() -> PromptLogprobSurface {
    let buffers = vec![
        prompt_buffer(PROMPT_TARGET_BUFFER, "int32", &[64], 256),
        prompt_buffer(PROMPT_LOGPROBS_BUFFER, "int32", &[2, 64, 43], 22_016),
    ];
    let graphs = vec![prompt_graph("logprob64", PROMPT_TARGET_SOURCE)];
    PromptLogprobSurface::from_parts(&buffers, &graphs)
}

#[test]
fn a_complete_scored_prefill_surface_is_recognised() {
    let surface = declared_prompt_surface();
    let PromptLogprobSurface::Declared(geometry) = &surface else {
        panic!("expected a declared surface, got {surface:?}");
    };
    assert_eq!(geometry.capacity, 64);
    assert_eq!(geometry.frames, 2);
    assert_eq!(geometry.fields, 43);
    assert_eq!(geometry.top_k, 20);
    assert_eq!(geometry.graphs, ["logprob64"]);
    assert_eq!(
        PromptLogprobSurface::from_parts(&[], &[]),
        PromptLogprobSurface::Absent
    );
    // The PR receipt shape: capacity 256, fields 43, top_k 20.
    let real = PromptLogprobSurface::from_parts(
        &[
            prompt_buffer(PROMPT_TARGET_BUFFER, "int32", &[256], 1024),
            prompt_buffer(PROMPT_LOGPROBS_BUFFER, "int32", &[2, 256, 43], 88_064),
        ],
        &[prompt_graph("logprob256", PROMPT_TARGET_SOURCE)],
    );
    let PromptLogprobSurface::Declared(real) = real else {
        panic!("the receipt shape must be declared");
    };
    assert_eq!((real.capacity, real.fields, real.top_k), (256, 43, 20));
}

#[test]
fn a_half_present_scored_prefill_surface_is_malformed_by_name() {
    let target = prompt_buffer(PROMPT_TARGET_BUFFER, "int32", &[64], 256);
    let output = prompt_buffer(PROMPT_LOGPROBS_BUFFER, "int32", &[2, 64, 43], 22_016);
    let malformed = |surface: PromptLogprobSurface, needle: &str| {
        let PromptLogprobSurface::Malformed(detail) = surface else {
            panic!("expected malformed, got {surface:?}");
        };
        assert!(detail.contains(needle), "{detail}");
    };
    malformed(
        PromptLogprobSurface::from_parts(std::slice::from_ref(&target), &[]),
        PROMPT_LOGPROBS_BUFFER,
    );
    malformed(
        PromptLogprobSurface::from_parts(std::slice::from_ref(&output), &[]),
        PROMPT_TARGET_BUFFER,
    );
    malformed(
        PromptLogprobSurface::from_parts(&[target.clone(), output.clone()], &[]),
        "without a logprob{capacity} graph",
    );
    malformed(
        PromptLogprobSurface::from_parts(
            &[target.clone(), output.clone()],
            &[prompt_graph("logprob64", 0)],
        ),
        "ValueSource 39",
    );
    let mut wide = output.clone();
    wide.shape = vec![2, 64, 44];
    malformed(
        PromptLogprobSurface::from_parts(
            &[target, wide],
            &[prompt_graph("logprob64", PROMPT_TARGET_SOURCE)],
        ),
        "not 3 + 2*top_k",
    );
}

#[test]
fn scored_prefill_refusals_are_named_and_ordered() {
    let surface = declared_prompt_surface();
    let parse = |body: serde_json::Value| {
        chat_input_logprobs_with_surface("/v1/chat/completions", &body, true, false, None, &surface)
    };
    let code = |body: serde_json::Value| {
        let error = parse(body).expect_err("the scored surface must refuse");
        if let Some(prompt) = error.downcast_ref::<PromptLogprobRefusal>() {
            prompt.code()
        } else if let Some(generation) = error.downcast_ref::<LogprobHttpError>() {
            generation.code()
        } else {
            panic!("not a typed refusal: {error:#}")
        }
    };
    assert_eq!(
        code(serde_json::json!({"logprobs": true, "top_logprobs": 0})),
        "top_logprobs_must_be_positive"
    );
    assert_eq!(
        code(serde_json::json!({"logprobs": true, "top_logprobs": 21})),
        "invalid_request"
    );
    assert_eq!(
        code(serde_json::json!({"logprobs": true, "top_logprobs": -1})),
        "invalid_request"
    );
    assert_eq!(
        code(serde_json::json!({"logprobs": true, "prompt_logprobs": 21})),
        "invalid_request"
    );
    assert_eq!(
        code(serde_json::json!({"logprobs": true, "top_logprobs": "twenty"})),
        "invalid_request"
    );
    assert_eq!(
        code(serde_json::json!({"logprobs": true})),
        "top_logprobs_required"
    );
    assert_eq!(
        code(serde_json::json!({"logprobs": true, "top_logprobs": 20})),
        "logprobs_surface_unproduced"
    );
    assert_eq!(
        code(serde_json::json!({
            "logprobs": true,
            "top_logprobs": 20,
            "response_format": {"type": "json_object"}
        })),
        "logprobs_grammar_unsupported"
    );
    assert_eq!(
        code(serde_json::json!({"prompt_logprobs": 5})),
        "logprobs_surface_unproduced"
    );
    assert_eq!(
        code(serde_json::json!({"prompt_logprobs": 0})),
        "top_logprobs_must_be_positive"
    );
    assert_eq!(
        code(serde_json::json!({
            "logprobs": true,
            "logprob_token_ids": [1, 2]
        })),
        "logprob_token_ids_unavailable"
    );
    assert!(
        parse(serde_json::json!({})).expect("no control").is_none(),
        "a request without a logprob control is not this seam's business"
    );
}

#[test]
fn a_package_without_any_logprob_surface_keeps_the_generation_refusal() {
    let err = chat_input_logprobs_with_surface(
        "/v1/chat/completions",
        &serde_json::json!({"logprobs": true}),
        true,
        false,
        None,
        &PromptLogprobSurface::Absent,
    )
    .expect_err("no surface means no logprobs");
    assert_eq!(
        err.downcast_ref::<LogprobHttpError>()
            .expect("the generation refusal type")
            .code(),
        "logprobs_unavailable"
    );
    // The same package still serves an ordinary request.
    assert!(chat_input_logprobs_with_surface(
        "/v1/chat/completions",
        &serde_json::json!({"messages": []}),
        true,
        false,
        None,
        &PromptLogprobSurface::Absent,
    )
    .expect("no logprob control")
    .is_none());
}

#[test]
fn a_generation_surface_keeps_its_own_path_when_the_prompt_surface_is_also_declared() {
    let geometry = LogprobGeometry {
        frames: 2,
        lanes: 1,
        positions: 8,
        fields: 42,
        top_k: 20,
        selection_ids: false,
    };
    let request = chat_input_logprobs_with_surface(
        "/v1/chat/completions",
        &serde_json::json!({"logprobs": true, "top_logprobs": 20}),
        true,
        false,
        Some(&geometry),
        &declared_prompt_surface(),
    )
    .expect("the generation surface is the supported one");
    assert_eq!(request.expect("a plan").plan.top, 20);
}

#[test]
fn a_scored_prefill_refusal_is_a_typed_400_on_the_wire() {
    let surface = declared_prompt_surface();
    let err = chat_input_logprobs_with_surface(
        "/v1/chat/completions",
        &serde_json::json!({"logprobs": true, "top_logprobs": 20}),
        true,
        false,
        None,
        &surface,
    )
    .expect_err("the scored surface must refuse");
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    reject_chat_input(&mut conn, &mut metrics, &err);
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 400"), "{reply}");
    let body = json_body(&reply);
    assert_eq!(body["error"]["type"], "invalid_request_error", "{reply}");
    assert_eq!(
        body["error"]["code"], "logprobs_surface_unproduced",
        "{reply}"
    );
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains(PROMPT_LOGPROBS_BUFFER)),
        "{reply}"
    );
    assert_eq!(metrics.errors, 1, "the refusal is counted once");
}

#[test]
fn the_finish_flush_only_runs_for_a_live_stream() {
    assert!(logprob_flush_enabled(true, false));
    assert!(
        !logprob_flush_enabled(false, false),
        "JSON replies have no SSE stream"
    );
    assert!(
        !logprob_flush_enabled(true, true),
        "a gone client gets no write"
    );
    assert!(!logprob_flush_enabled(false, true));
}

#[test]
fn the_finish_flush_sends_held_text_and_entries_on_a_stream() {
    use ember_core::logprobs::{LogprobPlan, TokenLogprob};
    let tokenizer = ember_core::Tokenizer::from_json(
        br#"{
              "version":"1.0",
              "added_tokens":[{"id":90,"content":"<special>","special":true}],
              "model":{"vocab":{"hel":1,"loSTOP":2,"tail":3},"merges":[],"byte_fallback":true},
              "normalizer":{"pattern":{"String":" "},"content":"\u2581"}
            }"#,
    )
    .unwrap();
    let out = [1u32, 2, 3];
    let entries: Vec<TokenLogprob> = out
        .iter()
        .map(|&token| TokenLogprob {
            token,
            logprob: -1.0,
            top: Vec::new(),
        })
        .collect();
    let (mut conn, client) = pair();
    let chunk = ChunkMeta::new("test-model");
    let request = ChatLogprobRequest {
        plan: LogprobPlan {
            top: 0,
            selection: false,
        },
        tokens_as_token_ids: true,
        logprob_token_ids: Vec::new(),
    };
    let mut stream = StreamLogprobs::default();
    // A reasoning-gated stream that sent nothing yet.
    stream
        .offer(&tokenizer, &out[..1], &entries[..1], 0, None)
        .unwrap();
    let (mut sent, mut role_sent, mut gone) = (0usize, false, false);
    flush_logprob_stream(
        &mut conn.stream,
        &tokenizer,
        &out,
        &entries,
        &mut sent,
        &mut role_sent,
        &mut gone,
        &chunk,
        Some(&request),
        &mut stream,
        true,
        &["STOP".to_string()],
    )
    .expect("flush");
    let reply = read_reply(client);
    assert!(reply.contains("\"content\":\"hello\""), "{reply}");
    assert!(reply.contains("\"token_id:1\""), "{reply}");
    assert!(reply.contains("\"token_id:2\""), "{reply}");
    assert!(
        !reply.contains("tail"),
        "text past the stop must not be sent: {reply}"
    );
}

/// The final logprob frame must queue behind the published deltas. Behind
/// `--batched-decode` a direct socket write could overtake queued frames
/// and block the step thread on a slow reader, so the finish path writes
/// through the lane's bounded writer like every normal delta.
#[test]
fn the_logprob_finish_flush_queues_behind_published_deltas() {
    use ember_core::logprobs::{LogprobPlan, TokenLogprob};
    let tokenizer = ember_core::Tokenizer::from_json(
        br#"{
              "version":"1.0",
              "added_tokens":[{"id":90,"content":"<special>","special":true}],
              "model":{"vocab":{"hel":1,"loSTOP":2,"tail":3},"merges":[],"byte_fallback":true},
              "normalizer":{"pattern":{"String":" "},"content":"\u2581"}
            }"#,
    )
    .unwrap();
    let out = [1u32, 2, 3];
    let entries: Vec<TokenLogprob> = out
        .iter()
        .map(|&token| TokenLogprob {
            token,
            logprob: -1.0,
            top: Vec::new(),
        })
        .collect();
    let chunk = ChunkMeta::new("test-model");
    let request = ChatLogprobRequest {
        plan: LogprobPlan {
            top: 0,
            selection: false,
        },
        tokens_as_token_ids: true,
        logprob_token_ids: Vec::new(),
    };
    let mut stream = StreamLogprobs::default();
    stream
        .offer(&tokenizer, &out[..1], &entries[..1], 0, None)
        .unwrap();
    let (mut sent, mut role_sent, mut gone) = (0usize, false, false);
    let recorded = std::sync::Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
    let sink = std::sync::Arc::clone(&recorded);
    let mut queue = StreamOut::spawn_with(8, move |frame: &[u8]| {
        sink.lock().expect("record").extend_from_slice(frame);
        Ok(())
    });
    queue
        .write_all(b"data: delta\n\n")
        .expect("the queue accepts a normal delta");
    flush_logprob_stream(
        &mut queue,
        &tokenizer,
        &out,
        &entries,
        &mut sent,
        &mut role_sent,
        &mut gone,
        &chunk,
        Some(&request),
        &mut stream,
        true,
        &["STOP".to_string()],
    )
    .expect("flush");
    queue
        .write_all(b"data: [DONE]\n\n")
        .expect("the queue accepts the sentinel");
    // Dropping the queue closes it; the writer task drains in order and the
    // drop joins it, so the recording is complete here.
    drop(queue);
    let body = String::from_utf8(recorded.lock().expect("record").clone())
        .expect("the writer records UTF-8 frames");
    let delta = body.find("data: delta\n\n").expect("the delta frame");
    let flush = body
        .find("\"content\":\"hello\"")
        .expect("the finish frame carries the held text");
    let done = body.find("data: [DONE]\n\n").expect("the sentinel");
    assert!(delta < flush, "the delta publishes first: {body}");
    assert!(
        flush < done,
        "the finish frame queues behind the delta: {body}"
    );
    assert!(body.ends_with("data: [DONE]\n\n"), "[DONE] is last: {body}");
}

#[test]
fn stop_strings_cut_the_answer_at_the_first_match() {
    let cut = |req: &serde_json::Value, text: &str| {
        cut_at_stop(&stop_strings(req), text).map(str::to_string)
    };
    // A string, an array, the earliest match winning across the list.
    assert_eq!(
        cut(
            &serde_json::json!({"stop": "Paris"}),
            "The capital of France is **Paris**."
        ),
        Some("The capital of France is **".to_string())
    );
    assert_eq!(
        cut(
            &serde_json::json!({"stop": ["zzz", "capital"]}),
            "The capital of France"
        ),
        Some("The ".to_string())
    );
    // A stop at position zero empties the answer — that is a cut, not a no-op.
    assert_eq!(
        cut(
            &serde_json::json!({"stop": ["The"]}),
            "The capital of France"
        ),
        Some(String::new())
    );
    // No stop, no stop key, no match: the text stands.
    assert_eq!(cut(&serde_json::json!({}), "hello"), None);
    assert_eq!(cut(&serde_json::json!({"stop": ["x"]}), "hello"), None);
}

/// The official string-stop surface: four nonempty strings / 4096 bytes,
/// and no stop on a grammar answer (`helios/src/server/stops.rs:63-90`).
/// Token stops are a named route control, not
/// part of this validation; `stop_sequences` is the Messages field and
/// the chat decoder never reads it (`server/protocol/decode.rs:429-433`).
#[test]
fn the_stop_surface_matches_the_official_limits() {
    let ok = |req: &serde_json::Value| validate_stop_surface(req, false);
    let refused = |req: &serde_json::Value| {
        validate_stop_surface(req, false)
            .expect_err("refused")
            .to_string()
    };
    assert!(ok(&serde_json::json!({"stop": ["a", "b", "c", "d"]})).is_ok());
    assert!(
        refused(&serde_json::json!({"stop": ["a", "b", "c", "d", "e"]}))
            .contains("at most four nonempty strings")
    );
    assert!(refused(&serde_json::json!({"stop": [""]})).contains("nonempty"));
    let long = "x".repeat(4097);
    assert!(refused(&serde_json::json!({"stop": [long]})).contains("4096"));
    assert!(ok(&serde_json::json!({"stop": ["x".repeat(4096)]})).is_ok());
    assert!(
        validate_stop_surface(&serde_json::json!({"stop": ["END"]}), true)
            .expect_err("grammar + string stop")
            .to_string()
            .contains("structured output")
    );
    // A chat `stop_sequences` is ignored by the official chat decoder, so
    // neither its shape nor its size is a refusal here.
    assert!(ok(&serde_json::json!({"stop_sequences": ["END"]})).is_ok());
    assert!(ok(&serde_json::json!({"stop_sequences": [""]})).is_ok());
    let many: Vec<_> = (0..5).map(|_| serde_json::json!("x")).collect();
    assert!(ok(&serde_json::json!({"stop_sequences": many})).is_ok());
}

/// A chat request carries the whole conversation; reading only the last turn
/// answers as if the earlier ones never happened.
#[test]
fn the_conversation_is_read_in_order() {
    let req = serde_json::json!({
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": [{"type": "text", "text": "again"}]}
        ]
    });
    let msgs = request_messages_with_audio(&req, "fallback", None, false).expect("messages");
    assert_eq!(msgs.len(), 4);
    assert_eq!(msgs[0].role, "system");
    assert_eq!(msgs[1].content, "hi");
    assert_eq!(msgs[2].role, "assistant");
    assert_eq!(msgs[3].content, "again");
}

/// The official lowering joins content parts with `\n\n`, keeps an image
/// placeholder at its part position, and merges system+developer turns
/// into one labelled leading system turn
/// (`helios/src/server/inference.rs:225-260`, `frontend/deepseek.rs:29-79`).
#[test]
fn dsml_messages_keep_part_positions_and_normalize_developer_turns() {
    let req = serde_json::json!({
        "messages": [
            {"role": "system", "content": "Base."},
            {"role": "developer", "content": "Be concise."},
            {"role": "user", "content": [
                {"type": "text", "text": "What is here?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "text", "text": "Describe it."}
            ]}
        ]
    });
    let msgs = request_messages_for_dsml(&req, "", None, true).expect("messages");
    assert_eq!(msgs.len(), 2);
    assert_eq!(msgs[0].role, "system");
    assert_eq!(
        msgs[0].content,
        "System instructions:\nBase.\n\nDeveloper instructions:\nBe concise."
    );
    assert_eq!(
        msgs[1].content,
        format!(
            "What is here?\n\n{}\n\nDescribe it.",
            ember_core::chat::image_placeholder(0)
        )
    );

    let image_instruction = serde_json::json!({
        "messages": [
            {"role": "developer", "content": [
                {"type": "text", "text": "Look."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
            ]},
            {"role": "user", "content": "Hi"}
        ]
    });
    let error = request_messages_for_dsml(&image_instruction, "", None, true)
        .expect_err("an image instruction is not text");
    assert!(
        error
            .to_string()
            .contains("system and developer instructions require text"),
        "{error}"
    );
}

/// An empty or absent `messages` still leaves one turn to answer.
#[test]
fn an_empty_request_still_has_a_turn() {
    let msgs = request_messages_with_audio(&serde_json::json!({}), "hello", None, false)
        .expect("messages");
    assert_eq!(msgs.len(), 1);
    assert_eq!(msgs[0].content, "hello");
}
/// The DSML renderer needs an empty assistant turn; every other frontend
/// keeps the historical drop, so its prompt is byte-identical.
#[test]
fn an_empty_assistant_turn_is_kept_only_for_the_dsml_frontend() {
    let req = serde_json::json!({
        "messages": [
            {"role": "user", "content": "One."},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": "Two."}
        ]
    });
    let dropped = request_messages_with_audio(&req, "", None, false).expect("messages");
    assert_eq!(
        dropped.iter().map(|m| m.role.as_str()).collect::<Vec<_>>(),
        vec!["user", "user"]
    );
    let kept = request_messages_with_audio(&req, "", None, true).expect("messages");
    assert_eq!(
        kept.iter().map(|m| m.role.as_str()).collect::<Vec<_>>(),
        vec!["user", "assistant", "user"]
    );
    assert!(kept[1].content.is_empty());
}

/// The legacy merge folds the leading system turns into one slot; a
/// whitespace-only run keeps its original turns rather than inserting an
/// empty system slot (Gemma 4 reads a system turn as a thinking carrier).
#[test]
fn the_legacy_system_merge_folds_only_non_empty_turns() {
    let mut messages = vec![
        ember_core::Message::system("base"),
        ember_core::Message::system("reminder"),
        ember_core::Message::user("hi"),
    ];
    merge_legacy_system_turns(&mut messages);
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0].role, "system");
    assert_eq!(messages[0].content, "base\n\nreminder");
    assert_eq!(messages[1].role, "user");

    let mut empty = vec![
        ember_core::Message::system(" "),
        ember_core::Message::system("\n"),
        ember_core::Message::user("hi"),
    ];
    merge_legacy_system_turns(&mut empty);
    assert_eq!(empty.len(), 3, "no empty system slot is inserted");
    assert!(empty[..2].iter().all(|message| message.role == "system"));
}
