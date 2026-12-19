//! The `lookahead` dense tests; split out of `lookahead.rs` unchanged.
use super::*;

/// A fake launch backend for the step-order tests.
///
/// Launch and Prefetch are free (they only enqueue work); Drain models the
/// device step and advances the clock. The recorded clock therefore shows
/// exactly where a readback wait sits relative to a launch, without a GPU.
#[derive(Default)]
pub(crate) struct FakeDenseClock {
    pub(crate) now_us: u64,
    pub(crate) actions: Vec<(u64, DenseStepAction)>,
}

impl FakeDenseClock {
    pub(crate) fn run(&mut self, schedule: &[DenseStepAction], step_us: u64) {
        for &action in schedule {
            if matches!(action, DenseStepAction::Drain(_)) {
                self.now_us += step_us;
            }
            self.actions.push((self.now_us, action));
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct FakeDenseRow {
    pub(crate) slot: i64,
    pub(crate) generation: i64,
    pub(crate) token: i64,
    pub(crate) terminal: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct FakeDenseLaunch {
    pub(crate) sequence: i64,
    pub(crate) frame: usize,
    pub(crate) rows: Vec<FakeDenseRow>,
}

impl FakeDenseLaunch {
    /// The production row identity a drain filters on: a row belongs to a
    /// lane only when both the physical slot and the request generation
    /// match.
    pub(crate) fn inflight(&self) -> DenseInflight {
        DenseInflight {
            sequence: self.sequence,
            frame: self.frame,
            slots: self.rows.iter().map(|row| row.slot).collect(),
            generations: self.rows.iter().map(|row| row.generation).collect(),
            prefix_tags: vec![0; self.rows.len()],
            lease_tags: vec![0; self.rows.len()],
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
}

/// A fake launch/drain backend for the production scheduler loop.
///
/// It stages one row per live lane, enqueues the successor over the lanes
/// `dense_lane_survives_next` predicts, and commits only rows the
/// completion read actually returned for a current lane. The commit is the
/// production `commit_dense_publications`, so finishing, KV/page ownership
/// and the live-set transition are the real code; only the device side is
/// modeled.
pub(crate) struct FakeDenseBackend {
    pub(crate) serving: Serving,
    pub(crate) live: Vec<Live>,
    pub(crate) order: Vec<DenseStepAction>,
    pub(crate) prefetched: Option<FakeDenseLaunch>,
    pub(crate) completion_reads: usize,
    pub(crate) commits: Vec<(i64, i64, i64)>,
    pub(crate) done: Vec<Live>,
}

impl FakeDenseBackend {
    pub(crate) fn new(serving: Serving, live: Vec<Live>) -> Self {
        Self {
            serving,
            live,
            order: Vec::new(),
            prefetched: None,
            completion_reads: 0,
            commits: Vec::new(),
            done: Vec::new(),
        }
    }
}

impl DenseScheduleBackend for FakeDenseBackend {
    type Launched = FakeDenseLaunch;

    fn launch(&mut self, _group: usize) -> Result<Self::Launched> {
        self.order.push(DenseStepAction::Launch(0));
        let sequence = self.serving.submission + 1;
        self.serving.submission = sequence;
        let rows = self
            .live
            .iter()
            .map(|lane| FakeDenseRow {
                slot: lane.slot,
                generation: lane.resume.generation,
                token: 99,
                // The current step's row samples the EOS id: this is the
                // finish the budget guard did not predict.
                terminal: false,
            })
            .collect();
        Ok(FakeDenseLaunch {
            sequence,
            frame: sequence as usize & 1,
            rows,
        })
    }

    fn prefetch_successor(&mut self) -> Result<()> {
        self.order.push(DenseStepAction::Prefetch);
        let eligible: Vec<(i64, i64)> = self
            .live
            .iter()
            .filter(|lane| dense_lane_survives_next(lane))
            .map(|lane| (lane.slot, lane.resume.generation))
            .collect();
        if eligible.is_empty() {
            return Ok(());
        }
        let sequence = self.serving.submission + 1;
        self.serving.submission = sequence;
        self.prefetched = Some(FakeDenseLaunch {
            sequence,
            frame: sequence as usize & 1,
            rows: eligible
                .into_iter()
                .map(|(slot, generation)| FakeDenseRow {
                    slot,
                    generation,
                    token: 42,
                    terminal: false,
                })
                .collect(),
        });
        Ok(())
    }

    fn drain(&mut self, launch: FakeDenseLaunch) -> Result<()> {
        self.order.push(DenseStepAction::Drain(0));
        let inflight = launch.inflight();
        // The production drain reads only rows that still name a live lane.
        // A lane that finished at N has no live row, so the prefetched row
        // is never read; in particular it cannot publish a token or touch
        // KV/state.
        if !inflight.has_live_row(&self.live) {
            return Ok(());
        }
        self.completion_reads += 1;
        let rows: Vec<Option<(Vec<u32>, i64)>> = self
            .live
            .iter()
            .map(|lane| {
                inflight.row_for(lane).map(|row| {
                    let row = &launch.rows[row];
                    (
                        if row.terminal {
                            Vec::new()
                        } else {
                            vec![row.token as u32]
                        },
                        if row.terminal { 2 } else { 1 },
                    )
                })
            })
            .collect();
        let slots: Vec<i64> = self.live.iter().map(|lane| lane.slot).collect();
        let pending = vec![-1; self.live.len()];
        let (sampled, terminal) =
            Serving::dense_sampled_rows(&rows, &slots, &pending, &self.live, &self.serving.eos);
        let commit: Vec<bool> = rows.iter().map(Option::is_some).collect();
        for (row, commit) in commit.iter().enumerate() {
            if *commit {
                self.commits
                    .push((launch.sequence, self.live[row].slot, sampled[row]));
            }
        }
        let done = self.serving.commit_dense_publications(
            &mut self.live,
            &sampled,
            &terminal,
            None,
            &commit,
        )?;
        self.done.extend(done);
        Ok(())
    }
}

pub(crate) fn prefetch_facts() -> DenseLookaheadFacts {
    DenseLookaheadFacts {
        lanes: 1,
        has_session: true,
        logits_dump: false,
        groups: 1,
        logprob_lane: false,
        grammar_lane: false,
        mtp_lane: false,
        graph_contract: true,
        frames: Some(2),
        frame_index: true,
        pending_state_view: true,
        consumes_pending_page: true,
        hosts_pending_input: false,
        join_active: false,
    }
}

/// The steady-state drain issues the successor before the wait when the
/// drain reads no device state first. A gated lane whose launch took no
/// pending-page snapshot, the logits verifier and a live set the launch does
/// not cover each keep the wait-first order. Full Engram delivery is not a
/// blocker: the consumer-completed event orders the successor's copy after
/// the previous graph.
#[test]
fn the_drain_prefetches_before_the_wait_only_without_a_device_read() {
    let facts = |pending_page_lane, verify, covers| DenseDrainFacts {
        lanes: 8,
        pending_page_lane,
        verify,
        covers,
    };
    assert!(
        dense_prefetch_first(&facts(false, false, true)),
        "the default dense drain has no device read before the launch"
    );
    assert_eq!(
        dense_drain_schedule(true),
        [DenseDrainAction::Prefetch, DenseDrainAction::Wait]
    );
    assert_eq!(
        dense_drain_schedule(false),
        [DenseDrainAction::Wait, DenseDrainAction::Prefetch]
    );
    for blocked in [
        facts(true, false, true),
        facts(false, true, true),
        facts(false, false, false),
        DenseDrainFacts {
            lanes: 0,
            ..facts(false, false, true)
        },
    ] {
        assert!(!dense_prefetch_first(&blocked), "{blocked:?}");
    }
}

/// The drain order changes when the successor is enqueued, not what the
/// current step commits. Run the production sampler and publication path
/// over the same fake row in both orders: the committed pending token,
/// generated count, step count and text are identical, and the prefetch
/// sits before the modeled device completion in the early order and after
/// it in the late one.
#[test]
fn the_drain_prefetch_order_commits_the_same_row() {
    let run = |prefetch_first: bool| {
        let (conn, _client) = pair();
        let mut lane = test_live(conn);
        lane.streaming = false;
        lane.slot = 0;
        lane.resume.generation = 7;
        lane.budget = 8;
        lane.pending = -1;
        let mut serving = replay_serving(false, &[], false);
        serving.session_cache = true;
        let mut live = vec![lane];
        let rows = vec![Some((vec![7u32], 1i64))];
        let slots = vec![0i64];
        let mut clock_us = 0u64;
        let mut events = Vec::new();
        for action in dense_drain_schedule(prefetch_first) {
            match action {
                DenseDrainAction::Prefetch => {
                    events.push((clock_us, "prefetch"));
                    clock_us += 1;
                }
                DenseDrainAction::Wait => {
                    clock_us += 6_000;
                    events.push((clock_us, "wait"));
                }
            }
        }
        let (sampled, terminal) =
            Serving::dense_sampled_rows(&rows, &slots, &[], &live, &serving.eos);
        serving
            .commit_dense_publications(&mut live, &sampled, &terminal, None, &[true])
            .expect("the one committed row");
        let lane = &live[0];
        (
            events,
            lane.pending,
            lane.generated,
            lane.steps,
            lane.out.clone(),
        )
    };
    let early = run(true);
    let late = run(false);
    assert_eq!(
        (early.1, early.2, early.3, early.4.clone()),
        (late.1, late.2, late.3, late.4.clone()),
        "the two orders commit the same token, counts and text"
    );
    assert_eq!(early.1, 7, "the sampled token is the next input");
    assert_eq!(early.2, 1, "one token was generated");
    assert_eq!(early.3, 1, "one step was committed");
    assert_eq!(early.4, vec![7], "the published text is unchanged");
    let position = |events: &[(u64, &str)], name: &str| {
        events
            .iter()
            .position(|(_, event)| *event == name)
            .expect("the event ran")
    };
    assert!(
        position(&early.0, "prefetch") < position(&early.0, "wait"),
        "the default drain enqueues the successor before the wait"
    );
    assert!(
        position(&late.0, "prefetch") > position(&late.0, "wait"),
        "a device read before the launch keeps the wait-first order"
    );
}

/// A padded cover launch delivers the launched width's positions, not the
/// live lanes: five live rows run a `decode16` graph, whose `_hash` grid
/// covers 16 positions. The delivery count is the graph width (16), so the
/// worker gathers all 16 x heads compact rows; positions 5..16 are the
/// graph's `-1` dead tail and the worker zero-fills them.
/// A padded cover launch runs a `decode16` graph for five live rows. Its
/// `_hash` grid covers 16 positions, so the delivery's *capacity* is 16;
/// the uploaded extent is the five-lane live prefix (`5 x heads`), and the
/// dead tail keeps the boot zero because its hashes are `-1` and the
/// lookup masks them.
#[test]
fn a_padded_cover_launch_delivers_the_launched_widths_positions() {
    let graph = |name: &str| ember_core::GraphContract {
        pending_token: None,
        name: name.to_string(),
        kind: 5,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: Vec::new(),
    };
    let contracts = crate::contract_stage::PackageContracts {
        path: std::path::PathBuf::from("/test/padded-cover"),
        model: ember_core::ModelContract {
            version: 0,
            vocabulary: 32,
            vision: Default::default(),
            cache: Default::default(),
            frontend: Default::default(),
            audio: None,
            graphs: vec![graph("decode16")],
        },
        frontend: Default::default(),
        max_sequence_tokens: 8192,
        serving_page_tokens: 0,
        serving_concurrency: 0,
        serving_model_id: String::new(),
        serving_snapshots: 0,
        prefill_chunk_size: 0,
    };
    let plan = ember_core::LoadPlan {
        reservations: Vec::new(),
        allocations: Vec::new(),
        model_bytes: 0,
        stored_bytes: 0,
        modules: 0,
        kernels: 0,
        graphs: 0,
        concurrency: 16,
        state_pool_bytes: 0,
        scheduler_buffers: 0,
        buffers: Vec::new(),
        violations: Vec::new(),
        notes: Vec::new(),
    };
    let live = 5;
    let launches = cover_launches_with(
        &contracts.model,
        live,
        &DecodeExclusions::default(),
        &crate::decode_cover::CoverCosts::new(),
    );
    assert_eq!(
        launches,
        vec![crate::decode_cover::CoverLaunch { width: 16, live }],
        "the only captured width covers five live rows with a padded launch"
    );
    let graph = decode_graph_for(&contracts.model, launches[0].width).expect("decode16");
    assert_eq!(graph, "decode16");
    assert_eq!(
        engram_tokens_for(&contracts, &plan, &graph).expect("delivery count"),
        16,
        "the launched width, not the five live lanes"
    );
}

/// A prefill report's live window is the launch's upload prefix; a
/// decode/spec report names no window and consumes its whole packed width.
#[test]
fn the_engram_live_count_is_the_prefill_window_or_the_packed_width() {
    let mut report = crate::contract_stage::Report {
        graph: "prefill4096".to_string(),
        bytes: 0,
        skipped: Vec::new(),
        sample: false,
        pending_input: false,
        prompt_start: 7,
        prompt_end: 58,
        frame: 0,
        sequence: 1,
        boundary: None,
    };
    assert_eq!(Serving::engram_live_tokens(&report, 4096), 51);
    assert_eq!(
        Serving::engram_live_tokens(&report, 32),
        32,
        "a window wider than the packed width is clamped"
    );
    report.graph = "decode32".to_string();
    report.prompt_start = 0;
    report.prompt_end = 0;
    assert_eq!(
        Serving::engram_live_tokens(&report, 32),
        32,
        "a decode launch consumes every packed row"
    );
}

/// The consumer-completed event is the gate that makes the successor safe:
/// the next copy waits until the previous graph finished reading the
/// shared device plane. With it, full delivery admits the lookahead and the
/// early drain order again.
#[test]
fn engram_full_admits_the_successor_behind_the_consumer_event() {
    assert_eq!(
        dense_lookahead_verdict(&prefetch_facts()),
        None,
        "the consumer wait, not the frame count, is the successor's safety edge"
    );
    assert!(
        dense_prefetch_first(&DenseDrainFacts {
            lanes: 1,
            pending_page_lane: false,
            verify: false,
            covers: true,
        }),
        "the drain may arm the successor before its wait"
    );
    assert_eq!(
        dense_drain_schedule(true),
        [DenseDrainAction::Prefetch, DenseDrainAction::Wait]
    );
}

/// A prefill `ensure_built` failure returns while the launched graph is
/// still in flight. The tail must drain the serving stream and consume the
/// Engram ticket first; otherwise an abandoned graph writes into pages the
/// next admission reuses and the ticket FIFO reports the wrong launch.
#[test]
fn a_prefill_tail_error_drains_and_finishes_before_returning() {
    #[derive(Default)]
    struct Tail {
        events: Vec<&'static str>,
        fail_sync: bool,
        fail_finish: bool,
    }

    fn run(tail: &mut Tail, ensure: Result<()>) -> Result<()> {
        run_prefill_tail(
            tail,
            |tail| {
                tail.events.push("ensure");
                ensure
            },
            |tail| {
                tail.events.push("drain");
                if tail.fail_sync {
                    Err(anyhow::anyhow!("drain failed"))
                } else {
                    Ok(())
                }
            },
            |tail| {
                tail.events.push("finish");
                if tail.fail_finish {
                    Err(anyhow::anyhow!("finish failed"))
                } else {
                    Ok(())
                }
            },
        )
    }

    // The build fails: the launch is drained and its ticket consumed, and
    // the original error is what the wave aborts with.
    let mut tail = Tail::default();
    let error = run(&mut tail, Err(anyhow::anyhow!("ensure_built failed")))
        .expect_err("the ensure error returns");
    assert_eq!(error.to_string(), "ensure_built failed");
    assert_eq!(tail.events, ["ensure", "drain", "finish"]);

    // The success path keeps the same order.
    let mut tail = Tail::default();
    run(&mut tail, Ok(())).expect("the tail succeeds");
    assert_eq!(tail.events, ["ensure", "drain", "finish"]);

    // A failed sync still consumes the ticket, so the next finish cannot
    // pop this launch's ticket.
    let mut tail = Tail {
        fail_sync: true,
        ..Tail::default()
    };
    let error = run(&mut tail, Ok(())).expect_err("the sync error returns");
    assert_eq!(error.to_string(), "drain failed");
    assert_eq!(tail.events, ["ensure", "drain", "finish"]);

    // Best-effort drain/finish failures on the error path do not mask the
    // window error.
    let mut tail = Tail {
        fail_sync: true,
        fail_finish: true,
        ..Tail::default()
    };
    let error = run(&mut tail, Err(anyhow::anyhow!("ensure_built failed")))
        .expect_err("the window error survives");
    assert_eq!(error.to_string(), "ensure_built failed");
    assert_eq!(tail.events, ["ensure", "drain", "finish"]);
}

/// One launch record with an armed Engram ticket and one staged row.
pub(crate) fn engram_test_inflight(
    ticket: Option<crate::engram_delivery::EngramTicketGuard>,
) -> DenseInflight {
    DenseInflight {
        sequence: 9,
        frame: 0,
        slots: vec![0],
        generations: vec![1],
        prefix_tags: vec![0],
        lease_tags: vec![0],
        event: None,
        timeline: None,
        engram: ticket,
        staged: None,
        plan_us: 0,
        stage_us: 0,
        build_us: 0,
        launch_us: 0,
    }
}

/// B1(a): the completion-group release is terminal for its lanes. An armed
/// ticket can survive there with `dense_inflight == None` (the group decode
/// seam bypassed `decode_step_and_fence`); the release must abort it, and
/// the next request must pop its own ticket.
#[test]
fn a_completion_group_release_aborts_an_armed_ticket_with_no_inflight() {
    let mut serving = replay_serving(false, &[], false);
    let mut delivery = crate::engram_delivery::MailboxDelivery::empty_for_test();
    let abandoned = delivery.arm_for_test("abandoned-completion");
    serving.engram_delivery = Some(delivery);
    assert!(serving.dense_inflight.is_none());

    let mut lanes: Vec<Live> = Vec::new();
    serving.release_completion_lanes(&mut lanes);
    // The abandoned launch's record (and its guard) is still alive here:
    // the assertions below test the release's own abort, not the guard.
    let delivery = serving.engram_delivery.as_mut().expect("delivery");
    assert_eq!(
        delivery.pending_graph_for_test(),
        None,
        "the release cleared the abandoned launch's ticket"
    );
    let _second = delivery.arm_for_test("second-request");
    assert_eq!(
        delivery.pending_graph_for_test().as_deref(),
        Some("second-request"),
        "the second request owns the FIFO head"
    );
    delivery
        .finish()
        .expect("the second request finishes its own ticket");
    assert_eq!(delivery.pending_graph_for_test(), None);
    drop(abandoned);
}

/// B1(b): the lookahead prefetch runs after `drain_dense_inflight` took the
/// current launch. A failure there returns before the current launch's
/// `finish`; dropping that record must abort its ticket so the second
/// request's `finish` does not report the abandoned launch.
#[test]
fn a_failed_lookahead_prefetch_aborts_the_launch_it_left_behind() {
    let (conn, _client) = pair();
    let mut serving = replay_serving(false, &[], false);
    let mut delivery = crate::engram_delivery::MailboxDelivery::empty_for_test();
    let ticket = delivery.arm_for_test("abandoned-lookahead");
    serving.engram_delivery = Some(delivery);
    serving.dense_inflight = Some(engram_test_inflight(Some(ticket)));
    let mut live = vec![test_live(conn)];

    FAIL_DENSE_PREFETCH.with(|flag| flag.set(true));
    let error = match serving.drain_dense_inflight(&mut live, 0, false) {
        Ok(_) => panic!("the injected prefetch failure must return"),
        Err(error) => error,
    };
    FAIL_DENSE_PREFETCH.with(|flag| flag.set(false));
    assert!(
        error
            .to_string()
            .contains("injected dense prefetch failure"),
        "{error:#}"
    );
    assert!(
        serving.dense_inflight.is_none(),
        "the drain took the current launch before the prefetch"
    );

    let delivery = serving.engram_delivery.as_mut().expect("delivery");
    assert_eq!(
        delivery.pending_graph_for_test(),
        None,
        "the dropped launch's ticket is gone"
    );
    let _second = delivery.arm_for_test("second-request");
    assert_eq!(
        delivery.pending_graph_for_test().as_deref(),
        Some("second-request")
    );
    delivery
        .finish()
        .expect("the second request finishes its own ticket");
    assert_eq!(delivery.pending_graph_for_test(), None);
}

/// One active lane is a prefetch width: the successor's row fits the other
/// completion frame and its input token is the device pending page, so the
/// default boot enqueues it at the same clock point as this launch. The
/// only wait is the drain the successor's device work overlaps.
#[test]
fn one_active_lane_enqueues_its_successor_before_the_drain() {
    assert_eq!(
        dense_lookahead_verdict(&prefetch_facts()),
        None,
        "a lone lane is a prefetch width"
    );
    let mut clock = FakeDenseClock::default();
    clock.run(&dense_step_schedule(1, true), 6_000);
    assert_eq!(
        clock.actions,
        vec![
            (0, DenseStepAction::Launch(0)),
            (0, DenseStepAction::Prefetch),
            (6_000, DenseStepAction::Drain(0)),
        ],
        "the successor launch sits before the drain, with no wait between launches"
    );
}

/// The session cache no longer refuses the dense prefetch. Its only
/// checkpoint is the page-whole prompt boundary the prefill ladder writes
/// before the first decode launch (OMPCACHE, `77c8a175`); there is no
/// post-decode snapshot for a prefetched successor to overtake. This boot
/// has no CUDA session, so the next real fact is the refusal that remains.
#[test]
fn a_session_cache_boot_does_not_refuse_the_dense_prefetch() {
    let (conn, _client) = pair();
    let lane = test_live(conn);
    let mut serving = replay_serving(false, &[], false);
    serving.session_cache = true;
    assert_eq!(
        serving.dense_lookahead_refusal(&[&lane], "decode1"),
        Some("no CUDA session"),
        "the stale session-cache guard is gone; the package facts decide"
    );
}

/// An `--mtp` boot's multi-lane dense wave plans its successor prefetch.
/// Before the fix the boot-level `mtp` fact refused the dense lookahead
/// with `MTP serving`, so the dense arm lost the successor prefetch
/// entirely: david/ember#603 measured 0/42216 `(prefetch)` step lines at
/// C8-C32 (-22.9..-31.8% steps). These lanes are dense-prefilled
/// (`mtp == None`), so only the boot flag could refuse them.
#[test]
fn an_mtp_boot_multi_lane_dense_step_plans_the_successor_prefetch() {
    let mut serving = replay_serving(false, &[], false);
    serving.mtp = true;
    serving.contracts.model = lookahead_model();
    serving.decode_wave = DecodeWave::Cover;
    serving.test_lookahead_session = Some((2, true));
    let mut lanes = Vec::new();
    for slot in 0..8i64 {
        let (conn, _client) = pair();
        let mut lane = test_live(conn);
        lane.slot = slot;
        lane.ids = vec![1].into();
        lane.steps = 0;
        lane.budget = 4096;
        lane.pending = 0;
        lane.streaming = false;
        lanes.push(lane);
    }
    let refs: Vec<&Live> = lanes.iter().collect();
    assert_eq!(
        serving.dense_lookahead_refusal(&refs, "decode8"),
        None,
        "a dense wave on an --mtp boot has no refusing fact"
    );
    let report = serving.plan_report(&lanes, &[], 1, false, &std::collections::BTreeSet::new());
    assert!(report.prefetch_allowed, "{report:?}");
    assert_eq!(report.prefetch_graph.as_deref(), Some("decode8"));
    use crate::launch_plan::plan_step;
    let plan = plan_step(&[report]);
    let prefetch = plan.prefetch.expect("the successor is planned");
    assert_eq!(&*prefetch.graph, "decode8");
    assert_eq!(prefetch.slots, (0..8).collect::<Vec<_>>());
}

/// The surviving gate: a lane that carries a speculative sidecar never
/// prefetches its successor, on any boot. Fails before the fix — the
/// boot-level `mtp` reason refused first — and passes after: the per-lane
/// `mtp_lane` refusal is what refuses at head, the real spec arm.
#[test]
fn an_mtp_boot_sidecar_lane_still_refuses_the_successor_prefetch() {
    let mut serving = replay_serving(false, &[], false);
    serving.mtp = true;
    serving.contracts.model = lookahead_model();
    serving.decode_wave = DecodeWave::Cover;
    serving.test_lookahead_session = Some((2, true));
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.slot = 0;
    lane.ids = vec![1].into();
    lane.steps = 0;
    lane.budget = 4096;
    lane.pending = 0;
    lane.streaming = false;
    lane.mtp = Some(mtp_test_sidecar());
    assert_eq!(
        serving.dense_lookahead_refusal(&[&lane], "decode1"),
        Some("a lane has an MTP sidecar"),
        "the speculative one-lane arm never prefetches"
    );
}

/// The default-path identity pin: the same multi-lane dense wave with
/// the boot flag off (`serving.mtp == false`) plans the same `decode8`
/// successor. The removed fact read the boot flag — false on a default
/// boot — so its branch was dead on the default path: this test passes
/// before and after the change (run on base `1376fe68` too).
#[test]
fn a_default_boot_multi_lane_dense_step_plans_the_successor_prefetch() {
    let mut serving = replay_serving(false, &[], false);
    serving.contracts.model = lookahead_model();
    serving.decode_wave = DecodeWave::Cover;
    serving.test_lookahead_session = Some((2, true));
    let mut lanes = Vec::new();
    for slot in 0..8i64 {
        let (conn, _client) = pair();
        let mut lane = test_live(conn);
        lane.slot = slot;
        lane.ids = vec![1].into();
        lane.steps = 0;
        lane.budget = 4096;
        lane.pending = 0;
        lane.streaming = false;
        lanes.push(lane);
    }
    let refs: Vec<&Live> = lanes.iter().collect();
    assert_eq!(
        serving.dense_lookahead_refusal(&refs, "decode8"),
        None,
        "a dense wave on a default boot has no refusing fact"
    );
    let report = serving.plan_report(&lanes, &[], 1, false, &std::collections::BTreeSet::new());
    assert!(report.prefetch_allowed, "{report:?}");
    assert_eq!(report.prefetch_graph.as_deref(), Some("decode8"));
    use crate::launch_plan::plan_step;
    let plan = plan_step(&[report]);
    let prefetch = plan.prefetch.expect("the successor is planned");
    assert_eq!(&*prefetch.graph, "decode8");
    assert_eq!(prefetch.slots, (0..8).collect::<Vec<_>>());
}

/// The dense arms the C8 cell runs on an `--mtp` boot: eight prefilled
/// lanes, no sidecar (the cohort is wider than one).
pub(crate) fn dense_wave_lanes(count: i64) -> Vec<Live> {
    (0..count)
        .map(|slot| {
            let (conn, _client) = pair();
            let mut lane = test_live(conn);
            lane.slot = slot;
            lane.ids = vec![1].into();
            lane.steps = 0;
            lane.budget = 4096;
            lane.pending = 0;
            lane.streaming = false;
            lane
        })
        .collect()
}

/// The dense launch path is identical whether the boot passed `--mtp`.
///
/// Same eight prefilled lanes, same step: both boots plan the same
/// successor, the same cover and the same ordered launches. The plan's
/// `costs`/`round_costs`/`acceptance` are the boot's arm diagnostics and
/// the table a *later* admission prices itself from (`mtp_speculation_arm`
/// reads the current plan); `arms` is each lane's prefilled arm. Those are
/// receipt facts, not launches, so they are not part of this comparison.
/// The plan never reads the request's packed bit; the request construction
/// is pinned by [`an_mtp_boot_dense_decode_request_is_the_default_boots`],
/// [`the_three_dense_sites_request_the_default_boots_key`] and by
/// `Request::new`'s two-argument signature.
#[test]
fn an_mtp_boot_dense_step_plan_is_identical_to_the_default_boot() {
    use crate::launch_plan::plan_step;
    let mut mtp = replay_serving(false, &[], false);
    mtp.mtp = true;
    mtp.mtp_catalog = Some(mtp_seam_catalog());
    let mut dense = replay_serving(false, &[], false);
    for serving in [&mut mtp, &mut dense] {
        serving.contracts.model = lookahead_model();
        serving.decode_wave = DecodeWave::Cover;
        serving.test_lookahead_session = Some((2, true));
    }
    let mtp_lanes = dense_wave_lanes(8);
    let dense_lanes = dense_wave_lanes(8);
    let empty = std::collections::BTreeSet::new();
    let mtp_report = mtp.plan_report(&mtp_lanes, &[], 7, false, &empty);
    let dense_report = dense.plan_report(&dense_lanes, &[], 7, false, &empty);
    assert_eq!(mtp_report.prefetch_allowed, dense_report.prefetch_allowed);
    assert_eq!(mtp_report.prefetch_graph, dense_report.prefetch_graph);
    assert_eq!(mtp_report.cover, dense_report.cover);
    let mtp_plan = plan_step(&[mtp_report]);
    let dense_plan = plan_step(&[dense_report]);
    let graph_for = |width: usize| Some(format!("decode{width}"));
    let mtp_launches = mtp_plan.launches(graph_for);
    let dense_launches = dense_plan.launches(graph_for);
    assert_eq!(
        mtp_launches, dense_launches,
        "the ordered dense launches are the boot's, not the flag's"
    );
    // A multi-lane dense step stages *one* dense decode launch on both
    // boots: the flag adds no draft head, no premise write and no verify
    // launch to a step that cannot speculate. The plan's second launch is
    // the successor prefetch, which is the same `decode8` graph staged for
    // the next step (the drain consumes it instead of re-launching), and
    // it is equal on both boots above.
    let decodes: Vec<_> = mtp_launches
        .iter()
        .filter(|launch| launch.kind == crate::launch_plan::LaunchKind::Decode)
        .collect();
    assert_eq!(
        decodes.len(),
        1,
        "one dense decode graph per step, eight lanes: {mtp_launches:?}"
    );
    assert_eq!(decodes[0].graph, "decode8");
    assert_eq!(decodes[0].slots, (0..8).collect::<Vec<_>>());
    assert_eq!(mtp_plan.cover, dense_plan.cover);
    assert_eq!(mtp_plan.prefetch, dense_plan.prefetch);
    assert_eq!(mtp_plan.lanes, dense_plan.lanes);
}

/// A dense decode launch plans the default boot's attention request.
///
/// The packed-row bit in `decode_attn::Request` is a captured-speculative
/// fact, never a dense one: a dense `decodeN` launch puts one lane on each
/// row on every boot. The base passed `self.mtp` at all three dense sites
/// (ladder seed, lone request, dense wave), so within one boot the seed and
/// the wave always agreed — there was no key mismatch and no lazy build
/// (the review probe found 78 ladder keys with every 8-lane wave key
/// already present). What the bit did make was a dense key space of its own
/// on an `--mtp` boot (`-n8-1`, never the default boot's `-n8-0`), and it
/// feeds the M22 plan filter, which DSV41's decode graphs never trigger
/// (docs/183 §1: no `attn_split_kernel`/`attn_combine_kernel` pair). This
/// pins the unification: the request is unpacked and its key is the
/// default boot's. The three dense sites all call this constructor, and
/// `Request::new` has no packed parameter, so the pre-fix
/// `Request::new(..., self.mtp)` expression does not compile — the old
/// gap (a site could bypass the helper) is closed at the type level.
/// [`the_three_dense_sites_request_the_default_boots_key`] names each
/// site's expression, and [`an_mtp_boot_dense_wave_builds_the_unpacked_key`]
/// pins the wave's boot-key lookup.
#[test]
fn an_mtp_boot_dense_decode_request_is_the_default_boots() {
    let mut mtp = replay_serving(false, &[], false);
    mtp.mtp = true;
    mtp.mtp_catalog = Some(mtp_seam_catalog());
    let dense = replay_serving(false, &[], false);
    let request = mtp.dense_decode_request(131_072, 8);
    assert!(!request.packed_rows(), "a dense launch is one lane per row");
    assert_eq!(
        request.cache_key(),
        dense.dense_decode_request(131_072, 8).cache_key(),
        "the boot ladder and the dense wave use the same key"
    );
    assert!(
        request.cache_key().ends_with("-n8-0"),
        "the dense key carries the default packed bit: {}",
        request.cache_key()
    );
}

/// The three dense sites build the default boot's key.
///
/// One assertion per production expression: the ladder seed's request, the
/// lone request's and the dense wave's, each on an `mtp = true` serving
/// against a default serving. `Request::new` takes no packed bit, so these
/// helpers are the only requests a dense site can build; a revert to the
/// base's three-argument expression is a build error.
#[test]
fn the_three_dense_sites_request_the_default_boots_key() {
    let mut mtp = replay_serving(false, &[], false);
    mtp.mtp = true;
    mtp.mtp_catalog = Some(mtp_seam_catalog());
    let dense = replay_serving(false, &[], false);
    let lanes = dense_wave_lanes(8);
    let refs: Vec<&Live> = lanes.iter().collect();
    let mtp_requests = [
        ("ladder seed", mtp.dense_decode_request(131_072, 8)),
        ("lone request", mtp.dense_lone_request(64, 128)),
        ("dense wave", mtp.dense_wave_request(&refs)),
    ];
    let dense_requests = [
        ("ladder seed", dense.dense_decode_request(131_072, 8)),
        ("lone request", dense.dense_lone_request(64, 128)),
        ("dense wave", dense.dense_wave_request(&refs)),
    ];
    for ((site, request), (_, expected)) in mtp_requests.iter().zip(dense_requests) {
        assert!(!request.packed_rows(), "{site} is not a packed launch");
        assert_eq!(
            request.cache_key(),
            expected.cache_key(),
            "{site} builds the default boot's key"
        );
        assert!(
            request.cache_key().ends_with("-0"),
            "{site} carries no packed bit: {}",
            request.cache_key()
        );
    }
}

/// An `--mtp` boot's dense wave builds the unpacked graph-cache key.
///
/// Invariant: a dense launch's attention request is never packed,
/// whatever the boot's flag. The base passed `self.mtp` at all three
/// dense `decode_attn::Request` sites (ladder seed, lone request, dense
/// wave), and a probe on the base boot found the seed and wave keys
/// always agreed within one boot, so this pins a key/semantics
/// unification — on an `--mtp` boot the dense keys move `-n8-1` to
/// `-n8-0`, unifying with the default boot's — not a lazy-build fix.
/// The test seeds the boot ladder through the production helpers exactly
/// as `preinstantiate_decode_ladder` does, then drives the wave helper's
/// request for the 8-lane width through `ensure_built`: `replay_serving`
/// has no CUDA session, so a packed key would miss the seeded rung and
/// panic in the builder. (No unit test can call the three site functions
/// themselves — they need a CUDA session; the constructor's signature is
/// what makes a site-level revert impossible.)
#[test]
fn an_mtp_boot_dense_wave_builds_the_unpacked_key() {
    let mut mtp = replay_serving(false, &[], false);
    mtp.mtp = true;
    mtp.mtp_catalog = Some(mtp_seam_catalog());
    mtp.contracts.model.graphs.push(ember_core::GraphContract {
        pending_token: None,
        name: "decode8".to_string(),
        kind: 5,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: Vec::new(),
    });
    // Seed the boot ladder the way the boot does: every rung key from the
    // production helpers, always the unpacked request.
    let rungs = crate::decode_ladder::rungs(&mtp.contracts.model, 8, DecodeWave::Batched);
    let buckets = crate::decode_ladder::boot_buckets(mtp.contracts.max_sequence_tokens);
    let plans = vec![crate::decode_ladder::BucketPlan::Empty; buckets.len()];
    let (build_index, seeded_buckets) =
        crate::decode_ladder::boot_plan(&buckets, &plans).expect("empty plans");
    let boot_pos = buckets[build_index];
    for rung in &rungs {
        let exec = 1_000 + rung.width as u64;
        let boot = mtp.dense_decode_request(boot_pos, rung.live_rows[0]);
        for key in crate::decode_ladder::rung_keys(
            &rung.name,
            Some(boot),
            &rung.live_rows,
            &seeded_buckets,
        ) {
            mtp.built.insert(key, exec);
        }
    }
    // The wave site's own request for the 8-lane width: the widest
    // prompt-plus-budget bound in the cohort, one lane per row.
    let mut lanes = dense_wave_lanes(8);
    // The replay contract's declared window is 4,096 tokens; keep the
    // cohort's prompt-plus-budget bound inside the seeded buckets.
    for lane in &mut lanes {
        lane.budget = 64;
    }
    let refs: Vec<&Live> = lanes.iter().collect();
    let request = mtp.dense_wave_request(&refs);
    assert!(
        !request.packed_rows(),
        "a dense wave is one lane per row, whatever the boot flag"
    );
    let exec = mtp
        .ensure_built("decode8", false, Some(request), None)
        .expect("the wave request hits the boot-seeded unpacked key");
    assert_eq!(exec, 1_008, "the 8-wide rung's executable");
    assert!(
        request.cache_key().ends_with("-n8-0"),
        "the packed bit never entered the key: {}",
        request.cache_key()
    );
    for bucket in &seeded_buckets {
        let packed = crate::decode_ladder::cache_key(
            "decode8",
            Some(crate::decode_attn::Request::packed_for_test(*bucket, 8)),
        );
        assert!(
            !mtp.built.contains_key(&packed),
            "no packed key was registered: {packed}"
        );
    }
}

/// A package whose decode graphs take the successor's token from the device
/// pending page and cover every captured width: the package gates the dense
/// lookahead reads. `replay_contracts` names only `decode1`/`prefill64` and
/// declares no pending-token view, so the agreement tests install this one.
pub(crate) fn lookahead_model() -> ember_core::ModelContract {
    ember_core::ModelContract {
        version: 0,
        vocabulary: 0,
        vision: Default::default(),
        cache: Default::default(),
        frontend: Default::default(),
        audio: None,
        graphs: [
            "init1",
            "prefill64",
            "decode1",
            "decode2",
            "decode4",
            "decode8",
            "decode16",
            "decode32",
        ]
        .iter()
        .map(|name| ember_core::GraphContract {
            pending_token: name
                .starts_with("decode")
                .then(|| "request_pending_token".to_string()),
            name: name.to_string(),
            kind: 5,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        })
        .collect(),
    }
}

/// One pooled lane under `--session-cache on`, at `steps` committed steps.
/// Two 128-token pages cover prompt token 0 plus 255 decodes.
pub(crate) fn pooled_session_lane(serving: &mut Serving, steps: u32) -> Vec<Live> {
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.slot = 0;
    lane.ids = vec![1].into();
    lane.steps = steps;
    lane.budget = 4096;
    lane.pending = 0;
    lane.streaming = false;
    let lease = serving
        .kv_pool
        .as_ref()
        .expect("the pooled boot")
        .lease(2)
        .expect("two admission pages");
    lane.pages = lease.pages().iter().map(|page| *page as i32).collect();
    lane.pool_lease = Some(lease);
    vec![lane]
}
