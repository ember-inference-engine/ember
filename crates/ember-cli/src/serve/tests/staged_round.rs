//! The staged speculative round's host-order and pricing contract: the step
//! record and round metrics, the board rendezvous, the fences and the typed
//! post-sync tail.

use super::*;

/// `EMBER_PROFILE_STEPS` writes one line for a staged speculative round, with
/// the same phase split a dense step records plus the launch-gate wait, the
/// board rendezvous, the fence delta and the round's committed tokens. The
/// same call feeds the lanes/tokens/rate series, so both instruments see the
/// packed path the default boot serves.
#[test]
fn a_staged_speculative_round_writes_one_step_record_and_round_metrics() {
    let path = std::env::temp_dir().join(format!(
        "ember-spec-step-{}-{}.jsonl",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let mut serving = replay_serving(false, &[], false);
    serving.step_log = Some(crate::profile::StepLog::open(&path, 3).expect("step timeline"));
    let mut staged = host_boundary_staged(&serving);
    staged.plan_us = 40;
    staged.stage_us = 70;
    staged.build_us = 10;
    staged.launch_us = 120;
    staged.gate_us = 8;
    staged.board_wait_us = 15;
    staged.board_wake_us = 2;
    staged.plan.width_reason = Some(crate::mtp_width::WidthReason::Recensor);
    let finished = staged.launched_at + Duration::from_millis(2);
    let _clock = sample_clock::install(finished, Duration::ZERO);
    let ledger = crate::profile::RoundLedgerRow::new(
        0,
        crate::profile::RoundLedger {
            generation: 7,
            sequence: 41,
            p: 8,
            legal: 7,
            offered: 2,
            accepted: 2,
            emitted: 3,
            device_emitted: 3,
            remaining_output: 61,
            remaining_context: 512,
            end: crate::profile::RoundEnd::Continuing,
        },
    );
    serving
        .record_pipeline_round(&staged, 2, 2, 3, 60, 90, 20, Some(ledger))
        .expect("one rounded record");
    let text = std::fs::read_to_string(&path).expect("timeline read");
    let _ = std::fs::remove_file(&path);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 1, "one line per round: {text}");
    let line: serde_json::Value = serde_json::from_str(lines[0]).expect("JSON line");
    assert_eq!(line["profile"], "step");
    assert_eq!(line["rank"], 3);
    assert_eq!(line["lanes"], 1);
    assert_eq!(line["plan_us"], 40);
    assert_eq!(line["stage_us"], 70);
    assert_eq!(line["build_us"], 10);
    assert_eq!(line["launch_us"], 120);
    assert_eq!(line["sync_us"], 90);
    assert_eq!(line["read_us"], 60);
    assert_eq!(line["commit_us"], 20);
    assert_eq!(line["gate_us"], 8);
    assert_eq!(line["board_us"], 15);
    assert_eq!(line["board_wake_us"], 2);
    // The CPU replay has no device clock, so the wake probe cannot measure:
    // the key is present and null, and it stays out of the phase sum.
    assert!(
        line.get("wake_us").is_some_and(serde_json::Value::is_null),
        "the replay's step line carries wake_us: null: {text}"
    );
    assert_eq!(line["tokens"], 3);
    assert_eq!(line["width_reason"], "recensor");
    // One queued round carries one exact ledger row: P and the legal offer,
    // the pre-clip accepted prefix, both emitted counts and both remaining
    // budgets. `emitted` is the host-released count, `device_emitted` the raw
    // completion record's.
    let ledger = &line["ledger"][0];
    assert_eq!(ledger["slot"], 0);
    assert_eq!(ledger["p"], 8);
    assert_eq!(ledger["legal"], 7);
    assert_eq!(ledger["offered"], 2);
    assert_eq!(ledger["accepted"], 2);
    assert_eq!(ledger["emitted"], 3);
    assert_eq!(ledger["device_emitted"], 3);
    assert_eq!(ledger["remaining_output"], 61);
    assert_eq!(ledger["remaining_context"], 512);
    assert_eq!(ledger["end"], "continuing");
    // The total is the sum of the phases, and the waits are beside it.
    assert_eq!(line["total_us"], 40 + 70 + 10 + 120 + 90 + 60 + 20);
    // The same call feeds the scrape: one width-one round with three tokens.
    assert_eq!(serving.metrics.decode_lanes.count, 1);
    assert_eq!(serving.metrics.decode_lanes.sum, 1.0);
    assert_eq!(serving.metrics.round_tokens.sum, 3.0);
    assert_eq!(serving.metrics.decode_rounds, 1);
    assert_eq!(
        crate::serve::decode_rounds_per_second(&serving.metrics),
        500.0
    );
}

/// The serving lane owns only the causes the core cannot see: a grammar
/// completion on a tool answer, a plan retirement, and a client disconnect.
/// It must not re-label EOS/stop-string/budget ends.
#[test]
fn the_ledger_keeps_serving_owned_end_causes_apart() {
    let round = crate::profile::RoundLedger {
        generation: 7,
        sequence: 41,
        p: 8,
        legal: 7,
        offered: 2,
        accepted: 1,
        emitted: 2,
        device_emitted: 3,
        remaining_output: 5,
        remaining_context: 10,
        end: crate::profile::RoundEnd::Grammar,
    };
    let mut row = crate::profile::RoundLedgerRow::new(4, round);
    let mut live = test_live(pair().0);
    live.tool = true;
    row.observe_live(&live);
    assert_eq!(
        row.round.end,
        crate::profile::RoundEnd::Grammar,
        "declared tools alone do not establish that the answer was a tool call"
    );
    live.tool = false;
    live.gone = true;
    row.observe_live(&live);
    assert_eq!(
        row.round.end,
        crate::profile::RoundEnd::Disconnect,
        "a departed client is the observed delivery end"
    );
    live.gone = false;
    live.finish_detail = Some("kv_pool_pages_exhausted");
    row.round.end = crate::profile::RoundEnd::Continuing;
    row.observe_live(&live);
    assert_eq!(
        row.round.end,
        crate::profile::RoundEnd::Retirement,
        "a plan retirement is not inferred from a token end"
    );
}

/// A staged successor that owns no device handles, for the host-order tests.
fn host_boundary_staged(serving: &Serving) -> StagedSpecRound {
    let catalog = mtp_seam_catalog();
    let named = catalog
        .graphs()
        .iter()
        .find(|named| named.graph.width > 1)
        .expect("gb202 declares a wide speculative graph")
        .clone();
    let length = named.graph.width;
    StagedSpecRound {
        plan: crate::mtp_serve::RoundPlan {
            named: named.clone(),
            lengths: vec![Some(length)],
            submitted: vec![0],
            total_rows: length,
            width_reason: None,
            probe: false,
            ledger_decision: None,
        },
        graph: named.name.clone(),
        sequence: 3,
        frame: 0,
        lengths: vec![Some(length)],
        slots: vec![0],
        generations: vec![1],
        pages_len: 0,
        exec: 0,
        staged: None,
        zeros: Vec::new(),
        ticket: None,
        upload_event: None,
        upload_counts: Default::default(),
        stage_began: std::time::Instant::now(),
        launched_at: std::time::Instant::now(),
        plan_us: 0,
        stage_us: 0,
        builds_before: serving.graph_builds,
        queued: false,
        launch_us: 0,
        build_us: 0,
        gate_us: 0,
        gate_ns: 0,
        events: None,
        events_ok: false,
        wake_us: None,
        board_wait_us: 0,
        board_wake_us: 0,
        fence_before: (0, 0),
        split: None,
    }
}

/// The board rendezvous is the work the redesign moves into the round's
/// device window. A rank that has a round in flight must still be able to
/// decide the next step: nothing in `prepare_step_plan` waits for the device,
/// and the counter names the in-flight rendezvous for the receipt.
#[test]
fn the_board_runs_while_a_round_is_in_flight() {
    let world = crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5))
        .expect("a two-rank test world");
    let mut serving = replay_serving(false, &[], false);
    serving.world = true;
    serving.rank = 0;
    serving.test_world = Some(Arc::clone(&world));
    serving.generation = 1;
    serving.spec_inflight = true;
    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let peer_world = Arc::clone(&world);
    let peer = std::thread::spawn(move || {
        ready_rx.recv().expect("the rank is ready");
        let report = crate::launch_plan::StepReport {
            generation: 1,
            ..Default::default()
        };
        peer_world
            .plan_step(1, 1, report)
            .expect("the peer reaches the same board key")
    });
    ready_tx.send(()).expect("signal the peer");
    let plan = serving
        .prepare_step_plan(&[], 0, &std::collections::BTreeSet::new())
        .expect("the next plan is decided while the round is in flight");
    peer.join().expect("the peer reports");
    assert_eq!(
        serving.spec_boundary_prepares, 1,
        "the board rendezvous ran with a round in flight"
    );
    assert_eq!(plan.step, 0);
    assert!(
        serving.current_plan.is_some(),
        "the prepared plan is installed for the successor's own round plan"
    );
}

/// Exactly one speculative round may be on the stream. The assertion is the
/// invariant, not a comment: a second launch is refused before it reaches the
/// driver, which is the old window's same-`cuGraphExec` block.
#[test]
#[should_panic(expected = "exactly one speculative round may be in flight")]
fn a_second_speculative_round_is_refused_before_the_driver() {
    let mut serving = replay_serving(false, &[], false);
    serving.spec_inflight = true;
    let (conn, _client) = pair();
    let lane = test_live(conn);
    let staged = host_boundary_staged(&serving);
    let _ = serving.launch_staged_spec_round(staged, &lane);
}

/// A stop fence owns the staged successor: abandoning it drops the frame and
/// its Engram ticket, and never launches it. The frame was staged on the
/// staging stream, so the fence is also the point the host sources become
/// disposable.
#[test]
fn a_stop_fences_the_staged_round() {
    let mut serving = replay_serving(false, &[], false);
    serving.spec_staged = Some(host_boundary_staged(&serving));
    serving.abandon_prepared_successor();
    assert!(
        serving.spec_staged.is_none(),
        "a stopped round must not leave a successor armed"
    );
}

/// A forced finish for a lane that owns a staged successor must fence it: the
/// queued H2D copies still read the lane's staged planes.
/// `RetireReason::Client` is the ordinary disconnect path, so the test drives
/// the production `retire_planned_lanes` rather than calling the fence
/// directly.
#[test]
fn a_retired_lane_fences_its_staged_round() {
    let mut serving = replay_serving(false, &[], false);
    serving.spec_staged = Some(host_boundary_staged(&serving));

    let (sidecar, _device) = mtp_seam_lane(1, 4, 7, 8, 512);
    let mut lane = test_live(pair().0);
    lane.slot = 0;
    lane.mtp = Some(sidecar);
    let plan = crate::launch_plan::StepPlan {
        retire: [(0, crate::launch_plan::RetireReason::Client)]
            .into_iter()
            .collect(),
        ..crate::launch_plan::StepPlan::default()
    };
    let mut lives = vec![lane];
    let mut first_error = None;
    serving.retire_planned_lanes(&mut lives, &mut first_error, &plan);
    assert!(lives.is_empty(), "the client retirement ends the lane");
    assert!(first_error.is_none(), "{first_error:#?}");
    assert!(
        serving.spec_staged.is_none(),
        "the retired lane's successor is fenced"
    );
}

/// A wave boundary cannot inherit the previous wave's staged successor: no
/// launch in the new wave will run it, so its copies must be fenced before the
/// wave stages anything over the same planes.
#[test]
fn a_new_wave_fences_a_staged_round_from_the_previous_wave() {
    let mut serving = replay_serving(false, &[], false);
    serving.spec_staged = Some(host_boundary_staged(&serving));

    serving.begin_wave(2);

    assert!(
        serving.spec_staged.is_none(),
        "a new wave fences the leftover successor"
    );
}

/// The staged plan's reserved length is the ceiling every outcome is clipped
/// to. A device-prefix graph stages its full legal ceiling, so a round that
/// accepts any prefix the graph can produce is inside the plan.
#[test]
fn the_plan_reserved_length_covers_every_outcome() {
    let catalog = mtp_seam_catalog();
    let (lane, _record) = mtp_seam_lane(1, 8, 700, 16, 64);
    let plan = catalog
        .plan_with_costs(
            std::slice::from_ref(&lane),
            &mtp_seam_policy(&catalog),
            &crate::mtp_serve::RoundCosts::new(),
        )
        .expect("the measured lane plans");
    let length = plan.lengths[0].expect("a live lane has a length");
    assert!(length >= 1, "a live lane always stages its pending row");
    assert!(
        length <= plan.named.graph.width,
        "the reserved length cannot exceed the captured width"
    );
    if plan.named.device_prefix {
        assert_eq!(
            length, plan.named.graph.width,
            "a device-prefix graph stages the immutable ceiling the device clips to"
        );
    }
}

/// The post-sync window is one completion read, one commit and one launch.
/// The guard is the production pipeline's own type: a second read or launch is
/// refused there, so the recorded order cannot grow a board call or a frame
/// build without failing this test's contract.
#[test]
fn the_post_sync_path_reads_one_count_and_launches_once() {
    let mut tail = PostSyncTail::default();
    tail.read().expect("the round reads one completion table");
    tail.commit().expect("the read is followed by one commit");
    tail.launch().expect("the commit is followed by one launch");
    assert!(tail.is_complete(), "one read, one commit, one launch");
    assert!(tail.read().is_err(), "a second read is refused");
    assert!(tail.launch().is_err(), "a second launch is refused");
    tail.reset().expect("a complete tail starts the next round");
    assert_eq!(tail, PostSyncTail::default());

    let mut early = PostSyncTail::default();
    early.read().expect("the round reads its record");
    assert!(
        early.launch().is_err(),
        "a successor launch before the commit is refused"
    );
}

/// A recorded host-boundary round: the board and the arm happen while the
/// round is in flight, and the round's post-sync tail is one read, one commit
/// and one launch. The counters are the production ones (`prepare_step_plan`,
/// `note_spec_frame_built` and `PostSyncTail`), so a later edit that moves a
/// board call or a frame build after the sync changes this test.
#[test]
fn a_recorded_round_has_no_board_or_frame_in_its_post_sync_tail() {
    let world = crate::rank_group::RankWorld::new(vec![0]).expect("a one-rank test world");
    let mut serving = replay_serving(false, &[], false);
    serving.world = true;
    serving.rank = 0;
    serving.test_world = Some(Arc::clone(&world));
    serving.generation = 1;
    serving.spec_inflight = true;
    serving
        .prepare_step_plan(&[], 0, &std::collections::BTreeSet::new())
        .expect("the board decides while the round is in flight");
    assert_eq!(
        serving.spec_boundary_prepares, 1,
        "one board rendezvous in the device window"
    );
    // The staged successor's frame is built and probed in the same window.
    serving.note_spec_frame_built(true);
    let raw: &[u8] = include_bytes!("../../../../../fixtures/gb202-manifest.bin");
    let meta = ember_core::Metadata::parse(raw, u64::MAX).expect("gb202 manifest");
    let model = meta.model_contract().expect("model contract");
    let dir = meta.directory().expect("directory");
    let load_plan = ember_core::LoadPlan::build(&dir).expect("load plan");
    let pkg = crate::contract_stage::PackageContracts {
        path: std::path::PathBuf::from("gb202"),
        model,
        frontend: Default::default(),
        max_sequence_tokens: 0,
        serving_page_tokens: 0,
        serving_concurrency: 0,
        serving_model_id: String::new(),
        serving_snapshots: 0,
        prefill_chunk_size: 0,
    };
    let graph = pkg
        .model
        .graphs
        .iter()
        .find(|graph| {
            ember_core::mtp::SpecGraph::from_name(&graph.name).is_some_and(|spec| spec.width > 1)
        })
        .expect("a wide speculative graph")
        .name
        .clone();
    let width = ember_core::mtp::SpecGraph::from_name(&graph)
        .expect("a captured speculative name")
        .width;
    let pages = [1i32, 2, 3];
    crate::contract_spec::speculative_frame_outcome_independence(
        &pkg,
        &load_plan,
        &graph,
        crate::contract_stage::SpecStageLane {
            row: 0,
            slot: 0,
            state_slot: 1,
            generation: 1,
            consumed: 8,
            length: width,
            pending: 700,
            pages: &pages,
            seed: 0,
            top_k: 1,
            eos_count: 0,
        },
        1,
        16,
        &ember_core::stage::Sampling::default(),
        &[],
        8,
    )
    .expect("the frame builds");
    // The sync ends the device window. The post-sync tail is typed: it has no
    // board and no frame operation, and exactly one read, commit and launch.
    serving.spec_inflight = false;
    let mut tail = PostSyncTail::default();
    tail.read().expect("one completion read");
    tail.commit().expect("one commit");
    tail.launch().expect("one launch");
    assert_eq!(
        serving.spec_frames_built_during_flight, 1,
        "the successor's frame was built in the device window"
    );
    assert_eq!(
        serving.spec_frames_built_after_sync, 0,
        "the post-sync tail builds no frame"
    );
    assert_eq!(
        serving.spec_boundary_prepares, 1,
        "the post-sync tail calls no board"
    );
}

/// A pipelined round's sample must start at its own launch.
///
/// A successor's frame is staged during the previous round's device window,
/// so `stage_began` reaches one round back. Pricing that span gave a width-3
/// round that served three tokens in 9 ms the rate of a 19 ms one, and the
/// arm window then read the whole speculative cell below the dense step and
/// flipped the boot to the slow dense mode (C1 BIMODAL, david/ember#603).
#[test]
fn a_pipelined_round_is_priced_from_its_launch_not_the_staged_predecessor() {
    let mut serving = replay_serving(false, &[], false);
    // This test prices the round span, not the freshness of the arm window.
    serving.measured_round_costs = crate::mtp_serve::RoundCosts::new().with_ttl(Duration::MAX);
    let stage_began = std::time::Instant::now();
    let launched_at = stage_began + Duration::from_millis(10);
    let finished = launched_at + Duration::from_millis(9);
    let _clock = sample_clock::install(finished, Duration::ZERO);
    let mut staged = host_boundary_staged(&serving);
    staged.graph = "packed-speculative1x8-drafts7-tokens3".to_string();
    staged.stage_began = stage_began;
    staged.launched_at = launched_at;
    for _ in 0..70 {
        serving
            .record_pipeline_round(&staged, 2, 2, 3, 100, 0, 0, None)
            .expect("the round commits");
    }
    let rate = serving
        .measured_round_costs
        .arm_spec_rate_at(finished)
        .expect("70 steady rounds at width 3 are an arm window");
    assert_eq!(rate, 3_000.0 / 9.0, "three tokens in the 9 ms launch span");
}
