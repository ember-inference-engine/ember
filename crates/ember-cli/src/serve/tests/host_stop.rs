use super::*;
use crate::contract_spec::SpecFrameOutcome;
use crate::mtp_cohort::DEFAULT_COHORT_MASK_LIMIT;
use crate::mtp_serve::{
    AcceptanceEstimate, SelectionCatalog, ServingLane, ServingLaneSnapshot, VerificationPolicy,
};
use crate::serve::host_stop::HostStopScanner;
use crate::serve::mtp::cohort_lane_ceiling;
use crate::serve::queued::SpecRoundRead;
use crate::serve::reply_continue::reply_end_keeps_row;
use crate::serve::step_plan::WindowBoard;
use crate::serve::PreparedStepPlan;
use ember_core::mtp::{DeviceLane, End, Record};
use ember_core::page_pool::PagePool;

const LAYOUT: [u64; 3] = [2, 16, 24];

fn host_stop_tokenizer() -> ember_core::Tokenizer {
    ember_core::Tokenizer::from_json(
        br#"{
          "version": "1.0",
          "added_tokens": [
            {"id": 90, "content": "<|endoftext|>", "special": true}
          ],
          "model": {
            "vocab": {
              "A": 1,
              "B": 2,
              "STOP": 3,
              "TRAIL_C": 4,
              "TRAIL_D": 5,
              "TRAIL_E": 6,
              "ST": 7,
              "OP": 8,
              "\u00c3": 9,
              "\u00a9": 10,
              "!": 11,
              "<think>": 12,
              "</think>": 13,
              "\n": 14,
              "reason": 15,
              "ok": 16,
              "more": 17,
              "X": 18
            },
            "merges": [],
            "byte_fallback": true
          },
          "normalizer": {"pattern": {"String": " "}, "content": "\u2581"}
        }"#,
    )
    .expect("host-stop test tokenizer")
}

fn wide_catalog() -> crate::mtp_serve::SpeculativeCatalog {
    let mut catalog = mtp_seam_catalog();
    let template = catalog.graphs[0].clone();
    catalog.graphs = [
        "speculative1x1",
        "speculative1x8",
        "speculative8x1",
        "packed-speculative4x8-drafts7-tokens8",
        "packed-speculative4x8-drafts7-tokens25",
    ]
    .into_iter()
    .map(|name| crate::mtp_serve::NamedSpecGraph {
        graph: ember_core::mtp::SpecGraph::from_name(name).unwrap(),
        name: name.into(),
        device_prefix: name.starts_with("packed-"),
        ..template.clone()
    })
    .collect();
    catalog
}

fn host_stop_lane(
    generation: i64,
    prompt: usize,
    first: u32,
    budget: usize,
    host_stop: bool,
) -> (ServingLane, DeviceLane) {
    host_stop_lane_with_eos(
        generation,
        prompt,
        first,
        budget,
        host_stop,
        EosPolicy::default(),
    )
}

fn host_stop_lane_with_eos(
    generation: i64,
    prompt: usize,
    first: u32,
    budget: usize,
    host_stop: bool,
    eos: EosPolicy,
) -> (ServingLane, DeviceLane) {
    let mut tokens = vec![-1i64; 8];
    tokens[0] = i64::from(first);
    let record = Record {
        generation,
        sequence: 5,
        consumed: prompt as i64,
        generated: 1,
        sampled: i64::from(first),
        status: 1,
        error: 0,
        emitted: 1,
        offered: 0,
        accepted: 0,
        copy_mask: 0,
        draft_cursor: prompt as i64 - 1,
        width: 1,
        tokens,
    };
    let lane = ServingLane::from_admission_record(
        &record,
        generation,
        prompt,
        first,
        budget,
        512,
        vec![90],
        eos,
        100,
        host_stop,
        false,
    )
    .expect("valid host-stop admission");
    let device = DeviceLane::new(generation, 5, prompt, first, &lane.limits);
    (lane, device)
}

fn make_live(
    sidecar: ServingLane,
    req: serde_json::Value,
    reply: LaneReply,
    streaming: bool,
    reasoning_expected: bool,
) -> (Live, TcpStream) {
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.req = req.into();
    live.reply = reply;
    live.ids = vec![18; sidecar.lane.prompt_tokens].into();
    live.budget = sidecar.limits.max_new_tokens as u32;
    live.eos = sidecar.limits.eos;
    live.out = sidecar.lane.text.clone();
    live.pending = sidecar.lane.pending.map(i64::from).unwrap_or(-1);
    live.generated = sidecar.lane.generated;
    live.stopped = mtp_end_is_stop(sidecar.lane.end);
    live.done = sidecar.lane.end.is_some();
    live.streaming = streaming;
    live.reasoning_expected = reasoning_expected;
    live.mtp = Some(sidecar);
    live.state_arm = StateArm::Speculative;
    live.publication.host_stop = HostStopScanner::for_live(&live);
    (live, client)
}

fn round_of(
    lane: &Live,
    plan: &crate::mtp_serve::RoundPlan,
    frame: usize,
    queued: bool,
) -> StagedSpecRound {
    let sidecar = lane.mtp.as_ref().expect("lane carries sidecar");
    StagedSpecRound {
        plan: plan.clone(),
        graph: plan.named.name.clone(),
        sequence: 6 + frame as i64,
        frame,
        lengths: plan.lengths.clone(),
        slots: vec![usize::try_from(lane.slot).expect("slot")],
        generations: vec![sidecar.lane.generation],
        pages_len: lane.pages.len(),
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
        builds_before: 0,
        queued,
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

fn device_read(
    lane: &Live,
    device: &mut DeviceLane,
    plan: &crate::mtp_serve::RoundPlan,
    frame: usize,
    drafts: &[u32],
    accepted: usize,
    sample: u32,
) -> SpecRoundRead {
    let limits = lane.mtp.as_ref().expect("sidecar").limits.clone();
    let row = device.round(&plan.named.graph, &limits, drafts, accepted, sample);
    let layout = ember_core::completion::RecordLayout::from_shape(&LAYOUT).expect("layout");
    SpecRoundRead {
        layout,
        table: mtp_seam_record_table(layout, &[(frame, 0, row.clone())]).into(),
        pending: row.sampled,
        confidence: None,
        survival: None,
        read_us: 0,
    }
}

#[test]
fn host_stop_lane_speculates_wide_and_allows_two_frame_pipelining() {
    let catalog = wide_catalog();
    let policy = VerificationPolicy {
        draft_tokens: 7,
        adaptive: true,
        max_verification_tokens: 0,
        alpha: 1.0,
    };
    let (mut sidecar, _) = host_stop_lane(7, 16, 1, 64, true);
    assert!(!sidecar.width_one(), "host_stop must not force width_one");
    assert!(!sidecar.host_stopped);

    // Snapshot round-trip of host_stopped and legacy default deserialization.
    sidecar.host_stopped = true;
    let snap = ServingLaneSnapshot::of(&sidecar);
    let json = serde_json::to_value(&snap).expect("serialize snapshot");
    let mut legacy = json.clone();
    legacy.as_object_mut().unwrap().remove("host_stopped");
    let decoded_legacy: ServingLaneSnapshot =
        serde_json::from_value(legacy).expect("legacy snapshot deserializes");
    assert!(!decoded_legacy.to_lane().host_stopped);
    let round_trip: ServingLaneSnapshot =
        serde_json::from_value(json).expect("round-trip snapshot");
    assert!(round_trip.to_lane().host_stopped);
    sidecar.host_stopped = false;

    let mut live = test_live(pair().0);
    live.mtp = Some(sidecar.clone());
    assert!(cohort_lane_ceiling(&live, &policy) > 1);

    let select_catalog = SelectionCatalog {
        graphs: catalog.graphs(),
        host_staged_engram: catalog.host_staged_engram(),
        prior_packed: 0,
        decision_id: None,
        sa_extension_depth: catalog.sa_extension_depth(),
    };
    let mut select_sidecar = sidecar.clone();
    select_sidecar.acceptance = AcceptanceEstimate::observed(7, 7);
    for gen in 1..=4 {
        select_sidecar.observe_round(7, 7, false, gen, None);
    }
    let (selected, _, _) = select_catalog
        .select(
            std::slice::from_ref(&select_sidecar),
            &policy,
            None,
            None,
            std::time::Instant::now(),
        )
        .expect("select wide plan for host_stop");
    assert!(selected.named.graph.width > 1, "{}", selected.named.name);

    let mut serving = replay_serving(false, &[], false);
    serving.mtp = true;
    serving.mtp_catalog = Some(catalog.clone());
    serving.mtp_policy = policy;
    serving.mtp_costs.c4_policy = true;
    serving.mtp_costs.cohort_mask_limit = DEFAULT_COHORT_MASK_LIMIT;

    let c4_lanes: Vec<Live> = (0..4)
        .map(|slot| {
            let (lane, _) = host_stop_lane(10 + slot, 16, 1, 64, true);
            let mut l = test_live(pair().0);
            l.slot = slot;
            l.mtp = Some(lane);
            l
        })
        .collect();
    assert!(serving.c4_policy_applies(&c4_lanes));

    // Two-frame pipelining eligibility: spec_pipeline_refusal returns None and
    // c1_successor_pages_useful returns true for host_stop.
    let pool = PagePool::new(4);
    serving.kv_pool = Some(pool.clone());
    serving.page_tokens = 16;
    serving.spec_queue.twins_complete = true;
    serving.spec_next_step = Some(1);
    let round = catalog
        .plan(std::slice::from_ref(&sidecar), catalog.max_width())
        .expect("wide round plan");
    serving.spec_frame_probe.insert(
        round.named.name.clone(),
        Some(SpecFrameOutcome::Independent),
    );
    serving.spec_round = Some(round);

    let lease = pool.lease(3).expect("two-step horizon lease");
    live.pages = lease.pages().iter().map(|p| *p as i32).collect();
    live.pool_lease = Some(lease);
    live.ids = vec![18; 16].into();

    assert!(serving.c1_successor_pages_useful(&live));
    crate::serve::sim4::set_replay_votes_pipeline(true);
    let host_stop_refusal = serving.spec_pipeline_refusal(std::slice::from_ref(&live));
    crate::serve::sim4::set_replay_votes_pipeline(false);
    assert_eq!(host_stop_refusal, None);

    // force_width_one and grammar remain width-1 and refused for pipelining.
    let mut forced_live = test_live(pair().0);
    let mut forced = sidecar.clone();
    forced.force_width_one = true;
    forced_live.mtp = Some(forced);
    assert!(forced_live.mtp.as_ref().unwrap().width_one());
    assert_eq!(cohort_lane_ceiling(&forced_live, &policy), 1);
    assert!(!serving.c1_successor_pages_useful(&forced_live));
    crate::serve::sim4::set_replay_votes_pipeline(true);
    let forced_refusal = serving.spec_pipeline_refusal(std::slice::from_ref(&forced_live));
    crate::serve::sim4::set_replay_votes_pipeline(false);
    assert_eq!(forced_refusal, Some(QueueRefusal::WidthOnePinned));

    let mut grammar_live = test_live(pair().0);
    let mut grammar_sidecar = sidecar;
    grammar_sidecar.lane.grammar = true;
    grammar_live.mtp = Some(grammar_sidecar);
    assert!(grammar_live.mtp.as_ref().unwrap().width_one());
    assert_eq!(cohort_lane_ceiling(&grammar_live, &policy), 1);
    assert!(!serving.c1_successor_pages_useful(&grammar_live));
    crate::serve::sim4::set_replay_votes_pipeline(true);
    let grammar_refusal = serving.spec_pipeline_refusal(std::slice::from_ref(&grammar_live));
    crate::serve::sim4::set_replay_votes_pipeline(false);
    assert_eq!(grammar_refusal, Some(QueueRefusal::WidthOnePinned));
}

#[test]
fn speculative_burst_truncates_at_host_stop_and_adjusts_usage() {
    let tokenizer = host_stop_tokenizer();
    let catalog = wide_catalog();
    // Admit token 1 ("A"). Round emits [2("B"), 3("STOP"), 4("C"), 5("D"), 6("E")].
    let (sidecar, mut device) = host_stop_lane(7, 16, 1, 64, true);
    let plan = catalog
        .plan(std::slice::from_ref(&sidecar), catalog.max_width())
        .expect("wide plan");
    assert!(plan.named.graph.width >= 6);

    let (mut live, client) = make_live(
        sidecar,
        serde_json::json!({"stop": ["STOP"], "stream": true}),
        LaneReply::Chat,
        true,
        false,
    );
    let record = device.round(
        &plan.named.graph,
        &live.mtp.as_ref().unwrap().limits,
        &[2, 3, 4, 5],
        4,
        6,
    );
    let outcome = live
        .mtp
        .as_mut()
        .unwrap()
        .commit(
            &plan.named.graph,
            plan.named.graph.width,
            &record,
            record.sampled,
        )
        .expect("wide burst commits");
    // Before truncation: [1("A"), 2("B"), 3("STOP"), 4("C"), 5("D"), 6("E")] -> usage 6.
    assert_eq!(outcome.publish.published, vec![2, 3, 4, 5, 6]);
    assert_eq!(live.mtp.as_ref().unwrap().lane.usage, 6);

    let mut metrics = Metrics::default();
    apply_mtp_outcome(
        &mut live,
        &outcome,
        &tokenizer,
        &mut metrics,
        1,
        &plan.named.name,
    )
    .expect("apply_mtp_outcome succeeds");

    assert_eq!(live.out, vec![1, 2, 3]);
    let sidecar = live.mtp.as_ref().unwrap();
    assert_eq!(sidecar.lane.text, vec![1, 2, 3]);
    assert_eq!(
        sidecar.lane.usage, 3,
        "suppressed 3 trailing tokens C, D, E"
    );
    assert!(sidecar.host_stopped);
    assert_eq!(sidecar.lane.end, Some(End::Stop));
    assert!(live.stopped);
    assert!(live.done);

    let mut serving = replay_serving(false, &[], false);
    serving.tokenizer = std::sync::Arc::new(tokenizer);
    let finished = serving.finish_reply(&mut live, 0.01).expect("finish_reply");
    assert_eq!(finished.finish, "stop");
    assert_eq!(finished.body["choices"][0]["message"]["content"], "AB");
    assert_eq!(finished.body["choices"][0]["finish_reason"], "stop");
    assert_eq!(finished.body["usage"]["completion_tokens"], 3);

    drop(live);
    let streamed = read_reply(client);
    let content: String = data_frames(&streamed)
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(content, "AB");
    assert!(!streamed.contains("STOP"));
    assert!(!streamed.contains("TRAIL_C"));
    assert!(!streamed.contains("TRAIL_D"));
    assert!(!streamed.contains("TRAIL_E"));
}

#[test]
fn cross_token_and_utf8_stop_across_rounds() {
    let tokenizer = host_stop_tokenizer();
    let catalog = wide_catalog();

    // Case A: ASCII stop "STOP" split as "ST" (token 7) in round 1 and "OP" (token 8) in round 2.
    let (sidecar, mut device) = host_stop_lane(7, 16, 1, 64, true); // "A"
    let plan = catalog
        .plan(std::slice::from_ref(&sidecar), catalog.max_width())
        .expect("plan");
    let (mut live, client) = make_live(
        sidecar,
        serde_json::json!({"stop": ["STOP"], "stream": true}),
        LaneReply::Chat,
        true,
        false,
    );
    let mut metrics = Metrics::default();

    // Round 1: emits [2("B"), 7("ST")] -> "ABST", holds back "ST".
    let r1 = device.round(
        &plan.named.graph,
        &live.mtp.as_ref().unwrap().limits,
        &[2],
        1,
        7,
    );
    let o1 = live
        .mtp
        .as_mut()
        .unwrap()
        .commit(&plan.named.graph, plan.named.graph.width, &r1, r1.sampled)
        .unwrap();
    apply_mtp_outcome(
        &mut live,
        &o1,
        &tokenizer,
        &mut metrics,
        1,
        &plan.named.name,
    )
    .unwrap();
    assert!(!live.stopped);
    assert!(!live.done);
    assert!(!live.mtp.as_ref().unwrap().host_stopped);

    // Round 2: emits [8("OP"), 4("C"), 5("D")] -> completes "STOP" at "OP", drops "C", "D".
    let r2 = device.round(
        &plan.named.graph,
        &live.mtp.as_ref().unwrap().limits,
        &[8, 4],
        2,
        5,
    );
    let o2 = live
        .mtp
        .as_mut()
        .unwrap()
        .commit(&plan.named.graph, plan.named.graph.width, &r2, r2.sampled)
        .unwrap();
    apply_mtp_outcome(
        &mut live,
        &o2,
        &tokenizer,
        &mut metrics,
        2,
        &plan.named.name,
    )
    .unwrap();
    assert!(live.stopped && live.done);
    assert!(live.mtp.as_ref().unwrap().host_stopped);
    assert_eq!(live.out, vec![1, 2, 7, 8]);
    assert_eq!(live.mtp.as_ref().unwrap().lane.usage, 4);

    drop(live);
    let streamed = read_reply(client);
    let content: String = data_frames(&streamed)
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(content, "AB");
    assert!(!streamed.contains("ST"));
    assert!(!streamed.contains("OP"));
    assert!(!streamed.contains("TRAIL_C"));

    // Case B: multi-byte UTF-8 stop "é!" where 'é' is [0xC3 (9), 0xA9 (10)] split across rounds.
    let (sidecar, mut device) = host_stop_lane(8, 16, 1, 64, true); // "A"
    let (mut live, client) = make_live(
        sidecar,
        serde_json::json!({"stop": ["\u{00e9}!"], "stream": true}),
        LaneReply::Chat,
        true,
        false,
    );
    // Round 1: emits [2("B"), 9(0xC3)]. Incomplete UTF-8 byte held across round 1.
    let r1 = device.round(
        &plan.named.graph,
        &live.mtp.as_ref().unwrap().limits,
        &[2],
        1,
        9,
    );
    let o1 = live
        .mtp
        .as_mut()
        .unwrap()
        .commit(&plan.named.graph, plan.named.graph.width, &r1, r1.sampled)
        .unwrap();
    apply_mtp_outcome(
        &mut live,
        &o1,
        &tokenizer,
        &mut metrics,
        1,
        &plan.named.name,
    )
    .unwrap();
    assert!(!live.stopped);
    assert!(!live.done);

    // Round 2: emits [10(0xA9), 11("!"), 4("C"), 5("D")] -> completes "é!" at "!", drops C, D.
    let r2 = device.round(
        &plan.named.graph,
        &live.mtp.as_ref().unwrap().limits,
        &[10, 11, 4],
        3,
        5,
    );
    let o2 = live
        .mtp
        .as_mut()
        .unwrap()
        .commit(&plan.named.graph, plan.named.graph.width, &r2, r2.sampled)
        .unwrap();
    apply_mtp_outcome(
        &mut live,
        &o2,
        &tokenizer,
        &mut metrics,
        2,
        &plan.named.name,
    )
    .unwrap();
    assert!(live.stopped && live.done);
    assert!(live.mtp.as_ref().unwrap().host_stopped);
    assert_eq!(live.out, vec![1, 2, 9, 10, 11]);
    assert_eq!(live.mtp.as_ref().unwrap().lane.usage, 5);

    drop(live);
    let streamed = read_reply(client);
    let content: String = data_frames(&streamed)
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(content, "AB");
    assert!(!streamed.contains('!'));
    assert!(!streamed.contains("TRAIL_C"));
}

#[test]
fn reasoning_preamble_stop_does_not_halt_before_close_marker() {
    let tokenizer = host_stop_tokenizer();
    let catalog = wide_catalog();
    // Admit token 15 ("reason").
    let (sidecar, mut device) = host_stop_lane(9, 16, 15, 64, true);
    let plan = catalog
        .plan(std::slice::from_ref(&sidecar), catalog.max_width())
        .expect("plan");
    let (mut live, client) = make_live(
        sidecar,
        serde_json::json!({"stop": ["STOP"], "stream": true}),
        LaneReply::Chat,
        true,
        true,
    );
    let mut metrics = Metrics::default();

    // Round 1: emits [3("STOP"), 13("</think>"), 14("\n"), 16("ok")].
    // "STOP" is inside reasoning before </think>, so it MUST NOT halt.
    let r1 = device.round(
        &plan.named.graph,
        &live.mtp.as_ref().unwrap().limits,
        &[3, 13, 14],
        3,
        16,
    );
    let o1 = live
        .mtp
        .as_mut()
        .unwrap()
        .commit(&plan.named.graph, plan.named.graph.width, &r1, r1.sampled)
        .unwrap();
    apply_mtp_outcome(
        &mut live,
        &o1,
        &tokenizer,
        &mut metrics,
        1,
        &plan.named.name,
    )
    .unwrap();
    assert!(!live.stopped);
    assert!(!live.done);
    assert!(!live.mtp.as_ref().unwrap().host_stopped);
    assert_eq!(live.out, vec![15, 3, 13, 14, 16]);

    // Round 2: emits [17("more"), 3("STOP"), 4("C"), 5("D")] after </think>\n.
    // Now "STOP" is in the answer and halts mid-burst, dropping C and D.
    let r2 = device.round(
        &plan.named.graph,
        &live.mtp.as_ref().unwrap().limits,
        &[17, 3, 4],
        3,
        5,
    );
    let o2 = live
        .mtp
        .as_mut()
        .unwrap()
        .commit(&plan.named.graph, plan.named.graph.width, &r2, r2.sampled)
        .unwrap();
    apply_mtp_outcome(
        &mut live,
        &o2,
        &tokenizer,
        &mut metrics,
        2,
        &plan.named.name,
    )
    .unwrap();
    assert!(live.stopped && live.done);
    assert!(live.mtp.as_ref().unwrap().host_stopped);
    assert_eq!(live.out, vec![15, 3, 13, 14, 16, 17, 3]);

    let mut serving = replay_serving(false, &[], false);
    serving.tokenizer = std::sync::Arc::new(tokenizer);
    let finished = serving.finish_reply(&mut live, 0.01).expect("finish_reply");
    assert_eq!(finished.finish, "stop");
    assert_eq!(
        finished.body["choices"][0]["message"]["reasoning_content"],
        "reasonSTOP"
    );
    assert_eq!(finished.body["choices"][0]["message"]["content"], "okmore");

    drop(live);
    let streamed = read_reply(client);
    let content: String = data_frames(&streamed)
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(content, "okmore");
    assert!(!streamed.contains("TRAIL_C"));
    assert!(!streamed.contains("TRAIL_D"));
}

#[test]
fn pipelined_host_stop_drains_and_retires_in_flight_second_frame_and_skips_reply_continue() {
    let tokenizer = std::sync::Arc::new(host_stop_tokenizer());
    let catalog = wide_catalog();
    let mut serving = replay_serving(false, &[], false);
    serving.tokenizer = std::sync::Arc::clone(&tokenizer);
    serving.mtp = true;
    serving.mtp_catalog = Some(catalog.clone());

    // Admit token 1 ("A"). Frame 1 emits [2("B"), 3("STOP"), 4("C"), 5("D")] and samples EOS (90).
    let (sidecar, mut device) = host_stop_lane(7, 16, 1, 64, true);
    let plan = catalog
        .plan(std::slice::from_ref(&sidecar), catalog.max_width())
        .expect("plan");
    let (mut lane, client) = make_live(
        sidecar,
        serde_json::json!({"stop": ["STOP"], "stream": true}),
        LaneReply::Chat,
        true,
        false,
    );
    lane.slot = 0;

    let frame1_read = device_read(&lane, &mut device, &plan, 0, &[2, 3, 4, 5], 4, 90);
    let frame2_unread = device_read(&lane, &mut device, &plan, 1, &[6], 1, 18);

    serving.spec_inflight = true;
    serving.spec_inflight_round = Some(round_of(&lane, &plan, 0, false));
    serving.spec_queue.round = Some(round_of(&lane, &plan, 1, true));
    serving.spec_queue.test_reads.push_back(frame1_read);

    let mut live = vec![lane];
    let done = serving
        .settle_spec_round(&mut live, 1, true)
        .expect("settle Frame 1");
    assert!(live.is_empty());
    assert_eq!(done.len(), 1);
    let lane = done.into_iter().next().unwrap();

    assert_eq!(lane.out, vec![1, 2, 3]);
    assert!(lane.stopped && lane.done);
    let sidecar = lane.mtp.as_ref().unwrap();
    assert!(sidecar.host_stopped);
    let end = sidecar.lane.end;
    assert_eq!(end, Some(End::Stop));
    assert_eq!(sidecar.lane.pending, Some(90));
    assert_eq!(
        sidecar.lane.usage, 3,
        "TRAIL_C, TRAIL_D, and the trailing EOS after STOP are subtracted from 6 sampled tokens"
    );
    assert!(
        serving.spec_queue.round.is_some() && serving.spec_queue.drained,
        "Frame 2 was drained by end_spec_pipeline and kept only for the queued step vote"
    );

    // reply_endpoint refuses with Err("host_stop") even though EOS appeared as pending!
    let mut lane_for_reply = lane;
    lane_for_reply.exact_end_ok = true;
    // Also verify reply_end_keeps_row alone would have returned true for (Some(End::Stop), true).
    assert!(reply_end_keeps_row(end, true));
    let mut check_serving = replay_serving(false, &[], false);
    check_serving.kv_pool = Some(PagePool::new(4));
    assert_eq!(
        check_serving.reply_endpoint(&lane_for_reply),
        Err("host_stop")
    );

    // decode_queued_step drops Frame 2 unread without leaking tokens.
    serving.spec_queue.test_reads.push_back(frame2_unread);
    let mut next_live = vec![lane_for_reply];
    let dropped = serving
        .decode_step_ready(&mut next_live, 2)
        .expect("decode_queued_step drops Frame 2 cleanly");
    assert_eq!(dropped.len(), 1);
    assert_eq!(dropped[0].out, vec![1, 2, 3]);
    assert!(serving.spec_queue.round.is_none() && !serving.spec_queue.drained);
    assert_eq!(
        serving.spec_queue.test_reads.len(),
        1,
        "Frame 2 completion read was never popped"
    );

    drop(dropped);
    let streamed = read_reply(client);
    let content: String = data_frames(&streamed)
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(content, "AB");
    assert!(!streamed.contains("TRAIL_E"));
    assert!(!streamed.contains('X'));
}

#[test]
fn hold_window_hangup_preserves_host_stop_end() {
    let tokenizer = std::sync::Arc::new(host_stop_tokenizer());
    let catalog = wide_catalog();

    let run_rank = |gone: bool| {
        let mut serving = replay_serving(false, &[], false);
        serving.tokenizer = std::sync::Arc::clone(&tokenizer);
        serving.mtp = true;
        serving.mtp_catalog = Some(catalog.clone());
        let (sidecar, mut device) = host_stop_lane(7, 16, 1, 64, true);
        let plan = catalog
            .plan(std::slice::from_ref(&sidecar), catalog.max_width())
            .expect("plan");
        let (mut live, _client) = make_live(
            sidecar,
            serde_json::json!({"stop": ["STOP"], "stream": true}),
            LaneReply::Chat,
            true,
            false,
        );
        live.gone = gone;

        // Arm an active window plan so hold_window_hangup runs.
        let report = serving.plan_report(
            std::slice::from_ref(&live),
            &[],
            1,
            false,
            &Default::default(),
        );
        let step_plan = crate::launch_plan::plan_step(&[report]);
        serving.prepared_step_plan = Some(PreparedStepPlan {
            plan: std::sync::Arc::new(step_plan),
            step: 1,
            generation: serving.generation,
            slots: vec![live.slot],
            pool_exhausted: Default::default(),
            window: Some(WindowBoard::default()),
        });

        let record = device.round(
            &plan.named.graph,
            &live.mtp.as_ref().unwrap().limits,
            &[2, 3, 4, 5],
            4,
            6,
        );
        let outcome = live
            .mtp
            .as_mut()
            .unwrap()
            .commit(
                &plan.named.graph,
                plan.named.graph.width,
                &record,
                record.sampled,
            )
            .unwrap();
        serving
            .apply_mtp_commit(&mut live, &outcome, 1, &plan.named.name, false)
            .expect("apply_mtp_commit succeeds");
        live
    };

    let normal = run_rank(false);
    let hung_up = run_rank(true);
    assert_eq!(hung_up.out, vec![1, 2, 3]);
    assert_eq!(hung_up.out, normal.out);
    assert!(hung_up.stopped && hung_up.done);
    assert!(hung_up.mtp.as_ref().unwrap().host_stopped);
    assert_eq!(hung_up.mtp.as_ref().unwrap().lane.end, Some(End::Stop));
    assert_eq!(
        hung_up.mtp.as_ref().unwrap().lane.usage,
        normal.mtp.as_ref().unwrap().lane.usage
    );
}

#[test]
fn messages_stop_sequences_and_responses_stops_halt_mid_burst() {
    let tokenizer = std::sync::Arc::new(host_stop_tokenizer());
    let catalog = wide_catalog();
    let mut serving = replay_serving(false, &[], false);
    serving.tokenizer = std::sync::Arc::clone(&tokenizer);

    // Subcase A: /v1/messages with stop_sequences: ["STOP"]
    let (sidecar, mut device) = host_stop_lane(7, 16, 1, 64, true);
    let plan = catalog
        .plan(std::slice::from_ref(&sidecar), catalog.max_width())
        .expect("plan");
    let msg_req = serde_json::json!({
        "model": "test-model",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "hi"}],
        "stop_sequences": ["STOP"],
        "stream": true
    });
    let (canonical_req, msg_plan) = messages_plan(&msg_req).expect("messages_plan");
    let (mut msg_live, msg_client) = make_live(
        sidecar,
        canonical_req,
        LaneReply::Messages {
            plan: msg_plan,
            stream: None,
        },
        true,
        false,
    );
    let record = device.round(
        &plan.named.graph,
        &msg_live.mtp.as_ref().unwrap().limits,
        &[2, 3, 4],
        3,
        5,
    );
    let outcome = msg_live
        .mtp
        .as_mut()
        .unwrap()
        .commit(
            &plan.named.graph,
            plan.named.graph.width,
            &record,
            record.sampled,
        )
        .unwrap();
    let mut metrics = Metrics::default();
    apply_mtp_outcome(
        &mut msg_live,
        &outcome,
        &tokenizer,
        &mut metrics,
        1,
        &plan.named.name,
    )
    .unwrap();
    assert_eq!(msg_live.out, vec![1, 2, 3]);
    assert!(msg_live.stopped && msg_live.done);
    assert!(msg_live.mtp.as_ref().unwrap().host_stopped);

    let finished = serving
        .finish_reply(&mut msg_live, 0.01)
        .expect("messages finish_reply");
    assert_eq!(finished.finish, "stop_sequence");
    assert_eq!(finished.body["stop_reason"], "stop_sequence");
    assert_eq!(finished.body["stop_sequence"], "STOP");
    assert_eq!(finished.body["content"][0]["text"], "AB");
    assert_eq!(finished.body["usage"]["output_tokens"], 3);

    drop(msg_live);
    let msg_streamed = read_reply(msg_client);
    assert!(!msg_streamed.contains("STOP"));
    assert!(!msg_streamed.contains("TRAIL_C"));
    assert!(!msg_streamed.contains("TRAIL_D"));

    // Subcase B: /v1/responses with stop: ["STOP"]
    let (sidecar, mut device) = host_stop_lane(8, 16, 1, 64, true);
    let resp_plan = ResponsesPlan {
        id: "resp_host_stop".to_string(),
        created_at: 0,
        metadata: serde_json::json!({}),
        parallel_tool_calls: true,
        tool_choice: protocols::ResponsesToolChoice::Auto,
        tools: None,
    };
    let (mut resp_live, resp_client) = make_live(
        sidecar,
        serde_json::json!({"stop": ["STOP"], "stream": true}),
        LaneReply::Responses {
            plan: resp_plan,
            stream: None,
        },
        true,
        false,
    );
    let record = device.round(
        &plan.named.graph,
        &resp_live.mtp.as_ref().unwrap().limits,
        &[2, 3, 4],
        3,
        5,
    );
    let outcome = resp_live
        .mtp
        .as_mut()
        .unwrap()
        .commit(
            &plan.named.graph,
            plan.named.graph.width,
            &record,
            record.sampled,
        )
        .unwrap();
    apply_mtp_outcome(
        &mut resp_live,
        &outcome,
        &tokenizer,
        &mut metrics,
        1,
        &plan.named.name,
    )
    .unwrap();
    assert_eq!(resp_live.out, vec![1, 2, 3]);
    assert!(resp_live.stopped && resp_live.done);
    assert!(resp_live.mtp.as_ref().unwrap().host_stopped);

    let finished = serving
        .finish_reply(&mut resp_live, 0.01)
        .expect("responses finish_reply");
    assert_eq!(finished.body["status"], "completed");
    assert_eq!(finished.body["output"][0]["content"][0]["text"], "AB");
    assert_eq!(finished.body["usage"]["output_tokens"], 3);

    drop(resp_live);
    let resp_streamed = read_reply(resp_client);
    let delta: String = data_frames(&resp_streamed)
        .iter()
        .filter_map(|frame| frame["delta"].as_str())
        .collect();
    assert_eq!(delta, "AB");
    assert!(!resp_streamed.contains("STOP"));
    assert!(!resp_streamed.contains("TRAIL_C"));
    assert!(!resp_streamed.contains("TRAIL_D"));
}

#[test]
fn gated_eos_host_stop_does_not_bill_trailing_eos_after_stop() {
    let tokenizer = host_stop_tokenizer();
    let catalog = wide_catalog();
    let mut serving = replay_serving(false, &[], false);
    serving.tokenizer = std::sync::Arc::new(host_stop_tokenizer());
    let mut metrics = Metrics::default();

    // Subcase A: min_tokens=2, admission "A", burst [B, STOP, TRAIL_C, TRAIL_D, EOS(90)].
    // The host stop is the honored end: usage bills [A, B, STOP] = 3, never the
    // trailing content tokens or the device EOS committed after STOP.
    let (sidecar, mut device) =
        host_stop_lane_with_eos(10, 16, 1, 64, true, EosPolicy::new(false, 2));
    let plan = catalog
        .plan(std::slice::from_ref(&sidecar), catalog.max_width())
        .expect("plan");
    let (mut live, _client) = make_live(
        sidecar,
        serde_json::json!({"stop": ["STOP"], "min_tokens": 2}),
        LaneReply::Chat,
        false,
        false,
    );
    let record = device.round(
        &plan.named.graph,
        &live.mtp.as_ref().unwrap().limits,
        &[2, 3, 4, 5],
        4,
        90,
    );
    let outcome = live
        .mtp
        .as_mut()
        .unwrap()
        .commit(
            &plan.named.graph,
            plan.named.graph.width,
            &record,
            record.sampled,
        )
        .unwrap();
    apply_mtp_outcome(
        &mut live,
        &outcome,
        &tokenizer,
        &mut metrics,
        1,
        &plan.named.name,
    )
    .unwrap();
    assert_eq!(live.out, vec![1, 2, 3]);
    assert!(live.stopped && live.done);
    assert!(live.mtp.as_ref().unwrap().host_stopped);
    assert_eq!(live.mtp.as_ref().unwrap().lane.usage, 3);
    assert_eq!(live.usage_generated(), 3);
    let finished = serving.finish_reply(&mut live, 0.01).expect("finish_reply");
    assert_eq!(finished.finish, "stop");
    assert_eq!(finished.body["choices"][0]["message"]["content"], "AB");
    assert_eq!(finished.body["usage"]["completion_tokens"], 3);

    // Subcase B: zero trailing content tokens — device EOS sampled immediately
    // after STOP ([B, STOP, EOS(90)]).
    let (sidecar, mut device) =
        host_stop_lane_with_eos(11, 16, 1, 64, true, EosPolicy::new(false, 2));
    let plan = catalog
        .plan(std::slice::from_ref(&sidecar), catalog.max_width())
        .expect("plan");
    let (mut live, _client) = make_live(
        sidecar,
        serde_json::json!({"stop": ["STOP"], "min_tokens": 2}),
        LaneReply::Chat,
        false,
        false,
    );
    let record = device.round(
        &plan.named.graph,
        &live.mtp.as_ref().unwrap().limits,
        &[2, 3],
        2,
        90,
    );
    let outcome = live
        .mtp
        .as_mut()
        .unwrap()
        .commit(
            &plan.named.graph,
            plan.named.graph.width,
            &record,
            record.sampled,
        )
        .unwrap();
    apply_mtp_outcome(
        &mut live,
        &outcome,
        &tokenizer,
        &mut metrics,
        1,
        &plan.named.name,
    )
    .unwrap();
    assert_eq!(live.out, vec![1, 2, 3]);
    assert_eq!(live.mtp.as_ref().unwrap().lane.usage, 3);
    let finished = serving.finish_reply(&mut live, 0.01).expect("finish_reply");
    assert_eq!(finished.body["choices"][0]["message"]["content"], "AB");
    assert_eq!(finished.body["usage"]["completion_tokens"], 3);

    // Subcase C: ignore_eos=true with suppressed EOS tokens both BEFORE and AFTER
    // STOP in the same burst: [EOS(90), B, EOS(90), STOP, EOS(90), TRAIL_C, EOS(90)].
    // Pre-stop suppressed EOS ids are billed (admission A + 90 + B + 90 + STOP = 5);
    // post-stop tokens and EOS ids are dropped.
    let (sidecar, mut device) =
        host_stop_lane_with_eos(12, 16, 1, 64, true, EosPolicy::new(true, 0));
    let plan = catalog
        .plan(std::slice::from_ref(&sidecar), catalog.max_width())
        .expect("plan");
    let (mut live, _client) = make_live(
        sidecar,
        serde_json::json!({"stop": ["STOP"], "ignore_eos": true}),
        LaneReply::Chat,
        false,
        false,
    );
    let record = device.round(
        &plan.named.graph,
        &live.mtp.as_ref().unwrap().limits,
        &[90, 2, 90, 3, 90, 4],
        6,
        90,
    );
    let outcome = live
        .mtp
        .as_mut()
        .unwrap()
        .commit(
            &plan.named.graph,
            plan.named.graph.width,
            &record,
            record.sampled,
        )
        .unwrap();
    apply_mtp_outcome(
        &mut live,
        &outcome,
        &tokenizer,
        &mut metrics,
        1,
        &plan.named.name,
    )
    .unwrap();
    assert_eq!(live.out, vec![1, 2, 3]);
    assert_eq!(live.mtp.as_ref().unwrap().lane.usage, 5);
    let finished = serving.finish_reply(&mut live, 0.01).expect("finish_reply");
    assert_eq!(finished.body["choices"][0]["message"]["content"], "AB");
    assert_eq!(finished.body["usage"]["completion_tokens"], 5);

    // Subcase D: single-request `apply_lane_host_stop` path with min_tokens=2
    // and burst [B, STOP, TRAIL_C, TRAIL_D, EOS(90)].
    let (mut lane, mut device) =
        host_stop_lane_with_eos(13, 16, 1, 64, true, EosPolicy::new(false, 2));
    let plan = catalog
        .plan(std::slice::from_ref(&lane), catalog.max_width())
        .expect("plan");
    let mut scanner = HostStopScanner::for_single(
        vec!["STOP".into()],
        false,
        crate::serve::host_stop::HostStopMode::Chat,
    );
    let prev_len = lane.lane.text.len();
    let record = device.round(&plan.named.graph, &lane.limits, &[2, 3, 4, 5], 4, 90);
    let outcome = lane
        .commit(
            &plan.named.graph,
            plan.named.graph.width,
            &record,
            record.sampled,
        )
        .unwrap();
    let stopped = crate::serve::host_stop::apply_lane_host_stop(
        &mut lane,
        &mut scanner,
        &tokenizer,
        prev_len,
        Some(&outcome.publish),
    )
    .unwrap();
    assert!(stopped);
    assert!(lane.host_stopped);
    assert_eq!(lane.lane.text, vec![1, 2, 3]);
    assert_eq!(lane.lane.usage, 3);
}
