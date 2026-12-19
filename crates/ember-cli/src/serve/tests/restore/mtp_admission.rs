//! Admission at the sampling rung of a planner-backed MTP ladder.
use super::*;
use crate::contract_stage::kind;
use crate::rank_group::RankWorld;
use ember_core::completion::RecordHeader;

const PROMPT: usize = 64;

fn storing_lane() -> (Serving, Live, TcpStream) {
    let mut serving = replay_serving(false, &[], false);
    serving.tokenizer = Arc::new(char_tokenizer("A").0); // The one sample is token 0, "A".
    serving.contracts.model.vocabulary = 1;
    serving
        .contracts
        .model
        .graphs
        .push(transfer_graph("snapshot1", kind::SNAPSHOT));
    let mut state = mtp_staged_ladder(PROMPT, 0, 0, 1, 0, PROMPT);
    state.reports[1].boundary = Some(PROMPT);
    let (conn, client) = pair();
    let mut lane = test_live(conn);
    lane.ids = vec![0; PROMPT].into();
    lane.budget = state.budget;
    lane.resume = state.resume;
    lane.mtp_prefill = Some(Box::new(state));
    (serving, lane, client)
}

fn four_ranks(run: impl Fn(Serving, Live, TcpStream) + Sync) {
    let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5)).unwrap();
    std::thread::scope(|scope| {
        for rank in 0..4 {
            let world = Arc::clone(&world);
            let run = &run;
            scope.spawn(move || {
                let (mut serving, lane, client) = storing_lane();
                serving.world = true;
                serving.rank = rank;
                serving.test_world = Some(world);
                serving.generation = 9;
                run(serving, lane, client);
            });
        }
    });
    assert_eq!(world.abort_reason(), None);
}

// A readable row with the right generation and sequence but the wrong endpoint.
fn wrong_endpoint(serving: &mut Serving, lane: &Live, rung: usize, generated: i64) {
    let state = lane.mtp_prefill.as_ref().unwrap();
    serving.scripted.as_mut().unwrap().prefill_rows.push((
        rung,
        lane.slot,
        RecordHeader {
            generation: state.resume.generation,
            sequence: state.reports[rung].sequence,
            consumed: 7,
            generated,
            sampled: -1,
            status: 2,
            error: 0,
            reserved: 0,
        },
    ));
}

fn boundary(serving: &mut Serving, lane: &Live) -> Arc<crate::launch_plan::StepPlan> {
    let report = serving.plan_report(
        std::slice::from_ref(lane),
        &[],
        1,
        false,
        &Default::default(),
    );
    serving
        .rank_world()
        .unwrap()
        .plan_step(serving.rank, 1, report)
        .unwrap()
}

#[test]
fn a_refused_final_snapshot_keeps_the_published_sidecar_on_every_rank() {
    four_ranks(|mut serving, mut lane, mut client| {
        if serving.rank == 2 {
            wrong_endpoint(&mut serving, &lane, 1, 1);
        }
        lane.eos = EosPolicy::new(true, 0);
        lane.mtp_prefill.as_mut().unwrap().eos = lane.eos;
        lane.continuous_usage_stats = true;
        serving.prefill_step(&mut lane).unwrap();
        assert_eq!(lane.mtp_prefill.as_ref().unwrap().next, 1);
        assert!(lane.mtp.is_none());
        assert_eq!(lane.sent, 1, "content published before the snapshot");
        let first = read_until_contains(&mut client, "\n\n");
        let frames = data_frames(&first);
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0]["choices"][0]["delta"]["content"], "A");
        assert_eq!(frames[0]["usage"]["completion_tokens"], 1);

        serving.prefill_step(&mut lane).unwrap();
        assert_eq!(
            lane.cache_boundary,
            if serving.rank == 2 { 0 } else { PROMPT }
        );
        let plan = boundary(&mut serving, &lane);
        assert!(plan.checkpoints_refused.contains(&lane.slot));
        serving.apply_planned_refusals(&plan, std::slice::from_mut(&mut lane), &mut []);
        assert_eq!(lane.cache_boundary, 0);
        assert_eq!(serving.metrics.prefix_refused_snapshots, 1);
        assert!(!plan.retires(lane.slot));
        let sidecar = &lane.mtp.as_ref().expect("all ranks can decode").lane;
        assert_eq!(sidecar.pending, Some(0));
        assert_eq!(sidecar.text, [0]);
        assert_eq!(sidecar.last_sequence, Some(2));
        assert_eq!(lane.mtp_launches, 2);
        assert!(lane.failure.is_none() && !lane.done && !lane.holds_world_fact());
        drop(lane);
        assert!(
            read_reply(client).is_empty(),
            "no duplicate delta at install"
        );
    });
}

#[test]
fn a_single_rank_refused_final_snapshot_emits_no_admission() {
    let (serving, lane, client) = storing_lane();
    assert_local_snapshot_refusal(serving, lane, client);
}

#[test]
fn dp_ep_refused_final_snapshot_emits_no_admission() {
    four_ranks(|serving, lane, client| {
        let world = serving.rank_world().unwrap();
        world
            .install_parallelism(
                ember_core::ParallelismContract::dp_ep(
                    4,
                    ember_core::EpCodec::Mxfp8,
                    ember_core::EpCodec::Mxfp8,
                    ember_core::EpExpertLayout::Interleaved,
                    false,
                )
                .unwrap(),
            )
            .unwrap();
        let hooks = crate::serve::tests::gate_degrade::rank_hooks(
            &world,
            serving.rank,
            &Default::default(),
        );
        crate::serve::sim4::with_hooks(hooks, || {
            assert_local_snapshot_refusal(serving, lane, client)
        });
    });
}

fn assert_local_snapshot_refusal(mut serving: Serving, mut lane: Live, client: TcpStream) {
    wrong_endpoint(&mut serving, &lane, 1, 1);
    serving.prefill_step(&mut lane).unwrap();
    assert!(lane.mtp_prefill.as_ref().unwrap().admission.is_some());
    assert!(lane.out.is_empty());
    serving.prefill_step(&mut lane).unwrap();
    assert!(lane.done && lane.mtp.is_none());
    assert!(lane.failure.as_ref().unwrap().is::<StateTransferRefused>());
    drop(lane);
    assert!(
        read_reply(client).is_empty(),
        "no content before the typed failure"
    );
}

#[test]
fn a_restore_hold_skips_admission_read_validation_and_final_install() {
    let (mut serving, mut lane, client) = storing_lane();
    serving.world = true;
    serving.test_world =
        Some(RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5)).unwrap());
    // No possible token could pass sidecar validation on this rank. Its
    // held lane must still execute every scheduled rung until the plan.
    serving.contracts.model.vocabulary = 0;
    lane.sink.hold(LaneFact::RestoreRefused);
    serving
        .prefill_step(&mut lane)
        .expect("sampling must not validate the held state");
    let sampled = lane.mtp_prefill.as_ref().unwrap();
    assert_eq!(sampled.next, 1);
    assert!(sampled.admission.is_none() && sampled.published.is_none());
    serving
        .prefill_step(&mut lane)
        .expect("install must not validate the held state either");
    assert!(lane.mtp_prefill.is_none() && lane.mtp.is_none());
    assert!(lane.restore_refused() && lane.failure.is_none());
    assert!(lane.out.is_empty());
    lane.sink.release(LaneFact::RestoreRefused);
    drop(lane);
    assert!(read_reply(client).is_empty());
}

#[test]
fn a_readable_but_wrong_peer_restore_stops_the_leader_before_sampling() {
    four_ranks(|mut serving, mut lane, client| {
        serving
            .contracts
            .model
            .graphs
            .push(transfer_graph("restore1", kind::RESTORE));
        let state = lane.mtp_prefill.as_mut().unwrap();
        state.resume.prefix_len = 32;
        lane.resume = state.resume;
        state.reports[0].prompt_start = 32;
        state.reports[0].sequence = 2;
        state.reports[1].sequence = 3;
        state
            .reports
            .insert(0, transfer_report("restore1", 1, None));
        state.last_prefill = 1;
        if serving.rank == 2 {
            wrong_endpoint(&mut serving, &lane, 0, 0);
        }
        serving.prefill_step(&mut lane).unwrap(); // The existing pre-suffix vote.
        assert!(lane.restore_refused() && lane.mtp_prefill.is_none());
        assert!(lane.mtp.is_none() && lane.out.is_empty());
        let plan = boundary(&mut serving, &lane);
        assert_eq!(
            plan.retire_reason(lane.slot),
            Some(crate::launch_plan::RetireReason::RestoreRefused)
        );
        let mut lanes = vec![lane];
        let mut error = None;
        serving.apply_planned_refusals(&plan, &mut lanes, &mut []);
        serving.retire_planned_lanes(&mut lanes, &mut error, &plan);
        assert!(lanes.is_empty() && error.is_some());
        let reply = read_reply(client);
        assert!(!reply.contains("\"content\":\"A\""), "{reply}");
    });
}

#[test]
fn a_suppressed_admission_eos_streams_usage_without_content() {
    let (mut serving, mut lane, client) = storing_lane();
    serving.eos = vec![0];
    lane.eos = EosPolicy::new(true, 0);
    lane.mtp_prefill.as_mut().unwrap().eos = lane.eos;
    lane.continuous_usage_stats = true;
    serving.prefill_step(&mut lane).unwrap();
    serving.prefill_step(&mut lane).unwrap();
    assert!(!lane.done && lane.out.is_empty());
    assert_eq!(lane.stream_usage_sent, 1);
    drop(lane);
    let frames = data_frames(&read_reply(client));
    assert_eq!(frames.len(), 1);
    assert_eq!(frames[0]["choices"], serde_json::json!([]));
    assert_eq!(frames[0]["usage"]["completion_tokens"], 1);
}
