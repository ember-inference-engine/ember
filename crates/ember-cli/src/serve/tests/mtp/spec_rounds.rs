//! Speculative rounds, decode arms, refusals and completion plans, moved out of mtp.rs.
use super::*;

#[test]
fn mtp_batch_stream_keeps_tool_and_reasoning_transforms() {
    // The batch MTP sink is the dense transform plus stop holdback, not a
    // second streaming implementation: a tool lane's JSON never appears as
    // content, and a reasoning preamble is withheld until its marker.
    let tokenizer = wire_tokenizer();
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.streaming = true;
    live.tool = true;
    live.mtp = Some(mtp_test_sidecar());
    live.out = vec![1, 2];
    stream_mtp_delta(&mut live, &tokenizer).unwrap();
    drop(live);
    let reply = read_reply(client);
    assert_eq!(
        data_frames(&reply).len(),
        0,
        "a tool call's arguments are the tail JSON, not content"
    );

    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.streaming = true;
    live.reasoning_expected = true;
    live.mtp = Some(mtp_test_sidecar());
    live.out = vec![1, 2];
    stream_mtp_delta(&mut live, &tokenizer).unwrap();
    drop(live);
    let reply = read_reply(client);
    let frames = data_frames(&reply);
    assert_eq!(frames.len(), 1, "one reasoning delta: {reply}");
    assert_eq!(frames[0]["choices"][0]["delta"]["role"], "assistant");
    assert!(
        frames[0]["choices"][0]["delta"]["reasoning_content"].is_string(),
        "the preamble is reasoning, never content: {reply}"
    );
    assert!(
        frames[0]["choices"][0]["delta"].get("content").is_none(),
        "{reply}"
    );
}

/// An MTP lane is eligible with a cached prefix and with a page-pool lease.
/// Neither is an eligibility fact: the lane's publisher-resume ladder
/// restores the entry's block base and prefills only the suffix, and its
/// pages are the lease's (staged into both page-table views every round).
/// A grammar lane and a generation-logprob lane (served dense) still take no speculative arm.
#[test]
fn an_mtp_lane_with_a_cached_prefix_is_eligible() {
    assert!(
        mtp_lane_eligible_for(true, false, false, false),
        "a text-only MTP lane with a prefix is eligible"
    );
    assert!(
        !mtp_lane_eligible_for(true, false, true, false),
        "a generation-logprob lane takes no speculative arm"
    );
    assert!(
        !mtp_lane_eligible_for(true, false, false, true),
        "a grammar lane still refuses"
    );
    assert!(!mtp_lane_eligible_for(true, true, false, false));
    assert!(!mtp_lane_eligible_for(false, false, false, false));
}

/// The batch decode seam without a device: real `Live` lanes carry the real
/// sidecars, one `run_wave` produces real per-lane outcomes from a fake
/// completion table, and the production `apply_mtp_outcome` publishes each
/// lane independently. Accepted lengths diverge (2 vs 0), so a wave that
/// published a shared vector or lane 0's prefix would fail.
#[test]
fn concurrent_mtp_lanes_publish_divergent_accepted_lengths() {
    let catalog = mtp_seam_catalog();
    let (host_a, mut dev_a) = mtp_seam_lane(7, 53, 900, 4, 512);
    let (host_b, mut dev_b) = mtp_seam_lane(8, 17, 800, 8, 512);
    let plan = catalog
        .plan(&[host_a.clone(), host_b.clone()], catalog.max_width())
        .expect("the measured catalog plans two lanes");
    assert_eq!(plan.lengths, vec![Some(3), Some(6)]);
    let rec_a = dev_a.round(&plan.named.graph, &host_a.limits, &[10, 11], 2, 12);
    let rec_b = dev_b.round(&plan.named.graph, &host_b.limits, &[20, 21], 0, 22);
    assert_eq!(rec_a.vector(), &[10, 11, 12]);
    assert_eq!(rec_b.vector(), &[22]);
    let layout =
        ember_core::completion::RecordLayout::from_shape(&[2, 16, 24]).expect("the measured table");
    let table = mtp_seam_record_table(layout, &[(0, 0, rec_a.clone()), (0, 1, rec_b.clone())]);
    let mut lanes = [host_a.clone(), host_b.clone()];
    let (commits, _timings) = crate::mtp_batch::run_wave(
        &catalog,
        &mut lanes,
        &[0, 1],
        &mtp_seam_policy(&catalog),
        |_plan, _lanes| Ok((layout, 0, table.clone(), vec![rec_a.sampled, rec_b.sampled])),
    )
    .expect("one wave commits both records");
    let out_a = match &commits[0] {
        crate::mtp_batch::LaneCommit::Committed(outcome) => outcome,
        other => panic!("lane 0 was refused: {other:?}"),
    };
    let out_b = match &commits[1] {
        crate::mtp_batch::LaneCommit::Committed(outcome) => outcome,
        other => panic!("lane 1 was refused: {other:?}"),
    };
    assert_eq!(out_a.publish.published, vec![10, 11, 12]);
    assert_eq!(out_b.publish.published, vec![22]);
    assert_eq!(out_a.publish.accepted, 2);
    assert_eq!(out_b.publish.accepted, 0);

    let mut metrics = Metrics::default();
    let tokenizer = wire_tokenizer();
    let mut live_a = test_live(pair().0);
    live_a.streaming = false;
    live_a.budget = 4;
    live_a.out = host_a.lane.text.clone();
    live_a.mtp = Some(lanes[0].clone());
    let mut live_b = test_live(pair().0);
    live_b.streaming = false;
    live_b.budget = 8;
    live_b.out = host_b.lane.text.clone();
    live_b.mtp = Some(lanes[1].clone());
    apply_mtp_outcome(
        &mut live_a,
        out_a,
        &tokenizer,
        &mut metrics,
        1,
        &plan.named.name,
    )
    .expect("lane 0 publishes");
    apply_mtp_outcome(
        &mut live_b,
        out_b,
        &tokenizer,
        &mut metrics,
        1,
        &plan.named.name,
    )
    .expect("lane 1 publishes");
    assert_eq!(live_a.out, lanes[0].lane.text);
    assert_eq!(live_b.out, lanes[1].lane.text);
    assert_eq!(live_a.out.len(), 4);
    assert_eq!(live_b.out.len(), 2);
    assert!(live_a.done, "lane 0 exhausted its budget");
    assert!(!live_b.done, "lane 1 keeps decoding");
    assert_eq!(metrics.errors, 0);
}

/// A stop id the request policy suppresses must commit as an ordinary
/// token: the next round is staged with `admission_eos_count = 0` (the
/// official `ignore_eos` spelling), the accepted stop never becomes
/// content, and the lane keeps decoding. Under `min_tokens` the same round
/// is ordinary inside the window, and the device honours the stop once the
/// window is spent.
#[test]
fn a_suppressed_stop_in_a_speculative_round_commits_and_continues() {
    use crate::mtp_batch::LaneCommit;
    use ember_core::completion::RecordLayout;

    let catalog = mtp_seam_catalog();
    let policy = mtp_seam_policy(&catalog);
    let costs = crate::mtp_serve::RoundCosts::new();
    let layout = RecordLayout::from_shape(&[2, 16, 24]).expect("the measured completion table");

    for (name, eos) in [
        ("ignore_eos", EosPolicy::new(true, 0)),
        ("min_tokens", EosPolicy::new(false, 3)),
    ] {
        let (host, mut dev) = mtp_seam_lane_with_eos(7, 53, 900, 8, 512, eos);
        assert_eq!(
            host.device_eos_count(),
            0,
            "{name}: a suppressed policy stages no active stop id"
        );
        let mut lanes = [host];
        let mut first = None;
        let (commits, _) = crate::mtp_batch::run_wave_with_costs(
            &catalog,
            &mut lanes,
            &[0],
            &policy,
            &costs,
            |plan, wave_lanes| {
                let length = plan.lengths[0].expect("the live lane planned inputs");
                let offered = (length.saturating_sub(1)).min(plan.named.graph.drafts);
                assert!(
                    offered >= 2,
                    "{name}: the round must accept two drafts, got {offered}"
                );
                let mut drafts: Vec<u32> = (0..offered as u32).map(|index| 100 + index).collect();
                drafts[1] = 248044;
                let record = dev.round(&plan.named.graph, &wave_lanes[0].limits, &drafts, 2, 999);
                first = Some(record.clone());
                let table = mtp_seam_record_table(layout, &[(0, 0, record.clone())]);
                Ok((layout, 0, table, vec![record.sampled]))
            },
        )
        .expect("the wave launches and commits");
        let outcome = match &commits[0] {
            LaneCommit::Committed(outcome) => outcome,
            other => panic!("{name}: the round was refused: {other:?}"),
        };
        let record = first.expect("the launch closure ran");
        assert!(
            record.vector().contains(&248044),
            "{name}: the accepted stop is an emitted token"
        );
        assert_eq!(
            record.status, 1,
            "{name}: the device did not clip the round"
        );
        assert_eq!(outcome.publish.end, None, "{name}: decoding continues");
        assert!(
            !outcome.publish.published.contains(&248044),
            "{name}: the stop is never content"
        );
        assert!(
            outcome.publish.published.contains(&999),
            "{name}: the sample after the stop publishes"
        );
        assert_eq!(lanes[0].lane.pending, Some(999));
        assert_eq!(lanes[0].lane.generated, 1 + record.emitted);

        if eos.min_tokens > 0 {
            let mut terminal = None;
            let (commits, _) = crate::mtp_batch::run_wave_with_costs(
                &catalog,
                &mut lanes,
                &[0],
                &policy,
                &costs,
                |plan, wave_lanes| {
                    let record =
                        dev.round(&plan.named.graph, &wave_lanes[0].limits, &[], 0, 248044);
                    terminal = Some(record.clone());
                    let table = mtp_seam_record_table(layout, &[(0, 0, record.clone())]);
                    Ok((layout, 0, table, vec![record.sampled]))
                },
            )
            .expect("the terminal wave commits");
            let outcome = match &commits[0] {
                LaneCommit::Committed(outcome) => outcome,
                other => panic!("{name}: the terminal round was refused: {other:?}"),
            };
            let record = terminal.expect("the terminal closure ran");
            assert_eq!(
                record.emitted, 1,
                "{name}: the stop is an ordinary emitted token"
            );
            assert_eq!(
                outcome.publish.end,
                Some(ember_core::mtp::End::Stop),
                "{name}: the spent window ends the lane"
            );
        }
    }
}

/// The #447 review's B1 vector through the wave commit and the reply seam:
/// `min_tokens = 1`, admission 900, `[10, <|im_end|>, 12, 13]`. The lane
/// ends at the stop and publishes `[10]`; the device counter is 5, but the
/// gated usage a reply reports is 3 (admission + content + terminal), never
/// the withheld tail.
#[test]
fn an_honored_stop_in_a_speculative_round_uses_the_logical_count() {
    use crate::mtp_batch::LaneCommit;
    use ember_core::completion::RecordLayout;

    let catalog = mtp_seam_catalog();
    let policy = mtp_seam_policy(&catalog);
    let costs = crate::mtp_serve::RoundCosts::new();
    let layout = RecordLayout::from_shape(&[2, 16, 24]).expect("the measured completion table");
    let eos = EosPolicy::new(false, 1);
    let (host, mut dev) = mtp_seam_lane_with_eos(7, 53, 900, 8, 512, eos);
    let mut lanes = [host];
    let mut committed = None;
    let (commits, _) = crate::mtp_batch::run_wave_with_costs(
        &catalog,
        &mut lanes,
        &[0],
        &policy,
        &costs,
        |plan, wave_lanes| {
            let length = plan.lengths[0].expect("the live lane planned inputs");
            let offered = (length.saturating_sub(1)).min(plan.named.graph.drafts);
            assert!(
                offered >= 3,
                "the round must emit the reviewer's four-token vector"
            );
            let mut drafts: Vec<u32> = (0..offered as u32).map(|index| 100 + index).collect();
            drafts[0] = 10;
            drafts[1] = 248044;
            drafts[2] = 12;
            let record = dev.round(&plan.named.graph, &wave_lanes[0].limits, &drafts, 3, 13);
            assert_eq!(record.vector(), &[10i64, 248044, 12, 13]);
            committed = Some(record.clone());
            let table = mtp_seam_record_table(layout, &[(0, 0, record.clone())]);
            Ok((layout, 0, table, vec![record.sampled]))
        },
    )
    .expect("the wave launches and commits");
    let outcome = match &commits[0] {
        LaneCommit::Committed(outcome) => outcome,
        other => panic!("the round was refused: {other:?}"),
    };
    let record = committed.expect("the launch closure ran");
    assert_eq!(outcome.publish.published, vec![10], "the tail is withheld");
    assert_eq!(outcome.publish.end, Some(ember_core::mtp::End::Stop));
    assert_eq!(outcome.publish.usage, 2, "content plus the ending terminal");
    assert_eq!(
        lanes[0].lane.generated,
        1 + record.emitted,
        "the device counter keeps the committed tail"
    );
    assert_eq!(
        lanes[0].lane.usage, 3,
        "admission 900 + content 10 + terminal, never the tail"
    );

    let mut live = test_live(pair().0);
    live.streaming = false;
    live.budget = 8;
    live.mtp = Some(lanes[0].clone());
    let mut metrics = Metrics::default();
    apply_mtp_outcome(
        &mut live,
        outcome,
        &wire_tokenizer(),
        &mut metrics,
        1,
        "speculative1x6",
    )
    .expect("the honored stop publishes");
    assert_eq!(live.out, vec![900, 10]);
    assert_eq!(
        live.usage_generated(),
        3,
        "the reply counter stops at the honored stop"
    );
    assert!(live.stopped, "the honored stop ends the lane");
}

/// The speculative publication is a lane's first visible content, so the
/// commit takes the ttft clock instead of leaving it to `finish_lane`.
/// Before this, an `--mtp` reply reported `ttft_ms` equal to its wall time:
/// the only note ran when the request was already over.
#[test]
fn a_committed_mtp_outcome_notes_the_first_published_token() {
    let catalog = mtp_seam_catalog();
    let (host, mut device) = mtp_seam_lane(7, 53, 900, 4, 512);
    let plan = catalog
        .plan(std::slice::from_ref(&host), catalog.max_width())
        .expect("the measured catalog plans one lane");
    let rec = device.round(&plan.named.graph, &host.limits, &[10, 11], 2, 12);
    assert_eq!(rec.vector(), &[10, 11, 12]);
    let layout =
        ember_core::completion::RecordLayout::from_shape(&[1, 16, 24]).expect("the measured table");
    let table = mtp_seam_record_table(layout, &[(0, 0, rec.clone())]);
    let mut lanes = [host.clone()];
    let (commits, _timings) = crate::mtp_batch::run_wave(
        &catalog,
        &mut lanes,
        &[0],
        &mtp_seam_policy(&catalog),
        |_plan, _lanes| Ok((layout, 0, table.clone(), vec![rec.sampled])),
    )
    .expect("one wave commits the record");
    let outcome = match &commits[0] {
        crate::mtp_batch::LaneCommit::Committed(outcome) => outcome,
        other => panic!("the lane was refused: {other:?}"),
    };
    assert_eq!(outcome.publish.published, vec![10, 11, 12]);

    let mut metrics = Metrics::default();
    let tokenizer = wire_tokenizer();
    let mut live = test_live(pair().0);
    live.streaming = false;
    live.budget = 4;
    live.mtp = Some(lanes[0].clone());
    assert!(
        live.timing.first.is_none(),
        "nothing is visible before the commit"
    );
    apply_mtp_outcome(
        &mut live,
        outcome,
        &tokenizer,
        &mut metrics,
        1,
        &plan.named.name,
    )
    .expect("the lane publishes");
    assert_eq!(live.out, lanes[0].lane.text);
    let first = live
        .timing
        .first
        .expect("the commit notes its first published token");
    let ms = live
        .timing
        .ttft_ms(live.started)
        .expect("the first token is measured");
    assert_eq!(ms, first.duration_since(live.started).as_secs_f64() * 1000.0);
    assert_eq!(metrics.errors, 0);

    // A round that publishes no new content must leave the clock alone;
    // `LaneTiming::note` returns early for an unchanged `out`.
    apply_mtp_outcome(
        &mut live,
        outcome,
        &tokenizer,
        &mut metrics,
        2,
        &plan.named.name,
    )
    .expect("an empty round still answers");
    assert_eq!(
        live.timing.first,
        Some(first),
        "an empty round keeps the first token's clock"
    );
    assert_eq!(metrics.errors, 0);
}

/// Review ticket: a lone request in a world must enter the speculative
/// ladder through the step plan, not a rank-local probe. Four rank
/// servings, one lane, the measured gb202 catalog and the first request's
/// dense sample: every rank's report and the world plan carry
/// `Speculative`, the reason is the probe (`probe-speculative`), and the
/// admission seam on every rank reads that same plan arm.
#[test]
fn four_ranks_one_lane_mtp_plan_carries_the_speculative_arm() {
    use crate::launch_plan::plan_step;
    use crate::mtp_serve::{AcceptanceEstimate, ArmReason, SpecArm};

    const RANKS: usize = 4;
    let catalog = mtp_seam_catalog();
    let mut ranks = Vec::with_capacity(RANKS);
    let mut lives = Vec::with_capacity(RANKS);
    for rank in 0..RANKS {
        let mut serving = replay_serving(false, &[], false);
        serving.rank = rank;
        serving.world = true;
        serving.mtp = true;
        serving.mtp_catalog = Some(catalog.clone());
        serving.mtp_policy = mtp_seam_policy(&catalog);
        // The first one-lane request was served dense, so the dense window
        // exists; the official prior prices the yet-unmeasured round.
        serving
            .mtp_costs
            .observe_dense(1, 6_500, crate::mtp_serve::RoundKind::Steady);
        serving.mtp_acceptance = AcceptanceEstimate::official_prior();
        let (conn, _client) = pair();
        let mut lane = test_live(conn);
        lane.slot = 0;
        lives.push(vec![lane]);
        ranks.push(serving);
    }
    let reports: Vec<_> = ranks
        .iter_mut()
        .zip(&lives)
        .map(|(serving, rank_lives)| {
            serving.plan_report(rank_lives, &[], 0, true, &std::collections::BTreeSet::new())
        })
        .collect();
    for (rank, report) in reports.iter().enumerate() {
        assert_eq!(report.arm, Some(SpecArm::Speculative), "rank {rank}");
        assert_eq!(
            report.arm_reason,
            Some(ArmReason::ProbeSpeculative),
            "rank {rank} must name the probe, not the opaque `planned`"
        );
        assert_eq!(report.arm_cohort, Some(1), "rank {rank}");
        assert_eq!(
            report.lanes[&0].arm,
            Some(SpecArm::Speculative),
            "rank {rank} prices the prefill it precedes"
        );
    }
    let plan = plan_step(&reports);
    assert_eq!(plan.arm, Some(SpecArm::Speculative));
    assert_eq!(plan.arm_reason, Some(ArmReason::ProbeSpeculative));
    assert_eq!(plan.lanes, vec![0]);
    assert_eq!(
        plan.arms.get(&0).copied(),
        Some(SpecArm::Speculative),
        "the plan carries the arm the priced prefill runs"
    );
    for (rank, serving) in ranks.iter_mut().enumerate() {
        // The install `submit_step_plan` performs for a wave-start plan:
        // the plan is submitted before this slot's prefill, so its arm is
        // the one the prefill uses.
        serving.current_plan = Some(Arc::new(plan.clone()));
        serving.planned_prefill_slots.insert(0);
        assert_eq!(
            serving.mtp_speculation_arm(1, 0),
            (SpecArm::Speculative, ArmReason::ProbeSpeculative),
            "rank {rank} prefills the plan's arm"
        );
    }
}

/// B1 of the #442 review: a lane prefilled dense carries no MTP sidecar, so
/// its decode step must report the arm the lane runs. A measured dense
/// window plus the official prior would price a speculative *prefill*
/// (`ProbeSpeculative`), and the pre-fix report fell through to that table
/// for a lane whose state block was written dense. Four ranks: every
/// report and the plan say `Dense`, and the reason names the lane's
/// prefill rather than a probe that did not happen.
#[test]
fn a_dense_prefilled_decode_step_reports_the_arm_the_lane_runs() {
    use crate::launch_plan::plan_step;
    use crate::mtp_serve::{AcceptanceEstimate, ArmReason, SpecArm};

    const RANKS: usize = 4;
    let catalog = mtp_seam_catalog();
    let mut ranks = Vec::with_capacity(RANKS);
    let mut lives = Vec::with_capacity(RANKS);
    for rank in 0..RANKS {
        let mut serving = replay_serving(false, &[], false);
        serving.rank = rank;
        serving.world = true;
        serving.mtp = true;
        serving.mtp_catalog = Some(catalog.clone());
        serving.mtp_policy = mtp_seam_policy(&catalog);
        // The reviewer's inputs: the dense window exists and the official
        // prior prices the unmeasured round, so the table would pick a
        // speculative arm for a prefill.
        serving
            .mtp_costs
            .observe_dense(1, 6_500, crate::mtp_serve::RoundKind::Steady);
        serving.mtp_acceptance = AcceptanceEstimate::official_prior();
        assert_eq!(
            serving.arm_for(1).map(|(arm, _)| arm),
            Some(SpecArm::Speculative),
            "rank {rank}'s table would price a speculative prefill"
        );
        let (conn, _client) = pair();
        let mut lane = test_live(conn);
        lane.slot = 0;
        assert!(lane.mtp.is_none(), "a dense prefill writes no MTP sidecar");
        lives.push(vec![lane]);
        ranks.push(serving);
    }
    let reports: Vec<_> = ranks
        .iter_mut()
        .zip(&lives)
        .map(|(serving, rank_lives)| {
            serving.plan_report(
                rank_lives,
                &[],
                7,
                false,
                &std::collections::BTreeSet::new(),
            )
        })
        .collect();
    for (rank, report) in reports.iter().enumerate() {
        assert_eq!(report.arm, Some(SpecArm::Dense), "rank {rank}");
        assert_eq!(
            report.arm_reason,
            Some(ArmReason::Prefilled),
            "rank {rank} reports the lane's prefill, not a table probe"
        );
        assert_eq!(report.arm_cohort, Some(1), "rank {rank}");
        assert_eq!(
            report.lanes[&0].arm,
            Some(SpecArm::Dense),
            "rank {rank} reports the state block its dense prefill wrote"
        );
    }
    let plan = plan_step(&reports);
    assert_eq!(plan.arm, Some(SpecArm::Dense));
    assert_eq!(plan.arm_reason, Some(ArmReason::Prefilled));
    assert_eq!(plan.lanes, vec![0]);
    assert_eq!(plan.arms.get(&0).copied(), Some(SpecArm::Dense));
}

/// The decode-step rule over the shapes a world can hold: a lone lane whose
/// prefill wrote a sidecar reports `Speculative`; a mixed cohort is a
/// supported shape (a lane prefilled speculatively at cohort one keeps its
/// sidecar beside a dense joiner), so every lane report and the plan carry
/// that lane's own arm and `Dense` is only the aggregate floor. An empty
/// live set claims no speculative arm.
#[test]
fn a_decode_step_reports_each_lanes_own_arm_and_the_dense_floor() {
    use crate::launch_plan::plan_step;
    use crate::mtp_serve::{AcceptanceEstimate, ArmReason, SpecArm};

    let catalog = mtp_seam_catalog();
    let mut serving = replay_serving(false, &[], false);
    serving.world = true;
    serving.mtp = true;
    serving.mtp_catalog = Some(catalog.clone());
    serving.mtp_policy = mtp_seam_policy(&catalog);
    // Both measured windows would exist for the table's prefill decision;
    // a decode step must not read them at all.
    serving
        .mtp_costs
        .observe_dense(1, 6_500, crate::mtp_serve::RoundKind::Steady);
    serving.mtp_acceptance = AcceptanceEstimate::official_prior();
    let (sidecar, _device) = mtp_seam_lane(7, 53, 900, 8, 512);
    let report = |serving: &mut Serving, lives: &[Live]| {
        serving.plan_report(lives, &[], 9, false, &std::collections::BTreeSet::new())
    };

    let (conn, _client) = pair();
    let mut lone = test_live(conn);
    lone.slot = 0;
    lone.mtp = Some(sidecar.clone());
    let shape = report(&mut serving, &[lone]);
    assert_eq!(
        (shape.arm, shape.arm_reason),
        (Some(SpecArm::Speculative), Some(ArmReason::Prefilled)),
        "one speculative lane, one arm"
    );
    assert_eq!(shape.lanes[&0].arm, Some(SpecArm::Speculative));

    let (conn, _client) = pair();
    let mut spec = test_live(conn);
    spec.slot = 0;
    spec.mtp = Some(sidecar);
    let (conn, _client) = pair();
    let mut dense = test_live(conn);
    dense.slot = 1;
    let mixed = report(&mut serving, &[spec, dense]);
    assert_eq!(
        (mixed.arm, mixed.arm_reason),
        (Some(SpecArm::Dense), Some(ArmReason::Prefilled)),
        "a mixed cohort's aggregate arm is the dense floor"
    );
    assert_eq!(
        mixed.lanes[&0].arm,
        Some(SpecArm::Speculative),
        "the sidecar lane's state block is speculative"
    );
    assert_eq!(
        mixed.lanes[&1].arm,
        Some(SpecArm::Dense),
        "the dense joiner's state block is dense"
    );
    let mixed_plan = plan_step(std::slice::from_ref(&mixed));
    assert_eq!(
        mixed_plan.arms.get(&0).copied(),
        Some(SpecArm::Speculative),
        "the plan names the lane's own arm, not the floor"
    );
    assert_eq!(mixed_plan.arms.get(&1).copied(), Some(SpecArm::Dense));
    assert_eq!(
        mixed_plan.arm,
        Some(SpecArm::Dense),
        "the floor is not a lane's arm"
    );

    // A lane admitted at cohort one into a drained world is prefilled
    // speculatively; its boundary report must name its own arm even though
    // the live set it joins is empty.
    let (joiner_sidecar, _device) = mtp_seam_lane(7, 53, 900, 8, 512);
    let (conn, _client) = pair();
    let mut joiner = test_live(conn);
    joiner.slot = 2;
    joiner.mtp = Some(joiner_sidecar);
    let boundary = serving.plan_report(
        &[],
        &[joiner],
        10,
        false,
        &std::collections::BTreeSet::new(),
    );
    assert_eq!(boundary.lanes[&2].arm, Some(SpecArm::Speculative));
    let boundary_plan = plan_step(std::slice::from_ref(&boundary));
    assert_eq!(
        boundary_plan.arms.get(&2).copied(),
        Some(SpecArm::Speculative)
    );

    let empty = report(&mut serving, &[]);
    assert_eq!(
        (empty.arm, empty.arm_reason),
        (Some(SpecArm::Dense), Some(ArmReason::Prefilled)),
        "no live lane runs, so the plan claims no speculative arm"
    );
    assert!(empty.lanes.is_empty());
    assert!(plan_step(&[empty]).arms.is_empty(), "no lane, no arm");
}

/// The regression the GPU receipt named: a joiner's prefill runs before
/// the boundary plan, and the plan it can see may still name its slot from
/// the request that last used it. `plan.lanes` alone must not hand the new
/// request the old arm; only a plan submitted before this prefill may.
#[test]
fn a_joiner_does_not_inherit_a_previous_plans_dense_arm() {
    use crate::launch_plan::StepPlan;
    use crate::mtp_serve::{AcceptanceEstimate, ArmReason, SpecArm};

    let catalog = mtp_seam_catalog();
    let mut serving = replay_serving(false, &[], false);
    serving.world = true;
    serving.mtp = true;
    serving.mtp_catalog = Some(catalog.clone());
    serving.mtp_policy = mtp_seam_policy(&catalog);
    serving
        .mtp_costs
        .observe_dense(1, 6_500, crate::mtp_serve::RoundKind::Steady);
    serving.mtp_acceptance = AcceptanceEstimate::official_prior();
    // A boundary plan installed after a joiner's prefill: it names the
    // slot, but it is the previous request's decode plan.
    serving.current_plan = Some(Arc::new(StepPlan {
        generation: 4,
        step: 9,
        lanes: vec![0].into(),
        arm: Some(SpecArm::Dense),
        arm_reason: Some(ArmReason::Planned),
        arm_cohort: Some(1),
        costs: Some(Arc::new(serving.mtp_costs.clone())),
        acceptance: Some(serving.mtp_acceptance),
        ..StepPlan::default()
    }));
    assert!(serving.planned_prefill_slots.is_empty());
    assert_eq!(
        serving.mtp_speculation_arm(1, 0),
        (SpecArm::Speculative, ArmReason::ProbeSpeculative),
        "a stale plan arm must not keep the new request dense"
    );
    // The wave-start plan is submitted before the prefill and does price
    // this slot; its arm is authoritative.
    serving.planned_prefill_slots.insert(0);
    assert_eq!(
        serving.mtp_speculation_arm(1, 0),
        (SpecArm::Dense, ArmReason::Planned)
    );
}

/// A plan-armed lane's first real round commits on the CPU seam: the plan
/// names a captured packed graph, the fake device oracle produces the
/// record, and the host transaction publishes its accepted prefix.
#[test]
fn a_planned_speculative_round_commits() {
    use crate::mtp_batch::LaneCommit;

    let catalog = mtp_seam_catalog();
    let policy = mtp_seam_policy(&catalog);
    let costs = crate::mtp_serve::RoundCosts::new();
    let (host, mut dev) = mtp_seam_lane(7, 53, 900, 8, 512);
    let plan = catalog
        .plan_with_costs(std::slice::from_ref(&host), &policy, &costs)
        .expect("the measured catalog plans one lane");
    assert!(
        plan.named.graph.width > 1,
        "the one-lane plan must be a speculative round, got {}",
        plan.named.name
    );
    let length = plan.lengths[0].expect("the live lane planned inputs");
    let offered = (length.saturating_sub(1)).min(plan.named.graph.drafts);
    let drafts: Vec<u32> = (0..offered as u32).map(|index| 100 + index).collect();
    let accepted = offered.min(2);
    let record = dev.round(&plan.named.graph, &host.limits, &drafts, accepted, 999);
    let layout =
        ember_core::completion::RecordLayout::from_shape(&[2, 16, 24]).expect("the measured table");
    let table = mtp_seam_record_table(layout, &[(0, 0, record.clone())]);
    let mut lanes = [host];
    let (commits, _timings) = crate::mtp_batch::run_wave_with_costs(
        &catalog,
        &mut lanes,
        &[0],
        &policy,
        &costs,
        |_plan, _lanes| Ok((layout, 0, table.clone(), vec![record.sampled])),
    )
    .expect("the wave launches and commits");
    match &commits[0] {
        LaneCommit::Committed(outcome) => {
            assert_eq!(outcome.publish.accepted, accepted);
            assert_eq!(outcome.publish.published.len(), accepted + 1);
        }
        other => panic!("the planned round was refused: {other:?}"),
    }
}

/// A device suppression is a rollback with no code. The batch seam types
/// it, the retry selector names the lane, and the same lane's width-one
/// round commits -- the recovery the serving loop performs.
#[test]
fn a_suppressed_round_retries_at_width_one_and_commits() {
    use crate::mtp_batch::{suppressed_retry, LaneCommit, WaveRefusal};
    use ember_core::mtp::RoundFault;

    let catalog = mtp_seam_catalog();
    let policy = mtp_seam_policy(&catalog);
    let costs = crate::mtp_serve::RoundCosts::new();
    let (mut host, mut dev) = mtp_seam_lane(7, 53, 900, 8, 512);
    let plan = catalog
        .plan_with_costs(std::slice::from_ref(&host), &policy, &costs)
        .expect("the measured catalog plans one lane");
    let mut suppressed = dev.inactive_record(plan.named.graph.width);
    suppressed.sequence = 6;
    suppressed.status = 1; // running, zero emitted, error word 0 (success)
    let layout =
        ember_core::completion::RecordLayout::from_shape(&[2, 16, 24]).expect("the measured table");
    let table = mtp_seam_record_table(layout, &[(0, 0, suppressed.clone())]);
    let mut lanes = [host.clone()];
    let (commits, _timings) = crate::mtp_batch::run_wave_with_costs(
        &catalog,
        &mut lanes,
        &[0],
        &policy,
        &costs,
        |_plan, _lanes| Ok((layout, 0, table.clone(), vec![suppressed.sampled])),
    )
    .expect("a refusal is a per-lane outcome");
    assert!(
        matches!(
            &commits[0],
            LaneCommit::Refused(WaveRefusal::Round {
                fault: RoundFault::Suppressed {
                    status: 1,
                    emitted: 0
                },
                ..
            })
        ),
        "unexpected outcome: {commits:?}"
    );
    assert_eq!(
        suppressed_retry(&commits),
        Some(vec![0]),
        "the whole rollback is retried, and only because nothing committed"
    );

    // The recovery the serving loop applies before re-running the wave.
    host.force_width_one = true;
    assert!(host.width_one());
    let retry_plan = catalog
        .plan_with_costs(std::slice::from_ref(&host), &policy, &costs)
        .expect("a width-one graph is captured");
    assert_eq!(
        retry_plan.named.graph.width, 1,
        "the retry must run width one, got {}",
        retry_plan.named.name
    );
    let record = dev.round(&retry_plan.named.graph, &host.limits, &[], 0, 77);
    let table = mtp_seam_record_table(layout, &[(0, 0, record.clone())]);
    let mut lanes = [host];
    let (commits, _timings) = crate::mtp_batch::run_wave_with_costs(
        &catalog,
        &mut lanes,
        &[0],
        &policy,
        &costs,
        |_plan, _lanes| Ok((layout, 0, table.clone(), vec![record.sampled])),
    )
    .expect("the width-one wave launches and commits");
    match &commits[0] {
        LaneCommit::Committed(outcome) => {
            assert_eq!(outcome.publish.published, vec![77]);
        }
        other => panic!("the width-one retry was refused: {other:?}"),
    }
}

/// The suppressed-round path is typed and is not the generic 500: a
/// persistent suppression names `speculative_round_suppressed` with a
/// retryable status, and never the old `internal_error` body.
#[test]
fn a_suppressed_round_is_not_a_generic_500() {
    use crate::mtp_batch::{PhysicalSlot, WaveRefusal};
    use ember_core::mtp::RoundFault;

    let batch = WaveRefusal::Round {
        lane: 0,
        at: PhysicalSlot { frame: 0, slot: 3 },
        fault: RoundFault::Suppressed {
            status: 3,
            emitted: 0,
        },
    };
    let error = anyhow::Error::new(batch);
    let (status, body) = error_response(&error, false);
    assert_eq!(status, "503 Service Unavailable");
    assert!(body.contains("speculative_round_suppressed"), "{body}");
    assert!(!body.contains("internal_error"), "{body}");
    assert!(!body.contains("device error 0"), "{body}");

    // The single-request path carries the bare fault behind a context;
    // downcasting must still find it.
    let fault = RoundFault::Suppressed {
        status: 1,
        emitted: 0,
    };
    let error = anyhow::Error::new(fault).context("committing speculative round 4");
    let (status, body) = error_response(&error, false);
    assert_eq!(status, "503 Service Unavailable");
    assert!(body.contains("speculative_round_suppressed"), "{body}");
}

/// A bad sibling record leaves its lane exactly as admitted while the valid
/// sibling publishes. The refused lane is then finished through the same
/// failure slot `finish_lane` consumes.
#[test]
fn a_refused_mtp_record_does_not_touch_a_committing_sibling() {
    let catalog = mtp_seam_catalog();
    let (host_a, mut dev_a) = mtp_seam_lane(7, 53, 900, 4, 512);
    let (host_b, mut dev_b) = mtp_seam_lane(8, 17, 800, 8, 512);
    let plan = catalog
        .plan(&[host_a.clone(), host_b.clone()], catalog.max_width())
        .expect("the measured catalog plans two lanes");
    let rec_a = dev_a.round(&plan.named.graph, &host_a.limits, &[10, 11], 2, 12);
    let mut rec_b = dev_b.round(&plan.named.graph, &host_b.limits, &[20], 0, 22);
    rec_b.generation = 99;
    let layout =
        ember_core::completion::RecordLayout::from_shape(&[2, 16, 24]).expect("the measured table");
    let table = mtp_seam_record_table(layout, &[(0, 0, rec_a.clone()), (0, 1, rec_b.clone())]);
    let mut lanes = [host_a, host_b.clone()];
    let before_b = lanes[1].lane.clone();
    let (commits, _timings) = crate::mtp_batch::run_wave(
        &catalog,
        &mut lanes,
        &[0, 1],
        &mtp_seam_policy(&catalog),
        |_plan, _lanes| Ok((layout, 0, table.clone(), vec![rec_a.sampled, 22])),
    )
    .expect("the wave itself runs");
    assert!(matches!(
        commits[0],
        crate::mtp_batch::LaneCommit::Committed(_)
    ));
    let refusal = match &commits[1] {
        crate::mtp_batch::LaneCommit::Refused(refusal) => refusal.clone(),
        other => panic!("lane 1 must be refused, got {other:?}"),
    };
    assert_eq!(lanes[1].lane, before_b, "the refused lane is unchanged");
    assert_eq!(
        lanes[1].lane.text,
        host_b_lane_text(&host_b),
        "no rejected text is published"
    );
    // Exactly the failure slot `finish_lane` consumes: a typed error and a
    // dropped sidecar, while lane 0's commit remains.
    let mut live_b = test_live(pair().0);
    live_b.mtp = Some(lanes[1].clone());
    live_b.failure = Some(anyhow::Error::new(refusal));
    live_b.mtp = None;
    assert!(live_b.failure.is_some());
    assert_eq!(
        lanes[0].lane.text,
        vec![900, 10, 11, 12],
        "the valid sibling's committed prefix survives"
    );
}

/// A failure before any per-lane record is read is wave-level: every MTP
/// lane's prefix pin, snapshot row, ticket and permit returns.
#[test]
fn a_speculative_wave_launch_failure_releases_every_lease() {
    let mut lane_a = test_live(pair().0);
    lane_a.streaming = false;
    lane_a.mtp = Some(mtp_test_sidecar());
    lane_a.resume = crate::contract_stage::Resume {
        prefix_len: 0,
        prefix_slot: 3,
        snapshot_slot: 5,
        generation: 3,
        page_base: 64,
    };
    let mut lane_b = test_live(pair().0);
    lane_b.streaming = false;
    lane_b.mtp = Some(mtp_test_sidecar());
    lane_b.resume = crate::contract_stage::Resume {
        prefix_len: 0,
        prefix_slot: 4,
        snapshot_slot: 6,
        generation: 4,
        page_base: 128,
    };
    let mut hook = ServingPrefixHook::new();
    lane_a.prefix_ticket = Some(hook.grant_fresh());
    lane_b.prefix_ticket = Some(hook.grant_fresh());
    let mut lives = vec![lane_a, lane_b];
    // The source slots are pinned even for a fresh lane: abandonment must
    // return them and the reserved snapshot rows.
    let mut entries = std::collections::VecDeque::from([
        CachedPrefix {
            in_use: true,
            ..cached(&[1, 2], 3, 64, 1)
        },
        CachedPrefix {
            in_use: true,
            ..cached(&[3, 4], 4, 128, 1)
        },
    ]);
    let mut reserved = std::collections::BTreeSet::from([5i64, 6]);
    let mut deferred = DeferredWave::default();
    let mut held = std::collections::VecDeque::new();
    let mut metrics = Metrics::default();
    let result = decode_or_abandon(
        |_: &mut Vec<Live>| -> Result<Vec<Live>> {
            Err(anyhow::anyhow!("forced speculative wave launch failure"))
        },
        &mut lives,
        &mut Vec::new(),
        &mut deferred,
        &mut held,
        None,
        &mut crate::admission::Queue::new(),
        &mut entries,
        &mut reserved,
        &mut hook,
        &mut metrics,
        false,
        &[],
    );
    assert!(result.is_err(), "a launch failure aborts the wave");
    assert!(
        entries.iter().all(|entry| !entry.in_use),
        "every source pin returns"
    );
    assert!(reserved.is_empty(), "every snapshot row returns");
    assert_eq!(hook.metrics().open_tickets, 0, "no ticket leaks");
    assert_eq!(hook.metrics().releases, 2);
    assert_eq!(metrics.errors, 2, "each lane is answered once");
}

/// One wave stages one sequence greater than every admission/round. A new
/// lane admitted after an older lane's round must not replay the older
/// sequence.
#[test]
fn a_wave_sequence_is_greater_than_every_admission_and_round() {
    let (mut a, _) = mtp_seam_lane(7, 53, 900, 4, 512);
    let (b, _) = mtp_seam_lane(8, 17, 800, 8, 512);
    assert_eq!(spec_wave_sequence(0, &[a.clone(), b.clone()]), 6);
    a.lane.last_sequence = Some(9);
    let sequence = spec_wave_sequence(3, &[a.clone(), b.clone()]);
    assert_eq!(sequence, 10);
    assert!(sequence > 9, "past the older lane's round");
    assert!(sequence > 5, "past the newer lane's admission");
    assert_eq!(spec_wave_sequence(0, &[]), 1);
}

/// A fresh lane at the same physical row refuses the previous request's
/// record even though the table row is structurally valid.
#[test]
fn a_reused_speculative_row_refuses_the_previous_record() {
    let catalog = mtp_seam_catalog();
    let (fresh, mut dev) = mtp_seam_lane(9, 10, 55, 4, 512);
    let plan = catalog
        .plan(std::slice::from_ref(&fresh), catalog.max_width())
        .expect("one lane plans");
    let mut old = dev.round(&plan.named.graph, &fresh.limits, &[], 0, 56);
    old.generation = 8; // the previous request
    let layout =
        ember_core::completion::RecordLayout::from_shape(&[2, 16, 24]).expect("the measured table");
    let table = mtp_seam_record_table(layout, &[(0, 0, old.clone())]);
    let records = crate::mtp_batch::WaveRecords::new(layout, &table);
    let mut lanes = [fresh.clone()];
    let commit = crate::mtp_batch::commit_lanes(
        &plan,
        &mut lanes,
        &[crate::mtp_batch::WaveLane::submitted(0, 0, old.sampled)],
        &records,
    )
    .expect("the binding itself is valid");
    assert!(
        matches!(
            &commit[0],
            crate::mtp_batch::LaneCommit::Refused(crate::mtp_batch::WaveRefusal::Round { .. })
        ),
        "the old generation is a round refusal: {:?}",
        commit[0]
    );
    assert_eq!(lanes[0].lane, fresh.lane, "the fresh lane is unchanged");
}

/// The admission terminal states the batch path consumes: `max_tokens = 1`
/// ends Length with the admission token published, an EOS admission ends
/// Stop with nothing published (the terminal id stays pending). Both match
/// the core rules `finish_lane` turns into `finish_reason`.
#[test]
fn mtp_admission_terminals_match_the_dense_rules() {
    let (short, _) = mtp_seam_lane(3, 10, 900, 1, 512);
    assert_eq!(short.lane.end, Some(ember_core::mtp::End::Length));
    assert_eq!(short.lane.text, vec![900]);
    assert_eq!(short.lane.pending, Some(900));

    let (eos, _) = mtp_seam_lane(3, 10, 248044, 8, 512);
    assert_eq!(eos.lane.end, Some(ember_core::mtp::End::Stop));
    assert!(eos.lane.text.is_empty(), "the terminal id is not content");
    assert_eq!(eos.lane.pending, Some(248044));
}

/// A bare device finish (`status == 2` with no terminal token and budget
/// left) is reported as `stop`, matching dense decode's treatment of that
/// completion row. The core leaves the mapping to serving, so this is the
/// serving decision; before it, the same lane would have reported
/// `length`.
#[test]
fn mtp_device_finish_maps_to_stop_like_the_dense_completion_status() {
    let (mut host, _) = mtp_seam_lane(3, 10, 900, 8, 512);
    host.lane.end = Some(ember_core::mtp::End::Device);
    let outcome = crate::mtp_serve::CommitOutcome {
        width: 6,
        publish: ember_core::mtp::Publish {
            published: Vec::new(),
            published_usage: Vec::new(),
            pending: host.lane.pending,
            offered: 0,
            accepted: 0,
            copy_mask: 0,
            usage: 0,
            end: Some(ember_core::mtp::End::Device),
            cause: ember_core::mtp::CommitCause::Device,
            device_emitted: 0,
        },
        snapshot_point: host.lane.snapshot_point(),
        published_tokens: host.lane.text.len(),
        round_tokens: 0,
    };
    let mut live = test_live(pair().0);
    live.streaming = false;
    live.budget = 8;
    live.out = host.lane.text.clone();
    live.mtp = Some(host);
    let mut metrics = Metrics::default();
    apply_mtp_outcome(
        &mut live,
        &outcome,
        &wire_tokenizer(),
        &mut metrics,
        0,
        "speculative1x6",
    )
    .expect("the device terminal publishes");
    assert!(
        live.stopped,
        "a bare status-2 finish with budget left is a stop, like the dense path"
    );
    assert!(live.done);
    assert_eq!(metrics.errors, 0);
    assert!(!mtp_end_is_stop(Some(ember_core::mtp::End::Length)));
    assert!(!mtp_end_is_stop(None));
    assert!(mtp_end_is_stop(Some(ember_core::mtp::End::Stop)));
}

/// A pooled lane is an ordinary MTP lane: `--kv-pool-pages` (or the
/// `--session-cache on` auto pool) and `--mtp` share one allocator, so the
/// eligibility predicate reads only the catalog and the lane's refused
/// features. The boot half is pinned by
/// `session_cache_auto_pages_compact_defaults_and_explicit_flags_win` and
/// `the_mtp_page_list_scope_shares_the_paged_boot`.
#[test]
fn an_mtp_lane_is_eligible_with_or_without_a_page_pool_lease() {
    let pool = ember_core::PagePool::new(4);
    let lease = pool.lease(2).expect("two free pages");
    assert_eq!(pool.in_use(), 2);
    assert!(
        mtp_lane_eligible_for(true, false, false, false),
        "a pooled lane speculates: its page list is the lease's"
    );
    assert!(
        !mtp_lane_eligible_for(false, false, false, false),
        "no catalog"
    );
    assert!(
        !mtp_lane_eligible_for(true, true, false, false),
        "a gone lane"
    );
    assert!(!mtp_lane_eligible_for(true, false, true, false), "logprobs");
    assert!(!mtp_lane_eligible_for(true, false, false, true), "grammar");
    drop(lease);
    assert_eq!(pool.in_use(), 0, "the lane returns its lease");
}

/// An MTP prefill launch stages its own prompt positions, compact in launch
/// order, and the hash still sees the tokens before the chunk. The dense
/// ladder does exactly that per chunk; the MTP ladder used to stage none.
#[test]
fn mtp_prefill_engram_chunks_are_the_dense_per_chunk_rows() {
    let (catalog, mut sources) = engram_staging_fixture();
    let ids: Vec<u32> = (0..7u32).map(|token| token * 5 + 1).collect();
    let window: Vec<i64> = ids.iter().map(|&token| i64::from(token)).collect();
    let whole = catalog
        .stage_launch_windows(&mut sources, &[window.as_slice()])
        .expect("the request window stages");
    let heads = catalog.tables[0].heads();
    let (_, _, weight_row, scale_row) = catalog.tables[0].encoding.geometry();
    let (weight_row, scale_row) = (weight_row as usize, scale_row as usize);
    for (start, end) in [(0usize, 3usize), (3, 7)] {
        let chunk = whole.slice_positions(&catalog, start, end);
        assert_eq!(
            chunk.tables[0].row_ids,
            whole.tables[0].row_ids[start * heads..end * heads],
            "chunk {start}..{end} row ids"
        );
        assert_eq!(
            chunk.tables[0].weights,
            whole.tables[0].weights[start * heads * weight_row..end * heads * weight_row],
            "chunk {start}..{end} weight bytes"
        );
        assert_eq!(
            chunk.tables[0].scales.len(),
            (end - start) * heads * scale_row,
        );
    }
    // A chunk hashed from a fresh sequence start loses the three-token
    // look-back, so it is not the bytes this launch reads.
    let cold = catalog
        .stage_launch_windows(&mut sources, &[window[3..].as_ref()])
        .expect("a cold chunk stages");
    assert_ne!(
        cold.tables[0].row_ids,
        whole.tables[0].row_ids[3 * heads..7 * heads],
        "the chunk hash must keep the preceding tokens"
    );
}

/// The connection default is a function of the two admission bounds, not a
/// constant: an explicit larger queue/batch raises it, and the boot warning
/// (`--max-connections` below `--max-queue + --max-batch`) cannot fire.
#[test]
fn the_connection_default_derives_from_queue_and_batch() {
    assert_eq!(
        default_max_connections(DEFAULT_MAX_QUEUE, DEFAULT_MAX_BATCH),
        128,
        "the replay-7 default: 64 + 32 + 32"
    );
    assert_eq!(default_max_connections(16, 1), 64, "the pre-flip default");
    assert_eq!(
        default_max_connections(64, 16),
        112,
        "the pre-replay-7 flip shape"
    );
    assert_eq!(default_max_connections(128, 32), 192);
    assert_eq!(default_max_connections(0, 0), 64);
    for (queue, batch) in [(1, 1), (16, 1), (64, 32), (128, 64), (256, 32)] {
        let limit = default_max_connections(queue, batch);
        assert!(
            limit > queue.saturating_add(batch),
            "a default boot must keep reader headroom at queue {queue}, batch {batch}"
        );
    }
}

#[test]
fn completion_plan_accepts_prompt_arrays_and_n() {
    let tokenizer = wire_tokenizer();
    // Prompt arrays and n > 1 are generation requests on independent lanes.
    let plan = completion_plan(
        &tokenizer,
        &serde_json::json!({"prompt": ["hello", "world"], "n": 2, "max_tokens": 4}),
    )
    .expect("two prompts times two choices");
    assert_eq!(plan.choices(), 4);
    assert!(plan.multi_choice_generation());
    assert_eq!(plan.prompts.len(), 2);
    assert_eq!(plan.prompts[0].body["prompt"], "hello");
    assert_eq!(plan.prompts[1].body["prompt"], "world");
    assert_eq!(plan.prompts[0].prompt_text, "hello");
    assert_eq!(plan.prompts[1].prompt_text, "world");
    let single = completion_plan(
        &tokenizer,
        &serde_json::json!({"prompt": ["hello"], "max_tokens": 4}),
    )
    .expect("one-element array keeps the single path");
    assert_eq!(single.choices(), 1);
    assert!(!single.multi_choice_generation());
    let n_one = completion_plan(
        &tokenizer,
        &serde_json::json!({"prompt": "hello", "n": 1, "max_tokens": 4}),
    )
    .expect("n = 1 keeps the single path");
    assert!(!n_one.multi_choice_generation());
    let token_batch = completion_plan(
        &tokenizer,
        &serde_json::json!({"prompt": [[1, 2], [3]], "n": 2, "max_tokens": 4}),
    )
    .expect("token-array prompt batch");
    assert_eq!(token_batch.choices(), 4);
    assert_eq!(
        token_batch.prompts[0].body["prompt"],
        serde_json::json!([1, 2])
    );
    assert_eq!(
        token_batch.prompts[1].body["prompt"],
        serde_json::json!([3])
    );
}

#[test]
fn forced_decode_reply_carries_the_per_step_top_k() {
    let tokenizer = wire_tokenizer();
    let plan = completion_plan(
        &tokenizer,
        &serde_json::json!({
            "prompt": "hello", "max_tokens": 2, "forced_tokens": [7]
        }),
    )
    .expect("parses");
    let step = ForcedStep {
        step: 0,
        input_token: 7,
        token: TokenLogprob {
            token: 9,
            logprob: -1.25,
            top: vec![(9, -1.25), (4, -2.5)],
        },
    };
    let reply = completion_reply_with_logprobs(
        &plan,
        "m",
        &tokenizer,
        &[1, 2],
        &[],
        &crate::contract_stage::Resume {
            prefix_len: 0,
            prefix_slot: 1,
            snapshot_slot: 2,
            generation: 1,
            page_base: 0,
        },
        false,
        1,
        &[],
        &[step],
    )
    .expect("reply builds");
    assert_eq!(reply["choices"][0]["text"], "");
    assert_eq!(reply["choices"][0]["finish_reason"], "length");
    assert_eq!(reply["usage"]["completion_tokens"], 1);
    assert_eq!(reply["ember"]["forced"]["top_k"], 2);
    assert_eq!(reply["ember"]["forced"]["steps"][0]["input_token"], 7);
    assert_eq!(reply["ember"]["forced"]["steps"][0]["token"], 9);
    assert_eq!(reply["ember"]["forced"]["steps"][0]["top"][1]["token"], 4);
}
