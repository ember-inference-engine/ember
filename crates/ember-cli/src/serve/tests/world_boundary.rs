use super::*;
use crate::serve::mtp::StagedBoundary;

const RUNG_COSTS: [u64; 9] = [0, 0, 8_620, 9_412, 9_938, 11_024, 11_537, 12_515, 13_143];

/// The package's live rungs: the batch-1 captures are the only candidates the
/// planner prices (`batch_is_padded` drops every wider batch once one plan
/// exists), and each names its width.
fn live_rungs(catalog: &crate::mtp_serve::SpeculativeCatalog) -> Vec<usize> {
    let mut widths: Vec<usize> = catalog
        .graphs()
        .iter()
        .filter(|named| named.graph.batch == 1)
        .map(|named| named.graph.width)
        .filter(|width| *width > 1)
        .collect();
    widths.sort_unstable();
    widths.dedup();
    widths
}

/// Seed the controller's cost windows for every rung wider than `target`.
///
/// The boot calibration picks the widest rung that still has fewer than
/// `WIDTH_COST_CALIBRATION_SAMPLES` samples, so this makes `target` the first
/// choice on every rank while leaving the rungs above it priced. A rank that
/// then plans alone from its own table moves off `target`; a rank that reads
/// the world table cannot.
fn seeded_costs(target: usize) -> crate::mtp_serve::RoundCosts {
    let mut costs = crate::mtp_serve::RoundCosts::new().with_ttl(Duration::MAX);
    let now = std::time::Instant::now();
    for width in (target + 1)
        ..=live_rungs(&mtp_seam_catalog())
            .into_iter()
            .max()
            .unwrap_or(target)
    {
        let graph = format!("speculative1x{width}");
        let cost = RUNG_COSTS.get(width).copied().unwrap_or(0);
        for _ in 0..crate::mtp_width::WIDTH_COST_CALIBRATION_SAMPLES {
            costs.observe_committed_at(
                now,
                &graph,
                cost,
                1 + width - 1,
                width - 1,
                width - 1,
                crate::mtp_serve::RoundKind::Steady,
                1,
            );
        }
    }
    costs
}

/// A serving rank with the measured catalogue and no device session.
fn rank_serving(rank: usize, catalog: &crate::mtp_serve::SpeculativeCatalog) -> Serving {
    let mut serving = replay_serving(false, &[], false);
    serving.rank = rank;
    serving.world = true;
    serving.mtp = true;
    serving.mtp_catalog = Some(catalog.clone());
    serving.mtp_policy = crate::mtp_serve::VerificationPolicy {
        draft_tokens: catalog.max_drafts(),
        adaptive: true,
        max_verification_tokens: 0,
        alpha: 1.0,
    };
    serving
}

/// The boot probe's verdict is world-wide: it builds host frames only.
fn independent_probe(
    catalog: &crate::mtp_serve::SpeculativeCatalog,
) -> std::collections::BTreeMap<String, Option<crate::contract_spec::SpecFrameOutcome>> {
    catalog
        .graphs()
        .iter()
        .map(|named| {
            (
                named.name.clone(),
                Some(crate::contract_spec::SpecFrameOutcome::Independent),
            )
        })
        .collect()
}

/// The leader's round travels in the plan, so a follower never plans one.
#[test]
fn the_step_plan_carries_the_leaders_speculative_round_to_every_rank() {
    let catalog = mtp_seam_catalog();
    let seed = seeded_costs(3);
    let world = std::sync::Arc::new(
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
            .expect("a four-rank test world"),
    );
    let probe = independent_probe(&catalog);
    let mut reports = Vec::new();
    for rank in 0..4 {
        let mut serving = rank_serving(rank, &catalog);
        set_dense_test_widths(&mut serving);
        serving.test_world = Some(std::sync::Arc::clone(&world));
        serving.generation = 1;
        serving.mtp_round_costs = seed.clone();
        serving.measured_round_costs = seed.clone();
        serving.spec_frame_probe = probe.clone();
        let (live, _device, _plan) = mtp_advanced_live(
            53,
            900,
            512,
            &[(vec![10, 11], 2, 12), (vec![13], 1, 14), (vec![15], 1, 16)],
        );
        reports.push(serving.plan_report(
            std::slice::from_ref(&live),
            &[],
            0,
            false,
            &std::collections::BTreeSet::new(),
        ));
    }
    assert!(
        reports[0].spec_round.is_some(),
        "the leader decides the staged round in its report"
    );
    assert!(
        reports[1..]
            .iter()
            .all(|report| report.spec_round.is_none()),
        "a follower's report never names a round"
    );
    let handles: Vec<_> = reports
        .into_iter()
        .enumerate()
        .map(|(rank, report)| {
            let world = std::sync::Arc::clone(&world);
            std::thread::spawn(move || world.plan_step(rank, 1, report))
        })
        .collect();
    let plans: Vec<std::sync::Arc<crate::launch_plan::StepPlan>> = handles
        .into_iter()
        .map(|handle| handle.join().expect("a rank reports").expect("the plan"))
        .collect();
    let first = &plans[0];
    for (rank, plan) in plans.iter().enumerate() {
        assert_eq!(
            **plan, **first,
            "rank {rank} installed a different step plan"
        );
    }
    let round = first
        .spec_round
        .as_ref()
        .expect("the world plan names the staged round");
    assert_eq!(
        round.named.name, "speculative1x3",
        "the seeded calibration picks the widest unpriced rung"
    );
    assert_eq!(
        first.round_costs.as_ref(),
        Some(&seed),
        "the plan installs the leader's live table as the world table"
    );
}

/// A lone lane's round is carried even when the staged path cannot pre-stage
/// it.
///
/// `spec_report_round` used to return `None` for a frame the boot probe found
/// outcome-dependent, for a lane pinned to width one, and for a lane whose
/// widest rung does not fit the remaining budget. Those are staged-path facts,
/// not "no round": the grouped serial path still launches a legal round, and
/// with no carried decision every rank planned it from its own sidecar rings
/// and population prior. Four ranks with different priors then entered the
/// same gate ordinal with different graph names.
///
/// Fails before the fix: the leader's `StepReport.spec_round` is `None` when
/// the probe map is empty (the default boot has no outcome-independent frame),
/// while `decode_spec_wave` falls through to `run_wave_with_costs` on every
/// rank.
#[test]
fn a_lone_lane_round_is_carried_when_the_frame_cannot_pre_stage_it() {
    let catalog = mtp_seam_catalog();
    let mut reports = Vec::new();
    for rank in 0..4 {
        let mut serving = rank_serving(rank, &catalog);
        serving.mtp_costs.cohort_mask_limit = crate::mtp_cohort::DEFAULT_COHORT_MASK_LIMIT;
        serving.mtp_round_costs = seeded_costs(3);
        serving.measured_round_costs = seeded_costs(3);
        // No graph has an outcome-independent frame, so the pipeline must
        // refuse and the grouped path must execute the plan's round.
        serving.spec_frame_probe.clear();
        // A rank-local population prior: if this rank priced its own round it
        // could name a different rung. The carried round must not read it.
        serving.mtp_forecast_prior = vec![0.1 + 0.2 * rank as f32; 7];
        serving.mtp_forecast_observed = true;
        let (live, _device, _plan) = mtp_advanced_live(53, 900, 512, &[(vec![10, 11], 2, 12)]);
        let report = serving.plan_report(
            std::slice::from_ref(&live),
            &[],
            0,
            false,
            &std::collections::BTreeSet::new(),
        );
        if rank == 0 {
            assert!(
                report.spec_round.is_some(),
                "the leader's boundary names the lone lane's round"
            );
        } else {
            assert!(
                report.spec_round.is_none(),
                "a follower's report never names a round"
            );
        }
        assert!(
            report.wide.is_some(),
            "rank {rank} publishes the lone lane's ordered facts"
        );
        reports.push(report);
    }
    let plan = crate::launch_plan::plan_step(&reports);
    assert_eq!(plan.failure, None);
    assert!(plan.masked_decode, "the boot runs the cohort mask");
    let round = plan
        .spec_round
        .as_ref()
        .expect("the world plan carries the lone lane's round");
    assert_eq!(round.lengths.len(), 1);
    assert_eq!(round.submitted, vec![0]);
    assert!(
        round.lengths[0].is_some_and(|length| length > 0),
        "the carried round stages one lane"
    );
}

/// A lane pinned to width one still has a legal round, and the plan carries
/// it. The pin is a staged-path reason, not "no decision".
#[test]
fn a_pinned_lone_lane_carries_its_width_one_round() {
    let catalog = mtp_seam_catalog();
    let mut serving = rank_serving(0, &catalog);
    serving.mtp_costs.cohort_mask_limit = crate::mtp_cohort::DEFAULT_COHORT_MASK_LIMIT;
    serving.mtp_round_costs = seeded_costs(3);
    serving.measured_round_costs = seeded_costs(3);
    let (mut live, _device, _plan) = mtp_advanced_live(53, 900, 512, &[(vec![10, 11], 2, 12)]);
    live.mtp
        .as_mut()
        .expect("the lane carries a sidecar")
        .force_width_one = true;
    let report = serving.plan_report(
        std::slice::from_ref(&live),
        &[],
        0,
        false,
        &std::collections::BTreeSet::new(),
    );
    let round = report
        .spec_round
        .expect("a pinned lone lane still gets a round");
    assert_eq!(
        round.named.graph.width, 1,
        "the pinned round is a width-one graph"
    );
    assert_eq!(round.lengths, vec![Some(1)]);
}

/// A masked lone lane with no carried round fails the step instead of pricing
/// its own substitute.
///
/// `spec_report_round` now carries every legal round, so `None` on a masked
/// boundary means the leader had no legal round. A follower that planned one
/// anyway would launch a graph the world did not name; the step must fail
/// typed before any staging.
#[test]
fn a_masked_lone_lane_without_a_carried_round_fails_closed() {
    let catalog = mtp_seam_catalog();
    let mut serving = rank_serving(0, &catalog);
    serving.mtp_costs.cohort_mask_limit = crate::mtp_cohort::DEFAULT_COHORT_MASK_LIMIT;
    serving.current_plan = Some(std::sync::Arc::new(crate::launch_plan::StepPlan {
        masked_decode: true,
        ..crate::launch_plan::StepPlan::default()
    }));
    serving.spec_round = None;
    let (live, _device, _plan) = mtp_advanced_live(53, 900, 512, &[(vec![10, 11], 2, 12)]);
    let mut wave = vec![live];
    let error = match serving.decode_step_ready(&mut wave, 0) {
        Ok(_) => panic!("a masked lone lane has no rank-local round"),
        Err(error) => error,
    };
    assert!(
        error.to_string().contains("no lone-lane speculative round"),
        "{error}"
    );
}

/// A boundary that grows the lane's page table after a successor was staged
/// fences that successor instead of launching its short page row.
///
/// The staged frame carries the page-table bytes built from `lane.pages` at
/// stage time. The next boundary's growth appends ids; the frame cannot be
/// patched then, so the launch gate must fence it and let the grouped path
/// stage the round from the new table.
#[test]
fn a_grown_page_table_fences_the_staged_speculative_successor() {
    let catalog = mtp_seam_catalog();
    let mut serving = rank_serving(0, &catalog);
    serving.spec_frame_probe = independent_probe(&catalog);
    let (mut lane, _device, _plan) = mtp_advanced_live(53, 900, 512, &[(vec![10, 11], 2, 12)]);
    lane.slot = 0;
    let staged = staged_successor_for(&lane, &catalog);
    let staged_pages = lane.pages.len();
    serving.spec_staged = Some(staged);
    serving.spec_prepared_step_used = true;
    serving.spec_round = None;
    assert_eq!(
        serving.staged_boundary(&lane),
        StagedBoundary::Launch,
        "the successor was staged from the lane's current page row"
    );
    lane.pages.push(1);
    assert_eq!(
        serving.staged_boundary(&lane),
        StagedBoundary::Fence,
        "a page row grown after staging retires the frame (staged {staged_pages}, now {})",
        lane.pages.len()
    );
    assert!(
        serving
            .take_staged_boundary(&lane)
            .expect("the page fence is device-ordered")
            .is_none(),
        "the grown page row retires the frame, not launches it"
    );
    assert_eq!(
        serving.spec_queue.staged_fence,
        Some(QueueRefusal::PooledPage),
        "the grown row is named as page funding, not a plan change"
    );
}

/// The successor a round staged for its lane, with the exact slot and request
/// generation the production stager records.
pub(super) fn staged_successor_for(
    lane: &Live,
    catalog: &crate::mtp_serve::SpeculativeCatalog,
) -> StagedSpecRound {
    let named = catalog
        .graphs()
        .iter()
        .find(|named| named.graph.width > 1)
        .expect("test package declares a wide speculative graph")
        .clone();
    let width = named.graph.width;
    let sidecar = lane
        .mtp
        .as_ref()
        .expect("the staged lane carries a sidecar");
    StagedSpecRound {
        plan: crate::mtp_serve::RoundPlan {
            named: named.clone(),
            lengths: vec![Some(width)],
            submitted: vec![0],
            total_rows: width,
            width_reason: None,
            probe: false,
            ledger_decision: None,
        },
        graph: named.name.clone(),
        sequence: 3,
        frame: 0,
        lengths: vec![Some(width)],
        slots: vec![usize::try_from(lane.slot).expect("the lane has a physical slot")],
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

/// A dense step fences the speculative successor the previous round staged.
///
/// A lane that admits alone may speculate, then meet a dense joiner; the wave
/// then runs dense and `demote_dense_wave` drops its sidecar. The successor
/// staged during its last speculative round was never launched, and its H2D
/// copies write the same input planes a dense launch reads (`query_lengths`,
/// the state and page rows, `sample_enabled`, the completion `frame_index`).
/// The dense step must wait that staging stream out and drop the frame before
/// it launches, and the prepared speculative plan must not survive the
/// demotion.
///
/// Fails before the fix: `decode_dense_wave_inner` demoted the lane and
/// launched with `spec_staged` still armed (the field is only released on
/// `Drop` or the grouped speculative path), so the successor's copies could
/// land over the dense step's staged planes. The dense step is the C1
/// `widths 1-1` pass that lost token `15876` on a fresh boot.
#[test]
fn a_dense_step_fences_the_speculative_successor_the_previous_round_staged() {
    let catalog = mtp_seam_catalog();
    let mut serving = rank_serving(0, &catalog);
    // The replay has no device; removing the dense graphs makes the step
    // refuse at graph selection, after the arm decision and the fence.
    serving
        .contracts
        .model
        .graphs
        .retain(|graph| !graph.name.starts_with("decode"));
    let (mut spec, _device, _plan) =
        mtp_advanced_live(8, 7, 20, &[(vec![10, 11], 2, 12), (vec![13], 1, 14)]);
    spec.slot = 0;
    serving.spec_staged = Some(staged_successor_for(&spec, &catalog));
    serving.spec_round = Some(
        serving
            .spec_staged
            .as_ref()
            .expect("the test arms a successor")
            .plan
            .clone(),
    );
    let mut joiner = test_live(pair().0);
    joiner.slot = 1;
    joiner.ids = vec![1];
    joiner.budget = 1;
    joiner.pending = 0;
    joiner.streaming = false;
    let mut wave = vec![spec, joiner];
    assert!(!wave_runs_spec(&wave), "the joiner runs the wave dense");

    assert!(
        serving.decode_dense_wave(&mut wave, 0, true).is_err(),
        "the replay has no dense graph to launch"
    );
    assert!(
        serving.spec_staged.is_none(),
        "the unlaunched successor must be fenced before the dense launch"
    );
    assert!(
        serving.spec_round.is_none(),
        "the speculative plan must not survive the demotion"
    );
    assert_eq!(
        serving.spec_boundary_waits.staging_event_syncs, 0,
        "the dense fence must not block the host on the staging stream"
    );
}

#[test]
fn a_boundary_with_no_plan_round_takes_the_grouped_path_instead_of_failing() {
    let catalog = mtp_seam_catalog();
    let mut serving = rank_serving(0, &catalog);
    serving.spec_frame_probe = independent_probe(&catalog);
    let (mut lane, _device, _plan) = mtp_advanced_live(
        53,
        900,
        512,
        &[(vec![10, 11], 2, 12), (vec![13], 1, 14), (vec![15], 1, 16)],
    );
    lane.slot = 0;
    serving.spec_staged = Some(staged_successor_for(&lane, &catalog));
    // The boundary took a fresh plan (`submit_step_plan` dropped the
    // projection) and that plan named no speculative round.
    serving.spec_prepared_step_used = false;
    serving.spec_round = None;
    assert_eq!(
        serving.spec_pipeline_round_refusal(&lane),
        Some(QueueRefusal::NoPlanRound),
        "a plan without a carried round must not enter the staged path"
    );
}

#[test]
fn a_steady_staged_boundary_takes_the_successor_without_a_staging_wait() {
    let catalog = mtp_seam_catalog();
    let mut serving = rank_serving(0, &catalog);
    serving.spec_frame_probe = independent_probe(&catalog);
    let (mut lane, _device, _plan) = mtp_advanced_live(
        53,
        900,
        512,
        &[(vec![10, 11], 2, 12), (vec![13], 1, 14), (vec![15], 1, 16)],
    );
    lane.slot = 0;

    // Shape 1: the boundary used the plan that prepared the successor.
    let mut first = staged_successor_for(&lane, &catalog);
    first.upload_event = Some(7);
    serving.spec_staged = Some(first);
    serving.spec_prepared_step_used = true;
    serving.spec_round = None;
    assert_eq!(
        serving.staged_boundary(&lane),
        StagedBoundary::Launch,
        "the prepared plan's successor is the boundary's round"
    );
    assert!(
        serving
            .take_staged_boundary(&lane)
            .expect("a steady boundary fences nothing")
            .is_some(),
        "the staged successor is launched, not abandoned"
    );

    // Shape 2: the boundary took a fresh plan that names the same round.
    let mut second = staged_successor_for(&lane, &catalog);
    second.upload_event = Some(7);
    serving.spec_round = Some(second.plan.clone());
    serving.spec_staged = Some(second);
    serving.spec_prepared_step_used = false;
    assert_eq!(
        serving.staged_boundary(&lane),
        StagedBoundary::Launch,
        "a fresh plan naming the staged round keeps the staged path"
    );
    assert!(
        serving
            .take_staged_boundary(&lane)
            .expect("a matching fresh plan fences nothing")
            .is_some(),
        "the successor is launched under the fresh plan"
    );

    assert_eq!(
        serving.spec_boundary_waits.staging_event_syncs, 0,
        "no steady boundary may block the host on the staging stream"
    );
    assert_eq!(
        serving.spec_boundary_waits.staging_stream_waits, 0,
        "a launched successor needs no fence"
    );
    assert!(
        serving.spec_fenced.is_empty(),
        "a launched successor leaves no host bytes behind"
    );
}

#[test]
fn a_stale_successor_is_fenced_by_device_order_not_a_host_wait() {
    let catalog = mtp_seam_catalog();
    let mut serving = rank_serving(0, &catalog);
    serving.spec_frame_probe = independent_probe(&catalog);
    let (mut lane, _device, _plan) = mtp_advanced_live(
        53,
        900,
        512,
        &[(vec![10, 11], 2, 12), (vec![13], 1, 14), (vec![15], 1, 16)],
    );
    lane.slot = 0;
    let mut staged = staged_successor_for(&lane, &catalog);
    staged.upload_event = Some(11);
    let mut other_round = staged.plan.clone();
    other_round.lengths = vec![Some(1)];
    serving.spec_staged = Some(staged);
    serving.spec_prepared_step_used = false;
    serving.spec_round = Some(other_round);

    assert_eq!(
        serving.staged_boundary(&lane),
        StagedBoundary::Fence,
        "a different reserved round is not the staged frame"
    );
    assert!(
        serving
            .take_staged_boundary(&lane)
            .expect("the CPU replay records the fence")
            .is_none(),
        "a stale successor is fenced, not launched"
    );
    assert_eq!(
        serving.spec_queue.staged_fence,
        Some(QueueRefusal::PlanChanged),
        "a different planned round is a plan change, not page funding"
    );
    assert_eq!(
        serving.spec_boundary_waits.staging_stream_waits, 1,
        "the fence is one serving-stream wait for the staging event"
    );
    assert_eq!(
        serving.spec_boundary_waits.staging_event_syncs, 0,
        "the fence must not block the host on the staging event"
    );
    assert_eq!(
        serving.spec_fenced.len(),
        1,
        "the host bytes are retained until the event proves the copies consumed"
    );
}

#[test]
fn a_reused_prepared_plan_restores_the_round_it_staged() {
    let catalog = mtp_seam_catalog();
    let mut serving = rank_serving(0, &catalog);
    serving.spec_frame_probe = independent_probe(&catalog);
    let (mut lane, _device, _plan) = mtp_advanced_live(53, 900, 512, &[(vec![10, 11], 2, 12)]);
    lane.slot = 0;
    let staged = staged_successor_for(&lane, &catalog);
    let round = staged.plan.clone();
    let step = 7u64;
    let plan = std::sync::Arc::new(crate::launch_plan::StepPlan {
        step,
        masked_decode: true,
        spec_round: Some(round.clone()),
        ..crate::launch_plan::StepPlan::default()
    });
    serving.current_plan = Some(std::sync::Arc::clone(&plan));
    serving.prepared_step_plan = Some(crate::serve::step_plan::PreparedStepPlan {
        plan: std::sync::Arc::clone(&plan),
        step,
        generation: serving.generation,
        slots: vec![lane.slot],
        pool_exhausted: std::collections::BTreeSet::new(),
        window: None,
    });
    // The stager took the round when it prepared the frame.
    serving.spec_round = None;
    serving.spec_staged = Some(staged);

    let reused = serving
        .submit_step_plan(
            std::slice::from_ref(&lane),
            &[],
            step,
            false,
            &std::collections::BTreeSet::new(),
        )
        .expect("the prepared plan is usable");
    assert!(
        reused.spec_round.is_some(),
        "the reused plan still names the round it staged"
    );
    assert_eq!(
        serving.spec_round.as_ref(),
        Some(&round),
        "the boundary sees the carried round, not the empty staging slot"
    );
    assert!(
        wave_runs_spec(std::slice::from_ref(&lane)),
        "the masked lone-lane guard reads this boundary's carried round"
    );
}

/// The production wave validator accepts `round` for `lane`.
///
/// The sentinel launch stops the wave after `validate_plan`; a `WaveRefusal`
/// means the round would have failed before a launch, which is the failure
/// this regression is about.
fn assert_wave_accepts_round(lane: &Live, round: &crate::mtp_serve::RoundPlan) {
    let mut sidecars = vec![lane.mtp.clone().expect("the lane carries a sidecar")];
    let slots = vec![usize::try_from(lane.slot).expect("the lane has a physical slot")];
    let error =
        crate::mtp_batch::run_wave_with_plan(&mut sidecars, &slots, round, |_plan, _lanes| {
            anyhow::bail!("wave validation passed")
        })
        .expect_err("the sentinel launch stops the wave");
    assert!(
        error.to_string().contains("wave validation passed"),
        "the round is refused before launch: {error:#}"
    );
}

/// A successor the commit has outgrown is not reused as the boundary's round.
///
/// The prepared plan prices its round before the previous round commits, so
/// the post-commit lane can be shorter than the staged length. The boundary
/// then takes a fresh board instead of launching the stale round.
#[test]
fn a_staged_successor_that_no_longer_fits_is_not_reused() {
    let catalog = mtp_seam_catalog();
    let mut serving = rank_serving(0, &catalog);
    serving.mtp_round_costs = seeded_costs(3);
    serving.measured_round_costs = seeded_costs(3);
    let (mut lane, _device, _plan) = mtp_advanced_live(53, 900, 512, &[(vec![10, 11], 2, 12)]);
    lane.slot = 0;
    let staged = staged_successor_for(&lane, &catalog);
    let step = 7u64;
    let prepared = std::sync::Arc::new(crate::launch_plan::StepPlan {
        step,
        masked_decode: true,
        spec_round: Some(staged.plan.clone()),
        ..crate::launch_plan::StepPlan::default()
    });
    serving.prepared_step_plan = Some(crate::serve::step_plan::PreparedStepPlan {
        plan: std::sync::Arc::clone(&prepared),
        step,
        generation: serving.generation,
        slots: vec![lane.slot],
        pool_exhausted: std::collections::BTreeSet::new(),
        window: None,
    });
    serving.spec_staged = Some(staged);
    serving.spec_round = None;
    let sidecar = lane.mtp.as_mut().expect("the fixture installs a sidecar");
    sidecar.limits.max_new_tokens = sidecar.lane.generated + 1;

    let fresh = serving
        .submit_step_plan(
            std::slice::from_ref(&lane),
            &[],
            step,
            false,
            &std::collections::BTreeSet::new(),
        )
        .expect("the fresh board plans the post-commit lane");
    assert!(
        !serving.spec_prepared_step_used,
        "a staged length above the post-commit ceiling is not reusable"
    );
    let carried = serving
        .spec_round
        .as_ref()
        .expect("the fresh board carries a legal round");
    assert_ne!(
        fresh.spec_round.as_ref(),
        prepared.spec_round.as_ref(),
        "the stale round is gone"
    );
    assert_eq!(
        carried.lengths.first().copied().flatten(),
        Some(1),
        "the fresh board reserves the lane's one remaining input"
    );
    assert_wave_accepts_round(&lane, carried);
}

/// A prepared round with no staged frame is still validated against the lane.
///
/// `prepare_spec_successor` can install a board decision and then decline to
/// stage a frame for that graph. The prepared plan survives with its round but
/// `spec_staged` is `None`; a missing frame is not a pass. The boundary must
/// drop that projection and let a fresh board price the post-commit lane,
/// or the grouped path refuses the stale length at launch and fails the wave.
#[test]
fn a_prepared_round_without_a_staged_frame_is_validated_against_the_lane() {
    let catalog = mtp_seam_catalog();
    let mut serving = rank_serving(0, &catalog);
    serving.mtp_round_costs = seeded_costs(3);
    serving.measured_round_costs = seeded_costs(3);
    let (mut lane, _device, _plan) = mtp_advanced_live(53, 900, 512, &[(vec![10, 11], 2, 12)]);
    lane.slot = 0;
    let stale = staged_successor_for(&lane, &catalog).plan;
    assert!(
        stale.lengths[0].is_some_and(|length| length > 1),
        "the fixture prices a multi-input round"
    );
    let step = 7u64;
    let prepared = std::sync::Arc::new(crate::launch_plan::StepPlan {
        step,
        masked_decode: true,
        spec_round: Some(stale.clone()),
        ..crate::launch_plan::StepPlan::default()
    });
    serving.current_plan = Some(std::sync::Arc::clone(&prepared));
    serving.prepared_step_plan = Some(crate::serve::step_plan::PreparedStepPlan {
        plan: std::sync::Arc::clone(&prepared),
        step,
        generation: serving.generation,
        slots: vec![lane.slot],
        pool_exhausted: std::collections::BTreeSet::new(),
        window: None,
    });
    // The stager took the round to prepare the frame and then declined it.
    serving.spec_round = None;
    serving.spec_staged = None;
    // The predecessor committed one more token: one input still fits.
    let sidecar = lane.mtp.as_mut().expect("the fixture installs a sidecar");
    sidecar.limits.max_new_tokens = sidecar.lane.generated + 1;

    let fresh = serving
        .submit_step_plan(
            std::slice::from_ref(&lane),
            &[],
            step,
            false,
            &std::collections::BTreeSet::new(),
        )
        .expect("the fresh board plans the post-commit lane");
    assert!(
        !serving.spec_prepared_step_used,
        "a prepared round with no frame must not bypass the post-commit ceiling"
    );
    let carried = serving
        .spec_round
        .as_ref()
        .expect("the fresh board carries a legal round");
    assert_ne!(fresh.spec_round.as_ref(), Some(&stale));
    assert_eq!(
        carried.lengths.first().copied().flatten(),
        Some(1),
        "the fresh board reserves the lane's one remaining input"
    );
    // The masked lone-lane guard in `decode_step_ready` sees this round.
    assert!(
        !(serving
            .current_plan
            .as_ref()
            .is_some_and(|plan| plan.masked_decode)
            && serving.spec_round.is_none()),
        "the fresh round prevents the masked guard from aborting"
    );
    assert_wave_accepts_round(&lane, carried);
}

#[test]
fn a_join_boundary_fences_the_staged_successor_before_the_prefill_turns() {
    let catalog = mtp_seam_catalog();
    let mut serving = rank_serving(0, &catalog);
    let (mut spec, _device, _plan) = mtp_advanced_live(53, 900, 512, &[(vec![10, 11], 2, 12)]);
    spec.slot = 0;
    serving.spec_staged = Some(staged_successor_for(&spec, &catalog));
    // The world admitted a join at this boundary: the decode stage would
    // refuse the speculative pipeline and fence the successor.
    serving.world_join_pending = true;
    // The refusal is checked before the staged boundary, so this boundary can
    // never launch the successor; fencing it here is the same disposition the
    // decode step takes later.
    crate::serve::sim4::set_replay_votes_pipeline(true);
    assert_eq!(
        serving.spec_pipeline_refusal(std::slice::from_ref(&spec)),
        Some(QueueRefusal::JoinPending)
    );
    crate::serve::sim4::set_replay_votes_pipeline(false);

    let mut joiner = test_live(pair().0);
    joiner.slot = 1;
    joiner.ids = vec![7; 64];
    joiner.streaming = false;
    // The chunk-capped dense ladder's admission slice: a non-consuming
    // `init` rung then the first consuming `prefill64` window. The plan can
    // order both inside one stall budget (`PREFILL_AHEAD_RUNGS`).
    let mut ladder = pending_prefill_ladder(0, 0);
    ladder.reports[0].graph = "init1".to_string();
    ladder.reports.push(crate::contract_stage::Report {
        graph: "prefill64".to_string(),
        skipped: Vec::new(),
        sample: false,
        pending_input: false,
        prompt_start: 0,
        prompt_end: 64,
        frame: 0,
        sequence: 2,
        boundary: None,
    });
    ladder.whole_ladder = false;
    joiner.prefill = Some(Box::new(ladder));
    let mut joining = vec![joiner];
    let mut lives = vec![spec];
    let slice = super::join::work_plan(
        vec![
            super::join::planned_turn(1, 0, 0),
            super::join::planned_turn(1, 0, 64),
        ],
        Vec::new(),
        false,
    );
    let mut first_error = None;
    serving
        .prefill_joiner_turns(&mut joining, &mut lives, &slice, &mut first_error)
        .expect("the planned slice launches");
    assert!(first_error.is_none(), "{first_error:#?}");
    assert_eq!(serving.prefill_turns, vec![1, 1], "both rungs launched");
    assert!(
        serving.spec_staged.is_none(),
        "the unlaunched successor is fenced before the joiner's rungs"
    );
}
