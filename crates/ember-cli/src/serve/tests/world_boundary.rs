//! A staged successor is a world decision, not a rank-local one.
//!
//! The host-boundary path stages round N+1 while N is on the device. Its graph
//! and length must be the ones every rank stages: the launch gate compares the
//! full graph name, so one rank that re-derives the rung from its own measured
//! table kills the world at the next launch (`wave 2 failed: launch gate
//! identity mismatch`, `david/ember#603` c33799).
//!
//! The rows here are the measured gb202 manifest's (`fixtures/gb202-
//! manifest.bin`): its captured speculative contracts bind no `PACKED_TOKEN`
//! input. The four rank states deliberately disagree on timing and on which
//! round their readback arrives, so a table that only rank 0 advances shows up
//! as a different rung here. The test drives waves 1, 2 and 3 and every rung
//! the catalogue can launch.
use super::*;
use crate::serve::mtp::StagedBoundary;

/// The measured package's contracts, load plan and catalogue.
fn measured_package() -> (
    crate::contract_stage::PackageContracts,
    ember_core::LoadPlan,
    crate::mtp_serve::SpeculativeCatalog,
) {
    let (contracts, plan) = crate::contract_spec::measured_gb202();
    (contracts, plan, mtp_seam_catalog())
}

/// The P8 arm's per-rung round p50 (`david/ember#603` c30846), microseconds:
/// index is the verification width. The absolute values do not matter, only
/// that a wider rung costs more than the drafts it adds.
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

/// Four rank states, waves 1 to 3, every live rung: the round each rank stages
/// is one graph, and every contract lookup the staged arm makes resolves.
///
/// Failing before the fix (`5c952c29`): the staged successor planned from
/// `Serving::mtp_round_costs`, which only rank 0 advances
/// (`record_serial_spec_round` is leader-gated) and which the board refreshes
/// only at the next step plan. The round after rank 0's first sample therefore
/// names `speculative1x5` while the followers still name `speculative1x6`, and
/// the real launch gate refuses the world at the next launch. Failing on
/// `4f3520a9`: `engram_tokens_for` returns the `PACKED_TOKEN` refusal for the
/// first captured speculative graph, because the successor asked the contract
/// for a capacity the live rows do not bind.
#[test]
fn a_staged_successor_is_the_same_graph_on_every_rank_at_every_rung() {
    let (contracts, load_plan, catalog) = measured_package();
    let rungs = live_rungs(&catalog);
    assert!(rungs.len() > 1, "gb202 captures the rung ladder: {rungs:?}");
    // One live sidecar lane, committed through the production round path. The
    // same state is every rank's state: the commit is world-agreed device data.
    let (base_live, _device, _plan) = mtp_advanced_live(
        53,
        900,
        512,
        &[(vec![10, 11], 2, 12), (vec![13], 1, 14), (vec![15], 1, 16)],
    );
    let sidecar = base_live
        .mtp
        .clone()
        .expect("the measured lane carries a sidecar");
    let policy = crate::mtp_serve::VerificationPolicy {
        draft_tokens: catalog.max_drafts(),
        adaptive: true,
        max_verification_tokens: 0,
        alpha: 1.0,
    };
    let probe = independent_probe(&catalog);
    let mut ranks: Vec<Serving> = (0..4).map(|rank| rank_serving(rank, &catalog)).collect();
    let mut ordinal = 0u64;
    for generation in 1..=3u64 {
        for target in rungs.iter().copied() {
            let seed = seeded_costs(target);
            for serving in &mut ranks {
                serving.generation = generation;
                serving.mtp_round_costs = seed.clone();
                serving.measured_round_costs = seed.clone();
                serving.spec_frame_probe = probe.clone();
            }
            // Four boundaries per rung. The first is the seeded calibration
            // choice; the later ones are the rounds a real world reaches after
            // rank 0 has observed one or more of its own.
            for round in 0..4usize {
                ordinal = ordinal.saturating_add(1);
                let mut chosen: Vec<String> = Vec::with_capacity(ranks.len());
                let mut lengths: Vec<Vec<Option<usize>>> = Vec::with_capacity(ranks.len());
                let mut identities = Vec::with_capacity(ranks.len());
                for (rank, serving) in ranks.iter().enumerate() {
                    let plan = catalog
                        .plan_with_costs(
                            std::slice::from_ref(&sidecar),
                            &policy,
                            &serving.serial_round_costs(),
                        )
                        .unwrap_or_else(|error| {
                            panic!(
                                "wave {generation} rung {target} round {round} rank {rank}: \
                                 {error:#}"
                            )
                        });
                    let spec = ember_core::mtp::SpecGraph::from_name(&plan.named.name)
                        .unwrap_or_else(|| panic!("{} is a captured rung", plan.named.name));
                    let rows = engram_tokens_for(&contracts, &load_plan, &plan.named.name)
                        .unwrap_or_else(|error| {
                            panic!(
                                "wave {generation} rung {target} round {round} rank {rank}: \
                                 {}: {error:#}",
                                plan.named.name
                            )
                        });
                    assert_eq!(
                        rows, spec.packed,
                        "{}: the staged arm hashes its captured packed extent",
                        plan.named.name
                    );
                    // Every other lookup the staged frame build makes.
                    assert!(
                        contracts
                            .model
                            .graphs
                            .iter()
                            .any(|row| row.name == plan.named.name),
                        "{} has a contract row",
                        plan.named.name
                    );
                    let _ = catalog.execution_rows_for(&plan.named);
                    chosen.push(plan.named.name.clone());
                    lengths.push(plan.lengths.clone());
                    identities.push(ember_cuda::LaunchIdentity::new(
                        generation,
                        ordinal,
                        &plan.named.name,
                    ));
                }
                assert!(
                    chosen.iter().all(|name| *name == chosen[0]),
                    "wave {generation} rung {target} round {round}: ranks staged different \
                     rungs {chosen:?}"
                );
                assert!(
                    lengths.iter().all(|reserved| *reserved == lengths[0]),
                    "wave {generation} rung {target} round {round}: ranks reserved different \
                     extents {:?}",
                    lengths
                );
                assert!(
                    identities.iter().all(|identity| *identity == identities[0]),
                    "wave {generation} rung {target} round {round}: launch gate identities \
                     diverge: {:?}",
                    identities
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                );
                // Deliberately different per-rank timings and readback
                // arrival orders: each rank records in a rotated order, with
                // its own round time, and one follower's sample never reaches
                // this round. Only rank 0's copy is a plan input.
                let length = lengths[0][0].expect("a live lane reserves a length");
                let offered = length.saturating_sub(1);
                for step in 0..ranks.len() {
                    let rank = (round + step) % ranks.len();
                    if rank != 0 && (round + rank).is_multiple_of(3) {
                        continue;
                    }
                    let accepted = offered.min(rank + 1);
                    ranks[rank].record_serial_spec_round(
                        &chosen[rank],
                        1,
                        1 + accepted,
                        1,
                        offered,
                        accepted,
                        RUNG_COSTS[target] + (rank as u64) * 137 + (round as u64) * 29,
                        crate::mtp_serve::RoundKind::Steady,
                    );
                }
            }
        }
    }
}

/// The leader's round travels in the plan, so a follower never plans one.
#[test]
fn the_step_plan_carries_the_leaders_speculative_round_to_every_rank() {
    let (_contracts, _load_plan, catalog) = measured_package();
    let seed = seeded_costs(3);
    let world = std::sync::Arc::new(
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
            .expect("a four-rank test world"),
    );
    let probe = independent_probe(&catalog);
    let mut reports = Vec::new();
    for rank in 0..4 {
        let mut serving = rank_serving(rank, &catalog);
        serving.contracts = crate::contract_spec::measured_gb202().0;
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
        first.round_costs.as_deref(),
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
    let (_contracts, _load_plan, catalog) = measured_package();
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
    let (_contracts, _load_plan, catalog) = measured_package();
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
    let (_contracts, _load_plan, catalog) = measured_package();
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
    let (_contracts, _load_plan, catalog) = measured_package();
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
        .expect("gb202 declares a wide speculative graph")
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
    let (_contracts, _load_plan, catalog) = measured_package();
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
    joiner.ids = vec![1].into();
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

/// A boundary whose plan names no speculative round takes the grouped path.
///
/// The staged successor is only valid under the plan that prepared it; when
/// the boundary installs a fresh plan (a joiner, a changed page set, a lane
/// that left) and that plan names no round, there is nothing the staged path
/// may launch. The gate must return the staged-path refusal so
/// `decode_spec_wave` runs the grouped serial round. Treating it as an error
/// is the post-agent-replay 502: four ranks log the same missing round, the
/// wave aborts the world, and the front stops accepting.
///
/// Fails before the fix: the gate returned `None` whenever the staged
/// successor covered the lane, without checking that the boundary used the
/// plan that prepared it or that the staged length still fits the post-commit
/// ceiling.
#[test]
fn a_boundary_with_no_plan_round_takes_the_grouped_path_instead_of_failing() {
    let (_contracts, _load_plan, catalog) = measured_package();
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

/// A steady staged boundary launches the successor it named, with no host wait
/// on the staging stream.
///
/// The staged successor is this boundary's round in two steady shapes:
///
/// * the boundary installed the plan that prepared it (`spec_prepared_step_used`,
///   the normal board reuse), and
/// * the boundary took a fresh plan that names the same planned round (a
///   changed page set, a renewed world tag, a report the prepared plan did not
///   price).
///
/// Both must take the staged round. The upload event is armed on the fixture,
/// so a fence would have a real device call to make; the wait ledger proves it
/// made none. Fails on `c4123c77`: its boundary required
/// `spec_prepared_step_used` and fenced the second shape, which is the host
/// wait (`abandon_moved_staged` → `cuEventSynchronize`) the GPU 4 run paid.
#[test]
fn a_steady_staged_boundary_takes_the_successor_without_a_staging_wait() {
    let (_contracts, _load_plan, catalog) = measured_package();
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

/// A stale successor is fenced by device order, not by a host wait.
///
/// The boundary's fresh plan names a different reserved length, so the staged
/// frame is not this round. The fence records one serving-stream wait for the
/// staging event and retains the host bytes until `event_query` proves the
/// copies consumed them; it must not call `cuEventSynchronize`. The CPU replay
/// has no session, so the recorded enqueue is the observed call: the ledger
/// says the fence used the device-order form and the host was not blocked.
///
/// Fails on `c4123c77`: the fence called `cuEventSynchronize` on the staging
/// event (the blocking call GPU 4 measured) and freed the host bytes after it.
#[test]
fn a_stale_successor_is_fenced_by_device_order_not_a_host_wait() {
    let (_contracts, _load_plan, catalog) = measured_package();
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

/// A boundary that reuses the plan prepared during the previous round still
/// names that round.
///
/// `prepare_spec_successor` takes `StepPlan::spec_round` to stage the
/// successor while the previous round is on the device; the plan it installed
/// still carries that round. The next boundary reuses the prepared plan (no
/// second board), so the round must be back in `Serving::spec_round` before
/// `decode_step_ready` reads it. Fails before the fix: the reused plan left
/// `spec_round` empty, and the masked lone-lane guard aborted the world with
/// "the world plan named no lone-lane speculative round" (WIDTH PROBE A/B,
/// david/ember#603 c39626).
#[test]
fn a_reused_prepared_plan_restores_the_round_it_staged() {
    let (_contracts, _load_plan, catalog) = measured_package();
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
    let (_contracts, _load_plan, catalog) = measured_package();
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
    let (_contracts, _load_plan, catalog) = measured_package();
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

/// A boundary that launches a joiner's prefill slice fences the lone lane's
/// staged-but-unlaunched speculative successor first (#998).
///
/// The step plan orders the ladder's non-consuming first rung and the
/// consuming rung behind it in one boundary while their priced cost fits the
/// stall (`step_plan.rs:509-530`, `launch_plan.rs:2079-2105`), and
/// `prefill_joiner_turns` launches them before the decode step that would
/// fence the successor (`JoinPending`). The join fact makes that fence a world
/// decision, so fencing it before the rungs changes no launch.
///
/// The successor holds no Engram ticket (`stage_spec_round` arms none), so
/// the joiner's deferred lookahead gather is not queued behind a mailbox job
/// for a graph that never launches.
#[test]
fn a_join_boundary_fences_the_staged_successor_before_the_prefill_turns() {
    let (_contracts, _load_plan, catalog) = measured_package();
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
    joiner.ids = vec![7; 64].into();
    joiner.streaming = false;
    // The chunk-capped dense ladder's admission slice: a non-consuming
    // `init` rung then the first consuming `prefill64` window. The plan can
    // order both inside one stall budget (`PREFILL_AHEAD_RUNGS`).
    let mut ladder = pending_prefill_ladder(0, 0);
    ladder.reports[0].graph = "init1".to_string();
    ladder.reports.push(crate::contract_stage::Report {
        graph: "prefill64".to_string(),
        bytes: 64,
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
