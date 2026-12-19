//! The cohort-mask boundary that does not pack (david/ember#603 COHORT MASK 3).
//!
//! helios never runs a decode lane as `Decode` while MTP is on
//! (`policy.rs:280-289`): a boundary that does not verify drafts runs
//! `speculative{B}x1`, which still absorbs the MTP feedback, so the next
//! boundary can pack again. The rows here are the real gb202 manifest's
//! (`fixtures/gb202-manifest.bin`).
use super::*;
use crate::mtp_cohort::DEFAULT_COHORT_MASK_LIMIT;
use crate::mtp_serve::{RoundKind, ServingLane, VerificationPolicy, ROUND_COST_MIN_SAMPLES};
use crate::serve::mtp::{CohortKind, CohortStep};

mod capped;
mod fleet_cost;
mod ledger;
mod replay_ledger;
mod wide_successor;
mod world_width;

/// A newly joined eighth lane takes the fallback board, not the already-voted
/// steady #841 route. Identical forecasts and differently aged B2/P9 samples
/// must not produce different launch identities on this boundary.
#[test]
fn ml9_post_join_skewed_ranks_choose_one_exact_graph_and_mask() {
    use std::time::{Duration, Instant};

    let small = "packed-speculative2x8-drafts7-tokens9";
    let big = "packed-speculative4x8-drafts7-tokens32";
    let x1 = "speculative8x1";
    let fixture = || {
        let mut catalog = mtp_seam_catalog();
        let template = catalog.graphs[0].clone();
        catalog.graphs = [small, big, x1]
            .into_iter()
            .map(|name| crate::mtp_serve::NamedSpecGraph {
                name: name.into(),
                graph: ember_core::mtp::SpecGraph::from_name(name).unwrap(),
                device_prefix: name != x1,
                ..template.clone()
            })
            .collect();
        let mut serving = replay_serving(false, &[], false);
        serving.mtp = true;
        serving.mtp_costs.cohort_mask_limit = usize::MAX;
        serving.mtp_policy = VerificationPolicy {
            adaptive: true,
            alpha: 0.6,
            ..mtp_seam_policy(&catalog)
        };
        serving.mtp_catalog = Some(catalog);
        let slots = [7, 5, 2, 4, 0, 1, 3, 6];
        let expected = [3.84, 3.77, 4.27, 3.25, 3.02, 4.36, 3.25, 4.44];
        let live: Vec<_> = slots
            .iter()
            .zip(expected)
            .map(|(&slot, expected)| {
                let (mut lane, _, _) = mtp_advanced_live(41, 7, 512, &[]);
                lane.slot = slot;
                let probability = (expected - 1.0) / 7.0;
                let sidecar = lane.mtp.as_mut().unwrap();
                sidecar.forecast =
                    crate::mtp_serve::AcceptanceProfile::from_prior_at(&[probability; 7], 1);
                sidecar.observe_confidence(&[probability, 1., 1., 1., 1., 1., 1.], 8, 1);
                lane
            })
            .collect();
        (serving, live, slots)
    };
    let world =
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
            .unwrap();
    std::thread::scope(|scope| {
        for rank in 0..4 {
            let world = &world;
            scope.spawn(move || {
                let (mut s, mut live, slots) = fixture();
                s.rank = rank;
                s.generation = 47;
                s.world = true;
                s.test_world = Some(std::sync::Arc::clone(world));
                let boundary = s
                    .submit_step_plan(&live[..7], &live[7..], 247, false, &Default::default())
                    .unwrap();
                assert!(boundary.fallback_round && s.wide_round.is_none());

                let now = Instant::now();
                let mut costs = crate::mtp_serve::RoundCosts::new().freeze_at(now);
                for (graph, age, us) in [
                    (small, if rank == 2 { 31 } else { 1 }, 18_000),
                    (big, 0, 29_665),
                    (x1, 0, 12_591),
                ] {
                    for _ in 0..ROUND_COST_MIN_SAMPLES {
                        costs.observe_at(
                            now - Duration::from_secs(age),
                            graph,
                            us,
                            8,
                            RoundKind::Steady,
                        );
                    }
                }
                s.mtp_round_costs = costs.clone();
                s.measured_round_costs = costs;
                assert_eq!(
                    s.cohort_step(&live),
                    if rank == 2 {
                        CohortStep::Packed
                    } else {
                        CohortStep::WidthOne
                    }
                );
                s.submit_fallback_plan(&live, 247).unwrap();
                let carried = s.wide_round.take().expect("installed eight-lane decision");
                assert!(carried.matches(&live));
                assert_eq!(carried.groups.len(), 1);
                let group = &carried.groups[0];
                let spec = group.spec.as_ref().unwrap();
                let submitted: Vec<_> = spec
                    .submitted
                    .iter()
                    .map(|&i| live[group.lanes[i]].slot)
                    .collect();
                assert_eq!(submitted, slots);
                assert_eq!(spec.named.name, x1);
                assert_eq!(spec.lengths, vec![Some(1); 8]);
                let identity = ember_cuda::LaunchIdentity::new(47, 3252, &spec.named.name);
                let shape = ember_cuda::BatchFingerprint::new_with_slots(
                    submitted.len(),
                    &[submitted.len()],
                    &submitted,
                );
                world.gate().wait(rank, identity, shape).unwrap();

                // Repeat the join through decode_step_ready. A negative slot
                // stops the real speculative executor before any CUDA access.
                // Skipping the fallback board leaves no wide plan to dispatch.
                live[7].slot = -1;
                let join = s
                    .submit_step_plan(&live[..7], &live[7..], 248, false, &Default::default())
                    .unwrap();
                assert!(join.fallback_round && join.wide_round.is_none());
                let error = s.decode_step_ready(&mut live, 248).err().unwrap();
                assert_eq!(error.to_string(), "speculative lane has negative slot -1");
                let voted = s
                    .current_plan
                    .as_ref()
                    .unwrap()
                    .wide_round
                    .as_ref()
                    .unwrap();
                assert_eq!(voted.groups[0].spec.as_ref().unwrap().named.name, x1);
            });
        }
    });
    assert!(!world.gate().is_aborted());
}

/// Below eight lanes the carried decision is the original full-live
/// `RoundPlan`, including `None` lengths outside the reference's partial
/// packed mask. The executor passes every live lane to `decode_spec_group`, so
/// the idle rows keep the historical sidecar/`skipped` accounting.
#[test]
fn a_sub_eight_legacy_round_carries_its_partial_mask_to_the_world() {
    let small = "packed-speculative2x8-drafts7-tokens9";
    let x1 = "speculative8x1";
    let mut catalog = mtp_seam_catalog();
    let template = catalog.graphs[0].clone();
    catalog.graphs = [small, x1]
        .into_iter()
        .map(|name| crate::mtp_serve::NamedSpecGraph {
            name: name.into(),
            graph: ember_core::mtp::SpecGraph::from_name(name).unwrap(),
            device_prefix: name != x1,
            ..template.clone()
        })
        .collect();
    let mut serving = replay_serving(false, &[], false);
    serving.mtp = true;
    serving.mtp_costs.cohort_mask_limit = DEFAULT_COHORT_MASK_LIMIT;
    serving.mtp_policy = VerificationPolicy {
        adaptive: true,
        alpha: 0.6,
        ..mtp_seam_policy(&catalog)
    };
    serving.mtp_catalog = Some(catalog);
    let mut wave = Vec::new();
    for slot in [7, 5, 2, 4] {
        let (mut lane, _, _) = mtp_advanced_live(41, 7, 512, &[]);
        lane.slot = slot;
        wave.push(lane);
    }
    // The B2 probe is cheaper than the width-one continuation, so the
    // historical guard takes its partial two-lane mask and leaves two lanes
    // for the next boundary.
    measure(&mut serving, 1_000, 1_000_000);
    let report = serving.plan_report(&wave, &[], 1, false, &Default::default());
    let round = report
        .legacy_round
        .clone()
        .expect("the leader carries the <8 decision");
    assert_eq!(round.lanes.len(), 4);
    assert_eq!(round.kind, crate::serve::LegacyKind::Packed);
    let plan = round.plan.as_ref().expect("a packed legacy round");
    assert_eq!(plan.lengths.len(), 4, "the full live vector is carried");
    assert_eq!(plan.submitted.len(), 2, "the B2 mask is two lanes");
    assert_eq!(
        plan.lengths
            .iter()
            .filter(|length| length.is_none())
            .count(),
        2,
        "the two lanes outside the mask are idle rows, not residual launches"
    );
    assert!(round.matches(&wave));
    let world = crate::launch_plan::plan_step(&[report]);
    assert!(world.failure.is_none(), "{:?}", world.failure);
    assert!(world.wide_round.is_none());
    let carried = world.legacy_round.expect("the world plan carries it");
    assert_eq!(carried, round);
}

/// The official C4 policy owns exactly four lawful speculative lanes. It must
/// vote one full four-lane width-8 packed graph and the tight P8 rung, leave
/// three or five lanes and a pinned lane on the historical path, and agree
/// between the report and the executor about which family prices the wave. No
/// device is launched; the catalog and lanes are CPU fixtures.
#[test]
fn c4_policy_votes_one_tight_graph_only_for_four_lawful_lanes() {
    let mut serving = wide_replay();
    let template = serving
        .mtp_catalog
        .as_ref()
        .expect("the fixture catalog")
        .graphs[0]
        .clone();
    let names = [
        "speculative8x1",
        "packed-speculative4x8-drafts7-tokens8",
        "packed-speculative4x8-drafts7-tokens25",
    ];
    serving
        .mtp_catalog
        .as_mut()
        .expect("the fixture catalog")
        .graphs = names
        .into_iter()
        .map(|name| crate::mtp_serve::NamedSpecGraph {
            graph: ember_core::mtp::SpecGraph::from_name(name).unwrap(),
            name: name.into(),
            device_prefix: name.starts_with("packed-"),
            ..template.clone()
        })
        .collect();
    serving.mtp_costs.c4_policy = true;
    // The arm must work under the shipping four-lane cap, without enabling
    // the five-plus wide family.
    serving.mtp_costs.cohort_mask_limit = DEFAULT_COHORT_MASK_LIMIT;

    let lane_wave = recorded_wide_wave([7; 8]);
    let vote = |serving: &mut Serving, lanes: &[Live]| {
        let report = serving.plan_report(lanes, &[], 1, false, &Default::default());
        crate::launch_plan::plan_step(&[report])
    };
    let four = &lane_wave[..4];
    let world = vote(&mut serving, four);
    assert!(world.failure.is_none(), "{:?}", world.failure);
    let wide = world
        .wide_round
        .expect("the C4 policy carries one full-wave plan");
    assert!(wide.priced);
    assert_eq!(wide.groups.len(), 1);
    assert_eq!(wide.groups[0].kind, CohortKind::Packed);
    assert_eq!(wide.groups[0].lanes, [0, 1, 2, 3]);
    let spec = wide.groups[0].spec.as_ref().expect("a packed plan");
    assert_eq!(
        spec.named.name, "packed-speculative4x8-drafts7-tokens8",
        "the cold P8 rung wins without a measured rate"
    );
    assert_eq!(spec.submitted, [0, 1, 2, 3]);

    // At the same lawful boundary default pricing explores P25, not
    // #1015's fixed P8. The trace comparison must include the override.
    serving.crowded_pricing =
        crate::mtp_serve::crowded::Pricing::for_boot(true, true, serving.mtp_catalog.as_ref());
    let untraced = vote(&mut serving, four).wide_round.unwrap();
    assert!(untraced.pricing_trace.is_none());
    serving.round_trace = Some(Default::default());
    let priced = vote(&mut serving, four).wide_round.unwrap();
    let trace = priced.pricing_trace.as_ref().unwrap();
    assert!(trace.changed);
    assert_eq!(trace.factor_bins, [1, 0, 0, 0, 0]);
    assert_eq!(priced.groups, untraced.groups);
    assert_eq!(trace.calibration.hits, 0);
    assert_eq!(trace.calibration.reads, 4 * 7);
    assert_eq!(
        priced.groups[0].spec.as_ref().unwrap().named.graph.packed,
        25
    );
    serving.crowded_pricing = None;

    assert!(
        vote(&mut serving, &lane_wave[..3]).wide_round.is_none(),
        "three lanes are not the C4 policy's wave"
    );
    serving.mtp_costs.c4_policy = false;
    assert!(vote(&mut serving, four).wide_round.is_none());
    serving.mtp_costs.c4_policy = true;
    let mut pinned = recorded_wide_wave([7; 8]);
    pinned.truncate(4);
    pinned[1].mtp.as_mut().unwrap().force_width_one = true;
    assert!(
        vote(&mut serving, &pinned).wide_round.is_none(),
        "a pinned lane keeps the historical plan"
    );

    // Without the exact four-row rung the policy does not invent a batch or
    // move the floor: the historical report keeps its own round.
    let catalog = serving.mtp_catalog.as_mut().unwrap();
    catalog.graphs = catalog
        .graphs()
        .iter()
        .filter(|named| named.graph.batch != 4)
        .cloned()
        .collect();
    let report = serving.plan_report(four, &[], 1, false, &Default::default());
    assert!(crate::launch_plan::plan_step(&[report])
        .wide_round
        .is_none());
}

/// Two live lanes carrying installed sidecars, at slots 0 and 1.
fn sidecar_pair() -> Vec<Live> {
    (0..2)
        .map(|slot| {
            let (mut lane, _device, _plan) = mtp_advanced_live(8, 7, 20, &[(vec![10, 11], 2, 12)]);
            lane.slot = slot;
            lane
        })
        .collect()
}

/// Measure every captured shape `ROUND_COST_MIN_SAMPLES` times in both the
/// installed world table and the leader's live table: packed shapes at
/// `packed_us`, width-one at `x1_us`. The old cohort rule reads the world
/// table; the wide planner prices from the leader's live one.
fn measure(serving: &mut Serving, packed_us: u64, x1_us: u64) {
    let catalog = serving
        .mtp_catalog
        .clone()
        .expect("the catalog is installed");
    let mut costs = crate::mtp_serve::RoundCosts::new().with_ttl(Duration::MAX);
    for named in catalog.graphs() {
        let micros = if named.graph.width == 1 {
            x1_us
        } else {
            packed_us
        };
        for _ in 0..ROUND_COST_MIN_SAMPLES {
            costs.observe(&named.name, micros, named.graph.batch, RoundKind::Steady);
        }
    }
    serving.mtp_round_costs = costs.clone();
    serving.measured_round_costs = costs;
}

const B8_P64: &str = "packed-speculative8x8-drafts7-tokens64";

fn wide_replay() -> Serving {
    let mut catalog = mtp_seam_catalog();
    // The checked-in manifest predates the ML8 packed catalogue. Replay the
    // actual graph names on the pr-b2 ramp and its width-one alternative,
    // not an invented timing table for the other package variants.
    let template = catalog.graphs[0].clone();
    catalog.graphs = [
        "speculative8x1",
        "packed-speculative1x8-drafts7-tokens8",
        "packed-speculative4x8-drafts7-tokens25",
        "packed-speculative8x8-drafts7-tokens50",
        B8_P64,
    ]
    .into_iter()
    .map(|name| crate::mtp_serve::NamedSpecGraph {
        graph: ember_core::mtp::SpecGraph::from_name(name).unwrap(),
        name: name.into(),
        device_prefix: name.starts_with("packed-"),
        ..template.clone()
    })
    .collect();
    let mut serving = replay_serving(false, &[], false);
    serving.mtp = true;
    serving.mtp_policy = VerificationPolicy {
        adaptive: true,
        alpha: 0.6,
        max_verification_tokens: 128,
        ..mtp_seam_policy(&catalog)
    };
    serving.mtp_catalog = Some(catalog);
    serving.mtp_costs.cohort_mask_limit = usize::MAX;
    serving.decode_wave = DecodeWave::Batched;
    let manifest = include_bytes!("../../../../../fixtures/gb202-manifest.bin");
    serving.contracts.model = ember_core::Metadata::parse(manifest, u64::MAX)
        .unwrap()
        .model_contract()
        .unwrap();
    serving
}

/// Eight lanes whose legal ceiling is the recorded boundary's staged length.
/// `mtp_advanced_live` has already emitted its admission token, so a budget of
/// `ceiling + 1` leaves exactly `ceiling` transitions.
fn recorded_wide_wave(ceilings: [usize; 8]) -> Vec<Live> {
    ceilings
        .into_iter()
        .enumerate()
        .map(|(slot, ceiling)| {
            let (mut lane, _device, _plan) = mtp_advanced_live(41, 7, ceiling + 1, &[]);
            lane.slot = slot as i64;
            lane
        })
        .collect()
}

/// Under the cohort mask, a two-sidecar boundary whose packed round prices
/// below the step it replaces takes the width-one round, which keeps both
/// sidecars; only a wave holding a lane without one runs main's dense step.
///
/// Fails before the fix: the guard's only alternative was main's `decode2`
/// (`cohort_mask_priced_better` false), and `demote_dense_wave` dropped both
/// sidecars, so neither lane entered a packed round again for the rest of its
/// request (the c34604 mask arm measured 94.2 tok/s per lane, main 95.0).
#[test]
fn a_cohort_boundary_that_does_not_pack_takes_the_width_one_step() {
    let catalog = mtp_seam_catalog();
    let mut serving = replay_serving(false, &[], false);
    serving.mtp = true;
    serving.mtp_catalog = Some(catalog.clone());
    serving.mtp_policy = VerificationPolicy {
        adaptive: true,
        alpha: 0.6,
        ..mtp_seam_policy(&catalog)
    };
    serving.mtp_costs.cohort_mask_limit = DEFAULT_COHORT_MASK_LIMIT;
    serving
        .mtp_costs
        .observe_dense(2, 22_000, RoundKind::Steady);
    let wave = sidecar_pair();

    // Packed shapes slow, width-one fast: the packed round cannot win.
    measure(&mut serving, 1_000_000, 10_000);
    assert_eq!(serving.cohort_step(&wave), CohortStep::WidthOne);
    // Packed shapes fast: the mask packs.
    measure(&mut serving, 1_000, 10_000);
    assert_eq!(serving.cohort_step(&wave), CohortStep::Packed);
    // A lane pinned to width one (grammar, host stop, suppressed retry) takes
    // the whole wave to width one, still on its sidecar.
    let mut pinned = sidecar_pair();
    pinned[0]
        .mtp
        .as_mut()
        .expect("the fixture installs a sidecar")
        .force_width_one = true;
    assert_eq!(serving.cohort_step(&pinned), CohortStep::WidthOne);
    // A wave holding a lane without a sidecar has nothing to absorb into:
    // it keeps main's dense step.
    let mut mixed = sidecar_pair();
    mixed[1].mtp = None;
    assert_eq!(serving.cohort_step(&mixed), CohortStep::Dense);
    // Limit zero is main's plan.
    serving.mtp_costs.cohort_mask_limit = 0;
    assert_eq!(serving.cohort_step(&wave), CohortStep::Dense);
}

/// One committed round of two seam lanes on the real catalog: the width-one
/// graph when `pin`, else the planned wide graph with every draft rejected.
/// Returns the lanes after the commit and the launched graph.
fn one_token_round(pin: bool) -> (Vec<ServingLane>, crate::mtp_serve::RoundPlan) {
    let catalog = mtp_seam_catalog();
    let policy = mtp_seam_policy(&catalog);
    let (host_a, mut device_a) = mtp_seam_lane(7, 53, 900, 8, 512);
    let (host_b, mut device_b) = mtp_seam_lane(8, 17, 800, 8, 512);
    let mut lanes = vec![host_a, host_b];
    for lane in &mut lanes {
        lane.force_width_one = pin;
    }
    let layout =
        ember_core::completion::RecordLayout::from_shape(&[2, 16, 24]).expect("the measured table");
    let mut launched = None;
    let (commits, _timings) =
        crate::mtp_batch::run_wave(&catalog, &mut lanes, &[0, 1], &policy, |plan, wave| {
            launched = Some(plan.clone());
            let drafts = |row: usize| vec![40u32; plan.lengths[row].unwrap_or(1) - 1];
            let rec_a = device_a.round(&plan.named.graph, &wave[0].limits, &drafts(0), 0, 30);
            let rec_b = device_b.round(&plan.named.graph, &wave[1].limits, &drafts(1), 0, 31);
            let table =
                mtp_seam_record_table(layout, &[(0, 0, rec_a.clone()), (0, 1, rec_b.clone())]);
            Ok((layout, 0, table, vec![rec_a.sampled, rec_b.sampled]))
        })
        .expect("one wave commits both records");
    for commit in &commits {
        match commit {
            crate::mtp_batch::LaneCommit::Committed(outcome) => {
                assert_eq!(outcome.round_tokens, 1, "the round emits the target token");
                assert_eq!(outcome.publish.accepted, 0);
            }
            other => panic!("a lane was not committed: {other:?}"),
        }
    }
    (lanes, launched.expect("the wave launched"))
}

/// The width-one round advances each sidecar to exactly the state a wide
/// round that accepted nothing leaves: same consumed and generated counters,
/// pending token, published text, last sequence and draft-cache position. A
/// lane coming out of it therefore enters the next packed round exactly as it
/// would after a speculative round, and the next plan is the same.
#[test]
fn a_width_one_round_leaves_the_sidecar_where_a_rejected_wide_round_does() {
    let catalog = mtp_seam_catalog();
    let (mut narrow, narrow_plan) = one_token_round(true);
    let (wide, wide_plan) = one_token_round(false);
    assert_eq!(
        narrow_plan.named.graph.width, 1,
        "{}",
        narrow_plan.named.name
    );
    assert_eq!(narrow_plan.named.graph.drafts, 0);
    assert!(
        wide_plan.named.graph.width > 1,
        "{} verifies drafts",
        wide_plan.named.name
    );
    for (after_narrow, after_wide) in narrow.iter().zip(&wide) {
        assert_eq!(after_narrow.lane, after_wide.lane);
    }
    // The step's pin is released at write-back; the next boundary plans the
    // same packed round either way.
    for lane in &mut narrow {
        lane.force_width_one = false;
    }
    let next = catalog
        .plan(&narrow, catalog.max_width())
        .expect("the lanes plan again");
    assert!(next.named.graph.width > 1, "{} packs", next.named.name);
    assert_eq!(next.submitted, vec![0, 1]);
    assert_eq!(
        next,
        catalog
            .plan(&wide, catalog.max_width())
            .expect("the wide lanes plan again")
    );
}

/// A failed step still names the arm that was attempted, not the arm
/// inferred from the live count before dispatch.
#[test]
fn a_speculative_cohort_round_is_traced_as_spec() {
    // The packed and width-one cohorts share `decode_spec_wave`'s entry.
    for width_one in [false, true] {
        let mut serving = replay_serving(false, &[], false);
        serving.mtp = true;
        let mut wave = sidecar_pair();
        serving.round_trace = Some(crate::serve::WorldRoundTrace::default());
        serving.begin_world_round(&wave, 0);
        // No catalogue: exercise the real speculative entry and its refusal
        // before staging needs a device.
        assert!(serving
            .decode_spec_wave(&mut wave, 0, width_one, false)
            .is_err());
        serving.finish_world_round(false);
        let line = crate::serve::round_trace::take_last_round_line()
            .expect("the round seam emitted a line");
        assert!(line.contains(" lanes 2 arm spec "), "{line}");
    }
}

#[test]
fn a_dense_only_lane_does_not_demote_a_profitable_packed_cohort_at_eight() {
    let catalog = mtp_seam_catalog();
    let mut serving = replay_serving(false, &[], false);
    serving.mtp = true;
    serving.mtp_policy = VerificationPolicy {
        adaptive: true,
        alpha: 0.6,
        ..mtp_seam_policy(&catalog)
    };
    serving.mtp_catalog = Some(catalog);
    serving.mtp_costs.cohort_mask_limit = usize::MAX;
    for n in 1..=8 {
        serving
            .mtp_costs
            .observe_dense(n, 22_000, RoundKind::Steady);
    }
    measure(&mut serving, 1_000, 10_000);
    let mut wave: Vec<_> = (0..4).flat_map(|_| sidecar_pair()).collect();
    for (i, lane) in wave.iter_mut().enumerate() {
        lane.slot = i as i64;
    }
    wave[7].mtp = None;
    let report = serving.plan_report(&wave, &[], 1, false, &Default::default());
    let plan = crate::launch_plan::plan_step(&[report]);
    let sweep = plan.wide_round.expect("leader prices the wide boundary");
    let mut packed = Vec::new();
    let mut dense = Vec::new();
    for group in &sweep.groups {
        match group.kind {
            crate::serve::mtp::CohortKind::Dense => dense.extend(group.lanes.iter().copied()),
            crate::serve::mtp::CohortKind::Packed => packed.extend(group.lanes.iter().copied()),
            crate::serve::mtp::CohortKind::WidthOne => panic!("packed costs a tenth of width-one"),
        }
    }
    assert_eq!(dense, [7]);
    packed.sort_unstable();
    assert_eq!(packed, (0..7).collect::<Vec<_>>());
}

#[test]
fn a_carried_round_cannot_launch_past_the_lanes_new_budget() {
    let catalog = mtp_seam_catalog();
    let (wide, _) = mtp_seam_lane(7, 53, 900, 8, 512);
    let plan = catalog.plan(&[wide], catalog.max_width()).unwrap();
    let (nearly_done, _) = mtp_seam_lane(7, 53, 900, 2, 512);
    let mut lanes = [nearly_done];
    let before = lanes[0].lane.clone();
    let refusal = crate::mtp_batch::run_wave_with_plan(&mut lanes, &[3], &plan, |_, _| {
        panic!("stale lengths must be rejected before the launch")
    })
    .unwrap_err();
    assert!(refusal
        .downcast_ref::<crate::mtp_batch::WaveRefusal>()
        .is_some());
    assert_eq!(before, lanes[0].lane);
}

/// A catalogue entry the policy refuses stays in the shape list as a
/// placeholder. The planner's `Group::shape` indexes the leader's catalogue,
/// so filtering the list would shift every later entry and translate the
/// chosen round to a graph the planner never priced.
#[test]
fn a_filtered_catalogue_entry_does_not_shift_the_priced_shape() {
    let base = mtp_seam_catalog();
    // Host-staged Engram keeps every wide packed graph out, so the priced
    // shape must be a width-one continuation. A wide graph is placed first so
    // a filtered index would resolve to it.
    let mut catalog = base.clone().with_host_staged_engram(true);
    let wide_graph = catalog
        .graphs
        .iter()
        .find(|named| named.graph.width > 1)
        .expect("gb202 captures a packed graph")
        .clone();
    catalog.graphs = std::iter::once(wide_graph)
        .chain(catalog.graphs().iter().cloned())
        .collect();
    let policy = VerificationPolicy {
        adaptive: true,
        alpha: 0.6,
        ..mtp_seam_policy(&base)
    };
    let mut serving = replay_serving(false, &[], false);
    serving.mtp = true;
    serving.mtp_catalog = Some(catalog);
    serving.mtp_policy = policy;
    serving.mtp_costs.cohort_mask_limit = usize::MAX;
    for n in 1..=8 {
        serving
            .mtp_costs
            .observe_dense(n, 22_000, RoundKind::Steady);
    }
    // Width one wins for any chunking the catalogue can stage; the test is
    // about which catalogue entry the chosen group names, not the price.
    measure(&mut serving, 1_000, 1_000);
    let mut wave: Vec<_> = (0..4).flat_map(|_| sidecar_pair()).collect();
    for (index, lane) in wave.iter_mut().enumerate() {
        lane.slot = index as i64;
    }
    let report = serving.plan_report(&wave, &[], 1, false, &Default::default());
    let plan = crate::launch_plan::plan_step(&[report]);
    let wide = plan
        .wide_round
        .expect("the planner prices the legal width-one cover");
    assert!(
        wide.priced,
        "the chosen shape must be the priced planner's, not the safety cover"
    );
    assert!(!wide.groups.is_empty());
    for group in &wide.groups {
        assert_eq!(group.kind, crate::serve::mtp::CohortKind::WidthOne);
        let spec = group
            .spec
            .as_ref()
            .expect("a width-one group carries its round");
        assert_eq!(
            spec.named.graph.width, 1,
            "{} is not a width-one graph",
            spec.named.name
        );
    }
}

/// A mask-on boot never runs a dense step at the wave width, so the arm's
/// dense window is empty. The planner must price the configured wave policy's
/// legal boot launches instead of refusing the counterfactual; an actually
/// observed dense rate still wins.
#[test]
fn a_cold_wide_boot_prices_dense_from_the_legal_boot_table() {
    let mut serving = replay_serving(false, &[], false);
    for lanes in [8, 16] {
        assert!(serving
            .mtp_costs
            .dense
            .get(lanes)
            .and_then(|window| window.rate())
            .is_none());
        let launches = decode_graph_groups_with(
            &serving.contracts.model,
            lanes,
            serving.decode_wave,
            &serving.decode_exclude,
        );
        assert!(!launches.is_empty(), "the package covers {lanes} rows");
        let expected: u64 = if launches.len() == 1 {
            let width = serving
                .decode_graph_for(lanes)
                .and_then(|name| {
                    name.strip_prefix("decode")
                        .and_then(|digits| digits.parse::<usize>().ok())
                })
                .unwrap_or(launches[0]);
            serving.decode_costs.micros(width, lanes)
        } else {
            launches
                .iter()
                .map(|&width| serving.decode_costs.micros(width, width))
                .sum()
        };
        assert_eq!(serving.dense_step_price_us(lanes), Some(expected));
    }
    serving
        .mtp_costs
        .observe_dense(8, 22_000, RoundKind::Steady);
    let measured = serving
        .dense_step_price_us(8)
        .expect("the measured dense window prices the step");
    assert!(
        (i64::try_from(measured).unwrap_or(i64::MAX) - 22_000).abs() <= 1,
        "the observed dense rate must win over the seed: {measured} us"
    );
}

/// ML8 pr-b1 and pr-b2 step 4: a join grew each wave to eight. The vote
/// precedes prefill and cannot include the new sidecars. After prefill the
/// guard may pack those lanes; a cold probe isn't a measured win.
#[test]
fn postjoin_eight_lane_guard_prices_the_cold_dense_cover() {
    for (ceilings, joined) in [([3, 8, 8, 8, 8, 8, 8, 8], 3), ([8; 8], 2)] {
        let mut serving = wide_replay();
        let wave = recorded_wide_wave(ceilings);
        let (old, new) = wave.split_at(8 - joined);
        let report = serving.plan_report(old, new, 4, true, &Default::default());
        assert!(report.wide_round.is_none());
        assert_eq!(serving.dense_step_price_us(8), Some(12_500));
        assert_eq!(serving.cohort_step(&wave), CohortStep::Packed);

        // Counterfactual: once all packed shapes have a measured wall,
        // a cold width-one window must not make a faster pack lose by default.
        // The 1 ms and 1 s walls bracket the seed; neither is a GPU result.
        for (us, choice) in [
            (1_000, CohortStep::Packed),
            (1_000_000, CohortStep::WidthOne),
        ] {
            serving.mtp_round_costs = crate::mtp_serve::RoundCosts::new().with_ttl(Duration::MAX);
            for graph in serving.mtp_catalog.as_ref().unwrap().graphs() {
                if graph.graph.width > 1 {
                    for _ in 0..ROUND_COST_MIN_SAMPLES {
                        serving
                            .mtp_round_costs
                            .observe(&graph.name, us, 8, RoundKind::Steady);
                    }
                }
            }
            assert_eq!(
                serving.cohort_step(&wave),
                choice,
                "ceilings={ceilings:?} wall={us}"
            );
        }
    }
}

/// ML8 pr-b2 step 5: the steady report can vote all eight positions. Replay
/// the previous B8 execution and the observed ceilings, not unlogged logits
/// or rejected prices. No device launch is needed to verify trace attribution.
#[test]
fn steady_eight_lane_round_reports_the_packed_arm_it_attempted() {
    let mut serving = wide_replay();
    serving.measured_round_costs = crate::mtp_serve::RoundCosts::new().with_ttl(Duration::MAX);
    serving
        .measured_round_costs
        .observe(B8_P64, 58_950, 36, RoundKind::Steady);
    let lengths = [3, 3, 7, 8, 8, 8, 8, 8];
    let mut wave = recorded_wide_wave(lengths);
    // Rank-zero accepted depths before step 5. The raw logits and device
    // curves were not logged; replay the completion evidence the CPU has.
    let mut generated = [1; 8];
    for accepted in [
        &[2][..],
        &[4, 2, 2],
        &[4, 4, 4],
        &[1, 4, 4, 2, 2, 2],
        &[4, 6, 2, 4, 4, 4, 2, 2],
    ] {
        for (slot, &count) in accepted.iter().enumerate() {
            wave[slot]
                .mtp
                .as_mut()
                .unwrap()
                .observe_round(7, count, true, generated[slot], None);
            generated[slot] += count as u32 + 1;
        }
    }
    let report = serving.plan_report(&wave, &[], 5, false, &Default::default());
    let plan = report.wide_round.unwrap();
    assert!(plan.priced);
    assert_eq!(plan.groups.len(), 1);
    let group = &plan.groups[0];
    let spec = group.spec.as_ref().unwrap();
    assert_eq!(spec.named.name, B8_P64);
    assert_eq!(group.lanes, [0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(spec.lengths, lengths.map(Some));

    // Refuse at the catalogue check, after the entry labels the attempted arm.
    serving.mtp_catalog = None;
    serving.round_trace = Some(crate::serve::WorldRoundTrace::default());
    serving.begin_world_round(&wave, 5);
    assert!(serving.decode_cohort_plan(&mut wave, 5, &plan).is_err());
    serving.finish_world_round(false);
    let line = crate::serve::round_trace::take_last_round_line().unwrap();
    assert!(line.contains(" lanes 8 arm spec "), "{line}");
}

/// The cold dense price must be the launches the configured wave policy will
/// stage, not always the cheapest cover. On a 5-row group with decode8/4/2/1,
/// `cover` picks one padded `decode8` (12.5 ms) while `batched` decomposes
/// `4+1` (15.16 ms of seed). Pricing cover under a batched boot would make the
/// planner compare a shape the boot never runs.
#[test]
fn the_cold_dense_price_follows_the_configured_launch_policy() {
    let mut serving = replay_serving(false, &[], false);
    for width in [2usize, 4, 8] {
        if !serving
            .contracts
            .model
            .graphs
            .iter()
            .any(|graph| graph.name == format!("decode{width}"))
        {
            serving
                .contracts
                .model
                .graphs
                .push(ember_core::GraphContract {
                    pending_token: None,
                    name: format!("decode{width}"),
                    kind: 5,
                    state_rows_per_request: 1,
                    draft_cursor_lag: None,
                    inputs: Vec::new(),
                });
        }
    }
    serving.decode_wave = DecodeWave::Batched;
    let lanes = 5;
    let groups = decode_graph_groups_with(
        &serving.contracts.model,
        lanes,
        DecodeWave::Batched,
        &serving.decode_exclude,
    );
    assert!(
        groups.len() > 1,
        "the batched ladder decomposes five rows: {groups:?}"
    );
    let expected: u64 = groups
        .iter()
        .map(|&width| serving.decode_costs.micros(width, width))
        .sum();
    assert_eq!(serving.dense_step_price_us(lanes), Some(expected));
    let cover: u64 = serving
        .cover_launches(lanes)
        .iter()
        .map(|launch| serving.decode_costs.micros(launch.width, launch.live))
        .sum();
    assert_ne!(
        Some(expected),
        Some(cover),
        "the fixture must distinguish cover from the configured batch"
    );
}

/// A lane the world retires at this boundary changes the priced lane set and
/// its positions. The plan drops the carried wide partition on every rank and
/// falls back to the installed tables' old cohort rule.
#[test]
fn a_world_retirement_drops_the_carried_wide_partition() {
    let base = mtp_seam_catalog();
    let mut serving = replay_serving(false, &[], false);
    serving.mtp = true;
    serving.mtp_catalog = Some(base.clone());
    serving.mtp_policy = VerificationPolicy {
        adaptive: true,
        alpha: 0.6,
        ..mtp_seam_policy(&base)
    };
    serving.mtp_costs.cohort_mask_limit = usize::MAX;
    for n in 1..=8 {
        serving
            .mtp_costs
            .observe_dense(n, 22_000, RoundKind::Steady);
    }
    measure(&mut serving, 1_000, 10_000);
    let mut wave: Vec<_> = (0..4).flat_map(|_| sidecar_pair()).collect();
    for (index, lane) in wave.iter_mut().enumerate() {
        lane.slot = index as i64;
    }
    let leader = serving.plan_report(&wave, &[], 1, false, &Default::default());
    assert!(
        leader.wide_round.is_some(),
        "the fixture prices a complete wide boundary"
    );
    let mut peer = leader.clone();
    peer.lanes.remove(&7);
    let plan = crate::launch_plan::plan_step(&[leader, peer]);
    assert!(plan.retire.contains_key(&7));
    assert!(
        plan.fallback_round,
        "the retirement boundary takes one actual-set fallback round"
    );
    assert!(
        plan.wide_round.is_none() && plan.legacy_round.is_none(),
        "a retired lane must not leave a stale partition in the plan"
    );
}

/// The wide partition is a world vote. A peer that reports a different lane
/// order, state generation or insufficient legal ceiling refuses the step on
/// every rank before any launches.
#[test]
fn a_peer_disagreement_drops_the_wide_partition_for_the_whole_world() {
    let base = mtp_seam_catalog();
    let mut serving = replay_serving(false, &[], false);
    serving.mtp = true;
    serving.mtp_catalog = Some(base.clone());
    serving.mtp_policy = VerificationPolicy {
        adaptive: true,
        alpha: 0.6,
        ..mtp_seam_policy(&base)
    };
    serving.mtp_costs.cohort_mask_limit = usize::MAX;
    for n in 1..=8 {
        serving
            .mtp_costs
            .observe_dense(n, 22_000, RoundKind::Steady);
    }
    // Packed must win so some planned length is above one.
    measure(&mut serving, 1_000, 1_000_000);
    let mut wave: Vec<_> = (0..4).flat_map(|_| sidecar_pair()).collect();
    for (index, lane) in wave.iter_mut().enumerate() {
        lane.slot = index as i64;
    }
    // The in-flight CPU choice is packed. A fresh search after the fence
    // would choose width one; the boundary must reuse only the matching
    // projection, and still ask peers about their current row budgets.
    serving.spec_next_step = Some(1);
    serving.prepare_wide_successor(&wave);
    measure(&mut serving, 1_000_000, 1_000);
    let fresh = serving.plan_report(&wave, &[], 2, false, &Default::default());
    assert!(fresh
        .wide_round
        .as_ref()
        .unwrap()
        .groups
        .iter()
        .all(|g| g.kind == CohortKind::WidthOne));
    let leader = serving.plan_report(&wave, &[], 1, false, &Default::default());
    let wide = leader
        .wide_round
        .as_ref()
        .expect("the fixture prices a complete wide boundary");
    let matched = crate::launch_plan::plan_step(&[leader.clone(), leader.clone()]);
    assert!(
        matched.wide_round.is_some(),
        "identical reports admit the partition"
    );

    let mut swapped = leader.clone();
    swapped
        .wide
        .as_mut()
        .expect("every wide rank reports its order")
        .lanes
        .swap(0, 1);
    let plan = crate::launch_plan::plan_step(&[leader.clone(), swapped]);
    assert_eq!(
        plan.failure,
        Some(crate::launch_plan::StepFailure::WideState { rank: 1 })
    );

    // A physical slot can change before the projected step, even when its
    // width does not. Reprice; do not broadcast the old token distribution.
    wave[0].slot = 17;
    let replaced = serving.plan_report(&wave, &[], 1, false, &Default::default());
    let candidate = replaced.wide_round.unwrap();
    assert!(candidate.matches(&wave));
    assert!(candidate
        .groups
        .iter()
        .all(|g| g.kind == CohortKind::WidthOne));

    let mut restated = leader.clone();
    restated
        .wide
        .as_mut()
        .expect("every wide rank reports its order")
        .lanes[0]
        .generation += 1;
    let plan = crate::launch_plan::plan_step(&[leader.clone(), restated]);
    assert_eq!(
        plan.failure,
        Some(crate::launch_plan::StepFailure::WideState { rank: 1 })
    );

    let mut short = None;
    for group in &wide.groups {
        let Some(spec) = group.spec.as_ref() else {
            continue;
        };
        for (row, &position) in group.lanes.iter().enumerate() {
            if spec.lengths[row].unwrap_or(0) > 1 {
                short = Some(position);
                break;
            }
        }
        if short.is_some() {
            break;
        }
    }
    let position = short.expect("the packed fixture reserves a multi-token prefix");
    let mut starved = leader.clone();
    starved
        .wide
        .as_mut()
        .expect("every wide rank reports its order")
        .lanes[position]
        .ceiling = 1;
    let plan = crate::launch_plan::plan_step(&[leader.clone(), starved]);
    assert_eq!(
        plan.failure,
        Some(crate::launch_plan::StepFailure::WideState { rank: 1 })
    );
    assert!(plan.wide_round.is_none());
}
