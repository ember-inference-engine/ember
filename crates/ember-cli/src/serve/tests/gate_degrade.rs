//! GATE DEGRADE: a planning disagreement between ranks must not kill the world.
//!
//! Mask-on speculation can have every rank holding the same live lanes and the
//! same dense inputs while one rank intends a different exact plan. That used
//! to abort the raw launch gate (`rank 2 arrived at wave 47 entry 3252
//! packed-speculative2x8… while the barrier already holds … speculative8x1`).
//! The world now unanimously runs the one all-dense decision, counts exactly
//! one degradation and keeps serving.
//!
//! Each cell drives four real [`Serving::decode_step_ready`] ranks over one
//! [`crate::rank_group::RankWorld`], at 2/4/8/16/32 live lanes and at the first
//! boundary, mid-request (one committed speculative round) and a join (the
//! production fallback board). Rank 2's installed exact decision is replaced
//! with a dense intent over the same lanes. A control arm runs dense on
//! every rank, with dense starting positions derived independently from
//! each lane's committed token prefix (never `demote_dense_wave`).
//!
//! Every cell asserts the degraded run's exact non-empty tokens and dense step
//! positions equal the control's, the launched graphs are the dense cover, the
//! sidecars are gone, rank 0's `ember_gate_degraded_total` moved exactly once,
//! and the next step plan and decode still run (counter unchanged).
use super::*;
use crate::mtp_serve::{RoundKind, ROUND_COST_MIN_SAMPLES};
use crate::serve::sim4::{arm_decode_divergence, with_hooks, Hooks};
use std::collections::BTreeSet;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Boundary {
    First,
    Mid,
    Joined,
}

impl Boundary {
    fn name(self) -> &'static str {
        match self {
            Self::First => "first",
            Self::Mid => "mid",
            Self::Joined => "joined",
        }
    }
    fn joiners(self, lanes: usize) -> usize {
        match self {
            Self::Joined if lanes == 2 => 1,
            Self::Joined => 2,
            _ => 0,
        }
    }
}

/// A mask-on catalogue with the world's own valid plans: a width-one
/// continuation and a packed verification shape for `lanes` rows.
fn matrix_catalog(lanes: usize) -> crate::mtp_serve::SpeculativeCatalog {
    use crate::mtp_serve::NamedSpecGraph;
    let mut catalog = mtp_seam_catalog();
    let template = catalog.graphs[0].clone();
    catalog.graphs = [
        format!("speculative{lanes}x1"),
        format!("packed-speculative{lanes}x8-drafts7-tokens{}", lanes * 8),
    ]
    .into_iter()
    .map(|name| NamedSpecGraph {
        graph: ember_core::mtp::SpecGraph::from_name(&name)
            .unwrap_or_else(|| panic!("{name} is a valid speculative shape")),
        device_prefix: name.starts_with("packed-"),
        name,
        ..template.clone()
    })
    .collect();
    catalog
}

fn matrix_contracts() -> crate::contract_stage::PackageContracts {
    let mut contracts = replay_contracts(false);
    contracts.model.graphs = [1usize, 2, 4, 8, 16, 32]
        .into_iter()
        .map(|width| ember_core::GraphContract {
            pending_token: None,
            name: format!("decode{width}"),
            kind: 5,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        })
        .collect();
    contracts.max_sequence_tokens = 65_536;
    contracts
}

fn matrix_serving(rank: usize, lanes: usize, world: &Arc<crate::rank_group::RankWorld>) -> Serving {
    let mut serving = replay_serving(false, &[], false);
    serving.contracts = matrix_contracts();
    let catalog = matrix_catalog(lanes);
    serving.mtp = true;
    serving.mtp_catalog = Some(catalog.clone());
    serving.mtp_policy = crate::mtp_serve::VerificationPolicy {
        adaptive: true,
        alpha: 0.6,
        max_verification_tokens: lanes * 8,
        ..mtp_seam_policy(&catalog)
    };
    serving.mtp_costs.cohort_mask_limit = usize::MAX;
    let mut costs = crate::mtp_serve::RoundCosts::new();
    for named in &catalog.graphs {
        let micros = if named.graph.width == 1 {
            1_000_000
        } else {
            1_000
        };
        for _ in 0..ROUND_COST_MIN_SAMPLES {
            costs.observe(&named.name, micros, named.graph.batch, RoundKind::Steady);
        }
    }
    serving.mtp_round_costs = costs.clone();
    serving.measured_round_costs = costs;
    serving.decode_wave = DecodeWave::Batched;
    serving.greedy = true;
    serving.max_batch = 32;
    serving.rank = rank;
    serving.generation = 11;
    serving.world = true;
    serving.test_world = Some(Arc::clone(world));
    serving
}

/// One lane at the boundary. `committed` carries one finished speculative
/// round, whose committed prefix is the mid-request starting position.
fn matrix_lane(slot: usize, committed: bool) -> Live {
    let rounds: &[(Vec<u32>, usize, u32)] = if committed {
        &[(vec![10, 11], 2, 12)]
    } else {
        &[]
    };
    let (mut lane, _device, _plan) = mtp_advanced_live(41, 7, 512, rounds);
    lane.resume.generation = lane
        .mtp
        .as_ref()
        .expect("the fixture installs a sidecar")
        .lane
        .generation;
    lane.slot = slot as i64;
    lane.state_slot = slot as i64;
    lane.streaming = false;
    lane
}

/// The all-dense reference positions, derived independently from the emitted
/// prefix: the fixture's `out` already carries the admission token, so the
/// committed transitions are `out.len() - 1` (no stop in this fixture). The
/// control must not share the production rebase helper under test.
fn dense_reference(lives: &mut [Live]) {
    for lane in lives {
        let emitted = lane.out.len().saturating_sub(1);
        lane.mtp = None;
        lane.steps = u32::try_from(emitted).unwrap_or(u32::MAX);
    }
}

#[derive(Debug)]
struct RankRun {
    out0: Vec<Vec<u32>>,
    out1: Vec<Vec<u32>>,
    out2: Vec<Vec<u32>>,
    steps1: Vec<u32>,
    sidecars1: usize,
    graphs1: Vec<String>,
    graphs2: Vec<String>,
    degraded1: u64,
    degraded2: u64,
    staged_clear: bool,
    fenced: usize,
    staging_event_syncs: u32,
    staging_stream_waits: u32,
}

fn run_rank(
    world: Arc<crate::rank_group::RankWorld>,
    rank: usize,
    lanes: usize,
    boundary: Boundary,
    control: bool,
    staged: bool,
) -> RankRun {
    let log = Arc::new(Mutex::new(Vec::new()));
    let hooks = Hooks {
        world: Arc::clone(&world),
        rank,
        ordinal: 0,
        launches: Arc::clone(&log),
        prefill_delay: Duration::ZERO,
        decode_delay: Arc::new(|_| Duration::ZERO),
        refuse_next_state: std::cell::Cell::new(false),
        perturbation: None,
        perturb_calls: std::cell::Cell::new(0),
        perturb_fired: Arc::new(AtomicBool::new(false)),
    };
    with_hooks(hooks, || {
        let mut serving = matrix_serving(rank, lanes, &world);
        let mut lives: Vec<Live> = (0..lanes)
            .map(|slot| matrix_lane(slot, boundary == Boundary::Mid))
            .collect();
        // The control is a genuinely all-dense request: its lane metadata is
        // dense before the boundary plan is priced and carried.
        if control {
            dense_reference(&mut lives);
        }
        let joiners = boundary.joiners(lanes);
        let split = lanes - joiners;
        let plan = serving
            .submit_step_plan(
                &lives[..split],
                &lives[split..],
                1,
                boundary == Boundary::First,
                &BTreeSet::new(),
            )
            .expect("the boundary plan decides");
        assert_eq!(
            plan.fallback_round,
            matches!(boundary, Boundary::First | Boundary::Joined),
            "{} boundary fallback flag",
            boundary.name()
        );
        if control && boundary == Boundary::Mid && lanes == 32 {
            // Pricing provenance does not change a whole-wave native dense
            // launch. Rank 2 must not make this control increment the counter.
            let mut wide = serving.deterministic_cohort_plan(&lives);
            assert!(matches!(wide.groups.as_slice(), [g] if g.kind == CohortKind::Dense));
            wide.priced = rank != 2;
            serving.wide_round = Some(Arc::new(wide));
        }
        let out0: Vec<Vec<u32>> = lives.iter().map(|lane| lane.out.clone()).collect();
        // Every injected rank arms the same one-shot seam. For a boundary
        // whose plan asked for the actual-set fallback, `decode_step_ready`
        // runs that board first and the hook swaps the decision after it.
        if !control && rank == 2 {
            arm_decode_divergence();
        }
        if staged {
            let catalog = serving.mtp_catalog.as_ref().expect("the matrix catalogue");
            let mut staged = staged_successor_for(&lives[0], catalog);
            staged.upload_event = Some(0);
            serving.spec_round = Some(staged.plan.clone());
            serving.spec_staged = Some(staged);
        }
        let done = serving
            .decode_step_ready(&mut lives, 1)
            .expect("the degraded boundary runs");
        assert!(done.is_empty(), "no matrix lane ends at the boundary");
        let out1: Vec<Vec<u32>> = lives.iter().map(|lane| lane.out.clone()).collect();
        let steps1: Vec<u32> = lives.iter().map(|lane| lane.steps).collect();
        let sidecars1 = lives.iter().filter(|lane| lane.mtp.is_some()).count();
        let graphs1 = dense_graphs(&log);
        let degraded1 = serving.metrics.gate_degraded_total;
        let staged_clear = serving.spec_staged.is_none() && serving.spec_round.is_none();
        let fenced = serving.spec_fenced.len();
        let staging_event_syncs = serving.spec_boundary_waits.staging_event_syncs;
        let staging_stream_waits = serving.spec_boundary_waits.staging_stream_waits;
        // The next plan must decide from the post-degrade lanes (the old
        // masked plan was consumed) and still run.
        let next = serving
            .submit_step_plan(&lives, &[], 2, false, &BTreeSet::new())
            .expect("the next boundary plan decides");
        assert!(!next.fallback_round, "a steady follow-up needs no fallback");
        let done = serving
            .decode_step_ready(&mut lives, 2)
            .expect("the follow-up boundary runs");
        assert!(done.is_empty(), "the follow-up lane set is steady");
        let out2: Vec<Vec<u32>> = lives.iter().map(|lane| lane.out.clone()).collect();
        let graphs2 = dense_graphs(&log);
        let degraded2 = serving.metrics.gate_degraded_total;
        RankRun {
            out0,
            out1,
            out2,
            steps1,
            sidecars1,
            graphs1,
            graphs2,
            degraded1,
            degraded2,
            staged_clear,
            fenced,
            staging_event_syncs,
            staging_stream_waits,
        }
    })
}

/// The graphs after the cohort vote, so a degrade shows the executed cover.
fn dense_graphs(log: &Arc<Mutex<Vec<(u64, u64, String)>>>) -> Vec<String> {
    log.lock()
        .expect("launch log")
        .iter()
        .filter(|(_, _, graph)| graph.as_str() != "vote")
        .map(|(_, _, graph)| graph.clone())
        .collect()
}

fn run_four(lanes: usize, boundary: Boundary, control: bool, staged: bool) -> Vec<RankRun> {
    let world =
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(10))
            .expect("a four-rank decode matrix world");
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|rank| {
                let world = Arc::clone(&world);
                scope.spawn(move || run_rank(world, rank, lanes, boundary, control, staged))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a matrix rank"))
            .collect()
    })
}

fn check_cell(boundary: Boundary, lanes: usize, staged: bool) {
    let cell = format!("gate degrade {} boundary, {lanes} lanes", boundary.name());
    let control = run_four(lanes, boundary, true, false);
    let candidate = run_four(lanes, boundary, false, staged);
    for rank in 0..4 {
        let expected = u64::from(rank == 0);
        assert_eq!(
            candidate[rank].degraded1, expected,
            "{cell}: rank {rank} counter after the degrade"
        );
        assert_eq!(
            candidate[rank].degraded2, expected,
            "{cell}: rank {rank} counter moved again on the follow-up"
        );
        assert_eq!(
            control[rank].degraded1, 0,
            "{cell}: the control degraded on rank {rank}"
        );
        assert_eq!(
            candidate[rank].out0, control[rank].out0,
            "{cell}: rank {rank} started from different tokens"
        );
        for lane in 0..candidate[rank].out0.len() {
            assert_eq!(
                &candidate[rank].out1[lane][..candidate[rank].out0[lane].len()],
                &candidate[rank].out0[lane][..],
                "{cell}: rank {rank} lane {lane} altered the carried prefix"
            );
            assert_eq!(
                candidate[rank].out1[lane].len(),
                candidate[rank].out0[lane].len() + 1,
                "{cell}: rank {rank} lane {lane} did not append exactly one token"
            );
            assert_eq!(
                candidate[rank].out2[lane].len(),
                candidate[rank].out1[lane].len() + 1,
                "{cell}: rank {rank} lane {lane} follow-up did not append one token"
            );
        }
        assert_eq!(
            candidate[rank].out1, control[rank].out1,
            "{cell}: rank {rank} tokens differ from the all-dense reference"
        );
        assert_eq!(
            candidate[rank].out2, control[rank].out2,
            "{cell}: rank {rank} follow-up tokens differ from the all-dense reference"
        );
        assert_eq!(
            candidate[rank].steps1, control[rank].steps1,
            "{cell}: rank {rank} dense positions differ from the reference"
        );
        assert_eq!(
            candidate[rank].sidecars1, 0,
            "{cell}: rank {rank} kept a sidecar through the degrade"
        );
        assert_eq!(
            candidate[rank].graphs1, control[rank].graphs1,
            "{cell}: rank {rank} executed a different graph cover than the reference"
        );
        assert_eq!(
            candidate[rank].graphs2, control[rank].graphs2,
            "{cell}: rank {rank} follow-up cover differs from the reference"
        );
        assert!(
            candidate[rank]
                .graphs1
                .iter()
                .all(|graph| !graph.contains("speculative")),
            "{cell}: rank {rank} executed a speculative graph after the degrade"
        );
        assert!(
            candidate[rank].staged_clear,
            "{cell}: rank {rank} kept its discarded decision"
        );
        assert_eq!(
            candidate[rank].staging_event_syncs, 0,
            "{cell}: rank {rank} blocked the host on the staging event"
        );
        if staged {
            assert_eq!(
                candidate[rank].fenced, 1,
                "{cell}: rank {rank} did not fence the unlaunched successor"
            );
            assert!(
                candidate[rank].staging_stream_waits >= 1,
                "{cell}: rank {rank} did not order the staged copies"
            );
        }
    }
}

#[test]
fn the_degrade_matrix_at_the_first_boundary() {
    for lanes in [2, 4, 8, 16, 32] {
        check_cell(Boundary::First, lanes, false);
    }
}

#[test]
fn the_degrade_matrix_mid_request() {
    for lanes in [2, 4, 8, 16, 32] {
        check_cell(Boundary::Mid, lanes, false);
    }
}

#[test]
fn the_degrade_matrix_at_a_join() {
    for lanes in [2, 4, 8, 16, 32] {
        check_cell(Boundary::Joined, lanes, false);
    }
}

/// A degrade must fence the successor a speculative round staged and never
/// launched: its queued H2D copies write the planes the dense step reads. The
/// next plan and decode must still run.
#[test]
fn a_degraded_boundary_fences_the_unlaunched_successor() {
    check_cell(Boundary::First, 8, true);
}

/// The successor a round staged for its lane, with the exact slot and request
/// generation the production stager records.
fn staged_successor_for(
    lane: &Live,
    catalog: &crate::mtp_serve::SpeculativeCatalog,
) -> crate::serve::StagedSpecRound {
    let named = catalog
        .graphs()
        .iter()
        .find(|named| named.graph.width > 1)
        .expect("the catalogue declares a wide speculative graph")
        .clone();
    let width = named.graph.width;
    let sidecar = lane
        .mtp
        .as_ref()
        .expect("the staged lane carries a sidecar");
    crate::serve::StagedSpecRound {
        plan: crate::mtp_serve::RoundPlan {
            named: named.clone(),
            lengths: vec![Some(width)],
            submitted: vec![0],
            total_rows: width,
        },
        graph: named.name.clone(),
        sequence: 3,
        frame: 0,
        lengths: vec![Some(width)],
        slots: vec![usize::try_from(lane.slot).expect("the lane has a physical slot")],
        generations: vec![sidecar.lane.generation],
        exec: 0,
        staged: None,
        zeros: Vec::new(),
        engram: None,
        ticket: None,
        upload_event: None,
        stage_began: std::time::Instant::now(),
        launched_at: std::time::Instant::now(),
        plan_us: 0,
        stage_us: 0,
        builds_before: 0,
        queued: false,
        launch_us: 0,
    }
}
