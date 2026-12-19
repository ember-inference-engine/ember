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
use super::world_boundary::staged_successor_for;
use super::*;
use crate::mtp_serve::{RoundKind, ROUND_COST_MIN_SAMPLES};
use crate::serve::sim4::{arm_decode_divergence, with_hooks, Hooks};
use std::collections::BTreeSet;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Barrier, Mutex};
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
    catalog_of(&[
        format!("speculative{lanes}x1"),
        format!("packed-speculative{lanes}x8-drafts7-tokens{}", lanes * 8),
    ])
}

pub(super) fn catalog_of(names: &[String]) -> crate::mtp_serve::SpeculativeCatalog {
    use crate::mtp_serve::NamedSpecGraph;
    let mut catalog = mtp_seam_catalog();
    let template = catalog.graphs[0].clone();
    catalog.graphs = names
        .iter()
        .map(|name| NamedSpecGraph {
            graph: ember_core::mtp::SpecGraph::from_name(name)
                .unwrap_or_else(|| panic!("{name} is a valid speculative shape")),
            device_prefix: name.starts_with("packed-"),
            name: name.clone(),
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
    world_serving(rank, matrix_catalog(lanes), lanes * 8, world)
}

pub(super) fn world_serving(
    rank: usize,
    catalog: crate::mtp_serve::SpeculativeCatalog,
    max_verification_tokens: usize,
    world: &Arc<crate::rank_group::RankWorld>,
) -> Serving {
    let mut serving = replay_serving(false, &[], false);
    serving.contracts = matrix_contracts();
    serving.mtp = true;
    serving.mtp_catalog = Some(catalog.clone());
    serving.mtp_policy = crate::mtp_serve::VerificationPolicy {
        adaptive: true,
        alpha: 0.6,
        max_verification_tokens,
        ..mtp_seam_policy(&catalog)
    };
    serving.mtp_costs.cohort_mask_limit = usize::MAX;
    let mut costs = crate::mtp_serve::RoundCosts::new().with_ttl(Duration::MAX);
    for named in catalog.graphs() {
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
pub(super) fn matrix_lane(slot: usize, committed: bool) -> Live {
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

pub(super) type LaunchLog = Arc<Mutex<Vec<(u64, u64, String)>>>;

pub(super) fn rank_hooks(
    world: &Arc<crate::rank_group::RankWorld>,
    rank: usize,
    log: &LaunchLog,
) -> Hooks {
    Hooks {
        world: Arc::clone(world),
        rank,
        ordinal: 0,
        launches: Arc::clone(log),
        prefill_delay: Duration::ZERO,
        decode_delay: Arc::new(|_| Duration::ZERO),
        refuse_next_state: std::cell::Cell::new(false),
        perturbation: None,
        perturb_calls: std::cell::Cell::new(0),
        perturb_fired: Arc::new(AtomicBool::new(false)),
    }
}

fn run_rank(
    world: Arc<crate::rank_group::RankWorld>,
    ready: &Barrier,
    rank: usize,
    lanes: usize,
    boundary: Boundary,
    control: bool,
    staged: bool,
) -> RankRun {
    let log = Arc::new(Mutex::new(Vec::new()));
    let hooks = rank_hooks(&world, rank, &log);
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
        // The board times peer arrival, not construction of another rank's lanes.
        ready.wait();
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
    let ready = Barrier::new(4);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|rank| {
                let world = Arc::clone(&world);
                let ready = &ready;
                scope.spawn(move || run_rank(world, ready, rank, lanes, boundary, control, staged))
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

/// What one rank saw at the split boundary of
/// [`a_pipelining_split_on_a_package_without_dense_graphs_keeps_the_lane`].
#[derive(Debug)]
struct SplitRun {
    paired: Vec<String>,
    finished: Vec<String>,
    survivor_out: (usize, usize),
    sidecar: bool,
    graphs: Vec<String>,
    degraded: u64,
    by_reason: [u64; 4],
    /// The surviving lane's request-record stamp.
    stamp: (u32, Option<crate::rank_group::DegradeReason>),
}

fn run_split_rank(world: Arc<crate::rank_group::RankWorld>, rank: usize) -> SplitRun {
    let log: LaunchLog = Arc::new(Mutex::new(Vec::new()));
    with_hooks(rank_hooks(&world, rank, &log), || {
        // The production package (`1a828e72`, exported `--mtp-only`): the
        // speculative catalog only, no `decode`/`decodeN` graph.
        let catalog = catalog_of(&[
            "speculative2x1".to_string(),
            "packed-speculative1x8-drafts7-tokens8".to_string(),
            "packed-speculative2x8-drafts7-tokens16".to_string(),
        ]);
        let mut serving = world_serving(rank, catalog, 16, &world);
        serving.contracts.model.graphs.clear();
        serving.dense_decode = false;
        // Two lanes share the wave (`lanes_at_admission 2`). The one at slot 0
        // finishes (server.log 6303-6306), and the survivor at slot 1 is a
        // lone speculative lane at the next boundary.
        let mut lives = vec![matrix_lane(0, true), matrix_lane(1, true)];
        serving
            .submit_step_plan(&lives, &[], 1, false, &BTreeSet::new())
            .expect("the two-lane plan decides");
        let done = serving
            .decode_step_ready(&mut lives, 1)
            .expect("the two-lane boundary runs");
        assert!(done.is_empty(), "rank {rank}: {} lane(s) ended", done.len());
        let paired = dense_graphs(&log);
        lives.remove(0);
        log.lock().expect("launch log").clear();
        let before = lives[0].out.len();
        serving
            .submit_step_plan(&lives, &[], 2, false, &BTreeSet::new())
            .expect("the boundary plan decides");
        // Pipelining is decided from rank-local facts. Ranks 0 and 1 vote the
        // pipelined round, ranks 2 and 3 the serial one (line 6307).
        crate::serve::sim4::arm_pipeline_intent(rank < 2);
        let done = serving
            .decode_step_ready(&mut lives, 2)
            .expect("the degraded boundary runs");
        SplitRun {
            paired,
            finished: done
                .iter()
                .map(|lane| {
                    lane.failure
                        .as_ref()
                        .map_or_else(|| "finished".to_string(), |error| format!("{error:#}"))
                })
                .collect(),
            survivor_out: (before, lives.first().map_or(0, |lane| lane.out.len())),
            sidecar: lives.first().is_some_and(|lane| lane.mtp.is_some()),
            graphs: dense_graphs(&log),
            degraded: serving.metrics.gate_degraded_total,
            by_reason: serving.metrics.gate_degraded_by_reason,
            stamp: lives.first().map_or((0, None), |lane| {
                (
                    lane.per_request.gate_degrades,
                    lane.per_request.gate_degrade_reason,
                )
            }),
        }
    })
}

/// #998 c53032 (`requests.jsonl:683`, `server.log` 6303-6311): on a package
/// with no dense decode graphs, four ranks split on whether a lone lane's
/// round was pipelined. The agreement degrades, which on a dense package
/// demotes the lane to the dense step. Here there is no dense step: the
/// demoted lane reached the width-one cover with no sidecar and finished with
/// the stranded-lane error, which the client saw as `internal_error` after
/// 300 tokens. The degrade must step the lane on the width-one cover with its
/// sidecar, and the request must keep going.
#[test]
fn a_pipelining_split_on_a_package_without_dense_graphs_keeps_the_lane() {
    let world =
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(10))
            .expect("a four-rank world");
    let runs: Vec<SplitRun> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|rank| {
                let world = Arc::clone(&world);
                scope.spawn(move || run_split_rank(world, rank))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a split rank"))
            .collect()
    });
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
    for (rank, run) in runs.iter().enumerate() {
        assert_eq!(
            run.paired,
            ["packed-speculative2x8-drafts7-tokens16"],
            "rank {rank} did not run the two-lane round: {run:?}"
        );
        assert!(
            run.finished.is_empty(),
            "rank {rank} ended the lane: {run:?}"
        );
        assert_eq!(
            run.survivor_out.1,
            run.survivor_out.0 + 1,
            "rank {rank} did not step the lane: {run:?}"
        );
        assert!(run.sidecar, "rank {rank} dropped the sidecar: {run:?}");
        assert_eq!(
            run.graphs,
            ["speculative2x1"],
            "rank {rank} did not run the width-one cover: {run:?}"
        );
        assert_eq!(run.degraded, u64::from(rank == 0), "rank {rank}: {run:?}");
        // Counted by reason on the leader; every rank stamps the lane.
        let expected = if rank == 0 { [1, 0, 0, 0] } else { [0; 4] };
        assert_eq!(run.by_reason, expected, "rank {rank}: {run:?}");
        assert_eq!(
            run.stamp,
            (1, Some(crate::rank_group::DegradeReason::PipelineSplit)),
            "rank {rank}: {run:?}"
        );
    }
}

/// What one rank decided at the boundary of
/// [`a_join_sampled_on_one_rank_does_not_split_the_pipelining_vote`].
#[derive(Debug, PartialEq)]
struct JoinRun {
    world_join_pending: bool,
    refusal: Option<QueueRefusal>,
}

fn run_join_sample_rank(
    world: &Arc<crate::rank_group::RankWorld>,
    admission: &crate::continuous::WorldAdmission,
    ready: &std::sync::Barrier,
    rank: usize,
) -> JoinRun {
    let catalog = catalog_of(&["packed-speculative1x8-drafts7-tokens8".to_string()]);
    let mut serving = world_serving(rank, catalog, 8, world);
    // One slot, held by the lone lane: a join waits at the boundary.
    serving.max_batch = 1;
    let mut lives = vec![matrix_lane(0, true)];
    admission.enter_wave(rank, 1).expect("rank enters");
    admission.set_live(rank, 1);
    ready.wait();
    // The front announces (or not) between the two barriers.
    ready.wait();
    // The pre-boundary sample is rank-local: rank 2 read the front's live
    // counter after the announcement, its peers before it (#998 c53032).
    serving.admission_join_active = rank == 2;
    let mut held = std::collections::VecDeque::new();
    let mut joining = Vec::new();
    let mut deferred = DeferredWave::default();
    let ctx = WaveAdmissionContext {
        admission,
        rank,
        wave: 2,
    };
    let mut step = 0u64;
    let mut admitted_here = 0usize;
    let mut oldest_admitted = None;
    let mut first_error = None;
    serving
        .continuous_boundary(
            &mut held,
            &mut lives,
            &mut joining,
            &mut deferred,
            &ctx,
            &mut step,
            &mut admitted_here,
            &mut oldest_admitted,
            &mut first_error,
        )
        .unwrap_or_else(|error| panic!("rank {rank}: {error:#}"));
    assert!(first_error.is_none(), "rank {rank}: {first_error:#?}");
    assert_eq!(admitted_here, 0, "rank {rank}: no slot for the join");
    // The refusal production votes: past the CPU replay's own refusal.
    crate::serve::sim4::set_replay_votes_pipeline(true);
    let refusal = serving.spec_pipeline_refusal(&lives);
    crate::serve::sim4::set_replay_votes_pipeline(false);
    JoinRun {
        world_join_pending: serving.world_join_pending,
        refusal,
    }
}

/// #998 cause (a): `spec_pipeline_refusal` refused `JoinPending` from
/// `admission_join_active`, a sample each rank took of the front's counter
/// before the boundary. One rank that sampled an announcement its peers had
/// not yet seen refused the pipelined round alone, and the vote split.
///
/// Four ranks cross a real continuous boundary with rank 2's sample skewed.
/// With a join announced (and waiting: the lane holds the only slot) every
/// rank refuses `JoinPending`; with none, no rank does, rank 2 included.
#[test]
fn a_join_sampled_on_one_rank_does_not_split_the_pipelining_vote() {
    const RANKS: usize = 4;
    for announced in [true, false] {
        let world = crate::rank_group::RankWorld::with_gate_timeout(
            (0..RANKS as i32).collect(),
            Duration::from_secs(10),
        )
        .expect("a four-rank world");
        let admission =
            crate::continuous::WorldAdmission::with_timeout(RANKS, Duration::from_secs(10));
        admission
            .announce_initial(1, 1, &[false; RANKS])
            .expect("the initial wave");
        let ready = std::sync::Barrier::new(RANKS + 1);
        let runs: Vec<JoinRun> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..RANKS)
                .map(|rank| {
                    let (world, admission, ready) = (&world, &admission, &ready);
                    scope.spawn(move || run_join_sample_rank(world, admission, ready, rank))
                })
                .collect();
            ready.wait();
            if announced {
                assert!(
                    admission.announce_join(2, 1, &[false; RANKS]),
                    "a one-lane join is announced"
                );
            }
            ready.wait();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("a rank thread"))
                .collect()
        });
        assert_eq!(world.abort_reason(), None);
        for (rank, run) in runs.iter().enumerate() {
            assert_eq!(
                run.world_join_pending, announced,
                "announced={announced} rank {rank}: {runs:?}"
            );
            assert_eq!(
                run.refusal == Some(QueueRefusal::JoinPending),
                announced,
                "announced={announced} rank {rank}: {runs:?}"
            );
            assert_eq!(run, &runs[0], "announced={announced} rank {rank}: {runs:?}");
        }
    }
}
