//! Step (a) of the wide successor (#998 WIDE SUCCESSOR): the next boundary's
//! world plan agreed in the wide round's device window must decide exactly the
//! plan the boundary order decides, on every rank, and every window outcome
//! that agreed nothing usable must leave the decision to the boundary's fresh
//! board without widening the abort surface.
//!
//! The sessions are the 14 recorded four-lane rounds of
//! `fixtures/multilane-c33726-lanes4.tsv` under the C4 policy, on four real
//! `RankWorld` ranks. Each round commits the recorded per-slot outcome through
//! the sidecar's production `commit` and `apply_mtp_outcome`. No device runs.
use super::*;
use std::sync::{Arc, Barrier};
use std::time::Duration;

const GENERATION: u64 = 47;
/// Draft tokens offered in every recorded round; the recorded `accepted`
/// count takes a prefix of them.
const DRAFTS: [u32; 7] = [10, 11, 12, 13, 14, 15, 16];
const SAMPLE: u32 = 12;

/// One recorded round: the posted whole-round time and, per slot, the
/// accepted draft count.
struct Recorded {
    us: u64,
    accepted: [usize; 4],
}

fn recorded_rounds() -> Vec<Recorded> {
    let fixture = include_str!("../../../../../../fixtures/multilane-c33726-lanes4.tsv");
    fixture
        .lines()
        .filter(|line| !(line.starts_with('#') || line.starts_with("round\t") || line.is_empty()))
        .map(|line| {
            let fields: Vec<&str> = line.split('\t').collect();
            assert_eq!(fields.len(), 19, "fixture row: {line}");
            Recorded {
                us: fields[1].parse().expect("round time"),
                accepted: std::array::from_fn(|slot| {
                    fields[3 + 4 * slot + 3].parse().expect("accepted")
                }),
            }
        })
        .collect()
}

/// The C4 policy fixture of `c4_policy_votes_one_tight_graph_only_for_four_
/// lawful_lanes`, as one rank of a four-rank world.
fn c4_rank(rank: usize, world: &Arc<crate::rank_group::RankWorld>) -> Serving {
    let mut serving = wide_replay();
    let template = serving
        .mtp_catalog
        .as_ref()
        .expect("the fixture catalog")
        .graphs[0]
        .clone();
    serving
        .mtp_catalog
        .as_mut()
        .expect("the fixture catalog")
        .graphs = [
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
    serving.mtp_costs.c4_policy = true;
    serving.mtp_costs.cohort_mask_limit = DEFAULT_COHORT_MASK_LIMIT;
    serving.rank = rank;
    serving.generation = GENERATION;
    serving.world = true;
    serving.test_world = Some(Arc::clone(world));
    serving
}

/// The live lanes of one rank's wave and, per lane, its device model and the
/// seam graph its recorded rounds commit on.
struct Wave {
    lives: Vec<Live>,
    devices: Vec<Device>,
}

struct Device {
    lane: ember_core::mtp::DeviceLane,
    graph: ember_core::mtp::SpecGraph,
    name: String,
}

fn wave(budgets: [usize; 4]) -> Wave {
    let mut wave = Wave {
        lives: Vec::new(),
        devices: Vec::new(),
    };
    for (slot, budget) in budgets.into_iter().enumerate() {
        let (mut live, lane, plan) = mtp_advanced_live(41, 7, budget, &[]);
        live.slot = slot as i64;
        wave.lives.push(live);
        wave.devices.push(Device {
            lane,
            graph: plan.named.graph,
            name: plan.named.name.clone(),
        });
    }
    wave
}

impl Wave {
    /// Commit the recorded outcome of one round on every lane, in slot order.
    fn commit(&mut self, recorded: &Recorded, step: u64) {
        let tokenizer = wire_tokenizer();
        for (live, device) in self.lives.iter_mut().zip(&mut self.devices) {
            let slot = usize::try_from(live.slot).expect("a fixture slot");
            let sidecar = live.mtp.as_mut().expect("a speculative lane");
            let limits = sidecar.limits.clone();
            let record = device.lane.round(
                &device.graph,
                &limits,
                &DRAFTS,
                recorded.accepted[slot],
                SAMPLE,
            );
            let outcome = sidecar
                .commit(
                    &device.graph,
                    device.graph.width,
                    &record,
                    i64::from(SAMPLE),
                )
                .expect("the recorded round commits");
            apply_mtp_outcome(
                live,
                &outcome,
                &tokenizer,
                &mut Metrics::default(),
                step as i64,
                &device.name,
            )
            .expect("the committed round publishes");
        }
    }

    /// Retire the lanes that finished, returning their outputs.
    fn retire(&mut self) -> Vec<Output> {
        let mut done = Vec::new();
        let mut index = 0;
        while index < self.lives.len() {
            if self.lives[index].done {
                done.push(output(&self.lives.remove(index)));
                self.devices.remove(index);
            } else {
                index += 1;
            }
        }
        done
    }
}

/// The plan's launch decision: the wide partition (graphs, groups, lengths,
/// submitted rows), the legacy round, the fallback request and the lane set.
///
/// `CohortPlan::device_window` is the planner-summary marker a window or
/// projected decision carries, not a launch input, so it is excluded: the
/// same plan may be priced in the window (marker true) or at the boundary
/// (marker false), and that is not a changed decision. A
/// `RoundPlan`'s `probe` and `ledger_decision` are measurement fields its
/// `PartialEq` ignores for the same reason: a window plan priced before round
/// k's sample can still name the same graph and lengths after it.
fn decision(plan: &crate::launch_plan::StepPlan) -> String {
    let wide = plan
        .wide_round
        .as_ref()
        .map(|wide| {
            let groups: Vec<String> = wide
                .groups
                .iter()
                .map(|group| match group.spec.as_ref() {
                    Some(spec) => format!(
                        "{:?} {:?} {:?} lengths {:?} submitted {:?} rows {} prefix {}",
                        group.kind,
                        group.lanes,
                        spec.named.name,
                        spec.lengths,
                        spec.submitted,
                        spec.total_rows,
                        spec.named.device_prefix,
                    ),
                    None => format!("{:?} {:?}", group.kind, group.lanes),
                })
                .collect();
            format!(
                "{{{:?} {:?} priced {} trace {:?}}}",
                wide.lanes, groups, wide.priced, wide.pricing_trace,
            )
        })
        .unwrap_or_else(|| "None".to_string());
    format!(
        "step {} lanes {:?} retire {:?} fallback {} wide {wide} legacy {:?} failure {:?}",
        plan.step, plan.lanes, plan.retire, plan.fallback_round, plan.legacy_round, plan.failure,
    )
}

/// Step (a)'s window work. The predicate is `decode_cohort_plan`'s
/// `staged_next` on the installed plan.
fn window(serving: &mut Serving, lanes: &mut [Live], step: u64) {
    window_wave(serving, lanes, &[], step);
}

/// [`window`] with the round's staged speculative lanes, so step (b) builds
/// the successor frame; with none it builds no frame. Returns whether the
/// window board ran, using the production [`Serving::wide_window_gate`] on
/// the installed plan, not a test-local predicate.
fn window_wave(
    serving: &mut Serving,
    lanes: &mut [Live],
    wave: &[crate::mtp_serve::ServingLane],
    step: u64,
) -> bool {
    let steady = serving
        .wide_round
        .as_ref()
        .is_some_and(|wide| serving.wide_window_gate(wide).0);
    serving.spec_next_step = Some(step + 1);
    if !steady {
        return false;
    }
    serving
        .prepare_wide_window(lanes, wave)
        .expect("the window board touches no device state");
    true
}

/// The C4 catalogue's graphs as staged contracts, so a rank builds real host
/// frames for the recorded rounds. With `counter`, every graph also stages
/// that host counter, which a window build would read before its commit.
fn with_frames(serving: &mut Serving, counter: Option<(&str, u64)>) {
    let names: Vec<String> = serving
        .mtp_catalog
        .as_ref()
        .expect("the fixture catalog")
        .graphs
        .iter()
        .map(|named| named.name.clone())
        .collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let (mut contracts, mut plan) = crate::contract_spec::measured_packed_gb202(&names);
    if let Some((counter, source)) = counter {
        for name in &names {
            crate::contract_spec::bind_counter(&mut contracts, &mut plan, name, counter, source);
        }
    }
    serving.contracts = contracts;
    serving.plan_override = Some(plan);
}

/// Stage round k as `stage_spec_wave` does when the installed plan is one
/// speculative group over every lane: the round's lanes with the graph's
/// commit lag, its sequence, and its host frame through `wave_frame`. Returns
/// the launched frame and report, the sequence, and the lanes.
fn stage(
    serving: &mut Serving,
    lives: &[Live],
) -> Option<(String, i64, Vec<crate::mtp_serve::ServingLane>)> {
    let plan = serving
        .wide_round
        .as_ref()
        .and_then(|wide| match wide.groups.as_slice() {
            [only]
                if only.kind != CohortKind::Dense
                    && only.lanes.iter().copied().eq(0..lives.len()) =>
            {
                only.spec.clone()
            }
            _ => None,
        })?;
    let mut lanes: Vec<crate::mtp_serve::ServingLane> = lives
        .iter()
        .map(|live| live.mtp.clone().expect("a speculative lane"))
        .collect();
    for &index in &plan.submitted {
        plan.named.apply_commit_lag(&mut lanes[index].limits);
    }
    let rows = serving
        .mtp_catalog
        .as_ref()
        .expect("the fixture catalog")
        .execution_rows_for(&plan.named);
    let seq = serving.wave_sequence(&lanes);
    let staged = serving
        .wave_frame(&plan, &lanes, lives, rows, seq)
        .expect("the fixture stages the round");
    serving.submission = seq;
    Some((format!("{staged:?}"), seq, lanes))
}

#[derive(Debug, Default, PartialEq)]
struct Session {
    decisions: Vec<String>,
    outputs: Vec<Output>,
    /// Every launched host frame and report, when the replay stages frames.
    frames: Vec<String>,
}

#[derive(Debug, Default)]
struct Witness {
    plan_seq: u64,
    /// Window boards run on a steady wide round.
    windows: usize,
    /// Boundaries that installed the window plan.
    reused: usize,
    /// Boundaries that held a window plan and took the fresh board instead.
    repaired: usize,
    /// Window-built frames the boundary launched, and ones it rebuilt.
    frames_reused: u64,
    frames_rebuilt: u64,
}

/// Replay the recorded rounds on one rank: the wave-start board, then per
/// round the window, the recorded commit, the leader's cost sample, the
/// retirement of finished lanes and the boundary board. With `frames`, each
/// round also stages its host frame at the boundary and the device record
/// carries the staged sequence.
fn replay(
    serving: &mut Serving,
    budgets: [usize; 4],
    frames: Option<Option<(&str, u64)>>,
    ready: &Barrier,
) -> (Session, Witness) {
    serving.measured_round_costs = crate::mtp_serve::RoundCosts::new().with_ttl(Duration::MAX);
    let mut lanes = wave(budgets);
    if let Some(counter) = frames {
        with_frames(serving, counter);
        // A frame stages each lane's page row; give every slot its own.
        for live in &mut lanes.lives {
            let base = 1 + 4 * live.slot as i32;
            live.pages = vec![base, base + 1, base + 2];
        }
    }
    let frames = frames.is_some();
    let mut session = Session::default();
    let mut witness = Witness::default();
    let mut step = 1;
    ready.wait();
    let plan = serving
        .submit_step_plan(&lanes.lives, &[], step, false, &Default::default())
        .expect("the wave-start board");
    session.decisions.push(decision(&plan));
    for recorded in recorded_rounds() {
        let staged = if frames {
            stage(serving, &lanes.lives)
        } else {
            None
        };
        let wave_lanes = staged.as_ref().map_or(&[][..], |(_, _, wave)| wave);
        witness.windows += usize::from(window_wave(serving, &mut lanes.lives, wave_lanes, step));
        if let Some((frame, seq, _)) = staged {
            session.frames.push(frame);
            for device in &mut lanes.devices {
                device.lane.sequence = seq - 1;
            }
        }
        lanes.commit(&recorded, step);
        let graph = serving
            .wide_round
            .as_ref()
            .and_then(|wide| wide.groups[0].spec.as_ref())
            .map(|spec| spec.named.name.clone());
        if let Some(graph) = graph {
            serving
                .measured_round_costs
                .observe(&graph, recorded.us, 4, RoundKind::Steady);
        }
        session.outputs.extend(lanes.retire());
        if lanes.lives.is_empty() {
            break;
        }
        step += 1;
        let held = serving
            .prepared_step_plan
            .as_ref()
            .is_some_and(|prepared| prepared.window.is_some());
        let plan = serving
            .submit_step_plan(&lanes.lives, &[], step, false, &Default::default())
            .expect("the boundary board");
        if serving.spec_prepared_step_used {
            witness.reused += 1;
        } else {
            witness.repaired += usize::from(held);
            assert_eq!(serving.window_plan_us, 0, "a fresh board reports no window");
        }
        session.decisions.push(decision(&plan));
    }
    session.outputs.extend(lanes.lives.iter().map(output));
    witness.plan_seq = serving.plan_seq;
    witness.frames_reused = serving.wide_stage.reused;
    witness.frames_rebuilt = serving.wide_stage.rebuilt;
    (session, witness)
}

type Output = (i64, Vec<u32>, usize, i64, bool);

fn output(live: &Live) -> Output {
    (
        live.slot,
        live.out.clone(),
        live.generated,
        live.pending,
        live.done,
    )
}

/// The first differing byte with a bounded window around it, so a failed
/// session comparison names the changed field instead of dumping two
/// multi-megabyte frames.
fn difference(expected: &str, actual: &str) -> String {
    let at = expected
        .chars()
        .zip(actual.chars())
        .position(|(left, right)| left != right)
        .unwrap_or_else(|| expected.len().min(actual.len()));
    let window = |text: &str| -> String {
        text.chars()
            .skip(at.saturating_sub(120))
            .take(360)
            .collect()
    };
    format!(
        "at char {at}\n  expected …{}…\n  actual   …{}…",
        window(expected),
        window(actual)
    )
}

/// Compare a replay session field by field: decisions, then committed
/// outputs, then staged frames.
fn assert_same_session(label: &str, expected: &Session, actual: &Session) {
    assert_eq!(
        actual.decisions.len(),
        expected.decisions.len(),
        "{label}: decision count"
    );
    for (index, (left, right)) in expected.decisions.iter().zip(&actual.decisions).enumerate() {
        if left != right {
            panic!("{label}: decision {index}\n{}", difference(left, right));
        }
    }
    assert_eq!(
        actual.outputs, expected.outputs,
        "{label}: committed outputs"
    );
    assert_eq!(
        actual.frames.len(),
        expected.frames.len(),
        "{label}: staged frame count"
    );
    for (index, (left, right)) in expected.frames.iter().zip(&actual.frames).enumerate() {
        if left != right {
            panic!("{label}: frame {index}\n{}", difference(left, right));
        }
    }
}

fn world(timeout: Duration) -> Arc<crate::rank_group::RankWorld> {
    crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], timeout).unwrap()
}

/// Run `body` on four ranks of one world and return each rank's answer.
/// Wait on `ready` after constructing the rank's full fixture: the first
/// board's deadline should measure missing reports, not setup on a peer.
fn four_ranks<T: Send>(
    world: &Arc<crate::rank_group::RankWorld>,
    body: impl Fn(usize, &mut Serving, &Barrier) -> T + Sync,
) -> Vec<T> {
    let ready = Barrier::new(4);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|rank| {
                let body = &body;
                let ready = &ready;
                scope.spawn(move || body(rank, &mut c4_rank(rank, world), ready))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread"))
            .collect()
    })
}

/// Slot 2's budget ends inside the run, so the session covers a reused
/// window plan, a window plan whose lane finished inside its round, a
/// ceiling that shrinks below the carried length, and the three-lane
/// remainder that has no wide round.
const BUDGETS: [usize; 4] = [400, 400, 30, 400];

/// The window board decides the world's plan on every rank, and the committed
/// lanes are bit-identical.
#[test]
fn the_window_board_decides_the_recorded_c4_session_on_every_rank() {
    let world = world(Duration::from_secs(5));
    let runs = four_ranks(&world, |_, s, ready| replay(s, BUDGETS, None, ready));
    assert!(world.abort_reason().is_none() && !world.gate().is_aborted());
    let (rank0, rank0_witness) = &runs[0];
    assert_eq!(
        rank0.decisions.len(),
        15,
        "the wave start and 14 boundaries"
    );
    assert!(
        rank0.decisions.iter().any(|d| d.contains("wide {")),
        "the session runs C4 wide rounds"
    );
    assert!(
        rank0.decisions.iter().any(|d| d.contains("wide None")),
        "and the three-lane remainder"
    );
    for (rank, (session, witness)) in runs.iter().enumerate() {
        assert_same_session(
            &format!("rank {rank} follows the world's plan"),
            rank0,
            session,
        );
        assert!(
            witness.reused >= 3,
            "rank {rank} reused {} window plans",
            witness.reused
        );
        assert!(
            witness.repaired >= 1,
            "rank {rank}: a window plan the commit outdated is repaired"
        );
        assert_eq!(witness.plan_seq, rank0_witness.plan_seq, "one key per rank");
    }
}

type Rank = (Session, Witness);

/// The recorded C4 session staging frames on four ranks; every world ends
/// without an abort, and every rank's session (decisions, outputs, launched
/// frames) is rank 0's.
fn frame_sessions(counter: Option<(&str, u64)>) -> Vec<Rank> {
    let world = world(Duration::from_secs(5));
    let runs = four_ranks(&world, |_, s, ready| {
        replay(s, BUDGETS, Some(counter), ready)
    });
    assert!(world.abort_reason().is_none() && !world.gate().is_aborted());
    let rank0 = &runs[0].0;
    assert!(
        rank0.frames.len() >= 4,
        "the session stages {} wide rounds",
        rank0.frames.len()
    );
    for (rank, (session, _)) in runs.iter().enumerate() {
        assert_same_session(
            &format!("rank {rank} stages the world's frames"),
            rank0,
            session,
        );
    }
    runs
}

/// Step (b): the boundary launches the frame its window built from the
/// pre-commit lanes. The recorded commits move every lane's position and
/// pending token between the two builds; slot 2's finish and the three-lane
/// remainder move the key, so the session also covers the rebuild.
#[test]
fn the_window_frame_is_the_boundary_frame_on_the_recorded_c4_session() {
    let runs = frame_sessions(None);
    for (rank, (_, witness)) in runs.iter().enumerate() {
        assert!(
            witness.frames_reused >= 3,
            "rank {rank} launched {} window frames",
            witness.frames_reused
        );
        assert!(
            witness.frames_rebuilt >= 1,
            "rank {rank}: a window frame whose key moved is rebuilt"
        );
    }
}

/// A graph that stages the committed position or the pending token is never
/// built in the window: the boundary builds every frame.
#[test]
fn a_graph_that_stages_a_counter_is_built_at_the_boundary_on_every_rank() {
    for counter in [("consumed_tokens", 19), ("pending_token_ids", 8)] {
        let runs = frame_sessions(Some(counter));
        for (rank, (_, witness)) in runs.iter().enumerate() {
            assert_eq!(witness.frames_reused, 0, "rank {rank}: {counter:?}");
        }
    }
}

/// An eligible four-lane wave uses the C4 policy's floor the boundary already
/// prices with. The boundary has admitted four lanes since the C4 policy
/// landed; a window that read the historical eight-lane floor ran on 0 % of
/// C4 rounds (c63896/c63998).
#[test]
fn the_c4_window_gate_uses_the_eligible_wave_s_floor() {
    let world = world(Duration::from_secs(5));
    let answers = four_ranks(&world, |_, s, ready| {
        let mut lanes = wave(BUDGETS);
        ready.wait();
        let plan = s
            .submit_step_plan(&lanes.lives, &[], 1, false, &Default::default())
            .expect("the wave-start board");
        let wide = plan
            .wide_round
            .as_ref()
            .expect("the C4 wave prices a wide round");
        let gate = s.wide_window_gate(wide);
        assert_eq!(gate, (true, 4), "the C4 policy's floor");
        // Reprice at a fresh board. A pinned lane must prevent C4 admission
        // there, not make one rank skip an already agreed collective.
        lanes.lives[0]
            .mtp
            .as_mut()
            .expect("a speculative lane")
            .force_width_one = true;
        let pinned = s
            .submit_step_plan(&lanes.lives, &[], 2, false, &Default::default())
            .expect("the pinned boundary decides");
        assert!(pinned.wide_round.is_none());
        gate
    });
    assert!(answers.iter().all(|answer| answer == &answers[0]));
    assert!(world.abort_reason().is_none() && !world.gate().is_aborted());
}

/// The recorded four-lane session as one deterministic simulator run: every
/// rank reports the same counts of window boards, reused plans, repaired
/// plans, reused frames and rebuilt frames.
#[test]
fn the_recorded_c4_session_reports_its_deterministic_window_counts() {
    let runs = frame_sessions(None);
    let rounds = runs[0].0.frames.len();
    assert_eq!(
        rounds, 5,
        "five four-lane rounds before the three-lane remainder"
    );
    let counts = |witness: &Witness| {
        (
            witness.windows,
            witness.reused,
            witness.repaired,
            witness.frames_reused,
            witness.frames_rebuilt,
        )
    };
    let expected = counts(&runs[0].1);
    // Five window boards, three installed plans, two repairs (the ceiling that
    // shrinks inside the round and the lane that finishes inside it), three
    // reused frames and one rebuild (the finish moves the key).
    assert_eq!(
        expected,
        (5, 3, 2, 3, 1),
        "the recorded C4 session's window counts"
    );
    for (rank, (_, witness)) in runs.iter().enumerate() {
        assert_eq!(counts(witness), expected, "rank {rank} counts the window");
    }
    eprintln!(
        "C4 SIM4 window counts: wide_rounds={rounds} window_boards={} \
         plans_reused={} plans_repaired={} frames_reused={} frames_rebuilt={}",
        expected.0, expected.1, expected.2, expected.3, expected.4,
    );
}

/// A boundary that adopts a joiner never takes the window plan; every rank
/// takes the fresh board with the next key.
#[test]
fn a_joining_boundary_takes_the_fresh_board_on_every_rank() {
    let world = world(Duration::from_secs(5));
    let answers = four_ranks(&world, |_, s, ready| {
        let mut lanes = wave(BUDGETS);
        ready.wait();
        s.submit_step_plan(&lanes.lives, &[], 1, false, &Default::default())
            .unwrap();
        window(s, &mut lanes.lives, 1);
        assert!(s.prepared_step_plan.is_some(), "the window agreed a plan");
        lanes.commit(&recorded_rounds()[0], 1);
        lanes.devices.pop();
        let joiner = lanes.lives.pop().unwrap();
        let plan = s
            .submit_step_plan(
                &lanes.lives,
                std::slice::from_ref(&joiner),
                2,
                false,
                &Default::default(),
            )
            .unwrap();
        assert!(!s.spec_prepared_step_used);
        assert_eq!(s.window_plan_us, 0);
        (decision(&plan), s.plan_seq)
    });
    assert!(answers.iter().all(|answer| answer == &answers[0]));
    assert!(world.abort_reason().is_none());
}

/// Page exhaustion at the previous boundary leaves the window report without
/// a wide round, so the window plan is discarded on every rank and the
/// boundary decides.
#[test]
fn page_exhaustion_discards_the_window_plan_on_every_rank() {
    let world = world(Duration::from_secs(5));
    let answers = four_ranks(&world, |_, s, ready| {
        let mut lanes = wave(BUDGETS);
        ready.wait();
        s.submit_step_plan(&lanes.lives, &[], 1, false, &Default::default())
            .unwrap();
        s.spec_next_pool = std::collections::BTreeSet::from([1]);
        window(s, &mut lanes.lives, 1);
        assert!(s.prepared_step_plan.is_none());
        assert_eq!(s.window_discards, 1);
        lanes.commit(&recorded_rounds()[0], 1);
        let pool = s.spec_next_pool.clone();
        let plan = s
            .submit_step_plan(&lanes.lives, &[], 2, false, &pool)
            .unwrap();
        assert!(!s.spec_prepared_step_used);
        (decision(&plan), s.plan_seq)
    });
    assert!(answers.iter().all(|answer| answer == &answers[0]));
    assert_eq!(answers[0].1, 3, "start, window and boundary keys");
    assert!(world.abort_reason().is_none());
}

/// A window board whose reports disagree carries a typed refusal. Every rank
/// discards it; the boundary's fresh board refuses the step again, typed and
/// before any launch, and the world is not aborted.
#[test]
fn a_refused_window_plan_is_refused_again_at_the_boundary_and_not_raised_in_flight() {
    let world = world(Duration::from_secs(5));
    let answers = four_ranks(&world, |rank, s, ready| {
        // Rank 1 holds a different ceiling for slot 1: the wide state check
        // refuses the window board and every later board of this wave. The
        // lane stays live through the first commit (5 of 7 tokens), so the
        // boundary is steady; a lane that finished there would take the
        // fallback board instead (`LaneReport::finished`).
        let budgets = if rank == 1 {
            [400, 7, 400, 400]
        } else {
            [400, 400, 400, 400]
        };
        let mut lanes = wave(budgets);
        // Install the leader's steady C4 plan so the window board runs; its
        // reports then disagree on slot 3.
        let leader = wave(BUDGETS);
        let report =
            c4_rank(0, &world).plan_report(&leader.lives, &[], 1, false, &Default::default());
        s.wide_round = crate::launch_plan::plan_step(&[report]).wide_round;
        ready.wait();
        window(s, &mut lanes.lives, 1);
        assert!(s.prepared_step_plan.is_none());
        assert_eq!(s.window_discards, 1, "rank {rank} discards the refusal");
        lanes.commit(&recorded_rounds()[0], 1);
        assert!(
            lanes.lives.iter().all(|lane| !lane.done),
            "a steady boundary"
        );
        let boundary = s
            .submit_step_plan(&lanes.lives, &[], 2, false, &Default::default())
            .expect_err("the fresh board refuses the wave again");
        (
            boundary
                .downcast_ref::<crate::launch_plan::StepFailure>()
                .cloned(),
            s.plan_seq,
        )
    });
    assert!(
        matches!(
            answers[0].0,
            Some(crate::launch_plan::StepFailure::WideState { rank: 1 })
        ),
        "a typed wide-state refusal naming rank 1: {:?}",
        answers[0].0
    );
    assert!(answers.iter().all(|answer| answer == &answers[0]));
    assert!(world.abort_reason().is_none() && !world.gate().is_aborted());
}

/// A rank that reaches the window board after its peers timed out reads the
/// same failure record they did, never a plan. Every rank discards and the
/// leader's fallback projection runs; the boundary's fresh board takes the
/// next key on every rank and decides that plan. The world is not aborted.
#[test]
fn a_window_board_timeout_is_discarded_on_every_rank_and_the_boundary_decides() {
    let reference_world = world(Duration::from_secs(5));
    let reference = four_ranks(&reference_world, |_, s, ready| {
        let mut lanes = wave(BUDGETS);
        ready.wait();
        s.submit_step_plan(&lanes.lives, &[], 1, false, &Default::default())
            .unwrap();
        // The fallback a window discard installs is this projection call, with
        // the next-boundary key the boundary sets before its decode step.
        s.spec_next_step = Some(2);
        s.spec_next_pool.clear();
        s.prepare_wide_successor(&lanes.lives);
        let projected = projected(s);
        lanes.commit(&recorded_rounds()[0], 1);
        let plan = s
            .submit_step_plan(&lanes.lives, &[], 2, false, &Default::default())
            .unwrap();
        (decision(&plan), projected)
    });
    // Only the window board with rank 3 missing is allowed to expire.
    let late = LatePlanRank::default();
    let on_world = world(Duration::from_secs(30));
    let answers = four_ranks(&on_world, |rank, s, ready| {
        let mut lanes = wave(BUDGETS);
        ready.wait();
        s.submit_step_plan(&lanes.lives, &[], 1, false, &Default::default())
            .unwrap();
        if rank == 3 {
            late.expire(&on_world, s.plan_seq + 1, rank);
        }
        window(s, &mut lanes.lives, 1);
        if rank != 3 {
            late.peer_returned();
        }
        assert!(s.prepared_step_plan.is_none(), "rank {rank} holds no plan");
        assert_eq!(s.window_discards, 1, "rank {rank} discarded the window");
        let projected = projected(s);
        lanes.commit(&recorded_rounds()[0], 1);
        let plan = s
            .submit_step_plan(&lanes.lives, &[], 2, false, &Default::default())
            .expect("the boundary's fresh board decides");
        assert!(!s.spec_prepared_step_used);
        (decision(&plan), projected, s.plan_seq)
    });
    assert!(on_world.abort_reason().is_none() && !on_world.gate().is_aborted());
    assert!(
        reference[0].1.is_some(),
        "the leader projects the fallback successor"
    );
    for (rank, (decided, projected, plan_seq)) in answers.iter().enumerate() {
        assert_eq!(
            (decided, projected),
            (&reference[rank].0, &reference[rank].1),
            "rank {rank} projects and decides the fallback plan"
        );
        assert_eq!(*plan_seq, 3, "rank {rank}: start, window and boundary keys");
    }
}

/// The leader's projected successor: generation, step and plan.
fn projected(serving: &Serving) -> Option<String> {
    serving
        .projected_wide
        .as_ref()
        .map(|(generation, step, plan)| format!("{generation} {step} {plan:?}"))
}

/// Every client hangs up while round 1 is on the device; ranks 1 to 3 see it
/// at round 1's publication, rank 0 a round later (#998 c57006: the C8 boot
/// that wedged at the end of its cell). The window plan for boundary 2 was
/// agreed before any rank saw the hang-up, so every rank installs it and
/// takes no key; the gone lanes launch round 2 with their peers, the round-2
/// window board carries the retirement, and boundary 3 retires every lane as
/// a client event on every rank, at the same key.
///
/// Fails before the fix: the observing ranks marked the lanes done, refused
/// the window plan and took a fresh board at key 3 while rank 0 installed it,
/// so the ranks' key sequences split by one.
#[test]
fn a_hangup_one_rank_sees_a_round_late_keeps_one_key_sequence() {
    let world = world(Duration::from_secs(2));
    let hang_up = |s: &mut Serving, lives: &mut [Live]| {
        for live in lives {
            let gone = anyhow::Error::new(ClientGone);
            assert!(cancel_gone_lane(live, &gone, &mut Metrics::default()));
            s.hold_window_hangup(live);
        }
    };
    let answers = four_ranks(&world, |rank, s, ready| {
        let mut lanes = wave(BUDGETS);
        ready.wait();
        s.submit_step_plan(&lanes.lives, &[], 1, false, &Default::default())
            .unwrap();
        window(s, &mut lanes.lives, 1);
        assert!(s.prepared_step_plan.is_some(), "the window agreed a plan");
        lanes.commit(&recorded_rounds()[0], 1);
        if rank != 0 {
            hang_up(s, &mut lanes.lives);
            assert!(
                lanes.lives.iter().all(|live| live.gone && !live.done),
                "rank {rank} holds the gone lanes in the launch set"
            );
        }
        s.submit_step_plan(&lanes.lives, &[], 2, false, &Default::default())
            .expect("boundary 2");
        let installed = s.spec_prepared_step_used;
        window(s, &mut lanes.lives, 2);
        lanes.commit(&recorded_rounds()[1], 2);
        // `apply_mtp_commit` re-applies the hold after every commit.
        for live in &mut lanes.lives {
            s.hold_window_hangup(live);
        }
        if rank == 0 {
            hang_up(s, &mut lanes.lives);
        }
        let plan = s
            .submit_step_plan(&lanes.lives, &[], 3, false, &Default::default())
            .expect("boundary 3");
        let retired: Vec<_> = lanes
            .lives
            .iter()
            .map(|live| plan.retire_reason(live.slot))
            .collect();
        (installed, decision(&plan), retired, s.plan_seq)
    });
    assert!(world.abort_reason().is_none() && !world.gate().is_aborted());
    let (installed, _, retired, plan_seq) = &answers[0];
    assert!(installed, "every rank installs the window plan");
    assert!(
        retired
            .iter()
            .all(|reason| *reason == Some(crate::launch_plan::RetireReason::Client)),
        "boundary 3 retires every lane as a client event: {retired:?}"
    );
    assert_eq!(*plan_seq, 4, "start, window 1, window 2 and boundary 3");
    for (rank, answer) in answers.iter().enumerate() {
        assert_eq!(answer, &answers[0], "rank {rank} follows the world");
    }
}

/// A lane a pending window plan holds after its client hung up
/// (`hold_window_hangup`: gone, not done) still launches with its peers at
/// this boundary, so growth funds its page exactly as a rank that has not
/// seen the hang-up yet does.
#[test]
fn pool_growth_funds_a_lane_the_window_plan_holds() {
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = 16;
    let pool = PagePool::new(2);
    serving.kv_pool = Some(pool.clone());
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.pending = 0;
    lane.ids = vec![1; 16].into();
    lane.steps = 15; // the 32nd token crosses into page 2
    let lease = pool.lease(1).expect("one admission page");
    lane.pages = lease.pages().iter().map(|page| *page as i32).collect();
    lane.pool_lease = Some(lease);
    lane.gone = true;
    let mut live = vec![lane];
    let exhausted = serving.grow_planned_decode_pages(&mut live);
    assert!(exhausted.is_empty());
    assert_eq!(live[0].pages.len(), 2, "the held lane grew its page");
}

/// Attach a pooled lease sized to `initial_pages` to every lane in `wave`.
fn attach_pool_leases(wave: &mut Wave, pool: &PagePool, initial_pages: usize) {
    for live in &mut wave.lives {
        let lease = pool.lease(initial_pages).expect("initial lane lease");
        live.pages = lease.pages().iter().map(|page| *page as i32).collect();
        live.pool_lease = Some(lease);
    }
}

/// Wide window page funding across four TP ranks: lanes crossing staggered
/// 16-token KV page boundaries over the 14 recorded C4 rounds fund every
/// predicted page in round k's device window from the world minimum, so
/// boundary `grow_planned_decode_pages` grows zero pages on steady rounds and
/// `wide_stage` suffers zero page-edge frame rebuilds on every rank.
#[test]
fn wide_window_funds_predicted_pages_across_four_ranks_with_zero_frame_rebuilds() {
    let world = world(Duration::from_secs(5));
    let runs = four_ranks(&world, |rank, s, ready| {
        with_frames(s, None);
        s.page_tokens = 16;
        let pool = PagePool::new(64);
        s.kv_pool = Some(pool.clone());
        let mut lanes = wave([400, 400, 400, 400]);
        attach_pool_leases(&mut lanes, &pool, 4);
        let mut step = 1u64;
        let mut boundary_grown = 0usize;
        let mut frames = Vec::new();
        ready.wait();
        s.submit_step_plan(&lanes.lives, &[], step, false, &Default::default())
            .expect("wave-start board");
        for recorded in recorded_rounds() {
            let staged = stage(s, &lanes.lives);
            let wave_lanes = staged.as_ref().map_or(&[][..], |(_, _, w)| w);
            window_wave(s, &mut lanes.lives, wave_lanes, step);
            if let Some((frame, seq, _)) = staged {
                frames.push(frame);
                for device in &mut lanes.devices {
                    device.lane.sequence = seq - 1;
                }
            }
            lanes.commit(&recorded, step);
            let pages_before: usize = lanes.lives.iter().map(|l| l.pages.len()).sum();
            let exhausted = s.grow_planned_decode_pages(&mut lanes.lives);
            assert!(exhausted.is_empty(), "rank {rank}: no page exhaustion");
            let pages_after: usize = lanes.lives.iter().map(|l| l.pages.len()).sum();
            boundary_grown += pages_after.saturating_sub(pages_before);
            step += 1;
            s.submit_step_plan(&lanes.lives, &[], step, false, &Default::default())
                .expect("next boundary board");
        }
        let final_pages: Vec<usize> = lanes.lives.iter().map(|l| l.pages.len()).collect();
        (
            frames,
            final_pages,
            boundary_grown,
            s.wide_stage.pages_funded,
            s.wide_stage.page_skips,
            s.wide_stage.reused,
            s.wide_stage.rebuilt,
        )
    });
    assert!(world.abort_reason().is_none());
    let (frames0, pages0, grown0, funded0, skips0, reused0, rebuilt0) = &runs[0];
    assert!(
        *funded0 >= 8,
        "four lanes crossing multiple 16-token boundaries must fund pages in the window (got {funded0})"
    );
    assert_eq!(
        *grown0, 0,
        "boundary grow_planned_decode_pages must grow 0 pages once window funding covers the 2-step horizon"
    );
    assert_eq!(
        *skips0, 0,
        "ample world pool must never skip window staging"
    );
    assert_eq!(
        *rebuilt0, 0,
        "zero page-edge window-frame rebuilds across all 14 rounds (reused={reused0})"
    );
    assert!(
        *reused0 >= 12,
        "steady rounds must reuse pre-built window frames (got {reused0})"
    );
    for (rank, run) in runs.iter().enumerate() {
        assert_eq!(
            (&run.0, &run.1, run.2, run.3, run.4, run.5, run.6),
            (frames0, pages0, *grown0, *funded0, *skips0, *reused0, *rebuilt0),
            "rank {rank} must match rank 0 identically"
        );
    }
}

/// When any single rank has fewer free pages than the wave's total two-step
/// deficit, the window board's world minimum (`free_pages`) prevents EVERY rank
/// from partially funding pages and skips the guaranteed-miss window frame
/// build cleanly without aborting the world.
#[test]
fn wide_window_skips_frame_build_when_world_minimum_cannot_fund_predicted_growth() {
    let world = world(Duration::from_secs(5));
    let runs = four_ranks(&world, |rank, s, ready| {
        with_frames(s, None);
        s.page_tokens = 16;
        // Ranks 0..=2 have ample free pages (64); rank 3 has 0 free pages
        // after leasing 3 initial pages x 4 lanes = 12 pages.
        let cap = if rank == 3 { 12 } else { 64 };
        let pool = PagePool::new(cap);
        s.kv_pool = Some(pool.clone());
        let mut lanes = wave([400, 400, 400, 400]);
        attach_pool_leases(&mut lanes, &pool, 3);
        ready.wait();
        s.submit_step_plan(&lanes.lives, &[], 1, false, &Default::default())
            .expect("wave-start board");
        let staged = stage(s, &lanes.lives).expect("round 1 stages");
        window_wave(s, &mut lanes.lives, &staged.2, 1);
        let lens: Vec<usize> = lanes.lives.iter().map(|l| l.pages.len()).collect();
        (
            lens,
            s.wide_stage.pages_funded,
            s.wide_stage.page_skips,
            s.wide_stage.reused,
            s.wide_stage.rebuilt,
        )
    });
    assert!(world.abort_reason().is_none());
    for (rank, (lens, funded, skips, _, _)) in runs.iter().enumerate() {
        assert_eq!(
            lens,
            &vec![3, 3, 3, 3],
            "rank {rank} must not partially grow pages when world minimum is short"
        );
        assert_eq!(*funded, 0, "rank {rank}: zero window pages funded");
        assert_eq!(
            *skips, 1,
            "rank {rank}: predicted unfunded growth skips wasted window frame build"
        );
    }
}

/// Strict KV hygiene clears new leases on the serving stream and must never
/// fund pages inside round k's device window.
#[test]
fn wide_window_strict_hygiene_does_not_fund_pages_in_flight() {
    let world = world(Duration::from_secs(5));
    let runs = four_ranks(&world, |_, s, ready| {
        with_frames(s, None);
        s.page_tokens = 16;
        s.hygiene = KvHygiene::Strict;
        let pool = PagePool::new(64);
        s.kv_pool = Some(pool.clone());
        let mut lanes = wave([400, 400, 400, 400]);
        attach_pool_leases(&mut lanes, &pool, 3);
        ready.wait();
        s.submit_step_plan(&lanes.lives, &[], 1, false, &Default::default())
            .expect("wave-start board");
        let staged = stage(s, &lanes.lives).expect("round 1 stages");
        window_wave(s, &mut lanes.lives, &staged.2, 1);
        let lens: Vec<usize> = lanes.lives.iter().map(|l| l.pages.len()).collect();
        (lens, s.wide_stage.pages_funded, s.wide_stage.page_skips)
    });
    assert!(world.abort_reason().is_none());
    for (rank, (lens, funded, skips)) in runs.iter().enumerate() {
        assert_eq!(
            lens,
            &vec![3, 3, 3, 3],
            "rank {rank}: strict hygiene must leave page growth for the boundary"
        );
        assert_eq!(*funded, 0);
        assert_eq!(*skips, 0);
    }
}

/// When any lane's `last_sequence` is ahead of `Serving::submission` (e.g. a
/// recently admitted MTP prefill ladder), `stage_window_frame` must key on
/// `spec_wave_sequence(self.submission, lanes)` so `wave_frame` hits the
/// prebuilt window frame instead of rebuilding on a sequence mismatch.
#[test]
fn wide_window_sequence_key_matches_lane_ahead_of_submission() {
    let world = world(Duration::from_secs(5));
    let runs = four_ranks(&world, |_, s, ready| {
        with_frames(s, None);
        let mut lanes = wave([400, 400, 400, 400]);
        for live in &mut lanes.lives {
            let base = 1 + 4 * live.slot as i32;
            live.pages = vec![base, base + 1, base + 2];
        }
        // Simulate a lane whose MTP prefill sequence sits ahead of `s.submission`.
        lanes.lives[2].mtp.as_mut().unwrap().lane.last_sequence = Some(25);
        ready.wait();
        s.submit_step_plan(&lanes.lives, &[], 1, false, &Default::default())
            .expect("wave-start board");
        let plan = s
            .wide_round
            .as_ref()
            .and_then(|w| w.groups[0].spec.as_ref())
            .cloned()
            .expect("wide spec plan");
        let wave_lanes: Vec<_> = lanes
            .lives
            .iter()
            .map(|l| l.mtp.clone().expect("sidecar"))
            .collect();
        // Deliberately leave `s.submission` behind lane 2's `last_sequence = 25`.
        s.submission = 5;
        window_wave(s, &mut lanes.lives, &wave_lanes, 1);
        let exec_rows = s
            .mtp_catalog
            .as_ref()
            .unwrap()
            .execution_rows_for(&plan.named);
        let next_seq = s.wave_sequence(&wave_lanes);
        assert_eq!(next_seq, 26);
        let _ = s
            .wave_frame(&plan, &wave_lanes, &lanes.lives, exec_rows, next_seq)
            .expect("wave_frame hits prebuilt window frame");
        (s.wide_stage.reused, s.wide_stage.rebuilt)
    });
    assert!(world.abort_reason().is_none());
    for (rank, &(reused, rebuilt)) in runs.iter().enumerate() {
        assert_eq!(reused, 1, "rank {rank}: must hit prebuilt window frame");
        assert_eq!(
            rebuilt, 0,
            "rank {rank}: must not rebuild on sequence mismatch"
        );
    }
}
