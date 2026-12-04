use super::*;
use std::sync::{Arc, Barrier};
use std::time::Duration;

const GENERATION: u64 = 47;
/// Draft tokens offered in every recorded round; the recorded `accepted`
/// count takes a prefix of them.
const DRAFTS: [u32; 7] = [10, 11, 12, 13, 14, 15, 16];
const SAMPLE: u32 = 12;

/// One rank of a four-rank world running the four-lane policy.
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
    fn commit(&mut self, accepted: &[usize; 4], step: u64) {
        let tokenizer = wire_tokenizer();
        for (live, device) in self.lives.iter_mut().zip(&mut self.devices) {
            let slot = usize::try_from(live.slot).expect("a fixture slot");
            let sidecar = live.mtp.as_mut().expect("a speculative lane");
            let limits = sidecar.limits.clone();
            let record = device.lane.round(
                &device.graph,
                &limits,
                &DRAFTS,
                accepted[slot],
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
fn window(serving: &mut Serving, lanes: &[Live], step: u64) {
    window_wave(serving, lanes, &[], step);
}

/// [`window`] with the round's staged speculative lanes, so step (b) builds
/// the successor frame; with none it builds no frame. Returns whether the
/// window board ran, using the production [`Serving::wide_window_gate`] on
/// the installed plan, not a test-local predicate.
fn window_wave(
    serving: &mut Serving,
    lanes: &[Live],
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
        window(s, &lanes.lives, 1);
        assert!(s.prepared_step_plan.is_some(), "the window agreed a plan");
        lanes.commit(&[2, 3, 2, 1], 1);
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
        window(s, &lanes.lives, 1);
        assert!(s.prepared_step_plan.is_none());
        assert_eq!(s.window_discards, 1);
        lanes.commit(&[2, 3, 2, 1], 1);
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
        window(s, &lanes.lives, 1);
        assert!(s.prepared_step_plan.is_none());
        assert_eq!(s.window_discards, 1, "rank {rank} discards the refusal");
        lanes.commit(&[2, 3, 2, 1], 1);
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
        lanes.commit(&[2, 3, 2, 1], 1);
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
        window(s, &lanes.lives, 1);
        if rank != 3 {
            late.peer_returned();
        }
        assert!(s.prepared_step_plan.is_none(), "rank {rank} holds no plan");
        assert_eq!(s.window_discards, 1, "rank {rank} discarded the window");
        let projected = projected(s);
        lanes.commit(&[2, 3, 2, 1], 1);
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
        window(s, &lanes.lives, 1);
        assert!(s.prepared_step_plan.is_some(), "the window agreed a plan");
        lanes.commit(&[2, 3, 2, 1], 1);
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
        window(s, &lanes.lives, 2);
        lanes.commit(&[1, 1, 2, 2], 2);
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
    lane.ids = vec![1; 16];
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
