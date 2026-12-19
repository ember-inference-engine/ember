//! The `continuous` tests, moved out of `continuous.rs` unchanged.
use super::*;
use std::sync::mpsc;
use std::sync::{Arc, Barrier};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LaunchKind {
    Prefill,
    Decode,
}

/// The fake rank's own bounded-prefill cadence. The serving path's turns
/// are plan-owned (`launch_plan::plan_work`); this double keeps the
/// membership tests' two-launch boundary without importing the planner.
const FAKE_JOIN_BUDGET_US: u64 = 200_000;

/// Which fake joiners advance one launch inside `budget_us`, starting at
/// `cursor` and wrapping. At least one lane always advances.
fn fake_prefill_turns(costs: &[u64], cursor: usize, budget_us: u64) -> Vec<usize> {
    if costs.is_empty() {
        return Vec::new();
    }
    let mut order = Vec::with_capacity(costs.len());
    let mut spent = 0u64;
    for turn in 0..costs.len() {
        let index = (cursor % costs.len() + turn) % costs.len();
        let cost = costs[index];
        if !order.is_empty() && spent.saturating_add(cost) > budget_us {
            break;
        }
        spent = spent.saturating_add(cost);
        order.push(index);
    }
    order
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Launch {
    rank: usize,
    step: u64,
    kind: LaunchKind,
    lanes: Vec<LaneKey>,
}

/// One fake rank's engine. It owns the lane set, a FIFO of admitted lanes
/// whose (fake) prefill needs `chunks` launches, and the set of tagged
/// lanes delivered by the front. Every launch is recorded in `trace`.
struct FakeRank {
    rank: usize,
    live: Vec<LaneKey>,
    joining: Vec<(LaneKey, usize)>,
    held: BTreeSet<LaneKey>,
    trace: Arc<Mutex<Vec<Launch>>>,
    outcomes: Vec<(LaneKey, Outcome)>,
    /// The first joining lane the next boundary tries, so a wide lane
    /// cannot starve the lanes behind it.
    cursor: usize,
}

impl FakeRank {
    fn new(rank: usize, trace: Arc<Mutex<Vec<Launch>>>) -> Self {
        Self {
            rank,
            live: Vec::new(),
            joining: Vec::new(),
            held: BTreeSet::new(),
            trace,
            outcomes: Vec::new(),
            cursor: 0,
        }
    }

    fn record(&self, step: u64, kind: LaunchKind, lanes: Vec<LaneKey>) {
        self.trace.lock().unwrap().push(Launch {
            rank: self.rank,
            step,
            kind,
            lanes,
        });
    }

    fn free(&self, max_batch: usize) -> usize {
        // A joining lane owns its physical row: the production boundary
        // appends `joining` to `lives` before it computes its free slots.
        max_batch.saturating_sub(self.live.len() + self.joining.len())
    }

    /// Every fake prefill chunk is a 1024-token launch, the measured
    /// joiner cap. Two fit the 200 ms boundary budget (178 ms).
    const CHUNK_COST_US: u64 = 89_000;

    /// One boundary iteration: finish the scripted lane, deliver the
    /// scripted arrivals, ask the coordinator, admit and confirm, then
    /// advance every admitted joiner the budget allows and one decode
    /// launch. When no lane decodes (`live` empty) the whole ladder of
    /// every joining lane runs at once, exactly as a wave would prefill.
    fn step(
        &mut self,
        world: &WorldAdmission,
        step: u64,
        max_batch: usize,
        finish: Option<LaneKey>,
        deliver: &[LaneKey],
        chunks: &std::collections::HashMap<LaneKey, usize>,
    ) -> Result<()> {
        if let Some(done) = finish {
            self.live.retain(|key| *key != done);
        }
        for key in deliver {
            self.held.insert(*key);
        }
        let decision = world.boundary(
            self.rank,
            step,
            self.free(max_batch),
            &self.held,
            Default::default(),
        )?;
        self.outcomes.clear();
        for key in &decision.admit {
            self.held.remove(key);
            let result = if chunks.contains_key(key) {
                Outcome::Admitted
            } else {
                Outcome::Refused
            };
            self.outcomes.push((*key, result));
            if result == Outcome::Admitted {
                let count = chunks.get(key).copied().unwrap_or(1).max(1);
                self.joining.push((*key, count));
            }
        }
        world.confirm(self.rank, step, &self.outcomes)?;
        self.prefill(step);
        if !self.live.is_empty() {
            self.record(step, LaunchKind::Decode, self.live.clone());
        }
        Ok(())
    }

    /// Advance the joining lanes: the whole set when the wave drained (no
    /// decode lane), otherwise `fake_prefill_turns`' budgeted turns.
    fn prefill(&mut self, step: u64) {
        if self.live.is_empty() {
            // A drained continuous server must not be slower than wave
            // mode: every admitted lane's whole ladder runs now.
            while !self.joining.is_empty() {
                let mut completed = Vec::new();
                for index in 0..self.joining.len() {
                    let key = self.joining[index].0;
                    self.record(step, LaunchKind::Prefill, vec![key]);
                    let (_, left) = &mut self.joining[index];
                    *left = left.saturating_sub(1);
                    if *left == 0 {
                        completed.push((index, key));
                    }
                }
                for (index, key) in completed.into_iter().rev() {
                    self.joining.remove(index);
                    self.live.push(key);
                }
            }
            self.cursor = 0;
            return;
        }
        let costs = vec![Self::CHUNK_COST_US; self.joining.len()];
        let turns = fake_prefill_turns(&costs, self.cursor, FAKE_JOIN_BUDGET_US);
        let original_len = self.joining.len();
        let mut completed = Vec::new();
        for index in &turns {
            let key = self.joining[*index].0;
            self.record(step, LaunchKind::Prefill, vec![key]);
            let (_, left) = &mut self.joining[*index];
            *left = left.saturating_sub(1);
            if *left == 0 {
                completed.push((*index, key));
            }
        }
        // `turns` wraps from a rotating cursor, so completed indices are
        // not ascending. Remove from the back of an ascending list or a
        // later removal reads past the shortened vector.
        completed.sort_by_key(|(index, _)| *index);
        for (index, key) in completed.into_iter().rev() {
            self.joining.remove(index);
            self.live.push(key);
        }
        self.cursor = match turns.last() {
            Some(last) if !self.joining.is_empty() => {
                ((last + 1) % original_len.max(1)).min(self.joining.len() - 1)
            }
            _ => 0,
        };
    }
}

fn keys(wave: u64, lanes: usize) -> Vec<LaneKey> {
    (0..lanes).map(|lane| LaneKey::new(wave, lane)).collect()
}

/// Publish a live lane on every fake rank: a join requires one on each.
fn set_live_all(world: &WorldAdmission) {
    for rank in 0..world.degree() {
        world.set_live(rank, 1);
    }
}

fn boundary_pair(
    world: &WorldAdmission,
    step: u64,
    free: usize,
    local0: &BTreeSet<LaneKey>,
    local1: &BTreeSet<LaneKey>,
) -> (Result<Decision>, Result<Decision>) {
    std::thread::scope(|scope| {
        let one = scope.spawn(|| world.boundary(0, step, free, local0, Default::default()));
        let other = world.boundary(1, step, free, local1, Default::default());
        (one.join().unwrap(), other)
    })
}

#[test]
fn any_decoder_is_agreed_across_ranks() {
    let world = WorldAdmission::new(2);
    let held = BTreeSet::new();
    std::thread::scope(|scope| {
        let arrive = |rank| {
            let peers = JoinPeers {
                decoding: rank == 1,
            };
            world.boundary(rank, 0, 1, &held, peers).unwrap().peers
        };
        let other = scope.spawn(move || arrive(1));
        let decision = arrive(0);
        assert_eq!(other.join().unwrap(), decision);
        assert!(decision.decoding);
    });
}

fn confirm_pair(
    world: &WorldAdmission,
    step: u64,
    r0: &[(LaneKey, Outcome)],
    r1: &[(LaneKey, Outcome)],
) -> (Result<Confirmation>, Result<Confirmation>) {
    std::thread::scope(|scope| {
        let one = scope.spawn(|| world.confirm(0, step, r0));
        let other = world.confirm(1, step, r1);
        (one.join().unwrap(), other)
    })
}

/// Run `degree` fake ranks over `steps` boundaries with scripted arrivals
/// and returns the launch trace per rank.
fn run(
    degree: usize,
    steps: u64,
    max_batch: usize,
    initial: Vec<LaneKey>,
    joins: Vec<(Vec<LaneKey>, u64)>, // (lanes, deliver_before_step)
    finish: Vec<(LaneKey, u64)>,
    chunks: std::collections::HashMap<LaneKey, usize>,
) -> (Vec<Vec<Launch>>, Arc<WorldAdmission>) {
    let world = Arc::new(WorldAdmission::with_timeout(
        degree,
        Duration::from_secs(10),
    ));
    let wave = initial[0].wave;
    world
        .announce_initial(wave, initial.len(), &vec![false; initial.len()])
        .expect("initial announcement");
    let trace = Arc::new(Mutex::new(Vec::new()));
    let (entered_tx, entered_rx) = mpsc::channel();
    let go = Arc::new(Barrier::new(degree + 1));
    let mut rank_threads = Vec::new();
    for rank in 0..degree {
        let world = Arc::clone(&world);
        let trace = Arc::clone(&trace);
        let go = Arc::clone(&go);
        let entered_tx = entered_tx.clone();
        let initial = initial.clone();
        let joins = joins.clone();
        let finish = finish.clone();
        let chunks = chunks.clone();
        rank_threads.push(std::thread::spawn(move || {
            let mut fake = FakeRank::new(rank, trace);
            let mut initial_keys = initial.clone();
            initial_keys.sort();
            fake.live = initial_keys;
            world.enter_wave(rank, wave).expect("enter initial wave");
            world.set_live(rank, initial.len().max(1));
            entered_tx.send(()).expect("entered");
            go.wait();
            for step in 0..steps {
                let deliver: Vec<LaneKey> = joins
                    .iter()
                    .filter(|(_, at)| *at == step)
                    .flat_map(|(lanes, _)| lanes.iter().copied())
                    .collect();
                let done = finish
                    .iter()
                    .find(|(_, at)| *at == step)
                    .map(|(key, _)| *key);
                fake.step(&world, step, max_batch, done, &deliver, &chunks)
                    .expect("fake rank boundary");
            }
            fake
        }));
    }
    drop(entered_tx);
    for _ in 0..degree {
        entered_rx.recv().expect("every rank entered");
    }
    assert!(world.joinable(), "every rank is running");
    // Announce every cohort before the first step. A cohort whose lanes are
    // not delivered yet is simply not adopted: delivery is scripted per
    // step, exactly as an HTTP front would deliver it.
    for (lanes, _) in &joins {
        let mut canceled = vec![false; lanes.len()];
        if world.is_canceled(lanes[0]) {
            canceled[0] = true;
        }
        assert!(
            world.announce_join(lanes[0].wave, lanes.len(), &canceled),
            "join announced"
        );
    }
    go.wait();
    let _ranks: Vec<FakeRank> = rank_threads
        .into_iter()
        .map(|thread| thread.join().expect("fake rank thread"))
        .collect();
    let trace = trace.lock().unwrap().clone();
    let mut per_rank = vec![Vec::new(); degree];
    for mut launch in trace {
        if let Some(slot) = per_rank.get_mut(launch.rank) {
            // The rank id is trace metadata, not part of the lane-set
            // agreement this backend tests; normalize it so two ranks'
            // traces compare directly.
            launch.rank = 0;
            slot.push(launch);
        }
    }
    (per_rank, world)
}

/// A request that arrives while a wave decodes is adopted on every rank at
/// the next boundary, prefills once, and joins the following decode step.
#[test]
fn a_mid_wave_join_prefills_at_the_next_boundary_and_joins_on_every_rank() {
    let initial = keys(1, 2);
    let join = keys(2, 1);
    let mut chunks = std::collections::HashMap::new();
    chunks.insert(join[0], 1);
    let (ranks, world) = run(
        3,
        4,
        8,
        initial.clone(),
        vec![(join.clone(), 1)],
        Vec::new(),
        chunks,
    );
    for rank in 1..3 {
        assert_eq!(ranks[0], ranks[rank], "rank {rank} diverged");
    }
    assert!(
        !ranks[0]
            .iter()
            .any(|launch| launch.step == 0 && launch.kind == LaunchKind::Prefill),
        "the join must not prefill before its boundary"
    );
    let prefill_at_one = ranks[0]
        .iter()
        .find(|launch| launch.step == 1 && launch.kind == LaunchKind::Prefill)
        .expect("the join prefills at the next boundary");
    assert_eq!(prefill_at_one.lanes, join);
    let decode_at_one = ranks[0]
        .iter()
        .find(|launch| launch.step == 1 && launch.kind == LaunchKind::Decode)
        .expect("the joined step decodes");
    assert_eq!(
        decode_at_one.lanes,
        vec![initial[0], initial[1], join[0]],
        "the join is live in the following decode step"
    );
    assert!(world.aborted_reason().is_none());
}

/// Two live lanes select one exact-width decode graph, the width at which
/// `Serving::dense_lookahead_possible` prefetches. A join announced into
/// that wave must still be admitted at the next boundary and the wave must
/// keep decoding: the production gate refuses the prefetch while the join
/// is pending or prefilling, so the join prefill cannot race a prefetched
/// step. This is the fake-rank half of the regression (the predicate half
/// is `a_join_refuses_the_dense_lookahead_at_a_two_lane_width`).
#[test]
fn a_join_at_a_two_lane_lookahead_width_is_admitted_without_an_abort() {
    let initial = keys(21, 2);
    let join = keys(22, 1);
    let mut chunks = std::collections::HashMap::new();
    chunks.insert(join[0], 1);
    let (ranks, world) = run(
        2,
        3,
        8,
        initial.clone(),
        vec![(join.clone(), 1)],
        Vec::new(),
        chunks,
    );
    assert_eq!(ranks[0], ranks[1], "both ranks agree on every launch");
    let decode_at_zero = ranks[0]
        .iter()
        .find(|launch| launch.step == 0 && launch.kind == LaunchKind::Decode)
        .expect("the two-lane wave decodes");
    assert_eq!(
        decode_at_zero.lanes, initial,
        "two lanes are the lookahead width"
    );
    let prefill_at_one = ranks[0]
        .iter()
        .find(|launch| launch.step == 1 && launch.kind == LaunchKind::Prefill)
        .expect("the join prefills at its first boundary");
    assert_eq!(prefill_at_one.lanes, join);
    let decode_at_one = ranks[0]
        .iter()
        .find(|launch| launch.step == 1 && launch.kind == LaunchKind::Decode)
        .expect("the wave continues with the joiner");
    assert_eq!(
        decode_at_one.lanes,
        vec![initial[0], initial[1], join[0]],
        "the joiner is live beside both running lanes"
    );
    assert_eq!(world.epoch(), 1, "exactly one lane was admitted");
    assert!(
        world.aborted_reason().is_none(),
        "the join must not abort the world: {:?}",
        world.aborted_reason()
    );
}

/// The running lanes' decode sequence is unchanged by a join: same launch
/// order, same survivors; the join is appended in cohort order.
#[test]
fn the_running_lanes_launch_sequence_is_otherwise_unchanged() {
    let initial = keys(7, 3);
    let join = keys(8, 1);
    let mut chunks = std::collections::HashMap::new();
    chunks.insert(join[0], 1);
    let (with_join, _) = run(
        2,
        4,
        8,
        initial.clone(),
        vec![(join.clone(), 2)],
        Vec::new(),
        chunks,
    );
    let (baseline, _) = run(
        2,
        4,
        8,
        initial.clone(),
        Vec::new(),
        Vec::new(),
        Default::default(),
    );
    let decodes: Vec<Vec<LaneKey>> = with_join[0]
        .iter()
        .filter(|launch| launch.kind == LaunchKind::Decode)
        .map(|launch| launch.lanes.clone())
        .collect();
    let baseline_decodes: Vec<Vec<LaneKey>> = baseline[0]
        .iter()
        .filter(|launch| launch.kind == LaunchKind::Decode)
        .map(|launch| launch.lanes.clone())
        .collect();
    assert_eq!(decodes[..2], baseline_decodes[..2], "pre-join steps match");
    for (joined, base) in decodes.iter().zip(baseline_decodes.iter()) {
        assert_eq!(
            &joined[..base.len()],
            base.as_slice(),
            "the surviving lanes keep their order; only the tail is new"
        );
    }
}

/// A lane finishing and a lane joining in the same boundary reuse the freed
/// slot; the decode step runs survivors plus the new lane.
#[test]
fn a_finish_and_a_join_in_one_boundary_use_the_same_slot() {
    let initial = keys(10, 2);
    let join = keys(11, 1);
    let mut chunks = std::collections::HashMap::new();
    chunks.insert(join[0], 1);
    let (ranks, _) = run(
        2,
        3,
        2,
        initial.clone(),
        vec![(join.clone(), 1)],
        vec![(initial[0], 1)],
        chunks,
    );
    let decode = ranks[0]
        .iter()
        .find(|launch| launch.step == 1 && launch.kind == LaunchKind::Decode)
        .expect("a decode step");
    assert_eq!(decode.lanes, vec![initial[1], join[0]]);
    assert_eq!(
        decode.lanes.len(),
        2,
        "the freed slot is refilled at the boundary"
    );
}

/// An eight-client closed loop stays at eight live lanes: one lane finishes
/// and one queued lane joins in each boundary.
#[test]
fn refill_keeps_an_eight_client_closed_loop_at_eight_lanes() {
    let initial = keys(20, 8);
    let mut joins = Vec::new();
    let mut finish = Vec::new();
    for i in 0..6u64 {
        let wave = 21 + i;
        joins.push((keys(wave, 1), i));
        finish.push((initial[i as usize], i));
    }
    let mut chunks = std::collections::HashMap::new();
    for (lanes, _) in &joins {
        for key in lanes {
            chunks.insert(*key, 1);
        }
    }
    let (ranks, _) = run(2, 7, 8, initial.clone(), joins, finish, chunks);
    let decodes: Vec<usize> = ranks[0]
        .iter()
        .filter(|launch| launch.kind == LaunchKind::Decode)
        .map(|launch| launch.lanes.len())
        .collect();
    assert_eq!(decodes, vec![8, 8, 8, 8, 8, 8, 8]);
}

/// A canceled queued lane is removed before admission. It never prefills and
/// never appears in a decode launch; its siblings are unaffected.
#[test]
fn a_canceled_join_is_not_admitted() {
    let initial = keys(30, 2);
    let join = keys(31, 2);
    let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(5)));
    // A join announced while idle is refused; joins need every rank running.
    assert!(!world.announce_join(31, 2, &[false, false]));
    world.announce_initial(30, 2, &[false, false]).unwrap();
    std::thread::scope(|scope| {
        let one = scope.spawn(|| world.enter_wave(0, 30));
        world.enter_wave(1, 30).unwrap();
        one.join().unwrap().unwrap();
    });
    set_live_all(&world);
    assert!(world.announce_join(31, 2, &[false, false]));
    world.cancel(LaneKey::new(31, 1));
    let local: BTreeSet<LaneKey> = join.iter().copied().collect();
    let (d0, d1) = boundary_pair(&world, 0, 8, &local, &local);
    let d0 = d0.unwrap();
    let d1 = d1.unwrap();
    assert_eq!(d0.admit, vec![join[0]]);
    assert_eq!(d0, d1);
    let one = [(join[0], Outcome::Admitted)];
    let (c0, c1) = confirm_pair(&world, 0, &one, &one);
    let c0 = c0.unwrap();
    let c1 = c1.unwrap();
    assert_eq!(c0, c1);
    assert_eq!(
        world.pending_joins(),
        0,
        "the canceled lane settles the cohort"
    );
    let _ = initial;
}

/// A join that cannot be admitted yet is retried on the next boundary and
/// is not checked off the cohort.
#[test]
fn a_retry_keeps_the_cohort_for_the_next_boundary() {
    let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(5)));
    world.announce_initial(40, 0, &[]).unwrap();
    std::thread::scope(|scope| {
        let one = scope.spawn(|| world.enter_wave(0, 40));
        world.enter_wave(1, 40).unwrap();
        one.join().unwrap().unwrap();
    });
    set_live_all(&world);
    assert!(world.announce_join(41, 1, &[false]));
    let key = LaneKey::new(41, 0);
    let local: BTreeSet<LaneKey> = [key].into_iter().collect();
    let (d0, d1) = boundary_pair(&world, 0, 1, &local, &local);
    assert_eq!(d0.unwrap().admit, vec![key]);
    assert_eq!(d1.unwrap().admit, vec![key]);
    let retry = [(key, Outcome::Retry)];
    let (c0, c1) = confirm_pair(&world, 0, &retry, &retry);
    let c0 = c0.unwrap();
    let c1 = c1.unwrap();
    assert_eq!(c0.retry, vec![key]);
    assert_eq!(c0, c1);
    assert_eq!(world.pending_joins(), 1);
    let (d0, d1) = boundary_pair(&world, 1, 1, &local, &local);
    assert_eq!(d0.unwrap().admit, vec![key]);
    assert_eq!(d1.unwrap().admit, vec![key]);
}

/// A rank that is missing one lane of the announced cohort cannot have it
/// adopted: the boundary is empty on every rank until delivery is complete.
/// This is what keeps HTTP arrival order out of membership.
#[test]
fn a_partially_delivered_cohort_is_not_adopted() {
    let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(5)));
    world.announce_initial(50, 0, &[]).unwrap();
    std::thread::scope(|scope| {
        let one = scope.spawn(|| world.enter_wave(0, 50));
        world.enter_wave(1, 50).unwrap();
        one.join().unwrap().unwrap();
    });
    set_live_all(&world);
    assert!(world.announce_join(51, 2, &[false, false]));
    let late = LaneKey::new(51, 1);
    let rank0: BTreeSet<LaneKey> = [LaneKey::new(51, 0), late].into_iter().collect();
    let rank1: BTreeSet<LaneKey> = [LaneKey::new(51, 0)].into_iter().collect();
    let (d0, d1) = boundary_pair(&world, 0, 2, &rank0, &rank1);
    assert!(d0.unwrap().admit.is_empty());
    assert!(d1.unwrap().admit.is_empty());
    let (c0, c1) = confirm_pair(&world, 0, &[], &[]);
    assert_eq!(c0.unwrap(), c1.unwrap());
    assert_eq!(world.pending_joins(), 1);
}

/// Rank-local capacity differences are normal: a rank that admitted the
/// lane and a rank that could not place it yet resolve to a retry, not a
/// world abort. The admitted rank withdraws; the lane is handed out again.
#[test]
fn a_rank_local_retry_against_an_admission_is_retried_not_aborted() {
    let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(5)));
    world.announce_initial(60, 0, &[]).unwrap();
    std::thread::scope(|scope| {
        let one = scope.spawn(|| world.enter_wave(0, 60));
        world.enter_wave(1, 60).unwrap();
        one.join().unwrap().unwrap();
    });
    set_live_all(&world);
    assert!(world.announce_join(61, 1, &[false]));
    let key = LaneKey::new(61, 0);
    let local: BTreeSet<LaneKey> = [key].into_iter().collect();
    let (d0, d1) = boundary_pair(&world, 0, 1, &local, &local);
    assert_eq!(d0.unwrap().admit, vec![key]);
    assert_eq!(d1.unwrap().admit, vec![key]);
    let admitted = [(key, Outcome::Admitted)];
    let wait = [(key, Outcome::Retry)];
    let (c0, c1) = confirm_pair(&world, 0, &admitted, &wait);
    let c0 = c0.unwrap();
    let c1 = c1.unwrap();
    assert_eq!(c0, c1, "both ranks see the same retry");
    assert_eq!(c0.retry, vec![key]);
    assert!(c0.admitted.is_empty());
    assert_eq!(world.epoch(), 0, "a retry does not advance membership");
    assert_eq!(world.pending_joins(), 1, "the cohort stays for the retry");
    assert!(world.aborted_reason().is_none());
    // The next boundary hands the same lane out again and both ranks now
    // admit it.
    let (d0, d1) = boundary_pair(&world, 1, 1, &local, &local);
    assert_eq!(d0.unwrap().admit, vec![key]);
    assert_eq!(d1.unwrap().admit, vec![key]);
    let both = [(key, Outcome::Admitted)];
    let (c0, c1) = confirm_pair(&world, 1, &both, &both);
    assert_eq!(c0.unwrap().admitted, vec![key]);
    assert_eq!(c1.unwrap().admitted, vec![key]);
    assert_eq!(world.epoch(), 1);
    assert_eq!(world.pending_joins(), 0);
}

/// A refusal on one rank against an admission on another is also a
/// capacity difference: the lane is retried, not dropped and not fatal.
#[test]
fn a_rank_local_refusal_against_an_admission_is_retried_not_aborted() {
    let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(5)));
    world.announce_initial(62, 0, &[]).unwrap();
    std::thread::scope(|scope| {
        let one = scope.spawn(|| world.enter_wave(0, 62));
        world.enter_wave(1, 62).unwrap();
        one.join().unwrap().unwrap();
    });
    set_live_all(&world);
    assert!(world.announce_join(63, 1, &[false]));
    let key = LaneKey::new(63, 0);
    let local: BTreeSet<LaneKey> = [key].into_iter().collect();
    let (d0, d1) = boundary_pair(&world, 0, 1, &local, &local);
    d0.unwrap();
    d1.unwrap();
    let admitted = [(key, Outcome::Admitted)];
    let refused = [(key, Outcome::Refused)];
    let (c0, c1) = confirm_pair(&world, 0, &admitted, &refused);
    let c0 = c0.unwrap();
    let c1 = c1.unwrap();
    assert_eq!(c0, c1);
    assert_eq!(c0.retry, vec![key]);
    assert!(c0.refused.is_empty());
    assert_eq!(world.pending_joins(), 1);
    assert!(world.aborted_reason().is_none());
}

/// Every rank refusing is a settled refusal: the cohort drops the lane and
/// the epoch does not advance.
#[test]
fn an_all_rank_refusal_settles_the_lane() {
    let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(5)));
    world.announce_initial(64, 0, &[]).unwrap();
    std::thread::scope(|scope| {
        let one = scope.spawn(|| world.enter_wave(0, 64));
        world.enter_wave(1, 64).unwrap();
        one.join().unwrap().unwrap();
    });
    set_live_all(&world);
    assert!(world.announce_join(65, 1, &[false]));
    let key = LaneKey::new(65, 0);
    let local: BTreeSet<LaneKey> = [key].into_iter().collect();
    let (d0, d1) = boundary_pair(&world, 0, 1, &local, &local);
    d0.unwrap();
    d1.unwrap();
    let refused = [(key, Outcome::Refused)];
    let (c0, c1) = confirm_pair(&world, 0, &refused, &refused);
    assert_eq!(c0.unwrap().refused, vec![key]);
    assert_eq!(c1.unwrap().refused, vec![key]);
    assert_eq!(world.pending_joins(), 0);
    assert_eq!(world.epoch(), 0);
}

/// A different lane set (not a different outcome) is still a boundary
/// protocol fault: two ranks cannot launch different lane shapes.
#[test]
fn a_confirmed_lane_set_mismatch_aborts_the_world() {
    for first in [0, 1] {
        let world = WorldAdmission::with_timeout(2, Duration::from_secs(5));
        world.announce_initial(66, 0, &[]).unwrap();
        for result in enter_all(&world, 66) {
            result.unwrap();
        }
        set_live_all(&world);
        assert!(world.announce_join(67, 1, &[false]));
        let key = LaneKey::new(67, 0);
        let local: BTreeSet<LaneKey> = [key].into_iter().collect();
        let (d0, d1) = boundary_pair(&world, 0, 1, &local, &local);
        assert_eq!(d0.unwrap().admit, [key]);
        assert_eq!(d1.unwrap().admit, [key]);

        let reports: [&[(LaneKey, Outcome)]; 2] = [&[(key, Outcome::Admitted)], &[]];
        let (a, b) = std::thread::scope(|scope| {
            let waiter = scope.spawn(|| world.confirm(first, 0, reports[first]));
            // Observe the first report inside the barrier before allowing
            // the second through. Thread start order alone proves nothing.
            let deadline = Instant::now() + world.timeout;
            let mut state = world.lock();
            while !state
                .confirm
                .as_ref()
                .is_some_and(|round| round.seen[first])
            {
                state = world
                    .wait(state, deadline, "the first confirmation")
                    .unwrap();
            }
            drop(state);
            let other = 1 - first;
            let result = world.confirm(other, 0, reports[other]);
            (waiter.join().unwrap().unwrap_err(), result.unwrap_err())
        });
        assert!(
            a.0.contains("rank 1 confirmed a different lane set than rank 0"),
            "{a}"
        );
        assert_eq!(a, b);
        assert_eq!(world.aborted_reason().as_deref(), Some(a.0.as_str()));
        assert_eq!(
            world
                .boundary(0, 1, 1, &local, Default::default())
                .unwrap_err(),
            a
        );
    }
}

#[test]
fn a_late_empty_confirmation_can_follow_the_next_quiet_step() {
    let world = WorldAdmission::with_timeout(2, Duration::from_secs(5));
    world.announce_initial(66, 1, &[false]).unwrap();
    for result in enter_all(&world, 66) {
        result.unwrap();
    }
    set_live_all(&world);
    let local = BTreeSet::new();
    for step in 0..=1 {
        let (d0, d1) = boundary_pair(&world, step, 1, &local, &local);
        assert_eq!(d0.unwrap().quiet, step == 1);
        assert_eq!(d1.unwrap().quiet, step == 1);
    }
    let next = world.boundary(0, 2, 1, &local, Default::default()).unwrap();
    assert!(next.quiet);
    let late = world.confirm(1, 1, &[]).unwrap();
    assert_eq!(
        late,
        Confirmation {
            epoch: next.epoch,
            ..Default::default()
        }
    );
}

/// A rank that has read step N must be able to start step N+1 while a peer
/// is still reading N. The consumption barrier makes the fast rank wait
/// instead of reporting a step mismatch; the world never aborts.
#[test]
fn a_fast_rank_waits_for_peers_to_consume_step_n_before_step_n_plus_one() {
    let degree = 8;
    let world = &WorldAdmission::with_timeout(degree, Duration::from_secs(5));
    world.announce_initial(1, 1, &[false]).unwrap();
    for result in enter_all(world, 1) {
        result.unwrap();
    }
    for rank in 0..degree {
        world.set_live(rank, 1);
    }
    let local = &BTreeSet::new();
    // Hold one actual reader between the decision and its consumption.
    // Merely making rank 0 arrive last cannot keep a woken peer from reading first.
    world.lock().paused_boundary_reader = Some(1);
    std::thread::scope(|scope| {
        let run = move |rank| {
            for step in 0..=1 {
                world
                    .boundary(rank, step, 1, local, Default::default())
                    .unwrap_or_else(|error| panic!("rank {rank} step {step}: {error}"));
            }
        };
        let mut peers: Vec<_> = (1..degree)
            .map(|rank| scope.spawn(move || run(rank)))
            .collect();
        world.wait_for_park("all peers at step 0", |s| {
            s.round
                .as_ref()
                .is_some_and(|r| r.step == 0 && r.arrived == degree - 1)
        });
        peers.push(scope.spawn(move || run(0)));
        world.wait_for_park("fast ranks waiting for the last reader", |s| {
            s.cv_waiters == degree
                && s.round
                    .as_ref()
                    .is_some_and(|r| r.step == 0 && r.readers == degree - 1)
        });
        let mut state = world.lock();
        state.paused_boundary_reader = None;
        world.notify_locked(&state);
        drop(state);
        for peer in peers {
            peer.join().expect("a peer rank");
        }
    });
    assert!(
        world.aborted_reason().is_none(),
        "a fast rank never poisons the world"
    );
}

/// A join that the front announces but never delivers must fail the world
/// closed instead of leaving a rank in an empty-boundary loop forever. A
/// degree-1 world has no peer whose step mismatch could wake it.
#[test]
fn a_promised_join_that_is_never_delivered_fails_the_world_closed() {
    let mut world = WorldAdmission::with_deadlines(1, Duration::from_secs(5), Duration::MAX);
    world.announce_initial(1, 1, &[false]).unwrap();
    world.enter_wave(0, 1).unwrap();
    world.set_live(0, 1);
    assert!(world.announce_join(2, 1, &[false]));
    assert!(
        !world.finish_wave(0),
        "the promised join keeps the rank in its boundary loop"
    );
    let local = BTreeSet::new();
    let waiting = world.boundary(0, 0, 1, &local, Default::default()).unwrap();
    assert!(waiting.joins_pending && waiting.admit.is_empty());
    world.confirm(0, 0, &[]).unwrap();
    // Stage an announcement just past its grace without waiting for a clock
    // tick. The real boundary must detect the missing delivery and poison.
    world.announce_deadline = Duration::from_millis(50);
    world.lock().joins.front_mut().unwrap().announced_at -=
        world.announce_deadline + Duration::from_nanos(1);
    let error = world
        .boundary(0, 1, 1, &local, Default::default())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("did not reach every rank"),
        "typed dead-front reason, got: {error}"
    );
    assert!(world.aborted_reason().is_some());
}

/// A rank cannot leave while a join is outstanding; otherwise the front's
/// promised cohort could be dropped.
#[test]
fn leaving_a_wave_waits_for_an_outstanding_join() {
    let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(5)));
    world.announce_initial(70, 0, &[]).unwrap();
    std::thread::scope(|scope| {
        let one = scope.spawn(|| world.enter_wave(0, 70));
        world.enter_wave(1, 70).unwrap();
        one.join().unwrap().unwrap();
    });
    set_live_all(&world);
    assert!(world.announce_join(71, 1, &[false]));
    let leaving = {
        let world = Arc::clone(&world);
        std::thread::spawn(move || world.leave_wave(0, 70))
    };
    world.wait_for_park("the rank waiting to leave", |s| s.cv_waiters == 1);
    assert_eq!(world.pending_joins(), 1);
    world.cancel(LaneKey::new(71, 0));
    leaving.join().unwrap().unwrap();
}

/// A rank with no boundary loop left cannot adopt a promised join; it
/// must fail the world closed instead of letting its peers block at the
/// next boundary forever.
#[test]
fn leaving_with_an_unadoptable_join_fails_the_world_closed() {
    let mut world = WorldAdmission::with_timeout(2, Duration::from_secs(5));
    world.announce_initial(120, 0, &[]).unwrap();
    std::thread::scope(|scope| {
        let one = scope.spawn(|| world.enter_wave(0, 120));
        world.enter_wave(1, 120).unwrap();
        one.join().unwrap().unwrap();
    });
    set_live_all(&world);
    assert!(world.announce_join(121, 1, &[false]));
    // Expire the leave grace immediately, independently of the entry barrier's
    // hang diagnostic and without sleeping through a real grace period.
    world.timeout = Duration::ZERO;
    let error = world.leave_wave(0, 120).unwrap_err();
    assert!(
        error.0.contains("cannot leave wave 120: a join cohort is still pending"),
        "{error}"
    );
    assert_eq!(world.aborted_reason().as_deref(), Some(error.0.as_str()));
}

/// Stage the waiting peers; rank zero performs the real last arrival,
/// including checking and consuming the front of the initial queue.
fn start_initial_on_idle_ranks(world: &WorldAdmission, wave: u64) {
    {
        let mut state = world.lock();
        assert!(state.phases.iter().all(|phase| *phase == Phase::Idle));
        state.phases[1..].fill(Phase::Starting(wave));
    }
    world.enter_wave(0, wave).unwrap();
    assert!(world
        .lock()
        .phases
        .iter()
        .all(|phase| *phase == Phase::Running(wave)));
}

/// Enter `wave` on every rank of a fresh four-rank world whose initial
/// `wave` is announced, then publish a live lane on each. The state a
/// join needs.
fn running_four_rank_world(wave: u64) -> Arc<WorldAdmission> {
    let world = Arc::new(WorldAdmission::with_timeout(4, Duration::from_secs(5)));
    world.announce_initial(wave, 0, &[]).unwrap();
    start_initial_on_idle_ranks(&world, wave);
    set_live_all(&world);
    world
}

/// A wave that fails at a plan round has no boundary loop left to adopt a
/// promised join. A wholly unadopted cohort is not answered: it becomes
/// the next initial wave, under the same wave id, on every rank. The world
/// leaves the failed wave cleanly and starts the promoted cohort in FIFO
/// order behind any earlier initial.
#[test]
fn a_failed_wave_promotes_wholly_unadopted_joins_as_the_next_initials() {
    let world = running_four_rank_world(130);
    assert!(world.announce_join(131, 2, &[false, false]));
    assert!(world.announce_join(132, 1, &[false]));
    let reason = "the running wave ended before this join could be admitted";
    let promoted = world.promote_pending_joins(reason);
    assert_eq!(
        promoted,
        BTreeSet::from([131, 132]),
        "every unadopted cohort becomes an initial wave"
    );
    assert_eq!(world.pending_joins(), 0, "no join is left promised");
    assert_eq!(
        world.initial_waves(),
        BTreeSet::from([131, 132]),
        "promoted cohorts are queued as initials"
    );
    assert_eq!(world.next_initial(), Some((131, 2)));
    assert!(world.is_initial_pending(132));
    assert_eq!(
        world.cohort_kind(131),
        Some(CohortKind::Initial),
        "the front reclassifies the re-run as an initial cohort"
    );
    for key in keys(131, 2).into_iter().chain(keys(132, 1)) {
        assert!(
            !world.is_canceled(key),
            "{key:?} must not be absence: the request is re-run"
        );
        assert!(
            world.refusal(key).is_none(),
            "{key:?} must not carry the failed wave's refusal"
        );
    }
    // A peer that calls after the first has already drained the joins gets
    // the same full set; the queue is not duplicated.
    assert_eq!(
        world.promote_pending_joins(reason),
        BTreeSet::from([131, 132]),
        "the full initial set is stable across ranks"
    );
    assert_eq!(world.initial_waves(), BTreeSet::from([131, 132]));
    for rank in 0..4 {
        world
            .leave_wave(rank, 130)
            .unwrap_or_else(|error| panic!("rank {rank} leaves: {error}"));
    }
    assert!(
        world.aborted_reason().is_none(),
        "a failed wave is not a world abort: {:?}",
        world.aborted_reason()
    );
    // Only the front starts, and it starts the promoted cohort whole.
    start_initial_on_idle_ranks(&world, 131);
    assert_eq!(world.next_initial(), Some((132, 1)));
    for rank in 0..4 {
        world.leave_wave(rank, 131).unwrap();
    }
    start_initial_on_idle_ranks(&world, 132);
    assert_eq!(world.next_initial(), None);
    assert_eq!(world.outstanding_initial(), None);
    for rank in 0..4 {
        world.leave_wave(rank, 132).unwrap();
    }
    assert!(world.aborted_reason().is_none());
}

/// A promoted join that an explicit next initial was announced beside
/// starts behind it. The later queue entry may not be entered directly:
/// that is the protocol fault the queue exists to catch.
#[test]
fn entering_a_later_promoted_initial_aborts_the_world() {
    let world = running_four_rank_world(180);
    assert!(world.announce_join(181, 1, &[false]));
    assert!(world.announce_join(182, 1, &[false]));
    assert!(world.announce_initial(183, 0, &[]).is_ok());
    let promoted = world.promote_pending_joins("the running wave ended");
    assert_eq!(promoted, BTreeSet::from([181, 182, 183]));
    assert_eq!(
        world.outstanding_initial(),
        Some(183),
        "an explicit initial stays at the front"
    );
    for rank in 0..4 {
        world.leave_wave(rank, 180).unwrap();
    }
    let results = enter_all(&world, 182);
    assert!(
        results.iter().all(Result::is_err),
        "entering a later promoted initial must be refused: {results:?}"
    );
    let reason = world.aborted_reason().expect("the protocol fault poisons");
    assert!(
        reason.contains("front announced wave 183"),
        "the abort names the queue front, got: {reason}"
    );
}

/// A cohort with a lane a rank already adopted cannot be re-run under its
/// fixed lane set: it keeps the failed wave's typed refusal. A reserved
/// lane and a canceled lane are both partial adoption.
#[test]
fn a_partially_adopted_join_keeps_the_failed_wave_failure() {
    let reason = "the running wave ended before this join could be admitted";
    // Reserved: the boundary handed lane 0 to every rank and no confirm
    // has settled it yet.
    let world = running_four_rank_world(150);
    assert!(world.announce_join(151, 2, &[false, false]));
    let local: BTreeSet<LaneKey> = keys(151, 2).into_iter().collect();
    let decisions = boundary_all(&world, 0, 1, &local);
    for (rank, decision) in decisions.into_iter().enumerate() {
        let decision = decision.unwrap_or_else(|error| panic!("rank {rank}: {error}"));
        assert_eq!(decision.admit, vec![LaneKey::new(151, 0)]);
    }
    assert_eq!(world.promote_pending_joins(reason), BTreeSet::new());
    assert_eq!(world.pending_joins(), 0, "the cohort is not left pending");
    assert_eq!(world.next_initial(), None, "nothing is re-run");
    for key in keys(151, 2) {
        assert!(world.is_canceled(key), "{key:?} is absence");
        assert_eq!(world.refusal(key).as_deref(), Some(reason));
    }

    // A canceled lane before any boundary: the fixed lane count could
    // never be delivered again, so the whole cohort keeps the failure. A
    // one-lane cohort is already dropped by `cancel`; a two-lane cohort
    // stays pending and is canceled/refused as a unit here.
    let world = running_four_rank_world(160);
    assert!(world.announce_join(161, 2, &[false, false]));
    world.cancel(LaneKey::new(161, 0));
    assert_eq!(world.promote_pending_joins(reason), BTreeSet::new());
    assert_eq!(world.next_initial(), None);
    for lane in 0..2 {
        let key = LaneKey::new(161, lane);
        assert!(world.is_canceled(key));
        assert_eq!(world.refusal(key).as_deref(), Some(reason));
    }
    assert!(world.aborted_reason().is_none());
}

/// A promoted cohort stays cancellable and forgettable like any other
/// initial: the front's cancellation watcher may still see a client leave
/// while the cohort is queued, and the front's drop clears the
/// reclassification record.
#[test]
fn a_promoted_initial_can_be_canceled_and_forgotten() {
    let world = running_four_rank_world(190);
    assert!(world.announce_join(191, 1, &[false]));
    assert_eq!(
        world.promote_pending_joins("the running wave ended"),
        BTreeSet::from([191])
    );
    world.cancel(LaneKey::new(191, 0));
    assert!(world.is_canceled(LaneKey::new(191, 0)));
    assert_eq!(world.cohort_kind(191), Some(CohortKind::Initial));
    world.forget_wave(191);
    assert_eq!(
        world.cohort_kind(191),
        None,
        "the front's drop clears the reclassification record"
    );
    assert!(
        world.is_initial_pending(191),
        "the queue entry is the rank's"
    );
}

/// The mode predicate is the single gate the integration uses, and the
/// flip's default is the continuous arm.
#[test]
fn admission_mode_predicate_and_default() {
    assert!(!AdmissionMode::Wave.is_continuous());
    assert!(AdmissionMode::Continuous.is_continuous());
    assert_eq!(
        AdmissionMode::default(),
        AdmissionMode::Continuous,
        "the continuous-admission flip installs continuous as the default (docs/481)"
    );
}

/// One fake launch backend over several fake ranks: a join recorded on one
/// rank must be recorded identically on every rank at the same step.
#[test]
fn every_fake_rank_records_the_same_lane_sets_per_launch() {
    let initial = keys(80, 2);
    let join = keys(81, 2);
    let mut chunks = std::collections::HashMap::new();
    for key in &join {
        chunks.insert(*key, 1);
    }
    let (ranks, _) = run(4, 3, 8, initial, vec![(join, 1)], Vec::new(), chunks);
    let first = &ranks[0];
    assert!(!first.is_empty());
    for rank in &ranks[1..] {
        assert_eq!(first, rank);
    }
    for launch in first.iter().filter(|l| l.kind == LaunchKind::Decode) {
        // Boundary 1 adopts both lanes and both one-chunk prefills fit the
        // 200 ms budget (2 x 89 ms), so the whole cohort is live in that
        // boundary's decode launch.
        let expected = match launch.step {
            0 => 2,
            _ => 4,
        };
        assert_eq!(launch.lanes.len(), expected, "{launch:?}");
    }
}

/// A running wave that has not advertised a live lane yet is waited on: the
/// predecessor cohort is at the ranks but has not reached a boundary. The
/// first live lane makes the next cohort a join, so a backlog overlaps the
/// running wave instead of parking one whole response per cohort.
#[test]
fn a_cohort_waits_for_the_running_waves_first_live_lane() {
    let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(5)));
    world.announce_initial(115, 0, &[]).unwrap();
    std::thread::scope(|scope| {
        let one = scope.spawn(|| world.enter_wave(0, 115));
        world.enter_wave(1, 115).unwrap();
        one.join().unwrap().unwrap();
    });
    assert!(!world.joinable(), "no live lane yet");
    std::thread::scope(|scope| {
        let announce = scope.spawn(|| world.announce_cohort(116, 1, &[false]));
        world.wait_for_live_waiter();
        set_live_all(&world);
        assert_eq!(announce.join().unwrap(), Ok(CohortKind::Join));
    });
    assert_eq!(world.pending_joins(), 1);
    assert_eq!(world.outstanding_initial(), None);
}

#[test]
fn initial_start_survives_every_rank_leaving_before_the_front_waits() {
    let mut world = WorldAdmission::with_timeout(4, Duration::from_secs(5));
    assert_eq!(
        world.announce_cohort(8, 1, &[false]).unwrap(),
        CohortKind::Initial
    );
    for result in enter_all(&world, 8) {
        result.unwrap();
    }
    for rank in 0..4 {
        world.leave_wave(rank, 8).unwrap();
    }
    world.forget_wave(8);

    // Dispatch has already answered; the late collector needs no further wake.
    world.timeout = Duration::ZERO;
    world.await_initial_started(8).unwrap();
    let error = world.await_initial_started(9).expect_err("unknown wave");
    assert_eq!(world.await_initial_started(8), Err(error), "abort wins");
}

#[test]
fn initial_start_is_not_the_announcement() {
    let world = WorldAdmission::with_timeout(2, Duration::ZERO);
    assert_eq!(
        world.announce_cohort(8, 1, &[false]).unwrap(),
        CohortKind::Initial
    );
    assert!(world.await_initial_started(8).is_err());
}

/// An announced next initial wave must not keep a finishing wave alive: if
/// it did, the last running rank would wait for itself to leave and the
/// initial could never start.
#[test]
fn an_initial_wave_does_not_keep_a_finishing_wave_alive() {
    let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(5)));
    world.announce_initial(1, 0, &[]).unwrap();
    std::thread::scope(|scope| {
        let one = scope.spawn(|| world.enter_wave(0, 1));
        world.enter_wave(1, 1).unwrap();
        one.join().unwrap().unwrap();
    });
    set_live_all(&world);
    world.leave_wave(1, 1).unwrap();
    assert_eq!(
        world.announce_cohort(2, 1, &[false]).unwrap(),
        CohortKind::Initial
    );
    assert_eq!(world.pending_joins(), 0, "an initial wave is not a join");
    assert_eq!(world.outstanding_initial(), Some(2));
    world.leave_wave(0, 1).unwrap();
    std::thread::scope(|scope| {
        let one = scope.spawn(|| world.enter_wave(0, 2));
        world.enter_wave(1, 2).unwrap();
        one.join().unwrap().unwrap();
    });
    set_live_all(&world);
    assert_eq!(world.pending_joins(), 0);
}

/// A cohort is a join only while every rank is running; one idle rank
/// makes it the next initial wave.
#[test]
fn a_cohort_is_a_join_only_while_every_rank_runs() {
    let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(5)));
    world.announce_initial(10, 0, &[]).unwrap();
    std::thread::scope(|scope| {
        let one = scope.spawn(|| world.enter_wave(0, 10));
        world.enter_wave(1, 10).unwrap();
        one.join().unwrap().unwrap();
    });
    set_live_all(&world);
    assert_eq!(
        world.announce_cohort(11, 1, &[false]).unwrap(),
        CohortKind::Join
    );
    // Cancel the join so the rank may leave (a promised join blocks a
    // leave by design). The next cohort then arrives while one rank is
    // idle and must be initial, not a join.
    world.cancel(LaneKey::new(11, 0));
    world.leave_wave(1, 10).unwrap();
    assert_eq!(
        world.announce_cohort(12, 1, &[false]).unwrap(),
        CohortKind::Initial
    );
    assert_eq!(world.pending_joins(), 0);
}

/// A duplicate announcement is refused; the front uses the `false` result
/// to fall back to an initial wave instead of forming two memberships.
#[test]
fn a_duplicate_join_announcement_is_refused() {
    let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(5)));
    world.announce_initial(90, 0, &[]).unwrap();
    std::thread::scope(|scope| {
        let one = scope.spawn(|| world.enter_wave(0, 90));
        world.enter_wave(1, 90).unwrap();
        one.join().unwrap().unwrap();
    });
    set_live_all(&world);
    assert!(world.announce_join(91, 1, &[false]));
    assert!(!world.announce_join(91, 1, &[false]));
    assert_eq!(world.pending_joins(), 1);
}

/// The epoch advances by exactly one per admitted lane, independently of
/// the rank that observed the confirmation.
#[test]
fn the_epoch_advances_once_per_admitted_lane() {
    let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(5)));
    world.announce_initial(100, 0, &[]).unwrap();
    std::thread::scope(|scope| {
        let one = scope.spawn(|| world.enter_wave(0, 100));
        world.enter_wave(1, 100).unwrap();
        one.join().unwrap().unwrap();
    });
    set_live_all(&world);
    assert!(world.announce_join(101, 2, &[false, false]));
    let local: BTreeSet<LaneKey> = keys(101, 2).into_iter().collect();
    let (d0, d1) = boundary_pair(&world, 0, 2, &local, &local);
    d0.unwrap();
    d1.unwrap();
    let results = vec![
        (LaneKey::new(101, 0), Outcome::Admitted),
        (LaneKey::new(101, 1), Outcome::Admitted),
    ];
    assert_eq!(world.epoch(), 0);
    let (c0, c1) = confirm_pair(&world, 0, &results, &results);
    let c0 = c0.unwrap();
    let c1 = c1.unwrap();
    assert_eq!(c0.epoch, 2);
    assert_eq!(c0, c1);
    assert_eq!(world.epoch(), 2);
}

/// A single-rank continuous boot still uses the same barrier, which
/// releases immediately and does not need a peer.
#[test]
fn a_single_rank_barrier_releases_on_its_own_arrival() {
    let world = WorldAdmission::with_timeout(1, Duration::from_secs(5));
    world.announce_initial(110, 1, &[false]).unwrap();
    world.enter_wave(0, 110).unwrap();
    world.set_live(0, 1);
    assert!(world.announce_join(111, 1, &[false]));
    let local: BTreeSet<LaneKey> = [LaneKey::new(111, 0)].into_iter().collect();
    let d = world.boundary(0, 0, 1, &local, Default::default()).unwrap();
    assert_eq!(d.admit, vec![LaneKey::new(111, 0)]);
    let c = world
        .confirm(0, 0, &[(LaneKey::new(111, 0), Outcome::Admitted)])
        .unwrap();
    assert_eq!(c.admitted.len(), 1);
}

/// A rank at its exit seam has withdrawn its live count before a join can
/// be announced, and `finish_wave` records that it cannot publish another
/// lane. The front must not wait for a lane that cannot arrive: the next
/// cohort is the initial wave immediately, before the rank's leave. This is
/// the seam that hung the staggered-restart stress when the front waited
/// for `leave_wave` inside the announcement.
#[test]
fn a_finished_rank_withdraws_its_live_count_before_a_join_can_be_announced() {
    let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(2)));
    world.announce_initial(1, 1, &[false]).unwrap();
    std::thread::scope(|scope| {
        let one = scope.spawn(|| world.enter_wave(0, 1));
        world.enter_wave(1, 1).unwrap();
        one.join().unwrap().unwrap();
    });
    set_live_all(&world);
    // Both ranks reach the exit seam with their last published live count
    // still 1 (a joining prefill completed after that publication).
    assert!(world.finish_wave(0), "no join is pending yet");
    assert!(world.finish_wave(1), "no join is pending yet");
    assert!(
        !world.announce_join(2, 1, &[false]),
        "a finished rank advertises no live lane"
    );
    assert_eq!(
        world.announce_cohort(2, 1, &[false]).unwrap(),
        CohortKind::Initial,
        "a rank with no boundary loop left makes the cohort initial, not a join"
    );
    world.leave_wave(0, 1).unwrap();
    world.leave_wave(1, 1).unwrap();
    assert_eq!(world.pending_joins(), 0);
    assert!(world.aborted_reason().is_none());
}

/// A front that announces a join before the rank reaches its exit seam keeps
/// that rank in the boundary loop. `finish_wave` reports the promise and the
/// rank must adopt the cohort before it may leave; otherwise the front's
/// promised lane set would be dropped.
#[test]
fn a_promised_join_keeps_the_rank_in_its_boundary_loop() {
    // The gate is a dead-rank detector, not a scheduling deadline: a loaded
    // CI can stall a test thread for tens of milliseconds between the spawn
    // and its `enter_wave`. The other admission tests use 5 s.
    let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(5)));
    world.announce_initial(1, 1, &[false]).unwrap();
    std::thread::scope(|scope| {
        let one = scope.spawn(|| world.enter_wave(0, 1));
        world.enter_wave(1, 1).unwrap();
        one.join().unwrap().unwrap();
    });
    set_live_all(&world);
    // The front still sees the stale live count from before the last
    // prefill completed, so it classifies the arrival as a join.
    assert!(world.announce_join(2, 1, &[false]));
    assert!(
        !world.finish_wave(0),
        "a promised join forbids leaving the wave"
    );
    assert!(!world.finish_wave(1));
    // The rank stays alive and its next boundary adopts the cohort.
    let local: BTreeSet<LaneKey> = keys(2, 1).into_iter().collect();
    let (d0, d1) = boundary_pair(&world, 0, 1, &local, &local);
    assert_eq!(d0.unwrap().admit, keys(2, 1));
    assert_eq!(d1.unwrap().admit, keys(2, 1));
    let results = [(LaneKey::new(2, 0), Outcome::Admitted)];
    let (c0, c1) = confirm_pair(&world, 0, &results, &results);
    c0.unwrap();
    c1.unwrap();
    assert_eq!(world.pending_joins(), 0, "the cohort settled");
    assert!(world.finish_wave(0));
    assert!(world.finish_wave(1));
    world.leave_wave(0, 1).unwrap();
    world.leave_wave(1, 1).unwrap();
    assert!(world.aborted_reason().is_none());
}

/// Deterministic xorshift for the seeded stress; the seed is the only
/// source of variation, so a failing schedule is reproducible by number.
struct SeedRng(u64);

impl SeedRng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, limit: usize) -> usize {
        (self.next() % limit.max(1) as u64) as usize
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.next() % 100 < percent
    }
}

fn boundary_all(
    world: &WorldAdmission,
    step: u64,
    free: usize,
    local: &BTreeSet<LaneKey>,
) -> Vec<Result<Decision>> {
    std::thread::scope(|scope| {
        let mut peers = Vec::new();
        for rank in 1..world.degree() {
            let local = local.clone();
            peers.push(
                scope.spawn(move || {
                    world.boundary(rank, step, free, &local, Default::default())
                }),
            );
        }
        let mut out = vec![world.boundary(0, step, free, local, Default::default())];
        for peer in peers {
            out.push(peer.join().expect("a fake rank's boundary thread"));
        }
        out
    })
}

fn confirm_all(
    world: &WorldAdmission,
    step: u64,
    results: &[(LaneKey, Outcome)],
) -> Vec<Result<Confirmation>> {
    std::thread::scope(|scope| {
        let mut peers = Vec::new();
        for rank in 1..world.degree() {
            let results = results.to_vec();
            peers.push(scope.spawn(move || world.confirm(rank, step, &results)));
        }
        let mut out = vec![world.confirm(0, step, results)];
        for peer in peers {
            out.push(peer.join().expect("a fake rank's confirm thread"));
        }
        out
    })
}

fn enter_all(world: &WorldAdmission, wave: u64) -> Vec<Result<()>> {
    std::thread::scope(|scope| {
        let mut peers = Vec::new();
        for rank in 1..world.degree() {
            peers.push(scope.spawn(move || world.enter_wave(rank, wave)));
        }
        let mut out = vec![world.enter_wave(0, wave)];
        for peer in peers {
            out.push(peer.join().expect("a fake rank's enter thread"));
        }
        out
    })
}

/// Seeded fake-front/fake-rank stress over arrivals, cancellations,
/// finishes and joins. Every rank withdraws its live count at its exit seam
/// and the front may classify the next cohort in the window between that
/// withdrawal and `leave_wave`; the world must never abort or leave a rank
/// without a boundary loop for a promised join. Runs thousands of seeds so
/// a rare ordering is found by number, not by another GPU run.
#[test]
fn randomized_arrivals_cancellations_finishes_and_joins_never_abort_the_world() {
    for seed in 0..2_000u64 {
        let mut rng = SeedRng::new(seed);
        let degree = 2 + rng.below(2);
        let max_batch = 2 + rng.below(3);
        let world = Arc::new(WorldAdmission::with_timeout(degree, Duration::from_secs(1)));
        let mut next_wave = 1u64;
        let mut pending_initial: Option<(u64, usize)> = None;
        for _round in 0..2 {
            let (wave, lanes) = match pending_initial.take() {
                Some(pending) => pending,
                None => {
                    let wave = next_wave;
                    next_wave += 1;
                    let lanes = 1 + rng.below(max_batch);
                    assert_eq!(
                        world
                            .announce_cohort(wave, lanes, &vec![false; lanes])
                            .unwrap_or_else(|error| panic!(
                                "seed {seed}: initial announcement: {error}"
                            )),
                        CohortKind::Initial
                    );
                    (wave, lanes)
                }
            };
            for result in enter_all(&world, wave) {
                result.unwrap_or_else(|error| panic!("seed {seed}: enter wave: {error}"));
            }
            for rank in 0..degree {
                world.set_live(rank, lanes);
            }
            let mut live = keys(wave, lanes);
            let mut joining: VecDeque<(LaneKey, usize)> = VecDeque::new();
            let mut held: BTreeSet<LaneKey> = BTreeSet::new();
            let mut chunks: std::collections::HashMap<LaneKey, usize> =
                std::collections::HashMap::new();
            let mut canceled: BTreeSet<LaneKey> = BTreeSet::new();
            // A finite arrival budget bounds the wave's backlog; without
            // it a dense arrival stream never drains and the test measures
            // no exit at all.
            let mut arrivals_left = rng.below(4);
            let mut step = 0u64;
            let mut finished = false;
            while step < 64 {
                // A live lane may retire before this boundary.
                if !live.is_empty() && rng.chance(60) {
                    let victim = rng.below(live.len());
                    live.remove(victim);
                }
                // A cohort arrives while the wave still runs.
                if arrivals_left > 0 && rng.chance(25) && world.joinable() {
                    arrivals_left -= 1;
                    let join_lanes = 1 + rng.below(max_batch);
                    let join_wave = next_wave;
                    next_wave += 1;
                    assert_eq!(
                        world
                            .announce_cohort(join_wave, join_lanes, &vec![false; join_lanes])
                            .unwrap_or_else(|error| panic!(
                                "seed {seed} step {step}: join announcement: {error}"
                            )),
                        CohortKind::Join
                    );
                    for key in keys(join_wave, join_lanes) {
                        held.insert(key);
                        chunks.insert(key, 1 + rng.below(2));
                    }
                }
                // A queued client may disconnect before the boundary.
                let cancel_now: Vec<LaneKey> =
                    held.iter().copied().filter(|_| rng.chance(15)).collect();
                for key in &cancel_now {
                    world.cancel(*key);
                    canceled.insert(*key);
                }
                let occupied = live.len() + joining.len();
                let free = max_batch.saturating_sub(occupied);
                for rank in 0..degree {
                    world.set_live(rank, occupied);
                }
                let local = held.clone();
                let mut agreed: Option<Decision> = None;
                for result in boundary_all(&world, step, free, &local) {
                    let decision = result.unwrap_or_else(|error| {
                        panic!("seed {seed} step {step}: boundary: {error}")
                    });
                    if let Some(first) = &agreed {
                        assert_eq!(
                            *first, decision,
                            "seed {seed} step {step}: ranks disagreed"
                        );
                    } else {
                        agreed = Some(decision);
                    }
                }
                let mut results = Vec::new();
                for key in agreed.expect("a boundary decision").admit {
                    assert!(
                        held.contains(&key),
                        "seed {seed} step {step}: admitted unheld {key:?}"
                    );
                    match rng.below(10) {
                        0 => {
                            held.remove(&key);
                            results.push((key, Outcome::Refused));
                        }
                        1 => results.push((key, Outcome::Retry)),
                        _ => {
                            held.remove(&key);
                            let count = chunks.get(&key).copied().unwrap_or(1);
                            joining.push_back((key, count));
                            results.push((key, Outcome::Admitted));
                        }
                    }
                }
                for result in confirm_all(&world, step, &results) {
                    result.unwrap_or_else(|error| {
                        panic!("seed {seed} step {step}: confirm: {error}")
                    });
                }
                // A canceled lane was never reserved; every rank drops its
                // stream after this boundary.
                held.retain(|key| !canceled.contains(key));
                // One prefill chunk for the head joining lane.
                if let Some((_, left)) = joining.front_mut() {
                    *left = left.saturating_sub(1);
                    if *left == 0 {
                        let key = joining.pop_front().expect("the head lane").0;
                        // A one-token budget finishes during prefill; it
                        // never reaches the decode set.
                        if !rng.chance(40) {
                            live.push(key);
                        }
                    }
                }
                step += 1;
                if !live.is_empty() || !joining.is_empty() {
                    continue;
                }
                let ready: Vec<bool> =
                    (0..degree).map(|rank| world.finish_wave(rank)).collect();
                if !ready.iter().all(|ready| *ready) {
                    // A promised join keeps the ranks in the boundary loop;
                    // the next iteration adopts it.
                    continue;
                }
                assert!(
                    held.is_empty(),
                    "seed {seed} step {step}: exit with held lanes"
                );
                // The front may classify the next arrival in the window
                // between every rank's withdrawal and `leave_wave`.
                if rng.chance(50) {
                    let next_lanes = 1 + rng.below(max_batch);
                    let next_id = next_wave;
                    next_wave += 1;
                    assert_eq!(
                        world
                            .announce_cohort(next_id, next_lanes, &vec![false; next_lanes])
                            .unwrap_or_else(|error| panic!(
                                "seed {seed} step {step}: exit announcement: {error}"
                            )),
                        CohortKind::Initial,
                        "seed {seed} step {step}: a finished rank must not form a join"
                    );
                    pending_initial = Some((next_id, next_lanes));
                }
                for rank in 0..degree {
                    world.leave_wave(rank, wave).unwrap_or_else(|error| {
                        panic!("seed {seed} step {step}: leave wave: {error}")
                    });
                }
                finished = true;
                break;
            }
            assert!(
                finished,
                "seed {seed}: wave {wave} did not finish in {step} boundaries"
            );
            assert!(
                world.aborted_reason().is_none(),
                "seed {seed}: the world aborted"
            );
        }
    }
}

/// A strict closed loop: each of `clients` sends its next request only after
/// the answer returns, so a successor cannot be queued (let alone
/// prefilled) before its predecessor finishes. The fake backend launches one
/// prefill chunk per boundary for the head joining lane and one decode step
/// for every live lane; a lane whose prefill completes joins that same
/// boundary's decode. Returns the live decode lanes recorded at each
/// boundary.
fn closed_loop_occupancy(
    clients: usize,
    prefill: usize,
    decode: usize,
    ticks: usize,
) -> Vec<usize> {
    let mut queue: VecDeque<usize> = std::iter::repeat_n(prefill, clients).collect();
    let mut live: Vec<usize> = Vec::new();
    let mut out = Vec::with_capacity(ticks);
    for _ in 0..ticks {
        if let Some(left) = queue.front_mut() {
            *left = left.saturating_sub(1);
            if *left == 0 {
                queue.pop_front();
                live.push(decode);
            }
        }
        out.push(live.len());
        let mut still = Vec::with_capacity(live.len());
        for left in live {
            if left > 1 {
                still.push(left - 1);
            } else {
                queue.push_back(prefill);
            }
        }
        live = still;
    }
    out
}

/// Observation 3: a strict 8-client closed loop cannot hold 8 live lanes
/// when a request's prefill takes a large share of its decode time. One
/// prefill chunk is launched per boundary, so while prefill is saturated
/// (`decode < 7 * prefill`) the loop settles at `decode / prefill` live
/// lanes, alternating between the floor and ceiling. Above that it is
/// decode-bound and settles at `8 * decode / (decode + prefill - 1)` (the
/// successor's last prefill chunk is also its first decode boundary; the
/// other `prefill - 1` boundaries are not live). The GPU's 3-4 lanes for
/// short answers is this arithmetic, not a missing overlap: a queued
/// successor *is* prefilled while other lanes decode, but a strict client's
/// successor does not exist until the answer returns.
#[test]
fn a_strict_closed_loop_of_eight_clients_is_bounded_by_the_prefill_share() {
    let cases = [
        (1usize, 8usize),
        (2, 8),
        (2, 16),
        (2, 64),
        (3, 8),
        (4, 8),
        (4, 32),
        (8, 32),
    ];
    for (prefill, decode) in cases {
        let occupancy = closed_loop_occupancy(8, prefill, decode, 4_000);
        let measured: f64 =
            occupancy[500..].iter().sum::<usize>() as f64 / occupancy[500..].len() as f64;
        let expected = if decode < 7 * prefill {
            decode as f64 / prefill as f64
        } else {
            8.0 * decode as f64 / (decode + prefill - 1) as f64
        };
        assert!(
            (measured - expected).abs() < 0.15,
            "prefill {prefill}, decode {decode}: measured {measured:.3}, expected \
             {expected:.3} (lanes {occupancy:?})"
        );
    }
}

/// The measured launch table is a conservative bucket rule: a width
/// between two measured rows takes the next wider row, and a non-prefill
/// launch is charged the narrowest measured prefill cost, never zero.
#[test]
fn measured_launch_costs_price_the_launch_ladder() {
    assert_eq!(prefill_launch_cost_us(128), 36_000);
    assert_eq!(prefill_launch_cost_us(1024), 89_000);
    assert_eq!(prefill_launch_cost_us(129), 64_000);
    assert_eq!(prefill_launch_cost_us(2049), 265_000);
    assert_eq!(prefill_launch_cost_us(0), 36_000);
    assert!(prefill_launch_cost_us(8192) > 265_000);
}

/// Drive the real two-rank admission and confirmation barriers. Physical room
/// alone doesn't imply a wide wave: a C16 refill on a 32-slot boot must not
/// split. The same boot then gets a wide burst, a retry and a younger cohort.
#[test]
fn busy_join_limit_refills_sixteen_and_advances_wide_joins_in_fifo_order() {
    let world = WorldAdmission::with_timeout(2, Duration::from_secs(5));
    world.announce_initial(1, 2, &[false; 2]).unwrap();
    start_initial_on_idle_ranks(&world, 1);
    let medium = keys(2, 14);
    let wide = keys(3, 16);
    let later = keys(4, 2);
    let mut held = BTreeSet::new();
    let mut boundary = |step, resident, new: &[LaneKey], expected: &[LaneKey], deferred, retry| {
        for rank in 0..world.degree() {
            world.set_live(rank, resident);
        }
        if let Some(first) = new.first() {
            assert!(world.announce_join(first.wave, new.len(), &[]));
            held.extend(new.iter().copied());
        }
        let decisions = std::thread::scope(|scope| {
            // Only one rank reports decoding. The board applies the cap once,
            // not once per rank; both must name the identical lanes.
            let arrive = |rank| {
                world
                    .boundary(rank, step, 32 - resident, &held, JoinPeers { decoding: rank == 0 })
                    .unwrap()
            };
            let peer = scope.spawn(move || arrive(1));
            (arrive(0), peer.join().unwrap())
        });
        assert_eq!(decisions.0, decisions.1);
        assert_eq!(decisions.0.admit, expected, "step {step}");
        assert_eq!(decisions.0.width_deferred, deferred, "step {step}");
        let all: Vec<_> = expected.iter().map(|&key| (key, Outcome::Admitted)).collect();
        let mut other = all.clone();
        if retry {
            other[0].1 = Outcome::Retry;
        }
        let (c0, c1) = confirm_pair(&world, step, &all, &other);
        let confirmed = c0.unwrap();
        assert_eq!(confirmed, c1.unwrap());
        for key in confirmed.admitted {
            assert!(held.remove(&key));
        }
    };
    boundary(0, 2, &medium, &medium, 0, false);
    boundary(1, 16, &wide, &wide[..3], 13, true);
    boundary(2, 18, &later, &[wide[0], wide[3], wide[4]], 11, false);
    // Incumbents finish. Refill the eight newly needed rows in one decision,
    // not three, without skipping the older cohort in favor of `later`.
    boundary(3, 8, &[], &wide[5..13], 3, false);
    boundary(4, 16, &[], &wide[13..], 0, false);
    boundary(5, 19, &[], &later, 0, false);
    assert!(held.is_empty());
    assert_eq!(world.epoch(), 32);
    assert_eq!(world.pending_joins(), 0);
}

#[test]
fn busy_join_limit_does_not_throttle_a_prefill_only_boundary() {
    let world = WorldAdmission::with_timeout(1, Duration::from_secs(5));
    world.announce_initial(1, 16, &[false; 16]).unwrap();
    world.enter_wave(0, 1).unwrap();
    // These residents own slots, but none is decoding behind the new joins.
    world.set_live(0, 16);
    assert!(world.announce_join(2, 16, &[]));
    let waiting = keys(2, 16);
    let held = waiting.iter().copied().collect();
    let decision = world.boundary(0, 0, 16, &held, JoinPeers { decoding: false }).unwrap();
    assert_eq!(decision.admit, waiting);
    assert_eq!(decision.width_deferred, 0);
}

/// A burst joins as many lanes as there are free rows, not one: with two
/// running lanes and a batch of eight, the first boundary admits six, and
/// the 200 ms budget prefills two 1024-token launches per boundary (178 ms)
/// instead of one. The two lanes that did not fit are admitted as the
/// running lanes finish.
#[test]
fn a_burst_of_eight_into_two_running_lanes_fills_every_free_row() {
    let initial = keys(1, 2);
    let join = keys(2, 8);
    let chunks: std::collections::HashMap<LaneKey, usize> =
        join.iter().map(|key| (*key, 1)).collect();
    let (ranks, world) = run(
        2,
        4,
        8,
        initial.clone(),
        vec![(join.clone(), 0)],
        vec![(initial[0], 2), (initial[1], 3)],
        chunks,
    );
    assert!(
        world.aborted_reason().is_none(),
        "{:?}",
        world.aborted_reason()
    );
    let launches = &ranks[0];
    let prefills = |at: u64| {
        launches
            .iter()
            .filter(|launch| launch.step == at && launch.kind == LaunchKind::Prefill)
            .count()
    };
    assert_eq!(prefills(0), 2, "two 1024-token launches fit 200 ms");
    let decode = |at: u64| {
        launches
            .iter()
            .find(|launch| launch.step == at && launch.kind == LaunchKind::Decode)
            .map_or(0, |launch| launch.lanes.len())
    };
    assert_eq!(
        decode(0),
        4,
        "the first boundary admits six joiners, of which two prefill in time"
    );
    let prefilled: BTreeSet<LaneKey> = launches
        .iter()
        .filter(|launch| launch.kind == LaunchKind::Prefill)
        .flat_map(|launch| launch.lanes.iter().copied())
        .collect();
    assert_eq!(prefilled.len(), 8, "every burst lane is prefilled once");
    assert_eq!(decode(3), 8, "the drained burst decodes as eight lanes");
}

/// When every rank has no decoding lane, the boundary admits every waiting
/// cohort in one decision. Thirty-two arrivals that were announced as four
/// eight-lane joins are adopted at once, and a wave-like full prefill makes
/// all thirty-two live in that same boundary.
#[test]
fn thirty_two_arrivals_into_a_drained_server_are_admitted_in_one_boundary() {
    let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(10)));
    world.announce_initial(1, 1, &[false]).unwrap();
    std::thread::scope(|scope| {
        let entering = scope.spawn(|| world.enter_wave(0, 1));
        world.enter_wave(1, 1).unwrap();
        entering.join().unwrap().unwrap();
    });
    world.set_live(0, 1);
    world.set_live(1, 1);
    let waves = [2u64, 3, 4, 5];
    for wave in waves {
        assert!(world.announce_join(wave, 8, &[false; 8]));
    }
    // The running wave drained before any of the announced cohorts were
    // adopted.
    world.set_live(0, 0);
    world.set_live(1, 0);

    let held: BTreeSet<LaneKey> = waves.iter().flat_map(|wave| keys(*wave, 8)).collect();
    assert_eq!(held.len(), 32);
    let chunks: std::collections::HashMap<LaneKey, usize> =
        held.iter().map(|key| (*key, 1)).collect();
    let trace = Arc::new(Mutex::new(Vec::new()));
    let go = Arc::new(Barrier::new(3));
    let mut threads = Vec::new();
    for rank in 0..2 {
        let world = Arc::clone(&world);
        let trace = Arc::clone(&trace);
        let go = Arc::clone(&go);
        let held = held.clone();
        let chunks = chunks.clone();
        threads.push(std::thread::spawn(move || {
            let mut fake = FakeRank::new(rank, trace);
            fake.held = held;
            go.wait();
            fake.step(&world, 0, 32, None, &[], &chunks)
                .expect("drained boundary");
        }));
    }
    go.wait();
    for thread in threads {
        thread.join().expect("fake rank");
    }
    assert!(
        world.aborted_reason().is_none(),
        "{:?}",
        world.aborted_reason()
    );
    assert_eq!(world.epoch(), 32, "one epoch per admitted lane");
    assert_eq!(world.pending_joins(), 0, "every cohort is settled");
    let trace = trace.lock().unwrap();
    for rank in 0..2 {
        let rank_trace: Vec<&Launch> = trace.iter().filter(|l| l.rank == rank).collect();
        let decodes: Vec<&&Launch> = rank_trace
            .iter()
            .filter(|launch| launch.kind == LaunchKind::Decode)
            .collect();
        assert_eq!(
            decodes.len(),
            1,
            "one decode launch in the admission boundary"
        );
        assert_eq!(
            decodes[0].lanes.len(),
            32,
            "all thirty-two lanes live at once"
        );
        assert_eq!(
            rank_trace
                .iter()
                .filter(|launch| launch.kind == LaunchKind::Prefill)
                .count(),
            32,
            "a drained server prefills the whole set like a wave"
        );
    }
}

/// One two-wave restart: the first cohort drains, every rank leaves it at
/// its own time, and the next initial wave starts while one peer is still
/// in the old wave. The test front deliberately announces the next wave in
/// that window, which is what the production front does when it sees one
/// rank's live count drop to zero before its peers have left.
struct TwoWavePlan {
    w1_lanes: usize,
    w1_last_step: u64,
    w2_lanes: usize,
    /// Join cohorts: their lanes and the wave-2 step that first reports
    /// them at the boundary.
    joins: Vec<(Vec<LaneKey>, u64)>,
    w2_last_step: u64,
    chunks: std::collections::HashMap<LaneKey, usize>,
}

fn run_staggered_restart(
    degree: usize,
    plan: &TwoWavePlan,
) -> (
    Vec<Launch>,
    Arc<WorldAdmission>,
    Vec<Result<(), WorldError>>,
) {
    let world = Arc::new(WorldAdmission::with_timeout(
        degree,
        Duration::from_secs(10),
    ));
    let w1 = keys(1, plan.w1_lanes);
    world
        .announce_initial(1, w1.len(), &vec![false; w1.len()])
        .expect("wave 1 initial announcement");
    let trace = Arc::new(Mutex::new(Vec::new()));
    let w2_live = Arc::new(Barrier::new(degree + 1));
    let after_step0 = Arc::new(Barrier::new(degree + 1));
    let join_go = Arc::new(Barrier::new(degree + 1));
    let rank0_go = Arc::new(Barrier::new(2));
    let (ready_tx, ready_rx) = mpsc::channel();
    let mut errors = Vec::new();
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for rank in 0..degree {
            let world = Arc::clone(&world);
            let trace = Arc::clone(&trace);
            let w2_live = Arc::clone(&w2_live);
            let after_step0 = Arc::clone(&after_step0);
            let join_go = Arc::clone(&join_go);
            let rank0_go = Arc::clone(&rank0_go);
            let ready_tx = ready_tx.clone();
            handles.push(scope.spawn(move || -> Result<(), WorldError> {
                world.enter_wave(rank, 1)?;
                let mut fake = FakeRank::new(rank, Arc::clone(&trace));
                fake.live = keys(1, plan.w1_lanes);
                for step in 0..=plan.w1_last_step {
                    if step == plan.w1_last_step {
                        fake.live.clear();
                    }
                    world.set_live(rank, fake.live.len() + fake.joining.len());
                    fake.step(&world, step, 32, None, &[], &plan.chunks)?;
                }
                assert!(world.finish_wave(rank), "wave 1 promised no join");
                if rank == 0 {
                    ready_tx.send(()).expect("the front is collecting");
                    rank0_go.wait();
                    world.leave_wave(rank, 1)?;
                    world.enter_wave(rank, 2)?;
                } else {
                    // Do not leave until rank 0 is blocked entering wave 2.
                    // That is the production ordering: one rank reaches its
                    // next dispatch loop while a peer is still finishing the
                    // old one. It is the window in which the old round can
                    // outlive its wave.
                    world.wait_for_park("rank 0 entering wave 2", |s| {
                        s.phases[0] == Phase::Starting(2)
                    });
                    world.leave_wave(rank, 1)?;
                    world.enter_wave(rank, 2)?;
                }
                let mut fake = FakeRank::new(rank, Arc::clone(&trace));
                fake.live = keys(2, plan.w2_lanes);
                world.set_live(rank, fake.live.len());
                w2_live.wait();
                world.set_live(rank, fake.live.len() + fake.joining.len());
                let first = fake.step(&world, 0, 32, None, &[], &plan.chunks);
                // The front's join announcement happens between step 0 and
                // step 1; every rank must reach these barriers even when
                // step 0 failed, or the reproduction would hang instead of
                // reporting the stale boundary.
                after_step0.wait();
                join_go.wait();
                first?;
                for step in 1..=plan.w2_last_step {
                    let deliver: Vec<LaneKey> = plan
                        .joins
                        .iter()
                        .filter(|(_, at)| *at == step)
                        .flat_map(|(lanes, _)| lanes.iter().copied())
                        .collect();
                    world.set_live(rank, fake.live.len() + fake.joining.len());
                    fake.step(&world, step, 32, None, &deliver, &plan.chunks)?;
                }
                fake.live.clear();
                world.set_live(rank, 0);
                let _ = world.boundary(
                    rank,
                    plan.w2_last_step + 1,
                    32,
                    &BTreeSet::new(),
                    Default::default(),
                )?;
                let _ = world.confirm(rank, plan.w2_last_step + 1, &[])?;
                assert!(world.finish_wave(rank), "every announced join settled");
                world.leave_wave(rank, 2)?;
                Ok(())
            }));
        }
        drop(ready_tx);
        ready_rx.recv().expect("rank 0 finished wave 1");
        let kind = world.announce_cohort(2, plan.w2_lanes, &vec![false; plan.w2_lanes]);
        rank0_go.wait();
        w2_live.wait();
        after_step0.wait();
        let mut joins_announced = true;
        for (lanes, _) in &plan.joins {
            let canceled = vec![false; lanes.len()];
            joins_announced &= world.announce_join(lanes[0].wave, lanes.len(), &canceled);
        }
        // Every rank is waiting at `join_go`; release them even when an
        // assertion below will fail, or a poisoned world turns the test
        // into a 20-minute deadlock instead of a failed assertion.
        join_go.wait();
        for handle in handles {
            errors.push(handle.join().expect("a fake rank thread"));
        }
        assert_eq!(
            kind.expect("wave 2 announcement"),
            CohortKind::Initial,
            "wave 1 drained, so the next cohort is an initial wave"
        );
        assert!(
            joins_announced,
            "join announced: {:?}",
            world.aborted_reason()
        );
    });
    let trace = trace.lock().unwrap().clone();
    (trace, world, errors)
}

/// Shape (a): sixteen requests arrive as one cohort and decode to step 319;
/// a one-lane cohort is the next initial wave. When a fourteen-lane join
/// arrives beside it, every rank must still start the one-lane wave at
/// boundary 0 (the old round was consumed but not cleared), then adopt the
/// join at the next boundary and keep decoding. Before the generation reset
/// this aborts every rank with `called boundary step 0 while the world was
/// at step 319`, which is the GPU swarm's last warning.
#[test]
fn sixteen_lane_wave_then_a_fourteen_lane_join_survives_a_staggered_restart() {
    let join = keys(3, 14);
    let mut chunks = std::collections::HashMap::new();
    for key in &join {
        chunks.insert(*key, 1);
    }
    let plan = TwoWavePlan {
        w1_lanes: 16,
        w1_last_step: 319,
        w2_lanes: 1,
        joins: vec![(join.clone(), 1)],
        w2_last_step: 12,
        chunks,
    };
    let (trace, world, errors) = run_staggered_restart(4, &plan);
    for (rank, result) in errors.iter().enumerate() {
        if let Err(error) = result {
            panic!("rank {rank}: {error}");
        }
    }
    assert_eq!(world.epoch(), 14, "every fourteen-lane joiner was admitted");
    assert_eq!(world.pending_joins(), 0, "the join settled");
    assert!(
        world.aborted_reason().is_none(),
        "the staggered restart must not poison the world: {:?}",
        world.aborted_reason()
    );
    assert!(
        trace
            .iter()
            .any(|launch| launch.kind == LaunchKind::Decode && launch.lanes.len() == 15),
        "the running one-lane cohort and all fourteen joiners decoded together: {:?}",
        trace
            .iter()
            .filter(|launch| launch.kind == LaunchKind::Decode)
            .map(|launch| launch.lanes.len())
            .collect::<Vec<_>>()
    );
}

/// Shape (b): the first cohort finishes after one boundary; eight long
/// requests then arrive staggered while each other's prefill is in flight.
/// A join delivered after the next initial wave has consumed step 1 must
/// not be read as a fresh generation. All seven joiners must be admitted
/// and no rank may abort. The stale step in this shape is the one the 8 x
/// 20k GPU arm logged as `step 0 while the world was at step 1`.
#[test]
fn eight_staggered_long_joins_survive_a_staggered_restart() {
    let mut joins = Vec::new();
    let mut chunks = std::collections::HashMap::new();
    for index in 0..7u64 {
        let lanes = keys(3 + index, 1);
        chunks.insert(lanes[0], 20);
        joins.push((lanes, 1 + index));
    }
    let plan = TwoWavePlan {
        w1_lanes: 1,
        w1_last_step: 1,
        w2_lanes: 1,
        joins,
        w2_last_step: 90,
        chunks,
    };
    let (trace, world, errors) = run_staggered_restart(4, &plan);
    for (rank, result) in errors.iter().enumerate() {
        if let Err(error) = result {
            panic!("rank {rank}: {error}");
        }
    }
    assert_eq!(world.epoch(), 7, "every staggered long joiner was admitted");
    assert_eq!(world.pending_joins(), 0);
    assert!(
        world.aborted_reason().is_none(),
        "the staggered restart must not poison the world: {:?}",
        world.aborted_reason()
    );
    assert!(
        trace
            .iter()
            .any(|launch| launch.kind == LaunchKind::Decode && launch.lanes.len() == 8),
        "one initial lane and seven long joiners eventually decoded together: {:?}",
        trace
            .iter()
            .filter(|launch| launch.kind == LaunchKind::Decode)
            .map(|launch| launch.lanes.len())
            .collect::<Vec<_>>()
    );
}

/// A stale boundary is not a world fault. It refuses exactly the announced
/// join lanes and reports the next generation; the running cohort continues
/// at that step. Before this, the call poisoned the world and every rank
/// aborted with `called boundary step 0 while the world was at step N`.
#[test]
fn a_stale_boundary_refuses_the_join_and_keeps_the_running_cohort() {
    let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(5)));
    world.announce_initial(1, 1, &[false]).unwrap();
    std::thread::scope(|scope| {
        let one = scope.spawn(|| world.enter_wave(0, 1));
        world.enter_wave(1, 1).unwrap();
        one.join().unwrap().unwrap();
    });
    set_live_all(&world);
    let local = BTreeSet::new();
    let (d0, d1) = boundary_pair(&world, 5, 8, &local, &local);
    d0.unwrap();
    d1.unwrap();
    let join = keys(2, 2);
    assert!(world.announce_join(2, 2, &[false, false]));
    let held: BTreeSet<LaneKey> = join.iter().copied().collect();
    let (d0, d1) = boundary_pair(&world, 0, 8, &held, &held);
    let d0 = d0.expect("a stale boundary is a decision, not an abort");
    let d1 = d1.expect("a stale boundary is a decision, not an abort");
    assert_eq!(
        d0.stale.as_ref().map(|stale| stale.resume),
        Some(6),
        "the running cohort resumes after its consumed step"
    );
    assert_eq!(d1.stale.as_ref().map(|stale| stale.resume), Some(6));
    assert!(
        world.aborted_reason().is_none(),
        "a stale join must not poison the world"
    );
    assert_eq!(world.pending_joins(), 0, "the refused cohort settled");
    for key in &join {
        assert!(world.is_canceled(*key));
        assert!(
            world
                .refusal(*key)
                .is_some_and(|reason| reason.contains("admission boundary moved past")),
            "the front must have a typed refusal for {key:?}"
        );
    }
    let (d0, d1) = boundary_pair(&world, 6, 8, &local, &local);
    assert!(d0.unwrap().admit.is_empty());
    assert!(d1.unwrap().admit.is_empty());
    assert!(
        world.aborted_reason().is_none(),
        "the running cohort continues after the refusal"
    );
}

/// The counter is diagnostic; this also catches a state leak between
/// constructions.
#[test]
fn a_new_world_starts_idle() {
    let world = WorldAdmission::new(4);
    assert_eq!(world.degree(), 4);
    assert!(!world.joinable());
    assert_eq!(world.pending_joins(), 0);
    assert_eq!(world.epoch(), 0);
}

#[test]
fn quiet_consumed_bitmask_and_wide_match_bool_vec() {
    for degree in [1usize, 4, 63, 64, 65, 130] {
        let mut consumed = QuietConsumed::new(degree);
        assert!(!consumed.any());
        assert!(!consumed.all());
        for rank in 0..degree {
            assert!(!consumed.get(rank));
            consumed.set(rank);
            assert!(consumed.get(rank));
            assert!(consumed.any());
            assert_eq!(consumed.all(), rank + 1 == degree);
        }
        assert!(consumed.all());
    }
}

#[test]
fn atomic_mirrors_stay_in_sync_across_every_state_transition() {
    let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(5)));
    let assert_mirrors = |w: &WorldAdmission| {
        let s = w.lock();
        assert_eq!(w.pending_joins_count.load(Ordering::Acquire), s.joins.len());
        assert_eq!(
            w.initial_empty.load(Ordering::Acquire),
            s.initial.is_empty()
        );
        let expected_drain = !s.deferred.is_empty() && s.deferred.iter().all(|p| *p);
        assert_eq!(w.drain_waiting_flag.load(Ordering::Acquire), expected_drain);
        for r in 0..w.degree {
            assert_eq!(w.rank_slots[r].live.load(Ordering::Acquire), s.live[r]);
            assert_eq!(
                w.rank_slots[r].deferred.load(Ordering::Acquire),
                s.deferred[r]
            );
            assert_eq!(
                w.rank_slots[r].finished.load(Ordering::Acquire),
                s.finished[r]
            );
        }
    };

    assert_mirrors(&world);
    assert!(world.initial_waves().is_empty());
    assert_eq!(world.next_initial(), None);
    assert_eq!(world.outstanding_initial(), None);
    assert!(!world.is_initial_pending(1));

    world.announce_initial(1, 2, &[false, false]).unwrap();
    assert_mirrors(&world);
    assert_eq!(world.outstanding_initial(), Some(1));
    assert_eq!(world.next_initial(), Some((1, 2)));
    assert!(world.is_initial_pending(1));
    assert_eq!(world.initial_waves(), BTreeSet::from([1]));

    std::thread::scope(|scope| {
        let t0 = scope.spawn(|| world.enter_wave(0, 1));
        world.enter_wave(1, 1).unwrap();
        t0.join().unwrap().unwrap();
    });
    assert_mirrors(&world);
    assert!(world.initial_waves().is_empty());

    // Fast-path and transition checks for set_live and set_deferred.
    world.set_live(0, 3);
    world.set_live(1, 3);
    assert_mirrors(&world);
    world.set_live(0, 3); // fast path (unchanged > 0, not finished)
    assert_mirrors(&world);

    world.set_deferred(0, false); // fast path (already false)
    assert_mirrors(&world);
    world.set_deferred(0, true);
    assert!(!world.drain_waiting());
    assert_mirrors(&world);
    world.set_deferred(1, true);
    assert!(world.drain_waiting());
    assert_mirrors(&world);
    world.set_deferred(0, false);
    assert!(!world.drain_waiting());
    assert_mirrors(&world);

    // Pending joins mirror across announce_join, cancel, and promote_pending_joins.
    assert!(world.announce_join(2, 1, &[false]));
    assert_eq!(world.pending_joins(), 1);
    assert!(world.is_pending_join(LaneKey::new(2, 0)));
    assert_mirrors(&world);
    world.cancel(LaneKey::new(2, 0));
    assert_eq!(world.pending_joins(), 0);
    assert!(!world.is_pending_join(LaneKey::new(2, 0)));
    assert_mirrors(&world);

    assert!(world.announce_join(3, 1, &[false]));
    assert_eq!(world.pending_joins(), 1);
    let promoted = world.promote_pending_joins("test promote");
    assert_eq!(promoted, BTreeSet::from([3]));
    assert_eq!(world.pending_joins(), 0);
    assert_eq!(world.initial_waves(), BTreeSet::from([3]));
    assert_mirrors(&world);

    // finish_wave -> set_live resets finished mirror -> leave_wave clears flags.
    assert!(world.finish_wave(0));
    assert_mirrors(&world);
    world.set_live(0, 1);
    assert_mirrors(&world);
    assert!(world.finish_wave(0));
    assert!(world.finish_wave(1));
    assert_mirrors(&world);
    world.leave_wave(0, 1).unwrap();
    world.leave_wave(1, 1).unwrap();
    assert_mirrors(&world);
    // Out-of-range rank returns zeroed split without panicking.
    assert_eq!(world.last_wait_ns(99), [(0, 0); 2]);
}

/// An admission spin inside its budget takes a late peer's wake without a
/// park; with no spin the early rank parks at once. The budget is a
/// constructor argument, so the test reads no environment, and the park
/// count is the calling thread's own.
#[test]
fn an_admission_spin_decides_whether_an_early_rank_parks() {
    let held = BTreeSet::new();
    let arrive = |world: &WorldAdmission, rank| {
        let before = admit_parks();
        world
            .boundary(rank, 0, 1, &held, JoinPeers::default())
            .unwrap();
        admit_parks() - before
    };
    let long = WorldAdmission::with_timeout(2, Duration::from_secs(5))
        .with_spin(SpinBudget::from_us(25, 30_000_000));
    std::thread::scope(|scope| {
        let early = scope.spawn(|| arrive(&long, 0));
        std::thread::sleep(Duration::from_millis(2));
        let late = arrive(&long, 1);
        assert_eq!((early.join().unwrap(), late), (0, 0));
    });

    let zero = WorldAdmission::with_timeout(2, Duration::from_secs(5))
        .with_spin(SpinBudget::from_us(25, 0));
    std::thread::scope(|scope| {
        let early = scope.spawn(|| arrive(&zero, 0));
        zero.wait_for_park("the early rank parked", |s| s.cv_waiters == 1);
        let late = arrive(&zero, 1);
        // At least one park: a spurious futex wake re-parks and counts again.
        assert!(early.join().unwrap() >= 1, "the early rank parked");
        assert_eq!(late, 0, "the last arrival never parks");
    });
}

/// Regression for #998 (c93387 C64 stall on `package-p1387s60`): while slots
/// are occupied (`resident > 0`), join cohorts queued behind the head in
/// `state.joins` have already been delivered to every rank, so their
/// `delivered` flag must be recorded on the first boundary that observes all
/// their lanes. Otherwise, waiting longer than `ANNOUNCE_DEADLINE` (30 s) in a
/// busy FIFO queue causes `expire_undelivered` to falsely abort the world even
/// though the front delivered every lane immediately.
#[test]
fn queued_cohorts_delivered_while_busy_do_not_expire_past_announce_deadline() {
    let degree = 4;
    let mut world = WorldAdmission::with_deadlines(degree, Duration::from_secs(5), Duration::MAX);
    world.announce_initial(1, 4, &[false; 4]).unwrap();
    start_initial_on_idle_ranks(&world, 1);
    for rank in 0..degree {
        world.set_live(rank, 4);
    }

    // Queue multiple join cohorts behind 4 occupied slots (waves 1040..=1042),
    // all already delivered to every rank.
    let waves = [(1040u64, 2usize), (1041, 2), (1042, 1)];
    let mut local = BTreeSet::new();
    for &(wave, lanes) in &waves {
        assert!(world.announce_join(wave, lanes, &vec![false; lanes]));
        local.extend(keys(wave, lanes));
    }

    let run_boundary = |world: &WorldAdmission, step: u64, free: usize, local: &BTreeSet<LaneKey>| {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..degree)
                .map(|rank| {
                    scope.spawn(move || {
                        world.boundary(rank, step, free, local, JoinPeers { decoding: true })
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        })
    };
    let run_confirm =
        |world: &WorldAdmission, step: u64, admitted: &[LaneKey]| -> Vec<Result<Confirmation>> {
            let results: Vec<_> = admitted.iter().map(|&k| (k, Outcome::Admitted)).collect();
            std::thread::scope(|scope| {
                let handles: Vec<_> = (0..degree)
                    .map(|rank| {
                        let results = results.clone();
                        scope.spawn(move || world.confirm(rank, step, &results))
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

    // Step 0: every rank holds all lanes of waves 1040..=1042 while all 4
    // slots are occupied (`free == 0`). Every cohort is observed delivered.
    for res in run_boundary(&world, 0, 0, &local) {
        let d = res.expect("step 0 boundary succeeds");
        assert!(d.joins_pending && d.admit.is_empty());
    }
    for res in run_confirm(&world, 0, &[]) {
        res.expect("step 0 empty confirm succeeds");
    }

    // Age every queued cohort past `announce_deadline` (simulating >30 s of
    // legitimate FIFO wait under C64 saturation on 4 slots).
    world.announce_deadline = Duration::from_millis(50);
    {
        let mut state = world.lock();
        for cohort in state.joins.iter_mut() {
            cohort.announced_at -= world.announce_deadline + Duration::from_nanos(1);
        }
    }

    // Step 1: still `free == 0` past `announce_deadline`; none of the already
    // delivered cohorts (including non-front wave 1041) may expire.
    for res in run_boundary(&world, 1, 0, &local) {
        let d = res.expect("already-delivered queued cohorts must not expire while busy");
        assert!(d.joins_pending && d.admit.is_empty());
    }
    for res in run_confirm(&world, 1, &[]) {
        res.expect("step 1 empty confirm succeeds");
    }
    assert!(world.aborted_reason().is_none());

    // Drain the aged cohorts one slot at a time and verify strict FIFO
    // admission and confirmation across boundaries and confirms.
    let expected_fifo = [
        LaneKey::new(1040, 0),
        LaneKey::new(1040, 1),
        LaneKey::new(1041, 0),
        LaneKey::new(1041, 1),
        LaneKey::new(1042, 0),
    ];
    for (idx, expected_key) in expected_fifo.iter().enumerate() {
        let step = 2 + idx as u64;
        let decisions = run_boundary(&world, step, 1, &local);
        for res in decisions {
            let d = res.expect("FIFO admission of aged delivered cohort succeeds");
            assert_eq!(d.admit, vec![*expected_key]);
        }
        for res in run_confirm(&world, step, &[*expected_key]) {
            let c = res.expect("confirm succeeds while later aged cohorts remain queued");
            assert_eq!(c.admitted, vec![*expected_key]);
        }
        local.remove(expected_key);
    }
    assert_eq!(world.pending_joins(), 0);
    assert!(world.aborted_reason().is_none());
}

/// The dead-front fail-safe still applies to a non-front cohort whose lanes
/// genuinely failed to reach every rank within `announce_deadline`.
#[test]
fn undelivered_non_front_cohort_still_expires_after_announce_deadline() {
    let degree = 4;
    let mut world = WorldAdmission::with_deadlines(degree, Duration::from_secs(5), Duration::MAX);
    world.announce_initial(1, 4, &[false; 4]).unwrap();
    start_initial_on_idle_ranks(&world, 1);
    for rank in 0..degree {
        world.set_live(rank, 4);
    }
    assert!(world.announce_join(2, 1, &[false]));
    assert!(world.announce_join(3, 1, &[false]));

    let full: BTreeSet<LaneKey> = [LaneKey::new(2, 0), LaneKey::new(3, 0)].into();
    let missing_wave_3: BTreeSet<LaneKey> = [LaneKey::new(2, 0)].into();

    let run_step = |world: &WorldAdmission, step: u64| {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..degree)
                .map(|rank| {
                    let local = if rank == degree - 1 {
                        &missing_wave_3
                    } else {
                        &full
                    };
                    scope.spawn(move || {
                        world.boundary(rank, step, 0, local, JoinPeers { decoding: true })
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        })
    };

    for res in run_step(&world, 0) {
        let d = res.expect("step 0 before deadline succeeds");
        assert!(d.joins_pending && d.admit.is_empty());
    }
    world.announce_deadline = Duration::from_millis(50);
    {
        let mut state = world.lock();
        for cohort in state.joins.iter_mut() {
            cohort.announced_at -= world.announce_deadline + Duration::from_nanos(1);
        }
    }
    for res in run_step(&world, 1) {
        let err = res
            .expect_err("truly undelivered non-front cohort must abort")
            .to_string();
        assert!(
            err.contains("wave 3 was announced") && err.contains("did not reach every rank"),
            "unexpected abort reason: {err}"
        );
    }
    assert!(world.aborted_reason().is_some());
}

/// Marking a later cohort delivered must never let it leapfrog an undelivered
/// head cohort, and a drained boundary still admits only the contiguous FIFO
/// prefix whose lanes are present on this boundary.
#[test]
fn delivered_later_cohort_preserves_fifo_behind_undelivered_head_and_on_drain() {
    let degree = 2;
    let world = WorldAdmission::with_deadlines(degree, Duration::from_secs(5), Duration::MAX);
    world.announce_initial(1, 2, &[false; 2]).unwrap();
    start_initial_on_idle_ranks(&world, 1);
    for rank in 0..degree {
        world.set_live(rank, 2);
    }
    assert!(world.announce_join(2, 1, &[false]));
    assert!(world.announce_join(3, 1, &[false]));

    let both: BTreeSet<LaneKey> = [LaneKey::new(2, 0), LaneKey::new(3, 0)].into();
    let only_wave_2: BTreeSet<LaneKey> = [LaneKey::new(2, 0)].into();
    let only_wave_3: BTreeSet<LaneKey> = [LaneKey::new(3, 0)].into();

    // Step 0: wave 3 reached both ranks while head wave 2 is missing on rank 1.
    // Wave 3 is recorded delivered, but FIFO prevents admitting wave 3 ahead of wave 2.
    let (d0, d1) = boundary_pair(&world, 0, 2, &both, &only_wave_3);
    assert!(d0.unwrap().admit.is_empty());
    assert!(d1.unwrap().admit.is_empty());

    // At one fixed observation time, only the delivered wave is past its
    // grace. Scheduling either rank later must not age the missing FIFO head.
    {
        let mut state = world.lock();
        let grace = Duration::from_millis(50);
        let now = state.joins[0].announced_at;
        state.joins[1].announced_at = now - grace - Duration::from_nanos(1);
        assert!(world.expire_undelivered_at(&mut state, grace, now).is_none());
    }
    let (d0, d1) = boundary_pair(&world, 1, 2, &both, &only_wave_3);
    assert!(d0.unwrap().admit.is_empty());
    assert!(d1.unwrap().admit.is_empty());

    // Step 2: world drains (`resident == 0`), wave 2 is now on both ranks,
    // while wave 3 is temporarily omitted from rank 1's `local`. Even though
    // wave 3 was previously marked `delivered`, the drained boundary must only
    // reserve cohorts present in `round.local` on this boundary (wave 2 only).
    for rank in 0..degree {
        world.set_live(rank, 0);
    }
    let (d0, d1) = boundary_pair(&world, 2, 4, &both, &only_wave_2);
    assert_eq!(d0.unwrap().admit, vec![LaneKey::new(2, 0)]);
    assert_eq!(d1.unwrap().admit, vec![LaneKey::new(2, 0)]);
    let (c0, c1) = confirm_pair(
        &world,
        2,
        &[(LaneKey::new(2, 0), Outcome::Admitted)],
        &[(LaneKey::new(2, 0), Outcome::Admitted)],
    );
    assert_eq!(c0.unwrap().admitted, vec![LaneKey::new(2, 0)]);
    assert_eq!(c1.unwrap().admitted, vec![LaneKey::new(2, 0)]);

    // Step 3: wave 3 is present on both ranks and admits cleanly.
    let (d0, d1) = boundary_pair(&world, 3, 4, &only_wave_3, &only_wave_3);
    assert_eq!(d0.unwrap().admit, vec![LaneKey::new(3, 0)]);
    assert_eq!(d1.unwrap().admit, vec![LaneKey::new(3, 0)]);
    let (c0, c1) = confirm_pair(
        &world,
        3,
        &[(LaneKey::new(3, 0), Outcome::Admitted)],
        &[(LaneKey::new(3, 0), Outcome::Admitted)],
    );
    assert_eq!(c0.unwrap().admitted, vec![LaneKey::new(3, 0)]);
    assert_eq!(c1.unwrap().admitted, vec![LaneKey::new(3, 0)]);
    assert_eq!(world.pending_joins(), 0);
}

#[test]
fn lockfree_quiet_fast_path_runs_tp4_burst_and_confirm_exact() {
    let degree = 4;
    let steps = 500u64;
    let world = WorldAdmission::with_timeout(degree, Duration::from_secs(5));
    world.announce_initial(1, 2, &[false, false]).unwrap();
    for res in enter_all(&world, 1) {
        res.unwrap();
    }
    for rank in 0..degree {
        world.set_live(rank, 2);
    }
    let held = BTreeSet::new();
    let peers = JoinPeers { decoding: true };
    // Step 0 is a real boundary; after all 4 ranks depart, `quiet_fast` is armed for step 1.
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..degree)
            .map(|rank| {
                let held = &held;
                let world = &world;
                scope.spawn(move || {
                    let d = world.boundary(rank, 0, 8, held, peers).unwrap();
                    assert!(!d.quiet);
                    let c = world.confirm(rank, 0, &[]).unwrap();
                    assert_eq!(c.epoch, 0);
                })
            })
            .collect();
        for handle in handles {
            handle.join().unwrap();
        }
    });
    assert_ne!(
        world.quiet_fast.load(Ordering::Acquire),
        0,
        "quiet_fast should be armed once every rank departed step 0"
    );
    // Run 500 quiet steps across 4 ranks concurrently (without external step barrier,
    // exercising both lock-free step advance and any slow-path peer-wait fallback).
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..degree)
            .map(|rank| {
                let held = &held;
                let world = &world;
                scope.spawn(move || {
                    for step in 1..=steps {
                        let d = world.boundary(rank, step, 8, held, peers).unwrap();
                        assert!(d.quiet, "rank {rank} step {step} must be quiet");
                        assert_eq!(d.peers, peers);
                        assert!(d.admit.is_empty());
                        assert_eq!(d.epoch, 0);
                        let c = world.confirm(rank, step, &[]).unwrap();
                        assert_eq!(c.epoch, 0);
                        assert!(c.admitted.is_empty());
                    }
                })
            })
            .collect();
        for handle in handles {
            handle.join().unwrap();
        }
    });
    assert_eq!(world.quiet_steps(), steps * degree as u64);
    assert_eq!(world.epoch(), 0);
    assert!(world.aborted_reason().is_none());
}

#[test]
fn lockfree_quiet_fast_freezes_mid_step_and_clears_unconsumed_on_join() {
    let degree = 4;
    let world = WorldAdmission::with_timeout(degree, Duration::from_secs(5));
    world.announce_initial(1, 1, &[false]).unwrap();
    for res in enter_all(&world, 1) {
        res.unwrap();
    }
    for rank in 0..degree {
        world.set_live(rank, 1);
    }
    let empty = BTreeSet::new();
    let peers = JoinPeers { decoding: true };

    // Step 0 real boundary arms `quiet_fast` for step 1.
    std::thread::scope(|scope| {
        let hs: Vec<_> = (0..degree)
            .map(|r| {
                let world = &world;
                let empty = &empty;
                scope.spawn(move || world.boundary(r, 0, 8, empty, peers).unwrap())
            })
            .collect();
        for h in hs {
            assert!(!h.join().unwrap().quiet);
        }
    });
    assert_ne!(world.quiet_fast.load(Ordering::Acquire), 0);

    // Step 1 consumed by all 4 ranks lock-free -> `quiet_fast` advances to (step=2, mask=0).
    for r in 0..degree {
        let d = world.boundary(r, 1, 8, &empty, peers).unwrap();
        assert!(d.quiet);
        assert_eq!(world.confirm(r, 1, &[]).unwrap().epoch, 0);
    }
    assert_eq!(
        world.quiet_fast.load(Ordering::Acquire) >> QUIET_STEP_SHIFT,
        2
    );

    // Subcase A: unconsumed step 2 is cleared by `announce_join`, so ALL ranks take a real boundary.
    assert!(world.announce_join(2, 1, &[false]));
    assert_eq!(world.quiet_fast.load(Ordering::Acquire), 0);
    let join2 = BTreeSet::from([LaneKey::new(2, 0)]);
    std::thread::scope(|scope| {
        let hs: Vec<_> = (0..degree)
            .map(|r| {
                let world = &world;
                let join2 = &join2;
                scope.spawn(move || {
                    let d = world.boundary(r, 2, 8, join2, peers).unwrap();
                    assert!(!d.quiet, "unconsumed step 2 must become a real boundary");
                    assert_eq!(d.admit, vec![LaneKey::new(2, 0)]);
                    let c = world
                        .confirm(r, 2, &[(LaneKey::new(2, 0), Outcome::Admitted)])
                        .unwrap();
                    assert_eq!(c.epoch, 1);
                })
            })
            .collect();
        for h in hs {
            h.join().unwrap();
        }
    });
    assert_eq!(world.epoch(), 1);

    // Step 3 real empty boundary re-arms `quiet_fast` for step 4.
    std::thread::scope(|scope| {
        let hs: Vec<_> = (0..degree)
            .map(|r| {
                let world = &world;
                let empty = &empty;
                scope.spawn(move || world.boundary(r, 3, 8, empty, peers).unwrap())
            })
            .collect();
        for h in hs {
            assert!(!h.join().unwrap().quiet);
        }
    });
    assert_eq!(
        world.quiet_fast.load(Ordering::Acquire) >> QUIET_STEP_SHIFT,
        4
    );

    // Subcase B: Rank 0 consumes step 4 lock-free BEFORE `announce_join` arrives.
    // Step 4 MUST stay frozen as quiet for ranks 1..3; step 5 adopts join 3.
    let d0 = world.boundary(0, 4, 8, &empty, peers).unwrap();
    assert!(d0.quiet);
    assert_eq!(d0.epoch, 1);
    assert!(world.announce_join(3, 1, &[false]));
    assert_eq!(world.quiet_fast.load(Ordering::Acquire), 0);
    let join3 = BTreeSet::from([LaneKey::new(3, 0)]);
    for r in 1..degree {
        let d = world.boundary(r, 4, 8, &join3, peers).unwrap();
        assert!(d.quiet, "rank {r} must observe frozen quiet step 4");
        assert_eq!(d.epoch, 1);
        assert_eq!(world.confirm(r, 4, &[]).unwrap().epoch, 1);
    }
    assert_eq!(world.confirm(0, 4, &[]).unwrap().epoch, 1);
    std::thread::scope(|scope| {
        let hs: Vec<_> = (0..degree)
            .map(|r| {
                let world = &world;
                let join3 = &join3;
                scope.spawn(move || {
                    let d = world.boundary(r, 5, 8, join3, peers).unwrap();
                    assert!(!d.quiet, "step 5 must take a real boundary for join 3");
                    assert_eq!(d.admit, vec![LaneKey::new(3, 0)]);
                    let c = world
                        .confirm(r, 5, &[(LaneKey::new(3, 0), Outcome::Admitted)])
                        .unwrap();
                    assert_eq!(c.epoch, 2);
                })
            })
            .collect();
        for h in hs {
            h.join().unwrap();
        }
    });
    assert_eq!(world.epoch(), 2);
    assert!(world.aborted_reason().is_none());
}

#[test]
fn lockfree_quiet_fast_aborts_cleanly_and_wide_world_falls_back() {
    // 1. Abort seals both `quiet_fast` and `confirm_fast` immediately.
    let world = WorldAdmission::with_timeout(2, Duration::from_secs(5));
    world.announce_initial(1, 1, &[false]).unwrap();
    for res in enter_all(&world, 1) {
        res.unwrap();
    }
    set_live_all(&world);
    let empty = BTreeSet::new();
    let (d0, d1) = boundary_pair(&world, 0, 4, &empty, &empty);
    assert!(!d0.unwrap().quiet);
    assert!(!d1.unwrap().quiet);
    assert_ne!(world.quiet_fast.load(Ordering::Acquire), 0);
    world.abort("boom");
    assert_eq!(world.quiet_fast.load(Ordering::Acquire), 0);
    assert_eq!(world.confirm_fast.load(Ordering::Acquire), 0);
    assert!(world
        .boundary(0, 1, 4, &empty, JoinPeers::default())
        .unwrap_err()
        .0
        .contains("boom"));
    assert!(world.confirm(0, 0, &[]).unwrap_err().0.contains("boom"));

    // 2. Wide world (degree 16 > MAX_QUIET_FAST_DEGREE) works transparently on mutex path.
    let wide = WorldAdmission::with_timeout(16, Duration::from_secs(5));
    wide.announce_initial(1, 1, &[false]).unwrap();
    for res in enter_all(&wide, 1) {
        res.unwrap();
    }
    for r in 0..16 {
        wide.set_live(r, 1);
    }
    for step in 0..=3u64 {
        std::thread::scope(|scope| {
            let hs: Vec<_> = (0..16)
                .map(|r| {
                    let wide = &wide;
                    let empty = &empty;
                    scope.spawn(move || {
                        let d = wide
                            .boundary(r, step, 4, empty, JoinPeers { decoding: true })
                            .unwrap();
                        assert_eq!(d.quiet, step > 0);
                        let c = wide.confirm(r, step, &[]).unwrap();
                        assert_eq!(c.epoch, 0);
                    })
                })
                .collect();
            for h in hs {
                h.join().unwrap();
            }
        });
    }
    assert_eq!(wide.quiet_fast.load(Ordering::Acquire), 0);
    assert_eq!(wide.quiet_steps(), 16 * 3);
}

#[test]
fn lockfree_quiet_fast_concurrent_front_join_stress() {
    let degree = 4;
    let total_steps = 160u64;
    let total_joins = 16u64;
    let world = Arc::new(WorldAdmission::with_timeout(degree, Duration::from_secs(5)));
    world.announce_initial(1, 1, &[false]).unwrap();
    for res in enter_all(&world, 1) {
        res.unwrap();
    }
    for r in 0..degree {
        world.set_live(r, 1);
    }
    let delivered = Arc::new(Mutex::new(BTreeSet::<LaneKey>::new()));
    let step_barrier = Arc::new(std::sync::Barrier::new(degree));
    let front_delivered_all = std::sync::Barrier::new(degree + 1);
    let decisions: Vec<Mutex<Vec<Decision>>> = (0..degree).map(|_| Mutex::new(Vec::new())).collect();

    std::thread::scope(|scope| {
        let front_world = Arc::clone(&world);
        let front_delivered = Arc::clone(&delivered);
        let delivered_all = &front_delivered_all;
        let front = scope.spawn(move || {
            for idx in 0..total_joins {
                let wave = 2 + idx;
                std::thread::yield_now();
                let kind = front_world.announce_cohort(wave, 1, &[false]).unwrap();
                assert_eq!(kind, CohortKind::Join);
                front_delivered.lock().unwrap().insert(LaneKey::new(wave, 0));
            }
            delivered_all.wait();
        });

        let ranks: Vec<_> = (0..degree)
            .map(|rank| {
                let world = Arc::clone(&world);
                let delivered = Arc::clone(&delivered);
                let barrier = Arc::clone(&step_barrier);
                let log = &decisions[rank];
                let delivered_all = &front_delivered_all;
                scope.spawn(move || {
                    for step in 0..total_steps {
                        // Keep the concurrent portion, but give every singleton a
                        // real boundary after publication even if the front ran last.
                        if step == total_steps - total_joins {
                            delivered_all.wait();
                        }
                        let held = delivered.lock().unwrap().clone();
                        let d = world
                            .boundary(rank, step, 32, &held, JoinPeers { decoding: true })
                            .unwrap();
                        let results: Vec<_> =
                            d.admit.iter().map(|&key| (key, Outcome::Admitted)).collect();
                        let c = world.confirm(rank, step, &results).unwrap();
                        assert_eq!(c.admitted, d.admit);
                        log.lock().unwrap().push(d);
                        barrier.wait();
                    }
                })
            })
            .collect();

        front.join().unwrap();
        for handle in ranks {
            handle.join().unwrap();
        }
    });

    assert_eq!(world.epoch(), total_joins);
    assert_eq!(world.pending_joins(), 0);
    assert!(world.aborted_reason().is_none());
    let base = decisions[0].lock().unwrap();
    for (rank, log) in decisions.iter().enumerate().skip(1) {
        assert_eq!(
            *log.lock().unwrap(),
            *base,
            "rank {rank} must observe the exact same decision sequence as rank 0"
        );
    }
}

/// Above `refill::WIDTH` (`resident >= 16`) with `peers.decoding == true`,
/// consecutive fresh single-lane HTTP arrivals delivered on every rank are
/// coalesced in strict FIFO order up to `busy_join_limit` (using the leader's
/// measured short-turn admission cost once observed), stopping cleanly at any
/// undelivered gap and handling partial retries without losing FIFO order.
#[test]
fn busy_wide_wave_admits_delivered_singleton_fifo_prefix_up_to_measured_turn_limit() {
    let world = WorldAdmission::with_timeout(4, Duration::from_secs(5));
    world.announce_initial(1, 56, &[false; 56]).unwrap();
    start_initial_on_idle_ranks(&world, 1);
    for rank in 0..4 {
        world.set_live(rank, 56);
    }
    let waves: Vec<LaneKey> = (2..=9).map(|w| LaneKey::new(w, 0)).collect();
    for &key in &waves {
        assert!(world.announce_join(key.wave, 1, &[false]));
    }
    let run_step = |step: u64,
                    held_per_rank: &[BTreeSet<LaneKey>; 4],
                    retry_key: Option<LaneKey>|
     -> (Decision, Confirmation) {
        let mut decisions = Vec::with_capacity(4);
        let mut confirmations = Vec::with_capacity(4);
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (rank, held_rank) in held_per_rank.iter().enumerate() {
                let held = held_rank.clone();
                let world_ref = &world;
                handles.push(scope.spawn(move || {
                    let d = world_ref
                        .boundary(rank, step, 8, &held, JoinPeers { decoding: true })
                        .unwrap();
                    let results: Vec<_> = d
                        .admit
                        .iter()
                        .map(|&k| {
                            let outcome = if Some(k) == retry_key && rank == 2 {
                                Outcome::Retry
                            } else {
                                Outcome::Admitted
                            };
                            (k, outcome)
                        })
                        .collect();
                    let c = world_ref.confirm(rank, step, &results).unwrap();
                    (d, c)
                }));
            }
            for h in handles {
                let (d, c) = h.join().unwrap();
                decisions.push(d);
                confirmations.push(c);
            }
        });
        for rank in 1..4 {
            assert_eq!(decisions[rank], decisions[0]);
            assert_eq!(confirmations[rank], confirmations[0]);
        }
        (decisions.remove(0), confirmations.remove(0))
    };

    // Two turns fit the ordinary 101.8 ms budget; at 56 resident lanes
    // the third fresh FIFO reservation need not wait a decode round.
    let all: BTreeSet<LaneKey> = waves.iter().copied().collect();
    let held_all = [all.clone(), all.clone(), all.clone(), all.clone()];
    let (d0, c0) = run_step(0, &held_all, None);
    assert_eq!(d0.admit, waves[..3]);
    assert_eq!(d0.width_deferred, 5);
    assert_eq!(c0.admitted, waves[..3]);

    // Only w5 is delivered on all ranks. Do not use a credit to cross
    // the missing w6 or pull w7 forward.
    let mut rem: BTreeSet<LaneKey> = waves[3..].iter().copied().collect();
    let mut rank3_missing_w6 = rem.clone();
    rank3_missing_w6.remove(&waves[4]);
    let held_gap = [rem.clone(), rem.clone(), rem.clone(), rank3_missing_w6];
    let (d1, c1) = run_step(1, &held_gap, None);
    assert_eq!(d1.admit, vec![waves[3]]);
    assert_eq!(d1.width_deferred, 0);
    assert_eq!(c1.admitted, vec![waves[3]]);
    rem.remove(&waves[3]);

    // Step 2: leader publishes measured Blackwell short-turn cost (12 ms ->
    // 101.8 / 12 = 8 turns). The remaining four fit the original budget;
    // rank 2 retries w6 while w7..w9 settle normally.
    world.observe_join_turn_cost_us(12_000);
    let held_rem = [rem.clone(), rem.clone(), rem.clone(), rem.clone()];
    let (d2, c2) = run_step(2, &held_rem, Some(waves[4]));
    assert_eq!(d2.admit, waves[4..].to_vec());
    assert_eq!(d2.width_deferred, 0);
    assert_eq!(c2.retry, vec![waves[4]]);
    assert_eq!(c2.admitted, waves[5..]);

    // Step 3: retried w6 finishes cleanly on the next boundary.
    let only_w6: BTreeSet<LaneKey> = [waves[4]].into_iter().collect();
    let held_w6 = [
        only_w6.clone(),
        only_w6.clone(),
        only_w6.clone(),
        only_w6.clone(),
    ];
    let (d3, c3) = run_step(3, &held_w6, None);
    assert_eq!(d3.admit, vec![waves[4]]);
    assert_eq!(c3.admitted, vec![waves[4]]);
    assert_eq!(world.pending_joins(), 0);
    assert_eq!(world.epoch(), 8);
}

#[test]
fn busy_join_limit_scales_above_sixty_four_while_keeping_narrow_fleets_unchanged() {
    // At resident + eligible <= 64, behavior stays bit-identical to the legacy rule.
    assert_eq!(busy_join_limit_with_cost(16, 16, 36_000), 3);
    assert_eq!(busy_join_limit_with_cost(32, 32, 36_000), 3);
    assert_eq!(busy_join_limit_with_cost(60, 4, 89_000), 1);
    assert_eq!(busy_join_limit_with_cost(48, 16, 89_000), 1);

    // Above 64 total lanes, admission scales to >= 32 (or ceil(fleet / 16))
    // so C128-C512 fleets replenish finished turns instead of starving at 1/step.
    assert_eq!(busy_join_limit_with_cost(60, 5, 89_000), 5);
    assert_eq!(busy_join_limit_with_cost(80, 176, 89_000), 32);
    assert_eq!(busy_join_limit_with_cost(200, 312, 89_000), 32);
    assert_eq!(busy_join_limit_with_cost(512, 256, 89_000), 48);

    // Drive WorldAdmission with 80 resident lanes and 40 eligible joiners (C120):
    // 32 joiners admit in one FIFO boundary instead of 1.
    let world = WorldAdmission::with_timeout(1, Duration::from_secs(5));
    world.announce_initial(1, 80, &[false; 80]).unwrap();
    world.enter_wave(0, 1).unwrap();
    world.set_live(0, 80);
    let burst = keys(2, 40);
    assert!(world.announce_join(2, burst.len(), &[]));
    let held: BTreeSet<LaneKey> = burst.iter().copied().collect();
    let decision = world
        .boundary(0, 1, 40, &held, JoinPeers { decoding: true })
        .unwrap();
    assert_eq!(decision.admit, burst[..32]);
    assert_eq!(decision.width_deferred, 8);
}
