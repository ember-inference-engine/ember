//! The world-agreed no-join word (#998).
//!
//! A steady round whose boundary decision is empty and whose membership is
//! inert publishes a word for the next step. Every rank that reads the same
//! word skips the boundary with the same empty decision; a join announced
//! before the first rank reads it retires the word and the next step takes the
//! real boundary. These tests drive the protocol directly, with the same
//! plan-board ordering the production caller has: one barrier per step.
//!
//! The matrix is widths 1..=32 at four ranks (every legal lane count into a
//! 64-slot window) plus degrees 1, 2, 3, 5, 8, 16 and 32 at widths 1 and 32,
//! so a one-token join and a full-width join are both covered at every rank
//! count the coordinator supports.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::Duration;

use super::*;
use crate::continuous::{Decision, JoinPeers, LaneKey, Outcome, Result, WorldAdmission};

#[derive(Debug, Clone, PartialEq, Eq)]
struct StepRecord {
    step: u64,
    quiet: bool,
    admit: Vec<LaneKey>,
    epoch: u64,
}

#[derive(Debug, Clone)]
enum Arrival {
    /// Announce `lanes` of `wave`; the ranks hold its keys from `deliver_at`.
    Join {
        wave: u64,
        lanes: usize,
        deliver_at: u64,
    },
    Cancel(LaneKey),
    /// Every rank publishes the single-path park, or releases it.
    Defer(bool),
}

#[derive(Default)]
struct Front {
    deliveries: Mutex<Vec<(u64, Vec<LaneKey>)>>,
    deferred: AtomicBool,
}

impl Front {
    fn local(&self, step: u64) -> BTreeSet<LaneKey> {
        self.deliveries
            .lock()
            .expect("deliveries")
            .iter()
            .filter(|(at, _)| *at <= step)
            .flat_map(|(_, keys)| keys.iter().copied())
            .collect()
    }
}

/// Drive `steps` boundaries on `degree` ranks at `width` lanes each. The
/// controller applies `arrivals` at the ready barrier of their step, before
/// any rank calls its boundary, exactly as the front announces between two
/// plans.
fn drive(
    degree: usize,
    width: usize,
    steps: u64,
    arrivals: &[(u64, Arrival)],
) -> Vec<Vec<StepRecord>> {
    assert!(width <= 32);
    let world = Arc::new(WorldAdmission::with_timeout(
        degree,
        Duration::from_secs(10),
    ));
    world
        .announce_initial(1, width, &vec![false; width])
        .expect("initial announcement");
    let ready = Arc::new(Barrier::new(degree + 1));
    let go = Arc::new(Barrier::new(degree + 1));
    let done = Arc::new(Barrier::new(degree + 1));
    let front = Arc::new(Front::default());
    let records: Arc<Mutex<Vec<Vec<StepRecord>>>> =
        Arc::new(Mutex::new(vec![Vec::with_capacity(steps as usize); degree]));
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(degree);
        for rank in 0..degree {
            let world = Arc::clone(&world);
            let ready = Arc::clone(&ready);
            let go = Arc::clone(&go);
            let done = Arc::clone(&done);
            let front = Arc::clone(&front);
            let records = Arc::clone(&records);
            handles.push(scope.spawn(move || {
                world.enter_wave(rank, 1).expect("enter the wave");
                world.set_live(rank, width);
                for step in 0..steps {
                    ready.wait();
                    let free = if front.deferred.load(Ordering::Relaxed) {
                        0
                    } else {
                        64 - width
                    };
                    go.wait();
                    let local = front.local(step);
                    let decision = world
                        .boundary(rank, step, free, &local, JoinPeers::default())
                        .unwrap_or_else(|error| {
                            panic!("rank {rank} step {step} boundary: {error}")
                        });
                    if !decision.admit.is_empty() {
                        let results: Vec<(LaneKey, Outcome)> = decision
                            .admit
                            .iter()
                            .map(|key| (*key, Outcome::Admitted))
                            .collect();
                        world.confirm(rank, step, &results).unwrap_or_else(|error| {
                            panic!("rank {rank} step {step} confirm: {error}")
                        });
                    }
                    records.lock().expect("records")[rank].push(StepRecord {
                        step,
                        quiet: decision.quiet,
                        admit: decision.admit,
                        epoch: decision.epoch,
                    });
                    done.wait();
                }
            }));
        }
        for step in 0..steps {
            ready.wait();
            for (at, arrival) in arrivals {
                if *at != step {
                    continue;
                }
                match arrival {
                    Arrival::Join {
                        wave,
                        lanes,
                        deliver_at,
                    } => {
                        assert!(
                            world.announce_join(*wave, *lanes, &vec![false; *lanes]),
                            "step {step}: wave {wave} joins"
                        );
                        let keys: Vec<LaneKey> =
                            (0..*lanes).map(|lane| LaneKey::new(*wave, lane)).collect();
                        front
                            .deliveries
                            .lock()
                            .expect("deliveries")
                            .push((*deliver_at, keys));
                    }
                    Arrival::Cancel(key) => world.cancel(*key),
                    Arrival::Defer(parked) => {
                        front.deferred.store(*parked, Ordering::Relaxed);
                        for rank in 0..degree {
                            world.set_deferred(rank, *parked);
                        }
                    }
                }
            }
            go.wait();
            done.wait();
        }
        for handle in handles {
            handle.join().expect("a rank thread");
        }
    });
    let records = Arc::try_unwrap(records)
        .map_err(|_| ())
        .expect("records")
        .into_inner()
        .expect("records");
    for (rank, record) in records.iter().enumerate().take(degree) {
        assert_eq!(record.len(), steps as usize, "rank {rank} steps");
        for (step, entry) in record.iter().enumerate() {
            assert_eq!(entry.step, step as u64, "rank {rank} order");
        }
    }
    records
}

/// Every rank saw the same word, the same delta and the same epoch; a quiet
/// step is empty and does not move the epoch.
fn assert_agreement(records: &[Vec<StepRecord>], steps: u64) {
    let mut epoch = 0;
    for step in 0..steps as usize {
        let first = &records[0][step];
        for (rank, record) in records.iter().enumerate().skip(1) {
            assert_eq!(
                first.quiet, record[step].quiet,
                "step {step}: rank {rank} disagrees on the word"
            );
            assert_eq!(
                first.admit, record[step].admit,
                "step {step}: rank {rank} disagrees on the delta"
            );
            assert_eq!(
                first.epoch, record[step].epoch,
                "step {step}: rank {rank} disagrees on the epoch"
            );
        }
        if first.quiet {
            assert!(first.admit.is_empty(), "step {step}: a quiet step admits");
            assert_eq!(
                first.epoch, epoch,
                "step {step}: a quiet step moves the epoch"
            );
        }
        epoch = first.epoch;
    }
}

fn quiet_pattern(records: &[Vec<StepRecord>], steps: u64) -> Vec<bool> {
    (0..steps as usize)
        .map(|step| records[0][step].quiet)
        .collect()
}

fn make_world(degree: usize) -> Arc<WorldAdmission> {
    Arc::new(WorldAdmission::with_timeout(
        degree,
        Duration::from_secs(10),
    ))
}

fn initial(world: &Arc<WorldAdmission>, degree: usize, width: usize) {
    world
        .announce_initial(1, width, &vec![false; width])
        .expect("initial");
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(degree);
        for rank in 0..degree {
            let world = Arc::clone(world);
            handles.push(scope.spawn(move || world.enter_wave(rank, 1)));
        }
        for handle in handles {
            handle.join().expect("enter").expect("enter");
        }
    });
}

fn boundary_all(
    world: &Arc<WorldAdmission>,
    degree: usize,
    step: u64,
    free: usize,
    local: &BTreeSet<LaneKey>,
) -> Vec<Result<Decision>> {
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(degree);
        for rank in 0..degree {
            let world = Arc::clone(world);
            let local = local.clone();
            handles.push(
                scope.spawn(move || world.boundary(rank, step, free, &local, JoinPeers::default())),
            );
        }
        handles
            .into_iter()
            .map(|handle| handle.join().expect("boundary"))
            .collect()
    })
}

#[test]
fn a_steady_round_skips_every_boundary_after_the_first_for_every_width() {
    for width in 1..=32 {
        let records = drive(4, width, 8, &[]);
        assert_agreement(&records, 8);
        assert_eq!(
            quiet_pattern(&records, 8),
            vec![false, true, true, true, true, true, true, true],
            "width {width}"
        );
        for record in &records[0] {
            assert!(record.admit.is_empty(), "width {width}: steady admit");
        }
    }
}

#[test]
fn a_join_delivered_at_a_real_boundary_is_adopted_on_every_rank() {
    for width in 1..=32 {
        let wave = 20 + width as u64;
        let records = drive(
            4,
            width,
            7,
            &[(
                2,
                Arrival::Join {
                    wave,
                    lanes: width,
                    deliver_at: 2,
                },
            )],
        );
        assert_agreement(&records, 7);
        // Step 1 is the last word written before the arrival; the announcement
        // retires step 2's word, so 2 must be a real boundary. The join is
        // reserved there and adopted, then 3 is the settled boundary.
        assert_eq!(
            quiet_pattern(&records, 7),
            vec![false, true, false, false, true, true, true],
            "width {width}"
        );
        let admit = &records[0][2].admit;
        assert_eq!(admit.len(), width, "width {width}: the join is admitted");
        assert_eq!(
            records[0][2].epoch, width as u64,
            "width {width}: one epoch"
        );
    }
}

#[test]
fn a_join_announced_before_the_word_is_read_takes_the_real_boundary() {
    for width in 1..=32 {
        let wave = 70 + width as u64;
        let records = drive(
            4,
            width,
            8,
            &[(
                2,
                Arrival::Join {
                    wave,
                    lanes: width,
                    deliver_at: 3,
                },
            )],
        );
        assert_agreement(&records, 8);
        // The arrival clears the unconsumed word for step 2. Step 2 is real
        // and adopts nothing (the lanes are not held yet); step 3 is real and
        // adopts them; step 4 is the first settled quiet step.
        assert_eq!(
            quiet_pattern(&records, 8),
            vec![false, true, false, false, false, true, true, true],
            "width {width}"
        );
        assert!(records[0][2].admit.is_empty(), "width {width}: not at 2");
        assert_eq!(
            records[0][3].admit.len(),
            width,
            "width {width}: adopted at 3"
        );
        assert_eq!(records[0][3].epoch, width as u64);
    }
}

#[test]
fn a_join_after_one_rank_reads_the_word_is_parked_to_the_next_real_boundary() {
    // Direct protocol: the freeze-on-first-consume rule. Rank 0 reads step 1's
    // word; a join announced after that must not split the ranks, and all
    // four still skip step 1; the join is adopted at the next real boundary.
    for width in [1, 32] {
        let degree = 4;
        let free = 64 - width;
        let wave = 500 + width as u64;
        let world = make_world(degree);
        initial(&world, degree, width);
        for rank in 0..degree {
            world.set_live(rank, width);
        }
        let empty = BTreeSet::new();
        let step0 = boundary_all(&world, degree, 0, free, &empty);
        assert!(step0
            .iter()
            .all(|decision| !decision.as_ref().expect("step 0").quiet));
        // Rank 0 consumes the word for step 1 alone.
        let first = world
            .boundary(0, 1, free, &empty, JoinPeers::default())
            .expect("rank 0 step 1");
        assert!(first.quiet, "width {width}: the word is live");
        assert!(world.announce_join(wave, width, &vec![false; width]));
        let keys: BTreeSet<LaneKey> = (0..width).map(|lane| LaneKey::new(wave, lane)).collect();
        let rest: Vec<Result<Decision>> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for rank in 1..degree {
                let world = Arc::clone(&world);
                let keys = keys.clone();
                handles.push(
                    scope.spawn(move || world.boundary(rank, 1, free, &keys, JoinPeers::default())),
                );
            }
            handles
                .into_iter()
                .map(|handle| handle.join().expect("peer step 1"))
                .collect()
        });
        for decision in &rest {
            let decision = decision.as_ref().expect("a frozen word");
            assert!(decision.quiet, "width {width}: the word is frozen");
            assert_eq!(decision.epoch, 0);
        }
        // Step 2 has no word (the join is pending) and adopts on every rank.
        let step2 = boundary_all(&world, degree, 2, free, &keys);
        for decision in &step2 {
            let decision = decision.as_ref().expect("step 2");
            assert!(!decision.quiet);
            assert_eq!(decision.admit.len(), width, "width {width}: admitted");
            assert_eq!(decision.epoch, width as u64);
        }
        assert!(world.aborted_reason().is_none());
    }
}

#[test]
fn a_cancel_before_adoption_never_admits_and_keeps_the_world_running() {
    for width in [1, 4, 32] {
        let wave = 900 + width as u64;
        let key = LaneKey::new(wave, 0);
        let mut arrivals = vec![
            (
                2,
                Arrival::Join {
                    wave,
                    lanes: width,
                    deliver_at: 4,
                },
            ),
            (3, Arrival::Cancel(key)),
        ];
        for lane in 1..width {
            arrivals.push((3, Arrival::Cancel(LaneKey::new(wave, lane))));
        }
        let records = drive(4, width, 7, &arrivals);
        assert_agreement(&records, 7);
        for step in 0..7 {
            assert!(
                records[0][step as usize].admit.is_empty(),
                "width {width}: step {step} admitted a canceled lane"
            );
        }
        assert_eq!(records[0][6].epoch, 0);
    }
}

#[test]
fn a_drained_rank_retires_the_word_and_the_word_resumes_after_the_park() {
    for width in [1, 4, 32] {
        let records = drive(
            4,
            width,
            8,
            &[(3, Arrival::Defer(true)), (5, Arrival::Defer(false))],
        );
        assert_agreement(&records, 8);
        // Steps 0 and 1 are real/quiet; step 2's word is retired by the park
        // before any rank reads it, so 3 is real; 4 is real (still parked);
        // 5 is real (the park is released); 6 resumes.
        assert_eq!(
            quiet_pattern(&records, 8),
            vec![false, true, true, false, false, false, true, true],
            "width {width}"
        );
    }
}

#[test]
fn the_word_is_off_by_one_after_a_skipped_step_at_every_degree() {
    // A one-lane join is the one-token boundary; a 32-lane join is the widest
    // legal delta. Both must keep the ranks' step counters aligned.
    for degree in [1, 2, 3, 5, 8, 16, 32] {
        for width in [1, 32] {
            let wave = 10_000 + degree as u64 * 100 + width as u64;
            let records = drive(
                degree,
                width,
                6,
                &[(
                    2,
                    Arrival::Join {
                        wave,
                        lanes: width,
                        deliver_at: 3,
                    },
                )],
            );
            assert_agreement(&records, 6);
            assert_eq!(
                quiet_pattern(&records, 6),
                vec![false, true, false, false, false, true],
                "degree {degree} width {width}"
            );
            assert_eq!(records[0][3].epoch, width as u64);
        }
    }
}

#[test]
fn stopping_before_the_word_is_consumed_fails_every_rank() {
    let degree = 4;
    let world = make_world(degree);
    initial(&world, degree, 1);
    for rank in 0..degree {
        world.set_live(rank, 1);
    }
    let empty = BTreeSet::new();
    let step0 = boundary_all(&world, degree, 0, 63, &empty);
    assert!(step0.into_iter().all(|decision| decision.is_ok()));
    // The word for step 1 is written; stop before any rank reads it.
    world.abort("test stop before the word");
    let errors = boundary_all(&world, degree, 1, 63, &empty);
    assert!(
        errors.iter().all(|result| result.is_err()),
        "every rank stops"
    );
}

#[test]
fn stopping_after_a_skipped_step_fails_the_next_boundary() {
    let degree = 4;
    let world = make_world(degree);
    initial(&world, degree, 1);
    for rank in 0..degree {
        world.set_live(rank, 1);
    }
    let empty = BTreeSet::new();
    for step in 0..=1 {
        let decisions = boundary_all(&world, degree, step, 63, &empty);
        for decision in decisions {
            let decision = decision.expect("a live world");
            assert_eq!(decision.quiet, step == 1, "step {step}");
        }
    }
    world.abort("test stop after the word");
    let errors = boundary_all(&world, degree, 2, 63, &empty);
    assert!(
        errors.iter().all(|result| result.is_err()),
        "every rank stops"
    );
}

#[test]
fn an_empty_confirmation_returns_without_a_peer_barrier() {
    let degree = 4;
    let world = make_world(degree);
    initial(&world, degree, 1);
    for rank in 0..degree {
        world.set_live(rank, 1);
    }
    let empty = BTreeSet::new();
    let decisions = boundary_all(&world, degree, 0, 63, &empty);
    let epoch = decisions[0].as_ref().expect("step 0").epoch;
    // Only rank 0 confirms: an empty delta must not wait for the other three.
    let confirmation = world.confirm(0, 0, &[]).expect("empty confirmation");
    assert_eq!(confirmation.epoch, epoch);
    assert!(confirmation.admitted.is_empty());
    assert!(world.aborted_reason().is_none());
}

/// The production boundary loop, not the protocol alone: `continuous_boundary`
/// takes the word with dummy live lanes and never waits for an empty
/// confirmation. Width 1 is the one-token steady round; width 32 is a full
/// window at a 33-lane batch.
#[test]
fn continuous_boundary_skips_the_joinless_round_at_widths_one_and_thirty_two() {
    use std::collections::VecDeque;
    use std::sync::atomic::AtomicBool;

    use crate::serve::sim4::sim::{sim_serving, SimConfig};
    use crate::serve::sim4::{with_hooks, Hooks};
    use crate::serve::{DeferredWave, Live, Serving, WaveAdmissionContext};

    for width in [1usize, 32] {
        let degree = 4;
        let rank_world = crate::rank_group::RankWorld::with_gate_timeout(
            (0..degree).map(|rank| rank as i32).collect(),
            Duration::from_secs(10),
        )
        .expect("a four-rank world");
        let admission = make_world(degree);
        admission
            .announce_initial(1, width, &vec![false; width])
            .expect("initial");
        let config = SimConfig {
            max_batch: 33,
            ..SimConfig::default()
        };
        let mut failures = Vec::new();
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for rank in 0..degree {
                let rank_world = Arc::clone(&rank_world);
                let admission = Arc::clone(&admission);
                let config = config.clone();
                handles.push(scope.spawn(move || -> Vec<String> {
                    let hooks = Hooks {
                        world: Arc::clone(&rank_world),
                        rank,
                        ordinal: 0,
                        launches: Arc::new(Mutex::new(Vec::new())),
                        prefill_delay: Duration::from_millis(1),
                        decode_delay: Arc::new(|_| Duration::from_millis(1)),
                        refuse_next_state: std::cell::Cell::new(false),
                        perturbation: None,
                        perturb_calls: std::cell::Cell::new(0),
                        perturb_fired: Arc::new(AtomicBool::new(false)),
                    };
                    with_hooks(hooks, || -> Vec<String> {
                        let mut serving: Serving = sim_serving(&config, rank, &rank_world);
                        serving.begin_wave(1);
                        serving.max_batch = 33;
                        let conn = super::RankConn::new();
                        let mut lives: Vec<Live> = (0..width)
                            .map(|slot| {
                                let mut lane = test_live(conn.lane());
                                lane.slot = slot as i64;
                                lane.state_slot = slot as i64 + 1;
                                lane.budget = u32::MAX;
                                lane.pending = 0;
                                lane
                            })
                            .collect();
                        let mut held = VecDeque::new();
                        let mut joining = Vec::new();
                        let mut deferred = DeferredWave::default();
                        let ctx = WaveAdmissionContext {
                            admission: &admission,
                            rank,
                            wave: 1,
                        };
                        let mut step = 0u64;
                        let mut admitted_here = 0usize;
                        let mut oldest_admitted = None;
                        let mut first_error = None;
                        let mut errors = Vec::new();
                        admission.enter_wave(rank, 1).expect("enter the wave");
                        for _ in 0..5 {
                            admission.set_live(rank, lives.len());
                            if let Err(error) = serving.continuous_boundary(
                                &mut held,
                                &mut lives,
                                &mut joining,
                                &mut deferred,
                                &ctx,
                                &mut step,
                                &mut admitted_here,
                                &mut oldest_admitted,
                                &mut first_error,
                            ) {
                                errors.push(format!("{error:#}"));
                                break;
                            }
                            step += 1;
                        }
                        if admitted_here != 0 {
                            errors.push(format!("rank {rank} admitted {admitted_here}"));
                        }
                        if let Some(error) = first_error {
                            errors.push(format!("rank {rank} first error: {error:#}"));
                        }
                        errors
                    })
                }));
            }
            for handle in handles {
                failures.extend(handle.join().expect("rank thread"));
            }
        });
        assert!(failures.is_empty(), "width {width}: {failures:?}");
        assert_eq!(admission.epoch(), 0, "width {width}: no admission");
        assert_eq!(
            admission.quiet_steps(),
            (degree * 4) as u64,
            "width {width}: steps 1..=4 took the word on every rank"
        );
        assert!(admission.aborted_reason().is_none(), "width {width}");
    }
}
