//! The no-join word's simulator spans (#998).
//!
//! `cargo test --release -p ember-cli --bin ember admission_spans -- --ignored --nocapture`
//!
//! Four ranks, widths 1, 4, 8 and 32. `before` is the pre-change protocol
//! (`fast_admission = false`): every step takes the real boundary and every
//! empty delta takes the confirmation barrier. `after` is production: a steady
//! step takes the word, and an empty delta skips the confirmation. The printed
//! medians are per rank, in microseconds:
//!
//! - `admit_wait`: entry to the last rank's arrival (the barrier wait);
//! - `admission`: the boundary's own decision/read work, wait excluded;
//! - `admit_wake`: entry to the confirmation outcome (the confirmation
//!   barrier), zero on a skipped step;
//! - `confirm`: the confirmation's own work, wake excluded.

use std::collections::BTreeSet;
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use crate::continuous::{JoinPeers, WorldAdmission};

const DEGREE: usize = 4;
const WARMUP: u64 = 64;
const STEPS: u64 = 128;

#[derive(Default)]
struct Spans {
    admit_wait: Vec<u64>,
    admission: Vec<u64>,
    admit_wake: Vec<u64>,
    confirm: Vec<u64>,
}

fn micros(from: Instant) -> u64 {
    u64::try_from(from.elapsed().as_micros()).unwrap_or(u64::MAX)
}

fn run(width: usize, fast: bool) -> Spans {
    let world = Arc::new(WorldAdmission::with_timeout(
        DEGREE,
        Duration::from_secs(10),
    ));
    world.set_fast_admission(fast);
    world
        .announce_initial(1, width, &vec![false; width])
        .expect("initial");
    let barrier = Arc::new(Barrier::new(DEGREE));
    let per_rank: Arc<std::sync::Mutex<Vec<Spans>>> = Arc::new(std::sync::Mutex::new(
        (0..DEGREE).map(|_| Spans::default()).collect(),
    ));
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(DEGREE);
        for rank in 0..DEGREE {
            let world = Arc::clone(&world);
            let barrier = Arc::clone(&barrier);
            let per_rank = Arc::clone(&per_rank);
            handles.push(scope.spawn(move || {
                world.enter_wave(rank, 1).expect("enter");
                world.set_live(rank, width);
                let empty = BTreeSet::new();
                for step in 0..WARMUP + STEPS {
                    barrier.wait();
                    let entered = Instant::now();
                    let decision = world
                        .boundary(rank, step, 64 - width, &empty, JoinPeers::default())
                        .expect("boundary");
                    let elapsed = micros(entered);
                    let wait = world.last_boundary_wait_us(rank);
                    let admission = elapsed.saturating_sub(wait);
                    let (wake, confirm) = if fast {
                        // The production caller skips confirm when the delta is
                        // empty; there is nothing to price.
                        (0, 0)
                    } else {
                        let entered = Instant::now();
                        world.confirm(rank, step, &[]).expect("empty confirm");
                        let elapsed = micros(entered);
                        let wake = world.last_confirm_wake_us(rank);
                        (wake, elapsed.saturating_sub(wake))
                    };
                    assert!(!decision.quiet || fast, "the baseline never skips");
                    if step >= WARMUP {
                        let mut spans = per_rank.lock().expect("spans");
                        let spans = &mut spans[rank];
                        spans.admit_wait.push(wait);
                        spans.admission.push(admission);
                        spans.admit_wake.push(wake);
                        spans.confirm.push(confirm);
                    }
                }
            }));
        }
        for handle in handles {
            handle.join().expect("rank thread");
        }
    });
    let spans = per_rank.lock().expect("spans");
    let mut merged = Spans::default();
    for rank in spans.iter() {
        merged.admit_wait.extend_from_slice(&rank.admit_wait);
        merged.admission.extend_from_slice(&rank.admission);
        merged.admit_wake.extend_from_slice(&rank.admit_wake);
        merged.confirm.extend_from_slice(&rank.confirm);
    }
    merged
}

fn median(values: &mut [u64]) -> u64 {
    if values.is_empty() {
        return 0;
    }
    values.sort_unstable();
    values[values.len() / 2]
}

fn report(arm: &str, width: usize, mut spans: Spans) {
    println!(
        "width,{width},arm,{arm},admit_wait_us,{},admission_us,{},admit_wake_us,{},confirm_us,{}",
        median(&mut spans.admit_wait),
        median(&mut spans.admission),
        median(&mut spans.admit_wake),
        median(&mut spans.confirm),
    );
}

#[test]
#[ignore = "opt-in simulator spans; see the module command"]
fn admission_spans() {
    println!(
        "# four ranks; medians over {} measured steps per width per arm; microseconds",
        STEPS
    );
    for width in [1, 4, 8, 32] {
        report("before", width, run(width, false));
        report("after", width, run(width, true));
    }
}
