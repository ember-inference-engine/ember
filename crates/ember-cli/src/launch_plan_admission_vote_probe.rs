//! The CPU price probe for folding the admission vote into the step-0 plan
//! report (slack row 11), tested beside `launch_plan`.
//!
//! It lives in its own file so the planner's module file stays under the
//! 5,000-line guard (`tools/check-file-size.sh`). `launch_plan.rs` declares
//! the module with `#[path]`.

use super::*;
use ember_cuda::{BatchFingerprint, LaunchGate, LaunchIdentity};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

const RANKS: usize = 4;
const ROUNDS: usize = 40;
const SKEW: Duration = Duration::from_micros(2_500);

#[test]
fn host_restore_requires_the_same_fenced_publication_on_every_rank() {
    let key = LaneKey::new(7, 0);
    let mut ranks = vec![
        AdmissionReport {
            hits: [(key, Some(103_000))].into(),
            host_origins: [(key, [1; 32])].into(),
            ..AdmissionReport::default()
        };
        4
    ];
    assert_eq!(plan_admission(&ranks).restore(key), Some(Some(103_000)));
    ranks[2].host_origins.insert(key, [2; 32]);
    assert_eq!(plan_admission(&ranks).restore(key), Some(None));
    ranks[2].host_origins.clear(); // same span, but a native row on one rank
    assert_eq!(plan_admission(&ranks).restore(key), Some(None));
    ranks[2].hits.insert(key, None); // upload/lease failed
    assert_eq!(plan_admission(&ranks).restore(key), Some(None));
}

fn median(mut values: Vec<u128>) -> u128 {
    values.sort_unstable();
    values[values.len() / 2]
}

/// Price the two admission exchanges: the launch-gate vote then the
/// step-0 plan report, versus the report alone. One rank finishes its
/// admission `SKEW` late, which is the c26711 shape (one rank votes in
/// 10 us, the others wait ~2.4 ms).
#[test]
#[ignore = "CPU price probe for slack row 11"]
fn the_vote_wait_moves_to_the_admission_report() {
    let shape = BatchFingerprint::new(1, &[1]);
    let start = Arc::new(Barrier::new(RANKS));
    let round = Arc::new(Barrier::new(RANKS));
    let mut arms = Vec::new();
    for skew in [Duration::ZERO, SKEW] {
        for (label, vote) in [("vote+report", true), ("report only", false)] {
            let gate = LaunchGate::new(RANKS, Duration::from_secs(5));
            let board: Arc<PlanBoard<StepReport, StepPlan>> =
                PlanBoard::new(RANKS, Duration::from_secs(5), |reports: &[StepReport]| {
                    plan_step(reports)
                });
            // Per rank, per round.
            let mut gates = vec![vec![0u128; ROUNDS]; RANKS];
            let mut reports = vec![vec![0u128; ROUNDS]; RANKS];
            let mut done = vec![vec![0u128; ROUNDS]; RANKS];
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for rank in 0..RANKS {
                    let gate = Arc::clone(&gate);
                    let board = Arc::clone(&board);
                    let start = Arc::clone(&start);
                    let round = Arc::clone(&round);
                    handles.push(scope.spawn(move || {
                        let mut gates = vec![0u128; ROUNDS];
                        let mut reports = vec![0u128; ROUNDS];
                        let mut done = vec![0u128; ROUNDS];
                        start.wait();
                        for key in 0..ROUNDS as u64 {
                            round.wait();
                            let round_start = Instant::now();
                            if rank == 0 && !skew.is_zero() {
                                // Observe the actual rendezvous, rather than
                                // inferring it from how many us the host took.
                                if vote {
                                    let deadline = Instant::now() + gate.timeout();
                                    let identity = LaunchIdentity::new(7, key + 1, "vote");
                                    loop {
                                        let at = gate.last_entered();
                                        if at[1..].iter().all(|entry| *entry == Some(identity)) {
                                            break;
                                        }
                                        assert!(
                                            Instant::now() < deadline,
                                            "round {key}: missing votes: {at:?}"
                                        );
                                        std::thread::yield_now();
                                    }
                                } else {
                                    board.wait_for_arrivals(key + 1, RANKS - 1);
                                }
                                // Price this skew; elapsed times below are diagnostics only.
                                std::thread::sleep(skew);
                            }
                            if vote {
                                let vote_start = Instant::now();
                                gate.wait(rank, LaunchIdentity::new(7, key + 1, "vote"), shape)
                                    .expect("the admission gate pairs");
                                gates[key as usize] = vote_start.elapsed().as_micros();
                            }
                            let report_start = Instant::now();
                            board
                                .report(rank, key + 1, StepReport::default())
                                .expect("the step-0 report pairs");
                            reports[key as usize] = report_start.elapsed().as_micros();
                            done[key as usize] = round_start.elapsed().as_micros();
                            round.wait();
                        }
                        (gates, reports, done)
                    }));
                }
                for (rank, handle) in handles.into_iter().enumerate() {
                    let (g, r, d) = handle.join().expect("a probe rank");
                    gates[rank] = g;
                    reports[rank] = r;
                    done[rank] = d;
                }
            });
            assert_eq!(gate.generation(), if vote { ROUNDS as u64 } else { 0 });
            // The cohort finishes each round when the last rank leaves the
            // report. That is the client-visible exchange; per-rank waits on
            // the fast ranks are idle, not latency.
            let cohort = median(
                (0..ROUNDS)
                    .map(|key| (0..RANKS).map(|rank| done[rank][key]).max().unwrap())
                    .collect(),
            );
            eprintln!("arm skew {skew:?} {label}:");
            for rank in 0..RANKS {
                eprintln!(
                    "  rank {rank}: gate {} us  report {} us",
                    median(gates[rank].clone()),
                    median(reports[rank].clone())
                );
            }
            eprintln!("  cohort completion {cohort} us");
            arms.push((label, cohort));
        }
        let (vote_arm, report_arm) = (&arms[0], &arms[1]);
        eprintln!(
            "cohort delta at skew {skew:?}: {} us (vote+report - report only)",
            vote_arm.1 as i128 - report_arm.1 as i128
        );
        arms.clear();
    }
}
