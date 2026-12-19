//! Dense fences, their bounded host wait, and completion-event lifetime.

use super::*;
use ember_cuda::PollEnd;
use std::cell::Cell;
use std::time::Duration;

/// A completed speculative pair recycles only after its completion wait and
/// every elapsed query. The begin and the previous retired end return to the
/// pool with no destroy; the new end stays retired for the next wait. The
/// sampled observer still reads a window and records the same series.
#[test]
fn a_completed_speculative_pair_recycles_its_begin_and_previous_end() {
    use std::sync::atomic::Ordering;
    let mut serving = replay_serving(false, &[], false);
    serving.step_timeline = Some(crate::step_timeline::StepTimeline::for_test(1));
    let pool = TimelineEventPool::probe();
    let destroys = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    serving.retired_timeline_end = Some(DenseEvent::probe_pooled(
        30,
        Arc::clone(&destroys),
        pool.clone(),
        Some(1_000),
    ));
    let begin = DenseEvent::probe_pooled(11, Arc::clone(&destroys), pool.clone(), Some(1_000));
    let end = DenseEvent::probe_pooled(12, Arc::clone(&destroys), pool.clone(), Some(1_000));
    serving.close_spec_timeline(begin, end, 0, true, 4, Shape::Dense);
    assert_eq!(
        serving
            .retired_timeline_end
            .as_ref()
            .map(DenseEvent::handle),
        Some(12),
        "the new end is the next round's wait endpoint"
    );
    assert_eq!(pool.free_handles(), vec![11, 30]);
    assert_eq!(destroys.load(Ordering::SeqCst), 0);
    let pending = serving
        .pending_perf
        .expect("the always-on window is priced");
    assert_eq!(pending.lanes, 4);
    assert_eq!(pending.shape, Shape::Dense);
    assert_eq!(pending.device_us, 1, "the graph window is unchanged");
    assert_eq!(pending.wait_us, 1, "the previous-end gap is unchanged");
    assert_eq!(serving.metrics.step_device_seconds.count, 1);
    assert_eq!(serving.metrics.step_idle_seconds.count, 1);
}

/// The next completed round takes both free handles and returns the pair it
/// used plus the end it replaced, so the steady state keeps the same three
/// handles and performs no create or destroy.
#[test]
fn a_second_completed_pair_rotates_the_same_three_handles() {
    use std::sync::atomic::Ordering;
    let mut serving = replay_serving(false, &[], false);
    let pool = TimelineEventPool::probe();
    let destroys = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    serving.retired_timeline_end = Some(DenseEvent::probe_pooled(
        30,
        Arc::clone(&destroys),
        pool.clone(),
        Some(1_000),
    ));
    serving.close_spec_timeline(
        DenseEvent::probe_pooled(11, Arc::clone(&destroys), pool.clone(), Some(1_000)),
        DenseEvent::probe_pooled(12, Arc::clone(&destroys), pool.clone(), Some(1_000)),
        0,
        true,
        1,
        Shape::Dense,
    );
    let begin_handle = pool.take().expect("the first freed begin");
    let end_handle = pool.take().expect("the replaced retired end");
    serving.close_spec_timeline(
        DenseEvent::probe_pooled(
            begin_handle,
            Arc::clone(&destroys),
            pool.clone(),
            Some(1_000),
        ),
        DenseEvent::probe_pooled(end_handle, Arc::clone(&destroys), pool.clone(), Some(1_000)),
        0,
        true,
        1,
        Shape::Dense,
    );
    assert_eq!(
        serving
            .retired_timeline_end
            .as_ref()
            .map(DenseEvent::handle),
        Some(end_handle)
    );
    let mut free = pool.free_handles();
    let mut expected = vec![begin_handle, 12];
    free.sort_unstable();
    expected.sort_unstable();
    assert_eq!(free, expected);
    assert_eq!(destroys.load(Ordering::SeqCst), 0);
}

/// A pair with one unrecorded event is not a completed window: both events and
/// the previous retired end are destroyed, and nothing enters the pool.
#[test]
fn an_unrecorded_speculative_pair_is_destroyed_not_recycled() {
    let mut serving = replay_serving(false, &[], false);
    let pool = TimelineEventPool::probe();
    let destroys = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    serving.retired_timeline_end = Some(DenseEvent::probe_pooled(
        30,
        Arc::clone(&destroys),
        pool.clone(),
        Some(1_000),
    ));
    serving.close_spec_timeline(
        DenseEvent::probe_pooled(11, Arc::clone(&destroys), pool.clone(), None),
        DenseEvent::probe_pooled(12, Arc::clone(&destroys), pool.clone(), None),
        0,
        false,
        1,
        Shape::Dense,
    );
    assert!(serving.retired_timeline_end.is_none());
    assert!(pool.free_handles().is_empty());
    assert_eq!(
        destroys.load(std::sync::atomic::Ordering::SeqCst),
        3,
        "the begin, the end and the previous end are destroyed"
    );
}

/// A launch that never reaches its close (a refused prefetch, a failed
/// successor, a fenced round) drops both guards; neither handle may enter the
/// pool.
#[test]
fn a_pair_dropped_before_its_close_is_destroyed() {
    let pool = TimelineEventPool::probe();
    let destroys = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    {
        let _begin = DenseEvent::probe_pooled(11, Arc::clone(&destroys), pool.clone(), None);
        let _end = DenseEvent::probe_pooled(12, Arc::clone(&destroys), pool.clone(), None);
    }
    assert_eq!(
        destroys.load(std::sync::atomic::Ordering::SeqCst),
        2,
        "a pair that never closes is destroyed, not pooled"
    );
    assert!(pool.free_handles().is_empty());
}

/// A CPU replay has no device event to create and must not touch the session
/// through the arm path.
#[test]
fn a_cpu_replay_arms_no_speculative_bracket() {
    let mut serving = replay_serving(false, &[], false);
    assert!(serving.arm_spec_launch_events().is_none());
    assert!(serving.spec_timeline_event_pool.is_none());
}

/// Regression for the `#2058` (`ccff0a15`) first-request SIGSEGV (`-11`) in
/// `narrow_prefill_chain.rs` (`david/ember#2008`):
///
/// 1. `Serving::launch` MUST consume `timeline_launch` one-shot on every path
///    (collective, DP-EP rank-local, and early refusal) so an armed
///    `(begin, end)` pair can never outlive its single launch into a following
///    un-armed launch (such as `narrow-packed-proposal1x8-drafts7` after a
///    5+-rung `narrow_prefill_chain` destroys `begin` once `event_pool` hits
///    its 8-event cap).
#[test]
fn launch_consumes_timeline_events_one_shot_preventing_destroyed_event_uaf() {
    use std::sync::atomic::Ordering;
    use std::sync::Mutex;

    // 1. Collective launch path (models `narrow-terminal_prefill*` followed by
    //    `narrow-packed-proposal1x8-drafts7` in `narrow_split.rs`):
    let world_1 = crate::rank_group::RankWorld::new(vec![0]).expect("1-rank world");
    let mut serving = replay_serving(false, &[], false);
    serving.test_world = Some(Arc::clone(&world_1));
    serving.generation = 1;
    let pool = TimelineEventPool::probe();
    let destroys = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let hooks = crate::serve::sim4::Hooks {
        world: Arc::clone(&world_1),
        rank: 0,
        ordinal: 0,
        launches: Arc::new(Mutex::new(Vec::new())),
        prefill_delay: Duration::ZERO,
        decode_delay: Arc::new(|_| Duration::ZERO),
        refuse_next_state: Cell::new(false),
        perturbation: None,
        perturb_calls: Cell::new(0),
        perturb_fired: Arc::new(std::sync::atomic::AtomicBool::new(false)),
    };
    crate::serve::sim4::with_hooks(hooks, || {
        // Run 6 rungs matching `real-59` (18,057 tokens -> >=5 narrow prefill
        // rungs). Even if a caller omits `timeline_launch.set(None)`,
        // `Serving::launch` must consume the armed pair before `begin` is
        // retired/destroyed.
        for rung in 0..6u64 {
            let begin = DenseEvent::probe_pooled(
                100 + rung * 2,
                Arc::clone(&destroys),
                pool.clone(),
                Some(1_000),
            );
            let end = DenseEvent::probe_pooled(
                101 + rung * 2,
                Arc::clone(&destroys),
                pool.clone(),
                Some(1_000),
            );
            serving
                .timeline_launch
                .set(Some((begin.handle(), end.handle())));
            serving
                .launch(0, "narrow-terminal_prefill256")
                .expect("collective launch succeeds under 1-rank SIM4 hook");
            // Simulate `retire_event(begin)` destroying `begin` once
            // `event_pool` reaches its 8-event cap (probed `DenseEvent` drops
            // directly in `retire_event` because `is_cuda_reusable() == false`).
            if let Some(old_end) = serving.retired_timeline_end.replace(end) {
                serving.retire_event(old_end);
            }
            serving.retire_event(begin);
            assert!(
                serving.timeline_launch.get().is_none(),
                "rung {rung}: `Serving::launch` left destroyed CUevent handle(s) {:?} armed in \
                 `timeline_launch` for the next un-armed launch (`narrow-packed-proposal*`)",
                serving.timeline_launch.get()
            );
        }
        assert!(
            destroys.load(Ordering::SeqCst) >= 6,
            "all retired begin handles must have been destroyed"
        );
    });

    // 2. DP-EP rank-local launch path (`init*` / `snapshot*`):
    let dp_world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("4-rank world");
    dp_world
        .install_parallelism(
            ember_core::ParallelismContract::dp_ep(
                4,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpExpertLayout::Interleaved,
                false,
            )
            .expect("valid DP4-EP4 contract"),
        )
        .expect("install DP4-EP4 parallelism");
    let mut dp_serving = replay_serving(false, &[], false);
    dp_serving.contracts.model.graphs.clear();
    dp_serving.test_world = Some(dp_world);
    dp_serving.generation = 1;
    let begin = DenseEvent::probe_pooled(201, Arc::clone(&destroys), pool.clone(), Some(1_000));
    let end = DenseEvent::probe_pooled(202, Arc::clone(&destroys), pool.clone(), Some(1_000));
    dp_serving
        .timeline_launch
        .set(Some((begin.handle(), end.handle())));
    dp_serving
        .launch(0, "init")
        .expect("rank-local DP-EP init launch succeeds");
    drop(begin);
    drop(end);
    assert!(
        dp_serving.timeline_launch.get().is_none(),
        "DP-EP rank-local launch must consume `timeline_launch` one-shot"
    );

    // 3. Early refusal path (untagged cohort generation == 0):
    dp_serving.generation = 0;
    dp_serving.timeline_launch.set(Some((301, 302)));
    assert!(dp_serving.launch(0, "narrow-prefill4096").is_err());
    assert!(
        dp_serving.timeline_launch.get().is_none(),
        "early launch refusal must still consume `timeline_launch`"
    );
}

/// Regression for `c141774` / `c141927`: default boots (`EMBER_STEP_TIMELINE`
/// unset, `step_timeline: None`) must record `ember_step_device_seconds`,
/// `ember_step_idle_seconds`, `ember_step_collective_wait_seconds`, and
/// `ember_step_collective_wait_share` from the single already-read event pair,
/// resolve `> 32 ms` Wide steps inside finite buckets, honor `mark_timeline_gap`,
/// and still respect an explicit `EMBER_STEP_TIMELINE=N` stride when set.
#[test]
fn always_on_spec_timeline_records_metrics_without_env_switch_and_honors_gaps() {
    let mut serving = replay_serving(false, &[], false);
    assert!(serving.step_timeline.is_none());
    let pool = TimelineEventPool::probe();
    let destroys = Arc::new(std::sync::atomic::AtomicUsize::new(0));

    // Step 1 (no previous end): 60 ms device (> 32 ms old cap, <= 64 ms new bucket),
    // 12 ms collective gate wait, no idle observation yet.
    let b1 = DenseEvent::probe_pooled(10, Arc::clone(&destroys), pool.clone(), Some(60_000_000));
    let e1 = DenseEvent::probe_pooled(11, Arc::clone(&destroys), pool.clone(), Some(60_000_000));
    serving.close_spec_timeline(b1, e1, 12_000_000, true, 16, Shape::Dense);
    assert_eq!(serving.metrics.step_device_seconds.count, 1);
    assert!((serving.metrics.step_device_seconds.sum - 0.06).abs() < 1e-9);
    // Bucket index 10 is `le="0.032"`, index 11 is `le="0.064"`.
    assert_eq!(serving.metrics.step_device_seconds.buckets[10], 0);
    assert_eq!(serving.metrics.step_device_seconds.buckets[11], 1);
    assert_eq!(serving.metrics.step_idle_seconds.count, 0);
    assert_eq!(serving.metrics.step_collective_wait_seconds.count, 1);
    assert_eq!(serving.metrics.step_collective_wait_share, 0.0);

    // Step 2 (consecutive): 20 ms device, 500 us idle, 200 us gate wait.
    let b2 = DenseEvent::probe_pooled(12, Arc::clone(&destroys), pool.clone(), Some(500_000));
    let e2 = DenseEvent::probe_pooled(13, Arc::clone(&destroys), pool.clone(), Some(20_000_000));
    serving.close_spec_timeline(b2, e2, 200_000, true, 16, Shape::Dense);
    assert_eq!(serving.metrics.step_device_seconds.count, 2);
    assert_eq!(serving.metrics.step_idle_seconds.count, 1);
    assert!((serving.metrics.step_idle_seconds.sum - 0.0005).abs() < 1e-9);
    assert_eq!(serving.metrics.step_collective_wait_seconds.count, 2);
    let expected_share = 200_000.0 / (500_000.0 + 20_000_000.0);
    assert!(
        (serving.metrics.step_collective_wait_share - expected_share).abs() < 1e-12,
        "share {} != {expected_share}",
        serving.metrics.step_collective_wait_share
    );

    // Step 3 after `mark_timeline_gap()` (e.g. DP-EP zero-live collective):
    // records device + gate, skips idle, and preserves the last valid share.
    serving.mark_timeline_gap();
    assert!(serving.retired_timeline_end.is_none());
    let b3 = DenseEvent::probe_pooled(14, Arc::clone(&destroys), pool.clone(), Some(900_000));
    let e3 = DenseEvent::probe_pooled(15, Arc::clone(&destroys), pool.clone(), Some(10_000_000));
    serving.close_spec_timeline(b3, e3, 50_000, true, 8, Shape::Dense);
    assert_eq!(serving.metrics.step_device_seconds.count, 3);
    assert_eq!(serving.metrics.step_idle_seconds.count, 1);
    assert_eq!(serving.metrics.step_collective_wait_seconds.count, 3);
    assert!((serving.metrics.step_collective_wait_share - expected_share).abs() < 1e-12);

    // Explicit `EMBER_STEP_TIMELINE=2` stride still samples every 2nd step.
    serving.step_timeline = Some(crate::step_timeline::StepTimeline::for_test(2));
    let b4 = DenseEvent::probe_pooled(16, Arc::clone(&destroys), pool.clone(), Some(100_000));
    let e4 = DenseEvent::probe_pooled(17, Arc::clone(&destroys), pool.clone(), Some(5_000_000));
    serving.close_spec_timeline(b4, e4, 10_000, true, 4, Shape::Dense);
    assert_eq!(
        serving.metrics.step_device_seconds.count, 3,
        "odd step under stride 2 must not record into histograms"
    );
    let b5 = DenseEvent::probe_pooled(18, Arc::clone(&destroys), pool.clone(), Some(250_000));
    let e5 = DenseEvent::probe_pooled(19, Arc::clone(&destroys), pool.clone(), Some(8_000_000));
    serving.close_spec_timeline(b5, e5, 25_000, true, 4, Shape::Dense);
    assert_eq!(serving.metrics.step_device_seconds.count, 4);
    assert_eq!(serving.metrics.step_idle_seconds.count, 2);
}

/// Dense `finish_step_timeline` records step metrics with `step_timeline: None`
/// and suppresses the next idle reading if an armed `DenseTimelineStep` drops
/// without draining.
#[test]
fn always_on_dense_finish_step_timeline_records_and_honors_dropped_gap() {
    let mut serving = replay_serving(false, &[], false);
    assert!(serving.step_timeline.is_none());
    let pool = TimelineEventPool::probe();
    let destroys = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    serving.retired_timeline_end = Some(DenseEvent::probe_pooled(
        1,
        Arc::clone(&destroys),
        pool.clone(),
        Some(1_000_000),
    ));

    let make_inflight = |begin: DenseEvent,
                         end: DenseEvent,
                         gate_ns: u64,
                         gap: Arc<std::sync::atomic::AtomicBool>| {
        DenseInflight {
            sequence: 1,
            frame: 0,
            slots: vec![0, 1],
            generations: vec![1, 1],
            prefix_tags: vec![0, 0],
            lease_tags: vec![0, 0],
            event: Some(DenseEvent::probe(Arc::clone(&destroys))),
            timeline: Some(DenseTimelineStep {
                begin: Some(begin),
                end: Some(end),
                gate_ns,
                events_ok: true,
                gap: Some(gap),
            }),
            engram: None,
            staged: None,
            plan_us: 0,
            stage_us: 0,
            build_us: 0,
            launch_us: 0,
        }
    };

    // Normal drain with `step_timeline: None` records device, idle, and gate.
    let mut inf1 = make_inflight(
        DenseEvent::probe_pooled(2, Arc::clone(&destroys), pool.clone(), Some(300_000)),
        DenseEvent::probe_pooled(3, Arc::clone(&destroys), pool.clone(), Some(15_000_000)),
        150_000,
        serving.timeline_gap_flag(),
    );
    serving.finish_step_timeline(&mut inf1);
    assert_eq!(serving.metrics.step_device_seconds.count, 1);
    assert_eq!(serving.metrics.step_idle_seconds.count, 1);
    assert_eq!(serving.metrics.step_collective_wait_seconds.count, 1);
    assert!((serving.metrics.step_collective_wait_share - 150_000.0 / 15_300_000.0).abs() < 1e-12);

    // Dropping an armed `DenseTimelineStep` sets `timeline_gap`, so the next
    // drained step records device + gate but omits `idle_ns`.
    {
        let _dropped = DenseTimelineStep {
            begin: Some(DenseEvent::probe(Arc::clone(&destroys))),
            end: Some(DenseEvent::probe(Arc::clone(&destroys))),
            gate_ns: 0,
            events_ok: true,
            gap: Some(serving.timeline_gap_flag()),
        };
    }
    let mut inf2 = make_inflight(
        DenseEvent::probe_pooled(4, Arc::clone(&destroys), pool.clone(), Some(400_000)),
        DenseEvent::probe_pooled(5, Arc::clone(&destroys), pool.clone(), Some(9_000_000)),
        90_000,
        serving.timeline_gap_flag(),
    );
    serving.finish_step_timeline(&mut inf2);
    assert_eq!(serving.metrics.step_device_seconds.count, 2);
    assert_eq!(
        serving.metrics.step_idle_seconds.count, 1,
        "idle gap across a dropped armed launch must be suppressed"
    );
    assert_eq!(serving.metrics.step_collective_wait_seconds.count, 2);
}

/// `finish_narrow_dense_timeline` closes `NarrowDecode` event pairs into both
/// `step_*` histograms and `device_perf`, and marks a timeline gap on error.
#[test]
fn finish_narrow_dense_timeline_records_metrics_and_marks_gap_on_failure() {
    let mut serving = replay_serving(false, &[], false);
    let pool = TimelineEventPool::probe();
    let destroys = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    serving.timeline_gate_ns.set(40_000);
    serving.timeline_events_ok.set(true);
    let b = DenseEvent::probe_pooled(20, Arc::clone(&destroys), pool.clone(), Some(100_000));
    let e = DenseEvent::probe_pooled(21, Arc::clone(&destroys), pool.clone(), Some(7_000_000));
    serving.timeline_launch.set(Some((b.handle(), e.handle())));
    serving.finish_narrow_dense_timeline(Some((b, e)), 4, std::time::Instant::now(), true);
    assert!(serving.timeline_launch.get().is_none());
    assert_eq!(serving.metrics.step_device_seconds.count, 1);
    assert_eq!(serving.metrics.step_collective_wait_seconds.count, 1);
    assert!(serving.pending_perf.is_none());
    assert!(serving.retired_timeline_end.is_some());

    // Failure path invalidates `retired_timeline_end` and raises `timeline_gap`.
    serving.finish_narrow_dense_timeline(None, 4, std::time::Instant::now(), false);
    assert!(serving.retired_timeline_end.is_none());
    assert!(serving
        .timeline_gap_flag()
        .load(std::sync::atomic::Ordering::Relaxed));
}

/// The generous bound every fake wait that should complete uses.
const GENEROUS: Duration = Duration::from_secs(30);

/// With no spin time remaining, the fence sleeps 50 µs, then 100 µs;
/// both sleeps are charged to the ledger.
#[test]
fn the_fence_sleep_fallback_records_its_backoff() {
    let ledger = FenceLedger::with_virtual_time();
    let queries = Cell::new(0);
    let done = poll_until_stop(
        || {
            queries.set(queries.get() + 1);
            Ok(queries.get() >= 3)
        },
        || false,
        Duration::ZERO,
        &ledger,
        GENEROUS,
    )
    .expect("the fake query cannot fail");
    assert_eq!(done, PollEnd::Done, "the third query reports completion");
    assert_eq!(queries.get(), 3);
    // 50 µs then 100 µs; the third query returns before the 200 µs sleep.
    assert_eq!(ledger.totals(), (1, 150));
}

/// A bounded spin re-queries in the same window and records no sleep.
#[test]
fn a_bounded_spin_polls_without_sleeping() {
    let ledger = FenceLedger::with_virtual_time();
    let queries = Cell::new(0);
    let done = poll_until_stop(
        || {
            queries.set(queries.get() + 1);
            Ok(queries.get() >= 3)
        },
        || false,
        crate::serve::lanes::DENSE_FENCE_SPIN,
        &ledger,
        GENEROUS,
    )
    .expect("the fake query cannot fail");
    assert_eq!(done, PollEnd::Done, "the third query reports completion");
    assert_eq!(queries.get(), 3);
    assert_eq!(ledger.totals(), (1, 0), "no sleep in the spin window");
}

/// A stop wins in both arms, after the first query and before any sleep.
#[test]
fn a_stop_ends_either_arm_without_completion() {
    for spin in [Duration::ZERO, Duration::from_secs(10)] {
        let ledger = FenceLedger::with_virtual_time();
        let queries = Cell::new(0);
        let done = poll_until_stop(
            || {
                queries.set(queries.get() + 1);
                Ok(false)
            },
            || true,
            spin,
            &ledger,
            GENEROUS,
        )
        .expect("the fake query cannot fail");
        assert_eq!(
            done,
            PollEnd::Stopped(Duration::ZERO),
            "a stopped fence proves nothing (spin {spin:?})"
        );
        assert_eq!(queries.get(), 1, "query first, then stop");
        assert_eq!(ledger.totals(), (1, 0), "a stopped fence sleeps nothing");
    }
}

/// A failed query is the caller's error, not a completed or stopped wait.
#[test]
fn a_query_error_propagates() {
    let ledger = FenceLedger::new();
    let error = poll_until_stop(
        || anyhow::bail!("injected query failure"),
        || false,
        Duration::ZERO,
        &ledger,
        GENEROUS,
    )
    .expect_err("the query error is returned");
    assert!(
        error.to_string().contains("injected query failure"),
        "{error}"
    );
}

/// A query that never completes ends in a typed expiry at the bound — the
/// decode path's last unbounded wait (#998).
#[test]
fn a_wait_with_no_completion_expires_at_its_bound() {
    let ledger = FenceLedger::with_virtual_time();
    let bound = Duration::from_micros(150);
    let queries = Cell::new(0);
    let done = poll_until_stop(
        || {
            queries.set(queries.get() + 1);
            assert!(queries.get() <= 3, "the fence polled past its expiry");
            Ok(false)
        },
        || false,
        Duration::ZERO,
        &ledger,
        bound,
    )
    .expect("the fake query cannot fail");
    assert_eq!(done, PollEnd::Expired(bound));
    assert_eq!(queries.get(), 3, "query at 0, 50, and 150 µs");
    assert_eq!(ledger.totals(), (1, 150));
}

/// The overshoot harness: how late a wait returns and what it costs on the
/// host. Run explicitly:
/// `cargo test -p ember-cli --bin ember round_wait -- --ignored --nocapture --test-threads=1`.
#[cfg(unix)]
mod overshoot {
    use crate::serve::{poll_until_stop, FenceLedger};
    use ember_cuda::PollEnd;
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::{Duration, Instant};

    /// One wait: the return instant past the completion instant (the fake
    /// query's deadline, or the instant the condvar notifier fired) and the
    /// waiter thread's own CPU time.
    #[derive(Clone, Copy)]
    struct Sample {
        overshoot_ns: u64,
        cpu_ns: u64,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Arm {
        SleepBackoff,
        BoundedSpin,
        Condvar,
    }

    impl Arm {
        fn all() -> [Arm; 3] {
            [Arm::SleepBackoff, Arm::BoundedSpin, Arm::Condvar]
        }

        fn label(self) -> &'static str {
            match self {
                Arm::SleepBackoff => "sleep back-off",
                Arm::BoundedSpin => "bounded spin",
                Arm::Condvar => "condvar wake",
            }
        }
    }

    struct Wait {
        label: &'static str,
        length: Duration,
        samples: usize,
    }

    /// A C32 round is 34 ms; the shorter lengths show the scheduler floor.
    const WAITS: [Wait; 4] = [
        Wait {
            label: "100 us",
            length: Duration::from_micros(100),
            samples: 300,
        },
        Wait {
            label: "1 ms",
            length: Duration::from_millis(1),
            samples: 300,
        },
        Wait {
            label: "6.2 ms",
            length: Duration::from_micros(6_200),
            samples: 200,
        },
        Wait {
            label: "34 ms",
            length: Duration::from_millis(34),
            samples: 60,
        },
    ];

    /// The calling thread's CPU time (`CLOCK_THREAD_CPUTIME_ID`): only the time
    /// this thread spent on a CPU, not the wall time it slept.
    fn thread_cpu() -> Duration {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `ts` is a live, initialized `timespec` the call writes, and
        // `CLOCK_THREAD_CPUTIME_ID` names the calling thread's clock on Linux.
        let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
        assert_eq!(rc, 0, "clock_gettime(CLOCK_THREAD_CPUTIME_ID)");
        Duration::new(ts.tv_sec as u64, ts.tv_nsec as u32)
    }

    /// One condvar waiter's shared slot (the instant the notifier fired) and
    /// wake-up handle.
    type Wakeup = Arc<(Mutex<Option<Instant>>, Condvar)>;

    /// How long before its deadline the notifier stops sleeping and spins, so
    /// it fires on the deadline and the sample measures the waiter's wake, not
    /// the notifier's own timer slack.
    const NOTIFIER_SPIN: Duration = Duration::from_micros(300);

    fn host_fence(arm: Arm, ready: Instant, ledger: &FenceLedger) -> (Instant, Duration, Instant) {
        let spin = match arm {
            Arm::SleepBackoff => Duration::ZERO,
            Arm::BoundedSpin => crate::serve::lanes::DENSE_FENCE_SPIN,
            Arm::Condvar => unreachable!("not a polling fence"),
        };
        let cpu_before = thread_cpu();
        let done = poll_until_stop(
            || Ok(Instant::now() >= ready),
            crate::serve::shutdown::requested,
            spin,
            ledger,
            crate::serve::stall::DECODE_STREAM_BOUND,
        )
        .expect("the controlled completion query cannot fail");
        let returned = Instant::now();
        let cpu = thread_cpu() - cpu_before;
        assert_eq!(done, PollEnd::Done);
        (returned, cpu, ready)
    }

    /// Run the full arm x wait plan once on this thread. The condvar arm's
    /// notifier is a thread of its own (the host half of a driver blocking
    /// sync); it is started once so thread creation is not part of a wait.
    fn run_plan() -> Vec<(Arm, usize, Sample)> {
        let mut out = Vec::new();
        let (send, recv) = std::sync::mpsc::channel::<(Instant, Wakeup)>();
        let notifier = std::thread::spawn(move || {
            while let Ok((deadline, pair)) = recv.recv() {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining > NOTIFIER_SPIN {
                    std::thread::sleep(remaining - NOTIFIER_SPIN);
                }
                while Instant::now() < deadline {
                    std::hint::spin_loop();
                }
                let (lock, cvar) = &*pair;
                let mut fired = lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                *fired = Some(Instant::now());
                cvar.notify_one();
            }
        });

        let ledger = FenceLedger::new();
        for arm in Arm::all() {
            for (wait_index, wait) in WAITS.iter().enumerate() {
                for _ in 0..wait.samples {
                    let deadline = Instant::now() + wait.length;
                    let (returned, cpu, fired) = match arm {
                        Arm::SleepBackoff | Arm::BoundedSpin => host_fence(arm, deadline, &ledger),
                        Arm::Condvar => {
                            let pair = Arc::new((Mutex::new(None), Condvar::new()));
                            let cpu_before = thread_cpu();
                            send.send((deadline, Arc::clone(&pair)))
                                .expect("the notifier outlives every sample");
                            let (lock, cvar) = &*pair;
                            let mut slot = lock
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            let fired = loop {
                                if let Some(fired) = *slot {
                                    break fired;
                                }
                                slot = cvar
                                    .wait(slot)
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                            };
                            drop(slot);
                            let returned = Instant::now();
                            let cpu = thread_cpu().saturating_sub(cpu_before);
                            (returned, cpu, fired)
                        }
                    };
                    out.push((
                        arm,
                        wait_index,
                        Sample {
                            overshoot_ns: u64::try_from(
                                returned.saturating_duration_since(fired).as_nanos(),
                            )
                            .unwrap_or(u64::MAX),
                            cpu_ns: u64::try_from(cpu.as_nanos()).unwrap_or(u64::MAX),
                        },
                    ));
                }
            }
        }
        drop(send);
        notifier.join().expect("the notifier thread");
        out
    }

    fn run_waiters(count: usize) -> Vec<(Arm, usize, Sample)> {
        let handles: Vec<_> = (0..count).map(|_| std::thread::spawn(run_plan)).collect();
        let mut all = Vec::new();
        for handle in handles {
            all.extend(handle.join().expect("a waiter thread"));
        }
        all
    }

    struct Stats {
        n: usize,
        p50_us: f64,
        p99_us: f64,
        max_us: f64,
        cpu_us: f64,
    }

    fn percentile(sorted: &[u64], p: f64) -> u64 {
        let rank = (sorted.len() as f64 * p).ceil() as usize;
        sorted[rank.saturating_sub(1).min(sorted.len().saturating_sub(1))]
    }

    fn stats(samples: &[(Arm, usize, Sample)], arm: Arm, wait: usize) -> Stats {
        let selected: Vec<Sample> = samples
            .iter()
            .filter(|(a, w, _)| *a == arm && *w == wait)
            .map(|(_, _, sample)| *sample)
            .collect();
        let mut overshoot: Vec<u64> = selected.iter().map(|sample| sample.overshoot_ns).collect();
        overshoot.sort_unstable();
        let n = overshoot.len();
        let cpu_total: u64 = selected.iter().map(|sample| sample.cpu_ns).sum();
        let cpu_mean = cpu_total as f64 / n.max(1) as f64;
        Stats {
            n,
            p50_us: percentile(&overshoot, 0.50) as f64 / 1_000.0,
            p99_us: percentile(&overshoot, 0.99) as f64 / 1_000.0,
            max_us: overshoot.last().copied().unwrap_or(0) as f64 / 1_000.0,
            cpu_us: cpu_mean / 1_000.0,
        }
    }

    fn print_table(one: &[(Arm, usize, Sample)], four: &[(Arm, usize, Sample)]) {
        let cpus = std::thread::available_parallelism().map_or(0, |n| n.get());
        println!();
        println!(
            "round-wait overshoot (return instant - completion instant) on {cpus} logical CPUs; \
             waiter CPU is CLOCK_THREAD_CPUTIME_ID"
        );
        println!(
            "{:<24} | {:^54} | {:^54}",
            "", "1 waiter", "4 concurrent waiters (one per rank)"
        );
        println!(
            "{:<15} {:<8} | {:>6} {:>9} {:>9} {:>9} {:>8} {:>8} \
             | {:>6} {:>9} {:>9} {:>9} {:>8} {:>8}",
            "arm",
            "wait",
            "n",
            "p50 us",
            "p99 us",
            "max us",
            "cpu us",
            "cpu %",
            "n",
            "p50 us",
            "p99 us",
            "max us",
            "cpu us",
            "cpu %"
        );
        for arm in Arm::all() {
            for (wait_index, wait) in WAITS.iter().enumerate() {
                let left = stats(one, arm, wait_index);
                let right = stats(four, arm, wait_index);
                let wait_us = wait.length.as_secs_f64() * 1_000_000.0;
                println!(
                    "{:<15} {:<8} | {:>6} {:>9.2} {:>9.2} {:>9.2} {:>8.2} {:>8.3} \
                     | {:>6} {:>9.2} {:>9.2} {:>9.2} {:>8.2} {:>8.3}",
                    arm.label(),
                    wait.label,
                    left.n,
                    left.p50_us,
                    left.p99_us,
                    left.max_us,
                    left.cpu_us,
                    100.0 * left.cpu_us / wait_us,
                    right.n,
                    right.p50_us,
                    right.p99_us,
                    right.max_us,
                    right.cpu_us,
                    100.0 * right.cpu_us / wait_us
                );
            }
        }
    }

    /// Same host fence as the longer overshoot ladder, without its unrelated
    /// condvar baseline. Alternate AB/BA order; both arms see the same set of
    /// readiness delays. This measures host policy, not cuEventQuery or the
    /// driver's scheduling flags. CPU is the waiter's cost, not process CPU.
    #[test]
    #[ignore = "host microbenchmark; run alone with --ignored --nocapture"]
    fn dense_fence_host_latency() {
        let ledger = FenceLedger::new();
        let arms = [Arm::SleepBackoff, Arm::BoundedSpin];
        const N: usize = 128;
        println!("arm delay_us n wake_p50_us wake_p99_us mean_waiter_cpu_us");
        for delay_us in [0, 100, 1_000, 6_200] {
            let delay = Duration::from_micros(delay_us);
            let mut samples = Vec::with_capacity(2 * N);
            for pair in 0..N + 4 {
                for index in 0..2 {
                    let arm = arms[(pair + index) % 2];
                    let (returned, cpu, ready) = host_fence(arm, Instant::now() + delay, &ledger);
                    if pair >= 4 {
                        samples.push((
                            arm,
                            0,
                            Sample {
                                overshoot_ns: (returned - ready).as_nanos() as u64,
                                cpu_ns: cpu.as_nanos() as u64,
                            },
                        ));
                    }
                }
            }
            for arm in arms {
                let s = stats(&samples, arm, 0);
                println!(
                    "{arm:?} {delay_us} {} {:.3} {:.3} {:.3}",
                    s.n, s.p50_us, s.p99_us, s.cpu_us
                );
            }
        }
    }

    #[test]
    #[ignore = "measurement harness: run with --ignored --nocapture --test-threads=1"]
    fn round_wait_overshoot() {
        println!("measuring 1 waiter...");
        let one = run_waiters(1);
        println!("measuring 4 concurrent waiters (one per rank)...");
        let four = run_waiters(4);
        print_table(&one, &four);
    }
}
