//! The profiler-safe switch and graph-build gate tests.
    use super::{
        profiler_safe_flush_from, serial_graph_build_guard_with,
        wait_observer::{spawn_observed, spawn_parked}, PROFILER_SAFE_DEFAULT_FLUSH,
    };
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;
    use std::sync::Arc;
    use std::time::Duration;

    /// One switch carries the bound: unset/empty/`0` is off; `1` (the
    /// historical on spelling) and any other non-zero word keep the default;
    /// an integer of 2 or more is that many seconds. The graph gate is on
    /// exactly when a bound is returned.
    #[test]
    fn the_switch_value_is_the_flush_bound() {
        for raw in [None, Some(""), Some("0"), Some(" 0 ")] {
            assert_eq!(profiler_safe_flush_from(raw), None, "{raw:?}");
        }
        for raw in [Some("1"), Some("on"), Some("1 "), Some("not-a-number")] {
            assert_eq!(
                profiler_safe_flush_from(raw),
                Some(PROFILER_SAFE_DEFAULT_FLUSH),
                "{raw:?} is on with the default bound"
            );
        }
        for (raw, seconds) in [("2", 2), ("30", 30), (" 45 ", 45), ("60", 60)] {
            assert_eq!(
                profiler_safe_flush_from(Some(raw)),
                Some(Duration::from_secs(seconds)),
                "{raw:?} is on with its own bound"
            );
        }
    }

    /// The shipped position: unset, empty and `0` take the no-lock path, and
    /// the switch's own words take the process-wide lock.
    #[test]
    fn unset_and_zero_leave_the_graph_build_lock_off() {
        for raw in [None, Some(""), Some("0"), Some(" 0 ")] {
            assert!(
                serial_graph_build_guard_with(profiler_safe_flush_from(raw).is_some()).is_none(),
                "{raw:?} must not take the graph-build lock"
            );
        }
        for raw in [Some("1"), Some("on"), Some("1 ")] {
            assert!(
                serial_graph_build_guard_with(profiler_safe_flush_from(raw).is_some()).is_some(),
                "{raw:?} must take the graph-build lock"
            );
        }
    }

    /// The default path must not touch the process-wide lock: the off path
    /// returns while another thread holds the lock this switch shares with the
    /// world.
    #[test]
    fn the_off_path_does_not_wait_for_a_held_lock() {
        let holder = serial_graph_build_guard_with(true).expect("the world lock");

        let (off, parked) = spawn_observed(|| {
            assert!(serial_graph_build_guard_with(false).is_none());
        });

        drop(holder);
        assert!(!parked, "the off path waited for the graph-build lock");
        off.join().expect("the off path thread");
    }

    /// The on path admits one builder at a time: the second thread cannot
    /// enter while the first holds the guard, and enters once it drops.
    #[test]
    fn the_on_guard_admits_one_builder_at_a_time() {
        let first = serial_graph_build_guard_with(true).expect("the first build");
        let (entered_tx, entered_rx) = mpsc::channel();
        let second = spawn_parked(move || {
            let _guard = serial_graph_build_guard_with(true).expect("the second build");
            entered_tx.send(()).expect("signal the entry");
        });

        drop(first);
        entered_rx
            .recv_timeout(Duration::from_secs(30))
            .expect("the second builder entered after the release");
        second.join().expect("the second thread");
    }

    /// A panic does not turn the switch into a deadlock: the next builder
    /// recovers the poisoned mutex and takes the lock.
    #[test]
    fn a_panicking_builder_does_not_deadlock_the_next_one() {
        let panicker = std::thread::spawn(|| {
            let _guard = serial_graph_build_guard_with(true).expect("the build lock");
            panic!("builder panics while holding the graph-build lock");
        });
        assert!(panicker.join().is_err(), "the builder thread panicked");

        let entered = Arc::new(AtomicBool::new(false));
        let signal = Arc::clone(&entered);
        let next = std::thread::spawn(move || {
            let guard = serial_graph_build_guard_with(true).expect("the recovered lock");
            signal.store(true, Ordering::SeqCst);
            drop(guard);
        });
        next.join().expect("the next builder takes the lock");
        assert!(entered.load(Ordering::SeqCst));
    }
