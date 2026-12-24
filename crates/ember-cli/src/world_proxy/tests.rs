//! World-front unit tests, split by subject.
//!
//! Each subject file owns its own fixtures; the hub re-exports the hub items and
//! every subject's helpers, so one `use super::*;` gives a test the same scope
//! the single inline test module had.
pub(super) use super::*;
/// The `[ front ]` line is a new observable only when `EMBER_TRACE_WAVE`
/// is on: the default boot must not gain a line. The child is the crate's
/// own test binary, so it runs the production emitter and format string.
#[test]
pub(super) fn the_front_hold_trace_is_silent_without_the_switch() {
    if std::env::var_os("EMBER_FRONT_TRACE_CHILD").is_some() {
        trace_front_hold(
            7,
            FrontHold {
                oldest_us: 1_234,
                newest_us: 56,
            },
            2,
            "continuous",
        );
        return;
    }
    let exe = std::env::current_exe().expect("test exe");
    let run = |trace: bool| {
        let mut command = std::process::Command::new(&exe);
        command
            .args([
                "--exact",
                "world_proxy::tests::the_front_hold_trace_is_silent_without_the_switch",
                "--nocapture",
            ])
            .env("EMBER_FRONT_TRACE_CHILD", "1")
            .env_remove("EMBER_TRACE_WAVE");
        if trace {
            command.env("EMBER_TRACE_WAVE", "1");
        }
        command.output().expect("test child")
    };
    let quiet = run(false);
    assert!(quiet.status.success());
    let text = String::from_utf8_lossy(&quiet.stderr);
    assert!(
        !text.contains("[ front ]"),
        "the default path emitted a front hold: {text}"
    );
    let loud = run(true);
    assert!(loud.status.success());
    let text = String::from_utf8_lossy(&loud.stderr);
    assert!(
        text.contains(
            "[ front ] wave 7 lanes 2 mode continuous oldest_hold_us 1234 \
                 newest_hold_us 56"
        ),
        "the traced path did not emit the front line: {text}"
    );
}

#[test]
pub(super) fn inflight_budget_wakes_immediately_on_release() {
    let budget = Arc::new(InflightBudget::new());
    budget.add(4);
    let bg = Arc::clone(&budget);
    let (parked, parking) = std::sync::mpsc::channel();
    let (done, result) = std::sync::mpsc::channel();
    let waiter = std::thread::spawn(move || {
        BUDGET_PARKED.set(Some(parked));
        while !bg.wait_below(4, Duration::from_secs(3600)) {}
        done.send(()).unwrap();
    });
    assert_eq!(parking.recv_timeout(Duration::from_secs(10)).unwrap(), 4);
    budget.release(1);
    result
        .recv_timeout(Duration::from_secs(10))
        .expect("release wakes the waiter");
    waiter.join().unwrap();
    assert_eq!(budget.load(), 3);
}

#[test]
pub(super) fn world_admission_wait_drain_clear_wakes_on_clear_and_abort() {
    let adm = Arc::new(crate::continuous::WorldAdmission::new(2));
    for abort in [false, true] {
        adm.set_deferred(0, true);
        adm.set_deferred(1, true);
        assert!(adm.drain_waiting());
        let bg = Arc::clone(&adm);
        let (done, result) = std::sync::mpsc::channel();
        let waiter = std::thread::spawn(move || loop {
            let cleared = bg.wait_drain_clear(Duration::from_secs(3600));
            if cleared || bg.aborted_reason().is_some() {
                done.send(cleared).unwrap();
                break;
            }
        });
        adm.wait_for_live_waiter();
        if abort {
            adm.abort("test abort");
        } else {
            adm.set_deferred(0, false);
        }
        assert_eq!(
            result
                .recv_timeout(Duration::from_secs(10))
                .expect("drain waiter woke"),
            !abort
        );
        waiter.join().unwrap();
        assert_eq!(adm.drain_waiting(), abort);
    }
}

mod continuation_routing;
#[rustfmt::skip]
mod gather;
#[rustfmt::skip]
mod relay;
#[rustfmt::skip]
mod stream;
#[rustfmt::skip]
mod verdict;
#[rustfmt::skip]
mod wave;
pub(in crate::world_proxy::tests) use self::gather::*;
pub(in crate::world_proxy::tests) use self::relay::*;
pub(in crate::world_proxy::tests) use self::stream::*;
pub(in crate::world_proxy::tests) use self::verdict::*;
pub(in crate::world_proxy::tests) use self::wave::*;
