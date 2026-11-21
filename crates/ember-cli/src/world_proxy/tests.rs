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
