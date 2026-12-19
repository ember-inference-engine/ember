//! The stop deadlines under the blockers that used to hold them (#998): a full
//! stderr pipe, a rank stuck in a 27-lane wide round, and a temp-payload
//! cleanup that does not return. Each case is a child process on a real
//! four-rank world and its launch gate, stopped by real signals.

use super::{advance_clock, child_lines, expire_clock, wait_line, Kind, StubWorldChild};
use crate::serve::drain;
use std::io::{Read, Write};
use std::os::unix::process::ExitStatusExt;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Duration;

const CHILD_ENV: &str = "EMBER_STOP_DEADLINE_CHILD";
const CHILD_TEST: &str = "stop_deadline_world_child";
/// The child's `--drain-timeout`.
const DRAIN: Duration = Duration::from_secs(2);
/// The child's profiler flush bound (`EMBER_PROFILER_SAFE`).
const FLUSH: Duration = Duration::from_secs(6);
/// The width of the round every rank is in when the signal lands.
const LANES: usize = 27;

/// The child's exit and its own record of the selected deadline.
struct Outcome {
    name: String,
    status: std::process::ExitStatus,
    stdout: Vec<String>,
    stderr: String,
}

impl Outcome {
    fn code(&self) -> Option<i32> {
        self.status.code()
    }

    fn evidence(&self) -> String {
        let tail: String = self
            .stderr
            .lines()
            .filter(|line| !line.contains("[  FILL  ]"))
            .collect::<Vec<_>>()
            .join("\n");
        format!(
            "{}: {:?}\nstdout: {:#?}\nstderr (fill lines omitted):\n{tail}",
            self.name, self.status, self.stdout
        )
    }

    fn assert_exit(&self, code: i32) {
        assert_eq!(self.code(), Some(code), "{}", self.evidence());
    }

    fn assert_expired(&self, kind: super::Kind, bound: Duration) {
        self.assert_stdout(&format!("EXPIRED {kind:?} {}ns", bound.as_nanos()));
    }

    fn assert_stdout(&self, line: &str) {
        assert!(
            self.stdout.iter().any(|seen| seen.contains(line)),
            "missing stdout {line:?}\n{}",
            self.evidence()
        );
    }

    fn assert_stderr(&self, line: &str) {
        assert!(
            self.stderr.contains(line),
            "missing stderr {line:?}\n{}",
            self.evidence()
        );
    }
}

/// Drive the isolated child's real handlers and deadline loop. The parent
/// advances logical time only after the targeted blocker/slot is observable.
fn run(stop: &str, block: &str, signals: &[libc::c_int]) -> Outcome {
    let name = format!("{stop}/{block}");
    let exe = std::env::current_exe().expect("the test binary path");
    let mut command = Command::new(exe);
    command
        .args(["--ignored", CHILD_TEST, "--nocapture", "--test-threads=1"])
        .env(CHILD_ENV, &name)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if stop == "flush" {
        command.env("EMBER_PROFILER_SAFE", FLUSH.as_secs().to_string());
    } else {
        command.env_remove("EMBER_PROFILER_SAFE");
    }
    let mut child = StubWorldChild::new(command.spawn().expect("spawn the deadline child"));
    let lines_rx = child_lines(child.stdout.take().expect("child stdout"));
    // A full stderr is the blocker under test: nothing reads it until the
    // child is gone. Every other case drains it as a terminal would.
    let mut stderr = child.stderr.take().expect("child stderr");
    let (drained, mut held) = if block.contains("stderr") {
        (None, Some(stderr))
    } else {
        let reader = std::thread::spawn(move || {
            let mut text = String::new();
            let _ = stderr.read_to_string(&mut text);
            text
        });
        (Some(reader), None)
    };
    let mut seen = Vec::new();
    let guard = Duration::from_secs(60);
    wait_line(&lines_rx, &mut seen, "READY", guard);
    if let Some(&signal) = signals.first() {
        child.signal(signal);
    }
    let drain_bound = DRAIN + super::BOUND;
    if let Some(&second) = signals.get(1) {
        // The first signal has reached the monitor. Its clock remains frozen:
        // no deadline, including Stop's other exit 130, can mimic this exit.
        let armed = if stop == "drain" {
            "ARMED Drain "
        } else {
            "ARMED Stop "
        };
        wait_line(&lines_rx, &mut seen, armed, guard);
        child.signal(second);
    } else if stop == "abort" {
        if block == "config-refusal" {
            wait_line(&lines_rx, &mut seen, "JOINED", guard);
            // Advance well past ABORT_BOUND (20 s > 13 s) to prove a
            // ConfigRefusal abort never arms Kind::Abort even after a follow-up
            // world.abort from the front or a sibling rank.
            advance_clock(&mut child, super::ABORT_BOUND + Duration::from_secs(7));
        } else {
            wait_line(&lines_rx, &mut seen, "ARMED Abort ", guard);
            if block == "sigint" {
                child.signal(libc::SIGINT);
                wait_line(&lines_rx, &mut seen, "ARMED Stop ", guard);
                expire_clock(&mut child, &lines_rx, &mut seen, Kind::Stop, super::BOUND);
            } else if block == "late-sigint" {
                // Advance 5 s so Abort expires at t=13 s while a new SIGINT
                // Stop would expire later at t=15 s: Abort must still fire at
                // 13 s rather than extending post-abort lifetime.
                let elapsed = Duration::from_secs(5);
                let remaining = super::ABORT_BOUND - elapsed;
                // Wait for the deadline thread to consume the initial Abort
                // wakeup before advancing the clock, then wait for it to
                // observe the 5 s advance before sending SIGINT so Stop cannot
                // race ahead and arm at t=0 s (at=10 s < 13 s).
                wait_line(
                    &lines_rx,
                    &mut seen,
                    &format!(
                        "WAIT Abort {}ns; wake {}ns",
                        super::ABORT_BOUND.as_nanos(),
                        super::ABORT_BOUND.as_nanos()
                    ),
                    guard,
                );
                advance_clock(&mut child, elapsed);
                wait_line(
                    &lines_rx,
                    &mut seen,
                    &format!(
                        "WAIT Abort {}ns; wake {}ns",
                        remaining.as_nanos(),
                        remaining.as_nanos()
                    ),
                    guard,
                );
                child.signal(libc::SIGINT);
                wait_line(&lines_rx, &mut seen, "ARMED Stop ", guard);
                expire_clock(&mut child, &lines_rx, &mut seen, Kind::Abort, remaining);
            } else if block == "cleanup" {
                wait_line(&lines_rx, &mut seen, "CLEANUP BLOCKED", guard);
                expire_clock(
                    &mut child,
                    &lines_rx,
                    &mut seen,
                    Kind::Abort,
                    super::ABORT_BOUND,
                );
            } else if block != "none" {
                expire_clock(
                    &mut child,
                    &lines_rx,
                    &mut seen,
                    Kind::Abort,
                    super::ABORT_BOUND,
                );
            }
        }
    } else if stop == "drain" {
        wait_line(&lines_rx, &mut seen, "ARMED Drain ", guard);
        if block == "stderr" {
            // A full pipe blocks the drain monitor's start line.
            expire_clock(&mut child, &lines_rx, &mut seen, Kind::Drain, drain_bound);
        } else {
            // The drain monitor samples just after its own deadline. Its new
            // Stop slot is therefore later than the original Drain slot.
            let sampled = DRAIN + Duration::from_nanos(1);
            advance_clock(&mut child, sampled);
            wait_line(&lines_rx, &mut seen, "ARMED Stop ", guard);
            if block == "cleanup" {
                wait_line(&lines_rx, &mut seen, "CLEANUP BLOCKED", guard);
            }
            if block != "none" {
                expire_clock(
                    &mut child,
                    &lines_rx,
                    &mut seen,
                    Kind::Drain,
                    drain_bound - sampled,
                );
            }
        }
    } else if block != "none" && block != "watchdog" {
        let flush = stop == "flush" && block != "rank";
        if block == "cleanup" {
            wait_line(&lines_rx, &mut seen, "CLEANUP BLOCKED", guard);
        } else if flush {
            wait_line(&lines_rx, &mut seen, "ATEXIT BLOCKED", guard);
        }
        let (kind, left) = if flush {
            (Kind::Flush, FLUSH)
        } else {
            (Kind::Stop, super::BOUND)
        };
        expire_clock(&mut child, &lines_rx, &mut seen, kind, left);
    }
    let status = child.wait(guard).unwrap_or_else(|| {
        panic!("{name}: child did not exit; stdout {seen:#?}");
    });
    seen.extend(lines_rx); // through EOF, including the last expiry notification
    let stderr = match drained {
        Some(thread) => thread.join().expect("the stderr reader"),
        None => {
            let mut text = String::new();
            let _ = held.as_mut().map(|pipe| pipe.read_to_string(&mut text));
            text
        }
    };
    Outcome {
        name,
        status,
        stdout: seen,
        stderr,
    }
}

/// Each child owns its clock, signals and pipes, so cases can run concurrently.
fn run_all(cases: &[(&'static str, &'static str, Vec<libc::c_int>)]) -> Vec<Outcome> {
    std::thread::scope(|scope| {
        let handles: Vec<_> = cases
            .iter()
            .map(|(stop, block, signals)| scope.spawn(move || run(stop, block, signals)))
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a deadline case"))
            .collect()
    })
}

fn first(signal: libc::c_int) -> Vec<libc::c_int> {
    vec![signal]
}

const STOP_FAIL: &str = "[  FAIL  ] Shutdown.  stop drain exceeded 10 s; forcing exit 130";
const DRAIN_FAIL: &str =
    "[  FAIL  ] Drain.  --drain-timeout 2 s + stop bound 10 s exceeded; forcing exit 130";
const FLUSH_FAIL: &str =
    "[  FAIL  ] Shutdown.  profiler exit did not return within its flush bound; forcing exit 0";
const ABORT_FAIL: &str = "[  FAIL  ] World abort.  abort teardown exceeded 13 s; forcing exit 1";

/// Each of the three deadlines holds when its path blocks: SIGINT's 10 s
/// bound, the drain's `--drain-timeout` + 10 s, and the profiler flush bound,
/// each against a full stderr pipe, a rank stuck mid-round and a temp-payload
/// cleanup that never returns.
#[test]
fn every_stop_deadline_holds_when_its_path_blocks() {
    let bound = super::BOUND;
    let drain = DRAIN + bound;
    let cases = vec![
        ("sigint", "stderr", first(libc::SIGINT)),
        ("sigint", "rank", first(libc::SIGINT)),
        ("sigint", "cleanup", first(libc::SIGINT)),
        ("drain", "stderr", first(libc::SIGTERM)),
        ("drain", "rank", first(libc::SIGTERM)),
        ("drain", "cleanup", first(libc::SIGTERM)),
        ("flush", "stderr", first(libc::SIGINT)),
        ("flush", "rank", first(libc::SIGINT)),
        ("flush", "cleanup", first(libc::SIGINT)),
        // No signal at all: the decode watchdog's own fault stop must arm the
        // deadline before its dump write, so a full stderr still exits 130.
        ("sigint", "watchdog-stderr", Vec::new()),
    ];
    let outcomes = run_all(&cases);
    for outcome in &outcomes {
        match outcome.name.as_str() {
            "sigint/stderr" => {
                outcome.assert_stdout("STDERR_FULL");
                outcome.assert_exit(super::EXIT_CODE);
                outcome.assert_expired(super::Kind::Stop, bound);
            }
            "sigint/rank" => {
                outcome.assert_exit(super::EXIT_CODE);
                outcome.assert_expired(super::Kind::Stop, bound);
                outcome.assert_stderr(STOP_FAIL);
            }
            "sigint/cleanup" => {
                outcome.assert_stdout("JOINED");
                outcome.assert_exit(super::EXIT_CODE);
                outcome.assert_expired(super::Kind::Stop, bound);
                outcome.assert_stderr(STOP_FAIL);
            }
            "drain/stderr" => {
                outcome.assert_stdout("STDERR_FULL");
                outcome.assert_exit(super::EXIT_CODE);
                outcome.assert_expired(super::Kind::Drain, drain);
            }
            "drain/rank" => {
                outcome.assert_exit(super::EXIT_CODE);
                outcome.assert_expired(super::Kind::Drain, drain);
                outcome.assert_stderr(DRAIN_FAIL);
            }
            "drain/cleanup" => {
                outcome.assert_stdout("JOINED");
                outcome.assert_exit(super::EXIT_CODE);
                outcome.assert_expired(super::Kind::Drain, drain);
                outcome.assert_stderr(DRAIN_FAIL);
            }
            "flush/stderr" => {
                outcome.assert_stdout("STDERR_FULL");
                outcome.assert_exit(0);
                outcome.assert_expired(super::Kind::Flush, FLUSH);
            }
            "flush/rank" => {
                outcome.assert_exit(super::EXIT_CODE);
                outcome.assert_expired(super::Kind::Stop, bound);
                outcome.assert_stderr(STOP_FAIL);
            }
            "flush/cleanup" => {
                outcome.assert_exit(0);
                outcome.assert_expired(super::Kind::Flush, FLUSH);
                outcome.assert_stderr("[  STOP  ] Profiler flush.  waiting, 5 s");
                outcome.assert_stderr(FLUSH_FAIL);
            }
            "sigint/watchdog-stderr" => {
                outcome.assert_stdout("STDERR_FULL");
                outcome.assert_exit(super::EXIT_CODE);
                outcome.assert_expired(super::Kind::Stop, bound);
            }
            other => panic!("unexpected case {other}"),
        }
    }
}

/// The ordinary stop of a wide round: SIGINT drains and exits 0 well inside
/// the bound; SIGTERM refuses new work, stops at the drain deadline (the
/// round's 27 lanes never finish) and exits 0.
#[test]
fn sigint_and_sigterm_during_a_wide_round_exit_with_the_documented_codes() {
    let outcomes = run_all(&[
        ("sigint", "none", first(libc::SIGINT)),
        ("drain", "none", first(libc::SIGTERM)),
    ]);
    let sigint = &outcomes[0];
    sigint.assert_exit(0);
    sigint.assert_stderr("[  STOP  ] Signal.  SIGINT received");
    sigint.assert_stderr("[  STOP  ] Rank 0.  drained");
    sigint.assert_stderr("[  STOP  ] Exit.  drained stop; _exit(0)");
    let sigterm = &outcomes[1];
    sigterm.assert_exit(0);
    sigterm.assert_stderr("deadline 2 s passed with 27 request(s) in flight");
    sigterm.assert_stderr("[  STOP  ] Drain.  SIGTERM");
    sigterm.assert_stderr(&format!("{LANES} in flight"));
    sigterm.assert_stderr("[  STOP  ] Exit.  drained stop; _exit(0)");
}

/// A driver wait that never returns faults the rank without any operator
/// signal: the watchdog writes the decode dump, aborts the world, and the
/// process takes the fault exit rather than the stop deadline's exit 130.
#[test]
fn a_faulting_driver_watch_stops_the_world_without_a_signal() {
    let outcome = run("sigint", "watchdog", &[]);
    outcome.assert_exit(super::EXIT_CODE);
    outcome.assert_stderr(
        "[  STALL ] Stream.  rank 0 dense step drain (no event): the driver wait had not \
         returned within 100 ms",
    );
    outcome.assert_stderr("[  STOP  ] Exit.  fault stop");
}

/// A second SIGINT or SIGTERM is an immediate `_exit(128 + signal)`, whatever
/// the first one was, even while a rank is stuck in its round.
#[test]
fn a_second_signal_exits_at_once() {
    let pair = |a, b| vec![a, b];
    let outcomes = run_all(&[
        ("sigint", "rank", pair(libc::SIGINT, libc::SIGINT)),
        ("drain", "rank", pair(libc::SIGTERM, libc::SIGTERM)),
        ("drain", "rank", pair(libc::SIGTERM, libc::SIGINT)),
        ("sigint", "rank", pair(libc::SIGINT, libc::SIGTERM)),
    ]);
    for (outcome, code) in outcomes.iter().zip([130, 143, 130, 143]) {
        outcome.assert_exit(code);
        assert!(
            !outcome.stdout.iter().any(|line| line.contains("EXPIRED ")),
            "the second signal, not a stop deadline, must force the exit\n{}",
            outcome.evidence()
        );
        assert!(outcome.status.signal().is_none(), "{}", outcome.evidence());
    }
}

/// A non-shutdown world abort exits 1 via production `finish_serve_exit` ->
/// `_exit(1)` (bypassing hung `atexit` / driver DSO finalizers) with
/// `[  FAIL  ] World abort.` as its exact last stderr line; a wedged rank,
/// full stderr pipe, or blocked temp-payload cleanup still exits 1 at
/// `ABORT_BOUND` (13 s); earliest-deadline precedence holds across early and
/// late SIGINT; and a boot `ConfigRefusal` in a `--gpus` world never arms
/// `Kind::Abort` and keeps its exit-2 contract even past `ABORT_BOUND`.
#[test]
fn world_abort_exits_one_bounded_and_bypasses_atexit_while_sigint_supersedes() {
    let abort_bound = super::ABORT_BOUND;
    let outcomes = run_all(&[
        ("abort", "none", Vec::new()),
        ("abort", "rank", Vec::new()),
        ("abort", "cleanup", Vec::new()),
        ("abort", "stderr", Vec::new()),
        ("abort", "sigint", Vec::new()),
        ("abort", "late-sigint", Vec::new()),
        ("abort", "config-refusal", Vec::new()),
    ]);
    for outcome in &outcomes {
        match outcome.name.as_str() {
            "abort/none" => {
                outcome.assert_exit(1);
                outcome.assert_stdout("JOINED");
                assert!(
                    !outcome
                        .stdout
                        .iter()
                        .any(|line| line.contains("ATEXIT BLOCKED")),
                    "world abort must exit via _exit(1), not glibc exit(1) atexit handlers\n{}",
                    outcome.evidence()
                );
                let last_line = outcome.stderr.lines().last().unwrap_or_default();
                assert_eq!(
                    last_line,
                    "[  FAIL  ] World abort.  wave=none rank=1 exit=1 reason=rank 1: cuStreamCreate: out of memory",
                    "{}",
                    outcome.evidence()
                );
            }
            "abort/rank" => {
                outcome.assert_exit(1);
                outcome.assert_expired(super::Kind::Abort, abort_bound);
                outcome.assert_stderr(ABORT_FAIL);
            }
            "abort/cleanup" => {
                outcome.assert_stdout("JOINED");
                outcome.assert_exit(1);
                outcome.assert_expired(super::Kind::Abort, abort_bound);
                outcome.assert_stderr(ABORT_FAIL);
            }
            "abort/stderr" => {
                outcome.assert_stdout("STDERR_FULL");
                outcome.assert_exit(1);
                outcome.assert_expired(super::Kind::Abort, abort_bound);
            }
            "abort/sigint" => {
                outcome.assert_exit(super::EXIT_CODE);
                outcome.assert_expired(super::Kind::Stop, super::BOUND);
                outcome.assert_stderr(STOP_FAIL);
            }
            "abort/late-sigint" => {
                outcome.assert_exit(1);
                outcome.assert_expired(super::Kind::Abort, abort_bound);
                outcome.assert_stderr(ABORT_FAIL);
            }
            "abort/config-refusal" => {
                outcome.assert_exit(2);
                outcome.assert_stdout("CONFIG_REFUSAL_EXIT_2");
                assert!(
                    !outcome
                        .stdout
                        .iter()
                        .any(|line| line.contains("ARMED Abort ") || line.contains("EXPIRED ")),
                    "ConfigRefusal must never arm or expire Kind::Abort\n{}",
                    outcome.evidence()
                );
            }
            other => panic!("unexpected case {other}"),
        }
    }
}

/// Fill the existing pipe through an independent nonblocking open; stderr
/// itself must remain blocking. A one-byte EAGAIN proves that not even a
/// short stop line fits, without guessing from a writer's lack of progress.
fn fill_stderr() {
    use std::os::unix::fs::OpenOptionsExt;
    let mut pipe = std::fs::OpenOptions::new()
        .write(true)
        .custom_flags(libc::O_NONBLOCK)
        .open("/proc/self/fd/2")
        .expect("nonblocking handle to the child's stderr pipe");
    let mut block = [b'x'; 4096];
    block[..10].copy_from_slice(b"[  FILL  ]");
    block[4095] = b'\n';
    for chunk in [&block[..], b"x"] {
        loop {
            match pipe.write(chunk) {
                Ok(0) => panic!("zero-byte pipe write"),
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(e) => panic!("fill stderr: {e}"),
            }
        }
    }
    say("STDERR_FULL");
}

fn say(line: &str) {
    let mut stdout = std::io::stdout().lock();
    writeln!(stdout, "{line}").expect("child stdout");
    stdout.flush().expect("flush child stdout");
}

/// The child: a real four-rank world whose ranks step a 27-lane round through
/// the launch gate until the stop aborts it, then the server's own
/// `exit_clean`. `CHILD_ENV` is `stop/block`:
///
/// - `stop`: `sigint` (no drain), `drain` (`--drain-timeout 2`), `flush`
///   (`EMBER_PROFILER_SAFE=6` and an atexit handler that never returns);
/// - `block`: `stderr` (filled before the signal, or after the ranks joined
///   for `flush`), `rank` (rank 0 never reaches its next round), `cleanup`
///   (the temp-payload cleanup never returns), `watchdog` / `watchdog-stderr`
///   (rank 0 parks in the real decode watchdog, the second with stderr full)
///   or `none`.
#[test]
#[ignore]
fn stop_deadline_world_child() {
    let Ok(mode) = std::env::var(CHILD_ENV) else {
        return;
    };
    let (stop, block) = mode.split_once('/').expect("stop/block");
    let (stop, block) = (stop.to_string(), block.to_string());
    super::clock_controlled_child();
    if stop == "drain" {
        drain::GLOBAL.configure(DRAIN);
    }
    if stop == "flush" || (stop == "abort" && block != "config-refusal") {
        /// The shape of a profiler flush or libcuda DSO finalizer that never
        /// finishes during glibc `exit`.
        extern "C" fn never_returns() {
            say("ATEXIT BLOCKED");
            loop {
                std::thread::park();
            }
        }
        // SAFETY: `atexit` only stores the `'static` function pointer; it runs
        // during the normal exit `exit_clean` takes on the flush path, and is
        // bypassed by `_exit(1)` on the world-abort path.
        let rc = unsafe { libc::atexit(never_returns) };
        assert_eq!(rc, 0, "registering the atexit handler");
    }
    if block == "cleanup" {
        super::CLEANUP_BLOCKS.store(true, Ordering::Release);
    }
    let world = crate::rank_group::install(vec![0, 1, 2, 3], Duration::from_secs(600), false)
        .expect("a four-rank world");
    super::install().expect("the signal handlers");
    // The round's lanes are admitted and never finish: a drain waits for them
    // until its deadline.
    drain::GLOBAL.register_gauge(Arc::new(AtomicU64::new(LANES as u64)));
    let (round_tx, round_rx) = mpsc::channel::<()>();
    // The watchdog cases wait on this until `READY`, so `watchdog-stderr`
    // expires on a full pipe instead of racing the fill.
    let stderr_full = Arc::new(std::sync::Barrier::new(2));
    let ranks: Vec<_> = (0..4usize)
        .map(|rank| {
            let gate = world.gate();
            let round_tx = round_tx.clone();
            let stderr_full = Arc::clone(&stderr_full);
            let stuck = rank == 0
                && (block == "rank"
                    || (stop == "abort" && (block == "sigint" || block == "late-sigint")));
            let watchdog = rank == 0 && block.starts_with("watchdog");
            std::thread::spawn(move || {
                for step in 1u64.. {
                    let arrived = gate.wait(
                        rank,
                        ember_cuda::LaunchIdentity::new(1, step, "decode27"),
                        ember_cuda::BatchFingerprint::new(LANES, &[LANES]),
                    );
                    if arrived.is_err() {
                        break;
                    }
                    if rank == 0 && step == 1 {
                        let _ = round_tx.send(());
                    }
                    if stuck {
                        // A launch that never returns: the other ranks wait
                        // for this one at the next round.
                        loop {
                            std::thread::park();
                        }
                    }
                    if watchdog {
                        // A driver wait that never returns, with the real
                        // decode watchdog armed at a 100 ms bound: it writes
                        // the dump, requests the fault stop (aborting the
                        // world under the other ranks), and this waiter
                        // returns at the injection's own bound.
                        stderr_full.wait();
                        crate::serve::stall::test_inject::park_in_watch(
                            "dense step drain (no event)",
                            Duration::from_millis(100),
                        );
                        break;
                    }
                    // Pace the simulated round; no test waits a fixed time
                    // for a round to have started (round_rx is the witness).
                    std::thread::sleep(Duration::from_millis(1));
                }
                serve_err!("[  STOP  ] Rank {rank}.  drained");
            })
        })
        .collect();
    round_rx
        .recv_timeout(Duration::from_secs(30))
        .expect("the first wide round");
    say(&format!("ROUND lanes={LANES}"));
    if block.contains("stderr") && stop != "flush" {
        fill_stderr();
    }
    say("READY");
    if stop == "abort" {
        if block == "config-refusal" {
            let _ = crate::serve::boot::run_rank_body(0, &world, || {
                Err(crate::serve::config_refusal("port already in use"))
            });
            // Follow-up front/sibling abort must still stay suppressed.
            world.abort(0, "world front failed: rank 0 stopped");
        } else {
            world.abort(1, "cuStreamCreate: out of memory");
        }
    }
    if block.starts_with("watchdog") {
        stderr_full.wait();
    }
    for rank in ranks {
        rank.join().expect("a rank thread");
    }
    let config_refusal_t0 = (stop == "abort" && block == "config-refusal")
        .then(|| super::test_clock::now_ns().expect("frozen child clock"));
    if stop == "flush" {
        if block.contains("stderr") {
            fill_stderr();
        }
        say("FLUSH");
    } else {
        say("JOINED");
    }
    if stop == "abort" {
        let abort = world
            .abort_reason()
            .map(|reason| (world.abort_wave(), reason));
        if block == "config-refusal" {
            // Wait until the parent has advanced logical time well past
            // ABORT_BOUND, proving no forced `_exit(1)` fired.
            let target = config_refusal_t0
                .expect("config-refusal start time captured before JOINED")
                .saturating_add(
                    u64::try_from((super::ABORT_BOUND + Duration::from_secs(7)).as_nanos())
                        .expect("bound fits u64"),
                );
            while super::test_clock::now_ns().unwrap_or(0) < target {
                std::thread::sleep(Duration::from_millis(2));
            }
            super::deadline::wake_for_test();
            std::thread::sleep(Duration::from_millis(10));
            assert!(
                !world.is_runtime_aborted() && !super::stop_or_world_aborted(),
                "ConfigRefusal must keep runtime-abort state false"
            );
            let pin_witness = Arc::new(());
            drop(
                crate::serve::snapshot_overflow::HostPinGuard::witnessed_for_test(Arc::clone(
                    &pin_witness,
                )),
            );
            assert_eq!(
                Arc::strong_count(&pin_witness),
                1,
                "ConfigRefusal must let HostPinGuard free registered slabs normally"
            );
            let err = crate::finish_serve_exit(
                Err(crate::serve::config_refusal("port already in use")),
                abort,
            )
            .expect_err("ConfigRefusal must be returned, not _exit(1)'d");
            assert!(
                err.downcast_ref::<crate::serve::ConfigRefusal>().is_some(),
                "expected ConfigRefusal, got {err:#}"
            );
            say("CONFIG_REFUSAL_EXIT_2");
            std::process::exit(2);
        }
        assert!(
            world.is_runtime_aborted() && super::stop_or_world_aborted(),
            "runtime world abort must set stop_or_world_aborted for HostPinGuard and Serving::drop"
        );
        let pin_witness = Arc::new(());
        drop(
            crate::serve::snapshot_overflow::HostPinGuard::witnessed_for_test(Arc::clone(
                &pin_witness,
            )),
        );
        assert_eq!(
            Arc::strong_count(&pin_witness),
            2,
            "runtime world abort must make HostPinGuard leak registered slabs without cuMemHostUnregister"
        );
        let _ = crate::finish_serve_exit(Ok(()), abort);
        unreachable!("finish_serve_exit takes _exit(1) when shutdown is installed");
    }
    super::exit_clean();
}
