//! SIGINT: one bounded, typed drain for every rank and the world front.
//!
//! Replay 7's teardown (#360 receipt, 16:02) needed SIGTERM: `kill -INT` left
//! the four-rank server alive for 60 s. The cause is a missing disposition, not
//! a parked rank. `ember serve` installs no SIGINT handler anywhere (`fn main`
//! at `main.rs:1479` and `serve()` at `serve.rs:14441` both keep the inherited
//! one), and the boot script starts the server as a background job of a
//! non-interactive shell. POSIX makes such a job start with SIGINT **ignored**,
//! so the signal is discarded before Ember can see it. SIGTERM is never
//! inherited as ignored, which is why it was the only signal that worked.
//!
//! This module replaces the inherited disposition (including `SIG_IGN`), records
//! one shutdown, aborts the same-process world — which wakes every rank's
//! launch gate, plan board, boot barrier and admission wait — and marks the
//! fronts and dispatch loops, so in-flight lanes and queued joins are answered
//! with one typed `503 server_shutdown` instead of a dropped socket. The
//! [`deadline`] thread forces exit at [`BOUND`] if a device launch does not
//! return in time; it only sleeps and `_exit`s, so nothing on the stop path can
//! hold it (`docs/1045-stop-deadline.md`).
//!
//! Two waits on the path are not channels and cannot be woken by a flag alone:
//! an idle rank dispatch loop, and the world front's blocking receive while a
//! detached accept worker still holds the sink. The dispatch loop polls
//! [`requested`] on every idle timeout; the world front polls its receive and
//! unblocks and joins its accept workers before its drain, so an
//! accepted-but-incomplete connection is answered typed instead of pinning the
//! process to the deadline. A front handoff takes [`handoff_gate`] across its
//! final check and send, so [`request`] orders the last job before a rank's
//! drain snapshot.
//!
//! SIGTERM drains (david/ember#998): the first one, with `--drain-timeout`
//! above 0, writes a different byte into the same pipe and the monitor starts
//! [`super::drain`], which ends in this module's bounded stop once the admitted
//! requests finished or its deadline passed. The first SIGTERM with
//! `--drain-timeout 0`, or one during a stop no signal started, is the
//! immediate hard path: the handler removes this process's payload-2 temp
//! directories with async-signal-safe `unlink`/`rmdir` calls, restores the
//! default disposition and re-raises, so the process dies on the signal
//! without running a shutdown path. Any signal after the first SIGINT or
//! SIGTERM is `_exit(128 + signal)` from the handler: 130 for SIGINT, 143 for
//! SIGTERM.

mod deadline;
#[cfg(test)]
pub(crate) mod test_clock;

use std::io::{ErrorKind, Read};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use deadline::Kind;

/// How long a stop may take before the deadline thread exits the process.
///
/// The longest legal step is a 32-lane decode (tens of ms); a boot read or a
/// first-use graph instantiation is the slow tail. Ten seconds is above both and
/// is the bound the receipt promises. A drain that needs longer is stuck, not
/// busy.
pub(crate) const BOUND: Duration = Duration::from_secs(10);

/// How long a non-shutdown world abort may take before the deadline thread
/// forces `_exit(1)`: the world front's `FAILED_HEALTH_HOLD` (3 s) plus
/// [`BOUND`] (10 s) so `/health` serves its 503 window and every rank finishes
/// its abort teardown while a wedged rank or hung cleanup cannot keep the
/// process alive holding device VMM allocations.
pub(crate) const ABORT_BOUND: Duration = Duration::from_secs(13);

/// The one client-facing text for a shutdown. It names the remedy so a client
/// does not read the refusal as a capacity or model error. It does not name
/// the signal: a SIGINT, a drain deadline and an admin drain all end here.
pub(crate) const MESSAGE: &str = "the server is shutting down; retry the request";

/// The stable machine code for [`MESSAGE`].
pub(crate) const CODE: &str = "server_shutdown";

/// `128 + SIGINT`, the shell's convention for an interrupt. The clean drain
/// returns 0; this code is a forced exit at the stop or drain deadline, or a
/// second SIGINT.
pub(crate) const EXIT_CODE: i32 = 130;

static REQUESTED: AtomicBool = AtomicBool::new(false);
/// Set by [`request_fault`]: the stop is a rank fault, so [`exit_clean`] exits
/// [`EXIT_CODE`] and the supervisor restarts the process.
static FAULTED: AtomicBool = AtomicBool::new(false);
/// Set after the monitor's `[  STOP  ] Signal.` line is on stderr.
///
/// [`exit_clean`] waits for it for a bounded moment before `_exit`, so a stop
/// that drains in a few milliseconds still leaves the whole stop in the log.
/// A blocked stderr writer cannot hold the process: the wait is capped.
static SIGNAL_LOGGED: AtomicBool = AtomicBool::new(false);
static INSTALLED: AtomicBool = AtomicBool::new(false);
/// The pipe's write end. Written from the signal handler and from nowhere else.
static PIPE_WRITE: AtomicI32 = AtomicI32::new(-1);
/// Keeps the write end open for the process's lifetime; the handler must never
/// race a close.
static PIPE_WRITE_OWNED: OnceLock<OwnedFd> = OnceLock::new();
/// Orders the fronts' last handoffs against a rank's shutdown drain.
///
/// [`request`] sets [`REQUESTED`] while holding this mutex, and a front checks
/// the flag and sends its job under the same mutex. A job is therefore either
/// queued before the dispatch loop's `drain_shutdown` snapshot or refused with
/// the typed 503; a send can never land between that snapshot and the
/// receiver's drop, where it would be discarded without an answer.
static HANDOFF: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));

/// Hold the front handoff gate across a shutdown check and the channel send.
///
/// The guard must be released before writing a refusal: a slow client can
/// spend the front's five-second write bound in that write, and [`request`]
/// waits for the same lock.
pub(crate) fn handoff_gate() -> std::sync::MutexGuard<'static, ()> {
    HANDOFF.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Whether a shutdown has been requested. Called from every front and dispatch
/// loop; a lock-free load keeps an idle poll cheap.
pub(crate) fn requested() -> bool {
    REQUESTED.load(Ordering::Acquire)
}

/// Whether the SIGINT handler is installed. The fronts use it to add the
/// shutdown wake-up to their poll timeout; a test that builds a front without
/// `serve` keeps the old blocking timeout.
pub(crate) fn installed() -> bool {
    INSTALLED.load(Ordering::Acquire)
}

/// Whether the process is leaving through either an operator/fault stop or a
/// terminal runtime world abort on the installed world (excluding boot
/// `ConfigRefusal` aborts, which exit 2 cleanly). Lock-free so `Drop` paths
/// can decide whether to skip unbounded `cuMemHostUnregister` / CUDA teardown.
pub(crate) fn stop_or_world_aborted() -> bool {
    requested() || crate::rank_group::installed().is_some_and(|world| world.is_runtime_aborted())
}

/// Arm the bounded world-abort exit deadline once when running under an
/// installed signal/deadline monitor and no operator stop is already active.
///
/// Lock-free and idempotent; in-process unit tests do not call [`install`], so
/// calling `RankWorld::abort` there never arms a process-wide `_exit(1)`.
pub(crate) fn arm_world_abort() -> bool {
    if !installed() || requested() {
        return false;
    }
    deadline::arm(Kind::Abort, ABORT_BOUND)
}

/// Disarm any armed `Kind::Abort` deadline when a boot `ConfigRefusal` wins,
/// preserving the documented exit-2 configuration refusal contract.
pub(crate) fn disarm_world_abort() {
    if installed() {
        deadline::disarm_abort();
    }
}

/// The typed error for a lane that a shutdown ends. Its display text is the one
/// client-facing message, and [`crate::serve::error_response_for`] maps it to a
/// `503 server_shutdown`.
#[derive(Debug)]
pub(crate) struct Shutdown;

impl std::fmt::Display for Shutdown {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(MESSAGE)
    }
}

impl std::error::Error for Shutdown {}

/// One typed shutdown error for the queue-drain and wave-abort paths.
pub(crate) fn error() -> anyhow::Error {
    anyhow::Error::new(Shutdown)
}

/// The `/health` body while a shutdown is requested. It keeps the reference's
/// OpenAI-shaped error object (`serve::health_unavailable_body`) and adds the
/// stable code, so a probe can tell a stop from a dead context.
pub(crate) fn health_body() -> String {
    crate::protocols::openai_failure(503, CODE, MESSAGE).to_string()
}

/// Install the signal handlers, the pipe monitor and the stop deadline thread.
///
/// Idempotent: every rank thread of a `--gpus` world calls `serve`, and the
/// first call owns the installation. A failure is a typed boot error, never a
/// silent fallback to the inherited `SIG_IGN`.
pub(crate) fn install() -> anyhow::Result<()> {
    static ONCE: OnceLock<Result<(), String>> = OnceLock::new();
    match ONCE.get_or_init(|| install_inner().map_err(|error| format!("{error:#}"))) {
        Ok(()) => Ok(()),
        Err(error) => anyhow::bail!("{error}"),
    }
}

fn install_inner() -> anyhow::Result<()> {
    let (read, write) = pipe()?;
    PIPE_WRITE.store(write.as_raw_fd(), Ordering::Release);
    // The handler writes this fd; the monitor thread owns the read end. The
    // owner stays alive in the static, so no thread can close it under the
    // handler.
    let _ = PIPE_WRITE_OWNED.set(write);
    install_handler()?;
    install_sigterm_cleanup()?;
    INSTALLED.store(true, Ordering::Release);

    std::thread::Builder::new()
        .name("sigint-monitor".into())
        .spawn(move || monitor(read))
        .map_err(|error| anyhow::anyhow!("spawning the SIGINT monitor: {error}"))?;
    anyhow::ensure!(
        deadline::start(),
        "spawning the stop-deadline thread failed; no stop bound would hold"
    );
    Ok(())
}

/// A close-on-exec pipe: the read end blocks, the write end never can.
///
/// The handler writes one byte per signal. An overflowing write is dropped
/// (`EAGAIN`) rather than blocking in a signal handler; the first byte is
/// enough because [`request`] is idempotent.
fn pipe() -> anyhow::Result<(OwnedFd, OwnedFd)> {
    let mut fds = [0i32; 2];
    // SAFETY: `fds` is two initialized `c_int` slots, the exact array `pipe2`
    // writes; `O_CLOEXEC` cannot make it write more, and the returned fds are
    // owned by this function until wrapped in `OwnedFd` below.
    let rc = unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) };
    if rc != 0 {
        anyhow::bail!(
            "creating the SIGINT pipe: {}",
            std::io::Error::last_os_error()
        );
    }
    // SAFETY: both fds were just returned by `pipe2` and are not owned by
    // anything else; the two `OwnedFd`s take the only ownership and close them
    // exactly once. The write end is nonblocking so the handler cannot wait.
    let (read, write) = unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) };
    // SAFETY: `write` is a live fd owned by `write`; `F_GETFL` returns its file
    // status flags and cannot fail for a pipe. The `F_SETFL` adds `O_NONBLOCK`
    // to those exact flags, which the pipe supports.
    unsafe {
        let flags = libc::fcntl(write.as_raw_fd(), libc::F_GETFL);
        if flags < 0 || libc::fcntl(write.as_raw_fd(), libc::F_SETFL, flags | libc::O_NONBLOCK) != 0
        {
            anyhow::bail!(
                "making the SIGINT pipe nonblocking: {}",
                std::io::Error::last_os_error()
            );
        }
    }
    Ok((read, write))
}

/// Install `on_sigint` for `SIGINT`.
///
/// `sigaction` replaces the inherited disposition, including the `SIG_IGN` a
/// non-interactive shell gives a background job. `SA_RESTART` leaves unrelated
/// blocking calls alone; the front's `poll` already handles `EINTR` and the
/// monitor is woken by the pipe, not by a signal in its own thread.
fn install_handler() -> anyhow::Result<()> {
    // SAFETY: `sigaction` is all-zero-initialized (the layout the libc crate
    // exposes for `struct sigaction`), then every field this installation uses
    // is set: `sa_sigaction` to a handler with the `extern "C" fn(c_int)`
    // signature, `sa_flags` to `SA_RESTART`, and `sa_mask` emptied by
    // `sigemptyset`. `std::ptr::null_mut()` asks for no previous action.
    let rc = unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = on_sigint as *const () as libc::sighandler_t;
        action.sa_flags = libc::SA_RESTART;
        libc::sigemptyset(&mut action.sa_mask);
        libc::sigaction(libc::SIGINT, &action, std::ptr::null_mut())
    };
    if rc != 0 {
        anyhow::bail!(
            "installing the SIGINT handler: {}",
            std::io::Error::last_os_error()
        );
    }
    Ok(())
}

/// Install `on_sigterm` for `SIGTERM`.
///
/// The first SIGTERM starts a drain when [`super::drain::GLOBAL`] allows one,
/// or takes the immediate hard path described at the top of this module; a
/// SIGTERM after any earlier SIGINT or SIGTERM is `_exit(143)`.
fn install_sigterm_cleanup() -> anyhow::Result<()> {
    // SAFETY: `sigaction` is all-zero-initialized (the layout the libc crate
    // exposes for `struct sigaction`), then every field this installation uses
    // is set: `sa_sigaction` to a handler with the `extern "C" fn(c_int)`
    // signature, `sa_flags` to 0 (no restart requirement: the handler only
    // unlinks files), and `sa_mask` emptied by `sigemptyset`.
    // `std::ptr::null_mut()` asks for no previous action.
    let rc = unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = on_sigterm as *const () as libc::sighandler_t;
        action.sa_flags = 0;
        libc::sigemptyset(&mut action.sa_mask);
        libc::sigaction(libc::SIGTERM, &action, std::ptr::null_mut())
    };
    if rc != 0 {
        anyhow::bail!(
            "installing the SIGTERM cleanup handler: {}",
            std::io::Error::last_os_error()
        );
    }
    Ok(())
}

/// Set by the first SIGINT or SIGTERM; any later one `_exit`s from its handler.
static SIGNALLED: AtomicBool = AtomicBool::new(false);

/// A signal after the first one: exit at once with `128 + signal`.
///
/// Pure `_exit`: no cleanup, no write, no lock. The operator asked twice; a
/// stop path that is still running may hold any lock, and the stop deadline
/// documents what the exit leaves behind (`docs/1045-stop-deadline.md`).
fn exit_on_second_signal(signal: libc::c_int) {
    if SIGNALLED.swap(true, Ordering::AcqRel) {
        // SAFETY: `_exit` is async-signal-safe and takes only the status.
        unsafe { libc::_exit(128 + signal) }
    }
}

/// The pipe byte for a SIGINT stop.
const BYTE_SIGINT: u8 = 1;
/// The pipe byte for a SIGTERM drain.
const BYTE_SIGTERM: u8 = 2;

/// The first SIGTERM (drain enabled): one pipe write, as [`on_sigint`] does.
/// The first SIGTERM otherwise removes the payload-2 temp directories, then
/// lets the default SIGTERM disposition kill the process. A later one
/// `_exit(143)`s.
///
/// Only async-signal-safe work happens here: lock-free atomics, `write(2)`,
/// `unlink`/`rmdir`, `sigaction`, `raise` and `_exit`; no allocation, no lock,
/// no log line. Restoring `SIG_DFL` and re-raising preserves the shell-visible
/// signal death, so a harness still sees SIGTERM rather than an exit code.
extern "C" fn on_sigterm(signal: libc::c_int) {
    exit_on_second_signal(signal);
    let fd = PIPE_WRITE.load(Ordering::Relaxed);
    // A first SIGTERM during a stop no signal started is the hurry-up the
    // stop's log line promises, so it takes the hard path too.
    if fd >= 0 && super::drain::GLOBAL.sigterm_drains() && !REQUESTED.load(Ordering::Acquire) {
        let byte = [BYTE_SIGTERM];
        // SAFETY: as in `on_sigint`: `write(2)` is async-signal-safe, `byte`
        // outlives the call, its length is the array length, and `fd` is the
        // pipe's write end that `PIPE_WRITE_OWNED` keeps open for the process.
        // A full pipe drops the byte (`EAGAIN`); then fall through to the hard
        // path rather than lose the signal.
        let written = unsafe { libc::write(fd, byte.as_ptr().cast(), 1) };
        if written == 1 {
            return;
        }
    }
    ember_core::payload2::cleanup_temp_payloads_signal_safe();
    // SAFETY: `sigaction` is all-zero-initialized and then only the fields
    // used are set; `SIG_DFL` is the minimum valid handler value and
    // `sigemptyset` fills the mask. The call reads no pointer and is
    // async-signal-safe.
    let restored = unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = libc::SIG_DFL;
        action.sa_flags = 0;
        libc::sigemptyset(&mut action.sa_mask);
        libc::sigaction(libc::SIGTERM, &action, std::ptr::null_mut())
    };
    // SAFETY: `raise` takes only the signal number; it is async-signal-safe.
    // SIGTERM is blocked while this handler runs, so the re-raised signal
    // terminates the process with SIG_DFL on handler return.
    if restored == 0 && unsafe { libc::raise(libc::SIGTERM) } == 0 {
        return;
    }
    // SAFETY: a failed restore cannot safely re-raise into this handler (it
    // would recurse); `_exit` is async-signal-safe and keeps the death
    // immediate. `128 + SIGTERM` is the shell's convention for the signal.
    unsafe { libc::_exit(128 + libc::SIGTERM) }
}

/// The handler: one async-signal-safe write, then return. Recording, logging,
/// world abort and client answers happen on [`monitor`]'s thread. A SIGINT
/// after any earlier SIGINT or SIGTERM is `_exit(130)`.
extern "C" fn on_sigint(signal: libc::c_int) {
    exit_on_second_signal(signal);
    let fd = PIPE_WRITE.load(Ordering::Relaxed);
    if fd < 0 {
        return;
    }
    let byte = [BYTE_SIGINT];
    // SAFETY: `write(2)` is async-signal-safe. `byte` outlives the call, the
    // buffer length is the real array length, and `fd` is the pipe's write end,
    // which stays open because `PIPE_WRITE_OWNED` holds it for the process's
    // lifetime. A full pipe returns `EAGAIN` (the end is nonblocking) and the
    // dropped byte is harmless: one byte is enough to wake the monitor.
    unsafe {
        libc::write(fd, byte.as_ptr().cast(), 1);
    }
}

/// Wake once per signal: a SIGINT byte is the stop, a SIGTERM byte the drain.
fn monitor(read: OwnedFd) {
    let mut file = std::fs::File::from(read);
    let mut byte = [0u8; 1];
    loop {
        match file.read(&mut byte) {
            Ok(0) => return,
            Ok(_) if byte[0] == BYTE_SIGTERM => {
                super::drain::start(&super::drain::GLOBAL, "SIGTERM");
            }
            Ok(_) => {
                request("SIGINT");
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(_) => return,
        }
    }
}

/// The instant the stop or drain deadline forces the process out, or `None`
/// before either is armed. A stop-path step with its own work (the
/// warm-restart park) uses this to stop before the bound instead of being
/// killed by it.
pub(crate) fn deadline() -> Option<Instant> {
    deadline::exit_at()
}

/// Arm the drain's deadline: `timeout` plus the stop's [`BOUND`] from now.
///
/// The drain's own monitor ends it at `timeout` with a stop request, which
/// arms [`BOUND`]; this bound holds when that monitor, its log line or the
/// stop request cannot run (a full stderr, a stuck rank). Lock-free; call it
/// before the drain's first operation that can block.
pub(crate) fn arm_drain(timeout: Duration) {
    deadline::arm(Kind::Drain, timeout.saturating_add(BOUND));
}

/// How a completed stop leaves the process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExitPath {
    /// `_exit(0)`: no atexit handler, no driver teardown. The default.
    Immediate,
    /// The process's normal `exit(0)`, where a profiler flushes its buffers,
    /// bounded by the switch's flush bound before it falls back to `_exit(0)`.
    Flush,
}

/// The stop-bound time a profiler-safe exit keeps clear before it starts a
/// flush.
///
/// Arming the flush deadline hands the rest of the process's life to the
/// flush bound. A flush is started only when at least this much of the stop
/// deadline is left, so the hand-off lands well before the deadline thread can
/// fire the stop bound; a stop with less than this left is already late and
/// takes the immediate exit.
const FLUSH_MARGIN: Duration = Duration::from_millis(250);

/// The exit a completed stop takes.
///
/// The normal exit is entered only when the profiler switch gives a flush bound
/// *and* the drain finished inside [`BOUND`]: an overrun stop is already late
/// and its deadline is due, so it keeps the immediate exit.
fn exit_path(flush_bound: Option<Duration>, drain_complete: bool) -> ExitPath {
    if flush_bound.is_some() && drain_complete {
        ExitPath::Flush
    } else {
        ExitPath::Immediate
    }
}

/// End a completed SIGINT stop without running the process's destructors.
///
/// The dispatch loops and the world's rank threads have returned, and their
/// `[  STOP  ]` lines are on stderr (each line is written and flushed by
/// `ember_core::log`). The monitor's `[  STOP  ] Signal.` line is written by
/// the requesting thread after the flag, so this waits for it for a bounded
/// moment: a stop that drains in a few milliseconds still leaves the whole stop
/// in the log, and a blocked stderr writer cannot hold the process past the
/// cap. Returning through `main` would still drop whatever the rank threads
/// leaked on purpose and run any process teardown the CUDA driver registered;
/// the rank-side leaks are only safe if nothing later frees them, and the bound
/// the operator was promised is on the stop, not on the device driver's
/// cleanup. `_exit` takes no lock, runs no destructor and closes the process's
/// fds, so the exit is the one the receipt can time.
///
/// [`ExitPath::Flush`] is the one exception, and it is opt-in: with
/// `EMBER_PROFILER_SAFE` set, a drain that finished inside the bound leaves
/// through `exit(0)` so the profiler's atexit flush runs, still running no Rust
/// destructor. The flush deadline, the switch's bound (default
/// [`ember_cuda::PROFILER_SAFE_DEFAULT_FLUSH`]), is armed first; the deadline
/// thread prints `[  STOP  ] Profiler flush.  waiting, N s` every five seconds
/// and forces `_exit(0)` only after it. Unset, the stop writes the same line
/// and takes the same `_exit(0)`, byte for byte.
///
/// Every step here that can block (the line on a full stderr, the temp-payload
/// cleanup on a hung filesystem, the normal exit's handlers) runs under an
/// armed deadline, so none of them can hold the process past its bound.
///
/// This is deliberate only after [`requested`]; every other path returns
/// normally so a failure keeps its exit code and its cleanup. A failure that
/// coincides with a requested stop keeps the stop's exit 0, exactly as the
/// pre-existing `main` path did. A stop a rank fault requested
/// ([`request_fault`]) exits [`EXIT_CODE`] instead, never through the flush,
/// so the supervisor restarts the world.
pub(crate) fn exit_clean() -> ! {
    let bounded = deadline::start();
    let signal_logged = Instant::now() + Duration::from_millis(250);
    while !SIGNAL_LOGGED.load(Ordering::Acquire) && Instant::now() < signal_logged {
        std::thread::yield_now();
    }
    let elapsed_ms = deadline::since(Kind::Stop).map(|elapsed| elapsed.as_millis());
    // A flush needs a thread to bound it. With the drain inside the stop bound
    // and the margin left, the flush deadline is armed before the deadline
    // thread can fire the stop's.
    let flush_bound = if bounded {
        ember_cuda::profiler_safe_flush_bound()
    } else {
        None
    };
    let drain_complete = deadline().is_none_or(|bound| Instant::now() + FLUSH_MARGIN < bound);
    let faulted = FAULTED.load(Ordering::Acquire);
    let path = if faulted {
        ExitPath::Immediate
    } else {
        exit_path(flush_bound, drain_complete)
    };
    // The last line of a stop, and the only one that can time the split the
    // receipt needs: everything above this point is Ember's stop path (inside
    // the bound), everything after it is the kernel's process teardown, which
    // no user-space bound can see. A GPU ticket reports `wait` minus this
    // number as the teardown, so a stop that still looks slow is attributed to
    // the driver rather than to a drain that already finished (#603). On the
    // profiler path the teardown is the bounded flush, and the line names the
    // configured bound so the flush is not read as device teardown. The line
    // is ordered after the monitor's `[  STOP  ] Signal.` by the wait above.
    let mut line = [0u8; 192];
    let len = match (path, flush_bound, elapsed_ms) {
        _ if faulted => deadline::format_line(
            &mut line,
            format_args!(
                "[  STOP  ] Exit.  fault stop; _exit({EXIT_CODE}) at +{} ms since the fault",
                elapsed_ms.unwrap_or(0)
            ),
        ),
        (ExitPath::Flush, Some(bound), Some(elapsed_ms)) => deadline::format_line(
            &mut line,
            format_args!(
                "[  STOP  ] Exit.  drained stop; profiler-safe exit(0) at +{elapsed_ms} ms \
                 since the stop request, flush bound {} s",
                bound.as_secs()
            ),
        ),
        (ExitPath::Flush, Some(bound), None) => deadline::format_line(
            &mut line,
            format_args!(
                "[  STOP  ] Exit.  clean stop; profiler-safe exit(0) with no stop recorded, \
                 flush bound {} s",
                bound.as_secs()
            ),
        ),
        (_, _, Some(elapsed_ms)) => deadline::format_line(
            &mut line,
            format_args!(
                "[  STOP  ] Exit.  drained stop; _exit(0) at +{elapsed_ms} ms since the stop \
                 request"
            ),
        ),
        (_, _, None) => deadline::format_line(
            &mut line,
            format_args!("[  STOP  ] Exit.  clean stop; _exit(0) with no stop recorded"),
        ),
    };
    match (path, flush_bound) {
        (ExitPath::Flush, Some(bound)) => {
            // Hand the rest of the process's life to the flush bound before
            // anything that can block.
            deadline::arm(Kind::Flush, bound);
            tell(&line[..len]);
            remove_temp_payloads();
            // `exit` runs the atexit handlers and the DSO finalizers — where
            // nsys and CUPTI flush the activity buffers that `_exit` drops —
            // and no Rust destructor, so the stop's deliberate leaks stay
            // leaked and no `cuCtxDestroy_v2` runs. The driver's exit teardown
            // and the stdio locks have no timeout; the flush deadline bounds
            // them.
            std::process::exit(0)
        }
        _ => {
            remove_temp_payloads();
            tell(&line[..len]);
            // SAFETY: `_exit` is async-signal-safe, takes no userspace lock,
            // runs no destructor or atexit handler; `0` is the successful
            // stop's code and `EXIT_CODE` a faulted one's.
            unsafe { libc::_exit(if faulted { EXIT_CODE } else { 0 }) }
        }
    }
}

/// Leave the process with status 1 after a non-shutdown world abort has
/// written its final `[  FAIL  ] World abort.` line.
///
/// Mirrors [`exit_clean`]: ensures the abort deadline is armed, removes
/// payload-2 temp directories under that bound, and exits with `_exit(1)`
/// without running Rust destructors, `atexit` handlers, or `libcuda.so` DSO
/// finalizers. The rank-side world-abort exit already set `stop_disposition`
/// (leaking the CUDA context, pinned staging, and overflow buffers while
/// joining worker threads), so `_exit(1)` keeps those leaks untouched, lets
/// the kernel close `/dev/nvidia*` and reclaim device VMM allocations
/// immediately, and leaves `[  FAIL  ] World abort.` as the one last stderr
/// line.
pub(crate) fn exit_world_abort() -> ! {
    let _ = deadline::start();
    deadline::arm(Kind::Abort, ABORT_BOUND);
    remove_temp_payloads();
    // SAFETY: `_exit` is async-signal-safe, takes no userspace lock, runs no
    // destructor or atexit handler, and closes the process's fds.
    unsafe { libc::_exit(1) }
}

/// Write the stop's last line without waiting on a full stderr when a
/// nonblocking route exists. Without one (a regular file on a filesystem with
/// no nonblocking buffered write), the plain `write(2)` may block; the armed
/// stop or flush deadline bounds it.
fn tell(line: &[u8]) {
    if deadline::say(line) == deadline::Said::NoRoute {
        // SAFETY: `line` is a live buffer of `line.len()` bytes; fd 2 is the
        // process's stderr. `write(2)` allocates nothing and takes no
        // userspace lock.
        unsafe {
            libc::write(libc::STDERR_FILENO, line.as_ptr().cast(), line.len());
        }
    }
}

/// A test's stand-in for a temp-payload cleanup stuck on a hung filesystem.
#[cfg(test)]
static CLEANUP_BLOCKS: AtomicBool = AtomicBool::new(false);

/// Remove this process's payload-2 temp directories. It can block on the
/// filesystem; the stop path calls it only under an armed deadline.
fn remove_temp_payloads() {
    #[cfg(test)]
    while CLEANUP_BLOCKS.load(Ordering::Acquire) {
        println!("CLEANUP BLOCKED");
        std::thread::park();
    }
    ember_core::payload2::cleanup_temp_payloads();
}

/// Stop the world because a rank cannot continue: its serving stream is
/// wedged behind device work that no host call can cancel (#998, restore
/// hang). This is [`request`] (world abort, typed `503 server_shutdown` to
/// every client, the 10 s stop deadline) with a nonzero exit, so a supervisor
/// restarts the process instead of reading the stop as an operator's.
pub(crate) fn request_fault(origin: &str) -> bool {
    FAULTED.store(true, Ordering::Release);
    request(origin)
}

/// Whether a stop was requested as a rank fault rather than a clean drain.
/// A failed host-tier DMA after a fault must freeze the page pool instead of
/// returning its leases to a world that is about to exit.
pub(crate) fn faulted() -> bool {
    FAULTED.load(Ordering::Acquire)
}

/// Record the one shutdown and wake every waiter.
///
/// Returns `true` for the first request. Every later request is a no-op: the
/// stop bound is measured from the first one, so a repeated request cannot
/// extend it. A second SIGINT or SIGTERM never reaches here; its handler exits.
pub(crate) fn request(origin: &str) -> bool {
    // Arm the bound before the flag becomes visible. A step that sees
    // `requested()` (the warm-restart park, `serve.rs`) then also sees a
    // `deadline()`; arming after the swap left a window where the park ran with
    // no cutoff at all. A stalled stderr write or a contended world lock must
    // not move the 10 s deadline either, so this also precedes the hand-off
    // gate.
    deadline::arm(Kind::Stop, BOUND);
    // The flag and the handoff gate are one ordering point: a front that holds
    // the gate has either already sent its job (and this call then waits for
    // it) or has not yet checked the flag (and will now refuse typed). A
    // dispatch loop that observes the flag can therefore drain safely.
    {
        let _gate = handoff_gate();
        if REQUESTED.swap(true, Ordering::AcqRel) {
            return false;
        }
    }
    // One world abort wakes every rank: the launch gate, the step board, the
    // boot barriers and the continuous admission wait all observe this cause,
    // so all four ranks fail their live lanes with the same typed answer.
    if let Some(world) = crate::rank_group::installed() {
        world.abort(0, format!("{origin}: the server is shutting down"));
    }
    // Log last: the abort, the deadline and every client answer are already
    // armed, so a blocked stderr write cannot delay the drain.
    serve_err!(
        "[  STOP  ] Signal.  {origin} received; draining in-flight lanes and queued joins \
         (hard exit in {} s; a second SIGINT or SIGTERM exits at once)",
        BOUND.as_secs()
    );
    SIGNAL_LOGGED.store(true, Ordering::Release);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::admission::SettleMode;
    use crate::serve::front::{FrontConfig, MetricsSnapshot};
    use crate::serve::Job;
    use crate::serve::Metrics;
    use crate::serve::WaveDelivery;
    use crate::world_proxy;
    use std::io::{BufRead, Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::process::{Child, Command, Stdio};
    use std::sync::atomic::AtomicU64;
    use std::sync::{mpsc, Arc};
    use std::time::{Duration, Instant};

    mod deadline_world;

    /// The child's deadlines don't advance while its parent is descheduled.
    /// stdin carries explicit advances in nanoseconds; stdout acknowledges
    /// the real arming, deadline selection, and expiry branches.
    fn clock_controlled_child() {
        test_clock::freeze_process();
        std::thread::spawn(|| {
            for line in std::io::stdin().lock().lines() {
                let nanos = line.expect("clock command").parse().expect("nanoseconds");
                test_clock::advance(nanos);
            }
        });
    }

    fn advance_clock(child: &mut StubWorldChild, by: Duration) {
        let input = child.child.as_mut().unwrap().stdin.as_mut().unwrap();
        writeln!(input, "{}", by.as_nanos()).expect("advance child time");
    }

    fn child_lines(pipe: impl Read + Send + 'static) -> mpsc::Receiver<String> {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            for line in std::io::BufReader::new(pipe).lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        rx
    }

    /// Drive the real deadline loop to just before the selected expiry, then
    /// across it only after observing that the child is still waiting there.
    fn expire_clock(
        child: &mut StubWorldChild,
        stdout: &mpsc::Receiver<String>,
        seen: &mut Vec<String>,
        kind: Kind,
        left: Duration,
    ) {
        let tick = Duration::from_nanos(1);
        let guard = Duration::from_secs(60);
        let next = if kind == Kind::Flush {
            Duration::from_secs(5)
        } else {
            left
        };
        wait_line(
            stdout,
            seen,
            &format!(
                "WAIT {kind:?} {}ns; wake {}ns",
                left.as_nanos(),
                next.as_nanos()
            ),
            guard,
        );
        advance_clock(child, left - tick);
        wait_line(stdout, seen, &format!("WAIT {kind:?} 1ns; wake 1ns"), guard);
        advance_clock(child, tick);
    }

    /// The test binary re-executes this test in a child process; without the
    /// harness variable a plain `cargo test -- --ignored` run is a no-op.
    const CHILD_ENV: &str = "EMBER_SIGINT_STUB_WORLD_CHILD";
    const CHILD_TEST: &str = "shutdown_stub_world_child";
    const REQUEST: &str = "{\"model\":\"stub\",\"messages\":[{\"role\":\"user\",\
                           \"content\":\"x\"}],\"max_tokens\":4}";
    /// The pending join carries this marker so each rank can prove it never
    /// received that lane: the marker must appear in no rank's drain.
    const PENDING_MARKER: &str = "pending-join";
    const PENDING_REQUEST: &str = "{\"model\":\"stub\",\"messages\":[{\"role\":\"user\",\
                                   \"content\":\"pending-join\"}],\"max_tokens\":4}";
    /// The child's four rank fronts share one process-wide pending counter.
    static PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    /// The child re-executes this test in a separate process so an
    /// `_exit`/`process::exit` cannot take the harness down. The marker goes
    /// after `--`, where libtest does not parse it.
    const FLUSH_CHILD_MARKER: &str = "--profiler-flush-child";
    const FLUSH_CHILD_TEST: &str = "profiler_flush_child";
    /// Long enough for one five-second progress line, short enough for CI.
    const FLUSH_CHILD_BOUND_SECS: u64 = 6;

    /// The profiler exit is a pure choice, so it needs no device and no child:
    /// the normal exit only for the switch plus a drain that finished inside
    /// the bound. Every other pair keeps `_exit(0)`, which is the shipped stop.
    #[test]
    fn only_the_switch_and_a_finished_drain_select_the_profiler_exit() {
        let bound = Some(ember_cuda::PROFILER_SAFE_DEFAULT_FLUSH);
        assert_eq!(exit_path(bound, true), ExitPath::Flush);
        assert_eq!(exit_path(bound, false), ExitPath::Immediate);
        assert_eq!(exit_path(None, true), ExitPath::Immediate);
        assert_eq!(exit_path(None, false), ExitPath::Immediate);
    }

    /// The exit half's own bound: a child registers a slow atexit handler (the
    /// shape of the CUPTI flush) and `EMBER_PROFILER_SAFE=6`; the stop must
    /// print the five-second progress line, then force `_exit(0)` at the bound
    /// instead of waiting 300 s or being cut by the ten-second stop deadline.
    #[test]
    fn a_profiler_flush_is_forced_only_after_its_bound() {
        let exe = std::env::current_exe().expect("the test binary path");
        let mut child = StubWorldChild::new(
            Command::new(exe)
                .args([
                    "--ignored",
                    FLUSH_CHILD_TEST,
                    "--nocapture",
                    "--",
                    FLUSH_CHILD_MARKER,
                ])
                .env("EMBER_PROFILER_SAFE", FLUSH_CHILD_BOUND_SECS.to_string())
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("run the profiler-flush child"),
        );
        let stdout = child_lines(child.stdout.take().unwrap());
        let errors = child_lines(child.stderr.take().unwrap());
        let mut seen = Vec::new();
        wait_line(
            &stdout,
            &mut seen,
            "ATEXIT BLOCKED",
            Duration::from_secs(30),
        );
        expire_clock(
            &mut child,
            &stdout,
            &mut seen,
            Kind::Flush,
            Duration::from_secs(FLUSH_CHILD_BOUND_SECS),
        );
        let status = child
            .wait(Duration::from_secs(30))
            .expect("flush deadline did not exit");
        let stderr = errors.into_iter().collect::<Vec<_>>().join("\n");
        assert!(status.success(), "child status: {status}\n{stderr}");
        seen.extend(stdout);
        assert!(
            seen.iter()
                .any(|line| line.contains("EXPIRED Flush 6000000000ns")),
            "missing configured flush expiry: {seen:#?}"
        );
        assert!(
            stderr.contains("profiler-safe exit(0)"),
            "the child did not take the profiler exit: {stderr}"
        );
        assert!(
            stderr.contains("flush bound 6 s"),
            "the stop line must name the configured bound: {stderr}"
        );
        assert!(
            stderr.contains("[  STOP  ] Profiler flush.  waiting, 5 s"),
            "the five-second progress line is missing: {stderr}"
        );
        assert!(
            stderr.contains("profiler exit did not return within its flush bound; forcing exit 0"),
            "the forced exit is missing: {stderr}"
        );
    }

    /// The child: a slow atexit handler stands in for the profiler's flush, so
    /// only the stop deadline thread's flush bound can end the process.
    #[test]
    #[ignore]
    fn profiler_flush_child() {
        if !std::env::args().any(|arg| arg == FLUSH_CHILD_MARKER) {
            return;
        }
        clock_controlled_child();
        /// The shape of CUPTI's flush: `std::process::exit(0)` enters it and it
        /// does not return before the flush bound.
        extern "C" fn slow_atexit() {
            println!("ATEXIT BLOCKED");
            loop {
                std::thread::park();
            }
        }
        // SAFETY: `atexit` only stores the `'static` function pointer; the
        // handler runs during a normal exit on this thread.
        let rc = unsafe { libc::atexit(slow_atexit) };
        assert_eq!(rc, 0, "registering the slow atexit handler");
        super::exit_clean();
    }

    /// The SIGTERM cleanup child: open a real payload-2 package (which creates
    /// the synthetic image), install the server's handlers, then idle until the
    /// parent signals. The marker goes after `--`, where libtest does not parse
    /// it.
    const SIGTERM_CHILD_MARKER: &str = "--payload-sigterm-child";
    const SIGTERM_CHILD_TEST: &str = "payload_sigterm_child";
    const SIGTERM_READY_ENV: &str = "EMBER_PAYLOAD_SIGTERM_READY";

    /// A boot that is killed by SIGTERM removes its synthetic payload dir
    /// before dying. The handler only unlinks and re-raises, so the process
    /// must still report the signal, not an exit code.
    #[test]
    fn sigterm_removes_the_payload_temp_dir() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock after the epoch")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "ember-payload2-sigterm-{}-{nonce}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).expect("create the private TMPDIR");
        let ready = root.join("ready");
        let exe = std::env::current_exe().expect("the test binary path");
        let mut child = Command::new(exe)
            .args([
                "--ignored",
                SIGTERM_CHILD_TEST,
                "--nocapture",
                "--",
                SIGTERM_CHILD_MARKER,
            ])
            .env("TMPDIR", &root)
            .env(SIGTERM_READY_ENV, &ready)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn the SIGTERM child");
        let deadline = Instant::now() + Duration::from_secs(30);
        while !ready.exists() {
            if let Some(status) = child.try_wait().expect("poll the SIGTERM child") {
                let mut stderr = String::new();
                child
                    .stderr
                    .take()
                    .expect("child stderr")
                    .read_to_string(&mut stderr)
                    .expect("read child stderr");
                panic!("the SIGTERM child exited before ready ({status}):\n{stderr}");
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                panic!("the SIGTERM child never opened its payload dir");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let pid = child.id();
        let dir = root.join(format!("ember-payload2-{pid}-0"));
        assert!(dir.exists(), "the child did not create {}", dir.display());
        // SAFETY: `kill` sends SIGTERM to the live child pid this test owns; it
        // dereferences no pointer.
        let rc = unsafe { libc::kill(pid as i32, libc::SIGTERM) };
        assert_eq!(rc, 0, "send SIGTERM to the child");
        let status = child.wait().expect("reap the SIGTERM child");
        use std::os::unix::process::ExitStatusExt;
        assert_eq!(
            status.signal(),
            Some(libc::SIGTERM),
            "SIGTERM must stay a signal death, got {status:?}"
        );
        assert!(
            !dir.exists(),
            "the SIGTERM handler left {} behind",
            dir.display()
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The child behind [`sigterm_removes_the_payload_temp_dir`].
    #[test]
    #[ignore]
    fn payload_sigterm_child() {
        if !std::env::args().any(|arg| arg == SIGTERM_CHILD_MARKER) {
            return;
        }
        let fixture = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/abi5-ple-spec-tp2.safetensors");
        let _package = ember_core::Package::open(&fixture).expect("open the payload-2 fixture");
        super::install().expect("install the signal handlers");
        let ready = std::env::var_os(SIGTERM_READY_ENV).expect("the ready path");
        std::fs::write(ready, b"ready").expect("write the ready marker");
        loop {
            std::thread::sleep(Duration::from_secs(60));
        }
    }

    /// A staged typed refusal is a `503 server_shutdown`, not a generic 500:
    /// the drain unit path must produce the same wire object the live path
    /// produces.
    #[test]
    fn a_shutdown_error_is_a_typed_503() {
        let error = super::error();
        let (status, body) =
            crate::serve::error_response_for(crate::protocols::WireProtocol::Chat, &error, false);
        assert_eq!(status, "503 Service Unavailable");
        let body: serde_json::Value = serde_json::from_str(&body).expect("a JSON error body");
        assert_eq!(body["error"]["code"], CODE);
        assert_eq!(body["error"]["message"], MESSAGE);
    }

    /// The acceptance test: four ranks, live lanes and a pending join, a real
    /// SIGINT delivered to a child that inherited SIGINT ignored (the replay-7
    /// launch condition). Every client gets the typed refusal, every rank
    /// exits, and the child exits within the bound.
    #[test]
    fn sigint_stops_a_four_rank_stub_world_within_the_bound() {
        let exe = std::env::current_exe().expect("the test binary path");
        let mut command = Command::new(exe);
        command
            .args(["--ignored", CHILD_TEST, "--nocapture"])
            .env(CHILD_ENV, "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        // SAFETY: `pre_exec` runs in the forked child before exec. The only
        // operation is `signal(2)`, which is async-signal-safe and does not
        // allocate; it reproduces the inherited SIG_IGN a non-interactive
        // shell gives a background job.
        unsafe {
            use std::os::unix::process::CommandExt;
            command.pre_exec(|| {
                libc::signal(libc::SIGINT, libc::SIG_IGN);
                Ok(())
            });
        }
        let mut child = StubWorldChild::new(command.spawn().expect("spawn the stub world"));

        let stdout = child.stdout.take().expect("child stdout");
        let stderr = child.stderr.take().expect("child stderr");
        let lines_rx = child_lines(stdout);
        let err_rx = child_lines(stderr);

        // Keep unmatched lines: independent threads can report in either order.
        let mut seen: Vec<String> = Vec::new();
        let ready = wait_line(&lines_rx, &mut seen, "READY ", Duration::from_secs(20));
        let port: u16 = field(&ready, "port=")
            .parse()
            .expect("the world front port");
        // The front binds after its readiness probes; its boot line is the
        // earliest point a client may connect.
        wait_line(
            &lines_rx,
            &mut seen,
            "listening on",
            Duration::from_secs(20),
        );
        // The child opens one silent and one stalled connection and waits
        // until the front has accepted both. Send the lanes only after that,
        // so the two SIGINT shapes are distinct.
        wait_line(
            &lines_rx,
            &mut seen,
            "INCOMPLETE READY",
            Duration::from_secs(20),
        );

        // The child holds the collector until all four sends have succeeded.
        let clients: Vec<_> = (0..4)
            .map(|_| std::thread::spawn(move || request(port)))
            .collect();
        wait_line(&lines_rx, &mut seen, "HELD 4", Duration::from_secs(15));

        // A join that arrives while the first cohort is in flight stays queued
        // at the front: the continuous collector is serialised on the initial
        // cohort, which this stub never starts, so the lane cannot reach a
        // rank. The marker proves that from each rank's own drain.
        let pending = std::thread::spawn(move || request_with(port, PENDING_REQUEST));
        wait_line(
            &lines_rx,
            &mut seen,
            "PENDING QUEUED",
            Duration::from_secs(20),
        );
        child.signal_int();
        let mut answers = Vec::new();
        for client in clients {
            answers.push(client.join().expect("a live lane client"));
        }
        answers.push(pending.join().expect("the pending join client"));
        for (lane, answer) in answers.iter().enumerate() {
            let answer = answer.as_ref().unwrap_or_else(|error| {
                panic!("lane {lane} did not get a response: {error}");
            });
            assert!(
                answer.starts_with("HTTP/1.1 503"),
                "lane {lane} must be refused, not dropped: {answer}"
            );
            assert!(
                answer.contains(CODE),
                "lane {lane} must carry the typed shutdown code: {answer}"
            );
        }

        let status = child
            .wait(BOUND + Duration::from_secs(1))
            .expect("the stub world did not exit");
        // EOF, rather than a grace sleep, proves both log readers are done.
        let mut child_stdout = seen;
        child_stdout.extend(lines_rx);
        let child_stderr: Vec<String> = err_rx.into_iter().collect();
        assert!(
            status.success(),
            "a drained SIGINT stops cleanly, not through the stop deadline: {status:?}\n\
             child stdout: {child_stdout:#?}\nchild stderr: {child_stderr:#?}"
        );
        // The child only prints this after all four rank threads and the world
        // front returned; a forced deadline exit prints nothing.
        assert!(
            child_stdout
                .iter()
                .any(|line| line.contains("SIGINT-OK ranks=4")),
            "the child must report all four ranks exited: {child_stdout:#?}"
        );
        // Every rank takes the same stop path (the production idle wait then
        // `drain_shutdown`), and the pending join never reached a rank.
        let rank_stops: Vec<&String> = child_stdout
            .iter()
            .filter(|line| line.contains("RANK-STOP"))
            .collect();
        assert_eq!(
            rank_stops.len(),
            4,
            "every rank must report its drain: {child_stdout:#?}"
        );
        for line in &rank_stops {
            assert!(
                line.contains("pending=false"),
                "the pending join must stay at the front, not reach a rank: {line}"
            );
        }
        let front_stop = child_stderr
            .iter()
            .find(|line| line.contains("[  STOP  ] World front."))
            .unwrap_or_else(|| panic!("the world front must report its drain: {child_stderr:#?}"));
        assert!(
            front_stop.contains("answered 1 queued join lane"),
            "the world front must take the drain path: {front_stop}"
        );
    }

    /// The child: four production rank fronts with a stub dispatcher that
    /// holds its lanes, one real [`crate::rank_group::RankWorld`], and the
    /// production continuous world front. Every held lane is answered by the
    /// production `fail_queued_jobs` on shutdown.
    #[test]
    #[ignore]
    fn shutdown_stub_world_child() {
        if std::env::var_os(CHILD_ENV).is_none() {
            return;
        }
        test_clock::freeze_process();
        let world = crate::rank_group::install(vec![0, 1, 2, 3], Duration::from_secs(5), false)
            .expect("a four-rank world");
        super::install().expect("the SIGINT handler");

        let held_total = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (done_tx, done_rx) = mpsc::channel::<usize>();
        let mut ports = Vec::new();
        for _rank in 0..4 {
            let listener = TcpListener::bind(("127.0.0.1", 0)).expect("rank listener");
            ports.push(listener.local_addr().expect("rank addr").port());
            let (job_tx, job_rx) = mpsc::sync_channel::<Job>(64);
            let config = FrontConfig {
                world: Some(Arc::clone(&world)),
                lane_witness: Default::default(),
                drain: &crate::serve::drain::GLOBAL,
                limit: Arc::new(crate::accept::Limit::bounded(64).expect("a valid limit")),
                read_timeout: Duration::from_secs(5),
                pending_limit: 64,
                pending: &PENDING,
                malformed_reads: Arc::new(AtomicU64::new(0)),
                wave_delivery: Arc::new(WaveDelivery::default()),
                context_dead: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                graphs_ready: Arc::new(crate::serve::GraphSeedStatus::complete()),
                metrics_snapshot: Arc::new(MetricsSnapshot::default()),
                cors_origins: Vec::new(),
                self_test: None,
                dp_ep_pre_prep: None,
                discovery: None,
            };
            let front = std::thread::spawn(move || {
                crate::serve::front::run_front(listener, job_tx, config, Instant::now())
            });
            let held_total = Arc::clone(&held_total);
            let done_tx = done_tx.clone();
            std::thread::spawn(move || {
                // The production idle wait and drain, not a reimplementation:
                // this is the loop that missed SIGINT while a `Job` sender (a
                // pipelined reader) outlived the front, and the drain that
                // answers every lane held here.
                let delivery = WaveDelivery::default();
                let mut queue: crate::admission::Queue<Job> = crate::admission::Queue::new();
                let mut metrics = Metrics::default();
                let mut saw_pending = false;
                loop {
                    match crate::serve::wait_for_idle_job(
                        &job_rx,
                        &delivery,
                        crate::serve::WAVE_LANE_DEADLINE,
                    ) {
                        crate::serve::IdleWake::Job(job) => {
                            if job.request.is_some() {
                                saw_pending |= job_has_pending_marker(&job);
                                queue.push(Instant::now(), job);
                                if held_total.fetch_add(1, Ordering::SeqCst) + 1 == 4 {
                                    println!("HELD 4");
                                }
                            } else {
                                drop(job);
                            }
                        }
                        crate::serve::IdleWake::Poll => {
                            unreachable!("this wait has no wake predicate")
                        }
                        crate::serve::IdleWake::Shutdown => break,
                        crate::serve::IdleWake::Disconnected => break,
                        crate::serve::IdleWake::Stalled(reason) => {
                            panic!("the rank's idle dispatch wait stalled: {reason}")
                        }
                    }
                }
                // The drain consumes the channel; move its backlog into the
                // queue first so the marker check also covers a lane that
                // reached this rank after the last idle wake.
                for job in job_rx.try_iter() {
                    saw_pending |= job_has_pending_marker(&job);
                    queue.push(Instant::now(), job);
                }
                let answered = crate::serve::drain_shutdown(&mut queue, &job_rx, &mut metrics, &[]);
                println!("RANK-STOP answered={answered} pending={saw_pending}");
                let _ = front.join();
                let _ = done_tx.send(answered);
            });
        }

        // `world_proxy::run` binds the public port itself; take a free one and
        // release it immediately. A collision fails this test, never a boot.
        let probe = TcpListener::bind(("127.0.0.1", 0)).expect("public probe");
        let public_port = probe.local_addr().expect("public addr").port();
        drop(probe);
        let cohort = world_proxy::hold_initial_cohort(public_port, 4);

        println!("READY pid={} port={public_port}", std::process::id());
        std::io::stdout().flush().expect("flush READY");

        let (front_tx, front_rx) = mpsc::channel();
        let front_world = Arc::clone(&world);
        std::thread::spawn(move || {
            let result = world_proxy::run(
                "127.0.0.1",
                public_port,
                &ports,
                front_world,
                8,
                4,
                world_proxy::GatherPolicy {
                    settle: Duration::from_millis(2),
                    mode: SettleMode::Adaptive,
                    quiet_gap: Duration::ZERO,
                    cap: Duration::ZERO,
                },
                crate::continuous::AdmissionMode::Continuous,
                4,
                None,
            );
            let _ = front_tx.send(result.map_err(|error| format!("{error:#}")));
        });

        // Two accepted-but-incomplete connections: one sends nothing, the
        // other stops mid-body. Each pins a detached accept worker with its own
        // sink clone, which is the state that kept the old front out of its
        // drain; both must receive the typed 503 rather than a bare close.
        let silent = connect_retry(public_port);
        let mut stalled = connect_retry(public_port);
        stalled
            .write_all(
                b"POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n\
                  Content-Type: application/json\r\nContent-Length: 100\r\n\r\n{\"model\"",
            )
            .expect("write the stalled head and part of the body");
        stalled.flush().expect("flush the stalled request");
        let accept_deadline = Instant::now() + Duration::from_secs(5);
        while world_proxy::ACCEPTED_CONNECTIONS.load(Ordering::SeqCst) < 2 {
            assert!(
                Instant::now() < accept_deadline,
                "the world front did not accept the incomplete connections"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        println!("INCOMPLETE READY");
        std::io::stdout().flush().expect("flush INCOMPLETE READY");

        // A pipelined connection's reader holds a `Job` sender across a socket
        // read. Model exactly that: a live sender, then the production idle
        // wait, which must observe SIGINT without the channel disconnecting.
        let (idle_tx, idle_rx) = mpsc::channel::<bool>();
        std::thread::spawn(move || {
            let (_keep_sender, keep_rx) = mpsc::sync_channel::<Job>(1);
            let delivery = WaveDelivery::default();
            let observed = matches!(
                crate::serve::wait_for_idle_job(
                    &keep_rx,
                    &delivery,
                    crate::serve::WAVE_LANE_DEADLINE,
                ),
                crate::serve::IdleWake::Shutdown
            );
            let _ = idle_tx.send(observed);
        });

        cohort.wait_for_queued_lanes(5);
        println!("PENDING QUEUED");
        let mut answered = 0usize;
        for rank in 0..4 {
            answered += done_rx
                .recv_timeout(Duration::from_secs(5))
                .unwrap_or_else(|_| panic!("rank {rank} did not exit within 5 s"));
        }
        let front = front_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("the world front exits within 5 s");
        assert!(front.is_ok(), "the world front failed: {front:?}");
        let observed = idle_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("the idle dispatch wait observes SIGINT within 5 s");
        assert!(
            observed,
            "the idle dispatch wait returned without the shutdown wake"
        );
        for (name, mut stream) in [("silent", silent), ("stalled", stalled)] {
            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
            let mut answer = Vec::new();
            stream
                .read_to_end(&mut answer)
                .unwrap_or_else(|error| panic!("{name} connection read: {error}"));
            let answer = String::from_utf8_lossy(&answer);
            assert!(
                answer.starts_with("HTTP/1.1 503"),
                "the {name} connection must be refused, not dropped: {answer}"
            );
            assert!(
                answer.contains(super::CODE),
                "the {name} connection must carry the typed shutdown code: {answer}"
            );
        }
        println!("SIGINT-OK ranks=4 answered={answered}");
        std::io::stdout().flush().expect("flush SIGINT-OK");
    }

    /// Whether a completed job carries the pending-join marker.
    fn job_has_pending_marker(job: &Job) -> bool {
        job.request
            .as_ref()
            .is_some_and(|(_, _, body, _)| String::from_utf8_lossy(body).contains(PENDING_MARKER))
    }

    /// A loopback connect that tolerates the front's bind race.
    fn connect_retry(port: u16) -> TcpStream {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            match TcpStream::connect(("127.0.0.1", port)) {
                Ok(stream) => return stream,
                Err(error) => {
                    assert!(Instant::now() < deadline, "connect to {port}: {error}");
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
        }
    }

    /// One stub client: one chat-completion POST, read to the close. The read
    /// bound is the test's hang detector, not a production timeout.
    fn request(port: u16) -> Result<String, String> {
        request_with(port, REQUEST)
    }

    /// One stub client with an explicit request body, so the pending join can
    /// carry its marker.
    fn request_with(port: u16, body: &str) -> Result<String, String> {
        let mut stream = TcpStream::connect(("127.0.0.1", port)).map_err(|e| e.to_string())?;
        stream
            .set_read_timeout(Some(BOUND + Duration::from_secs(2)))
            .map_err(|e| e.to_string())?;
        let request = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\n\
             Connection: close\r\n\r\n{body}",
            body.len()
        );
        stream
            .write_all(request.as_bytes())
            .map_err(|e| e.to_string())?;
        let mut answer = Vec::new();
        stream.read_to_end(&mut answer).map_err(|e| e.to_string())?;
        Ok(String::from_utf8_lossy(&answer).into_owned())
    }

    /// Read child lines until `needle` appears, keeping every unmatched line in
    /// `pending` so a later wait can still match it. The non-matching lines are
    /// kept in the panic message: a stuck child's last line is the evidence.
    fn wait_line(
        rx: &mpsc::Receiver<String>,
        pending: &mut Vec<String>,
        needle: &str,
        bound: Duration,
    ) -> String {
        if let Some(index) = pending.iter().position(|line| line.contains(needle)) {
            return pending.remove(index);
        }
        let deadline = Instant::now() + bound;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match rx.recv_timeout(left) {
                Ok(line) => {
                    if line.contains(needle) {
                        return line;
                    }
                    pending.push(line);
                }
                Err(_) => panic!(
                    "the stub world did not print {needle:?} within {bound:?}; \
                     lines: {pending:#?}"
                ),
            }
        }
    }

    /// `key=value` from a child line.
    fn field<'a>(line: &'a str, key: &str) -> &'a str {
        line.split_whitespace()
            .find_map(|word| word.strip_prefix(key))
            .unwrap_or_else(|| panic!("{key} in {line:?}"))
    }

    /// Owns the child so a failed assertion kills it instead of leaving a
    /// four-rank process behind.
    struct StubWorldChild {
        child: Option<Child>,
        stdout: Option<std::process::ChildStdout>,
        stderr: Option<std::process::ChildStderr>,
        reaped: bool,
    }

    impl StubWorldChild {
        fn new(mut child: Child) -> Self {
            let stdout = child.stdout.take();
            let stderr = child.stderr.take();
            Self {
                child: Some(child),
                stdout,
                stderr,
                reaped: false,
            }
        }

        fn signal_int(&self) {
            self.signal(libc::SIGINT);
        }

        fn signal(&self, signal: libc::c_int) {
            let pid = self.child.as_ref().expect("a live child").id();
            // SAFETY: `kill(2)` with a signal number on a live PID owned by
            // this test; no memory is read or written by the caller.
            let rc = unsafe { libc::kill(pid as i32, signal) };
            assert_eq!(rc, 0, "kill({signal}): {}", std::io::Error::last_os_error());
        }

        fn wait(&mut self, bound: Duration) -> Option<std::process::ExitStatus> {
            let deadline = Instant::now() + bound;
            loop {
                let child = self.child.as_mut()?;
                if let Some(status) = child.try_wait().expect("try_wait") {
                    self.reaped = true;
                    return Some(status);
                }
                if Instant::now() >= deadline {
                    return None;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }

    impl Drop for StubWorldChild {
        fn drop(&mut self) {
            if self.reaped {
                return;
            }
            if let Some(mut child) = self.child.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }

    const DRAIN_CHILD_ENV: &str = "EMBER_SIGTERM_DRAIN_CHILD";
    const DRAIN_CHILD_TEST: &str = "sigterm_drain_child";
    /// The child's `--drain-timeout`: long enough to observe the draining
    /// state, short enough for CI.
    const DRAIN_SECS: u64 = 3;
    /// A lane the child finishes once the drain has started.
    const FINISH_MARKER: &str = "drain-finishes";
    /// A lane the child holds until the stop, then ends with the error frame.
    const STALL_MARKER: &str = "drain-stalls";

    /// One streamed chat request carrying `marker`.
    fn stream_request(marker: &str) -> String {
        let body = format!(
            "{{\"model\":\"stub\",\"stream\":true,\"messages\":[{{\"role\":\"user\",\
             \"content\":\"{marker}\"}}]}}"
        );
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\n\
             Connection: close\r\n\r\n{body}",
            body.len()
        )
    }

    /// Read until `needle` has arrived; returns everything read so far.
    fn read_until(stream: &mut TcpStream, needle: &str) -> String {
        let mut seen = Vec::new();
        let mut chunk = [0u8; 4096];
        while !String::from_utf8_lossy(&seen).contains(needle) {
            let n = stream.read(&mut chunk).expect("read the stream");
            assert!(
                n > 0,
                "closed before {needle:?}: {}",
                String::from_utf8_lossy(&seen)
            );
            seen.extend_from_slice(&chunk[..n]);
        }
        String::from_utf8_lossy(&seen).into_owned()
    }

    /// One request on its own connection, read to the close.
    fn exchange(port: u16, request: &str) -> String {
        let mut stream = connect_retry(port);
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("read bound");
        stream
            .write_all(request.as_bytes())
            .expect("write the request");
        let mut answer = Vec::new();
        stream.read_to_end(&mut answer).expect("read the answer");
        String::from_utf8_lossy(&answer).into_owned()
    }

    /// The JSON body of a framed answer.
    fn json_body(answer: &str) -> serde_json::Value {
        let (_, body) = answer.split_once("\r\n\r\n").expect("a head block");
        serde_json::from_str(body).unwrap_or_else(|error| panic!("{error}: {answer}"))
    }

    /// The SIGTERM drain (david/ember#998), end to end in a child process that
    /// inherited SIGTERM ignored. The child runs the production poll front,
    /// the production signal handler and drain monitor, and the production
    /// idle dispatch wait with a stub dispatcher that streams two lanes. After
    /// one real SIGTERM:
    ///
    /// - `/health` is `503` `"state":"draining"` with `Retry-After`;
    /// - a new request is `503 server_draining` with `Retry-After`;
    /// - the lane that can finish completes with `[DONE]`;
    /// - the lane that cannot finish ends, at the drain deadline, with the
    ///   typed terminal SSE error frame, not a silent close;
    /// - a silent connection and a mid-body stall each get the typed `503`;
    /// - the process exits 0 within the deadline plus [`BOUND`].
    #[test]
    fn sigterm_drains_a_public_front_then_stops_within_the_bound() {
        let exe = std::env::current_exe().expect("the test binary path");
        let mut command = Command::new(exe);
        command
            .args(["--ignored", DRAIN_CHILD_TEST, "--nocapture"])
            .env(DRAIN_CHILD_ENV, "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        // SAFETY: `pre_exec` runs in the forked child before exec. The only
        // operation is `signal(2)`, which is async-signal-safe and does not
        // allocate; the child starts with SIGTERM ignored, the disposition the
        // production handler must replace.
        unsafe {
            use std::os::unix::process::CommandExt;
            command.pre_exec(|| {
                libc::signal(libc::SIGTERM, libc::SIG_IGN);
                Ok(())
            });
        }
        let mut child = StubWorldChild::new(command.spawn().expect("spawn the drain child"));
        let stdout = child.stdout.take().expect("child stdout");
        let stderr = child.stderr.take().expect("child stderr");
        let lines_rx = child_lines(stdout);
        let err_rx = child_lines(stderr);
        let mut seen = Vec::new();
        let ready = wait_line(
            &lines_rx,
            &mut seen,
            "DRAIN-READY ",
            Duration::from_secs(20),
        );
        let port: u16 = field(&ready, "port=").parse().expect("the front port");

        // Two streams in flight, each past its first frame.
        let mut finishes = connect_retry(port);
        let mut stalls = connect_retry(port);
        for stream in [&mut finishes, &mut stalls] {
            stream
                .set_read_timeout(Some(Duration::from_secs(DRAIN_SECS) + BOUND))
                .expect("read bound");
        }
        finishes
            .write_all(stream_request(FINISH_MARKER).as_bytes())
            .expect("the finishing lane");
        stalls
            .write_all(stream_request(STALL_MARKER).as_bytes())
            .expect("the stalled lane");
        let mut finished = read_until(&mut finishes, "\"frame\":1");
        let mut stalled_lane = read_until(&mut stalls, "\"frame\":1");
        // One silent connection and one that stops mid-body.
        let mut silent = connect_retry(port);
        let mut mid_body = connect_retry(port);
        mid_body
            .write_all(
                b"POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n\
                  Content-Type: application/json\r\nContent-Length: 100\r\n\r\n{\"model\"",
            )
            .expect("the stalled head and part of its body");

        let health = exchange(port, "GET /health HTTP/1.1\r\nHost: test\r\n\r\n");
        assert!(health.starts_with("HTTP/1.1 200 OK"), "{health}");
        let body = json_body(&health);
        assert_eq!(body["state"], "serving", "{health}");
        assert_eq!(body["active_requests"], 2, "{health}");

        child.signal(libc::SIGTERM);
        wait_line(
            &lines_rx,
            &mut seen,
            "ARMED Drain ",
            Duration::from_secs(20),
        );
        let health = exchange(port, "GET /health HTTP/1.1\r\nHost: test\r\n\r\n");
        assert!(health.starts_with("HTTP/1.1 503"), "{health}");
        assert!(health.contains("\r\nRetry-After: "), "{health}");
        let body = json_body(&health);
        assert_eq!(body["state"], "draining", "{health}");
        assert_eq!(body["status"], "ok", "the old fields stay: {health}");
        assert_eq!(body["retry_after_s"], DRAIN_SECS);

        let refused = exchange(port, &stream_request("too-late"));
        assert!(refused.starts_with("HTTP/1.1 503"), "{refused}");
        assert!(refused.contains("\r\nRetry-After: "), "{refused}");
        assert_eq!(
            json_body(&refused)["error"]["code"],
            crate::serve::drain::CODE
        );

        finishes
            .read_to_string(&mut finished)
            .expect("the finishing lane reads to its close");
        assert!(
            finished.contains("\"frame\":2") && finished.trim_end().ends_with("data: [DONE]"),
            "the admitted stream must finish during the drain: {finished}"
        );
        wait_line(
            &lines_rx,
            &mut seen,
            "FINISH RELEASED",
            Duration::from_secs(20),
        );
        advance_clock(&mut child, Duration::from_secs(DRAIN_SECS));
        stalls
            .read_to_string(&mut stalled_lane)
            .expect("the stalled lane reads to its close");
        let tail = stalled_lane
            .rsplit("\n\n")
            .find(|frame| !frame.is_empty())
            .unwrap_or("");
        assert!(
            tail.starts_with("data: {\"error\"") && tail.contains(CODE),
            "a stream that cannot finish ends with the typed error frame: {stalled_lane}"
        );
        for (name, stream) in [("silent", &mut silent), ("mid-body", &mut mid_body)] {
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .expect("read bound");
            let mut answer = String::new();
            stream
                .read_to_string(&mut answer)
                .unwrap_or_else(|error| panic!("{name} connection: {error}"));
            assert!(
                answer.starts_with("HTTP/1.1 503") && answer.contains(CODE),
                "the {name} connection gets the typed stop, not a bare close: {answer:?}"
            );
        }

        let status = child
            .wait(Duration::from_secs(DRAIN_SECS) + BOUND)
            .unwrap_or_else(|| {
                seen.extend(lines_rx.try_iter());
                let errors: Vec<_> = err_rx.try_iter().collect();
                panic!("the drain child did not exit: {seen:#?}\n{errors:#?}")
            });
        seen.extend(lines_rx);
        let child_stderr: Vec<String> = err_rx.into_iter().collect();
        assert!(
            status.success(),
            "a drained SIGTERM stops cleanly: {status:?}\n{seen:#?}\n{child_stderr:#?}"
        );
        assert!(
            child_stderr.iter().any(|line| line.contains(&format!(
                "deadline {DRAIN_SECS} s passed with 1 request(s) in flight"
            ))),
            "the configured drain deadline must end the held lane: {child_stderr:#?}"
        );
        assert!(
            seen.iter().any(|line| line.contains("DRAIN-OK")),
            "the child reports its dispatch loop and front returned: {seen:#?}"
        );
        assert!(
            child_stderr
                .iter()
                .any(|line| line.contains("[  STOP  ] Drain.  SIGTERM")),
            "the drain logs its start: {child_stderr:#?}"
        );
    }

    /// The child behind [`sigterm_drains_a_public_front_then_stops_within_the_bound`].
    #[test]
    #[ignore]
    fn sigterm_drain_child() {
        use crate::serve::drain::GLOBAL;
        if std::env::var_os(DRAIN_CHILD_ENV).is_none() {
            return;
        }
        clock_controlled_child();
        // `main` configures the drain before `serve` installs the handlers.
        GLOBAL.configure(Duration::from_secs(DRAIN_SECS));
        super::install().expect("the signal handlers");
        let gauge = Arc::new(AtomicU64::new(0));
        GLOBAL.register_gauge(Arc::clone(&gauge));

        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("the public listener");
        let port = listener.local_addr().expect("addr").port();
        let (job_tx, job_rx) = mpsc::sync_channel::<Job>(16);
        let config = FrontConfig {
            world: None,
            lane_witness: Default::default(),
            drain: &GLOBAL,
            limit: Arc::new(crate::accept::Limit::bounded(64).expect("a valid limit")),
            read_timeout: Duration::from_secs(30),
            pending_limit: 16,
            pending: &crate::serve::admission::PENDING_JOBS,
            malformed_reads: Arc::new(AtomicU64::new(0)),
            wave_delivery: Arc::new(WaveDelivery::default()),
            context_dead: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            graphs_ready: Arc::new(crate::serve::GraphSeedStatus::complete()),
            metrics_snapshot: Arc::new(MetricsSnapshot::default()),
            cors_origins: Vec::new(),
            self_test: None,
            dp_ep_pre_prep: None,
            discovery: None,
        };
        let front = std::thread::spawn(move || {
            crate::serve::front::run_front(listener, job_tx, config, Instant::now())
        });
        let dispatch = std::thread::spawn(move || {
            let delivery = WaveDelivery::default();
            let mut queue: crate::admission::Queue<Job> = crate::admission::Queue::new();
            let mut metrics = Metrics::default();
            let mut lanes = Vec::new();
            loop {
                match crate::serve::wait_for_idle_job(
                    &job_rx,
                    &delivery,
                    crate::serve::WAVE_LANE_DEADLINE,
                ) {
                    crate::serve::IdleWake::Job(mut job) => {
                        let Some((_, _, body, _)) = job.request.take() else {
                            continue;
                        };
                        // Launched: the pending slot returns, the request
                        // gauge counts the lane until it is answered.
                        drop(job.permit.take());
                        gauge.fetch_add(1, Ordering::SeqCst);
                        let gauge = Arc::clone(&gauge);
                        let finishes = String::from_utf8_lossy(&body).contains(FINISH_MARKER);
                        lanes.push(std::thread::spawn(move || {
                            stream_lane(job.stream, finishes);
                            gauge.fetch_sub(1, Ordering::SeqCst);
                            if finishes {
                                println!("FINISH RELEASED");
                            }
                        }));
                    }
                    crate::serve::IdleWake::Poll => {
                        unreachable!("this wait has no wake predicate")
                    }
                    crate::serve::IdleWake::Shutdown | crate::serve::IdleWake::Disconnected => {
                        break
                    }
                    crate::serve::IdleWake::Stalled(reason) => {
                        panic!("the idle dispatch wait stalled: {reason}")
                    }
                }
            }
            crate::serve::drain_shutdown(&mut queue, &job_rx, &mut metrics, &[]);
            for lane in lanes {
                lane.join().expect("a lane thread");
            }
        });
        println!("DRAIN-READY port={port}");
        std::io::stdout().flush().expect("flush DRAIN-READY");

        dispatch.join().expect("the dispatch loop returns");
        front
            .join()
            .expect("the front thread")
            .expect("the front returns cleanly");
        assert!(super::requested(), "only the stop ends the dispatch loop");
        println!("DRAIN-OK");
        std::io::stdout().flush().expect("flush DRAIN-OK");
    }

    /// One stub stream: the first frame now; then either the rest once the
    /// drain has started (`finishes`), or nothing until the stop, which the
    /// production terminal writer ends with its typed error frame.
    fn stream_lane(stream: TcpStream, finishes: bool) {
        let mut conn = crate::serve::NetConn::new(stream);
        conn.begin_sse().expect("the SSE head");
        let _ = conn.write_all(b"data: {\"frame\":1}\n\n");
        let _ = conn.flush();
        if finishes {
            while !crate::serve::drain::GLOBAL.draining() {
                std::thread::sleep(Duration::from_millis(5));
            }
            let _ = conn.write_all(b"data: {\"frame\":2}\n\ndata: [DONE]\n\n");
            let _ = conn.flush();
            return;
        }
        while !super::requested() {
            std::thread::sleep(Duration::from_millis(5));
        }
        crate::serve::write_started_stream_failure(
            &mut conn,
            crate::protocols::WireProtocol::Chat,
            &super::error(),
            false,
        );
    }
}
