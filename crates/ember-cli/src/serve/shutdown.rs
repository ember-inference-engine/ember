//! SIGINT: one bounded, typed drain for every rank and the world front.
//!
//! The earlier replay's teardown needed SIGTERM: `kill -INT` left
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
//! with one typed `503 server_shutdown` instead of a dropped socket. A watchdog
//! forces exit at [`BOUND`] if a device launch does not return in time.
//!
//! Two waits on the path are not channels and cannot be woken by a flag alone:
//! an idle rank dispatch loop, and the world front's blocking receive while a
//! detached accept worker still holds the sink. The dispatch loop polls
//! [`requested`] on every idle timeout; the world front polls its receive and
//! unblocks and joins its accept workers before its drain, so an
//! accepted-but-incomplete connection is answered typed instead of pinning the
//! process to the watchdog. A front handoff takes [`handoff_gate`] across its
//! final check and send, so [`request`] orders the last job before a rank's
//! drain snapshot.
//!
//! SIGTERM is deliberately not handled: it stays the immediate hard path.

use std::io::{ErrorKind, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

/// How long a SIGINT drain may take before the watchdog exits the process.
///
/// The longest legal step is a 32-lane decode (tens of ms); a boot read or a
/// first-use graph instantiation is the slow tail. Ten seconds is above both and
/// is the bound the receipt promises. A drain that needs longer is stuck, not
/// busy.
pub(crate) const BOUND: Duration = Duration::from_secs(10);

/// The one client-facing text for a shutdown. It names the signal and the
/// remedy so a client does not read the refusal as a capacity or model error.
pub(crate) const MESSAGE: &str =
    "the server received SIGINT and is shutting down; retry the request";

/// The stable machine code for [`MESSAGE`].
pub(crate) const CODE: &str = "server_shutdown";

/// `128 + SIGINT`, the shell's convention for an interrupt. The clean drain
/// returns 0; this code is the watchdog's forced exit.
pub(crate) const EXIT_CODE: i32 = 130;

static REQUESTED: AtomicBool = AtomicBool::new(false);
/// Set after the monitor's `[ STOP ] Signal.` line is on stderr.
///
/// [`exit_clean`] waits for it for a bounded moment before `_exit`, so a stop
/// that drains in a few milliseconds still leaves the whole stop in the log.
/// A blocked stderr writer cannot hold the process: the wait is capped.
static SIGNAL_LOGGED: AtomicBool = AtomicBool::new(false);
/// Set before a profiler-safe stop enters the process's normal exit.
///
/// The drain watchdog below must not preempt a flush that can legitimately run
/// for [`ember_cuda::PROFILER_SAFE_DEFAULT_FLUSH`]: once this is set, the
/// flush's own thread owns the bound and forces `_exit(0)` at it. It stays
/// unset on the default path, so the watchdog's ten-second drain bound is
/// unchanged there.
static FLUSHING: AtomicBool = AtomicBool::new(false);
/// The instant the first SIGINT was recorded, which the watchdog's bound is
/// measured from. [`arm`] sets it before waking the watchdog, so a park can
/// size its remaining time.
static REQUEST_AT: LazyLock<Mutex<Option<Instant>>> = LazyLock::new(|| Mutex::new(None));
static INSTALLED: AtomicBool = AtomicBool::new(false);
/// The pipe's write end. Written from the signal handler and from nowhere else.
static PIPE_WRITE: AtomicI32 = AtomicI32::new(-1);
/// Keeps the write end open for the process's lifetime; the handler must never
/// race a close.
static PIPE_WRITE_OWNED: OnceLock<OwnedFd> = OnceLock::new();
/// The watchdog's wake-up. `request` sets the flag and notifies.
static WAKE: LazyLock<(Mutex<bool>, Condvar)> =
    LazyLock::new(|| (Mutex::new(false), Condvar::new()));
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

/// Install the SIGINT handler, the pipe monitor and the exit watchdog.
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
    INSTALLED.store(true, Ordering::Release);

    std::thread::Builder::new()
        .name("sigint-monitor".into())
        .spawn(move || monitor(read))
        .map_err(|error| anyhow::anyhow!("spawning the SIGINT monitor: {error}"))?;
    std::thread::Builder::new()
        .name("sigint-watchdog".into())
        .spawn(watchdog)
        .map_err(|error| anyhow::anyhow!("spawning the SIGINT watchdog: {error}"))?;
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

/// The handler: one async-signal-safe write, then return. Recording, logging,
/// world abort and client answers happen on [`monitor`]'s thread.
extern "C" fn on_sigint(_signal: libc::c_int) {
    let fd = PIPE_WRITE.load(Ordering::Relaxed);
    if fd < 0 {
        return;
    }
    let byte = [1u8];
    // SAFETY: `write(2)` is async-signal-safe. `byte` outlives the call, the
    // buffer length is the real array length, and `fd` is the pipe's write end,
    // which stays open because `PIPE_WRITE_OWNED` holds it for the process's
    // lifetime. A full pipe returns `EAGAIN` (the end is nonblocking) and the
    // dropped byte is harmless: one byte is enough to wake the monitor.
    unsafe {
        libc::write(fd, byte.as_ptr().cast(), 1);
    }
}

/// Wake once per signal; the first byte is the shutdown.
fn monitor(read: OwnedFd) {
    let mut file = std::fs::File::from(read);
    let mut byte = [0u8; 1];
    loop {
        match file.read(&mut byte) {
            Ok(0) => return,
            Ok(_) => {
                request("SIGINT");
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(_) => return,
        }
    }
}

/// The instant the SIGINT watchdog forces the process out, or `None` before a
/// request. A stop-path step with its own work (the warm-restart park) uses
/// this to stop before the bound instead of being killed by it.
pub(crate) fn deadline() -> Option<Instant> {
    REQUEST_AT
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .and_then(|at| at.checked_add(BOUND))
}

/// Arm the bound before the first operation that can block. A stalled
/// stderr write or a contended world lock must not move the 10 s deadline.
fn arm() {
    {
        let mut at = REQUEST_AT.lock().unwrap_or_else(PoisonError::into_inner);
        if at.is_none() {
            *at = Some(Instant::now());
        }
    }
    let (lock, wake) = &*WAKE;
    *lock.lock().unwrap_or_else(PoisonError::into_inner) = true;
    wake.notify_all();
}

/// Whether the bound has been armed. `arm` is the only writer of `REQUEST_AT`
/// and never clears it, so this reports "a SIGINT began" without racing the
/// flag publish that follows the arm.
fn armed() -> bool {
    REQUEST_AT
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .is_some()
}

/// Force the bounded exit the receipt promises.
///
/// The watchdog waits for the bound to be armed, then gives the drain
/// [`BOUND`]. Arming precedes the `REQUESTED` publish, so the watchdog must key
/// on the armed state: a stalled hand-off gate can otherwise delay the flag
/// past the sleep and let the forced exit be skipped. `_exit` runs no
/// destructors and takes no lock, so a rank stuck inside an unavailable device
/// launch cannot hold the process past the bound. The graceful path normally
/// returns from `serve` and exits 0 long before this.
///
/// A profiler-safe flush is the one exception: [`FLUSHING`] hands the bound to
/// [`flush_exit`], whose thread waits the switch's full flush bound and then
/// forces `_exit(0)`. Without that handoff this watchdog would cut the flush at
/// the ten-second *drain* bound, which is the failure
/// measured.
fn watchdog() {
    let (lock, wake) = &*WAKE;
    {
        let mut fired = lock.lock().unwrap_or_else(PoisonError::into_inner);
        while !*fired {
            fired = wake.wait(fired).unwrap_or_else(PoisonError::into_inner);
        }
    }
    std::thread::sleep(BOUND);
    if FLUSHING.load(Ordering::Acquire) {
        return;
    }
    if armed() {
        // The last line cannot take the process-wide log lock: another thread
        // may hold it in a blocked stderr write (a full pipe, a stopped
        // reader), which would delay the bound this line reports. Format into
        // a stack buffer and write it with `write(2)`.
        let mut line = [0u8; 128];
        let capacity = line.len();
        let mut cursor = &mut line[..];
        let _ = writeln!(
            cursor,
            "[  FAIL  ] Shutdown.  SIGINT drain exceeded {} s; forcing exit {EXIT_CODE}",
            BOUND.as_secs()
        );
        let written = capacity - cursor.len();
        // SAFETY: `line` is a live stack buffer and `written` is at most its
        // length; fd 2 is the process's stderr, which `_exit` does not need to
        // flush. `write(2)` allocates nothing and takes no userspace lock.
        unsafe {
            libc::write(libc::STDERR_FILENO, line.as_ptr().cast(), written);
        }
        // SAFETY: `_exit` is async-signal-safe, closes the process's fds and
        // runs no atexit handlers or destructors; the line above is already
        // on stderr through a raw write.
        unsafe { libc::_exit(EXIT_CODE) };
    }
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
/// [`flush_exit`] marks [`FLUSHING`] before entering the normal exit, and the
/// drain watchdog checks it after its ten-second sleep. A flush is started only
/// when at least this much of [`BOUND`] is left, so the marker is set well
/// before that check; a stop with less than this left takes the immediate exit
/// instead of racing the watchdog.
const FLUSH_MARGIN: Duration = Duration::from_millis(250);

/// The exit a completed stop takes.
///
/// The normal exit is entered only when the profiler switch gives a flush bound
/// *and* the drain finished inside [`BOUND`]: an overrun stop is already late
/// and its watchdog is due, so it keeps the immediate exit.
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
/// `[ STOP ]` lines are on stderr (each line is written and flushed by
/// `ember_core::log`). The monitor's `[ STOP ] Signal.` line is written by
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
/// through `exit(0)` so the profiler's atexit flush runs, bounded by the
/// switch's flush bound and still running no Rust destructor. The bound is the
/// switch's value (default [`ember_cuda::PROFILER_SAFE_DEFAULT_FLUSH`]); a
/// forced `_exit(0)` happens only after it. Unset, the stop writes the same
/// line and takes the same `_exit(0)`, byte for byte.
///
/// This is deliberate only after [`requested`]; every other path returns
/// normally so a failure keeps its exit code and its cleanup. A failure that
/// coincides with a requested stop keeps the stop's exit 0, exactly as the
/// pre-existing `main` path did.
pub(crate) fn exit_clean() -> ! {
    let signal_logged = Instant::now() + Duration::from_millis(250);
    while !SIGNAL_LOGGED.load(Ordering::Acquire) && Instant::now() < signal_logged {
        std::thread::yield_now();
    }
    let elapsed_ms = REQUEST_AT
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .map(|at| at.elapsed().as_millis());
    // The drain completed inside the stop bound: the shutdown watchdog's ten
    // seconds have not expired, and the margin leaves it time to mark
    // [`FLUSHING`] before the watchdog checks. The normal exit can then use the
    // switch's full flush bound without the watchdog cutting it.
    let flush_bound = ember_cuda::profiler_safe_flush_bound();
    let drain_complete = deadline().is_none_or(|bound| Instant::now() + FLUSH_MARGIN < bound);
    let path = exit_path(flush_bound, drain_complete);
    // The last line of a stop, and the only one that can time the split the
    // receipt needs: everything above this point is Ember's stop path (inside
    // the bound), everything after it is the kernel's process teardown, which
    // no user-space bound can see. A GPU ticket reports `wait` minus this
    // number as the teardown, so a stop that still looks slow is attributed to
    // the driver rather than to a drain that already finished. On the
    // profiler path the teardown is the bounded flush, and the line names the
    // configured bound so the flush is not read as device teardown.
    //
    // Raw `write(2)`: a blocked stderr writer must not delay the clean exit,
    // and the line is already ordered after the monitor's `[ STOP ] Signal.`
    // by the wait above.
    let mut line = [0u8; 192];
    let capacity = line.len();
    let mut cursor = &mut line[..];
    let _ = match (path, elapsed_ms) {
        (ExitPath::Flush, Some(elapsed_ms)) => writeln!(
            cursor,
            "[  STOP  ] Exit.  drained stop; profiler-safe exit(0) at +{elapsed_ms} ms since \
             SIGINT, flush bound {} s",
            flush_bound.expect("the flush path has a bound").as_secs()
        ),
        (ExitPath::Flush, None) => writeln!(
            cursor,
            "[  STOP  ] Exit.  clean stop; profiler-safe exit(0) with no SIGINT recorded, \
             flush bound {} s",
            flush_bound.expect("the flush path has a bound").as_secs()
        ),
        (ExitPath::Immediate, Some(elapsed_ms)) => writeln!(
            cursor,
            "[  STOP  ] Exit.  drained stop; _exit(0) at +{elapsed_ms} ms since SIGINT"
        ),
        (ExitPath::Immediate, None) => writeln!(
            cursor,
            "[  STOP  ] Exit.  clean stop; _exit(0) with no SIGINT recorded"
        ),
    };
    let written = capacity - cursor.len();
    // SAFETY: `line` is a live stack buffer and `written` is at most its
    // length; fd 2 is the process's stderr, which `_exit` does not need to
    // flush. `write(2)` allocates nothing and takes no userspace lock.
    unsafe {
        libc::write(libc::STDERR_FILENO, line.as_ptr().cast(), written);
    }
    match path {
        // SAFETY: `_exit` is async-signal-safe, takes no userspace lock, runs
        // no destructor or atexit handler, and `0` is the successful stop's
        // code.
        ExitPath::Immediate => unsafe { libc::_exit(0) },
        ExitPath::Flush => {
            // Mark the handoff only after the stop's line is out: a blocked
            // stderr writer must still reach the drain watchdog, while the
            // flush itself then owns its full bound. The margin above keeps
            // this store well before that watchdog checks.
            FLUSHING.store(true, Ordering::Release);
            flush_exit(flush_bound.expect("the flush path has a bound"))
        }
    }
}

/// Leave through the process's normal exit, bounded by the switch's flush
/// bound.
///
/// `exit` runs the atexit handlers and the DSO finalizers — where nsys and
/// CUPTI flush the activity buffers that `_exit` drops — and no Rust
/// destructor, so the stop's deliberate leaks stay leaked and no
/// `cuCtxDestroy_v2` runs. The NVIDIA driver's own exit teardown and the stdio
/// locks have no timeout, so a thread sleeps the full `bound`, writes a
/// `[ STOP ] Profiler flush. waiting, N s` line every five seconds, and only
/// then forces `_exit(0)`. [`FLUSHING`] has already told the drain watchdog to
/// leave that bound to this thread.
fn flush_exit(bound: Duration) -> ! {
    let spawned = std::thread::Builder::new()
        .name("profiler-flush".into())
        .spawn(move || {
            let mut waited = Duration::ZERO;
            while waited < bound {
                let step = (bound - waited).min(Duration::from_secs(5));
                std::thread::sleep(step);
                waited += step;
                if waited < bound {
                    // Written with `write(2)`: the log lock may be held by a
                    // blocked stderr writer, and the flush's progress must not
                    // wait for it. The line is ordered by this thread, not by
                    // `ember_core::log`.
                    let mut line = [0u8; 96];
                    let capacity = line.len();
                    let mut cursor = &mut line[..];
                    let _ = writeln!(
                        cursor,
                        "[  STOP  ] Profiler flush.  waiting, {} s",
                        waited.as_secs()
                    );
                    let written = capacity - cursor.len();
                    // SAFETY: `line` is a live stack buffer and `written` is at
                    // most its length; fd 2 is the process's stderr, which
                    // `_exit` does not need to flush. `write(2)` allocates
                    // nothing and takes no userspace lock.
                    unsafe {
                        libc::write(libc::STDERR_FILENO, line.as_ptr().cast(), written);
                    }
                }
            }
            let forcing = b"[  FAIL  ] Shutdown.  profiler exit did not return within its flush \
bound; forcing exit 0\n";
            // SAFETY: `forcing` is a live static byte string; fd 2 is the
            // process's stderr, which `_exit` does not need to flush.
            unsafe {
                libc::write(libc::STDERR_FILENO, forcing.as_ptr().cast(), forcing.len());
            }
            // SAFETY: `_exit` is async-signal-safe and runs no destructor.
            unsafe { libc::_exit(0) }
        });
    if spawned.is_err() {
        // No thread means no bound: take the immediate exit rather than enter
        // a normal exit nothing can interrupt. The stop's line is already out.
        // SAFETY: as in `exit_clean`'s immediate arm.
        unsafe { libc::_exit(0) }
    }
    // SAFETY: `exit` is the normal process exit; it runs no Rust destructor, so
    // the stop's leaked device owners are not freed.
    std::process::exit(0)
}

/// Record the one shutdown and wake every waiter.
///
/// Returns `true` for the first request. Every later SIGINT is a no-op: the
/// drain bound is measured from the first signal, so a repeated Ctrl-C cannot
/// extend it — and cannot hurry it either; SIGTERM is the immediate path.
pub(crate) fn request(origin: &str) -> bool {
    // Arm the bound before the flag becomes visible. A step that sees
    // `requested()` (the warm-restart park, `serve.rs`) then also sees a
    // `deadline()`; arming after the swap left a window where the park ran with
    // no cutoff at all. A stalled stderr write or a contended world lock must
    // not move the 10 s deadline either, so this also precedes the hand-off
    // gate.
    arm();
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
    // Log last: the abort, the watchdog and every client answer are already
    // armed, so a blocked stderr write cannot delay the drain.
    serve_err!(
        "[  STOP  ] Signal.  {origin} received; draining in-flight lanes and queued joins \
         (hard exit in {} s; a second SIGINT does not hurry it — SIGTERM does)",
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
    use std::sync::{mpsc, Arc, Barrier};
    use std::time::{Duration, Instant};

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
    /// instead of waiting 300 s or being cut by the ten-second drain watchdog.
    #[test]
    fn a_profiler_flush_is_forced_only_after_its_bound() {
        let exe = std::env::current_exe().expect("the test binary path");
        let started = Instant::now();
        let output = Command::new(exe)
            .args([
                "--ignored",
                FLUSH_CHILD_TEST,
                "--nocapture",
                "--",
                FLUSH_CHILD_MARKER,
            ])
            .env("EMBER_PROFILER_SAFE", FLUSH_CHILD_BOUND_SECS.to_string())
            .output()
            .expect("run the profiler-flush child");
        let elapsed = started.elapsed();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "child status: {}\n{stderr}",
            output.status
        );
        assert!(
            elapsed >= Duration::from_secs(FLUSH_CHILD_BOUND_SECS),
            "the flush was cut before its bound: {elapsed:?}\n{stderr}"
        );
        assert!(
            elapsed < Duration::from_secs(30),
            "the flush did not take the configured bound: {elapsed:?}\n{stderr}"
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
    /// only [`flush_exit`]'s own thread can end the process at its bound.
    #[test]
    #[ignore]
    fn profiler_flush_child() {
        if !std::env::args().any(|arg| arg == FLUSH_CHILD_MARKER) {
            return;
        }
        /// The shape of CUPTI's flush: `std::process::exit(0)` enters it and it
        /// does not return before the flush bound.
        extern "C" fn slow_atexit() {
            std::thread::sleep(Duration::from_secs(10));
        }
        // SAFETY: `atexit` only stores the `'static` function pointer; the
        // handler runs during a normal exit on this thread.
        let rc = unsafe { libc::atexit(slow_atexit) };
        assert_eq!(rc, 0, "registering the slow atexit handler");
        super::exit_clean();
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
        let (lines_tx, lines_rx) = mpsc::channel::<String>();
        std::thread::spawn(move || {
            for line in std::io::BufReader::new(stdout)
                .lines()
                .map_while(Result::ok)
            {
                if lines_tx.send(line).is_err() {
                    return;
                }
            }
        });
        let (err_tx, err_rx) = mpsc::channel::<String>();
        std::thread::spawn(move || {
            for line in std::io::BufReader::new(stderr)
                .lines()
                .map_while(Result::ok)
            {
                if err_tx.send(line).is_err() {
                    return;
                }
            }
        });

        // Lines are kept, not discarded: INFLIGHT 4 and HELD 4 are printed by
        // independent threads, so either can arrive first, and a wait for the
        // later one must still see the earlier line.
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

        // Four lanes in one cohort, released together. The front's join gather
        // is a batching window, so the barrier models a deployment burst.
        let barrier = Arc::new(Barrier::new(5));
        let mut clients = Vec::new();
        for _ in 0..4 {
            let barrier = Arc::clone(&barrier);
            clients.push(std::thread::spawn(move || {
                barrier.wait();
                request(port)
            }));
        }
        barrier.wait();
        wait_line(&lines_rx, &mut seen, "HELD 4", Duration::from_secs(15));

        // A join that arrives while the first cohort is in flight stays queued
        // at the front: the continuous collector is serialised on the initial
        // cohort, which this stub never starts, so the lane cannot reach a
        // rank. The marker proves that from each rank's own drain.
        let pending = std::thread::spawn(move || request_with(port, PENDING_REQUEST));
        std::thread::sleep(Duration::from_millis(150));

        let started = Instant::now();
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

        let status = child.wait(Duration::from_secs(BOUND.as_secs() + 1));
        let elapsed = started.elapsed();
        let status = status.expect("the rank process exits within the bound");
        // Both streams are complete once the process is reaped. Include them in
        // the failure: the child's panic is the evidence, not the exit code.
        std::thread::sleep(Duration::from_millis(50));
        let mut child_stdout = std::mem::take(&mut seen);
        child_stdout.extend(lines_rx.try_iter());
        let child_stderr: Vec<String> = err_rx.try_iter().collect();
        assert!(
            status.success(),
            "a drained SIGINT stops cleanly, not through the watchdog: {status:?}\n\
             child stdout: {child_stdout:#?}\nchild stderr: {child_stderr:#?}"
        );
        assert!(
            elapsed <= BOUND + Duration::from_secs(1),
            "SIGINT must stop within the bound: {elapsed:?}"
        );
        // The child only prints this after all four rank threads and the world
        // front returned; a forced watchdog exit prints nothing.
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
            front_stop.contains("queued join lane"),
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
        let world = crate::rank_group::install(vec![0, 1, 2, 3], Duration::from_secs(5))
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
                lane_witness: Default::default(),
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

        while !super::requested() {
            std::thread::sleep(Duration::from_millis(5));
        }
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
            let pid = self.child.as_ref().expect("a live child").id();
            // SAFETY: `kill(2)` with SIGINT on a live PID owned by this test;
            // no memory is read or written by the caller.
            let rc = unsafe { libc::kill(pid as i32, libc::SIGINT) };
            assert_eq!(rc, 0, "kill(SIGINT): {}", std::io::Error::last_os_error());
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
}
