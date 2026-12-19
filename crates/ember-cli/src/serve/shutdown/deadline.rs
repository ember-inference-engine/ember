//! The stop path's deadlines, enforced by a thread that only sleeps and exits.
//!
//! A stop has three bounds (david/ember#998, `docs/1045-stop-deadline.md`):
//!
//! - [`Kind::Stop`]: [`super::BOUND`] from the first stop request (SIGINT, a
//!   drain's end, a second SIGTERM's predecessor), forced exit 130;
//! - [`Kind::Drain`]: `--drain-timeout` + [`super::BOUND`] from the start of a
//!   SIGTERM or admin drain, forced exit 130;
//! - [`Kind::Flush`]: the profiler-safe flush bound from the start of the
//!   normal `exit(0)`, forced exit 0. While it is armed it replaces the other
//!   two: the drain already finished inside its bound, and the flush owns the
//!   rest of the process's life;
//! - [`Kind::Abort`]: [`super::ABORT_BOUND`] from the first non-shutdown
//!   runtime world abort (`FAILED_HEALTH_HOLD` + [`super::BOUND`]), forced
//!   exit 1. Whenever multiple non-flush deadlines are armed, the earliest
//!   expiration wins (ties favor `Stop`/`Drain` over `Abort`), so a late
//!   SIGINT/SIGTERM cannot extend a hung abort teardown past `ABORT_BOUND`.
//!
//! Every bound is armed with lock-free stores before the first operation of
//! its path that can block, and is enforced by one `stop-deadline` thread. On
//! the way to `_exit` that thread takes no lock, allocates nothing, runs no
//! cleanup and writes no log line through `ember_core::log`: a full stderr
//! pipe, a rank stuck in a device launch, a lock held by a blocked writer or a
//! hung filesystem under the temp payloads cannot delay it. Its one
//! side effect is [`say`], a nonblocking best-effort write of one line to
//! stderr; when stderr cannot take it, the line is dropped and the exit status
//! is the record.

use std::io::Write;
use std::os::fd::RawFd;
use std::sync::atomic::{fence, AtomicI32, AtomicU64, AtomicU8, Ordering};
use std::sync::{LazyLock, OnceLock};
use std::thread::Thread;
use std::time::{Duration, Instant};

/// One stop-path deadline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Stop,
    Drain,
    Flush,
    Abort,
}

impl Kind {
    fn slot(self) -> &'static Slot {
        match self {
            Kind::Stop => &STOP,
            Kind::Drain => &DRAIN,
            Kind::Flush => &FLUSH,
            Kind::Abort => &ABORT,
        }
    }

    /// The forced exit's status. A flush that overruns ends a stop that
    /// already drained, so it keeps the clean stop's 0; a world abort keeps
    /// its runtime failure status 1.
    fn exit_code(self) -> i32 {
        match self {
            Kind::Stop | Kind::Drain => super::EXIT_CODE,
            Kind::Flush => 0,
            Kind::Abort => 1,
        }
    }
}

/// One deadline's state. Every field is written once, by the first [`arm`].
struct Slot {
    /// Set by the first [`arm`]; later arms of the same kind are no-ops.
    claimed: std::sync::atomic::AtomicBool,
    /// When it was armed, in `CLOCK_MONOTONIC` nanoseconds.
    from: AtomicU64,
    /// Its length in nanoseconds, for the expiry line.
    bound: AtomicU64,
    /// When it expires, in `CLOCK_MONOTONIC` nanoseconds; 0 is unarmed. Stored
    /// last (`Release`), so a reader that sees it also sees `from` and `bound`.
    at: AtomicU64,
}

impl Slot {
    const fn new() -> Self {
        Self {
            claimed: std::sync::atomic::AtomicBool::new(false),
            from: AtomicU64::new(0),
            bound: AtomicU64::new(0),
            at: AtomicU64::new(0),
        }
    }

    fn at(&self) -> Option<u64> {
        match self.at.load(Ordering::Acquire) {
            0 => None,
            at => Some(at),
        }
    }
}

static STOP: Slot = Slot::new();
static DRAIN: Slot = Slot::new();
static FLUSH: Slot = Slot::new();
static ABORT: Slot = Slot::new();

/// The deadline thread, set by the thread itself before its first check.
static THREAD: OnceLock<Thread> = OnceLock::new();

#[cfg(test)]
pub(super) fn wake_for_test() {
    if let Some(thread) = THREAD.get() {
        thread.unpark();
    }
}

/// `CLOCK_MONOTONIC` in nanoseconds: one vDSO call, no lock, no allocation.
fn now_ns() -> u64 {
    #[cfg(test)]
    if let Some(now) = super::test_clock::now_ns() {
        return now;
    }
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a live, initialized `timespec` the call writes;
    // `CLOCK_MONOTONIC` is always available on Linux, so the call cannot fail.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    (ts.tv_sec as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(ts.tv_nsec as u64)
}

fn nanos(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

/// Arm `kind` to expire `bound` from now. The first arm of a kind wins: a
/// repeated stop request cannot move its deadline. Lock-free; wakes the
/// deadline thread when it runs. Returns `true` for the arm that took effect.
pub(crate) fn arm(kind: Kind, bound: Duration) -> bool {
    let slot = kind.slot();
    if slot.claimed.swap(true, Ordering::AcqRel) {
        return false;
    }
    let now = now_ns();
    slot.from.store(now, Ordering::Relaxed);
    slot.bound.store(nanos(bound), Ordering::Relaxed);
    slot.at
        .store(now.saturating_add(nanos(bound)).max(1), Ordering::Release);
    // Pairs with the fence in `run`: either this load sees the thread, or the
    // thread's first check sees this deadline.
    fence(Ordering::SeqCst);
    if let Some(thread) = THREAD.get() {
        thread.unpark();
    }
    #[cfg(test)]
    if super::test_clock::now_ns().is_some() {
        println!("ARMED {kind:?} {}ns", bound.as_nanos());
    }
    true
}

/// Disarm an armed `Kind::Abort` deadline (used if a `ConfigRefusal` wins a
/// boot race so exit status 2 can never be preempted by `_exit(1)`). Lock-free.
pub(crate) fn disarm_abort() {
    ABORT.at.store(0, Ordering::Release);
    fence(Ordering::SeqCst);
    if let Some(thread) = THREAD.get() {
        thread.unpark();
    }
}

/// The time since `kind` was armed, or `None` when it is not.
pub(crate) fn since(kind: Kind) -> Option<Duration> {
    let slot = kind.slot();
    slot.at()?;
    Some(Duration::from_nanos(
        now_ns().saturating_sub(slot.from.load(Ordering::Relaxed)),
    ))
}

/// The instant the process is forced out by a stop or drain deadline, or
/// `None` when neither is armed. The flush bound is not included: it starts
/// only after every stop-path step that reads this has finished.
pub(crate) fn exit_at() -> Option<Instant> {
    let at = [STOP.at(), DRAIN.at()].into_iter().flatten().min()?;
    let now = Instant::now();
    Some(now + Duration::from_nanos(at.saturating_sub(now_ns())))
}

/// Start the deadline thread and open its stderr route, once. Returns
/// whether the thread runs: without it no bound is enforced, which
/// [`super::install`] refuses at boot.
pub(crate) fn start() -> bool {
    static STARTED: LazyLock<bool> = LazyLock::new(|| {
        open_say();
        std::thread::Builder::new()
            .name("stop-deadline".into())
            .stack_size(64 * 1024)
            .spawn(run)
            .is_ok()
    });
    *STARTED
}

/// The flush progress line's period.
const FLUSH_PROGRESS: Duration = Duration::from_secs(5);

/// The deadline thread: park until something is armed, sleep until the
/// earliest deadline, `_exit` when it passes.
fn run() {
    let _ = THREAD.set(std::thread::current());
    fence(Ordering::SeqCst);
    let mut flush_reported = 0u64;
    loop {
        let now = now_ns();
        let (kind, at) = match FLUSH.at() {
            Some(at) => (Kind::Flush, at),
            None => {
                let mut next: Option<(Kind, u64)> = None;
                for (kind, slot) in [
                    (Kind::Stop, &STOP),
                    (Kind::Drain, &DRAIN),
                    (Kind::Abort, &ABORT),
                ] {
                    if let Some(at) = slot.at() {
                        if next.is_none_or(|(_, best)| at < best) {
                            next = Some((kind, at));
                        }
                    }
                }
                match next {
                    Some(pair) => pair,
                    None => {
                        std::thread::park();
                        continue;
                    }
                }
            }
        };
        if now >= at {
            #[cfg(test)]
            if super::test_clock::now_ns().is_some() {
                let from = kind.slot().from.load(Ordering::Relaxed);
                println!("EXPIRED {kind:?} {}ns", at - from);
            }
            expire(kind);
        }
        let mut wake = at;
        if kind == Kind::Flush {
            // `[  STOP  ] Profiler flush.  waiting, N s` every five seconds,
            // so a long flush is not read as a hang.
            let period = nanos(FLUSH_PROGRESS);
            let waited = now.saturating_sub(FLUSH.from.load(Ordering::Relaxed));
            let ticks = waited / period;
            if ticks > flush_reported {
                flush_reported = ticks;
                let mut line = [0u8; 96];
                let len = format_line(
                    &mut line,
                    format_args!(
                        "[  STOP  ] Profiler flush.  waiting, {} s",
                        ticks * FLUSH_PROGRESS.as_secs()
                    ),
                );
                say(&line[..len]);
            }
            let next = FLUSH
                .from
                .load(Ordering::Relaxed)
                .saturating_add((ticks + 1).saturating_mul(period));
            wake = wake.min(next);
        }
        #[cfg(test)]
        if super::test_clock::now_ns().is_some() {
            println!("WAIT {kind:?} {}ns; wake {}ns", at - now, wake - now);
            // Only advancing the child's clock or arming another slot wakes us.
            // `unpark` retains the token even if it arrives before this park.
            std::thread::park();
            continue;
        }
        std::thread::park_timeout(Duration::from_nanos(wake.saturating_sub(now)));
    }
}

/// Say why, then `_exit`. Nothing here can block but the nonblocking write.
fn expire(kind: Kind) -> ! {
    let mut line = [0u8; 160];
    let len = match kind {
        Kind::Stop => format_line(
            &mut line,
            format_args!(
                "[  FAIL  ] Shutdown.  stop drain exceeded {} s; forcing exit {}",
                super::BOUND.as_secs(),
                kind.exit_code()
            ),
        ),
        Kind::Drain => {
            let bound = Duration::from_nanos(DRAIN.bound.load(Ordering::Relaxed));
            format_line(
                &mut line,
                format_args!(
                    "[  FAIL  ] Drain.  --drain-timeout {} s + stop bound {} s exceeded; \
                     forcing exit {}",
                    bound.saturating_sub(super::BOUND).as_secs(),
                    super::BOUND.as_secs(),
                    kind.exit_code()
                ),
            )
        }
        Kind::Flush => format_line(
            &mut line,
            format_args!(
                "[  FAIL  ] Shutdown.  profiler exit did not return within its flush bound; \
                 forcing exit {}",
                kind.exit_code()
            ),
        ),
        Kind::Abort => {
            let bound = Duration::from_nanos(ABORT.bound.load(Ordering::Relaxed));
            format_line(
                &mut line,
                format_args!(
                    "[  FAIL  ] World abort.  abort teardown exceeded {} s; forcing exit {}",
                    bound.as_secs(),
                    kind.exit_code()
                ),
            )
        }
    };
    say(&line[..len]);
    // SAFETY: `_exit` is async-signal-safe, takes no userspace lock, runs no
    // destructor or atexit handler, and closes the process's fds. Nothing
    // this thread wrote needs a flush.
    unsafe { libc::_exit(kind.exit_code()) }
}

/// Format one line plus its newline into `buffer`, truncated to fit. Returns
/// the length. `core::fmt` into a slice allocates nothing.
pub(super) fn format_line(buffer: &mut [u8], args: std::fmt::Arguments<'_>) -> usize {
    let capacity = buffer.len().saturating_sub(1);
    let mut cursor = &mut buffer[..capacity];
    let _ = cursor.write_fmt(args);
    let len = capacity - cursor.len();
    buffer[len] = b'\n';
    len + 1
}

/// How [`say`] reaches stderr without blocking, decided once by [`start`].
const ROUTE_NONE: u8 = 0;
/// A pipe, FIFO or terminal: `write(2)` on a second, nonblocking open of the
/// same file. `O_NONBLOCK` is per open file description, so stderr itself
/// keeps its blocking mode.
const ROUTE_REOPENED: u8 = 1;
/// A socket (the journal's stream): `send(2)` with `MSG_DONTWAIT`.
const ROUTE_SOCKET: u8 = 2;
/// A regular file: `pwritev2(2)` with `RWF_NOWAIT` at the file position.
/// A filesystem without nonblocking buffered writes refuses it, and the line
/// is dropped.
const ROUTE_FILE: u8 = 3;

static ROUTE: AtomicU8 = AtomicU8::new(ROUTE_NONE);
static REOPENED: AtomicI32 = AtomicI32::new(-1);

fn open_say() {
    // SAFETY: `stat` is all-zero-initialized (a valid `struct stat` bit
    // pattern) and `fstat` only writes it; fd 2 needs no ownership.
    let mut stat: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: as above; `&mut stat` is a live, writable `struct stat`.
    if unsafe { libc::fstat(libc::STDERR_FILENO, &mut stat) } != 0 {
        return;
    }
    let route = match stat.st_mode & libc::S_IFMT {
        libc::S_IFIFO | libc::S_IFCHR => {
            // SAFETY: the path is a NUL-terminated static C string; `open`
            // returns a new fd or -1, and this module owns the fd for the
            // process's lifetime (it is never closed, so no thread can race a
            // close). `O_CLOEXEC` keeps it out of children.
            let fd = unsafe {
                libc::open(
                    c"/proc/self/fd/2".as_ptr(),
                    libc::O_WRONLY | libc::O_NONBLOCK | libc::O_CLOEXEC | libc::O_NOCTTY,
                )
            };
            if fd < 0 {
                return;
            }
            REOPENED.store(fd, Ordering::Release);
            ROUTE_REOPENED
        }
        libc::S_IFSOCK => ROUTE_SOCKET,
        libc::S_IFREG => ROUTE_FILE,
        _ => ROUTE_NONE,
    };
    ROUTE.store(route, Ordering::Release);
}

/// Whether [`say`] wrote the line, or why not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Said {
    Written,
    /// stderr cannot take the line now (a full pipe, a stopped terminal, a
    /// locked inode); a blocking write would wait.
    WouldBlock,
    /// No nonblocking route exists for this stderr.
    NoRoute,
}

/// One best-effort, nonblocking write of `line` to stderr.
pub(super) fn say(line: &[u8]) -> Said {
    let written = match ROUTE.load(Ordering::Acquire) {
        ROUTE_REOPENED => {
            let fd: RawFd = REOPENED.load(Ordering::Acquire);
            // SAFETY: `line` is a live buffer of `line.len()` bytes; `fd` is
            // this module's nonblocking stderr reopen, never closed.
            unsafe { libc::write(fd, line.as_ptr().cast(), line.len()) }
        }
        // SAFETY: `line` is a live buffer of `line.len()` bytes; fd 2 is a
        // socket here, and the flags make the send nonblocking and keep a
        // closed reader from raising SIGPIPE.
        ROUTE_SOCKET => unsafe {
            libc::send(
                libc::STDERR_FILENO,
                line.as_ptr().cast(),
                line.len(),
                libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL,
            )
        },
        ROUTE_FILE => {
            let iov = libc::iovec {
                iov_base: line.as_ptr().cast_mut().cast(),
                iov_len: line.len(),
            };
            // SAFETY: `iov` names `line`, which outlives the call and is
            // only read; offset -1 writes at (and advances) the file
            // position, which `O_APPEND` keeps at the end.
            unsafe { libc::pwritev2(libc::STDERR_FILENO, &iov, 1, -1, libc::RWF_NOWAIT) }
        }
        _ => return Said::NoRoute,
    };
    if written >= 0 {
        return Said::Written;
    }
    match std::io::Error::last_os_error().raw_os_error() {
        Some(libc::EOPNOTSUPP) => Said::NoRoute,
        _ => Said::WouldBlock,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_is_truncated_to_its_buffer_and_keeps_its_newline() {
        let mut buffer = [0u8; 8];
        let len = format_line(&mut buffer, format_args!("abcdefghijkl"));
        assert_eq!(&buffer[..len], b"abcdefg\n");
        let len = format_line(&mut buffer, format_args!("ab"));
        assert_eq!(&buffer[..len], b"ab\n");
    }
}
