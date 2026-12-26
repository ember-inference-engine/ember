//! Process-wide glibc arena cap and off-thread periodic heap trimming (`[OPEN-B7-N3]`).
//!
//! `ember serve` hosts all ranks, poll fronts, reject/tokenize workers, per-stream
//! keepalive timers, per-request media decode scopes, and prep/grammar worker pools
//! in one process. Under stock glibc defaults (`M_ARENA_MAX = 8 * nproc`, no periodic
//! trim), hundreds of per-thread arenas accumulate tens of GiB of retained free heap
//! RSS that competes with Host-NUMA L2 KV and HostTier L3 budgets.
//!
//! This module applies two default-on, zero-flag mitigations on Linux glibc:
//! 1. [`configure_glibc_arenas`] caps glibc arenas via `mallopt(M_ARENA_MAX, 8)` as
//!    the first statement of `main()`, before `parse_cli()` spawns any thread.
//! 2. [`start_background_trimmer`] spawns a single process-wide low-frequency timer
//!    thread for `Cmd::Serve` that calls `malloc_trim(0)` every
//!    [`BACKGROUND_TRIM_INTERVAL`] strictly off the rank/wave/serving threads and
//!    joins cleanly on drop.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, Once};
use std::thread::JoinHandle;
use std::time::Duration;

/// Maximum number of glibc malloc arenas permitted for `ember`.
///
/// Bounding arenas from glibc's default `8 * nproc` (hundreds on large hosts) down
/// to `8` prevents long-term heap fragmentation across short/medium-lived worker
/// threads while keeping multi-rank allocation contention bounded.
#[cfg_attr(not(all(target_os = "linux", target_env = "gnu")), allow(dead_code))]
pub(crate) const GLIBC_ARENA_MAX: libc::c_int = 8;

/// Cadence of the dedicated serve-mode background `malloc_trim(0)` timer thread.
pub(crate) const BACKGROUND_TRIM_INTERVAL: Duration = Duration::from_secs(8);

#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod glibc {
    /// glibc `M_ARENA_MAX` selector from `<malloc.h>` (`#define M_ARENA_MAX -8`).
    pub(super) const M_ARENA_MAX: libc::c_int = -8;

    extern "C" {
        pub(super) fn mallopt(param: libc::c_int, value: libc::c_int) -> libc::c_int;
        pub(super) fn malloc_trim(pad: libc::size_t) -> libc::c_int;
    }
}

/// Whether `configure_glibc_arenas()` should apply the default `M_ARENA_MAX = 8`
/// cap given the process's `MALLOC_ARENA_MAX` environment value.
///
/// Mirrors `cuda_env.rs` precedence: preserve any explicit non-blank operator
/// override, and apply the default cap whenever unset or blank.
#[inline]
#[cfg_attr(not(all(target_os = "linux", target_env = "gnu")), allow(dead_code))]
pub(crate) fn should_apply_default_arena_cap(env_val: Option<&std::ffi::OsStr>) -> bool {
    match env_val {
        None => true,
        Some(val) => val.to_str().is_some_and(|s| s.trim().is_empty()),
    }
}

/// Cap glibc malloc arenas once per process via `mallopt(M_ARENA_MAX, 8)`.
///
/// Must be invoked as the first statement of `main()` before `run()`/`parse_cli()`
/// spawns any application thread. Preserves any explicit non-blank
/// `MALLOC_ARENA_MAX` operator override. Idempotent across repeated calls
/// (including under unit tests). Returns `true` when glibc accepted the option
/// on Linux GNU targets (or `false` if skipped by explicit override / non-GNU).
pub(crate) fn configure_glibc_arenas() -> bool {
    static CONFIGURED: Once = Once::new();
    static APPLIED: AtomicBool = AtomicBool::new(false);

    CONFIGURED.call_once(|| {
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        {
            if should_apply_default_arena_cap(std::env::var_os("MALLOC_ARENA_MAX").as_deref()) {
                // SAFETY: glibc `mallopt(M_ARENA_MAX, GLIBC_ARENA_MAX)` takes only scalar
                // `c_int` parameters with no pointers, and `main()` calls this before any
                // application thread is spawned.
                let ok = unsafe { glibc::mallopt(glibc::M_ARENA_MAX, GLIBC_ARENA_MAX) } != 0;
                APPLIED.store(ok, Ordering::Relaxed);
            }
        }
    });

    APPLIED.load(Ordering::Relaxed)
}

/// Ask glibc to return free heap extents across arenas to the OS (`malloc_trim(0)`).
///
/// Must NEVER be called from rank, wave, or request-handling threads because a full
/// trim locks arenas and invokes `madvise(MADV_DONTNEED)`. Production code invokes
/// this exclusively from the dedicated background trimmer thread started by
/// [`start_background_trimmer`].
pub(crate) fn trim_once() -> bool {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        // SAFETY: glibc `malloc_trim(0)` accepts a single scalar `size_t` pad value
        // and no pointers; a non-zero return indicates pages were released to the OS.
        unsafe { glibc::malloc_trim(0) != 0 }
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    {
        false
    }
}

/// RAII handle owning the single serve-mode background allocator-trimmer thread.
///
/// Dropping the guard signals the condvar and joins the thread so shutdown leaves no
/// detached background workers behind.
pub(crate) struct BackgroundTrimmerGuard {
    stop: Arc<(Mutex<bool>, Condvar)>,
    handle: Option<JoinHandle<()>>,
}

impl Drop for BackgroundTrimmerGuard {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.stop;
        {
            let mut stopped = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *stopped = true;
        }
        cvar.notify_all();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Start the dedicated serve-mode background `malloc_trim(0)` timer thread.
///
/// Spawns one named thread (`ember-alloc-trim`) that sleeps on a condvar for
/// [`BACKGROUND_TRIM_INTERVAL`] between trims, adding zero libc calls or atomic
/// hooks to rank/wave serving threads.
pub(crate) fn start_background_trimmer() -> BackgroundTrimmerGuard {
    start_background_trimmer_with_interval(BACKGROUND_TRIM_INTERVAL, || {
        let _ = trim_once();
    })
}

fn start_background_trimmer_with_interval<F>(
    interval: Duration,
    mut on_trim: F,
) -> BackgroundTrimmerGuard
where
    F: FnMut() + Send + 'static,
{
    let stop = Arc::new((Mutex::new(false), Condvar::new()));
    let stop_worker = Arc::clone(&stop);
    let handle = std::thread::Builder::new()
        .name("ember-alloc-trim".to_owned())
        .spawn(move || {
            let (lock, cvar) = &*stop_worker;
            loop {
                let deadline = std::time::Instant::now() + interval;
                let mut stopped = lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                while !*stopped {
                    let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                    if remaining.is_zero() {
                        break;
                    }
                    let (guard, wait_res) = cvar
                        .wait_timeout(stopped, remaining)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    stopped = guard;
                    if wait_res.timed_out() {
                        break;
                    }
                }
                if *stopped {
                    break;
                }
                drop(stopped);
                on_trim();
            }
        })
        .ok();
    BackgroundTrimmerGuard { stop, handle }
}

#[cfg(test)]
#[path = "allocator_tests.rs"]
mod tests;
