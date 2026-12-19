//! Admission options and verification pacing, moved out of `payload2/mod.rs` unchanged.
use super::*;

impl AdmissionOptions {
    /// Fast admission with no persistent receipt cache.
    pub fn fast() -> Self {
        Self {
            mode: AdmissionMode::Fast,
            receipts: None,
            defer: true,
        }
    }

    /// Fast admission backed by a receipt cache at `path`.
    pub fn fast_with_receipts(path: impl Into<PathBuf>) -> Self {
        Self {
            mode: AdmissionMode::Fast,
            receipts: Some(path.into()),
            defer: true,
        }
    }

    /// Admission for a one-shot read-only command: a matching receipt proves the
    /// stored bytes, a v2.1 declaration uses its signed slice table and
    /// witnesses, and anything else runs the complete streaming pass now,
    /// because the process has no lifetime to defer it into.
    pub fn readonly(receipts: Option<PathBuf>) -> Self {
        Self {
            mode: AdmissionMode::Fast,
            receipts,
            defer: false,
        }
    }

    /// Today's full streaming authentication, once, before admission.
    pub fn paranoid() -> Self {
        Self {
            mode: AdmissionMode::Paranoid,
            receipts: None,
            defer: false,
        }
    }

    /// The default serving policy: fast admission with the standard receipt
    /// cache, or paranoid when explicitly requested.
    pub fn for_serve(paranoid: bool, receipts: Option<PathBuf>) -> Self {
        if paranoid {
            Self::paranoid()
        } else {
            Self {
                mode: AdmissionMode::Fast,
                receipts,
                defer: true,
            }
        }
    }
}

/// The deferred pass reads at this rate. It is deliberately far below a boot
/// disk's streaming rate: the pass must not compete with the weight upload or
/// a first-request Engram read.
const DEFAULT_VERIFY_MIB_PER_SEC: u64 = 64;

/// Foreground/background I/O coordination for one package.
///
/// Foreground reads (`read_direct_into`, the lazy image, an Engram row stage)
/// take a shared lease. The deferred byte pass takes the exclusive lease for
/// one chunk at a time, so a background read and a boot/request read never
/// overlap; it drops that lease before the rate-limit sleep, so the limiter
/// cannot become a foreground stall. The pass additionally runs at
/// `SCHED_IDLE` and `IOPRIO_CLASS_IDLE` on Linux, so the kernel's scheduler and
/// block layer prefer boot and request I/O.
#[derive(Debug)]
pub(crate) struct VerifyPacing {
    io: std::sync::RwLock<()>,
    /// Long-lived foreground work (a boot upload or an in-flight request).
    /// While this is nonzero the deferred pass takes no I/O lease at all: a
    /// request must never wait behind the whole-package byte pass.
    pub(super) foreground: AtomicUsize,
    bytes_per_sec: u64,
    next: Mutex<Instant>,
    #[cfg(test)]
    pub(super) on_contention: Option<std::sync::mpsc::SyncSender<()>>,
}

impl VerifyPacing {
    #[cfg(test)]
    pub(crate) fn with_rate(bytes_per_sec: u64) -> Self {
        Self {
            io: std::sync::RwLock::new(()),
            foreground: AtomicUsize::new(0),
            bytes_per_sec,
            next: Mutex::new(Instant::now()),
            on_contention: None,
        }
    }

    pub(crate) fn new() -> Self {
        Self {
            io: std::sync::RwLock::new(()),
            foreground: AtomicUsize::new(0),
            bytes_per_sec: DEFAULT_VERIFY_MIB_PER_SEC * (1 << 20),
            next: Mutex::new(Instant::now()),
            #[cfg(test)]
            on_contention: None,
        }
    }

    /// Hold the deferred pass off for the lifetime of a boot or a request.
    ///
    /// This is coarser than [`Self::enter`]: a boot upload or a whole HTTP
    /// request can hold it, and the background pass then waits instead of
    /// competing for the disk. A 1 MiB background chunk at 64 MiB/s would
    /// otherwise still delay a first-token Engram read behind the verifier's
    /// whole-package pass.
    pub(crate) fn hold(self: &Arc<Self>) -> ForegroundHold {
        self.foreground.fetch_add(1, Ordering::AcqRel);
        ForegroundHold {
            pacing: Arc::clone(self),
        }
    }

    fn foreground_live(&self) -> bool {
        self.foreground.load(Ordering::Acquire) > 0
    }

    /// Mark one foreground read in progress until the returned guard drops.
    ///
    /// A blocking `read()` here is not safe: the deferred pass retries
    /// `try_write` every few milliseconds, and a write-preferring lock lets
    /// those retries starve a request's read forever (the observed
    /// first-request stall). A foreground read therefore takes the shared
    /// lease only if it is free and otherwise proceeds without it. Overlapping
    /// one verifier chunk with a request read costs priority, never
    /// correctness: both are reads.
    pub(crate) fn enter(&self) -> ForegroundRead<'_> {
        let io = match self.io.try_read() {
            Ok(io) => Some(io),
            Err(std::sync::TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => None,
        };
        ForegroundRead { _io: io }
    }

    /// Wait for every foreground lease to drain, then hold the exclusive I/O
    /// lease for one background chunk. The caller drops it before pacing.
    pub(super) fn background_lease(&self) -> std::sync::RwLockWriteGuard<'_, ()> {
        let backoff = std::thread::sleep;
        #[cfg(test)]
        let backoff = |wait| {
            if let Some(tx) = &self.on_contention {
                let _ = tx.try_send(());
            }
            backoff(wait);
        };
        self.background_lease_with(backoff)
    }

    pub(super) fn background_lease_with(
        &self,
        mut backoff: impl FnMut(Duration),
    ) -> std::sync::RwLockWriteGuard<'_, ()> {
        loop {
            if self.foreground_live() {
                backoff(Duration::from_millis(5));
                continue;
            }
            match self.io.try_write() {
                Ok(guard) => {
                    // A request may have started between the check and the
                    // lock. Give it the lease back rather than hold a chunk.
                    if self.foreground_live() {
                        drop(guard);
                        backoff(Duration::from_millis(5));
                        continue;
                    }
                    return guard;
                }
                Err(std::sync::TryLockError::Poisoned(poisoned)) => return poisoned.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    backoff(Duration::from_millis(2));
                }
            }
        }
    }

    /// Sleep until the deferred pass may read the next `bytes`.
    pub(super) fn pace(&self, bytes: u64) {
        if self.bytes_per_sec == 0 || bytes == 0 {
            return;
        }
        let mut next = self
            .next
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let now = Instant::now();
        if *next < now {
            *next = now;
        }
        *next += Duration::from_secs_f64(bytes as f64 / self.bytes_per_sec as f64);
        let wait = next.saturating_duration_since(now);
        drop(next);
        if !wait.is_zero() {
            std::thread::sleep(wait);
        }
    }

    /// Lower the calling thread to idle CPU and block-I/O priority. Best
    /// effort: a container without permission keeps the rate limiter and the
    /// foreground gate.
    pub(crate) fn idle_priority() {
        #[cfg(all(unix, target_os = "linux"))]
        // SAFETY: `sched_setscheduler` reads one `sched_param` from the valid
        // local `param`; `SCHED_IDLE` requires the zero priority it carries.
        // `SYS_ioprio_set` takes three integer arguments and dereferences no
        // pointer, and the raw syscall number/argument types match the kernel
        // ABI this crate builds for (`target_os = "linux"`). Both failures are
        // ignored by design: this is a best-effort hint.
        unsafe {
            let param = libc::sched_param { sched_priority: 0 };
            let _ = libc::sched_setscheduler(0, libc::SCHED_IDLE, &param);
            const IOPRIO_WHO_PROCESS: libc::c_long = 1;
            const IOPRIO_CLASS_IDLE: libc::c_long = 3;
            const IOPRIO_PRIO_VALUE: libc::c_long = IOPRIO_CLASS_IDLE << 13;
            let _ = libc::syscall(
                libc::SYS_ioprio_set,
                IOPRIO_WHO_PROCESS,
                0,
                IOPRIO_PRIO_VALUE,
            );
        }
    }
}
