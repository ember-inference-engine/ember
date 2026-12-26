//! Wave collection and dispatch: the cohort window, wave headers and stamps,
//! and the wave, continuous and stream dispatchers.

use super::*;
/// What one collector receive attempt produced.
pub(super) enum WaveWake {
    Item(Incoming),
    Timeout,
    Disconnected,
}

/// The collector's clock, queue and busy source. Production reads the real
/// mpsc receiver and the pending counter; the tests drive a deterministic
/// timeline, so the gather policy is pinned without wall-clock sleeps.
pub(super) trait WaveIo {
    fn now(&self) -> Instant;
    fn busy(&self) -> bool;
    /// Heads the accept seam has parsed and not yet queued: a request whose
    /// body is still arriving. The adaptive gather treats one as an arrival
    /// that is on its way.
    fn pending_heads(&self) -> usize;
    fn try_recv(&mut self) -> Option<Incoming>;
    fn recv(&mut self) -> WaveWake;
    fn recv_until(&mut self, deadline: Instant) -> WaveWake;
    fn sleep_until(&mut self, deadline: Instant);
}

/// The production seam: a blocking mpsc receive, the process-wide pending
/// wave count and the accept threads' head announcements.
pub(super) struct LiveWaveIo<'a> {
    pub(super) rx: &'a std::sync::mpsc::Receiver<Incoming>,
    pub(super) pending: &'a AtomicUsize,
    pub(super) heads: &'a HeadArrivals,
}

impl WaveIo for LiveWaveIo<'_> {
    fn now(&self) -> Instant {
        Instant::now()
    }

    fn busy(&self) -> bool {
        self.pending.load(Ordering::SeqCst) > 0
    }

    fn pending_heads(&self) -> usize {
        self.heads.outstanding()
    }

    fn try_recv(&mut self) -> Option<Incoming> {
        self.rx.try_recv().ok()
    }

    fn recv(&mut self) -> WaveWake {
        // A blocking `recv` cannot observe a flag. Poll, and report a stop as
        // the end of the front's input: every caller re-checks `requested()`
        // and takes the drain path. The accept workers are joined before the
        // drain, so a channel that is still connected here is either a worker
        // that will answer its own socket or a lane that is already queued.
        loop {
            if crate::serve::shutdown::requested() {
                return WaveWake::Disconnected;
            }
            match self.rx.recv_timeout(SHUTDOWN_POLL) {
                Ok(item) => return WaveWake::Item(item),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    return WaveWake::Disconnected;
                }
            }
        }
    }

    fn recv_until(&mut self, deadline: Instant) -> WaveWake {
        let now = Instant::now();
        if now >= deadline {
            return match self.rx.try_recv() {
                Ok(item) => WaveWake::Item(item),
                Err(std::sync::mpsc::TryRecvError::Empty) => WaveWake::Timeout,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => WaveWake::Disconnected,
            };
        }
        match self.rx.recv_timeout(deadline - now) {
            Ok(item) => WaveWake::Item(item),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => WaveWake::Timeout,
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => WaveWake::Disconnected,
        }
    }

    fn sleep_until(&mut self, deadline: Instant) {
        let now = Instant::now();
        if deadline > now {
            std::thread::sleep(deadline - now);
        }
    }
}

/// Take the next wave: up to `width` requests with the same path. A
/// request for another route is parked for the next wave, so a health check
/// cannot join (and unbalance) a generation wave.
///
/// `None` means the accept loop disconnected and every parked request has been
/// returned: the front is done.
///
/// `Adaptive` ([`GatherPolicy`]) follows the arrivals: after the first post it
/// keeps collecting while the gap since the last head is below `quiet_gap`, up
/// to `cap` from the first arrival. That holds whether or not a wave is in
/// flight: the window is the cohort rule, not a decode-time hold. A lone
/// request pays one quiet gap; a closed-loop burst is collected whole.
/// [`SettleMode::Fixed`] is the pre-adaptive control arm: like the old
/// collector, it cannot begin a wave until the previous dispatch has returned,
/// and then waits out `settle` from the first arrival, ignoring the gap and the
/// cap.
pub(super) fn collect_wave<I: WaveIo>(
    io: &mut I,
    deferred: &mut std::collections::VecDeque<Incoming>,
    width: usize,
    gather: GatherPolicy,
) -> Option<Vec<Incoming>> {
    if gather.mode == SettleMode::Fixed {
        // The base collector ran on the dispatch thread: it could not start
        // wave N+1 until wave N had returned. Starting the fixed settle while
        // N still decodes would overlap the old wait with the decode and make
        // the control arm dispatch early, so wait for the dispatcher first.
        while io.busy() {
            io.sleep_until(io.now() + BUSY_POLL);
        }
    }
    let first = match deferred.pop_front() {
        Some(first) => first,
        None => match io.recv() {
            WaveWake::Item(first) => first,
            WaveWake::Timeout | WaveWake::Disconnected => return None,
        },
    };
    let path = first.request.path.clone();
    let mut wave = vec![first];
    drain_ready(io, deferred, &mut wave, width, &path);
    if wave.len() >= width || gather.settle.is_zero() {
        return Some(wave);
    }
    match gather.mode {
        SettleMode::Fixed => {
            let deadline = io.now() + gather.settle;
            wait_companions(io, deferred, &mut wave, width, &path, deadline);
        }
        SettleMode::Adaptive => {
            gather_following_arrivals(
                io,
                deferred,
                &mut wave,
                width,
                &path,
                gather.quiet_gap,
                gather.cap,
            );
        }
    }
    Some(wave)
}

/// Keep the cohort open while posts are still arriving.
///
/// The window is the gap between head arrivals: after each arrival the front
/// may wait `gap` for the next one, never past `cap` from the first arrival and
/// never past `width`. A head the accept threads have parsed but not yet queued
/// (`io.pending_heads()`) counts as an arrival on its way, so a cohort of
/// 160k-token prompts whose bodies complete at spread times still forms one
/// cohort: the heads arrived together, the bodies did not. A trickle whose
/// posts never leave a `gap` of silence is stopped by `cap`.
pub(super) fn gather_following_arrivals<I: WaveIo>(
    io: &mut I,
    deferred: &mut std::collections::VecDeque<Incoming>,
    wave: &mut Vec<Incoming>,
    width: usize,
    path: &str,
    gap: Duration,
    cap: Duration,
) {
    let cap_deadline = io.now() + cap;
    let mut quiet_deadline = wave
        .last()
        .expect("the cohort has its first arrival")
        .head_at
        + gap;
    loop {
        if wave.len() >= width {
            break;
        }
        let now = io.now();
        if now >= cap_deadline {
            break;
        }
        if now >= quiet_deadline && io.pending_heads() == 0 {
            break;
        }
        let wake = if now < quiet_deadline {
            quiet_deadline.min(cap_deadline)
        } else {
            // A head is on its way: bridge its body read, but never past the
            // cap. The poll only exists for a read that fails without a
            // handoff; a completed body wakes the receive directly.
            (now + BUSY_POLL).min(cap_deadline)
        };
        match io.recv_until(wake) {
            WaveWake::Item(item) if item.request.path == path => {
                // Body completion order is not head order: keep the latest head.
                quiet_deadline = quiet_deadline.max(item.head_at + gap);
                wave.push(item);
            }
            WaveWake::Item(item) => deferred.push_back(item),
            WaveWake::Timeout => {}
            WaveWake::Disconnected => break,
        }
    }
    // Whatever is already queued when the window closes belongs to the cohort.
    drain_ready(io, deferred, wave, width, path);
}

/// Single-pass FIFO drain of up to `width - wave.len()` deferred requests
/// matching `path`, preserving exact order of both `wave` and `deferred`.
fn drain_deferred_matching(
    deferred: &mut std::collections::VecDeque<Incoming>,
    wave: &mut Vec<Incoming>,
    width: usize,
    path: &str,
) {
    let need = width.saturating_sub(wave.len());
    if need == 0 || deferred.is_empty() {
        return;
    }
    let Some(first) = deferred.iter().position(|item| item.request.path == path) else {
        return;
    };
    if need == 1 {
        wave.push(deferred.remove(first).expect("position found"));
        return;
    }
    let tail = deferred.split_off(first);
    for item in tail {
        if wave.len() < width && item.request.path == path {
            wave.push(item);
        } else {
            deferred.push_back(item);
        }
    }
}

/// Move every already-queued request with `path` into `wave`, up to `width`.
/// Requests for other routes are parked in `deferred`.
pub(super) fn drain_ready<I: WaveIo>(
    io: &mut I,
    deferred: &mut std::collections::VecDeque<Incoming>,
    wave: &mut Vec<Incoming>,
    width: usize,
    path: &str,
) {
    drain_deferred_matching(deferred, wave, width, path);
    while wave.len() < width {
        match io.try_recv() {
            Some(item) if item.request.path == path => wave.push(item),
            Some(item) => deferred.push_back(item),
            None => break,
        }
    }
}

/// Block until `deadline` for requests with `path`, parking other routes.
pub(super) fn wait_companions<I: WaveIo>(
    io: &mut I,
    deferred: &mut std::collections::VecDeque<Incoming>,
    wave: &mut Vec<Incoming>,
    width: usize,
    path: &str,
    deadline: Instant,
) {
    drain_deferred_matching(deferred, wave, width, path);
    while wave.len() < width {
        if io.now() >= deadline {
            break;
        }
        match io.recv_until(deadline) {
            WaveWake::Item(item) if item.request.path == path => wave.push(item),
            WaveWake::Item(item) => deferred.push_back(item),
            WaveWake::Timeout | WaveWake::Disconnected => break,
        }
    }
}

/// The wave counter is process-wide and only labels request headers; the rank
/// server groups by it and never uses it for ordering.
pub(super) static NEXT_WAVE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub(super) const WAVE_ID_HEADER: &str = "X-Ember-Wave-Id";
pub(super) const WAVE_LANE_HEADER: &str = "X-Ember-Wave-Lane";
pub(super) const WAVE_LANES_HEADER: &str = "X-Ember-Wave-Lanes";
/// Per-request identity the front assigns before it sends the same request to
/// every rank. Ranks mint every client-visible id and wall-clock from it, so
/// the same lane renders identical bytes on every rank. `<unix-seconds-hex>.
/// <token-hex>`, matching `serve::RequestStamp`.
pub(super) const STAMP_HEADER: &str = "X-Ember-Request-Stamp";

/// The front process's boot instant. It keeps a stamp token unique across
/// front restarts; every rank in one process receives the same token.
pub(super) static FRONT_EPOCH_NANOS: std::sync::LazyLock<u64> = std::sync::LazyLock::new(|| {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos().min(u64::MAX as u128) as u64)
        .unwrap_or(0)
});

/// Maximum persistent rank-forward worker threads retained by
/// [`RankForwardPool`]. Covers up to four concurrent 8-rank waves (or eight
/// concurrent 4-rank waves) with zero per-wave OS thread creation; any excess
/// ranks beyond available idle workers still run concurrently via an overflow
/// `std::thread::scope` so `enter_wave` can never deadlock.
const MAX_RANK_FWD_WORKERS: usize = 32;

/// Full idle bitmask for [`RankForwardPool`] (`MAX_RANK_FWD_WORKERS` low bits).
const RANK_FWD_ALL_IDLE_MASK: u64 = (1u64 << MAX_RANK_FWD_WORKERS) - 1;

/// Short caller spin budget when waiting on a single remaining rank worker
/// before parking in the kernel.
const RANK_FWD_CALLER_SPIN_ITERS: usize = 64;

type RankForwardExec = unsafe fn(*const (), usize);
type SlotOutcome<T> = Result<T, Box<dyn std::any::Any + Send>>;
type ReadyWorker = (usize, usize, Option<&'static std::thread::Thread>);

/// # Safety
/// No-op placeholder initializer for stack-allocated [`RankForwardTask`] arrays;
/// never invoked by any worker.
unsafe fn noop_rank_forward_exec(_ctx: *const (), _rank: usize) {}

#[derive(Copy, Clone)]
struct RankForwardTask {
    exec: RankForwardExec,
    ctx: *const (),
    rank: usize,
}

struct RankForwardWorkerSlot {
    task: std::sync::atomic::AtomicPtr<RankForwardTask>,
    thread: std::sync::OnceLock<std::thread::Thread>,
}

impl RankForwardWorkerSlot {
    fn new() -> Self {
        Self {
            task: std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()),
            thread: std::sync::OnceLock::new(),
        }
    }
}

/// Persistent lock-free worker pool for multi-rank HTTP wave forwarding.
///
/// Workers are spawned lazily on first demand and sleep in
/// [`std::thread::park`] at 0% CPU when idle, avoiding `W` OS thread creations
/// and joins on every multi-rank wave.
struct RankForwardPool {
    idle_mask: AtomicU64,
    workers: [RankForwardWorkerSlot; MAX_RANK_FWD_WORKERS],
    #[cfg(test)]
    fail_spawn_mask: AtomicU64,
}

impl RankForwardPool {
    fn new() -> Self {
        Self {
            idle_mask: AtomicU64::new(RANK_FWD_ALL_IDLE_MASK),
            workers: std::array::from_fn(|_| RankForwardWorkerSlot::new()),
            #[cfg(test)]
            fail_spawn_mask: AtomicU64::new(0),
        }
    }

    fn global() -> &'static Self {
        static POOL: std::sync::OnceLock<RankForwardPool> = std::sync::OnceLock::new();
        POOL.get_or_init(RankForwardPool::new)
    }

    /// Atomically claim up to `want` idle workers via one lock-free CAS loop,
    /// returning the bitmask of claimed worker slots.
    #[inline]
    fn claim_idle(&self, want: usize) -> u64 {
        if want == 0 {
            return 0;
        }
        loop {
            let cur = self.idle_mask.load(Ordering::Acquire);
            if cur == 0 {
                return 0;
            }
            let mut take = 0u64;
            let mut avail = cur;
            let mut n = 0usize;
            while avail != 0 && n < want {
                let lsb = avail & avail.wrapping_neg();
                take |= lsb;
                avail ^= lsb;
                n += 1;
            }
            if self
                .idle_mask
                .compare_exchange_weak(cur, cur ^ take, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return take;
            }
        }
    }

    /// Return the thread handle for exclusively claimed slot `idx`, lazily
    /// spawning the persistent worker thread on first use.
    fn ensure_worker_thread(&'static self, idx: usize) -> Option<&'static std::thread::Thread> {
        #[cfg(test)]
        if (self.fail_spawn_mask.load(Ordering::Acquire) & (1u64 << idx)) != 0 {
            return None;
        }
        let slot = &self.workers[idx];
        if let Some(t) = slot.thread.get() {
            return Some(t);
        }
        let bit = 1u64 << idx;
        let handle = std::thread::Builder::new()
            .name(format!("ember-rank-fwd-{idx}"))
            .spawn(move || rank_forward_worker_loop(self, idx, bit))
            .ok()?;
        let t = handle.thread().clone();
        Some(slot.thread.get_or_init(|| t))
    }

    /// Run `f(0)..f(count)` concurrently across claimed persistent pool workers,
    /// any overflow `std::thread::scope` threads (if fewer than `count - 1`
    /// workers were idle or a spawn failed), and the calling thread (rank `0`),
    /// returning outputs in strict rank order `0..count`.
    ///
    /// Every rank `0..count` is guaranteed to execute concurrently (never
    /// serializing two ranks of the same wave), preserving the world-wide
    /// `enter_wave` deadlock-freedom invariant. Panics inside `f(rank)` are
    /// caught and mapped through `on_panic(rank)`; if `on_panic(rank)` itself
    /// panics, every worker still signals completion and restores its idle bit
    /// via RAII drop guards before the panic is re-thrown on the caller.
    fn run_concurrently<T, F, P>(&'static self, count: usize, f: F, on_panic: P) -> Vec<T>
    where
        T: Send,
        F: Fn(usize) -> T + Sync,
        P: Fn(usize) -> T + Sync,
    {
        if count == 0 {
            return Vec::new();
        }
        if count == 1 {
            let val = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(0))) {
                Ok(val) => val,
                Err(_) => on_panic(0),
            };
            return vec![val];
        }

        let want = (count - 1).min(MAX_RANK_FWD_WORKERS);
        let claimed_mask = self.claim_idle(want);

        let mut slot_vec = Vec::with_capacity(count);
        for _ in 0..count {
            slot_vec.push(std::cell::UnsafeCell::new(None));
        }
        let results = SyncResultSlots { slots: slot_vec };
        let env = RankForwardEnv {
            f: &f,
            on_panic: &on_panic,
            results: &results,
        };

        // Resolve all worker handles and populate all stack tasks before
        // publishing any task pointer so `task_storage` is only ever
        // shared-borrowed while workers read from it.
        let mut ready: [ReadyWorker; MAX_RANK_FWD_WORKERS] = [(0, 0, None); MAX_RANK_FWD_WORKERS];
        let mut ready_count = 0usize;
        let mut next_rank = 1usize;
        let mut overflow_ranks: Vec<usize> = Vec::new();
        let mut mask = claimed_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            let bit = 1u64 << idx;
            mask ^= bit;
            let rank = next_rank;
            next_rank += 1;
            if let Some(worker_thread) = self.ensure_worker_thread(idx) {
                ready[ready_count] = (idx, rank, Some(worker_thread));
                ready_count += 1;
            } else {
                self.idle_mask.fetch_or(bit, Ordering::Release);
                overflow_ranks.push(rank);
            }
        }

        let ctx = RankForwardCtx {
            run: run_rank_trampoline::<T, F, P>,
            env: (&env as *const RankForwardEnv<'_, T, F, P>).cast::<()>(),
            remaining: AtomicUsize::new(ready_count),
            caller: std::thread::current(),
        };
        let mut task_storage = [RankForwardTask {
            exec: noop_rank_forward_exec,
            ctx: std::ptr::null(),
            rank: 0,
        }; MAX_RANK_FWD_WORKERS];
        let ctx_ptr = (&ctx as *const RankForwardCtx).cast::<()>();
        for (task_slot, &(_, rank, _)) in task_storage
            .iter_mut()
            .zip(ready[..ready_count].iter())
        {
            *task_slot = RankForwardTask {
                exec: exec_rank_forward_worker,
                ctx: ctx_ptr,
                rank,
            };
        }
        let tasks = &task_storage[..ready_count];

        // Construct `WaitGuard` strictly BEFORE publishing the first task
        // pointer to any worker so unwinding can never drop `task_storage`,
        // `ctx`, `env`, or `results` while a worker still references them.
        let guard = RankForwardWaitGuard {
            remaining: &ctx.remaining,
        };

        for (i, &(idx, _, worker_thread)) in ready[..ready_count].iter().enumerate() {
            let worker_thread = worker_thread.expect("ready worker handle");
            let task_ptr = (&tasks[i] as *const RankForwardTask).cast_mut();
            self.workers[idx].task.store(task_ptr, Ordering::Release);
            worker_thread.unpark();
        }

        if next_rank < count || !overflow_ranks.is_empty() {
            std::thread::scope(|scope| {
                for &rank in &overflow_ranks {
                    let f = &f;
                    let on_panic = &on_panic;
                    let results = &results;
                    scope.spawn(move || {
                        // SAFETY: `results` outlives `scope`, and `rank` is
                        // uniquely assigned to this overflow thread.
                        unsafe {
                            run_rank_into_slot(f, on_panic, results, rank);
                        }
                    });
                }
                for rank in next_rank..count {
                    let f = &f;
                    let on_panic = &on_panic;
                    let results = &results;
                    scope.spawn(move || {
                        // SAFETY: `results` outlives `scope`, and `rank` is
                        // uniquely assigned to this overflow thread.
                        unsafe {
                            run_rank_into_slot(f, on_panic, results, rank);
                        }
                    });
                }
                // Run rank 0 inline AFTER every peer rank has been dispatched
                // or spawned so `enter_wave` never deadlocks.
                // SAFETY: `rank == 0` is uniquely owned by the calling thread.
                unsafe {
                    run_rank_into_slot(&f, &on_panic, &results, 0);
                }
            });
        } else {
            // SAFETY: `rank == 0` is uniquely owned by the calling thread.
            unsafe {
                run_rank_into_slot(&f, &on_panic, &results, 0);
            }
        }

        drop(guard);

        let mut out = Vec::with_capacity(count);
        let mut first_panic: Option<Box<dyn std::any::Any + Send>> = None;
        for cell in results.slots {
            match cell
                .into_inner()
                .expect("every rank 0..count must be executed once")
            {
                Ok(val) => out.push(val),
                Err(payload) => {
                    if first_panic.is_none() {
                        first_panic = Some(payload);
                    }
                }
            }
        }
        if let Some(payload) = first_panic {
            std::panic::resume_unwind(payload);
        }
        out
    }
}

/// Disjoint per-rank output cells written once by each rank's owning thread and
/// read by the caller strictly after `WaitGuard` (`Acquire`) and any overflow
/// scope join complete.
struct SyncResultSlots<T> {
    slots: Vec<std::cell::UnsafeCell<Option<SlotOutcome<T>>>>,
}

// SAFETY: Every slot `0..slots.len()` is written at most once by the unique
// thread assigned that rank; the caller reads `slots` only after all workers
// synchronize via `remaining == 0` (`Acquire`) and all overflow threads join.
unsafe impl<T: Send> Sync for SyncResultSlots<T> {}
// SAFETY: Moving `SyncResultSlots<T>` transfers exclusive ownership of all
// `Option<Result<T, Box<dyn Any + Send>>>` elements, each of which is `Send`
// whenever `T: Send`.
unsafe impl<T: Send> Send for SyncResultSlots<T> {}

struct RankForwardEnv<'a, T, F, P> {
    f: &'a F,
    on_panic: &'a P,
    results: &'a SyncResultSlots<T>,
}

struct RankForwardCtx {
    run: unsafe fn(*const (), usize),
    env: *const (),
    remaining: AtomicUsize,
    caller: std::thread::Thread,
}

// SAFETY: `RankForwardCtx` is pinned on the caller's stack by
// `RankForwardWaitGuard` until `remaining == 0` (`Acquire`), and `env` points
// to a live `RankForwardEnv` whose `F`, `P`, and `SyncResultSlots<T>` are
// `Sync`.
unsafe impl Sync for RankForwardCtx {}

/// RAII worker completion guard ensuring `remaining.fetch_sub(1, AcqRel)` and
/// `caller.unpark()` always run before the worker leaves `exec`, even on
/// unexpected unwind.
struct WorkerDoneGuard<'a> {
    remaining: &'a AtomicUsize,
    caller: std::thread::Thread,
}

impl Drop for WorkerDoneGuard<'_> {
    fn drop(&mut self) {
        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.caller.unpark();
        }
    }
}

/// RAII bit-release guard ensuring a persistent worker always restores its bit
/// in `pool.idle_mask` strictly after `exec` finishes (including on unwind).
struct WorkerBitGuard {
    pool: &'static RankForwardPool,
    bit: u64,
}

impl Drop for WorkerBitGuard {
    fn drop(&mut self) {
        self.pool.idle_mask.fetch_or(self.bit, Ordering::Release);
    }
}

/// Caller drop guard that unconditionally blocks until every dispatched pool
/// worker has finished referencing caller-stack memory.
struct RankForwardWaitGuard<'a> {
    remaining: &'a AtomicUsize,
}

impl Drop for RankForwardWaitGuard<'_> {
    fn drop(&mut self) {
        wait_for_zero_ranks(self.remaining);
    }
}

#[inline]
fn wait_for_zero_ranks(counter: &AtomicUsize) {
    let cur = counter.load(Ordering::Acquire);
    if cur == 0 {
        return;
    }
    if cur == 1 {
        for _ in 0..RANK_FWD_CALLER_SPIN_ITERS {
            if counter.load(Ordering::Acquire) == 0 {
                return;
            }
            std::hint::spin_loop();
        }
    }
    while counter.load(Ordering::Acquire) != 0 {
        std::thread::park();
    }
}

/// # Safety
/// `rank` must be `< results.slots.len()` and uniquely owned by the calling
/// thread until completion synchronization.
unsafe fn run_rank_into_slot<T, F, P>(
    f: &F,
    on_panic: &P,
    results: &SyncResultSlots<T>,
    rank: usize,
) where
    T: Send,
    F: Fn(usize) -> T + Sync,
    P: Fn(usize) -> T + Sync,
{
    let outcome = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(rank))) {
        Ok(val) => Ok(val),
        Err(panic_payload) => {
            // Isolate dropping the original panic payload so a panicking custom
            // payload `Drop` cannot skip `on_panic` or unwind the worker.
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                drop(panic_payload);
            }));
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| on_panic(rank)))
        }
    };
    // SAFETY: Caller guarantees `rank < results.slots.len()` is uniquely owned
    // by this thread until `remaining == 0` (`Acquire`) / overflow join.
    unsafe {
        *results.slots[rank].get() = Some(outcome);
    }
}

/// # Safety
/// `env_ptr` must point to a live `RankForwardEnv<T, F, P>` pinned until
/// completion, and `rank` must be uniquely assigned to this worker.
unsafe fn run_rank_trampoline<T, F, P>(env_ptr: *const (), rank: usize)
where
    T: Send,
    F: Fn(usize) -> T + Sync,
    P: Fn(usize) -> T + Sync,
{
    // SAFETY: Caller guarantees `env_ptr` points to a live `RankForwardEnv`.
    let env = unsafe { &*(env_ptr as *const RankForwardEnv<'_, T, F, P>) };
    // SAFETY: `rank` is uniquely assigned to this thread.
    unsafe {
        run_rank_into_slot(env.f, env.on_panic, env.results, rank);
    }
}

/// # Safety
/// `ctx_ptr` must point to a live [`RankForwardCtx`] pinned on the caller's
/// stack behind [`RankForwardWaitGuard`] until `remaining == 0`.
unsafe fn exec_rank_forward_worker(ctx_ptr: *const (), rank: usize) {
    // SAFETY: Caller pinned `RankForwardCtx` on its stack until `remaining == 0`.
    let ctx = unsafe { &*(ctx_ptr as *const RankForwardCtx) };
    // Clone `caller` before touching `remaining` so `_done` never dereferences
    // `ctx` after decrementing `remaining`.
    let _done = WorkerDoneGuard {
        remaining: &ctx.remaining,
        caller: ctx.caller.clone(),
    };
    // SAFETY: `ctx.env` stays live until `_done` drops (`remaining == 0`), and
    // `rank` is uniquely assigned to this worker.
    unsafe {
        (ctx.run)(ctx.env, rank);
    }
}

/// Persistent worker loop. Sleeps in [`std::thread::park`] at 0% CPU when idle,
/// executes dispatched tasks under unwind protection, and restores its idle bit
/// via [`WorkerBitGuard`] strictly after `exec` completes.
fn rank_forward_worker_loop(pool: &'static RankForwardPool, idx: usize, bit: u64) {
    let slot = &pool.workers[idx];
    loop {
        let ptr = slot.task.load(Ordering::Acquire);
        if ptr.is_null() {
            std::thread::park();
            continue;
        }
        // Clear `slot.task` while `bit` is still 0 (exclusive ownership).
        slot.task.store(std::ptr::null_mut(), Ordering::Relaxed);

        // Release `bit` back to `idle_mask` strictly after `exec` (and its
        // `WorkerDoneGuard`) completes, even on an unexpected unwind.
        let _release_bit = WorkerBitGuard { pool, bit };

        // SAFETY: `ptr` points to a live caller-stack `RankForwardTask` pinned
        // by `RankForwardWaitGuard` until `exec` decrements `remaining` to 0.
        let (exec, ctx, rank) = unsafe {
            let task = &*ptr;
            (task.exec, task.ctx, task.rank)
        };
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: `ctx` and `rank` remain valid until `exec`'s
            // `WorkerDoneGuard` drops.
            unsafe {
                exec(ctx, rank);
            }
        }));
        drop(_release_bit);
    }
}

fn run_ranks_concurrently<T, F, P>(count: usize, f: F, on_panic: P) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync,
    P: Fn(usize) -> T + Sync,
{
    RankForwardPool::global().run_concurrently(count, f, on_panic)
}

/// Interruptible stop signal and event-driven client-disconnect watcher for a
/// continuous cohort. On Linux, uses a non-blocking `eventfd(2)` with `epoll(7)`
/// (`EPOLLRDHUP`) — falling back to `poll(2)` if `epoll` setup fails — so the
/// watcher sleeps with zero periodic wakeups, `O(1)` per-event dispatch, and
/// immediate detection of both client disconnects and cohort completion.
struct CancelWatch {
    stopped: Mutex<bool>,
    wake: std::sync::Condvar,
    #[cfg(target_os = "linux")]
    wake_fd: Option<std::os::fd::OwnedFd>,
    #[cfg(test)]
    before_wait: Option<std::sync::mpsc::Sender<()>>,
}

#[cfg(target_os = "linux")]
fn make_wake_fd() -> Option<std::os::fd::OwnedFd> {
    use std::os::fd::FromRawFd;
    // SAFETY: `eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK)` takes no pointers and
    // returns a fresh file descriptor or `-1` on error.
    let fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
    if fd < 0 {
        return None;
    }
    // SAFETY: `fd >= 0` is a fresh, valid, exclusively owned file descriptor
    // returned by `eventfd` and transferred immediately into `OwnedFd`.
    Some(unsafe { std::os::fd::OwnedFd::from_raw_fd(fd) })
}

impl CancelWatch {
    fn new() -> Self {
        Self {
            stopped: Mutex::new(false),
            wake: std::sync::Condvar::new(),
            #[cfg(target_os = "linux")]
            wake_fd: make_wake_fd(),
            #[cfg(test)]
            before_wait: None,
        }
    }

    fn is_stopped(&self) -> bool {
        *self
            .stopped
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn stop(&self) {
        let mut stopped = self
            .stopped
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !*stopped {
            *stopped = true;
            self.wake.notify_all();
            #[cfg(target_os = "linux")]
            if let Some(ref wake_fd) = self.wake_fd {
                use std::os::fd::AsRawFd;
                let inc = 1u64.to_ne_bytes();
                loop {
                    // SAFETY: `wake_fd` is a live owned non-blocking eventfd for
                    // the duration of `&self`, and `inc` is a valid 8-byte buffer.
                    // Any `EAGAIN` (counter saturated) is safely ignored because
                    // `*stopped = true` is already committed under `self.stopped`
                    // and `wake_fd` is already readable.
                    let n = unsafe {
                        libc::write(wake_fd.as_raw_fd(), inc.as_ptr().cast(), inc.len())
                    };
                    if n >= 0
                        || std::io::Error::last_os_error().kind()
                            != std::io::ErrorKind::Interrupted
                    {
                        break;
                    }
                }
            }
        }
    }

    #[cfg(test)]
    fn signal_before_wait(&self) {
        if let Some(ready) = &self.before_wait {
            let _ = ready.send(());
        }
    }

    /// Wait up to `timeout` for a stop signal; returns `true` once stopped.
    fn wait_stop(&self, timeout: Duration) -> bool {
        let guard = self
            .stopped
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *guard {
            return true;
        }
        #[cfg(test)]
        self.signal_before_wait(); // Still holding `stopped`; stop cannot beat this wait.
        let (guard, _) = self
            .wake
            .wait_timeout_while(guard, timeout, |stopped| !*stopped)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard
    }

    #[cfg(target_os = "linux")]
    fn watch_disconnects_poll(
        &self,
        wake_fd: &std::os::fd::OwnedFd,
        mut active: Vec<(usize, &TcpStream)>,
        on_disconnect: &mut impl FnMut(usize),
    ) {
        use std::os::fd::AsRawFd;
        let mut pollfds: Vec<libc::pollfd> = Vec::with_capacity(active.len() + 1);
        while !active.is_empty() && !self.is_stopped() {
            pollfds.clear();
            pollfds.push(libc::pollfd {
                fd: wake_fd.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            });
            for &(_, stream) in &active {
                pollfds.push(libc::pollfd {
                    fd: stream.as_raw_fd(),
                    events: libc::POLLRDHUP,
                    revents: 0,
                });
            }
            #[cfg(test)]
            self.signal_before_wait(); // Past the stop check, with wake_fd in pollfds.
            // SAFETY: `pollfds` is a contiguous initialized slice of
            // `pollfds.len()` entries referencing `wake_fd` and `watched`
            // sockets that all outlive this call.
            let rc =
                unsafe { libc::poll(pollfds.as_mut_ptr(), pollfds.len() as libc::nfds_t, -1) };
            if rc < 0 {
                if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                break;
            }
            if self.is_stopped() || pollfds[0].revents != 0 {
                break;
            }
            for idx in (0..active.len()).rev() {
                if self.is_stopped() {
                    return;
                }
                let revents = pollfds[idx + 1].revents;
                if revents != 0
                    && ((revents
                        & (libc::POLLRDHUP | libc::POLLHUP | libc::POLLERR | libc::POLLNVAL))
                        != 0
                        || peer_closed(active[idx].1))
                {
                    let (lane, _) = active.swap_remove(idx);
                    on_disconnect(lane);
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    fn watch_disconnects_linux_entries(
        &self,
        wake_fd: &std::os::fd::OwnedFd,
        entries: Vec<(usize, &TcpStream)>,
        on_disconnect: &mut impl FnMut(usize),
    ) {
        use std::os::fd::{AsRawFd, FromRawFd};

        const WAKE_TOKEN: u64 = u64::MAX;
        const EPOLL_BATCH: usize = 64;

        let mut active: Vec<Option<(usize, &TcpStream)>> =
            entries.into_iter().map(Some).collect();
        if active.is_empty() || self.is_stopped() {
            return;
        }

        // SAFETY: `epoll_create1(EPOLL_CLOEXEC)` takes no pointers and returns
        // a fresh epoll file descriptor or `-1` on error.
        let raw_epfd = unsafe { libc::epoll_create1(libc::EPOLL_CLOEXEC) };
        let epfd = if raw_epfd >= 0 {
            // SAFETY: `raw_epfd >= 0` is a fresh, valid, exclusively owned
            // epoll file descriptor transferred immediately into `OwnedFd`.
            Some(unsafe { std::os::fd::OwnedFd::from_raw_fd(raw_epfd) })
        } else {
            None
        };

        let mut epoll_ready = false;
        if let Some(ref epfd) = epfd {
            let mut wake_ev = libc::epoll_event {
                events: libc::EPOLLIN as u32,
                u64: WAKE_TOKEN,
            };
            // SAFETY: `epfd` and `wake_fd` are live owned descriptors and
            // `&mut wake_ev` points to a valid initialized `epoll_event`.
            let added_wake = unsafe {
                libc::epoll_ctl(
                    epfd.as_raw_fd(),
                    libc::EPOLL_CTL_ADD,
                    wake_fd.as_raw_fd(),
                    &mut wake_ev,
                )
            } == 0;
            if added_wake {
                let mut all_added = true;
                for (slot, entry) in active.iter().enumerate() {
                    let Some(&(_, stream)) = entry.as_ref() else {
                        continue;
                    };
                    // Register `EPOLLRDHUP` only (never `EPOLLIN`) so unread
                    // trailing/pipelined client bytes never wake the watcher.
                    let mut ev = libc::epoll_event {
                        events: libc::EPOLLRDHUP as u32,
                        u64: slot as u64,
                    };
                    // SAFETY: `epfd` is a live owned epoll fd, `stream` borrows
                    // a live socket for the entire call, and `&mut ev` points
                    // to a valid initialized `epoll_event`.
                    if unsafe {
                        libc::epoll_ctl(
                            epfd.as_raw_fd(),
                            libc::EPOLL_CTL_ADD,
                            stream.as_raw_fd(),
                            &mut ev,
                        )
                    } != 0
                    {
                        all_added = false;
                        break;
                    }
                }
                epoll_ready = all_added;
            }
        }

        if let (true, Some(epfd)) = (epoll_ready, epfd) {
            let mut remaining = active.len();
            let mut events = [libc::epoll_event { events: 0, u64: 0 }; EPOLL_BATCH];
            let mut ready_slots = [0usize; EPOLL_BATCH];
            while remaining > 0 && !self.is_stopped() {
                #[cfg(test)]
                self.signal_before_wait(); // Past the stop check, with wake_fd in epfd.
                // SAFETY: `epfd` is a live owned epoll fd and `events` is a
                // contiguous initialized stack buffer of `EPOLL_BATCH` entries.
                let rc = unsafe {
                    libc::epoll_wait(
                        epfd.as_raw_fd(),
                        events.as_mut_ptr(),
                        events.len() as libc::c_int,
                        -1,
                    )
                };
                if rc < 0 {
                    if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    break;
                }
                let n = (rc as usize).min(events.len());
                if self.is_stopped() || events[..n].iter().any(|ev| ev.u64 == WAKE_TOKEN) {
                    break;
                }
                let mut ready_len = 0usize;
                for ev in &events[..n] {
                    let slot = ev.u64 as usize;
                    let Some(&(_, stream)) = active.get(slot).and_then(Option::as_ref) else {
                        continue;
                    };
                    let disconnect_flag =
                        (ev.events & (libc::EPOLLRDHUP | libc::EPOLLHUP | libc::EPOLLERR) as u32)
                            != 0;
                    if disconnect_flag || peer_closed(stream) {
                        ready_slots[ready_len] = slot;
                        ready_len += 1;
                    }
                }
                // Deliver same-batch disconnects in deterministic reverse-slot
                // order (matching the legacy `poll(2)` reverse scan) and
                // re-check `self.is_stopped()` before every callback so a stop
                // landing mid-batch or alongside >64 ready disconnects never
                // fires additional callbacks.
                ready_slots[..ready_len].sort_unstable_by(|a, b| b.cmp(a));
                for &slot in &ready_slots[..ready_len] {
                    if self.is_stopped() {
                        return;
                    }
                    let Some((lane, stream)) = active[slot] else {
                        continue;
                    };
                    // SAFETY: `epfd` and `stream` are live descriptors;
                    // deleting from `epfd` before clearing prevents spurious
                    // re-delivery on subsequent wakeups.
                    let _ = unsafe {
                        libc::epoll_ctl(
                            epfd.as_raw_fd(),
                            libc::EPOLL_CTL_DEL,
                            stream.as_raw_fd(),
                            std::ptr::null_mut(),
                        )
                    };
                    active[slot] = None;
                    remaining -= 1;
                    on_disconnect(lane);
                }
            }
            return;
        }

        // `epfd` was dropped on the `else` branch above; fall back cleanly to
        // `poll(2)` over the remaining live sockets (e.g. if `epoll_create1`
        // failed or `epoll_ctl(ADD)` returned `EEXIST` on a duplicate raw fd).
        let poll_active: Vec<(usize, &TcpStream)> = active.into_iter().flatten().collect();
        self.watch_disconnects_poll(wake_fd, poll_active, on_disconnect);
    }

    /// Watch `watched` client sockets until [`Self::stop`] is called or every
    /// lane has disconnected, invoking `on_disconnect(lane)` once per closed
    /// client socket.
    fn watch_disconnects(
        &self,
        watched: &[(usize, TcpStream)],
        mut on_disconnect: impl FnMut(usize),
    ) {
        if watched.is_empty() || self.is_stopped() {
            return;
        }
        #[cfg(target_os = "linux")]
        if let Some(ref wake_fd) = self.wake_fd {
            let mut active: Vec<(usize, &TcpStream)> = Vec::with_capacity(watched.len());
            for (lane, stream) in watched {
                if self.is_stopped() {
                    return;
                }
                if peer_closed(stream) {
                    on_disconnect(*lane);
                } else {
                    active.push((*lane, stream));
                }
            }
            if active.is_empty() || self.is_stopped() {
                return;
            }
            self.watch_disconnects_linux_entries(wake_fd, active, &mut on_disconnect);
            return;
        }
        let mut active: Vec<(usize, &TcpStream)> = watched
            .iter()
            .map(|(lane, stream)| (*lane, stream))
            .collect();
        while !active.is_empty() && !self.is_stopped() {
            for idx in (0..active.len()).rev() {
                if self.is_stopped() {
                    return;
                }
                if peer_closed(active[idx].1) {
                    let (lane, _) = active.swap_remove(idx);
                    on_disconnect(lane);
                }
            }
            if active.is_empty() || self.wait_stop(Duration::from_millis(5)) {
                break;
            }
        }
    }
}

/// Ensures [`CancelWatch::stop`] runs before the enclosing `thread::scope`
/// joins the watcher thread, including on early returns or panics.
struct CancelWatchGuard<'a>(&'a CancelWatch);

impl Drop for CancelWatchGuard<'_> {
    fn drop(&mut self) {
        self.0.stop();
    }
}

fn current_stamp_pair() -> (u64, u64) {
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    (created, *FRONT_EPOCH_NANOS)
}

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

#[inline]
fn write_hex_trimmed(mut value: u64, dst: &mut [u8]) -> usize {
    let mut tmp = [0u8; 16];
    let mut pos = 16;
    loop {
        pos -= 1;
        tmp[pos] = HEX_LOWER[(value & 0xf) as usize];
        value >>= 4;
        if value == 0 {
            break;
        }
    }
    let len = 16 - pos;
    dst[..len].copy_from_slice(&tmp[pos..]);
    len
}

#[inline]
fn write_hex_fixed<const N: usize>(mut value: u64, dst: &mut [u8]) {
    for byte in dst[..N].iter_mut().rev() {
        *byte = HEX_LOWER[(value & 0xf) as usize];
        value >>= 4;
    }
}

/// Wave-wide stamp prefix `{created:x}.{epoch:x}{wave_id:016x}` pre-formatted
/// once on the stack (max 49 ASCII bytes) and reused across every lane.
struct StampPrefix {
    buf: [u8; 64],
    len: usize,
}

impl StampPrefix {
    #[inline]
    fn new(created: u64, epoch: u64, wave_id: u64) -> Self {
        let mut buf = [0u8; 64];
        let mut len = write_hex_trimmed(created, &mut buf);
        buf[len] = b'.';
        len += 1;
        len += write_hex_trimmed(epoch, &mut buf[len..]);
        write_hex_fixed::<16>(wave_id, &mut buf[len..len + 16]);
        len += 16;
        Self { buf, len }
    }

    #[inline]
    fn format_lane(&self, lane: usize) -> String {
        let lane_u64 = lane as u64;
        let mut lane_buf = [0u8; 16];
        let lane_len = if lane_u64 <= u64::from(u32::MAX) {
            write_hex_fixed::<8>(lane_u64, &mut lane_buf[..8]);
            8
        } else {
            write_hex_trimmed(lane_u64, &mut lane_buf)
        };
        let mut bytes = Vec::with_capacity(self.len + lane_len);
        bytes.extend_from_slice(&self.buf[..self.len]);
        bytes.extend_from_slice(&lane_buf[..lane_len]);
        // SAFETY: `self.buf[..self.len]` and `lane_buf[..lane_len]` contain
        // strictly ASCII hex digits (`0-9`, `a-f`) and `.`, which are valid UTF-8.
        unsafe { String::from_utf8_unchecked(bytes) }
    }
}

fn format_stamp(created: u64, epoch: u64, wave_id: u64, lane: usize) -> String {
    StampPrefix::new(created, epoch, wave_id).format_lane(lane)
}

/// Mint one wave's canonical stamp strings without cloning any request body.
pub(super) fn make_wave_stamps(lanes: usize, wave_id: u64) -> Vec<String> {
    let (created, epoch) = current_stamp_pair();
    let prefix = StampPrefix::new(created, epoch, wave_id);
    (0..lanes).map(|lane| prefix.format_lane(lane)).collect()
}

/// Put the front's canonical stamp onto `request` in place without cloning its body.
pub(super) fn stamp_single_request(request: &mut Request, wave_id: u64, lane: usize) {
    let (created, epoch) = current_stamp_pair();
    let stamp = format_stamp(created, epoch, wave_id, lane);
    request
        .headers
        .retain(|(name, _)| !name.eq_ignore_ascii_case(STAMP_HEADER));
    request.headers.push((STAMP_HEADER.into(), stamp));
}

/// Stamp every lane of `wave` in place and mirror the stamp into its capture,
/// without cloning any request body.
pub(super) fn stamp_wave_requests(wave: &mut [Incoming], wave_id: u64) {
    let (created, epoch) = current_stamp_pair();
    let prefix = StampPrefix::new(created, epoch, wave_id);
    for (lane, item) in wave.iter_mut().enumerate() {
        let stamp = prefix.format_lane(lane);
        item.request
            .headers
            .retain(|(name, _)| !name.eq_ignore_ascii_case(STAMP_HEADER));
        if let Some(capture) = item.capture.as_mut() {
            capture.set_stamp(Some(stamp.as_str()));
        }
        item.request.headers.push((STAMP_HEADER.into(), stamp));
    }
}

/// Lazily allocate a cold per-lane side-table vector on its first `Some` write
/// so clean agreeing waves perform zero heap allocations for error buffers.
#[inline]
fn set_lazy_lane_slot<T>(slots: &mut Vec<Option<T>>, lanes: usize, lane: usize, value: T) {
    if slots.is_empty() {
        slots.resize_with(lanes, || None);
    }
    slots[lane] = Some(value);
}

/// Send one wave to every rank, compare the responses, and publish rank 0's
/// bytes only when the world agrees.
///
/// Each rank receives every request before any response is read, in lane order,
/// and with the wave headers the rank dispatch loop uses to hold the set. A
/// rank that cannot answer, a body that disagrees across ranks, or a successful
/// wave whose completion-record digests differ aborts the world and answers
/// every client in the wave with 502: no text from any lane may be published
/// when the world is unproven.
///
/// A **request-level** failure is different: every rank answered the same
/// non-200 status with the same body (for example one prompt the sampler
/// refuses). That lane keeps its own error response, its siblings publish their
/// own bodies, and the world stays up. Such a wave has no completion-record
/// witness to compare, because the failed lane was never published.
pub(super) fn dispatch_wave(mut wave: Vec<Incoming>, ports: &[u16], world: &RankWorld) -> anyhow::Result<()> {
    // Only the shapes `relays_stream` names relay SSE. Every other lane that
    // asked to stream is rewritten to one whole-body answer before any rank
    // sees it.
    wave.retain_mut(|item| {
        if let Err(e) = prepare_rank_request(&mut item.request, world, item.capture.as_mut()) {
            write_json_error(&mut item.stream, 400, "bad_request", &e);
            return false;
        }
        true
    });
    if wave.is_empty() {
        return Ok(());
    }
    // A wave with any relayed streaming lane must send its SSE frames as they
    // arrive; a buffered-only wave keeps the whole-body compare below.
    if wave.iter().any(|item| item.request.relays_stream()) {
        return dispatch_stream_wave(wave, ports, world);
    }
    let wave_id = NEXT_WAVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let _forget = ForgetWaveOnDrop(world, wave_id);
    let wave_start = Instant::now();
    stamp_wave_requests(&mut wave, wave_id);
    let lanes = wave.len();
    let per_rank: Vec<Result<Vec<Response>, (usize, String)>> = {
        let request_refs: Vec<&Request> = wave.iter().map(|item| &item.request).collect();
        run_ranks_concurrently(
            ports.len(),
            |rank| send_wave(ports[rank], &request_refs, wave_id).map_err(|error| (rank, error)),
            |_| Err((0, "rank forward thread panicked".to_string())),
        )
    };
    let send_us = wave_start.elapsed().as_micros();
    let mut responses = Vec::with_capacity(per_rank.len());
    for entry in per_rank {
        match entry {
            Ok(rank_responses) => responses.push(rank_responses),
            Err((rank, error)) => {
                world.abort(rank, format!("rank request failed: {error}"));
                publish_aborted_wave(
                    &mut wave,
                    "rank_world_aborted",
                    &format!("rank {rank} did not answer: {error}; no text was published"),
                );
                return Ok(());
            }
        }
    }
    let verify_start = Instant::now();
    if responses
        .iter()
        .any(|rank_responses| rank_responses.len() != lanes)
    {
        world.abort(0, "a rank answered fewer requests than its wave carried");
        publish_aborted_wave(
            &mut wave,
            "rank_world_aborted",
            "a rank answered fewer requests than its wave carried; no text was published",
        );
        return Ok(());
    }
    let all_ok = wave.iter().all(|item| item.request.is_generation())
        && responses
            .iter()
            .all(|rank_responses| rank_responses.iter().all(|response| response.status == 200));
    // A wave-scoped failure record may replace the abort only when no lane on
    // any rank was answered 200: the record's guarantee is that no lane
    // launched. A 200 anywhere keeps the terminal abort path.
    let any_200 = responses
        .iter()
        .any(|rank_responses| rank_responses.iter().any(|response| response.status == 200));
    let mut unverified: Vec<Option<(usize, String)>> = Vec::new();
    for lane in 0..lanes {
        let first = &responses[0][lane];
        match compare_lane(
            first,
            responses
                .iter()
                .skip(1)
                .enumerate()
                .map(|(index, rank_responses)| (index + 1, &rank_responses[lane])),
            false,
        ) {
            LaneComparison::Agree => {}
            LaneComparison::Differs { ranks } => {
                // The wave rule has one cohort-wide record witness, so the
                // first differing rank names the divergence; every rank's row
                // is covered by the digest comparison.
                let (rank, path) = ranks.first().expect("a differing lane has a rank");
                let rank = *rank;
                let path = path.clone();
                let response = &responses[rank][lane];
                let message = format!(
                    "rank {rank} disagreed with rank 0 on wave lane {lane}; no text was \
                     published"
                );
                if let Some(reason) = recorded_wave_failure(world, wave_id, any_200) {
                    serve_err!(
                        "[  warn  ] Rank wave failed.  rank {rank} wave lane {lane} differs at \
                         {path} (status {} vs {}); the ranks recorded a pre-launch failure for \
                         wave {wave_id}, so only that wave fails: {reason}",
                        response.status,
                        first.status
                    );
                    publish_wave_failure(&mut wave, &reason);
                    return Ok(());
                }
                match classify_disagreement(ports, world, all_ok, false) {
                    Disagreement::MetadataOnly(witness) => {
                        serve_err!(
                            "[  warn  ] Rank diverge.  rank {rank} wave lane {lane} differs at \
                             {path}; every rank agrees on record digest {} (frame {}), so the \
                             device state is consistent; the world stays up and the request gets \
                             its typed 502",
                            &witness.digest[..witness.digest.len().min(16)],
                            witness.frame
                        );
                        publish_wave_error(&mut wave, "rank_world_disagrees", &message);
                    }
                    Disagreement::WitnessFailure(failure) => {
                        serve_err!(
                            "[  FAIL  ] Rank abort.  rank {rank} wave lane {lane} differs at \
                             {path}; no consistent completion record: {}; the world is aborted",
                            failure.message()
                        );
                        publish_aborted_wave(&mut wave, failure.kind(), failure.message());
                    }
                    Disagreement::Abort => {
                        serve_err!(
                            "[  FAIL  ] Rank abort.  rank {rank} wave lane {lane} differs at \
                             {path} (status {} vs {}); nothing was published but the device state \
                             is unproven; the world is aborted",
                            response.status,
                            first.status
                        );
                        world.abort(
                            rank,
                            format!(
                                "rank {rank} response for wave lane {lane} disagrees with rank 0 \
                                 at {path} (status {} vs {}, {} vs {} bytes)",
                                response.status,
                                first.status,
                                response.body().len(),
                                first.body().len()
                            ),
                        );
                        publish_aborted_wave(&mut wave, "rank_world_disagrees", &message);
                    }
                }
                return Ok(());
            }
            LaneComparison::Undecodable { rank, site } => {
                serve_err!(
                    "[  warn  ] Rank unverified.  rank {rank} wave lane {lane} at {site}; the \
                     body has no decoded form, so the comparison proves no content difference; \
                     the world stays up (unverified={})",
                    note_unverified_body()
                );
                set_lazy_lane_slot(&mut unverified, lanes, lane, (rank, site));
            }
        }
    }
    let verify_us = verify_start.elapsed().as_micros();
    let digest_start = Instant::now();
    // A generation's claim is its completion record, not only its JSON. Read
    // each rank's live table once for the whole wave: every lane committed in
    // the same decode step, so one digest per rank is the correct witness.
    //
    // Only a wave where every lane succeeded gets that witness. A per-lane
    // failure (a prompt the sampler refuses) is answered as a 500 on its own
    // socket; the table's row for that lane is not a publication, and its
    // contents need not match across ranks. Requiring agreement there made one
    // bad prompt abort every rank after the front had already answered its
    // siblings.
    if responses[0].iter().all(|response| response.status == 200) {
        // A record *read* failure may answer only this wave when every lane
        // answered 200 and the bodies agreed: no lane then ran work its peers
        // did not run, so the failure is the read's, not the device's. An
        // undecodable body leaves that guarantee unproven and keeps the abort.
        let wave_scoped = all_ok && unverified.iter().all(Option::is_none);
        match record_witness(ports, world, wave_scoped) {
            Ok(witness) => serve_out!(
                "[    OK    ] Rank records.  {} ranks agree on digest {} (frame {}, {} wave lanes, {} bytes of JSON)",
                witness.ranks,
                &witness.digest[..witness.digest.len().min(16)],
                witness.frame,
                lanes,
                responses[0][0].body().len()
            ),
            Err(failure) if failure.is_wave_failed() => {
                serve_err!(
                    "[  warn  ] Rank wave failed.  every wave lane's body agreed, but the \
                     completion-record read failed: {}; only this wave fails and the world \
                     stays up",
                    failure.message()
                );
                publish_wave_failure(&mut wave, failure.message());
                return Ok(());
            }
            Err(failure) => {
                publish_aborted_wave(&mut wave, failure.kind(), failure.message());
                return Ok(());
            }
        }
    }
    let digest_us = digest_start.elapsed().as_micros();
    let publish_start = Instant::now();
    // Publish each rank-0 response verbatim, in the wave's lane order. A lane
    // whose bodies could not be compared gets one typed 502 instead: it has no
    // proof of agreement, but that is not a content difference and the world
    // stays up.
    for (lane, (item, response)) in wave.iter_mut().zip(responses[0].iter()).enumerate() {
        if let Some((rank, _)) = unverified.get(lane).and_then(Option::as_ref) {
            write_json_error(
                &mut item.stream,
                502,
                "rank_world_unverified",
                &format!(
                    "rank {rank} body on wave lane {lane} could not be compared with rank 0; \
                     no text was published"
                ),
            );
            super::client_capture::mark(item, "world_unverified", false);
            continue;
        }
        if item.stream.write_all(&response.raw).is_err() {
            super::client_capture::client_gone(item);
            continue;
        }
        if item.stream.flush().is_err() {
            super::client_capture::client_gone(item);
            continue;
        }
        super::client_capture::mark(
            item,
            if response.status == 200 {
                "complete"
            } else {
                "rank_error"
            },
            response.status == 200,
        );
    }
    if trace_wave_enabled() {
        serve_err!(
            "[ wave ] id {wave_id} lanes {lanes} send_us {send_us} verify_us {verify_us} \
             digest_us {digest_us} publish_us {}",
            publish_start.elapsed().as_micros()
        );
    }
    Ok(())
}

pub(super) struct ForgetCanceledOnDrop<'a>(&'a crate::continuous::WorldAdmission, u64);

impl Drop for ForgetCanceledOnDrop<'_> {
    fn drop(&mut self) {
        self.0.forget_wave(self.1);
    }
}

/// Drop a retired wave's failure record when its dispatch ends.
///
/// The record exists for exactly the dispatch that can read it: a front that
/// forgot it on an early return would let a later wave with the same id read a
/// stale cause (ids never repeat, but the map must still stay bounded). The
/// guard is created after the wave id is minted, so every return path covers
/// it.
pub(super) struct ForgetWaveOnDrop<'a>(pub(super) &'a RankWorld, pub(super) u64);

impl Drop for ForgetWaveOnDrop<'_> {
    fn drop(&mut self) {
        self.0.forget_wave(self.1);
    }
}

/// Dispatch one continuous cohort: announce it before the bytes, write it to
/// every rank, and publish only the lanes every rank agreed on.
///
/// An `Initial` cohort also reads its own completion witness before publishing:
/// every rank's record for exactly this cohort's lanes, keyed by the front's
/// stamp ([`cohort_record_witness`]). The record is frozen at its lane's
/// finalization, so the running wave cannot advance it; the shared
/// `/internal/record` table is not this witness. A `Join` reads its lane
/// records only to classify a decoded difference, so its proof for a metadata
/// difference is the lane's own sample (identical rendered text and published
/// token ids). Either way the lane gets one typed 502 and the world keeps
/// running for the next cohort. A status difference, an empty sample, a lane
/// that already published, or a cohort whose records disagree is unproven and
/// aborts.
pub(super) fn dispatch_wave_continuous(
    mut wave: Vec<Incoming>,
    ports: &[u16],
    world: &RankWorld,
    admission: &crate::continuous::WorldAdmission,
    wave_id: u64,
    kind: crate::continuous::CohortKind,
) -> anyhow::Result<usize> {
    // Only the shapes `relays_stream` names relay SSE. Every other lane that
    // asked to stream is rewritten to one whole-body answer before any rank
    // sees it, exactly as the wave dispatcher does.
    wave.retain_mut(|item| {
        if let Err(e) = prepare_rank_request(&mut item.request, world, item.capture.as_mut()) {
            write_json_error(&mut item.stream, 400, "bad_request", &e);
            return false;
        }
        true
    });
    if wave.is_empty() {
        admission.forget_wave(wave_id);
        return Ok(0);
    }
    // A cohort with any relayed streaming lane streams rank 0's frames live; a
    // buffered-only cohort keeps the whole-body compare below.
    if wave.iter().any(|item| item.request.relays_stream()) {
        return dispatch_stream_wave_continuous(wave, ports, world, admission, wave_id, kind);
    }
    let lanes = wave.len();
    // Measured before any rank write: the front's own share of the client's
    // pre-stamp wait, reported under `EMBER_TRACE_WAVE` beside the cohort. An
    // untraced boot arms no clock (the wave trace's switch, read once).
    let trace = trace_wave_enabled();
    let hold = trace
        .then(|| front_hold(wave.iter().map(|item| item.head_at), Instant::now()))
        .flatten();
    let _forget_canceled = ForgetCanceledOnDrop(admission, wave_id);
    let _forget = ForgetWaveOnDrop(world, wave_id);
    stamp_wave_requests(&mut wave, wave_id);
    // A client that disconnects while its lane waits to be admitted is a
    // queued cancellation. The watcher marks the lane here; the rank's
    // boundary drops it from the cohort. A lane already reserved by the
    // boundary cannot be withdrawn (`WorldAdmission::cancel` is a no-op then).
    let watch = CancelWatch::new();
    let watched: Vec<(usize, TcpStream)> = wave
        .iter()
        .enumerate()
        .filter_map(|(lane, item)| item.stream.try_clone_tcp().map(|stream| (lane, stream)))
        .collect();
    let responses: Vec<Vec<Option<Response>>> = std::thread::scope(|scope| {
        let _stop_watch = CancelWatchGuard(&watch);
        if !watched.is_empty() {
            let watch = &watch;
            scope.spawn(move || {
                watch.watch_disconnects(&watched, |lane| {
                    admission.cancel(crate::continuous::LaneKey::new(wave_id, lane));
                });
            });
        }
        // Every rank must receive the cohort before any rank's response is
        // waited on. `enter_wave` is world-wide: rank 0 cannot answer until
        // every rank has its lanes. A per-rank spawn+join in this map would
        // therefore deadlock a multi-rank cohort before its first boundary —
        // rank 0 waits for peers this loop has not written yet. Spawn all
        // ranks first, then collect their results in rank order.
        let per_rank: Vec<Result<Vec<Option<Response>>, (usize, String)>> = {
            let request_refs: Vec<&Request> = wave.iter().map(|item| &item.request).collect();
            run_ranks_concurrently(
                ports.len(),
                |rank| {
                    send_wave_continuous(ports[rank], &request_refs, wave_id, admission)
                        .map_err(|error| (rank, error))
                },
                |rank| Err((rank, "rank forward thread panicked".to_string())),
            )
        };
        watch.stop();
        let mut out = Vec::with_capacity(per_rank.len());
        for entry in per_rank {
            match entry {
                Ok(responses) => out.push(responses),
                Err((rank, error)) => {
                    world.abort(rank, format!("rank request failed: {error}"));
                    publish_aborted_wave(
                        &mut wave,
                        "rank_world_aborted",
                        &format!("rank {rank} did not answer: {error}; no text was published"),
                    );
                    return out;
                }
            }
        }
        out
    });
    if responses.len() != ports.len() {
        return Ok(lanes);
    }
    if responses.iter().any(|rank| rank.len() != lanes) {
        world.abort(0, "a rank answered fewer requests than its cohort carried");
        publish_aborted_wave(
            &mut wave,
            "rank_world_aborted",
            "a rank answered fewer requests than its cohort carried; no text was published",
        );
        return Ok(lanes);
    }
    // The cohort was announced as a join, but the wave it was written into may
    // have failed before any rank adopted it: the ranks then promoted it to
    // their next initial wave and re-ran it under the same id. The coordinator
    // is the only holder of that reclassification, which happens after this
    // dispatch started. Re-read it before any kind branch so the re-run gets
    // the initial cohort witness and classification.
    let kind = admission.cohort_kind(wave_id).unwrap_or(kind);
    // A stale boundary refuses only the join lanes it settled. The coordinator
    // holds the typed reason, so the front can answer the lane even when one
    // rank dropped the job before the stale call reached it. Rank responses for
    // those lanes are discarded: the refusal is the cohort's decision, not a
    // per-rank capacity difference.
    let refused: Vec<Option<String>> = (0..lanes)
        .map(|lane| admission.refusal(crate::continuous::LaneKey::new(wave_id, lane)))
        .collect();
    let mut unverified: Vec<Option<(usize, String)>> = Vec::new();
    // The cohort-wide witness precondition, exactly as `dispatch_wave` states
    // it: every lane is a generation and every answered lane is 200 on every
    // rank. A canceled lane has no answer and `flatten()` skips it; a per-lane
    // success would let a sibling's typed refusal change the table the digest
    // reads.
    let all_ok = wave.iter().all(|item| item.request.is_generation())
        && responses
            .iter()
            .all(|rank_responses| rank_responses.iter().flatten().all(|r| r.status == 200));
    // The record may replace the abort only when no lane on any rank was
    // answered 200; a 200 proves a launch, so the record's symmetric-work
    // guarantee does not hold.
    let any_200 = responses
        .iter()
        .any(|rank_responses| rank_responses.iter().flatten().any(|r| r.status == 200));
    // The cohort's own completion witness: every rank's record for exactly
    // these lanes, keyed by the stamp the front put on each lane. A record is
    // written once at its lane's finalization, so a join finishing another lane
    // while the front reads cannot advance this cohort's evidence. The read is
    // answered by each rank's front from the shared witness table, so it does
    // not wait for a wave-idle boundary; it still reads the frozen records, so
    // it cannot change what they say. The shared
    // `/internal/record` table is deliberately not this witness (docs/517 §2).
    let stamps: Option<Vec<&str>> = wave
        .iter()
        .map(|item| request_stamp(&item.request))
        .collect();
    let cohort = if kind == crate::continuous::CohortKind::Initial
        && all_ok
        && refused.iter().all(Option::is_none)
        && responses
            .iter()
            .all(|rank| rank.iter().all(Option::is_some))
    {
        stamps
            .as_deref()
            .filter(|stamps| !stamps.is_empty())
            .map(|stamps| cohort_record_witness(ports, stamps, world))
    } else {
        None
    };
    let mut cohort_note: Option<String> = None;
    let mut wave_failed: Option<String> = None;
    let witness = match cohort {
        Some(CohortOutcome::Agrees(witness)) => Some(witness),
        Some(CohortOutcome::Unavailable(why)) => {
            cohort_note = Some(why);
            None
        }
        Some(CohortOutcome::ReadFailed(why)) => {
            // The read failed, not the ranks: no rank record is written, and
            // the body gate decides each lane. To the classifier this is an
            // unavailable witness, so a sampled difference still aborts.
            serve_err!(
                "[  warn  ] Rank wave failed.  the initial cohort's lane record read failed: \
                 {why}; every agreeing lane fails typed and the world stays up"
            );
            cohort_note = Some(why.clone());
            wave_failed = Some(why);
            None
        }
        Some(CohortOutcome::Failed(failure)) => {
            serve_err!(
                "[  FAIL  ] Rank abort.  the initial cohort's lane records could not witness it: \
                 {}; the world is aborted",
                failure.message()
            );
            publish_aborted_wave(&mut wave, failure.kind(), failure.message());
            return Ok(lanes);
        }
        None => None,
    };
    let initial = match (&witness, &cohort_note) {
        (Some(witness), _) => InitialWitness::Agrees(witness),
        (None, Some(_)) => InitialWitness::Unavailable,
        (None, None) => InitialWitness::NotAttempted,
    };
    let mut suppressed: Vec<Option<String>> = Vec::new();
    let mut wave_failures: Vec<Option<String>> = Vec::new();
    for lane in 0..lanes {
        if refused[lane].is_some() {
            continue;
        }
        let Some(first) = responses[0][lane].as_ref() else {
            continue;
        };
        let canceled = admission.is_canceled(crate::continuous::LaneKey::new(wave_id, lane));
        // A missing rank answer is absence when the boundary canceled the lane
        // and a rank failure otherwise. The original per-rank scan answered the
        // lowest rank that was missing or differed, so keep that precedence.
        let missing = responses
            .iter()
            .enumerate()
            .skip(1)
            .find(|(_, rank_responses)| rank_responses[lane].is_none())
            .map(|(rank, _)| rank)
            .filter(|_| !canceled);
        let comparison = compare_lane(
            first,
            (1..responses.len()).filter_map(|rank| {
                responses[rank][lane]
                    .as_ref()
                    .map(|response| (rank, response))
            }),
            false,
        );
        let missing = missing.filter(|missing| match &comparison {
            LaneComparison::Differs { ranks } => {
                ranks.first().is_some_and(|(rank, _)| missing < rank)
            }
            _ => true,
        });
        if let Some(rank) = missing {
            world.abort(
                rank,
                format!("rank {rank} published no response for lane {lane}"),
            );
            publish_aborted_wave(
                &mut wave,
                "rank_world_aborted",
                "a rank omitted a lane that was not canceled; no text was published",
            );
            return Ok(lanes);
        }
        match comparison {
            LaneComparison::Agree => {
                // The bodies agree, but the cohort's record could not be read:
                // this lane has no publication proof and must not commit.
                if let Some(message) = &wave_failed {
                    set_lazy_lane_slot(&mut wave_failures, lanes, lane, message.clone());
                }
            }
            LaneComparison::Differs { ranks } => {
                // Classify every differing rank: a metadata-only rank 1 must
                // never mask a real sampling difference on rank 3.
                let differing: Vec<(usize, &Response)> = ranks
                    .iter()
                    .map(|(rank, _)| {
                        (
                            *rank,
                            responses[*rank][lane]
                                .as_ref()
                                .expect("a differing rank answered the lane"),
                        )
                    })
                    .collect();
                let sites: Vec<String> = ranks
                    .iter()
                    .map(|(rank, site)| format!("rank {rank} at {site}"))
                    .collect();
                if let Some(reason) = recorded_wave_failure(world, wave_id, any_200) {
                    serve_err!(
                        "[  warn  ] Rank wave failed.  {} on lane {lane}; the ranks recorded a \
                         pre-launch failure for wave {wave_id}, so only that wave fails: {reason}",
                        sites.join(", ")
                    );
                    publish_wave_failure(&mut wave, &reason);
                    return Ok(lanes);
                }
                match classify_continuous_disagreement(
                    kind,
                    ports,
                    first,
                    &differing,
                    initial,
                    false,
                    request_stamp(&wave[lane].request),
                ) {
                    ContinuousVerdict::MetadataOnly(evidence) => {
                        if let Some(message) = &wave_failed {
                            // The body gate proved nothing sampled differs, but
                            // the cohort's record could not be read: the lane
                            // fails typed instead of publishing on unproven
                            // committed rows. No abort.
                            serve_err!(
                                "[  warn  ] Rank wave failed.  {} lane {lane} differs only in \
                                 metadata, but the cohort's lane record read failed: {message}; \
                                 the lane fails typed and the world stays up",
                                sites.join(", ")
                            );
                            set_lazy_lane_slot(&mut wave_failures, lanes, lane, message.clone());
                            continue;
                        }
                        let reason = evidence.reason();
                        serve_err!(
                            "[  warn  ] Rank diverge.  {} lane {lane}; {reason}; the world stays \
                             up and the lane gets its typed 502",
                            sites.join(", ")
                        );
                        set_lazy_lane_slot(
                            &mut suppressed,
                            lanes,
                            lane,
                            format!(
                                "{} disagreed with rank 0 on cohort lane {lane}; {reason}; no text \
                                 was published",
                                sites.join(", ")
                            ),
                        );
                    }
                    ContinuousVerdict::Abort { rank, site } => {
                        let response = responses[rank][lane]
                            .as_ref()
                            .expect("an aborting rank answered the lane");
                        serve_err!(
                            "[  FAIL  ] Rank abort.  rank {rank} lane {lane} at {site} \
                             (status {} vs {}, {} vs {} bytes); the device state is unproven; \
                             the world is aborted",
                            response.status,
                            first.status,
                            response.body().len(),
                            first.body().len()
                        );
                        world.abort(
                            rank,
                            format!(
                                "rank {rank} response for lane {lane} disagrees with rank 0 at \
                                 {site} (status {} vs {}, {} vs {} bytes)",
                                response.status,
                                first.status,
                                response.body().len(),
                                first.body().len()
                            ),
                        );
                        publish_aborted_wave(
                            &mut wave,
                            "rank_world_disagrees",
                            &format!(
                                "rank {rank} disagreed with rank 0 on lane {lane}; no text was \
                                 published"
                            ),
                        );
                        return Ok(lanes);
                    }
                }
            }
            LaneComparison::Undecodable { rank, site } => {
                let witness = match kind {
                    crate::continuous::CohortKind::Initial if witness.is_some() => {
                        "the cohort's lane records agree across every rank, but an undecodable \
                         body proves no content agreement"
                    }
                    crate::continuous::CohortKind::Initial => {
                        "no cohort lane record was available, and an undecodable body proves no \
                         content agreement"
                    }
                    crate::continuous::CohortKind::Join => {
                        "a join cohort's lane record is read only when a decoded difference \
                         needs classifying, so an undecodable body leaves the lane unproven"
                    }
                };
                serve_err!(
                    "[  warn  ] Rank unverified.  rank {rank} lane {lane} at {site}; the body \
                     has no decoded form, so the comparison proves no content difference; the \
                     world stays up (unverified={}); {witness}; the lane fails typed before \
                     publication",
                    note_unverified_body()
                );
                set_lazy_lane_slot(&mut unverified, lanes, lane, (rank, site));
            }
        }
    }
    // Record the cohort witness outcome once, before any lane publishes: an
    // agreeing witness is the evidence for this cohort; an unavailable one
    // keeps body/status agreement and says why it could not witness. A read
    // failure already logged its own wave-failure line.
    if kind == crate::continuous::CohortKind::Initial && wave_failed.is_none() {
        match (&witness, &cohort_note) {
            (Some(witness), _) => serve_out!(
                "[    OK    ] Rank records.  {} ranks agree on cohort digest {} ({} initial lanes)",
                witness.ranks,
                &witness.digest[..witness.digest.len().min(16)],
                witness.lanes
            ),
            (None, Some(why)) => serve_err!(
                "[  warn  ] Rank records.  no cohort lane record: {why}; the cohort keeps body \
                 and status agreement"
            ),
            (None, None) => {}
        }
    }
    for (lane, item) in wave.iter_mut().enumerate() {
        if let Some(reason) = &refused[lane] {
            write_json_error(&mut item.stream, 500, "admission_boundary_stale", reason);
            super::client_capture::mark(item, "error", false);
            continue;
        }
        if let Some(message) = wave_failures.get(lane).and_then(Option::as_ref) {
            write_wave_failed_error(&mut item.stream, message);
            super::client_capture::mark(item, "world_wave_failed", false);
            continue;
        }
        if let Some((rank, _)) = unverified.get(lane).and_then(Option::as_ref) {
            write_json_error(
                &mut item.stream,
                502,
                "rank_world_unverified",
                &format!(
                    "rank {rank} body on cohort lane {lane} could not be compared with rank 0; \
                     no text was published"
                ),
            );
            super::client_capture::mark(item, "world_unverified", false);
            continue;
        }
        if let Some(message) = suppressed.get(lane).and_then(Option::as_ref) {
            write_json_error(&mut item.stream, 502, "rank_world_disagrees", message);
            super::client_capture::mark(item, "world_disagrees", false);
            continue;
        }
        let Some(response) = responses[0][lane].as_ref() else {
            if admission.is_canceled(crate::continuous::LaneKey::new(wave_id, lane)) {
                super::client_capture::client_gone(item);
            } else {
                super::client_capture::mark(item, "incomplete", false);
            }
            continue;
        };
        let wrote = item.stream.write_all(&response.raw).is_ok() && item.stream.flush().is_ok();
        if !wrote {
            super::client_capture::client_gone(item);
            continue;
        }
        super::client_capture::mark(
            item,
            if response.status == 200 {
                "complete"
            } else {
                "rank_error"
            },
            response.status == 200,
        );
    }
    if trace {
        serve_err!(
            "[ wave ] id {wave_id} lanes {lanes} mode {:?} continuous",
            kind
        );
        if let Some(hold) = hold {
            trace_front_hold(wave_id, hold, lanes, "continuous");
        }
    }
    Ok(lanes)
}

/// Dispatch a continuous cohort that has at least one relayed streaming lane.
///
/// Every rank receives the cohort before any lane relay starts. Rank 0 of a
/// relayed lane forwards its SSE blocks live and holds its commit suffix
/// ([`StreamCommit`]) until every rank's frames agree. For Responses that
/// includes dispatchable function-call items. A buffered sibling is compared on status
/// and body. An `Initial` lane's completion witness is its own record
/// ([`cohort_record_witness`], one stamp), read after that lane's relay returns
/// and before the lane's verdict is applied, so its commit block does not wait
/// for the cohort: the record is frozen at finalization, so the running wave
/// cannot advance it. A `Join` reads its
/// per-lane record only when a decoded difference needs classifying, so no
/// pre-publish witness covers the cohort: an undecodable lane there fails typed
/// instead of committing on unproven bytes, and a disagreement is metadata-only
/// only when the lane's own sample text (and published token ids) agrees across
/// ranks.
///
/// A relay failure for a lane the boundary canceled (the client left while it
/// was queued) is absence, not a rank failure: the rank drops a queued lane's
/// stream at a boundary, so that lane is skipped. Any other failure aborts the
/// world and answers only the lanes whose response has not started.
pub(super) fn dispatch_stream_wave_continuous(
    mut wave: Vec<Incoming>,
    ports: &[u16],
    world: &RankWorld,
    admission: &crate::continuous::WorldAdmission,
    wave_id: u64,
    kind: crate::continuous::CohortKind,
) -> anyhow::Result<usize> {
    let lane_count = wave.len();
    let trace = trace_wave_enabled();
    let hold = trace
        .then(|| front_hold(wave.iter().map(|item| item.head_at), Instant::now()))
        .flatten();
    let _forget_canceled = ForgetCanceledOnDrop(admission, wave_id);
    let _forget = ForgetWaveOnDrop(world, wave_id);
    // Every lane gets the front's canonical request identity, exactly as the
    // buffered wave and continuous paths do. Without the stamp each rank mints
    // its own `RequestStamp::now()` id: the lane's chunk `id` field is
    // normalised by the comparator, but a typed terminal frame that embeds the
    // lane id in `error.message` would still be rank-dependent - the 253-byte
    // decode settlement that aborted boot 1.
    // The public record's join key is the engine's own identity for this lane:
    // set before any byte can reach the client, without cloning the body.
    stamp_wave_requests(&mut wave, wave_id);
    // The commit block each relayed lane withholds until the cohort agrees;
    // `None` is a lane the front compares whole (`compare_lane`'s flag).
    let commits: Vec<Option<StreamCommit>> = wave
        .iter()
        .map(|item| {
            item.request
                .relays_stream()
                .then(|| StreamCommit::of(&item.request.path))
        })
        .collect();
    debug_assert!(
        wave.iter()
            .all(|item| !item.request.stream || item.request.relays_stream()),
        "an unrelayed stream must be buffered before it reaches the relay"
    );
    // A client that disconnects while its lane waits to be admitted is a
    // queued cancellation. The watcher must outlive every lane relay: the rank
    // observes the cancellation only at its next boundary, and that is what
    // turns a queued lane's missing stream into absence.
    let watched: Vec<(usize, TcpStream)> = wave
        .iter()
        .enumerate()
        .filter_map(|(lane, item)| item.stream.try_clone_tcp().map(|stream| (lane, stream)))
        .collect();
    let start = Instant::now();
    let watch = CancelWatch::new();
    std::thread::scope(|scope| -> anyhow::Result<usize> {
        let _stop_watch = CancelWatchGuard(&watch);
        if !watched.is_empty() {
            let watch = &watch;
            scope.spawn(move || {
                watch.watch_disconnects(&watched, |lane| {
                    admission.cancel(crate::continuous::LaneKey::new(wave_id, lane));
                });
            });
        }
        // Every rank must receive the cohort before any rank's response is
        // waited on: `enter_wave` is world-wide, so a per-rank spawn+join would
        // deadlock before the first boundary. Write all ranks concurrently and
        // collect their streams in rank order.
        let write_results: Vec<Result<Vec<TcpStream>, (usize, String)>> = {
            let request_refs: Vec<&Request> = wave.iter().map(|item| &item.request).collect();
            run_ranks_concurrently(
                ports.len(),
                |rank| {
                    send_wave_continuous_streams(ports[rank], &request_refs, wave_id)
                        .map_err(|error| (rank, error))
                },
                |rank| Err((rank, "rank forward thread panicked".to_string())),
            )
        };
        let mut rank_streams = Vec::with_capacity(ports.len());
        for entry in write_results {
            match entry {
                Ok(streams) => rank_streams.push(streams),
                Err((rank, error)) => {
                    watch.stop();
                    world.abort(rank, format!("rank request failed: {error}"));
                    let message =
                        format!("rank {rank} did not answer: {error}; no text was published");
                    for item in wave.iter_mut() {
                        // The relay has not run, so no lane has a status line.
                        write_lane_abort_error(
                            &mut item.stream,
                            crate::protocols::WireProtocol::from_path(&item.request.path),
                            "rank_world_aborted",
                            &message,
                        );
                        if let Some(capture) = item.capture.as_mut() {
                            capture.mark("world_abort", false);
                        }
                    }
                    return Ok(lane_count);
                }
            }
        }
        // The write phase returned rank-major streams; a lane relay owns one
        // connection per rank, so transpose to lane-major first.
        let mut lane_streams: Vec<Vec<TcpStream>> = (0..lane_count)
            .map(|_| Vec::with_capacity(ports.len()))
            .collect();
        for mut per_rank in rank_streams {
            for (lane, stream) in per_rank.drain(..).enumerate() {
                lane_streams[lane].push(stream);
            }
        }
        // A refusal recorded before the relay starts must not publish rank 0's
        // frames: the client gets one typed 500 after the relay drains. A
        // refusal recorded while the relay runs is re-read below; a lane whose
        // 200 header was already forwarded is closed, not answered with a
        // second status line (`promote_pending_joins` still refuses the lanes
        // of a partially adopted cohort, so that case is reachable).
        let refused_before: Vec<Option<String>> = (0..lane_count)
            .map(|lane| admission.refusal(crate::continuous::LaneKey::new(wave_id, lane)))
            .collect();
        #[cfg(unix)]
        {
            let publish: Vec<bool> = refused_before.iter().map(Option::is_none).collect();
            let mut clients: Vec<Option<&mut ClientStream>> = Vec::with_capacity(lane_count);
            let mut captures = Vec::with_capacity(lane_count);
            let mut lane_requests: Vec<&Request> = Vec::with_capacity(lane_count);
            for item in wave.iter_mut() {
                let Incoming {
                    stream,
                    request,
                    capture,
                    ..
                } = item;
                clients.push(Some(stream));
                captures.push(capture.as_mut());
                lane_requests.push(&*request);
            }
            // Same-process worlds resolve cohort witnesses in memory without
            // loopback HTTP I/O, so every lane verdict can run inline on the
            // multiplexed relay thread with zero extra OS threads. Remote HTTP
            // initial-cohort witnesses offload onto scoped threads so sibling
            // lanes keep streaming and requesting witnesses concurrently.
            let has_local_witness = crate::serve::local_lane_witness_tables(ports).is_some();
            let abort: Mutex<Option<(&'static str, String)>> = Mutex::new(None);
            let finish_lane = |lane: usize,
                               client: &mut ClientStream,
                               capture: Option<&mut super::client_capture::IncomingCapture>,
                               mut relay: LaneRelay| {
                let request = lane_requests[lane];
                let verdict = match abort.lock().ok().and_then(|slot| slot.clone()) {
                    Some((kind, message)) => LaneVerdict::Abort { kind, message },
                    None => match decide_continuous_lane(
                        lane,
                        &relay,
                        request,
                        commits[lane],
                        kind,
                        ports,
                        world,
                        admission,
                        wave_id,
                        refused_before[lane].as_deref(),
                    ) {
                        LaneDecision::Verdict(verdict) => verdict,
                        LaneDecision::Abort { kind, message } => {
                            if let Ok(mut slot) = abort.lock() {
                                if slot.is_none() {
                                    *slot = Some((kind, message.clone()));
                                }
                            }
                            LaneVerdict::Abort { kind, message }
                        }
                    },
                };
                // A commit block is the client's success signal. An abort
                // that landed while this lane decided outranks it.
                let verdict = match verdict {
                    LaneVerdict::Commit | LaneVerdict::PublishRaw => {
                        match abort.lock().ok().and_then(|slot| slot.clone()) {
                            Some((kind, message)) => LaneVerdict::Abort { kind, message },
                            None => verdict,
                        }
                    }
                    other => other,
                };
                apply_lane_verdict(client, request, capture, &mut relay, verdict);
            };
            let finish_lane_ref = &finish_lane;
            std::thread::scope(|inner| {
                relay_wave_poll_clients(
                    lane_streams,
                    ports,
                    &commits,
                    &publish,
                    &mut clients,
                    |lane, client, relay| {
                        let capture = captures[lane].take();
                        let effective_kind = admission.cohort_kind(wave_id).unwrap_or(kind);
                        let needs_http_witness = !has_local_witness
                            && lane_count > 1
                            && effective_kind == crate::continuous::CohortKind::Initial
                            && !relay.broken
                            && !relay.failed_frame
                            && relay.error.is_none()
                            && relay.responses.len() == ports.len()
                            && relay.responses.iter().all(|r| r.status == 200);
                        if needs_http_witness {
                            inner.spawn(move || finish_lane_ref(lane, client, capture, relay));
                        } else {
                            finish_lane_ref(lane, client, capture, relay);
                        }
                    },
                );
            });
        }
        #[cfg(not(unix))]
        {
            // Each lane thread owns its client and its public record and borrows
            // its request without cloning the body. They live on disjoint fields
            // of each `Incoming`, so split all three in one pass.
            let mut clients: Vec<Option<&mut ClientStream>> = Vec::with_capacity(lane_count);
            let mut captures = Vec::with_capacity(lane_count);
            let mut lane_requests: Vec<&Request> = Vec::with_capacity(lane_count);
            for item in wave.iter_mut() {
                let Incoming {
                    stream,
                    request,
                    capture,
                    ..
                } = item;
                clients.push(Some(stream));
                captures.push(capture.as_mut());
                lane_requests.push(&*request);
            }
            // The first abort any lane records. Every lane reads it before it
            // decides, and again before it publishes, so a lane that finishes
            // after the world aborted takes the one typed terminal answer.
            let abort: Arc<Mutex<Option<(&'static str, String)>>> = Arc::new(Mutex::new(None));
            std::thread::scope(|inner| {
                let mut handles = Vec::with_capacity(lane_count);
                for lane in 0..lane_count {
                    let Some(client) = clients[lane].take() else {
                        continue;
                    };
                    let capture = captures[lane].take();
                    let streams = std::mem::take(&mut lane_streams[lane]);
                    let lane_commit = commits[lane];
                    let publish = refused_before[lane].is_none();
                    let request = lane_requests[lane];
                    let refused = refused_before[lane].clone();
                    let abort = Arc::clone(&abort);
                    handles.push(inner.spawn(move || {
                        let mut relay = relay_lane(streams, ports, lane_commit, publish, client);
                        let verdict = match abort.lock().ok().and_then(|slot| slot.clone()) {
                            Some((kind, message)) => LaneVerdict::Abort { kind, message },
                            None => match decide_continuous_lane(
                                lane,
                                &relay,
                                request,
                                lane_commit,
                                kind,
                                ports,
                                world,
                                admission,
                                wave_id,
                                refused.as_deref(),
                            ) {
                                LaneDecision::Verdict(verdict) => verdict,
                                LaneDecision::Abort { kind, message } => {
                                    if let Ok(mut slot) = abort.lock() {
                                        if slot.is_none() {
                                            *slot = Some((kind, message.clone()));
                                        }
                                    }
                                    LaneVerdict::Abort { kind, message }
                                }
                            },
                        };
                        // A commit block is the client's success signal. An abort
                        // that landed while this lane decided outranks it.
                        let verdict = match verdict {
                            LaneVerdict::Commit | LaneVerdict::PublishRaw => {
                                match abort.lock().ok().and_then(|slot| slot.clone()) {
                                    Some((kind, message)) => LaneVerdict::Abort { kind, message },
                                    None => verdict,
                                }
                            }
                            other => other,
                        };
                        apply_lane_verdict(client, request, capture, &mut relay, verdict);
                    }));
                }
                for handle in handles {
                    let _ = handle.join();
                }
            });
        }
        watch.stop();
        if trace {
            serve_err!(
                "[ wave ] id {wave_id} lanes {lane_count} send_us {} continuous stream",
                start.elapsed().as_micros()
            );
            if let Some(hold) = hold {
                trace_front_hold(wave_id, hold, lane_count, "continuous stream");
            }
        }
        Ok(lane_count)
    })
}

/// Whether the peer has closed its write side. `MSG_PEEK | MSG_DONTWAIT` reads
/// no bytes and does not change the socket's blocking mode; `Ok(0)` is EOF.
pub(super) fn peer_closed(stream: &TcpStream) -> bool {
    use std::os::fd::AsRawFd;
    let mut byte = 0u8;
    // SAFETY: `stream` owns a live socket descriptor for the whole call;
    // `&mut byte` is a valid one-byte buffer and the length argument is 1.
    // `MSG_PEEK` writes only into that byte and consumes nothing, and
    // `MSG_DONTWAIT` cannot block.
    let n = unsafe {
        libc::recv(
            stream.as_raw_fd(),
            (&mut byte as *mut u8).cast(),
            1,
            libc::MSG_PEEK | libc::MSG_DONTWAIT,
        )
    };
    if n == 0 {
        return true;
    }
    if n > 0 {
        return false;
    }
    let error = std::io::Error::last_os_error();
    !matches!(
        error.kind(),
        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
    )
}

#[cfg(test)]
mod cancel_watch_tests {
    use super::*;

    const WATCHDOG: Duration = Duration::from_secs(30);

    #[test]
    fn cancel_watch_wakes_immediately_on_stop_and_guard_drop() {
        let (ready, waiting) = std::sync::mpsc::channel();
        let watch = Arc::new(CancelWatch {
            before_wait: Some(ready),
            ..CancelWatch::new()
        });
        let (done, finished) = std::sync::mpsc::channel();
        let watcher = Arc::clone(&watch);
        let handle = std::thread::spawn(move || {
            // Exercise the notification, not periodic timeout fallback.
            let stopped = watcher.wait_stop(Duration::MAX);
            done.send(stopped).unwrap();
        });
        waiting.recv_timeout(WATCHDOG).expect("entered wait_stop");
        drop(CancelWatchGuard(&watch));
        assert!(finished.recv_timeout(WATCHDOG).expect("guard woke waiter"));
        handle.join().expect("watcher join");
    }

    #[test]
    fn cancel_watch_detects_disconnect_once_and_ignores_trailing_bytes() {
        use std::io::Write as _;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mut clients = Vec::with_capacity(4);
        let mut watched = Vec::with_capacity(4);
        for lane in 0..4usize {
            let c = std::net::TcpStream::connect(addr).unwrap();
            let (s, _) = listener.accept().unwrap();
            clients.push(Some(c));
            watched.push((lane, s));
        }
        // The trailing bytes are readable before the watcher's first scan.
        // Keep that socket open throughout: only lane 2 may be reported.
        clients[1]
            .as_mut()
            .unwrap()
            .write_all(b"pipelined")
            .unwrap();
        assert_eq!(watched[1].1.peek(&mut [0]).unwrap(), 1);
        let (ready, waiting) = std::sync::mpsc::channel();
        let watch = Arc::new(CancelWatch {
            before_wait: Some(ready),
            ..CancelWatch::new()
        });
        let (seen, observed) = std::sync::mpsc::channel();
        let (resume, acknowledged) = std::sync::mpsc::channel();
        let watcher = Arc::clone(&watch);
        let handle = std::thread::spawn(move || {
            watcher.watch_disconnects(&watched, |lane| {
                seen.send(lane).unwrap();
                acknowledged.recv().expect("acknowledge disconnect");
            });
        });
        let _guard = CancelWatchGuard(&watch);
        waiting
            .recv_timeout(WATCHDOG)
            .expect("initial scan complete");
        drop(clients[2].take());
        assert_eq!(observed.recv_timeout(WATCHDOG).expect("disconnect"), 2);
        // Discard any earlier wait entries (fallback polls or interrupted
        // syscalls). The callback cannot return to its next wait until resumed.
        while waiting.try_recv().is_ok() {}
        resume.send(()).unwrap();
        waiting.recv_timeout(WATCHDOG).expect("watch still active");
        watch.stop();
        assert_eq!(
            observed.recv_timeout(WATCHDOG),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected),
            "stop must end the watch without another disconnect"
        );
        handle.join().expect("watcher join");
    }

    #[test]
    fn drain_ready_and_wait_companions_preserve_fifo_order_across_interleaved_routes() {
        struct ScriptedIo {
            now: Instant,
            items: std::collections::VecDeque<Incoming>,
        }
        impl WaveIo for ScriptedIo {
            fn now(&self) -> Instant {
                self.now
            }
            fn busy(&self) -> bool {
                false
            }
            fn pending_heads(&self) -> usize {
                0
            }
            fn try_recv(&mut self) -> Option<Incoming> {
                self.items.pop_front()
            }
            fn recv(&mut self) -> WaveWake {
                self.items
                    .pop_front()
                    .map_or(WaveWake::Disconnected, WaveWake::Item)
            }
            fn recv_until(&mut self, _deadline: Instant) -> WaveWake {
                self.items
                    .pop_front()
                    .map_or(WaveWake::Timeout, WaveWake::Item)
            }
            fn sleep_until(&mut self, _deadline: Instant) {}
        }

        let now = Instant::now();
        let make = |id: u8, path: &str| Incoming {
            stream: ClientStream::Sink(TestSink::default()),
            request: Request {
                method: "POST".into(),
                path: path.into(),
                headers: Vec::new(),
                body: vec![id],
                stream: false,
                body_affinity_hash: None,
                body_content_prefixes: None,
            },
            head_at: now,
            _lane: crate::serve::drain::Lane::untracked(),
            capture: None,
        };

        // Case 1: deferred has more matching items than width (stops at width, keeps remainder in order).
        let mut deferred = std::collections::VecDeque::from(vec![
            make(1, "/other"),
            make(2, "/chat"),
            make(3, "/other"),
            make(4, "/chat"),
            make(5, "/chat"),
            make(6, "/other"),
        ]);
        let mut io = ScriptedIo {
            now,
            items: std::collections::VecDeque::from(vec![make(7, "/chat")]),
        };
        let mut wave = Vec::new();
        drain_ready(&mut io, &mut deferred, &mut wave, 2, "/chat");
        let wave_ids: Vec<u8> = wave.iter().map(|i| i.request.body[0]).collect();
        let def_ids: Vec<u8> = deferred.iter().map(|i| i.request.body[0]).collect();
        assert_eq!(wave_ids, vec![2, 4]);
        assert_eq!(def_ids, vec![1, 3, 5, 6]);
        assert_eq!(io.items.len(), 1);

        // Case 2: wait_companions drains remaining deferred matches then pulls from io,
        // parking non-matching io items in order.
        let mut io2 = ScriptedIo {
            now,
            items: std::collections::VecDeque::from(vec![
                make(8, "/other"),
                make(9, "/chat"),
                make(10, "/other"),
                make(11, "/chat"),
            ]),
        };
        let mut wave2 = Vec::new();
        wait_companions(
            &mut io2,
            &mut deferred,
            &mut wave2,
            3,
            "/chat",
            now + Duration::from_secs(1),
        );
        let wave2_ids: Vec<u8> = wave2.iter().map(|i| i.request.body[0]).collect();
        let def2_ids: Vec<u8> = deferred.iter().map(|i| i.request.body[0]).collect();
        assert_eq!(wave2_ids, vec![5, 9, 11]);
        assert_eq!(def2_ids, vec![1, 3, 6, 8, 10]);
    }

    #[test]
    fn rank_forward_pool_concurrent_barrier_and_overflow_never_deadlocks() {
        assert!(run_ranks_concurrently(0, |r| r + 1, |r| r + 1).is_empty());

        for w in [1usize, 2, 4, 8, 40] {
            let barrier = std::sync::Barrier::new(w);
            let out = run_ranks_concurrently(
                w,
                |rank| {
                    barrier.wait();
                    // Hold an overflow rank past the barrier so pool workers
                    // finish first, proving caller joins overflow `thread::scope`
                    // strictly before extracting `results`.
                    if w == 40 && rank == w - 1 {
                        std::thread::sleep(Duration::from_millis(25));
                    }
                    rank * 7 + 3
                },
                |_| usize::MAX,
            );
            let expected: Vec<usize> = (0..w).map(|r| r * 7 + 3).collect();
            assert_eq!(out, expected, "rank order mismatch for width {w}");
        }

        // Four overlapping dispatchers simultaneously exceeding
        // `MAX_RANK_FWD_WORKERS = 32` must contend cleanly without deadlock.
        std::thread::scope(|scope| {
            for dispatcher in 0..4usize {
                scope.spawn(move || {
                    for iter in 0..16usize {
                        let w = if (dispatcher + iter) & 1 == 0 { 8 } else { 12 };
                        let barrier = std::sync::Barrier::new(w);
                        let out = run_ranks_concurrently(
                            w,
                            |rank| {
                                barrier.wait();
                                (dispatcher, iter, rank)
                            },
                            |_| (usize::MAX, usize::MAX, usize::MAX),
                        );
                        assert_eq!(out.len(), w);
                        for (rank, entry) in out.into_iter().enumerate() {
                            assert_eq!(entry, (dispatcher, iter, rank));
                        }
                    }
                });
            }
        });
    }

    #[test]
    fn rank_forward_pool_catches_panics_on_rank_0_worker_ranks_and_panicking_on_panic() {
        // Use a dedicated pool so concurrent tests cannot perturb `idle_mask`.
        static PANIC_POOL: std::sync::OnceLock<RankForwardPool> = std::sync::OnceLock::new();
        let pool = PANIC_POOL.get_or_init(RankForwardPool::new);

        let wait_idle_restored = |p: &RankForwardPool| {
            let deadline = Instant::now() + WATCHDOG;
            while p.idle_mask.load(Ordering::Acquire) != RANK_FWD_ALL_IDLE_MASK {
                assert!(
                    Instant::now() < deadline,
                    "pool idle_mask leaked bits: {:#x}",
                    p.idle_mask.load(Ordering::Acquire)
                );
                std::thread::yield_now();
            }
        };

        // Single-rank inline panic path.
        let single = pool.run_concurrently(
            1,
            |_| -> Result<usize, usize> { panic!("rank 0 boom") },
            Err,
        );
        assert_eq!(single, vec![Err(0)]);
        wait_idle_restored(pool);

        // Multi-rank panics on rank 0 and worker ranks 2, 5.
        let multi = pool.run_concurrently(
            8,
            |rank| -> Result<usize, usize> {
                if matches!(rank, 0 | 2 | 5) {
                    panic!("rank {rank} boom");
                }
                Ok(rank)
            },
            Err,
        );
        assert_eq!(
            multi,
            vec![
                Err(0),
                Ok(1),
                Err(2),
                Ok(3),
                Ok(4),
                Err(5),
                Ok(6),
                Ok(7),
            ]
        );
        wait_idle_restored(pool);

        // If `on_panic` itself panics on a worker rank, the caller must not
        // hang and the worker's idle bit must still be restored.
        let worker_double_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.run_concurrently(
                6,
                |rank| {
                    if rank == 3 {
                        panic!("worker primary panic");
                    }
                    rank
                },
                |rank| panic!("worker on_panic boom on rank {rank}"),
            )
        }));
        assert!(worker_double_panic.is_err());
        wait_idle_restored(pool);

        // Same invariant when `on_panic` panics on caller-inline rank 0.
        let rank0_double_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.run_concurrently(
                4,
                |rank| {
                    if rank == 0 {
                        panic!("rank 0 primary panic");
                    }
                    rank
                },
                |rank| panic!("rank 0 on_panic boom on rank {rank}"),
            )
        }));
        assert!(rank0_double_panic.is_err());
        wait_idle_restored(pool);

        // Prove every persistent worker survived the double-panic and still
        // participates in a full-pool + overflow barrier wave.
        let full_w = MAX_RANK_FWD_WORKERS + 1;
        let barrier = std::sync::Barrier::new(full_w);
        let recovered = pool.run_concurrently(
            full_w,
            |rank| {
                barrier.wait();
                rank
            },
            |_| usize::MAX,
        );
        assert_eq!(recovered, (0..full_w).collect::<Vec<_>>());
        wait_idle_restored(pool);

        // Also exercise the global production entrypoint.
        let global_res = run_ranks_concurrently(
            4,
            |rank| -> Result<usize, usize> {
                if rank == 0 || rank == 2 {
                    panic!("global rank {rank} boom");
                }
                Ok(rank)
            },
            Err,
        );
        assert_eq!(global_res, vec![Err(0), Ok(1), Err(2), Ok(3)]);

        // Claimed-worker spawn failure must restore the bit, keep `remaining`
        // balanced, and execute the failed rank concurrently via overflow scope.
        static SPAWN_FAIL_POOL: std::sync::OnceLock<RankForwardPool> = std::sync::OnceLock::new();
        let fail_pool = SPAWN_FAIL_POOL.get_or_init(RankForwardPool::new);
        for fail_mask in [0b1010u64, RANK_FWD_ALL_IDLE_MASK] {
            fail_pool.fail_spawn_mask.store(fail_mask, Ordering::Release);
            let barrier = std::sync::Barrier::new(8);
            let out = fail_pool.run_concurrently(
                8,
                |rank| {
                    barrier.wait();
                    rank * 11 + 1
                },
                |_| usize::MAX,
            );
            assert_eq!(out, (0..8).map(|r| r * 11 + 1).collect::<Vec<_>>());
            wait_idle_restored(fail_pool);
        }
        fail_pool.fail_spawn_mask.store(0, Ordering::Release);
    }

    #[test]
    fn cancel_watch_epoll_high_fanout_aliased_fd_and_stop_preemption() {
        use std::io::Write as _;

        let wait_peer_closed = |stream: &TcpStream| {
            let deadline = Instant::now() + WATCHDOG;
            while !peer_closed(stream) {
                assert!(Instant::now() < deadline, "timed out waiting for peer EOF");
                std::thread::yield_now();
            }
        };

        // 1. High fanout (L = 96 > 64 epoll stack batch), pre-closed socket,
        //    trailing pipelined bytes ignored, and clean stop termination.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mut clients = Vec::with_capacity(96);
        let mut watched = Vec::with_capacity(96);
        for lane in 0..96usize {
            let c = std::net::TcpStream::connect(addr).unwrap();
            let (s, _) = listener.accept().unwrap();
            clients.push(Some(c));
            watched.push((lane, s));
        }
        drop(clients[0].take());
        wait_peer_closed(&watched[0].1);
        clients[1]
            .as_mut()
            .unwrap()
            .write_all(b"pipelined-bytes")
            .unwrap();
        assert_eq!(watched[1].1.peek(&mut [0]).unwrap(), 1);

        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let watch = Arc::new(CancelWatch {
            before_wait: Some(ready_tx),
            ..CancelWatch::new()
        });
        let (seen_tx, seen_rx) = std::sync::mpsc::channel();
        let watcher = Arc::clone(&watch);
        let handle = std::thread::spawn(move || {
            watcher.watch_disconnects(&watched, |lane| {
                seen_tx.send(lane).unwrap();
            });
        });
        let _guard = CancelWatchGuard(&watch);
        assert_eq!(seen_rx.recv_timeout(WATCHDOG).expect("pre-closed lane 0"), 0);
        ready_rx.recv_timeout(WATCHDOG).expect("entered wait");

        // Close 70 clients simultaneously (> 64 batch) while lane 1 stays open.
        for client in clients.iter_mut().take(72).skip(2) {
            drop(client.take());
        }
        let mut closed_lanes = Vec::with_capacity(70);
        for _ in 0..70 {
            closed_lanes.push(seen_rx.recv_timeout(WATCHDOG).expect("closed lane"));
        }
        closed_lanes.sort_unstable();
        let expected: Vec<usize> = (2..72).collect();
        assert_eq!(closed_lanes, expected);
        while ready_rx.try_recv().is_ok() {}
        watch.stop();
        assert_eq!(
            seen_rx.recv_timeout(WATCHDOG),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected),
            "stop must end watcher with zero extra disconnects"
        );
        handle.join().expect("high-fanout watcher join");

        // 2. Mid-batch stop preemption with >64 (80) simultaneously ready FDs
        //    and no WAKE_TOKEN: stopping inside the first callback of the ready
        //    batch must suppress all remaining queued disconnects.
        let mut batch_clients = Vec::with_capacity(81);
        let mut batch_watched = Vec::with_capacity(81);
        let mut batch_probes = Vec::with_capacity(80);
        for lane in 0..81usize {
            let c = std::net::TcpStream::connect(addr).unwrap();
            let (s, _) = listener.accept().unwrap();
            if lane >= 1 {
                batch_probes.push(s.try_clone().unwrap());
            }
            batch_clients.push(Some(c));
            batch_watched.push((lane, s));
        }
        let (b_ready_tx, b_ready_rx) = std::sync::mpsc::channel();
        let batch_watch = Arc::new(CancelWatch {
            before_wait: Some(b_ready_tx),
            ..CancelWatch::new()
        });
        let (trigger_tx, trigger_rx) = std::sync::mpsc::channel();
        let (resume_tx, resume_rx) = std::sync::mpsc::channel();
        let (batch_seen_tx, batch_seen_rx) = std::sync::mpsc::channel();
        let bw = Arc::clone(&batch_watch);
        let batch_handle = std::thread::spawn(move || {
            let mut callbacks = 0usize;
            bw.watch_disconnects(&batch_watched, |lane| {
                callbacks += 1;
                batch_seen_tx.send(lane).unwrap();
                if callbacks == 1 {
                    trigger_tx.send(()).unwrap();
                    resume_rx.recv().expect("resume after queuing 80 EOFs");
                } else {
                    // Stop mid-batch on the first lane of the >64 ready batch.
                    bw.stop();
                }
            });
        });
        let _batch_guard = CancelWatchGuard(&batch_watch);
        b_ready_rx.recv_timeout(WATCHDOG).expect("batch watcher armed");
        drop(batch_clients[0].take());
        trigger_rx.recv_timeout(WATCHDOG).expect("lane 0 paused callback");
        for client in batch_clients.iter_mut().skip(1) {
            drop(client.take());
        }
        for probe in &batch_probes {
            wait_peer_closed(probe);
        }
        resume_tx.send(()).unwrap();
        batch_handle.join().expect("batch watcher join");
        let fired: Vec<usize> = batch_seen_rx.iter().collect();
        assert_eq!(
            fired.len(),
            2,
            "stop inside >64-ready batch must fire only trigger + stopping callback, got {fired:?}"
        );
        assert_eq!(fired[0], 0);
        assert!((1..=80).contains(&fired[1]));

        // 3. Cloned (`try_clone`) socket pairs both notify cleanly.
        let c_dup = std::net::TcpStream::connect(addr).unwrap();
        let (s_dup, _) = listener.accept().unwrap();
        let s_dup_clone = s_dup.try_clone().unwrap();
        let dup_watched = vec![(10usize, s_dup), (11usize, s_dup_clone)];
        let (dup_ready_tx, dup_ready_rx) = std::sync::mpsc::channel();
        let dup_watch = Arc::new(CancelWatch {
            before_wait: Some(dup_ready_tx),
            ..CancelWatch::new()
        });
        let (dup_seen_tx, dup_seen_rx) = std::sync::mpsc::channel();
        let dw = Arc::clone(&dup_watch);
        let dup_handle = std::thread::spawn(move || {
            dw.watch_disconnects(&dup_watched, |lane| {
                dup_seen_tx.send(lane).unwrap();
            });
        });
        let _dup_guard = CancelWatchGuard(&dup_watch);
        dup_ready_rx.recv_timeout(WATCHDOG).expect("dup watcher armed");
        drop(c_dup);
        let mut dup_lanes = vec![
            dup_seen_rx.recv_timeout(WATCHDOG).expect("dup lane 1"),
            dup_seen_rx.recv_timeout(WATCHDOG).expect("dup lane 2"),
        ];
        dup_lanes.sort_unstable();
        assert_eq!(dup_lanes, vec![10, 11]);
        dup_handle.join().expect("dup watcher join");

        // 4. Linux-only: duplicate raw FD triggers real `EEXIST` in
        //    `epoll_ctl(ADD)` and exercises the `poll(2)` fallback cleanly.
        #[cfg(target_os = "linux")]
        {
            let c_alias = std::net::TcpStream::connect(addr).unwrap();
            let (s_alias, _) = listener.accept().unwrap();
            let (alias_ready_tx, alias_ready_rx) = std::sync::mpsc::channel();
            let alias_watch = CancelWatch {
                before_wait: Some(alias_ready_tx),
                ..CancelWatch::new()
            };
            let wake_fd = alias_watch.wake_fd.as_ref().expect("linux eventfd");
            let mut alias_lanes = Vec::new();
            std::thread::scope(|scope| {
                let closer = scope.spawn(move || {
                    alias_ready_rx
                        .recv_timeout(WATCHDOG)
                        .expect("poll fallback armed");
                    drop(c_alias);
                });
                alias_watch.watch_disconnects_linux_entries(
                    wake_fd,
                    vec![(20usize, &s_alias), (21usize, &s_alias)],
                    &mut |lane| alias_lanes.push(lane),
                );
                closer.join().expect("closer join");
            });
            assert_eq!(alias_lanes, vec![21, 20]);

            // 5. Linux-only: `eventfd` unavailable (`wake_fd: None`) falls back
            //    to `wait_stop` polling and detects disconnects + stop cleanly.
            let c_nofd_a = std::net::TcpStream::connect(addr).unwrap();
            let (s_nofd_a, _) = listener.accept().unwrap();
            let _c_nofd_b = std::net::TcpStream::connect(addr).unwrap();
            let (s_nofd_b, _) = listener.accept().unwrap();
            let nofd_watched = vec![(30usize, s_nofd_a), (31usize, s_nofd_b)];
            let (nofd_ready_tx, nofd_ready_rx) = std::sync::mpsc::channel();
            let nofd_watch = Arc::new(CancelWatch {
                wake_fd: None,
                before_wait: Some(nofd_ready_tx),
                ..CancelWatch::new()
            });
            let (nofd_seen_tx, nofd_seen_rx) = std::sync::mpsc::channel();
            let nw = Arc::clone(&nofd_watch);
            let nofd_handle = std::thread::spawn(move || {
                nw.watch_disconnects(&nofd_watched, |lane| {
                    nofd_seen_tx.send(lane).unwrap();
                });
            });
            let _nofd_guard = CancelWatchGuard(&nofd_watch);
            nofd_ready_rx
                .recv_timeout(WATCHDOG)
                .expect("wait_stop fallback armed");
            drop(c_nofd_a);
            assert_eq!(
                nofd_seen_rx
                    .recv_timeout(WATCHDOG)
                    .expect("wait_stop disconnect"),
                30
            );
            nofd_watch.stop();
            assert_eq!(
                nofd_seen_rx.recv_timeout(WATCHDOG),
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected)
            );
            nofd_handle.join().expect("nofd watcher join");

            // 6. Linux-only: direct `watch_disconnects_poll` fallback (used if
            //    `epoll_create1` fails) wakes immediately on single `eventfd`.
            let c_poll_a = std::net::TcpStream::connect(addr).unwrap();
            let (s_poll_a, _) = listener.accept().unwrap();
            let _c_poll_b = std::net::TcpStream::connect(addr).unwrap();
            let (s_poll_b, _) = listener.accept().unwrap();
            let (poll_ready_tx, poll_ready_rx) = std::sync::mpsc::channel();
            let (poll_seen_tx, poll_seen_rx) = std::sync::mpsc::channel();
            let poll_watch = CancelWatch {
                before_wait: Some(poll_ready_tx),
                ..CancelWatch::new()
            };
            let poll_wake_fd = poll_watch.wake_fd.as_ref().expect("linux eventfd");
            let mut poll_lanes = Vec::new();
            std::thread::scope(|scope| {
                let pw = &poll_watch;
                let driver = scope.spawn(move || {
                    poll_ready_rx
                        .recv_timeout(WATCHDOG)
                        .expect("direct poll fallback armed");
                    drop(c_poll_a);
                    assert_eq!(
                        poll_seen_rx
                            .recv_timeout(WATCHDOG)
                            .expect("poll fallback disconnect"),
                        40
                    );
                    pw.stop();
                });
                poll_watch.watch_disconnects_poll(
                    poll_wake_fd,
                    vec![(40usize, &s_poll_a), (41usize, &s_poll_b)],
                    &mut |lane| {
                        poll_lanes.push(lane);
                        poll_seen_tx.send(lane).unwrap();
                    },
                );
                driver.join().expect("poll driver join");
            });
            assert_eq!(poll_lanes, vec![40]);
        }
    }

    #[test]
    fn lazy_lane_slot_zero_alloc_when_clean_and_sparse_writes() {
        let mut slots: Vec<Option<(usize, String)>> = Vec::new();
        assert_eq!(slots.capacity(), 0);
        assert!(slots.iter().all(Option::is_none));
        for lane in 0..64 {
            assert!(slots.get(lane).and_then(Option::as_ref).is_none());
        }

        // First cold error at a high lane index allocates once and leaves all
        // sibling lanes as `None`.
        set_lazy_lane_slot(&mut slots, 64, 63, (3, "body".to_string()));
        assert_eq!(slots.len(), 64);
        assert!(!slots.iter().all(Option::is_none));
        for lane in 0..63 {
            assert!(slots.get(lane).and_then(Option::as_ref).is_none());
        }
        assert_eq!(
            slots.get(63).and_then(Option::as_ref),
            Some(&(3usize, "body".to_string()))
        );
    }

    #[test]
    fn stamp_prefix_parity_with_format_macro() {
        let created_vals = [
            0u64,
            1,
            15,
            16,
            0xdead_beef,
            u64::from(u32::MAX),
            u64::from(u32::MAX) + 1,
            u64::MAX,
        ];
        let epoch_vals = [0u64, 1, 15, 16, u64::from(u32::MAX), u64::MAX];
        let wave_vals = [0u64, 1, 15, 16, 0x0123_4567_89ab_cdef, u64::MAX];
        let mut lane_vals = vec![0usize, 1, 15, 16, 255, 65_535, u32::MAX as usize];
        #[cfg(target_pointer_width = "64")]
        lane_vals.extend_from_slice(&[
            (u32::MAX as usize) + 1,
            0x1_2345_6789usize,
            usize::MAX,
        ]);

        for &created in &created_vals {
            for &epoch in &epoch_vals {
                for &wave_id in &wave_vals {
                    let prefix = StampPrefix::new(created, epoch, wave_id);
                    for &lane in &lane_vals {
                        let expected = format!("{created:x}.{epoch:x}{wave_id:016x}{lane:08x}");
                        assert_eq!(prefix.format_lane(lane), expected);
                        assert_eq!(format_stamp(created, epoch, wave_id, lane), expected);
                    }
                }
            }
        }

        let stamps = make_wave_stamps(16, 42);
        assert_eq!(stamps.len(), 16);
        let shared = &stamps[0][..stamps[0].len() - 8];
        for (lane, stamp) in stamps.iter().enumerate() {
            assert_eq!(&stamp[..stamp.len() - 8], shared);
            assert_eq!(&stamp[stamp.len() - 8..], format!("{lane:08x}"));
        }
    }

    #[test]
    #[ignore = "CPU A/B microbenchmark: run explicitly with --release -- --ignored --nocapture"]
    fn bench_rank_forward_pool_and_cancel_watch_ab() {
        const WAVES: usize = 10_000;
        for w in [4usize, 8usize] {
            // Warm up persistent workers.
            for _ in 0..64 {
                let _ = run_ranks_concurrently(w, |rank| rank, |_| 0);
            }

            let t_scope = Instant::now();
            let mut acc_scope = 0usize;
            for iter in 0..WAVES {
                let res: Vec<usize> = std::thread::scope(|scope| {
                    let handles: Vec<_> = (0..w)
                        .map(|rank| scope.spawn(move || iter.wrapping_add(rank)))
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| h.join().unwrap_or(0))
                        .collect()
                });
                acc_scope = acc_scope.wrapping_add(res[w - 1]);
            }
            let scope_us = t_scope.elapsed().as_micros();

            let t_pool = Instant::now();
            let mut acc_pool = 0usize;
            for iter in 0..WAVES {
                let res = run_ranks_concurrently(w, |rank| iter.wrapping_add(rank), |_| 0);
                acc_pool = acc_pool.wrapping_add(res[w - 1]);
            }
            let pool_us = t_pool.elapsed().as_micros();
            assert_eq!(acc_scope, acc_pool);
            eprintln!(
                "rank_forward_ab W={w} waves={WAVES}: thread::scope={scope_us}us pool={pool_us}us speedup={:.2}x",
                scope_us as f64 / pool_us.max(1) as f64
            );
        }

        #[cfg(target_os = "linux")]
        {
            const SOCKETS: usize = 64;
            const RETIRE: usize = 16;
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();

            let run_watch_bench = |use_epoll: bool| -> u128 {
                let mut clients = Vec::with_capacity(SOCKETS);
                let mut watched = Vec::with_capacity(SOCKETS);
                for lane in 0..SOCKETS {
                    let c = std::net::TcpStream::connect(addr).unwrap();
                    let (s, _) = listener.accept().unwrap();
                    clients.push(Some(c));
                    watched.push((lane, s));
                }
                let (ready_tx, ready_rx) = std::sync::mpsc::channel();
                let watch = CancelWatch {
                    before_wait: Some(ready_tx),
                    ..CancelWatch::new()
                };
                let (done_tx, done_rx) = std::sync::mpsc::channel();
                let started = Instant::now();
                std::thread::scope(|scope| {
                    let w = &watch;
                    let driver = scope.spawn(move || {
                        ready_rx.recv_timeout(WATCHDOG).unwrap();
                        for client in clients.iter_mut().take(RETIRE) {
                            drop(client.take());
                            done_rx.recv_timeout(WATCHDOG).unwrap();
                        }
                        w.stop();
                    });
                    if use_epoll {
                        watch.watch_disconnects(&watched, |lane| {
                            let _ = done_tx.send(lane);
                        });
                    } else {
                        let wake_fd = watch.wake_fd.as_ref().expect("linux eventfd");
                        let active: Vec<(usize, &TcpStream)> =
                            watched.iter().map(|(l, s)| (*l, s)).collect();
                        watch.watch_disconnects_poll(wake_fd, active, &mut |lane| {
                            let _ = done_tx.send(lane);
                        });
                    }
                    driver.join().unwrap();
                });
                started.elapsed().as_micros()
            };

            let poll_us = run_watch_bench(false);
            let epoll_us = run_watch_bench(true);
            eprintln!(
                "cancel_watch_ab L={SOCKETS} retire={RETIRE}: poll={poll_us}us epoll={epoll_us}us speedup={:.2}x",
                poll_us as f64 / epoll_us.max(1) as f64
            );
        }
    }
}
