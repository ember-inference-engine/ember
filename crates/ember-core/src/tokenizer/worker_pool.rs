//! Lock-free idle-bitmask persistent scoped worker pool with worker-owned
//! reusable scratch buffers for parallel BPE tokenization.
//!
//! Spawning short-lived OS threads via `std::thread::scope` on every prompt
//! costs ~1.0–1.4 ms of `clone()`/`futex`/stack overhead, forces spawned
//! workers to bypass [`super::piece_cache::TL_PIECE_CACHE`] via cold ephemeral
//! hash tables, and forces cross-thread `free()`/`munmap()` TLB shootdowns on
//! per-chunk `ids` and `edges` vectors — making default 8-thread tokenization
//! slower than 1 thread on 42k–466k prompts.
//!
//! This pool keeps up to [`MAX_POOL_WORKERS`] lazily-spawned persistent worker
//! threads (zero threads spawned until the first parallel call; zero CPU burn
//! when idle via `thread::park`). Each cache-line-aligned [`WorkerSlot`] owns a
//! persistent reusable `(ids, edges)` scratch buffer that never crosses threads
//! for deallocation:
//! - Callers claim up to `count - 1` idle workers in one lock-free `AtomicU64`
//!   CAS (gaining exclusive ownership of both those workers and their slot
//!   buffers until the caller releases the bitmask).
//! - Single wakeup, single barrier: each claimed worker encodes its chunk
//!   directly into its slot's reusable buffer with a warm `TL_PIECE_CACHE`,
//!   decrements `remaining`, and parks immediately (zero second barrier!).
//! - Once `remaining == 0`, the caller reads the disjoint slot buffers into the
//!   final `out`/`edges`, clears/trims the slot buffers in place (zero
//!   cross-thread `free()`!), and releases all claimed bits back to `idle_mask`
//!   in one atomic `fetch_or`.
//! - Under heavy multi-rank / C=1024 saturation when fewer workers are idle,
//!   callers degrade gracefully to dynamic work-stealing ([`try_run_indexed`])
//!   or direct caller-thread execution with zero deadlock and zero thread
//!   oversubscription.

use std::cell::{RefCell, UnsafeCell};
use std::panic::{self, AssertUnwindSafe};
use std::ptr;
use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::thread::{self, Thread};

/// Raw mutable pointer wrapper for parallel disjoint-slice scatter/fill across
/// [`run_parallel`] / [`run_parallel_unit`] workers.
#[derive(Clone, Copy)]
pub(super) struct SyncMutPtr<T>(*mut T);

// SAFETY: Callers using `SyncMutPtr<T>` must guarantee that concurrent threads
// only access strictly disjoint index ranges within the pointed-to allocation.
unsafe impl<T: Send> Send for SyncMutPtr<T> {}
// SAFETY: Same disjoint-range invariant as `Send` above.
unsafe impl<T: Send> Sync for SyncMutPtr<T> {}

impl<T> SyncMutPtr<T> {
    #[inline(always)]
    pub(super) const fn new(ptr: *mut T) -> Self {
        Self(ptr)
    }

    #[inline(always)]
    pub(super) const fn as_ptr(&self) -> *mut T {
        self.0
    }
}

/// Maximum persistent pool workers across the process (bits `0..16` in
/// `WorkerPool::idle_mask`).
const MAX_POOL_WORKERS: usize = 16;

/// Short caller-side spin iterations before parking when waiting for the final
/// active worker to finish (~1–2 µs). Only used when `remaining == 1` so we
/// never starve preempted sibling workers on loaded hosts.
const CALLER_SPIN_ITERS: usize = 128;

/// Maximum per-slot reusable `ids` capacity retained across calls (1 MiB =
/// 262,144 `u32`s, covering up to ~2M-token prompts at 8 threads with zero
/// reallocations while capping long-term RSS after extraordinary prompts).
const MAX_RETAINED_IDS_CAP: usize = 256 * 1024;

/// Maximum per-slot reusable `edges` capacity retained across calls (2 MiB =
/// 131,072 `(usize, usize)` pairs, covering up to ~1M-token prompts at 8
/// threads with zero reallocations).
const MAX_RETAINED_EDGES_CAP: usize = 128 * 1024;

/// Maximum chunks supported by the stack-allocated single-barrier slot path.
const MAX_SLOT_CHUNKS: usize = 16;

/// Reusable encoding output buffers owned permanently by one [`WorkerSlot`] (or
/// the calling thread's TLS scratch). Never moved across threads for drop,
/// eliminating worker `mmap` page faults and cross-thread `free()` contention.
struct SlotBuf {
    ids: Vec<u32>,
    edges: Vec<(usize, usize)>,
}

impl SlotBuf {
    const fn new() -> Self {
        Self {
            ids: Vec::new(),
            edges: Vec::new(),
        }
    }

    #[inline]
    fn clear_and_trim(&mut self) {
        self.ids.clear();
        self.edges.clear();
        if self.ids.capacity() > MAX_RETAINED_IDS_CAP {
            self.ids = Vec::new();
        }
        if self.edges.capacity() > MAX_RETAINED_EDGES_CAP {
            self.edges = Vec::new();
        }
    }
}

thread_local! {
    static CALLER_SCRATCH: RefCell<SlotBuf> = const { RefCell::new(SlotBuf::new()) };
}

/// Stack-pinned dispatch header stored in `WorkerSlot::task`.
struct WorkerTask {
    exec: unsafe fn(*const (), usize, *mut SlotBuf),
    ctx: *const (),
    chunk_idx: usize,
    /// When true, the worker restores its own bit in `idle_mask` immediately
    /// after `exec` returns (used by `run_indexed`). When false, the caller
    /// holds the bit until it finishes reading `slot.buf` and restores the full
    /// bitmask in one atomic `fetch_or` (used by single-barrier slot-buffer
    /// parallel encoding).
    worker_releases_bit: bool,
}

/// Cache-line-aligned per-worker dispatch slot so adjacent pool workers never
/// false-share their atomic task pointers or reusable buffers.
#[repr(C, align(64))]
struct WorkerSlot {
    task: AtomicPtr<WorkerTask>,
    thread: OnceLock<Thread>,
    buf: UnsafeCell<SlotBuf>,
}

// SAFETY: `WorkerSlot::buf` is accessed exclusively by the worker during `exec`
// (between caller's `Release` store to `task` and worker's `AcqRel` decrement
// of `remaining`) and exclusively by the caller after `remaining == 0`
// (`Acquire`) while the slot's bit in `idle_mask` remains 0.
unsafe impl Sync for WorkerSlot {}

impl WorkerSlot {
    fn new() -> Self {
        Self {
            task: AtomicPtr::new(ptr::null_mut()),
            thread: OnceLock::new(),
            buf: UnsafeCell::new(SlotBuf::new()),
        }
    }
}

struct WorkerPool {
    idle_mask: AtomicU64,
    workers: Box<[WorkerSlot]>,
}

impl WorkerPool {
    fn global() -> &'static Self {
        static POOL: OnceLock<WorkerPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let count = super::host_parallelism()
                .max(super::configured_tokenizer_threads())
                .clamp(1, MAX_POOL_WORKERS);
            let workers: Vec<WorkerSlot> = (0..count).map(|_| WorkerSlot::new()).collect();
            let idle_mask = if count == 64 {
                u64::MAX
            } else {
                (1u64 << count) - 1
            };
            WorkerPool {
                idle_mask: AtomicU64::new(idle_mask),
                workers: workers.into_boxed_slice(),
            }
        })
    }

    /// Atomically claim up to `want` idle workers via one lock-free CAS loop.
    #[inline]
    fn claim_idle(&self, want: usize) -> (u64, usize) {
        if want == 0 {
            return (0, 0);
        }
        loop {
            let cur = self.idle_mask.load(Ordering::Acquire);
            if cur == 0 {
                return (0, 0);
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
                return (take, n);
            }
        }
    }

    /// Return the thread handle for exclusively claimed slot `idx`, lazily
    /// spawning the persistent worker thread on first use.
    fn ensure_worker_thread(&'static self, idx: usize) -> Option<&'static Thread> {
        let slot = &self.workers[idx];
        if let Some(t) = slot.thread.get() {
            return Some(t);
        }
        let bit = 1u64 << idx;
        let handle = thread::Builder::new()
            .name(format!("ember-tok-{idx}"))
            .spawn(move || worker_loop(self, idx, bit))
            .ok()?;
        let t = handle.thread().clone();
        Some(slot.thread.get_or_init(|| t))
    }
}

/// Persistent worker entry point. Sleeps in `thread::park()` when idle (0% CPU)
/// and keeps both its [`super::piece_cache::TL_PIECE_CACHE`] and `slot.buf`
/// warm across prompts.
fn worker_loop(pool: &'static WorkerPool, idx: usize, bit: u64) {
    let slot = &pool.workers[idx];
    loop {
        let ptr = slot.task.load(Ordering::Acquire);
        if ptr.is_null() {
            thread::park();
            continue;
        }
        // Clear `slot.task` while bit `idx` is still 0 (exclusive ownership).
        slot.task.store(ptr::null_mut(), Ordering::Relaxed);

        // SAFETY: `ptr` points to a live caller-stack `WorkerTask` pinned by
        // the caller's drop guard until `exec` signals completion.
        let (exec, ctx, chunk_idx, worker_releases_bit) = unsafe {
            let task = &*ptr;
            (
                task.exec,
                task.ctx,
                task.chunk_idx,
                task.worker_releases_bit,
            )
        };
        // SAFETY: While bit `idx` is 0 and before `exec` signals `remaining`,
        // this worker holds exclusive access to `slot.buf`. Passing a raw
        // pointer ensures the `&mut SlotBuf` borrow ends strictly before
        // `remaining.fetch_sub(1, AcqRel)` publishes `slot.buf` to the caller.
        unsafe {
            exec(ctx, chunk_idx, slot.buf.get());
        }

        if worker_releases_bit {
            pool.idle_mask.fetch_or(bit, Ordering::Release);
        }
    }
}

#[inline]
fn wait_for_zero(counter: &AtomicUsize) {
    let cur = counter.load(Ordering::Acquire);
    if cur == 0 {
        return;
    }
    if cur == 1 {
        for _ in 0..CALLER_SPIN_ITERS {
            if counter.load(Ordering::Acquire) == 0 {
                return;
            }
            std::hint::spin_loop();
        }
    }
    while counter.load(Ordering::Acquire) != 0 {
        thread::park();
    }
}

/// Append a strictly-ascending chunk edge list shifted by `base_tok`, only
/// deduplicating at the single boundary seam against `edges.last()`.
#[inline]
fn extend_edges_shifted(
    edges: &mut Vec<(usize, usize)>,
    part_edges: &[(usize, usize)],
    base_tok: usize,
) {
    debug_assert!(part_edges.windows(2).all(|w| w[0].0 < w[1].0));
    if let Some(&(first_byte, first_tok)) = part_edges.first() {
        if let Some(last) = edges.last_mut() {
            if last.0 == first_byte {
                last.1 = base_tok + first_tok;
            } else {
                edges.push((first_byte, base_tok + first_tok));
            }
        } else {
            edges.push((first_byte, base_tok + first_tok));
        }
        edges.extend(
            part_edges[1..]
                .iter()
                .map(|&(byte, tok)| (byte, base_tok + tok)),
        );
    }
}

// ---------------------------------------------------------------------------
// Primitive 1: single-phase dynamic work-stealing `run_indexed`
// ---------------------------------------------------------------------------

struct IndexedCtx {
    run: unsafe fn(*const (), usize),
    env: *const (),
    next_task: AtomicUsize,
    count: usize,
    remaining: AtomicUsize,
    caller: Thread,
}

// SAFETY: Shared only across workers synchronised via `WorkerSlot::task` and
// pinned on the caller's stack by `WaitGuard` until `remaining == 0`.
unsafe impl Sync for IndexedCtx {}

struct WaitGuard<'a> {
    remaining: &'a AtomicUsize,
}

impl Drop for WaitGuard<'_> {
    fn drop(&mut self) {
        wait_for_zero(self.remaining);
    }
}

struct SyncResultSlots<T> {
    slots: Vec<UnsafeCell<Option<thread::Result<T>>>>,
}

// SAFETY: Each index `0..slots.len()` is claimed uniquely via `fetch_add(1)`.
unsafe impl<T: Send> Sync for SyncResultSlots<T> {}

struct RunEnv<'a, T, F> {
    f: &'a F,
    results: &'a SyncResultSlots<T>,
}

/// # Safety
/// `env_ptr` must point to a live `RunEnv<T, F>` and `idx < results.slots.len()`
/// must be uniquely claimed by the calling thread.
unsafe fn run_trampoline<T: Send, F: Fn(usize) -> T + Sync>(env_ptr: *const (), idx: usize) {
    // SAFETY: Caller guarantees `env_ptr` points to a live `RunEnv<T, F>`.
    let env = unsafe { &*(env_ptr as *const RunEnv<'_, T, F>) };
    let outcome = panic::catch_unwind(AssertUnwindSafe(|| (env.f)(idx)));
    // SAFETY: `idx` is uniquely claimed via `AtomicUsize::fetch_add`.
    unsafe {
        *env.results.slots[idx].get() = Some(outcome);
    }
}

/// # Safety
/// `ctx_ptr` must point to a live `IndexedCtx` pinned by `WaitGuard`.
unsafe fn exec_indexed_worker(ctx_ptr: *const (), _chunk_idx: usize, _buf: *mut SlotBuf) {
    // SAFETY: Caller pinned `IndexedCtx` on its stack until `remaining == 0`.
    let ctx = unsafe { &*(ctx_ptr as *const IndexedCtx) };
    loop {
        let idx = ctx.next_task.fetch_add(1, Ordering::Relaxed);
        if idx >= ctx.count {
            break;
        }
        // SAFETY: `idx < ctx.count` is unique and `ctx.run` catches panics.
        unsafe {
            (ctx.run)(ctx.env, idx);
        }
    }
    let caller = ctx.caller.clone();
    if ctx.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
        caller.unpark();
    }
}

/// Execute `f(0), ..., f(count - 1)` across up to `count - 1` claimed idle pool
/// workers plus the calling thread, returning results in index order `0..count`.
pub(super) fn run_indexed<T, F>(count: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync,
{
    if count == 0 {
        return Vec::new();
    }
    if count == 1 {
        return vec![f(0)];
    }
    let pool = WorkerPool::global();
    let (claimed_mask, claimed_count) = pool.claim_idle(count - 1);
    run_indexed_with_claimed(pool, claimed_mask, claimed_count, count, f)
}

fn run_indexed_with_claimed<T, F>(
    pool: &'static WorkerPool,
    claimed_mask: u64,
    claimed_count: usize,
    count: usize,
    f: F,
) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync,
{
    if claimed_count == 0 {
        return (0..count).map(f).collect();
    }

    let mut slot_vec = Vec::with_capacity(count);
    for _ in 0..count {
        slot_vec.push(UnsafeCell::new(None));
    }
    let results = SyncResultSlots { slots: slot_vec };
    let env = RunEnv {
        f: &f,
        results: &results,
    };
    let ctx = IndexedCtx {
        run: run_trampoline::<T, F>,
        env: (&env as *const RunEnv<'_, T, F>).cast::<()>(),
        next_task: AtomicUsize::new(0),
        count,
        remaining: AtomicUsize::new(claimed_count),
        caller: thread::current(),
    };
    let task = WorkerTask {
        exec: exec_indexed_worker,
        ctx: (&ctx as *const IndexedCtx).cast::<()>(),
        chunk_idx: 0,
        worker_releases_bit: true,
    };
    let task_ptr = (&task as *const WorkerTask).cast_mut();

    let guard = WaitGuard {
        remaining: &ctx.remaining,
    };

    let mut mask = claimed_mask;
    while mask != 0 {
        let idx = mask.trailing_zeros() as usize;
        let bit = 1u64 << idx;
        mask ^= bit;
        if let Some(worker_thread) = pool.ensure_worker_thread(idx) {
            pool.workers[idx].task.store(task_ptr, Ordering::Release);
            worker_thread.unpark();
        } else {
            pool.idle_mask.fetch_or(bit, Ordering::Release);
            ctx.remaining.fetch_sub(1, Ordering::AcqRel);
        }
    }

    loop {
        let idx = ctx.next_task.fetch_add(1, Ordering::Relaxed);
        if idx >= count {
            break;
        }
        // SAFETY: `env` is live on our stack and `idx < count` is unique.
        unsafe {
            run_trampoline::<T, F>(ctx.env, idx);
        }
    }

    drop(guard);

    let mut out = Vec::with_capacity(count);
    let mut first_panic = None;
    for cell in results.slots {
        match cell
            .into_inner()
            .expect("every task index 0..count must be executed once")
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
        panic::resume_unwind(payload);
    }
    out
}

/// Execute `f(0), ..., f(count - 1)` across up to `max_threads.min(count) - 1`
/// claimed idle pool workers plus the calling thread, returning results in
/// index order `0..count`.
pub(super) fn run_parallel<T, F>(count: usize, max_threads: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync,
{
    if count == 0 {
        return Vec::new();
    }
    if count == 1 || max_threads <= 1 {
        return (0..count).map(f).collect();
    }
    let want = max_threads.min(count).saturating_sub(1);
    let pool = WorkerPool::global();
    let (claimed_mask, claimed_count) = pool.claim_idle(want);
    run_indexed_with_claimed(pool, claimed_mask, claimed_count, count, f)
}

/// Fallible wrapper around [`run_parallel`] returning the first error in index
/// order `0..count`.
pub(super) fn try_run_parallel<T, E, F>(count: usize, max_threads: usize, f: F) -> Result<Vec<T>, E>
where
    T: Send,
    E: Send,
    F: Fn(usize) -> Result<T, E> + Sync,
{
    run_parallel(count, max_threads, f).into_iter().collect()
}

struct UnitRunEnv<'a, F> {
    f: &'a F,
    first_panic: Mutex<Option<Box<dyn std::any::Any + Send>>>,
}

/// # Safety
/// `env_ptr` must point to a live `UnitRunEnv<F>` and `idx` must be uniquely
/// claimed by the calling thread.
unsafe fn run_unit_trampoline<F: Fn(usize) + Sync>(env_ptr: *const (), idx: usize) {
    // SAFETY: Caller guarantees `env_ptr` points to a live `UnitRunEnv<F>`.
    let env = unsafe { &*(env_ptr as *const UnitRunEnv<'_, F>) };
    if let Err(payload) = panic::catch_unwind(AssertUnwindSafe(|| (env.f)(idx))) {
        let mut slot = env
            .first_panic
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if slot.is_none() {
            *slot = Some(payload);
        }
    }
}

/// Execute `f(0), ..., f(count - 1)` for side effects (e.g. parallel disjoint-
/// slice scatter/fill) across up to `max_threads.min(count) - 1` claimed idle
/// pool workers plus the calling thread, with zero result-vector allocation.
pub(super) fn run_parallel_unit<F>(count: usize, max_threads: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    if count == 0 {
        return;
    }
    if count == 1 || max_threads <= 1 {
        for idx in 0..count {
            f(idx);
        }
        return;
    }
    let want = max_threads.min(count).saturating_sub(1);
    let pool = WorkerPool::global();
    let (claimed_mask, claimed_count) = pool.claim_idle(want);
    if claimed_count == 0 {
        for idx in 0..count {
            f(idx);
        }
        return;
    }

    let env = UnitRunEnv {
        f: &f,
        first_panic: Mutex::new(None),
    };
    let ctx = IndexedCtx {
        run: run_unit_trampoline::<F>,
        env: (&env as *const UnitRunEnv<'_, F>).cast::<()>(),
        next_task: AtomicUsize::new(0),
        count,
        remaining: AtomicUsize::new(claimed_count),
        caller: thread::current(),
    };
    let task = WorkerTask {
        exec: exec_indexed_worker,
        ctx: (&ctx as *const IndexedCtx).cast::<()>(),
        chunk_idx: 0,
        worker_releases_bit: true,
    };
    let task_ptr = (&task as *const WorkerTask).cast_mut();

    let guard = WaitGuard {
        remaining: &ctx.remaining,
    };

    let mut mask = claimed_mask;
    while mask != 0 {
        let idx = mask.trailing_zeros() as usize;
        let bit = 1u64 << idx;
        mask ^= bit;
        if let Some(worker_thread) = pool.ensure_worker_thread(idx) {
            pool.workers[idx].task.store(task_ptr, Ordering::Release);
            worker_thread.unpark();
        } else {
            pool.idle_mask.fetch_or(bit, Ordering::Release);
            ctx.remaining.fetch_sub(1, Ordering::AcqRel);
        }
    }

    loop {
        let idx = ctx.next_task.fetch_add(1, Ordering::Relaxed);
        if idx >= count {
            break;
        }
        // SAFETY: `env` is live on our stack and `idx < count` is unique.
        unsafe {
            run_unit_trampoline::<F>(ctx.env, idx);
        }
    }

    drop(guard);

    if let Some(payload) = env
        .first_panic
        .into_inner()
        .unwrap_or_else(|poison| poison.into_inner())
    {
        panic::resume_unwind(payload);
    }
}

/// Fallible wrapper around [`run_indexed`] returning the first error in index
/// order `0..count`.
pub(super) fn try_run_indexed<T, E, F>(count: usize, f: F) -> Result<Vec<T>, E>
where
    T: Send,
    E: Send,
    F: Fn(usize) -> Result<T, E> + Sync,
{
    run_indexed(count, f).into_iter().collect()
}

// ---------------------------------------------------------------------------
// Primitive 2: single-barrier worker-slot-buffer parallel encode
// ---------------------------------------------------------------------------

type EdgePair = (usize, usize);
type SlotEncodeFn = unsafe fn(*const (), usize, &mut Vec<u32>, &mut Vec<EdgePair>);
type PromptPart = (Vec<u32>, Vec<EdgePair>);

enum ChunkStatus<E> {
    Ok,
    Err(E),
    Panic(Box<dyn std::any::Any + Send>),
}

struct SlotEncodeCtx {
    encode: SlotEncodeFn,
    env: *const (),
    remaining: AtomicUsize,
    caller: Thread,
}

// SAFETY: Shared only across workers synchronised via `WorkerSlot::task` and
// pinned on the caller's stack by `SlotBatchGuard` until `remaining == 0`.
unsafe impl Sync for SlotEncodeCtx {}

struct SlotEncodeEnv<'a, E, F> {
    f: &'a F,
    statuses: &'a [UnsafeCell<Option<ChunkStatus<E>>>; MAX_SLOT_CHUNKS],
}

/// # Safety
/// `env_ptr` must point to a live `SlotEncodeEnv<E, F>` and `chunk_idx` must be
/// uniquely owned by the calling thread.
unsafe fn slot_encode_trampoline<
    E: Send,
    F: Fn(usize, &mut Vec<u32>, &mut Vec<(usize, usize)>) -> Result<(), E> + Sync,
>(
    env_ptr: *const (),
    chunk_idx: usize,
    ids: &mut Vec<u32>,
    edges: &mut Vec<(usize, usize)>,
) {
    // SAFETY: Caller guarantees `env_ptr` points to a live `SlotEncodeEnv<E, F>`.
    let env = unsafe { &*(env_ptr as *const SlotEncodeEnv<'_, E, F>) };
    let status = match panic::catch_unwind(AssertUnwindSafe(|| (env.f)(chunk_idx, ids, edges))) {
        Ok(Ok(())) => ChunkStatus::Ok,
        Ok(Err(err)) => ChunkStatus::Err(err),
        Err(payload) => ChunkStatus::Panic(payload),
    };
    // SAFETY: `chunk_idx < MAX_SLOT_CHUNKS` is uniquely owned by this thread.
    unsafe {
        *env.statuses[chunk_idx].get() = Some(status);
    }
}

/// # Safety
/// `ctx_ptr` must point to a live `SlotEncodeCtx` pinned by `SlotBatchGuard`,
/// and `buf_ptr` must be exclusively owned by this worker until `remaining` is
/// decremented.
unsafe fn exec_slot_encode_worker(ctx_ptr: *const (), chunk_idx: usize, buf_ptr: *mut SlotBuf) {
    // SAFETY: Caller pinned `SlotEncodeCtx` on its stack until `remaining == 0`.
    let ctx = unsafe { &*(ctx_ptr as *const SlotEncodeCtx) };
    {
        // SAFETY: Exclusive access to `buf_ptr` holds strictly until we release
        // ownership via `ctx.remaining.fetch_sub(1, AcqRel)` below.
        let buf = unsafe { &mut *buf_ptr };
        buf.ids.clear();
        buf.edges.clear();
        // SAFETY: `ctx.env` is live and `chunk_idx` is exclusively owned by this worker.
        unsafe {
            (ctx.encode)(ctx.env, chunk_idx, &mut buf.ids, &mut buf.edges);
        }
    }
    let caller = ctx.caller.clone();
    if ctx.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
        caller.unpark();
    }
}

/// Drop guard that unconditionally waits for every dispatched worker to finish
/// touching caller stack memory, clears/trims all claimed slot buffers, and
/// returns the claimed worker bits to `pool.idle_mask` — even on panic or error.
struct SlotBatchGuard<'a> {
    pool: &'static WorkerPool,
    remaining: &'a AtomicUsize,
    held_mask: u64,
}

impl SlotBatchGuard<'_> {
    #[inline]
    fn wait_workers(&self) {
        wait_for_zero(self.remaining);
    }
}

impl Drop for SlotBatchGuard<'_> {
    fn drop(&mut self) {
        wait_for_zero(self.remaining);
        let mut m = self.held_mask;
        while m != 0 {
            let slot_idx = m.trailing_zeros() as usize;
            m ^= 1u64 << slot_idx;
            // SAFETY: `remaining == 0` (`Acquire`) and bit `slot_idx` is still
            // 0 in `idle_mask`, so caller holds exclusive access to `slot.buf`.
            unsafe {
                (*self.pool.workers[slot_idx].buf.get()).clear_and_trim();
            }
        }
        if self.held_mask != 0 {
            self.pool
                .idle_mask
                .fetch_or(self.held_mask, Ordering::Release);
            self.held_mask = 0;
        }
    }
}

/// Single-barrier parallel `ids`-only encode using worker-owned reusable slot
/// buffers (zero worker `mmap`, zero cross-thread `free()`).
pub(super) fn try_run_slot_ids<E, F>(count: usize, out: &mut Vec<u32>, f: F) -> Result<(), E>
where
    E: Send,
    F: Fn(usize, &mut Vec<u32>) -> Result<(), E> + Sync,
{
    if count == 0 {
        return Ok(());
    }
    if count == 1 {
        if out.is_empty() {
            if let Err(err) = f(0, out) {
                out.clear();
                return Err(err);
            }
            return Ok(());
        }
        return CALLER_SCRATCH.with(|cell| {
            let mut fallback = SlotBuf::new();
            let mut borrow = cell.try_borrow_mut().ok();
            let res = {
                let scratch = borrow.as_deref_mut().unwrap_or(&mut fallback);
                scratch.ids.clear();
                let res = f(0, &mut scratch.ids);
                if res.is_ok() {
                    out.extend_from_slice(&scratch.ids);
                }
                res
            };
            if let Some(mut s) = borrow {
                s.clear_and_trim();
            }
            res
        });
    }
    let pool = WorkerPool::global();
    let (claimed_mask, claimed_count) = pool.claim_idle(count - 1);
    if claimed_count == 0 {
        let orig_len = out.len();
        let res = CALLER_SCRATCH.with(|cell| {
            let mut fallback = SlotBuf::new();
            let mut borrow = cell.try_borrow_mut().ok();
            let res = (|| {
                for idx in 0..count {
                    let scratch = borrow.as_deref_mut().unwrap_or(&mut fallback);
                    scratch.ids.clear();
                    f(idx, &mut scratch.ids)?;
                    out.extend_from_slice(&scratch.ids);
                }
                Ok(())
            })();
            if let Some(mut s) = borrow {
                s.clear_and_trim();
            }
            res
        });
        if res.is_err() {
            out.truncate(orig_len);
        }
        return res;
    }
    if claimed_count < count - 1 || count > MAX_SLOT_CHUNKS {
        let parts: Vec<Result<Vec<u32>, E>> =
            run_indexed_with_claimed(pool, claimed_mask, claimed_count, count, |idx| {
                let mut ids = Vec::new();
                f(idx, &mut ids)?;
                Ok(ids)
            });
        let parts: Vec<Vec<u32>> = parts.into_iter().collect::<Result<Vec<_>, E>>()?;
        let total: usize = parts.iter().map(Vec::len).sum();
        out.reserve(total);
        for part in parts {
            out.extend_from_slice(&part);
        }
        return Ok(());
    }

    let wrap = |idx: usize, ids: &mut Vec<u32>, _edges: &mut Vec<(usize, usize)>| f(idx, ids);
    run_slot_batch_core(pool, claimed_mask, count, out, None, wrap)
}

/// Single-barrier parallel `(ids, edges)` prompt encode using worker-owned
/// reusable slot buffers (zero worker `mmap`, zero cross-thread `free()`,
/// seam-only edge deduplication).
pub(super) fn try_run_slot_prompt<E, F>(
    count: usize,
    out: &mut Vec<u32>,
    edges: &mut Vec<(usize, usize)>,
    f: F,
) -> Result<(), E>
where
    E: Send,
    F: Fn(usize, &mut Vec<u32>, &mut Vec<(usize, usize)>) -> Result<(), E> + Sync,
{
    if count == 0 {
        return Ok(());
    }
    if count == 1 {
        if out.is_empty() {
            let mut local_edges = Vec::new();
            if let Err(err) = f(0, out, &mut local_edges) {
                out.clear();
                return Err(err);
            }
            extend_edges_shifted(edges, &local_edges, 0);
            return Ok(());
        }
        return CALLER_SCRATCH.with(|cell| {
            let mut fallback = SlotBuf::new();
            let mut borrow = cell.try_borrow_mut().ok();
            let res = {
                let scratch = borrow.as_deref_mut().unwrap_or(&mut fallback);
                scratch.ids.clear();
                scratch.edges.clear();
                let res = f(0, &mut scratch.ids, &mut scratch.edges);
                if res.is_ok() {
                    let base_tok = out.len();
                    out.extend_from_slice(&scratch.ids);
                    extend_edges_shifted(edges, &scratch.edges, base_tok);
                }
                res
            };
            if let Some(mut s) = borrow {
                s.clear_and_trim();
            }
            res
        });
    }

    let pool = WorkerPool::global();
    let (claimed_mask, claimed_count) = pool.claim_idle(count - 1);
    if claimed_count == 0 {
        let orig_out_len = out.len();
        let orig_edges_len = edges.len();
        let orig_last_edge = edges.last().copied();
        let res = CALLER_SCRATCH.with(|cell| {
            let mut fallback = SlotBuf::new();
            let mut borrow = cell.try_borrow_mut().ok();
            let res = (|| {
                for idx in 0..count {
                    let scratch = borrow.as_deref_mut().unwrap_or(&mut fallback);
                    scratch.ids.clear();
                    scratch.edges.clear();
                    f(idx, &mut scratch.ids, &mut scratch.edges)?;
                    let base_tok = out.len();
                    out.extend_from_slice(&scratch.ids);
                    extend_edges_shifted(edges, &scratch.edges, base_tok);
                }
                Ok(())
            })();
            if let Some(mut s) = borrow {
                s.clear_and_trim();
            }
            res
        });
        if res.is_err() {
            out.truncate(orig_out_len);
            edges.truncate(orig_edges_len);
            if let (Some(prev), Some(last)) = (orig_last_edge, edges.last_mut()) {
                *last = prev;
            }
        }
        return res;
    }

    if claimed_count < count - 1 || count > MAX_SLOT_CHUNKS {
        let parts: Vec<Result<PromptPart, E>> =
            run_indexed_with_claimed(pool, claimed_mask, claimed_count, count, |idx| {
                let mut ids = Vec::new();
                let mut local_edges = Vec::new();
                f(idx, &mut ids, &mut local_edges)?;
                Ok((ids, local_edges))
            });
        let parts: Vec<PromptPart> = parts.into_iter().collect::<Result<Vec<_>, E>>()?;
        let total_ids: usize = parts.iter().map(|(ids, _)| ids.len()).sum();
        let total_edges: usize = parts.iter().map(|(_, e)| e.len()).sum();
        out.reserve(total_ids);
        edges.reserve(total_edges.saturating_add(1));
        for (part_ids, part_edges) in parts {
            let base_tok = out.len();
            out.extend_from_slice(&part_ids);
            extend_edges_shifted(edges, &part_edges, base_tok);
        }
        return Ok(());
    }

    run_slot_batch_core(pool, claimed_mask, count, out, Some(edges), f)
}

fn run_slot_batch_core<E, F>(
    pool: &'static WorkerPool,
    claimed_mask: u64,
    count: usize,
    out: &mut Vec<u32>,
    mut edges_opt: Option<&mut Vec<(usize, usize)>>,
    f: F,
) -> Result<(), E>
where
    E: Send,
    F: Fn(usize, &mut Vec<u32>, &mut Vec<(usize, usize)>) -> Result<(), E> + Sync,
{
    debug_assert!((2..=MAX_SLOT_CHUNKS).contains(&count));
    debug_assert_eq!(claimed_mask.count_ones() as usize, count - 1);

    let statuses: [UnsafeCell<Option<ChunkStatus<E>>>; MAX_SLOT_CHUNKS] =
        std::array::from_fn(|_| UnsafeCell::new(None));
    let env = SlotEncodeEnv {
        f: &f,
        statuses: &statuses,
    };
    let ctx = SlotEncodeCtx {
        encode: slot_encode_trampoline::<E, F>,
        env: (&env as *const SlotEncodeEnv<'_, E, F>).cast::<()>(),
        remaining: AtomicUsize::new(count - 1),
        caller: thread::current(),
    };
    let tasks: [WorkerTask; MAX_SLOT_CHUNKS] = std::array::from_fn(|c| WorkerTask {
        exec: exec_slot_encode_worker,
        ctx: (&ctx as *const SlotEncodeCtx).cast::<()>(),
        chunk_idx: c,
        worker_releases_bit: false,
    });

    // Map each chunk `0..count-1` to its claimed worker slot (or `usize::MAX`
    // if thread creation failed and caller must execute it locally).
    let mut chunk_slot = [usize::MAX; MAX_SLOT_CHUNKS];
    let guard = SlotBatchGuard {
        pool,
        remaining: &ctx.remaining,
        held_mask: claimed_mask,
    };

    let mut mask = claimed_mask;
    for chunk_idx in 0..(count - 1) {
        let slot_idx = mask.trailing_zeros() as usize;
        let bit = 1u64 << slot_idx;
        mask ^= bit;
        if let Some(worker_thread) = pool.ensure_worker_thread(slot_idx) {
            chunk_slot[chunk_idx] = slot_idx;
            let tp = (&tasks[chunk_idx] as *const WorkerTask).cast_mut();
            pool.workers[slot_idx].task.store(tp, Ordering::Release);
            worker_thread.unpark();
        } else {
            ctx.remaining.fetch_sub(1, Ordering::AcqRel);
        }
    }

    // Calling thread executes chunk `count - 1` (plus any rare spawn-failed
    // chunks) directly into its own reusable TLS scratch buffer.
    let caller_chunk = count - 1;
    let mut failed_bufs: Vec<(usize, SlotBuf)> = Vec::new();
    for (c, &slot) in chunk_slot.iter().enumerate().take(count - 1) {
        if slot == usize::MAX {
            let mut buf = SlotBuf::new();
            // SAFETY: `env` is live and chunk `c` was not dispatched.
            unsafe {
                (ctx.encode)(ctx.env, c, &mut buf.ids, &mut buf.edges);
            }
            failed_bufs.push((c, buf));
        }
    }

    CALLER_SCRATCH.with(|cell| {
        let mut fallback = SlotBuf::new();
        let mut tls_borrow = cell.try_borrow_mut().ok();
        let caller_buf = tls_borrow.as_deref_mut().unwrap_or(&mut fallback);
        caller_buf.ids.clear();
        caller_buf.edges.clear();
        // SAFETY: `env` is live and `caller_chunk` is exclusively owned by caller.
        unsafe {
            (ctx.encode)(
                ctx.env,
                caller_chunk,
                &mut caller_buf.ids,
                &mut caller_buf.edges,
            );
        }

        // Single barrier: wait for all dispatched workers to finish.
        guard.wait_workers();

        let mut first_panic = None;
        let mut first_err = None;
        for slot in statuses.iter().take(count) {
            // SAFETY: `remaining == 0` (`Acquire`), so no worker writes `statuses`.
            match unsafe { (*slot.get()).take() } {
                Some(ChunkStatus::Ok) => {}
                Some(ChunkStatus::Err(err)) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
                Some(ChunkStatus::Panic(payload)) => {
                    if first_panic.is_none() {
                        first_panic = Some(payload);
                    }
                }
                None => unreachable!("every chunk must record a status"),
            }
        }
        if first_panic.is_some() || first_err.is_some() {
            drop(guard);
            if let Some(s) = tls_borrow.as_deref_mut() {
                s.clear_and_trim();
            }
            if let Some(payload) = first_panic {
                panic::resume_unwind(payload);
            }
            return Err(first_err.expect("checked Some above"));
        }

        // Compute exact totals across all chunks, allocate once, and copy.
        let mut total_ids = caller_buf.ids.len();
        let mut total_edges = caller_buf.edges.len();
        for &slot_idx in chunk_slot.iter().take(count - 1) {
            if slot_idx != usize::MAX {
                // SAFETY: `remaining == 0` (`Acquire`) and bit `slot_idx` is still held.
                let b = unsafe { &*pool.workers[slot_idx].buf.get() };
                total_ids += b.ids.len();
                total_edges += b.edges.len();
            }
        }
        for (_, b) in &failed_bufs {
            total_ids += b.ids.len();
            total_edges += b.edges.len();
        }
        out.reserve(total_ids);
        if let Some(edges) = edges_opt.as_deref_mut() {
            edges.reserve(total_edges.saturating_add(1));
        }

        let mut failed_pos = 0usize;
        for &slot_idx in chunk_slot.iter().take(count - 1) {
            let b: &SlotBuf = if slot_idx != usize::MAX {
                // SAFETY: `remaining == 0` (`Acquire`) and bit `slot_idx` is still held.
                unsafe { &*pool.workers[slot_idx].buf.get() }
            } else {
                let (_, ref fb) = failed_bufs[failed_pos];
                failed_pos += 1;
                fb
            };
            let base_tok = out.len();
            out.extend_from_slice(&b.ids);
            if let Some(edges) = edges_opt.as_deref_mut() {
                extend_edges_shifted(edges, &b.edges, base_tok);
            }
        }
        let base_tok = out.len();
        out.extend_from_slice(&caller_buf.ids);
        if let Some(edges) = edges_opt {
            extend_edges_shifted(edges, &caller_buf.edges, base_tok);
        }

        // Release slot buffers (cleared in place, zero cross-thread free) and
        // restore `idle_mask` bits.
        drop(guard);
        if let Some(s) = tls_borrow.as_deref_mut() {
            s.clear_and_trim();
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_indexed_preserves_order_across_sizes_and_reentrancy() {
        for &count in &[0usize, 1, 2, 3, 7, 8, 17, 64] {
            let input: Vec<usize> = (0..count).map(|i| i * 3 + 7).collect();
            let got = run_indexed(count, |i| input[i] * 2);
            let want: Vec<usize> = input.iter().map(|v| v * 2).collect();
            assert_eq!(got, want, "count={count}");
        }

        let nested = run_indexed(8, |outer| {
            run_indexed(6, |inner| outer * 100 + inner)
                .into_iter()
                .sum::<usize>()
        });
        let want: Vec<usize> = (0..8)
            .map(|o| (0..6).map(|i| o * 100 + i).sum::<usize>())
            .collect();
        assert_eq!(nested, want);
    }

    #[test]
    fn run_indexed_propagates_worker_panic_and_keeps_pool_healthy() {
        let res = panic::catch_unwind(|| {
            run_indexed(8, |i| {
                if i == 5 {
                    panic!("deliberate worker panic at {i}");
                }
                i * 10
            })
        });
        assert!(res.is_err(), "panic must propagate to caller");

        let after = run_indexed(16, |i| i + 1);
        assert_eq!(after, (1..=16).collect::<Vec<_>>());
    }

    #[test]
    fn slot_batch_prompt_handles_seam_dedup_empty_chunks_errors_and_panics() {
        for &chunks in &[1usize, 2, 3, 5, 8] {
            let mut out = Vec::new();
            let mut edges = vec![(0usize, 0usize)];
            try_run_slot_prompt::<(), _>(chunks, &mut out, &mut edges, |c, ids, e| {
                match c {
                    0 => {
                        ids.extend_from_slice(&[10, 11]);
                        e.push((0, 1));
                        e.push((5, 2));
                    }
                    1 => {
                        ids.push(20);
                        e.push((5, 1));
                    }
                    2 => {
                        ids.extend_from_slice(&[30, 31]);
                        e.push((5, 1));
                        e.push((12, 2));
                    }
                    3 => {}
                    _ => {
                        let base_b = c * 10;
                        ids.push((c * 100) as u32);
                        e.push((base_b, 0));
                        e.push((base_b + 4, 1));
                    }
                }
                Ok(())
            })
            .unwrap();

            let mut want_ids = Vec::new();
            let mut want_edges = vec![(0usize, 0usize)];
            let push_e = |es: &mut Vec<(usize, usize)>, b: usize, t: usize| {
                if let Some(last) = es.last_mut() {
                    if last.0 == b {
                        last.1 = t;
                        return;
                    }
                }
                es.push((b, t));
            };
            for c in 0..chunks {
                let base = want_ids.len();
                match c {
                    0 => {
                        want_ids.extend_from_slice(&[10, 11]);
                        push_e(&mut want_edges, 0, base + 1);
                        push_e(&mut want_edges, 5, base + 2);
                    }
                    1 => {
                        want_ids.push(20);
                        push_e(&mut want_edges, 5, base + 1);
                    }
                    2 => {
                        want_ids.extend_from_slice(&[30, 31]);
                        push_e(&mut want_edges, 5, base + 1);
                        push_e(&mut want_edges, 12, base + 2);
                    }
                    3 => {}
                    _ => {
                        let base_b = c * 10;
                        want_ids.push((c * 100) as u32);
                        push_e(&mut want_edges, base_b, base);
                        push_e(&mut want_edges, base_b + 4, base + 1);
                    }
                }
            }
            assert_eq!(out, want_ids, "ids mismatch chunks={chunks}");
            assert_eq!(edges, want_edges, "edges mismatch chunks={chunks}");
        }

        for &chunks in &[4usize, 8, 20] {
            let mut out = Vec::new();
            let err = try_run_slot_ids(chunks, &mut out, |c, ids| {
                if c == 2 {
                    return Err("boom");
                }
                ids.push(c as u32);
                Ok(())
            });
            assert_eq!(err, Err("boom"), "chunks={chunks}");

            let panicked = panic::catch_unwind(|| {
                let mut o = Vec::new();
                let _ = try_run_slot_ids::<(), _>(chunks, &mut o, |c, ids| {
                    if c == 3 {
                        panic!("deliberate slot-batch panic");
                    }
                    ids.push(c as u32);
                    Ok(())
                });
            });
            assert!(panicked.is_err(), "chunks={chunks}");
        }

        let mut ok_out = Vec::new();
        try_run_slot_ids::<(), _>(8, &mut ok_out, |c, ids| {
            ids.push((c + 1) as u32);
            Ok(())
        })
        .unwrap();
        assert_eq!(ok_out, vec![1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn inline_fallback_rolls_back_out_and_edges_on_mid_batch_error() {
        // Hold every idle worker bit so `try_run_slot_ids` and
        // `try_run_slot_prompt` take the `claimed_count == 0` fallback path.
        let pool = WorkerPool::global();
        let (held_mask, _) = pool.claim_idle(MAX_POOL_WORKERS);
        struct ReleaseMask(&'static WorkerPool, u64);
        impl Drop for ReleaseMask {
            fn drop(&mut self) {
                if self.1 != 0 {
                    self.0.idle_mask.fetch_or(self.1, Ordering::Release);
                }
            }
        }
        let _release = ReleaseMask(pool, held_mask);

        // `try_run_slot_ids` inline fallback rollback
        let mut ids_out = vec![99u32, 100u32];
        let err = try_run_slot_ids(4, &mut ids_out, |c, ids| {
            ids.push(c as u32);
            if c == 2 {
                return Err("ids-fail");
            }
            Ok(())
        });
        assert_eq!(err, Err("ids-fail"));
        assert_eq!(
            ids_out,
            vec![99u32, 100u32],
            "mid-batch error in inline fallback must leave `out` untouched"
        );

        // `try_run_slot_prompt` inline fallback rollback (including seam-deduped last edge)
        let mut p_out = vec![7u32, 8u32];
        let mut p_edges = vec![(0usize, 0usize), (5usize, 2usize)];
        let err = try_run_slot_prompt(4, &mut p_out, &mut p_edges, |c, ids, e| {
            if c == 0 {
                ids.push(11);
                // Overwrites existing last edge `(5, 2)` in place via seam dedup,
                // then appends `(9, 3)`.
                e.push((5, 1));
                e.push((9, 1));
                return Ok(());
            }
            if c == 1 {
                return Err("prompt-fail");
            }
            Ok(())
        });
        assert_eq!(err, Err("prompt-fail"));
        assert_eq!(p_out, vec![7u32, 8u32]);
        assert_eq!(
            p_edges,
            vec![(0usize, 0usize), (5usize, 2usize)],
            "mid-batch error in inline fallback must restore mutated seam edge and length"
        );

        // Single-chunk error rollback (including hostile mutation of callback's buffer)
        let mut single_out = vec![42u32];
        let mut single_edges = vec![(0usize, 0usize)];
        let err = try_run_slot_prompt(1, &mut single_out, &mut single_edges, |_, ids, e| {
            assert!(
                ids.is_empty(),
                "non-empty caller `out` must be isolated from single-chunk callback"
            );
            ids.clear();
            ids.push(55);
            e.push((0, 1));
            Err("single-fail")
        });
        assert_eq!(err, Err("single-fail"));
        assert_eq!(single_out, vec![42u32]);
        assert_eq!(single_edges, vec![(0usize, 0usize)]);

        // `#2451` review NOTE 1: hostile callback overwriting/clearing its buffer
        // before returning `Err` must never corrupt pre-existing elements of `out`
        // in either `count == 1` or inline `claimed_count == 0` paths.
        let mut hostile_single = vec![10u32, 20u32];
        let err = try_run_slot_ids(1, &mut hostile_single, |_, ids| {
            assert!(ids.is_empty());
            ids.clear();
            ids.push(999);
            Err("hostile-single")
        });
        assert_eq!(err, Err("hostile-single"));
        assert_eq!(hostile_single, vec![10u32, 20u32]);

        let mut hostile_inline = vec![10u32, 20u32];
        let err = try_run_slot_ids(3, &mut hostile_inline, |c, ids| {
            assert!(ids.is_empty());
            if c == 0 {
                ids.push(30);
                return Ok(());
            }
            ids.clear();
            ids.push(999);
            Err("hostile-inline")
        });
        assert_eq!(err, Err("hostile-inline"));
        assert_eq!(hostile_inline, vec![10u32, 20u32]);
    }

    #[test]
    fn run_parallel_and_unit_preserve_results_and_propagate_panics() {
        let got = run_parallel(16, 4, |i| i * 5 + 1);
        assert_eq!(got, (0..16).map(|i| i * 5 + 1).collect::<Vec<_>>());

        let mut buf = vec![0usize; 32];
        let ptr = SyncMutPtr::new(buf.as_mut_ptr());
        run_parallel_unit(32, 4, |i| {
            // SAFETY: Each `i` in `0..32` is uniquely claimed by one worker.
            unsafe {
                *ptr.as_ptr().add(i) = i * 7 + 3;
            }
        });
        assert_eq!(buf, (0..32).map(|i| i * 7 + 3).collect::<Vec<_>>());

        let panicked = panic::catch_unwind(|| {
            run_parallel_unit(16, 4, |i| {
                if i == 9 {
                    panic!("deliberate unit panic");
                }
            });
        });
        assert!(panicked.is_err());

        // Pool remains healthy after panic.
        let ok = run_parallel(8, 4, |i| i + 10);
        assert_eq!(ok, (10..18).collect::<Vec<_>>());
    }

    #[test]
    fn concurrent_callers_share_pool_without_deadlock_or_corruption() {
        thread::scope(|s| {
            let handles: Vec<_> = (0..8usize)
                .map(|rank| {
                    s.spawn(move || {
                        for iter in 0..64usize {
                            let seed = rank * 10_000 + iter;
                            let mut out = Vec::new();
                            let mut edges = vec![(0usize, 0usize)];
                            try_run_slot_prompt::<(), _>(
                                8,
                                &mut out,
                                &mut edges,
                                |chunk, ids, e| {
                                    let b0 = chunk * 100 + 1;
                                    ids.push((seed + chunk) as u32);
                                    e.push((b0, 0));
                                    e.push((b0 + 10, 1));
                                    Ok(())
                                },
                            )
                            .unwrap();
                            assert_eq!(out.len(), 8);
                            for (chunk, &tok) in out.iter().enumerate() {
                                assert_eq!(tok, (seed + chunk) as u32);
                            }
                            assert_eq!(edges.len(), 1 + 16);
                        }
                    })
                })
                .collect();
            for h in handles {
                h.join().expect("concurrent caller thread must succeed");
            }
        });
    }
}
