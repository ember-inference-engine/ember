//! Zen-3-safe runtime-dispatched AVX2 acceleration and persistent zero-spawn
//! band pool for multimodal image preprocessing (`vision`).
//!
//! All SIMD paths are strictly AVX2 / SSSE3 (never AVX-512), runtime-gated via
//! [`has_avx2`], and bit-identical (`0.0 ULP`) to the portable scalar routines:
//! 1. **Exact 2-limb `vpmaddwd` `Profile::Reference` (`i32` fixed-point):**
//!    splits every 23-bit signed tap weight `w == (w_hi << 11) + w_lo` into two
//!    signed `i16` halves (`w_lo ∈ [-1024, 1023]`, `w_hi ∈ [-32768, 32767]`)
//!    with explicit overflow bounds, unlocking 16-MAC/op `_mm256_madd_epi16`
//!    for both 16-pixel vertical passes and L1D-tiled 8-row transposed
//!    horizontal passes (arbitrary tap counts `1..=N`, eliminating the
//!    `max_len <= 8` cliff on 2K/4K downscales).
//! 2. **Strict IEEE-754 `Profile::Detail` (`f64`):**
//!    uses non-FMA `_mm256_mul_pd` + `_mm256_add_pd` in exact ascending tap
//!    order for both 4-row transposed horizontal passes and 8-pixel vertical
//!    passes, plus exact 4-lane `round_clamped_u8_avx2`.
//! 3. **16-pixel SSSE3/AVX2 `deinterleave_rgb_avx2`** and bit-exact AVX2 patch
//!    normalization directly into `&mut [MaybeUninit<f32>]`.
//! 4. **Persistent lock-free idle-bitmask band pool** sized via Linux
//!    cgroup-v2-aware [`vision_host_parallelism`], eliminating per-image
//!    `std::thread::scope` OS thread spawns while burning 0% CPU when idle.

use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::panic::{self, AssertUnwindSafe};
use std::ptr;
use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::thread::{self, Thread};

use super::Axis;

/// Cached runtime AVX2 check (`0` = uninitialized, `1` = unavailable, `2` = available).
#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn has_avx2() -> bool {
    static AVX2: AtomicU8 = AtomicU8::new(0);
    match AVX2.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let detected = std::is_x86_feature_detected!("avx2");
            AVX2.store(if detected { 2 } else { 1 }, Ordering::Relaxed);
            detected
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
pub(super) fn has_avx2() -> bool {
    false
}

/// Host CPU parallelism, respecting Linux cgroup v2 `/sys/fs/cgroup/cpu.max`
/// quotas so containerized deployments never oversubscribe worker threads.
pub(super) fn vision_host_parallelism() -> usize {
    static PARALLELISM: OnceLock<usize> = OnceLock::new();
    *PARALLELISM.get_or_init(|| {
        let avail = thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        #[cfg(target_os = "linux")]
        if let Ok(raw) = std::fs::read_to_string("/sys/fs/cgroup/cpu.max") {
            let mut parts = raw.split_whitespace();
            if let (Some(quota_str), Some(period_str)) = (parts.next(), parts.next()) {
                if let (Ok(quota), Ok(period)) =
                    (quota_str.parse::<u64>(), period_str.parse::<u64>())
                {
                    if quota > 0 && period > 0 {
                        let cgroup_cpus = (quota / period).max(1) as usize;
                        return avail.min(cgroup_cpus);
                    }
                }
            }
        }
        avail
    })
}

// ============================================================================
// Persistent lock-free idle-bitmask band pool (zero idle CPU, zero spawn churn)
// ============================================================================

const MAX_VISION_WORKERS: usize = 16;
const CALLER_SPIN_ITERS: usize = 128;

type BandRunFn = unsafe fn(*const (), usize);

struct BandCtx {
    run: BandRunFn,
    env: *const (),
    next_band: AtomicUsize,
    count: usize,
    remaining: AtomicUsize,
    caller: Thread,
}

// SAFETY: Shared only across pool workers synchronized via `VisionWorkerSlot::task`
// and pinned on the caller's stack by `WaitGuard` until `remaining == 0`.
unsafe impl Sync for BandCtx {}

struct BandTask {
    ctx: *const BandCtx,
}

#[repr(C, align(64))]
struct VisionWorkerSlot {
    task: AtomicPtr<BandTask>,
    thread: OnceLock<Thread>,
}

struct VisionPool {
    idle_mask: AtomicU64,
    workers: Box<[VisionWorkerSlot]>,
}

impl VisionPool {
    fn global() -> &'static Self {
        static POOL: OnceLock<VisionPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let count = vision_host_parallelism().clamp(1, MAX_VISION_WORKERS);
            let workers: Vec<VisionWorkerSlot> = (0..count)
                .map(|_| VisionWorkerSlot {
                    task: AtomicPtr::new(ptr::null_mut()),
                    thread: OnceLock::new(),
                })
                .collect();
            let idle_mask = if count == 64 {
                u64::MAX
            } else {
                (1u64 << count) - 1
            };
            VisionPool {
                idle_mask: AtomicU64::new(idle_mask),
                workers: workers.into_boxed_slice(),
            }
        })
    }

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

    fn ensure_worker(&'static self, idx: usize) -> Option<&'static Thread> {
        let slot = &self.workers[idx];
        if let Some(t) = slot.thread.get() {
            return Some(t);
        }
        let bit = 1u64 << idx;
        let handle = thread::Builder::new()
            .name(format!("ember-vis-{idx}"))
            .spawn(move || vision_worker_loop(self, idx, bit))
            .ok()?;
        let t = handle.thread().clone();
        Some(slot.thread.get_or_init(|| t))
    }
}

fn vision_worker_loop(pool: &'static VisionPool, idx: usize, bit: u64) {
    let slot = &pool.workers[idx];
    loop {
        let ptr = slot.task.load(Ordering::Acquire);
        if ptr.is_null() {
            thread::park();
            continue;
        }
        slot.task.store(ptr::null_mut(), Ordering::Relaxed);
        // SAFETY: `ptr` points to a live caller-stack `BandTask` pinned by
        // `WaitGuard` until this worker decrements `ctx.remaining`.
        let ctx = unsafe { &*(*ptr).ctx };
        loop {
            let band = ctx.next_band.fetch_add(1, Ordering::Relaxed);
            if band >= ctx.count {
                break;
            }
            // SAFETY: `band < ctx.count` is uniquely claimed and `ctx.run` catches panics.
            unsafe {
                (ctx.run)(ctx.env, band);
            }
        }
        let caller = ctx.caller.clone();
        if ctx.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            caller.unpark();
        }
        pool.idle_mask.fetch_or(bit, Ordering::Release);
    }
}

struct WaitGuard<'a> {
    remaining: &'a AtomicUsize,
}

impl Drop for WaitGuard<'_> {
    fn drop(&mut self) {
        let cur = self.remaining.load(Ordering::Acquire);
        if cur == 0 {
            return;
        }
        if cur == 1 {
            for _ in 0..CALLER_SPIN_ITERS {
                if self.remaining.load(Ordering::Acquire) == 0 {
                    return;
                }
                std::hint::spin_loop();
            }
        }
        while self.remaining.load(Ordering::Acquire) != 0 {
            thread::park();
        }
    }
}

struct PanicSlots {
    slots: Vec<UnsafeCell<Option<Box<dyn std::any::Any + Send>>>>,
}

// SAFETY: Each index `0..slots.len()` is uniquely claimed via `fetch_add(1)`.
unsafe impl Sync for PanicSlots {}

struct BandEnv<'a, F> {
    f: &'a F,
    panics: &'a PanicSlots,
}

/// # Safety
/// `env_ptr` must point to a live `BandEnv<F>` and `idx < panics.slots.len()`
/// must be uniquely owned by the calling thread.
unsafe fn band_trampoline<F: Fn(usize) + Sync>(env_ptr: *const (), idx: usize) {
    // SAFETY: Caller guarantees `env_ptr` points to a live `BandEnv<F>`.
    let env = unsafe { &*(env_ptr as *const BandEnv<'_, F>) };
    if let Err(payload) = panic::catch_unwind(AssertUnwindSafe(|| (env.f)(idx))) {
        // SAFETY: `idx` is uniquely claimed via `AtomicUsize::fetch_add`.
        unsafe {
            *env.panics.slots[idx].get() = Some(payload);
        }
    }
}

/// Execute `f(0), ..., f(count - 1)` across up to `(threads - 1)` claimed idle
/// persistent vision workers plus the calling thread. Degrades gracefully to
/// caller-thread execution when all workers are busy under concurrent load.
pub(super) fn run_bands_parallel<F: Fn(usize) + Sync>(count: usize, threads: usize, f: F) {
    if count == 0 {
        return;
    }
    if count == 1 || threads <= 1 {
        for i in 0..count {
            f(i);
        }
        return;
    }
    let want = threads.min(count).saturating_sub(1);
    let pool = VisionPool::global();
    let (claimed_mask, claimed_count) = pool.claim_idle(want);
    if claimed_count == 0 {
        for i in 0..count {
            f(i);
        }
        return;
    }

    let mut panic_vec = Vec::with_capacity(count);
    for _ in 0..count {
        panic_vec.push(UnsafeCell::new(None));
    }
    let panics = PanicSlots { slots: panic_vec };
    let env = BandEnv {
        f: &f,
        panics: &panics,
    };
    let ctx = BandCtx {
        run: band_trampoline::<F>,
        env: (&env as *const BandEnv<'_, F>).cast::<()>(),
        next_band: AtomicUsize::new(0),
        count,
        remaining: AtomicUsize::new(claimed_count),
        caller: thread::current(),
    };
    let task = BandTask {
        ctx: &ctx as *const BandCtx,
    };
    let task_ptr = (&task as *const BandTask).cast_mut();
    let guard = WaitGuard {
        remaining: &ctx.remaining,
    };

    let mut mask = claimed_mask;
    while mask != 0 {
        let idx = mask.trailing_zeros() as usize;
        let bit = 1u64 << idx;
        mask ^= bit;
        if let Some(worker) = pool.ensure_worker(idx) {
            pool.workers[idx].task.store(task_ptr, Ordering::Release);
            worker.unpark();
        } else {
            pool.idle_mask.fetch_or(bit, Ordering::Release);
            ctx.remaining.fetch_sub(1, Ordering::AcqRel);
        }
    }

    loop {
        let band = ctx.next_band.fetch_add(1, Ordering::Relaxed);
        if band >= count {
            break;
        }
        // SAFETY: `env` is live on our stack and `band < count` is unique.
        unsafe {
            band_trampoline::<F>(ctx.env, band);
        }
    }

    drop(guard);

    for slot in panics.slots {
        if let Some(payload) = slot.into_inner() {
            panic::resume_unwind(payload);
        }
    }
}

/// Send+Sync raw base pointer wrapper for disjoint band output writes into
/// pre-sized `Vec::spare_capacity_mut()` slices.
#[derive(Clone, Copy)]
pub(super) struct SyncMutPtr<T>(*mut T);

// SAFETY: Callers partition the backing buffer into strictly disjoint band
// ranges `band_idx * stride ..` so no two threads ever alias the same element.
unsafe impl<T: Send> Send for SyncMutPtr<T> {}
// SAFETY: Same disjoint-partition guarantee as `Send` above.
unsafe impl<T: Send> Sync for SyncMutPtr<T> {}

impl<T> SyncMutPtr<T> {
    #[inline]
    pub(super) fn new(ptr: *mut T) -> Self {
        Self(ptr)
    }

    /// # Safety
    /// `[offset .. offset + len]` must lie strictly within the allocated slice
    /// and be disjoint from all other concurrent band borrows.
    #[inline]
    pub(super) unsafe fn slice_mut<'a>(&self, offset: usize, len: usize) -> &'a mut [T] {
        // SAFETY: Caller guarantees bounds and disjointness.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(offset), len) }
    }
}

/// Write `val` across `dst` in parallel when large (avoiding single-threaded
/// page-fault walls on padded output tails).
pub(super) fn fill_uninit_parallel<T: Copy + Send + Sync>(
    dst: &mut [MaybeUninit<T>],
    val: T,
    threads: usize,
) {
    let n = dst.len();
    if n == 0 {
        return;
    }
    if threads <= 1 || n < 65_536 {
        dst.fill(MaybeUninit::new(val));
        return;
    }
    let chunk = n.div_ceil(threads);
    let bands = n.div_ceil(chunk);
    let base = SyncMutPtr::new(dst.as_mut_ptr());
    run_bands_parallel(bands, threads, |b| {
        let off = b * chunk;
        let len = (n - off).min(chunk);
        // SAFETY: Bands `[off..off + len]` are strictly disjoint and `< n`.
        let slice = unsafe { base.slice_mut(off, len) };
        slice.fill(MaybeUninit::new(val));
    });
}

// ============================================================================
// Exact 2-limb 23-bit `i16` weight split for `Profile::Reference` `vpmaddwd`
// ============================================================================

/// Exact decomposition `w == (hi << 11) + lo` with `lo ∈ [-1024, 1023]`.
#[inline]
pub(super) fn split_weight_i16(w: i32) -> Option<(i16, i16)> {
    let lo = (w << 21) >> 21;
    let hi = (i64::from(w) - i64::from(lo)) >> 11;
    if !(i64::from(i16::MIN)..=i64::from(i16::MAX)).contains(&hi) {
        return None;
    }
    debug_assert_eq!(((hi as i32) << 11) + lo, w);
    Some((hi as i16, lo as i16))
}

/// Verify that a fixed-point `i32` tap row can be evaluated with 2-limb
/// `vpmaddwd` (`(ahi << 11) + alo`) with zero intermediate or final `i32`
/// overflow across every possible `0..=255` pixel combination.
pub(super) fn row_fits_maddwd(weights: &[i64], half: i64) -> bool {
    let mut pos_hi = 0i128;
    let mut neg_hi = 0i128;
    let mut pos_lo = i128::from(half);
    let mut neg_lo = i128::from(half);
    let mut pos_full = i128::from(half);
    let mut neg_full = i128::from(half);
    for &w64 in weights {
        let Ok(w) = i32::try_from(w64) else {
            return false;
        };
        let Some((hi, lo)) = split_weight_i16(w) else {
            return false;
        };
        let hi_term = i128::from(hi) * 255;
        let lo_term = i128::from(lo) * 255;
        let full_term = i128::from(w) * 255;
        if hi_term >= 0 {
            pos_hi += hi_term;
        } else {
            neg_hi += hi_term;
        }
        if lo_term >= 0 {
            pos_lo += lo_term;
        } else {
            neg_lo += lo_term;
        }
        if full_term >= 0 {
            pos_full += full_term;
        } else {
            neg_full += full_term;
        }
    }
    let hi_max = i128::from(i32::MAX >> 11);
    let hi_min = i128::from(i32::MIN >> 11);
    let lo_max = i128::from(i32::MAX);
    let lo_min = i128::from(i32::MIN);
    pos_hi <= hi_max
        && neg_hi >= hi_min
        && pos_lo <= lo_max
        && neg_lo >= lo_min
        && pos_full <= lo_max
        && neg_full >= lo_min
}

/// Pre-packed paired `i16` weights for arbitrary-tap `Profile::Reference`
/// AVX2 horizontal resampling (`vpmaddwd`, zero `max_len <= 8` limit).
pub(super) struct RefXMaddPlan {
    pub(super) cap_pairs: usize,
    pub(super) w_hi_pairs: Vec<i32>,
    pub(super) w_lo_pairs: Vec<i32>,
}

impl RefXMaddPlan {
    pub(super) fn from_axis(x_axis: &Axis, x_values: &[i64], x_half: i64) -> Option<Self> {
        if x_axis.identity || !has_avx2() {
            return None;
        }
        let dw = x_axis.len.len();
        if dw == 0 {
            return None;
        }
        for out_x in 0..dw {
            let len = x_axis.len[out_x] as usize;
            let row = &x_values[out_x * x_axis.cap..out_x * x_axis.cap + len];
            if !row_fits_maddwd(row, x_half) {
                return None;
            }
        }
        let max_len = x_axis.len.iter().copied().max().unwrap_or(0) as usize;
        let cap_pairs = max_len.div_ceil(2).max(1);
        let mut w_hi_pairs = vec![0i32; dw * cap_pairs];
        let mut w_lo_pairs = vec![0i32; dw * cap_pairs];
        for out_x in 0..dw {
            let len = x_axis.len[out_x] as usize;
            let row = &x_values[out_x * x_axis.cap..out_x * x_axis.cap + len];
            let base = out_x * cap_pairs;
            let mut pt = 0usize;
            while pt * 2 < len {
                let (h0, l0) = split_weight_i16(row[pt * 2] as i32)?;
                let (h1, l1) = if pt * 2 + 1 < len {
                    split_weight_i16(row[pt * 2 + 1] as i32)?
                } else {
                    (0, 0)
                };
                w_hi_pairs[base + pt] = (h0 as u16 as i32) | ((h1 as u16 as i32) << 16);
                w_lo_pairs[base + pt] = (l0 as u16 as i32) | ((l1 as u16 as i32) << 16);
                pt += 1;
            }
        }
        Some(Self {
            cap_pairs,
            w_hi_pairs,
            w_lo_pairs,
        })
    }
}

/// Reusable L1D-sized scratch buffer for 8-row (`Profile::Reference`) or 4-row
/// (`Profile::Detail`) transposed horizontal AVX2 resampling.
pub(super) struct HorizTileScratch {
    r_col: Vec<u8>,
    g_col: Vec<u8>,
    b_col: Vec<u8>,
}

impl HorizTileScratch {
    pub(super) fn new() -> Self {
        Self {
            r_col: Vec::new(),
            g_col: Vec::new(),
            b_col: Vec::new(),
        }
    }

    #[inline]
    fn ensure_bytes(&mut self, bytes: usize) {
        if self.r_col.len() < bytes {
            self.r_col.resize(bytes, 0);
            self.g_col.resize(bytes, 0);
            self.b_col.resize(bytes, 0);
        }
    }
}

// ============================================================================
// x86_64 AVX2 / SSSE3 kernels (strictly Zen-3-safe, zero AVX-512)
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    /// Deinterleave one RGB8 row into planar `r`, `g`, `b` slices (16 pixels/iter).
    ///
    /// # Safety
    /// Caller must verify `is_x86_feature_detected!("avx2")` (implies SSSE3) and
    /// `src.len() >= r.len() * 3`, `g.len() == r.len()`, `b.len() == r.len()`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn deinterleave_rgb_avx2(
        src: &[u8],
        r: &mut [u8],
        g: &mut [u8],
        b: &mut [u8],
    ) {
        let n = r.len();
        debug_assert!(src.len() >= n * 3 && g.len() == n && b.len() == n);
        let sp = src.as_ptr();
        let rp = r.as_mut_ptr();
        let gp = g.as_mut_ptr();
        let bp = b.as_mut_ptr();

        let sh_r0 = _mm_setr_epi8(0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let sh_r1 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14, -1, -1, -1, -1, -1);
        let sh_r2 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 4, 7, 10, 13);

        let sh_g0 = _mm_setr_epi8(1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let sh_g1 = _mm_setr_epi8(-1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1);
        let sh_g2 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14);

        let sh_b0 = _mm_setr_epi8(2, 5, 8, 11, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let sh_b1 = _mm_setr_epi8(-1, -1, -1, -1, -1, 1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1);
        let sh_b2 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15);

        let mut i = 0usize;
        while i + 16 <= n {
            let off = i * 3;
            // SAFETY: `i + 16 <= n` implies `off + 48 <= n * 3 <= src.len()`.
            let (v0, v1, v2) = unsafe {
                (
                    _mm_loadu_si128(sp.add(off).cast()),
                    _mm_loadu_si128(sp.add(off + 16).cast()),
                    _mm_loadu_si128(sp.add(off + 32).cast()),
                )
            };
            let rr = _mm_or_si128(
                _mm_or_si128(_mm_shuffle_epi8(v0, sh_r0), _mm_shuffle_epi8(v1, sh_r1)),
                _mm_shuffle_epi8(v2, sh_r2),
            );
            let gg = _mm_or_si128(
                _mm_or_si128(_mm_shuffle_epi8(v0, sh_g0), _mm_shuffle_epi8(v1, sh_g1)),
                _mm_shuffle_epi8(v2, sh_g2),
            );
            let bb = _mm_or_si128(
                _mm_or_si128(_mm_shuffle_epi8(v0, sh_b0), _mm_shuffle_epi8(v1, sh_b1)),
                _mm_shuffle_epi8(v2, sh_b2),
            );
            // SAFETY: `i + 16 <= n == r.len() == g.len() == b.len()`.
            unsafe {
                _mm_storeu_si128(rp.add(i).cast(), rr);
                _mm_storeu_si128(gp.add(i).cast(), gg);
                _mm_storeu_si128(bp.add(i).cast(), bb);
            }
            i += 16;
        }
        while i < n {
            // SAFETY: `i < n` and `src.len() >= n * 3`.
            unsafe {
                *rp.add(i) = *sp.add(i * 3);
                *gp.add(i) = *sp.add(i * 3 + 1);
                *bp.add(i) = *sp.add(i * 3 + 2);
            }
            i += 1;
        }
    }

    /// Transpose an 8×8 byte matrix stored in 8 `u64` rows into 64 contiguous
    /// bytes at `dst` (column `c` occupies `dst[c*8 .. c*8 + 8]`).
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn transpose_8x8_u8(rows: [u64; 8], dst: *mut u8) {
        let v01 = _mm_set_epi64x(rows[1] as i64, rows[0] as i64);
        let v23 = _mm_set_epi64x(rows[3] as i64, rows[2] as i64);
        let v45 = _mm_set_epi64x(rows[5] as i64, rows[4] as i64);
        let v67 = _mm_set_epi64x(rows[7] as i64, rows[6] as i64);
        let t0 = _mm_unpacklo_epi8(v01, _mm_srli_si128::<8>(v01));
        let t1 = _mm_unpacklo_epi8(v23, _mm_srli_si128::<8>(v23));
        let t2 = _mm_unpacklo_epi8(v45, _mm_srli_si128::<8>(v45));
        let t3 = _mm_unpacklo_epi8(v67, _mm_srli_si128::<8>(v67));
        let u0 = _mm_unpacklo_epi16(t0, t1);
        let u1 = _mm_unpackhi_epi16(t0, t1);
        let u2 = _mm_unpacklo_epi16(t2, t3);
        let u3 = _mm_unpackhi_epi16(t2, t3);
        // SAFETY: Caller guarantees `dst` has 64 writable bytes.
        unsafe {
            _mm_storeu_si128(dst.cast(), _mm_unpacklo_epi32(u0, u2));
            _mm_storeu_si128(dst.add(16).cast(), _mm_unpackhi_epi32(u0, u2));
            _mm_storeu_si128(dst.add(32).cast(), _mm_unpacklo_epi32(u1, u3));
            _mm_storeu_si128(dst.add(48).cast(), _mm_unpackhi_epi32(u1, u3));
        }
    }

    /// Deinterleave & 8×8-transpose `src[0..8]` columns `[x_lo..x_hi]` into
    /// column-major `r_col`, `g_col`, `b_col` (`8` bytes per source column,
    /// zero-padding 1 extra column at the end for safe odd-tap paired loads).
    #[target_feature(enable = "avx2")]
    unsafe fn deint_transpose_8rows_tile(
        src: [&[u8]; 8],
        x_lo: usize,
        x_hi: usize,
        r_col: &mut [u8],
        g_col: &mut [u8],
        b_col: &mut [u8],
    ) {
        let sh_r0 = _mm_setr_epi8(0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let sh_r1 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14, -1, -1, -1, -1, -1);
        let sh_r2 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 4, 7, 10, 13);
        let sh_g0 = _mm_setr_epi8(1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let sh_g1 = _mm_setr_epi8(-1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1);
        let sh_g2 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14);
        let sh_b0 = _mm_setr_epi8(2, 5, 8, 11, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let sh_b1 = _mm_setr_epi8(-1, -1, -1, -1, -1, 1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1);
        let sh_b2 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15);

        let sp: [*const u8; 8] = std::array::from_fn(|r| src[r].as_ptr());
        let rp = r_col.as_mut_ptr();
        let gp = g_col.as_mut_ptr();
        let bp = b_col.as_mut_ptr();

        let mut x = x_lo;
        while x + 16 <= x_hi {
            let mut rl = [0u64; 8];
            let mut rh = [0u64; 8];
            let mut gl = [0u64; 8];
            let mut gh = [0u64; 8];
            let mut bl = [0u64; 8];
            let mut bh = [0u64; 8];
            let off = x * 3;
            for row in 0..8 {
                // SAFETY: `x + 16 <= x_hi <= sw`, so `off + 48 <= src[row].len()`.
                let (v0, v1, v2) = unsafe {
                    let p = sp[row].add(off);
                    (
                        _mm_loadu_si128(p.cast()),
                        _mm_loadu_si128(p.add(16).cast()),
                        _mm_loadu_si128(p.add(32).cast()),
                    )
                };
                let rr = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(v0, sh_r0), _mm_shuffle_epi8(v1, sh_r1)),
                    _mm_shuffle_epi8(v2, sh_r2),
                );
                let gg = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(v0, sh_g0), _mm_shuffle_epi8(v1, sh_g1)),
                    _mm_shuffle_epi8(v2, sh_g2),
                );
                let bb = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(v0, sh_b0), _mm_shuffle_epi8(v1, sh_b1)),
                    _mm_shuffle_epi8(v2, sh_b2),
                );
                rl[row] = _mm_cvtsi128_si64(rr) as u64;
                rh[row] = _mm_extract_epi64::<1>(rr) as u64;
                gl[row] = _mm_cvtsi128_si64(gg) as u64;
                gh[row] = _mm_extract_epi64::<1>(gg) as u64;
                bl[row] = _mm_cvtsi128_si64(bb) as u64;
                bh[row] = _mm_extract_epi64::<1>(bb) as u64;
            }
            let dx = x - x_lo;
            // SAFETY: Caller sized `r_col/g_col/b_col` to `>= (x_hi - x_lo + 1) * 8`.
            unsafe {
                transpose_8x8_u8(rl, rp.add(dx * 8));
                transpose_8x8_u8(rh, rp.add((dx + 8) * 8));
                transpose_8x8_u8(gl, gp.add(dx * 8));
                transpose_8x8_u8(gh, gp.add((dx + 8) * 8));
                transpose_8x8_u8(bl, bp.add(dx * 8));
                transpose_8x8_u8(bh, bp.add((dx + 8) * 8));
            }
            x += 16;
        }
        while x < x_hi {
            let dx = x - x_lo;
            for (row, &src_p) in sp.iter().enumerate() {
                // SAFETY: `x < x_hi <= sw` and `dx * 8 + row < (x_hi - x_lo) * 8`.
                unsafe {
                    *rp.add(dx * 8 + row) = *src_p.add(x * 3);
                    *gp.add(dx * 8 + row) = *src_p.add(x * 3 + 1);
                    *bp.add(dx * 8 + row) = *src_p.add(x * 3 + 2);
                }
            }
            x += 1;
        }
        let pad_off = (x_hi - x_lo) * 8;
        // SAFETY: Caller allocated `(x_hi - x_lo + 1) * 8` bytes.
        unsafe {
            ptr::write_bytes(rp.add(pad_off), 0, 8);
            ptr::write_bytes(gp.add(pad_off), 0, 8);
            ptr::write_bytes(bp.add(pad_off), 0, 8);
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn transpose_8x8_store_rows(tmp: [u64; 8], dst: *mut u8, dw: usize, ox: usize) {
        let v01 = _mm_set_epi64x(tmp[1] as i64, tmp[0] as i64);
        let v23 = _mm_set_epi64x(tmp[3] as i64, tmp[2] as i64);
        let v45 = _mm_set_epi64x(tmp[5] as i64, tmp[4] as i64);
        let v67 = _mm_set_epi64x(tmp[7] as i64, tmp[6] as i64);
        let t0 = _mm_unpacklo_epi8(v01, _mm_srli_si128::<8>(v01));
        let t1 = _mm_unpacklo_epi8(v23, _mm_srli_si128::<8>(v23));
        let t2 = _mm_unpacklo_epi8(v45, _mm_srli_si128::<8>(v45));
        let t3 = _mm_unpacklo_epi8(v67, _mm_srli_si128::<8>(v67));
        let u0 = _mm_unpacklo_epi16(t0, t1);
        let u1 = _mm_unpackhi_epi16(t0, t1);
        let u2 = _mm_unpacklo_epi16(t2, t3);
        let u3 = _mm_unpackhi_epi16(t2, t3);
        let r01 = _mm_unpacklo_epi32(u0, u2);
        let r23 = _mm_unpackhi_epi32(u0, u2);
        let r45 = _mm_unpacklo_epi32(u1, u3);
        let r67 = _mm_unpackhi_epi32(u1, u3);
        // SAFETY: Caller guarantees `dst` covers `8 * dw` bytes and `ox + 8 <= dw`.
        unsafe {
            dst.add(ox)
                .cast::<u64>()
                .write_unaligned(_mm_cvtsi128_si64(r01) as u64);
            dst.add(dw + ox)
                .cast::<u64>()
                .write_unaligned(_mm_extract_epi64::<1>(r01) as u64);
            dst.add(2 * dw + ox)
                .cast::<u64>()
                .write_unaligned(_mm_cvtsi128_si64(r23) as u64);
            dst.add(3 * dw + ox)
                .cast::<u64>()
                .write_unaligned(_mm_extract_epi64::<1>(r23) as u64);
            dst.add(4 * dw + ox)
                .cast::<u64>()
                .write_unaligned(_mm_cvtsi128_si64(r45) as u64);
            dst.add(5 * dw + ox)
                .cast::<u64>()
                .write_unaligned(_mm_extract_epi64::<1>(r45) as u64);
            dst.add(6 * dw + ox)
                .cast::<u64>()
                .write_unaligned(_mm_cvtsi128_si64(r67) as u64);
            dst.add(7 * dw + ox)
                .cast::<u64>()
                .write_unaligned(_mm_extract_epi64::<1>(r67) as u64);
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn horiz_ref_rgb_8rows_maddwd_tile(
        rc: *const u8,
        gc: *const u8,
        bc: *const u8,
        x_lo: usize,
        starts: &[u32],
        lens: &[u32],
        plan: &RefXMaddPlan,
        half32: i32,
        shift: u32,
        ox_lo: usize,
        ox_hi: usize,
        dr: *mut u8,
        dg: *mut u8,
        db: *mut u8,
        dw: usize,
    ) {
        let half = _mm256_set1_epi32(half32);
        let shift_vec = _mm_cvtsi32_si128(shift as i32);
        let shift22 = shift == 22;
        let whp = plan.w_hi_pairs.as_ptr();
        let wlp = plan.w_lo_pairs.as_ptr();
        let cap_pairs = plan.cap_pairs;
        let mut ox = ox_lo;
        let mut rt = [0u64; 8];
        let mut gt = [0u64; 8];
        let mut bt = [0u64; 8];
        while ox + 8 <= ox_hi {
            for k in 0..8 {
                let x = ox + k;
                // SAFETY: `x < ox_hi <= dw == starts.len() == lens.len()`.
                let (st, len) = unsafe {
                    (
                        (*starts.get_unchecked(x) as usize) - x_lo,
                        *lens.get_unchecked(x) as usize,
                    )
                };
                let pairs = len.div_ceil(2);
                let mut ahr = _mm256_setzero_si256();
                let mut alr = half;
                let mut ahg = _mm256_setzero_si256();
                let mut alg = half;
                let mut ahb = _mm256_setzero_si256();
                let mut alb = half;
                // SAFETY: `st + pairs*2 <= (x_hi - x_lo) + 1` within padded column buffers,
                // and `x * cap_pairs + pairs <= plan.w_hi_pairs.len()`.
                unsafe {
                    let wh = whp.add(x * cap_pairs);
                    let wl = wlp.add(x * cap_pairs);
                    let mut pr = rc.add(st * 8);
                    let mut pg = gc.add(st * 8);
                    let mut pb = bc.add(st * 8);
                    for pt in 0..pairs {
                        let vwh = _mm256_set1_epi32(*wh.add(pt));
                        let vwl = _mm256_set1_epi32(*wl.add(pt));

                        let rr = _mm_loadu_si128(pr.cast());
                        let xr =
                            _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(rr, _mm_srli_si128::<8>(rr)));
                        ahr = _mm256_add_epi32(ahr, _mm256_madd_epi16(xr, vwh));
                        alr = _mm256_add_epi32(alr, _mm256_madd_epi16(xr, vwl));

                        let rg = _mm_loadu_si128(pg.cast());
                        let xg =
                            _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(rg, _mm_srli_si128::<8>(rg)));
                        ahg = _mm256_add_epi32(ahg, _mm256_madd_epi16(xg, vwh));
                        alg = _mm256_add_epi32(alg, _mm256_madd_epi16(xg, vwl));

                        let rb = _mm_loadu_si128(pb.cast());
                        let xb =
                            _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(rb, _mm_srli_si128::<8>(rb)));
                        ahb = _mm256_add_epi32(ahb, _mm256_madd_epi16(xb, vwh));
                        alb = _mm256_add_epi32(alb, _mm256_madd_epi16(xb, vwl));

                        pr = pr.add(16);
                        pg = pg.add(16);
                        pb = pb.add(16);
                    }
                }
                let pack = |ah: __m256i, al: __m256i| -> u64 {
                    let sum = _mm256_add_epi32(_mm256_slli_epi32::<11>(ah), al);
                    let s = if shift22 {
                        _mm256_srai_epi32::<22>(sum)
                    } else {
                        _mm256_sra_epi32(sum, shift_vec)
                    };
                    let p16 = _mm_packs_epi32(
                        _mm256_castsi256_si128(s),
                        _mm256_extracti128_si256::<1>(s),
                    );
                    _mm_cvtsi128_si64(_mm_packus_epi16(p16, p16)) as u64
                };
                rt[k] = pack(ahr, alr);
                gt[k] = pack(ahg, alg);
                bt[k] = pack(ahb, alb);
            }
            // SAFETY: `dr/dg/db` cover `8 * dw` contiguous bytes and `ox + 8 <= dw`.
            unsafe {
                transpose_8x8_store_rows(rt, dr, dw, ox);
                transpose_8x8_store_rows(gt, dg, dw, ox);
                transpose_8x8_store_rows(bt, db, dw, ox);
            }
            ox += 8;
        }
        while ox < ox_hi {
            // SAFETY: `ox < ox_hi <= dw`.
            let (st, len) = unsafe {
                (
                    (*starts.get_unchecked(ox) as usize) - x_lo,
                    *lens.get_unchecked(ox) as usize,
                )
            };
            let pairs = len.div_ceil(2);
            let mut ahr = _mm256_setzero_si256();
            let mut alr = half;
            let mut ahg = _mm256_setzero_si256();
            let mut alg = half;
            let mut ahb = _mm256_setzero_si256();
            let mut alb = half;
            // SAFETY: Same padded column-buffer and `plan` bounds as main loop.
            unsafe {
                let wh = whp.add(ox * cap_pairs);
                let wl = wlp.add(ox * cap_pairs);
                let mut pr = rc.add(st * 8);
                let mut pg = gc.add(st * 8);
                let mut pb = bc.add(st * 8);
                for pt in 0..pairs {
                    let vwh = _mm256_set1_epi32(*wh.add(pt));
                    let vwl = _mm256_set1_epi32(*wl.add(pt));
                    let rr = _mm_loadu_si128(pr.cast());
                    let xr = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(rr, _mm_srli_si128::<8>(rr)));
                    ahr = _mm256_add_epi32(ahr, _mm256_madd_epi16(xr, vwh));
                    alr = _mm256_add_epi32(alr, _mm256_madd_epi16(xr, vwl));

                    let rg = _mm_loadu_si128(pg.cast());
                    let xg = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(rg, _mm_srli_si128::<8>(rg)));
                    ahg = _mm256_add_epi32(ahg, _mm256_madd_epi16(xg, vwh));
                    alg = _mm256_add_epi32(alg, _mm256_madd_epi16(xg, vwl));

                    let rb = _mm_loadu_si128(pb.cast());
                    let xb = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(rb, _mm_srli_si128::<8>(rb)));
                    ahb = _mm256_add_epi32(ahb, _mm256_madd_epi16(xb, vwh));
                    alb = _mm256_add_epi32(alb, _mm256_madd_epi16(xb, vwl));

                    pr = pr.add(16);
                    pg = pg.add(16);
                    pb = pb.add(16);
                }
            }
            let pack = |ah: __m256i, al: __m256i| -> [u8; 8] {
                let sum = _mm256_add_epi32(_mm256_slli_epi32::<11>(ah), al);
                let s = if shift22 {
                    _mm256_srai_epi32::<22>(sum)
                } else {
                    _mm256_sra_epi32(sum, shift_vec)
                };
                let p16 =
                    _mm_packs_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
                (_mm_cvtsi128_si64(_mm_packus_epi16(p16, p16)) as u64).to_le_bytes()
            };
            let br = pack(ahr, alr);
            let bg = pack(ahg, alg);
            let bb = pack(ahb, alb);
            for row in 0..8 {
                // SAFETY: `row < 8` and `ox < dw`.
                unsafe {
                    *dr.add(row * dw + ox) = br[row];
                    *dg.add(row * dw + ox) = bg[row];
                    *db.add(row * dw + ox) = bb[row];
                }
            }
            ox += 1;
        }
    }

    /// Resample 8 consecutive interleaved RGB source rows horizontally into 8
    /// contiguous planar `(r, g, b)` ring rows (`8 * dw` bytes each) using
    /// L1D-tiled 8×8 transpose + fused 1-pass RGB 2-limb `vpmaddwd`.
    ///
    /// # Safety
    /// Caller must verify `is_x86_feature_detected!("avx2")` and that
    /// `dr.len() == dg.len() == db.len() == 8 * dw`.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn horiz_ref_8rows_maddwd_avx2(
        src: [&[u8]; 8],
        axis: &Axis,
        plan: &RefXMaddPlan,
        half32: i32,
        shift: u32,
        dr: &mut [u8],
        dg: &mut [u8],
        db: &mut [u8],
        dw: usize,
        scratch: &mut HorizTileScratch,
    ) {
        const TILE_OUT: usize = 256;
        let mut ox = 0usize;
        while ox < dw {
            let ox_hi = (ox + TILE_OUT).min(dw);
            let mut x_lo = usize::MAX;
            let mut x_hi = 0usize;
            for x in ox..ox_hi {
                let s = axis.start[x] as usize;
                let e = s + axis.len[x] as usize;
                x_lo = x_lo.min(s);
                x_hi = x_hi.max(e);
            }
            if x_lo >= x_hi {
                let fill = (half32 >> shift).clamp(0, 255) as u8;
                for row in 0..8 {
                    dr[row * dw + ox..row * dw + ox_hi].fill(fill);
                    dg[row * dw + ox..row * dw + ox_hi].fill(fill);
                    db[row * dw + ox..row * dw + ox_hi].fill(fill);
                }
                ox = ox_hi;
                continue;
            }
            scratch.ensure_bytes((x_hi - x_lo + 1) * 8);
            // SAFETY: AVX2 verified; `x_lo < x_hi <= sw` and `scratch` sized above.
            unsafe {
                deint_transpose_8rows_tile(
                    src,
                    x_lo,
                    x_hi,
                    &mut scratch.r_col,
                    &mut scratch.g_col,
                    &mut scratch.b_col,
                );
                horiz_ref_rgb_8rows_maddwd_tile(
                    scratch.r_col.as_ptr(),
                    scratch.g_col.as_ptr(),
                    scratch.b_col.as_ptr(),
                    x_lo,
                    &axis.start,
                    &axis.len,
                    plan,
                    half32,
                    shift,
                    ox,
                    ox_hi,
                    dr.as_mut_ptr(),
                    dg.as_mut_ptr(),
                    db.as_mut_ptr(),
                    dw,
                );
            }
            ox = ox_hi;
        }
    }

    /// 16-pixel-per-iteration vertical `Profile::Reference` convolution using
    /// exact 2-limb `vpmaddwd` (`11×` vs scalar, zero `acc32` round-trip).
    ///
    /// # Safety
    /// Caller must verify `is_x86_feature_detected!("avx2")`, `row_fits_maddwd`,
    /// and that every row in `ring` indexed by `(start + tap) & ring_mask` has
    /// at least `width` bytes (`dst.len() >= width`).
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn vert_ref_ring_maddwd_avx2(
        ring: &[u8],
        ring_mask: usize,
        stride: usize,
        width: usize,
        start: usize,
        weights: &[i64],
        half32: i32,
        shift: u32,
        dst: &mut [u8],
    ) {
        let n_taps = weights.len();
        if n_taps == 0 {
            dst[..width].fill((half32 >> shift).clamp(0, 255) as u8);
            return;
        }
        let pairs = n_taps / 2;
        let has_odd = (n_taps & 1) != 0;
        let odd_w = if has_odd {
            weights[n_taps - 1] as i32
        } else {
            0
        };
        let mut wh_stack = [0i32; 32];
        let mut wl_stack = [0i32; 32];
        let mut ptr_stack = [ptr::null::<u8>(); 64];
        let mut wh_heap = Vec::new();
        let mut wl_heap = Vec::new();
        let mut ptr_heap = Vec::new();

        let (wh_pairs, wl_pairs): (&mut [i32], &mut [i32]) = if pairs <= 32 {
            (&mut wh_stack[..pairs], &mut wl_stack[..pairs])
        } else {
            wh_heap.resize(pairs, 0);
            wl_heap.resize(pairs, 0);
            (&mut wh_heap, &mut wl_heap)
        };
        let row_ptrs: &mut [*const u8] = if n_taps <= 64 {
            &mut ptr_stack[..n_taps]
        } else {
            ptr_heap.resize(n_taps, ptr::null());
            &mut ptr_heap
        };

        let base_ptr = ring.as_ptr();
        for (tap, slot) in row_ptrs.iter_mut().enumerate() {
            let off = ((start + tap) & ring_mask) * stride;
            debug_assert!(off + width <= ring.len());
            // SAFETY: `off + width <= ring.len()`.
            *slot = unsafe { base_ptr.add(off) };
        }
        for pt in 0..pairs {
            let (h0, l0) = split_weight_i16(weights[pt * 2] as i32).expect("verified maddwd");
            let (h1, l1) = split_weight_i16(weights[pt * 2 + 1] as i32).expect("verified maddwd");
            wh_pairs[pt] = (h0 as u16 as i32) | ((h1 as u16 as i32) << 16);
            wl_pairs[pt] = (l0 as u16 as i32) | ((l1 as u16 as i32) << 16);
        }

        let half = _mm256_set1_epi32(half32);
        let shift_vec = _mm_cvtsi32_si128(shift as i32);
        let dp = dst.as_mut_ptr();
        let mut col = 0usize;
        while col + 16 <= width {
            let mut ahi0 = _mm256_setzero_si256();
            let mut alo0 = half;
            let mut ahi1 = _mm256_setzero_si256();
            let mut alo1 = half;
            for pt in 0..pairs {
                // SAFETY: `col + 16 <= width`, within every `row_ptrs[t]`.
                let (r0, r1) = unsafe {
                    (
                        _mm_loadu_si128(row_ptrs[pt * 2].add(col).cast()),
                        _mm_loadu_si128(row_ptrs[pt * 2 + 1].add(col).cast()),
                    )
                };
                let p0 = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(r0, r1));
                let p1 = _mm256_cvtepu8_epi16(_mm_unpackhi_epi8(r0, r1));
                let vwh = _mm256_set1_epi32(wh_pairs[pt]);
                let vwl = _mm256_set1_epi32(wl_pairs[pt]);
                ahi0 = _mm256_add_epi32(ahi0, _mm256_madd_epi16(p0, vwh));
                alo0 = _mm256_add_epi32(alo0, _mm256_madd_epi16(p0, vwl));
                ahi1 = _mm256_add_epi32(ahi1, _mm256_madd_epi16(p1, vwh));
                alo1 = _mm256_add_epi32(alo1, _mm256_madd_epi16(p1, vwl));
            }
            let mut a0 = _mm256_add_epi32(_mm256_slli_epi32::<11>(ahi0), alo0);
            let mut a1 = _mm256_add_epi32(_mm256_slli_epi32::<11>(ahi1), alo1);
            if has_odd {
                let vw = _mm256_set1_epi32(odd_w);
                // SAFETY: `col + 16 <= width`.
                let x = unsafe { _mm_loadu_si128(row_ptrs[n_taps - 1].add(col).cast()) };
                a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(x), vw));
                a1 = _mm256_add_epi32(
                    a1,
                    _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(x)), vw),
                );
            }
            let s0 = _mm256_sra_epi32(a0, shift_vec);
            let s1 = _mm256_sra_epi32(a1, shift_vec);
            let p16 = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(s0, s1));
            let p8 = _mm256_packus_epi16(p16, p16);
            let out16 = _mm_unpacklo_epi64(
                _mm256_castsi256_si128(p8),
                _mm256_extracti128_si256::<1>(p8),
            );
            // SAFETY: `col + 16 <= width <= dst.len()`.
            unsafe {
                _mm_storeu_si128(dp.add(col).cast(), out16);
            }
            col += 16;
        }
        while col < width {
            let mut sum = half32;
            for (tap, &rp) in row_ptrs.iter().enumerate() {
                // SAFETY: `col < width`.
                sum += i32::from(unsafe { *rp.add(col) }) * (weights[tap] as i32);
            }
            // SAFETY: `col < width <= dst.len()`.
            unsafe {
                *dp.add(col) = (sum >> shift).clamp(0, 255) as u8;
            }
            col += 1;
        }
    }

    /// 16-pixel-per-iteration vertical `Profile::Reference` `i32` fallback
    /// using `_mm256_mullo_epi32` (for any row that fits `i32` but not 2-limb
    /// `vpmaddwd`).
    ///
    /// # Safety
    /// Same preconditions as [`vert_ref_ring_maddwd_avx2`] with `row_fits_i32`.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn vert_ref_ring_mullo_avx2(
        ring: &[u8],
        ring_mask: usize,
        stride: usize,
        width: usize,
        start: usize,
        weights: &[i64],
        half32: i32,
        shift: u32,
        dst: &mut [u8],
    ) {
        let n_taps = weights.len();
        let half = _mm256_set1_epi32(half32);
        let shift_vec = _mm_cvtsi32_si128(shift as i32);
        let dp = dst.as_mut_ptr();
        let base_ptr = ring.as_ptr();
        let mut ptr_stack = [ptr::null::<u8>(); 64];
        let mut ptr_heap = Vec::new();
        let row_ptrs: &mut [*const u8] = if n_taps <= 64 {
            &mut ptr_stack[..n_taps]
        } else {
            ptr_heap.resize(n_taps, ptr::null());
            &mut ptr_heap
        };
        for (tap, slot) in row_ptrs.iter_mut().enumerate() {
            let off = ((start + tap) & ring_mask) * stride;
            debug_assert!(off + width <= ring.len());
            // SAFETY: `off + width <= ring.len()`.
            *slot = unsafe { base_ptr.add(off) };
        }
        let mut col = 0usize;
        while col + 16 <= width {
            let mut a0 = half;
            let mut a1 = half;
            for (tap, &rp) in row_ptrs.iter().enumerate() {
                let vw = _mm256_set1_epi32(weights[tap] as i32);
                // SAFETY: `col + 16 <= width`.
                let x = unsafe { _mm_loadu_si128(rp.add(col).cast()) };
                a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(x), vw));
                a1 = _mm256_add_epi32(
                    a1,
                    _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(x)), vw),
                );
            }
            let s0 = _mm256_sra_epi32(a0, shift_vec);
            let s1 = _mm256_sra_epi32(a1, shift_vec);
            let p16 = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(s0, s1));
            let p8 = _mm256_packus_epi16(p16, p16);
            let out16 = _mm_unpacklo_epi64(
                _mm256_castsi256_si128(p8),
                _mm256_extracti128_si256::<1>(p8),
            );
            // SAFETY: `col + 16 <= width <= dst.len()`.
            unsafe {
                _mm_storeu_si128(dp.add(col).cast(), out16);
            }
            col += 16;
        }
        while col < width {
            let mut sum = half32;
            for (tap, &rp) in row_ptrs.iter().enumerate() {
                // SAFETY: `col < width`.
                sum += i32::from(unsafe { *rp.add(col) }) * (weights[tap] as i32);
            }
            // SAFETY: `col < width <= dst.len()`.
            unsafe {
                *dp.add(col) = (sum >> shift).clamp(0, 255) as u8;
            }
            col += 1;
        }
    }

    /// 16-byte-per-iteration contiguous vertical `Profile::Reference` pass for
    /// standalone `resample_y` (where rows live consecutively in `src`, stride =
    /// `row_bytes`, no ring wraparound).
    ///
    /// # Safety
    /// Caller must verify `is_x86_feature_detected!("avx2")`, `row_fits_i32`,
    /// and that `(start + weights.len()) * row_bytes <= src.len()` and
    /// `drow.len() >= row_bytes`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn resample_y_row_i32_avx2(
        src: &[u8],
        row_bytes: usize,
        start: usize,
        weights: &[i64],
        half32: i32,
        shift: u32,
        drow: &mut [u8],
    ) {
        if row_fits_maddwd(weights, i64::from(half32)) {
            // SAFETY: `usize::MAX` disables ring wraparound; caller guarantees bounds.
            unsafe {
                vert_ref_ring_maddwd_avx2(
                    src,
                    usize::MAX,
                    row_bytes,
                    row_bytes,
                    start,
                    weights,
                    half32,
                    shift,
                    drow,
                );
            }
        } else {
            // SAFETY: `usize::MAX` disables ring wraparound; caller guarantees bounds.
            unsafe {
                vert_ref_ring_mullo_avx2(
                    src,
                    usize::MAX,
                    row_bytes,
                    row_bytes,
                    start,
                    weights,
                    half32,
                    shift,
                    drow,
                );
            }
        }
    }

    // ------------------------------------------------------------------------
    // Profile::Detail (strict non-FMA f64 AVX2, 0.0 ULP bit-identical)
    // ------------------------------------------------------------------------

    /// Bit-exact 4-lane `round_clamped_u8`: returns 4 `u8` values packed in the
    /// low 32 bits (`[lane0, lane1, lane2, lane3]`).
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn round_clamped_u8_x4_avx2(v: __m256d) -> u32 {
        let half = _mm256_set1_pd(0.5);
        let zero = _mm256_setzero_pd();
        let max255 = _mm256_set1_pd(255.0);
        let ge_half = _mm256_cmp_pd::<_CMP_GE_OQ>(v, half);
        let x = _mm256_blendv_pd(zero, _mm256_add_pd(v, half), ge_half);
        let ge_255 = _mm256_cmp_pd::<_CMP_GE_OQ>(x, max255);
        let clamped = _mm256_blendv_pd(x, max255, ge_255);
        let i32x4 = _mm256_cvttpd_epi32(clamped);
        let i16x8 = _mm_packs_epi32(i32x4, i32x4);
        let u8x16 = _mm_packus_epi16(i16x8, i16x8);
        _mm_cvtsi128_si32(u8x16) as u32
    }

    /// 8-pixel-per-iteration `Profile::Detail` vertical pass into `dst: &mut [f64]`
    /// in exact ascending `tap = 0..weights.len()` order (0.0 ULP bit-exact).
    ///
    /// # Safety
    /// Caller must verify `is_x86_feature_detected!("avx2")` and valid ring bounds.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn vert_detail_plane_f64_avx2(
        ring: &[u8],
        ring_mask: usize,
        dw: usize,
        start: usize,
        weights: &[f64],
        dst: &mut [f64],
    ) {
        let n_taps = weights.len();
        let dp = dst.as_mut_ptr();
        let base_ptr = ring.as_ptr();
        if n_taps == 1 && weights[0] == 1.0 {
            let s = (start & ring_mask) * dw;
            // SAFETY: `(start & ring_mask) * dw + dw <= ring.len()`.
            let rp = unsafe { base_ptr.add(s) };
            let mut col = 0usize;
            while col + 8 <= dw {
                // SAFETY: `col + 8 <= dw`.
                let raw = unsafe { _mm_loadl_epi64(rp.add(col).cast()) };
                let lo = _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(raw));
                let hi = _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_srli_si128::<4>(raw)));
                // SAFETY: `col + 8 <= dw == dst.len()`.
                unsafe {
                    _mm256_storeu_pd(dp.add(col), lo);
                    _mm256_storeu_pd(dp.add(col + 4), hi);
                }
                col += 8;
            }
            while col < dw {
                // SAFETY: `col < dw`.
                unsafe {
                    *dp.add(col) = f64::from(*rp.add(col));
                }
                col += 1;
            }
            return;
        }
        let mut ptr_stack = [ptr::null::<u8>(); 32];
        let mut ptr_heap = Vec::new();
        let row_ptrs: &mut [*const u8] = if n_taps <= 32 {
            &mut ptr_stack[..n_taps]
        } else {
            ptr_heap.resize(n_taps, ptr::null());
            &mut ptr_heap
        };
        for (tap, slot) in row_ptrs.iter_mut().enumerate() {
            let off = ((start + tap) & ring_mask) * dw;
            debug_assert!(off + dw <= ring.len());
            // SAFETY: `off + dw <= ring.len()`.
            *slot = unsafe { base_ptr.add(off) };
        }
        let mut col = 0usize;
        while col + 8 <= dw {
            let mut v0 = _mm256_setzero_pd();
            let mut v1 = _mm256_setzero_pd();
            for (tap, &rp) in row_ptrs.iter().enumerate() {
                let vw = _mm256_set1_pd(weights[tap]);
                // SAFETY: `col + 8 <= dw`.
                let raw = unsafe { _mm_loadl_epi64(rp.add(col).cast()) };
                let p0 = _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(raw));
                let p1 = _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_srli_si128::<4>(raw)));
                v0 = _mm256_add_pd(v0, _mm256_mul_pd(p0, vw));
                v1 = _mm256_add_pd(v1, _mm256_mul_pd(p1, vw));
            }
            // SAFETY: `col + 8 <= dw == dst.len()`.
            unsafe {
                _mm256_storeu_pd(dp.add(col), v0);
                _mm256_storeu_pd(dp.add(col + 4), v1);
            }
            col += 8;
        }
        while col < dw {
            let mut v = 0.0f64;
            for (tap, &rp) in row_ptrs.iter().enumerate() {
                // SAFETY: `col < dw`.
                v += f64::from(unsafe { *rp.add(col) }) * weights[tap];
            }
            // SAFETY: `col < dw == dst.len()`.
            unsafe {
                *dp.add(col) = v;
            }
            col += 1;
        }
    }

    /// 8-pixel-per-iteration fused `Profile::Detail` vertical pass directly
    /// into quantised `u8` pixels (`0.0 ULP` bit-exact, zero `f64` scratch).
    ///
    /// # Safety
    /// Caller must verify `is_x86_feature_detected!("avx2")` and valid ring bounds.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn vert_detail_plane_u8_avx2(
        ring: &[u8],
        ring_mask: usize,
        dw: usize,
        start: usize,
        weights: &[f64],
        dst: &mut [u8],
    ) {
        let n_taps = weights.len();
        if n_taps == 1 && weights[0] == 1.0 {
            let s = (start & ring_mask) * dw;
            dst[..dw].copy_from_slice(&ring[s..s + dw]);
            return;
        }
        let base_ptr = ring.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut ptr_stack = [ptr::null::<u8>(); 32];
        let mut ptr_heap = Vec::new();
        let row_ptrs: &mut [*const u8] = if n_taps <= 32 {
            &mut ptr_stack[..n_taps]
        } else {
            ptr_heap.resize(n_taps, ptr::null());
            &mut ptr_heap
        };
        for (tap, slot) in row_ptrs.iter_mut().enumerate() {
            let off = ((start + tap) & ring_mask) * dw;
            debug_assert!(off + dw <= ring.len());
            // SAFETY: `off + dw <= ring.len()`.
            *slot = unsafe { base_ptr.add(off) };
        }
        let mut col = 0usize;
        while col + 8 <= dw {
            let mut v0 = _mm256_setzero_pd();
            let mut v1 = _mm256_setzero_pd();
            for (tap, &rp) in row_ptrs.iter().enumerate() {
                let vw = _mm256_set1_pd(weights[tap]);
                // SAFETY: `col + 8 <= dw`.
                let raw = unsafe { _mm_loadl_epi64(rp.add(col).cast()) };
                let p0 = _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(raw));
                let p1 = _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_srli_si128::<4>(raw)));
                v0 = _mm256_add_pd(v0, _mm256_mul_pd(p0, vw));
                v1 = _mm256_add_pd(v1, _mm256_mul_pd(p1, vw));
            }
            let lo4 = round_clamped_u8_x4_avx2(v0);
            let hi4 = round_clamped_u8_x4_avx2(v1);
            let packed = u64::from(lo4) | (u64::from(hi4) << 32);
            // SAFETY: `col + 8 <= dw == dst.len()`.
            unsafe {
                dp.add(col).cast::<u64>().write_unaligned(packed);
            }
            col += 8;
        }
        while col < dw {
            let mut v = 0.0f64;
            for (tap, &rp) in row_ptrs.iter().enumerate() {
                // SAFETY: `col < dw`.
                v += f64::from(unsafe { *rp.add(col) }) * weights[tap];
            }
            // SAFETY: `col < dw == dst.len()`.
            unsafe {
                *dp.add(col) = super::super::round_clamped_u8(v);
            }
            col += 1;
        }
    }

    /// Deinterleave & 4×4-transpose `src[0..4]` columns `[x_lo..x_hi]` into
    /// column-major `r_col`, `g_col`, `b_col` (4 bytes per source column).
    #[target_feature(enable = "avx2")]
    unsafe fn deint_transpose_4rows_tile(
        src: [&[u8]; 4],
        x_lo: usize,
        x_hi: usize,
        r_col: &mut [u8],
        g_col: &mut [u8],
        b_col: &mut [u8],
    ) {
        let sh_r0 = _mm_setr_epi8(0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let sh_r1 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14, -1, -1, -1, -1, -1);
        let sh_r2 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 4, 7, 10, 13);
        let sh_g0 = _mm_setr_epi8(1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let sh_g1 = _mm_setr_epi8(-1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1);
        let sh_g2 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14);
        let sh_b0 = _mm_setr_epi8(2, 5, 8, 11, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let sh_b1 = _mm_setr_epi8(-1, -1, -1, -1, -1, 1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1);
        let sh_b2 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15);

        let sp: [*const u8; 4] = std::array::from_fn(|r| src[r].as_ptr());
        let rp = r_col.as_mut_ptr();
        let gp = g_col.as_mut_ptr();
        let bp = b_col.as_mut_ptr();

        #[target_feature(enable = "avx2")]
        #[inline]
        unsafe fn store_transpose_4x16(v: [__m128i; 4], dst: *mut u8) {
            let t0 = _mm_unpacklo_epi8(v[0], v[1]); // cols 0..8 of rows 0,1
            let t1 = _mm_unpackhi_epi8(v[0], v[1]); // cols 8..16 of rows 0,1
            let t2 = _mm_unpacklo_epi8(v[2], v[3]); // cols 0..8 of rows 2,3
            let t3 = _mm_unpackhi_epi8(v[2], v[3]); // cols 8..16 of rows 2,3
                                                    // SAFETY: Caller guarantees 64 writable bytes at `dst`.
            unsafe {
                _mm_storeu_si128(dst.cast(), _mm_unpacklo_epi16(t0, t2));
                _mm_storeu_si128(dst.add(16).cast(), _mm_unpackhi_epi16(t0, t2));
                _mm_storeu_si128(dst.add(32).cast(), _mm_unpacklo_epi16(t1, t3));
                _mm_storeu_si128(dst.add(48).cast(), _mm_unpackhi_epi16(t1, t3));
            }
        }

        let mut x = x_lo;
        while x + 16 <= x_hi {
            let mut rv = [_mm_setzero_si128(); 4];
            let mut gv = [_mm_setzero_si128(); 4];
            let mut bv = [_mm_setzero_si128(); 4];
            let off = x * 3;
            for row in 0..4 {
                // SAFETY: `x + 16 <= x_hi <= sw`, so `off + 48 <= src[row].len()`.
                let (v0, v1, v2) = unsafe {
                    let p = sp[row].add(off);
                    (
                        _mm_loadu_si128(p.cast()),
                        _mm_loadu_si128(p.add(16).cast()),
                        _mm_loadu_si128(p.add(32).cast()),
                    )
                };
                rv[row] = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(v0, sh_r0), _mm_shuffle_epi8(v1, sh_r1)),
                    _mm_shuffle_epi8(v2, sh_r2),
                );
                gv[row] = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(v0, sh_g0), _mm_shuffle_epi8(v1, sh_g1)),
                    _mm_shuffle_epi8(v2, sh_g2),
                );
                bv[row] = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(v0, sh_b0), _mm_shuffle_epi8(v1, sh_b1)),
                    _mm_shuffle_epi8(v2, sh_b2),
                );
            }
            let dx = x - x_lo;
            // SAFETY: Caller sized `r_col/g_col/b_col` to `>= (x_hi - x_lo) * 4`.
            unsafe {
                store_transpose_4x16(rv, rp.add(dx * 4));
                store_transpose_4x16(gv, gp.add(dx * 4));
                store_transpose_4x16(bv, bp.add(dx * 4));
            }
            x += 16;
        }
        while x < x_hi {
            let dx = x - x_lo;
            for (row, &src_p) in sp.iter().enumerate() {
                // SAFETY: `x < x_hi <= sw`.
                unsafe {
                    *rp.add(dx * 4 + row) = *src_p.add(x * 3);
                    *gp.add(dx * 4 + row) = *src_p.add(x * 3 + 1);
                    *bp.add(dx * 4 + row) = *src_p.add(x * 3 + 2);
                }
            }
            x += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn horiz_detail_1ch_4rows(
        col_buf: *const u8,
        x_lo: usize,
        starts: &[u32],
        lens: &[u32],
        cap: usize,
        x_weights: &[f64],
        ox_lo: usize,
        ox_hi: usize,
        dst: *mut u8,
        dw: usize,
    ) {
        let wp = x_weights.as_ptr();
        let mut ox = ox_lo;
        let mut tmp = [0u32; 4];
        while ox + 4 <= ox_hi {
            for (k, slot) in tmp.iter_mut().enumerate() {
                let x = ox + k;
                // SAFETY: `x < ox_hi <= dw`.
                let (st, len) = unsafe {
                    (
                        (*starts.get_unchecked(x) as usize) - x_lo,
                        *lens.get_unchecked(x) as usize,
                    )
                };
                let mut acc = _mm256_setzero_pd();
                // SAFETY: `st + len <= x_hi - x_lo` and `x * cap + len <= x_weights.len()`.
                unsafe {
                    let wx = wp.add(x * cap);
                    let mut p = col_buf.add(st * 4);
                    for t in 0..len {
                        let vw = _mm256_set1_pd(*wx.add(t));
                        let b4 = p.cast::<i32>().read_unaligned();
                        let px = _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(b4)));
                        acc = _mm256_add_pd(acc, _mm256_mul_pd(px, vw));
                        p = p.add(4);
                    }
                }
                *slot = round_clamped_u8_x4_avx2(acc);
            }
            // Transpose 4x4 bytes directly into 4 row-major u32 stores.
            let v01 = _mm_set_epi32(0, 0, tmp[1] as i32, tmp[0] as i32);
            let v23 = _mm_set_epi32(0, 0, tmp[3] as i32, tmp[2] as i32);
            let t0 = _mm_unpacklo_epi8(v01, _mm_srli_si128::<4>(v01));
            let t1 = _mm_unpacklo_epi8(v23, _mm_srli_si128::<4>(v23));
            let rows = _mm_unpacklo_epi16(t0, t1);
            // SAFETY: `dst` covers `4 * dw` contiguous bytes and `ox + 4 <= dw`.
            unsafe {
                dst.add(ox)
                    .cast::<u32>()
                    .write_unaligned(_mm_cvtsi128_si32(rows) as u32);
                dst.add(dw + ox)
                    .cast::<u32>()
                    .write_unaligned(_mm_extract_epi32::<1>(rows) as u32);
                dst.add(2 * dw + ox)
                    .cast::<u32>()
                    .write_unaligned(_mm_extract_epi32::<2>(rows) as u32);
                dst.add(3 * dw + ox)
                    .cast::<u32>()
                    .write_unaligned(_mm_extract_epi32::<3>(rows) as u32);
            }
            ox += 4;
        }
        while ox < ox_hi {
            // SAFETY: `ox < ox_hi <= dw`.
            let (st, len) = unsafe {
                (
                    (*starts.get_unchecked(ox) as usize) - x_lo,
                    *lens.get_unchecked(ox) as usize,
                )
            };
            let mut acc = _mm256_setzero_pd();
            // SAFETY: Same bounds as main loop above.
            unsafe {
                let wx = wp.add(ox * cap);
                let mut p = col_buf.add(st * 4);
                for t in 0..len {
                    let vw = _mm256_set1_pd(*wx.add(t));
                    let b4 = p.cast::<i32>().read_unaligned();
                    let px = _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(b4)));
                    acc = _mm256_add_pd(acc, _mm256_mul_pd(px, vw));
                    p = p.add(4);
                }
            }
            let bytes = round_clamped_u8_x4_avx2(acc).to_le_bytes();
            for (row, &b) in bytes.iter().enumerate() {
                // SAFETY: `row < 4` and `ox < dw`.
                unsafe {
                    *dst.add(row * dw + ox) = b;
                }
            }
            ox += 1;
        }
    }

    /// Resample 4 consecutive interleaved RGB source rows horizontally under
    /// `Profile::Detail` into 4 contiguous planar `(h0, h1, h2)` ring rows
    /// (`4 * dw` bytes each), strictly non-FMA ascending tap order (`0.0 ULP`).
    ///
    /// # Safety
    /// Caller must verify `is_x86_feature_detected!("avx2")` and
    /// `d0.len() == d1.len() == d2.len() == 4 * dw`.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn horiz_detail_4rows_avx2(
        src: [&[u8]; 4],
        axis: &Axis,
        x_weights: &[f64],
        d0: &mut [u8],
        d1: &mut [u8],
        d2: &mut [u8],
        dw: usize,
        scratch: &mut HorizTileScratch,
    ) {
        const TILE_OUT: usize = 256;
        let mut ox = 0usize;
        while ox < dw {
            let ox_hi = (ox + TILE_OUT).min(dw);
            let mut x_lo = usize::MAX;
            let mut x_hi = 0usize;
            for x in ox..ox_hi {
                let s = axis.start[x] as usize;
                let e = s + axis.len[x] as usize;
                x_lo = x_lo.min(s);
                x_hi = x_hi.max(e);
            }
            if x_lo >= x_hi {
                for row in 0..4 {
                    d0[row * dw + ox..row * dw + ox_hi].fill(0);
                    d1[row * dw + ox..row * dw + ox_hi].fill(0);
                    d2[row * dw + ox..row * dw + ox_hi].fill(0);
                }
                ox = ox_hi;
                continue;
            }
            scratch.ensure_bytes((x_hi - x_lo) * 4);
            // SAFETY: AVX2 verified; `x_lo < x_hi <= sw` and `scratch` sized above.
            unsafe {
                deint_transpose_4rows_tile(
                    src,
                    x_lo,
                    x_hi,
                    &mut scratch.r_col,
                    &mut scratch.g_col,
                    &mut scratch.b_col,
                );
                horiz_detail_1ch_4rows(
                    scratch.r_col.as_ptr(),
                    x_lo,
                    &axis.start,
                    &axis.len,
                    axis.cap,
                    x_weights,
                    ox,
                    ox_hi,
                    d0.as_mut_ptr(),
                    dw,
                );
                horiz_detail_1ch_4rows(
                    scratch.g_col.as_ptr(),
                    x_lo,
                    &axis.start,
                    &axis.len,
                    axis.cap,
                    x_weights,
                    ox,
                    ox_hi,
                    d1.as_mut_ptr(),
                    dw,
                );
                horiz_detail_1ch_4rows(
                    scratch.b_col.as_ptr(),
                    x_lo,
                    &axis.start,
                    &axis.len,
                    axis.cap,
                    x_weights,
                    ox,
                    ox_hi,
                    d2.as_mut_ptr(),
                    dw,
                );
            }
            ox = ox_hi;
        }
    }

    // ------------------------------------------------------------------------
    // Bit-exact AVX2 patch normalization into `&mut [MaybeUninit<f32>]`
    // ------------------------------------------------------------------------

    /// Write `(f32::from(b) / 255.0 - 0.5) / 0.5` for 14 bytes (DSV4.1 row-major
    /// patch width) directly into `dst`, bit-identical to `ROW_MAJOR_NORM_LUT`.
    ///
    /// # Safety
    /// Caller must verify `is_x86_feature_detected!("avx2")`, `src.len() == 14`,
    /// `dst.len() == 14`.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn write_row_major_norm14_avx2(src: &[u8], dst: &mut [MaybeUninit<f32>]) {
        debug_assert!(src.len() == 14 && dst.len() == 14);
        let c255 = _mm256_set1_ps(255.0);
        let c05 = _mm256_set1_ps(0.5);
        let c2 = _mm256_set1_ps(2.0);
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr().cast::<f32>();
        // Load bytes 0..8 and bytes 6..14 (overlapping by 2 bytes, zero scalar tail!).
        // SAFETY: `src.len() == 14` so both 8-byte loads are strictly in-bounds.
        let (lo8, hi8) = unsafe {
            (
                _mm_loadl_epi64(sp.cast()),
                _mm_loadl_epi64(sp.add(6).cast()),
            )
        };
        let f_lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo8));
        let f_hi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi8));
        let n_lo = _mm256_mul_ps(_mm256_sub_ps(_mm256_div_ps(f_lo, c255), c05), c2);
        let n_hi = _mm256_mul_ps(_mm256_sub_ps(_mm256_div_ps(f_hi, c255), c05), c2);
        // SAFETY: `dst.len() == 14`, so writing `[0..8]` then `[6..14]` initializes all 14 floats.
        unsafe {
            _mm256_storeu_ps(dp, n_lo);
            _mm256_storeu_ps(dp.add(6), n_hi);
        }
    }

    /// Direct-RGB 4-row, 3-channel, 4-tap AVX2 `Profile::Detail` horizontal
    /// kernel (zero deinterleave buffer, zero skipped-pixel work on 4K -> 1K,
    /// strictly non-FMA ascending tap order = `0.0 ULP` bit-exact).
    ///
    /// # Safety
    /// Caller must verify `is_x86_feature_detected!("avx2")`, that every tap
    /// `t` in `taps` satisfies `t.base as usize + 16 <= src[r].len()`, and that
    /// `d0/d1/d2` cover `4 * dw` bytes with `tap_lo + taps.len() <= dw`.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn horiz_detail_4rows_direct_tap4_avx2(
        src: [&[u8]; 4],
        taps: &[super::super::DetailTap4],
        tap_lo: usize,
        d0: &mut [u8],
        d1: &mut [u8],
        d2: &mut [u8],
        dw: usize,
    ) {
        let sh_r = _mm_setr_epi8(0, 3, 6, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let sh_g = _mm_setr_epi8(1, 4, 7, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let sh_b = _mm_setr_epi8(2, 5, 8, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let p0 = src[0].as_ptr();
        let p1 = src[1].as_ptr();
        let p2 = src[2].as_ptr();
        let p3 = src[3].as_ptr();
        let o0 = d0.as_mut_ptr();
        let o1 = d1.as_mut_ptr();
        let o2 = d2.as_mut_ptr();

        let n = taps.len();
        let mut i = 0usize;
        let mut rr_tmp = [0u32; 4];
        let mut gg_tmp = [0u32; 4];
        let mut bb_tmp = [0u32; 4];

        while i + 4 <= n {
            for k in 0..4 {
                // SAFETY: `i + k < n == taps.len()`.
                let tap = unsafe { *taps.get_unchecked(i + k) };
                let b = tap.base as usize;
                let [w0, w1, w2, w3] = tap.w;
                let vw0 = _mm256_set1_pd(w0);
                let vw1 = _mm256_set1_pd(w1);
                let vw2 = _mm256_set1_pd(w2);
                let vw3 = _mm256_set1_pd(w3);

                // SAFETY: Caller guarantees `b + 16 <= src[r].len()`.
                let (x0, x1, x2, x3) = unsafe {
                    (
                        _mm_loadu_si128(p0.add(b).cast()),
                        _mm_loadu_si128(p1.add(b).cast()),
                        _mm_loadu_si128(p2.add(b).cast()),
                        _mm_loadu_si128(p3.add(b).cast()),
                    )
                };

                let tr = |sh: __m128i| -> __m128i {
                    let u01 = _mm_unpacklo_epi8(_mm_shuffle_epi8(x0, sh), _mm_shuffle_epi8(x1, sh));
                    let u23 = _mm_unpacklo_epi8(_mm_shuffle_epi8(x2, sh), _mm_shuffle_epi8(x3, sh));
                    _mm_unpacklo_epi16(u01, u23)
                };
                let rm = tr(sh_r);
                let gm = tr(sh_g);
                let bm = tr(sh_b);

                let mut vr = _mm256_setzero_pd();
                let mut vg = _mm256_setzero_pd();
                let mut vb = _mm256_setzero_pd();

                vr = _mm256_add_pd(
                    vr,
                    _mm256_mul_pd(_mm256_cvtepi32_pd(_mm_cvtepu8_epi32(rm)), vw0),
                );
                vg = _mm256_add_pd(
                    vg,
                    _mm256_mul_pd(_mm256_cvtepi32_pd(_mm_cvtepu8_epi32(gm)), vw0),
                );
                vb = _mm256_add_pd(
                    vb,
                    _mm256_mul_pd(_mm256_cvtepi32_pd(_mm_cvtepu8_epi32(bm)), vw0),
                );

                vr = _mm256_add_pd(
                    vr,
                    _mm256_mul_pd(
                        _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_srli_si128::<4>(rm))),
                        vw1,
                    ),
                );
                vg = _mm256_add_pd(
                    vg,
                    _mm256_mul_pd(
                        _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_srli_si128::<4>(gm))),
                        vw1,
                    ),
                );
                vb = _mm256_add_pd(
                    vb,
                    _mm256_mul_pd(
                        _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_srli_si128::<4>(bm))),
                        vw1,
                    ),
                );

                vr = _mm256_add_pd(
                    vr,
                    _mm256_mul_pd(
                        _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_srli_si128::<8>(rm))),
                        vw2,
                    ),
                );
                vg = _mm256_add_pd(
                    vg,
                    _mm256_mul_pd(
                        _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_srli_si128::<8>(gm))),
                        vw2,
                    ),
                );
                vb = _mm256_add_pd(
                    vb,
                    _mm256_mul_pd(
                        _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_srli_si128::<8>(bm))),
                        vw2,
                    ),
                );

                vr = _mm256_add_pd(
                    vr,
                    _mm256_mul_pd(
                        _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_srli_si128::<12>(rm))),
                        vw3,
                    ),
                );
                vg = _mm256_add_pd(
                    vg,
                    _mm256_mul_pd(
                        _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_srli_si128::<12>(gm))),
                        vw3,
                    ),
                );
                vb = _mm256_add_pd(
                    vb,
                    _mm256_mul_pd(
                        _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_srli_si128::<12>(bm))),
                        vw3,
                    ),
                );

                rr_tmp[k] = round_clamped_u8_x4_avx2(vr);
                gg_tmp[k] = round_clamped_u8_x4_avx2(vg);
                bb_tmp[k] = round_clamped_u8_x4_avx2(vb);
            }
            let out_x = tap_lo + i;
            let store4x4 = |tmp: [u32; 4], dst: *mut u8| {
                let v01 = _mm_set_epi32(0, 0, tmp[1] as i32, tmp[0] as i32);
                let v23 = _mm_set_epi32(0, 0, tmp[3] as i32, tmp[2] as i32);
                let rows = _mm_unpacklo_epi16(
                    _mm_unpacklo_epi8(v01, _mm_srli_si128::<4>(v01)),
                    _mm_unpacklo_epi8(v23, _mm_srli_si128::<4>(v23)),
                );
                // SAFETY: `out_x + 4 <= dw` and `dst` holds `4 * dw` bytes.
                unsafe {
                    dst.add(out_x)
                        .cast::<u32>()
                        .write_unaligned(_mm_cvtsi128_si32(rows) as u32);
                    dst.add(dw + out_x)
                        .cast::<u32>()
                        .write_unaligned(_mm_extract_epi32::<1>(rows) as u32);
                    dst.add(2 * dw + out_x)
                        .cast::<u32>()
                        .write_unaligned(_mm_extract_epi32::<2>(rows) as u32);
                    dst.add(3 * dw + out_x)
                        .cast::<u32>()
                        .write_unaligned(_mm_extract_epi32::<3>(rows) as u32);
                }
            };
            store4x4(rr_tmp, o0);
            store4x4(gg_tmp, o1);
            store4x4(bb_tmp, o2);
            i += 4;
        }
        while i < n {
            // SAFETY: `i < n == taps.len()`.
            let tap = unsafe { *taps.get_unchecked(i) };
            let b = tap.base as usize;
            let [w0, w1, w2, w3] = tap.w;
            let vw0 = _mm256_set1_pd(w0);
            let vw1 = _mm256_set1_pd(w1);
            let vw2 = _mm256_set1_pd(w2);
            let vw3 = _mm256_set1_pd(w3);
            // SAFETY: Caller guarantees `b + 16 <= src[r].len()`.
            let (x0, x1, x2, x3) = unsafe {
                (
                    _mm_loadu_si128(p0.add(b).cast()),
                    _mm_loadu_si128(p1.add(b).cast()),
                    _mm_loadu_si128(p2.add(b).cast()),
                    _mm_loadu_si128(p3.add(b).cast()),
                )
            };
            let tr = |sh: __m128i| -> __m128i {
                let u01 = _mm_unpacklo_epi8(_mm_shuffle_epi8(x0, sh), _mm_shuffle_epi8(x1, sh));
                let u23 = _mm_unpacklo_epi8(_mm_shuffle_epi8(x2, sh), _mm_shuffle_epi8(x3, sh));
                _mm_unpacklo_epi16(u01, u23)
            };
            let rm = tr(sh_r);
            let gm = tr(sh_g);
            let bm = tr(sh_b);
            let mut vr = _mm256_setzero_pd();
            let mut vg = _mm256_setzero_pd();
            let mut vb = _mm256_setzero_pd();
            vr = _mm256_add_pd(
                vr,
                _mm256_mul_pd(_mm256_cvtepi32_pd(_mm_cvtepu8_epi32(rm)), vw0),
            );
            vg = _mm256_add_pd(
                vg,
                _mm256_mul_pd(_mm256_cvtepi32_pd(_mm_cvtepu8_epi32(gm)), vw0),
            );
            vb = _mm256_add_pd(
                vb,
                _mm256_mul_pd(_mm256_cvtepi32_pd(_mm_cvtepu8_epi32(bm)), vw0),
            );
            vr = _mm256_add_pd(
                vr,
                _mm256_mul_pd(
                    _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_srli_si128::<4>(rm))),
                    vw1,
                ),
            );
            vg = _mm256_add_pd(
                vg,
                _mm256_mul_pd(
                    _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_srli_si128::<4>(gm))),
                    vw1,
                ),
            );
            vb = _mm256_add_pd(
                vb,
                _mm256_mul_pd(
                    _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_srli_si128::<4>(bm))),
                    vw1,
                ),
            );
            vr = _mm256_add_pd(
                vr,
                _mm256_mul_pd(
                    _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_srli_si128::<8>(rm))),
                    vw2,
                ),
            );
            vg = _mm256_add_pd(
                vg,
                _mm256_mul_pd(
                    _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_srli_si128::<8>(gm))),
                    vw2,
                ),
            );
            vb = _mm256_add_pd(
                vb,
                _mm256_mul_pd(
                    _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_srli_si128::<8>(bm))),
                    vw2,
                ),
            );
            vr = _mm256_add_pd(
                vr,
                _mm256_mul_pd(
                    _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_srli_si128::<12>(rm))),
                    vw3,
                ),
            );
            vg = _mm256_add_pd(
                vg,
                _mm256_mul_pd(
                    _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_srli_si128::<12>(gm))),
                    vw3,
                ),
            );
            vb = _mm256_add_pd(
                vb,
                _mm256_mul_pd(
                    _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_srli_si128::<12>(bm))),
                    vw3,
                ),
            );
            let out_x = tap_lo + i;
            let br = round_clamped_u8_x4_avx2(vr).to_le_bytes();
            let bg = round_clamped_u8_x4_avx2(vg).to_le_bytes();
            let bb = round_clamped_u8_x4_avx2(vb).to_le_bytes();
            for row in 0..4 {
                // SAFETY: `row < 4` and `out_x < dw`.
                unsafe {
                    *o0.add(row * dw + out_x) = br[row];
                    *o1.add(row * dw + out_x) = bg[row];
                    *o2.add(row * dw + out_x) = bb[row];
                }
            }
            i += 1;
        }
    }

    /// Write `((b as f64 - 127.5) * (1.0 / 127.5)) as f32` for 16 bytes (Qwen
    /// patch width) directly into `dst`, bit-identical to `QWEN_NORM_LUT` across
    /// all 256 byte values without slow `vdivpd`.
    ///
    /// # Safety
    /// Caller must verify `is_x86_feature_detected!("avx2")`, `src.len() == 16`,
    /// `dst.len() == 16`.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn write_qwen_norm16_avx2(src: &[u8], dst: &mut [MaybeUninit<f32>]) {
        debug_assert!(src.len() == 16 && dst.len() == 16);
        let c127_5 = _mm256_set1_pd(127.5);
        let cinv = _mm256_set1_pd(1.0 / 127.5);
        // SAFETY: `src.len() == 16`.
        let raw = unsafe { _mm_loadu_si128(src.as_ptr().cast()) };
        let b0 = _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(raw));
        let b1 = _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_srli_si128::<4>(raw)));
        let b2 = _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_srli_si128::<8>(raw)));
        let b3 = _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_srli_si128::<12>(raw)));
        let f0 = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_sub_pd(b0, c127_5), cinv));
        let f1 = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_sub_pd(b1, c127_5), cinv));
        let f2 = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_sub_pd(b2, c127_5), cinv));
        let f3 = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_sub_pd(b3, c127_5), cinv));
        let dp = dst.as_mut_ptr().cast::<f32>();
        // SAFETY: `dst.len() == 16`.
        unsafe {
            _mm_storeu_ps(dp, f0);
            _mm_storeu_ps(dp.add(4), f1);
            _mm_storeu_ps(dp.add(8), f2);
            _mm_storeu_ps(dp.add(12), f3);
        }
    }

    /// Write `(b as f64 * (1.0 / 255.0)) as f32` for arbitrary `u8` slice
    /// directly into `dst`, bit-identical to `GEMMA4_NORM_LUT` across all 256
    /// byte values without slow `vdivpd`.
    ///
    /// # Safety
    /// Caller must verify `is_x86_feature_detected!("avx2")` and `src.len() == dst.len()`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn write_gemma4_norm_u8_avx2(src: &[u8], dst: &mut [MaybeUninit<f32>]) {
        let n = src.len();
        debug_assert_eq!(n, dst.len());
        let cinv = _mm256_set1_pd(1.0 / 255.0);
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr().cast::<f32>();
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`.
            let raw = unsafe { _mm_loadl_epi64(sp.add(i).cast()) };
            let f0 = _mm256_cvtpd_ps(_mm256_mul_pd(
                _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(raw)),
                cinv,
            ));
            let f1 = _mm256_cvtpd_ps(_mm256_mul_pd(
                _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_srli_si128::<4>(raw))),
                cinv,
            ));
            // SAFETY: `i + 8 <= n == dst.len()`.
            unsafe {
                _mm_storeu_ps(dp.add(i), f0);
                _mm_storeu_ps(dp.add(i + 4), f1);
            }
            i += 8;
        }
        while i < n {
            // SAFETY: `i < n`.
            unsafe {
                dst.get_unchecked_mut(i)
                    .write((f64::from(*sp.add(i)) * (1.0 / 255.0)) as f32);
            }
            i += 1;
        }
    }

    /// Interleave `(r / 255.0, g / 255.0, b / 255.0) as f32` HWC patch rows
    /// using 4-wide AVX2 `vdivpd` -> `vcvtpd2ps` (`0.0 ULP` bit-exact).
    ///
    /// # Safety
    /// Caller must verify `is_x86_feature_detected!("avx2")` and
    /// `r.len() == g.len() == b.len()` and `dst.len() == r.len() * 3`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn write_gemma4_f64_hwc_avx2(
        r: &[f64],
        g: &[f64],
        b: &[f64],
        dst: &mut [MaybeUninit<f32>],
    ) {
        let n = r.len();
        debug_assert!(g.len() == n && b.len() == n && dst.len() == n * 3);
        let c255 = _mm256_set1_pd(255.0);
        let rp = r.as_ptr();
        let gp = g.as_ptr();
        let bp = b.as_ptr();
        let dp = dst.as_mut_ptr().cast::<f32>();
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n`.
            let (fr, fg, fb) = unsafe {
                (
                    _mm256_cvtpd_ps(_mm256_div_pd(_mm256_loadu_pd(rp.add(i)), c255)),
                    _mm256_cvtpd_ps(_mm256_div_pd(_mm256_loadu_pd(gp.add(i)), c255)),
                    _mm256_cvtpd_ps(_mm256_div_pd(_mm256_loadu_pd(bp.add(i)), c255)),
                )
            };
            let mut ar = [0.0f32; 4];
            let mut ag = [0.0f32; 4];
            let mut ab = [0.0f32; 4];
            // SAFETY: Stack `[f32; 4]` has 16 writable bytes.
            unsafe {
                _mm_storeu_ps(ar.as_mut_ptr(), fr);
                _mm_storeu_ps(ag.as_mut_ptr(), fg);
                _mm_storeu_ps(ab.as_mut_ptr(), fb);
                let out = dp.add(i * 3);
                for k in 0..4 {
                    *out.add(k * 3) = ar[k];
                    *out.add(k * 3 + 1) = ag[k];
                    *out.add(k * 3 + 2) = ab[k];
                }
            }
            i += 4;
        }
        while i < n {
            // SAFETY: `i < n`.
            unsafe {
                *dp.add(i * 3) = (*rp.add(i) / 255.0) as f32;
                *dp.add(i * 3 + 1) = (*gp.add(i) / 255.0) as f32;
                *dp.add(i * 3 + 2) = (*bp.add(i) / 255.0) as f32;
            }
            i += 1;
        }
    }

    /// Write `((v / 255.0 - mean) * inv_std) as f32` (or `/ std`) for a SigLIP
    /// patch row using 4-wide AVX2 `vdivpd` -> `vcvtpd2ps` (`0.0 ULP` bit-exact).
    ///
    /// # Safety
    /// Caller must verify `is_x86_feature_detected!("avx2")` and `src.len() == dst.len()`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn write_siglip_f64_row_avx2(
        src: &[f64],
        mean: f64,
        std: f64,
        inv_std: Option<f64>,
        dst: &mut [MaybeUninit<f32>],
    ) {
        let n = src.len();
        debug_assert_eq!(n, dst.len());
        let c255 = _mm256_set1_pd(255.0);
        let cmean = _mm256_set1_pd(mean);
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr().cast::<f32>();
        let mut i = 0usize;
        if let Some(inv) = inv_std {
            let cinv = _mm256_set1_pd(inv);
            while i + 4 <= n {
                // SAFETY: `i + 4 <= n`.
                let v = unsafe { _mm256_loadu_pd(sp.add(i)) };
                let f = _mm256_cvtpd_ps(_mm256_mul_pd(
                    _mm256_sub_pd(_mm256_div_pd(v, c255), cmean),
                    cinv,
                ));
                // SAFETY: `i + 4 <= n == dst.len()`.
                unsafe {
                    _mm_storeu_ps(dp.add(i), f);
                }
                i += 4;
            }
            while i < n {
                // SAFETY: `i < n`.
                unsafe {
                    *dp.add(i) = ((*sp.add(i) / 255.0 - mean) * inv) as f32;
                }
                i += 1;
            }
        } else {
            let cstd = _mm256_set1_pd(std);
            while i + 4 <= n {
                // SAFETY: `i + 4 <= n`.
                let v = unsafe { _mm256_loadu_pd(sp.add(i)) };
                let f = _mm256_cvtpd_ps(_mm256_div_pd(
                    _mm256_sub_pd(_mm256_div_pd(v, c255), cmean),
                    cstd,
                ));
                // SAFETY: `i + 4 <= n == dst.len()`.
                unsafe {
                    _mm_storeu_ps(dp.add(i), f);
                }
                i += 4;
            }
            while i < n {
                // SAFETY: `i < n`.
                unsafe {
                    *dp.add(i) = ((*sp.add(i) / 255.0 - mean) / std) as f32;
                }
                i += 1;
            }
        }
    }
}

// ============================================================================
// Portable dispatch wrappers called by `vision.rs`
// ============================================================================

#[inline]
pub(super) fn deinterleave_rgb_fast(src: &[u8], r: &mut [u8], g: &mut [u8], b: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if r.len() >= 16 && has_avx2() {
        // SAFETY: `has_avx2()` checked and slice lengths match `r.len()`.
        unsafe {
            x86::deinterleave_rgb_avx2(src, r, g, b);
        }
        return;
    }
    for (((px, dr), dg), db) in src
        .chunks_exact(3)
        .zip(r.iter_mut())
        .zip(g.iter_mut())
        .zip(b.iter_mut())
    {
        *dr = px[0];
        *dg = px[1];
        *db = px[2];
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn try_horiz_ref_8rows_maddwd(
    src: [&[u8]; 8],
    axis: &Axis,
    plan: Option<&RefXMaddPlan>,
    half32: i32,
    shift: u32,
    dr: &mut [u8],
    dg: &mut [u8],
    db: &mut [u8],
    dw: usize,
    scratch: &mut HorizTileScratch,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if let Some(plan) = plan {
        if has_avx2() {
            // SAFETY: `has_avx2()` checked; `dr/dg/db` hold `8 * dw` contiguous bytes.
            unsafe {
                x86::horiz_ref_8rows_maddwd_avx2(
                    src, axis, plan, half32, shift, dr, dg, db, dw, scratch,
                );
            }
            return true;
        }
    }
    let _ = (src, axis, plan, half32, shift, dr, dg, db, dw, scratch);
    false
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn try_vert_ref_ring_i32(
    ring: &[u8],
    ring_mask: usize,
    width: usize,
    start: usize,
    weights: &[i64],
    half32: i32,
    shift: u32,
    fits_maddwd: bool,
    dst: &mut [u8],
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if width >= 16 && has_avx2() {
        if fits_maddwd {
            // SAFETY: `has_avx2()` and `fits_maddwd` verified.
            unsafe {
                x86::vert_ref_ring_maddwd_avx2(
                    ring, ring_mask, width, width, start, weights, half32, shift, dst,
                );
            }
        } else {
            // SAFETY: `has_avx2()` and `fits_i32` verified by caller.
            unsafe {
                x86::vert_ref_ring_mullo_avx2(
                    ring, ring_mask, width, width, start, weights, half32, shift, dst,
                );
            }
        }
        return true;
    }
    let _ = (
        ring,
        ring_mask,
        width,
        start,
        weights,
        half32,
        shift,
        fits_maddwd,
        dst,
    );
    false
}

#[inline]
pub(super) fn try_resample_y_row_i32(
    src: &[u8],
    row_bytes: usize,
    start: usize,
    weights: &[i64],
    half32: i32,
    shift: u32,
    drow: &mut [u8],
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if row_bytes >= 16 && has_avx2() {
        // SAFETY: `has_avx2()` checked; caller verified `row_fits_i32` and bounds.
        unsafe {
            x86::resample_y_row_i32_avx2(src, row_bytes, start, weights, half32, shift, drow);
        }
        return true;
    }
    let _ = (src, row_bytes, start, weights, half32, shift, drow);
    false
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn try_horiz_detail_4rows_direct_tap4(
    src: [&[u8]; 4],
    taps: &[super::DetailTap4],
    tap_lo: usize,
    d0: &mut [u8],
    d1: &mut [u8],
    d2: &mut [u8],
    dw: usize,
) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    if taps.len() >= 8 && has_avx2() {
        let row_len = src[0]
            .len()
            .min(src[1].len())
            .min(src[2].len())
            .min(src[3].len());
        let simd_len = taps
            .iter()
            .take_while(|t| (t.base as usize) + 16 <= row_len)
            .count();
        if simd_len >= 8 {
            // SAFETY: `has_avx2()` checked; `take_while` guarantees every tap in
            // `taps[..simd_len]` satisfies `base + 16 <= src[r].len()` for all 4
            // rows, and `d0/d1/d2` hold `4 * dw` bytes.
            unsafe {
                x86::horiz_detail_4rows_direct_tap4_avx2(
                    src,
                    &taps[..simd_len],
                    tap_lo,
                    d0,
                    d1,
                    d2,
                    dw,
                );
            }
            return Some(tap_lo + simd_len);
        }
    }
    let _ = (src, taps, tap_lo, d0, d1, d2, dw);
    None
}

#[inline]
pub(super) fn write_gemma4_f64_hwc(r: &[f64], g: &[f64], b: &[f64], dst: &mut [MaybeUninit<f32>]) {
    #[cfg(target_arch = "x86_64")]
    if r.len() >= 4 && has_avx2() {
        // SAFETY: `has_avx2()` checked and slice lengths match `r.len()`.
        unsafe {
            x86::write_gemma4_f64_hwc_avx2(r, g, b, dst);
        }
        return;
    }
    for (dst_px, ((&rv, &gv), &bv)) in dst.chunks_exact_mut(3).zip(r.iter().zip(g).zip(b)) {
        dst_px[0].write((rv / 255.0) as f32);
        dst_px[1].write((gv / 255.0) as f32);
        dst_px[2].write((bv / 255.0) as f32);
    }
}

#[inline]
pub(super) fn write_siglip_f64_row(
    src: &[f64],
    mean: f64,
    std: f64,
    inv_std: Option<f64>,
    dst: &mut [MaybeUninit<f32>],
) {
    #[cfg(target_arch = "x86_64")]
    if src.len() >= 4 && has_avx2() {
        // SAFETY: `has_avx2()` checked and `src.len() == dst.len()`.
        unsafe {
            x86::write_siglip_f64_row_avx2(src, mean, std, inv_std, dst);
        }
        return;
    }
    if let Some(inv) = inv_std {
        for (d, &v) in dst.iter_mut().zip(src) {
            d.write(((v / 255.0 - mean) * inv) as f32);
        }
    } else {
        for (d, &v) in dst.iter_mut().zip(src) {
            d.write(((v / 255.0 - mean) / std) as f32);
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn try_horiz_detail_4rows(
    src: [&[u8]; 4],
    axis: &Axis,
    x_weights: &[f64],
    d0: &mut [u8],
    d1: &mut [u8],
    d2: &mut [u8],
    dw: usize,
    scratch: &mut HorizTileScratch,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if dw >= 8 && has_avx2() {
        // SAFETY: `has_avx2()` checked; `d0/d1/d2` hold `4 * dw` contiguous bytes.
        unsafe {
            x86::horiz_detail_4rows_avx2(src, axis, x_weights, d0, d1, d2, dw, scratch);
        }
        return true;
    }
    let _ = (src, axis, x_weights, d0, d1, d2, dw, scratch);
    false
}

#[inline]
pub(super) fn try_vert_detail_plane_f64(
    ring: &[u8],
    ring_mask: usize,
    dw: usize,
    start: usize,
    weights: &[f64],
    dst: &mut [f64],
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if dw >= 8 && has_avx2() {
        // SAFETY: `has_avx2()` checked and ring/dst bounds valid.
        unsafe {
            x86::vert_detail_plane_f64_avx2(ring, ring_mask, dw, start, weights, dst);
        }
        return true;
    }
    let _ = (ring, ring_mask, dw, start, weights, dst);
    false
}

#[inline]
pub(super) fn try_vert_detail_plane_u8(
    ring: &[u8],
    ring_mask: usize,
    dw: usize,
    start: usize,
    weights: &[f64],
    dst: &mut [u8],
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if dw >= 8 && has_avx2() {
        // SAFETY: `has_avx2()` checked and ring/dst bounds valid.
        unsafe {
            x86::vert_detail_plane_u8_avx2(ring, ring_mask, dw, start, weights, dst);
        }
        return true;
    }
    let _ = (ring, ring_mask, dw, start, weights, dst);
    false
}

#[inline]
pub(super) fn write_row_major_norm14(src: &[u8], dst: &mut [MaybeUninit<f32>], lut: &[f32; 256]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: `has_avx2()` checked and caller passes 14-element slices.
        unsafe {
            x86::write_row_major_norm14_avx2(src, dst);
        }
        return;
    }
    for (d, &b) in dst.iter_mut().zip(src) {
        d.write(lut[b as usize]);
    }
}

#[inline]
pub(super) fn write_qwen_norm16(src: &[u8], dst: &mut [MaybeUninit<f32>], lut: &[f32; 256]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: `has_avx2()` checked and caller passes 16-element slices.
        unsafe {
            x86::write_qwen_norm16_avx2(src, dst);
        }
        return;
    }
    for (d, &b) in dst.iter_mut().zip(src) {
        d.write(lut[b as usize]);
    }
}

#[inline]
pub(super) fn write_gemma4_norm_u8(src: &[u8], dst: &mut [MaybeUninit<f32>], lut: &[f32; 256]) {
    #[cfg(target_arch = "x86_64")]
    if src.len() >= 8 && has_avx2() {
        // SAFETY: `has_avx2()` checked and `src.len() == dst.len()`.
        unsafe {
            x86::write_gemma4_norm_u8_avx2(src, dst);
        }
        return;
    }
    for (d, &b) in dst.iter_mut().zip(src) {
        d.write(lut[b as usize]);
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        deinterleave_rgb, preprocess, preprocess_gemma4, preprocess_row_major, preprocess_siglip,
        round_clamped_u8, row_major_geometry, Axis, Gemma4, Profile, RowMajorTokens, Siglip,
        GEMMA4_NORM_LUT, QWEN_NORM_LUT, ROW_MAJOR_NORM_LUT,
    };
    use super::*;

    #[test]
    fn split_weight_and_norm_luts_are_bit_identical() {
        for &w in &[
            0i32,
            1,
            -1,
            1023,
            -1024,
            1024,
            -1025,
            1 << 22,
            -(1 << 22),
            6_291_456,
            -6_291_456,
            67_107_839,
            -67_107_840,
        ] {
            let (hi, lo) = split_weight_i16(w).expect("in-range weight");
            assert_eq!((i32::from(hi) << 11) + i32::from(lo), w, "w={w}");
            assert!((-1024..=1023).contains(&lo));
        }
        assert!(split_weight_i16(i32::MAX).is_none());
        assert!(split_weight_i16(i32::MIN).is_none());

        // Verify all 256 byte values bit-for-bit across ROW_MAJOR, QWEN, and GEMMA4.
        let all_bytes: Vec<u8> = (0u8..=255).collect();
        for start in (0..=242).step_by(14) {
            let mut out = [MaybeUninit::uninit(); 14];
            write_row_major_norm14(&all_bytes[start..start + 14], &mut out, &ROW_MAJOR_NORM_LUT);
            for i in 0..14 {
                // SAFETY: `write_row_major_norm14` initialized all 14 elements.
                let got = unsafe { out[i].assume_init() };
                let want = ROW_MAJOR_NORM_LUT[all_bytes[start + i] as usize];
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "row_major byte {}",
                    start + i
                );
            }
        }
        {
            let mut out = [MaybeUninit::uninit(); 14];
            write_row_major_norm14(&all_bytes[242..256], &mut out, &ROW_MAJOR_NORM_LUT);
            for i in 0..14 {
                // SAFETY: `write_row_major_norm14` initialized all 14 elements.
                let got = unsafe { out[i].assume_init() };
                let want = ROW_MAJOR_NORM_LUT[all_bytes[242 + i] as usize];
                assert_eq!(got.to_bits(), want.to_bits(), "row_major byte {}", 242 + i);
            }
        }
        for chunk in all_bytes.chunks_exact(16) {
            let mut out = [MaybeUninit::uninit(); 16];
            write_qwen_norm16(chunk, &mut out, &QWEN_NORM_LUT);
            for (i, &b) in chunk.iter().enumerate() {
                // SAFETY: `write_qwen_norm16` initialized all 16 elements.
                let got = unsafe { out[i].assume_init() };
                assert_eq!(
                    got.to_bits(),
                    QWEN_NORM_LUT[b as usize].to_bits(),
                    "qwen byte {b}"
                );
            }
        }
        let mut g_out: Vec<MaybeUninit<f32>> = vec![MaybeUninit::uninit(); 256];
        write_gemma4_norm_u8(&all_bytes, &mut g_out, &GEMMA4_NORM_LUT);
        for (i, &b) in all_bytes.iter().enumerate() {
            // SAFETY: `write_gemma4_norm_u8` initialized all 256 elements.
            let got = unsafe { g_out[i].assume_init() };
            assert_eq!(
                got.to_bits(),
                GEMMA4_NORM_LUT[b as usize].to_bits(),
                "gemma4 byte {b}"
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_round_deinterleave_and_resamplers_match_scalar_bit_for_bit() {
        if !has_avx2() {
            return;
        }
        // 1. round_clamped_u8_x4_avx2 edge cases
        let mut probes = vec![
            f64::NAN,
            f64::NEG_INFINITY,
            f64::INFINITY,
            -1e9,
            -0.5,
            -0.0,
            0.0,
            0.49999999999999994,
            0.5,
            0.5000000000000001,
            254.49999999999997,
            254.5,
            255.0,
            255.5,
            1e9,
        ];
        for n in 0..=255u32 {
            let h = f64::from(n) + 0.5;
            probes.push(f64::from_bits(h.to_bits() - 1));
            probes.push(h);
            probes.push(f64::from_bits(h.to_bits() + 1));
        }
        while !probes.len().is_multiple_of(4) {
            probes.push(0.0);
        }
        for c in probes.chunks_exact(4) {
            // SAFETY: `has_avx2()` checked above.
            let packed = unsafe {
                let v = std::arch::x86_64::_mm256_loadu_pd(c.as_ptr());
                x86::round_clamped_u8_x4_avx2(v)
            };
            let got = packed.to_le_bytes();
            for i in 0..4 {
                assert_eq!(got[i], round_clamped_u8(c[i]), "probe={:?}", c[i]);
            }
        }

        // 2. deinterleave_rgb across varied widths (non-multiple of 16 included)
        for &w in &[1usize, 15, 16, 17, 31, 32, 33, 197, 1708] {
            let rgb: Vec<u8> = (0..w * 3).map(|i| ((i * 73 + 19) & 255) as u8).collect();
            let (mut r0, mut g0, mut b0) = (vec![0u8; w], vec![0u8; w], vec![0u8; w]);
            let (mut r1, mut g1, mut b1) = (vec![0u8; w], vec![0u8; w], vec![0u8; w]);
            deinterleave_rgb(&rgb, &mut r0, &mut g0, &mut b0);
            deinterleave_rgb_fast(&rgb, &mut r1, &mut g1, &mut b1);
            assert_eq!((r0, g0, b0), (r1, g1, b1), "deinterleave w={w}");
        }

        // 3. horiz_ref_8rows_maddwd + vert_ref_ring_maddwd across upscaling & 4K downscaling
        for &(sw, dw) in &[(64usize, 112usize), (311, 137), (1920, 1708), (3840, 1708)] {
            let axis = Axis::plan(sw, dw, Profile::Reference);
            let (vals, shift) = axis.fixed_weights();
            let half = 1i64 << (shift - 1);
            let plan = RefXMaddPlan::from_axis(&axis, vals, half).expect("reference plan");
            let rows: Vec<Vec<u8>> = (0..8)
                .map(|r| {
                    (0..sw * 3)
                        .map(|i| ((i.wrapping_mul(37) + r * 97 + 13) & 255) as u8)
                        .collect()
                })
                .collect();
            let refs: [&[u8]; 8] = std::array::from_fn(|r| rows[r].as_slice());
            let (mut dr, mut dg, mut db) =
                (vec![0u8; 8 * dw], vec![0u8; 8 * dw], vec![0u8; 8 * dw]);
            let mut scratch = HorizTileScratch::new();
            assert!(try_horiz_ref_8rows_maddwd(
                refs,
                &axis,
                Some(&plan),
                half as i32,
                shift,
                &mut dr,
                &mut dg,
                &mut db,
                dw,
                &mut scratch,
            ));
            for row in 0..8 {
                for x in 0..dw {
                    let st = axis.start[x] as usize;
                    let len = axis.len[x] as usize;
                    let w = &vals[x * axis.cap..x * axis.cap + len];
                    let (mut r, mut g, mut b) = (half, half, half);
                    for (t, &wt) in w.iter().enumerate() {
                        r += i64::from(rows[row][(st + t) * 3]) * wt;
                        g += i64::from(rows[row][(st + t) * 3 + 1]) * wt;
                        b += i64::from(rows[row][(st + t) * 3 + 2]) * wt;
                    }
                    assert_eq!(dr[row * dw + x], (r >> shift).clamp(0, 255) as u8);
                    assert_eq!(dg[row * dw + x], (g >> shift).clamp(0, 255) as u8);
                    assert_eq!(db[row * dw + x], (b >> shift).clamp(0, 255) as u8);
                }
            }
        }

        // 4. horiz_detail_4rows + vert_detail_plane_{f64,u8} 0.0 ULP bit-exact parity
        for &(sw, dw) in &[(64usize, 112usize), (311, 137), (1920, 1024)] {
            let axis = Axis::plan(sw, dw, Profile::Detail);
            let xw = axis.float_weights();
            let rows: Vec<Vec<u8>> = (0..4)
                .map(|r| {
                    (0..sw * 3)
                        .map(|i| ((i.wrapping_mul(41) + r * 59 + 7) & 255) as u8)
                        .collect()
                })
                .collect();
            let refs: [&[u8]; 4] = std::array::from_fn(|r| rows[r].as_slice());
            let (mut d0, mut d1, mut d2) =
                (vec![0u8; 4 * dw], vec![0u8; 4 * dw], vec![0u8; 4 * dw]);
            let mut scratch = HorizTileScratch::new();
            assert!(try_horiz_detail_4rows(
                refs,
                &axis,
                xw,
                &mut d0,
                &mut d1,
                &mut d2,
                dw,
                &mut scratch,
            ));
            for row in 0..4 {
                for x in 0..dw {
                    let st = axis.start[x] as usize;
                    let len = axis.len[x] as usize;
                    let w = &xw[x * axis.cap..x * axis.cap + len];
                    let (mut r, mut g, mut b) = (0.0f64, 0.0f64, 0.0f64);
                    for (t, &wt) in w.iter().enumerate() {
                        r += f64::from(rows[row][(st + t) * 3]) * wt;
                        g += f64::from(rows[row][(st + t) * 3 + 1]) * wt;
                        b += f64::from(rows[row][(st + t) * 3 + 2]) * wt;
                    }
                    assert_eq!(d0[row * dw + x], round_clamped_u8(r));
                    assert_eq!(d1[row * dw + x], round_clamped_u8(g));
                    assert_eq!(d2[row * dw + x], round_clamped_u8(b));
                }
            }
            // Also verify direct-RGB 4-row 4-tap AVX2 kernel (including row-end guard)
            let x_plan = super::super::DetailXPlan::from_axis(&axis);
            if let Some(simd_hi) = try_horiz_detail_4rows_direct_tap4(
                refs,
                &x_plan.tap4,
                x_plan.tap4_lo,
                &mut d0,
                &mut d1,
                &mut d2,
                dw,
            ) {
                for row in 0..4 {
                    for x in x_plan.tap4_lo..simd_hi {
                        let st = axis.start[x] as usize;
                        let len = axis.len[x] as usize;
                        let w = &xw[x * axis.cap..x * axis.cap + len];
                        let (mut r, mut g, mut b) = (0.0f64, 0.0f64, 0.0f64);
                        for (t, &wt) in w.iter().enumerate() {
                            r += f64::from(rows[row][(st + t) * 3]) * wt;
                            g += f64::from(rows[row][(st + t) * 3 + 1]) * wt;
                            b += f64::from(rows[row][(st + t) * 3 + 2]) * wt;
                        }
                        assert_eq!(d0[row * dw + x], round_clamped_u8(r));
                        assert_eq!(d1[row * dw + x], round_clamped_u8(g));
                        assert_eq!(d2[row * dw + x], round_clamped_u8(b));
                    }
                }
            }

            // Verify Gemma4 HWC and SigLIP f64->f32 AVX2 packers (0.0 ULP)
            let f_r: Vec<f64> = (0..19).map(|i| i as f64 * 13.7 - 1.25).collect();
            let f_g: Vec<f64> = (0..19).map(|i| i as f64 * 9.3 + 0.5).collect();
            let f_b: Vec<f64> = (0..19).map(|i| i as f64 * 11.1).collect();
            let mut hwc: Vec<MaybeUninit<f32>> = vec![MaybeUninit::uninit(); 19 * 3];
            write_gemma4_f64_hwc(&f_r, &f_g, &f_b, &mut hwc);
            for i in 0..19 {
                // SAFETY: `write_gemma4_f64_hwc` initialized all `19 * 3` floats.
                let (gr, gg, gb) = unsafe {
                    (
                        hwc[i * 3].assume_init(),
                        hwc[i * 3 + 1].assume_init(),
                        hwc[i * 3 + 2].assume_init(),
                    )
                };
                assert_eq!(gr.to_bits(), ((f_r[i] / 255.0) as f32).to_bits());
                assert_eq!(gg.to_bits(), ((f_g[i] / 255.0) as f32).to_bits());
                assert_eq!(gb.to_bits(), ((f_b[i] / 255.0) as f32).to_bits());
            }
            for &(mean, std, inv) in &[(0.5, 0.5, Some(2.0)), (0.485, 0.229, None)] {
                let mut sig_out: Vec<MaybeUninit<f32>> = vec![MaybeUninit::uninit(); 19];
                write_siglip_f64_row(&f_r, mean, std, inv, &mut sig_out);
                for (i, &v) in f_r.iter().enumerate() {
                    // SAFETY: `write_siglip_f64_row` initialized all 19 floats.
                    let got = unsafe { sig_out[i].assume_init() };
                    let want = if let Some(iv) = inv {
                        ((v / 255.0 - mean) * iv) as f32
                    } else {
                        ((v / 255.0 - mean) / std) as f32
                    };
                    assert_eq!(got.to_bits(), want.to_bits());
                }
            }

            // Vertical detail parity on the 4-row ring against pure-scalar oracle
            let ring_mask = 3usize;
            for weights in [
                &[1.0f64][..],
                &[-0.08, 0.58, 0.58, -0.08][..],
                &[0.2, 0.6, 0.2][..],
            ] {
                let mut ref_f64 = vec![0.0f64; dw];
                for (x, slot) in ref_f64.iter_mut().enumerate() {
                    let mut v = 0.0f64;
                    for (tap, &w) in weights.iter().enumerate() {
                        v += f64::from(d0[((1 + tap) & ring_mask) * dw + x]) * w;
                    }
                    *slot = v;
                }
                let mut got_f64 = vec![0.0f64; dw];
                assert!(try_vert_detail_plane_f64(
                    &d0,
                    ring_mask,
                    dw,
                    1,
                    weights,
                    &mut got_f64
                ));
                for i in 0..dw {
                    assert_eq!(got_f64[i].to_bits(), ref_f64[i].to_bits());
                }
                let ref_u8: Vec<u8> = ref_f64.iter().map(|&v| round_clamped_u8(v)).collect();
                let mut got_u8 = vec![0u8; dw];
                assert!(try_vert_detail_plane_u8(
                    &d0,
                    ring_mask,
                    dw,
                    1,
                    weights,
                    &mut got_u8
                ));
                assert_eq!(got_u8, ref_u8);
            }
        }
    }

    #[test]
    fn vision_band_pool_handles_panics_reentrancy_and_concurrency() {
        let out = std::sync::Mutex::new(vec![0usize; 32]);
        run_bands_parallel(32, 8, |i| {
            out.lock().unwrap()[i] = i * 3 + 1;
        });
        assert_eq!(
            *out.lock().unwrap(),
            (0..32).map(|i| i * 3 + 1).collect::<Vec<_>>()
        );

        // Deliberate panic propagates and leaves pool healthy
        let panicked = panic::catch_unwind(|| {
            run_bands_parallel(8, 8, |i| {
                if i == 5 {
                    panic!("deliberate vision pool panic");
                }
            });
        });
        assert!(panicked.is_err());

        // Concurrent multi-caller saturation
        thread::scope(|s| {
            for r in 0..6usize {
                s.spawn(move || {
                    for iter in 0..16usize {
                        let acc = AtomicUsize::new(0);
                        run_bands_parallel(12, 6, |i| {
                            acc.fetch_add(i + 1 + r + iter, Ordering::Relaxed);
                        });
                        let want: usize = (0..12).map(|i| i + 1 + r + iter).sum();
                        assert_eq!(acc.load(Ordering::Relaxed), want);
                    }
                });
            }
        });
    }

    /// Regression test for `#2437` review NOTE 2: `try_horiz_detail_4rows_direct_tap4`
    /// must stop at the FIRST tap whose 16-byte load would exceed `row_len`, even when
    /// a later tap has a smaller `base` (non-monotonic `base` after leading-zero trimming).
    #[test]
    fn direct_tap4_prefix_stops_at_first_ineligible_non_monotonic_tap() {
        if !has_avx2() {
            return;
        }
        let row_len = 24usize;
        let row0: Vec<u8> = (0..row_len).map(|i| (i * 7 + 1) as u8).collect();
        let row1: Vec<u8> = (0..row_len).map(|i| (i * 11 + 2) as u8).collect();
        let row2: Vec<u8> = (0..row_len).map(|i| (i * 13 + 3) as u8).collect();
        let row3: Vec<u8> = (0..row_len).map(|i| (i * 17 + 4) as u8).collect();
        let srcs = [&row0[..], &row1[..], &row2[..], &row3[..]];
        let ok_tap = super::super::DetailTap4 {
            base: 3,
            w: [0.25, 0.25, 0.25, 0.25],
        };
        let oob_tap = super::super::DetailTap4 {
            base: 12, // 12 + 16 = 28 > row_len (24)
            w: [0.25, 0.25, 0.25, 0.25],
        };

        // Case A: 8 eligible taps, then an OOB tap at index 8, then an eligible tap at index 9.
        // Must process only the safe prefix `0..8` (returning `Some(tap_lo + 8)`).
        let mut taps_a = vec![ok_tap; 10];
        taps_a[8] = oob_tap;
        let dw = 12usize;
        let tap_lo = 1usize;
        let mut d0 = vec![0xee; 4 * dw];
        let mut d1 = vec![0xee; 4 * dw];
        let mut d2 = vec![0xee; 4 * dw];
        let got_a = try_horiz_detail_4rows_direct_tap4(
            srcs, &taps_a, tap_lo, &mut d0, &mut d1, &mut d2, dw,
        );
        assert_eq!(got_a, Some(tap_lo + 8));
        // Taps 8 and 9 must remain untouched (sentinel 0xee) for all 4 rows.
        for row in 0..4 {
            assert_eq!(d0[row * dw + tap_lo + 8], 0xee);
            assert_eq!(d0[row * dw + tap_lo + 9], 0xee);
        }

        // Case B: ineligible tap at index 3 (< 8), followed by eligible taps 4..11.
        // Prefix length is 3 (< 8), so must decline SIMD and return `None`.
        let mut taps_b = vec![ok_tap; 12];
        taps_b[3] = oob_tap;
        let mut e0 = vec![0xdd; 4 * dw];
        let mut e1 = vec![0xdd; 4 * dw];
        let mut e2 = vec![0xdd; 4 * dw];
        let got_b =
            try_horiz_detail_4rows_direct_tap4(srcs, &taps_b, 0, &mut e0, &mut e1, &mut e2, dw);
        assert_eq!(got_b, None);
        assert!(e0.iter().all(|&b| b == 0xdd));
    }

    #[test]
    #[ignore = "CPU release A/B benchmark for vision preprocessing across 720p..4K"]
    fn bench_vision_hot_paths() {
        use std::hint::black_box;
        use std::time::Instant;

        let settings = crate::contract::DeepseekRowMajorImage {
            min_pixels: 3136,
            max_tokens: 1024,
            max_width_height_ratio: Some(12),
        };
        let tokens = RowMajorTokens {
            start_token: 129280,
            end_token: 129281,
            interior_token: 129282,
        };
        let gemma = Gemma4::default();
        let siglip = Siglip {
            side: 896,
            patch: 14,
            patches_per_feature: 16,
            mean: 0.5,
            std: 0.5,
        };

        for &(label, w, h, iters) in &[
            ("720p  1280x720 ", 1280usize, 720usize, 24usize),
            ("1080p 1920x1080", 1920, 1080, 20),
            ("2K    2560x1440", 2560, 1440, 16),
            ("4K    3840x2160", 3840, 2160, 12),
        ] {
            let img: Vec<u8> = (0..w * h * 3)
                .map(|i| ((i.wrapping_mul(2_654_435_761) >> 24) ^ (i >> 3)) as u8)
                .collect();
            let g = row_major_geometry(&settings, w, h).unwrap();
            let mut sink = 0.0f32;

            let _ = preprocess_row_major(&img, w, h, &settings, tokens).unwrap();
            let t0 = Instant::now();
            for _ in 0..iters {
                let out = preprocess_row_major(black_box(&img), w, h, &settings, tokens).unwrap();
                sink += out.pixel_values[0];
            }
            let dsv_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;

            let _ = preprocess(&img, w, h, 65_536, 1_048_576).unwrap();
            let t1 = Instant::now();
            for _ in 0..iters {
                let out = preprocess(black_box(&img), w, h, 65_536, 1_048_576).unwrap();
                sink += out.pixel_values[0];
            }
            let qwen_ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;

            let _ = preprocess_gemma4(&img, w, h, gemma, 4104).unwrap();
            let t2 = Instant::now();
            for _ in 0..iters {
                let out = preprocess_gemma4(black_box(&img), w, h, gemma, 4104).unwrap();
                sink += out.pixel_values[0];
            }
            let gemma_ms = t2.elapsed().as_secs_f64() * 1e3 / iters as f64;

            let _ = preprocess_siglip(&img, w, h, siglip).unwrap();
            let t3 = Instant::now();
            for _ in 0..iters {
                let out = preprocess_siglip(black_box(&img), w, h, siglip).unwrap();
                sink += out.pixel_values[0];
            }
            let sig_ms = t3.elapsed().as_secs_f64() * 1e3 / iters as f64;

            println!(
                "VISION_BENCH {label} DSV41({}x{}): {dsv_ms:6.2} ms | Qwen: {qwen_ms:6.2} ms | Gemma4: {gemma_ms:6.2} ms | SigLIP: {sig_ms:6.2} ms [sink={sink:.2}]",
                g.width, g.height
            );
        }
    }
}
