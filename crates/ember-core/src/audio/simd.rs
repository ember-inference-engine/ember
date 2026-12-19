//! Zen-3-safe runtime-dispatched AVX2 acceleration and persistent zero-spawn
//! band pool for Gemma 4 host log-mel audio preprocessing (`audio`).
//!
//! All SIMD paths are strictly AVX2 / SSE (never AVX-512, never FMA),
//! runtime-gated via [`has_avx2`], and bit-identical (`0.0 ULP`) to the
//! portable scalar routines:
//! 1. **L1D-tiled 4-frame AVX2 512-pt real-input FFT (`magnitudes_x4_avx2`):**
//!    uses the bit-reversal involution (`order[order[k]] == k`) to fuse
//!    windowing + zero-padding elimination directly into 8 × 64-bin (`4 KiB`)
//!    L1D-resident Stages 1–6 sub-trees, recursive-order Stages 7–8 (`<= 16 KiB`
//!    working set), and fused half-spectrum Stage 9 (`vsqrtpd` + `vcvtpd2ps` +
//!    `vcvtps2pd`), executing the exact same non-FMA IEEE-754 operations in the
//!    exact same order as `fft_forward`.
//! 2. **4-band AVX2 mel dot product + zero-gather Cody-Waite Ziv-exact
//!    `ln_f64_to_f32_x4_avx2` + 4×4 SSE transpose stores:**
//!    accumulates 4 frames per mel band in exact ascending bin order, reduces
//!    `x = 2^e * m` with `m ∈ [√½, √2)`, evaluates a degree-15 Estrin odd
//!    polynomial in `s = (m - 1) / (m + 1)` with Cody-Waite `LN2_HI + LN2_LO`,
//!    verifies exact `f32` rounding via `(y - eps) as f32 == (y + eps) as f32`
//!    (falling back to scalar `f64::ln` on `<0.01%` boundary/non-normal lanes),
//!    and writes contiguous 4×`f32` rows directly into `MaybeUninit<f32>`.
//! 3. **Single-pass zero-allocation AVX2 PCM16 `AudioActivity::measure`**,
//!    using exact integer `vpmaddwd` + `vpminsw` + `vpmaxsw` + `u128` variance
//!    finalization (eliminating temporary `Vec<f32>` allocations on WAV uploads),
//!    stack-windowed 16-sample/iter `decode_pcm16_slice`, fused 2-accumulator
//!    `f32` finiteness + sum, and 2-accumulator AVX2 AC RMS/peak stats.
//! 4. **Persistent lock-free idle-bitmask band pool** sized via Linux
//!    cgroup-v2-aware [`audio_host_parallelism`], eliminating per-clip
//!    `std::thread::scope` OS thread spawns while burning 0% CPU when idle.

use std::mem::MaybeUninit;
use std::panic::{self, AssertUnwindSafe};
use std::ptr;
use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::thread::{self, Thread};

use super::{AudioActivity, FFT, FRAME_LENGTH, FREQ_BINS, HOP, MEL_BINS, MEL_FLOOR};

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
pub(super) fn audio_host_parallelism() -> usize {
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

/// 32-byte-aligned 4-lane `f64` scratch buffer for aligned AVX2 FFT & mel loads/stores.
#[repr(C, align(32))]
pub(super) struct AlignedFftBuf<const N: usize>(pub [[f64; 4]; N]);

impl<const N: usize> AlignedFftBuf<N> {
    #[inline]
    pub(super) fn zeroed() -> Self {
        Self([[0.0; 4]; N])
    }
}

// ============================================================================
// Persistent lock-free idle-bitmask band pool (zero idle CPU, zero spawn churn)
// ============================================================================

const MAX_AUDIO_WORKERS: usize = 16;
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

// SAFETY: Shared only across pool workers synchronized via `AudioWorkerSlot::task`
// and pinned on the caller's stack by `WaitGuard` until `remaining == 0`.
unsafe impl Sync for BandCtx {}

struct BandTask {
    ctx: *const BandCtx,
}

#[repr(C, align(64))]
struct AudioWorkerSlot {
    task: AtomicPtr<BandTask>,
    thread: OnceLock<Thread>,
}

struct AudioPool {
    idle_mask: AtomicU64,
    workers: Box<[AudioWorkerSlot]>,
}

impl AudioPool {
    fn global() -> &'static Self {
        static POOL: OnceLock<AudioPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let count = audio_host_parallelism().clamp(1, MAX_AUDIO_WORKERS);
            let workers: Vec<AudioWorkerSlot> = (0..count)
                .map(|_| AudioWorkerSlot {
                    task: AtomicPtr::new(ptr::null_mut()),
                    thread: OnceLock::new(),
                })
                .collect();
            let idle_mask = if count == 64 {
                u64::MAX
            } else {
                (1u64 << count) - 1
            };
            AudioPool {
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
            .name(format!("ember-aud-{idx}"))
            .spawn(move || audio_worker_loop(self, idx, bit))
            .ok()?;
        let t = handle.thread().clone();
        Some(slot.thread.get_or_init(|| t))
    }
}

fn audio_worker_loop(pool: &'static AudioPool, idx: usize, bit: u64) {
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

type PanicPayload = Box<dyn std::any::Any + Send>;

struct BandEnv<'a, F> {
    f: &'a F,
    first_panic: &'a Mutex<Option<PanicPayload>>,
}

/// # Safety
/// `env_ptr` must point to a live `BandEnv<F>`.
unsafe fn band_trampoline<F: Fn(usize) + Sync>(env_ptr: *const (), idx: usize) {
    // SAFETY: Caller guarantees `env_ptr` points to a live `BandEnv<F>`.
    let env = unsafe { &*(env_ptr as *const BandEnv<'_, F>) };
    if let Err(payload) = panic::catch_unwind(AssertUnwindSafe(|| (env.f)(idx))) {
        let mut slot = env
            .first_panic
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if slot.is_none() {
            *slot = Some(payload);
        }
    }
}

/// Execute `f(0), ..., f(count - 1)` across up to `(threads - 1)` claimed idle
/// persistent audio workers plus the calling thread. Degrades gracefully to
/// caller-thread execution under reentrancy or concurrent load saturation.
pub(super) fn run_audio_bands_parallel<F: Fn(usize) + Sync>(count: usize, threads: usize, f: F) {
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
    let pool = AudioPool::global();
    let (claimed_mask, claimed_count) = pool.claim_idle(want);
    if claimed_count == 0 {
        for i in 0..count {
            f(i);
        }
        return;
    }

    let first_panic: Mutex<Option<PanicPayload>> = Mutex::new(None);
    let env = BandEnv {
        f: &f,
        first_panic: &first_panic,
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
        // SAFETY: `env` is live on our stack and `band < count` is uniquely claimed.
        unsafe {
            band_trampoline::<F>(ctx.env, band);
        }
    }

    drop(guard);

    if let Some(payload) = first_panic
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
    {
        panic::resume_unwind(payload);
    }
}

/// `Send + Sync` raw base pointer wrapper for disjoint band writes into
/// pre-sized `Vec::spare_capacity_mut()` slices.
#[derive(Clone, Copy)]
pub(super) struct SyncMutPtr<T>(*mut T);

// SAFETY: Callers partition the backing buffer into strictly disjoint band
// ranges so no two threads ever alias the same element.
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

/// Zero-initialize an uninitialized `f32` slice, parallelizing across the
/// persistent band pool when large enough to amortize dispatch (`>= 32 KiB`).
pub(super) fn zero_uninit_f32(dst: &mut [MaybeUninit<f32>], max_threads: usize) {
    let len = dst.len();
    if len == 0 {
        return;
    }
    if len < 8_192 || max_threads <= 1 {
        // SAFETY: `dst` is valid for `len` writable `MaybeUninit<f32>` elements
        // and all-zero bytes represent valid `0.0f32`.
        unsafe {
            ptr::write_bytes(dst.as_mut_ptr(), 0, len);
        }
        return;
    }
    let threads = (len / 16_384).clamp(1, max_threads);
    if threads <= 1 {
        // SAFETY: `dst` is valid for `len` writable `MaybeUninit<f32>` elements.
        unsafe {
            ptr::write_bytes(dst.as_mut_ptr(), 0, len);
        }
        return;
    }
    let base = SyncMutPtr::new(dst.as_mut_ptr());
    let chunk = len.div_ceil(threads);
    run_audio_bands_parallel(threads, threads, move |band| {
        let start = band * chunk;
        if start >= len {
            return;
        }
        let n = (len - start).min(chunk);
        // SAFETY: `[start..start + n]` is strictly inside `dst` and disjoint across bands.
        let slice = unsafe { base.slice_mut(start, n) };
        // SAFETY: `slice` is valid for `n` writable `MaybeUninit<f32>` elements.
        unsafe {
            ptr::write_bytes(slice.as_mut_ptr(), 0, n);
        }
    });
}

// ============================================================================
// Portable scalar fallbacks (exact reference arithmetic)
// ============================================================================

#[inline]
fn all_finite_f32_scalar(samples: &[f32]) -> bool {
    samples.iter().all(|v| v.is_finite())
}

/// Exact 4-way unrolled sum matching [`AudioActivity::measure`] (`0.0 ULP`).
#[inline]
fn sum_4way_scalar(samples: &[f32]) -> f64 {
    let mut s = [0.0f64; 4];
    let chunks = samples.chunks_exact(4);
    let rem = chunks.remainder();
    for c in chunks {
        s[0] += f64::from(c[0]);
        s[1] += f64::from(c[1]);
        s[2] += f64::from(c[2]);
        s[3] += f64::from(c[3]);
    }
    let mut sum = (s[0] + s[1]) + (s[2] + s[3]);
    for &v in rem {
        sum += f64::from(v);
    }
    sum
}

/// Exact 4-way unrolled AC RMS + peak matching [`AudioActivity::measure`].
#[inline]
fn activity_from_sum_scalar(samples: &[f32], sum: f64) -> AudioActivity {
    if samples.is_empty() {
        return AudioActivity {
            dc_offset: 0.0,
            ac_rms: 0.0,
            ac_peak: 0.0,
        };
    }
    let mean = sum / samples.len() as f64;
    let mut sq = [0.0f64; 4];
    let mut pk = [0.0f64; 4];
    let chunks = samples.chunks_exact(4);
    let rem = chunks.remainder();
    for c in chunks {
        let a0 = f64::from(c[0]) - mean;
        let a1 = f64::from(c[1]) - mean;
        let a2 = f64::from(c[2]) - mean;
        let a3 = f64::from(c[3]) - mean;
        sq[0] += a0 * a0;
        sq[1] += a1 * a1;
        sq[2] += a2 * a2;
        sq[3] += a3 * a3;
        pk[0] = pk[0].max(a0.abs());
        pk[1] = pk[1].max(a1.abs());
        pk[2] = pk[2].max(a2.abs());
        pk[3] = pk[3].max(a3.abs());
    }
    let mut sum_sq = (sq[0] + sq[1]) + (sq[2] + sq[3]);
    let mut peak = pk[0].max(pk[1]).max(pk[2].max(pk[3]));
    for &v in rem {
        let ac = f64::from(v) - mean;
        sum_sq += ac * ac;
        peak = peak.max(ac.abs());
    }
    AudioActivity {
        dc_offset: mean as f32,
        ac_rms: (sum_sq / samples.len() as f64).sqrt() as f32,
        ac_peak: peak as f32,
    }
}

#[inline]
fn decode_pcm16_slice_scalar(pcm_le: &[u8], dst: &mut [MaybeUninit<f32>]) {
    const INV_I16_SCALE: f32 = 1.0 / 32768.0;
    let count = dst.len();
    debug_assert!(pcm_le.len() >= count * 2);
    for (slot, chunk) in dst.iter_mut().zip(pcm_le.chunks_exact(2)) {
        slot.write(f32::from(i16::from_le_bytes([chunk[0], chunk[1]])) * INV_I16_SCALE);
    }
}

#[inline]
fn activity_measure_pcm16_scalar(pcm_le: &[u8], count: usize) -> AudioActivity {
    if count == 0 {
        return AudioActivity {
            dc_offset: 0.0,
            ac_rms: 0.0,
            ac_peak: 0.0,
        };
    }
    debug_assert!(pcm_le.len() >= count * 2);
    let mut sum_i64 = 0i64;
    let mut sum_sq_u64 = 0u64;
    let mut min_s = i16::MAX;
    let mut max_s = i16::MIN;
    for chunk in pcm_le[..count * 2].chunks_exact(2) {
        let s = i16::from_le_bytes([chunk[0], chunk[1]]);
        min_s = min_s.min(s);
        max_s = max_s.max(s);
        let si = i64::from(s);
        sum_i64 += si;
        sum_sq_u64 += (si * si) as u64;
    }
    finalize_pcm16_activity(count, sum_i64, sum_sq_u64, min_s, max_s)
}

/// Convert exact integer moments `(count, sum(s), sum(s^2), min(s), max(s))`
/// over PCM16 samples into [`AudioActivity`] without catastrophic cancellation
/// (exact `u128` numerator `N * sum(s^2) - sum(s)^2`, exact `0.0` on silence/DC).
#[inline]
fn finalize_pcm16_activity(
    count: usize,
    sum_i64: i64,
    sum_sq_u64: u64,
    min_s: i16,
    max_s: i16,
) -> AudioActivity {
    const INV_I16_SCALE: f64 = 1.0 / 32768.0;
    let n = count as u128;
    let mean = (sum_i64 as f64 * INV_I16_SCALE) / count as f64;
    let s1_sq = i128::from(sum_i64).unsigned_abs().pow(2);
    let var_num = (n * u128::from(sum_sq_u64)).saturating_sub(s1_sq);
    let ac_rms = if var_num == 0 {
        0.0f32
    } else {
        let nf = count as f64;
        (((var_num as f64) / (nf * nf)).sqrt() * INV_I16_SCALE) as f32
    };
    let p_min = (f64::from(min_s) * INV_I16_SCALE - mean).abs();
    let p_max = (f64::from(max_s) * INV_I16_SCALE - mean).abs();
    AudioActivity {
        dc_offset: mean as f32,
        ac_rms,
        ac_peak: p_min.max(p_max) as f32,
    }
}

// ============================================================================
// Runtime-dispatched public(super) entry points
// ============================================================================

/// Returns `true` iff every element in `samples` is finite (`!is_nan && !is_infinite`).
#[inline]
pub(super) fn all_finite_f32(samples: &[f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && samples.len() >= 16 {
        // SAFETY: `has_avx2()` checked above.
        return unsafe { x86::all_finite_f32_avx2(samples) };
    }
    all_finite_f32_scalar(samples)
}

/// Single-pass finiteness check + exact 4-lane `f64` sum matching
/// [`AudioActivity::measure`]. Returns `None` if any sample is non-finite.
#[inline]
pub(super) fn check_finite_and_sum_f32(samples: &[f32]) -> Option<f64> {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && samples.len() >= 16 {
        // SAFETY: `has_avx2()` checked above.
        return unsafe { x86::check_finite_and_sum_f32_avx2(samples) };
    }
    if !all_finite_f32_scalar(samples) {
        return None;
    }
    Some(sum_4way_scalar(samples))
}

/// Decode `dst.len()` little-endian PCM16 samples directly into `dst` (scaled
/// by `1 / 32768`) without heap allocation.
#[inline]
pub(super) fn decode_pcm16_slice(pcm_le: &[u8], dst: &mut [MaybeUninit<f32>]) {
    assert!(pcm_le.len() >= dst.len() * 2);
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && dst.len() >= 16 {
        // SAFETY: `has_avx2()` checked above and `pcm_le.len() >= dst.len() * 2`.
        unsafe {
            x86::decode_pcm16_slice_avx2(pcm_le, dst);
        }
        return;
    }
    decode_pcm16_slice_scalar(pcm_le, dst);
}

/// Compute [`AudioActivity`] directly from little-endian PCM16 bytes without
/// allocating a temporary `Vec<f32>` (exact `u128` variance: `0.0` on silence/DC,
/// bit-identical between AVX2 and scalar integer paths, within `1e-7` of 2-pass `f64`).
#[inline]
pub(super) fn activity_measure_pcm16(pcm_le: &[u8], count: usize) -> AudioActivity {
    assert!(pcm_le.len() >= count * 2);
    if count == 0 {
        return AudioActivity {
            dc_offset: 0.0,
            ac_rms: 0.0,
            ac_peak: 0.0,
        };
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && count >= 16 {
        // SAFETY: `has_avx2()` checked above and `pcm_le.len() >= count * 2`.
        return unsafe { x86::activity_measure_pcm16_avx2(pcm_le, count) };
    }
    activity_measure_pcm16_scalar(pcm_le, count)
}

/// Compute [`AudioActivity`] given a precomputed exact 4-lane `sum` over `samples`.
#[inline]
pub(super) fn activity_measure_from_sum(samples: &[f32], sum: f64) -> AudioActivity {
    if samples.is_empty() {
        return AudioActivity {
            dc_offset: 0.0,
            ac_rms: 0.0,
            ac_peak: 0.0,
        };
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && samples.len() >= 16 {
        // SAFETY: `has_avx2()` checked above.
        return unsafe { x86::activity_from_sum_avx2(samples, sum) };
    }
    activity_from_sum_scalar(samples, sum)
}

/// Compute [`AudioActivity`] directly from `samples` (within `1e-7` of the
/// 4-way unrolled scalar implementation, NaN-safe on `NaN` / `±inf`).
#[inline]
pub(super) fn activity_measure(samples: &[f32]) -> AudioActivity {
    if samples.is_empty() {
        return AudioActivity {
            dc_offset: 0.0,
            ac_rms: 0.0,
            ac_peak: 0.0,
        };
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && samples.len() >= 16 {
        // SAFETY: `has_avx2()` checked above.
        return unsafe {
            let sum = x86::sum_4way_avx2(samples);
            x86::activity_from_sum_avx2(samples, sum)
        };
    }
    let sum = sum_4way_scalar(samples);
    activity_from_sum_scalar(samples, sum)
}

/// Try to run the L1D-tiled AVX2 4-frame 512-point real-input FFT (`0.0 ULP`
/// bit-exact to `fft_forward`). Returns `false` if AVX2 is unavailable.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn try_magnitudes_x4(
    wave: &[f32],
    frame0: usize,
    window: &[f64; FRAME_LENGTH],
    stage_wr: &[f64; FFT - 1],
    stage_wi: &[f64; FFT - 1],
    re: &mut AlignedFftBuf<FFT>,
    im: &mut AlignedFftBuf<FFT>,
    mag: &mut AlignedFftBuf<FREQ_BINS>,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: `has_avx2()` checked above; caller guarantees interior frame bounds.
        unsafe {
            x86::magnitudes_x4_avx2(wave, frame0, window, stage_wr, stage_wi, re, im, mag);
        }
        return true;
    }
    let _ = (wave, frame0, window, stage_wr, stage_wi, re, im, mag);
    false
}

/// Apply all 128 HTK mel bands + `ln(energy + MEL_FLOOR) as f32` for 4 frames,
/// writing 4 contiguous rows (`4 * MEL_BINS`) directly into `out4`.
#[inline]
pub(super) fn apply_mel_bands_x4_uninit(
    mag4: &AlignedFftBuf<FREQ_BINS>,
    band_gains: &[f64],
    band_meta: &[(u16, u16, u16); MEL_BINS],
    out4: &mut [MaybeUninit<f32>],
) {
    assert_eq!(out4.len(), 4 * MEL_BINS);
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: `has_avx2()` checked above and `out4.len() == 4 * MEL_BINS`.
        unsafe {
            x86::apply_mel_bands_x4_uninit_avx2(mag4, band_gains, band_meta, out4);
        }
        return;
    }
    let (row0, rem) = out4.split_at_mut(MEL_BINS);
    let (row1, rem) = rem.split_at_mut(MEL_BINS);
    let (row2, row3) = rem.split_at_mut(MEL_BINS);
    for (b, &(g_start, first_bin, len)) in band_meta.iter().enumerate() {
        let gains = &band_gains[g_start as usize..(g_start + len) as usize];
        let mags = &mag4.0[first_bin as usize..(first_bin + len) as usize];
        let mut energy = [0.0f64; 4];
        for (m, &gv) in mags.iter().zip(gains) {
            for lane in 0..4 {
                energy[lane] += m[lane] * gv;
            }
        }
        row0[b].write((energy[0] + MEL_FLOOR).ln() as f32);
        row1[b].write((energy[1] + MEL_FLOOR).ln() as f32);
        row2[b].write((energy[2] + MEL_FLOOR).ln() as f32);
        row3[b].write((energy[3] + MEL_FLOOR).ln() as f32);
    }
}

// ============================================================================
// x86_64 Zen-3-safe AVX2 kernels (strictly non-FMA, zero AVX-512)
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;
    use std::mem::MaybeUninit;

    use super::{
        AlignedFftBuf, AudioActivity, FFT, FRAME_LENGTH, FREQ_BINS, HOP, MEL_BINS, MEL_FLOOR,
    };

    /// 7-bit bit-reversal table (`0..128`): for every 4-bin block `b ∈ 0..128`
    /// of the 512-point FFT, `order[4 * b + 0] = REV7[b]`,
    /// `order[4 * b + 1] = REV7[b] + 256` (`< 320` iff `b` is even),
    /// `order[4 * b + 2] = REV7[b] + 128`, and
    /// `order[4 * b + 3] = REV7[b] + 384` (always `>= 320`, exact zero pad).
    const REV7: [u16; 128] = {
        let mut t = [0u16; 128];
        let mut i = 0usize;
        while i < 128 {
            let mut x = i;
            let mut r = 0usize;
            let mut bit = 0;
            while bit < 7 {
                r = (r << 1) | (x & 1);
                x >>= 1;
                bit += 1;
            }
            t[i] = r as u16;
            i += 1;
        }
        t
    };

    /// 32-float/iter AVX2 finiteness check (`(bits & 0x7f80_0000) == 0x7f80_0000`).
    ///
    /// # Safety
    /// Caller must verify AVX2 support at runtime.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn all_finite_f32_avx2(samples: &[f32]) -> bool {
        let len = samples.len();
        let ptr = samples.as_ptr();
        let exp_mask = _mm256_set1_epi32(0x7f80_0000u32 as i32);
        let mut bad0 = _mm256_setzero_si256();
        let mut bad1 = _mm256_setzero_si256();
        let mut i = 0usize;
        while i + 32 <= len {
            // SAFETY: `i + 32 <= len`, so all four 8-float unaligned loads are in-bounds.
            unsafe {
                let v0 = _mm256_loadu_si256(ptr.add(i).cast());
                let v1 = _mm256_loadu_si256(ptr.add(i + 8).cast());
                let v2 = _mm256_loadu_si256(ptr.add(i + 16).cast());
                let v3 = _mm256_loadu_si256(ptr.add(i + 24).cast());
                let c0 = _mm256_cmpeq_epi32(_mm256_and_si256(v0, exp_mask), exp_mask);
                let c1 = _mm256_cmpeq_epi32(_mm256_and_si256(v1, exp_mask), exp_mask);
                let c2 = _mm256_cmpeq_epi32(_mm256_and_si256(v2, exp_mask), exp_mask);
                let c3 = _mm256_cmpeq_epi32(_mm256_and_si256(v3, exp_mask), exp_mask);
                bad0 = _mm256_or_si256(bad0, _mm256_or_si256(c0, c1));
                bad1 = _mm256_or_si256(bad1, _mm256_or_si256(c2, c3));
            }
            i += 32;
        }
        let mut bad = _mm256_or_si256(bad0, bad1);
        while i + 8 <= len {
            // SAFETY: `i + 8 <= len`.
            unsafe {
                let v = _mm256_loadu_si256(ptr.add(i).cast());
                let c = _mm256_cmpeq_epi32(_mm256_and_si256(v, exp_mask), exp_mask);
                bad = _mm256_or_si256(bad, c);
            }
            i += 8;
        }
        if _mm256_testz_si256(bad, bad) == 0 {
            return false;
        }
        while i < len {
            if !samples[i].is_finite() {
                return false;
            }
            i += 1;
        }
        true
    }

    /// 8-lane `f64` sum (two independent `__m256d` accumulators to halve
    /// `vaddpd` latency).
    ///
    /// # Safety
    /// Caller must verify AVX2 support at runtime.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn sum_4way_avx2(samples: &[f32]) -> f64 {
        let len = samples.len();
        let ptr = samples.as_ptr();
        let mut acc0 = _mm256_setzero_pd();
        let mut acc1 = _mm256_setzero_pd();
        let mut i = 0usize;
        while i + 16 <= len {
            // SAFETY: `i + 16 <= len`.
            unsafe {
                let v0 = _mm256_loadu_ps(ptr.add(i));
                let v1 = _mm256_loadu_ps(ptr.add(i + 8));
                acc0 = _mm256_add_pd(acc0, _mm256_cvtps_pd(_mm256_castps256_ps128(v0)));
                acc1 = _mm256_add_pd(acc1, _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v0)));
                acc0 = _mm256_add_pd(acc0, _mm256_cvtps_pd(_mm256_castps256_ps128(v1)));
                acc1 = _mm256_add_pd(acc1, _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v1)));
            }
            i += 16;
        }
        let mut acc = _mm256_add_pd(acc0, acc1);
        while i + 8 <= len {
            // SAFETY: `i + 8 <= len`.
            unsafe {
                let v = _mm256_loadu_ps(ptr.add(i));
                acc = _mm256_add_pd(acc, _mm256_cvtps_pd(_mm256_castps256_ps128(v)));
                acc = _mm256_add_pd(acc, _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v)));
            }
            i += 8;
        }
        if i + 4 <= len {
            // SAFETY: `i + 4 <= len`.
            unsafe {
                let lo = _mm256_cvtps_pd(_mm_loadu_ps(ptr.add(i)));
                acc = _mm256_add_pd(acc, lo);
            }
            i += 4;
        }
        let mut s = [0.0f64; 4];
        // SAFETY: `s` has room for 4 `f64` lanes.
        unsafe {
            _mm256_storeu_pd(s.as_mut_ptr(), acc);
        }
        let mut sum = (s[0] + s[1]) + (s[2] + s[3]);
        while i < len {
            sum += f64::from(samples[i]);
            i += 1;
        }
        sum
    }

    /// Fused single-pass AVX2 finiteness check + 8-lane `f64` sum (two
    /// independent `__m256d` accumulators to halve the `vaddpd` latency chain).
    ///
    /// # Safety
    /// Caller must verify AVX2 support at runtime.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn check_finite_and_sum_f32_avx2(samples: &[f32]) -> Option<f64> {
        let len = samples.len();
        let ptr = samples.as_ptr();
        let exp_mask = _mm256_set1_epi32(0x7f80_0000u32 as i32);
        let mut bad0 = _mm256_setzero_si256();
        let mut bad1 = _mm256_setzero_si256();
        let mut acc0 = _mm256_setzero_pd();
        let mut acc1 = _mm256_setzero_pd();
        let mut i = 0usize;
        while i + 16 <= len {
            // SAFETY: `i + 16 <= len`.
            unsafe {
                let v0 = _mm256_loadu_ps(ptr.add(i));
                let v1 = _mm256_loadu_ps(ptr.add(i + 8));
                let c0 = _mm256_cmpeq_epi32(
                    _mm256_and_si256(_mm256_castps_si256(v0), exp_mask),
                    exp_mask,
                );
                let c1 = _mm256_cmpeq_epi32(
                    _mm256_and_si256(_mm256_castps_si256(v1), exp_mask),
                    exp_mask,
                );
                bad0 = _mm256_or_si256(bad0, c0);
                bad1 = _mm256_or_si256(bad1, c1);
                acc0 = _mm256_add_pd(acc0, _mm256_cvtps_pd(_mm256_castps256_ps128(v0)));
                acc1 = _mm256_add_pd(acc1, _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v0)));
                acc0 = _mm256_add_pd(acc0, _mm256_cvtps_pd(_mm256_castps256_ps128(v1)));
                acc1 = _mm256_add_pd(acc1, _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v1)));
            }
            i += 16;
        }
        let mut bad = _mm256_or_si256(bad0, bad1);
        let mut acc = _mm256_add_pd(acc0, acc1);
        while i + 8 <= len {
            // SAFETY: `i + 8 <= len`.
            unsafe {
                let v = _mm256_loadu_ps(ptr.add(i));
                let vi = _mm256_castps_si256(v);
                let c = _mm256_cmpeq_epi32(_mm256_and_si256(vi, exp_mask), exp_mask);
                bad = _mm256_or_si256(bad, c);
                acc = _mm256_add_pd(acc, _mm256_cvtps_pd(_mm256_castps256_ps128(v)));
                acc = _mm256_add_pd(acc, _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v)));
            }
            i += 8;
        }
        if _mm256_testz_si256(bad, bad) == 0 {
            return None;
        }
        if i + 4 <= len {
            // SAFETY: `i + 4 <= len`.
            unsafe {
                let v = _mm_loadu_ps(ptr.add(i));
                let vi = _mm_castps_si128(v);
                let exp128 = _mm256_castsi256_si128(exp_mask);
                let c = _mm_cmpeq_epi32(_mm_and_si128(vi, exp128), exp128);
                if _mm_testz_si128(c, c) == 0 {
                    return None;
                }
                acc = _mm256_add_pd(acc, _mm256_cvtps_pd(v));
            }
            i += 4;
        }
        let mut s = [0.0f64; 4];
        // SAFETY: `s` has room for 4 `f64` lanes.
        unsafe {
            _mm256_storeu_pd(s.as_mut_ptr(), acc);
        }
        let mut sum = (s[0] + s[1]) + (s[2] + s[3]);
        while i < len {
            let v = samples[i];
            if !v.is_finite() {
                return None;
            }
            sum += f64::from(v);
            i += 1;
        }
        Some(sum)
    }

    /// 16-sample/iter AVX2 PCM16 LE decode directly into `dst` (scaled by `1 / 32768`).
    ///
    /// # Safety
    /// Caller must verify AVX2 support at runtime and `pcm_le.len() >= dst.len() * 2`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn decode_pcm16_slice_avx2(pcm_le: &[u8], dst: &mut [MaybeUninit<f32>]) {
        const INV_I16_SCALE: f32 = 1.0 / 32768.0;
        let count = dst.len();
        let src_ptr = pcm_le.as_ptr();
        let dst_ptr = dst.as_mut_ptr().cast::<f32>();
        let scale = _mm256_set1_ps(INV_I16_SCALE);
        let mut i = 0usize;
        while i + 16 <= count {
            // SAFETY: `i + 16 <= count`, so `32` bytes at `src_ptr + 2*i` and
            // `16` `f32`s at `dst_ptr + i` are in-bounds.
            unsafe {
                let raw0 = _mm_loadu_si128(src_ptr.add(i * 2).cast());
                let raw1 = _mm_loadu_si128(src_ptr.add((i + 8) * 2).cast());
                let f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(raw0)), scale);
                let f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(raw1)), scale);
                _mm256_storeu_ps(dst_ptr.add(i), f0);
                _mm256_storeu_ps(dst_ptr.add(i + 8), f1);
            }
            i += 16;
        }
        while i + 8 <= count {
            // SAFETY: `i + 8 <= count`.
            unsafe {
                let raw0 = _mm_loadu_si128(src_ptr.add(i * 2).cast());
                let f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(raw0)), scale);
                _mm256_storeu_ps(dst_ptr.add(i), f0);
            }
            i += 8;
        }
        while i < count {
            let b = &pcm_le[i * 2..i * 2 + 2];
            dst[i].write(f32::from(i16::from_le_bytes([b[0], b[1]])) * INV_I16_SCALE);
            i += 1;
        }
    }

    /// Single-pass zero-allocation exact integer AVX2 `AudioActivity::measure`
    /// directly over little-endian PCM16 bytes (`vpmaddwd` + `vpminsw` + `vpmaxsw`),
    /// computing exact `(sum(s), sum(s^2), min(s), max(s))` in one read pass with
    /// zero float conversions in the loop and exact `u128` variance finalization.
    ///
    /// # Safety
    /// Caller must verify AVX2 support at runtime and `pcm_le.len() >= count * 2`
    /// with `count > 0`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn activity_measure_pcm16_avx2(pcm_le: &[u8], count: usize) -> AudioActivity {
        let src_ptr = pcm_le.as_ptr();
        let ones = _mm256_set1_epi16(1);
        let zero = _mm256_setzero_si256();
        let mut vmin = _mm256_set1_epi16(i16::MAX);
        let mut vmax = _mm256_set1_epi16(i16::MIN);
        let mut sum_i64_v = _mm256_setzero_si256();
        let mut sq_u64_lo = _mm256_setzero_si256();
        let mut sq_u64_hi = _mm256_setzero_si256();

        // Each `vpmaddwd(v, ones)` lane sums two `i16`s (`∈ [-65536, 65534]`),
        // so accumulating up to `16_384` iterations (`16_384 * 65_536 = 2^30 < i32::MAX`)
        // in `i32` before widening to `i64` cannot overflow.
        let mut i = 0usize;
        while i + 16 <= count {
            let block_end = (i + 16 * 16_384).min(count & !15);
            let mut s1_i32 = _mm256_setzero_si256();
            while i < block_end {
                // SAFETY: `i + 16 <= count` and `pcm_le.len() >= count * 2`.
                unsafe {
                    let v = _mm256_loadu_si256(src_ptr.add(i * 2).cast());
                    vmin = _mm256_min_epi16(vmin, v);
                    vmax = _mm256_max_epi16(vmax, v);
                    s1_i32 = _mm256_add_epi32(s1_i32, _mm256_madd_epi16(v, ones));
                    // Every lane of `vpmaddwd(v, v)` is `s0^2 + s1^2 ∈ [0, 2^31]`, exact as `u32`.
                    let sq_u32 = _mm256_madd_epi16(v, v);
                    sq_u64_lo = _mm256_add_epi64(sq_u64_lo, _mm256_unpacklo_epi32(sq_u32, zero));
                    sq_u64_hi = _mm256_add_epi64(sq_u64_hi, _mm256_unpackhi_epi32(sq_u32, zero));
                }
                i += 16;
            }
            // Widen 8 signed `i32` lanes in `s1_i32` into 4 `i64` lanes.
            let lo_i64 = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(s1_i32));
            let hi_i64 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(s1_i32));
            sum_i64_v = _mm256_add_epi64(sum_i64_v, _mm256_add_epi64(lo_i64, hi_i64));
        }

        let mut s1_lanes = [0i64; 4];
        let mut sq_lanes = [0u64; 4];
        let mut min_lanes = [0i16; 16];
        let mut max_lanes = [0i16; 16];
        // SAFETY: Output arrays match exact 256-bit vector widths.
        unsafe {
            _mm256_storeu_si256(s1_lanes.as_mut_ptr().cast(), sum_i64_v);
            _mm256_storeu_si256(
                sq_lanes.as_mut_ptr().cast(),
                _mm256_add_epi64(sq_u64_lo, sq_u64_hi),
            );
            _mm256_storeu_si256(min_lanes.as_mut_ptr().cast(), vmin);
            _mm256_storeu_si256(max_lanes.as_mut_ptr().cast(), vmax);
        }
        let mut sum_i64: i64 = s1_lanes.iter().sum();
        let mut sum_sq_u64: u64 = sq_lanes.iter().sum();
        let mut min_s = min_lanes.into_iter().min().unwrap_or(i16::MAX);
        let mut max_s = max_lanes.into_iter().max().unwrap_or(i16::MIN);
        while i < count {
            let b = &pcm_le[i * 2..i * 2 + 2];
            let s = i16::from_le_bytes([b[0], b[1]]);
            min_s = min_s.min(s);
            max_s = max_s.max(s);
            let si = i64::from(s);
            sum_i64 += si;
            sum_sq_u64 += (si * si) as u64;
            i += 1;
        }
        super::finalize_pcm16_activity(count, sum_i64, sum_sq_u64, min_s, max_s)
    }

    /// 8-lane `__m256d` AC RMS + peak (two independent accumulators to halve
    /// the `vaddpd`/`vmaxpd` latency chain, NaN-safe via `_mm256_max_pd(abs_a, pk)`).
    ///
    /// # Safety
    /// Caller must verify AVX2 support at runtime and `!samples.is_empty()`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn activity_from_sum_avx2(samples: &[f32], sum: f64) -> AudioActivity {
        let len = samples.len();
        let ptr = samples.as_ptr();
        let mean = sum / len as f64;
        let mean_v = _mm256_set1_pd(mean);
        let sign_bit = _mm256_set1_pd(-0.0);
        let mut sq0 = _mm256_setzero_pd();
        let mut sq1 = _mm256_setzero_pd();
        let mut pk0 = _mm256_setzero_pd();
        let mut pk1 = _mm256_setzero_pd();
        let mut i = 0usize;
        while i + 16 <= len {
            // SAFETY: `i + 16 <= len`.
            unsafe {
                let v0 = _mm256_loadu_ps(ptr.add(i));
                let v1 = _mm256_loadu_ps(ptr.add(i + 8));
                let a0 = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(v0)), mean_v);
                let a1 = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v0)), mean_v);
                let a2 = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(v1)), mean_v);
                let a3 = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v1)), mean_v);
                sq0 = _mm256_add_pd(sq0, _mm256_mul_pd(a0, a0));
                sq1 = _mm256_add_pd(sq1, _mm256_mul_pd(a1, a1));
                sq0 = _mm256_add_pd(sq0, _mm256_mul_pd(a2, a2));
                sq1 = _mm256_add_pd(sq1, _mm256_mul_pd(a3, a3));
                pk0 = _mm256_max_pd(_mm256_andnot_pd(sign_bit, a0), pk0);
                pk1 = _mm256_max_pd(_mm256_andnot_pd(sign_bit, a1), pk1);
                pk0 = _mm256_max_pd(_mm256_andnot_pd(sign_bit, a2), pk0);
                pk1 = _mm256_max_pd(_mm256_andnot_pd(sign_bit, a3), pk1);
            }
            i += 16;
        }
        let mut sq = _mm256_add_pd(sq0, sq1);
        let mut pk = _mm256_max_pd(pk0, pk1);
        while i + 8 <= len {
            // SAFETY: `i + 8 <= len`.
            unsafe {
                let v = _mm256_loadu_ps(ptr.add(i));
                let a_lo = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(v)), mean_v);
                let a_hi = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v)), mean_v);
                sq = _mm256_add_pd(sq, _mm256_mul_pd(a_lo, a_lo));
                sq = _mm256_add_pd(sq, _mm256_mul_pd(a_hi, a_hi));
                pk = _mm256_max_pd(_mm256_andnot_pd(sign_bit, a_lo), pk);
                pk = _mm256_max_pd(_mm256_andnot_pd(sign_bit, a_hi), pk);
            }
            i += 8;
        }
        if i + 4 <= len {
            // SAFETY: `i + 4 <= len`.
            unsafe {
                let a = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(ptr.add(i))), mean_v);
                sq = _mm256_add_pd(sq, _mm256_mul_pd(a, a));
                pk = _mm256_max_pd(_mm256_andnot_pd(sign_bit, a), pk);
            }
            i += 4;
        }
        let mut sq_arr = [0.0f64; 4];
        let mut pk_arr = [0.0f64; 4];
        // SAFETY: `sq_arr` and `pk_arr` each hold 4 `f64` lanes.
        unsafe {
            _mm256_storeu_pd(sq_arr.as_mut_ptr(), sq);
            _mm256_storeu_pd(pk_arr.as_mut_ptr(), pk);
        }
        let mut sum_sq = (sq_arr[0] + sq_arr[1]) + (sq_arr[2] + sq_arr[3]);
        let mut peak = pk_arr[0].max(pk_arr[1]).max(pk_arr[2].max(pk_arr[3]));
        while i < len {
            let ac = f64::from(samples[i]) - mean;
            sum_sq += ac * ac;
            peak = peak.max(ac.abs());
            i += 1;
        }
        AudioActivity {
            dc_offset: mean as f32,
            ac_rms: (sum_sq / len as f64).sqrt() as f32,
            ac_peak: peak as f32,
        }
    }

    /// Load 4 consecutive frames' sample at offset `j`, multiply by `window[j]`,
    /// and quantize to `f32` then widen back to `f64` (`0.0 ULP` exact).
    ///
    /// # Safety
    /// Caller must verify AVX2 support, `j < FRAME_LENGTH`, and `wp` valid for
    /// `3 * HOP + FRAME_LENGTH` `f32` elements.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn load_quant_window_x4(
        wp: *const f32,
        window: &[f64; FRAME_LENGTH],
        j: usize,
    ) -> __m256d {
        // SAFETY: `j < FRAME_LENGTH` so `j + 3 * HOP < 3 * HOP + FRAME_LENGTH`.
        unsafe {
            let v_f32 = _mm_set_ps(
                *wp.add(j + 3 * HOP),
                *wp.add(j + 2 * HOP),
                *wp.add(j + HOP),
                *wp.add(j),
            );
            let prod = _mm256_mul_pd(
                _mm256_cvtps_pd(v_f32),
                _mm256_set1_pd(*window.get_unchecked(j)),
            );
            _mm256_cvtps_pd(_mm256_cvtpd_ps(prod))
        }
    }

    /// Execute one radix-2 butterfly stage on `2 * HALF`-element blocks inside
    /// `[base .. base + span)` with compile-time constant `HALF`.
    ///
    /// # Safety
    /// Caller must verify AVX2 support, `re_ptr`/`im_ptr` 32-byte aligned with
    /// at least `base + span` elements, `span` multiple of `2 * HALF`, and
    /// `tw_r`/`tw_i` valid for `HALF` elements.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn fft_stage_avx2<const HALF: usize>(
        re_ptr: *mut f64,
        im_ptr: *mut f64,
        base: usize,
        span: usize,
        tw_r: *const f64,
        tw_i: *const f64,
    ) {
        let len = HALF * 2;
        let mut blk = base;
        let end = base + span;
        while blk < end {
            let re_ev = re_ptr.add(blk * 4);
            let re_od = re_ptr.add((blk + HALF) * 4);
            let im_ev = im_ptr.add(blk * 4);
            let im_od = im_ptr.add((blk + HALF) * 4);
            let mut k = 0usize;
            while k < HALF {
                // SAFETY: `k < HALF`, all pointers are 32-byte aligned and in-bounds.
                unsafe {
                    let wr = _mm256_broadcast_sd(&*tw_r.add(k));
                    let wi = _mm256_broadcast_sd(&*tw_i.add(k));
                    let ur = _mm256_load_pd(re_ev.add(k * 4));
                    let ui = _mm256_load_pd(im_ev.add(k * 4));
                    let xr = _mm256_load_pd(re_od.add(k * 4));
                    let xi = _mm256_load_pd(im_od.add(k * 4));
                    let vr = _mm256_sub_pd(_mm256_mul_pd(xr, wr), _mm256_mul_pd(xi, wi));
                    let vi = _mm256_add_pd(_mm256_mul_pd(xr, wi), _mm256_mul_pd(xi, wr));
                    _mm256_store_pd(re_ev.add(k * 4), _mm256_add_pd(ur, vr));
                    _mm256_store_pd(im_ev.add(k * 4), _mm256_add_pd(ui, vi));
                    _mm256_store_pd(re_od.add(k * 4), _mm256_sub_pd(ur, vr));
                    _mm256_store_pd(im_od.add(k * 4), _mm256_sub_pd(ui, vi));
                }
                k += 1;
            }
            blk += len;
        }
    }

    /// Compute one 64-bin (`4 KiB` L1D-resident) tile of Window + Stages 1–6
    /// directly into `re[tile * 64 .. (tile + 1) * 64]` and `im[...]`.
    ///
    /// # Safety
    /// Caller must verify AVX2 support, `tile < 8`, `wp` valid for
    /// `3 * HOP + FRAME_LENGTH` elements, and `re_ptr`/`im_ptr` 32-byte aligned
    /// for `FFT` 4-lane entries.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn fft_tile64_stages1_to_6_avx2(
        tile: usize,
        wp: *const f32,
        window: &[f64; FRAME_LENGTH],
        stage_wr: &[f64; FFT - 1],
        stage_wi: &[f64; FFT - 1],
        re_ptr: *mut f64,
        im_ptr: *mut f64,
    ) {
        let zero = _mm256_setzero_pd();
        let neg_zero = _mm256_set1_pd(-0.0);
        let wr1 = _mm256_set1_pd(stage_wr[2]);
        let wi1 = _mm256_set1_pd(stage_wi[2]);
        let tile_base = tile * 64;
        let b_start = tile * 16;

        // Fused inverse-bit-reverse windowing + Stages 1 (len=2) & 2 (len=4).
        // Unroll by 2 blocks (`b_even`, `b_odd`): `b_even` has `j1 = j0 + 256 < 320`,
        // while `b_odd` always has `j1 >= 320` (exact `+0.0`). Both always have `j3 >= 384`.
        for q in 0..8usize {
            // Even block: `b_even = b_start + 2*q` (`a0, a1, a2` non-zero, `a3 == +0.0`).
            let b_even = b_start + 2 * q;
            let j0_e = REV7[b_even] as usize;
            let rb_e = re_ptr.add((b_even * 4) * 4);
            let ib_e = im_ptr.add((b_even * 4) * 4);
            // SAFETY: `j0_e < 64` for even `b`, so `j0_e + 256 < 320`; `rb_e`/`ib_e` 32B aligned.
            unsafe {
                let a0 = load_quant_window_x4(wp, window, j0_e);
                let a1 = load_quant_window_x4(wp, window, j0_e + 256);
                let a2 = load_quant_window_x4(wp, window, j0_e + 128);
                let u0 = _mm256_add_pd(a0, a1);
                let u1 = _mm256_sub_pd(a0, a1);
                let x0 = _mm256_add_pd(a2, zero);
                let x1 = a2;
                _mm256_store_pd(rb_e, _mm256_add_pd(u0, x0));
                _mm256_store_pd(rb_e.add(8), _mm256_sub_pd(u0, x0));
                _mm256_store_pd(ib_e, zero);
                _mm256_store_pd(ib_e.add(8), zero);
                let vr = _mm256_mul_pd(x1, wr1);
                let vi = _mm256_mul_pd(x1, wi1);
                _mm256_store_pd(rb_e.add(4), _mm256_add_pd(u1, vr));
                _mm256_store_pd(ib_e.add(4), vi);
                _mm256_store_pd(rb_e.add(12), _mm256_sub_pd(u1, vr));
                _mm256_store_pd(ib_e.add(12), _mm256_xor_pd(vi, neg_zero));
            }

            // Odd block: `b_odd = b_even + 1` (`a0, a2` non-zero, `a1 == a3 == +0.0`).
            let b_odd = b_even + 1;
            let j0_o = REV7[b_odd] as usize;
            let rb_o = re_ptr.add((b_odd * 4) * 4);
            let ib_o = im_ptr.add((b_odd * 4) * 4);
            // SAFETY: `64 <= j0_o < 128` for odd `b`, so `j0_o + 128 < 256 < 320`.
            unsafe {
                let a0 = load_quant_window_x4(wp, window, j0_o);
                let a2 = load_quant_window_x4(wp, window, j0_o + 128);
                let u0 = _mm256_add_pd(a0, zero);
                let u1 = a0;
                let x0 = _mm256_add_pd(a2, zero);
                let x1 = a2;
                _mm256_store_pd(rb_o, _mm256_add_pd(u0, x0));
                _mm256_store_pd(rb_o.add(8), _mm256_sub_pd(u0, x0));
                _mm256_store_pd(ib_o, zero);
                _mm256_store_pd(ib_o.add(8), zero);
                let vr = _mm256_mul_pd(x1, wr1);
                let vi = _mm256_mul_pd(x1, wi1);
                _mm256_store_pd(rb_o.add(4), _mm256_add_pd(u1, vr));
                _mm256_store_pd(ib_o.add(4), vi);
                _mm256_store_pd(rb_o.add(12), _mm256_sub_pd(u1, vr));
                _mm256_store_pd(ib_o.add(12), _mm256_xor_pd(vi, neg_zero));
            }
        }

        // Stages 3..=6 (`len = 8, 16, 32, 64`) completely inside this 4 KiB L1D tile.
        // SAFETY: `tile_base + 64 <= FFT` and stage twiddle offsets 3, 7, 15, 31 are valid.
        unsafe {
            fft_stage_avx2::<4>(
                re_ptr,
                im_ptr,
                tile_base,
                64,
                stage_wr.as_ptr().add(3),
                stage_wi.as_ptr().add(3),
            );
            fft_stage_avx2::<8>(
                re_ptr,
                im_ptr,
                tile_base,
                64,
                stage_wr.as_ptr().add(7),
                stage_wi.as_ptr().add(7),
            );
            fft_stage_avx2::<16>(
                re_ptr,
                im_ptr,
                tile_base,
                64,
                stage_wr.as_ptr().add(15),
                stage_wi.as_ptr().add(15),
            );
            fft_stage_avx2::<32>(
                re_ptr,
                im_ptr,
                tile_base,
                64,
                stage_wr.as_ptr().add(31),
                stage_wi.as_ptr().add(31),
            );
        }
    }

    /// L1D-tiled 4-frame AVX2 512-point real-input FFT (`0.0 ULP` bit-exact to
    /// `fft_forward`).
    ///
    /// # Safety
    /// Caller must verify AVX2 support at runtime and interior bounds:
    /// `frame0 * HOP >= FRAME_LENGTH / 2` and
    /// `frame0 * HOP - FRAME_LENGTH / 2 + 3 * HOP + FRAME_LENGTH <= wave.len()`.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn magnitudes_x4_avx2(
        wave: &[f32],
        frame0: usize,
        window: &[f64; FRAME_LENGTH],
        stage_wr: &[f64; FFT - 1],
        stage_wi: &[f64; FFT - 1],
        re: &mut AlignedFftBuf<FFT>,
        im: &mut AlignedFftBuf<FFT>,
        mag: &mut AlignedFftBuf<FREQ_BINS>,
    ) {
        let start0 = frame0 * HOP - FRAME_LENGTH / 2;
        assert!(start0 + 3 * HOP + FRAME_LENGTH <= wave.len());
        // SAFETY: `start0 + 3 * HOP + FRAME_LENGTH <= wave.len()`.
        let wp = unsafe { wave.as_ptr().add(start0) };
        let re_ptr = re.0.as_mut_ptr().cast::<f64>();
        let im_ptr = im.0.as_mut_ptr().cast::<f64>();
        let mag_ptr = mag.0.as_mut_ptr().cast::<f64>();

        // Recursive L1D-friendly schedule: keep Stages 1–8 within <= 16 KiB (half of L1D).
        // SAFETY: `re_ptr`/`im_ptr` are 32-byte aligned with `FFT` 4-lane slots.
        unsafe {
            // Left half: bins 0..256
            fft_tile64_stages1_to_6_avx2(0, wp, window, stage_wr, stage_wi, re_ptr, im_ptr);
            fft_tile64_stages1_to_6_avx2(1, wp, window, stage_wr, stage_wi, re_ptr, im_ptr);
            fft_stage_avx2::<64>(
                re_ptr,
                im_ptr,
                0,
                128,
                stage_wr.as_ptr().add(63),
                stage_wi.as_ptr().add(63),
            );

            fft_tile64_stages1_to_6_avx2(2, wp, window, stage_wr, stage_wi, re_ptr, im_ptr);
            fft_tile64_stages1_to_6_avx2(3, wp, window, stage_wr, stage_wi, re_ptr, im_ptr);
            fft_stage_avx2::<64>(
                re_ptr,
                im_ptr,
                128,
                128,
                stage_wr.as_ptr().add(63),
                stage_wi.as_ptr().add(63),
            );

            fft_stage_avx2::<128>(
                re_ptr,
                im_ptr,
                0,
                256,
                stage_wr.as_ptr().add(127),
                stage_wi.as_ptr().add(127),
            );

            // Right half: bins 256..512
            fft_tile64_stages1_to_6_avx2(4, wp, window, stage_wr, stage_wi, re_ptr, im_ptr);
            fft_tile64_stages1_to_6_avx2(5, wp, window, stage_wr, stage_wi, re_ptr, im_ptr);
            fft_stage_avx2::<64>(
                re_ptr,
                im_ptr,
                256,
                128,
                stage_wr.as_ptr().add(63),
                stage_wi.as_ptr().add(63),
            );

            fft_tile64_stages1_to_6_avx2(6, wp, window, stage_wr, stage_wi, re_ptr, im_ptr);
            fft_tile64_stages1_to_6_avx2(7, wp, window, stage_wr, stage_wi, re_ptr, im_ptr);
            fft_stage_avx2::<64>(
                re_ptr,
                im_ptr,
                384,
                128,
                stage_wr.as_ptr().add(63),
                stage_wi.as_ptr().add(63),
            );

            fft_stage_avx2::<128>(
                re_ptr,
                im_ptr,
                256,
                256,
                stage_wr.as_ptr().add(127),
                stage_wi.as_ptr().add(127),
            );

            // Final Stage 9 (len = 512, half = 256): fuse half-spectrum butterfly
            // directly into quantized magnitudes `0..=256`, unrolled 2x to overlap `vsqrtpd`.
            let half = FFT / 2;
            let tw_r = stage_wr.as_ptr().add(255);
            let tw_i = stage_wi.as_ptr().add(255);
            let re_ev = re_ptr;
            let re_od = re_ptr.add(half * 4);
            let im_ev = im_ptr;
            let im_od = im_ptr.add(half * 4);

            // k = 0 produces both DC (bin 0) and Nyquist (bin 256).
            {
                let wr = _mm256_broadcast_sd(&*tw_r);
                let wi = _mm256_broadcast_sd(&*tw_i);
                let ur = _mm256_load_pd(re_ev);
                let ui = _mm256_load_pd(im_ev);
                let xr = _mm256_load_pd(re_od);
                let xi = _mm256_load_pd(im_od);
                let vr = _mm256_sub_pd(_mm256_mul_pd(xr, wr), _mm256_mul_pd(xi, wi));
                let vi = _mm256_add_pd(_mm256_mul_pd(xr, wi), _mm256_mul_pd(xi, wr));

                let r0 = _mm256_add_pd(ur, vr);
                let i0 = _mm256_add_pd(ui, vi);
                let p0 = _mm256_add_pd(_mm256_mul_pd(r0, r0), _mm256_mul_pd(i0, i0));
                let rn = _mm256_sub_pd(ur, vr);
                let iny = _mm256_sub_pd(ui, vi);
                let pn = _mm256_add_pd(_mm256_mul_pd(rn, rn), _mm256_mul_pd(iny, iny));
                let m0 = _mm256_cvtps_pd(_mm256_cvtpd_ps(_mm256_sqrt_pd(p0)));
                let mn = _mm256_cvtps_pd(_mm256_cvtpd_ps(_mm256_sqrt_pd(pn)));
                _mm256_store_pd(mag_ptr, m0);
                _mm256_store_pd(mag_ptr.add(half * 4), mn);
            }

            // k = 1..255 in pairs (`1..=254`), then `k = 255`.
            let mut k = 1usize;
            while k + 1 < half {
                let k1 = k + 1;
                let wr0 = _mm256_broadcast_sd(&*tw_r.add(k));
                let wi0 = _mm256_broadcast_sd(&*tw_i.add(k));
                let wr1 = _mm256_broadcast_sd(&*tw_r.add(k1));
                let wi1 = _mm256_broadcast_sd(&*tw_i.add(k1));

                let ur0 = _mm256_load_pd(re_ev.add(k * 4));
                let ui0 = _mm256_load_pd(im_ev.add(k * 4));
                let xr0 = _mm256_load_pd(re_od.add(k * 4));
                let xi0 = _mm256_load_pd(im_od.add(k * 4));

                let ur1 = _mm256_load_pd(re_ev.add(k1 * 4));
                let ui1 = _mm256_load_pd(im_ev.add(k1 * 4));
                let xr1 = _mm256_load_pd(re_od.add(k1 * 4));
                let xi1 = _mm256_load_pd(im_od.add(k1 * 4));

                let vr0 = _mm256_sub_pd(_mm256_mul_pd(xr0, wr0), _mm256_mul_pd(xi0, wi0));
                let vi0 = _mm256_add_pd(_mm256_mul_pd(xr0, wi0), _mm256_mul_pd(xi0, wr0));
                let rk0 = _mm256_add_pd(ur0, vr0);
                let ik0 = _mm256_add_pd(ui0, vi0);
                let pk0 = _mm256_add_pd(_mm256_mul_pd(rk0, rk0), _mm256_mul_pd(ik0, ik0));

                let vr1 = _mm256_sub_pd(_mm256_mul_pd(xr1, wr1), _mm256_mul_pd(xi1, wi1));
                let vi1 = _mm256_add_pd(_mm256_mul_pd(xr1, wi1), _mm256_mul_pd(xi1, wr1));
                let rk1 = _mm256_add_pd(ur1, vr1);
                let ik1 = _mm256_add_pd(ui1, vi1);
                let pk1 = _mm256_add_pd(_mm256_mul_pd(rk1, rk1), _mm256_mul_pd(ik1, ik1));

                let mk0 = _mm256_cvtps_pd(_mm256_cvtpd_ps(_mm256_sqrt_pd(pk0)));
                let mk1 = _mm256_cvtps_pd(_mm256_cvtpd_ps(_mm256_sqrt_pd(pk1)));
                _mm256_store_pd(mag_ptr.add(k * 4), mk0);
                _mm256_store_pd(mag_ptr.add(k1 * 4), mk1);
                k += 2;
            }
            if k < half {
                let wr = _mm256_broadcast_sd(&*tw_r.add(k));
                let wi = _mm256_broadcast_sd(&*tw_i.add(k));
                let ur = _mm256_load_pd(re_ev.add(k * 4));
                let ui = _mm256_load_pd(im_ev.add(k * 4));
                let xr = _mm256_load_pd(re_od.add(k * 4));
                let xi = _mm256_load_pd(im_od.add(k * 4));
                let vr = _mm256_sub_pd(_mm256_mul_pd(xr, wr), _mm256_mul_pd(xi, wi));
                let vi = _mm256_add_pd(_mm256_mul_pd(xr, wi), _mm256_mul_pd(xi, wr));
                let rk = _mm256_add_pd(ur, vr);
                let ik = _mm256_add_pd(ui, vi);
                let pk = _mm256_add_pd(_mm256_mul_pd(rk, rk), _mm256_mul_pd(ik, ik));
                let mk = _mm256_cvtps_pd(_mm256_cvtpd_ps(_mm256_sqrt_pd(pk)));
                _mm256_store_pd(mag_ptr.add(k * 4), mk);
            }
        }
    }

    /// Zero-gather Cody-Waite Ziv-exact `ln(x) as f32` for 4 `f64` lanes (`0.0 ULP`).
    ///
    /// Reduces `x = 2^e * m` with `m ∈ [√½, √2)`, evaluates a degree-15 Estrin
    /// odd polynomial in `s = (m - 1) / (m + 1)` (`|s| <= 0.171573`, truncation
    /// error `< 1.2e-14`), reconstructs `y = e * LN2_HI + (e * LN2_LO + poly)`
    /// (total error `< 2e-13` across `[1e-300, 1e300]`), and confirms exact
    /// `f32` rounding via `(y - 4e-12) as f32 == (y + 4e-12) as f32`. Any lane
    /// outside `[1e-300, 1e300]` or within `4e-12` of an `f32` midpoint falls
    /// back to scalar `f64::ln() as f32`.
    ///
    /// # Safety
    /// Caller must verify AVX2 support at runtime.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn ln_f64_to_f32_x4_avx2(x: __m256d) -> __m128 {
        // Domain guard: `[1e-300, 1e300]` excludes `<= 0`, subnormals, `±inf`, `NaN`.
        let in_lo = _mm256_cmp_pd::<_CMP_GE_OQ>(x, _mm256_set1_pd(1e-300));
        let in_hi = _mm256_cmp_pd::<_CMP_LE_OQ>(x, _mm256_set1_pd(1e300));
        let in_range_mask = _mm256_movemask_pd(_mm256_and_pd(in_lo, in_hi));

        // Branchless range reduction into `[sqrt(0.5), sqrt(2))`:
        // `magic = 0x3ff0_0000_0000_0000 - bits(sqrt(0.5)) = 0x0009_5f61_9980_c433`.
        let bits = _mm256_castpd_si256(x);
        let magic = _mm256_set1_epi64x(0x0009_5f61_9980_c433u64 as i64);
        let shifted = _mm256_add_epi64(bits, magic);
        let exp_raw = _mm256_srli_epi64::<52>(shifted);
        let exp_i64 = _mm256_sub_epi64(exp_raw, _mm256_set1_epi64x(1023));
        let exp_shuf = _mm256_shuffle_epi32::<0x08>(exp_i64);
        let exp_i32 = _mm_unpacklo_epi64(
            _mm256_castsi256_si128(exp_shuf),
            _mm256_extracti128_si256::<1>(exp_shuf),
        );
        let exp_f64 = _mm256_cvtepi32_pd(exp_i32);

        let m = _mm256_castsi256_pd(_mm256_sub_epi64(bits, _mm256_slli_epi64::<52>(exp_i64)));

        // `s = (m - 1) / (m + 1)`, `|s| <= 3 - 2*sqrt(2) ≈ 0.1715728752538099`.
        let one = _mm256_set1_pd(1.0);
        let s = _mm256_div_pd(_mm256_sub_pd(m, one), _mm256_add_pd(m, one));
        let s2 = _mm256_mul_pd(s, s);
        let s4 = _mm256_mul_pd(s2, s2);
        let s8 = _mm256_mul_pd(s4, s4);

        // Degree-15 Estrin evaluation of `2 * s * sum_{k=0..7} s^{2k} / (2k + 1)`.
        let p0 = _mm256_add_pd(one, _mm256_mul_pd(s2, _mm256_set1_pd(1.0 / 3.0)));
        let p1 = _mm256_add_pd(
            _mm256_set1_pd(1.0 / 5.0),
            _mm256_mul_pd(s2, _mm256_set1_pd(1.0 / 7.0)),
        );
        let p2 = _mm256_add_pd(
            _mm256_set1_pd(1.0 / 9.0),
            _mm256_mul_pd(s2, _mm256_set1_pd(1.0 / 11.0)),
        );
        let p3 = _mm256_add_pd(
            _mm256_set1_pd(1.0 / 13.0),
            _mm256_mul_pd(s2, _mm256_set1_pd(1.0 / 15.0)),
        );
        let q0 = _mm256_add_pd(p0, _mm256_mul_pd(s4, p1));
        let q1 = _mm256_add_pd(p2, _mm256_mul_pd(s4, p3));
        let poly = _mm256_mul_pd(
            _mm256_add_pd(s, s),
            _mm256_add_pd(q0, _mm256_mul_pd(s8, q1)),
        );

        // Cody-Waite `ln(2) = LN2_HI + LN2_LO` (error < 1.2e-26; `exp * LN2_HI` exact).
        let ln2_hi = _mm256_set1_pd(f64::from_bits(0x3fe6_2e42_fee0_0000));
        let ln2_lo = _mm256_set1_pd(f64::from_bits(0x3dea_39ef_3579_3c76));
        let y = _mm256_add_pd(
            _mm256_mul_pd(exp_f64, ln2_hi),
            _mm256_add_pd(_mm256_mul_pd(exp_f64, ln2_lo), poly),
        );

        let eps = _mm256_set1_pd(4e-12);
        let f_lo = _mm256_cvtpd_ps(_mm256_sub_pd(y, eps));
        let f_hi = _mm256_cvtpd_ps(_mm256_add_pd(y, eps));
        let eq_mask = _mm_movemask_ps(_mm_cmpeq_ps(f_lo, f_hi));
        if (eq_mask & in_range_mask) == 0b1111 {
            return f_lo;
        }

        // Cold fallback (`<0.01%` of calls): exact scalar `libm` `f64::ln() as f32`.
        let mut xa = [0.0f64; 4];
        // SAFETY: `xa` holds 4 `f64` lanes and `out` holds 4 `f32` lanes.
        unsafe {
            _mm256_storeu_pd(xa.as_mut_ptr(), x);
            let out = [
                xa[0].ln() as f32,
                xa[1].ln() as f32,
                xa[2].ln() as f32,
                xa[3].ln() as f32,
            ];
            _mm_loadu_ps(out.as_ptr())
        }
    }

    /// Accumulate one mel band's dot product across 4 frames in exact ascending
    /// bin order and add `MEL_FLOOR`.
    ///
    /// # Safety
    /// Caller must verify AVX2 support, `mag_ptr` 32-byte aligned with `FREQ_BINS`
    /// entries, and `g_start + len <= band_gains.len()` + `first_bin + len <= FREQ_BINS`.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn eval_one_mel_energy_x4(
        mag_ptr: *const f64,
        gains_ptr: *const f64,
        meta: (u16, u16, u16),
        floor_v: __m256d,
    ) -> __m256d {
        let (g_start, first_bin, len) = meta;
        let len = len as usize;
        // SAFETY: Caller guarantees valid metadata ranges and 32-byte alignment of `mag_ptr`.
        unsafe {
            let mut mp = mag_ptr.add((first_bin as usize) * 4);
            let mut gp = gains_ptr.add(g_start as usize);
            let mut energy = _mm256_setzero_pd();
            let mut k = 0usize;
            while k < len {
                let m = _mm256_load_pd(mp);
                let g = _mm256_broadcast_sd(&*gp);
                energy = _mm256_add_pd(energy, _mm256_mul_pd(m, g));
                mp = mp.add(4);
                gp = gp.add(1);
                k += 1;
            }
            _mm256_add_pd(energy, floor_v)
        }
    }

    /// Evaluate 4 independent `__m256d` `ln(x) as f32` vectors (16 lanes total)
    /// interleaved so `vdivpd` and the degree-15 Estrin polynomial overlap
    /// cleanly across FP ports with one combined Ziv/domain branch.
    ///
    /// # Safety
    /// Caller must verify AVX2 support at runtime.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn ln_f64_to_f32_x16_avx2(
        x0: __m256d,
        x1: __m256d,
        x2: __m256d,
        x3: __m256d,
    ) -> (__m128, __m128, __m128, __m128) {
        let min_safe = _mm256_set1_pd(1e-300);
        let max_safe = _mm256_set1_pd(1e300);
        let magic = _mm256_set1_epi64x(0x0009_5f61_9980_c433u64 as i64);
        let bias = _mm256_set1_epi64x(1023);
        let one = _mm256_set1_pd(1.0);

        macro_rules! reduce_and_div {
            ($x:expr) => {{
                let ok = _mm256_and_pd(
                    _mm256_cmp_pd::<_CMP_GE_OQ>($x, min_safe),
                    _mm256_cmp_pd::<_CMP_LE_OQ>($x, max_safe),
                );
                let ok_mask = _mm256_movemask_pd(ok);
                let bits = _mm256_castpd_si256($x);
                let shifted = _mm256_add_epi64(bits, magic);
                let exp_i64 = _mm256_sub_epi64(_mm256_srli_epi64::<52>(shifted), bias);
                let exp_shuf = _mm256_shuffle_epi32::<0x08>(exp_i64);
                let exp_i32 = _mm_unpacklo_epi64(
                    _mm256_castsi256_si128(exp_shuf),
                    _mm256_extracti128_si256::<1>(exp_shuf),
                );
                let exp_f64 = _mm256_cvtepi32_pd(exp_i32);
                let m =
                    _mm256_castsi256_pd(_mm256_sub_epi64(bits, _mm256_slli_epi64::<52>(exp_i64)));
                let s = _mm256_div_pd(_mm256_sub_pd(m, one), _mm256_add_pd(m, one));
                (ok_mask, exp_f64, s)
            }};
        }

        let (ok0, e0, s0) = reduce_and_div!(x0);
        let (ok1, e1, s1) = reduce_and_div!(x1);
        let (ok2, e2, s2) = reduce_and_div!(x2);
        let (ok3, e3, s3) = reduce_and_div!(x3);

        let c3 = _mm256_set1_pd(1.0 / 3.0);
        let c5 = _mm256_set1_pd(1.0 / 5.0);
        let c7 = _mm256_set1_pd(1.0 / 7.0);
        let c9 = _mm256_set1_pd(1.0 / 9.0);
        let c11 = _mm256_set1_pd(1.0 / 11.0);
        let c13 = _mm256_set1_pd(1.0 / 13.0);
        let c15 = _mm256_set1_pd(1.0 / 15.0);
        let ln2_hi = _mm256_set1_pd(f64::from_bits(0x3fe6_2e42_fee0_0000));
        let ln2_lo = _mm256_set1_pd(f64::from_bits(0x3dea_39ef_3579_3c76));
        let eps = _mm256_set1_pd(4e-12);

        macro_rules! eval_poly_and_ziv {
            ($e:expr, $s:expr) => {{
                let sq = _mm256_mul_pd($s, $s);
                let q4 = _mm256_mul_pd(sq, sq);
                let q8 = _mm256_mul_pd(q4, q4);
                let p0 = _mm256_add_pd(one, _mm256_mul_pd(sq, c3));
                let p1 = _mm256_add_pd(c5, _mm256_mul_pd(sq, c7));
                let p2 = _mm256_add_pd(c9, _mm256_mul_pd(sq, c11));
                let p3 = _mm256_add_pd(c13, _mm256_mul_pd(sq, c15));
                let q0 = _mm256_add_pd(p0, _mm256_mul_pd(q4, p1));
                let q1 = _mm256_add_pd(p2, _mm256_mul_pd(q4, p3));
                let poly = _mm256_mul_pd(
                    _mm256_add_pd($s, $s),
                    _mm256_add_pd(q0, _mm256_mul_pd(q8, q1)),
                );
                let y = _mm256_add_pd(
                    _mm256_mul_pd($e, ln2_hi),
                    _mm256_add_pd(_mm256_mul_pd($e, ln2_lo), poly),
                );
                let f_lo = _mm256_cvtpd_ps(_mm256_sub_pd(y, eps));
                let f_hi = _mm256_cvtpd_ps(_mm256_add_pd(y, eps));
                let eq = _mm_movemask_ps(_mm_cmpeq_ps(f_lo, f_hi));
                (f_lo, eq)
            }};
        }

        let (y0, eq0) = eval_poly_and_ziv!(e0, s0);
        let (y1, eq1) = eval_poly_and_ziv!(e1, s1);
        let (y2, eq2) = eval_poly_and_ziv!(e2, s2);
        let (y3, eq3) = eval_poly_and_ziv!(e3, s3);

        if (ok0 & ok1 & ok2 & ok3 & eq0 & eq1 & eq2 & eq3) == 0b1111 {
            return (y0, y1, y2, y3);
        }

        // Cold fallback: only recompute whichever of the 4 bands missed Ziv/domain.
        // SAFETY: AVX2 is active; fallback uses exact `ln_f64_to_f32_x4_avx2` per band.
        unsafe {
            let r0 = if (ok0 & eq0) == 0b1111 {
                y0
            } else {
                ln_f64_to_f32_x4_avx2(x0)
            };
            let r1 = if (ok1 & eq1) == 0b1111 {
                y1
            } else {
                ln_f64_to_f32_x4_avx2(x1)
            };
            let r2 = if (ok2 & eq2) == 0b1111 {
                y2
            } else {
                ln_f64_to_f32_x4_avx2(x2)
            };
            let r3 = if (ok3 & eq3) == 0b1111 {
                y3
            } else {
                ln_f64_to_f32_x4_avx2(x3)
            };
            (r0, r1, r2, r3)
        }
    }

    /// Apply all 128 HTK mel bands for 4 frames using 4-band batches,
    /// interleaved 16-lane Cody-Waite Ziv-exact `ln`, 4×4 SSE transpose, and
    /// contiguous 16-byte row stores into `out4`.
    ///
    /// # Safety
    /// Caller must verify AVX2 support and `out4.len() == 4 * MEL_BINS`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn apply_mel_bands_x4_uninit_avx2(
        mag4: &AlignedFftBuf<FREQ_BINS>,
        band_gains: &[f64],
        band_meta: &[(u16, u16, u16); MEL_BINS],
        out4: &mut [MaybeUninit<f32>],
    ) {
        let mag_ptr = mag4.0.as_ptr().cast::<f64>();
        let gains_ptr = band_gains.as_ptr();
        let out_ptr = out4.as_mut_ptr().cast::<f32>();
        let floor_v = _mm256_set1_pd(MEL_FLOOR);

        let mut b = 0usize;
        while b < MEL_BINS {
            // SAFETY: `MEL_BINS == 128` (multiple of 4), all `band_meta` entries are
            // validated during `FrontEnd::build`, and `out4.len() == 4 * MEL_BINS`.
            unsafe {
                let x0 = eval_one_mel_energy_x4(mag_ptr, gains_ptr, band_meta[b], floor_v);
                let x1 = eval_one_mel_energy_x4(mag_ptr, gains_ptr, band_meta[b + 1], floor_v);
                let x2 = eval_one_mel_energy_x4(mag_ptr, gains_ptr, band_meta[b + 2], floor_v);
                let x3 = eval_one_mel_energy_x4(mag_ptr, gains_ptr, band_meta[b + 3], floor_v);
                let (y0, y1, y2, y3) = ln_f64_to_f32_x16_avx2(x0, x1, x2, x3);

                // 4×4 SSE transpose: [frame0..3] × [band0..3] -> 4 contiguous 4-float rows.
                let t0 = _mm_unpacklo_ps(y0, y1);
                let t1 = _mm_unpacklo_ps(y2, y3);
                let t2 = _mm_unpackhi_ps(y0, y1);
                let t3 = _mm_unpackhi_ps(y2, y3);
                let r0 = _mm_movelh_ps(t0, t1);
                let r1 = _mm_movehl_ps(t1, t0);
                let r2 = _mm_movelh_ps(t2, t3);
                let r3 = _mm_movehl_ps(t3, t2);

                _mm_storeu_ps(out_ptr.add(b), r0);
                _mm_storeu_ps(out_ptr.add(MEL_BINS + b), r1);
                _mm_storeu_ps(out_ptr.add(2 * MEL_BINS + b), r2);
                _mm_storeu_ps(out_ptr.add(3 * MEL_BINS + b), r3);
            }
            b += 4;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::FrontEnd;

    #[test]
    fn avx2_ln_f64_to_f32_x4_is_bit_exact_including_midpoints_and_extremes() {
        #[cfg(target_arch = "x86_64")]
        {
            if !has_avx2() {
                return;
            }
            // Special & boundary cases (non-positive, subnormals, huge, exact 1.0, silence floor, NaN, inf)
            let specials = [
                f64::NAN,
                f64::NEG_INFINITY,
                -1.0,
                -0.0,
                0.0,
                f64::MIN_POSITIVE * 0.5, // subnormal
                f64::MIN_POSITIVE,
                1e-305,
                1e-300,
                MEL_FLOOR,
                0.5_f64.sqrt(),
                f64::from_bits(0.5_f64.sqrt().to_bits() - 1),
                f64::from_bits(0.5_f64.sqrt().to_bits() + 1),
                1.0 - 1e-12,
                1.0 - 1e-15,
                1.0,
                1.0 + 1e-15,
                1.0 + 1e-12,
                2.0_f64.sqrt(),
                f64::from_bits(2.0_f64.sqrt().to_bits() - 1),
                f64::from_bits(2.0_f64.sqrt().to_bits() + 1),
                1e300,
                1e305,
                f64::MAX,
                f64::INFINITY,
                1e-3,
                2.5,
                100.0,
            ];
            for chunk in specials.chunks_exact(4) {
                let mut got = [0.0f32; 4];
                // SAFETY: `has_avx2()` checked above; `chunk` and `got` hold 4 elements.
                unsafe {
                    let v = std::arch::x86_64::_mm256_loadu_pd(chunk.as_ptr());
                    let r = x86::ln_f64_to_f32_x4_avx2(v);
                    std::arch::x86_64::_mm_storeu_ps(got.as_mut_ptr(), r);
                }
                for (lane, &val) in chunk.iter().enumerate() {
                    let want = val.ln() as f32;
                    if want.is_nan() {
                        assert!(got[lane].is_nan(), "expected NaN for {val:e}");
                    } else {
                        assert_eq!(
                            got[lane].to_bits(),
                            want.to_bits(),
                            "special x={val:e}: got={} want={want}",
                            got[lane]
                        );
                    }
                }
            }

            // 200,000 pseudo-random values including near-1.0, wide exponents, and deliberate f32 midpoints.
            let mut state = 0x1234_5678_9abc_def0u64;
            let mut next_u64 = || {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                state
            };
            let mut batch = [0.0f64; 4];
            for i in 0..50_000usize {
                for (lane, slot) in batch.iter_mut().enumerate() {
                    let r = next_u64();
                    *slot = match (i + lane) % 6 {
                        0 => MEL_FLOOR + (r as f64 / u64::MAX as f64) * 200.0,
                        1 => 1.0 + ((r as i64 as f64) / (i64::MAX as f64)) * 1e-4,
                        2 => MEL_FLOOR + (r as f64 / u64::MAX as f64) * 1e-2,
                        3 => {
                            let e = ((r % 1_900) as i32) - 950;
                            2.0f64.powi(e) * (1.0 + ((r >> 16) as f64) / ((1u64 << 48) as f64))
                        }
                        4 => {
                            let f = 0.25f32 + ((r % 200_000) as f32) * 1e-5;
                            let mid =
                                (f64::from(f) + f64::from(f32::from_bits(f.to_bits() + 1))) * 0.5;
                            mid.exp()
                        }
                        _ => MEL_FLOOR + (r % 1_000_000) as f64 * 1e-3,
                    };
                }
                let mut got = [0.0f32; 4];
                // SAFETY: `has_avx2()` checked above.
                unsafe {
                    let v = std::arch::x86_64::_mm256_loadu_pd(batch.as_ptr());
                    let r = x86::ln_f64_to_f32_x4_avx2(v);
                    std::arch::x86_64::_mm_storeu_ps(got.as_mut_ptr(), r);
                }
                for lane in 0..4 {
                    let want = batch[lane].ln() as f32;
                    assert_eq!(
                        got[lane].to_bits(),
                        want.to_bits(),
                        "x={:e}: got={} want={want}",
                        batch[lane],
                        got[lane]
                    );
                }
            }
        }
    }

    #[test]
    fn avx2_pcm16_finite_and_activity_match_scalar_bit_for_bit() {
        let mut state = 0x9e37_79b9u32;
        let pcm: Vec<i16> = (0..131)
            .map(|i| match i {
                0 => i16::MIN,
                1 => i16::MAX,
                2 => 0,
                3 => -1,
                _ => {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (state >> 16) as i16
                }
            })
            .collect();
        let bytes: Vec<u8> = pcm.iter().flat_map(|s| s.to_le_bytes()).collect();

        for len in 0..=pcm.len() {
            let mut dst_ref = vec![MaybeUninit::<f32>::uninit(); len];
            let mut dst_got = vec![MaybeUninit::<f32>::uninit(); len];
            decode_pcm16_slice_scalar(&bytes[..len * 2], &mut dst_ref);
            decode_pcm16_slice(&bytes[..len * 2], &mut dst_got);

            let f_ref: Vec<f32> = dst_ref
                .iter()
                // SAFETY: `decode_pcm16_slice_scalar` initialized all `len` slots.
                .map(|m| unsafe { m.assume_init() })
                .collect();
            let f_got: Vec<f32> = dst_got
                .iter()
                // SAFETY: `decode_pcm16_slice` initialized all `len` slots.
                .map(|m| unsafe { m.assume_init() })
                .collect();
            assert_eq!(f_got, f_ref, "pcm samples len={len}");
            assert!(all_finite_f32(&f_got));

            let sum_ref = sum_4way_scalar(&f_ref);
            let sum_got = check_finite_and_sum_f32(&f_got).expect("finite");
            assert!(
                (sum_got - sum_ref).abs() <= 1e-12,
                "finite+sum len={len}: got={sum_got} ref={sum_ref}"
            );

            let act_ref = activity_from_sum_scalar(&f_ref, sum_ref);
            let act_got = activity_measure(&f_got);
            let act_from_sum = activity_measure_from_sum(&f_got, sum_ref);
            let act_pcm_scalar = activity_measure_pcm16_scalar(&bytes[..len * 2], len);
            let act_pcm = activity_measure_pcm16(&bytes[..len * 2], len);
            assert_eq!(act_got.dc_offset.to_bits(), act_ref.dc_offset.to_bits());
            assert!((act_got.ac_rms - act_ref.ac_rms).abs() <= 1e-7);
            assert_eq!(act_got.ac_peak.to_bits(), act_ref.ac_peak.to_bits());
            assert_eq!(act_from_sum, act_got);
            // AVX2 integer PCM16 activity matches scalar integer PCM16 bit-for-bit,
            // and matches 2-pass float activity within 1e-7 (exact 0.0 on DC/silence).
            assert_eq!(
                act_pcm.dc_offset.to_bits(),
                act_pcm_scalar.dc_offset.to_bits()
            );
            assert_eq!(act_pcm.ac_rms.to_bits(), act_pcm_scalar.ac_rms.to_bits());
            assert_eq!(act_pcm.ac_peak.to_bits(), act_pcm_scalar.ac_peak.to_bits());
            assert_eq!(act_pcm.dc_offset.to_bits(), act_ref.dc_offset.to_bits());
            assert!((act_pcm.ac_rms - act_ref.ac_rms).abs() <= 1e-7);
            assert_eq!(act_pcm.ac_peak.to_bits(), act_ref.ac_peak.to_bits());
        }

        // Verify extreme `i16::MIN` pairs (`(-32768)^2 * 2 == 2^31`, unsigned u32 boundary)
        // and constant DC offset (`ac_rms == 0.0`, `ac_peak == 0.0`) across `> 262_144`
        // samples so the outer `i32 -> i64` block-flush loop executes multiple chunks.
        for &val in &[i16::MIN, i16::MAX, 1200i16, 0i16] {
            let n = if val == i16::MIN { 270_000 } else { 40_000 };
            let dc_bytes: Vec<u8> = std::iter::repeat_n(val.to_le_bytes(), n)
                .flatten()
                .collect();
            let got = activity_measure_pcm16(&dc_bytes, n);
            let want = activity_measure_pcm16_scalar(&dc_bytes, n);
            assert_eq!(got, want, "dc val={val}");
            assert_eq!(got.ac_rms, 0.0, "dc ac_rms val={val}");
            assert_eq!(got.ac_peak, 0.0, "dc ac_peak val={val}");
            assert_eq!(got.dc_offset, f32::from(val) * (1.0 / 32768.0));
        }
        // Alternating i16::MIN / i16::MAX tests full-scale u32 `vpmaddwd(v, v)` + u128 variance.
        let alt_bytes: Vec<u8> = (0..40_000)
            .flat_map(|i| if i % 2 == 0 { i16::MIN } else { i16::MAX }.to_le_bytes())
            .collect();
        let alt_got = activity_measure_pcm16(&alt_bytes, 40_000);
        let alt_want = activity_measure_pcm16_scalar(&alt_bytes, 40_000);
        assert_eq!(alt_got.dc_offset.to_bits(), alt_want.dc_offset.to_bits());
        assert_eq!(alt_got.ac_rms.to_bits(), alt_want.ac_rms.to_bits());
        assert_eq!(alt_got.ac_peak.to_bits(), alt_want.ac_peak.to_bits());
        assert!((alt_got.ac_rms - 1.0).abs() < 1e-4);

        // Non-finite detection at every index in a 41-element slice (tests AVX2 32/8/4/tail paths).
        for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for pos in 0..41usize {
                let mut v = vec![0.25f32; 41];
                v[pos] = bad_val;
                assert!(!all_finite_f32(&v), "all_finite missed {bad_val} at {pos}");
                assert!(
                    check_finite_and_sum_f32(&v).is_none(),
                    "check_finite_and_sum missed {bad_val} at {pos}"
                );
                // Also verify `activity_measure` NaN parity against scalar.
                let a_ref = activity_from_sum_scalar(&v, sum_4way_scalar(&v));
                let a_got = activity_measure(&v);
                assert_eq!(a_got.dc_offset.is_nan(), a_ref.dc_offset.is_nan());
                assert_eq!(a_got.ac_rms.is_nan(), a_ref.ac_rms.is_nan());
                assert_eq!(a_got.ac_peak.to_bits(), a_ref.ac_peak.to_bits());
            }
        }
    }

    #[test]
    fn avx2_fft_and_mel_x4_match_scalar_including_negative_zero() {
        let front = FrontEnd::shared();
        let mut wave = vec![-0.0f32; 1600];
        let mut state = 0x51a7_3c29u32;
        for (i, slot) in wave.iter_mut().enumerate().skip(160) {
            if i % 19 == 0 {
                *slot = -0.0;
            } else {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *slot = (((state >> 16) as i32) - 32_768) as f32 / 32_768.0;
            }
        }

        let mut re_avx = AlignedFftBuf::<FFT>::zeroed();
        let mut im_avx = AlignedFftBuf::<FFT>::zeroed();
        let mut mag_avx = AlignedFftBuf::<FREQ_BINS>::zeroed();
        let mut re_ref = [[0.0f64; 4]; FFT];
        let mut im_ref = [[0.0f64; 4]; FFT];
        let mut mag_ref = [[0.0f64; 4]; FREQ_BINS];

        for frame0 in [1usize, 2, 5] {
            front.magnitudes_x4_scalar(&wave, frame0, &mut re_ref, &mut im_ref, &mut mag_ref);
            let used = try_magnitudes_x4(
                &wave,
                frame0,
                &front.window,
                &front.stage_wr,
                &front.stage_wi,
                &mut re_avx,
                &mut im_avx,
                &mut mag_avx,
            );
            if used {
                for (bin, (got_bins, ref_bins)) in mag_avx.0.iter().zip(&mag_ref).enumerate() {
                    for (lane, (&got, &want)) in got_bins.iter().zip(ref_bins).enumerate() {
                        assert_eq!(
                            got.to_bits(),
                            want.to_bits(),
                            "fft frame={} bin={bin}",
                            frame0 + lane
                        );
                    }
                }
            } else {
                mag_avx.0 = mag_ref;
            }

            let mut out_uninit = [MaybeUninit::<f32>::uninit(); 4 * MEL_BINS];
            apply_mel_bands_x4_uninit(
                &mag_avx,
                &front.band_gains,
                &front.band_meta,
                &mut out_uninit,
            );
            for lane in 0..4 {
                let mut single_mag = [0.0f64; FREQ_BINS];
                for bin in 0..FREQ_BINS {
                    single_mag[bin] = mag_ref[bin][lane];
                }
                let mut ref_row = [0.0f32; MEL_BINS];
                front.apply_mel_bands(&single_mag, &mut ref_row);
                for b in 0..MEL_BINS {
                    // SAFETY: `apply_mel_bands_x4_uninit` initialized every slot.
                    let got = unsafe { out_uninit[lane * MEL_BINS + b].assume_init() };
                    assert_eq!(
                        got.to_bits(),
                        ref_row[b].to_bits(),
                        "mel frame={} band={b}",
                        frame0 + lane
                    );
                }
            }
        }
    }

    #[test]
    fn audio_band_pool_handles_panics_reentrancy_and_concurrency() {
        let out = Mutex::new(vec![0usize; 32]);
        run_audio_bands_parallel(32, 8, |i| {
            // Exercise nested reentrancy inside a pool worker.
            let inner = AtomicUsize::new(0);
            run_audio_bands_parallel(4, 2, |j| {
                inner.fetch_add(j + 1, Ordering::Relaxed);
            });
            out.lock().unwrap()[i] = i * 3 + inner.load(Ordering::Relaxed);
        });
        assert_eq!(
            *out.lock().unwrap(),
            (0..32).map(|i| i * 3 + 10).collect::<Vec<_>>()
        );

        let panicked = panic::catch_unwind(|| {
            run_audio_bands_parallel(8, 8, |i| {
                if i == 5 {
                    panic!("deliberate audio pool panic");
                }
            });
        });
        assert!(panicked.is_err());

        thread::scope(|s| {
            for r in 0..6usize {
                s.spawn(move || {
                    for iter in 0..16usize {
                        let acc = AtomicUsize::new(0);
                        run_audio_bands_parallel(12, 6, |i| {
                            acc.fetch_add(i + 1 + r + iter, Ordering::Relaxed);
                        });
                        let want: usize = (0..12).map(|i| i + 1 + r + iter).sum();
                        assert_eq!(acc.load(Ordering::Relaxed), want);
                    }
                });
            }
        });
    }
}
