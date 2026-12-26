//! Zero-allocation VA-ordered direct staging for compiled prefill and resume
//! graphs (`packed_prefill*`, `terminal_packed_prefill*`, `prefill*`,
//! `terminal_prefill*`, `resume*`, and their `narrow-*` dual-catalog
//! counterparts).
//!
//! Shares the compile-time VA sorting and pairwise-disjointness proof design
//! of [`super::CompiledGraphStage::stage_direct_speculative_va_ordered`],
//! streaming every write directly into a caller's pinned upload arena without
//! constructing intermediate `Frame`, `FrameWrite`, `String`, or multi-hundred-
//! KiB `Vec<u8>` allocations (`sampling_grammar_mask`, `page_tables`,
//! `token_ids`, `positions`, `vision_token_indices`, `request_pending_token`).

use std::collections::HashMap;
use std::mem::MaybeUninit;

use crate::contract::{ContractInput, GraphContract};
use crate::plan::{Allocation, BufferBinding};
use crate::stage::admission_top_k;

use super::compiled::{
    push_scalar_le, CompiledInput, CompiledScalarTarget, CompiledTarget, DirectStageOutcome,
    DirectStageSummary, StagedPayload, StagedWrite,
};
use super::compiled_spec_direct::{
    emit_direct_grammar_rows, emit_uniform_request_rows_prefill, for_each_ordered_lane_fast,
    target_fits_alloc_for_slots, DirectSpecSink, OrderSlice,
};
use super::{indexing, Lane, SlotMask, StageCtx, ValueSource};

/// Inline stack capacity for unsorted lane/grammar row sorting in
/// [`DirectPrefillPlan::stage_batched`], covering up to C512 concurrent
/// requests without heap allocation.
const INLINE_LANES: usize = 512;

/// Maximum packed slot key that fits alongside a 16-bit lane index in a
/// single `u64` Schwartzian sort key `((slot as u64) << 16) | (idx as u64)`.
const PACKED_KEY_MAX_SLOT: u64 = (1u64 << 48) - 1;

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    // 0 = uninitialized, 1 = absent, 2 = present
    static AVX2_STATE: AtomicU8 = AtomicU8::new(0);
    match AVX2_STATE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let detected = std::is_x86_feature_detected!("avx2");
            AVX2_STATE.store(if detected { 2 } else { 1 }, Ordering::Relaxed);
            detected
        }
    }
}

/// Returns `true` iff any word in `words` is non-zero, using runtime-dispatched
/// AVX2 (`_mm256_testz_si256`, 32 bytes/iter) on x86_64 Zen 3+ CPUs.
#[inline]
fn any_nonzero_u32(words: &[u32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if words.len() >= 8 && has_avx2() {
            // SAFETY: `has_avx2()` confirmed AVX2 support at runtime; the
            // function reads only within `words`.
            return unsafe { any_nonzero_u32_avx2(words) };
        }
    }
    words.iter().any(|&w| w != 0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn any_nonzero_u32_avx2(words: &[u32]) -> bool {
    use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_testz_si256};

    let mut ptr = words.as_ptr();
    let chunks = words.len() / 8;
    for _ in 0..chunks {
        // SAFETY: `chunks * 8 <= words.len()`, so `ptr` is valid for an
        // unaligned 32-byte (8 x u32) read.
        let v = unsafe { _mm256_loadu_si256(ptr.cast::<__m256i>()) };
        if _mm256_testz_si256(v, v) == 0 {
            return true;
        }
        // SAFETY: Advancing by 8 `u32` elements stays within or one-past `words`.
        ptr = unsafe { ptr.add(8) };
    }
    let tail = &words[chunks * 8..];
    tail.iter().any(|&w| w != 0)
}

#[inline]
fn write_le_i64_uninit(dst: &mut [MaybeUninit<u8>], val: i64) {
    let bytes = val.to_le_bytes();
    // SAFETY: `MaybeUninit<u8>` has identical layout to `u8`, and `dst.len() >= 8`
    // is checked by callers slicing exact 8-byte chunks.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.as_mut_ptr().cast::<u8>(), 8);
    }
}

#[inline]
fn write_le_i32_uninit(dst: &mut [MaybeUninit<u8>], val: i32) {
    let bytes = val.to_le_bytes();
    // SAFETY: `MaybeUninit<u8>` has identical layout to `u8`, and `dst.len() >= 4`
    // is checked by callers slicing exact 4-byte chunks.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.as_mut_ptr().cast::<u8>(), 4);
    }
}

/// Scalar fallback filling `count * axes * 8` little-endian `i64` position bytes.
#[inline]
fn fill_ramp_i64_scalar(dst: &mut [MaybeUninit<u8>], base: i64, count: usize, axes: usize) {
    debug_assert_eq!(dst.len(), count * axes * 8);
    if axes == 1 {
        for (k, chunk) in dst.chunks_exact_mut(8).enumerate() {
            write_le_i64_uninit(chunk, base.wrapping_add(k as i64));
        }
    } else if axes == 3 {
        for (k, chunk) in dst.chunks_exact_mut(24).enumerate() {
            let v = base.wrapping_add(k as i64);
            let bytes = v.to_le_bytes();
            let mut triple = [0u8; 24];
            triple[0..8].copy_from_slice(&bytes);
            triple[8..16].copy_from_slice(&bytes);
            triple[16..24].copy_from_slice(&bytes);
            // SAFETY: `chunk.len() == 24` and `MaybeUninit<u8>` matches `u8` layout.
            unsafe {
                std::ptr::copy_nonoverlapping(triple.as_ptr(), chunk.as_mut_ptr().cast::<u8>(), 24);
            }
        }
    } else {
        let stride = axes * 8;
        for (k, token_slice) in dst.chunks_exact_mut(stride).enumerate() {
            let v = base.wrapping_add(k as i64);
            for axis_slot in token_slice.chunks_exact_mut(8) {
                write_le_i64_uninit(axis_slot, v);
            }
        }
    }
}

/// Scalar fallback filling `count * axes * 4` little-endian `i32` position bytes.
#[inline]
fn fill_ramp_i32_scalar(dst: &mut [MaybeUninit<u8>], base: i32, count: usize, axes: usize) {
    debug_assert_eq!(dst.len(), count * axes * 4);
    if axes == 1 {
        for (k, chunk) in dst.chunks_exact_mut(4).enumerate() {
            write_le_i32_uninit(chunk, base.wrapping_add(k as i32));
        }
    } else if axes == 3 {
        for (k, chunk) in dst.chunks_exact_mut(12).enumerate() {
            let v = base.wrapping_add(k as i32);
            let bytes = v.to_le_bytes();
            let mut triple = [0u8; 12];
            triple[0..4].copy_from_slice(&bytes);
            triple[4..8].copy_from_slice(&bytes);
            triple[8..12].copy_from_slice(&bytes);
            // SAFETY: `chunk.len() == 12` and `MaybeUninit<u8>` matches `u8` layout.
            unsafe {
                std::ptr::copy_nonoverlapping(triple.as_ptr(), chunk.as_mut_ptr().cast::<u8>(), 12);
            }
        }
    } else {
        let stride = axes * 4;
        for (k, token_slice) in dst.chunks_exact_mut(stride).enumerate() {
            let v = base.wrapping_add(k as i32);
            for axis_slot in token_slice.chunks_exact_mut(4) {
                write_le_i32_uninit(axis_slot, v);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fill_ramp_i64_axis1_avx2(dst: &mut [MaybeUninit<u8>], base: i64, count: usize) {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi64, _mm256_set1_epi64x, _mm256_setr_epi64x, _mm256_storeu_si256,
    };

    debug_assert_eq!(dst.len(), count * 8);
    let vecs = count / 4;
    let mut cur = _mm256_setr_epi64x(
        base,
        base.wrapping_add(1),
        base.wrapping_add(2),
        base.wrapping_add(3),
    );
    let step = _mm256_set1_epi64x(4);
    let mut out = dst.as_mut_ptr().cast::<u8>();
    for _ in 0..vecs {
        // SAFETY: `vecs * 32 <= dst.len()`, so `out` is valid for an unaligned 32B store.
        unsafe {
            _mm256_storeu_si256(out.cast::<__m256i>(), cur);
            out = out.add(32);
        }
        cur = _mm256_add_epi64(cur, step);
    }
    let done = vecs * 4;
    if done < count {
        fill_ramp_i64_scalar(
            &mut dst[done * 8..],
            base.wrapping_add(done as i64),
            count - done,
            1,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fill_ramp_i64_axis3_avx2(dst: &mut [MaybeUninit<u8>], base: i64, count: usize) {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi64, _mm256_permute4x64_epi64, _mm256_set1_epi64x,
        _mm256_setr_epi64x, _mm256_storeu_si256,
    };

    debug_assert_eq!(dst.len(), count * 24);
    let quads = count / 4;
    let mut cur = _mm256_setr_epi64x(
        base,
        base.wrapping_add(1),
        base.wrapping_add(2),
        base.wrapping_add(3),
    );
    let step = _mm256_set1_epi64x(4);
    let mut out = dst.as_mut_ptr().cast::<u8>();
    for _ in 0..quads {
        // Expand [a, b, c, d] -> [a,a,a,b], [b,b,c,c], [c,d,d,d] (96 bytes = 12 x i64).
        let v0 = _mm256_permute4x64_epi64::<0x40>(cur);
        let v1 = _mm256_permute4x64_epi64::<0xA5>(cur);
        let v2 = _mm256_permute4x64_epi64::<0xFE>(cur);
        // SAFETY: `quads * 96 <= dst.len()`, so `out..out+96` is valid for three unaligned 32B stores.
        unsafe {
            _mm256_storeu_si256(out.cast::<__m256i>(), v0);
            _mm256_storeu_si256(out.add(32).cast::<__m256i>(), v1);
            _mm256_storeu_si256(out.add(64).cast::<__m256i>(), v2);
            out = out.add(96);
        }
        cur = _mm256_add_epi64(cur, step);
    }
    let done = quads * 4;
    if done < count {
        fill_ramp_i64_scalar(
            &mut dst[done * 24..],
            base.wrapping_add(done as i64),
            count - done,
            3,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fill_ramp_i32_axis1_avx2(dst: &mut [MaybeUninit<u8>], base: i32, count: usize) {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi32, _mm256_set1_epi32, _mm256_setr_epi32, _mm256_storeu_si256,
    };

    debug_assert_eq!(dst.len(), count * 4);
    let vecs = count / 8;
    let mut cur = _mm256_setr_epi32(
        base,
        base.wrapping_add(1),
        base.wrapping_add(2),
        base.wrapping_add(3),
        base.wrapping_add(4),
        base.wrapping_add(5),
        base.wrapping_add(6),
        base.wrapping_add(7),
    );
    let step = _mm256_set1_epi32(8);
    let mut out = dst.as_mut_ptr().cast::<u8>();
    for _ in 0..vecs {
        // SAFETY: `vecs * 32 <= dst.len()`, so `out` is valid for an unaligned 32B store.
        unsafe {
            _mm256_storeu_si256(out.cast::<__m256i>(), cur);
            out = out.add(32);
        }
        cur = _mm256_add_epi32(cur, step);
    }
    let done = vecs * 8;
    if done < count {
        fill_ramp_i32_scalar(
            &mut dst[done * 4..],
            base.wrapping_add(done as i32),
            count - done,
            1,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fill_ramp_i32_axis3_avx2(dst: &mut [MaybeUninit<u8>], base: i32, count: usize) {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi32, _mm256_permutevar8x32_epi32, _mm256_set1_epi32,
        _mm256_setr_epi32, _mm256_storeu_si256,
    };

    debug_assert_eq!(dst.len(), count * 12);
    let octs = count / 8;
    let mut cur = _mm256_setr_epi32(
        base,
        base.wrapping_add(1),
        base.wrapping_add(2),
        base.wrapping_add(3),
        base.wrapping_add(4),
        base.wrapping_add(5),
        base.wrapping_add(6),
        base.wrapping_add(7),
    );
    let step = _mm256_set1_epi32(8);
    let idx0 = _mm256_setr_epi32(0, 0, 0, 1, 1, 1, 2, 2);
    let idx1 = _mm256_setr_epi32(2, 3, 3, 3, 4, 4, 4, 5);
    let idx2 = _mm256_setr_epi32(5, 5, 6, 6, 6, 7, 7, 7);
    let mut out = dst.as_mut_ptr().cast::<u8>();
    for _ in 0..octs {
        // Expand 8 x i32 -> 24 x i32 (96 bytes) via three cross-lane VPERMD permutes.
        let v0 = _mm256_permutevar8x32_epi32(cur, idx0);
        let v1 = _mm256_permutevar8x32_epi32(cur, idx1);
        let v2 = _mm256_permutevar8x32_epi32(cur, idx2);
        // SAFETY: `octs * 96 <= dst.len()`, so `out..out+96` is valid for three unaligned 32B stores.
        unsafe {
            _mm256_storeu_si256(out.cast::<__m256i>(), v0);
            _mm256_storeu_si256(out.add(32).cast::<__m256i>(), v1);
            _mm256_storeu_si256(out.add(64).cast::<__m256i>(), v2);
            out = out.add(96);
        }
        cur = _mm256_add_epi32(cur, step);
    }
    let done = octs * 8;
    if done < count {
        fill_ramp_i32_scalar(
            &mut dst[done * 12..],
            base.wrapping_add(done as i32),
            count - done,
            3,
        );
    }
}

#[inline]
fn fill_prompt_positions(
    scratch: &mut Vec<u8>,
    width: u64,
    axes: usize,
    lanes: &[Lane<'_>],
    batched: bool,
    single_positions_start: usize,
    total_tokens: usize,
) -> usize {
    let elem_bytes = width as usize;
    let token_bytes = axes * elem_bytes;
    let nbytes = total_tokens * token_bytes;
    scratch.clear();
    scratch.reserve(nbytes);

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = (axes == 1 || axes == 3) && has_avx2();

    let mut cursor = 0usize;
    {
        let spare = &mut scratch.spare_capacity_mut()[..nbytes];
        if width == 8 {
            for lane in lanes {
                let count = lane.tokens.len();
                let len = count * token_bytes;
                let base = if batched {
                    lane.consumed
                } else {
                    single_positions_start as i64
                };
                let dst = &mut spare[cursor..cursor + len];
                #[cfg(target_arch = "x86_64")]
                if use_avx2 && count >= 4 {
                    if axes == 1 {
                        // SAFETY: `use_avx2` confirmed AVX2 at runtime and `dst.len() == count * 8`.
                        unsafe { fill_ramp_i64_axis1_avx2(dst, base, count) };
                        cursor += len;
                        continue;
                    } else if axes == 3 {
                        // SAFETY: `use_avx2` confirmed AVX2 at runtime and `dst.len() == count * 24`.
                        unsafe { fill_ramp_i64_axis3_avx2(dst, base, count) };
                        cursor += len;
                        continue;
                    }
                }
                fill_ramp_i64_scalar(dst, base, count, axes);
                cursor += len;
            }
        } else {
            for lane in lanes {
                let count = lane.tokens.len();
                let len = count * token_bytes;
                let base = if batched {
                    lane.consumed as i32
                } else {
                    single_positions_start as i32
                };
                let dst = &mut spare[cursor..cursor + len];
                #[cfg(target_arch = "x86_64")]
                if use_avx2 && count >= 8 {
                    if axes == 1 {
                        // SAFETY: `use_avx2` confirmed AVX2 at runtime and `dst.len() == count * 4`.
                        unsafe { fill_ramp_i32_axis1_avx2(dst, base, count) };
                        cursor += len;
                        continue;
                    } else if axes == 3 {
                        // SAFETY: `use_avx2` confirmed AVX2 at runtime and `dst.len() == count * 12`.
                        unsafe { fill_ramp_i32_axis3_avx2(dst, base, count) };
                        cursor += len;
                        continue;
                    }
                }
                fill_ramp_i32_scalar(dst, base, count, axes);
                cursor += len;
            }
        }
    }
    assert_eq!(cursor, nbytes);
    // SAFETY: `scratch.reserve(nbytes)` ensured capacity >= `nbytes`, and the
    // loop above initialized every byte in `spare_capacity_mut()[..nbytes]`
    // (`cursor == nbytes`).
    unsafe {
        scratch.set_len(nbytes);
    }
    nbytes
}

/// Single-pass `SUBMISSION_ROW` writer: writes live lane scalars directly into
/// `scratch.spare_capacity_mut()` and fills only the trailing padding region
/// once, avoiding a redundant full-buffer zero-fill prior to overwrite.
#[inline]
fn write_submission_scalars_direct(
    scratch: &mut Vec<u8>,
    width: u64,
    lanes: &[Lane<'_>],
    out_submission_rows: usize,
    padding: i64,
    mut value_of: impl FnMut(&Lane<'_>) -> i64,
) {
    let w = width as usize;
    let nbytes = out_submission_rows * w;
    scratch.clear();
    scratch.reserve(nbytes);
    let live_n = lanes.len().min(out_submission_rows);
    let live_bytes = live_n * w;
    {
        let spare = &mut scratch.spare_capacity_mut()[..nbytes];
        let (live_dst, pad_dst) = spare.split_at_mut(live_bytes);
        match width {
            8 => {
                for (slot, lane) in live_dst.chunks_exact_mut(8).zip(&lanes[..live_n]) {
                    write_le_i64_uninit(slot, value_of(lane));
                }
                if !pad_dst.is_empty() {
                    if padding == 0 {
                        // SAFETY: `pad_dst` is valid for writes of `pad_dst.len()` bytes.
                        unsafe { std::ptr::write_bytes(pad_dst.as_mut_ptr(), 0x00, pad_dst.len()) };
                    } else if padding == -1 {
                        // SAFETY: `pad_dst` is valid for writes of `pad_dst.len()` bytes.
                        unsafe { std::ptr::write_bytes(pad_dst.as_mut_ptr(), 0xFF, pad_dst.len()) };
                    } else {
                        for slot in pad_dst.chunks_exact_mut(8) {
                            write_le_i64_uninit(slot, padding);
                        }
                    }
                }
            }
            4 => {
                for (slot, lane) in live_dst.chunks_exact_mut(4).zip(&lanes[..live_n]) {
                    write_le_i32_uninit(slot, value_of(lane) as i32);
                }
                if !pad_dst.is_empty() {
                    if padding == 0 {
                        // SAFETY: `pad_dst` is valid for writes of `pad_dst.len()` bytes.
                        unsafe { std::ptr::write_bytes(pad_dst.as_mut_ptr(), 0x00, pad_dst.len()) };
                    } else if padding == -1 {
                        // SAFETY: `pad_dst` is valid for writes of `pad_dst.len()` bytes.
                        unsafe { std::ptr::write_bytes(pad_dst.as_mut_ptr(), 0xFF, pad_dst.len()) };
                    } else {
                        let pad32 = padding as i32;
                        for slot in pad_dst.chunks_exact_mut(4) {
                            write_le_i32_uninit(slot, pad32);
                        }
                    }
                }
            }
            _ => unreachable!("direct prefill validated SUBMISSION_ROW width 4|8"),
        }
    }
    // SAFETY: `scratch.reserve(nbytes)` ensured capacity >= `nbytes`, and both
    // `live_dst` and `pad_dst` (partitioning `0..nbytes`) were fully initialized.
    unsafe {
        scratch.set_len(nbytes);
    }
}

/// One lane's `sampling_grammar_mask` payload for zero-allocation direct upload.
#[derive(Debug, Clone, Copy)]
pub enum DirectGrammarRow<'a> {
    /// Unconstrained lane: fill `words * 4` bytes with `0xFF`.
    Disabled,
    /// Constrained lane: stream exact little-endian `u32` mask words.
    Mask(&'a [u32]),
}

/// How [`DirectGrammarOverride`] bytes contribute to [`DirectStageSummary::total_bytes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectGrammarReportBytes {
    /// Exclude overridden grammar rows from `total_bytes` (matching
    /// `resume_batch_compiled(..., SlotMask::ALL)` plus appended grammar writes).
    Exclude,
    /// Include overridden grammar rows in `total_bytes` iff the graph contract
    /// itself binds `ValueSource::GrammarMask` (matching
    /// `prefill_batch_compiled(..., SlotMask::EMPTY)` plus appended disabled
    /// mask writes when the contract omits `sampling_grammar_mask`).
    IncludeIfContractBound,
}

/// Caller-supplied per-lane `sampling_grammar_mask` rows streamed directly in
/// ascending VA order without allocating intermediate `FrameWrite` / `Vec<u8>`
/// buffers.
#[derive(Debug, Clone, Copy)]
pub struct DirectGrammarOverride<'a> {
    /// Declared grammar mask width in `u32` words (`byte_len = words * 4`).
    pub words: usize,
    /// `(request_row, payload)` entries to stage into `sampling_grammar_mask`.
    pub rows: &'a [(usize, DirectGrammarRow<'a>)],
    /// Report byte accounting policy matching the fallback `Frame` path.
    pub report_bytes: DirectGrammarReportBytes,
}

#[derive(Debug, Clone, Copy)]
enum PrefillVaEntry {
    Input(usize),
    PrefillRow,
    SubmissionSequence,
    FrameIndex,
    PendingTokenSentinel,
}

#[derive(Debug, Clone)]
struct CompiledPendingTokenTarget {
    device: String,
    offset: u64,
    alloc_va: u64,
    alloc_size: u64,
    capacity: u64,
}

impl CompiledPendingTokenTarget {
    #[inline]
    fn base_va(&self) -> u64 {
        self.alloc_va.wrapping_add(self.offset)
    }
}

/// Pre-resolved external `sampling_grammar_mask` buffer for graphs whose
/// contract omits `ValueSource::GrammarMask` (e.g. DSV4.1
/// `narrow-terminal_packed_prefill*` / `narrow-resume*`), proven non-wrapping
/// and VA-disjoint from every compiled entry in `va_order`.
#[derive(Debug, Clone)]
struct CompiledGrammarMaskTarget {
    device: String,
    offset: u64,
    alloc_va: u64,
    alloc_size: u64,
    capacity: u64,
    va_insert_pos: usize,
}

/// Pre-validated VA-ordered direct staging plan for one prefill or resume graph.
#[derive(Debug, Clone)]
pub(super) struct DirectPrefillPlan {
    va_order: Vec<PrefillVaEntry>,
    is_resume: bool,
    has_packed_token: bool,
    contract_grammar_mask_input: Option<usize>,
    external_grammar_mask: Option<CompiledGrammarMaskTarget>,
    max_slots: u64,
    max_submission_rows: usize,
    max_packed_tokens: usize,
    max_live_lanes_scalar: usize,
    has_page_table: bool,
    single_page_table_max_pages: u64,
    single_exact: bool,
    pending_token_sentinel: Option<CompiledPendingTokenTarget>,
    has_unresolved_pending_token: bool,
}

impl DirectPrefillPlan {
    /// Compile and validate a direct VA-ordered staging plan for a prefill or
    /// resume graph contract. Returns `None` when any input is unresolved, uses
    /// a non-direct rule, or has potentially overlapping buffer VA intervals.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compile(
        contract: &GraphContract,
        inputs: &[CompiledInput],
        buffer_map: &HashMap<&str, (usize, &BufferBinding)>,
        alloc_map: &HashMap<&str, &Allocation>,
        consumes_pending: bool,
        prefill_row: Option<&CompiledScalarTarget>,
        submission_sequence: Option<&CompiledScalarTarget>,
        frame_index: Option<&CompiledScalarTarget>,
    ) -> Option<Self> {
        let is_prefill = crate::contract::is_prefill_operation(contract.kind);
        let is_resume = contract.kind == crate::contract::RESUME_OPERATION;
        if !is_prefill && !is_resume {
            return None;
        }
        // `plan_graph_skip_resident_masks` only emits `prefill_row` for
        // prefill (4 | 14) and scored-prefill (12), never for RESUME (6).
        let prefill_row = is_prefill.then_some(prefill_row).flatten();

        let mut single_exact = is_prefill;
        let mut has_packed_token = false;
        let mut contract_grammar_mask_input: Option<usize> = None;
        for (idx, compiled) in inputs.iter().enumerate() {
            if compiled.is_reserved_executor {
                continue;
            }
            let target = compiled.target.as_ref()?;
            if !is_direct_prefill_input(compiled, target) {
                return None;
            }
            if compiled.indexing == indexing::PACKED_TOKEN {
                has_packed_token = true;
            }
            if compiled.indexing == indexing::REQUEST_ROW
                && compiled.source == ValueSource::GrammarMask
            {
                if contract_grammar_mask_input.is_some() {
                    return None;
                }
                contract_grammar_mask_input = Some(idx);
            }
            if matches!(
                compiled.source,
                ValueSource::CopyTokenCount
                    | ValueSource::CopyGeneration
                    | ValueSource::CopyGrammarCount
            ) && compiled.padding != 0
            {
                single_exact = false;
            }
            if compiled.indexing == indexing::SCALAR
                && compiled.source == ValueSource::LiveRows
                && target.row != 1
            {
                single_exact = false;
            }
            if compiled.indexing == indexing::PACKED_TOKEN
                && compiled.source == ValueSource::PromptPosition
                && target.row != 3
            {
                single_exact = false;
            }
            if compiled.indexing == indexing::REQUEST_ROW
                && compiled.source == ValueSource::PageTable
                && target.page_offset != 0
            {
                single_exact = false;
            }
        }

        let mut pending_token_sentinel = None;
        let mut has_unresolved_pending_token = false;
        if !consumes_pending {
            if let Some(&(_, buffer)) = buffer_map.get("request_pending_token") {
                if let (Some(device), Some(offset)) = (buffer.device.as_ref(), buffer.offset) {
                    if let Some(&allocation) = alloc_map.get(device.as_str()) {
                        pending_token_sentinel = Some(CompiledPendingTokenTarget {
                            device: device.clone(),
                            offset,
                            alloc_va: allocation.va,
                            alloc_size: allocation.size,
                            capacity: buffer.capacity,
                        });
                    } else {
                        has_unresolved_pending_token = true;
                    }
                } else {
                    has_unresolved_pending_token = true;
                }
            }
        }

        let mut va_items: Vec<(u64, usize, PrefillVaEntry)> = Vec::with_capacity(inputs.len() + 4);
        let mut order = 0usize;
        for (idx, compiled) in inputs.iter().enumerate() {
            if compiled.is_reserved_executor {
                continue;
            }
            if let Some(ref target) = compiled.target {
                va_items.push((target.base_va, order, PrefillVaEntry::Input(idx)));
                order += 1;
            }
        }
        if let Some(t) = prefill_row {
            va_items.push((t.base_va(), order, PrefillVaEntry::PrefillRow));
            order += 1;
        }
        if let Some(t) = submission_sequence {
            va_items.push((t.base_va(), order, PrefillVaEntry::SubmissionSequence));
            order += 1;
        }
        if let Some(t) = frame_index {
            va_items.push((t.base_va(), order, PrefillVaEntry::FrameIndex));
            order += 1;
        }
        if let Some(ref t) = pending_token_sentinel {
            va_items.push((t.base_va(), order, PrefillVaEntry::PendingTokenSentinel));
        }
        va_items.sort_unstable_by_key(|&(va, ord, _)| (va, ord));
        let va_order: Vec<PrefillVaEntry> = va_items.into_iter().map(|(_, _, e)| e).collect();

        let mut bases = Vec::with_capacity(va_order.len());
        for &entry in &va_order {
            let base = match entry {
                PrefillVaEntry::PrefillRow => {
                    prefill_row?.alloc_va.checked_add(prefill_row?.offset)
                }
                PrefillVaEntry::SubmissionSequence => submission_sequence?
                    .alloc_va
                    .checked_add(submission_sequence?.offset),
                PrefillVaEntry::FrameIndex => {
                    frame_index?.alloc_va.checked_add(frame_index?.offset)
                }
                PrefillVaEntry::PendingTokenSentinel => {
                    let t = pending_token_sentinel.as_ref()?;
                    t.alloc_va.checked_add(t.offset)
                }
                PrefillVaEntry::Input(idx) => {
                    let t = inputs[idx].target.as_ref()?;
                    t.alloc_va.checked_add(t.offset)
                }
            }?;
            bases.push((entry, base));
        }

        // Pre-resolve an external `sampling_grammar_mask` buffer when the graph
        // contract does not bind `ValueSource::GrammarMask`, proving at compile
        // time that its full `[base, base + capacity)` interval is strictly
        // disjoint from every entry in `va_order`. Disjointness failure simply
        // leaves `external_grammar_mask = None` so non-grammar direct launches
        // stay unaffected while grammar-overridden launches fall back cleanly.
        let external_grammar_mask = if contract_grammar_mask_input.is_none() {
            buffer_map
                .get("sampling_grammar_mask")
                .and_then(|&(_, buffer)| {
                    let device = buffer.device.as_ref()?;
                    let offset = buffer.offset?;
                    let allocation = *alloc_map.get(device.as_str())?;
                    let ext_base = allocation.va.checked_add(offset)?;
                    let ext_end = ext_base.checked_add(buffer.capacity)?;
                    if offset.checked_add(buffer.capacity)? > allocation.size {
                        return None;
                    }
                    let disjoint = bases.iter().all(|&(entry, base)| {
                        let cap = match entry {
                            PrefillVaEntry::PrefillRow | PrefillVaEntry::FrameIndex => 4u64,
                            PrefillVaEntry::SubmissionSequence => 8u64,
                            PrefillVaEntry::PendingTokenSentinel => pending_token_sentinel
                                .as_ref()
                                .map_or(u64::MAX, |t| t.capacity),
                            PrefillVaEntry::Input(idx) => {
                                inputs[idx].target.as_ref().map_or(u64::MAX, |t| t.capacity)
                            }
                        };
                        if base < ext_base {
                            base.checked_add(cap).is_some_and(|end| end <= ext_base)
                        } else {
                            ext_end <= base
                        }
                    });
                    if !disjoint {
                        return None;
                    }
                    let va_insert_pos = bases.partition_point(|&(_, base)| base < ext_base);
                    Some(CompiledGrammarMaskTarget {
                        device: device.clone(),
                        offset,
                        alloc_va: allocation.va,
                        alloc_size: allocation.size,
                        capacity: buffer.capacity,
                        va_insert_pos,
                    })
                })
        } else {
            None
        };

        let mut max_slots = u64::MAX;
        let mut max_submission_rows = usize::MAX;
        // Terminal co-execution captures can share a much wider token buffer
        // with ordinary prefills. Neither admission nor a direct upload may
        // infer a larger launch from that shared allocation.
        let mut max_packed_tokens =
            crate::contract::coexec_terminal_prefill_capacity(&contract.name).unwrap_or(usize::MAX);
        let mut max_live_lanes_scalar = usize::MAX;
        let mut has_page_table = false;
        let mut single_page_table_max_pages = u64::MAX;

        for i in 0..bases.len() {
            let (entry, base) = bases[i];
            let avail = if i + 1 < bases.len() {
                bases[i + 1].1.checked_sub(base)?
            } else {
                u64::MAX - base
            };

            match entry {
                PrefillVaEntry::PrefillRow | PrefillVaEntry::FrameIndex => {
                    if 4 > avail {
                        return None;
                    }
                }
                PrefillVaEntry::SubmissionSequence => {
                    if 8 > avail {
                        return None;
                    }
                }
                PrefillVaEntry::PendingTokenSentinel => {
                    let t = pending_token_sentinel.as_ref()?;
                    if t.capacity > avail {
                        max_slots = max_slots.min(avail / 8);
                    }
                }
                PrefillVaEntry::Input(idx) => {
                    let compiled = &inputs[idx];
                    let target = compiled.target.as_ref()?;
                    let row_bytes = target.row_bytes?;
                    if row_bytes == 0 || usize::try_from(row_bytes).is_err() {
                        return None;
                    }
                    match compiled.indexing {
                        indexing::REQUEST_ROW => {
                            if compiled.source == ValueSource::PageTable {
                                has_page_table = true;
                                single_page_table_max_pages = single_page_table_max_pages
                                    .min(target.row)
                                    .min(target.capacity / 4);
                            }
                            if row_bytes > target.capacity {
                                return None;
                            }
                            max_slots = max_slots.min(avail / row_bytes);
                        }
                        indexing::SUBMISSION_ROW => {
                            if matches!(
                                compiled.source,
                                ValueSource::PromptLookaheadToken
                                    | ValueSource::PromptLookaheadLength
                            ) {
                                let max_bytes = target.elements.checked_mul(target.width)?;
                                if target.elements == 0
                                    || max_bytes > target.capacity
                                    || max_bytes > avail
                                    || usize::try_from(max_bytes).is_err()
                                {
                                    return None;
                                }
                            } else {
                                let cap_rows = target.capacity.min(avail) / row_bytes;
                                max_submission_rows = max_submission_rows
                                    .min(usize::try_from(cap_rows).unwrap_or(usize::MAX));
                            }
                        }
                        indexing::PACKED_TOKEN => {
                            if matches!(
                                compiled.source,
                                ValueSource::PromptLookaheadToken
                                    | ValueSource::PromptLookaheadLength
                            ) {
                                // Advisory lookahead writes clamp to `target.elements`
                                // (`stage_contract.rs:1162`) and are not capacity-refused
                                // even when `total_tokens > target.elements` (e.g.
                                // `cp4_prefill16384` with a smaller lookahead buffer).
                                let max_bytes = target.elements.checked_mul(target.width)?;
                                if target.elements == 0
                                    || max_bytes > target.capacity
                                    || max_bytes > avail
                                    || usize::try_from(max_bytes).is_err()
                                {
                                    return None;
                                }
                            } else {
                                let cap_tokens = target.capacity.min(avail) / row_bytes;
                                max_packed_tokens = max_packed_tokens
                                    .min(usize::try_from(cap_tokens).unwrap_or(usize::MAX));
                            }
                        }
                        indexing::SCALAR => match compiled.source {
                            ValueSource::LiveRows => {
                                if target.width > target.capacity || target.width > avail {
                                    return None;
                                }
                            }
                            ValueSource::ImageFeatureSlot => {
                                let cap_lanes = target.capacity.min(avail) / target.width;
                                max_live_lanes_scalar = max_live_lanes_scalar
                                    .min(usize::try_from(cap_lanes).unwrap_or(usize::MAX));
                                if row_bytes > target.capacity || row_bytes > avail {
                                    single_exact = false;
                                }
                            }
                            ValueSource::GrammarEnabled => {
                                if row_bytes > target.capacity || row_bytes > avail {
                                    return None;
                                }
                            }
                            ValueSource::PromptLookaheadToken
                            | ValueSource::PromptLookaheadLength => {
                                let max_bytes = target.elements.checked_mul(target.width)?;
                                if target.elements == 0
                                    || max_bytes > target.capacity
                                    || max_bytes > avail
                                    || usize::try_from(max_bytes).is_err()
                                {
                                    return None;
                                }
                            }
                            _ => return None,
                        },
                        _ => return None,
                    }
                }
            }
        }

        Some(Self {
            va_order,
            is_resume,
            has_packed_token,
            contract_grammar_mask_input,
            external_grammar_mask,
            max_slots,
            max_submission_rows,
            max_packed_tokens,
            max_live_lanes_scalar,
            has_page_table,
            single_page_table_max_pages,
            single_exact,
            pending_token_sentinel,
            has_unresolved_pending_token,
        })
    }

    #[inline]
    pub(super) fn pending_token_sentinel_va(&self) -> Option<u64> {
        self.pending_token_sentinel.as_ref().map(|t| t.base_va())
    }

    /// O(1), zero-allocation proof that a single-request (`ctx.lanes.is_empty()`,
    /// `ctx.grammar.is_none()`) prefill launch for `ctx` cannot fail staging
    /// (zero skipped required inputs and zero `PACKED_TOKEN` capacity refusals).
    ///
    /// Mirrors every pre-emit guard of [`Self::stage_single`]: when this
    /// returns `true`, both direct single-lane upload and fallback
    /// `plan_graph_skip_resident_masks` are guaranteed to stage every input
    /// cleanly; when `false`, callers must fall back to eager staging before
    /// committing to any GPU launch.
    #[inline]
    pub(super) fn can_stage_single_infallibly(
        &self,
        ctx: &StageCtx,
        emit_pending_sentinel: bool,
    ) -> bool {
        if !self.single_exact
            || !ctx.lanes.is_empty()
            || ctx.compact_request_rows
            || ctx.slot < 0
            || ctx.tokens.is_empty()
            || !ctx.images.is_empty()
            || ctx.image.is_some()
            || ctx.audio.is_some()
            || ctx.grammar.is_some()
            || (self.has_page_table && ctx.pages.is_empty())
            || (emit_pending_sentinel && self.has_unresolved_pending_token)
        {
            return false;
        }
        let slot_u64 = ctx.slot as u64;
        let total_tokens = ctx.tokens.len();
        let out_submission_rows = usize::try_from(ctx.concurrency.max(1)).unwrap_or(usize::MAX);
        if out_submission_rows == usize::MAX
            || out_submission_rows > self.max_submission_rows
            || total_tokens > self.max_packed_tokens
            || slot_u64
                .checked_add(1)
                .is_none_or(|slots| slots > self.max_slots)
        {
            return false;
        }
        if self.has_page_table && (ctx.pages.len() as u64) > self.single_page_table_max_pages {
            return false;
        }
        true
    }

    #[inline]
    pub(super) fn has_page_table(&self) -> bool {
        self.has_page_table
    }

    /// O(1), zero-allocation counterpart to [`Self::stage_single`] returning
    /// `Some(total_bytes)` (matching `DirectStageSummary::total_bytes`
    /// byte-for-byte) iff [`Self::can_stage_single_infallibly`] holds.
    pub(super) fn single_staged_bytes_infallibly(
        &self,
        inputs: &[CompiledInput],
        prefill_row: Option<&CompiledScalarTarget>,
        submission_sequence: Option<&CompiledScalarTarget>,
        frame_index: Option<&CompiledScalarTarget>,
        ctx: &StageCtx,
        emit_pending_sentinel: bool,
    ) -> Option<usize> {
        if !self.can_stage_single_infallibly(ctx, emit_pending_sentinel) {
            return None;
        }
        use ValueSource::*;
        let total_tokens = ctx.tokens.len();
        let out_submission_rows = usize::try_from(ctx.concurrency.max(1)).ok()?;
        let mut total_bytes = 0usize;
        for &entry in &self.va_order {
            let add = match entry {
                PrefillVaEntry::PrefillRow => usize::from(prefill_row.is_some()) * 4,
                PrefillVaEntry::SubmissionSequence => {
                    usize::from(submission_sequence.is_some()) * 8
                }
                PrefillVaEntry::FrameIndex => usize::from(frame_index.is_some()) * 4,
                PrefillVaEntry::PendingTokenSentinel => 0,
                PrefillVaEntry::Input(idx) => {
                    let compiled = &inputs[idx];
                    let target = compiled
                        .target
                        .as_ref()
                        .expect("validated direct prefill target exists");
                    let width = target.width as usize;
                    match compiled.indexing {
                        indexing::REQUEST_ROW => match compiled.source {
                            PageTable => ctx.pages.len().saturating_mul(4),
                            _ => target.row_bytes.expect("validated row_bytes") as usize,
                        },
                        indexing::PACKED_TOKEN => match compiled.source {
                            PromptPosition => total_tokens
                                .saturating_mul(target.row.max(1) as usize)
                                .saturating_mul(width),
                            PromptLookaheadToken | PromptLookaheadLength => {
                                let entries = (total_tokens as u64)
                                    .saturating_mul(target.row)
                                    .min(target.elements);
                                (entries.saturating_mul(target.width)) as usize
                            }
                            _ => total_tokens.saturating_mul(width),
                        },
                        indexing::SUBMISSION_ROW => match compiled.source {
                            PromptLookaheadToken | PromptLookaheadLength => {
                                let entries = (out_submission_rows as u64)
                                    .saturating_mul(target.row)
                                    .min(target.elements);
                                (entries.saturating_mul(target.width)) as usize
                            }
                            _ => out_submission_rows.saturating_mul(width),
                        },
                        indexing::SCALAR => match compiled.source {
                            LiveRows => width,
                            PromptLookaheadToken | PromptLookaheadLength => {
                                (target.elements.saturating_mul(target.width)) as usize
                            }
                            _ => (target.row as usize).saturating_mul(width),
                        },
                        _ => unreachable!("direct prefill validated indexing"),
                    }
                }
            };
            total_bytes = total_bytes.saturating_add(add);
        }
        Some(total_bytes)
    }

    /// Stream every write of a batched packed prefill or batched resume launch
    /// in strictly ascending, pairwise-disjoint device-VA order.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn stage_batched<E>(
        &self,
        contract: &GraphContract,
        inputs: &[CompiledInput],
        state_rows_per_request: u64,
        completion_frame: usize,
        prefill_row: Option<&CompiledScalarTarget>,
        submission_sequence: Option<&CompiledScalarTarget>,
        frame_index: Option<&CompiledScalarTarget>,
        ctx: &StageCtx,
        emit_pending_sentinel: bool,
        skip_grammar_slots: SlotMask,
        grammar_override: Option<DirectGrammarOverride<'_>>,
        scratch: &mut Vec<u8>,
        sink: &mut impl DirectSpecSink<E>,
    ) -> Result<DirectStageOutcome, E> {
        if ctx.lanes.is_empty()
            || ctx.compact_request_rows
            || !ctx.images.is_empty()
            || ctx.image.is_some()
            || ctx.audio.is_some()
            || ctx.grammar.is_some_and(|(_, on)| on)
            || (self.is_resume && self.has_packed_token)
            || (emit_pending_sentinel && self.has_unresolved_pending_token)
        {
            return Ok(DirectStageOutcome::Fallback);
        }

        let lanes = ctx.lanes;
        let mut max_slot = 0u64;
        let mut wave_slot_mask = SlotMask::EMPTY;
        let mut all_slots_in_mask = true;
        let mut slots_ascending = true;
        let mut prev_slot = -1i64;
        let mut total_tokens = 0usize;
        let has_page_table = self.has_page_table;
        for lane in lanes {
            if lane.slot < 0
                || (!self.is_resume && lane.tokens.is_empty())
                || (has_page_table && lane.pages.is_empty())
            {
                return Ok(DirectStageOutcome::Fallback);
            }
            let Some(next_tokens) = total_tokens.checked_add(lane.tokens.len()) else {
                return Ok(DirectStageOutcome::Fallback);
            };
            total_tokens = next_tokens;
            if lane.slot <= prev_slot {
                slots_ascending = false;
            }
            prev_slot = lane.slot;
            let s = lane.slot as u64;
            max_slot = max_slot.max(s);
            if s < SlotMask::CAPACITY as u64 {
                wave_slot_mask.set(s as usize);
            } else {
                all_slots_in_mask = false;
            }
        }
        let wave_slot_mask = all_slots_in_mask.then_some(wave_slot_mask);

        let mut stack_packed_lanes = [MaybeUninit::<u64>::uninit(); INLINE_LANES];
        let mut heap_order: Vec<usize> = Vec::new();
        let lane_order: OrderSlice<'_> = if slots_ascending {
            OrderSlice::Ascending
        } else if lanes.len() <= INLINE_LANES && max_slot <= PACKED_KEY_MAX_SLOT {
            let n = lanes.len();
            for (i, slot) in stack_packed_lanes[..n].iter_mut().enumerate() {
                slot.write(((lanes[i].slot as u64) << 16) | (i as u64));
            }
            // SAFETY: Every element of `stack_packed_lanes[..n]` was just written above.
            let keys: &mut [u64] = unsafe {
                std::slice::from_raw_parts_mut(stack_packed_lanes.as_mut_ptr().cast::<u64>(), n)
            };
            keys.sort_unstable();
            if keys.windows(2).any(|w| (w[0] >> 16) == (w[1] >> 16)) {
                return Ok(DirectStageOutcome::Fallback);
            }
            OrderSlice::Packed(keys)
        } else {
            heap_order.extend(0..lanes.len());
            heap_order.sort_unstable_by_key(|&i| lanes[i].slot);
            if heap_order
                .windows(2)
                .any(|w| lanes[w[0]].slot == lanes[w[1]].slot)
            {
                return Ok(DirectStageOutcome::Fallback);
            }
            OrderSlice::Indices(&heap_order)
        };

        // Validate any caller-supplied per-lane `sampling_grammar_mask` override
        // BEFORE emitting any write so any mismatch falls back cleanly.
        let mut stack_packed_gram = [MaybeUninit::<u64>::uninit(); INLINE_LANES];
        let mut heap_gram_order: Vec<usize> = Vec::new();
        let mut gram_order = OrderSlice::Ascending;
        let mut gram_byte_len = 0usize;
        let mut gram_count_in_report = false;
        let mut gram_emit_at_contract = false;
        let mut gram_max_row = 0u64;
        let mut gram_all_disabled = true;
        let mut gram_slot_mask_opt: Option<SlotMask> = None;
        if let Some(ov) = grammar_override {
            let Some(byte_len) = ov.words.checked_mul(4) else {
                return Ok(DirectStageOutcome::Fallback);
            };
            if byte_len == 0 {
                return Ok(DirectStageOutcome::Fallback);
            }
            gram_byte_len = byte_len;
            let (cap, alloc_size, base_offset, contract_bound) =
                if let Some(cidx) = self.contract_grammar_mask_input {
                    let compiled = &inputs[cidx];
                    let target = compiled
                        .target
                        .as_ref()
                        .expect("validated direct grammar target exists");
                    if target.row_bytes != Some(byte_len as u64) {
                        return Ok(DirectStageOutcome::Fallback);
                    }
                    match ov.report_bytes {
                        DirectGrammarReportBytes::Exclude => {
                            if !skip_grammar_slots.any()
                                || !target.mask_row_valid
                                || !lanes
                                    .iter()
                                    .all(|l| skip_grammar_slots.contains_i64(l.slot))
                            {
                                return Ok(DirectStageOutcome::Fallback);
                            }
                            gram_count_in_report = false;
                        }
                        DirectGrammarReportBytes::IncludeIfContractBound => {
                            if skip_grammar_slots.any() {
                                return Ok(DirectStageOutcome::Fallback);
                            }
                            gram_count_in_report = true;
                        }
                    }
                    gram_emit_at_contract = true;
                    (target.capacity, target.alloc_size, target.offset, true)
                } else if let Some(ref ext) = self.external_grammar_mask {
                    gram_count_in_report = false;
                    (ext.capacity, ext.alloc_size, ext.offset, false)
                } else {
                    return Ok(DirectStageOutcome::Fallback);
                };

            let mut gram_ascending = true;
            let mut prev_row: Option<usize> = None;
            let mut max_gram_row = 0u64;
            let mut g_mask = SlotMask::EMPTY;
            let mut g_all_in_mask = true;
            for &(row, entry) in ov.rows {
                match entry {
                    DirectGrammarRow::Disabled => {}
                    DirectGrammarRow::Mask(slice) => {
                        gram_all_disabled = false;
                        if slice.len() != ov.words {
                            return Ok(DirectStageOutcome::Fallback);
                        }
                    }
                }
                if row < SlotMask::CAPACITY {
                    g_mask.set(row);
                } else {
                    g_all_in_mask = false;
                }
                let Some(rel_end) = (row as u64)
                    .checked_add(1)
                    .and_then(|r| r.checked_mul(byte_len as u64))
                else {
                    return Ok(DirectStageOutcome::Fallback);
                };
                if rel_end > cap
                    || base_offset
                        .checked_add(rel_end)
                        .is_none_or(|end| end > alloc_size)
                {
                    return Ok(DirectStageOutcome::Fallback);
                }
                if contract_bound
                    && (row as u64)
                        .checked_add(1)
                        .is_none_or(|slots| slots > self.max_slots)
                {
                    return Ok(DirectStageOutcome::Fallback);
                }
                if let Some(prev) = prev_row {
                    if row <= prev {
                        gram_ascending = false;
                    }
                }
                prev_row = Some(row);
                max_gram_row = max_gram_row.max(row as u64);
            }
            gram_max_row = max_gram_row;
            gram_slot_mask_opt = g_all_in_mask.then_some(g_mask);
            if !gram_ascending {
                let n = ov.rows.len();
                if n <= INLINE_LANES && max_gram_row <= PACKED_KEY_MAX_SLOT {
                    for (i, slot) in stack_packed_gram[..n].iter_mut().enumerate() {
                        slot.write(((ov.rows[i].0 as u64) << 16) | (i as u64));
                    }
                    // SAFETY: Every element of `stack_packed_gram[..n]` was just written above.
                    let keys: &mut [u64] = unsafe {
                        std::slice::from_raw_parts_mut(
                            stack_packed_gram.as_mut_ptr().cast::<u64>(),
                            n,
                        )
                    };
                    keys.sort_unstable();
                    if keys.windows(2).any(|w| (w[0] >> 16) == (w[1] >> 16)) {
                        return Ok(DirectStageOutcome::Fallback);
                    }
                    gram_order = OrderSlice::Packed(keys);
                } else {
                    heap_gram_order.extend(0..n);
                    heap_gram_order.sort_unstable_by_key(|&i| ov.rows[i].0);
                    if heap_gram_order
                        .windows(2)
                        .any(|w| ov.rows[w[0]].0 == ov.rows[w[1]].0)
                    {
                        return Ok(DirectStageOutcome::Fallback);
                    }
                    gram_order = OrderSlice::Indices(&heap_gram_order);
                }
            }
            // When the contract binds `GrammarMask` and `IncludeIfContractBound`
            // is requested, verify the override writes the exact same slot set
            // as `lanes` so we replace the contract's `0xFF` rows with zero
            // missed or extra slots.
            if contract_bound && ov.report_bytes == DirectGrammarReportBytes::IncludeIfContractBound
            {
                if ov.rows.len() != lanes.len() {
                    return Ok(DirectStageOutcome::Fallback);
                }
                for pos in 0..lanes.len() {
                    let lane_slot = lanes[lane_order.get(pos)].slot;
                    let ov_row = ov.rows[gram_order.get(pos)].0;
                    if lane_slot != ov_row as i64 {
                        return Ok(DirectStageOutcome::Fallback);
                    }
                }
            }
        }

        let live_n = lanes.len();
        let out_submission_rows = if ctx.padded_submission_rows {
            usize::try_from(ctx.concurrency.max(1))
                .unwrap_or(usize::MAX)
                .max(live_n)
        } else {
            live_n
        };
        if out_submission_rows == usize::MAX
            || out_submission_rows > self.max_submission_rows
            || total_tokens > self.max_packed_tokens
            || live_n > self.max_live_lanes_scalar
            || max_slot
                .checked_add(1)
                .is_none_or(|slots| slots > self.max_slots)
        {
            return Ok(DirectStageOutcome::Fallback);
        }

        let mut total_bytes = 0usize;
        let ext_gram = if !gram_emit_at_contract {
            grammar_override.and_then(|ov| self.external_grammar_mask.as_ref().map(|t| (ov, t)))
        } else {
            None
        };
        for (va_idx, &entry) in self.va_order.iter().enumerate() {
            if let Some((ov, ext)) = ext_gram {
                if va_idx == ext.va_insert_pos {
                    let _ = emit_direct_grammar_rows(
                        ov,
                        gram_order,
                        gram_byte_len,
                        gram_max_row,
                        gram_all_disabled,
                        gram_slot_mask_opt,
                        "sampling_grammar_mask",
                        &ext.device,
                        ext.alloc_va,
                        ext.alloc_size,
                        ext.offset,
                        sink,
                    )?;
                }
            }
            match entry {
                PrefillVaEntry::PrefillRow => {
                    if let Some(t) = prefill_row {
                        let bytes = 1i32.to_le_bytes();
                        total_bytes = total_bytes.saturating_add(bytes.len());
                        sink.emit(StagedWrite {
                            buffer: t.name,
                            alloc: &t.device,
                            alloc_va: t.alloc_va,
                            alloc_size: t.alloc_size,
                            offset: t.offset,
                            addr: t.alloc_va + t.offset,
                            payload: StagedPayload::Bytes(&bytes),
                        })?;
                    }
                }
                PrefillVaEntry::SubmissionSequence => {
                    if let Some(t) = submission_sequence {
                        let bytes = ctx.seq.to_le_bytes();
                        total_bytes = total_bytes.saturating_add(bytes.len());
                        sink.emit(StagedWrite {
                            buffer: t.name,
                            alloc: &t.device,
                            alloc_va: t.alloc_va,
                            alloc_size: t.alloc_size,
                            offset: t.offset,
                            addr: t.alloc_va + t.offset,
                            payload: StagedPayload::Bytes(&bytes),
                        })?;
                    }
                }
                PrefillVaEntry::FrameIndex => {
                    if let Some(t) = frame_index {
                        let bytes = (completion_frame as i32).to_le_bytes();
                        total_bytes = total_bytes.saturating_add(bytes.len());
                        sink.emit(StagedWrite {
                            buffer: t.name,
                            alloc: &t.device,
                            alloc_va: t.alloc_va,
                            alloc_size: t.alloc_size,
                            offset: t.offset,
                            addr: t.alloc_va + t.offset,
                            payload: StagedPayload::Bytes(&bytes),
                        })?;
                    }
                }
                PrefillVaEntry::PendingTokenSentinel => {
                    if emit_pending_sentinel {
                        if let Some(ref t) = self.pending_token_sentinel {
                            // `Report.bytes` intentionally excludes sampler
                            // sentinel writes (matching `prefill_batch_compiled`
                            // and `resume_batch_compiled`).
                            for_each_ordered_lane_fast(lanes, lane_order, |lane| {
                                if lane.sample {
                                    let rel = (lane.slot as u64) * 8;
                                    if rel.checked_add(8).is_some_and(|end| end <= t.capacity) {
                                        let at = t.offset + rel;
                                        sink.emit(StagedWrite {
                                            buffer: "request_pending_token",
                                            alloc: &t.device,
                                            alloc_va: t.alloc_va,
                                            alloc_size: t.alloc_size,
                                            offset: at,
                                            addr: t.alloc_va + at,
                                            payload: StagedPayload::Uniform { byte: 0xFF, len: 8 },
                                        })?;
                                    }
                                }
                                Ok(0)
                            })?;
                        }
                    }
                }
                PrefillVaEntry::Input(idx) => {
                    let compiled = &inputs[idx];
                    let input = &contract.inputs[compiled.input_idx];
                    let target = compiled
                        .target
                        .as_ref()
                        .expect("validated direct prefill target exists");
                    if gram_emit_at_contract && self.contract_grammar_mask_input == Some(idx) {
                        let ov = grammar_override.expect("grammar override present");
                        let written = emit_direct_grammar_rows(
                            ov,
                            gram_order,
                            gram_byte_len,
                            gram_max_row,
                            gram_all_disabled,
                            gram_slot_mask_opt,
                            &input.name,
                            &target.device,
                            target.alloc_va,
                            target.alloc_size,
                            target.offset,
                            sink,
                        )?;
                        if gram_count_in_report {
                            total_bytes = total_bytes.saturating_add(written);
                        }
                        continue;
                    }
                    total_bytes = total_bytes.saturating_add(emit_direct_prefill_input(
                        compiled,
                        target,
                        input,
                        ctx,
                        lanes,
                        true,
                        state_rows_per_request,
                        out_submission_rows,
                        total_tokens,
                        max_slot,
                        wave_slot_mask,
                        lane_order,
                        skip_grammar_slots,
                        scratch,
                        sink,
                    )?);
                }
            }
        }
        if let Some((ov, ext)) = ext_gram {
            if ext.va_insert_pos == self.va_order.len() {
                let _ = emit_direct_grammar_rows(
                    ov,
                    gram_order,
                    gram_byte_len,
                    gram_max_row,
                    gram_all_disabled,
                    gram_slot_mask_opt,
                    "sampling_grammar_mask",
                    &ext.device,
                    ext.alloc_va,
                    ext.alloc_size,
                    ext.offset,
                    sink,
                )?;
            }
        }

        Ok(DirectStageOutcome::Staged(DirectStageSummary {
            total_bytes,
            completion_frame,
        }))
    }

    /// Stream every write of a single-request prefill launch (`ctx.lanes`
    /// empty, as staged by `prefill_single_rung_compiled` or mirror
    /// `plan_graph_skip_resident_masks`) in ascending pairwise-disjoint
    /// device-VA order, optionally streaming caller-supplied
    /// `sampling_grammar_mask` overrides and/or active `ctx.grammar` mask +
    /// `GrammarEnabled` state inline without intermediate allocations.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn stage_single<E>(
        &self,
        contract: &GraphContract,
        inputs: &[CompiledInput],
        state_rows_per_request: u64,
        completion_frame: usize,
        prefill_row: Option<&CompiledScalarTarget>,
        submission_sequence: Option<&CompiledScalarTarget>,
        frame_index: Option<&CompiledScalarTarget>,
        ctx: &StageCtx,
        emit_pending_sentinel: bool,
        grammar_override: Option<DirectGrammarOverride<'_>>,
        scratch: &mut Vec<u8>,
        sink: &mut impl DirectSpecSink<E>,
    ) -> Result<DirectStageOutcome, E> {
        if !self.single_exact
            || !ctx.lanes.is_empty()
            || ctx.compact_request_rows
            || ctx.slot < 0
            || ctx.tokens.is_empty()
            || !ctx.images.is_empty()
            || ctx.image.is_some()
            || ctx.audio.is_some()
            || (self.has_page_table && ctx.pages.is_empty())
            || (emit_pending_sentinel && self.has_unresolved_pending_token)
        {
            return Ok(DirectStageOutcome::Fallback);
        }

        let slot_u64 = ctx.slot as u64;
        let total_tokens = ctx.tokens.len();
        let out_submission_rows = usize::try_from(ctx.concurrency.max(1)).unwrap_or(usize::MAX);
        if out_submission_rows == usize::MAX
            || out_submission_rows > self.max_submission_rows
            || total_tokens > self.max_packed_tokens
            || slot_u64
                .checked_add(1)
                .is_none_or(|slots| slots > self.max_slots)
        {
            return Ok(DirectStageOutcome::Fallback);
        }

        // Validate any active `ctx.grammar` and/or caller-supplied
        // `DirectGrammarOverride` BEFORE emitting any write so any width
        // mismatch, all-zero mask, or bounds error falls back cleanly.
        let active_ctx_mask: Option<&[u32]> = match ctx.grammar {
            Some((mask, true)) => Some(mask),
            _ => None,
        };
        let mut gram_byte_len = 0usize;
        let mut gram_count_in_report = false;
        let mut gram_emit_at_contract = false;
        let mut gram_max_row = 0u64;
        let mut gram_all_disabled = true;
        let mut gram_slot_mask_opt: Option<SlotMask> = None;
        let mut ctx_mask_at_contract: Option<&[u32]> = None;

        if let Some(ov) = grammar_override {
            let Some(byte_len) = ov.words.checked_mul(4) else {
                return Ok(DirectStageOutcome::Fallback);
            };
            if byte_len == 0 {
                return Ok(DirectStageOutcome::Fallback);
            }
            gram_byte_len = byte_len;
            if let Some(cidx) = self.contract_grammar_mask_input {
                let target = inputs[cidx]
                    .target
                    .as_ref()
                    .expect("validated direct grammar target exists");
                if target.width != 4 || target.row_bytes != Some(byte_len as u64) {
                    return Ok(DirectStageOutcome::Fallback);
                }
                if ov.rows.len() != 1 || ov.rows[0].0 as i64 != ctx.slot {
                    return Ok(DirectStageOutcome::Fallback);
                }
                let entry = ov.rows[0].1;
                if let DirectGrammarRow::Mask(slice) = entry {
                    gram_all_disabled = false;
                    if slice.len() != ov.words {
                        return Ok(DirectStageOutcome::Fallback);
                    }
                }
                gram_max_row = slot_u64;
                if slot_u64 < SlotMask::CAPACITY as u64 {
                    let mut m = SlotMask::EMPTY;
                    m.set(slot_u64 as usize);
                    gram_slot_mask_opt = Some(m);
                }
                if let Some(ctx_mask) = active_ctx_mask {
                    // Match `stage_contract::row_values` / `stage_direct_bytes`:
                    // an all-zero or mismatched-width active mask refuses grammar
                    // staging (`grammar_broken = true`), and a contract-bound
                    // override must agree with `ctx.grammar`.
                    if ctx_mask.len() != ov.words || !any_nonzero_u32(ctx_mask) {
                        return Ok(DirectStageOutcome::Fallback);
                    }
                    let DirectGrammarRow::Mask(ov_mask) = entry else {
                        return Ok(DirectStageOutcome::Fallback);
                    };
                    if ov_mask.as_ptr() != ctx_mask.as_ptr() && ov_mask != ctx_mask {
                        return Ok(DirectStageOutcome::Fallback);
                    }
                }
                let Some(rel_end) = slot_u64
                    .checked_add(1)
                    .and_then(|r| r.checked_mul(byte_len as u64))
                else {
                    return Ok(DirectStageOutcome::Fallback);
                };
                if rel_end > target.capacity
                    || (target.alloc_size != 0
                        && target
                            .offset
                            .checked_add(rel_end)
                            .is_none_or(|end| end > target.alloc_size))
                {
                    return Ok(DirectStageOutcome::Fallback);
                }
                gram_count_in_report =
                    ov.report_bytes == DirectGrammarReportBytes::IncludeIfContractBound;
                gram_emit_at_contract = true;
            } else if let Some(ref ext) = self.external_grammar_mask {
                let mut prev_row: Option<usize> = None;
                let mut g_mask = SlotMask::EMPTY;
                let mut g_all_in_mask = true;
                for &(row, entry) in ov.rows {
                    match entry {
                        DirectGrammarRow::Disabled => {}
                        DirectGrammarRow::Mask(slice) => {
                            gram_all_disabled = false;
                            if slice.len() != ov.words {
                                return Ok(DirectStageOutcome::Fallback);
                            }
                        }
                    }
                    if row < SlotMask::CAPACITY {
                        g_mask.set(row);
                    } else {
                        g_all_in_mask = false;
                    }
                    gram_max_row = gram_max_row.max(row as u64);
                    if let Some(prev) = prev_row {
                        if row <= prev {
                            return Ok(DirectStageOutcome::Fallback);
                        }
                    }
                    prev_row = Some(row);
                    let Some(rel_end) = (row as u64)
                        .checked_add(1)
                        .and_then(|r| r.checked_mul(byte_len as u64))
                    else {
                        return Ok(DirectStageOutcome::Fallback);
                    };
                    if rel_end > ext.capacity
                        || (ext.alloc_size != 0
                            && ext
                                .offset
                                .checked_add(rel_end)
                                .is_none_or(|end| end > ext.alloc_size))
                    {
                        return Ok(DirectStageOutcome::Fallback);
                    }
                }
                gram_slot_mask_opt = g_all_in_mask.then_some(g_mask);
                gram_count_in_report = false;
            } else {
                return Ok(DirectStageOutcome::Fallback);
            }
        } else if let Some(ctx_mask) = active_ctx_mask {
            if let Some(cidx) = self.contract_grammar_mask_input {
                let target = inputs[cidx]
                    .target
                    .as_ref()
                    .expect("validated direct grammar target exists");
                let Some(byte_len) = ctx_mask.len().checked_mul(4) else {
                    return Ok(DirectStageOutcome::Fallback);
                };
                if target.width != 4
                    || target.row_bytes != Some(byte_len as u64)
                    || !any_nonzero_u32(ctx_mask)
                {
                    return Ok(DirectStageOutcome::Fallback);
                }
                let Some(rel_end) = slot_u64
                    .checked_add(1)
                    .and_then(|r| r.checked_mul(byte_len as u64))
                else {
                    return Ok(DirectStageOutcome::Fallback);
                };
                if rel_end > target.capacity
                    || (target.alloc_size != 0
                        && target
                            .offset
                            .checked_add(rel_end)
                            .is_none_or(|end| end > target.alloc_size))
                {
                    return Ok(DirectStageOutcome::Fallback);
                }
                ctx_mask_at_contract = Some(ctx_mask);
            }
        }

        if self.has_page_table && (ctx.pages.len() as u64) > self.single_page_table_max_pages {
            return Ok(DirectStageOutcome::Fallback);
        }

        let single_lane = [Lane {
            slot: ctx.slot,
            generation: ctx.generation,
            consumed: ctx.consumed,
            pending: ctx.pending,
            tokens: ctx.tokens,
            pages: ctx.pages,
            state_slot: ctx.state_slot,
            seed: ctx.sampling.seed,
            top_k: ctx.sampling.top_k,
            sample: ctx.sample,
            eos_count: ctx.eos_count,
        }];

        let single_slot_mask = (slot_u64 < SlotMask::CAPACITY as u64).then(|| {
            let mut m = SlotMask::EMPTY;
            m.set(slot_u64 as usize);
            m
        });

        let mut total_bytes = 0usize;
        let ext_gram = if !gram_emit_at_contract {
            grammar_override.and_then(|ov| self.external_grammar_mask.as_ref().map(|t| (ov, t)))
        } else {
            None
        };
        for (va_idx, &entry) in self.va_order.iter().enumerate() {
            if let Some((ov, ext)) = ext_gram {
                if va_idx == ext.va_insert_pos {
                    let _ = emit_direct_grammar_rows(
                        ov,
                        OrderSlice::Ascending,
                        gram_byte_len,
                        gram_max_row,
                        gram_all_disabled,
                        gram_slot_mask_opt,
                        "sampling_grammar_mask",
                        &ext.device,
                        ext.alloc_va,
                        ext.alloc_size,
                        ext.offset,
                        sink,
                    )?;
                }
            }
            match entry {
                PrefillVaEntry::PrefillRow => {
                    if let Some(t) = prefill_row {
                        let bytes = 1i32.to_le_bytes();
                        total_bytes = total_bytes.saturating_add(bytes.len());
                        sink.emit(StagedWrite {
                            buffer: t.name,
                            alloc: &t.device,
                            alloc_va: t.alloc_va,
                            alloc_size: t.alloc_size,
                            offset: t.offset,
                            addr: t.alloc_va + t.offset,
                            payload: StagedPayload::Bytes(&bytes),
                        })?;
                    }
                }
                PrefillVaEntry::SubmissionSequence => {
                    if let Some(t) = submission_sequence {
                        let bytes = ctx.seq.to_le_bytes();
                        total_bytes = total_bytes.saturating_add(bytes.len());
                        sink.emit(StagedWrite {
                            buffer: t.name,
                            alloc: &t.device,
                            alloc_va: t.alloc_va,
                            alloc_size: t.alloc_size,
                            offset: t.offset,
                            addr: t.alloc_va + t.offset,
                            payload: StagedPayload::Bytes(&bytes),
                        })?;
                    }
                }
                PrefillVaEntry::FrameIndex => {
                    if let Some(t) = frame_index {
                        let bytes = (completion_frame as i32).to_le_bytes();
                        total_bytes = total_bytes.saturating_add(bytes.len());
                        sink.emit(StagedWrite {
                            buffer: t.name,
                            alloc: &t.device,
                            alloc_va: t.alloc_va,
                            alloc_size: t.alloc_size,
                            offset: t.offset,
                            addr: t.alloc_va + t.offset,
                            payload: StagedPayload::Bytes(&bytes),
                        })?;
                    }
                }
                PrefillVaEntry::PendingTokenSentinel => {
                    if emit_pending_sentinel && ctx.sample {
                        if let Some(ref t) = self.pending_token_sentinel {
                            let rel = slot_u64 * 8;
                            if rel.checked_add(8).is_some_and(|end| end <= t.capacity) {
                                let at = t.offset + rel;
                                sink.emit(StagedWrite {
                                    buffer: "request_pending_token",
                                    alloc: &t.device,
                                    alloc_va: t.alloc_va,
                                    alloc_size: t.alloc_size,
                                    offset: at,
                                    addr: t.alloc_va + at,
                                    payload: StagedPayload::Uniform { byte: 0xFF, len: 8 },
                                })?;
                            }
                        }
                    }
                }
                PrefillVaEntry::Input(idx) => {
                    let compiled = &inputs[idx];
                    let input = &contract.inputs[compiled.input_idx];
                    let target = compiled
                        .target
                        .as_ref()
                        .expect("validated direct prefill target exists");
                    if gram_emit_at_contract && self.contract_grammar_mask_input == Some(idx) {
                        let ov = grammar_override.expect("grammar override present");
                        let written = emit_direct_grammar_rows(
                            ov,
                            OrderSlice::Ascending,
                            gram_byte_len,
                            gram_max_row,
                            gram_all_disabled,
                            gram_slot_mask_opt,
                            &input.name,
                            &target.device,
                            target.alloc_va,
                            target.alloc_size,
                            target.offset,
                            sink,
                        )?;
                        if gram_count_in_report {
                            total_bytes = total_bytes.saturating_add(written);
                        }
                        continue;
                    }
                    if let Some(ctx_mask) = ctx_mask_at_contract {
                        if self.contract_grammar_mask_input == Some(idx) {
                            let row_bytes = target.row_bytes.expect("validated row_bytes");
                            let at = target.offset + slot_u64 * row_bytes;
                            sink.emit(StagedWrite {
                                buffer: &input.name,
                                alloc: &target.device,
                                alloc_va: target.alloc_va,
                                alloc_size: target.alloc_size,
                                offset: at,
                                addr: target.alloc_va + at,
                                payload: StagedPayload::LeU32s(ctx_mask),
                            })?;
                            total_bytes = total_bytes.saturating_add(row_bytes as usize);
                            continue;
                        }
                    }
                    total_bytes = total_bytes.saturating_add(emit_direct_prefill_input(
                        compiled,
                        target,
                        input,
                        ctx,
                        &single_lane,
                        false,
                        state_rows_per_request,
                        out_submission_rows,
                        total_tokens,
                        slot_u64,
                        single_slot_mask,
                        OrderSlice::Ascending,
                        SlotMask::EMPTY,
                        scratch,
                        sink,
                    )?);
                }
            }
        }
        if let Some((ov, ext)) = ext_gram {
            if ext.va_insert_pos == self.va_order.len() {
                let _ = emit_direct_grammar_rows(
                    ov,
                    OrderSlice::Ascending,
                    gram_byte_len,
                    gram_max_row,
                    gram_all_disabled,
                    gram_slot_mask_opt,
                    "sampling_grammar_mask",
                    &ext.device,
                    ext.alloc_va,
                    ext.alloc_size,
                    ext.offset,
                    sink,
                )?;
            }
        }

        Ok(DirectStageOutcome::Staged(DirectStageSummary {
            total_bytes,
            completion_frame,
        }))
    }
}

fn is_direct_prefill_input(compiled: &CompiledInput, target: &CompiledTarget) -> bool {
    use ValueSource::*;
    if compiled.value_offset != 0
        || compiled.is_audio_tensor
        || !matches!(target.width, 1 | 4 | 8)
        || target.row_bytes.is_none_or(|b| b == 0)
    {
        return false;
    }
    match compiled.indexing {
        indexing::REQUEST_ROW => match compiled.source {
            GrammarMask | CopyTokenIds | CopyConsumedTokens | CopyGrammarMask => true,
            CopyTokenCount | CopyGeneration | CopyGrammarCount => {
                matches!(compiled.padding, 0 | -1)
            }
            LiveStateRows => target.width == 8,
            PageTable => target.width == 4,
            _ => false,
        },
        indexing::SUBMISSION_ROW => {
            if target.row != 1 {
                return false;
            }
            if compiled.is_spec_prefix_limit {
                return matches!(target.width, 4 | 8);
            }
            match compiled.source {
                RequestSlot
                | RequestGeneration
                | LiveStateRow
                | SampleEnabled
                | ConsumedTokens
                | SnapshotConsumedTokens
                | QueryLength
                | PendingToken
                | SamplingSeed
                | SamplingTopK
                | EosCount
                | ImageFeatureSlot => matches!(target.width, 4 | 8),
                GrammarEnabled => true,
                PromptLookaheadToken | PromptLookaheadLength => target.elements > 0,
                _ => false,
            }
        }
        indexing::PACKED_TOKEN => match compiled.source {
            PromptToken | PromptAndPendingToken => target.row == 1 && matches!(target.width, 4 | 8),
            PromptPosition => target.row >= 1 && matches!(target.width, 4 | 8),
            ImageFeatureIndex | ImageLeftContext | ImageRightContext => target.row == 1,
            PromptLookaheadToken | PromptLookaheadLength => target.elements > 0,
            _ => false,
        },
        indexing::SCALAR => match compiled.source {
            LiveRows | ImageFeatureSlot => matches!(target.width, 4 | 8),
            GrammarEnabled => true,
            PromptLookaheadToken | PromptLookaheadLength => target.elements > 0,
            _ => false,
        },
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_direct_prefill_input<E>(
    compiled: &CompiledInput,
    target: &CompiledTarget,
    input: &ContractInput,
    ctx: &StageCtx,
    lanes: &[Lane<'_>],
    batched: bool,
    state_rows_per_request: u64,
    out_submission_rows: usize,
    total_tokens: usize,
    max_slot: u64,
    wave_slot_mask: Option<SlotMask>,
    lane_order: OrderSlice<'_>,
    skip_grammar_slots: SlotMask,
    scratch: &mut Vec<u8>,
    sink: &mut impl DirectSpecSink<E>,
) -> Result<usize, E> {
    use ValueSource::*;
    let row_bytes = target.row_bytes.expect("validated row_bytes");

    match compiled.indexing {
        indexing::REQUEST_ROW => match compiled.source {
            GrammarMask
                if batched
                    && skip_grammar_slots.any()
                    && ctx.grammar.is_none()
                    && target.mask_row_valid =>
            {
                emit_uniform_request_rows_prefill(
                    target,
                    &input.name,
                    lanes,
                    row_bytes,
                    0xFF,
                    max_slot,
                    wave_slot_mask,
                    lane_order,
                    skip_grammar_slots,
                    sink,
                )
            }
            GrammarMask | CopyTokenIds | CopyConsumedTokens | CopyGrammarMask => {
                emit_uniform_request_rows_prefill(
                    target,
                    &input.name,
                    lanes,
                    row_bytes,
                    0xFF,
                    max_slot,
                    wave_slot_mask,
                    lane_order,
                    SlotMask::EMPTY,
                    sink,
                )
            }
            CopyTokenCount | CopyGeneration | CopyGrammarCount => {
                let byte = if compiled.padding == 0 {
                    0x00u8
                } else {
                    0xFFu8
                };
                emit_uniform_request_rows_prefill(
                    target,
                    &input.name,
                    lanes,
                    row_bytes,
                    byte,
                    max_slot,
                    wave_slot_mask,
                    lane_order,
                    SlotMask::EMPTY,
                    sink,
                )
            }
            LiveStateRows => {
                let len = row_bytes as usize;
                let occupied = ctx.execution_rows.max(state_rows_per_request).max(1);
                let live_cols = (occupied as usize).min(target.row as usize);
                let slots_bound = max_slot.saturating_add(1);
                let can_skip = target_fits_alloc_for_slots(target, row_bytes, slots_bound)
                    && sink.prepare_live_state_table(
                        &input.name,
                        target.alloc_va + target.offset,
                        len,
                        slots_bound,
                    );
                if live_cols == 1 && len == 8 {
                    return for_each_ordered_lane_fast(lanes, lane_order, |lane| {
                        if can_skip
                            && (lane.slot as u64) < SlotMask::CAPACITY as u64
                            && sink.live_state_row_resident(lane.slot as usize, lane.state_slot, 1)
                        {
                            sink.note_skipped(1);
                            return Ok(8);
                        }
                        let at = target.offset + (lane.slot as u64) * row_bytes;
                        let bytes = lane.state_slot.to_le_bytes();
                        sink.emit(StagedWrite {
                            buffer: &input.name,
                            alloc: &target.device,
                            alloc_va: target.alloc_va,
                            alloc_size: target.alloc_size,
                            offset: at,
                            addr: target.alloc_va + at,
                            payload: StagedPayload::Bytes(&bytes),
                        })?;
                        Ok(8)
                    });
                }
                let live_bytes = live_cols * 8;
                for_each_ordered_lane_fast(lanes, lane_order, |lane| {
                    if can_skip
                        && (lane.slot as u64) < SlotMask::CAPACITY as u64
                        && sink.live_state_row_resident(
                            lane.slot as usize,
                            lane.state_slot,
                            live_cols,
                        )
                    {
                        sink.note_skipped(1);
                        return Ok(len);
                    }
                    let at = target.offset + (lane.slot as u64) * row_bytes;
                    scratch.clear();
                    scratch.reserve(len);
                    {
                        let spare = &mut scratch.spare_capacity_mut()[..len];
                        let (live_dst, zero_dst) = spare.split_at_mut(live_bytes);
                        for (c, dst) in live_dst.chunks_exact_mut(8).enumerate() {
                            write_le_i64_uninit(dst, lane.state_slot + c as i64);
                        }
                        if !zero_dst.is_empty() {
                            // SAFETY: `zero_dst` is valid for writes of `zero_dst.len()` bytes.
                            unsafe {
                                std::ptr::write_bytes(zero_dst.as_mut_ptr(), 0, zero_dst.len());
                            }
                        }
                    }
                    // SAFETY: `scratch.reserve(len)` ensured capacity >= `len`, and
                    // both `live_dst` and `zero_dst` (partitioning `0..len`) were written.
                    unsafe {
                        scratch.set_len(len);
                    }
                    sink.emit(StagedWrite {
                        buffer: &input.name,
                        alloc: &target.device,
                        alloc_va: target.alloc_va,
                        alloc_size: target.alloc_size,
                        offset: at,
                        addr: target.alloc_va + at,
                        payload: StagedPayload::Bytes(&scratch[..len]),
                    })?;
                    Ok(len)
                })
            }
            PageTable => {
                if !batched {
                    // Single-request prefill writes only `ctx.pages` (`page_offset == 0`).
                    let lane = &lanes[0];
                    let at = target.offset + (lane.slot as u64) * row_bytes;
                    let len = lane.pages.len() * 4;
                    sink.emit(StagedWrite {
                        buffer: &input.name,
                        alloc: &target.device,
                        alloc_va: target.alloc_va,
                        alloc_size: target.alloc_size,
                        offset: at,
                        addr: target.alloc_va + at,
                        payload: StagedPayload::LeI32s(lane.pages),
                    })?;
                    return Ok(len);
                }
                // Batched prefill pads every lane's row out to `row_bytes`
                // (`stage_contract.rs:1935`), emitting prefix/pages/suffix in
                // ascending VA so `DirectPackSink` coalesces them with zero
                // intermediate allocation.
                let width_cols = target.row as usize;
                let page_offset = target.page_offset;
                let nbytes = row_bytes as usize;
                let uniform_pad = match compiled.padding {
                    0 => Some(0x00u8),
                    -1 => Some(0xFFu8),
                    _ => None,
                };
                for_each_ordered_lane_fast(lanes, lane_order, |lane| {
                    let at = target.offset + (lane.slot as u64) * row_bytes;
                    if let Some(pad_byte) = uniform_pad {
                        let prefix_cols = page_offset.min(width_cols);
                        let copy_n = lane.pages.len().min(width_cols.saturating_sub(prefix_cols));
                        let tail_cols = width_cols - prefix_cols - copy_n;
                        let mut cur = at;
                        if prefix_cols > 0 {
                            let len = prefix_cols * 4;
                            sink.emit(StagedWrite {
                                buffer: &input.name,
                                alloc: &target.device,
                                alloc_va: target.alloc_va,
                                alloc_size: target.alloc_size,
                                offset: cur,
                                addr: target.alloc_va + cur,
                                payload: StagedPayload::Uniform {
                                    byte: pad_byte,
                                    len,
                                },
                            })?;
                            cur += len as u64;
                        }
                        if copy_n > 0 {
                            let len = copy_n * 4;
                            sink.emit(StagedWrite {
                                buffer: &input.name,
                                alloc: &target.device,
                                alloc_va: target.alloc_va,
                                alloc_size: target.alloc_size,
                                offset: cur,
                                addr: target.alloc_va + cur,
                                payload: StagedPayload::LeI32s(&lane.pages[..copy_n]),
                            })?;
                            cur += len as u64;
                        }
                        if tail_cols > 0 {
                            let len = tail_cols * 4;
                            sink.emit(StagedWrite {
                                buffer: &input.name,
                                alloc: &target.device,
                                alloc_va: target.alloc_va,
                                alloc_size: target.alloc_size,
                                offset: cur,
                                addr: target.alloc_va + cur,
                                payload: StagedPayload::Uniform {
                                    byte: pad_byte,
                                    len,
                                },
                            })?;
                        }
                    } else {
                        scratch.clear();
                        scratch.reserve(nbytes);
                        let pad_i32 = compiled.padding as i32;
                        let prefix_cols = page_offset.min(width_cols);
                        let copy_n = lane.pages.len().min(width_cols.saturating_sub(prefix_cols));
                        let prefix_bytes = prefix_cols * 4;
                        let copy_bytes = copy_n * 4;
                        {
                            let spare = &mut scratch.spare_capacity_mut()[..nbytes];
                            let (prefix_dst, rest) = spare.split_at_mut(prefix_bytes);
                            let (pages_dst, tail_dst) = rest.split_at_mut(copy_bytes);
                            for slot in prefix_dst.chunks_exact_mut(4) {
                                write_le_i32_uninit(slot, pad_i32);
                            }
                            #[cfg(target_endian = "little")]
                            if copy_bytes > 0 {
                                // SAFETY: On little-endian hosts, `[i32]` has identical byte
                                // representation to little-endian `i32` bytes; `copy_bytes == copy_n * 4`
                                // matches both `lane.pages[..copy_n]` and `pages_dst`.
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        lane.pages.as_ptr().cast::<u8>(),
                                        pages_dst.as_mut_ptr().cast::<u8>(),
                                        copy_bytes,
                                    );
                                }
                            }
                            #[cfg(not(target_endian = "little"))]
                            for (slot, &p) in
                                pages_dst.chunks_exact_mut(4).zip(&lane.pages[..copy_n])
                            {
                                write_le_i32_uninit(slot, p);
                            }
                            for slot in tail_dst.chunks_exact_mut(4) {
                                write_le_i32_uninit(slot, pad_i32);
                            }
                        }
                        // SAFETY: `scratch.reserve(nbytes)` ensured capacity >= `nbytes`, and
                        // `prefix_dst`, `pages_dst`, `tail_dst` partition and initialize `0..nbytes`.
                        unsafe {
                            scratch.set_len(nbytes);
                        }
                        sink.emit(StagedWrite {
                            buffer: &input.name,
                            alloc: &target.device,
                            alloc_va: target.alloc_va,
                            alloc_size: target.alloc_size,
                            offset: at,
                            addr: target.alloc_va + at,
                            payload: StagedPayload::Bytes(&scratch[..nbytes]),
                        })?;
                    }
                    Ok(nbytes)
                })
            }
            _ => unreachable!("direct prefill validated REQUEST_ROW source"),
        },
        indexing::PACKED_TOKEN => match compiled.source {
            PromptToken | PromptAndPendingToken => {
                // Submission order (not slot order): matches
                // `encode_batched_prompt_tokens_bytes` and advances VA monotonically.
                let mut cur = target.offset;
                let mut emitted = 0usize;
                for lane in lanes {
                    let payload = if target.width == 8 {
                        StagedPayload::LeU32sAsI64(lane.tokens)
                    } else {
                        StagedPayload::LeU32s(lane.tokens)
                    };
                    let len = payload.byte_len();
                    sink.emit(StagedWrite {
                        buffer: &input.name,
                        alloc: &target.device,
                        alloc_va: target.alloc_va,
                        alloc_size: target.alloc_size,
                        offset: cur,
                        addr: target.alloc_va + cur,
                        payload,
                    })?;
                    cur += len as u64;
                    emitted += len;
                }
                Ok(emitted)
            }
            PromptPosition => {
                let axes = target.row.max(1) as usize;
                let nbytes = fill_prompt_positions(
                    scratch,
                    target.width,
                    axes,
                    lanes,
                    batched,
                    ctx.positions_start,
                    total_tokens,
                );
                sink.emit(StagedWrite {
                    buffer: &input.name,
                    alloc: &target.device,
                    alloc_va: target.alloc_va,
                    alloc_size: target.alloc_size,
                    offset: target.offset,
                    addr: target.alloc_va + target.offset,
                    payload: StagedPayload::Bytes(&scratch[..nbytes]),
                })?;
                Ok(nbytes)
            }
            ImageFeatureIndex => {
                let len = total_tokens * (target.width as usize);
                sink.emit(StagedWrite {
                    buffer: &input.name,
                    alloc: &target.device,
                    alloc_va: target.alloc_va,
                    alloc_size: target.alloc_size,
                    offset: target.offset,
                    addr: target.alloc_va + target.offset,
                    payload: StagedPayload::Uniform { byte: 0xFF, len },
                })?;
                Ok(len)
            }
            ImageLeftContext | ImageRightContext => {
                let len = total_tokens * (target.width as usize);
                sink.emit(StagedWrite {
                    buffer: &input.name,
                    alloc: &target.device,
                    alloc_va: target.alloc_va,
                    alloc_size: target.alloc_size,
                    offset: target.offset,
                    addr: target.alloc_va + target.offset,
                    payload: StagedPayload::Uniform { byte: 0x00, len },
                })?;
                Ok(len)
            }
            PromptLookaheadToken | PromptLookaheadLength => {
                let entries = (total_tokens as u64)
                    .saturating_mul(target.row)
                    .min(target.elements);
                let len = (entries * target.width) as usize;
                sink.emit(StagedWrite {
                    buffer: &input.name,
                    alloc: &target.device,
                    alloc_va: target.alloc_va,
                    alloc_size: target.alloc_size,
                    offset: target.offset,
                    addr: target.alloc_va + target.offset,
                    payload: StagedPayload::Uniform { byte: 0x00, len },
                })?;
                Ok(len)
            }
            _ => unreachable!("direct prefill validated PACKED_TOKEN source"),
        },
        indexing::SUBMISSION_ROW => {
            let width = target.width;
            let nbytes = out_submission_rows * (width as usize);
            if matches!(
                compiled.source,
                PromptLookaheadToken | PromptLookaheadLength
            ) {
                let entries = (out_submission_rows as u64)
                    .saturating_mul(target.row)
                    .min(target.elements);
                let len = (entries * width) as usize;
                sink.emit(StagedWrite {
                    buffer: &input.name,
                    alloc: &target.device,
                    alloc_va: target.alloc_va,
                    alloc_size: target.alloc_size,
                    offset: target.offset,
                    addr: target.alloc_va + target.offset,
                    payload: StagedPayload::Uniform { byte: 0x00, len },
                })?;
                return Ok(len);
            }
            if compiled.source == GrammarEnabled {
                let elem0 = i64::from(ctx.grammar.is_some_and(|(_, on)| on));
                if elem0 == 0 && compiled.padding == 0 {
                    sink.emit(StagedWrite {
                        buffer: &input.name,
                        alloc: &target.device,
                        alloc_va: target.alloc_va,
                        alloc_size: target.alloc_size,
                        offset: target.offset,
                        addr: target.alloc_va + target.offset,
                        payload: StagedPayload::Uniform {
                            byte: 0x00,
                            len: nbytes,
                        },
                    })?;
                    return Ok(nbytes);
                }
                scratch.clear();
                if elem0 == 0 && compiled.padding == -1 {
                    scratch.resize(nbytes, 0xFF);
                    let w = width as usize;
                    if scratch.len() >= w {
                        scratch[..w].fill(0);
                    }
                } else {
                    scratch.reserve(nbytes);
                    if out_submission_rows > 0 {
                        push_scalar_le(scratch, width, elem0);
                        for _ in 1..out_submission_rows {
                            push_scalar_le(scratch, width, compiled.padding);
                        }
                    }
                }
            } else if compiled.is_spec_prefix_limit {
                write_submission_scalars_direct(
                    scratch,
                    width,
                    lanes,
                    out_submission_rows,
                    compiled.padding,
                    |l| l.tokens.len() as i64,
                );
            } else {
                match compiled.source {
                    RequestSlot => write_submission_scalars_direct(
                        scratch,
                        width,
                        lanes,
                        out_submission_rows,
                        compiled.padding,
                        |l| l.slot,
                    ),
                    RequestGeneration => write_submission_scalars_direct(
                        scratch,
                        width,
                        lanes,
                        out_submission_rows,
                        compiled.padding,
                        |l| l.generation,
                    ),
                    LiveStateRow => write_submission_scalars_direct(
                        scratch,
                        width,
                        lanes,
                        out_submission_rows,
                        compiled.padding,
                        |l| l.state_slot,
                    ),
                    SampleEnabled => write_submission_scalars_direct(
                        scratch,
                        width,
                        lanes,
                        out_submission_rows,
                        compiled.padding,
                        |l| i64::from(l.sample),
                    ),
                    ConsumedTokens => write_submission_scalars_direct(
                        scratch,
                        width,
                        lanes,
                        out_submission_rows,
                        compiled.padding,
                        |l| l.consumed,
                    ),
                    SnapshotConsumedTokens => write_submission_scalars_direct(
                        scratch,
                        width,
                        lanes,
                        out_submission_rows,
                        compiled.padding,
                        |l| {
                            if batched {
                                l.consumed
                            } else {
                                ctx.snapshot_consumed
                            }
                        },
                    ),
                    QueryLength => write_submission_scalars_direct(
                        scratch,
                        width,
                        lanes,
                        out_submission_rows,
                        compiled.padding,
                        |l| l.tokens.len() as i64,
                    ),
                    PendingToken => write_submission_scalars_direct(
                        scratch,
                        width,
                        lanes,
                        out_submission_rows,
                        compiled.padding,
                        |l| l.pending,
                    ),
                    SamplingSeed => write_submission_scalars_direct(
                        scratch,
                        width,
                        lanes,
                        out_submission_rows,
                        compiled.padding,
                        |l| l.seed as i64,
                    ),
                    SamplingTopK => write_submission_scalars_direct(
                        scratch,
                        width,
                        lanes,
                        out_submission_rows,
                        compiled.padding,
                        |l| i64::from(admission_top_k(l.top_k)),
                    ),
                    EosCount => write_submission_scalars_direct(
                        scratch,
                        width,
                        lanes,
                        out_submission_rows,
                        compiled.padding,
                        |l| l.eos_count as i64,
                    ),
                    ImageFeatureSlot => {
                        let slot = ctx.feature_slot;
                        let all_live = lanes.len() >= out_submission_rows;
                        if slot == -1 && (all_live || compiled.padding == -1) {
                            sink.emit(StagedWrite {
                                buffer: &input.name,
                                alloc: &target.device,
                                alloc_va: target.alloc_va,
                                alloc_size: target.alloc_size,
                                offset: target.offset,
                                addr: target.alloc_va + target.offset,
                                payload: StagedPayload::Uniform {
                                    byte: 0xFF,
                                    len: nbytes,
                                },
                            })?;
                            return Ok(nbytes);
                        }
                        if slot == 0 && (all_live || compiled.padding == 0) {
                            sink.emit(StagedWrite {
                                buffer: &input.name,
                                alloc: &target.device,
                                alloc_va: target.alloc_va,
                                alloc_size: target.alloc_size,
                                offset: target.offset,
                                addr: target.alloc_va + target.offset,
                                payload: StagedPayload::Uniform {
                                    byte: 0x00,
                                    len: nbytes,
                                },
                            })?;
                            return Ok(nbytes);
                        }
                        write_submission_scalars_direct(
                            scratch,
                            width,
                            lanes,
                            out_submission_rows,
                            compiled.padding,
                            |_| slot,
                        );
                    }
                    _ => unreachable!("direct prefill validated SUBMISSION_ROW"),
                }
            }
            sink.emit(StagedWrite {
                buffer: &input.name,
                alloc: &target.device,
                alloc_va: target.alloc_va,
                alloc_size: target.alloc_size,
                offset: target.offset,
                addr: target.alloc_va + target.offset,
                payload: StagedPayload::Bytes(&scratch[..nbytes]),
            })?;
            Ok(nbytes)
        }
        indexing::SCALAR => {
            let width = target.width;
            if compiled.source == LiveRows {
                let len = width as usize;
                let mut buf = [0u8; 8];
                match width {
                    8 => buf.copy_from_slice(&(lanes.len() as i64).to_le_bytes()),
                    4 => buf[..4].copy_from_slice(&(lanes.len() as i32).to_le_bytes()),
                    _ => unreachable!("validated LiveRows width 4|8"),
                }
                sink.emit(StagedWrite {
                    buffer: &input.name,
                    alloc: &target.device,
                    alloc_va: target.alloc_va,
                    alloc_size: target.alloc_size,
                    offset: target.offset,
                    addr: target.alloc_va + target.offset,
                    payload: StagedPayload::Bytes(&buf[..len]),
                })?;
                return Ok(len);
            }
            if compiled.source == ImageFeatureSlot {
                if batched {
                    let n = lanes.len();
                    let len = n * (width as usize);
                    if ctx.feature_slot == -1 {
                        sink.emit(StagedWrite {
                            buffer: &input.name,
                            alloc: &target.device,
                            alloc_va: target.alloc_va,
                            alloc_size: target.alloc_size,
                            offset: target.offset,
                            addr: target.alloc_va + target.offset,
                            payload: StagedPayload::Uniform { byte: 0xFF, len },
                        })?;
                    } else if ctx.feature_slot == 0 {
                        sink.emit(StagedWrite {
                            buffer: &input.name,
                            alloc: &target.device,
                            alloc_va: target.alloc_va,
                            alloc_size: target.alloc_size,
                            offset: target.offset,
                            addr: target.alloc_va + target.offset,
                            payload: StagedPayload::Uniform { byte: 0x00, len },
                        })?;
                    } else {
                        scratch.clear();
                        scratch.reserve(len);
                        for _ in 0..n {
                            push_scalar_le(scratch, width, ctx.feature_slot);
                        }
                        sink.emit(StagedWrite {
                            buffer: &input.name,
                            alloc: &target.device,
                            alloc_va: target.alloc_va,
                            alloc_size: target.alloc_size,
                            offset: target.offset,
                            addr: target.alloc_va + target.offset,
                            payload: StagedPayload::Bytes(&scratch[..len]),
                        })?;
                    }
                    return Ok(len);
                }
                let elems = target.row as usize;
                let len = elems * (width as usize);
                if ctx.feature_slot == -1 && (elems <= 1 || compiled.padding == -1) {
                    sink.emit(StagedWrite {
                        buffer: &input.name,
                        alloc: &target.device,
                        alloc_va: target.alloc_va,
                        alloc_size: target.alloc_size,
                        offset: target.offset,
                        addr: target.alloc_va + target.offset,
                        payload: StagedPayload::Uniform { byte: 0xFF, len },
                    })?;
                } else if ctx.feature_slot == 0 && (elems <= 1 || compiled.padding == 0) {
                    sink.emit(StagedWrite {
                        buffer: &input.name,
                        alloc: &target.device,
                        alloc_va: target.alloc_va,
                        alloc_size: target.alloc_size,
                        offset: target.offset,
                        addr: target.alloc_va + target.offset,
                        payload: StagedPayload::Uniform { byte: 0x00, len },
                    })?;
                } else {
                    scratch.clear();
                    scratch.reserve(len);
                    push_scalar_le(scratch, width, ctx.feature_slot);
                    for _ in 1..elems {
                        push_scalar_le(scratch, width, compiled.padding);
                    }
                    sink.emit(StagedWrite {
                        buffer: &input.name,
                        alloc: &target.device,
                        alloc_va: target.alloc_va,
                        alloc_size: target.alloc_size,
                        offset: target.offset,
                        addr: target.alloc_va + target.offset,
                        payload: StagedPayload::Bytes(&scratch[..len]),
                    })?;
                }
                return Ok(len);
            }
            if matches!(
                compiled.source,
                PromptLookaheadToken | PromptLookaheadLength
            ) {
                let len = (target.elements * width) as usize;
                sink.emit(StagedWrite {
                    buffer: &input.name,
                    alloc: &target.device,
                    alloc_va: target.alloc_va,
                    alloc_size: target.alloc_size,
                    offset: target.offset,
                    addr: target.alloc_va + target.offset,
                    payload: StagedPayload::Uniform { byte: 0x00, len },
                })?;
                return Ok(len);
            }
            // GrammarEnabled (SCALAR)
            let elems = target.row as usize;
            let len = elems * (width as usize);
            let elem0 = i64::from(ctx.grammar.is_some_and(|(_, on)| on));
            if elem0 == 0 && compiled.padding == 0 {
                sink.emit(StagedWrite {
                    buffer: &input.name,
                    alloc: &target.device,
                    alloc_va: target.alloc_va,
                    alloc_size: target.alloc_size,
                    offset: target.offset,
                    addr: target.alloc_va + target.offset,
                    payload: StagedPayload::Uniform { byte: 0x00, len },
                })?;
                return Ok(len);
            }
            scratch.clear();
            if elem0 == 0 && compiled.padding == -1 {
                scratch.resize(len, 0xFF);
                let w = width as usize;
                if scratch.len() >= w {
                    scratch[..w].fill(0);
                }
            } else {
                scratch.reserve(len);
                if elems > 0 {
                    push_scalar_le(scratch, width, elem0);
                    for _ in 1..elems {
                        push_scalar_le(scratch, width, compiled.padding);
                    }
                }
            }
            sink.emit(StagedWrite {
                buffer: &input.name,
                alloc: &target.device,
                alloc_va: target.alloc_va,
                alloc_size: target.alloc_size,
                offset: target.offset,
                addr: target.alloc_va + target.offset,
                payload: StagedPayload::Bytes(&scratch[..len]),
            })?;
            Ok(len)
        }
        _ => unreachable!("direct prefill validated indexing"),
    }
}

#[cfg(test)]
mod tests;
