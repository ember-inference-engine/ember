// Kindle DSV41 phase 5: Ember-owned multi-row decode kernels.
//
// The DSV41 package's decode graph is device code we cannot inspect: its
// attention split/combine nodes bake the per-row argument order into the
// signed graph, and a multi-row launch whose rows address each other's pages
// fails with one lane's tokens flipping while the staged bytes are identical
// (the phase-5 ticket). This file is the Ember-owned replacement step: a
// split/combine attention pair whose row axis is explicit, followed by the
// checkpoint's activation quantizer and FP8 GEMV.
//
// The step is `rows` independent rows in one launch:
//
//   row r -> slots[r]                       (page-table row; per-row state)
//         -> positions[r]                   (attention extent for this row)
//         -> page_table[slots[r] * page_stride + p / page_tokens]
//
// `rows` is an explicit argument, not a graph geometry. Every block is
// `(head group, row, split)`; it reads only row `r`'s slot, page row,
// position and partial band, so one row cannot observe another row's state.
// The partial and output layouts are the catalog's `attn_split_kernel` /
// `attn_combine_kernel` layouts, so a package graph can be patched without
// changing its edges, page table, window or sampling semantics.
//
// The FP8 path is the phase-4 translation unit included below: the
// checkpoint's `dsv41_act_quant_kernel` writes the A/a_s plane and the
// phase-3 `dsv41_fp8_gemv_batched_kernel` computes `rows` logit rows against
// one weight plane. The phase-2 batch-1 `dsv41_fp8_gemv_kernel` is included
// unchanged as the control arm. All three kernels are from the phase-2/3/4
// receipts; this file adds only the attention pair.
//
// Guards (checked by the host planner before any launch):
//   kv_heads == 1, 1 <= heads, head_dim % 8 == 0, 8 <= head_dim <= 512,
//   page_tokens > 0, page_stride > 0, 1 <= splits <= 128, rows >= 1.
// A shape outside these keeps the package's own kernel.

#include "../dsv41-kernels/dsv41_fp8_gemv_phase4.cu"

#include <cuda_bf16.h>

using mdr_bf16 = __nv_bfloat16;

// Positions staged per shared-memory tile, as in the M22 kernel: 32 x 512 x
// 2 x 2 B = 64 KiB for the widest head this step accepts.
#define MDR_TILE 32u
// One warp owns one query head; 16 floats per lane = 512 elements per warp.
#define MDR_MAXK 16u
// One block stages a K/V tile once and computes up to eight query heads.
#define MDR_WARPS 8u
// The combine kernel folds at most 128 splits through a shared weight table.
#define MDR_MAX_SPLITS 128u

__device__ __forceinline__ float mdr_to_f(mdr_bf16 x) {
    return __bfloat162float(x);
}

// ---------------------------------------------------------------------------
// Split: grid [ceil(heads / 8), rows, splits], block [256, 1, 1].
//
// Argument order and widths are `attn_split_kernel`'s (eight pointers, then
// slot_step, rows, heads, kv_heads, head_dim, page_tokens, scale,
// pos_stride, window, page_stride). The partial layout is
// [row][head][split][m, l, acc[head_dim]] floats, unnormalised.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 1)
dsv41_multirow_attn_split_kernel(
        const mdr_bf16* __restrict__ q,
        const mdr_bf16* __restrict__ k,
        const mdr_bf16* __restrict__ v,
        float* __restrict__ partials,
        const int* __restrict__ page_table,
        const int* __restrict__ slots,
        const long long* __restrict__ positions,
        const int* __restrict__ live,
        unsigned slot_step,
        unsigned rows,
        unsigned heads,
        unsigned kv_heads,
        unsigned head_dim,
        unsigned page_tokens,
        float scale,
        unsigned pos_stride,
        unsigned window,
        unsigned page_stride) {
    const unsigned row = blockIdx.y;
    const unsigned split = blockIdx.z;
    const unsigned splits = gridDim.z;
    if (row >= rows) return;
    if (live != 0 && row >= (unsigned)*live) return;
    // Every query head of an MLA decode reads the same latent row, so this
    // kernel stages one K/V tile for one K/V head. A per-head cache is the
    // package's kernel's shape, not this one's.
    if (kv_heads != 1u) return;
    if (page_tokens == 0u || page_stride == 0u) return;

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5u;
    const unsigned head = blockIdx.x * MDR_WARPS + warp;

    // Per-row state. `slots` names the page-table row; `positions` is the
    // row's own attention extent. A null `slots` falls back to the row index
    // (the batch-1 staging shape).
    const unsigned slot_row = row * (slot_step == 0u ? 1u : slot_step);
    const int page_row = slots != 0 ? slots[slot_row] : (int)slot_row;
    const int* pages = page_table + (size_t)(unsigned)page_row * page_stride;
    const unsigned pos_q = (unsigned)positions[(size_t)row * (pos_stride == 0u ? 1u : pos_stride)];
    // Same causal extent the package's decode kernels use: the query position
    // (not a query count), plus the query-relative sliding window.
    const unsigned n = pos_q + 1u;
    const unsigned p0 = (window != 0u && n > window) ? n - window : 0u;
    const unsigned total = n - p0;
    if (total == 0u) return;
    const unsigned per = (total + splits - 1u) / splits;
    const unsigned lo = p0 + split * per;
    const unsigned hi = (lo + per < n) ? lo + per : n;
    extern __shared__ mdr_bf16 tile[];
    mdr_bf16* tk = tile;
    mdr_bf16* tv = tile + (size_t)MDR_TILE * head_dim;

    const bool compute = head < heads;
    const unsigned kk = (head_dim + 31u) >> 5u;
    float qv[MDR_MAXK];
#pragma unroll
    for (unsigned j = 0; j < MDR_MAXK; ++j) {
        const unsigned d = lane + j * 32u;
        qv[j] = (compute && j < kk && d < head_dim)
                    ? mdr_to_f(q[((size_t)row * heads + head) * head_dim + d])
                    : 0.0f;
    }

    float acc[MDR_MAXK];
#pragma unroll
    for (unsigned j = 0; j < MDR_MAXK; ++j) acc[j] = 0.0f;
    float m = __int_as_float(0xff800000u);
    float l = 0.0f;

    const unsigned u4 = head_dim >> 3;   // 16 B copies per K/V row
    for (unsigned base = lo; base < hi; base += MDR_TILE) {
        const unsigned cnt = (hi - base < MDR_TILE) ? hi - base : MDR_TILE;
        // One K/V element is read by this block once and reused by every
        // query head in the group through shared memory.
        for (unsigned u = tid; u < cnt * u4; u += blockDim.x) {
            const unsigned t = u / u4;
            const unsigned c = u - t * u4;
            const unsigned p = base + t;
            const unsigned page = (unsigned)pages[p / page_tokens];
            const size_t token = (size_t)page * page_tokens + (p % page_tokens);
            const size_t at = token * head_dim + (size_t)c * 8u;
            *reinterpret_cast<uint4*>(tk + (size_t)t * head_dim + (size_t)c * 8u) =
                *reinterpret_cast<const uint4*>(k + at);
            *reinterpret_cast<uint4*>(tv + (size_t)t * head_dim + (size_t)c * 8u) =
                *reinterpret_cast<const uint4*>(v + at);
        }
        __syncthreads();
        if (compute) {
            for (unsigned t = 0; t < cnt; ++t) {
                const mdr_bf16* kh = tk + (size_t)t * head_dim;
                const mdr_bf16* vh = tv + (size_t)t * head_dim;
                float dot = 0.0f;
#pragma unroll
                for (unsigned j = 0; j < MDR_MAXK; ++j) {
                    const unsigned d = lane + j * 32u;
                    if (j < kk && d < head_dim) dot += qv[j] * mdr_to_f(kh[d]);
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    dot += __shfl_down_sync(0xffffffffu, dot, off);
                const float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
                const float m_new = fmaxf(m, score);
                const float corr = __expf(m - m_new);
                const float pv = __expf(score - m_new);
                l = l * corr + pv;
#pragma unroll
                for (unsigned j = 0; j < MDR_MAXK; ++j) {
                    const unsigned d = lane + j * 32u;
                    if (j < kk && d < head_dim)
                        acc[j] = acc[j] * corr + pv * mdr_to_f(vh[d]);
                }
                m = m_new;
            }
        }
        __syncthreads();
    }

    if (compute) {
        float* bp = partials +
                    (((size_t)row * heads + head) * splits + split) * (head_dim + 2);
        if (lane == 0u) {
            bp[0] = l > 0.0f ? m : __int_as_float(0xff800000u);
            bp[1] = l;
        }
#pragma unroll
        for (unsigned j = 0; j < MDR_MAXK; ++j) {
            const unsigned d = lane + j * 32u;
            if (j < kk && d < head_dim) bp[2 + d] = acc[j];
        }
    }
}

// ---------------------------------------------------------------------------
// Combine: grid [heads, rows, 1], block [128, 1, 1].
//
// Argument order is `attn_combine_kernel`'s: partials, out, rows, heads,
// head_dim, splits. Splits are folded in index order 0..splits-1 and the
// weights are computed once per (row, head), so a row's output is a function
// of that row's partial band alone.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 1)
dsv41_multirow_attn_combine_kernel(
        const float* __restrict__ partials,
        mdr_bf16* __restrict__ out,
        unsigned rows,
        unsigned heads,
        unsigned head_dim,
        unsigned splits) {
    const unsigned row = blockIdx.y;
    const unsigned head = blockIdx.x;
    if (row >= rows || head >= heads) return;
    if (splits == 0u || splits > MDR_MAX_SPLITS) return;

    const unsigned tid = threadIdx.x;
    const size_t stride = (size_t)head_dim + 2u;
    const float* bp = partials + ((size_t)row * heads + head) * splits * stride;

    __shared__ float weight[MDR_MAX_SPLITS];
    __shared__ float denom;
    if (tid == 0u) {
        float m = __int_as_float(0xff800000u);
        for (unsigned s = 0; s < splits; ++s) m = fmaxf(m, bp[(size_t)s * stride]);
        float d = 0.0f;
        for (unsigned s = 0; s < splits; ++s) {
            const float w = __expf(bp[(size_t)s * stride] - m);
            weight[s] = w;
            d += w * bp[(size_t)s * stride + 1u];
        }
        denom = d;
    }
    __syncthreads();

    mdr_bf16* dst = out + ((size_t)row * heads + head) * head_dim;
    if (!(denom > 0.0f)) {
        for (unsigned d = tid; d < head_dim; d += blockDim.x)
            dst[d] = __float2bfloat16_rn(0.0f);
        return;
    }
    for (unsigned d = tid; d < head_dim; d += blockDim.x) {
        float sum = 0.0f;
        for (unsigned s = 0; s < splits; ++s)
            sum += bp[(size_t)s * stride + 2u + d] * weight[s];
        dst[d] = __float2bfloat16_rn(sum / denom);
    }
}
