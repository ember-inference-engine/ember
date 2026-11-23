// M22 — decode attention that reads each K/V element once per query head *group*.
//
// Root cause this fixes (measured, see docs/long-context-decode-2026-10-31.md):
// Gemma 4 E2B's text stack has 8 query heads and 1 K/V head, so on a decode step
// the package's `attn_split_kernel` launches one block per (query head, split)
// and every one of the 8 blocks streams the same 256 MiB of K/V for a 131k
// context. Nsight Compute on that launch at 131,072 keys: L2 (LTS) throughput
// 83% of peak, DRAM 12.5% — the K/V is deduplicated in L2, and the *L2* becomes
// the wall: 2.0 GiB of L2 reads per layer, 1.2 ms, 7 full-attention layers =
// 8.4 ms of the 21.8 ms decode step.
//
// This kernel is the same split-KV online softmax with the split axis unchanged,
// but a block owns ONE split for ALL query heads of the K/V head: the K/V tile
// is staged in shared memory once and the block's eight warps each own one query
// head. L2 traffic falls by the 8x head amplification, so the phase becomes
// compute/DRAM bound instead of L2-request bound. It publishes exactly the
// partial layout `attn_combine_kernel` already consumes, so the package's own
// combine kernel still folds the splits and the graph keeps its dependency
// edges, page table, window and sampling semantics.
//
// Guards (enforced by `decode_attn::supported` before this kernel is selected):
//   kv_heads == 1 (every query head shares the K/V head whose tile is staged),
//   1 <= heads <= 8 (one warp per query head), head_dim % 8 == 0 (16 B tile
//   copies), 8 <= head_dim <= 512 (FLASH_MAXK-style 16-float register budget).
// Anything else keeps the package's `attn_split_kernel`, byte for byte.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

using bf16 = __nv_bfloat16;

__device__ __forceinline__ float m22_to_f(bf16 x) { return __bfloat162float(x); }

// Positions staged per shared-memory tile. 32 x 512 x 2 x 2 B = 64 KiB for the
// 512-wide full-attention layers and 32 KiB for the 256-wide sliding ones.
#define M22_TILE 32u
// Register accumulator budget: 16 floats per lane = 512 elements per warp, the
// widest head this kernel accepts.
#define M22_MAXK 16u

extern "C" __global__ void __launch_bounds__(256, 1) m22_decode_heads_kernel(
    const bf16* q, const bf16* k, const bf16* v, float* partials,
    const int* page_table, const int* slots, const long long* positions,
    const int* live, unsigned slot_step, unsigned rows, unsigned heads,
    unsigned kv_heads, unsigned head_dim, unsigned page_tokens, float scale,
    unsigned pos_stride, unsigned window, unsigned page_stride) {
    const unsigned row = blockIdx.y;      // lane (graph row), gridDim.x is always 1
    const unsigned split = blockIdx.z;
    const unsigned splits = gridDim.z;
    if (live != 0 && row >= (unsigned)*live) return;
    if (kv_heads != 1u) return;           // guarded by the runtime selector

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned head = tid >> 5u;      // one warp per query head
    const unsigned K = (head_dim + 31u) >> 5u;

    const unsigned slot_row = row * slot_step;
    const int* pages = page_table + (size_t)(slots != 0 ? (unsigned)slots[slot_row] : slot_row) * page_stride;
    const unsigned pos_q = (unsigned)positions[(size_t)(rows > 1u ? row : 0u) * pos_stride];
    // Same causal extent the package's decode kernels use: the query position
    // (not a query count), plus the query-relative sliding window.
    const unsigned n = pos_q + 1u;
    const unsigned p0 = (window != 0u && n > window) ? n - window : 0u;
    const unsigned total = n - p0;
    const unsigned per = (total + splits - 1u) / splits;
    const unsigned lo = p0 + split * per;
    const unsigned hi = (lo + per < n) ? lo + per : n;

    extern __shared__ bf16 tile[];                       // K then V, [M22_TILE][head_dim]
    bf16* tk = tile;
    bf16* tv = tile + (size_t)M22_TILE * head_dim;

    float qv[M22_MAXK];
    const bool compute = head < heads;
#pragma unroll
    for (unsigned j = 0; j < M22_MAXK; ++j) {
        const unsigned d = lane + j * 32u;
        qv[j] = (compute && j < K && d < head_dim)
                    ? m22_to_f(q[((size_t)row * heads + head) * head_dim + d])
                    : 0.0f;
    }

    float acc[M22_MAXK];
#pragma unroll
    for (unsigned j = 0; j < M22_MAXK; ++j) acc[j] = 0.0f;
    float m = __int_as_float(0xff800000u);
    float l = 0.0f;

    const unsigned u4 = head_dim >> 3;   // 16 B copies per K/V row
    for (unsigned base = lo; base < hi; base += M22_TILE) {
        const unsigned cnt = (hi - base < M22_TILE) ? hi - base : M22_TILE;
        // Cooperative, vectorised tile load: one K/V element is read by this
        // block exactly once and reused by every query head through smem.
        for (unsigned u = tid; u < cnt * u4; u += blockDim.x) {
            const unsigned t = u / u4;
            const unsigned c = u - t * u4;
            const unsigned p = base + t;
            const unsigned page = (unsigned)pages[p / page_tokens];
            const size_t slot = ((size_t)page * page_tokens + (p % page_tokens)) * kv_heads;
            const size_t at = slot * head_dim + (size_t)c * 8u;
            *reinterpret_cast<uint4*>(tk + (size_t)t * head_dim + (size_t)c * 8u) =
                *reinterpret_cast<const uint4*>(k + at);
            *reinterpret_cast<uint4*>(tv + (size_t)t * head_dim + (size_t)c * 8u) =
                *reinterpret_cast<const uint4*>(v + at);
        }
        __syncthreads();
        if (compute) {
            for (unsigned t = 0; t < cnt; ++t) {
                const bf16* kh = tk + (size_t)t * head_dim;
                const bf16* vh = tv + (size_t)t * head_dim;
                float dot = 0.0f;
#pragma unroll
                for (unsigned j = 0; j < M22_MAXK; ++j) {
                    const unsigned d = lane + j * 32u;
                    if (j < K && d < head_dim) dot += qv[j] * m22_to_f(kh[d]);
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
                const float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
                const float m_new = fmaxf(m, score);
                const float corr = __expf(m - m_new);
                const float pv = __expf(score - m_new);
                l = l * corr + pv;
#pragma unroll
                for (unsigned j = 0; j < M22_MAXK; ++j) {
                    const unsigned d = lane + j * 32u;
                    if (j < K && d < head_dim) acc[j] = acc[j] * corr + pv * m22_to_f(vh[d]);
                }
                m = m_new;
            }
        }
        __syncthreads();
    }

    // The package's partial layout (attn_split_kernel's), unnormalised: the
    // caller's attn_combine_kernel weights each split by exp(m - M).
    if (compute) {
        float* bp = partials + (((size_t)row * heads + head) * splits + split) * (head_dim + 2);
        if (lane == 0u) {
            bp[0] = l > 0.0f ? m : __int_as_float(0xff800000u);
            bp[1] = l;
        }
#pragma unroll
        for (unsigned j = 0; j < M22_MAXK; ++j) {
            const unsigned d = lane + j * 32u;
            if (j < K && d < head_dim) bp[2 + d] = acc[j];
        }
    }
}
