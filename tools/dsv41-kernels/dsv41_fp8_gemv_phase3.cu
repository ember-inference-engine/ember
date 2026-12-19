// Ember-authored DSV4.1 kernel (Apache-2.0); keep in step with the shipped PTX.
//
// The batched GEMV computes rows = lanes × m against one weight plane.
// Its per-lane arithmetic and reduction order match the batch-1 control
// included below. Both are used by the multi-row decode coherence harness.
#ifndef DSV41_FP8_GEMV_PHASE3_CU
#define DSV41_FP8_GEMV_PHASE3_CU

#include "dsv41_fp8_gemv.cu"

#ifdef __CUDACC__
#include <cuda_fp16.h>
#endif

// ---------------------------------------------------------------------------
// Exact format paths used by the phase-3 kernels.
//
// E8M0: the byte is the biased f32 exponent.  The phase-2 helper calls
// ldexpf; this one builds the same f32 bit pattern directly.  The three
// cases that ldexpf has to special-case (0 -> 2^-127, 255 -> NaN) are kept
// explicit, so the values are bit-identical to dsv41_e8m0_to_float.
// ---------------------------------------------------------------------------
__host__ __device__ inline float dsv41_e8m0_to_float_bits(unsigned char v) {
    if (v == 255u) return dsv41_nan_value();
    union { unsigned u; float f; } c;
    if (v == 0u) {
        c.u = 0x00400000u;  // 2^-127: the smallest normal exponent is 2^-126
        return c.f;
    }
    c.u = (unsigned)v << 23;
    return c.f;
}

#if defined(__CUDACC__)
// Convert two adjacent E4M3 bytes in one instruction.  `pair` is the two-byte
// plane slice in little-endian order: the low byte becomes the low half of
// the f16x2 result.  A half can represent every finite E4M3 value exactly
// (max 448, min subnormal 2^-9), and half->f32 is exact, so the produced
// floats are the same values dsv41_e4m3_to_float returns.
__device__ __forceinline__ void dsv41_e4m3x2_to_float2(unsigned short pair,
                                                       float* lo, float* hi) {
    unsigned int h;
    asm("{cvt.rn.f16x2.e4m3x2 %0, %1;}" : "=r"(h) : "h"(pair));
    const __half2 v = *reinterpret_cast<const __half2*>(&h);
    *lo = __low2float(v);
    *hi = __high2float(v);
}
#endif

// Batched-kernel tile.  A block owns four columns and up to eight rows; K is
// walked in 1,024-element chunks (32 scale blocks).  The four weight columns
// for the current chunk live in shared memory (4 x 1,024 f32), the activation
// row is converted once into shared and read by all four warps, and each lane
// keeps one f32 accumulator per row.  The chunk order and the per-lane block
// order are the phase-2 kernel's order, so the result is bit-identical.
//
// 5 * (1,024 + 32) f32 = 21,120 B of static shared memory per block.  That is
// below the 48 KiB static limit and leaves four blocks per SM on sm_120; no
// dynamic-shared opt-in is required.
#define DSV41_BATCH_KCHUNK 1024u
#define DSV41_BATCH_CBLOCKS (DSV41_BATCH_KCHUNK / 32u)
#define DSV41_BATCH_ROWS 8u

// ---------------------------------------------------------------------------
// Multi-lane prefill: rows = lanes × m, one launch.
//
//   a    [rows, k]              FP8 E4M3, lane-major
//   a_s  [rows, k/32]           E8M0
//   b    [n, k]                 FP8 E4M3
//   b_s  [ceil(n/32), k/32]     E8M0
//   out  [rows, n]              BF16
//
// Launch: grid [ceil(n/4), ceil(rows/rows_per_block), 1], block 128,
// no dynamic shared.  rows_per_block is 1..8; the producer can trade weight
// reuse (larger tile) against row parallelism (smaller tile).
// ---------------------------------------------------------------------------
extern "C" __global__ void dsv41_fp8_gemv_batched_kernel(
        const unsigned char* __restrict__ a,
        const unsigned char* __restrict__ a_s,
        const unsigned char* __restrict__ b,
        const unsigned char* __restrict__ b_s,
        unsigned short* __restrict__ out,
        unsigned rows, unsigned n, unsigned k,
        unsigned rows_per_block) {
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5u;
    const unsigned col = blockIdx.x * 4u + warp;
    const bool valid_col = col < n;
    const unsigned blocks = k / 32u;

    __shared__ float sa[DSV41_BATCH_KCHUNK];
    __shared__ float sas[DSV41_BATCH_CBLOCKS];
    __shared__ float sb[4][DSV41_BATCH_KCHUNK];
    __shared__ float sbs[4][DSV41_BATCH_CBLOCKS];

    const unsigned row0 = blockIdx.y * rows_per_block;
    const unsigned nrows = row0 < rows
                               ? min(rows_per_block, rows - row0)
                               : 0u;
    float acc[DSV41_BATCH_ROWS];
    for (unsigned r = 0; r < DSV41_BATCH_ROWS; ++r) acc[r] = 0.0f;

    const unsigned chunks = (blocks + DSV41_BATCH_CBLOCKS - 1u) /
                            DSV41_BATCH_CBLOCKS;
    for (unsigned c = 0; c < chunks; ++c) {
        const unsigned j0 = c * DSV41_BATCH_CBLOCKS;
        const unsigned cb = min(DSV41_BATCH_CBLOCKS, blocks - j0);
        const unsigned ck = cb * 32u;

        // This warp's weight column for the chunk.  Four warps write four
        // different rows of sb/sbs, so no block-wide barrier is needed here;
        // the warp barrier makes the shared writes visible to the lanes that
        // read them in the dot loop.
        if (valid_col) {
            const unsigned char* bc = b + (size_t)col * k + (size_t)j0 * 32u;
            const unsigned char* bsc = b_s + (size_t)(col / 32u) * blocks + j0;
            for (unsigned i = lane * 2u; i < ck; i += 64u) {
                unsigned short pair;
                memcpy(&pair, bc + i, sizeof(pair));
                dsv41_e4m3x2_to_float2(pair, &sb[warp][i], &sb[warp][i + 1u]);
            }
            if (lane < cb)
                sbs[warp][lane] = dsv41_e8m0_to_float_bits(bsc[lane]);
            __syncwarp();
        }

        // Unrolled so acc[] stays in registers: a dynamic index would place
        // the eight row accumulators in local memory, which dominates the
        // small shapes.  Inactive rows still execute both barriers.
        #pragma unroll
        for (unsigned r = 0; r < DSV41_BATCH_ROWS; ++r) {
            const bool active = r < nrows;
            const unsigned row = row0 + r;
            if (active) {
                const unsigned char* ar = a + (size_t)row * k + (size_t)j0 * 32u;
                const unsigned char* asr = a_s + (size_t)row * blocks + j0;
                // One activation chunk, converted once and shared by all four
                // warps.  k and ck are multiples of 32, so the pair loop is exact.
                for (unsigned i = tid * 2u; i < ck; i += 2u * blockDim.x) {
                    unsigned short pair;
                    memcpy(&pair, ar + i, sizeof(pair));
                    dsv41_e4m3x2_to_float2(pair, &sa[i], &sa[i + 1u]);
                }
                for (unsigned q = tid; q < cb; q += blockDim.x)
                    sas[q] = dsv41_e8m0_to_float_bits(asr[q]);
            }
            __syncthreads();

            if (active && valid_col) {
                float a_r = acc[r];
                for (unsigned j = 0; j < cb; ++j) {
                    const float av = sa[j * 32u + lane];
                    const float bv = sb[warp][j * 32u + lane];
                    a_r = fmaf(av * bv, sas[j] * sbs[warp][j], a_r);
                }
                acc[r] = a_r;
            }
            __syncthreads();
        }
    }

    if (valid_col) {
        #pragma unroll
        for (unsigned r = 0; r < DSV41_BATCH_ROWS; ++r) {
            if (r >= nrows) break;
            float v = acc[r];
            v += __shfl_down_sync(0xffffffffu, v, 16);
            v += __shfl_down_sync(0xffffffffu, v, 8);
            v += __shfl_down_sync(0xffffffffu, v, 4);
            v += __shfl_down_sync(0xffffffffu, v, 2);
            v += __shfl_down_sync(0xffffffffu, v, 1);
            if (lane == 0)
                out[(size_t)(row0 + r) * n + col] = dsv41_float_to_bf16(v);
        }
    }
}

// Every row has the batch-1 reference's arithmetic and shares the weight plane.
inline void dsv41_fp8_gemv_batched_ref_host(const unsigned char* a,
                                            const unsigned char* a_s,
                                            const unsigned char* b,
                                            const unsigned char* b_s,
                                            unsigned short* out,
                                            unsigned rows, unsigned n, unsigned k) {
    dsv41_fp8_gemv_ref_host(a, a_s, b, b_s, out, rows, n, k);
}

#endif  // DSV41_FP8_GEMV_PHASE3_CU
