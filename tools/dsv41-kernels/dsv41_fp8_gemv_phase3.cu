// Vendored from the flarepack kernel tree (Ember-authored, Apache-2.0); keep in
// step with the shipped PTX.
//
// kernels/dsv41_fp8_gemv_phase3.cu — kindle DSV41 phase 3 kernels.
//
// The phase-2 file `dsv41_fp8_gemv.cu` is included unchanged so its cubin
// (`dsv41_fp8_gemv_kernel.cubin`, 9,016 B, sha256 5547235e…) remains
// reproducible from the same source.  This translation unit adds two kernels:
//
//   dsv41_fp8_gemv_batched_kernel
//       The multi-lane prefill path.  One launch computes `rows = lanes × m`
//       output rows against one weight plane, where each lane owns a
//       contiguous `m`-row A slice (lane-major).  A block keeps one row's
//       activation tile in shared memory and reuses it across its four output
//       columns, and (for K/32 <= DSV41_BATCH_MAX_BLOCKS) caches each warp's
//       weight column in registers across all rows.  The per-output
//       arithmetic is the frozen ABI's arithmetic in the same order: the
//       result is bit-identical to running the batch-1 kernel once per lane.
//
//   dsv41_fp8_gemv_decode_v2_kernel
//       The decode GEMV (M = 1) for the full-size DSV41 shapes.  It keeps the
//       frozen ABI's lane/block/scale/reduction order but converts two
//       independent blocks per instruction with the hardware
//       `cvt.rn.f16x2.e4m3x2` op and constructs E8M0 floats from their
//       exponent bits instead of calling ldexpf.  Both substitutions produce
//       the identical f32 values, so the output is bit-identical to the
//       phase-2 kernel; only the instruction count changes.
//
// The host reference wrappers at the bottom are the same arithmetic used by
// the CPU checker, so a fixture that passes on the host cannot be rescued by
// a kernel-side rounding difference.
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

// ---------------------------------------------------------------------------
// Decode GEMV (M = 1) for the full-size DSV41 shapes.
//
// Same frozen layout, grid [ceil(n,4), 1, 1], block 128, and per-lane
// reduction as dsv41_fp8_gemv_kernel.  Four K/32 blocks are processed per
// loop step: each step packs two independent block bytes per operand into
// one 16-bit pair and converts both with one hardware FP8->half op.  The
// lane accumulates them in the original block order (j, j+1, j+2, j+3), so
// the f32 result and the shuffle tree are unchanged.
// ---------------------------------------------------------------------------
extern "C" __global__ void dsv41_fp8_gemv_decode_v2_kernel(
        const unsigned char* __restrict__ a,
        const unsigned char* __restrict__ a_s,
        const unsigned char* __restrict__ b,
        const unsigned char* __restrict__ b_s,
        unsigned short* __restrict__ out,
        unsigned n, unsigned k) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5u;
    const unsigned col = blockIdx.x * 4u + warp;
    if (col >= n) return;

    const unsigned blocks = k / 32u;
    const unsigned char* ar = a;
    const unsigned char* asr = a_s;
    const unsigned char* bc = b + (size_t)col * k;
    const unsigned char* bsc = b_s + (size_t)(col / 32u) * blocks;

    float acc = 0.0f;
    unsigned j = 0;
    for (; j + 3u < blocks; j += 4u) {
        // Two independent block pairs per operand.  The byte order inside
        // each pair follows the block order, and the two fmaf calls below
        // run in the same order the phase-2 kernel would run four iterations.
        unsigned short ap0 = (unsigned short)(ar[(j + 0u) * 32u + lane] |
                                              (ar[(j + 1u) * 32u + lane] << 8));
        unsigned short bp0 = (unsigned short)(bc[(j + 0u) * 32u + lane] |
                                              (bc[(j + 1u) * 32u + lane] << 8));
        unsigned short ap1 = (unsigned short)(ar[(j + 2u) * 32u + lane] |
                                              (ar[(j + 3u) * 32u + lane] << 8));
        unsigned short bp1 = (unsigned short)(bc[(j + 2u) * 32u + lane] |
                                              (bc[(j + 3u) * 32u + lane] << 8));
        float a0, a1, b0, b1, a2, a3, b2, b3;
        dsv41_e4m3x2_to_float2(ap0, &a0, &a1);
        dsv41_e4m3x2_to_float2(bp0, &b0, &b1);
        dsv41_e4m3x2_to_float2(ap1, &a2, &a3);
        dsv41_e4m3x2_to_float2(bp1, &b2, &b3);
        const float s0 = dsv41_e8m0_to_float_bits(asr[j + 0u]) *
                         dsv41_e8m0_to_float_bits(bsc[j + 0u]);
        const float s1 = dsv41_e8m0_to_float_bits(asr[j + 1u]) *
                         dsv41_e8m0_to_float_bits(bsc[j + 1u]);
        const float s2 = dsv41_e8m0_to_float_bits(asr[j + 2u]) *
                         dsv41_e8m0_to_float_bits(bsc[j + 2u]);
        const float s3 = dsv41_e8m0_to_float_bits(asr[j + 3u]) *
                         dsv41_e8m0_to_float_bits(bsc[j + 3u]);
        acc = fmaf(a0 * b0, s0, acc);
        acc = fmaf(a1 * b1, s1, acc);
        acc = fmaf(a2 * b2, s2, acc);
        acc = fmaf(a3 * b3, s3, acc);
    }
    for (; j < blocks; ++j) {
        const float av = dsv41_e4m3_to_float(ar[j * 32u + lane]);
        const float bv = dsv41_e4m3_to_float(bc[j * 32u + lane]);
        const float s = dsv41_e8m0_to_float_bits(asr[j]) *
                        dsv41_e8m0_to_float_bits(bsc[j]);
        acc = fmaf(av * bv, s, acc);
    }
    acc += __shfl_down_sync(0xffffffffu, acc, 16);
    acc += __shfl_down_sync(0xffffffffu, acc, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 4);
    acc += __shfl_down_sync(0xffffffffu, acc, 2);
    acc += __shfl_down_sync(0xffffffffu, acc, 1);
    if (lane == 0) out[col] = dsv41_float_to_bf16(acc);
}

// ---------------------------------------------------------------------------
// Decode GEMV with K split four ways (one warp per K segment, one block per
// output column).  The full-size DSV41 decode shapes have as few as 512
// columns; one warp per column leaves the SMs with too few warps to cover
// HBM latency.  Four warps per column cut each warp's K range to a quarter
// and raise the warp count fourfold.  The per-warp segment keeps the exact
// phase-2 lane/block order; only the final combination is a four-way sum of
// segment partials, so this kernel is validated against the batch-1 result
// with a tolerance rather than bit-exactly.
//
// Launch: grid [n, 1, 1], block 128, no dynamic shared.
// ---------------------------------------------------------------------------
extern "C" __global__ void dsv41_fp8_gemv_decode_split_kernel(
        const unsigned char* __restrict__ a,
        const unsigned char* __restrict__ a_s,
        const unsigned char* __restrict__ b,
        const unsigned char* __restrict__ b_s,
        unsigned short* __restrict__ out,
        unsigned n, unsigned k) {
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5u;
    const unsigned col = blockIdx.x;
    const unsigned blocks = k / 32u;
    const unsigned per = (blocks + 3u) / 4u;
    const unsigned j0 = warp * per;
    const unsigned j1 = min(j0 + per, blocks);

    const unsigned char* ar = a;
    const unsigned char* asr = a_s;
    const unsigned char* bc = b + (size_t)col * k;
    const unsigned char* bsc = b_s + (size_t)(col / 32u) * blocks;

    float acc = 0.0f;
    unsigned j = j0;
    for (; j + 3u < j1; j += 4u) {
        unsigned short ap0 = (unsigned short)(ar[(j + 0u) * 32u + lane] |
                                              (ar[(j + 1u) * 32u + lane] << 8));
        unsigned short bp0 = (unsigned short)(bc[(j + 0u) * 32u + lane] |
                                              (bc[(j + 1u) * 32u + lane] << 8));
        unsigned short ap1 = (unsigned short)(ar[(j + 2u) * 32u + lane] |
                                              (ar[(j + 3u) * 32u + lane] << 8));
        unsigned short bp1 = (unsigned short)(bc[(j + 2u) * 32u + lane] |
                                              (bc[(j + 3u) * 32u + lane] << 8));
        float a0, a1, b0, b1, a2, a3, b2, b3;
        dsv41_e4m3x2_to_float2(ap0, &a0, &a1);
        dsv41_e4m3x2_to_float2(bp0, &b0, &b1);
        dsv41_e4m3x2_to_float2(ap1, &a2, &a3);
        dsv41_e4m3x2_to_float2(bp1, &b2, &b3);
        acc = fmaf(a0 * b0, dsv41_e8m0_to_float_bits(asr[j + 0u]) *
                            dsv41_e8m0_to_float_bits(bsc[j + 0u]), acc);
        acc = fmaf(a1 * b1, dsv41_e8m0_to_float_bits(asr[j + 1u]) *
                            dsv41_e8m0_to_float_bits(bsc[j + 1u]), acc);
        acc = fmaf(a2 * b2, dsv41_e8m0_to_float_bits(asr[j + 2u]) *
                            dsv41_e8m0_to_float_bits(bsc[j + 2u]), acc);
        acc = fmaf(a3 * b3, dsv41_e8m0_to_float_bits(asr[j + 3u]) *
                            dsv41_e8m0_to_float_bits(bsc[j + 3u]), acc);
    }
    for (; j < j1; ++j) {
        const float av = dsv41_e4m3_to_float(ar[j * 32u + lane]);
        const float bv = dsv41_e4m3_to_float(bc[j * 32u + lane]);
        acc = fmaf(av * bv, dsv41_e8m0_to_float_bits(asr[j]) *
                            dsv41_e8m0_to_float_bits(bsc[j]), acc);
    }
    acc += __shfl_down_sync(0xffffffffu, acc, 16);
    acc += __shfl_down_sync(0xffffffffu, acc, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 4);
    acc += __shfl_down_sync(0xffffffffu, acc, 2);
    acc += __shfl_down_sync(0xffffffffu, acc, 1);

    __shared__ float partial[4];
    if (lane == 0) partial[warp] = acc;
    __syncthreads();
    if (warp == 0 && lane == 0) {
        // Fixed order, so the combination is deterministic.
        float v = partial[0] + partial[1];
        v += partial[2];
        v += partial[3];
        out[col] = dsv41_float_to_bf16(v);
    }
}

// ---------------------------------------------------------------------------
// Host twins.  The batched kernel is row-parallel: every output row uses the
// batch-1 kernel's exact per-lane dot and tree, with the same weight plane.
// The decode-v2 kernel is the M = 1 batch-1 arithmetic.  Both wrappers call
// the phase-2 host reference so the CPU checker and the GPU compare against
// one arithmetic definition.
// ---------------------------------------------------------------------------
inline void dsv41_fp8_gemv_batched_ref_host(const unsigned char* a,
                                            const unsigned char* a_s,
                                            const unsigned char* b,
                                            const unsigned char* b_s,
                                            unsigned short* out,
                                            unsigned rows, unsigned n, unsigned k) {
    dsv41_fp8_gemv_ref_host(a, a_s, b, b_s, out, rows, n, k);
}

// The split kernel's four segment partials are combined in a different order
// from the batch-1 sum; this wrapper bounds the difference with a tolerance in
// the checker rather than claiming bit equality.
inline void dsv41_fp8_gemv_decode_split_ref_host(const unsigned char* a,
                                                 const unsigned char* a_s,
                                                 const unsigned char* b,
                                                 const unsigned char* b_s,
                                                 unsigned short* out,
                                                 unsigned n, unsigned k) {
    dsv41_fp8_gemv_ref_host(a, a_s, b, b_s, out, 1u, n, k);
}

inline void dsv41_fp8_gemv_decode_v2_ref_host(const unsigned char* a,
                                              const unsigned char* a_s,
                                              const unsigned char* b,
                                              const unsigned char* b_s,
                                              unsigned short* out,
                                              unsigned n, unsigned k) {
    dsv41_fp8_gemv_ref_host(a, a_s, b, b_s, out, 1u, n, k);
}

#endif  // DSV41_FP8_GEMV_PHASE3_CU
