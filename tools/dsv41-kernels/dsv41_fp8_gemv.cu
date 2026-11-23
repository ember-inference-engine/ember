// Vendored from the flarepack kernel tree (Ember-authored, Apache-2.0); keep in
// step with the shipped PTX.
//
// kernels/dsv41_fp8_gemv.cu — first kernel of the kindle DSV41 line.
//
// FP8 GEMV for the checkpoint's `fp8_gemm` projections, restricted to the
// row-counts the model actually issues (prefill rows, decode8 rows, DSpark
// draft rows).  Layouts are the checkpoint's:
//
//   a     [m, k]            FP8 E4M3 (fn)   row-major, 32-value k blocks
//   a_s   [m, k/32]         E8M0            one scale per row x k block
//   b     [n, k]            FP8 E4M3 (fn)   row-major, 32-value k blocks
//   b_s   [ceil(n/32), k/32] E8M0           one scale per 32x32 weight block
//   out   [m, n]            BF16            row-major
//
// One warp per output element: lane `l` walks element `j*32 + l` of every
// 32-wide k block and accumulates fmaf(a*b, a_s*b_s, acc); the 32 lanes then
// tree-reduce with __shfl_down_sync and lane 0 stores the BF16 result.
// Launch: grid [ceil(n, 4), m, 1], block [128, 1, 1], no dynamic smem.
// A warp owns exactly one column, so no lane of an active warp is masked out
// by the row/column guard below and the full-mask shuffles stay well defined.
//
// The file also defines dsv41_fp8_gemv_ref_host: the same scalar arithmetic and
// the same tree-reduction shape in plain host code, so the CPU numeric checker
// (dsv41_fp8_gemv_check.cu) shares this translation unit's arithmetic instead
// of re-deriving it.
#ifndef DSV41_FP8_GEMV_CU
#define DSV41_FP8_GEMV_CU

#include <math.h>
#include <stddef.h>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

// ---------------------------------------------------------------------------
// Format conversion helpers.  All host+device and header-inline so the CPU
// reference and the kernel cannot drift apart.
// ---------------------------------------------------------------------------

__host__ __device__ inline float dsv41_nan_value() {
    union { unsigned u; float f; } c;
    c.u = 0x7fc00000u;  // quiet NaN
    return c.f;
}

// E4M3FN (torch.float8_e4m3fn): sign bit 7, 4-bit exponent, 3-bit mantissa,
// no infinities, 0x7f/0xff are NaN, max magnitude 448.
__host__ __device__ inline float dsv41_e4m3_to_float(unsigned char v) {
    const unsigned sign = (v >> 7) & 1u;
    const unsigned exp = (v >> 3) & 15u;
    const unsigned mant = v & 7u;
    float r;
    if (exp == 15u && mant == 7u) {
        r = dsv41_nan_value();
    } else if (exp == 0u) {
        // Subnormal: mant * 2^-9 (no implicit leading one).
        r = (float)mant * ldexpf(1.0f, -9);
    } else {
        r = (1.0f + (float)mant * 0.125f) * ldexpf(1.0f, (int)exp - 7);
    }
    return sign ? -r : r;
}

// E8M0 (torch.float8_e8m0fnu): the byte IS the biased exponent of 2^x, so
// 0 is 2^-127 (not zero) and 255 is NaN.  This asymmetry is why the product
// a_s*b_s is computed rather than the two values being multiplied into the
// fp8 operands.
__host__ __device__ inline float dsv41_e8m0_to_float(unsigned char v) {
    if (v == 255u) return dsv41_nan_value();
    return ldexpf(1.0f, (int)v - 127);
}

// IEEE f32 -> bf16 with round-to-nearest-even on the 16 dropped bits.  The
// round-up may carry into the exponent (and from the exponent into infinity),
// which is exactly what the bit increment does.  NaN payloads survive: the
// quiet bit is set and the high mantissa bits are kept.
__host__ __device__ inline unsigned short dsv41_float_to_bf16(float f) {
    union { float f; unsigned u; } c;
    c.f = f;
    const unsigned u = c.u;
    const unsigned sign = u & 0x80000000u;
    const unsigned exp = (u >> 23) & 0xffu;
    const unsigned mant = u & 0x7fffffu;
    if (exp == 0xffu) {
        if (mant == 0u) return (unsigned short)((sign >> 16) | 0x7f80u);  // inf
        return (unsigned short)((sign >> 16) | 0x7f80u | (mant >> 16) | 0x0040u);
    }
    const unsigned lsb = (u >> 16) & 1u;
    const unsigned rounded = u + 0x7fffu + lsb;
    return (unsigned short)(rounded >> 16);
}

__host__ __device__ inline float dsv41_bf16_to_float(unsigned short v) {
    union { unsigned u; float f; } c;
    c.u = (unsigned)v << 16;
    return c.f;
}

// Sum of one lane's share of a column: for each 32-element k block j,
// acc += fmaf(a[j*32+lane] * b[j*32+lane], a_s[j] * b_s[j], acc).
__host__ __device__ inline float dsv41_lane_dot(const unsigned char* a,
                                               const unsigned char* b,
                                               const unsigned char* as,
                                               const unsigned char* bs,
                                               unsigned k, unsigned lane) {
    float acc = 0.0f;
    const unsigned blocks = k / 32u;
    for (unsigned j = 0; j < blocks; ++j) {
        const float av = dsv41_e4m3_to_float(a[j * 32u + lane]);
        const float bv = dsv41_e4m3_to_float(b[j * 32u + lane]);
        const float s = dsv41_e8m0_to_float(as[j]) * dsv41_e8m0_to_float(bs[j]);
        acc = fmaf(av * bv, s, acc);
    }
    return acc;
}

// ---------------------------------------------------------------------------
// Device kernel (frozen ABI — see the DSV41 kernel catalog).
// ---------------------------------------------------------------------------
extern "C" __global__ void dsv41_fp8_gemv_kernel(const unsigned char* a,
                                                 const unsigned char* a_s,
                                                 const unsigned char* b,
                                                 const unsigned char* b_s,
                                                 unsigned short* out,
                                                 unsigned m, unsigned n,
                                                 unsigned k) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned col = blockIdx.x * 4u + warp;
    const unsigned row = blockIdx.y;
    if (row >= m || col >= n) return;

    const unsigned blocks = k / 32u;
    float acc = dsv41_lane_dot(a + (size_t)row * k, b + (size_t)col * k,
                               a_s + (size_t)row * blocks,
                               b_s + (size_t)(col / 32u) * blocks, k, lane);
    acc += __shfl_down_sync(0xffffffffu, acc, 16);
    acc += __shfl_down_sync(0xffffffffu, acc, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 4);
    acc += __shfl_down_sync(0xffffffffu, acc, 2);
    acc += __shfl_down_sync(0xffffffffu, acc, 1);
    if (lane == 0) out[(size_t)row * n + col] = dsv41_float_to_bf16(acc);
}

// ---------------------------------------------------------------------------
// Host reference: identical arithmetic, identical reduction order.  Not
// __global__; used only by the CPU checker.
// ---------------------------------------------------------------------------
inline void dsv41_fp8_gemv_ref_host(const unsigned char* a,
                                    const unsigned char* a_s,
                                    const unsigned char* b,
                                    const unsigned char* b_s,
                                    unsigned short* out,
                                    unsigned m, unsigned n, unsigned k) {
    const unsigned blocks = k / 32u;
    for (unsigned row = 0; row < m; ++row) {
        for (unsigned col = 0; col < n; ++col) {
            float lane[32];
            for (unsigned l = 0; l < 32u; ++l) {
                lane[l] = dsv41_lane_dot(a + (size_t)row * k, b + (size_t)col * k,
                                         a_s + (size_t)row * blocks,
                                         b_s + (size_t)(col / 32u) * blocks, k, l);
            }
            // Same tree as the warp's shfl_down chain: offset 16 first, then
            // 8/4/2/1, each live lane adding its partner.
            for (unsigned off = 16u; off >= 1u; off >>= 1) {
                for (unsigned l = 0; l < off; ++l) lane[l] += lane[l + off];
            }
            out[(size_t)row * n + col] = dsv41_float_to_bf16(lane[0]);
        }
    }
}

#endif  // DSV41_FP8_GEMV_CU
