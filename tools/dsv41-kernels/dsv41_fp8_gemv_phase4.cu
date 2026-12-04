// The activation quantizer is adapted from DeepSeek V4.1 inference/kernel.py,
// Copyright (c) 2023 DeepSeek, MIT License. Modified by The Ember Authors.
// It quantizes BF16 activations into FP8 values and E8M0 block scales for GEMV.
#ifndef DSV41_FP8_GEMV_PHASE4_CU
#define DSV41_FP8_GEMV_PHASE4_CU

#include "dsv41_fp8_gemv_phase3.cu"

#ifdef __CUDACC__
#include <cuda_fp8.h>
#endif

// ---------------------------------------------------------------------------
// act_quant, transcribed from the checkpoint (`inference/kernel.py` act_quant
// with block 32 and the MXFP power-of-two scale used by the DSV41 planes):
//
//   amax  = max |x_i| over the 32-value block, floored at 1e-4
//   scale = 2^ceil_log2(amax / 448)                     (E8M0 byte = exp + 127)
//   q     = clamp(x_i / scale, -448, 448) -> E4M3 RNE
//
// `ceil_log2` is the checkpoint's exponent rule, not a mathematical ceil of
// the float: the exponent field is bumped by one whenever the mantissa is
// non-zero, so an exact power of two keeps its own exponent.
// ---------------------------------------------------------------------------
__host__ __device__ inline unsigned char dsv41_act_quant_scale_byte(float amax) {
    const float s = amax * (1.0f / 448.0f);
    union { float f; unsigned u; } c;
    c.f = s;
    const unsigned e = ((c.u >> 23) & 0xffu) - 127u + ((c.u & 0x7fffffu) ? 1u : 0u);
    return (unsigned char)(e + 127u);
}

// Reinterpret a non-negative f32 bit pattern as the f32 it names; the
// subnormal branch of the software conversion below only needs the magnitude.
__host__ __device__ inline float dsv41_p4_bits_to_float(unsigned mag_bits) {
    union { unsigned u; float f; } c;
    c.u = mag_bits;
    return c.f;
}

// f32 -> E4M3-FN with round-to-nearest-even and saturation to 448.  The
// device path is the hardware conversion; the host path is the software twin
// below, which the CPU checker cross-checks against an exhaustive nearest-code
// scan for every finite result in the format's range.
__host__ __device__ inline unsigned char dsv41_e4m3_from_float_rne_soft(float v) {
    union { float f; unsigned u; } c;
    c.f = v;
    const unsigned u = c.u;
    const unsigned sign = (u >> 24) & 0x80u;
    const unsigned mag = u & 0x7fffffffu;
    if (mag == 0u) return (unsigned char)sign;                 // +/-0, sign kept
    if (mag >= 0x7f800000u) return (unsigned char)(sign | 0x7eu);  // inf, nan
    if (mag >= 0x43e00000u) return (unsigned char)(sign | 0x7eu);  // |v| >= 448
    unsigned code;
    if (mag < 0x3c800000u) {
        // |v| < 2^-6: subnormal, spacing 2^-9.  nearbyintf rounds RNE, which
        // is exactly the tie rule of the format (code parity = mantissa LSB).
        const float t = dsv41_p4_bits_to_float(mag) * 512.0f;
        unsigned k = (unsigned)(int)nearbyintf(t);
        if (k > 8u) k = 8u;                                    // 8 == 2^-6, code 0x08
        code = k;
    } else {
        // Normal: RNE on the 20 dropped mantissa bits, then the E4M3 bias.
        unsigned rounded = mag + 0x7ffffu + ((mag >> 20) & 1u);
        const unsigned ef = (rounded >> 23) & 0xffu;
        const unsigned m3 = (rounded >> 20) & 7u;
        const unsigned e3 = ef - 120u;                          // 127 bias -> 7 bias
        code = e3 > 15u ? 0x7eu : ((e3 << 3) | m3);
        if (code > 0x7eu) code = 0x7eu;                         // 0x7f is NaN
    }
    return (unsigned char)(sign | code);
}

__host__ __device__ inline unsigned char dsv41_e4m3_from_float_rne(float v) {
#if defined(__CUDA_ARCH__)
    return (unsigned char)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
#else
    return dsv41_e4m3_from_float_rne_soft(v);
#endif
}

// One quantized value: the exact rule above, applied to one element of a block
// whose E8M0 scale byte is already known.
__host__ __device__ inline unsigned char dsv41_act_quant_value(float v, float scale) {
    float q = v / scale;
    if (q > 448.0f) q = 448.0f;
    if (q < -448.0f) q = -448.0f;
    return dsv41_e4m3_from_float_rne(q);
}

// The 32-value block amax as the checkpoint computes it: f32 magnitudes, max,
// then the 1e-4 floor.
__host__ __device__ inline float dsv41_act_quant_amax(const float* block) {
    float m = 0.0f;
    for (unsigned i = 0; i < 32u; ++i) {
        const float a = block[i] < 0.0f ? -block[i] : block[i];
        if (a > m) m = a;
    }
    return m < 1e-4f ? 1e-4f : m;
}

#define DSV41_P4_BLOCKS_PER_TILE 32u

// ---------------------------------------------------------------------------
// Checkpoint act_quant over a BF16 activation plane.
//
//   x    [rows, k]      BF16
//   a    [rows, k]      out, FP8 E4M3
//   a_s  [rows, k/32]   out, E8M0
//
// Launch: grid [ceil(k/1024), rows], block 128.  Each warp owns every fourth
// 32-value block of its 1,024-value tile, so the block amax is one warp
// shuffle reduction over 32 consecutive BF16 values.
// ---------------------------------------------------------------------------
extern "C" __global__ void dsv41_act_quant_kernel(
        const unsigned short* __restrict__ x,
        unsigned char* __restrict__ a,
        unsigned char* __restrict__ a_s,
        unsigned rows, unsigned k) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5u;
    const unsigned blocks = k / 32u;
    const unsigned row = blockIdx.y;
    if (row >= rows) return;

    for (unsigned q = warp; q < DSV41_P4_BLOCKS_PER_TILE; q += 4u) {
        const unsigned blk = blockIdx.x * DSV41_P4_BLOCKS_PER_TILE + q;
        if (blk >= blocks) continue;
        const size_t base = (size_t)row * k + (size_t)blk * 32u;
        const float v = dsv41_bf16_to_float(x[base + lane]);
        float m = v < 0.0f ? -v : v;
        for (unsigned off = 16u; off; off >>= 1)
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        const float amax = m < 1e-4f ? 1e-4f : m;
        const unsigned char sb = dsv41_act_quant_scale_byte(amax);
        const float scale = dsv41_e8m0_to_float_bits(sb);
        a[base + lane] = dsv41_act_quant_value(v, scale);
        if (lane == 0) a_s[(size_t)row * blocks + blk] = sb;
    }
}

// Host reference for the retained quantizer; the independent scan below
// checks its rounding rule without using the device conversion.
inline void dsv41_act_quant_ref_host(const unsigned short* x,
                                     unsigned char* a,
                                     unsigned char* a_s,
                                     unsigned rows, unsigned k) {
    const unsigned blocks = k / 32u;
    for (unsigned row = 0; row < rows; ++row) {
        for (unsigned blk = 0; blk < blocks; ++blk) {
            float block[32];
            for (unsigned l = 0; l < 32u; ++l)
                block[l] = dsv41_bf16_to_float(x[(size_t)row * k +
                                                 (size_t)blk * 32u + l]);
            const unsigned char sb = dsv41_act_quant_scale_byte(
                dsv41_act_quant_amax(block));
            const float scale = dsv41_e8m0_to_float(sb);
            for (unsigned l = 0; l < 32u; ++l)
                a[(size_t)row * k + (size_t)blk * 32u + l] =
                    dsv41_act_quant_value(block[l], scale);
            a_s[(size_t)row * blocks + blk] = sb;
        }
    }
}

// Independent quantizer reference: the checkpoint's scale rule expressed as a
// closed-form property (2^exp >= amax/448 > 2^(exp-1)) and the FP8 rounding
// found by an exhaustive nearest-code scan with ties to the even code.  Slow
// and obviously correct; used only by the CPU checker.
inline float dsv41_e4m3_code_value(unsigned char code) {
    return dsv41_e4m3_to_float(code);  // code 0x7f is NaN and is never selected
}

inline unsigned char dsv41_e4m3_from_float_rne_scan(float v) {
    union { float f; unsigned u; } c;
    c.f = v;
    const unsigned sign = (c.u >> 24) & 0x80u;
    float mag = v < 0.0f ? -v : v;
    if (!(mag == mag)) return (unsigned char)(sign | 0x7eu);  // NaN: saturate
    if (mag > 448.0f) mag = 448.0f;
    unsigned best = 0;
    float best_d = 1e30f;
    for (unsigned b = 0; b <= 0x7eu; ++b) {
        const float d = dsv41_e4m3_code_value((unsigned char)b) - mag;
        const float ad = d < 0.0f ? -d : d;
        if (ad < best_d) {
            best_d = ad;
            best = b;
        } else if (ad == best_d && (best & 1u) && !(b & 1u)) {
            best = b;  // tie: the even code is the round-to-nearest-even pick
        }
    }
    return (unsigned char)(sign | best);
}

inline void dsv41_act_quant_scan_ref_host(const unsigned short* x,
                                          unsigned char* a,
                                          unsigned char* a_s,
                                          unsigned rows, unsigned k) {
    const unsigned blocks = k / 32u;
    for (unsigned row = 0; row < rows; ++row) {
        for (unsigned blk = 0; blk < blocks; ++blk) {
            float block[32];
            float amax = 0.0f;
            for (unsigned l = 0; l < 32u; ++l) {
                const float v = dsv41_bf16_to_float(x[(size_t)row * k +
                                                      (size_t)blk * 32u + l]);
                block[l] = v;
                const float m = v < 0.0f ? -v : v;
                if (m > amax) amax = m;
            }
            if (amax < 1e-4f) amax = 1e-4f;
            // Closed form of the checkpoint's scale: the smallest power of two
            // that is >= amax/448, with the exponent taken from the bits (so an
            // exact power of two is not bumped).
            const float t = amax * (1.0f / 448.0f);
            int exp = -149;
            while (exp < 128 && ldexpf(1.0f, exp) < t) ++exp;
            const float scale = ldexpf(1.0f, exp);
            for (unsigned l = 0; l < 32u; ++l) {
                float q = block[l] / scale;
                if (q > 448.0f) q = 448.0f;
                if (q < -448.0f) q = -448.0f;
                a[(size_t)row * k + (size_t)blk * 32u + l] =
                    dsv41_e4m3_from_float_rne_scan(q);
            }
            a_s[(size_t)row * blocks + blk] = (unsigned char)(exp + 127u);
        }
    }
}

#endif  // DSV41_FP8_GEMV_PHASE4_CU
