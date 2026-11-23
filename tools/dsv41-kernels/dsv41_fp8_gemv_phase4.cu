// Vendored from the flarepack kernel tree (Ember-authored, Apache-2.0); keep in
// step with the shipped PTX.
//
// kernels/dsv41_fp8_gemv_phase4.cu — kindle DSV41 phase 4: two fusion candidates.
//
// The phase-3 translation unit is included unchanged, so this file's cubin
// carries the frozen phase-2 kernel, the phase-3 batched/decode kernels and
// the phase-4 additions side by side.  No phase-2/3 source is edited.
//
// Candidate A — Engram row lookup + GEMV.
//   An Engram activation row is not stored anywhere: it is 24 gathered rows of
//   the checkpoint's FP8 hash table (`layers.1.engram.embed`), each 256 FP8
//   bytes plus 8 E8M0 block scales, concatenated to the 6,144-wide row the
//   `engram.wkv` projection consumes.  The unfused arm runs
//   `dsv41_engram_gather_kernel` to materialize a contiguous A/a_s and then
//   the phase-3 `dsv41_fp8_gemv_batched_kernel`; the fused arm runs
//   `dsv41_fp8_gemv_engram_fused_kernel`, which dereferences the row-id table
//   inside the GEMV K-loop and never writes A/a_s.
//
// Candidate B — activation conversion + prefill GEMV.
//   The checkpoint stores BF16 activations and quantizes them per 32-value
//   block with a power-of-two E8M0 scale (checkpoint `act_quant`).  The
//   unfused arm runs `dsv41_act_quant_kernel` to write A/a_s and then the
//   phase-3 batched GEMV; the fused arm runs
//   `dsv41_fp8_gemv_actquant_fused_kernel`, which quantizes the BF16 row into
//   the same shared-memory tile the batched kernel would have filled from an
//   already-quantized A plane.
//
// Both fused kernels are the phase-3 batched kernel with exactly one stage
// replaced: they keep its grid, its 4-column/8-row tile, its 1,024-element K
// chunking and its per-lane block order, and they convert the staged FP8
// bytes with the same `cvt.rn.f16x2.e4m3x2` helper the unfused kernel uses on
// the A plane.  The per-output arithmetic is therefore the same arithmetic in
// the same order, and the fused and unfused results are bit-identical rather
// than merely close.  The bench checks that; when it could not hold, this
// file's kernels would be the ones to change.
//
// Host twins at the bottom let the CPU checker validate the gather, the
// quantizer and the fused GEMV before any device is opened.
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

// ---------------------------------------------------------------------------
// Unfused arm A: materialize the Engram activation.
//
//   table_w  [trows, blocks_per_id*32]  FP8 E4M3 hash-table rows
//   table_s  [trows, blocks_per_id]     E8M0 block scales
//   row_ids  [rows, ids_per_row]        u32 table row per (output row, hash column)
//   a        [rows, k]                  out, FP8 E4M3   (k = ids_per_row*blocks_per_id*32)
//   a_s      [rows, k/32]               out, E8M0
//
// Launch: grid [ceil(k/1024), rows], block 128.  Four threads copy each
// 32-byte block; the first of the four writes the block scale.
// ---------------------------------------------------------------------------
#define DSV41_P4_BLOCKS_PER_TILE 32u

extern "C" __global__ void dsv41_engram_gather_kernel(
        const unsigned char* __restrict__ table_w,
        const unsigned char* __restrict__ table_s,
        const unsigned int* __restrict__ row_ids,
        unsigned char* __restrict__ a,
        unsigned char* __restrict__ a_s,
        unsigned rows, unsigned k,
        unsigned ids_per_row, unsigned blocks_per_id) {
    const unsigned blocks = k / 32u;
    const unsigned wide = blocks_per_id * 32u;
    const unsigned row = blockIdx.y;
    if (row >= rows) return;

    const unsigned q = threadIdx.x >> 2;        // block inside the 1,024-byte tile
    const unsigned part = threadIdx.x & 3u;     // 8 bytes of that block
    const unsigned blk = blockIdx.x * DSV41_P4_BLOCKS_PER_TILE + q;
    if (blk >= blocks) return;

    const unsigned idrow = row_ids[(size_t)row * ids_per_row + blk / blocks_per_id];
    const unsigned src = (blk % blocks_per_id) * 32u + part * 8u;
    const size_t dst = (size_t)row * k + (size_t)blk * 32u + part * 8u;
    for (unsigned i = 0; i < 8u; ++i)
        a[dst + i] = table_w[(size_t)idrow * wide + src + i];
    if (part == 0)
        a_s[(size_t)row * blocks + blk] =
            table_s[(size_t)idrow * blocks_per_id + blk % blocks_per_id];
}

// ---------------------------------------------------------------------------
// Unfused arm B: checkpoint act_quant over a BF16 activation plane.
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

// ---------------------------------------------------------------------------
// Candidate A, fused: Engram lookup inside the GEMV.
//
// Same launch and tile as `dsv41_fp8_gemv_batched_kernel`
// (grid [ceil(n/4), ceil(rows/rows_per_block)], block 128, 1,024-element K
// chunks, up to 8 rows per block).  The only change is the activation stage:
// instead of a contiguous `a`/`a_s` row it reads the 24 hash-table rows named
// by `row_ids`.  `a`/`a_s` are never materialized.  `bpid_shift`/`bpid_mask`
// are log2 and (blocks_per_id - 1); the host requires a power of two.
// ---------------------------------------------------------------------------
extern "C" __global__ void dsv41_fp8_gemv_engram_fused_kernel(
        const unsigned char* __restrict__ table_w,
        const unsigned char* __restrict__ table_s,
        const unsigned int* __restrict__ row_ids,
        const unsigned char* __restrict__ b,
        const unsigned char* __restrict__ b_s,
        unsigned short* __restrict__ out,
        unsigned rows, unsigned n, unsigned k,
        unsigned rows_per_block,
        unsigned ids_per_row, unsigned bpid_shift, unsigned bpid_mask) {
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5u;
    const unsigned col = blockIdx.x * 4u + warp;
    const bool valid_col = col < n;
    const unsigned blocks = k / 32u;
    // blocks_per_id is a power of two, so the per-element block/column split is
    // a shift and a mask instead of two integer divisions in the K-loop.
    const unsigned wide = (bpid_mask + 1u) * 32u;

    __shared__ float sa[DSV41_BATCH_KCHUNK];
    __shared__ float sas[DSV41_BATCH_CBLOCKS];
    __shared__ float sb[4][DSV41_BATCH_KCHUNK];
    __shared__ float sbs[4][DSV41_BATCH_CBLOCKS];

    const unsigned row0 = blockIdx.y * rows_per_block;
    const unsigned nrows = row0 < rows ? min(rows_per_block, rows - row0) : 0u;
    float acc[DSV41_BATCH_ROWS];
    for (unsigned r = 0; r < DSV41_BATCH_ROWS; ++r) acc[r] = 0.0f;

    const unsigned chunks =
        (blocks + DSV41_BATCH_CBLOCKS - 1u) / DSV41_BATCH_CBLOCKS;
    for (unsigned c = 0; c < chunks; ++c) {
        const unsigned j0 = c * DSV41_BATCH_CBLOCKS;
        const unsigned cb = min(DSV41_BATCH_CBLOCKS, blocks - j0);
        const unsigned ck = cb * 32u;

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

        #pragma unroll
        for (unsigned r = 0; r < DSV41_BATCH_ROWS; ++r) {
            const bool active = r < nrows;
            const unsigned row = row0 + r;
            if (active) {
                const unsigned int* ids = row_ids + (size_t)row * ids_per_row;
                // Gather the chunk through the row-id table.  Element i of the
                // activation row sits in block j0 + i/32, hash column
                // (j0 + i/32)/blocks_per_id; its byte offset inside that table
                // row is (block % blocks_per_id)*32 plus the position inside
                // the block.  i is even and ck is a multiple of 32, so i and
                // i+1 share a 32-byte block and a table row; the pair converts
                // exactly as the unfused kernel's contiguous A pair does.
                for (unsigned i = tid * 2u; i < ck; i += 2u * blockDim.x) {
                    const unsigned g = j0 * 32u + i;
                    const unsigned blk = g >> 5;
                    const unsigned base =
                        ((blk & bpid_mask) << 5) + (g & 31u);
                    const unsigned char* tw = table_w +
                        (size_t)ids[blk >> bpid_shift] * wide + base;
                    const unsigned short pair =
                        (unsigned short)(tw[0] | ((unsigned)tw[1] << 8));
                    dsv41_e4m3x2_to_float2(pair, &sa[i], &sa[i + 1u]);
                }
                for (unsigned q = tid; q < cb; q += blockDim.x) {
                    const unsigned blk = j0 + q;
                    sas[q] = dsv41_e8m0_to_float_bits(
                        table_s[(size_t)ids[blk >> bpid_shift] * (bpid_mask + 1u) +
                                (blk & bpid_mask)]);
                }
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
// Candidate B, fused: act_quant inside the GEMV.
//
// Same launch and tile as the batched kernel.  The activation stage reads the
// BF16 row, computes each 32-value block's amax with one warp reduction,
// derives the E8M0 scale, quantizes each lane's value, and writes the pair
// (even lane, odd neighbour) into the shared f32 tile through the same
// conversion the batched kernel applies to a pre-quantized A plane.  A/a_s are
// never materialized.  The quantizer therefore runs in every block that tiles
// the output columns -- 6,400 blocks for the n=25,600 Engram projection -- which
// is what the timing measures.
// ---------------------------------------------------------------------------
extern "C" __global__ void dsv41_fp8_gemv_actquant_fused_kernel(
        const unsigned short* __restrict__ x,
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
    const unsigned nrows = row0 < rows ? min(rows_per_block, rows - row0) : 0u;
    float acc[DSV41_BATCH_ROWS];
    for (unsigned r = 0; r < DSV41_BATCH_ROWS; ++r) acc[r] = 0.0f;

    const unsigned chunks =
        (blocks + DSV41_BATCH_CBLOCKS - 1u) / DSV41_BATCH_CBLOCKS;
    for (unsigned c = 0; c < chunks; ++c) {
        const unsigned j0 = c * DSV41_BATCH_CBLOCKS;
        const unsigned cb = min(DSV41_BATCH_CBLOCKS, blocks - j0);
        const unsigned ck = cb * 32u;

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

        #pragma unroll
        for (unsigned r = 0; r < DSV41_BATCH_ROWS; ++r) {
            const bool active = r < nrows;
            if (active) {
                const size_t rowbase = (size_t)(row0 + r) * k;
                // One warp per block, blocks taken four at a time: the 32
                // BF16 values of a block load coalesced (64 B), the amax is a
                // shuffle reduction over exactly those 32 values, and each
                // lane quantizes its own value.  The even lanes then pack their
                // byte with the odd neighbour's and convert the pair with the
                // same helper the unfused kernel uses on the A plane, so sa[]
                // holds the identical f32 values.
                for (unsigned q = warp; q < cb; q += 4u) {
                    const size_t base = rowbase + (size_t)(j0 + q) * 32u;
                    const float v = dsv41_bf16_to_float(x[base + lane]);
                    float m = fabsf(v);
                    for (unsigned off = 16u; off; off >>= 1)
                        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
                    const float amax = fmaxf(m, 1e-4f);
                    const unsigned char sbyte = dsv41_act_quant_scale_byte(amax);
                    const float scale = dsv41_e8m0_to_float_bits(sbyte);
                    const unsigned qb =
                        (unsigned)dsv41_act_quant_value(v, scale);
                    const unsigned qb_hi =
                        __shfl_down_sync(0xffffffffu, qb, 1);
                    if ((lane & 1u) == 0u) {
                        const unsigned short pair =
                            (unsigned short)(qb | (qb_hi << 8));
                        dsv41_e4m3x2_to_float2(pair, &sa[q * 32u + lane],
                                               &sa[q * 32u + lane + 1u]);
                    }
                    if (lane == 0) sas[q] = dsv41_e8m0_to_float_bits(sbyte);
                }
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
// Host twins.
//
// The gather and quantizer twins are independent implementations of the
// kernels' rules.  The two GEMV twins walk the same lane/block/tree order as
// `dsv41_fp8_gemv_ref_host`, but resolve the activation inside the K-loop, so
// comparing them with "materialize, then ref" is a comparison of the two
// candidate paths and not a restatement of one of them.
// ---------------------------------------------------------------------------
inline void dsv41_engram_gather_ref_host(const unsigned char* table_w,
                                         const unsigned char* table_s,
                                         const unsigned int* row_ids,
                                         unsigned char* a,
                                         unsigned char* a_s,
                                         unsigned rows, unsigned k,
                                         unsigned ids_per_row,
                                         unsigned blocks_per_id) {
    const unsigned blocks = k / 32u;
    const unsigned wide = blocks_per_id * 32u;
    for (unsigned row = 0; row < rows; ++row) {
        for (unsigned blk = 0; blk < blocks; ++blk) {
            const unsigned idrow =
                row_ids[(size_t)row * ids_per_row + blk / blocks_per_id];
            for (unsigned l = 0; l < 32u; ++l)
                a[(size_t)row * k + (size_t)blk * 32u + l] =
                    table_w[(size_t)idrow * wide +
                            (blk % blocks_per_id) * 32u + l];
            a_s[(size_t)row * blocks + blk] =
                table_s[(size_t)idrow * blocks_per_id + blk % blocks_per_id];
        }
    }
}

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

// Engram activation, fused twin: the lookup happens inside the K-loop.
inline void dsv41_fp8_gemv_engram_fused_ref_host(
        const unsigned char* table_w, const unsigned char* table_s,
        const unsigned int* row_ids, const unsigned char* b,
        const unsigned char* b_s, unsigned short* out, unsigned rows,
        unsigned n, unsigned k, unsigned ids_per_row,
        unsigned blocks_per_id) {
    const unsigned blocks = k / 32u;
    const unsigned wide = blocks_per_id * 32u;
    for (unsigned row = 0; row < rows; ++row) {
        const unsigned int* ids = row_ids + (size_t)row * ids_per_row;
        for (unsigned col = 0; col < n; ++col) {
            const unsigned char* bc = b + (size_t)col * k;
            const unsigned char* bsc = b_s + (size_t)(col / 32u) * blocks;
            float lane[32];
            for (unsigned l = 0; l < 32u; ++l) {
                float acc = 0.0f;
                for (unsigned j = 0; j < blocks; ++j) {
                    const unsigned idrow = ids[j / blocks_per_id];
                    const float av = dsv41_e4m3_to_float(
                        table_w[(size_t)idrow * wide +
                                (j % blocks_per_id) * 32u + l]);
                    const float bv = dsv41_e4m3_to_float(bc[j * 32u + l]);
                    const float s = dsv41_e8m0_to_float(
                                       table_s[(size_t)idrow * blocks_per_id +
                                               j % blocks_per_id]) *
                                   dsv41_e8m0_to_float(bsc[j]);
                    acc = fmaf(av * bv, s, acc);
                }
                lane[l] = acc;
            }
            for (unsigned off = 16u; off >= 1u; off >>= 1)
                for (unsigned l = 0; l < off; ++l) lane[l] += lane[l + off];
            out[(size_t)row * n + col] = dsv41_float_to_bf16(lane[0]);
        }
    }
}

// Activation conversion, fused twin: quantize the block inside the K-loop.
inline void dsv41_fp8_gemv_actquant_fused_ref_host(
        const unsigned short* x, const unsigned char* b,
        const unsigned char* b_s, unsigned short* out, unsigned rows,
        unsigned n, unsigned k) {
    const unsigned blocks = k / 32u;
    for (unsigned row = 0; row < rows; ++row) {
        const unsigned short* xr = x + (size_t)row * k;
        for (unsigned col = 0; col < n; ++col) {
            const unsigned char* bc = b + (size_t)col * k;
            const unsigned char* bsc = b_s + (size_t)(col / 32u) * blocks;
            float lane[32];
            for (unsigned l = 0; l < 32u; ++l) {
                float acc = 0.0f;
                for (unsigned j = 0; j < blocks; ++j) {
                    float block[32];
                    for (unsigned i = 0; i < 32u; ++i)
                        block[i] =
                            dsv41_bf16_to_float(xr[j * 32u + i]);
                    const unsigned char sb =
                        dsv41_act_quant_scale_byte(dsv41_act_quant_amax(block));
                    const float scale = dsv41_e8m0_to_float(sb);
                    const float av = dsv41_e4m3_to_float(
                        dsv41_act_quant_value(block[l], scale));
                    const float bv = dsv41_e4m3_to_float(bc[j * 32u + l]);
                    const float s = scale * dsv41_e8m0_to_float(bsc[j]);
                    acc = fmaf(av * bv, s, acc);
                }
                lane[l] = acc;
            }
            for (unsigned off = 16u; off >= 1u; off >>= 1)
                for (unsigned l = 0; l < off; ++l) lane[l] += lane[l + off];
            out[(size_t)row * n + col] = dsv41_float_to_bf16(lane[0]);
        }
    }
}

// The BF16 activation the Engram `wkv` projection receives: the gathered FP8
// table rows dequantized with their block scales and rounded to BF16, which is
// what `ParallelEngramEmbedding.forward` produces before `wkv`.
inline void dsv41_engram_activation_bf16_host(const unsigned char* a,
                                              const unsigned char* a_s,
                                              unsigned short* x, unsigned rows,
                                              unsigned k) {
    const unsigned blocks = k / 32u;
    for (unsigned row = 0; row < rows; ++row) {
        for (unsigned j = 0; j < blocks; ++j) {
            const float s = dsv41_e8m0_to_float(a_s[(size_t)row * blocks + j]);
            for (unsigned l = 0; l < 32u; ++l) {
                const size_t i = (size_t)row * k + (size_t)j * 32u + l;
                x[i] = dsv41_float_to_bf16(dsv41_e4m3_to_float(a[i]) * s);
            }
        }
    }
}

#endif  // DSV41_FP8_GEMV_PHASE4_CU
