//! Quantisation formats, decoded from the manifest's own arithmetic.
//!
//! The payload's planes are separate files paired 8 : 1 (weights : scales),
//! which is exactly "4-bit values, one 8-bit scale per 16 values":
//!
//! ```text
//! NVFP4  w:  e2m1 nibbles, 2 per byte
//!        s:  e4m3 scale per 16 values, plus one fp32 global scale
//! MXFP8  w:  e4m3 bytes
//!        s:  e8m0 (power-of-two) scale per 32 values
//! ```

/// E2M1 magnitudes indexed by the 3-bit code.
pub const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Signed E2M1 values indexed by the 4-bit code (`0..16`).
const E2M1_SIGNED: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Precomputed `(low_nibble, high_nibble)` E2M1 pair table for all 256 packed
/// bytes (2 KiB, L1-resident): decodes two nibbles per single indexed lookup.
const E2M1_PAIR_LUT: [[f32; 2]; 256] = {
    let mut table = [[0.0f32; 2]; 256];
    let mut byte = 0usize;
    while byte < 256 {
        table[byte] = [E2M1_SIGNED[byte & 0x0f], E2M1_SIGNED[byte >> 4]];
        byte += 1;
    }
    table
};

/// Precomputed bit-exact E4M3FN decode table for all 256 byte values.
const E4M3_LUT: [f32; 256] = {
    let mut table = [0.0f32; 256];
    let mut bits = 0usize;
    while bits < 256 {
        let sign = if bits & 0x80 != 0 { -1.0f32 } else { 1.0f32 };
        let exp = (bits >> 3) & 0x0f;
        let mant = bits & 0x07;
        table[bits] = if exp == 0 {
            sign * (mant as f32) * (1.0 / 512.0)
        } else if exp == 0x0f && mant == 0x07 {
            f32::NAN
        } else {
            let pow2 = f32::from_bits(((exp + 120) as u32) << 23);
            sign * (1.0 + (mant as f32) * 0.125) * pow2
        };
        bits += 1;
    }
    table
};

/// Precomputed bit-exact E8M0 scale table (`2^(x - 127)`, `0xff -> NaN`).
const E8M0_LUT: [f32; 256] = {
    let mut table = [0.0f32; 256];
    let mut bits = 0usize;
    while bits < 256 {
        table[bits] = if bits == 0xff {
            f32::NAN
        } else if bits == 0 {
            // 2^-127 is the top subnormal f32.
            f32::from_bits(0x0040_0000)
        } else {
            f32::from_bits((bits as u32) << 23)
        };
        bits += 1;
    }
    table
};

/// Decode one 4-bit E2M1 code (0..15; bit 3 is the sign).
#[inline]
pub fn e2m1(code: u8) -> f32 {
    E2M1_SIGNED[(code & 0x0f) as usize]
}

/// Decode an E4M3FN byte (float8 e4m3 with no infinities).
#[inline]
pub fn e4m3(bits: u8) -> f32 {
    E4M3_LUT[bits as usize]
}

/// Decode an E8M0 scale byte: `2^(x - 127)`.
#[inline]
pub fn e8m0(bits: u8) -> f32 {
    E8M0_LUT[bits as usize]
}

fn dequant_nvfp4_chunk(packed: &[u8], scales: &[u8], global_scale: f32, out: &mut [f32]) {
    let mut p_chunks = packed.chunks_exact(8);
    let mut o_chunks = out.chunks_exact_mut(16);
    let mut block_idx = 0usize;
    for (block, dst) in (&mut p_chunks).zip(&mut o_chunks) {
        let s = e4m3(scales[block_idx]) * global_scale;
        for j in 0..8 {
            let [lo, hi] = E2M1_PAIR_LUT[block[j] as usize];
            dst[2 * j] = lo * s;
            dst[2 * j + 1] = hi * s;
        }
        block_idx += 1;
    }
    let p_rem = p_chunks.remainder();
    if !p_rem.is_empty() {
        let s = e4m3(scales[block_idx]) * global_scale;
        let o_rem = o_chunks.into_remainder();
        for (j, &byte) in p_rem.iter().enumerate() {
            let [lo, hi] = E2M1_PAIR_LUT[byte as usize];
            o_rem[2 * j] = lo * s;
            o_rem[2 * j + 1] = hi * s;
        }
    }
}

/// Unpack `n` NVFP4 values from `packed` (two per byte, low nibble first),
/// dequantised with one scale byte per 16 values and a global fp32 scale.
pub fn dequant_nvfp4(packed: &[u8], scales: &[u8], global_scale: f32) -> Vec<f32> {
    if packed.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0.0f32; packed.len() * 2];
    let blocks = packed.len().div_ceil(8);
    let workers = if packed.len() >= 16_384 && blocks >= 2 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(blocks)
    } else {
        1
    };
    if workers <= 1 {
        dequant_nvfp4_chunk(packed, scales, global_scale, &mut out);
        return out;
    }
    let blocks_per = blocks.div_ceil(workers);
    std::thread::scope(|scope| {
        for ((p_chunk, s_chunk), o_chunk) in packed
            .chunks(blocks_per * 8)
            .zip(scales.chunks(blocks_per))
            .zip(out.chunks_mut(blocks_per * 16))
        {
            scope.spawn(move || dequant_nvfp4_chunk(p_chunk, s_chunk, global_scale, o_chunk));
        }
    });
    out
}

#[inline]
fn gemv_nvfp4_row(wr: &[u8], sr: &[u8], x: &[f32], global_scale: f32) -> f32 {
    let mut acc = 0.0f32;
    let mut w_chunks = wr.chunks_exact(8);
    let mut x_chunks = x.chunks_exact(16);
    let mut block_idx = 0usize;
    for (block, xb) in (&mut w_chunks).zip(&mut x_chunks) {
        let s = e4m3(sr[block_idx]) * global_scale;
        for j in 0..8 {
            let [lo_v, hi_v] = E2M1_PAIR_LUT[block[j] as usize];
            let lo = lo_v * s;
            let hi = hi_v * s;
            acc += lo * xb[2 * j] + hi * xb[2 * j + 1];
        }
        block_idx += 1;
    }
    let w_rem = w_chunks.remainder();
    if !w_rem.is_empty() {
        let s = e4m3(sr[block_idx]) * global_scale;
        let xb = &x[block_idx * 16..];
        for (j, &byte) in w_rem.iter().enumerate() {
            let [lo_v, hi_v] = E2M1_PAIR_LUT[byte as usize];
            let lo = lo_v * s;
            let hi = hi_v * s;
            acc += lo * xb[2 * j] + hi * xb[2 * j + 1];
        }
    }
    acc
}

/// Dequantise a row of NVFP4 weights and compute `y = W x`.
///
/// `w` is `[n, k/2]` packed, `scales` is `[n, k/16]`, `x` is `[k]`.
pub fn gemv_nvfp4(w: &[u8], scales: &[u8], x: &[f32], k: usize, global_scale: f32) -> Vec<f32> {
    let kp = k / 2;
    let n = w.len() / kp;
    let ks = k / 16;
    let mut y = vec![0.0f32; n];
    let workers = if n >= 2 && n.saturating_mul(k) >= 65_536 {
        std::thread::available_parallelism()
            .map(|c| c.get())
            .unwrap_or(1)
            .min(n)
    } else {
        1
    };
    if workers <= 1 {
        for (row, dst) in y.iter_mut().enumerate() {
            let wr = &w[row * kp..(row + 1) * kp];
            let sr = &scales[row * ks..(row + 1) * ks];
            *dst = gemv_nvfp4_row(wr, sr, x, global_scale);
        }
        return y;
    }
    let rows_per = n.div_ceil(workers);
    std::thread::scope(|scope| {
        for (chunk_idx, y_chunk) in y.chunks_mut(rows_per).enumerate() {
            let row_lo = chunk_idx * rows_per;
            scope.spawn(move || {
                for (offset, dst) in y_chunk.iter_mut().enumerate() {
                    let row = row_lo + offset;
                    let wr = &w[row * kp..(row + 1) * kp];
                    let sr = &scales[row * ks..(row + 1) * ks];
                    *dst = gemv_nvfp4_row(wr, sr, x, global_scale);
                }
            });
        }
    });
    y
}

#[inline]
fn gemv_mxfp8_row(wr: &[u8], sr: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    let mut w_chunks = wr.chunks_exact(32);
    let mut x_chunks = x.chunks_exact(32);
    let mut block_idx = 0usize;
    for (block, xb) in (&mut w_chunks).zip(&mut x_chunks) {
        let s = e8m0(sr[block_idx]);
        for j in 0..32 {
            acc += e4m3(block[j]) * s * xb[j];
        }
        block_idx += 1;
    }
    let w_rem = w_chunks.remainder();
    if !w_rem.is_empty() {
        let s = e8m0(sr[block_idx]);
        let xb = &x[block_idx * 32..];
        for (j, &byte) in w_rem.iter().enumerate() {
            acc += e4m3(byte) * s * xb[j];
        }
    }
    acc
}

/// `y = W x` for an MXFP8 weight plane (`w` = e4m3 bytes, `scales` = e8m0 per 32).
pub fn gemv_mxfp8(w: &[u8], scales: &[u8], x: &[f32], k: usize) -> Vec<f32> {
    let n = w.len() / k;
    let ks = k / 32;
    let mut y = vec![0.0f32; n];
    let workers = if n >= 2 && n.saturating_mul(k) >= 65_536 {
        std::thread::available_parallelism()
            .map(|c| c.get())
            .unwrap_or(1)
            .min(n)
    } else {
        1
    };
    if workers <= 1 {
        for (row, dst) in y.iter_mut().enumerate() {
            let wr = &w[row * k..(row + 1) * k];
            let sr = &scales[row * ks..(row + 1) * ks];
            *dst = gemv_mxfp8_row(wr, sr, x);
        }
        return y;
    }
    let rows_per = n.div_ceil(workers);
    std::thread::scope(|scope| {
        for (chunk_idx, y_chunk) in y.chunks_mut(rows_per).enumerate() {
            let row_lo = chunk_idx * rows_per;
            scope.spawn(move || {
                for (offset, dst) in y_chunk.iter_mut().enumerate() {
                    let row = row_lo + offset;
                    let wr = &w[row * k..(row + 1) * k];
                    let sr = &scales[row * ks..(row + 1) * ks];
                    *dst = gemv_mxfp8_row(wr, sr, x);
                }
            });
        }
    });
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e2m1_table_is_sign_symmetric() {
        for code in 0..8u8 {
            assert_eq!(e2m1(code), -e2m1(code | 8));
        }
        assert_eq!(e2m1(0x7), 6.0);
        assert_eq!(e2m1(0x4), 2.0);
    }

    #[test]
    fn e4m3_known_values() {
        assert_eq!(e4m3(0x00), 0.0);
        assert_eq!(e4m3(0x38), 1.0); // exp 7, mant 0
        assert_eq!(e4m3(0x3c), 1.5);
        assert_eq!(e4m3(0x40), 2.0);
        assert_eq!(e4m3(0xb8), -1.0);
        assert_eq!(e4m3(0x7e), 448.0);
    }

    #[test]
    fn e8m0_is_power_of_two() {
        assert_eq!(e8m0(127), 1.0);
        assert_eq!(e8m0(128), 2.0);
        assert_eq!(e8m0(120), 1.0 / 128.0);
    }

    #[test]
    fn nvfp4_dequant_matches_hand_computation() {
        // one byte = two values: low nibble 0x4 (2.0), high nibble 0x1 (0.5)
        // scale byte 0x38 = 1.0, global 1.0
        let w = [0x14u8];
        let s = [0x38u8];
        let v = dequant_nvfp4(&w, &s, 1.0);
        assert_eq!(v, vec![2.0, 0.5]);
    }

    #[test]
    fn gemv_matches_scalar_loop() {
        let k = 16;
        let w = vec![0x11u8; 8]; // 16 values of 0.5
        let s = vec![0x38u8; 1]; // scale 1.0
        let x = vec![1.0f32; k];
        let y = gemv_nvfp4(&w, &s, &x, k, 1.0);
        assert_eq!(y.len(), 1);
        assert!((y[0] - 8.0).abs() < 1e-6, "y = {}", y[0]);
    }

    #[test]
    fn lut_decoders_are_bit_exact_with_powi_reference_for_all_256_bytes() {
        for bits in 0..=255u8 {
            // Original E4M3 formula.
            let sign = if bits & 0x80 != 0 { -1.0f32 } else { 1.0 };
            let exp = ((bits >> 3) & 0x0f) as i32;
            let mant = (bits & 0x07) as f32;
            let want_e4m3 = if exp == 0 {
                sign * mant * 2.0f32.powi(-9)
            } else if exp == 0x0f && (bits & 0x07) == 0x07 {
                f32::NAN
            } else {
                sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
            };
            let got_e4m3 = e4m3(bits);
            if want_e4m3.is_nan() {
                assert!(got_e4m3.is_nan(), "e4m3({bits:#04x}) should be NaN");
            } else {
                assert_eq!(
                    got_e4m3.to_bits(),
                    want_e4m3.to_bits(),
                    "e4m3({bits:#04x}) mismatch: got={got_e4m3} want={want_e4m3}"
                );
            }

            // Original E8M0 formula.
            let want_e8m0 = if bits == 0xff {
                f32::NAN
            } else {
                2.0f32.powi(bits as i32 - 127)
            };
            let got_e8m0 = e8m0(bits);
            if want_e8m0.is_nan() {
                assert!(got_e8m0.is_nan(), "e8m0({bits:#04x}) should be NaN");
            } else {
                assert_eq!(
                    got_e8m0.to_bits(),
                    want_e8m0.to_bits(),
                    "e8m0({bits:#04x}) mismatch: got={got_e8m0} want={want_e8m0}"
                );
            }

            // Original E2M1 formula.
            let mag = E2M1[(bits & 0x7) as usize];
            let want_e2m1 = if bits & 0x8 != 0 { -mag } else { mag };
            assert_eq!(
                e2m1(bits).to_bits(),
                want_e2m1.to_bits(),
                "e2m1({bits:#04x})"
            );
        }
    }

    #[test]
    fn block_hoisted_dequant_and_gemv_are_bit_exact_with_scalar_reference() {
        let rows = 5usize;
        let k = 64usize;
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_u8 = || -> u8 {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 56) as u8
        };
        let w4: Vec<u8> = (0..rows * (k / 2)).map(|_| next_u8()).collect();
        let s4: Vec<u8> = (0..rows * (k / 16))
            .map(|_| (next_u8() & 0x7e).max(0x10))
            .collect();
        let w8: Vec<u8> = (0..rows * k).map(|_| next_u8() & 0xfe).collect();
        let s8: Vec<u8> = (0..rows * (k / 32))
            .map(|_| 115 + (next_u8() % 24))
            .collect();
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) - 31.5) * 0.125).collect();
        let global = 0.03125f32;

        // Reference dequant_nvfp4
        let mut want_dq = Vec::with_capacity(w4.len() * 2);
        for (i, &byte) in w4.iter().enumerate() {
            let s = e4m3(s4[i / 8]) * global;
            want_dq.push(e2m1(byte & 0x0f) * s);
            want_dq.push(e2m1(byte >> 4) * s);
        }
        assert_eq!(dequant_nvfp4(&w4, &s4, global), want_dq);

        // Reference gemv_nvfp4
        let kp = k / 2;
        let ks4 = k / 16;
        let mut want_y4 = Vec::with_capacity(rows);
        for r in 0..rows {
            let wr = &w4[r * kp..(r + 1) * kp];
            let sr = &s4[r * ks4..(r + 1) * ks4];
            let mut acc = 0.0f32;
            for (i, &byte) in wr.iter().enumerate() {
                let s = e4m3(sr[i / 8]) * global;
                acc += (e2m1(byte & 0x0f) * s) * x[2 * i] + (e2m1(byte >> 4) * s) * x[2 * i + 1];
            }
            want_y4.push(acc);
        }
        assert_eq!(gemv_nvfp4(&w4, &s4, &x, k, global), want_y4);

        // Reference gemv_mxfp8
        let ks8 = k / 32;
        let mut want_y8 = Vec::with_capacity(rows);
        for r in 0..rows {
            let wr = &w8[r * k..(r + 1) * k];
            let sr = &s8[r * ks8..(r + 1) * ks8];
            let mut acc = 0.0f32;
            for (i, &byte) in wr.iter().enumerate() {
                acc += e4m3(byte) * e8m0(sr[i / 32]) * x[i];
            }
            want_y8.push(acc);
        }
        assert_eq!(gemv_mxfp8(&w8, &s8, &x, k), want_y8);
    }

    #[test]
    fn parallel_nvfp4_and_mxfp8_kernels_are_bit_exact_with_scalar_reference() {
        // Sizes cross parallel dispatch thresholds (dequant >= 16,384 packed
        // bytes with a non-multiple-of-8 tail; gemv >= 65,536 MACs).
        let rows = 512usize;
        let k = 160usize;
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_u8 = || -> u8 {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 56) as u8
        };
        let w4: Vec<u8> = (0..rows * (k / 2)).map(|_| next_u8()).collect();
        let s4: Vec<u8> = (0..rows * (k / 16))
            .map(|_| (next_u8() & 0x7e).max(0x10))
            .collect();
        let w8: Vec<u8> = (0..rows * k).map(|_| next_u8() & 0xfe).collect();
        let s8: Vec<u8> = (0..rows * (k / 32))
            .map(|_| 115 + (next_u8() % 24))
            .collect();
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) - 79.5) * 0.0625).collect();
        let global = 0.03125f32;

        // dequant_nvfp4 with non-multiple-of-8 tail (16_389 bytes)
        let dq_len = 16_389usize;
        let dq_w = &w4[..dq_len];
        let dq_s = &s4[..dq_len.div_ceil(8)];
        let got_dq = dequant_nvfp4(dq_w, dq_s, global);
        let mut want_dq = Vec::with_capacity(dq_len * 2);
        for (i, &byte) in dq_w.iter().enumerate() {
            let s = e4m3(dq_s[i / 8]) * global;
            want_dq.push(e2m1(byte & 0x0f) * s);
            want_dq.push(e2m1(byte >> 4) * s);
        }
        assert_eq!(
            got_dq.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want_dq.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        let got_y4 = gemv_nvfp4(&w4, &s4, &x, k, global);
        for (row, &got) in got_y4.iter().enumerate() {
            let wr = &w4[row * (k / 2)..(row + 1) * (k / 2)];
            let sr = &s4[row * (k / 16)..(row + 1) * (k / 16)];
            let mut want = 0.0f32;
            for (i, &byte) in wr.iter().enumerate() {
                let s = e4m3(sr[i / 8]) * global;
                want += (e2m1(byte & 0x0f) * s) * x[2 * i] + (e2m1(byte >> 4) * s) * x[2 * i + 1];
            }
            assert_eq!(got.to_bits(), want.to_bits(), "nvfp4 row {row}");
        }

        let got_y8 = gemv_mxfp8(&w8, &s8, &x, k);
        for (row, &got) in got_y8.iter().enumerate() {
            let wr = &w8[row * k..(row + 1) * k];
            let sr = &s8[row * (k / 32)..(row + 1) * (k / 32)];
            let mut want = 0.0f32;
            for (i, &byte) in wr.iter().enumerate() {
                want += e4m3(byte) * e8m0(sr[i / 32]) * x[i];
            }
            assert_eq!(got.to_bits(), want.to_bits(), "mxfp8 row {row}");
        }
    }
}
