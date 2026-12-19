//! Activation quantisation (the step that turns bf16 activations into the
//! operands the tensor-core GEMMs consume).

/// bf16 → f32 (round-to-nearest-even is irrelevant for our tolerances; this is
/// exact widening).
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// f32 → bf16, round-to-nearest-even.
pub fn f32_to_bf16(f: f32) -> u16 {
    let bits = f.to_bits();
    let round = ((bits >> 16) & 1) + 0x7fff;
    let out = bits.wrapping_add(round) >> 16;
    out as u16
}

/// Nearest E2M1 code for a magnitude (0..=6), sign applied separately.
#[inline]
fn nearest_e2m1(mag: f32) -> u8 {
    if !mag.is_finite() {
        return 0;
    }
    // Midpoints between consecutive E2M1 entries [0, 0.5, 1, 1.5, 2, 3, 4, 6].
    // Strict `>` preserves exact lower-code tie-breaking of the linear scan.
    let mut code = 0u8;
    code += u8::from(mag > 0.25);
    code += u8::from(mag > 0.75);
    code += u8::from(mag > 1.25);
    code += u8::from(mag > 1.75);
    code += u8::from(mag > 2.5);
    code += u8::from(mag > 3.5);
    code += u8::from(mag > 5.0);
    code
}

fn quantize_nvfp4_blocks(x: &[f32], global: f32, packed: &mut [u8], scales: &mut [u8]) {
    for ((block, sc_out), p_out) in x
        .chunks_exact(16)
        .zip(scales.iter_mut())
        .zip(packed.chunks_exact_mut(8))
    {
        let bmax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let s = if bmax > 0.0 {
            (bmax / (6.0 * global)).clamp(1.0 / 512.0, 448.0)
        } else {
            1.0
        };
        let s_enc = encode_e4m3_positive(s);
        *sc_out = s_enc;
        // Quantise against the *encoded* scale, never the ideal one: using the
        // pre-rounding value here puts values on the wrong side of a code
        // boundary and the error doubles.
        let eff = crate::nvfp4::e4m3(s_enc) * global;
        for (pair, dst) in block.chunks_exact(2).zip(p_out.iter_mut()) {
            let s0 = pair[0] / eff;
            let c0 = nearest_e2m1(s0.abs()) | if s0 < 0.0 { 0x8 } else { 0 };
            let s1 = pair[1] / eff;
            let c1 = nearest_e2m1(s1.abs()) | if s1 < 0.0 { 0x8 } else { 0 };
            *dst = (c1 << 4) | c0;
        }
    }
}

/// Quantise `x` to NVFP4.
///
/// Layout mirrors ModelOpt: one e4m3 block scale per 16 values plus one fp32
/// global scale, with `value = code * s_block * s_global`. The global scale is
/// chosen so that the largest block uses the top of the e4m3 range (448).
pub fn quantize_nvfp4(x: &[f32]) -> (Vec<u8>, Vec<u8>, f32) {
    assert_eq!(x.len() % 16, 0, "nvfp4 needs a multiple of 16 values");
    let blocks = x.len() / 16;
    let workers = if x.len() >= 32_768 && blocks >= 2 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(blocks)
    } else {
        1
    };

    let amax = if workers <= 1 {
        x.iter().fold(0.0f32, |m, v| m.max(v.abs()))
    } else {
        let per = x.len().div_ceil(workers);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for chunk in x.chunks(per) {
                handles.push(scope.spawn(move || chunk.iter().fold(0.0f32, |m, v| m.max(v.abs()))));
            }
            let mut acc = 0.0f32;
            for h in handles {
                acc = acc.max(h.join().expect("quantize_nvfp4 amax worker panicked"));
            }
            acc
        })
    };
    // effective scale for the loudest block must be amax/6, and its e4m3 byte
    // must be <= 448
    let global = if amax > 0.0 {
        amax / (6.0 * 448.0)
    } else {
        1.0
    };

    let mut packed = vec![0u8; x.len() / 2];
    let mut scales = vec![0u8; blocks];
    if workers <= 1 {
        quantize_nvfp4_blocks(x, global, &mut packed, &mut scales);
        return (packed, scales, global);
    }
    let blocks_per = blocks.div_ceil(workers);
    std::thread::scope(|scope| {
        for ((x_chunk, p_chunk), s_chunk) in x
            .chunks(blocks_per * 16)
            .zip(packed.chunks_mut(blocks_per * 8))
            .zip(scales.chunks_mut(blocks_per))
        {
            scope.spawn(move || quantize_nvfp4_blocks(x_chunk, global, p_chunk, s_chunk));
        }
    });
    (packed, scales, global)
}

/// Nearest finite non-negative E4M3 code (`0..=0x7e`) for a finite `v`,
/// breaking exact distance ties toward the smaller code.
#[inline]
fn nearest_e4m3_finite(v: f32) -> u8 {
    if v <= 0.0 {
        return 0;
    }
    if v >= 448.0 {
        return 0x7e;
    }
    let bits = v.to_bits();
    if bits < (121u32 << 23) {
        // Subnormal E4M3 range [0, 1/64): codes 0..=8 sit uniformly at k / 512.
        // Multiplying by 2^9 is exact; Sterbenz's lemma makes `s - k` exact.
        let s = v * 512.0;
        let k = s as u8;
        return k + u8::from(s - f32::from(k) > 0.5);
    }
    // Normal E4M3 range [1/64, 448): E4M3 exponent 1..=15 maps to IEEE-754 f32
    // exponent 121..=135 with the top 3 mantissa bits as the E4M3 mantissa.
    // Adding `0x0007_ffff` carries into bit 20 iff the lower 20 mantissa bits
    // strictly exceed the exact midpoint `0x0008_0000` (lower-code tie-break).
    ((bits.wrapping_add(0x0007_ffff) - (120u32 << 23)) >> 20) as u8
}

/// Nearest E4M3 byte for a positive magnitude (used by the reference quantiser).
#[inline]
fn encode_e4m3_positive(v: f32) -> u8 {
    if !v.is_finite() {
        return 0x38; // 1.0
    }
    nearest_e4m3_finite(v)
}

fn quantize_mxfp8_blocks(x: &[f32], values: &mut [u8], scales: &mut [u8]) {
    for ((block, sc_out), v_out) in x
        .chunks_exact(32)
        .zip(scales.iter_mut())
        .zip(values.chunks_exact_mut(32))
    {
        let amax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let exp = if amax > 0.0 {
            amax.log2().ceil().clamp(-127.0, 127.0) as i32
        } else {
            0
        };
        let scale_byte = (exp + 127) as u8;
        *sc_out = scale_byte;
        if exp > -127 && exp < 127 {
            // Exact normal power-of-two reciprocal `2^(-exp)`: IEEE-754
            // bit-identical to `v / 2^exp` for every f32.
            let inv_s = f32::from_bits(((127 - exp) as u32) << 23);
            for (&v, dst) in block.iter().zip(v_out.iter_mut()) {
                *dst = encode_e4m3_signed(v * inv_s);
            }
        } else {
            let s = crate::nvfp4::e8m0(scale_byte);
            for (&v, dst) in block.iter().zip(v_out.iter_mut()) {
                *dst = encode_e4m3_signed(v / s);
            }
        }
    }
}

/// Quantise to MXFP8 (e4m3 values, e8m0 scale per 32).
pub fn quantize_mxfp8(x: &[f32]) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(x.len() % 32, 0, "mxfp8 needs a multiple of 32 values");
    let blocks = x.len() / 32;
    let mut values = vec![0u8; x.len()];
    let mut scales = vec![0u8; blocks];
    let workers = if x.len() >= 32_768 && blocks >= 2 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(blocks)
    } else {
        1
    };
    if workers <= 1 {
        quantize_mxfp8_blocks(x, &mut values, &mut scales);
        return (values, scales);
    }
    let blocks_per = blocks.div_ceil(workers);
    std::thread::scope(|scope| {
        for ((x_chunk, v_chunk), s_chunk) in x
            .chunks(blocks_per * 32)
            .zip(values.chunks_mut(blocks_per * 32))
            .zip(scales.chunks_mut(blocks_per))
        {
            scope.spawn(move || quantize_mxfp8_blocks(x_chunk, v_chunk, s_chunk));
        }
    });
    (values, scales)
}

#[inline]
fn encode_e4m3_signed(v: f32) -> u8 {
    let sign = if v < 0.0 { 0x80u8 } else { 0x00u8 };
    let mag = v.abs().min(448.0);
    sign | nearest_e4m3_finite(mag)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_roundtrip_is_nearest() {
        let x = 0.1f32;
        let h = f32_to_bf16(x);
        let back = bf16_to_f32(h);
        assert!((x - back).abs() < 1e-3);
    }

    #[test]
    fn nvfp4_roundtrip_error_is_bounded() {
        let x: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) / 16.0).collect();
        let (packed, scales, global) = quantize_nvfp4(&x);
        let back = crate::nvfp4::dequant_nvfp4(&packed, &scales, global);
        assert_eq!(back.len(), x.len());
        // E2M1's widest code gap is 4 -> 6 (two units), so round-to-nearest is
        // bounded by one unit of the effective block scale (amax / 6).
        let tol = 2.0 / 6.0 * 1.01;
        for (a, b) in x.iter().zip(&back) {
            assert!((a - b).abs() <= tol, "{a} vs {b} (tol {tol})");
        }
    }

    #[test]
    fn mxfp8_roundtrip_preserves_sign_and_scale() {
        let x: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) / 8.0).collect();
        let (v, s) = quantize_mxfp8(&x);
        assert_eq!(v.len(), x.len());
        assert_eq!(s.len(), 2);
        for (a, b) in x.iter().zip(&v) {
            let d = crate::nvfp4::e4m3(*b) * crate::nvfp4::e8m0(s[0]);
            // e4m3 keeps 3 mantissa bits: ~6 % relative error is the format.
            assert!((a - d).abs() <= 0.08 * a.abs().max(1.0), "{a} vs {d}");
        }
    }

    #[test]
    fn fast_e4m3_and_e2m1_encoders_are_bit_exact_with_linear_scan() {
        let ref_e2m1 = |mag: f32| -> u8 {
            let mut best = 0u8;
            let mut best_d = f32::INFINITY;
            for (code, &v) in crate::nvfp4::E2M1.iter().enumerate() {
                let d = (mag - v).abs();
                if d < best_d {
                    best_d = d;
                    best = code as u8;
                }
            }
            best
        };
        let ref_e4m3_pos = |v: f32| -> u8 {
            if !v.is_finite() {
                return 0x38;
            }
            let mut best = 0u8;
            let mut best_d = f32::INFINITY;
            for b in 0u8..0x7f {
                let d = (crate::nvfp4::e4m3(b) - v).abs();
                if d < best_d {
                    best_d = d;
                    best = b;
                }
            }
            best
        };
        let ref_e4m3_signed = |v: f32| -> u8 {
            let sign = if v < 0.0 { 0x80u8 } else { 0x00u8 };
            let mag = v.abs().min(448.0);
            let mut best = 0u8;
            let mut best_d = f32::INFINITY;
            for b in 0u8..0x7f {
                let d = (crate::nvfp4::e4m3(b) - mag).abs();
                if d < best_d {
                    best_d = d;
                    best = b;
                }
            }
            sign | best
        };

        // Check every E2M1 value and exact midpoint +- 2 ULPs, plus extremes.
        let mut e2m1_probes = vec![0.0f32, -0.0, 6.0, 100.0, f32::INFINITY, f32::NAN];
        for pair in crate::nvfp4::E2M1.windows(2) {
            let mid = 0.5 * (pair[0] + pair[1]);
            for delta in -2i32..=2 {
                e2m1_probes.push(f32::from_bits(mid.to_bits().wrapping_add_signed(delta)));
            }
        }
        for v in e2m1_probes {
            assert_eq!(nearest_e2m1(v), ref_e2m1(v), "nearest_e2m1({v:?})");
        }

        // Check every E4M3 code, every midpoint +- 3 ULPs, subnormals, negatives, Inf, NaN.
        let mut e4m3_probes = vec![
            0.0f32,
            -0.0,
            -1.0,
            -448.0,
            -1000.0,
            1e-30,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            448.0,
            1000.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        for b in 0u8..0x7e {
            let lo = crate::nvfp4::e4m3(b);
            let hi = crate::nvfp4::e4m3(b + 1);
            let mid = 0.5 * (lo + hi);
            for base in [lo, mid, hi] {
                for delta in -3i32..=3 {
                    let bits = base.to_bits().wrapping_add_signed(delta);
                    let f = f32::from_bits(bits);
                    e4m3_probes.push(f);
                    e4m3_probes.push(-f);
                }
            }
        }
        for v in e4m3_probes {
            assert_eq!(
                encode_e4m3_positive(v),
                ref_e4m3_pos(v),
                "encode_e4m3_positive({v:?}, bits={:#010x})",
                v.to_bits()
            );
            assert_eq!(
                encode_e4m3_signed(v),
                ref_e4m3_signed(v),
                "encode_e4m3_signed({v:?}, bits={:#010x})",
                v.to_bits()
            );
        }

        // Verify quantize_mxfp8 extreme exponent blocks (exp = -127, -126, 0, 126, 127).
        let mut blocks = Vec::new();
        for exp in [-127i32, -126, -10, 0, 10, 126, 127] {
            let scale = 2.0f32.powi(exp);
            for i in 0..32 {
                let frac = ((i as f32) - 15.5) / 16.0;
                blocks.push(frac * scale);
            }
        }
        let (got_v, got_s) = quantize_mxfp8(&blocks);
        for (bi, block) in blocks.chunks(32).enumerate() {
            let s = crate::nvfp4::e8m0(got_s[bi]);
            for (i, &val) in block.iter().enumerate() {
                assert_eq!(
                    got_v[bi * 32 + i],
                    ref_e4m3_signed(val / s),
                    "mxfp8 block {bi} lane {i}"
                );
            }
        }
    }

    #[test]
    fn parallel_quantize_nvfp4_and_mxfp8_match_serial_blocks() {
        let len = 36_864usize; // > 32,768 parallel threshold, multiple of 32
        let x: Vec<f32> = (0..len)
            .map(|i| (((i.wrapping_mul(31337) % 1009) as f32) - 504.0) * 0.03125)
            .collect();
        let (p_par, s_par, g_par) = quantize_nvfp4(&x);
        let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let g_ser = amax / (6.0 * 448.0);
        assert_eq!(g_par.to_bits(), g_ser.to_bits());
        let mut p_ser = vec![0u8; len / 2];
        let mut s_ser = vec![0u8; len / 16];
        quantize_nvfp4_blocks(&x, g_ser, &mut p_ser, &mut s_ser);
        assert_eq!(p_par, p_ser);
        assert_eq!(s_par, s_ser);

        let (v_par, ms_par) = quantize_mxfp8(&x);
        let mut v_ser = vec![0u8; len];
        let mut ms_ser = vec![0u8; len / 32];
        quantize_mxfp8_blocks(&x, &mut v_ser, &mut ms_ser);
        assert_eq!(v_par, v_ser);
        assert_eq!(ms_par, ms_ser);
    }
}
