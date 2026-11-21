//! Activation quantisation (the step that turns bf16 activations into the
//! operands the tensor-core GEMMs consume).

use crate::nvfp4::E2M1;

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
fn nearest_e2m1(mag: f32) -> u8 {
    let mut best = 0u8;
    let mut best_err = f32::INFINITY;
    for (i, v) in E2M1.iter().enumerate() {
        let e = (v - mag).abs();
        if e < best_err {
            best_err = e;
            best = i as u8;
        }
    }
    best
}

/// Quantise `x` to NVFP4.
///
/// Layout mirrors ModelOpt: one e4m3 block scale per 16 values plus one fp32
/// global scale, with `value = code * s_block * s_global`. The global scale is
/// chosen so that the largest block uses the top of the e4m3 range (448).
pub fn quantize_nvfp4(x: &[f32]) -> (Vec<u8>, Vec<u8>, f32) {
    assert_eq!(x.len() % 16, 0, "nvfp4 needs a multiple of 16 values");
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    // effective scale for the loudest block must be amax/6, and its e4m3 byte
    // must be <= 448
    let global = if amax > 0.0 {
        amax / (6.0 * 448.0)
    } else {
        1.0
    };

    let mut packed = Vec::with_capacity(x.len() / 2);
    let mut scales = Vec::with_capacity(x.len() / 16);
    for block in x.chunks(16) {
        let bmax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let s = if bmax > 0.0 {
            (bmax / (6.0 * global)).clamp(2f32.powi(-9), 448.0)
        } else {
            1.0
        };
        let s_enc = encode_e4m3_positive(s);
        scales.push(s_enc);
        // Quantise against the *encoded* scale, never the ideal one: using the
        // pre-rounding value here puts values on the wrong side of a code
        // boundary and the error doubles.
        let eff = crate::nvfp4::e4m3(s_enc) * global;
        let mut hi_nibble: Option<u8> = None;
        for v in block {
            let scaled = v / eff;
            let code = nearest_e2m1(scaled.abs());
            let code = if scaled < 0.0 { code | 0x8 } else { code };
            match hi_nibble.take() {
                None => hi_nibble = Some(code),
                Some(lo) => packed.push((code << 4) | lo),
            }
        }
    }
    (packed, scales, global)
}

/// Nearest E4M3 byte for a positive magnitude (used by the reference quantiser).
fn encode_e4m3_positive(v: f32) -> u8 {
    let mut best = 0x38u8; // 1.0
    let mut best_err = f32::INFINITY;
    for bits in 0u8..=0x7e {
        let e = (crate::nvfp4::e4m3(bits) - v).abs();
        if e < best_err {
            best_err = e;
            best = bits;
        }
    }
    best
}

/// Quantise to MXFP8 (e4m3 values, e8m0 scale per 32).
pub fn quantize_mxfp8(x: &[f32]) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(x.len() % 32, 0, "mxfp8 needs a multiple of 32 values");
    let mut values = Vec::with_capacity(x.len());
    let mut scales = Vec::with_capacity(x.len() / 32);
    for block in x.chunks(32) {
        let amax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let exp = if amax > 0.0 {
            amax.log2().ceil().clamp(-127.0, 127.0) as i32
        } else {
            0
        };
        scales.push((exp + 127) as u8);
        let s = 2f32.powi(exp);
        for v in block {
            values.push(encode_e4m3_signed(v / s));
        }
    }
    (values, scales)
}

fn encode_e4m3_signed(v: f32) -> u8 {
    let sign = if v < 0.0 { 0x80u8 } else { 0x00u8 };
    let mag = v.abs().min(448.0);
    let mut best = 0u8;
    let mut best_err = f32::INFINITY;
    for bits in 0u8..=0x7e {
        let e = (crate::nvfp4::e4m3(bits) - mag).abs();
        if e < best_err {
            best_err = e;
            best = bits;
        }
    }
    sign | best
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
}
