//! Quantisation formats, decoded from the manifest's own arithmetic.
//!
//! The payload's planes are separate files paired 8: 1 (weights: scales),
//! which is exactly "4-bit values, one 8-bit scale per 16 values":
//!
//! ```text
//! NVFP4 w: e2m1 nibbles, 2 per byte
//!        s: e4m3 scale per 16 values, plus one fp32 global scale
//! MXFP8 w: e4m3 bytes
//!        s: e8m0 (power-of-two) scale per 32 values
//! ```

/// E2M1 magnitudes indexed by the 3-bit code.
pub const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Decode one 4-bit E2M1 code (0..15; bit 3 is the sign).
pub fn e2m1(code: u8) -> f32 {
    let mag = E2M1[(code & 0x7) as usize];
    if code & 0x8 != 0 {
        -mag
    } else {
        mag
    }
}

/// Decode an E4M3FN byte (float8 e4m3 with no infinities).
pub fn e4m3(bits: u8) -> f32 {
    let sign = if bits & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 3) & 0x0f) as i32;
    let mant = (bits & 0x07) as f32;
    if exp == 0 {
        // subnormal: mant/8 * 2^-6
        return sign * (mant / 8.0) * 2f32.powi(-6);
    }
    if exp == 0x0f {
        // E4M3FN has no infinities: only mantissa 7 (0x7f/0xff) is NaN, and
        // 0x7e (448) is the largest finite value.
        if (bits & 0x07) == 0x07 {
            return f32::NAN;
        }
    }
    sign * (1.0 + mant / 8.0) * 2f32.powi(exp - 7)
}

/// Decode an E8M0 scale byte: `2^(x - 127)`.
pub fn e8m0(bits: u8) -> f32 {
    if bits == 0xff {
        f32::NAN
    } else {
        2f32.powi(bits as i32 - 127)
    }
}

/// Unpack `n` NVFP4 values from `packed` (two per byte, low nibble first),
/// dequantised with one scale byte per 16 values and a global fp32 scale.
pub fn dequant_nvfp4(packed: &[u8], scales: &[u8], global_scale: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(packed.len() * 2);
    for (i, byte) in packed.iter().enumerate() {
        let s = e4m3(scales[i / 8]) * global_scale;
        out.push(e2m1(byte & 0x0f) * s);
        out.push(e2m1(byte >> 4) * s);
    }
    out
}

/// Dequantise a row of NVFP4 weights and compute `y = W x`.
///
/// `w` is `[n, k/2]` packed, `scales` is `[n, k/16]`, `x` is `[k]`.
pub fn gemv_nvfp4(w: &[u8], scales: &[u8], x: &[f32], k: usize, global_scale: f32) -> Vec<f32> {
    let kp = k / 2;
    let n = w.len() / kp;
    let ks = k / 16;
    let mut y = Vec::with_capacity(n);
    for row in 0..n {
        let wr = &w[row * kp..(row + 1) * kp];
        let sr = &scales[row * ks..(row + 1) * ks];
        let mut acc = 0.0f32;
        for (i, byte) in wr.iter().enumerate() {
            let s = e4m3(sr[i / 8]) * global_scale;
            let lo = e2m1(byte & 0x0f) * s;
            let hi = e2m1(byte >> 4) * s;
            acc += lo * x[2 * i] + hi * x[2 * i + 1];
        }
        y.push(acc);
    }
    y
}

/// `y = W x` for an MXFP8 weight plane (`w` = e4m3 bytes, `scales` = e8m0 per 32).
pub fn gemv_mxfp8(w: &[u8], scales: &[u8], x: &[f32], k: usize) -> Vec<f32> {
    let n = w.len() / k;
    let ks = k / 32;
    let mut y = Vec::with_capacity(n);
    for row in 0..n {
        let wr = &w[row * k..(row + 1) * k];
        let sr = &scales[row * ks..(row + 1) * ks];
        let mut acc = 0.0f32;
        for (i, byte) in wr.iter().enumerate() {
            let s = e8m0(sr[i / 32]);
            acc += e4m3(*byte) * s * x[i];
        }
        y.push(acc);
    }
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
}
