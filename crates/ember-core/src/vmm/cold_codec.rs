//! Asymmetric Lossless-Hot / Quantized-Cold Host-NUMA VMM MLA Latent Codecs
//! (High-Density Live KV & Sub-Millisecond PCIe Transfer).
//!
//! Hot GDDR7 KV pages stay **100% unmodified lossless** during active decode.
//! When idle/cold pages demote across PCIe Gen4 from GDDR7 to Host-NUMA VMM
//! (or Tier-3 NVMe Vault), this module provides two complementary pure-Rust,
//! `0`-`unsafe` reference codecs:
//!
//! 1. **General BF16 MLA Cold Codec ([`ColdMlaCodecProfile`]):** for models whose
//!    hot MLA cache is uncompressed BF16 `(c_kv = 512, k_pe = 64)` (`1,152 B/token`):
//!    - [`ColdMlaCodecProfile::Int4CkvBf16Kpe`]: group-32 symmetric INT4 `c_kv`
//!      + **100% bit-exact BF16 `k_pe`** (`416 B/token`, `2.77×` compression).
//!    - [`ColdMlaCodecProfile::Int4CkvInt8Kpe`]: group-32 symmetric INT4 `c_kv`
//!      + group-32 symmetric INT8 `k_pe` (`360 B/token`, `3.20×` compression).
//! 2. **DeepSeek-V4.1-Flash Native 8-Plane Cold Compactor ([`dsv41`]):** operates
//!    directly on DSV4.1's live `113,920 B` 8-plane NVFP4 + MXFP4-indexer page
//!    (`3 × (18,432 + 4,352) + (36,864 + 8,704)`), preserving all `21,760 B` of
//!    DSA sparse indexer keys **100% bit-exact** while compacting the `92,160 B`
//!    (`320 × 288 B`) NVFP4 latent records into group-32 3-bit (`88,320 B/page`,
//!    `1.29×`) or 2-bit (`67,840 B/page`, `1.68×`) cold storage.

pub mod dsv41;

use crate::error::{Error, Result};

/// Standard MLA compressed KV latent dimension (`c_kv`).
pub const MLA_C_KV_DIM: usize = 512;
/// Standard MLA rotary positional key dimension (`k_pe`).
pub const MLA_K_PE_DIM: usize = 64;
/// Total per-token MLA KV feature count (`c_kv + k_pe = 576`).
pub const MLA_TOTAL_DIM: usize = MLA_C_KV_DIM + MLA_K_PE_DIM;
/// Elements per symmetric quantization group (`G = 32`).
pub const MLA_QUANT_GROUP_SIZE: usize = 32;
/// Number of `c_kv` quantization groups per token (`512 / 32 = 16`).
pub const MLA_C_KV_GROUPS: usize = MLA_C_KV_DIM / MLA_QUANT_GROUP_SIZE;
/// Number of `k_pe` quantization groups per token (`64 / 32 = 2`).
pub const MLA_K_PE_GROUPS: usize = MLA_K_PE_DIM / MLA_QUANT_GROUP_SIZE;
/// Uncompressed BF16 bytes per token (`(512 + 64) * 2 = 1,152 B`).
pub const MLA_BF16_BYTES_PER_TOKEN: usize = MLA_TOTAL_DIM * 2;
/// Default DeepSeek-V4.1 logical page width in tokens (`128`).
pub const DSV41_PAGE_TOKENS: usize = 128;

/// Packed `c_kv` bytes per token: `16` BF16 scales (`32 B`) + `512 / 2` packed nibbles (`256 B`).
pub const PACKED_C_KV_BYTES_PER_TOKEN: usize = MLA_C_KV_GROUPS * 2 + MLA_C_KV_DIM / 2;
/// Lossless BF16 `k_pe` bytes per token (`64 * 2 = 128 B`).
pub const LOSSLESS_K_PE_BYTES_PER_TOKEN: usize = MLA_K_PE_DIM * 2;
/// Symmetric INT8 `k_pe` bytes per token (`2` BF16 scales + `64` int8 + `4 B` align = `72 B`).
pub const INT8_K_PE_BYTES_PER_TOKEN: usize = MLA_K_PE_GROUPS * 2 + MLA_K_PE_DIM + 4;

/// Asymmetric cold Host-NUMA VMM compression profile for BF16 MLA latents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColdMlaCodecProfile {
    /// Group-32 symmetric INT4 `c_kv` + 100% lossless BF16 `k_pe` (`416 B/token`, `2.77×`).
    Int4CkvBf16Kpe,
    /// Group-32 symmetric INT4 `c_kv` + group-32 symmetric INT8 `k_pe` (`360 B/token`, `3.20×`).
    Int4CkvInt8Kpe,
}

impl ColdMlaCodecProfile {
    /// Exact encoded wire size in bytes for one MLA token (16-byte aligned for CUDA vectorized loads).
    #[inline]
    #[must_use]
    pub const fn bytes_per_token(self) -> usize {
        match self {
            Self::Int4CkvBf16Kpe => PACKED_C_KV_BYTES_PER_TOKEN + LOSSLESS_K_PE_BYTES_PER_TOKEN,
            Self::Int4CkvInt8Kpe => PACKED_C_KV_BYTES_PER_TOKEN + INT8_K_PE_BYTES_PER_TOKEN,
        }
    }

    /// Exact encoded bytes for one layer's page of `page_tokens` tokens.
    #[inline]
    #[must_use]
    pub const fn bytes_per_layer_page(self, page_tokens: usize) -> usize {
        self.bytes_per_token() * page_tokens
    }

    /// Compression ratio relative to uncompressed BF16 `(c_kv + k_pe)`.
    #[inline]
    #[must_use]
    pub fn compression_ratio_vs_bf16(self) -> f64 {
        (MLA_BF16_BYTES_PER_TOKEN as f64) / (self.bytes_per_token() as f64)
    }

    /// Stable wire identifier for manifest/ABI headers.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Int4CkvBf16Kpe => "mla_int4_ckv_bf16_kpe_g32_v1",
            Self::Int4CkvInt8Kpe => "mla_int4_ckv_int8_kpe_g32_v1",
        }
    }
}

/// Deterministic IEEE-754 `f32 -> bf16` conversion with round-to-nearest-even.
#[inline]
#[must_use]
pub fn f32_to_bf16_rne(val: f32) -> u16 {
    let bits = val.to_bits();
    let exp = bits & 0x7F80_0000;
    if exp == 0x7F80_0000 {
        let mant = bits & 0x007F_FFFF;
        let top = (bits >> 16) as u16;
        return if mant != 0 { top | 0x0040 } else { top };
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x0000_7FFF + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Exact `bf16 -> f32` widening.
#[inline]
#[must_use]
pub const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
fn quantize_sym_i4(val: f32, inv_scale: f32) -> i8 {
    if !val.is_finite() || !inv_scale.is_finite() {
        return 0;
    }
    (val * inv_scale).round_ties_even().clamp(-7.0, 7.0) as i8
}

#[inline]
fn quantize_sym_i8(val: f32, inv_scale: f32) -> i8 {
    if !val.is_finite() || !inv_scale.is_finite() {
        return 0;
    }
    (val * inv_scale).round_ties_even().clamp(-127.0, 127.0) as i8
}

/// Encode one BF16 MLA token `(c_kv[512], k_pe[64])` into `dst`.
pub fn encode_mla_token(
    profile: ColdMlaCodecProfile,
    c_kv: &[f32],
    k_pe: &[f32],
    dst: &mut [u8],
) -> Result<()> {
    if c_kv.len() != MLA_C_KV_DIM {
        return Err(Error::Format(format!(
            "c_kv length ({}) must equal {MLA_C_KV_DIM}",
            c_kv.len()
        )));
    }
    if k_pe.len() != MLA_K_PE_DIM {
        return Err(Error::Format(format!(
            "k_pe length ({}) must equal {MLA_K_PE_DIM}",
            k_pe.len()
        )));
    }
    let want = profile.bytes_per_token();
    if dst.len() != want {
        return Err(Error::Format(format!(
            "cold MLA output buffer length ({}) must equal {want} for {}",
            dst.len(),
            profile.as_str()
        )));
    }

    let (scales_buf, rest) = dst.split_at_mut(MLA_C_KV_GROUPS * 2);
    let (nibbles_buf, k_pe_buf) = rest.split_at_mut(MLA_C_KV_DIM / 2);

    for g in 0..MLA_C_KV_GROUPS {
        let group = &c_kv[g * MLA_QUANT_GROUP_SIZE..(g + 1) * MLA_QUANT_GROUP_SIZE];
        let mut amax = 0.0f32;
        for &v in group {
            if v.is_finite() {
                amax = amax.max(v.abs());
            }
        }
        let scale_bf16 = f32_to_bf16_rne(amax / 7.0);
        let scale_f32 = bf16_to_f32(scale_bf16);
        let inv_scale = if scale_f32 > 0.0 {
            1.0 / scale_f32
        } else {
            0.0
        };
        scales_buf[g * 2..g * 2 + 2].copy_from_slice(&scale_bf16.to_le_bytes());

        let nib_dst =
            &mut nibbles_buf[g * (MLA_QUANT_GROUP_SIZE / 2)..(g + 1) * (MLA_QUANT_GROUP_SIZE / 2)];
        for (pair_idx, out_byte) in nib_dst.iter_mut().enumerate() {
            let q0 = quantize_sym_i4(group[pair_idx * 2], inv_scale);
            let q1 = quantize_sym_i4(group[pair_idx * 2 + 1], inv_scale);
            let lo = (q0 + 8) as u8 & 0x0F;
            let hi = (q1 + 8) as u8 & 0x0F;
            *out_byte = lo | (hi << 4);
        }
    }

    match profile {
        ColdMlaCodecProfile::Int4CkvBf16Kpe => {
            for (i, &v) in k_pe.iter().enumerate() {
                let b = f32_to_bf16_rne(v);
                k_pe_buf[i * 2..i * 2 + 2].copy_from_slice(&b.to_le_bytes());
            }
        }
        ColdMlaCodecProfile::Int4CkvInt8Kpe => {
            let (ks_buf, krest) = k_pe_buf.split_at_mut(MLA_K_PE_GROUPS * 2);
            let (kvals_buf, pad_buf) = krest.split_at_mut(MLA_K_PE_DIM);
            for g in 0..MLA_K_PE_GROUPS {
                let group = &k_pe[g * MLA_QUANT_GROUP_SIZE..(g + 1) * MLA_QUANT_GROUP_SIZE];
                let mut amax = 0.0f32;
                for &v in group {
                    if v.is_finite() {
                        amax = amax.max(v.abs());
                    }
                }
                let scale_bf16 = f32_to_bf16_rne(amax / 127.0);
                let scale_f32 = bf16_to_f32(scale_bf16);
                let inv_scale = if scale_f32 > 0.0 {
                    1.0 / scale_f32
                } else {
                    0.0
                };
                ks_buf[g * 2..g * 2 + 2].copy_from_slice(&scale_bf16.to_le_bytes());
                let dst_g =
                    &mut kvals_buf[g * MLA_QUANT_GROUP_SIZE..(g + 1) * MLA_QUANT_GROUP_SIZE];
                for (dst_b, &v) in dst_g.iter_mut().zip(group) {
                    *dst_b = quantize_sym_i8(v, inv_scale) as u8;
                }
            }
            pad_buf.fill(0);
        }
    }
    Ok(())
}

/// Decode one encoded cold MLA token back into `c_kv_out[512]` and `k_pe_out[64]`.
pub fn decode_mla_token(
    profile: ColdMlaCodecProfile,
    src: &[u8],
    c_kv_out: &mut [f32],
    k_pe_out: &mut [f32],
) -> Result<()> {
    let want = profile.bytes_per_token();
    if src.len() != want {
        return Err(Error::Format(format!(
            "cold MLA input length ({}) must equal {want} for {}",
            src.len(),
            profile.as_str()
        )));
    }
    if c_kv_out.len() != MLA_C_KV_DIM {
        return Err(Error::Format(format!(
            "c_kv_out length ({}) must equal {MLA_C_KV_DIM}",
            c_kv_out.len()
        )));
    }
    if k_pe_out.len() != MLA_K_PE_DIM {
        return Err(Error::Format(format!(
            "k_pe_out length ({}) must equal {MLA_K_PE_DIM}",
            k_pe_out.len()
        )));
    }

    let (scales_buf, rest) = src.split_at(MLA_C_KV_GROUPS * 2);
    let (nibbles_buf, k_pe_buf) = rest.split_at(MLA_C_KV_DIM / 2);

    for g in 0..MLA_C_KV_GROUPS {
        let scale_bits = u16::from_le_bytes([scales_buf[g * 2], scales_buf[g * 2 + 1]]);
        let scale = bf16_to_f32(scale_bits);
        if !scale.is_finite() {
            return Err(Error::Format(format!(
                "non-finite c_kv BF16 scale (0x{scale_bits:04x}) in group {g}"
            )));
        }
        let nib_src =
            &nibbles_buf[g * (MLA_QUANT_GROUP_SIZE / 2)..(g + 1) * (MLA_QUANT_GROUP_SIZE / 2)];
        let dst_g = &mut c_kv_out[g * MLA_QUANT_GROUP_SIZE..(g + 1) * MLA_QUANT_GROUP_SIZE];
        for (pair_idx, &byte) in nib_src.iter().enumerate() {
            let q0 = ((byte & 0x0F) as i32) - 8;
            let q1 = (((byte >> 4) & 0x0F) as i32) - 8;
            dst_g[pair_idx * 2] = (q0 as f32) * scale;
            dst_g[pair_idx * 2 + 1] = (q1 as f32) * scale;
        }
    }

    match profile {
        ColdMlaCodecProfile::Int4CkvBf16Kpe => {
            for (i, dst) in k_pe_out.iter_mut().enumerate() {
                let bits = u16::from_le_bytes([k_pe_buf[i * 2], k_pe_buf[i * 2 + 1]]);
                let val = bf16_to_f32(bits);
                if !val.is_finite() {
                    return Err(Error::Format(format!(
                        "non-finite k_pe BF16 value (0x{bits:04x}) at dim {i}"
                    )));
                }
                *dst = val;
            }
        }
        ColdMlaCodecProfile::Int4CkvInt8Kpe => {
            let (ks_buf, krest) = k_pe_buf.split_at(MLA_K_PE_GROUPS * 2);
            let kvals_buf = &krest[..MLA_K_PE_DIM];
            for g in 0..MLA_K_PE_GROUPS {
                let scale_bits = u16::from_le_bytes([ks_buf[g * 2], ks_buf[g * 2 + 1]]);
                let scale = bf16_to_f32(scale_bits);
                if !scale.is_finite() {
                    return Err(Error::Format(format!(
                        "non-finite k_pe BF16 scale (0x{scale_bits:04x}) in group {g}"
                    )));
                }
                let src_g = &kvals_buf[g * MLA_QUANT_GROUP_SIZE..(g + 1) * MLA_QUANT_GROUP_SIZE];
                let dst_g = &mut k_pe_out[g * MLA_QUANT_GROUP_SIZE..(g + 1) * MLA_QUANT_GROUP_SIZE];
                for (dst, &b) in dst_g.iter_mut().zip(src_g) {
                    *dst = (b as i8 as f32) * scale;
                }
            }
        }
    }
    Ok(())
}

/// Encode a full contiguous page of `num_tokens` BF16 MLA tokens.
pub fn encode_mla_page(
    profile: ColdMlaCodecProfile,
    c_kv_flat: &[f32],
    k_pe_flat: &[f32],
    num_tokens: usize,
) -> Result<Vec<u8>> {
    let want_c_kv = num_tokens
        .checked_mul(MLA_C_KV_DIM)
        .ok_or_else(|| Error::Format(format!("num_tokens ({num_tokens}) overflows c_kv size")))?;
    if c_kv_flat.len() != want_c_kv {
        return Err(Error::Format(format!(
            "c_kv_flat len ({}) != num_tokens ({num_tokens}) * {MLA_C_KV_DIM}",
            c_kv_flat.len()
        )));
    }
    let want_k_pe = num_tokens
        .checked_mul(MLA_K_PE_DIM)
        .ok_or_else(|| Error::Format(format!("num_tokens ({num_tokens}) overflows k_pe size")))?;
    if k_pe_flat.len() != want_k_pe {
        return Err(Error::Format(format!(
            "k_pe_flat len ({}) != num_tokens ({num_tokens}) * {MLA_K_PE_DIM}",
            k_pe_flat.len()
        )));
    }
    let stride = profile.bytes_per_token();
    let out_len = num_tokens.checked_mul(stride).ok_or_else(|| {
        Error::Format(format!("num_tokens ({num_tokens}) overflows output bytes"))
    })?;
    let mut out = vec![0u8; out_len];
    for t in 0..num_tokens {
        encode_mla_token(
            profile,
            &c_kv_flat[t * MLA_C_KV_DIM..(t + 1) * MLA_C_KV_DIM],
            &k_pe_flat[t * MLA_K_PE_DIM..(t + 1) * MLA_K_PE_DIM],
            &mut out[t * stride..(t + 1) * stride],
        )?;
    }
    Ok(out)
}

/// Decode a full contiguous page of `num_tokens` BF16 MLA tokens.
pub fn decode_mla_page(
    profile: ColdMlaCodecProfile,
    encoded: &[u8],
    num_tokens: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let stride = profile.bytes_per_token();
    let want_bytes = num_tokens.checked_mul(stride).ok_or_else(|| {
        Error::Format(format!("num_tokens ({num_tokens}) overflows encoded bytes"))
    })?;
    if encoded.len() != want_bytes {
        return Err(Error::Format(format!(
            "encoded page len ({}) != num_tokens ({num_tokens}) * {stride}",
            encoded.len()
        )));
    }
    let c_kv_len = num_tokens
        .checked_mul(MLA_C_KV_DIM)
        .ok_or_else(|| Error::Format(format!("num_tokens ({num_tokens}) overflows c_kv size")))?;
    let k_pe_len = num_tokens
        .checked_mul(MLA_K_PE_DIM)
        .ok_or_else(|| Error::Format(format!("num_tokens ({num_tokens}) overflows k_pe size")))?;
    let mut c_kv = vec![0.0f32; c_kv_len];
    let mut k_pe = vec![0.0f32; k_pe_len];
    for t in 0..num_tokens {
        decode_mla_token(
            profile,
            &encoded[t * stride..(t + 1) * stride],
            &mut c_kv[t * MLA_C_KV_DIM..(t + 1) * MLA_C_KV_DIM],
            &mut k_pe[t * MLA_K_PE_DIM..(t + 1) * MLA_K_PE_DIM],
        )?;
    }
    Ok((c_kv, k_pe))
}

/// Round-trip fidelity metrics for quality gating cold Host-VMM compression.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColdMlaRoundtripQuality {
    pub c_kv_cosine_similarity: f64,
    pub c_kv_snr_db: f64,
    pub k_pe_max_abs_err: f32,
    pub k_pe_cosine_similarity: f64,
    pub compression_ratio_vs_bf16: f64,
}

pub(crate) fn cosine_and_snr(orig: &[f32], recon: &[f32]) -> (f64, f64) {
    let mut dot = 0.0f64;
    let mut norm_o = 0.0f64;
    let mut norm_r = 0.0f64;
    let mut err_sq = 0.0f64;
    for (&o, &r) in orig.iter().zip(recon.iter()) {
        let fo = f64::from(o);
        let fr = f64::from(r);
        dot += fo * fr;
        norm_o += fo * fo;
        norm_r += fr * fr;
        let d = fo - fr;
        err_sq += d * d;
    }
    let cos = if norm_o > 0.0 && norm_r > 0.0 {
        dot / (norm_o.sqrt() * norm_r.sqrt())
    } else {
        1.0
    };
    let snr_db = if err_sq > 0.0 && norm_o > 0.0 {
        10.0 * (norm_o / err_sq).log10()
    } else {
        f64::INFINITY
    };
    (cos, snr_db)
}

/// Measure round-trip reconstruction fidelity across `num_tokens` BF16 MLA tokens.
pub fn measure_mla_roundtrip_quality(
    profile: ColdMlaCodecProfile,
    c_kv_flat: &[f32],
    k_pe_flat: &[f32],
    num_tokens: usize,
) -> Result<ColdMlaRoundtripQuality> {
    let encoded = encode_mla_page(profile, c_kv_flat, k_pe_flat, num_tokens)?;
    let (dec_c_kv, dec_k_pe) = decode_mla_page(profile, &encoded, num_tokens)?;
    let (c_kv_cos, c_kv_snr_db) = cosine_and_snr(c_kv_flat, &dec_c_kv);
    let (k_pe_cos, _) = cosine_and_snr(k_pe_flat, &dec_k_pe);
    let k_pe_max_abs_err = k_pe_flat
        .iter()
        .zip(dec_k_pe.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    Ok(ColdMlaRoundtripQuality {
        c_kv_cosine_similarity: c_kv_cos,
        c_kv_snr_db,
        k_pe_max_abs_err,
        k_pe_cosine_similarity: k_pe_cos,
        compression_ratio_vs_bf16: profile.compression_ratio_vs_bf16(),
    })
}

#[cfg(test)]
mod tests;
