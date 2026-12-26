//! DeepSeek-V4.1-Flash Native 8-Plane Cold Host-VMM Page Compactor.
//!
//! DeepSeek-V4.1-Flash's live GDDR7 KV page is **already NVFP4-compressed**
//! (`113,920 B` per 128-token logical page across 8 shared KV/index planes):
//! - **3 ratio-2 sources** (`64` physical records per 128-token page each):
//!   - Latent plane: `64 × 288 B = 18,432 B` (`512` E2M1 FP4 nibbles = `256 B` + `32` E4M3FN scales = `32 B`)
//!   - DSA indexer plane: `64 × 68 B = 4,352 B` (`128` MXFP4 values = `64 B` + `4` scales = `4 B`)
//! - **1 ratio-1 source** (`128` physical records per 128-token page):
//!   - Latent plane: `128 × 288 B = 36,864 B`
//!   - DSA indexer plane: `128 × 68 B = 8,704 B`
//!
//! Total live page = `320 × 288 B` (`92,160 B` latent) + `320 × 68 B` (`21,760 B` indexer)
//! = **`113,920 B/page`**.
//!
//! When a page demotes from GDDR7 to Cold Host-NUMA VMM (or Tier-3 NVMe Vault),
//! this compactor keeps all `21,760 B` of DSA sparse indexer planes **100% bit-exact**
//! (guaranteeing zero top-k sparse page-selection drift!) while compacting the `320`
//! NVFP4 latent records using **mid-tread symmetric quantizers** (preserving exact `0.0`!):
//! - [`Dsv41ColdPageProfile::KeepIndexLosslessLatentInt3`]: `208 B/record`
//!   (`16 B` E4M3FN group-32 scales + `192 B` 3-bit mid-tread `{-3..+3}`) -> **`88,320 B/page`** (`1.29×`).
//! - [`Dsv41ColdPageProfile::KeepIndexLosslessLatentInt2`]: `144 B/record`
//!   (`16 B` E4M3FN group-32 scales + `128 B` 2-bit mid-tread ternary `{-1, 0, +1}`) -> **`67,840 B/page`** (`1.68×`,
//!   archival/experimental pending 128k NIAH / GSM8K / `58/58` logits parity gate before live Host-VMM wiring).

use super::{cosine_and_snr, DSV41_PAGE_TOKENS, MLA_C_KV_DIM};
use crate::error::{Error, Result};

/// Live DeepSeek-V4.1-Flash NVFP4 latent record size in bytes (`256 B` data + `32 B` E4M3FN scales).
pub const DSV41_LIVE_LATENT_RECORD_BYTES: usize = 288;
/// Live DeepSeek-V4.1-Flash MXFP4 DSA indexer record size in bytes.
pub const DSV41_LIVE_INDEX_RECORD_BYTES: usize = 68;
/// Total physical latent (and indexer) records across all 4 shared KV sources (`3*64 + 128 = 320`).
pub const DSV41_TOTAL_RECORDS_PER_PAGE: usize = 320;
/// Exact live 8-plane byte layout matching `cache_boot.rs`:
/// `[latent_r2_0, index_r2_0, latent_r2_1, index_r2_1, latent_r2_2, index_r2_2, latent_r1, index_r1]`.
pub const DSV41_PLANE_BYTES: [usize; 8] =
    [18_432, 4_352, 18_432, 4_352, 18_432, 4_352, 36_864, 8_704];
/// Exact total live latent bytes per 128-token logical page (`320 * 288 = 92,160 B`).
pub const DSV41_LIVE_LATENT_BYTES_PER_PAGE: usize =
    DSV41_TOTAL_RECORDS_PER_PAGE * DSV41_LIVE_LATENT_RECORD_BYTES;
/// Exact total live DSA indexer bytes per 128-token logical page (`320 * 68 = 21,760 B`).
pub const DSV41_LIVE_INDEX_BYTES_PER_PAGE: usize =
    DSV41_TOTAL_RECORDS_PER_PAGE * DSV41_LIVE_INDEX_RECORD_BYTES;
/// Exact total live bytes per 128-token logical page (`113,920 B`).
pub const DSV41_LIVE_PAGE_BYTES: usize =
    DSV41_LIVE_LATENT_BYTES_PER_PAGE + DSV41_LIVE_INDEX_BYTES_PER_PAGE;

/// Exact IEEE E2M1 FP4 lookup table (unsigned magnitude for 3-bit code `0..=7`).
const E2M1_MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Compile-time exact lookup table for all 127 non-negative finite FP8 E4M3FN codes (`0..=126`).
/// Code `0x7F` (and `0xFF`) is `NaN` in E4M3FN and is rejected fail-closed on decode.
const E4M3FN_LUT: [f32; 127] = build_e4m3fn_lut();

const fn build_e4m3fn_lut() -> [f32; 127] {
    let mut lut = [0.0f32; 127];
    let mut code = 1usize;
    while code < 127 {
        let exp = (code >> 3) & 0x0F;
        let mant = (code & 0x07) as f32;
        if exp == 0 {
            lut[code] = mant * (1.0 / 512.0);
        } else {
            // Exact binary power 2^(exp - 7) via IEEE-754 f32 exponent bits (no powi!).
            let pow2_bits = (((exp as i32) - 7 + 127) as u32) << 23;
            let pow2 = f32::from_bits(pow2_bits);
            lut[code] = (1.0 + mant * 0.125) * pow2;
        }
        code += 1;
    }
    lut
}

/// Cold Host-NUMA VMM compaction profile for native `113,920 B` DeepSeek-V4.1-Flash pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dsv41ColdPageProfile {
    /// Lossless `21,760 B` DSA indexer + mid-tread symmetric 3-bit latent `{-3..+3}` (`208 B/rec`, `88,320 B/page`).
    KeepIndexLosslessLatentInt3,
    /// Lossless `21,760 B` DSA indexer + mid-tread ternary 2-bit latent `{-1, 0, +1}` (`144 B/rec`, `67,840 B/page`).
    /// Experimental archival tier: gate behind 128k NIAH / GSM8K / `58/58` logits parity before live Host-VMM wiring.
    KeepIndexLosslessLatentInt2,
}

impl Dsv41ColdPageProfile {
    /// Encoded bytes per compacted `512`-dim latent record (16-byte aligned).
    #[inline]
    #[must_use]
    pub const fn latent_record_bytes(self) -> usize {
        match self {
            Self::KeepIndexLosslessLatentInt3 => 208,
            Self::KeepIndexLosslessLatentInt2 => 144,
        }
    }

    /// Total encoded bytes per 128-token logical page (all 8 planes: compacted latents + lossless indexer).
    #[inline]
    #[must_use]
    pub const fn page_bytes(self) -> usize {
        DSV41_TOTAL_RECORDS_PER_PAGE * self.latent_record_bytes() + DSV41_LIVE_INDEX_BYTES_PER_PAGE
    }

    /// Compression ratio relative to the live `113,920 B` NVFP4 + MXFP4-indexer page.
    #[inline]
    #[must_use]
    pub fn compression_ratio_vs_live_nvfp4(self) -> f64 {
        (DSV41_LIVE_PAGE_BYTES as f64) / (self.page_bytes() as f64)
    }

    /// Stable wire identifier.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::KeepIndexLosslessLatentInt3 => "dsv41_cold_idx_lossless_lat_i3_g32_v1",
            Self::KeepIndexLosslessLatentInt2 => "dsv41_cold_idx_lossless_lat_i2_g32_v1",
        }
    }
}

/// Decode one IEEE E2M1 4-bit nibble (`bit 3 = sign`, `bits 2..0 = magnitude`).
#[inline]
#[must_use]
pub const fn e2m1_nibble_to_f32(nibble: u8) -> f32 {
    let mag = E2M1_MAG[(nibble & 0x07) as usize];
    if (nibble & 0x08) != 0 {
        -mag
    } else {
        mag
    }
}

/// Encode `val` to nearest IEEE E2M1 4-bit nibble using exact IEEE ties-to-even
/// (`0.25 -> 0`, `0.75 -> 2`, `1.25 -> 2`, `1.75 -> 4`, `2.5 -> 4`, `3.5 -> 6`, `5.0 -> 6`),
/// preserving signed zero (`-0.0 -> 0x08`) to match `compressed_reference.py:334`.
#[inline]
#[must_use]
pub fn f32_to_e2m1_nibble(val: f32) -> u8 {
    if !val.is_finite() {
        return 0;
    }
    let sign = if val.is_sign_negative() { 0x08u8 } else { 0 };
    let a = val.abs();
    // Exact IEEE-754 ties-to-even midpoints between [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]:
    // Even codes (0, 2, 4, 6) absorb exact ties; odd codes (1, 3, 5) use strict inequalities.
    let code = if a <= 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a <= 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a <= 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a <= 5.0 {
        6
    } else {
        7
    };
    sign | code
}

/// Decode a non-negative FP8 E4M3FN scale byte, failing closed on `0x7F`/`0xFF` (`NaN`)
/// or negative scale bytes (`byte >= 0x80`).
#[inline]
pub fn decode_e4m3fn_scale_checked(byte: u8) -> Result<f32> {
    if (byte & 0x7F) == 0x7F || (byte & 0x80) != 0 {
        return Err(Error::Format(format!(
            "invalid E4M3FN scale byte 0x{byte:02x} (NaN or negative)"
        )));
    }
    Ok(E4M3FN_LUT[byte as usize])
}

/// Fast infallible LUT lookup for valid non-negative E4M3FN scale codes (`0..=126`).
#[inline]
#[must_use]
pub const fn e4m3fn_scale_to_f32(byte: u8) -> f32 {
    let u = (byte & 0x7F) as usize;
    if u == 0x7F {
        0.0
    } else {
        E4M3FN_LUT[u]
    }
}

/// Encode a non-negative scale into nearest FP8 E4M3FN (`[0.0, 448.0]`) via `O(log 127)` binary
/// search over `E4M3FN_LUT` (zero `powi()` calls, exact ties-to-even).
#[inline]
#[must_use]
pub fn f32_to_e4m3fn_scale(val: f32) -> u8 {
    if !val.is_finite() || val <= 0.0 {
        return 0;
    }
    let clamped = val.min(448.0);
    let idx = E4M3FN_LUT.partition_point(|&v| v < clamped);
    if idx == 0 {
        return 0;
    }
    if idx >= E4M3FN_LUT.len() {
        return (E4M3FN_LUT.len() - 1) as u8;
    }
    let lo = idx - 1;
    let hi = idx;
    let d_lo = clamped - E4M3FN_LUT[lo];
    let d_hi = E4M3FN_LUT[hi] - clamped;
    if d_lo < d_hi || (d_lo == d_hi && (lo & 1) == 0) {
        lo as u8
    } else {
        hi as u8
    }
}

/// Decode one live `288 B` NVFP4 DSV4.1 latent record (`256 B` E2M1 + `32 B` E4M3FN group-16 scales) into `out[512]`.
pub fn decode_live_nvfp4_record(record: &[u8], out: &mut [f32; MLA_C_KV_DIM]) -> Result<()> {
    if record.len() != DSV41_LIVE_LATENT_RECORD_BYTES {
        return Err(Error::Format(format!(
            "live NVFP4 record len ({}) != {DSV41_LIVE_LATENT_RECORD_BYTES}",
            record.len()
        )));
    }
    let (data, scales) = record.split_at(MLA_C_KV_DIM / 2);
    for (g, &scale_b) in scales.iter().enumerate() {
        let scale = decode_e4m3fn_scale_checked(scale_b)?;
        let base_dim = g * 16;
        let base_byte = g * 8;
        for pair in 0..8 {
            let b = data[base_byte + pair];
            out[base_dim + pair * 2] = e2m1_nibble_to_f32(b & 0x0F) * scale;
            out[base_dim + pair * 2 + 1] = e2m1_nibble_to_f32((b >> 4) & 0x0F) * scale;
        }
    }
    Ok(())
}

/// Encode `vals[512]` into one live `288 B` NVFP4 DSV4.1 latent record (`256 B` E2M1 + `32 B` E4M3FN group-16 scales).
///
/// Uses direct `group[i] / scale` division (not rounded reciprocal multiplication) and clamps
/// non-zero subnormal scales to `E4M3FN_LUT[1]` (`2^-9`) to match `compressed_reference.py:322`.
pub fn encode_live_nvfp4_record(vals: &[f32; MLA_C_KV_DIM], dst: &mut [u8]) -> Result<()> {
    if dst.len() != DSV41_LIVE_LATENT_RECORD_BYTES {
        return Err(Error::Format(format!(
            "live NVFP4 dst len ({}) != {DSV41_LIVE_LATENT_RECORD_BYTES}",
            dst.len()
        )));
    }
    let (data, scales) = dst.split_at_mut(MLA_C_KV_DIM / 2);
    for (g, scale_out) in scales.iter_mut().enumerate() {
        let group = &vals[g * 16..(g + 1) * 16];
        let mut amax = 0.0f32;
        for &v in group {
            if v.is_finite() {
                amax = amax.max(v.abs());
            }
        }
        let scale_b = if amax > 0.0 {
            f32_to_e4m3fn_scale((amax / 6.0).max(E4M3FN_LUT[1]))
        } else {
            0
        };
        *scale_out = scale_b;
        let scale = E4M3FN_LUT[scale_b as usize];
        let base_byte = g * 8;
        for pair in 0..8 {
            let v0 = if scale > 0.0 {
                group[pair * 2] / scale
            } else {
                0.0
            };
            let v1 = if scale > 0.0 {
                group[pair * 2 + 1] / scale
            } else {
                0.0
            };
            let lo = f32_to_e2m1_nibble(v0);
            let hi = f32_to_e2m1_nibble(v1);
            data[base_byte + pair] = (lo & 0x0F) | ((hi & 0x0F) << 4);
        }
    }
    Ok(())
}

fn compact_record_int2(vals: &[f32; MLA_C_KV_DIM], dst: &mut [u8]) {
    // Mid-tread ternary 2-bit quantizer with exact 0.0 level: codes {0 -> -1, 1 -> 0, 2 -> +1}.
    // Scale = amax / 1.7 balances dynamic range and zero-threshold for Gaussian-like MLA latents.
    let (scales, payload) = dst.split_at_mut(16);
    for (g, scale_slot) in scales.iter_mut().enumerate() {
        let group = &vals[g * 32..(g + 1) * 32];
        let mut amax = 0.0f32;
        for &v in group {
            if v.is_finite() {
                amax = amax.max(v.abs());
            }
        }
        let sb = if amax > 0.0 {
            f32_to_e4m3fn_scale((amax / 1.7).max(E4M3FN_LUT[1]))
        } else {
            0
        };
        *scale_slot = sb;
        let scale = E4M3FN_LUT[sb as usize];
        for q in 0..8 {
            let mut packed = 0u8;
            for lane in 0..4 {
                let raw = group[q * 4 + lane];
                let x = if scale > 0.0 && raw.is_finite() {
                    raw / scale
                } else {
                    0.0
                };
                // Mid-tread thresholds at -0.5 and +0.5 map 0.0 strictly to code 1 (exact 0.0).
                let code = if x <= -0.5 {
                    0u8
                } else if x < 0.5 {
                    1u8
                } else {
                    2u8
                };
                packed |= code << (lane * 2);
            }
            payload[g * 8 + q] = packed;
        }
    }
}

fn expand_record_int2(src: &[u8], out: &mut [f32; MLA_C_KV_DIM]) -> Result<()> {
    const LEVELS: [f32; 4] = [-1.0, 0.0, 1.0, 0.0];
    let (scales, payload) = src.split_at(16);
    for (g, &sb) in scales.iter().enumerate() {
        let scale = decode_e4m3fn_scale_checked(sb)?;
        for q in 0..8 {
            let packed = payload[g * 8 + q];
            for lane in 0..4 {
                let code = ((packed >> (lane * 2)) & 0x03) as usize;
                out[g * 32 + q * 4 + lane] = LEVELS[code] * scale;
            }
        }
    }
    Ok(())
}

fn compact_record_int3(vals: &[f32; MLA_C_KV_DIM], dst: &mut [u8]) {
    // Mid-tread symmetric 3-bit quantizer with exact 0.0 level: codes 0..=6 -> {-3, -2, -1, 0, +1, +2, +3}.
    let (scales, payload) = dst.split_at_mut(16);
    for (g, scale_slot) in scales.iter_mut().enumerate() {
        let group = &vals[g * 32..(g + 1) * 32];
        let mut amax = 0.0f32;
        for &v in group {
            if v.is_finite() {
                amax = amax.max(v.abs());
            }
        }
        let sb = if amax > 0.0 {
            f32_to_e4m3fn_scale((amax / 3.0).max(E4M3FN_LUT[1]))
        } else {
            0
        };
        *scale_slot = sb;
        let scale = E4M3FN_LUT[sb as usize];
        for chunk in 0..4 {
            let mut bits = 0u32;
            for lane in 0..8 {
                let raw = group[chunk * 8 + lane];
                let q = if scale > 0.0 && raw.is_finite() {
                    (raw / scale).round_ties_even().clamp(-3.0, 3.0) as i32
                } else {
                    0
                };
                let code = (q + 3) as u32;
                bits |= (code & 0x07) << (lane * 3);
            }
            let base = g * 12 + chunk * 3;
            payload[base] = (bits & 0xFF) as u8;
            payload[base + 1] = ((bits >> 8) & 0xFF) as u8;
            payload[base + 2] = ((bits >> 16) & 0xFF) as u8;
        }
    }
}

fn expand_record_int3(src: &[u8], out: &mut [f32; MLA_C_KV_DIM]) -> Result<()> {
    let (scales, payload) = src.split_at(16);
    for (g, &sb) in scales.iter().enumerate() {
        let scale = decode_e4m3fn_scale_checked(sb)?;
        for chunk in 0..4 {
            let base = g * 12 + chunk * 3;
            let bits = (payload[base] as u32)
                | ((payload[base + 1] as u32) << 8)
                | ((payload[base + 2] as u32) << 16);
            for lane in 0..8 {
                let code = ((bits >> (lane * 3)) & 0x07) as i32;
                let q = if code <= 6 { code - 3 } else { 0 };
                out[g * 32 + chunk * 8 + lane] = (q as f32) * scale;
            }
        }
    }
    Ok(())
}

/// Compact one full `113,920 B` 8-plane live DSV4.1 page into `profile.page_bytes()`.
pub fn compact_dsv41_page(profile: Dsv41ColdPageProfile, live_page: &[u8]) -> Result<Vec<u8>> {
    if live_page.len() != DSV41_LIVE_PAGE_BYTES {
        return Err(Error::Format(format!(
            "live DSV4.1 page len ({}) != {DSV41_LIVE_PAGE_BYTES}",
            live_page.len()
        )));
    }
    let rec_out_bytes = profile.latent_record_bytes();
    let mut out = Vec::with_capacity(profile.page_bytes());
    let mut cursor = 0usize;
    let mut decoded = [0.0f32; MLA_C_KV_DIM];

    for (plane_idx, &plane_len) in DSV41_PLANE_BYTES.iter().enumerate() {
        let slice = &live_page[cursor..cursor + plane_len];
        cursor += plane_len;
        if (plane_idx & 1) == 0 {
            let records = plane_len / DSV41_LIVE_LATENT_RECORD_BYTES;
            let start = out.len();
            out.resize(start + records * rec_out_bytes, 0);
            for r in 0..records {
                let src_rec = &slice
                    [r * DSV41_LIVE_LATENT_RECORD_BYTES..(r + 1) * DSV41_LIVE_LATENT_RECORD_BYTES];
                decode_live_nvfp4_record(src_rec, &mut decoded)?;
                let dst_rec = &mut out[start + r * rec_out_bytes..start + (r + 1) * rec_out_bytes];
                match profile {
                    Dsv41ColdPageProfile::KeepIndexLosslessLatentInt3 => {
                        compact_record_int3(&decoded, dst_rec);
                    }
                    Dsv41ColdPageProfile::KeepIndexLosslessLatentInt2 => {
                        compact_record_int2(&decoded, dst_rec);
                    }
                }
            }
        } else {
            out.extend_from_slice(slice);
        }
    }
    debug_assert_eq!(out.len(), profile.page_bytes());
    Ok(out)
}

/// Expand a compacted cold DSV4.1 page back into a live `113,920 B` 8-plane NVFP4 + indexer page.
pub fn expand_dsv41_page(profile: Dsv41ColdPageProfile, cold_page: &[u8]) -> Result<Vec<u8>> {
    let want = profile.page_bytes();
    if cold_page.len() != want {
        return Err(Error::Format(format!(
            "cold DSV4.1 page len ({}) != {want} for {}",
            cold_page.len(),
            profile.as_str()
        )));
    }
    let rec_in_bytes = profile.latent_record_bytes();
    let mut out = Vec::with_capacity(DSV41_LIVE_PAGE_BYTES);
    let mut cursor = 0usize;
    let mut expanded = [0.0f32; MLA_C_KV_DIM];

    for (plane_idx, &live_len) in DSV41_PLANE_BYTES.iter().enumerate() {
        if (plane_idx & 1) == 0 {
            let records = live_len / DSV41_LIVE_LATENT_RECORD_BYTES;
            let cold_len = records * rec_in_bytes;
            let slice = &cold_page[cursor..cursor + cold_len];
            cursor += cold_len;
            let start = out.len();
            out.resize(start + live_len, 0);
            for r in 0..records {
                let src_rec = &slice[r * rec_in_bytes..(r + 1) * rec_in_bytes];
                match profile {
                    Dsv41ColdPageProfile::KeepIndexLosslessLatentInt3 => {
                        expand_record_int3(src_rec, &mut expanded)?;
                    }
                    Dsv41ColdPageProfile::KeepIndexLosslessLatentInt2 => {
                        expand_record_int2(src_rec, &mut expanded)?;
                    }
                }
                let dst_rec = &mut out[start + r * DSV41_LIVE_LATENT_RECORD_BYTES
                    ..start + (r + 1) * DSV41_LIVE_LATENT_RECORD_BYTES];
                encode_live_nvfp4_record(&expanded, dst_rec)?;
            }
        } else {
            let slice = &cold_page[cursor..cursor + live_len];
            cursor += live_len;
            out.extend_from_slice(slice);
        }
    }
    debug_assert_eq!(out.len(), DSV41_LIVE_PAGE_BYTES);
    Ok(out)
}

/// Round-trip fidelity report for a live `113,920 B` DeepSeek-V4.1-Flash page.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dsv41PageRoundtripQuality {
    pub latent_cosine_similarity: f64,
    pub latent_snr_db: f64,
    pub indexer_bit_exact: bool,
    pub compression_ratio_vs_live_nvfp4: f64,
}

/// Measure round-trip fidelity of compacting and restoring a `113,920 B` DSV4.1 page.
pub fn measure_dsv41_page_quality(
    profile: Dsv41ColdPageProfile,
    live_page: &[u8],
) -> Result<Dsv41PageRoundtripQuality> {
    let cold = compact_dsv41_page(profile, live_page)?;
    let restored = expand_dsv41_page(profile, &cold)?;

    let mut orig_latents = Vec::with_capacity(DSV41_TOTAL_RECORDS_PER_PAGE * MLA_C_KV_DIM);
    let mut recon_latents = Vec::with_capacity(DSV41_TOTAL_RECORDS_PER_PAGE * MLA_C_KV_DIM);
    let mut indexer_bit_exact = true;
    let mut cursor = 0usize;
    let mut buf_a = [0.0f32; MLA_C_KV_DIM];
    let mut buf_b = [0.0f32; MLA_C_KV_DIM];

    for (plane_idx, &plane_len) in DSV41_PLANE_BYTES.iter().enumerate() {
        let a = &live_page[cursor..cursor + plane_len];
        let b = &restored[cursor..cursor + plane_len];
        cursor += plane_len;
        if (plane_idx & 1) == 0 {
            let records = plane_len / DSV41_LIVE_LATENT_RECORD_BYTES;
            for r in 0..records {
                let ra = &a
                    [r * DSV41_LIVE_LATENT_RECORD_BYTES..(r + 1) * DSV41_LIVE_LATENT_RECORD_BYTES];
                let rb = &b
                    [r * DSV41_LIVE_LATENT_RECORD_BYTES..(r + 1) * DSV41_LIVE_LATENT_RECORD_BYTES];
                decode_live_nvfp4_record(ra, &mut buf_a)?;
                decode_live_nvfp4_record(rb, &mut buf_b)?;
                orig_latents.extend_from_slice(&buf_a);
                recon_latents.extend_from_slice(&buf_b);
            }
        } else if a != b {
            indexer_bit_exact = false;
        }
    }

    let (latent_cosine_similarity, latent_snr_db) = cosine_and_snr(&orig_latents, &recon_latents);
    Ok(Dsv41PageRoundtripQuality {
        latent_cosine_similarity,
        latent_snr_db,
        indexer_bit_exact,
        compression_ratio_vs_live_nvfp4: profile.compression_ratio_vs_live_nvfp4(),
    })
}

/// Exact single-box 4× RTX PRO 6000 fleet KV capacity & PCIe transfer projection for DSV4.1-Flash.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dsv41ColdVmmProjection {
    pub profile: Dsv41ColdPageProfile,
    pub cold_page_bytes: u64,
    pub live_page_bytes: u64,
    pub fleet_gddr7_tokens: u64,
    pub fleet_host_vmm_pages: u64,
    pub fleet_host_vmm_tokens: u64,
    pub fleet_total_live_tokens: u64,
    pub pcie_page_transfer_us: f64,
    pub live_pcie_page_transfer_us: f64,
}

/// Project exact DSV4.1-Flash live KV capacity and PCIe page latency across a single-box fleet.
#[must_use]
pub fn project_dsv41_cold_vmm_budget(
    profile: Dsv41ColdPageProfile,
    fleet_host_vmm_bytes: u64,
    fleet_gddr7_pages: u64,
    pcie_bw_gb_s: f64,
) -> Dsv41ColdVmmProjection {
    let cold_page_bytes = profile.page_bytes() as u64;
    let live_page_bytes = DSV41_LIVE_PAGE_BYTES as u64;
    let fleet_host_vmm_pages = fleet_host_vmm_bytes / cold_page_bytes;
    let pt = DSV41_PAGE_TOKENS as u64;
    let fleet_gddr7_tokens = fleet_gddr7_pages.saturating_mul(pt);
    let fleet_host_vmm_tokens = fleet_host_vmm_pages.saturating_mul(pt);
    let bw = pcie_bw_gb_s.max(1e-6);
    let pcie_page_transfer_us = (cold_page_bytes as f64) / (bw * 1_000.0);
    let live_pcie_page_transfer_us = (live_page_bytes as f64) / (bw * 1_000.0);

    Dsv41ColdVmmProjection {
        profile,
        cold_page_bytes,
        live_page_bytes,
        fleet_gddr7_tokens,
        fleet_host_vmm_pages,
        fleet_host_vmm_tokens,
        fleet_total_live_tokens: fleet_gddr7_tokens.saturating_add(fleet_host_vmm_tokens),
        pcie_page_transfer_us,
        live_pcie_page_transfer_us,
    }
}
