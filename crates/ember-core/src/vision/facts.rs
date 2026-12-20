//! Format facts: the Qwen image layout and DeepSeek V4.1's row-major layout.
//!
//! Every item below is a fact of the format, read from the upstream file named
//! beside it at the named commit. The logic that consumes these facts lives in
//! `vision`; this module states what the format itself declares.
//!
//! Sources and licence (one line per fact group):
//! * Qwen image layout — the Qwen processor at NVIDIA/hyperflare-inference
//!   `18b16e17`, Apache License 2.0 (Copyright (c) 2026 NVIDIA CORPORATION &
//!   AFFILIATES and Flare contributors); read 2026-11-27.
//! * DeepSeek V4.1 row-major layout —
//!   `helios/src/frontend/images/deepseek_row_major.rs` and the Qwen/SigLIP
//!   processors at NVIDIA/hyperflare-inference `18b16e17`, Apache License 2.0
//!   (Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES and Flare
//!   contributors); the PyTorch and Pillow terms are under NOTICE "Licence
//!   texts"; read 2026-11-27.
//!
//! Kernel-exact (c) arithmetic, proved against the package on recorded tensors:
//! * `smart_resize`'s round-then-scale — `an_image_inside_the_bounds_keeps_its_size`
//!   (an image inside the bounds keeps its size) and
//!   `a_64x64_image_becomes_256_patches_at_min_pixels` (a 64x64 image becomes
//!   256 patches at `min_pixels`).
//! * the row-major taps — `catmull_rom_matches_the_measured_taps` (Catmull-Rom
//!   against the measured taps),
//!   `recorded_front_end_staging_is_reproduced_byte_for_byte` (the recorded
//!   front-end staging), and
//!   `the_unified_48px_profile_pads_every_image_to_its_budget` (the unified 48px
//!   profile pads every image to its budget).
//! * the row-major staging — `row_major_staging_is_byte_identical_to_the_official_reference`
//!   (byte-identical to the official reference) and
//!   `row_major_downscales_to_the_span_budget` (downscales to the token-span
//!   budget).

use super::*;

pub const PATCH: usize = 16;
pub const MERGE: usize = 2;
pub const POSITION_SIDE: usize = 48;
/// One patch occupies this many floats: 3 channels x 2 copies x 16x16.
pub const PATCH_FLOATS: usize = 3 * 2 * PATCH * PATCH;

/// The target size: preserve aspect, round to a multiple of `PATCH*MERGE`, and
/// stay inside `[min_pixels, max_pixels]`.
///
/// The bounds are bounds, not targets. An image already inside them keeps its size -
/// only the rounding to the patch grid applies - which is what the checkpoint's own
/// processor does (`smart_resize` in the Qwen image processor: round first, then
/// scale only if the *rounded* area falls outside the range). Treating `min_pixels`
/// as a target shrinks a large photo down to the floor: a 520x240 PNG that the
/// reference resizes to 512x256 (512 patches, 128 features, 156 prompt tokens) came
/// out 384x160 here (240 patches, 60 features).
pub fn smart_resize(sw: usize, sh: usize, min_pixels: u64, max_pixels: u64) -> (usize, usize) {
    let unit = (PATCH * MERGE) as f64;
    let (w0, h0) = (sw as f64, sh as f64);
    let mut w = ((w0 / unit).round() * unit).max(unit);
    let mut h = ((h0 / unit).round() * unit).max(unit);
    if w * h > max_pixels as f64 {
        let beta = (w0 * h0 / max_pixels as f64).sqrt();
        w = ((w0 / beta / unit).floor() * unit).max(unit);
        h = ((h0 / beta / unit).floor() * unit).max(unit);
        // `beta` scales the *original* area. When rounding up to the 32-pixel
        // grid pushed that area over `max_pixels` while the original area was
        // inside it, `beta < 1` upscales the thin side instead of shrinking:
        // a 1_000_000x1 image became 4_096_000x32 (8x the cap). Fit the
        // rounded grid to the cap, allowing for a side clamped to `unit`.
        if w * h > max_pixels as f64 {
            let beta = (w * h / max_pixels as f64).sqrt();
            let mut nw = ((w / beta / unit).floor() * unit).max(unit);
            let mut nh = ((h / beta / unit).floor() * unit).max(unit);
            if nw * nh > max_pixels as f64 {
                if nw >= nh {
                    nw = nw.min(((max_pixels as f64 / nh / unit).floor() * unit).max(unit));
                } else {
                    nh = nh.min(((max_pixels as f64 / nw / unit).floor() * unit).max(unit));
                }
            }
            w = nw;
            h = nh;
        }
    } else if w * h < min_pixels as f64 {
        let beta = (min_pixels as f64 / (w0 * h0)).sqrt();
        w = ((w0 * beta / unit).ceil() * unit).max(unit);
        h = ((h0 * beta / unit).ceil() * unit).max(unit);
    }
    (w as usize, h as usize)
}

/// Preprocess an 8-bit RGB image into the staged vision inputs.
pub fn preprocess(
    rgb: &[u8],
    sw: usize,
    sh: usize,
    min_pixels: u64,
    max_pixels: u64,
) -> Result<VisionInputs> {
    let expected = super::bounds::rgb_extent(sw, sh)?;
    if rgb.len() != expected {
        return Err(Error::Container(format!(
            "expected {expected} bytes of RGB, got {}",
            rgb.len()
        )));
    }
    const MAX_STAGING_PIXELS: u64 = 64 * 1024 * 1024;
    if min_pixels == 0 || max_pixels < min_pixels || max_pixels > MAX_STAGING_PIXELS {
        return Err(Error::Container(format!(
            "invalid Qwen image pixel bounds: min_pixels {min_pixels}, max_pixels {max_pixels}"
        )));
    }
    let (dw, dh) = smart_resize(sw, sh, min_pixels, max_pixels);
    // `smart_resize` works in f64 and casts back to usize. A huge declared
    // floor can therefore target a grid whose product overflows usize, or one
    // far past the 64 Mi-pixel staging bound, before any pixel buffer is
    // allocated.
    dw.checked_mul(dh)
        .filter(|pixels| *pixels <= MAX_STAGING_PIXELS as usize)
        .ok_or_else(|| {
            Error::Container(format!(
                "resized image is {dw}x{dh}, outside the 64 Mi-pixel staging bound"
            ))
        })?;

    // The staged values are (p - 127.5) / 127.5 with p quantised to 0..=255:
    // denormalising a captured buffer returns exact integers.
    let pw = dw / PATCH; // patches across
    let ph = dh / PATCH;
    let num_patches = pw * ph;
    // Patch order: 2x2 groups, row-major over the group grid, then
    // (0,0),(0,1),(1,0),(1,1) inside a group, each channel plane staged twice.
    // Fused L2 row ring avoids staging full intermediate f64 planes.
    let pixel_values = resample_and_pack_qwen(rgb, sw, sh, dw, dh);

    let mut position_ids = Vec::with_capacity(num_patches * 2);
    let mut interpolation_indices = Vec::with_capacity(num_patches * 4);
    let mut interpolation_weights = Vec::with_capacity(num_patches * 4);
    // Multiply-then-divide in f32 matches the publisher's weights exactly; a
    // precomputed step differs in the last bit for some positions.
    let span = (pw.max(ph) - 1).max(1) as f32;
    let side = (POSITION_SIDE - 1) as f32;
    for gy in 0..ph / MERGE {
        for gx in 0..pw / MERGE {
            for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let x = gx * MERGE + dx;
                let y = gy * MERGE + dy;
                // Staged as (row, col) — (y, x) — not (x, y): the capture reads
                // 0,0 0,1 1,0 1,1 0,2 0,3 … for the 2x2-group order.
                position_ids.push(y as i64);
                position_ids.push(x as i64);
                let fx = x as f32 * side / span;
                let fy = y as f32 * side / span;
                let (x0, y0) = (fx.floor() as i64, fy.floor() as i64);
                let (ax, ay) = (fx - x0 as f32, fy - y0 as f32);
                for (nx, ny) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let ix = (x0 + nx).min(POSITION_SIDE as i64 - 1);
                    let iy = (y0 + ny).min(POSITION_SIDE as i64 - 1);
                    interpolation_indices.push(iy * POSITION_SIDE as i64 + ix);
                    let wx = if nx == 0 { 1.0 - ax } else { ax };
                    let wy = if ny == 0 { 1.0 - ay } else { ay };
                    interpolation_weights.push(wx * wy);
                }
            }
        }
    }

    Ok(VisionInputs {
        width: dw,
        height: dh,
        num_patches: num_patches as u32,
        positions: ImagePositions::MRoPE,
        image_tokens: num_patches as u32 / (MERGE * MERGE) as u32,
        // Qwen's merge is exact for every smart_resize grid, so the whole span
        // owns published rows.
        published_features: num_patches as u32 / (MERGE * MERGE) as u32,
        cu_seqlens: [0, num_patches as i32],
        pixel_values,
        position_ids,
        interpolation_indices,
        interpolation_weights,
        merge_indices: Vec::new(),
    })
}

/// DeepSeek V4.1's row-major image front end.
///
/// The geometry is the official `deepseek_row_major` profile
/// (`helios/src/frontend/images/deepseek_row_major.rs`): aspect-preserving,
/// lifted to `min_pixels`, rounded **up** to a 14-pixel patch grid, bounded by
/// a prompt-token budget `max_tokens` where one merged row costs
/// `columns + 1` tokens and the span adds the start/end delimiters. The resize
/// is Pillow's antialiased bicubic; when the rounded target does not have the
/// source's exact aspect, the result is `ImageOps.pad` on a 127-gray canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowMajorGeometry {
    pub width: usize,
    pub height: usize,
    pub rows: usize,
    pub columns: usize,
    pub tokens: usize,
    pub patches: usize,
}

/// The three internal input ids a row-major span is built from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowMajorTokens {
    pub start_token: u32,
    pub end_token: u32,
    pub interior_token: u32,
}

const DS_PATCH: usize = 14;
const DS_MERGE: usize = 3;
const DS_CELL: usize = DS_PATCH * DS_MERGE;
/// Floats one row-major patch occupies: 3 channels x 14 x 14, channel-major.
pub const ROW_MAJOR_FLOATS: usize = 3 * DS_PATCH * DS_PATCH;

pub(super) fn row_major_cost(height: usize, width: usize) -> usize {
    (height / DS_PATCH).div_ceil(DS_MERGE) * ((width / DS_PATCH).div_ceil(DS_MERGE) + 1) + 2
}

/// The official row-major target geometry.
pub fn row_major_geometry(
    settings: &crate::contract::DeepseekRowMajorImage,
    width: usize,
    height: usize,
) -> Result<RowMajorGeometry> {
    settings.validate().map_err(Error::Container)?;
    if width == 0 || height == 0 {
        return Err(Error::Container("image dimensions must be non-zero".into()));
    }
    let mut width = settings.max_width_height_ratio.map_or(width, |ratio| {
        let ratio = usize::try_from(ratio).unwrap_or(usize::MAX);
        width.min(height.saturating_mul(ratio))
    });
    let mut height = height;
    if (width as u64).saturating_mul(height as u64) < settings.min_pixels {
        let ratio = (settings.min_pixels as f64 / (width as f64 * height as f64)).sqrt();
        width = (width as f64 * ratio) as usize;
        height = (height as f64 * ratio) as usize;
    }
    let mut h = height.next_multiple_of(DS_PATCH);
    let mut w = width.next_multiple_of(DS_PATCH);
    let max_tokens = settings.max_tokens as usize;
    if row_major_cost(h, w) > max_tokens {
        let ratio = height as f64 / width as f64;
        let max_w = ((max_tokens - 2) as f64 / ratio + 0.25).sqrt() - 0.5;
        let max_h = max_w * ratio;
        if max_w < 1. {
            w = DS_CELL;
            h = (max_tokens - 2) / 2 * DS_CELL;
        } else if max_h < 1. {
            h = DS_CELL;
            w = (max_tokens - 3) * DS_CELL;
        } else {
            let scale = (max_w.floor() * DS_CELL as f64 / width as f64)
                .min(max_h.floor() * DS_CELL as f64 / height as f64);
            h = (height as f64 * scale / DS_PATCH as f64).floor() as usize * DS_PATCH;
            w = (width as f64 * scale / DS_PATCH as f64).floor() as usize * DS_PATCH;
        }
    }
    let rows = (h / DS_PATCH).div_ceil(DS_MERGE);
    let columns = (w / DS_PATCH).div_ceil(DS_MERGE);
    let tokens = rows * columns;
    let patches = tokens * DS_MERGE * DS_MERGE;
    if h == 0 || w == 0 || row_major_cost(h, w) > max_tokens {
        return Err(Error::Container(
            "processed image exceeds the recipe's image token limit".into(),
        ));
    }
    // The official package declares at most 9216 patches (1024 tokens x 9), and
    // the settings validator already bounds the token budget. Keep the buffer
    // arithmetic checked anyway: this computes an allocation.
    if patches == 0 || patches > 9216 {
        return Err(Error::Container(format!(
            "row-major image needs {patches} patches, outside the declared 9216-patch limit"
        )));
    }
    Ok(RowMajorGeometry {
        width: w,
        height: h,
        rows,
        columns,
        tokens,
        patches,
    })
}

/// Preprocess one RGB8 image for DeepSeek V4.1's vision graphs.
///
/// Stages the padded patch matrix (`tokens * 9` patches), row-major
/// position ids, the 3x3 merge indices and `[0, live_patches]` cu_seqlens. The
/// caller chooses the graph bucket from [`VisionInputs::patch_capacity`].
pub fn preprocess_row_major(
    rgb: &[u8],
    sw: usize,
    sh: usize,
    settings: &crate::contract::DeepseekRowMajorImage,
    tokens: RowMajorTokens,
) -> Result<VisionInputs> {
    let pixels = sw
        .checked_mul(sh)
        .filter(|pixels| *pixels <= 64 * 1024 * 1024)
        .ok_or_else(|| Error::Container(format!("image is {sw}x{sh}, outside the input bound")))?;
    let expected = pixels
        .checked_mul(3)
        .ok_or_else(|| Error::Container("image extent overflows".into()))?;
    if sw == 0 || sh == 0 || rgb.len() != expected {
        return Err(Error::Container(format!(
            "image is {sw}x{sh} but {} bytes were given",
            rgb.len()
        )));
    }
    let geometry = row_major_geometry(settings, sw, sh)?;
    // Stretch rather than pad when the width clamp applied or the rounded
    // target keeps the exact source aspect; otherwise the processor contains
    // the image and centres it on its gray canvas.
    let width_clamped = settings.max_width_height_ratio.is_some_and(|ratio| {
        let ratio = usize::try_from(ratio).unwrap_or(usize::MAX);
        sw >= sh.saturating_mul(ratio)
    });
    let stretch = width_clamped || sw * geometry.height == sh * geometry.width;
    let hp = geometry.height / DS_PATCH;
    let wp = geometry.width / DS_PATCH;
    let live_patches = hp * wp;
    let capacity = geometry.patches;
    let (pixel_values, position_ids) = resample_and_pack_row_major(
        rgb,
        sw,
        sh,
        (geometry.width, geometry.height),
        (hp, wp, capacity, stretch),
    );
    let mut merge_indices = vec![-1i32; capacity];
    for merged_row in 0..geometry.rows {
        for merged_column in 0..geometry.columns {
            let base = (merged_row * geometry.columns + merged_column) * 9;
            for dy in 0..DS_MERGE {
                for dx in 0..DS_MERGE {
                    let y = merged_row * DS_MERGE + dy;
                    let x = merged_column * DS_MERGE + dx;
                    merge_indices[base + dy * DS_MERGE + dx] = if y < hp && x < wp {
                        (y * wp + x) as i32
                    } else {
                        -1
                    };
                }
            }
        }
    }
    Ok(VisionInputs {
        width: geometry.width,
        height: geometry.height,
        num_patches: live_patches as u32,
        positions: ImagePositions::RowMajor {
            rows: geometry.rows,
            columns: geometry.columns,
            start_token: tokens.start_token,
            end_token: tokens.end_token,
            interior_token: tokens.interior_token,
        },
        image_tokens: geometry.tokens as u32,
        published_features: geometry.tokens as u32,
        cu_seqlens: [0, live_patches as i32],
        pixel_values,
        position_ids,
        // The DeepSeek layout reads merge indices, not interpolation tables.
        interpolation_indices: Vec::new(),
        interpolation_weights: Vec::new(),
        merge_indices,
    })
}
