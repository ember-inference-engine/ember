//! Portions derived from NVIDIA hyperflare-inference (Apache-2.0), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES and Flare contributors; modified.
//!
//! Image preprocessing: source RGB -> the vision graph's staged inputs.
//!
//! Derived from the package's own contract (`flare inspect --json`, `vision`) and
//! from captured `vision_pixel_values` for probe images.
//!
//! ```text
//! min_pixels 65536 -> a 64x64 image is resized to 256x256 (256 patches of 16x16)
//! patches_per_feature 4 -> 2x2 merge, so 256 patches become 64 image tokens
//! position_side 48 -> the positional table the interpolation indices address
//! ```
//!
//! The buffer layout is not the obvious one. Probes with a single white pixel
//! place patch (x,y) at `((gy*8+gx)*4 + k) * 1536` floats, where the 1536 is
//! `3 channels x 2 copies x 16x16` — **every channel plane is stored twice** —
//! and within a 2x2 group the order is `(0,0),(0,1),(1,0),(1,1)`.

use crate::{Error, Result};

pub const PATCH: usize = 16;
pub const MERGE: usize = 2;
pub const POSITION_SIDE: usize = 48;
/// One patch occupies this many floats: 3 channels x 2 copies x 16x16.
pub const PATCH_FLOATS: usize = 3 * 2 * PATCH * PATCH;

/// Catmull-Rom (a = -0.5). Measured: with this kernel the staged taps of a
/// single white pixel are reproduced to 0.003.
fn catmull_rom(t: f64) -> f64 {
    let x = t.abs();
    if x < 1.0 {
        (1.5 * x - 2.5) * x * x + 1.0
    } else if x < 2.0 {
        ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
    } else {
        0.0
    }
}

/// Resize one plane with separable Catmull-Rom. Out-of-range taps are dropped
/// and the weights renormalised, which is what the publisher does: with
/// edge-replication instead, 7.7% of a captured buffer disagrees; with this,
/// 0.04% does.
fn resize_axis(src: &[f64], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f64> {
    let mut tmp = vec![0.0f64; dw * sh];
    let ratio = sw as f64 / dw as f64;
    for y in 0..sh {
        let row = &src[y * sw..(y + 1) * sw];
        for x in 0..dw {
            let c = (x as f64 + 0.5) * ratio - 0.5;
            let lo = (c - 2.0).floor() as i64 + 1;
            let hi = (c + 2.0).floor() as i64;
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for j in lo..=hi {
                let w = catmull_rom(c - j as f64);
                if w == 0.0 || j < 0 || j as usize >= sw {
                    continue;
                }
                num += row[j as usize] * w;
                den += w;
            }
            // The horizontal pass is quantised to 8 bits before the vertical
            // one: on a smooth gradient every channel matches either way, but on
            // a channel that wraps (high contrast) only this reproduces the
            // publisher's staging exactly.
            let v = if den != 0.0 { num / den } else { 0.0 };
            tmp[y * dw + x] = v.clamp(0.0, 255.0).round();
        }
    }
    let mut out = vec![0.0f64; dw * dh];
    let ratio = sh as f64 / dh as f64;
    for x in 0..dw {
        for y in 0..dh {
            let c = (y as f64 + 0.5) * ratio - 0.5;
            let lo = (c - 2.0).floor() as i64 + 1;
            let hi = (c + 2.0).floor() as i64;
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for j in lo..=hi {
                let w = catmull_rom(c - j as f64);
                if w == 0.0 || j < 0 || j as usize >= sh {
                    continue;
                }
                num += tmp[j as usize * dw + x] * w;
                den += w;
            }
            out[y * dw + x] = if den != 0.0 { num / den } else { 0.0 };
        }
    }
    out
}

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
    } else if w * h < min_pixels as f64 {
        let beta = (min_pixels as f64 / (w0 * h0)).sqrt();
        w = ((w0 * beta / unit).ceil() * unit).max(unit);
        h = ((h0 * beta / unit).ceil() * unit).max(unit);
    }
    (w as usize, h as usize)
}

/// Everything the vision launch stages, in the order and layout it stages it.
#[derive(Debug, Clone)]
pub struct VisionInputs {
    pub width: usize,
    pub height: usize,
    pub num_patches: u32,
    /// How the prompt gives positions to the image's tokens.
    pub positions: ImagePositions,
    /// Image tokens this image contributes to the prompt: patches over the
    /// front end's merge ratio (4 for Qwen's 2x2, 16 for Gemma's 4x4).
    pub image_tokens: u32,
    /// Feature rows the vision graph actually publishes for this image.
    ///
    /// The prompt span and the tower's output do not always agree: Gemma 4's
    /// processor numbers tokens `ceil(patches / pool^2)`, while
    /// `vision_publish_kernel` writes whole pooling windows,
    /// `patches / pool^2`. When a side is not a multiple of `patch * pool`
    /// (e.g. a 512x512 image on a 3x3-pool tower) the span is one token longer
    /// than the published band. That tail row is never written; staging its
    /// ordinal into `vision_token_indices` makes the prefill inject an
    /// unpublished arena row instead of a feature.
    pub published_features: u32,
    pub cu_seqlens: [i32; 2],
    /// `num_patches * 3 * 2 * 16 * 16` floats (R,R,G,G,B,B per patch).
    pub pixel_values: Vec<f32>,
    /// Two int64 per patch: (x, y) in the patch grid.
    pub position_ids: Vec<i64>,
    /// Four int64 per patch: a 2x2 neighbourhood in the 48-wide table.
    pub interpolation_indices: Vec<i64>,
    /// Four f32 per patch, the bilinear weights for those neighbours.
    pub interpolation_weights: Vec<f32>,
    /// One i32 per *padded* patch for the merge layout (DeepSeek V4.1): the
    /// 3x3 raster patch indices of each merged feature, -1 outside the live
    /// grid. Empty for layouts that gather their patches differently.
    pub merge_indices: Vec<i32>,
}

/// How the prompt positions the run of image tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ImagePositions {
    /// mRoPE: `(t, t + y, t + x)` across the merged patch grid, advancing the
    /// cursor by `max(grid_w, grid_h)` (Qwen).
    #[default]
    MRoPE,
    /// One position per token, all three axes equal (Gemma 3, whose image tokens
    /// are ordinary sequence positions).
    Linear,
    /// DeepSeek V4.1's row-major span: `start_token`, then `columns` feature
    /// tokens and one `interior_token` per merged row, then `end_token`. The
    /// span is `1 + rows * (columns + 1) + 1` tokens and owns
    /// `rows * columns` feature rows. Positions themselves are unused
    /// (`position_dimensions = 0` for this frontend).
    RowMajor {
        rows: usize,
        columns: usize,
        start_token: u32,
        end_token: u32,
        interior_token: u32,
    },
}

impl VisionInputs {
    pub fn bytes(&self) -> usize {
        self.pixel_values.len() * 4
            + self.position_ids.len() * 8
            + self.interpolation_indices.len() * 8
            + self.interpolation_weights.len() * 4
            + self.merge_indices.len() * 4
    }

    /// Patch rows the vision graph must be sized for. A row-major image pads
    /// its patch matrix to `tokens * 9`, so bucket selection must use that
    /// padded extent, not the live `h * w` patches the tensorizer feeds.
    #[must_use]
    pub fn patch_capacity(&self) -> u32 {
        match self.positions {
            ImagePositions::RowMajor { .. } => {
                u32::try_from(self.pixel_values.len() / ROW_MAJOR_FLOATS).unwrap_or(0)
            }
            _ => self.num_patches,
        }
    }

    /// Prompt tokens one image encloses. For a row-major span this includes
    /// the start/end delimiters and one interior token per merged row; every
    /// other layout's span is its feature run.
    #[must_use]
    pub fn span_tokens(&self) -> u32 {
        match self.positions {
            ImagePositions::RowMajor { rows, columns, .. } => {
                u32::try_from(1 + rows * (columns + 1) + 1).unwrap_or(u32::MAX)
            }
            _ => self.image_tokens,
        }
    }

    /// The row-major grid and delimiter ids, when this image uses that layout.
    #[must_use]
    pub fn row_major(&self) -> Option<(usize, usize, u32, u32, u32)> {
        match self.positions {
            ImagePositions::RowMajor {
                rows,
                columns,
                start_token,
                end_token,
                interior_token,
            } => Some((rows, columns, start_token, end_token, interior_token)),
            _ => None,
        }
    }
}

/// Preprocess an 8-bit RGB image into the staged vision inputs.
pub fn preprocess(
    rgb: &[u8],
    sw: usize,
    sh: usize,
    min_pixels: u64,
    max_pixels: u64,
) -> Result<VisionInputs> {
    if rgb.len() != sw * sh * 3 {
        return Err(Error::Container(format!(
            "expected {} bytes of RGB, got {}",
            sw * sh * 3,
            rgb.len()
        )));
    }
    let (dw, dh) = smart_resize(sw, sh, min_pixels, max_pixels);

    // Plane-major float source, then resample each channel.
    let mut planes = vec![vec![0.0f64; sw * sh]; 3];
    for y in 0..sh {
        for x in 0..sw {
            for c in 0..3 {
                planes[c][y * sw + x] = rgb[(y * sw + x) * 3 + c] as f64;
            }
        }
    }
    let resized: Vec<Vec<f64>> = planes
        .iter()
        .map(|p| resize_axis(p, sw, sh, dw, dh))
        .collect();

    // The staged values are (p - 127.5) / 127.5 with p quantised to 0..=255:
    // denormalising a captured buffer returns exact integers.
    // f64 throughout: in f32 a value of exactly 4.5 can land on 4.4999 and
    // round the wrong way, which showed up as a +/-1 difference on 8% of a
    // gradient image. The publisher rounds half away from zero, like f64::round.
    let norm = |v: f64| {
        let c = v.clamp(0.0, 255.0).round();
        ((c - 127.5) / 127.5) as f32
    };

    let pw = dw / PATCH; // patches across
    let ph = dh / PATCH;
    let num_patches = pw * ph;
    let mut pixel_values = Vec::with_capacity(num_patches * PATCH_FLOATS);

    // Patch order: 2x2 groups, row-major over the group grid, then
    // (0,0),(0,1),(1,0),(1,1) inside a group.
    for gy in 0..ph / MERGE {
        for gx in 0..pw / MERGE {
            for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let px0 = (gx * MERGE + dx) * PATCH;
                let py0 = (gy * MERGE + dy) * PATCH;
                for channel in resized.iter().take(3) {
                    let mut plane = Vec::with_capacity(PATCH * PATCH);
                    for r in 0..PATCH {
                        for cc in 0..PATCH {
                            plane.push(norm(channel[(py0 + r) * dw + px0 + cc]));
                        }
                    }
                    // Every channel plane is staged twice.
                    pixel_values.extend_from_slice(&plane);
                    pixel_values.extend_from_slice(&plane);
                }
            }
        }
    }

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

fn row_major_cost(height: usize, width: usize) -> usize {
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

/// One Pillow resize axis: tap start and fixed-point weights per output pixel.
struct PillowAxis {
    taps: Vec<(usize, Vec<i32>)>,
    precision: u32,
}

fn cubic(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        ((1.5 * x - 2.5) * x) * x + 1.0
    } else if x < 2.0 {
        ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
    } else {
        0.0
    }
}

/// Pillow's antialiased bicubic coefficient generation, fixed-point at
/// precision 22 (`helios/src/frontend/images/resize.rs:axis`).
fn pillow_axis(input: usize, output: usize) -> PillowAxis {
    let scale = input as f64 / output as f64;
    let support = 2.0 * scale.max(1.0);
    let inverse_scale = if scale >= 1.0 { 1.0 / scale } else { 1.0 };
    let max_taps = support.ceil() as usize * 2 + 1;
    let floating: Vec<(usize, Vec<f64>)> = (0..output)
        .map(|i| {
            let center = scale * (i as f64 + 0.5);
            let start = ((center - support + 0.5) as i64).max(0) as usize;
            let end = ((center + support + 0.5) as usize).min(input);
            let count = (end.saturating_sub(start)).min(max_taps);
            let mut weights: Vec<_> = (0..count)
                .map(|j| {
                    let x = (j as f64 + start as f64 - center + 0.5) * inverse_scale;
                    cubic(x)
                })
                .collect();
            let sum: f64 = weights.iter().sum();
            if sum != 0.0 {
                for weight in &mut weights {
                    *weight /= sum;
                }
            }
            (start, weights)
        })
        .collect();
    // Pillow's coefficient precision is fixed at 22 for this resize mode; the
    // reference's adaptive loop ends there too.
    let precision = 22u32;
    let multiplier = f64::from(1u32 << precision);
    let taps = floating
        .into_iter()
        .map(|(start, weights)| {
            (
                start,
                weights
                    .into_iter()
                    .map(|weight| {
                        let scaled = weight * multiplier;
                        if scaled < 0.0 {
                            (scaled - 0.5) as i32
                        } else {
                            (scaled + 0.5) as i32
                        }
                    })
                    .collect(),
            )
        })
        .collect();
    PillowAxis { taps, precision }
}

fn pillow_resample(source: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let horizontal = if dw == sw {
        None
    } else {
        let axis = pillow_axis(sw, dw);
        let mut pixels = vec![0u8; sh * dw * 3];
        for y in 0..sh {
            for (x, (start, weights)) in axis.taps.iter().enumerate() {
                for channel in 0..3 {
                    let mut value = 1i64 << (axis.precision - 1);
                    for (tap, weight) in weights.iter().enumerate() {
                        value += i64::from(source[(y * sw + start + tap) * 3 + channel])
                            * i64::from(*weight);
                    }
                    pixels[(y * dw + x) * 3 + channel] =
                        (value >> axis.precision).clamp(0, 255) as u8;
                }
            }
        }
        Some(pixels)
    };
    let source = horizontal.as_deref().unwrap_or(source);
    if dh == sh {
        return source.to_vec();
    }
    let axis = pillow_axis(sh, dh);
    let mut pixels = vec![0u8; dh * dw * 3];
    for (y, (start, weights)) in axis.taps.iter().enumerate() {
        for x in 0..dw * 3 {
            let mut value = 1i64 << (axis.precision - 1);
            for (tap, weight) in weights.iter().enumerate() {
                value += i64::from(source[(start + tap) * dw * 3 + x]) * i64::from(*weight);
            }
            pixels[y * dw * 3 + x] = (value >> axis.precision).clamp(0, 255) as u8;
        }
    }
    pixels
}

/// Pillow's `resize(..., BICUBIC)` with its one vertical-first shrink case.
fn pillow_resize(source: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    if sh > dh && sh > sw * 100 {
        let vertical = pillow_resample(source, sw, sh, sw, dh);
        return pillow_resample(&vertical, sw, dh, dw, dh);
    }
    pillow_resample(source, sw, sh, dw, dh)
}

/// `ImageOps.pad`: contain-resize, then centre on a 127-gray canvas.
fn pillow_pad(source: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let source_ratio = sw as f64 / sh as f64;
    let target_ratio = dw as f64 / dh as f64;
    let (width, height) = if source_ratio > target_ratio {
        (dw, (dw as f64 / source_ratio).round_ties_even() as usize)
    } else {
        ((dh as f64 * source_ratio).round_ties_even() as usize, dh)
    };
    let resized = pillow_resize(source, sw, sh, width.max(1), height.max(1));
    let mut pixels = vec![127u8; dw * dh * 3];
    let x = ((dw - width) as f64 / 2.0).round_ties_even() as usize;
    let y = ((dh - height) as f64 / 2.0).round_ties_even() as usize;
    for row in 0..height.min(dh) {
        let start = ((y + row) * dw + x) * 3;
        let end = start + width.min(dw - x) * 3;
        if end > pixels.len() {
            break;
        }
        let src = &resized[row * width * 3..(row + 1) * width * 3];
        pixels[start..end].copy_from_slice(&src[..end - start]);
    }
    pixels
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
    // `deepseek_row_major.rs:resized_rgb`: the reference stretches rather than
    // pads when the width clamp applied or the rounded target keeps the exact
    // source aspect.
    let width_clamped = settings.max_width_height_ratio.is_some_and(|ratio| {
        let ratio = usize::try_from(ratio).unwrap_or(usize::MAX);
        sw >= sh.saturating_mul(ratio)
    });
    let resized = if width_clamped || sw * geometry.height == sh * geometry.width {
        pillow_resize(rgb, sw, sh, geometry.width, geometry.height)
    } else {
        pillow_pad(rgb, sw, sh, geometry.width, geometry.height)
    };
    let hp = geometry.height / DS_PATCH;
    let wp = geometry.width / DS_PATCH;
    let live_patches = hp * wp;
    let capacity = geometry.patches;
    let mut pixel_values = vec![0.0f32; capacity * ROW_MAJOR_FLOATS];
    let mut position_ids = vec![0i64; capacity * 2];
    for row in 0..hp {
        for column in 0..wp {
            let patch = row * wp + column;
            position_ids[patch * 2] = row as i64;
            position_ids[patch * 2 + 1] = column as i64;
            for channel in 0..3 {
                for y in 0..DS_PATCH {
                    for x in 0..DS_PATCH {
                        let byte = resized[((row * DS_PATCH + y) * geometry.width
                            + column * DS_PATCH
                            + x)
                            * 3
                            + channel];
                        pixel_values[patch * ROW_MAJOR_FLOATS
                            + channel * DS_PATCH * DS_PATCH
                            + y * DS_PATCH
                            + x] = (f32::from(byte) / 255. - 0.5) / 0.5;
                    }
                }
            }
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::Digest as _;

    /// The measured taps of a single white pixel: (0.964, 0.727, 0.386, 0.0895).
    #[test]
    fn catmull_rom_matches_the_measured_taps() {
        let taps: Vec<f64> = [0.125f64, 0.375, 0.625, 0.875]
            .iter()
            .map(|d| catmull_rom(*d) / catmull_rom(0.125))
            .collect();
        let want = [1.0f64, 0.755, 0.401, 0.093];
        for (i, w) in want.iter().enumerate() {
            assert!((taps[i] - w).abs() < 0.004, "tap {i}: {} vs {}", taps[i], w);
        }
    }

    #[test]
    fn an_image_inside_the_bounds_keeps_its_size() {
        // The reference package's own processor resizes the 520x240 PNG to 512x256:
        // grid_thw 1x16x32, 512 patches, 128 features, 156 prompt tokens.
        assert_eq!(
            super::smart_resize(520, 240, 65_536, 16_777_216),
            (512, 256)
        );
        // And a small image is still lifted to the floor rather than left alone.
        assert_eq!(super::smart_resize(64, 64, 65_536, 16_777_216), (256, 256));
    }

    #[test]
    fn a_64x64_image_becomes_256_patches_at_min_pixels() {
        assert_eq!(smart_resize(64, 64, 65536, 16777216), (256, 256));
        let img = vec![0u8; 64 * 64 * 3];
        let v = preprocess(&img, 64, 64, 65536, 16777216).unwrap();
        assert_eq!((v.width, v.height), (256, 256));
        assert_eq!(v.num_patches, 256);
        assert_eq!(v.cu_seqlens, [0, 256]);
        assert_eq!(v.pixel_values.len(), 256 * PATCH_FLOATS);
        assert_eq!(v.position_ids.len(), 512);
        // (row, col) pairs for the group order: (0,0), (1,0) as (y,x).
        assert_eq!(&v.position_ids[..8], &[0, 0, 0, 1, 1, 0, 1, 1]);
        assert_eq!(v.interpolation_indices.len(), 1024);
        assert_eq!(v.interpolation_weights.len(), 1024);
    }

    /// A white pixel at patch-grid (8,8) — source (32,32) of a 64x64 image.
    #[test]
    fn an_interior_white_pixel_lands_in_patch_144() {
        let mut img = vec![0u8; 64 * 64 * 3];
        let i = (32 * 64 + 32) * 3;
        img[i] = 255;
        img[i + 1] = 255;
        img[i + 2] = 255;
        let v = preprocess(&img, 64, 64, 65536, 16777216).unwrap();
        let base = 144 * PATCH_FLOATS;
        // Its footprint is a 4x4 core at local rows 1..3, cols 1..3 of plane 0.
        let at = |r: usize, c: usize| v.pixel_values[base + r * PATCH + c];
        // Measured on the publisher's staging for this exact probe:
        // centre 0.8588, corner 0.059, edge 0.404.
        assert!((at(1, 1) - 0.8588).abs() < 0.01, "centre {}", at(1, 1));
        assert!((at(0, 0) - 0.0588).abs() < 0.01, "corner {}", at(0, 0));
        assert!((at(0, 1) - 0.4039).abs() < 0.01, "edge {}", at(0, 1));
        // The plane is stored twice.
        for r in 0..PATCH {
            for c in 0..PATCH {
                assert_eq!(
                    v.pixel_values[base + r * PATCH + c],
                    v.pixel_values[base + PATCH * PATCH + r * PATCH + c]
                );
            }
        }
    }

    /// Gemma 4's processor: a 768x768 image keeps its size (the soft-token
    /// budget is 280, so the resize target is 2520 patches and 768x768 is
    /// inside it), pools 3x3 into 256 image tokens, and pads the staged patch
    /// matrix to the graph bucket with zero pixels and (-1,-1) positions. The
    /// E2B's `vision4104` graph reads 4104 * 768 floats, not 2304 * 768.
    #[test]
    fn gemma4_patches_are_hwc_and_padded_to_the_graph_bucket() {
        let g = Gemma4::default();
        let mut img = vec![0u8; 768 * 768 * 3];
        for i in (0..img.len()).step_by(3) {
            img[i] = 220;
            img[i + 1] = 20;
            img[i + 2] = 20;
        }
        let v = preprocess_gemma4(&img, 768, 768, g, 4104).unwrap();
        assert_eq!((v.width, v.height), (768, 768));
        assert_eq!(v.num_patches, 2304);
        assert_eq!(v.image_tokens, 256);
        // A whole pool grid: every span token owns a published row.
        assert_eq!(v.published_features, 256);
        assert_eq!(v.cu_seqlens, [0, 2304]);
        assert_eq!(v.pixel_values.len(), 4104 * 768);
        assert_eq!(v.position_ids.len(), 4104 * 2);
        // First patch, first pixel: HWC, rescaled to [0,1], not Qwen's [-1,1].
        assert!((v.pixel_values[0] - 220.0 / 255.0).abs() < 1e-6);
        assert!((v.pixel_values[1] - 20.0 / 255.0).abs() < 1e-6);
        assert!((v.pixel_values[2] - 20.0 / 255.0).abs() < 1e-6);
        assert_eq!(&v.position_ids[..4], &[0, 0, 1, 0]);
        // Padding starts one past the live patch matrix.
        assert_eq!(v.position_ids[2304 * 2], -1);
        assert_eq!(v.position_ids[4104 * 2 - 1], -1);
        assert!(v.pixel_values[2304 * 768..].iter().all(|x| *x == 0.0));
    }

    /// The soft-token budget is a cap: an image below it keeps its own
    /// resolution, so the patch count (and therefore the graph bucket) follows
    /// the input instead of collapsing every image onto the largest graph.
    #[test]
    fn gemma4_keeps_a_small_image_within_the_budget() {
        let img = vec![255u8; 96 * 96 * 3];
        let v = preprocess_gemma4(&img, 96, 96, Gemma4::default(), 261).unwrap();
        assert_eq!((v.width, v.height), (96, 96));
        assert_eq!(v.num_patches, 36);
        assert_eq!(v.image_tokens, 4);
        assert_eq!(v.pixel_values.len(), 261 * 768);
        assert!(v.pixel_values[..36 * 768]
            .iter()
            .all(|x| (*x - 1.0).abs() < 1e-6));
        assert!(v.pixel_values[36 * 768..].iter().all(|x| *x == 0.0));
    }

    /// A 256x256 image is 256 patches, which is not a multiple of the 3x3 pool
    /// window. `image_tokens` must round the partial final window up (29), not
    /// truncate it to 28, but the tower publishes only the 28 whole windows;
    /// `published_features` is what the layout uses to leave the unwritten tail
    /// token uninjected.
    #[test]
    fn gemma4_image_tokens_round_up_a_partial_pool_window() {
        let img = vec![0u8; 256 * 256 * 3];
        let v = preprocess_gemma4(&img, 256, 256, Gemma4::default(), 261).unwrap();
        assert_eq!(v.num_patches, 256);
        assert_eq!(v.image_tokens, 29, "ceil(256 / 9)");
        assert_eq!(v.published_features, 28, "floor(256 / 9)");
    }

    /// The failing two-image row's first image: 512x512 is a 32x32 patch grid.
    /// The span is ceil(1024/9) = 114 tokens but the pooler publishes
    /// floor(1024/9) = 113 whole windows, so the last token has no feature row.
    #[test]
    fn gemma4_reports_the_rows_the_pooler_publishes() {
        let g = Gemma4::default();
        for (side, patches, tokens, published) in [
            (256, 256, 29, 28),
            (384, 576, 64, 64),
            (512, 1024, 114, 113),
            (768, 2304, 256, 256),
        ] {
            let v = preprocess_gemma4(&vec![0u8; side * side * 3], side, side, g, 4104).unwrap();
            assert_eq!(
                (
                    v.num_patches as usize,
                    v.image_tokens as usize,
                    v.published_features as usize
                ),
                (patches, tokens, published),
                "{side}px"
            );
        }
    }

    /// The unified 12B embeds one token per 48 px merged patch and its
    /// reference processor pads every image to the 280-token budget; the
    /// model's image span is therefore always 280 long. Publishing only the
    /// live patches (100 for a 512 image) made two-image ordering wrong: the
    /// first image's span answered with the second image's colours.
    #[test]
    fn the_unified_48px_profile_pads_every_image_to_its_budget() {
        let g = Gemma4 {
            patch: 48,
            pool: 1,
            max_soft_tokens: 280,
        };
        let rgb = vec![128u8; 512 * 512 * 3];
        let v = preprocess_gemma4(&rgb, 512, 512, g, 128).unwrap();
        assert_eq!(v.num_patches, 280, "the graph reads the whole budget");
        assert_eq!(v.image_tokens, 280);
        assert_eq!(v.published_features, 280);
        assert_eq!(v.pixel_values.len(), 280 * 48 * 48 * 3);
        assert_eq!(v.position_ids.len(), 280 * 2);
        // 100 live patches on a 10x10 grid, then (-1,-1) padding.
        assert_eq!(&v.position_ids[..4], &[0, 0, 1, 0]);
        assert_eq!(v.position_ids[198], 9);
        assert_eq!(v.position_ids[199], 9);
        assert_eq!(&v.position_ids[200..204], &[-1, -1, -1, -1]);
        assert_eq!(v.cu_seqlens, [0, 280]);

        // A 768 image has 256 live patches and still pads to 280.
        let v = preprocess_gemma4(&vec![128u8; 768 * 768 * 3], 768, 768, g, 256).unwrap();
        assert_eq!(v.num_patches, 280);
        assert_eq!(v.position_ids[510], 15);
        assert_eq!(v.position_ids[511], 15);
        assert_eq!(
            &v.position_ids[512..516],
            &[-1, -1, -1, -1],
            "patch 256 is padding"
        );

        // The E2B tower's live-span behaviour is unchanged.
        let e2b = Gemma4::default();
        let v = preprocess_gemma4(&vec![128u8; 240 * 240 * 3], 240, 240, e2b, 261).unwrap();
        assert_eq!(v.num_patches, 225);
        assert_eq!(v.image_tokens, 25);
        assert_eq!(v.published_features, 25);
        assert_eq!(v.cu_seqlens, [0, 225]);
    }

    /// The processor sizes the same fixture differently by input resolution:
    /// the bucket names then follow the patch count, not one normalised side.
    #[test]
    fn gemma4_target_size_is_a_cap_not_a_target() {
        let g = Gemma4::default();
        assert_eq!(g.target_size(384, 384), (384, 384));
        assert_eq!(g.target_size(512, 512), (512, 512));
        assert_eq!(g.target_size(768, 768), (768, 768));
        assert_eq!(g.target_size(1024, 1024), (800, 800));
        assert_eq!(g.patches(384, 384), 576);
        assert_eq!(g.patches(512, 512), 1024);
        assert_eq!(g.patches(768, 768), 2304);
        assert_eq!(g.patches(256, 256), 256);
    }

    const DSV41: crate::contract::DeepseekRowMajorImage = crate::contract::DeepseekRowMajorImage {
        min_pixels: 295_936,
        max_tokens: 1024,
        max_width_height_ratio: None,
    };
    const DSV41_SPAN: RowMajorTokens = RowMajorTokens {
        start_token: 129_280,
        end_token: 129_283,
        interior_token: 129_282,
    };

    fn rgb(width: usize, height: usize, pixel: impl Fn(usize, usize) -> [u8; 3]) -> Vec<u8> {
        let mut out = Vec::with_capacity(width * height * 3);
        for y in 0..height {
            for x in 0..width {
                out.extend_from_slice(&pixel(x, y));
            }
        }
        out
    }

    fn digest<T: Copy>(values: &[T], bytes: impl Fn(T, &mut sha2::Sha256)) -> String {
        use sha2::Digest as _;
        let mut hasher = sha2::Sha256::new();
        for value in values {
            bytes(*value, &mut hasher);
        }
        hex::encode(hasher.finalize())
    }

    fn sha_f32(values: &[f32]) -> String {
        digest(values, |value, hasher| hasher.update(value.to_le_bytes()))
    }

    fn sha_i64(values: &[i64]) -> String {
        digest(values, |value, hasher| hasher.update(value.to_le_bytes()))
    }

    fn sha_i32(values: &[i32]) -> String {
        digest(values, |value, hasher| hasher.update(value.to_le_bytes()))
    }

    /// One fixture of the official `deepseek_row_major` preprocessing: the RGB
    /// source, its optional width clamp, the target geometry and the three
    /// staged-buffer digests.
    struct ReferenceFixture {
        name: &'static str,
        width: usize,
        height: usize,
        pixels: Vec<u8>,
        ratio: Option<u64>,
        target_width: usize,
        target_height: usize,
        features: usize,
        pixel_sha: &'static str,
        position_sha: &'static str,
        merge_sha: &'static str,
    }

    /// The reference harness at `/cache/scratch/work/refh2` ran the official
    /// `deepseek_row_major` geometry and packer on these RGB fixtures. The
    /// (width, height, tokens, patches) tuple and the three staged-buffer
    /// digests pin every rule that can differ without a GPU: the min-pixel
    /// lift, 14-pixel round-up, token-budget downscale, Pillow bicubic/pad, the
    /// width-ratio stretch, channel-major 588-float packing, zero padding to
    /// tokens x 9, position ids and the 3x3 merge indices.
    #[test]
    fn row_major_staging_is_byte_identical_to_the_official_reference() {
        let fixtures = [
            ReferenceFixture {
                name: "solid64",
                width: 64,
                height: 64,
                pixels: rgb(64, 64, |_, _| [10, 20, 30]),
                ratio: None,
                target_width: 546,
                target_height: 546,
                features: 169,
                pixel_sha: "64748f26f36e9bca60389fe2123a1c18e7822617179d123ad182eca87d937923",
                position_sha: "6588b33b9f51b1d53d4485f33b67ec918eeb0ffdf142521fef6741bed9d17d86",
                merge_sha: "b0b58598669cd9dd92b76b16051cee8c97b60f281b4db8a0be01e0bce0475b0c",
            },
            ReferenceFixture {
                name: "checker100x64",
                width: 100,
                height: 64,
                pixels: rgb(100, 64, |x, y| {
                    if x < 3 || y < 3 || x >= 97 || y >= 61 {
                        [128, 128, 128]
                    } else if ((x / 7) + (y / 7)) % 2 == 0 {
                        [255, 0, 0]
                    } else {
                        [0, 0, 255]
                    }
                }),
                ratio: None,
                target_width: 686,
                target_height: 448,
                features: 187,
                pixel_sha: "d23dc2d093a21d3bb59e717f56edcbf5d0a738c0e0899393edd4b034a07c1136",
                position_sha: "315b2a0bfe417c5dd38d66c6cf5616588a0b0b36c9ac61526624bc4dc8ad006c",
                merge_sha: "eb73a56d4fb90618fee59787e3fbcb4b4b9bd2186dad3b49f056df936b24f130",
            },
            ReferenceFixture {
                name: "gradient300x200",
                width: 300,
                height: 200,
                pixels: rgb(300, 200, |x, y| {
                    [
                        (x % 256) as u8,
                        (y % 256) as u8,
                        ((x * 3 + y * 5) % 256) as u8,
                    ]
                }),
                ratio: None,
                target_width: 672,
                target_height: 448,
                features: 176,
                pixel_sha: "677bb07f88f3c5c28516ccc359a8edaf6f77dd22ae15ef4ac029265f172edaa9",
                position_sha: "72152041adc75424a533a74529e223661bfc2a34093a320c5b9209c3b5ef0134",
                merge_sha: "645d88868a33cb892b1e38e6beca38dae4bd36f07251bcc0e60c48bc3b01edd5",
            },
            ReferenceFixture {
                name: "red1x1",
                width: 1,
                height: 1,
                pixels: vec![255, 0, 0],
                ratio: None,
                target_width: 546,
                target_height: 546,
                features: 169,
                pixel_sha: "6a79ca9e8fd864fa70f40d111b5b07578566af70f05bea9f53781836200500b4",
                position_sha: "6588b33b9f51b1d53d4485f33b67ec918eeb0ffdf142521fef6741bed9d17d86",
                merge_sha: "b0b58598669cd9dd92b76b16051cee8c97b60f281b4db8a0be01e0bce0475b0c",
            },
            ReferenceFixture {
                name: "wide1000x300",
                width: 1000,
                height: 300,
                pixels: rgb(1000, 300, |x, y| {
                    if (100..110).contains(&y) {
                        [255, 0, 0]
                    } else if (x / 37) % 2 == 0 {
                        [0, 255, 0]
                    } else {
                        [40, 40, 40]
                    }
                }),
                ratio: None,
                target_width: 1008,
                target_height: 308,
                features: 192,
                pixel_sha: "cc711e923dd42bf7e8a5d7c1495c04909d8bc5c55d63102ddf486d470baaa553",
                position_sha: "a24e3bf83a9f61cd5022a1f1750990d3c25185731f60d866e329ab5f01cae9f2",
                merge_sha: "6f8f8c98020f857677ea54faeac2ed55970c820ad9e006e56ef1345c1208e001",
            },
            ReferenceFixture {
                name: "wide1000x100-ratio2",
                width: 1000,
                height: 100,
                pixels: rgb(1000, 100, |x, y| {
                    [
                        (x % 256) as u8,
                        (y % 256) as u8,
                        ((x * 3 + y * 5) % 256) as u8,
                    ]
                }),
                ratio: Some(2),
                target_width: 770,
                target_height: 392,
                features: 190,
                pixel_sha: "5bb5999b9a3782b16347e3d274db8c8e8307f79469a907b6af91040d390a55b0",
                position_sha: "417f592ecc4bd564b901ad7734c1937bcc636876e196c3a4424faa8416537236",
                merge_sha: "71f3f7300ce69a1bd92a1a3d27103d9f5c7dc7c85cdc6892a2e25ce1ad6d7472",
            },
        ];
        for fixture in fixtures {
            let ReferenceFixture {
                name,
                width,
                height,
                pixels,
                ratio,
                target_width,
                target_height,
                features,
                pixel_sha,
                position_sha,
                merge_sha,
            } = fixture;
            let settings = crate::contract::DeepseekRowMajorImage {
                max_width_height_ratio: ratio,
                ..DSV41
            };
            let image = preprocess_row_major(&pixels, width, height, &settings, DSV41_SPAN)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(
                (
                    image.width,
                    image.height,
                    image.image_tokens as usize,
                    image.patch_capacity() as usize
                ),
                (target_width, target_height, features, features * 9),
                "{name}: geometry"
            );
            assert_eq!(
                image.num_patches as usize,
                (target_height / 14) * (target_width / 14),
                "{name}: live patches"
            );
            assert_eq!(image.cu_seqlens, [0, image.num_patches as i32], "{name}");
            assert_eq!(image.pixel_values.len(), features * 9 * 588, "{name}");
            assert_eq!(image.position_ids.len(), features * 9 * 2, "{name}");
            assert_eq!(image.merge_indices.len(), features * 9, "{name}");
            assert_eq!(
                sha_f32(&image.pixel_values),
                pixel_sha,
                "{name}: pixel_values"
            );
            assert_eq!(
                sha_i64(&image.position_ids),
                position_sha,
                "{name}: position_ids"
            );
            assert_eq!(
                sha_i32(&image.merge_indices),
                merge_sha,
                "{name}: merge_indices"
            );
            assert_eq!(
                image.span_tokens() as usize,
                1 + (target_height / 14).div_ceil(3) * ((target_width / 14).div_ceil(3) + 1) + 1,
                "{name}: span tokens"
            );
            assert!(
                (image.image_tokens as usize) <= 1024,
                "{name}: token budget"
            );
        }
    }

    /// The budget is a cap on the *span*, not on features alone: a 1920x1080
    /// image must downscale until `rows * (cols + 1) + 2 <= 1024`.
    #[test]
    fn row_major_downscales_to_the_span_budget() {
        let g = row_major_geometry(&DSV41, 1920, 1080).unwrap();
        assert_eq!((g.width, g.height), (1708, 966));
        assert_eq!((g.rows, g.columns, g.tokens), (23, 41, 943));
        assert_eq!(g.patches, 8487);
        assert!(g.rows * (g.columns + 1) + 2 <= 1024);
    }

    /// A profile the reference refuses must not become a different resize.
    #[test]
    fn row_major_invalid_settings_are_refused() {
        for settings in [
            crate::contract::DeepseekRowMajorImage {
                min_pixels: 0,
                max_tokens: 1024,
                max_width_height_ratio: None,
            },
            crate::contract::DeepseekRowMajorImage {
                min_pixels: 295_936,
                max_tokens: 3,
                max_width_height_ratio: None,
            },
            crate::contract::DeepseekRowMajorImage {
                min_pixels: 295_936,
                max_tokens: 1024,
                max_width_height_ratio: Some(0),
            },
        ] {
            assert!(row_major_geometry(&settings, 64, 64).is_err());
        }
    }
}

/// A square SigLIP front end, as Gemma 3 declares it: a fixed side, a 14x14
/// patch, and `patches_per_feature` patches pooled into one image token.
#[derive(Debug, Clone, Copy)]
pub struct Siglip {
    pub side: usize,
    pub patch: usize,
    pub patches_per_feature: usize,
    /// Mean and standard deviation of the normalisation (`0.5, 0.5` for Gemma).
    pub mean: f64,
    pub std: f64,
}

impl Default for Siglip {
    fn default() -> Self {
        Siglip {
            side: 896,
            patch: 14,
            patches_per_feature: 16,
            mean: 0.5,
            std: 0.5,
        }
    }
}

/// Gemma 4's image processor, as the package declares it in `f2.f9`: a 16x16
/// patch, a `pool x pool` mean pool per image token, and a cap of soft tokens
/// per image. The processor resizes aspect-preserving in patch units to that
/// cap: an image already inside the budget keeps its resolution, and only an
/// oversized image downscales (not to a pixel floor). It pools over the
/// flattened patch stream, so image tokens are `ceil(patches / pool^2)`, then
/// pads the patch matrix to the graph's bucket with zero pixels and `(-1,-1)`
/// positions; `preprocess_gemma4` takes that bucket as `capacity` so the tower's
/// dense patch kernels never read staging nobody wrote.
#[derive(Debug, Clone, Copy)]
pub struct Gemma4 {
    pub patch: usize,
    pub pool: usize,
    pub max_soft_tokens: usize,
}

impl Default for Gemma4 {
    fn default() -> Self {
        Self {
            patch: 16,
            pool: 3,
            max_soft_tokens: 280,
        }
    }
}

impl Gemma4 {
    /// Build the processor from format 6's `PatchMergeImageSettings` (patch
    /// side and largest patch count) plus the plan's `patches_per_feature`,
    /// which is pool^2 — v6 field 2 is the patch area, not a pool. The
    /// soft-token budget is the largest bucket divided by pool^2.
    #[must_use]
    pub fn from_patch_merge(
        patch: u64,
        max_patches: u64,
        patches_per_feature: u64,
    ) -> Option<Self> {
        let per_feature = usize::try_from(patches_per_feature).ok()?;
        let pool = (per_feature as f64).sqrt().round() as usize;
        if pool == 0 || pool.checked_mul(pool) != Some(per_feature) {
            return None;
        }
        let patch = usize::try_from(patch).ok()?.max(1);
        let max_patches = usize::try_from(max_patches).ok()?;
        let max_soft_tokens = max_patches / per_feature;
        if max_soft_tokens == 0 {
            return None;
        }
        Some(Self {
            patch,
            pool,
            max_soft_tokens,
        })
    }

    /// The processor's aspect-preserving target size: `max_soft_tokens` is a
    /// *budget*, not a target, so an image inside it keeps its own resolution.
    /// Each side is rounded down to a whole patch, and a side that rounds to
    /// zero becomes one pool window.
    ///
    /// Treating the budget as a target upscaled every input to the same side
    /// (a 384x384 and a 512x512 PNG both became 768x768), so the runtime could
    /// only ever select the largest vision graph. The budget bounds the patch
    /// count; it does not decide which graph the package's image should use.
    #[must_use]
    pub fn target_size(&self, sw: usize, sh: usize) -> (usize, usize) {
        let patch = self.patch.max(1);
        let pool = self.pool.max(1);
        // Patches are the resize unit. Requiring a whole pool window per side
        // discarded up to 47 source pixels (512x512 became 480x480 / 900
        // patches), while the package's buckets are sized for the patch counts
        // 256/1024/4096 (261/1026/4104 padded to a multiple of 9). The tower
        // pools the flattened patch stream and pads the final window.
        let unit = patch as f64;
        let max_patches = (self.max_soft_tokens.max(1) * pool * pool) as f64;
        let target_px = max_patches * (patch * patch) as f64;
        let factor = (target_px / (sw.max(1) * sh.max(1)) as f64).sqrt().min(1.0);
        let mut w = ((factor * sw as f64) / unit).floor() * unit;
        let mut h = ((factor * sh as f64) / unit).floor() * unit;
        if w == 0.0 && h == 0.0 {
            return (patch * pool, patch * pool);
        }
        let max_side = ((self.max_soft_tokens.max(1) / (pool * pool)) * patch * pool) as f64;
        if h == 0.0 {
            h = unit;
            w = w.min(max_side);
        } else if w == 0.0 {
            w = unit;
            h = h.min(max_side);
        }
        (w.max(unit) as usize, h.max(unit) as usize)
    }

    /// Patches the processor produces for this image, before bucket padding.
    #[must_use]
    pub fn patches(&self, sw: usize, sh: usize) -> usize {
        let (w, h) = self.target_size(sw, sh);
        (w / self.patch.max(1)) * (h / self.patch.max(1))
    }
}

/// Preprocess an 8-bit RGB image for Gemma 4's tower.
///
/// The staged tensor is `[capacity, patch*patch*3]` f32 in HWC order, scaled
/// to [0,1] (`do_rescale`, with `do_normalize=false` in the processor config);
/// positions are `[capacity, 2]` int64 with live `(col,row)` pairs followed by
/// `(-1,-1)` padding. The processor's own padding is to its 280-soft-token
/// budget (2520 patches), but a package's graph processes its declared bucket,
/// so the caller passes that bucket as `capacity`.
pub fn preprocess_gemma4(
    rgb: &[u8],
    sw: usize,
    sh: usize,
    g: Gemma4,
    capacity: usize,
) -> Result<VisionInputs> {
    if sw == 0 || sh == 0 || rgb.len() < sw * sh * 3 {
        return Err(Error::Container(format!(
            "image is {sw}x{sh} but {} bytes were given",
            rgb.len()
        )));
    }
    let patch = g.patch.max(1);
    let pool = g.pool.max(1);
    // The unified 12B (48-pixel merged patches, no pooling) is trained on a
    // FIXED 280-token image span: the reference processor pads every image's
    // merged patches to `max_soft_tokens`, and the model's image mask always
    // covers that many tokens. Publishing only the live patches changes the
    // span length with the image, which broke two-image ordering on the 12B
    // (asked for the first image's colour, it answered with the second's).
    // The signature is the 48 px merged patch with pool 1; E2B's 16 px/3 tower
    // keeps the live-span behaviour its acceptance receipt was measured on.
    let pad_to_budget = patch == 48 && pool == 1 && g.max_soft_tokens > 0;
    let (dw, dh) = g.target_size(sw, sh);
    let pw = dw / patch;
    let ph = dh / patch;
    let patches = pw * ph;
    let capacity = if pad_to_budget {
        g.max_soft_tokens.max(patches)
    } else {
        capacity.max(patches)
    };

    let mut planes = vec![vec![0.0f64; dw * dh]; 3];
    for (c, plane) in planes.iter_mut().enumerate() {
        let src: Vec<f64> = (0..sw * sh).map(|i| f64::from(rgb[i * 3 + c])).collect();
        *plane = resize_axis(&src, sw, sh, dw, dh);
    }

    let patch_dim = patch * patch * 3;
    let mut pixel_values = vec![0.0f32; capacity * patch_dim];
    let mut position_ids = vec![-1i64; capacity * 2];
    for py in 0..ph {
        for px in 0..pw {
            let p = py * pw + px;
            let base = p * patch_dim;
            let mut o = base;
            for dy in 0..patch {
                let row = py * patch + dy;
                for dx in 0..patch {
                    let x = px * patch + dx;
                    for plane in &planes {
                        // The processor patches HWC: within a patch the order is
                        // (dy, dx, channel), not channel-major.
                        pixel_values[o] = (plane[row * dw + x] / 255.0) as f32;
                        o += 1;
                    }
                }
            }
            position_ids[p * 2] = px as i64;
            position_ids[p * 2 + 1] = py as i64;
        }
    }

    let live_tokens = patches.div_ceil((pool * pool).max(1)) as u32;
    Ok(VisionInputs {
        width: dw,
        height: dh,
        // The graph reads and publishes the whole padded bucket for the unified
        // profile, exactly like the reference's 280 placeholders.
        num_patches: if pad_to_budget {
            capacity as u32
        } else {
            patches as u32
        },
        positions: ImagePositions::Linear,
        image_tokens: if pad_to_budget {
            capacity as u32
        } else {
            live_tokens
        },
        // The tower publishes whole `pool x pool` windows only; a partial final
        // window is laid out in the span but has no published row.
        published_features: if pad_to_budget {
            capacity as u32
        } else {
            (patches / (pool * pool).max(1)) as u32
        },
        cu_seqlens: [
            0,
            if pad_to_budget {
                capacity as i32
            } else {
                patches as i32
            },
        ],
        pixel_values,
        position_ids,
        // Gemma 4's tower pools by patch position, so it reads the position ids
        // rather than the Qwen interpolation tables. Stage zeros for the
        // declared inputs instead of inventing geometry the graph ignores.
        interpolation_indices: vec![0i64; capacity * 4],
        interpolation_weights: vec![0.0f32; capacity * 4],
        merge_indices: Vec::new(),
    })
}

/// Preprocess an 8-bit RGB image for a SigLIP tower.
///
/// Unlike the Qwen layout there is no duplication and no merge geometry in the
/// staged pixels: each patch is `3 x patch x patch` floats, channel-major, which
/// is what the tower's own patch embedding reads (its grid is 588 = 3 x 14 x 14
/// and its GEMM takes 588 input columns).
pub fn preprocess_siglip(rgb: &[u8], sw: usize, sh: usize, g: Siglip) -> Result<VisionInputs> {
    if sw == 0 || sh == 0 || rgb.len() < sw * sh * 3 {
        return Err(Error::Container(format!(
            "image is {sw}x{sh} but {} bytes were given",
            rgb.len()
        )));
    }
    let side = g.side;
    let mut planes = vec![vec![0.0f64; side * side]; 3];
    for (c, plane) in planes.iter_mut().enumerate() {
        let src: Vec<f64> = (0..sw * sh).map(|i| f64::from(rgb[i * 3 + c])).collect();
        *plane = resize_axis(&src, sw, sh, side, side);
    }
    let per_patch = 3 * g.patch * g.patch;
    let grid = side / g.patch;
    let patches = grid * grid;
    let mut pixel_values = Vec::with_capacity(patches * per_patch);
    let mut position_ids = Vec::with_capacity(patches * 2);
    for py in 0..grid {
        for px in 0..grid {
            for plane in &planes {
                for y in 0..g.patch {
                    for x in 0..g.patch {
                        let v = plane[(py * g.patch + y) * side + px * g.patch + x];
                        // The processor's normalisation, then f32 as declared.
                        let scaled = (v / 255.0 - g.mean) / g.std;
                        pixel_values.push(scaled as f32);
                    }
                }
            }
            position_ids.push(px as i64);
            position_ids.push(py as i64);
        }
    }
    Ok(VisionInputs {
        width: side,
        height: side,
        num_patches: patches as u32,
        positions: ImagePositions::Linear,
        image_tokens: (patches / g.patches_per_feature.max(1)) as u32,
        // SigLIP's pool is exact: one published row per image token.
        published_features: (patches / g.patches_per_feature.max(1)) as u32,
        cu_seqlens: [0, patches as i32],
        pixel_values,
        position_ids,
        // Gemma's tower reads the pool geometry from its own kernel arguments; the
        // interpolation tables are declared by the contract but not consulted, so
        // they are staged as zeroes rather than invented.
        interpolation_indices: vec![0i64; patches * 4],
        interpolation_weights: vec![0.0f32; patches * 4],
        merge_indices: Vec::new(),
    })
}
