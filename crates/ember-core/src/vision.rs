//! Image preprocessing: source RGB -> the vision graph's staged inputs.
//!
//! Derived from the package's own contract (`flare inspect --json`, `vision`) and
//! from captured `vision_pixel_values` for probe images.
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
//!
//! The format facts — patch and merge geometry, `smart_resize`, and the staged
//! Qwen and row-major layouts — live in the `facts` module.

use crate::{Error, Result};

mod facts;

pub use self::facts::{
    preprocess, preprocess_row_major, row_major_geometry, smart_resize, RowMajorGeometry,
    RowMajorTokens, MERGE, PATCH, PATCH_FLOATS, POSITION_SIDE, ROW_MAJOR_FLOATS,
};

/// Catmull-Rom (Keys' cubic, `a = -1/2`). Both front ends resample with this
/// kernel; they differ in the support and arithmetic a [`Profile`] gives it.
fn cubic(t: f64) -> f64 {
    let x = t.abs();
    if x < 1.0 {
        ((1.5 * x - 2.5) * x) * x + 1.0
    } else if x < 2.0 {
        ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
    } else {
        0.0
    }
}

/// The two staging arithmetics Ember serves.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Profile {
    /// The Qwen, Gemma and SigLIP towers: unit support and floating weights.
    /// Taps outside the source are dropped and the survivors renormalised, and
    /// the horizontal pass lands on 8-bit integers before the vertical one.
    Detail,
    /// The row-major front end: the support widens by the shrink factor so the
    /// kernel area-averages, and the weights are fixed point at 22 fractional
    /// bits, which is the arithmetic the publisher's staging was measured
    /// with.
    Reference,
}

enum Weights {
    Float(Vec<f64>),
    Fixed { values: Vec<i64>, shift: u32 },
}

/// One resampling axis: output `i` reads `len[i]` source samples starting at
/// `start[i]`, at weights `i * cap .. i * cap + len[i]`.
struct Axis {
    start: Vec<u32>,
    len: Vec<u32>,
    cap: usize,
    weights: Weights,
}

impl Axis {
    /// Lay out one axis. `output` samples are taken from `input`; every output
    /// sample sees the same number of candidate taps (`cap`), and the weight
    /// vector is padded to that stride.
    fn plan(input: usize, output: usize, profile: Profile) -> Self {
        debug_assert!(input > 0 && output > 0);
        let scale = input as f64 / output as f64;
        let support = match profile {
            Profile::Detail => 2.0,
            Profile::Reference => 2.0 * scale.max(1.0),
        };
        // When shrinking, the kernel is widened in destination space and its
        // argument divided by the scale, which is the antialiasing step.
        let kernel_scale = match profile {
            Profile::Detail => 1.0,
            Profile::Reference if scale > 1.0 => 1.0 / scale,
            Profile::Reference => 1.0,
        };
        let cap = support.ceil() as usize * 2 + 1;
        let mut start = Vec::with_capacity(output);
        let mut len = Vec::with_capacity(output);
        let mut float = Vec::with_capacity(output * cap);
        let mut taps = Vec::with_capacity(cap);
        for index in 0..output {
            let center = scale * (index as f64 + 0.5);
            let first = (center - support + 0.5).floor().max(0.0) as usize;
            let last = ((center + support + 0.5).floor() as usize)
                .min(input)
                .min(first + cap);
            taps.clear();
            taps.extend((first..last).map(|tap| cubic((tap as f64 + 0.5 - center) * kernel_scale)));
            let total: f64 = taps.iter().sum();
            if total != 0.0 {
                for tap in &mut taps {
                    *tap /= total;
                }
            }
            start.push(first as u32);
            len.push(taps.len() as u32);
            float.extend_from_slice(&taps);
            float.resize((index + 1) * cap, 0.0);
        }
        let weights = match profile {
            Profile::Detail => Weights::Float(float),
            Profile::Reference => {
                let shift = 22u32;
                let multiplier = f64::from(1u32 << shift);
                let mut values: Vec<i64> = float
                    .into_iter()
                    .map(|weight| {
                        let scaled = weight * multiplier;
                        if scaled < 0.0 {
                            (scaled - 0.5) as i64
                        } else {
                            (scaled + 0.5) as i64
                        }
                    })
                    .collect();
                // Trim exact-zero leading and trailing integer taps: adding
                // `byte * 0` cannot change an integer sum, so trimming shrinks
                // every pixel's tap span with bit-exact parity.
                for index in 0..output {
                    let base = index * cap;
                    let mut n = len[index] as usize;
                    let mut lead = 0usize;
                    while lead < n && values[base + lead] == 0 {
                        lead += 1;
                    }
                    while n > lead && values[base + n - 1] == 0 {
                        n -= 1;
                    }
                    if lead > 0 {
                        values.copy_within(base + lead..base + n, base);
                        start[index] += lead as u32;
                    }
                    len[index] = (n - lead) as u32;
                }
                Weights::Fixed { values, shift }
            }
        };
        Axis {
            start,
            len,
            cap,
            weights,
        }
    }

    fn float_weights(&self) -> &[f64] {
        match &self.weights {
            Weights::Float(values) => values,
            Weights::Fixed { .. } => unreachable!("float_weights reads the detail profile"),
        }
    }

    fn fixed_weights(&self) -> (&[i64], u32) {
        match &self.weights {
            Weights::Fixed { values, shift } => (values, *shift),
            Weights::Float(_) => unreachable!("fixed_weights reads the fixed-point profile"),
        }
    }
}

/// Bit-exact equivalent of `v.clamp(0.0, 255.0).round() as u8` without a
/// `libm::round` call. For `v >= 0.5`, every half-integer `n + 0.5` and its
/// predecessor `n + 0.5 - ULP` stay in the same exponent binade as `n + 1 - ULP`,
/// so `(v + 0.5)` has zero rounding error at every boundary in `[0.5, 254.5)`.
#[inline(always)]
fn round_clamped_u8(v: f64) -> u8 {
    if v >= 254.5 {
        255
    } else if v >= 0.5 {
        (v + 0.5) as u8
    } else {
        0
    }
}

/// Bounded worker count for row-independent image passes. Small images stay on
/// the caller thread so thread spawn never adds latency; large images fan out
/// across at most 8 scoped threads to stay polite under concurrent serving.
fn vision_threads(pixels: usize) -> usize {
    if pixels < 65_536 {
        return 1;
    }
    std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .clamp(1, 8)
}

/// Resample one planar vertical row from a power-of-two ring of horizontally
/// resampled rows in exact ascending `tap = 0..len` order (0.0 ULP bit-exact).
#[inline]
fn vert_ring_plane_row(
    ring: &[u8],
    ring_mask: usize,
    dw: usize,
    start: usize,
    weights: &[f64],
    dst: &mut [f64],
) {
    if weights.len() == 4 {
        let (w0, w1, w2, w3) = (weights[0], weights[1], weights[2], weights[3]);
        let s0 = (start & ring_mask) * dw;
        let s1 = ((start + 1) & ring_mask) * dw;
        let s2 = ((start + 2) & ring_mask) * dw;
        let s3 = ((start + 3) & ring_mask) * dw;
        let r0 = &ring[s0..s0 + dw];
        let r1 = &ring[s1..s1 + dw];
        let r2 = &ring[s2..s2 + dw];
        let r3 = &ring[s3..s3 + dw];
        for i in 0..dw {
            let mut v = 0.0f64;
            v += f64::from(r0[i]) * w0;
            v += f64::from(r1[i]) * w1;
            v += f64::from(r2[i]) * w2;
            v += f64::from(r3[i]) * w3;
            dst[i] = v;
        }
    } else {
        dst.fill(0.0);
        for (tap, &w) in weights.iter().enumerate() {
            let s = ((start + tap) & ring_mask) * dw;
            let hrow = &ring[s..s + dw];
            for (d, &byte) in dst.iter_mut().zip(hrow) {
                *d += f64::from(byte) * w;
            }
        }
    }
}

/// Resample one RGB8 row horizontally into three planar `u8` rows using the
/// detail profile in exact ascending tap order (0.0 ULP bit-exact).
#[inline]
fn horiz_detail_row(
    srow: &[u8],
    x: &Axis,
    x_weights: &[f64],
    d0: &mut [u8],
    d1: &mut [u8],
    d2: &mut [u8],
) {
    let dw = d0.len();
    for out in 0..dw {
        let start = x.start[out] as usize;
        let len = x.len[out] as usize;
        let weights = &x_weights[out * x.cap..out * x.cap + len];
        let base = start * 3;
        let (mut r, mut g, mut b) = (0.0f64, 0.0f64, 0.0f64);
        if len == 4 {
            let p = &srow[base..base + 12];
            let (w0, w1, w2, w3) = (weights[0], weights[1], weights[2], weights[3]);
            r += f64::from(p[0]) * w0;
            g += f64::from(p[1]) * w0;
            b += f64::from(p[2]) * w0;
            r += f64::from(p[3]) * w1;
            g += f64::from(p[4]) * w1;
            b += f64::from(p[5]) * w1;
            r += f64::from(p[6]) * w2;
            g += f64::from(p[7]) * w2;
            b += f64::from(p[8]) * w2;
            r += f64::from(p[9]) * w3;
            g += f64::from(p[10]) * w3;
            b += f64::from(p[11]) * w3;
        } else {
            let src_slice = &srow[base..base + len * 3];
            for (px, &w) in src_slice.chunks_exact(3).zip(weights) {
                r += f64::from(px[0]) * w;
                g += f64::from(px[1]) * w;
                b += f64::from(px[2]) * w;
            }
        }
        d0[out] = round_clamped_u8(r);
        d1[out] = round_clamped_u8(g);
        d2[out] = round_clamped_u8(b);
    }
}

/// Resample two consecutive RGB8 rows horizontally into planar `u8` rows using
/// the detail profile in exact ascending tap order (0.0 ULP bit-exact), sharing
/// axis bounds and weight loads across both rows.
#[inline]
#[allow(clippy::too_many_arguments)]
fn horiz_detail_two_rows(
    s0: &[u8],
    s1: &[u8],
    x: &Axis,
    x_weights: &[f64],
    d0_0: &mut [u8],
    d0_1: &mut [u8],
    d1_0: &mut [u8],
    d1_1: &mut [u8],
    d2_0: &mut [u8],
    d2_1: &mut [u8],
) {
    let dw = d0_0.len();
    for out in 0..dw {
        let start = x.start[out] as usize;
        let len = x.len[out] as usize;
        let weights = &x_weights[out * x.cap..out * x.cap + len];
        let base = start * 3;
        let (mut r0, mut g0, mut b0) = (0.0f64, 0.0f64, 0.0f64);
        let (mut r1, mut g1, mut b1) = (0.0f64, 0.0f64, 0.0f64);
        if len == 4 {
            let p0 = &s0[base..base + 12];
            let p1 = &s1[base..base + 12];
            let (w0, w1, w2, w3) = (weights[0], weights[1], weights[2], weights[3]);
            r0 += f64::from(p0[0]) * w0;
            g0 += f64::from(p0[1]) * w0;
            b0 += f64::from(p0[2]) * w0;
            r1 += f64::from(p1[0]) * w0;
            g1 += f64::from(p1[1]) * w0;
            b1 += f64::from(p1[2]) * w0;
            r0 += f64::from(p0[3]) * w1;
            g0 += f64::from(p0[4]) * w1;
            b0 += f64::from(p0[5]) * w1;
            r1 += f64::from(p1[3]) * w1;
            g1 += f64::from(p1[4]) * w1;
            b1 += f64::from(p1[5]) * w1;
            r0 += f64::from(p0[6]) * w2;
            g0 += f64::from(p0[7]) * w2;
            b0 += f64::from(p0[8]) * w2;
            r1 += f64::from(p1[6]) * w2;
            g1 += f64::from(p1[7]) * w2;
            b1 += f64::from(p1[8]) * w2;
            r0 += f64::from(p0[9]) * w3;
            g0 += f64::from(p0[10]) * w3;
            b0 += f64::from(p0[11]) * w3;
            r1 += f64::from(p1[9]) * w3;
            g1 += f64::from(p1[10]) * w3;
            b1 += f64::from(p1[11]) * w3;
        } else {
            let end = base + len * 3;
            for ((p0, p1), &w) in s0[base..end]
                .chunks_exact(3)
                .zip(s1[base..end].chunks_exact(3))
                .zip(weights)
            {
                r0 += f64::from(p0[0]) * w;
                g0 += f64::from(p0[1]) * w;
                b0 += f64::from(p0[2]) * w;
                r1 += f64::from(p1[0]) * w;
                g1 += f64::from(p1[1]) * w;
                b1 += f64::from(p1[2]) * w;
            }
        }
        d0_0[out] = round_clamped_u8(r0);
        d0_1[out] = round_clamped_u8(r1);
        d1_0[out] = round_clamped_u8(g0);
        d1_1[out] = round_clamped_u8(g1);
        d2_0[out] = round_clamped_u8(b0);
        d2_1[out] = round_clamped_u8(b1);
    }
}

/// Thread-local L1 sliding ring of horizontally resampled planar `u8` rows for
/// `Profile::Detail`. Lazily computes only the source rows each output row
/// needs, skipping unused rows when `sh / dh > 4` and eliminating the full-
/// image intermediate allocation and thread barrier.
struct DetailRowRing {
    h0: Vec<u8>,
    h1: Vec<u8>,
    h2: Vec<u8>,
    row_id: Vec<usize>,
    mask: usize,
    dw: usize,
}

impl DetailRowRing {
    fn new(y_cap: usize, dw: usize) -> Self {
        let ring_len = y_cap.next_power_of_two().max(8);
        Self {
            h0: vec![0u8; ring_len * dw],
            h1: vec![0u8; ring_len * dw],
            h2: vec![0u8; ring_len * dw],
            row_id: vec![usize::MAX; ring_len],
            mask: ring_len - 1,
            dw,
        }
    }

    #[inline]
    fn ensure_span(
        &mut self,
        rgb: &[u8],
        src_stride: usize,
        x: &Axis,
        x_weights: &[f64],
        start: usize,
        len: usize,
    ) {
        let dw = self.dw;
        let ring_len = self.mask + 1;
        let end = start + len;
        let mut src_y = start;
        while src_y < end {
            let slot = src_y & self.mask;
            if self.row_id[slot] != src_y {
                if src_y + 1 < end && slot + 1 < ring_len && self.row_id[slot + 1] != src_y + 1 {
                    let s0 = &rgb[src_y * src_stride..(src_y + 1) * src_stride];
                    let s1 = &rgb[(src_y + 1) * src_stride..(src_y + 2) * src_stride];
                    let o = slot * dw;
                    let (d0_0, d0_1) = self.h0[o..o + 2 * dw].split_at_mut(dw);
                    let (d1_0, d1_1) = self.h1[o..o + 2 * dw].split_at_mut(dw);
                    let (d2_0, d2_1) = self.h2[o..o + 2 * dw].split_at_mut(dw);
                    horiz_detail_two_rows(s0, s1, x, x_weights, d0_0, d0_1, d1_0, d1_1, d2_0, d2_1);
                    self.row_id[slot] = src_y;
                    self.row_id[slot + 1] = src_y + 1;
                    src_y += 2;
                    continue;
                }
                let srow = &rgb[src_y * src_stride..(src_y + 1) * src_stride];
                let o = slot * dw;
                horiz_detail_row(
                    srow,
                    x,
                    x_weights,
                    &mut self.h0[o..o + dw],
                    &mut self.h1[o..o + dw],
                    &mut self.h2[o..o + dw],
                );
                self.row_id[slot] = src_y;
            }
            src_y += 1;
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn eval_row(
        &mut self,
        rgb: &[u8],
        src_stride: usize,
        x: &Axis,
        x_weights: &[f64],
        y: &Axis,
        y_weights: &[f64],
        out_y: usize,
        dst0: &mut [f64],
        dst1: &mut [f64],
        dst2: &mut [f64],
    ) {
        let start = y.start[out_y] as usize;
        let len = y.len[out_y] as usize;
        self.ensure_span(rgb, src_stride, x, x_weights, start, len);
        let weights = &y_weights[out_y * y.cap..out_y * y.cap + len];
        vert_ring_plane_row(&self.h0, self.mask, self.dw, start, weights, dst0);
        vert_ring_plane_row(&self.h1, self.mask, self.dw, start, weights, dst1);
        vert_ring_plane_row(&self.h2, self.mask, self.dw, start, weights, dst2);
    }
}

/// Resample the colour planes of an RGB8 image with the detail profile. The
/// horizontal pass is quantised to 8 bits because the publisher's staging is;
/// the vertical pass keeps its fraction for the tower's own scale.
pub(super) fn resample_planes(
    rgb: &[u8],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
) -> [Vec<f64>; 3] {
    let x = Axis::plan(sw, dw, Profile::Detail);
    let y = Axis::plan(sh, dh, Profile::Detail);
    let x_weights = x.float_weights();
    let y_weights = y.float_weights();
    let src_stride = sw * 3;
    let mut p0 = vec![0.0f64; dw * dh];
    let mut p1 = vec![0.0f64; dw * dh];
    let mut p2 = vec![0.0f64; dw * dh];
    let run_band = |row_start: usize, b0: &mut [f64], b1: &mut [f64], b2: &mut [f64]| {
        let mut ring = DetailRowRing::new(y.cap, dw);
        for (local_y, ((dst0, dst1), dst2)) in b0
            .chunks_exact_mut(dw)
            .zip(b1.chunks_exact_mut(dw))
            .zip(b2.chunks_exact_mut(dw))
            .enumerate()
        {
            let out_y = row_start + local_y;
            ring.eval_row(
                rgb, src_stride, &x, x_weights, &y, y_weights, out_y, dst0, dst1, dst2,
            );
        }
    };
    let threads = vision_threads(dh.saturating_mul(dw).max(sh.saturating_mul(dw))).min(dh.max(1));
    if threads <= 1 {
        run_band(0, &mut p0, &mut p1, &mut p2);
    } else {
        let rows_per = dh.div_ceil(threads);
        std::thread::scope(|scope| {
            for (band_idx, ((b0, b1), b2)) in p0
                .chunks_mut(rows_per * dw)
                .zip(p1.chunks_mut(rows_per * dw))
                .zip(p2.chunks_mut(rows_per * dw))
                .enumerate()
            {
                let row_start = band_idx * rows_per;
                scope.spawn(move || run_band(row_start, b0, b1, b2));
            }
        });
    }
    [p0, p1, p2]
}

/// Whether one fixed-point tap row can never overflow `i32` across `0..=255`
/// input bytes (including the rounding bias `half`).
fn row_fits_i32(weights: &[i64], half: i64) -> bool {
    let mut max_abs = i128::from(half);
    for &w in weights {
        max_abs += i128::from(w).abs() * 255;
    }
    max_abs <= i128::from(i32::MAX)
}

#[inline]
fn resample_x_row_i32(
    srow: &[u8],
    drow: &mut [u8],
    axis: &Axis,
    weights_i32: &[i32],
    half32: i32,
    shift: u32,
) {
    for (out_x, dst_px) in drow.chunks_exact_mut(3).enumerate() {
        let start = axis.start[out_x] as usize;
        let len = axis.len[out_x] as usize;
        let w = &weights_i32[out_x * axis.cap..out_x * axis.cap + len];
        let src_slice = &srow[start * 3..(start + len) * 3];
        let (mut r, mut g, mut b) = (half32, half32, half32);
        for (px, &weight) in src_slice.chunks_exact(3).zip(w) {
            r += i32::from(px[0]) * weight;
            g += i32::from(px[1]) * weight;
            b += i32::from(px[2]) * weight;
        }
        dst_px[0] = (r >> shift).clamp(0, 255) as u8;
        dst_px[1] = (g >> shift).clamp(0, 255) as u8;
        dst_px[2] = (b >> shift).clamp(0, 255) as u8;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn resample_x_two_rows_i32(
    s0: &[u8],
    s1: &[u8],
    d0: &mut [u8],
    d1: &mut [u8],
    axis: &Axis,
    weights_i32: &[i32],
    half32: i32,
    shift: u32,
) {
    for (out_x, (p0, p1)) in d0
        .chunks_exact_mut(3)
        .zip(d1.chunks_exact_mut(3))
        .enumerate()
    {
        let start = axis.start[out_x] as usize;
        let len = axis.len[out_x] as usize;
        let w = &weights_i32[out_x * axis.cap..out_x * axis.cap + len];
        let base = start * 3;
        let end = base + len * 3;
        let (mut r0, mut g0, mut b0) = (half32, half32, half32);
        let (mut r1, mut g1, mut b1) = (half32, half32, half32);
        let mut c0 = s0[base..end].chunks_exact(12);
        let mut c1 = s1[base..end].chunks_exact(12);
        let mut cw = w.chunks_exact(4);
        for ((q0, q1), wt) in (&mut c0).zip(&mut c1).zip(&mut cw) {
            let (w0, w1, w2, w3) = (wt[0], wt[1], wt[2], wt[3]);
            r0 += i32::from(q0[0]) * w0
                + i32::from(q0[3]) * w1
                + i32::from(q0[6]) * w2
                + i32::from(q0[9]) * w3;
            g0 += i32::from(q0[1]) * w0
                + i32::from(q0[4]) * w1
                + i32::from(q0[7]) * w2
                + i32::from(q0[10]) * w3;
            b0 += i32::from(q0[2]) * w0
                + i32::from(q0[5]) * w1
                + i32::from(q0[8]) * w2
                + i32::from(q0[11]) * w3;
            r1 += i32::from(q1[0]) * w0
                + i32::from(q1[3]) * w1
                + i32::from(q1[6]) * w2
                + i32::from(q1[9]) * w3;
            g1 += i32::from(q1[1]) * w0
                + i32::from(q1[4]) * w1
                + i32::from(q1[7]) * w2
                + i32::from(q1[10]) * w3;
            b1 += i32::from(q1[2]) * w0
                + i32::from(q1[5]) * w1
                + i32::from(q1[8]) * w2
                + i32::from(q1[11]) * w3;
        }
        for ((q0, q1), &weight) in c0
            .remainder()
            .chunks_exact(3)
            .zip(c1.remainder().chunks_exact(3))
            .zip(cw.remainder())
        {
            r0 += i32::from(q0[0]) * weight;
            g0 += i32::from(q0[1]) * weight;
            b0 += i32::from(q0[2]) * weight;
            r1 += i32::from(q1[0]) * weight;
            g1 += i32::from(q1[1]) * weight;
            b1 += i32::from(q1[2]) * weight;
        }
        p0[0] = (r0 >> shift).clamp(0, 255) as u8;
        p0[1] = (g0 >> shift).clamp(0, 255) as u8;
        p0[2] = (b0 >> shift).clamp(0, 255) as u8;
        p1[0] = (r1 >> shift).clamp(0, 255) as u8;
        p1[1] = (g1 >> shift).clamp(0, 255) as u8;
        p1[2] = (b1 >> shift).clamp(0, 255) as u8;
    }
}

#[inline]
fn resample_x_row_i64(
    srow: &[u8],
    drow: &mut [u8],
    axis: &Axis,
    values: &[i64],
    half: i64,
    shift: u32,
) {
    for (out_x, dst_px) in drow.chunks_exact_mut(3).enumerate() {
        let start = axis.start[out_x] as usize;
        let len = axis.len[out_x] as usize;
        let w = &values[out_x * axis.cap..out_x * axis.cap + len];
        let src_slice = &srow[start * 3..(start + len) * 3];
        let (mut r, mut g, mut b) = (half, half, half);
        for (px, &weight) in src_slice.chunks_exact(3).zip(w) {
            r += i64::from(px[0]) * weight;
            g += i64::from(px[1]) * weight;
            b += i64::from(px[2]) * weight;
        }
        dst_px[0] = (r >> shift).clamp(0, 255) as u8;
        dst_px[1] = (g >> shift).clamp(0, 255) as u8;
        dst_px[2] = (b >> shift).clamp(0, 255) as u8;
    }
}

/// Resample an interleaved RGB8 image horizontally (width `sw` -> `dw`).
fn resample_x(src: &[u8], sw: usize, sh: usize, dw: usize) -> Vec<u8> {
    let axis = Axis::plan(sw, dw, Profile::Reference);
    let (values, shift) = axis.fixed_weights();
    let half = 1i64 << (shift - 1);
    let src_stride = sw * 3;
    let dst_stride = dw * 3;
    let mut out = vec![0u8; sh * dst_stride];
    let fits_i32 = (0..dw).all(|out_x| {
        let len = axis.len[out_x] as usize;
        row_fits_i32(&values[out_x * axis.cap..out_x * axis.cap + len], half)
    });
    let threads = vision_threads(sh.saturating_mul(dw)).min(sh.max(1));
    if fits_i32 {
        let weights_i32: Vec<i32> = values.iter().map(|&w| w as i32).collect();
        let half32 = half as i32;
        let run_band = |row_start: usize, dst_band: &mut [u8]| {
            let rows = dst_band.len() / dst_stride;
            let mut local_row = 0usize;
            while local_row + 2 <= rows {
                let r = row_start + local_row;
                let s0 = &src[r * src_stride..(r + 1) * src_stride];
                let s1 = &src[(r + 1) * src_stride..(r + 2) * src_stride];
                let (d0, d1) = dst_band[local_row * dst_stride..(local_row + 2) * dst_stride]
                    .split_at_mut(dst_stride);
                resample_x_two_rows_i32(s0, s1, d0, d1, &axis, &weights_i32, half32, shift);
                local_row += 2;
            }
            if local_row < rows {
                let r = row_start + local_row;
                let s0 = &src[r * src_stride..(r + 1) * src_stride];
                let d0 = &mut dst_band[local_row * dst_stride..(local_row + 1) * dst_stride];
                resample_x_row_i32(s0, d0, &axis, &weights_i32, half32, shift);
            }
        };
        if threads <= 1 {
            run_band(0, &mut out);
        } else {
            let rows_per = sh.div_ceil(threads);
            std::thread::scope(|scope| {
                for (band_idx, dst_band) in out.chunks_mut(rows_per * dst_stride).enumerate() {
                    let row_start = band_idx * rows_per;
                    scope.spawn(move || run_band(row_start, dst_band));
                }
            });
        }
        return out;
    }
    let run_band = |row_start: usize, dst_band: &mut [u8]| {
        for (local_row, drow) in dst_band.chunks_exact_mut(dst_stride).enumerate() {
            let row = row_start + local_row;
            let srow = &src[row * src_stride..(row + 1) * src_stride];
            resample_x_row_i64(srow, drow, &axis, values, half, shift);
        }
    };
    if threads <= 1 {
        run_band(0, &mut out);
    } else {
        let rows_per = sh.div_ceil(threads);
        std::thread::scope(|scope| {
            for (band_idx, dst_band) in out.chunks_mut(rows_per * dst_stride).enumerate() {
                let row_start = band_idx * rows_per;
                scope.spawn(move || run_band(row_start, dst_band));
            }
        });
    }
    out
}

/// Resample an interleaved RGB8 image vertically (height `sh` -> `dh`).
fn resample_y(src: &[u8], width: usize, sh: usize, dh: usize) -> Vec<u8> {
    const TILE: usize = 1024;
    let axis = Axis::plan(sh, dh, Profile::Reference);
    let (values, shift) = axis.fixed_weights();
    let half = 1i64 << (shift - 1);
    let row_bytes = width * 3;
    let mut out = vec![0u8; dh * row_bytes];
    let run_band = |row_start: usize, dst_band: &mut [u8]| {
        let mut acc32 = [0i32; TILE];
        let mut acc64 = [0i64; TILE];
        for (local_y, drow) in dst_band.chunks_exact_mut(row_bytes).enumerate() {
            let out_y = row_start + local_y;
            let start = axis.start[out_y] as usize;
            let len = axis.len[out_y] as usize;
            let weights = &values[out_y * axis.cap..out_y * axis.cap + len];
            if row_fits_i32(weights, half) {
                let half32 = half as i32;
                let mut col = 0;
                while col < row_bytes {
                    let n = (row_bytes - col).min(TILE);
                    let acc = &mut acc32[..n];
                    acc.fill(half32);
                    let mut tap = 0usize;
                    while tap + 4 <= weights.len() {
                        let w0 = weights[tap] as i32;
                        let w1 = weights[tap + 1] as i32;
                        let w2 = weights[tap + 2] as i32;
                        let w3 = weights[tap + 3] as i32;
                        let r0 = &src
                            [(start + tap) * row_bytes + col..(start + tap) * row_bytes + col + n];
                        let r1 = &src[(start + tap + 1) * row_bytes + col
                            ..(start + tap + 1) * row_bytes + col + n];
                        let r2 = &src[(start + tap + 2) * row_bytes + col
                            ..(start + tap + 2) * row_bytes + col + n];
                        let r3 = &src[(start + tap + 3) * row_bytes + col
                            ..(start + tap + 3) * row_bytes + col + n];
                        for i in 0..n {
                            acc[i] += i32::from(r0[i]) * w0
                                + i32::from(r1[i]) * w1
                                + i32::from(r2[i]) * w2
                                + i32::from(r3[i]) * w3;
                        }
                        tap += 4;
                    }
                    while tap < weights.len() {
                        let w32 = weights[tap] as i32;
                        if w32 != 0 {
                            let srow = &src[(start + tap) * row_bytes + col
                                ..(start + tap) * row_bytes + col + n];
                            for (a, &byte) in acc.iter_mut().zip(srow) {
                                *a += i32::from(byte) * w32;
                            }
                        }
                        tap += 1;
                    }
                    for (dst, &sum) in drow[col..col + n].iter_mut().zip(acc.iter()) {
                        *dst = (sum >> shift).clamp(0, 255) as u8;
                    }
                    col += n;
                }
            } else {
                let mut col = 0;
                while col < row_bytes {
                    let n = (row_bytes - col).min(TILE);
                    let acc = &mut acc64[..n];
                    acc.fill(half);
                    let mut tap = 0usize;
                    while tap + 4 <= weights.len() {
                        let w0 = weights[tap];
                        let w1 = weights[tap + 1];
                        let w2 = weights[tap + 2];
                        let w3 = weights[tap + 3];
                        let r0 = &src
                            [(start + tap) * row_bytes + col..(start + tap) * row_bytes + col + n];
                        let r1 = &src[(start + tap + 1) * row_bytes + col
                            ..(start + tap + 1) * row_bytes + col + n];
                        let r2 = &src[(start + tap + 2) * row_bytes + col
                            ..(start + tap + 2) * row_bytes + col + n];
                        let r3 = &src[(start + tap + 3) * row_bytes + col
                            ..(start + tap + 3) * row_bytes + col + n];
                        for i in 0..n {
                            acc[i] += i64::from(r0[i]) * w0
                                + i64::from(r1[i]) * w1
                                + i64::from(r2[i]) * w2
                                + i64::from(r3[i]) * w3;
                        }
                        tap += 4;
                    }
                    while tap < weights.len() {
                        let weight = weights[tap];
                        if weight != 0 {
                            let srow = &src[(start + tap) * row_bytes + col
                                ..(start + tap) * row_bytes + col + n];
                            for (a, &byte) in acc.iter_mut().zip(srow) {
                                *a += i64::from(byte) * weight;
                            }
                        }
                        tap += 1;
                    }
                    for (dst, &sum) in drow[col..col + n].iter_mut().zip(acc.iter()) {
                        *dst = (sum >> shift).clamp(0, 255) as u8;
                    }
                    col += n;
                }
            }
        }
    };
    let threads = vision_threads(dh.saturating_mul(width)).min(dh.max(1));
    if threads <= 1 {
        run_band(0, &mut out);
    } else {
        let rows_per = dh.div_ceil(threads);
        std::thread::scope(|scope| {
            for (band_idx, dst_band) in out.chunks_mut(rows_per * row_bytes).enumerate() {
                let row_start = band_idx * rows_per;
                scope.spawn(move || run_band(row_start, dst_band));
            }
        });
    }
    out
}

/// Exact lookup table for Qwen's `((c - 127.5) / 127.5) as f32` on quantised
/// integer channels `0..=255`.
const QWEN_NORM_LUT: [f32; 256] = {
    let mut table = [0.0f32; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = ((i as f64 - 127.5) / 127.5) as f32;
        i += 1;
    }
    table
};

/// Exact lookup table for DeepSeek V4.1 row-major's `(f32::from(b) / 255.0 - 0.5) / 0.5`.
const ROW_MAJOR_NORM_LUT: [f32; 256] = {
    let mut table = [0.0f32; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = (i as f32 / 255.0 - 0.5) / 0.5;
        i += 1;
    }
    table
};

/// Pack Qwen's 2x2-merged doubled-plane patch matrix from resampled `f64`
/// planes using `round_clamped_u8` + `QWEN_NORM_LUT` with zero per-patch heap
/// allocations and row-parallel scoped threads on large images.
pub(super) fn pack_qwen_patches(planes: &[Vec<f64>; 3], dw: usize, dh: usize) -> Vec<f32> {
    let pw = dw / PATCH;
    let ph = dh / PATCH;
    let num_patches = pw * ph;
    let gy_count = ph / MERGE;
    let gx_count = pw / MERGE;
    let group_row_floats = gx_count * 4 * PATCH_FLOATS;
    let plane_floats = PATCH * PATCH;
    let mut pixel_values = vec![0.0f32; num_patches * PATCH_FLOATS];
    let run_band = |gy_start: usize, dst_band: &mut [f32]| {
        for (local_gy, row_slice) in dst_band.chunks_exact_mut(group_row_floats).enumerate() {
            let gy = gy_start + local_gy;
            for (gx, group_slice) in row_slice.chunks_exact_mut(4 * PATCH_FLOATS).enumerate() {
                for ((dy, dx), patch_slice) in [(0, 0), (0, 1), (1, 0), (1, 1)]
                    .into_iter()
                    .zip(group_slice.chunks_exact_mut(PATCH_FLOATS))
                {
                    let px0 = (gx * MERGE + dx) * PATCH;
                    let py0 = (gy * MERGE + dy) * PATCH;
                    for (channel, chan_slice) in planes
                        .iter()
                        .zip(patch_slice.chunks_exact_mut(2 * plane_floats))
                    {
                        let (first, second) = chan_slice.split_at_mut(plane_floats);
                        for (r, dst_row) in first.chunks_exact_mut(PATCH).enumerate() {
                            let src_row =
                                &channel[(py0 + r) * dw + px0..(py0 + r) * dw + px0 + PATCH];
                            for (dst, &val) in dst_row.iter_mut().zip(src_row) {
                                *dst = QWEN_NORM_LUT[round_clamped_u8(val) as usize];
                            }
                        }
                        // Every channel plane is staged twice.
                        second.copy_from_slice(first);
                    }
                }
            }
        }
    };
    let threads = vision_threads(dw.saturating_mul(dh)).min(gy_count.max(1));
    if threads <= 1 {
        run_band(0, &mut pixel_values);
    } else {
        let per = gy_count.div_ceil(threads);
        std::thread::scope(|scope| {
            for (band_idx, dst_band) in pixel_values.chunks_mut(per * group_row_floats).enumerate()
            {
                let gy_start = band_idx * per;
                scope.spawn(move || run_band(gy_start, dst_band));
            }
        });
    }
    pixel_values
}

/// Pack DeepSeek V4.1's row-major `[capacity, 3, 14, 14]` patch matrix and
/// `position_ids` in a single sequential RGB pass with a 256-entry LUT and
/// row-parallel scoped threads on large images.
pub(super) fn pack_row_major_patches(
    resized: &[u8],
    width: usize,
    hp: usize,
    wp: usize,
    capacity: usize,
) -> (Vec<f32>, Vec<i64>) {
    const DS_PATCH: usize = 14;
    const PLANE: usize = DS_PATCH * DS_PATCH;
    let mut pixel_values = vec![0.0f32; capacity * ROW_MAJOR_FLOATS];
    let mut position_ids = vec![0i64; capacity * 2];
    let live_floats = hp * wp * ROW_MAJOR_FLOATS;
    let live_pos = hp * wp * 2;
    let row_floats = wp * ROW_MAJOR_FLOATS;
    let row_pos = wp * 2;
    let run_band = |row_start: usize, px_band: &mut [f32], pos_band: &mut [i64]| {
        for (local_row, (px_row, id_row)) in px_band
            .chunks_exact_mut(row_floats)
            .zip(pos_band.chunks_exact_mut(row_pos))
            .enumerate()
        {
            let row = row_start + local_row;
            for (column, (patch_dst, pos_dst)) in px_row
                .chunks_exact_mut(ROW_MAJOR_FLOATS)
                .zip(id_row.chunks_exact_mut(2))
                .enumerate()
            {
                pos_dst[0] = row as i64;
                pos_dst[1] = column as i64;
                let (c0, rest) = patch_dst.split_at_mut(PLANE);
                let (c1, c2) = rest.split_at_mut(PLANE);
                for y in 0..DS_PATCH {
                    let src_off = ((row * DS_PATCH + y) * width + column * DS_PATCH) * 3;
                    let src_row = &resized[src_off..src_off + DS_PATCH * 3];
                    let dst_off = y * DS_PATCH;
                    for (x, px) in src_row.chunks_exact(3).enumerate() {
                        c0[dst_off + x] = ROW_MAJOR_NORM_LUT[px[0] as usize];
                        c1[dst_off + x] = ROW_MAJOR_NORM_LUT[px[1] as usize];
                        c2[dst_off + x] = ROW_MAJOR_NORM_LUT[px[2] as usize];
                    }
                }
            }
        }
    };
    let threads = vision_threads(hp.saturating_mul(wp).saturating_mul(PLANE)).min(hp.max(1));
    if threads <= 1 {
        run_band(
            0,
            &mut pixel_values[..live_floats],
            &mut position_ids[..live_pos],
        );
    } else {
        let per = hp.div_ceil(threads);
        std::thread::scope(|scope| {
            for (band_idx, (px_band, pos_band)) in pixel_values[..live_floats]
                .chunks_mut(per * row_floats)
                .zip(position_ids[..live_pos].chunks_mut(per * row_pos))
                .enumerate()
            {
                let row_start = band_idx * per;
                scope.spawn(move || run_band(row_start, px_band, pos_band));
            }
        });
    }
    (pixel_values, position_ids)
}

/// Resize an RGB8 image with the row-major staging profile. A very tall source
/// shrinks vertically first; that order is what the recorded staging shows.
///
/// For the common `x`-then-`y` path (`dw != sw && dh != sh`), horizontal and
/// vertical passes fuse per thread through an L2-resident sliding ring of
/// horizontal rows, eliminating the full-height intermediate allocation and
/// second thread barrier while producing bit-exact output.
pub(super) fn resample_rgb8(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    if sh > dh && sh > sw.saturating_mul(100) {
        let middle = resample_y(src, sw, sh, dh);
        return if dw == sw {
            middle
        } else {
            resample_x(&middle, sw, dh, dw)
        };
    }
    if dw == sw {
        return if dh == sh {
            src.to_vec()
        } else {
            resample_y(src, sw, sh, dh)
        };
    }
    if dh == sh {
        return resample_x(src, sw, sh, dw);
    }
    const TILE: usize = 1024;
    let x_axis = Axis::plan(sw, dw, Profile::Reference);
    let y_axis = Axis::plan(sh, dh, Profile::Reference);
    let (x_values, x_shift) = x_axis.fixed_weights();
    let (y_values, y_shift) = y_axis.fixed_weights();
    let x_half = 1i64 << (x_shift - 1);
    let y_half = 1i64 << (y_shift - 1);
    let x_fits_i32 = (0..dw).all(|out_x| {
        let len = x_axis.len[out_x] as usize;
        row_fits_i32(
            &x_values[out_x * x_axis.cap..out_x * x_axis.cap + len],
            x_half,
        )
    });
    let x_weights_i32: Vec<i32> = if x_fits_i32 {
        x_values.iter().map(|&w| w as i32).collect()
    } else {
        Vec::new()
    };
    let x_half32 = x_half as i32;
    let src_stride = sw * 3;
    let row_bytes = dw * 3;
    let ring_len = y_axis.cap.next_power_of_two().max(4);
    let ring_mask = ring_len - 1;
    let mut out = vec![0u8; dh * row_bytes];
    let run_band = |row_start: usize, dst_band: &mut [u8]| {
        let mut ring = vec![0u8; ring_len * row_bytes];
        let mut ring_row = vec![usize::MAX; ring_len];
        let mut acc32 = [0i32; TILE];
        let mut acc64 = [0i64; TILE];
        for (local_y, drow) in dst_band.chunks_exact_mut(row_bytes).enumerate() {
            let out_y = row_start + local_y;
            let start = y_axis.start[out_y] as usize;
            let len = y_axis.len[out_y] as usize;
            let mut src_y = start;
            let end_y = start + len;
            while src_y < end_y {
                let slot = src_y & ring_mask;
                if ring_row[slot] != src_y {
                    if x_fits_i32
                        && src_y + 1 < end_y
                        && ring_row[(src_y + 1) & ring_mask] != src_y + 1
                        && slot + 1 < ring_len
                    {
                        let s0 = &src[src_y * src_stride..(src_y + 1) * src_stride];
                        let s1 = &src[(src_y + 1) * src_stride..(src_y + 2) * src_stride];
                        let (d0, d1) =
                            ring[slot * row_bytes..(slot + 2) * row_bytes].split_at_mut(row_bytes);
                        resample_x_two_rows_i32(
                            s0,
                            s1,
                            d0,
                            d1,
                            &x_axis,
                            &x_weights_i32,
                            x_half32,
                            x_shift,
                        );
                        ring_row[slot] = src_y;
                        ring_row[slot + 1] = src_y + 1;
                        src_y += 2;
                        continue;
                    }
                    let s0 = &src[src_y * src_stride..(src_y + 1) * src_stride];
                    let d0 = &mut ring[slot * row_bytes..(slot + 1) * row_bytes];
                    if x_fits_i32 {
                        resample_x_row_i32(s0, d0, &x_axis, &x_weights_i32, x_half32, x_shift);
                    } else {
                        resample_x_row_i64(s0, d0, &x_axis, x_values, x_half, x_shift);
                    }
                    ring_row[slot] = src_y;
                }
                src_y += 1;
            }
            let weights = &y_values[out_y * y_axis.cap..out_y * y_axis.cap + len];
            if row_fits_i32(weights, y_half) {
                let half32 = y_half as i32;
                let mut col = 0;
                while col < row_bytes {
                    let n = (row_bytes - col).min(TILE);
                    let acc = &mut acc32[..n];
                    acc.fill(half32);
                    let mut tap = 0usize;
                    while tap + 4 <= weights.len() {
                        let w0 = weights[tap] as i32;
                        let w1 = weights[tap + 1] as i32;
                        let w2 = weights[tap + 2] as i32;
                        let w3 = weights[tap + 3] as i32;
                        let s0 = ((start + tap) & ring_mask) * row_bytes + col;
                        let s1 = ((start + tap + 1) & ring_mask) * row_bytes + col;
                        let s2 = ((start + tap + 2) & ring_mask) * row_bytes + col;
                        let s3 = ((start + tap + 3) & ring_mask) * row_bytes + col;
                        let r0 = &ring[s0..s0 + n];
                        let r1 = &ring[s1..s1 + n];
                        let r2 = &ring[s2..s2 + n];
                        let r3 = &ring[s3..s3 + n];
                        for i in 0..n {
                            acc[i] += i32::from(r0[i]) * w0
                                + i32::from(r1[i]) * w1
                                + i32::from(r2[i]) * w2
                                + i32::from(r3[i]) * w3;
                        }
                        tap += 4;
                    }
                    while tap < weights.len() {
                        let w32 = weights[tap] as i32;
                        if w32 != 0 {
                            let s = ((start + tap) & ring_mask) * row_bytes + col;
                            let srow = &ring[s..s + n];
                            for (a, &byte) in acc.iter_mut().zip(srow) {
                                *a += i32::from(byte) * w32;
                            }
                        }
                        tap += 1;
                    }
                    for (dst, &sum) in drow[col..col + n].iter_mut().zip(acc.iter()) {
                        *dst = (sum >> y_shift).clamp(0, 255) as u8;
                    }
                    col += n;
                }
            } else {
                let mut col = 0;
                while col < row_bytes {
                    let n = (row_bytes - col).min(TILE);
                    let acc = &mut acc64[..n];
                    acc.fill(y_half);
                    let mut tap = 0usize;
                    while tap + 4 <= weights.len() {
                        let w0 = weights[tap];
                        let w1 = weights[tap + 1];
                        let w2 = weights[tap + 2];
                        let w3 = weights[tap + 3];
                        let s0 = ((start + tap) & ring_mask) * row_bytes + col;
                        let s1 = ((start + tap + 1) & ring_mask) * row_bytes + col;
                        let s2 = ((start + tap + 2) & ring_mask) * row_bytes + col;
                        let s3 = ((start + tap + 3) & ring_mask) * row_bytes + col;
                        let r0 = &ring[s0..s0 + n];
                        let r1 = &ring[s1..s1 + n];
                        let r2 = &ring[s2..s2 + n];
                        let r3 = &ring[s3..s3 + n];
                        for i in 0..n {
                            acc[i] += i64::from(r0[i]) * w0
                                + i64::from(r1[i]) * w1
                                + i64::from(r2[i]) * w2
                                + i64::from(r3[i]) * w3;
                        }
                        tap += 4;
                    }
                    while tap < weights.len() {
                        let weight = weights[tap];
                        if weight != 0 {
                            let s = ((start + tap) & ring_mask) * row_bytes + col;
                            let srow = &ring[s..s + n];
                            for (a, &byte) in acc.iter_mut().zip(srow) {
                                *a += i64::from(byte) * weight;
                            }
                        }
                        tap += 1;
                    }
                    for (dst, &sum) in drow[col..col + n].iter_mut().zip(acc.iter()) {
                        *dst = (sum >> y_shift).clamp(0, 255) as u8;
                    }
                    col += n;
                }
            }
        }
    };
    let threads = vision_threads(dh.saturating_mul(dw).max(sh.saturating_mul(dw))).min(dh.max(1));
    if threads <= 1 {
        run_band(0, &mut out);
    } else {
        let rows_per = dh.div_ceil(threads);
        std::thread::scope(|scope| {
            for (band_idx, dst_band) in out.chunks_mut(rows_per * row_bytes).enumerate() {
                let row_start = band_idx * rows_per;
                scope.spawn(move || run_band(row_start, dst_band));
            }
        });
    }
    out
}

/// Contain-fit an RGB8 image into `dw x dh`, centred on the process's 127-gray
/// canvas, which is the row-major front end's padding rule.
pub(super) fn pad_rgb8(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let source_ratio = sw as f64 / sh as f64;
    let target_ratio = dw as f64 / dh as f64;
    let (fit_w, fit_h) = if source_ratio > target_ratio {
        (dw, (dw as f64 / source_ratio).round_ties_even() as usize)
    } else {
        ((dh as f64 * source_ratio).round_ties_even() as usize, dh)
    };
    let fitted = resample_rgb8(src, sw, sh, fit_w.max(1), fit_h.max(1));
    let mut pixels = vec![127u8; dw * dh * 3];
    let left = ((dw - fit_w) as f64 / 2.0).round_ties_even() as usize;
    let top = ((dh - fit_h) as f64 / 2.0).round_ties_even() as usize;
    for row in 0..fit_h.min(dh) {
        let start = ((top + row) * dw + left) * 3;
        let end = start + fit_w.min(dw - left) * 3;
        if end > pixels.len() {
            break;
        }
        let source = &fitted[row * fit_w * 3..(row + 1) * fit_w * 3];
        pixels[start..end].copy_from_slice(&source[..end - start]);
    }
    pixels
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

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::Digest as _;

    /// The measured taps of a single white pixel: (0.964, 0.727, 0.386, 0.0895).
    #[test]
    fn round_clamped_u8_matches_clamp_round_at_every_half_boundary() {
        let reference = |v: f64| v.clamp(0.0, 255.0).round() as u8;
        for n in 0..=255 {
            let base = n as f64;
            for sample in [
                base.next_down(),
                base,
                base.next_up(),
                (base + 0.5).next_down(),
                base + 0.5,
                (base + 0.5).next_up(),
            ] {
                assert_eq!(
                    round_clamped_u8(sample),
                    reference(sample),
                    "sample={sample:?} (bits={:#x})",
                    sample.to_bits()
                );
            }
        }
        for edge in [
            f64::NEG_INFINITY,
            -1e9,
            -1.0,
            -0.5,
            -0.0,
            0.0,
            255.5,
            1e9,
            f64::INFINITY,
            f64::NAN,
        ] {
            assert_eq!(round_clamped_u8(edge), reference(edge), "edge={edge:?}");
        }
    }

    #[test]
    fn catmull_rom_matches_the_measured_taps() {
        let taps: Vec<f64> = [0.125f64, 0.375, 0.625, 0.875]
            .iter()
            .map(|d| cubic(*d) / cubic(0.125))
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

    #[test]
    fn siglip_refuses_an_empty_or_partial_patch_grid() {
        for (side, patch) in [(13, 14), (15, 14), (0, 14), (14, 0)] {
            let profile = Siglip {
                side,
                patch,
                ..Siglip::default()
            };
            assert!(preprocess_siglip(&[1, 2, 3], 1, 1, profile).is_err());
        }
    }

    #[test]
    fn siglip_identity_resize_packs_every_source_pixel_at_its_patch_position() {
        // Exercise one patch and a multi-row grid with a short final band
        // when the processor splits its patch rows among workers.
        let patch = 14;
        for grid in [1, 19] {
            let side = grid * patch;
            let src = rgb(side, side, |x, y| [x as u8, y as u8, (x + 3 * y) as u8]);
            let profile = Siglip {
                side,
                patch,
                patches_per_feature: 1,
                ..Siglip::default()
            };
            let v = preprocess_siglip(&src, side, side, profile).unwrap();
            assert_eq!(v.pixel_values.len(), src.len());
            assert_eq!(v.position_ids.len(), 2 * grid * grid);
            for (p, pos) in v.position_ids.chunks_exact(2).enumerate() {
                assert_eq!(pos, &[(p % grid) as i64, (p / grid) as i64]);
            }
            for (i, px) in src.chunks_exact(3).enumerate() {
                let (x, y) = (i % side, i / side);
                let p = (y / patch) * grid + x / patch;
                let offset = (y % patch) * patch + x % patch;
                for (c, &byte) in px.iter().enumerate() {
                    let index = (3 * p + c) * patch * patch + offset;
                    let expected = ((f64::from(byte) / 255.0 - 0.5) / 0.5) as f32;
                    assert_eq!(v.pixel_values[index], expected, "({x},{y}) channel {c}");
                }
            }
        }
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

    /// Which front end produced a recorded staging.
    #[derive(Clone, Copy)]
    enum FrontEnd {
        Qwen,
        Gemma,
        Unified,
        Siglip,
    }

    /// A recorded input image. The pixels are generated here; the digests that
    /// pin them are not.
    fn recorded_pixels(name: &str) -> (usize, usize, Vec<u8>) {
        match name {
            "solid64" => (64, 64, rgb(64, 64, |_, _| [10, 20, 30])),
            "gradient300x200" => (
                300,
                200,
                rgb(300, 200, |x, y| {
                    [
                        (x % 256) as u8,
                        (y % 256) as u8,
                        ((x * 3 + y * 5) % 256) as u8,
                    ]
                }),
            ),
            "checker100x64" => (
                100,
                64,
                rgb(100, 64, |x, y| {
                    if x < 3 || y < 3 || x >= 97 || y >= 61 {
                        [128, 128, 128]
                    } else if ((x / 7) + (y / 7)) % 2 == 0 {
                        [255, 0, 0]
                    } else {
                        [0, 0, 255]
                    }
                }),
            ),
            "odd97x43" => (
                97,
                43,
                rgb(97, 43, |x, y| {
                    [
                        ((x * 2) % 256) as u8,
                        ((y * 3) % 256) as u8,
                        ((x ^ y) % 256) as u8,
                    ]
                }),
            ),
            "wide520x240" => (
                520,
                240,
                rgb(520, 240, |x, y| {
                    [
                        ((x * 5 + y * 2) % 251) as u8,
                        ((x * 3) % 253) as u8,
                        ((y * 7) % 249) as u8,
                    ]
                }),
            ),
            other => panic!("unknown recorded fixture {other}"),
        }
    }

    /// One recorded staging: the front end, the input it read and every output
    /// field that a wrong tap, rounding rule, channel order or patch order
    /// would change.
    struct RecordedStaging {
        name: &'static str,
        fixture: &'static str,
        front_end: FrontEnd,
        width: usize,
        height: usize,
        patches: u32,
        tokens: u32,
        published: u32,
        cu_seqlens: [i32; 2],
        pixel_sha: &'static str,
        position_sha: &'static str,
        interpolation_sha: &'static str,
        weights_sha: &'static str,
        merge_sha: &'static str,
    }

    #[test]
    fn recorded_front_end_staging_is_reproduced_byte_for_byte() {
        const EMPTY: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
        const ZERO_INDICES: &str =
            "9e11e77b54140574e3ef38e59f8c8ab54a313cae299ec8becab238195f5f7757";
        const ZERO_WEIGHTS: &str =
            "7a33b1b4b33685ece57f009d16f1ec1cddc9406803f4f93cf039be7b35f89beb";
        let cases = [
            RecordedStaging {
                name: "qwen_solid64",
                fixture: "solid64",
                front_end: FrontEnd::Qwen,
                width: 256,
                height: 256,
                patches: 256,
                tokens: 64,
                published: 64,
                cu_seqlens: [0, 256],
                pixel_sha: "0bc4e6ad9f972085c3f6a915d00aeb16c6f45cc866a966e40e1ce1fdc5f5d1ae",
                position_sha: "1e1d23e811f3ea0c37f7b1e7d06e4cde76b1ff539e082899097d3855d1e02e16",
                interpolation_sha:
                    "8ec2a732a93618ffe8faf3eaa21e22319909a45c1d7db5da31196cd9a852b514",
                weights_sha: "e115a98a3fc37defe2b405e58b6075970225f457022f65e2e10c88ec2ba7a77f",
                merge_sha: EMPTY,
            },
            RecordedStaging {
                name: "qwen_gradient300x200",
                fixture: "gradient300x200",
                front_end: FrontEnd::Qwen,
                width: 320,
                height: 224,
                patches: 280,
                tokens: 70,
                published: 70,
                cu_seqlens: [0, 280],
                pixel_sha: "d5f3aa2165ffca2dfbb4d4b7307518b8c4aec088fa0c034c19c4a12e60896bf2",
                position_sha: "34bdc852ea83b45c14736204558e4580ebb55b2f015d0599aced9eeced967aa0",
                interpolation_sha:
                    "f94e9848c005d5705b11f69a6793ef06c6754451613ed47a389fb9165102f37d",
                weights_sha: "c2867690a25842dbe9ae4e6df003f3145ec9fb458c3f3233dc55a3d5d87d1bdf",
                merge_sha: EMPTY,
            },
            RecordedStaging {
                name: "qwen_odd97x43",
                fixture: "odd97x43",
                front_end: FrontEnd::Qwen,
                width: 416,
                height: 192,
                patches: 312,
                tokens: 78,
                published: 78,
                cu_seqlens: [0, 312],
                pixel_sha: "5af2f818d46b1eec71cdc19d12011b65a3f829b272b460f530c2eb2aae86eb1e",
                position_sha: "16251a7778d89b961360e201570be38121b6b714ab897324aabcca809546f4c1",
                interpolation_sha:
                    "5274446996fa258e7779cbf5bba6145bb02cad2cbcd6eb90075f86cf7eb663f6",
                weights_sha: "1975d195243dd41a82ec654534409e1cbca5417d1af44c5c77164c0df95f8aed",
                merge_sha: EMPTY,
            },
            RecordedStaging {
                name: "gemma4_solid64",
                fixture: "solid64",
                front_end: FrontEnd::Gemma,
                width: 64,
                height: 64,
                patches: 16,
                tokens: 2,
                published: 1,
                cu_seqlens: [0, 16],
                pixel_sha: "8e7a25e6666c8e9bf9c27443fd8470efb86e2eda5164525a3396480fbb8ae879",
                position_sha: "00147e3298fbc257f0d32720402f80eefab6499d90bb278f827e3892f45c0211",
                interpolation_sha: ZERO_INDICES,
                weights_sha: ZERO_WEIGHTS,
                merge_sha: EMPTY,
            },
            RecordedStaging {
                name: "gemma4_checker100x64",
                fixture: "checker100x64",
                front_end: FrontEnd::Gemma,
                width: 96,
                height: 64,
                patches: 24,
                tokens: 3,
                published: 2,
                cu_seqlens: [0, 24],
                pixel_sha: "85e9bbf4397f82d9d52f8e7d79a63225eef3d22474cd4cb98f0e5d8b9f861e92",
                position_sha: "ada0cba2131a5dfe7c0409f8c5789c39dd2cb5824b7a73ef688c664f18b7e318",
                interpolation_sha: ZERO_INDICES,
                weights_sha: ZERO_WEIGHTS,
                merge_sha: EMPTY,
            },
            RecordedStaging {
                name: "gemma4_odd97x43",
                fixture: "odd97x43",
                front_end: FrontEnd::Gemma,
                width: 96,
                height: 32,
                patches: 12,
                tokens: 2,
                published: 1,
                cu_seqlens: [0, 12],
                pixel_sha: "5e2a8233567be933d971c8fa70b9ffd63e5fe38d3f7efcaebd9d2f97b332cdca",
                position_sha: "a761b26e2b9bd0448840fad4f106acd3ad832fd861f5100c5d395769f6de4f3e",
                interpolation_sha: ZERO_INDICES,
                weights_sha: ZERO_WEIGHTS,
                merge_sha: EMPTY,
            },
            RecordedStaging {
                name: "unified_solid64",
                fixture: "solid64",
                front_end: FrontEnd::Unified,
                width: 48,
                height: 48,
                patches: 280,
                tokens: 280,
                published: 280,
                cu_seqlens: [0, 280],
                pixel_sha: "4cd1c1cdeab155b0b95e1b633fcdc868618f74151aa109a99efac0ad6dbc2d47",
                position_sha: "d7f451b3e08a50b6a26666e076d5a51dc91123e8659f0b8bf14024de68e9c204",
                interpolation_sha:
                    "084adc780830e1e40b9695f67d43023b43130192e607f9d40dea9b11a990339d",
                weights_sha: "214eb17dab9f7f122e8a491c38647166a4a8400e904afa5e8bb4913e67767d1e",
                merge_sha: EMPTY,
            },
            RecordedStaging {
                name: "unified_gradient300x200",
                fixture: "gradient300x200",
                front_end: FrontEnd::Unified,
                width: 288,
                height: 192,
                patches: 280,
                tokens: 280,
                published: 280,
                cu_seqlens: [0, 280],
                pixel_sha: "f12bdafadeca19569e35718f468930aaf39cf9d2a1de6b13d3744b6532fde1c7",
                position_sha: "ead4da675632fda800d1e807da9622bfc814d692b90bdced9076c9f4240ab084",
                interpolation_sha:
                    "084adc780830e1e40b9695f67d43023b43130192e607f9d40dea9b11a990339d",
                weights_sha: "214eb17dab9f7f122e8a491c38647166a4a8400e904afa5e8bb4913e67767d1e",
                merge_sha: EMPTY,
            },
            RecordedStaging {
                name: "unified_wide520x240",
                fixture: "wide520x240",
                front_end: FrontEnd::Unified,
                width: 480,
                height: 240,
                patches: 280,
                tokens: 280,
                published: 280,
                cu_seqlens: [0, 280],
                pixel_sha: "7c73f944171e219030c477385192b69f663b7a854d3467e92119fb8955b09891",
                position_sha: "0edfc474331907c117a64b18c14f1a6b7a26c206ea6786d27f4b18c9d3d9faf7",
                interpolation_sha:
                    "084adc780830e1e40b9695f67d43023b43130192e607f9d40dea9b11a990339d",
                weights_sha: "214eb17dab9f7f122e8a491c38647166a4a8400e904afa5e8bb4913e67767d1e",
                merge_sha: EMPTY,
            },
            RecordedStaging {
                name: "siglip_solid64",
                fixture: "solid64",
                front_end: FrontEnd::Siglip,
                width: 896,
                height: 896,
                patches: 4096,
                tokens: 256,
                published: 256,
                cu_seqlens: [0, 4096],
                pixel_sha: "21312b14e4f1638f3fb931b12bf6be305ee043388ffe793a746e7f0fbdc9ace8",
                position_sha: "97e5cb20fe31390e20ceaa8743a0ba6cf6d9afdad51635d7d7e99e4409c256ee",
                interpolation_sha:
                    "fa43239bcee7b97ca62f007cc68487560a39e19f74f3dde7486db3f98df8e471",
                weights_sha: "de2f256064a0af797747c2b97505dc0b9f3df0de4f489eac731c23ae9ca9cc31",
                merge_sha: EMPTY,
            },
            RecordedStaging {
                name: "siglip_gradient300x200",
                fixture: "gradient300x200",
                front_end: FrontEnd::Siglip,
                width: 896,
                height: 896,
                patches: 4096,
                tokens: 256,
                published: 256,
                cu_seqlens: [0, 4096],
                pixel_sha: "75f02ed2ae1607e90249ccf859428fda65424cc6cca87d3e07dd3eba89e1193a",
                position_sha: "97e5cb20fe31390e20ceaa8743a0ba6cf6d9afdad51635d7d7e99e4409c256ee",
                interpolation_sha:
                    "fa43239bcee7b97ca62f007cc68487560a39e19f74f3dde7486db3f98df8e471",
                weights_sha: "de2f256064a0af797747c2b97505dc0b9f3df0de4f489eac731c23ae9ca9cc31",
                merge_sha: EMPTY,
            },
            RecordedStaging {
                name: "siglip_odd97x43",
                fixture: "odd97x43",
                front_end: FrontEnd::Siglip,
                width: 896,
                height: 896,
                patches: 4096,
                tokens: 256,
                published: 256,
                cu_seqlens: [0, 4096],
                pixel_sha: "013ecdc3b6406e519efac6544b1110de1763f15bf042d7ca6506baa157739842",
                position_sha: "97e5cb20fe31390e20ceaa8743a0ba6cf6d9afdad51635d7d7e99e4409c256ee",
                interpolation_sha:
                    "fa43239bcee7b97ca62f007cc68487560a39e19f74f3dde7486db3f98df8e471",
                weights_sha: "de2f256064a0af797747c2b97505dc0b9f3df0de4f489eac731c23ae9ca9cc31",
                merge_sha: EMPTY,
            },
        ];
        let gemma = Gemma4::default();
        let unified = Gemma4 {
            patch: 48,
            pool: 1,
            max_soft_tokens: 280,
        };
        let siglip = Siglip::default();
        for case in cases {
            let (sw, sh, pixels) = recorded_pixels(case.fixture);
            let image = match case.front_end {
                FrontEnd::Qwen => preprocess(&pixels, sw, sh, 65_536, 16_777_216).expect(case.name),
                FrontEnd::Gemma => {
                    preprocess_gemma4(&pixels, sw, sh, gemma, 4104).expect(case.name)
                }
                FrontEnd::Unified => {
                    preprocess_gemma4(&pixels, sw, sh, unified, 8).expect(case.name)
                }
                FrontEnd::Siglip => preprocess_siglip(&pixels, sw, sh, siglip).expect(case.name),
            };
            assert_eq!(
                (
                    image.width,
                    image.height,
                    image.num_patches,
                    image.image_tokens,
                    image.published_features,
                    image.cu_seqlens,
                ),
                (
                    case.width,
                    case.height,
                    case.patches,
                    case.tokens,
                    case.published,
                    case.cu_seqlens,
                ),
                "{}: geometry",
                case.name
            );
            assert_eq!(
                sha_f32(&image.pixel_values),
                case.pixel_sha,
                "{}: pixels",
                case.name
            );
            assert_eq!(
                sha_i64(&image.position_ids),
                case.position_sha,
                "{}: positions",
                case.name
            );
            assert_eq!(
                sha_i64(&image.interpolation_indices),
                case.interpolation_sha,
                "{}: interpolation indices",
                case.name
            );
            assert_eq!(
                sha_f32(&image.interpolation_weights),
                case.weights_sha,
                "{}: interpolation weights",
                case.name
            );
            assert_eq!(
                sha_i32(&image.merge_indices),
                case.merge_sha,
                "{}: merge indices",
                case.name
            );
        }
    }

    /// Both profiles normalise their weights, so a constant field survives any
    /// resize unchanged. A wrong tap range or a dropped renormalisation shows
    /// up here as well as in the recorded digests.
    #[test]
    fn resamplers_preserve_a_constant_field() {
        for (sw, sh, dw, dh) in [
            (64, 64, 256, 256),
            (520, 240, 512, 256),
            (300, 200, 320, 224),
            (896, 896, 96, 96),
        ] {
            let source = vec![77u8; sw * sh * 3];
            for plane in resample_planes(&source, sw, sh, dw, dh) {
                assert!(
                    plane.iter().all(|value| (*value - 77.0).abs() < 1e-9),
                    "{sw}x{sh} -> {dw}x{dh}"
                );
            }
            assert!(
                resample_rgb8(&source, sw, sh, dw, dh)
                    .iter()
                    .all(|value| *value == 77),
                "{sw}x{sh} -> {dw}x{dh}"
            );
        }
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

    /// A reference harness ran the official `deepseek_row_major` geometry and
    /// packer on these RGB fixtures. The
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

    #[test]
    fn fused_detail_ring_and_row_major_ring_match_reference_two_pass_bit_for_bit() {
        fn synth(w: usize, h: usize, seed: u32) -> Vec<u8> {
            let mut out = vec![0u8; w * h * 3];
            let mut s = seed;
            for b in &mut out {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *b = (s >> 24) as u8;
            }
            out
        }
        // Reference two-pass `Profile::Detail` resampler matching the original
        // interleaved horizontal + vertical passes exactly.
        fn ref_resample_planes(
            rgb: &[u8],
            sw: usize,
            sh: usize,
            dw: usize,
            dh: usize,
        ) -> [Vec<f64>; 3] {
            let x = Axis::plan(sw, dw, Profile::Detail);
            let y = Axis::plan(sh, dh, Profile::Detail);
            let xw = x.float_weights();
            let yw = y.float_weights();
            let mut horiz = vec![0u8; sh * dw * 3];
            for row in 0..sh {
                for out in 0..dw {
                    let start = x.start[out] as usize;
                    let len = x.len[out] as usize;
                    let w = &xw[out * x.cap..out * x.cap + len];
                    let (mut r, mut g, mut b) = (0.0f64, 0.0f64, 0.0f64);
                    for (t, &wt) in w.iter().enumerate() {
                        let off = (row * sw + start + t) * 3;
                        r += f64::from(rgb[off]) * wt;
                        g += f64::from(rgb[off + 1]) * wt;
                        b += f64::from(rgb[off + 2]) * wt;
                    }
                    let dst = (row * dw + out) * 3;
                    horiz[dst] = round_clamped_u8(r);
                    horiz[dst + 1] = round_clamped_u8(g);
                    horiz[dst + 2] = round_clamped_u8(b);
                }
            }
            let mut p0 = vec![0.0f64; dw * dh];
            let mut p1 = vec![0.0f64; dw * dh];
            let mut p2 = vec![0.0f64; dw * dh];
            for out_y in 0..dh {
                let start = y.start[out_y] as usize;
                let len = y.len[out_y] as usize;
                let w = &yw[out_y * y.cap..out_y * y.cap + len];
                for (t, &wt) in w.iter().enumerate() {
                    for out_x in 0..dw {
                        let off = ((start + t) * dw + out_x) * 3;
                        let dst = out_y * dw + out_x;
                        p0[dst] += f64::from(horiz[off]) * wt;
                        p1[dst] += f64::from(horiz[off + 1]) * wt;
                        p2[dst] += f64::from(horiz[off + 2]) * wt;
                    }
                }
            }
            [p0, p1, p2]
        }

        // Cover upscaling, moderate downscaling, heavy >4x vertical skip
        // downscaling (skips unused source rows), odd dimensions, and
        // multi-threaded sizes (>= 65,536 pixels).
        for &(sw, sh, dw, dh, seed) in &[
            (17, 13, 48, 32, 0x1111_2222),
            (131, 271, 48, 32, 0x2222_3333),
            (321, 257, 256, 256, 0x3333_4444),
            (413, 307, 192, 160, 0x4444_5555),
        ] {
            let img = synth(sw, sh, seed);
            let got = resample_planes(&img, sw, sh, dw, dh);
            let want = ref_resample_planes(&img, sw, sh, dw, dh);
            for c in 0..3 {
                assert_eq!(got[c].len(), want[c].len());
                for (i, (a, b)) in got[c].iter().zip(&want[c]).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "resample_planes {sw}x{sh}->{dw}x{dh} c={c} idx={i}: {a} vs {b}"
                    );
                }
            }

            // Fused `resample_rgb8` must be byte-identical to separate
            // `resample_y(&resample_x(...))`.
            let got_rgb = resample_rgb8(&img, sw, sh, dw, dh);
            let mid = resample_x(&img, sw, sh, dw);
            let want_rgb = resample_y(&mid, dw, sh, dh);
            assert_eq!(
                got_rgb, want_rgb,
                "fused resample_rgb8 mismatch for {sw}x{sh}->{dw}x{dh}"
            );
        }

        // Verify fused `preprocess_gemma4` and `preprocess_siglip` (both power-
        // of-two `std = 0.5` and non-power-of-two `std = 0.229`) match
        // `resample_planes` bit-for-bit.
        let img = synth(311, 277, 0x5555_6666);
        let g4 = Gemma4 {
            patch: 16,
            pool: 3,
            max_soft_tokens: 32,
        };
        let (dw, dh) = g4.target_size(311, 277);
        let planes = ref_resample_planes(&img, 311, 277, dw, dh);
        let out_g4 = preprocess_gemma4(&img, 311, 277, g4, 288).unwrap();
        let pw = dw / g4.patch;
        let ph = dh / g4.patch;
        for py in 0..ph {
            for px in 0..pw {
                let p_idx = py * pw + px;
                for dy in 0..g4.patch {
                    for dx in 0..g4.patch {
                        let src_i = (py * g4.patch + dy) * dw + px * g4.patch + dx;
                        let dst_i = p_idx * (g4.patch * g4.patch * 3) + (dy * g4.patch + dx) * 3;
                        assert_eq!(
                            out_g4.pixel_values[dst_i].to_bits(),
                            ((planes[0][src_i] / 255.0) as f32).to_bits()
                        );
                        assert_eq!(
                            out_g4.pixel_values[dst_i + 1].to_bits(),
                            ((planes[1][src_i] / 255.0) as f32).to_bits()
                        );
                        assert_eq!(
                            out_g4.pixel_values[dst_i + 2].to_bits(),
                            ((planes[2][src_i] / 255.0) as f32).to_bits()
                        );
                    }
                }
            }
        }

        for std in [0.5, 0.229] {
            let sig = Siglip {
                side: 112,
                patch: 14,
                patches_per_feature: 16,
                mean: 0.485,
                std,
            };
            let planes = ref_resample_planes(&img, 311, 277, sig.side, sig.side);
            let out_sig = preprocess_siglip(&img, 311, 277, sig).unwrap();
            let grid = sig.side / sig.patch;
            let plane_floats = sig.patch * sig.patch;
            for py in 0..grid {
                for px in 0..grid {
                    let p_base = (py * grid + px) * 3 * plane_floats;
                    for (c, plane) in planes.iter().enumerate() {
                        for dy in 0..sig.patch {
                            for dx in 0..sig.patch {
                                let src_i = (py * sig.patch + dy) * sig.side + px * sig.patch + dx;
                                let want = ((plane[src_i] / 255.0 - sig.mean) / sig.std) as f32;
                                let got = out_sig.pixel_values
                                    [p_base + c * plane_floats + dy * sig.patch + dx];
                                assert_eq!(got.to_bits(), want.to_bits(), "siglip std={std} c={c}");
                            }
                        }
                    }
                }
            }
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

    let x_axis = Axis::plan(sw, dw, Profile::Detail);
    let y_axis = Axis::plan(sh, dh, Profile::Detail);
    let x_weights = x_axis.float_weights();
    let y_weights = y_axis.float_weights();
    let src_stride = sw * 3;

    let patch_dim = patch * patch * 3;
    let mut pixel_values = vec![0.0f32; capacity * patch_dim];
    let mut position_ids = vec![-1i64; capacity * 2];
    let live_floats = patches * patch_dim;
    let live_pos = patches * 2;
    let row_floats = pw * patch_dim;
    let row_pos = pw * 2;
    let run_band = |py_start: usize, px_band: &mut [f32], pos_band: &mut [i64]| {
        let mut ring = DetailRowRing::new(y_axis.cap, dw);
        let mut v0 = vec![0.0f64; dw];
        let mut v1 = vec![0.0f64; dw];
        let mut v2 = vec![0.0f64; dw];
        for (local_py, (px_row, id_row)) in px_band
            .chunks_exact_mut(row_floats)
            .zip(pos_band.chunks_exact_mut(row_pos))
            .enumerate()
        {
            let py = py_start + local_py;
            for (px, pos_dst) in id_row.chunks_exact_mut(2).enumerate() {
                pos_dst[0] = px as i64;
                pos_dst[1] = py as i64;
            }
            for dy in 0..patch {
                let out_y = py * patch + dy;
                ring.eval_row(
                    rgb, src_stride, &x_axis, x_weights, &y_axis, y_weights, out_y, &mut v0,
                    &mut v1, &mut v2,
                );
                let dy_off = dy * patch * 3;
                for (px, patch_dst) in px_row.chunks_exact_mut(patch_dim).enumerate() {
                    let x0 = px * patch;
                    let dst_row = &mut patch_dst[dy_off..dy_off + patch * 3];
                    let r_row = &v0[x0..x0 + patch];
                    let g_row = &v1[x0..x0 + patch];
                    let b_row = &v2[x0..x0 + patch];
                    for (dst_px, ((&r, &g), &b)) in dst_row
                        .chunks_exact_mut(3)
                        .zip(r_row.iter().zip(g_row).zip(b_row))
                    {
                        // The processor patches HWC: within a patch the order is
                        // (dy, dx, channel), not channel-major.
                        dst_px[0] = (r / 255.0) as f32;
                        dst_px[1] = (g / 255.0) as f32;
                        dst_px[2] = (b / 255.0) as f32;
                    }
                }
            }
        }
    };
    let threads = vision_threads(dw.saturating_mul(dh).max(sh.saturating_mul(dw))).min(ph.max(1));
    if threads <= 1 {
        run_band(
            0,
            &mut pixel_values[..live_floats],
            &mut position_ids[..live_pos],
        );
    } else {
        let per = ph.div_ceil(threads);
        std::thread::scope(|scope| {
            for (band_idx, (px_band, pos_band)) in pixel_values[..live_floats]
                .chunks_mut(per * row_floats)
                .zip(position_ids[..live_pos].chunks_mut(per * row_pos))
                .enumerate()
            {
                let py_start = band_idx * per;
                scope.spawn(move || run_band(py_start, px_band, pos_band));
            }
        });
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
    if side == 0 || g.patch == 0 || !side.is_multiple_of(g.patch) {
        return Err(Error::Container(format!(
            "SigLIP needs a non-empty grid of whole patches (side {side}, patch {})",
            g.patch
        )));
    }
    let x_axis = Axis::plan(sw, side, Profile::Detail);
    let y_axis = Axis::plan(sh, side, Profile::Detail);
    let x_weights = x_axis.float_weights();
    let y_weights = y_axis.float_weights();
    let src_stride = sw * 3;
    let per_patch = 3 * g.patch * g.patch;
    let plane_floats = g.patch * g.patch;
    let grid = side / g.patch;
    let patches = grid * grid;
    let mut pixel_values = vec![0.0f32; patches * per_patch];
    let mut position_ids = vec![0i64; patches * 2];
    let row_floats = grid * per_patch;
    let row_pos = grid * 2;
    // A positive normal power-of-two `g.std` (e.g. Gemma's `0.5`) divides
    // bit-identically by multiplying by its exact reciprocal (`2.0`).
    let inv_std = if g.std > 0.0 && g.std.is_normal() && (g.std.to_bits() & ((1u64 << 52) - 1)) == 0
    {
        Some(1.0 / g.std)
    } else {
        None
    };
    let run_band = |py_start: usize, px_band: &mut [f32], pos_band: &mut [i64]| {
        let mut ring = DetailRowRing::new(y_axis.cap, side);
        let mut v0 = vec![0.0f64; side];
        let mut v1 = vec![0.0f64; side];
        let mut v2 = vec![0.0f64; side];
        for (local_py, (px_row, id_row)) in px_band
            .chunks_exact_mut(row_floats)
            .zip(pos_band.chunks_exact_mut(row_pos))
            .enumerate()
        {
            let py = py_start + local_py;
            for (px, pos_dst) in id_row.chunks_exact_mut(2).enumerate() {
                pos_dst[0] = px as i64;
                pos_dst[1] = py as i64;
            }
            for y in 0..g.patch {
                let out_y = py * g.patch + y;
                ring.eval_row(
                    rgb, src_stride, &x_axis, x_weights, &y_axis, y_weights, out_y, &mut v0,
                    &mut v1, &mut v2,
                );
                let y_off = y * g.patch;
                if let Some(inv) = inv_std {
                    for (px, patch_dst) in px_row.chunks_exact_mut(per_patch).enumerate() {
                        let x0 = px * g.patch;
                        let (c0, rest) = patch_dst.split_at_mut(plane_floats);
                        let (c1, c2) = rest.split_at_mut(plane_floats);
                        for (dst, &v) in c0[y_off..y_off + g.patch]
                            .iter_mut()
                            .zip(&v0[x0..x0 + g.patch])
                        {
                            *dst = ((v / 255.0 - g.mean) * inv) as f32;
                        }
                        for (dst, &v) in c1[y_off..y_off + g.patch]
                            .iter_mut()
                            .zip(&v1[x0..x0 + g.patch])
                        {
                            *dst = ((v / 255.0 - g.mean) * inv) as f32;
                        }
                        for (dst, &v) in c2[y_off..y_off + g.patch]
                            .iter_mut()
                            .zip(&v2[x0..x0 + g.patch])
                        {
                            *dst = ((v / 255.0 - g.mean) * inv) as f32;
                        }
                    }
                } else {
                    for (px, patch_dst) in px_row.chunks_exact_mut(per_patch).enumerate() {
                        let x0 = px * g.patch;
                        let (c0, rest) = patch_dst.split_at_mut(plane_floats);
                        let (c1, c2) = rest.split_at_mut(plane_floats);
                        for (dst, &v) in c0[y_off..y_off + g.patch]
                            .iter_mut()
                            .zip(&v0[x0..x0 + g.patch])
                        {
                            *dst = ((v / 255.0 - g.mean) / g.std) as f32;
                        }
                        for (dst, &v) in c1[y_off..y_off + g.patch]
                            .iter_mut()
                            .zip(&v1[x0..x0 + g.patch])
                        {
                            *dst = ((v / 255.0 - g.mean) / g.std) as f32;
                        }
                        for (dst, &v) in c2[y_off..y_off + g.patch]
                            .iter_mut()
                            .zip(&v2[x0..x0 + g.patch])
                        {
                            *dst = ((v / 255.0 - g.mean) / g.std) as f32;
                        }
                    }
                }
            }
        }
    };
    let threads =
        vision_threads(side.saturating_mul(side).max(sh.saturating_mul(side))).min(grid.max(1));
    if threads <= 1 {
        run_band(0, &mut pixel_values, &mut position_ids);
    } else {
        let per = grid.div_ceil(threads);
        std::thread::scope(|scope| {
            for (band_idx, (px_band, pos_band)) in pixel_values
                .chunks_mut(per * row_floats)
                .zip(position_ids.chunks_mut(per * row_pos))
                .enumerate()
            {
                let py_start = band_idx * per;
                scope.spawn(move || run_band(py_start, px_band, pos_band));
            }
        });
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
