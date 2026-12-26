//! Image preprocessing: source RGB -> the vision graph's staged inputs.
//!
//! Derived from the package's own contract (`flare inspect --json`, `vision`) and
//! from captured `vision_pixel_values` for probe images (docs/23).
//!
//! The separable resampler below is Ember's own: one axis planner, two
//! arithmetic profiles (docs/1070-vision-resampler.md). The staging layouts
//! it feeds are the publisher's; the recorded buffers in the tests pin them.
//!
//! ```text
//! min_pixels 65536        -> a 64x64 image is resized to 256x256 (256 patches of 16x16)
//! patches_per_feature 4   -> 2x2 merge, so 256 patches become 64 image tokens
//! position_side 48        -> the positional table the interpolation indices address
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
use std::mem::MaybeUninit;

mod bounds;
mod facts;
mod simd;
#[cfg(test)]
mod wave2_tests;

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
    identity: bool,
    weights: Weights,
}

impl Axis {
    /// Lay out one axis. `output` samples are taken from `input`; every output
    /// sample sees the same number of candidate taps (`cap`), and the weight
    /// vector is padded to that stride.
    fn plan(input: usize, output: usize, profile: Profile) -> Self {
        debug_assert!(input > 0 && output > 0);
        let identity = input == output;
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
            Profile::Detail => {
                // Trim exact `+0.0` leading and trailing float taps. Because
                // accumulators start at `+0.0` and inputs are non-negative u8,
                // `+0.0` products never change value or sign bit (0.0 ULP).
                for index in 0..output {
                    let base = index * cap;
                    let mut n = len[index] as usize;
                    let mut lead = 0usize;
                    while lead < n && float[base + lead].to_bits() == 0 {
                        lead += 1;
                    }
                    while n > lead && float[base + n - 1].to_bits() == 0 {
                        n -= 1;
                    }
                    if lead > 0 {
                        float.copy_within(base + lead..base + n, base);
                        start[index] += lead as u32;
                    }
                    len[index] = (n - lead) as u32;
                }
                Weights::Float(float)
            }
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
            identity,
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

    /// Maximum exclusive source index needed by output rows `row_start..row_end`.
    fn band_max_src(&self, row_start: usize, row_end: usize) -> usize {
        if row_start >= row_end {
            return 0;
        }
        let last = row_end - 1;
        (self.start[last] as usize) + (self.len[last] as usize)
    }
}

/// Bit-exact equivalent of `v.clamp(0.0, 255.0).round() as u8` without a
/// `libm::round` call or branch mispredicts. For `v >= 0.5`, every half-integer
/// `n + 0.5` and its predecessor `n + 0.5 - ULP` stay in the same exponent
/// binade as `n + 1 - ULP`, so `(v + 0.5)` has zero rounding error at every
/// boundary in `[0.5, 254.5)`.
#[inline(always)]
fn round_clamped_u8(v: f64) -> u8 {
    let x = if v >= 0.5 { v + 0.5 } else { 0.0 };
    let x = if x >= 255.0 { 255.0 } else { x };
    x as u8
}

/// Deinterleave one RGB8 row into three contiguous planar byte rows.
#[cfg(test)]
#[inline]
fn deinterleave_rgb(src: &[u8], r: &mut [u8], g: &mut [u8], b: &mut [u8]) {
    for (((px, dr), dg), db) in src
        .chunks_exact(3)
        .zip(r.iter_mut())
        .zip(g.iter_mut())
        .zip(b.iter_mut())
    {
        *dr = px[0];
        *dg = px[1];
        *db = px[2];
    }
}

/// Bounded worker count for row-independent image passes. Small images stay on
/// the caller thread; large images fan out across at most 8 persistent workers
/// capped to the host's cgroup-aware CPU parallelism.
fn vision_threads(pixels: usize) -> usize {
    if pixels < 65_536 {
        return 1;
    }
    simd::vision_host_parallelism().clamp(1, 8)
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
    if simd::try_vert_detail_plane_f64(ring, ring_mask, dw, start, weights, dst) {
        return;
    }
    if weights.len() == 1 && weights[0] == 1.0 {
        let s = (start & ring_mask) * dw;
        let r0 = &ring[s..s + dw];
        for (d, &b) in dst.iter_mut().zip(r0) {
            *d = f64::from(b);
        }
    } else if weights.len() == 4 {
        let (w0, w1, w2, w3) = (weights[0], weights[1], weights[2], weights[3]);
        let s0 = (start & ring_mask) * dw;
        let s1 = ((start + 1) & ring_mask) * dw;
        let s2 = ((start + 2) & ring_mask) * dw;
        let s3 = ((start + 3) & ring_mask) * dw;
        let r0 = &ring[s0..s0 + dw];
        let r1 = &ring[s1..s1 + dw];
        let r2 = &ring[s2..s2 + dw];
        let r3 = &ring[s3..s3 + dw];
        let mut dc = dst.chunks_exact_mut(4);
        let mut c0 = r0.chunks_exact(4);
        let mut c1 = r1.chunks_exact(4);
        let mut c2 = r2.chunks_exact(4);
        let mut c3 = r3.chunks_exact(4);
        for ((((d, p0), p1), p2), p3) in (&mut dc)
            .zip(&mut c0)
            .zip(&mut c1)
            .zip(&mut c2)
            .zip(&mut c3)
        {
            for k in 0..4 {
                let mut v = 0.0f64;
                v += f64::from(p0[k]) * w0;
                v += f64::from(p1[k]) * w1;
                v += f64::from(p2[k]) * w2;
                v += f64::from(p3[k]) * w3;
                d[k] = v;
            }
        }
        for ((((d, &p0), &p1), &p2), &p3) in dc
            .into_remainder()
            .iter_mut()
            .zip(c0.remainder())
            .zip(c1.remainder())
            .zip(c2.remainder())
            .zip(c3.remainder())
        {
            let mut v = 0.0f64;
            v += f64::from(p0) * w0;
            v += f64::from(p1) * w1;
            v += f64::from(p2) * w2;
            v += f64::from(p3) * w3;
            *d = v;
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

/// Resample one planar vertical row from a power-of-two ring directly into
/// quantised `u8` pixels (`round_clamped_u8`) in exact ascending tap order.
#[inline]
fn vert_ring_plane_row_u8(
    ring: &[u8],
    ring_mask: usize,
    dw: usize,
    start: usize,
    weights: &[f64],
    dst: &mut [u8],
    scratch: &mut [f64],
) {
    if simd::try_vert_detail_plane_u8(ring, ring_mask, dw, start, weights, dst) {
        return;
    }
    if weights.len() == 1 && weights[0] == 1.0 {
        let s = (start & ring_mask) * dw;
        dst.copy_from_slice(&ring[s..s + dw]);
    } else if weights.len() == 4 {
        let (w0, w1, w2, w3) = (weights[0], weights[1], weights[2], weights[3]);
        let s0 = (start & ring_mask) * dw;
        let s1 = ((start + 1) & ring_mask) * dw;
        let s2 = ((start + 2) & ring_mask) * dw;
        let s3 = ((start + 3) & ring_mask) * dw;
        let r0 = &ring[s0..s0 + dw];
        let r1 = &ring[s1..s1 + dw];
        let r2 = &ring[s2..s2 + dw];
        let r3 = &ring[s3..s3 + dw];
        let mut dc = dst.chunks_exact_mut(4);
        let mut c0 = r0.chunks_exact(4);
        let mut c1 = r1.chunks_exact(4);
        let mut c2 = r2.chunks_exact(4);
        let mut c3 = r3.chunks_exact(4);
        for ((((d, p0), p1), p2), p3) in (&mut dc)
            .zip(&mut c0)
            .zip(&mut c1)
            .zip(&mut c2)
            .zip(&mut c3)
        {
            for k in 0..4 {
                let mut v = 0.0f64;
                v += f64::from(p0[k]) * w0;
                v += f64::from(p1[k]) * w1;
                v += f64::from(p2[k]) * w2;
                v += f64::from(p3[k]) * w3;
                d[k] = round_clamped_u8(v);
            }
        }
        for ((((d, &p0), &p1), &p2), &p3) in dc
            .into_remainder()
            .iter_mut()
            .zip(c0.remainder())
            .zip(c1.remainder())
            .zip(c2.remainder())
            .zip(c3.remainder())
        {
            let mut v = 0.0f64;
            v += f64::from(p0) * w0;
            v += f64::from(p1) * w1;
            v += f64::from(p2) * w2;
            v += f64::from(p3) * w3;
            *d = round_clamped_u8(v);
        }
    } else {
        debug_assert!(
            scratch.len() >= dw,
            "vert_ring_plane_row_u8 requires scratch.len() >= dw when scalar fallback runs"
        );
        vert_ring_plane_row(ring, ring_mask, dw, start, weights, scratch);
        for (d, &v) in dst.iter_mut().zip(scratch.iter()) {
            *d = round_clamped_u8(v);
        }
    }
}

#[inline]
fn detail_u8_scratch(y_identity: bool, dw: usize) -> Vec<f64> {
    if y_identity || (simd::has_avx2() && dw >= 8) {
        Vec::new()
    } else {
        vec![0.0f64; dw]
    }
}

#[derive(Clone, Copy)]
struct DetailTap4 {
    base: u32,
    w: [f64; 4],
}

/// Pre-packed branchless interior 4-tap plan for `Profile::Detail` direct-RGB
/// horizontal resampling, paired with an exact identity flag when `sw == dw`.
struct DetailXPlan {
    identity: bool,
    tap4_lo: usize,
    tap4_hi: usize,
    tap4: Vec<DetailTap4>,
}

impl DetailXPlan {
    fn from_axis(x: &Axis) -> Self {
        if x.identity {
            return Self {
                identity: true,
                tap4_lo: 0,
                tap4_hi: 0,
                tap4: Vec::new(),
            };
        }
        let dw = x.len.len();
        let xw = x.float_weights();
        // Find the longest contiguous interior run of 4-tap pixels.
        let mut best_lo = 0usize;
        let mut best_hi = 0usize;
        let mut i = 0usize;
        while i < dw {
            if x.len[i] == 4 {
                let lo = i;
                while i < dw && x.len[i] == 4 {
                    i += 1;
                }
                if i - lo > best_hi - best_lo {
                    best_lo = lo;
                    best_hi = i;
                }
            } else {
                i += 1;
            }
        }
        let mut tap4 = Vec::with_capacity(best_hi - best_lo);
        for out in best_lo..best_hi {
            let base = out * x.cap;
            tap4.push(DetailTap4 {
                base: x.start[out] * 3,
                w: [xw[base], xw[base + 1], xw[base + 2], xw[base + 3]],
            });
        }
        Self {
            identity: false,
            tap4_lo: best_lo,
            tap4_hi: best_hi,
            tap4,
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn horiz_detail_rgb_edge(
    srow: &[u8],
    x: &Axis,
    x_weights: &[f64],
    range: std::ops::Range<usize>,
    d0: &mut [u8],
    d1: &mut [u8],
    d2: &mut [u8],
) {
    for out in range {
        let start = x.start[out] as usize;
        let len = x.len[out] as usize;
        let weights = &x_weights[out * x.cap..out * x.cap + len];
        let base = start * 3;
        let (mut r, mut g, mut b) = (0.0f64, 0.0f64, 0.0f64);
        for (px, &w) in srow[base..base + len * 3].chunks_exact(3).zip(weights) {
            r += f64::from(px[0]) * w;
            g += f64::from(px[1]) * w;
            b += f64::from(px[2]) * w;
        }
        d0[out] = round_clamped_u8(r);
        d1[out] = round_clamped_u8(g);
        d2[out] = round_clamped_u8(b);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn horiz_detail_rgb_one_row(
    srow: &[u8],
    x: &Axis,
    x_weights: &[f64],
    plan: &DetailXPlan,
    d0: &mut [u8],
    d1: &mut [u8],
    d2: &mut [u8],
) {
    let dw = d0.len();
    horiz_detail_rgb_edge(srow, x, x_weights, 0..plan.tap4_lo, d0, d1, d2);
    for (((tap, o0), o1), o2) in plan
        .tap4
        .iter()
        .zip(&mut d0[plan.tap4_lo..plan.tap4_hi])
        .zip(&mut d1[plan.tap4_lo..plan.tap4_hi])
        .zip(&mut d2[plan.tap4_lo..plan.tap4_hi])
    {
        let base = tap.base as usize;
        let [w0, w1, w2, w3] = tap.w;
        let p = &srow[base..base + 12];
        let (mut r, mut g, mut b) = (0.0f64, 0.0f64, 0.0f64);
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
        *o0 = round_clamped_u8(r);
        *o1 = round_clamped_u8(g);
        *o2 = round_clamped_u8(b);
    }
    horiz_detail_rgb_edge(srow, x, x_weights, plan.tap4_hi..dw, d0, d1, d2);
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn horiz_detail_rgb_two_rows(
    s0: &[u8],
    s1: &[u8],
    x: &Axis,
    x_weights: &[f64],
    plan: &DetailXPlan,
    d0_0: &mut [u8],
    d0_1: &mut [u8],
    d1_0: &mut [u8],
    d1_1: &mut [u8],
    d2_0: &mut [u8],
    d2_1: &mut [u8],
) {
    let dw = d0_0.len();
    horiz_detail_rgb_edge(s0, x, x_weights, 0..plan.tap4_lo, d0_0, d1_0, d2_0);
    horiz_detail_rgb_edge(s1, x, x_weights, 0..plan.tap4_lo, d0_1, d1_1, d2_1);
    let lo = plan.tap4_lo;
    let hi = plan.tap4_hi;
    for ((((((tap, o0_0), o0_1), o1_0), o1_1), o2_0), o2_1) in plan
        .tap4
        .iter()
        .zip(&mut d0_0[lo..hi])
        .zip(&mut d0_1[lo..hi])
        .zip(&mut d1_0[lo..hi])
        .zip(&mut d1_1[lo..hi])
        .zip(&mut d2_0[lo..hi])
        .zip(&mut d2_1[lo..hi])
    {
        let base = tap.base as usize;
        let [w0, w1, w2, w3] = tap.w;
        let p0 = &s0[base..base + 12];
        let p1 = &s1[base..base + 12];
        let (mut r0, mut g0, mut b0) = (0.0f64, 0.0f64, 0.0f64);
        let (mut r1, mut g1, mut b1) = (0.0f64, 0.0f64, 0.0f64);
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
        *o0_0 = round_clamped_u8(r0);
        *o0_1 = round_clamped_u8(r1);
        *o1_0 = round_clamped_u8(g0);
        *o1_1 = round_clamped_u8(g1);
        *o2_0 = round_clamped_u8(b0);
        *o2_1 = round_clamped_u8(b1);
    }
    horiz_detail_rgb_edge(s0, x, x_weights, hi..dw, d0_0, d1_0, d2_0);
    horiz_detail_rgb_edge(s1, x, x_weights, hi..dw, d0_1, d1_1, d2_1);
}

/// Thread-local L1/L2 sliding ring of horizontally resampled planar `u8` rows
/// for `Profile::Detail`. Prefetch-batches 2 consecutive RGB rows when
/// `y_dense` so each horizontal weight load serves 6 channels (3 RGB x 2 rows)
/// without deinterleaving, and deinterleaves directly on identity X axes.
struct DetailRowRing {
    h0: Vec<u8>,
    h1: Vec<u8>,
    h2: Vec<u8>,
    row_id: Vec<usize>,
    mask: usize,
    dw: usize,
    tile_scratch: simd::HorizTileScratch,
}

impl DetailRowRing {
    fn new(y_cap: usize, dw: usize) -> Self {
        let ring_len = (y_cap + 4).next_power_of_two().max(8);
        Self {
            h0: vec![0u8; ring_len * dw],
            h1: vec![0u8; ring_len * dw],
            h2: vec![0u8; ring_len * dw],
            row_id: vec![usize::MAX; ring_len],
            mask: ring_len - 1,
            dw,
            tile_scratch: simd::HorizTileScratch::new(),
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn ensure_span(
        &mut self,
        rgb: &[u8],
        src_stride: usize,
        x: &Axis,
        x_weights: &[f64],
        x_plan: &DetailXPlan,
        start: usize,
        len: usize,
        band_max_src: usize,
        y_dense: bool,
    ) {
        let dw = self.dw;
        let ring_len = self.mask + 1;
        let end = start + len;
        let mut src_y = start;
        if x_plan.identity {
            while src_y < end {
                let slot = src_y & self.mask;
                if self.row_id[slot] != src_y {
                    let srow = &rgb[src_y * src_stride..(src_y + 1) * src_stride];
                    let o = slot * dw;
                    simd::deinterleave_rgb_fast(
                        srow,
                        &mut self.h0[o..o + dw],
                        &mut self.h1[o..o + dw],
                        &mut self.h2[o..o + dw],
                    );
                    self.row_id[slot] = src_y;
                }
                src_y += 1;
            }
            return;
        }
        let prefetch_limit = if y_dense {
            band_max_src.min(start + ring_len)
        } else {
            end
        };
        while src_y < end {
            let slot = src_y & self.mask;
            if self.row_id[slot] != src_y {
                if src_y + 4 <= prefetch_limit
                    && slot + 4 <= ring_len
                    && self.row_id[slot + 1] != src_y + 1
                    && self.row_id[slot + 2] != src_y + 2
                    && self.row_id[slot + 3] != src_y + 3
                {
                    let srcs = [
                        &rgb[src_y * src_stride..(src_y + 1) * src_stride],
                        &rgb[(src_y + 1) * src_stride..(src_y + 2) * src_stride],
                        &rgb[(src_y + 2) * src_stride..(src_y + 3) * src_stride],
                        &rgb[(src_y + 3) * src_stride..(src_y + 4) * src_stride],
                    ];
                    let o = slot * dw;
                    if let Some(simd_hi) = simd::try_horiz_detail_4rows_direct_tap4(
                        srcs,
                        &x_plan.tap4,
                        x_plan.tap4_lo,
                        &mut self.h0[o..o + 4 * dw],
                        &mut self.h1[o..o + 4 * dw],
                        &mut self.h2[o..o + 4 * dw],
                        dw,
                    ) {
                        for (k, &srow) in srcs.iter().enumerate() {
                            let ro = (slot + k) * dw;
                            horiz_detail_rgb_edge(
                                srow,
                                x,
                                x_weights,
                                0..x_plan.tap4_lo,
                                &mut self.h0[ro..ro + dw],
                                &mut self.h1[ro..ro + dw],
                                &mut self.h2[ro..ro + dw],
                            );
                            horiz_detail_rgb_edge(
                                srow,
                                x,
                                x_weights,
                                simd_hi..dw,
                                &mut self.h0[ro..ro + dw],
                                &mut self.h1[ro..ro + dw],
                                &mut self.h2[ro..ro + dw],
                            );
                            self.row_id[slot + k] = src_y + k;
                        }
                        src_y += 4;
                        continue;
                    }
                    if simd::try_horiz_detail_4rows(
                        srcs,
                        x,
                        x_weights,
                        &mut self.h0[o..o + 4 * dw],
                        &mut self.h1[o..o + 4 * dw],
                        &mut self.h2[o..o + 4 * dw],
                        dw,
                        &mut self.tile_scratch,
                    ) {
                        self.row_id[slot] = src_y;
                        self.row_id[slot + 1] = src_y + 1;
                        self.row_id[slot + 2] = src_y + 2;
                        self.row_id[slot + 3] = src_y + 3;
                        src_y += 4;
                        continue;
                    }
                }
                if src_y + 2 <= prefetch_limit
                    && slot + 2 <= ring_len
                    && self.row_id[slot + 1] != src_y + 1
                {
                    let s0 = &rgb[src_y * src_stride..(src_y + 1) * src_stride];
                    let s1 = &rgb[(src_y + 1) * src_stride..(src_y + 2) * src_stride];
                    let o = slot * dw;
                    let (d0_0, d0_1) = self.h0[o..o + 2 * dw].split_at_mut(dw);
                    let (d1_0, d1_1) = self.h1[o..o + 2 * dw].split_at_mut(dw);
                    let (d2_0, d2_1) = self.h2[o..o + 2 * dw].split_at_mut(dw);
                    horiz_detail_rgb_two_rows(
                        s0, s1, x, x_weights, x_plan, d0_0, d0_1, d1_0, d1_1, d2_0, d2_1,
                    );
                    self.row_id[slot] = src_y;
                    self.row_id[slot + 1] = src_y + 1;
                    src_y += 2;
                    continue;
                }
                let srow = &rgb[src_y * src_stride..(src_y + 1) * src_stride];
                let o = slot * dw;
                horiz_detail_rgb_one_row(
                    srow,
                    x,
                    x_weights,
                    x_plan,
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
        x_plan: &DetailXPlan,
        y: &Axis,
        y_weights: &[f64],
        out_y: usize,
        band_max_src: usize,
        y_dense: bool,
        dst0: &mut [f64],
        dst1: &mut [f64],
        dst2: &mut [f64],
    ) {
        let start = y.start[out_y] as usize;
        let len = y.len[out_y] as usize;
        self.ensure_span(
            rgb,
            src_stride,
            x,
            x_weights,
            x_plan,
            start,
            len,
            band_max_src,
            y_dense,
        );
        let weights = &y_weights[out_y * y.cap..out_y * y.cap + len];
        vert_ring_plane_row(&self.h0, self.mask, self.dw, start, weights, dst0);
        vert_ring_plane_row(&self.h1, self.mask, self.dw, start, weights, dst1);
        vert_ring_plane_row(&self.h2, self.mask, self.dw, start, weights, dst2);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn eval_row_u8(
        &mut self,
        rgb: &[u8],
        src_stride: usize,
        x: &Axis,
        x_weights: &[f64],
        x_plan: &DetailXPlan,
        y: &Axis,
        y_weights: &[f64],
        out_y: usize,
        band_max_src: usize,
        y_dense: bool,
        dst0: &mut [u8],
        dst1: &mut [u8],
        dst2: &mut [u8],
        scratch: &mut [f64],
    ) {
        let start = y.start[out_y] as usize;
        let len = y.len[out_y] as usize;
        self.ensure_span(
            rgb,
            src_stride,
            x,
            x_weights,
            x_plan,
            start,
            len,
            band_max_src,
            y_dense,
        );
        let weights = &y_weights[out_y * y.cap..out_y * y.cap + len];
        vert_ring_plane_row_u8(&self.h0, self.mask, self.dw, start, weights, dst0, scratch);
        vert_ring_plane_row_u8(&self.h1, self.mask, self.dw, start, weights, dst1, scratch);
        vert_ring_plane_row_u8(&self.h2, self.mask, self.dw, start, weights, dst2, scratch);
    }

    /// Fetch one identity-Y row directly from the horizontal ring (`sh == dh`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn eval_identity_y_slices(
        &mut self,
        rgb: &[u8],
        src_stride: usize,
        x: &Axis,
        x_weights: &[f64],
        x_plan: &DetailXPlan,
        out_y: usize,
        band_max_src: usize,
    ) -> (&[u8], &[u8], &[u8]) {
        self.ensure_span(
            rgb,
            src_stride,
            x,
            x_weights,
            x_plan,
            out_y,
            1,
            band_max_src,
            true,
        );
        let o = (out_y & self.mask) * self.dw;
        (
            &self.h0[o..o + self.dw],
            &self.h1[o..o + self.dw],
            &self.h2[o..o + self.dw],
        )
    }
}

/// Resample the colour planes of an RGB8 image with the detail profile. The
/// horizontal pass is quantised to 8 bits because the publisher's staging is;
/// the vertical pass keeps its fraction for the tower's own scale.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn resample_planes(
    rgb: &[u8],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
) -> [Vec<f64>; 3] {
    let x = Axis::plan(sw, dw, Profile::Detail);
    let y = Axis::plan(sh, dh, Profile::Detail);
    let x_plan = DetailXPlan::from_axis(&x);
    let x_weights = x.float_weights();
    let y_weights = y.float_weights();
    let y_dense = sh <= dh.saturating_mul(4);
    let src_stride = sw * 3;
    let total = dw * dh;
    let mut p0 = vec![0.0f64; total];
    let mut p1 = vec![0.0f64; total];
    let mut p2 = vec![0.0f64; total];
    let run_band = |row_start: usize, b0: &mut [f64], b1: &mut [f64], b2: &mut [f64]| {
        let rows = b0.len() / dw;
        let band_max_src = y.band_max_src(row_start, row_start + rows);
        let mut ring = DetailRowRing::new(y.cap, dw);
        for (local_y, ((dst0, dst1), dst2)) in b0
            .chunks_exact_mut(dw)
            .zip(b1.chunks_exact_mut(dw))
            .zip(b2.chunks_exact_mut(dw))
            .enumerate()
        {
            let out_y = row_start + local_y;
            ring.eval_row(
                rgb,
                src_stride,
                &x,
                x_weights,
                &x_plan,
                &y,
                y_weights,
                out_y,
                band_max_src,
                y_dense,
                dst0,
                dst1,
                dst2,
            );
        }
    };
    let threads = vision_threads(dh.saturating_mul(dw).max(sh.saturating_mul(dw))).min(dh.max(1));
    if threads <= 1 {
        run_band(0, &mut p0, &mut p1, &mut p2);
    } else {
        let rows_per = dh.div_ceil(threads);
        let bands = dh.div_ceil(rows_per);
        let ptr0 = simd::SyncMutPtr::new(p0.as_mut_ptr());
        let ptr1 = simd::SyncMutPtr::new(p1.as_mut_ptr());
        let ptr2 = simd::SyncMutPtr::new(p2.as_mut_ptr());
        simd::run_bands_parallel(bands, threads, |band_idx| {
            let row_start = band_idx * rows_per;
            let rows = (dh - row_start).min(rows_per);
            let off = row_start * dw;
            let len = rows * dw;
            // SAFETY: Each band owns a disjoint `[off..off+len]` slice `< total`.
            let (b0, b1, b2) = unsafe {
                (
                    ptr0.slice_mut(off, len),
                    ptr1.slice_mut(off, len),
                    ptr2.slice_mut(off, len),
                )
            };
            run_band(row_start, b0, b1, b2);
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
            let bands = sh.div_ceil(rows_per);
            let ptr = simd::SyncMutPtr::new(out.as_mut_ptr());
            simd::run_bands_parallel(bands, threads, |band_idx| {
                let row_start = band_idx * rows_per;
                let rows = (sh - row_start).min(rows_per);
                // SAFETY: Bands cover disjoint `[row_start*dst_stride..]` ranges.
                let dst_band = unsafe { ptr.slice_mut(row_start * dst_stride, rows * dst_stride) };
                run_band(row_start, dst_band);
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
        let bands = sh.div_ceil(rows_per);
        let ptr = simd::SyncMutPtr::new(out.as_mut_ptr());
        simd::run_bands_parallel(bands, threads, |band_idx| {
            let row_start = band_idx * rows_per;
            let rows = (sh - row_start).min(rows_per);
            // SAFETY: Bands cover disjoint `[row_start*dst_stride..]` ranges.
            let dst_band = unsafe { ptr.slice_mut(row_start * dst_stride, rows * dst_stride) };
            run_band(row_start, dst_band);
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
                if simd::try_resample_y_row_i32(src, row_bytes, start, weights, half32, shift, drow)
                {
                    continue;
                }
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
        let bands = dh.div_ceil(rows_per);
        let ptr = simd::SyncMutPtr::new(out.as_mut_ptr());
        simd::run_bands_parallel(bands, threads, |band_idx| {
            let row_start = band_idx * rows_per;
            let rows = (dh - row_start).min(rows_per);
            // SAFETY: Bands cover disjoint `[row_start*row_bytes..]` ranges.
            let dst_band = unsafe { ptr.slice_mut(row_start * row_bytes, rows * row_bytes) };
            run_band(row_start, dst_band);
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

/// Pack one Qwen 2x2 group row (`gx_count` groups of 4 doubled-plane 16x16
/// patches) strictly sequentially from a 32-row planar `u8` strip.
#[inline]
fn pack_qwen_group_row_from_strip(
    s0: &[u8],
    s1: &[u8],
    s2: &[u8],
    dw: usize,
    row_slice: &mut [MaybeUninit<f32>],
) {
    let plane_floats = PATCH * PATCH;
    let strips = [s0, s1, s2];
    for (gx, group_slice) in row_slice.chunks_exact_mut(4 * PATCH_FLOATS).enumerate() {
        for ((dy, dx), patch_slice) in [(0, 0), (0, 1), (1, 0), (1, 1)]
            .into_iter()
            .zip(group_slice.chunks_exact_mut(PATCH_FLOATS))
        {
            let px0 = (gx * MERGE + dx) * PATCH;
            let py0 = dy * PATCH;
            for (strip, chan_slice) in strips
                .iter()
                .zip(patch_slice.chunks_exact_mut(2 * plane_floats))
            {
                let (first, second) = chan_slice.split_at_mut(plane_floats);
                for (r, dst_row) in first.chunks_exact_mut(PATCH).enumerate() {
                    let src_row = &strip[(py0 + r) * dw + px0..(py0 + r) * dw + px0 + PATCH];
                    simd::write_qwen_norm16(src_row, dst_row, &QWEN_NORM_LUT);
                }
                second.copy_from_slice(first);
            }
        }
    }
}

/// Fused Qwen `Profile::Detail` resampler + 2x2-merged doubled-plane patch
/// packer. Eliminates the full-image `3 * dw * dh` `f64` allocation, single-
/// threaded output zeroing, and thread-spawn churn while writing every patch
/// sequentially in L1/L2 cache with 0.0 ULP bit-exact parity.
pub(super) fn resample_and_pack_qwen(
    rgb: &[u8],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
) -> Vec<f32> {
    let pw = dw / PATCH;
    let ph = dh / PATCH;
    let num_patches = pw * ph;
    let gy_count = ph / MERGE;
    let gx_count = pw / MERGE;
    let group_row_floats = gx_count * 4 * PATCH_FLOATS;
    let plane_floats = PATCH * PATCH;
    let src_stride = sw * 3;
    let total_floats = num_patches * PATCH_FLOATS;
    let mut pixel_values: Vec<f32> = Vec::with_capacity(total_floats);
    let spare = &mut pixel_values.spare_capacity_mut()[..total_floats];

    // Exact both-axes identity (`sw == dw && sh == dh`, e.g. 1024x1024): read
    // RGB directly into sequential doubled-plane patches with zero scratch.
    if sw == dw && sh == dh {
        let run_band = |gy_start: usize, dst_band: &mut [MaybeUninit<f32>]| {
            for (local_gy, row_slice) in dst_band.chunks_exact_mut(group_row_floats).enumerate() {
                let gy = gy_start + local_gy;
                for (gx, group_slice) in row_slice.chunks_exact_mut(4 * PATCH_FLOATS).enumerate() {
                    for ((dy, dx), patch_slice) in [(0, 0), (0, 1), (1, 0), (1, 1)]
                        .into_iter()
                        .zip(group_slice.chunks_exact_mut(PATCH_FLOATS))
                    {
                        let px0 = (gx * MERGE + dx) * PATCH;
                        let py0 = (gy * MERGE + dy) * PATCH;
                        let (ch_r, rest) = patch_slice.split_at_mut(2 * plane_floats);
                        let (ch_g, ch_b) = rest.split_at_mut(2 * plane_floats);
                        let (r0, r1) = ch_r.split_at_mut(plane_floats);
                        let (g0, g1) = ch_g.split_at_mut(plane_floats);
                        let (b0, b1) = ch_b.split_at_mut(plane_floats);
                        for r in 0..PATCH {
                            let off = (py0 + r) * src_stride + px0 * 3;
                            let src_row = &rgb[off..off + PATCH * 3];
                            let dst_off = r * PATCH;
                            for (c, px) in src_row.chunks_exact(3).enumerate() {
                                r0[dst_off + c].write(QWEN_NORM_LUT[px[0] as usize]);
                                g0[dst_off + c].write(QWEN_NORM_LUT[px[1] as usize]);
                                b0[dst_off + c].write(QWEN_NORM_LUT[px[2] as usize]);
                            }
                        }
                        r1.copy_from_slice(r0);
                        g1.copy_from_slice(g0);
                        b1.copy_from_slice(b0);
                    }
                }
            }
        };
        let threads = vision_threads(dw.saturating_mul(dh)).min(gy_count.max(1));
        if threads <= 1 {
            run_band(0, spare);
        } else {
            let per = gy_count.div_ceil(threads);
            let bands = gy_count.div_ceil(per);
            let ptr = simd::SyncMutPtr::new(spare.as_mut_ptr());
            simd::run_bands_parallel(bands, threads, |band_idx| {
                let gy_start = band_idx * per;
                let rows = (gy_count - gy_start).min(per);
                // SAFETY: Bands partition `[0..total_floats]` into disjoint row ranges.
                let dst_band =
                    unsafe { ptr.slice_mut(gy_start * group_row_floats, rows * group_row_floats) };
                run_band(gy_start, dst_band);
            });
        }
        // SAFETY: Every element in `spare[..total_floats]` was initialized across `0..gy_count`.
        unsafe {
            pixel_values.set_len(total_floats);
        }
        return pixel_values;
    }

    let x = Axis::plan(sw, dw, Profile::Detail);
    let y = Axis::plan(sh, dh, Profile::Detail);
    let x_plan = DetailXPlan::from_axis(&x);
    let x_weights = x.float_weights();
    let y_weights = y.float_weights();
    let y_dense = sh <= dh.saturating_mul(4);
    let strip_rows = PATCH * MERGE;
    let run_band = |gy_start: usize, dst_band: &mut [MaybeUninit<f32>]| {
        let groups = dst_band.len() / group_row_floats;
        let row_start = gy_start * strip_rows;
        let band_max_src = y.band_max_src(row_start, row_start + groups * strip_rows);
        let mut ring = DetailRowRing::new(y.cap, dw);
        let mut s0 = vec![0u8; strip_rows * dw];
        let mut s1 = vec![0u8; strip_rows * dw];
        let mut s2 = vec![0u8; strip_rows * dw];
        let mut scratch = detail_u8_scratch(y.identity, dw);
        for (local_gy, row_slice) in dst_band.chunks_exact_mut(group_row_floats).enumerate() {
            let y0 = (gy_start + local_gy) * strip_rows;
            if y.identity {
                for r in 0..strip_rows {
                    let (h0, h1, h2) = ring.eval_identity_y_slices(
                        rgb,
                        src_stride,
                        &x,
                        x_weights,
                        &x_plan,
                        y0 + r,
                        band_max_src,
                    );
                    let off = r * dw;
                    s0[off..off + dw].copy_from_slice(h0);
                    s1[off..off + dw].copy_from_slice(h1);
                    s2[off..off + dw].copy_from_slice(h2);
                }
            } else {
                for r in 0..strip_rows {
                    let off = r * dw;
                    ring.eval_row_u8(
                        rgb,
                        src_stride,
                        &x,
                        x_weights,
                        &x_plan,
                        &y,
                        y_weights,
                        y0 + r,
                        band_max_src,
                        y_dense,
                        &mut s0[off..off + dw],
                        &mut s1[off..off + dw],
                        &mut s2[off..off + dw],
                        &mut scratch,
                    );
                }
            }
            pack_qwen_group_row_from_strip(&s0, &s1, &s2, dw, row_slice);
        }
    };
    let threads =
        vision_threads(dh.saturating_mul(dw).max(sh.saturating_mul(dw))).min(gy_count.max(1));
    if threads <= 1 {
        run_band(0, spare);
    } else {
        let per = gy_count.div_ceil(threads);
        let bands = gy_count.div_ceil(per);
        let ptr = simd::SyncMutPtr::new(spare.as_mut_ptr());
        simd::run_bands_parallel(bands, threads, |band_idx| {
            let gy_start = band_idx * per;
            let rows = (gy_count - gy_start).min(per);
            // SAFETY: Bands partition `[0..total_floats]` into disjoint row ranges.
            let dst_band =
                unsafe { ptr.slice_mut(gy_start * group_row_floats, rows * group_row_floats) };
            run_band(gy_start, dst_band);
        });
    }
    // SAFETY: Every element in `spare[..total_floats]` was initialized across `0..gy_count`.
    unsafe {
        pixel_values.set_len(total_floats);
    }
    pixel_values
}

/// Pack Qwen's 2x2-merged doubled-plane patch matrix from resampled `f64`
/// planes using `round_clamped_u8` + `QWEN_NORM_LUT` with zero per-patch heap
/// allocations and row-parallel scoped threads on large images.
#[cfg(test)]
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
    let total_floats = capacity * ROW_MAJOR_FLOATS;
    let total_pos = capacity * 2;
    let mut pixel_values: Vec<f32> = Vec::with_capacity(total_floats);
    let mut position_ids: Vec<i64> = Vec::with_capacity(total_pos);
    let px_spare = &mut pixel_values.spare_capacity_mut()[..total_floats];
    let pos_spare = &mut position_ids.spare_capacity_mut()[..total_pos];
    let live_floats = hp * wp * ROW_MAJOR_FLOATS;
    let live_pos = hp * wp * 2;
    let row_floats = wp * ROW_MAJOR_FLOATS;
    let row_pos = wp * 2;
    let run_band =
        |row_start: usize, px_band: &mut [MaybeUninit<f32>], pos_band: &mut [MaybeUninit<i64>]| {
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
                    pos_dst[0].write(row as i64);
                    pos_dst[1].write(column as i64);
                    let (c0, rest) = patch_dst.split_at_mut(PLANE);
                    let (c1, c2) = rest.split_at_mut(PLANE);
                    for y in 0..DS_PATCH {
                        let src_off = ((row * DS_PATCH + y) * width + column * DS_PATCH) * 3;
                        let src_row = &resized[src_off..src_off + DS_PATCH * 3];
                        let dst_off = y * DS_PATCH;
                        for (x, px) in src_row.chunks_exact(3).enumerate() {
                            c0[dst_off + x].write(ROW_MAJOR_NORM_LUT[px[0] as usize]);
                            c1[dst_off + x].write(ROW_MAJOR_NORM_LUT[px[1] as usize]);
                            c2[dst_off + x].write(ROW_MAJOR_NORM_LUT[px[2] as usize]);
                        }
                    }
                }
            }
        };
    let threads = vision_threads(hp.saturating_mul(wp).saturating_mul(PLANE)).min(hp.max(1));
    if threads <= 1 {
        run_band(0, &mut px_spare[..live_floats], &mut pos_spare[..live_pos]);
    } else {
        let per = hp.div_ceil(threads);
        let bands = hp.div_ceil(per);
        let px_ptr = simd::SyncMutPtr::new(px_spare.as_mut_ptr());
        let pos_ptr = simd::SyncMutPtr::new(pos_spare.as_mut_ptr());
        simd::run_bands_parallel(bands, threads, |band_idx| {
            let row_start = band_idx * per;
            let rows = (hp - row_start).min(per);
            // SAFETY: Bands partition live rows into disjoint slices `< live_floats/live_pos`.
            let (px_band, pos_band) = unsafe {
                (
                    px_ptr.slice_mut(row_start * row_floats, rows * row_floats),
                    pos_ptr.slice_mut(row_start * row_pos, rows * row_pos),
                )
            };
            run_band(row_start, px_band, pos_band);
        });
    }
    simd::fill_uninit_parallel(&mut px_spare[live_floats..], 0.0f32, threads);
    simd::fill_uninit_parallel(&mut pos_spare[live_pos..], 0i64, threads);
    // SAFETY: Both live prefixes and padded tails are completely initialized above.
    unsafe {
        pixel_values.set_len(total_floats);
        position_ids.set_len(total_pos);
    }
    (pixel_values, position_ids)
}

#[derive(Clone, Copy)]
struct RefTap8 {
    base: u32,
    w: [i32; 8],
}

/// Pre-packed fixed-tap plan for `Profile::Reference` direct-RGB horizontal
/// resampling (`4 <= k <= 8`), padding trailing weights with exact integer `0`
/// across the contiguous prefix where `start + k <= sw`.
struct RefXPlan {
    k: usize,
    taps: Vec<RefTap8>,
}

impl RefXPlan {
    fn from_axis(
        x_axis: &Axis,
        x_weights_i32: &[i32],
        x_fits_i32: bool,
        sw: usize,
    ) -> Option<Self> {
        if x_axis.identity || !x_fits_i32 {
            return None;
        }
        let max_len = x_axis.len.iter().copied().max().unwrap_or(0) as usize;
        if max_len == 0 || max_len > 8 {
            return None;
        }
        let k = max_len.max(4);
        if sw < k {
            return None;
        }
        let dw = x_axis.len.len();
        let prefix = (0..dw)
            .take_while(|&o| (x_axis.start[o] as usize) + k <= sw)
            .count();
        if prefix == 0 {
            return None;
        }
        let mut taps = Vec::with_capacity(prefix);
        for out_x in 0..prefix {
            let len = x_axis.len[out_x] as usize;
            let src = &x_weights_i32[out_x * x_axis.cap..out_x * x_axis.cap + len];
            let mut w = [0i32; 8];
            w[..len].copy_from_slice(src);
            taps.push(RefTap8 {
                base: x_axis.start[out_x] * 3,
                w,
            });
        }
        Some(Self { k, taps })
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn horiz_ref_rgb_edge_i32(
    srow: &[u8],
    axis: &Axis,
    weights_i32: &[i32],
    half32: i32,
    shift: u32,
    range: std::ops::Range<usize>,
    dr: &mut [u8],
    dg: &mut [u8],
    db: &mut [u8],
) {
    for out_x in range {
        let start = axis.start[out_x] as usize;
        let len = axis.len[out_x] as usize;
        let w = &weights_i32[out_x * axis.cap..out_x * axis.cap + len];
        let base = start * 3;
        let (mut r, mut g, mut b) = (half32, half32, half32);
        for (px, &wt) in srow[base..base + len * 3].chunks_exact(3).zip(w) {
            r += i32::from(px[0]) * wt;
            g += i32::from(px[1]) * wt;
            b += i32::from(px[2]) * wt;
        }
        dr[out_x] = (r >> shift).clamp(0, 255) as u8;
        dg[out_x] = (g >> shift).clamp(0, 255) as u8;
        db[out_x] = (b >> shift).clamp(0, 255) as u8;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn horiz_ref_rgb_one_row_k<const K: usize>(
    s0: &[u8],
    taps: &[RefTap8],
    half32: i32,
    shift: u32,
    dr: &mut [u8],
    dg: &mut [u8],
    db: &mut [u8],
) {
    let n = taps.len();
    for (((tap, o_r), o_g), o_b) in taps
        .iter()
        .zip(&mut dr[..n])
        .zip(&mut dg[..n])
        .zip(&mut db[..n])
    {
        let base = tap.base as usize;
        let p = &s0[base..base + K * 3];
        let (mut r, mut g, mut b) = (half32, half32, half32);
        for t in 0..K {
            let wt = tap.w[t];
            r += i32::from(p[t * 3]) * wt;
            g += i32::from(p[t * 3 + 1]) * wt;
            b += i32::from(p[t * 3 + 2]) * wt;
        }
        *o_r = (r >> shift).clamp(0, 255) as u8;
        *o_g = (g >> shift).clamp(0, 255) as u8;
        *o_b = (b >> shift).clamp(0, 255) as u8;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn horiz_ref_rgb_two_rows_k<const K: usize>(
    s0: &[u8],
    s1: &[u8],
    taps: &[RefTap8],
    half32: i32,
    shift: u32,
    dr0: &mut [u8],
    dr1: &mut [u8],
    dg0: &mut [u8],
    dg1: &mut [u8],
    db0: &mut [u8],
    db1: &mut [u8],
) {
    let n = taps.len();
    for ((((((tap, or0), or1), og0), og1), ob0), ob1) in taps
        .iter()
        .zip(&mut dr0[..n])
        .zip(&mut dr1[..n])
        .zip(&mut dg0[..n])
        .zip(&mut dg1[..n])
        .zip(&mut db0[..n])
        .zip(&mut db1[..n])
    {
        let base = tap.base as usize;
        let p0 = &s0[base..base + K * 3];
        let p1 = &s1[base..base + K * 3];
        let (mut r0, mut g0, mut b0) = (half32, half32, half32);
        let (mut r1, mut g1, mut b1) = (half32, half32, half32);
        for t in 0..K {
            let wt = tap.w[t];
            r0 += i32::from(p0[t * 3]) * wt;
            g0 += i32::from(p0[t * 3 + 1]) * wt;
            b0 += i32::from(p0[t * 3 + 2]) * wt;
            r1 += i32::from(p1[t * 3]) * wt;
            g1 += i32::from(p1[t * 3 + 1]) * wt;
            b1 += i32::from(p1[t * 3 + 2]) * wt;
        }
        *or0 = (r0 >> shift).clamp(0, 255) as u8;
        *or1 = (r1 >> shift).clamp(0, 255) as u8;
        *og0 = (g0 >> shift).clamp(0, 255) as u8;
        *og1 = (g1 >> shift).clamp(0, 255) as u8;
        *ob0 = (b0 >> shift).clamp(0, 255) as u8;
        *ob1 = (b1 >> shift).clamp(0, 255) as u8;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn horiz_ref_rgb_one_row_planar_i32(
    s0: &[u8],
    axis: &Axis,
    weights_i32: &[i32],
    plan: Option<&RefXPlan>,
    half32: i32,
    shift: u32,
    dr: &mut [u8],
    dg: &mut [u8],
    db: &mut [u8],
) {
    let dw = dr.len();
    if let Some(p) = plan {
        match p.k {
            4 => horiz_ref_rgb_one_row_k::<4>(s0, &p.taps, half32, shift, dr, dg, db),
            5 => horiz_ref_rgb_one_row_k::<5>(s0, &p.taps, half32, shift, dr, dg, db),
            6 => horiz_ref_rgb_one_row_k::<6>(s0, &p.taps, half32, shift, dr, dg, db),
            7 => horiz_ref_rgb_one_row_k::<7>(s0, &p.taps, half32, shift, dr, dg, db),
            8 => horiz_ref_rgb_one_row_k::<8>(s0, &p.taps, half32, shift, dr, dg, db),
            _ => unreachable!("RefXPlan k is in 4..=8"),
        }
        horiz_ref_rgb_edge_i32(
            s0,
            axis,
            weights_i32,
            half32,
            shift,
            p.taps.len()..dw,
            dr,
            dg,
            db,
        );
    } else {
        horiz_ref_rgb_edge_i32(s0, axis, weights_i32, half32, shift, 0..dw, dr, dg, db);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn horiz_ref_rgb_two_rows_planar_i32(
    s0: &[u8],
    s1: &[u8],
    axis: &Axis,
    weights_i32: &[i32],
    plan: Option<&RefXPlan>,
    half32: i32,
    shift: u32,
    dr0: &mut [u8],
    dr1: &mut [u8],
    dg0: &mut [u8],
    dg1: &mut [u8],
    db0: &mut [u8],
    db1: &mut [u8],
) {
    let dw = dr0.len();
    if let Some(p) = plan {
        match p.k {
            4 => horiz_ref_rgb_two_rows_k::<4>(
                s0, s1, &p.taps, half32, shift, dr0, dr1, dg0, dg1, db0, db1,
            ),
            5 => horiz_ref_rgb_two_rows_k::<5>(
                s0, s1, &p.taps, half32, shift, dr0, dr1, dg0, dg1, db0, db1,
            ),
            6 => horiz_ref_rgb_two_rows_k::<6>(
                s0, s1, &p.taps, half32, shift, dr0, dr1, dg0, dg1, db0, db1,
            ),
            7 => horiz_ref_rgb_two_rows_k::<7>(
                s0, s1, &p.taps, half32, shift, dr0, dr1, dg0, dg1, db0, db1,
            ),
            8 => horiz_ref_rgb_two_rows_k::<8>(
                s0, s1, &p.taps, half32, shift, dr0, dr1, dg0, dg1, db0, db1,
            ),
            _ => unreachable!("RefXPlan k is in 4..=8"),
        }
        horiz_ref_rgb_edge_i32(
            s0,
            axis,
            weights_i32,
            half32,
            shift,
            p.taps.len()..dw,
            dr0,
            dg0,
            db0,
        );
        horiz_ref_rgb_edge_i32(
            s1,
            axis,
            weights_i32,
            half32,
            shift,
            p.taps.len()..dw,
            dr1,
            dg1,
            db1,
        );
        return;
    }
    for out_x in 0..dw {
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
        for ((q0, q1), &wt) in c0
            .remainder()
            .chunks_exact(3)
            .zip(c1.remainder().chunks_exact(3))
            .zip(cw.remainder())
        {
            r0 += i32::from(q0[0]) * wt;
            g0 += i32::from(q0[1]) * wt;
            b0 += i32::from(q0[2]) * wt;
            r1 += i32::from(q1[0]) * wt;
            g1 += i32::from(q1[1]) * wt;
            b1 += i32::from(q1[2]) * wt;
        }
        dr0[out_x] = (r0 >> shift).clamp(0, 255) as u8;
        dr1[out_x] = (r1 >> shift).clamp(0, 255) as u8;
        dg0[out_x] = (g0 >> shift).clamp(0, 255) as u8;
        dg1[out_x] = (g1 >> shift).clamp(0, 255) as u8;
        db0[out_x] = (b0 >> shift).clamp(0, 255) as u8;
        db1[out_x] = (b1 >> shift).clamp(0, 255) as u8;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn horiz_ref_rgb_one_row_planar_i64(
    s0: &[u8],
    axis: &Axis,
    values: &[i64],
    half: i64,
    shift: u32,
    dr: &mut [u8],
    dg: &mut [u8],
    db: &mut [u8],
) {
    for out_x in 0..dr.len() {
        let start = axis.start[out_x] as usize;
        let len = axis.len[out_x] as usize;
        let w = &values[out_x * axis.cap..out_x * axis.cap + len];
        let base = start * 3;
        let (mut r, mut g, mut b) = (half, half, half);
        for (px, &wt) in s0[base..base + len * 3].chunks_exact(3).zip(w) {
            r += i64::from(px[0]) * wt;
            g += i64::from(px[1]) * wt;
            b += i64::from(px[2]) * wt;
        }
        dr[out_x] = (r >> shift).clamp(0, 255) as u8;
        dg[out_x] = (g >> shift).clamp(0, 255) as u8;
        db[out_x] = (b >> shift).clamp(0, 255) as u8;
    }
}

/// Single-pass fused register-only vertical `Profile::Reference` kernel for
/// `K <= 8` taps, eliminating the intermediate `acc32` buffer round-trip.
#[inline]
#[allow(clippy::too_many_arguments)]
fn vert_ref_plane_k<const K: usize>(
    ring: &[u8],
    ring_mask: usize,
    width: usize,
    start: usize,
    weights: &[i64],
    half32: i32,
    shift: u32,
    dst: &mut [u8],
) {
    let w: [i32; K] = std::array::from_fn(|t| weights[t] as i32);
    let rows: [&[u8]; K] = std::array::from_fn(|t| {
        let s = ((start + t) & ring_mask) * width;
        &ring[s..s + width]
    });
    let dst = &mut dst[..width];
    for i in 0..width {
        let mut sum = half32;
        for t in 0..K {
            sum += i32::from(rows[t][i]) * w[t];
        }
        dst[i] = (sum >> shift).clamp(0, 255) as u8;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn vert_ref_plane_row(
    ring: &[u8],
    ring_mask: usize,
    width: usize,
    start: usize,
    weights: &[i64],
    half: i64,
    shift: u32,
    fits_i32: bool,
    fits_maddwd: bool,
    dst: &mut [u8],
    acc32: &mut [i32],
    acc64: &mut [i64],
) {
    if fits_i32 {
        let half32 = half as i32;
        if simd::try_vert_ref_ring_i32(
            ring,
            ring_mask,
            width,
            start,
            weights,
            half32,
            shift,
            fits_maddwd,
            dst,
        ) {
            return;
        }
        match weights.len() {
            1 => {
                vert_ref_plane_k::<1>(ring, ring_mask, width, start, weights, half32, shift, dst);
                return;
            }
            2 => {
                vert_ref_plane_k::<2>(ring, ring_mask, width, start, weights, half32, shift, dst);
                return;
            }
            3 => {
                vert_ref_plane_k::<3>(ring, ring_mask, width, start, weights, half32, shift, dst);
                return;
            }
            4 => {
                vert_ref_plane_k::<4>(ring, ring_mask, width, start, weights, half32, shift, dst);
                return;
            }
            5 => {
                vert_ref_plane_k::<5>(ring, ring_mask, width, start, weights, half32, shift, dst);
                return;
            }
            6 => {
                vert_ref_plane_k::<6>(ring, ring_mask, width, start, weights, half32, shift, dst);
                return;
            }
            7 => {
                vert_ref_plane_k::<7>(ring, ring_mask, width, start, weights, half32, shift, dst);
                return;
            }
            8 => {
                vert_ref_plane_k::<8>(ring, ring_mask, width, start, weights, half32, shift, dst);
                return;
            }
            _ => {}
        }
        let tile = acc32.len();
        let mut col = 0;
        while col < width {
            let n = (width - col).min(tile);
            let acc = &mut acc32[..n];
            acc.fill(half32);
            let mut tap = 0usize;
            while tap + 4 <= weights.len() {
                let w0 = weights[tap] as i32;
                let w1 = weights[tap + 1] as i32;
                let w2 = weights[tap + 2] as i32;
                let w3 = weights[tap + 3] as i32;
                let s0 = ((start + tap) & ring_mask) * width + col;
                let s1 = ((start + tap + 1) & ring_mask) * width + col;
                let s2 = ((start + tap + 2) & ring_mask) * width + col;
                let s3 = ((start + tap + 3) & ring_mask) * width + col;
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
                    let s = ((start + tap) & ring_mask) * width + col;
                    let srow = &ring[s..s + n];
                    for (a, &byte) in acc.iter_mut().zip(srow) {
                        *a += i32::from(byte) * w32;
                    }
                }
                tap += 1;
            }
            for (d, &sum) in dst[col..col + n].iter_mut().zip(acc.iter()) {
                *d = (sum >> shift).clamp(0, 255) as u8;
            }
            col += n;
        }
    } else {
        let tile = acc64.len();
        let mut col = 0;
        while col < width {
            let n = (width - col).min(tile);
            let acc = &mut acc64[..n];
            acc.fill(half);
            let mut tap = 0usize;
            while tap + 4 <= weights.len() {
                let w0 = weights[tap];
                let w1 = weights[tap + 1];
                let w2 = weights[tap + 2];
                let w3 = weights[tap + 3];
                let s0 = ((start + tap) & ring_mask) * width + col;
                let s1 = ((start + tap + 1) & ring_mask) * width + col;
                let s2 = ((start + tap + 2) & ring_mask) * width + col;
                let s3 = ((start + tap + 3) & ring_mask) * width + col;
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
                    let s = ((start + tap) & ring_mask) * width + col;
                    let srow = &ring[s..s + n];
                    for (a, &byte) in acc.iter_mut().zip(srow) {
                        *a += i64::from(byte) * weight;
                    }
                }
                tap += 1;
            }
            for (d, &sum) in dst[col..col + n].iter_mut().zip(acc.iter()) {
                *d = (sum >> shift).clamp(0, 255) as u8;
            }
            col += n;
        }
    }
}

/// Thread-local planar L2 sliding ring for `Profile::Reference` resampling.
/// Resamples 2 RGB source rows at a time directly into planar `(R, G, B)` ring
/// slots (sharing horizontal weights across all 6 lanes without deinterleaving),
/// then runs single-pass fused register-only vertical convolutions.
struct RefRowRing {
    r: Vec<u8>,
    g: Vec<u8>,
    b: Vec<u8>,
    row_id: Vec<usize>,
    mask: usize,
    dw: usize,
    acc32: [i32; 1024],
    acc64: [i64; 1024],
    tile_scratch: simd::HorizTileScratch,
}

impl RefRowRing {
    fn new(y_cap: usize, dw: usize) -> Self {
        let ring_len = (y_cap + 8).next_power_of_two().max(16);
        Self {
            r: vec![0u8; ring_len * dw],
            g: vec![0u8; ring_len * dw],
            b: vec![0u8; ring_len * dw],
            row_id: vec![usize::MAX; ring_len],
            mask: ring_len - 1,
            dw,
            acc32: [0i32; 1024],
            acc64: [0i64; 1024],
            tile_scratch: simd::HorizTileScratch::new(),
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn ensure_span(
        &mut self,
        src: &[u8],
        src_stride: usize,
        x_axis: &Axis,
        x_values: &[i64],
        x_weights_i32: &[i32],
        x_plan: Option<&RefXPlan>,
        x_madd_plan: Option<&simd::RefXMaddPlan>,
        x_fits_i32: bool,
        x_half: i64,
        x_shift: u32,
        start: usize,
        len: usize,
        band_max_src: usize,
        y_dense: bool,
    ) {
        let dw = self.dw;
        let ring_len = self.mask + 1;
        let end = start + len;
        let mut src_y = start;
        if x_axis.identity {
            while src_y < end {
                let slot = src_y & self.mask;
                if self.row_id[slot] != src_y {
                    let srow = &src[src_y * src_stride..(src_y + 1) * src_stride];
                    let o = slot * dw;
                    simd::deinterleave_rgb_fast(
                        srow,
                        &mut self.r[o..o + dw],
                        &mut self.g[o..o + dw],
                        &mut self.b[o..o + dw],
                    );
                    self.row_id[slot] = src_y;
                }
                src_y += 1;
            }
            return;
        }
        let x_half32 = x_half as i32;
        let prefetch_limit = if y_dense {
            band_max_src.min(start + ring_len)
        } else {
            end
        };
        while src_y < end {
            let slot = src_y & self.mask;
            if self.row_id[slot] != src_y {
                if x_madd_plan.is_some()
                    && src_y + 8 <= prefetch_limit
                    && slot + 8 <= ring_len
                    && self.row_id[slot + 1] != src_y + 1
                    && self.row_id[slot + 2] != src_y + 2
                    && self.row_id[slot + 3] != src_y + 3
                    && self.row_id[slot + 4] != src_y + 4
                    && self.row_id[slot + 5] != src_y + 5
                    && self.row_id[slot + 6] != src_y + 6
                    && self.row_id[slot + 7] != src_y + 7
                {
                    let srcs: [&[u8]; 8] = std::array::from_fn(|k| {
                        &src[(src_y + k) * src_stride..(src_y + k + 1) * src_stride]
                    });
                    let o = slot * dw;
                    if simd::try_horiz_ref_8rows_maddwd(
                        srcs,
                        x_axis,
                        x_madd_plan,
                        x_half32,
                        x_shift,
                        &mut self.r[o..o + 8 * dw],
                        &mut self.g[o..o + 8 * dw],
                        &mut self.b[o..o + 8 * dw],
                        dw,
                        &mut self.tile_scratch,
                    ) {
                        for k in 0..8 {
                            self.row_id[slot + k] = src_y + k;
                        }
                        src_y += 8;
                        continue;
                    }
                }
                if x_fits_i32
                    && src_y + 2 <= prefetch_limit
                    && slot + 2 <= ring_len
                    && self.row_id[slot + 1] != src_y + 1
                {
                    let s0 = &src[src_y * src_stride..(src_y + 1) * src_stride];
                    let s1 = &src[(src_y + 1) * src_stride..(src_y + 2) * src_stride];
                    let o = slot * dw;
                    let (dr0, dr1) = self.r[o..o + 2 * dw].split_at_mut(dw);
                    let (dg0, dg1) = self.g[o..o + 2 * dw].split_at_mut(dw);
                    let (db0, db1) = self.b[o..o + 2 * dw].split_at_mut(dw);
                    horiz_ref_rgb_two_rows_planar_i32(
                        s0,
                        s1,
                        x_axis,
                        x_weights_i32,
                        x_plan,
                        x_half32,
                        x_shift,
                        dr0,
                        dr1,
                        dg0,
                        dg1,
                        db0,
                        db1,
                    );
                    self.row_id[slot] = src_y;
                    self.row_id[slot + 1] = src_y + 1;
                    src_y += 2;
                    continue;
                }
                let srow = &src[src_y * src_stride..(src_y + 1) * src_stride];
                let o = slot * dw;
                if x_fits_i32 {
                    horiz_ref_rgb_one_row_planar_i32(
                        srow,
                        x_axis,
                        x_weights_i32,
                        x_plan,
                        x_half32,
                        x_shift,
                        &mut self.r[o..o + dw],
                        &mut self.g[o..o + dw],
                        &mut self.b[o..o + dw],
                    );
                } else {
                    horiz_ref_rgb_one_row_planar_i64(
                        srow,
                        x_axis,
                        x_values,
                        x_half,
                        x_shift,
                        &mut self.r[o..o + dw],
                        &mut self.g[o..o + dw],
                        &mut self.b[o..o + dw],
                    );
                }
                self.row_id[slot] = src_y;
            }
            src_y += 1;
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn eval_row_planar(
        &mut self,
        src: &[u8],
        src_stride: usize,
        x_axis: &Axis,
        x_values: &[i64],
        x_weights_i32: &[i32],
        x_plan: Option<&RefXPlan>,
        x_madd_plan: Option<&simd::RefXMaddPlan>,
        x_fits_i32: bool,
        x_half: i64,
        x_shift: u32,
        y_axis: &Axis,
        y_values: &[i64],
        y_fits_i32: &[bool],
        y_fits_maddwd: &[bool],
        y_half: i64,
        y_shift: u32,
        out_y: usize,
        band_max_src: usize,
        y_dense: bool,
        dst_r: &mut [u8],
        dst_g: &mut [u8],
        dst_b: &mut [u8],
    ) {
        if y_axis.identity {
            self.ensure_span(
                src,
                src_stride,
                x_axis,
                x_values,
                x_weights_i32,
                x_plan,
                x_madd_plan,
                x_fits_i32,
                x_half,
                x_shift,
                out_y,
                1,
                band_max_src,
                true,
            );
            let o = (out_y & self.mask) * self.dw;
            dst_r.copy_from_slice(&self.r[o..o + self.dw]);
            dst_g.copy_from_slice(&self.g[o..o + self.dw]);
            dst_b.copy_from_slice(&self.b[o..o + self.dw]);
            return;
        }
        let start = y_axis.start[out_y] as usize;
        let len = y_axis.len[out_y] as usize;
        self.ensure_span(
            src,
            src_stride,
            x_axis,
            x_values,
            x_weights_i32,
            x_plan,
            x_madd_plan,
            x_fits_i32,
            x_half,
            x_shift,
            start,
            len,
            band_max_src,
            y_dense,
        );
        let weights = &y_values[out_y * y_axis.cap..out_y * y_axis.cap + len];
        let fits = y_fits_i32[out_y];
        let fits_madd = y_fits_maddwd[out_y];
        vert_ref_plane_row(
            &self.r,
            self.mask,
            self.dw,
            start,
            weights,
            y_half,
            y_shift,
            fits,
            fits_madd,
            dst_r,
            &mut self.acc32,
            &mut self.acc64,
        );
        vert_ref_plane_row(
            &self.g,
            self.mask,
            self.dw,
            start,
            weights,
            y_half,
            y_shift,
            fits,
            fits_madd,
            dst_g,
            &mut self.acc32,
            &mut self.acc64,
        );
        vert_ref_plane_row(
            &self.b,
            self.mask,
            self.dw,
            start,
            weights,
            y_half,
            y_shift,
            fits,
            fits_madd,
            dst_b,
            &mut self.acc32,
            &mut self.acc64,
        );
    }
}

/// Fused DeepSeek V4.1 row-major resampler, 127-gray contain-padder, and
/// `[capacity, 3, 14, 14]` patch packer. Eliminates both full-image RGB
/// intermediates (`fitted` and `pixels`), the single-threaded pad copy, and
/// the second thread pool while producing bit-identical `f32` and `i64` output.
pub(super) fn resample_and_pack_row_major(
    rgb: &[u8],
    sw: usize,
    sh: usize,
    (dw, dh): (usize, usize),
    (hp, wp, capacity, stretch): (usize, usize, usize, bool),
) -> (Vec<f32>, Vec<i64>) {
    const DS_PATCH: usize = 14;
    const PLANE: usize = DS_PATCH * DS_PATCH;
    let (fit_w, fit_h, left, top) = if stretch {
        (dw, dh, 0usize, 0usize)
    } else {
        let source_ratio = sw as f64 / sh as f64;
        let target_ratio = dw as f64 / dh as f64;
        let (fw, fh) = if source_ratio > target_ratio {
            (dw, (dw as f64 / source_ratio).round_ties_even() as usize)
        } else {
            ((dh as f64 * source_ratio).round_ties_even() as usize, dh)
        };
        let l = ((dw - fw) as f64 / 2.0).round_ties_even() as usize;
        let t = ((dh - fh) as f64 / 2.0).round_ties_even() as usize;
        (fw, fh, l, t)
    };
    if fit_w == 0
        || fit_h == 0
        || left + fit_w > dw
        || top + fit_h > dh
        || (sh > fit_h && sh > sw.saturating_mul(100))
    {
        let resized = if stretch {
            resample_rgb8(rgb, sw, sh, dw, dh)
        } else {
            pad_rgb8(rgb, sw, sh, dw, dh)
        };
        return pack_row_major_patches(&resized, dw, hp, wp, capacity);
    }

    let x_axis = Axis::plan(sw, fit_w, Profile::Reference);
    let y_axis = Axis::plan(sh, fit_h, Profile::Reference);
    let (x_values, x_shift) = x_axis.fixed_weights();
    let (y_values, y_shift) = y_axis.fixed_weights();
    let x_half = 1i64 << (x_shift - 1);
    let y_half = 1i64 << (y_shift - 1);
    let x_fits_i32 = !x_axis.identity
        && (0..fit_w).all(|out_x| {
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
    let x_plan = RefXPlan::from_axis(&x_axis, &x_weights_i32, x_fits_i32, sw);
    let x_madd_plan = simd::RefXMaddPlan::from_axis(&x_axis, x_values, x_half);
    let y_fits_i32: Vec<bool> = (0..fit_h)
        .map(|out_y| {
            let len = y_axis.len[out_y] as usize;
            row_fits_i32(
                &y_values[out_y * y_axis.cap..out_y * y_axis.cap + len],
                y_half,
            )
        })
        .collect();
    let y_fits_maddwd: Vec<bool> = (0..fit_h)
        .map(|out_y| {
            let len = y_axis.len[out_y] as usize;
            simd::row_fits_maddwd(
                &y_values[out_y * y_axis.cap..out_y * y_axis.cap + len],
                y_half,
            )
        })
        .collect();
    // Antialiased Profile::Reference support (`2 * scale.max(1)`) covers every
    // source row at all downscale ratios, so prefetching ahead never wastes rows.
    let y_dense = true;
    let src_stride = sw * 3;
    let total_floats = capacity * ROW_MAJOR_FLOATS;
    let total_pos = capacity * 2;
    let mut pixel_values: Vec<f32> = Vec::with_capacity(total_floats);
    let mut position_ids: Vec<i64> = Vec::with_capacity(total_pos);
    let px_spare = &mut pixel_values.spare_capacity_mut()[..total_floats];
    let pos_spare = &mut position_ids.spare_capacity_mut()[..total_pos];
    let live_floats = hp * wp * ROW_MAJOR_FLOATS;
    let live_pos = hp * wp * 2;
    let row_floats = wp * ROW_MAJOR_FLOATS;
    let row_pos = wp * 2;

    let run_band =
        |row_start: usize, px_band: &mut [MaybeUninit<f32>], pos_band: &mut [MaybeUninit<i64>]| {
            let band_rows = px_band.len() / row_floats;
            let first_dst_y = row_start * DS_PATCH;
            let last_dst_y = (row_start + band_rows) * DS_PATCH;
            let fit_lo = first_dst_y.saturating_sub(top).min(fit_h);
            let fit_hi = last_dst_y.saturating_sub(top).min(fit_h);
            let band_max_src = if fit_lo < fit_hi {
                y_axis.band_max_src(fit_lo, fit_hi)
            } else {
                0
            };
            let mut ring = RefRowRing::new(y_axis.cap, fit_w);
            let mut strip_r = vec![127u8; DS_PATCH * dw];
            let mut strip_g = vec![127u8; DS_PATCH * dw];
            let mut strip_b = vec![127u8; DS_PATCH * dw];
            let mut row_dirty = [false; DS_PATCH];
            for (local_row, (px_row, id_row)) in px_band
                .chunks_exact_mut(row_floats)
                .zip(pos_band.chunks_exact_mut(row_pos))
                .enumerate()
            {
                let row = row_start + local_row;
                for (y, dirty) in row_dirty.iter_mut().enumerate() {
                    let dst_y = row * DS_PATCH + y;
                    let off = y * dw + left;
                    if dst_y >= top && dst_y < top + fit_h {
                        ring.eval_row_planar(
                            rgb,
                            src_stride,
                            &x_axis,
                            x_values,
                            &x_weights_i32,
                            x_plan.as_ref(),
                            x_madd_plan.as_ref(),
                            x_fits_i32,
                            x_half,
                            x_shift,
                            &y_axis,
                            y_values,
                            &y_fits_i32,
                            &y_fits_maddwd,
                            y_half,
                            y_shift,
                            dst_y - top,
                            band_max_src,
                            y_dense,
                            &mut strip_r[off..off + fit_w],
                            &mut strip_g[off..off + fit_w],
                            &mut strip_b[off..off + fit_w],
                        );
                        *dirty = true;
                    } else if *dirty {
                        strip_r[off..off + fit_w].fill(127);
                        strip_g[off..off + fit_w].fill(127);
                        strip_b[off..off + fit_w].fill(127);
                        *dirty = false;
                    }
                }
                for (column, (patch_dst, pos_dst)) in px_row
                    .chunks_exact_mut(ROW_MAJOR_FLOATS)
                    .zip(id_row.chunks_exact_mut(2))
                    .enumerate()
                {
                    pos_dst[0].write(row as i64);
                    pos_dst[1].write(column as i64);
                    let (c0, rest) = patch_dst.split_at_mut(PLANE);
                    let (c1, c2) = rest.split_at_mut(PLANE);
                    let col_x = column * DS_PATCH;
                    for y in 0..DS_PATCH {
                        let src_off = y * dw + col_x;
                        let dst_off = y * DS_PATCH;
                        simd::write_row_major_norm14(
                            &strip_r[src_off..src_off + DS_PATCH],
                            &mut c0[dst_off..dst_off + DS_PATCH],
                            &ROW_MAJOR_NORM_LUT,
                        );
                        simd::write_row_major_norm14(
                            &strip_g[src_off..src_off + DS_PATCH],
                            &mut c1[dst_off..dst_off + DS_PATCH],
                            &ROW_MAJOR_NORM_LUT,
                        );
                        simd::write_row_major_norm14(
                            &strip_b[src_off..src_off + DS_PATCH],
                            &mut c2[dst_off..dst_off + DS_PATCH],
                            &ROW_MAJOR_NORM_LUT,
                        );
                    }
                }
            }
        };

    let threads =
        vision_threads(fit_h.saturating_mul(fit_w).max(sh.saturating_mul(fit_w))).min(hp.max(1));
    if threads <= 1 {
        run_band(0, &mut px_spare[..live_floats], &mut pos_spare[..live_pos]);
    } else {
        let per = hp.div_ceil(threads);
        let bands = hp.div_ceil(per);
        let px_ptr = simd::SyncMutPtr::new(px_spare.as_mut_ptr());
        let pos_ptr = simd::SyncMutPtr::new(pos_spare.as_mut_ptr());
        simd::run_bands_parallel(bands, threads, |band_idx| {
            let row_start = band_idx * per;
            let rows = (hp - row_start).min(per);
            // SAFETY: Bands partition live rows into disjoint slices `< live_floats/live_pos`.
            let (px_band, pos_band) = unsafe {
                (
                    px_ptr.slice_mut(row_start * row_floats, rows * row_floats),
                    pos_ptr.slice_mut(row_start * row_pos, rows * row_pos),
                )
            };
            run_band(row_start, px_band, pos_band);
        });
    }
    simd::fill_uninit_parallel(&mut px_spare[live_floats..], 0.0f32, threads);
    simd::fill_uninit_parallel(&mut pos_spare[live_pos..], 0i64, threads);
    // SAFETY: Both live prefixes and padded tails are completely initialized above.
    unsafe {
        pixel_values.set_len(total_floats);
        position_ids.set_len(total_pos);
    }
    (pixel_values, position_ids)
}

/// Resize an RGB8 image with the row-major staging profile. A very tall source
/// shrinks vertically first; that order is what the recorded staging shows.
///
/// For the common `x`-then-`y` path (`dw != sw && dh != sh`), horizontal and
/// vertical passes fuse per thread through an L2-resident planar sliding ring
/// with 2-row direct-RGB prefetch batching and single-pass vertical kernels,
/// eliminating the full-height intermediate allocation and second thread
/// barrier while producing bit-exact output.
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
    let x_plan = RefXPlan::from_axis(&x_axis, &x_weights_i32, x_fits_i32, sw);
    let x_madd_plan = simd::RefXMaddPlan::from_axis(&x_axis, x_values, x_half);
    let y_fits_i32: Vec<bool> = (0..dh)
        .map(|out_y| {
            let len = y_axis.len[out_y] as usize;
            row_fits_i32(
                &y_values[out_y * y_axis.cap..out_y * y_axis.cap + len],
                y_half,
            )
        })
        .collect();
    let y_fits_maddwd: Vec<bool> = (0..dh)
        .map(|out_y| {
            let len = y_axis.len[out_y] as usize;
            simd::row_fits_maddwd(
                &y_values[out_y * y_axis.cap..out_y * y_axis.cap + len],
                y_half,
            )
        })
        .collect();
    let y_dense = true;
    let src_stride = sw * 3;
    let row_bytes = dw * 3;
    let mut out = vec![0u8; dh * row_bytes];
    let run_band = |row_start: usize, dst_band: &mut [u8]| {
        let rows = dst_band.len() / row_bytes;
        let band_max_src = y_axis.band_max_src(row_start, row_start + rows);
        let mut ring = RefRowRing::new(y_axis.cap, dw);
        let mut dr = vec![0u8; dw];
        let mut dg = vec![0u8; dw];
        let mut db = vec![0u8; dw];
        for (local_y, drow) in dst_band.chunks_exact_mut(row_bytes).enumerate() {
            let out_y = row_start + local_y;
            ring.eval_row_planar(
                src,
                src_stride,
                &x_axis,
                x_values,
                &x_weights_i32,
                x_plan.as_ref(),
                x_madd_plan.as_ref(),
                x_fits_i32,
                x_half,
                x_shift,
                &y_axis,
                y_values,
                &y_fits_i32,
                &y_fits_maddwd,
                y_half,
                y_shift,
                out_y,
                band_max_src,
                y_dense,
                &mut dr,
                &mut dg,
                &mut db,
            );
            for (((px, &r), &g), &b) in drow.chunks_exact_mut(3).zip(&dr).zip(&dg).zip(&db) {
                px[0] = r;
                px[1] = g;
                px[2] = b;
            }
        }
    };
    let threads = vision_threads(dh.saturating_mul(dw).max(sh.saturating_mul(dw))).min(dh.max(1));
    if threads <= 1 {
        run_band(0, &mut out);
    } else {
        let rows_per = dh.div_ceil(threads);
        let bands = dh.div_ceil(rows_per);
        let ptr = simd::SyncMutPtr::new(out.as_mut_ptr());
        simd::run_bands_parallel(bands, threads, |band_idx| {
            let row_start = band_idx * rows_per;
            let rows = (dh - row_start).min(rows_per);
            // SAFETY: Bands partition `[0..dh*row_bytes]` into disjoint row ranges.
            let dst_band = unsafe { ptr.slice_mut(row_start * row_bytes, rows * row_bytes) };
            run_band(row_start, dst_band);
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
mod tests;

