//! Pre-compiled order-4 Engram prefill window layouts (`Full24` DP4-EP4,
//! `CompactTp4` / `CompactTp2`, `StridedTp4`, and general owned/mixed blocks).

use super::{order4_history, order4_words, ColumnHash, OwnedCol};
use std::ops::Range;
#[cfg(target_arch = "x86_64")]
use std::sync::atomic::{AtomicU8, Ordering};

/// Decoupled token-map gather tile width. Separating 32 `token_map` lookups and
/// their rolling n-gram XORs from the 6–24 head `PrefillCol` reductions lets
/// the out-of-order engine overlap L2 `token_map` misses across the tile and
/// keeps each reduction loop's working set small and register-resident.
pub(super) const ORDER4_TILE: usize = 32;

/// Cached runtime AVX2 availability (`0` = unprobed, `1` = unavailable, `2` = available).
/// Strictly AVX2 (zero AVX-512) so Zen-3 / EPYC Milan hosts take the fast path.
#[cfg(target_arch = "x86_64")]
#[inline]
fn avx2_available() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let has = std::is_x86_feature_detected!("avx2");
            STATE.store(if has { 2 } else { 1 }, Ordering::Relaxed);
            has
        }
    }
}

/// Precomputed constants for exact 64-bit `word % prime + offset` reduction via
/// AVX2 `vpmuludq` + `vpsrlvq` for any `2 <= prime < 2^31`.
///
/// Proof of exactness for all `word in 0..=u64::MAX` and `2 <= p < 2^31`:
/// - `s = 64 - (p - 1).leading_zeros() in 1..=31`, so `2^(s-1) < p <= 2^s`.
/// - `k32 = (2^32) % p < p < 2^31`.
/// - `m = floor(2^(31 + s) / p) < 2^32` (fits in `u32` for `vpmuludq`).
/// - `w1 = (word >> 32) * k32 + (word as u32) <= (2^32 - 1) * p < 2^(32 + s) <= 2^63`,
///   congruent to `word (mod p)` and non-negative as `i64`.
/// - `a = w1 >> s < 2^32` (fits in `u32`), `q = (a * m) >> 31 <= floor(w1 / p) < 2^32`.
/// - Residual `r = w1 - q * p >= 0`; setting `u = p / 2^s in (0.5, 1]`,
///   `r / p < 1/u + 2u + 1 <= 4`, so `0 <= r < 4*p < 2^33`.
/// - Two branchless signed conditional subtracts (`2*p`, then `p`) reduce `r`
///   into `[0, p)` identically to `word % p`.
#[cfg(target_arch = "x86_64")]
#[derive(Debug, Clone, Copy)]
pub(super) struct Avx2ColParams {
    k32: u64,
    shift: u64,
    mul: u64,
    prime: u64,
    prime_m1: u64,
    prime2: u64,
    prime2_m1: u64,
    offset: u64,
}

#[cfg(target_arch = "x86_64")]
impl Avx2ColParams {
    fn from_col(col: PrefillCol) -> Option<Self> {
        let p = col.prime;
        if !(2..((1u64) << 31)).contains(&p) {
            return None;
        }
        let s = 64 - (p - 1).leading_zeros();
        let k32 = (1u64 << 32) % p;
        let mul = ((1u128 << (31 + s)) / u128::from(p)) as u64;
        debug_assert!(mul <= u64::from(u32::MAX));
        Some(Self {
            k32,
            shift: u64::from(s),
            mul,
            prime: p,
            prime_m1: p - 1,
            prime2: p * 2,
            prime2_m1: p * 2 - 1,
            offset: col.offset,
        })
    }
}

/// Packed 4-column AVX2 parameters for simultaneous 4-head reduction (`Full24` / `CompactTp2`).
#[cfg(target_arch = "x86_64")]
#[derive(Debug, Clone, Copy)]
pub(super) struct Avx2QuadCols {
    k32: [i64; 4],
    shift: [i64; 4],
    mul: [i64; 4],
    prime: [i64; 4],
    prime_m1: [i64; 4],
    prime2: [i64; 4],
    prime2_m1: [i64; 4],
    offset: [i64; 4],
}

#[cfg(target_arch = "x86_64")]
impl Avx2QuadCols {
    fn from_cols(cols: [PrefillCol; 4]) -> Option<Self> {
        let p0 = Avx2ColParams::from_col(cols[0])?;
        let p1 = Avx2ColParams::from_col(cols[1])?;
        let p2 = Avx2ColParams::from_col(cols[2])?;
        let p3 = Avx2ColParams::from_col(cols[3])?;
        Some(Self {
            k32: [p0.k32 as i64, p1.k32 as i64, p2.k32 as i64, p3.k32 as i64],
            shift: [
                p0.shift as i64,
                p1.shift as i64,
                p2.shift as i64,
                p3.shift as i64,
            ],
            mul: [p0.mul as i64, p1.mul as i64, p2.mul as i64, p3.mul as i64],
            prime: [
                p0.prime as i64,
                p1.prime as i64,
                p2.prime as i64,
                p3.prime as i64,
            ],
            prime_m1: [
                p0.prime_m1 as i64,
                p1.prime_m1 as i64,
                p2.prime_m1 as i64,
                p3.prime_m1 as i64,
            ],
            prime2: [
                p0.prime2 as i64,
                p1.prime2 as i64,
                p2.prime2 as i64,
                p3.prime2 as i64,
            ],
            prime2_m1: [
                p0.prime2_m1 as i64,
                p1.prime2_m1 as i64,
                p2.prime2_m1 as i64,
                p3.prime2_m1 as i64,
            ],
            offset: [
                p0.offset as i64,
                p1.offset as i64,
                p2.offset as i64,
                p3.offset as i64,
            ],
        })
    }
}

/// Core 4-lane exact reduction `word % prime + offset` on four 64-bit lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn avx2_reduce4(
    v_word: std::arch::x86_64::__m256i,
    v_lo32_mask: std::arch::x86_64::__m256i,
    v_k32: std::arch::x86_64::__m256i,
    v_shift: std::arch::x86_64::__m256i,
    v_mul: std::arch::x86_64::__m256i,
    v_p: std::arch::x86_64::__m256i,
    v_p_m1: std::arch::x86_64::__m256i,
    v_2p: std::arch::x86_64::__m256i,
    v_2p_m1: std::arch::x86_64::__m256i,
    v_offset: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let v_hi = _mm256_srli_epi64::<32>(v_word);
    let v_lo = _mm256_and_si256(v_word, v_lo32_mask);
    let v_w1 = _mm256_add_epi64(_mm256_mul_epu32(v_hi, v_k32), v_lo);
    let v_a = _mm256_srlv_epi64(v_w1, v_shift);
    let v_q = _mm256_srli_epi64::<31>(_mm256_mul_epu32(v_a, v_mul));
    let v_qp = _mm256_mul_epu32(v_q, v_p);
    let mut v_r = _mm256_sub_epi64(v_w1, v_qp);
    let m2 = _mm256_cmpgt_epi64(v_r, v_2p_m1);
    v_r = _mm256_sub_epi64(v_r, _mm256_and_si256(m2, v_2p));
    let m1 = _mm256_cmpgt_epi64(v_r, v_p_m1);
    v_r = _mm256_sub_epi64(v_r, _mm256_and_si256(m1, v_p));
    _mm256_add_epi64(v_r, v_offset)
}

/// Reduce one 32-token tile for a 4-head group, writing 4 contiguous `i64`s at
/// `dst_base + t * stride + col_off` for every `t in 0..ORDER4_TILE`.
/// Processes two tokens interleaved per iteration to hide `vpmuludq` latency
/// across execution ports.
///
/// # Safety
/// Caller must ensure AVX2 is supported on the current CPU and `dst_tile` has
/// length `>= ORDER4_TILE * stride` with `col_off + 4 <= stride`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_fill_quad_group_tile(
    quad: &Avx2QuadCols,
    order_words: &[u64; ORDER4_TILE],
    dst_tile: &mut [std::mem::MaybeUninit<i64>],
    stride: usize,
    col_off: usize,
) {
    use std::arch::x86_64::*;
    debug_assert!(dst_tile.len() >= ORDER4_TILE * stride && col_off + 4 <= stride);
    let v_lo32 = _mm256_set1_epi64x(0xffff_ffff);
    // SAFETY: Each field of `Avx2QuadCols` is `[i64; 4]` (32 valid bytes).
    let v_k32 = _mm256_loadu_si256(quad.k32.as_ptr().cast());
    let v_shift = _mm256_loadu_si256(quad.shift.as_ptr().cast());
    let v_mul = _mm256_loadu_si256(quad.mul.as_ptr().cast());
    let v_p = _mm256_loadu_si256(quad.prime.as_ptr().cast());
    let v_p_m1 = _mm256_loadu_si256(quad.prime_m1.as_ptr().cast());
    let v_2p = _mm256_loadu_si256(quad.prime2.as_ptr().cast());
    let v_2p_m1 = _mm256_loadu_si256(quad.prime2_m1.as_ptr().cast());
    let v_offset = _mm256_loadu_si256(quad.offset.as_ptr().cast());
    let base = dst_tile.as_mut_ptr().cast::<i64>();
    let mut t = 0usize;
    while t < ORDER4_TILE {
        let vw0 = _mm256_set1_epi64x(order_words[t] as i64);
        let vw1 = _mm256_set1_epi64x(order_words[t + 1] as i64);
        let hi0 = _mm256_srli_epi64::<32>(vw0);
        let hi1 = _mm256_srli_epi64::<32>(vw1);
        let lo0 = _mm256_and_si256(vw0, v_lo32);
        let lo1 = _mm256_and_si256(vw1, v_lo32);
        let w1_0 = _mm256_add_epi64(_mm256_mul_epu32(hi0, v_k32), lo0);
        let w1_1 = _mm256_add_epi64(_mm256_mul_epu32(hi1, v_k32), lo1);
        let a0 = _mm256_srlv_epi64(w1_0, v_shift);
        let a1 = _mm256_srlv_epi64(w1_1, v_shift);
        let q0 = _mm256_srli_epi64::<31>(_mm256_mul_epu32(a0, v_mul));
        let q1 = _mm256_srli_epi64::<31>(_mm256_mul_epu32(a1, v_mul));
        let mut r0 = _mm256_sub_epi64(w1_0, _mm256_mul_epu32(q0, v_p));
        let mut r1 = _mm256_sub_epi64(w1_1, _mm256_mul_epu32(q1, v_p));
        let m2_0 = _mm256_cmpgt_epi64(r0, v_2p_m1);
        let m2_1 = _mm256_cmpgt_epi64(r1, v_2p_m1);
        r0 = _mm256_sub_epi64(r0, _mm256_and_si256(m2_0, v_2p));
        r1 = _mm256_sub_epi64(r1, _mm256_and_si256(m2_1, v_2p));
        let m1_0 = _mm256_cmpgt_epi64(r0, v_p_m1);
        let m1_1 = _mm256_cmpgt_epi64(r1, v_p_m1);
        r0 = _mm256_sub_epi64(r0, _mm256_and_si256(m1_0, v_p));
        r1 = _mm256_sub_epi64(r1, _mm256_and_si256(m1_1, v_p));
        let out0 = _mm256_add_epi64(r0, v_offset);
        let out1 = _mm256_add_epi64(r1, v_offset);
        // SAFETY: `t + 1 < ORDER4_TILE` (`ORDER4_TILE == 32` is even) and
        // `col_off + 4 <= stride`, so both 4-element stores stay within `dst_tile`.
        _mm256_storeu_si256(base.add(t * stride + col_off).cast(), out0);
        _mm256_storeu_si256(base.add((t + 1) * stride + col_off).cast(), out1);
        t += 2;
    }
}

/// Reduce one 32-token tile for `CompactTp4` (6 heads: `[a, b]` on `w0`,
/// `[c, d]` on `w1`, `[e, f]` on `w2`): packs `[a, b, c, d]` into one AVX2
/// `Avx2QuadCols` writing 4 contiguous `i64`s at `dst[t * 6 .. t * 6 + 4]` with
/// zero store-forwarding stalls, paired with register-resident scalar `[e, f]`
/// on the integer ALU1 pipe into `dst[t * 6 + 4 .. t * 6 + 6]`.
///
/// # Safety
/// Caller must ensure AVX2 is supported on the current CPU and `dst_tile` has
/// length `>= ORDER4_TILE * 6`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_fill_compact_tp4_tile(
    quad01: &Avx2QuadCols,
    e: PrefillCol,
    f: PrefillCol,
    words: &[[u64; ORDER4_TILE]; 3],
    dst_tile: &mut [std::mem::MaybeUninit<i64>],
) {
    use std::arch::x86_64::*;
    debug_assert!(dst_tile.len() >= ORDER4_TILE * 6);
    let v_lo32 = _mm256_set1_epi64x(0xffff_ffff);
    // SAFETY: Each field of `Avx2QuadCols` is `[i64; 4]` (32 valid bytes).
    let v_k32 = _mm256_loadu_si256(quad01.k32.as_ptr().cast());
    let v_shift = _mm256_loadu_si256(quad01.shift.as_ptr().cast());
    let v_mul = _mm256_loadu_si256(quad01.mul.as_ptr().cast());
    let v_p = _mm256_loadu_si256(quad01.prime.as_ptr().cast());
    let v_p_m1 = _mm256_loadu_si256(quad01.prime_m1.as_ptr().cast());
    let v_2p = _mm256_loadu_si256(quad01.prime2.as_ptr().cast());
    let v_2p_m1 = _mm256_loadu_si256(quad01.prime2_m1.as_ptr().cast());
    let v_offset = _mm256_loadu_si256(quad01.offset.as_ptr().cast());
    let base = dst_tile.as_mut_ptr().cast::<i64>();
    let [w0, w1, w2] = words;
    for t in 0..ORDER4_TILE {
        let x = w0[t] as i64;
        let y = w1[t] as i64;
        let z = w2[t];
        let v_word = _mm256_set_epi64x(y, y, x, x);
        let v_out = avx2_reduce4(
            v_word, v_lo32, v_k32, v_shift, v_mul, v_p, v_p_m1, v_2p, v_2p_m1, v_offset,
        );
        // SAFETY: `t < ORDER4_TILE`, so `t * 6 .. t * 6 + 6` lies within `dst_tile`.
        let row = base.add(t * 6);
        _mm256_storeu_si256(row.cast(), v_out);
        *row.add(4) = e.row(z);
        *row.add(5) = f.row(z);
    }
}

/// Gather compressed ids for `tokens` into SoA `[w0, w1, w2]` arrays (one 256 B
/// contiguous slice per order), returning a bitmask whose bit `i` is set iff
/// `tokens[i]` is out-of-vocabulary. Uses an explicit mask rather than an
/// in-band sentinel so `token_map` may contain `u32::MAX`.
#[inline(always)]
fn fill_u32_words_tile_soa(
    token_map: &[u32],
    pad: u64,
    [m0, m1, m2, m3]: [u64; 4],
    history: &mut [u64; 3],
    tokens: &[u32; ORDER4_TILE],
    words: &mut [[u64; ORDER4_TILE]; 3],
) -> u32 {
    let mut cs = [0u32; ORDER4_TILE];
    let map_len = token_map.len();
    let mut dead_mask = 0u32;
    for i in 0..ORDER4_TILE {
        let idx = tokens[i] as usize;
        if idx < map_len {
            cs[i] = token_map[idx];
        } else {
            dead_mask |= 1u32 << i;
        }
    }
    let [mut h0, mut h1, mut h2] = *history;
    let [w0, w1, w2] = words;
    if dead_mask == 0 {
        for i in 0..ORDER4_TILE {
            let c = u64::from(cs[i]);
            let r1 = c.wrapping_mul(m0) ^ h0.wrapping_mul(m1);
            let r2 = r1 ^ h1.wrapping_mul(m2);
            let r3 = r2 ^ h2.wrapping_mul(m3);
            w0[i] = r1;
            w1[i] = r2;
            w2[i] = r3;
            h2 = h1;
            h1 = h0;
            h0 = c;
        }
    } else {
        for i in 0..ORDER4_TILE {
            if (dead_mask & (1u32 << i)) != 0 {
                h0 = pad;
                h1 = pad;
                h2 = pad;
                w0[i] = 0;
                w1[i] = 0;
                w2[i] = 0;
            } else {
                let c = u64::from(cs[i]);
                let r1 = c.wrapping_mul(m0) ^ h0.wrapping_mul(m1);
                let r2 = r1 ^ h1.wrapping_mul(m2);
                let r3 = r2 ^ h2.wrapping_mul(m3);
                w0[i] = r1;
                w1[i] = r2;
                w2[i] = r3;
                h2 = h1;
                h1 = h0;
                h0 = c;
            }
        }
    }
    *history = [h0, h1, h2];
    dead_mask
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn hash_full24_append(
    blocks: &[[PrefillCol; 8]; 3],
    #[cfg(target_arch = "x86_64")] avx2_quads: Option<&[Avx2QuadCols; 6]>,
    token_map: &[u32],
    pad: u64,
    multipliers: [u64; 4],
    mut history: [u64; 3],
    tokens: &[u32],
    out: &mut Vec<i64>,
) {
    let [b0, b1, b2] = blocks;
    let need = tokens.len() * 24;
    out.reserve(need);
    let base = out.len();
    let spare = &mut out.spare_capacity_mut()[..need];
    let mut words = [[0u64; ORDER4_TILE]; 3];
    let (chunks, rem_tokens) = tokens.as_chunks::<ORDER4_TILE>();
    let mut dst_tiles = spare.chunks_exact_mut(ORDER4_TILE * 24);
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = avx2_quads.is_some() && avx2_available();
    for (tc, dc) in chunks.iter().zip(&mut dst_tiles) {
        let dead_mask =
            fill_u32_words_tile_soa(token_map, pad, multipliers, &mut history, tc, &mut words);
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            let quads = avx2_quads.expect("checked above");
            // SAFETY: `avx2_available()` confirmed AVX2 support; `dc.len() == ORDER4_TILE * 24`
            // and every `col_off` in `{0, 4, 8, 12, 16, 20}` satisfies `col_off + 4 <= 24`,
            // initializing all 24 slots for every token in `0..ORDER4_TILE`.
            unsafe {
                avx2_fill_quad_group_tile(&quads[0], &words[0], dc, 24, 0);
                avx2_fill_quad_group_tile(&quads[1], &words[0], dc, 24, 4);
                avx2_fill_quad_group_tile(&quads[2], &words[1], dc, 24, 8);
                avx2_fill_quad_group_tile(&quads[3], &words[1], dc, 24, 12);
                avx2_fill_quad_group_tile(&quads[4], &words[2], dc, 24, 16);
                avx2_fill_quad_group_tile(&quads[5], &words[2], dc, 24, 20);
            }
            let mut dm = dead_mask;
            while dm != 0 {
                let idx = dm.trailing_zeros() as usize;
                dm &= dm - 1;
                for slot in &mut dc[idx * 24..(idx + 1) * 24] {
                    slot.write(-1);
                }
            }
            continue;
        }
        if dead_mask == 0 {
            for (idx, dst) in dc.chunks_exact_mut(24).enumerate() {
                let (x, y, z) = (words[0][idx], words[1][idx], words[2][idx]);
                for i in 0..8 {
                    dst[i].write(b0[i].row(x));
                }
                for i in 0..8 {
                    dst[8 + i].write(b1[i].row(y));
                }
                for i in 0..8 {
                    dst[16 + i].write(b2[i].row(z));
                }
            }
        } else {
            for (idx, dst) in dc.chunks_exact_mut(24).enumerate() {
                if (dead_mask & (1u32 << idx)) != 0 {
                    for slot in dst {
                        slot.write(-1);
                    }
                } else {
                    let (x, y, z) = (words[0][idx], words[1][idx], words[2][idx]);
                    for i in 0..8 {
                        dst[i].write(b0[i].row(x));
                    }
                    for i in 0..8 {
                        dst[8 + i].write(b1[i].row(y));
                    }
                    for i in 0..8 {
                        dst[16 + i].write(b2[i].row(z));
                    }
                }
            }
        }
    }
    for (&tok, dst) in rem_tokens
        .iter()
        .zip(dst_tiles.into_remainder().chunks_exact_mut(24))
    {
        let Some([x, y, z]) = order4_words(token_map, pad, multipliers, &mut history, tok) else {
            for slot in dst {
                slot.write(-1);
            }
            continue;
        };
        for i in 0..8 {
            dst[i].write(b0[i].row(x));
        }
        for i in 0..8 {
            dst[8 + i].write(b1[i].row(y));
        }
        for i in 0..8 {
            dst[16 + i].write(b2[i].row(z));
        }
    }
    // SAFETY: `out.reserve(need)` guaranteed capacity `>= base + need`, and
    // every element in `spare[..need]` (`chunks.len() * ORDER4_TILE * 24` plus
    // `rem_tokens.len() * 24 == need`) was unconditionally initialized above.
    unsafe {
        out.set_len(base + need);
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn hash_compact_tp2_append(
    blocks: &[[PrefillCol; 4]; 3],
    #[cfg(target_arch = "x86_64")] avx2_quads: Option<&[Avx2QuadCols; 3]>,
    token_map: &[u32],
    pad: u64,
    multipliers: [u64; 4],
    mut history: [u64; 3],
    tokens: &[u32],
    out: &mut Vec<i64>,
) {
    let [b0, b1, b2] = blocks;
    let need = tokens.len() * 12;
    out.reserve(need);
    let base = out.len();
    let spare = &mut out.spare_capacity_mut()[..need];
    let mut words = [[0u64; ORDER4_TILE]; 3];
    let (chunks, rem_tokens) = tokens.as_chunks::<ORDER4_TILE>();
    let mut dst_tiles = spare.chunks_exact_mut(ORDER4_TILE * 12);
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = avx2_quads.is_some() && avx2_available();
    for (tc, dc) in chunks.iter().zip(&mut dst_tiles) {
        let dead_mask =
            fill_u32_words_tile_soa(token_map, pad, multipliers, &mut history, tc, &mut words);
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            let quads = avx2_quads.expect("checked above");
            // SAFETY: `avx2_available()` confirmed AVX2 support; `dc.len() == ORDER4_TILE * 12`
            // and `col_off` in `{0, 4, 8}` satisfies `col_off + 4 <= 12`.
            unsafe {
                avx2_fill_quad_group_tile(&quads[0], &words[0], dc, 12, 0);
                avx2_fill_quad_group_tile(&quads[1], &words[1], dc, 12, 4);
                avx2_fill_quad_group_tile(&quads[2], &words[2], dc, 12, 8);
            }
            let mut dm = dead_mask;
            while dm != 0 {
                let idx = dm.trailing_zeros() as usize;
                dm &= dm - 1;
                for slot in &mut dc[idx * 12..(idx + 1) * 12] {
                    slot.write(-1);
                }
            }
            continue;
        }
        if dead_mask == 0 {
            for (idx, dst) in dc.chunks_exact_mut(12).enumerate() {
                let (x, y, z) = (words[0][idx], words[1][idx], words[2][idx]);
                for i in 0..4 {
                    dst[i].write(b0[i].row(x));
                }
                for i in 0..4 {
                    dst[4 + i].write(b1[i].row(y));
                }
                for i in 0..4 {
                    dst[8 + i].write(b2[i].row(z));
                }
            }
        } else {
            for (idx, dst) in dc.chunks_exact_mut(12).enumerate() {
                if (dead_mask & (1u32 << idx)) != 0 {
                    for slot in dst {
                        slot.write(-1);
                    }
                } else {
                    let (x, y, z) = (words[0][idx], words[1][idx], words[2][idx]);
                    for i in 0..4 {
                        dst[i].write(b0[i].row(x));
                    }
                    for i in 0..4 {
                        dst[4 + i].write(b1[i].row(y));
                    }
                    for i in 0..4 {
                        dst[8 + i].write(b2[i].row(z));
                    }
                }
            }
        }
    }
    for (&tok, dst) in rem_tokens
        .iter()
        .zip(dst_tiles.into_remainder().chunks_exact_mut(12))
    {
        let Some([x, y, z]) = order4_words(token_map, pad, multipliers, &mut history, tok) else {
            for slot in dst {
                slot.write(-1);
            }
            continue;
        };
        for i in 0..4 {
            dst[i].write(b0[i].row(x));
        }
        for i in 0..4 {
            dst[4 + i].write(b1[i].row(y));
        }
        for i in 0..4 {
            dst[8 + i].write(b2[i].row(z));
        }
    }
    // SAFETY: `out.reserve(need)` guaranteed capacity `>= base + need`, and
    // every element in `spare[..need]` (`chunks.len() * ORDER4_TILE * 12` plus
    // `rem_tokens.len() * 12 == need`) was unconditionally initialized above.
    unsafe {
        out.set_len(base + need);
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn hash_compact_tp4_append(
    live: [PrefillCol; 6],
    #[cfg(target_arch = "x86_64")] avx2_quad01: Option<&Avx2QuadCols>,
    token_map: &[u32],
    pad: u64,
    multipliers: [u64; 4],
    mut history: [u64; 3],
    tokens: &[u32],
    out: &mut Vec<i64>,
) {
    let [a, b, c, d, e, f] = live;
    let need = tokens.len() * 6;
    out.reserve(need);
    let base = out.len();
    let spare = &mut out.spare_capacity_mut()[..need];
    let mut words = [[0u64; ORDER4_TILE]; 3];
    let (chunks, rem_tokens) = tokens.as_chunks::<ORDER4_TILE>();
    let mut dst_tiles = spare.chunks_exact_mut(ORDER4_TILE * 6);
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = avx2_quad01.is_some() && avx2_available();
    for (tc, dc) in chunks.iter().zip(&mut dst_tiles) {
        let dead_mask =
            fill_u32_words_tile_soa(token_map, pad, multipliers, &mut history, tc, &mut words);
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            let quad01 = avx2_quad01.expect("checked above");
            // SAFETY: `avx2_available()` confirmed AVX2 support; `dc.len() == ORDER4_TILE * 6`
            // and all 6 columns `0..6` are written for every token in `0..ORDER4_TILE`.
            unsafe {
                avx2_fill_compact_tp4_tile(quad01, e, f, &words, dc);
            }
            let mut dm = dead_mask;
            while dm != 0 {
                let idx = dm.trailing_zeros() as usize;
                dm &= dm - 1;
                for slot in &mut dc[idx * 6..(idx + 1) * 6] {
                    slot.write(-1);
                }
            }
            continue;
        }
        if dead_mask == 0 {
            for (idx, dst) in dc.chunks_exact_mut(6).enumerate() {
                let (x, y, z) = (words[0][idx], words[1][idx], words[2][idx]);
                dst[0].write(a.row(x));
                dst[1].write(b.row(x));
                dst[2].write(c.row(y));
                dst[3].write(d.row(y));
                dst[4].write(e.row(z));
                dst[5].write(f.row(z));
            }
        } else {
            for (idx, dst) in dc.chunks_exact_mut(6).enumerate() {
                if (dead_mask & (1u32 << idx)) != 0 {
                    for slot in dst {
                        slot.write(-1);
                    }
                } else {
                    let (x, y, z) = (words[0][idx], words[1][idx], words[2][idx]);
                    dst[0].write(a.row(x));
                    dst[1].write(b.row(x));
                    dst[2].write(c.row(y));
                    dst[3].write(d.row(y));
                    dst[4].write(e.row(z));
                    dst[5].write(f.row(z));
                }
            }
        }
    }
    for (&tok, dst) in rem_tokens
        .iter()
        .zip(dst_tiles.into_remainder().chunks_exact_mut(6))
    {
        let Some([x, y, z]) = order4_words(token_map, pad, multipliers, &mut history, tok) else {
            for slot in dst {
                slot.write(-1);
            }
            continue;
        };
        dst[0].write(a.row(x));
        dst[1].write(b.row(x));
        dst[2].write(c.row(y));
        dst[3].write(d.row(y));
        dst[4].write(e.row(z));
        dst[5].write(f.row(z));
    }
    // SAFETY: `out.reserve(need)` guaranteed capacity `>= base + need`, and
    // every element in `spare[..need]` (`chunks.len() * ORDER4_TILE * 6` plus
    // `rem_tokens.len() * 6 == need`) was unconditionally initialized above.
    unsafe {
        out.set_len(base + need);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn hash_strided_tp4_append(
    lane: usize,
    live: [PrefillCol; 6],
    token_map: &[u32],
    pad: u64,
    multipliers: [u64; 4],
    mut history: [u64; 3],
    tokens: &[u32],
    out: &mut Vec<i64>,
) {
    let [a, b, c, d, e, f] = live;
    let need = tokens.len() * 24;
    out.reserve(need);
    let base = out.len();
    let spare = &mut out.spare_capacity_mut()[..need];
    let mut words = [[0u64; ORDER4_TILE]; 3];
    let (chunks, rem_tokens) = tokens.as_chunks::<ORDER4_TILE>();
    let mut dst_tiles = spare.chunks_exact_mut(ORDER4_TILE * 24);
    for (tc, dc) in chunks.iter().zip(&mut dst_tiles) {
        let dead_mask =
            fill_u32_words_tile_soa(token_map, pad, multipliers, &mut history, tc, &mut words);
        // Fill one 6 KiB tile directly in spare capacity so it stays L1D-resident
        // while the 6 owned columns overwrite only their lane slots.
        for slot in dc.iter_mut() {
            slot.write(-1);
        }
        if dead_mask == 0 {
            for (idx, dst) in dc.chunks_exact_mut(24).enumerate() {
                let (x, y, z) = (words[0][idx], words[1][idx], words[2][idx]);
                dst[lane].write(a.row(x));
                dst[lane + 4].write(b.row(x));
                dst[lane + 8].write(c.row(y));
                dst[lane + 12].write(d.row(y));
                dst[lane + 16].write(e.row(z));
                dst[lane + 20].write(f.row(z));
            }
        } else {
            for (idx, dst) in dc.chunks_exact_mut(24).enumerate() {
                if (dead_mask & (1u32 << idx)) == 0 {
                    let (x, y, z) = (words[0][idx], words[1][idx], words[2][idx]);
                    dst[lane].write(a.row(x));
                    dst[lane + 4].write(b.row(x));
                    dst[lane + 8].write(c.row(y));
                    dst[lane + 12].write(d.row(y));
                    dst[lane + 16].write(e.row(z));
                    dst[lane + 20].write(f.row(z));
                }
            }
        }
    }
    let rem_dst = dst_tiles.into_remainder();
    for slot in rem_dst.iter_mut() {
        slot.write(-1);
    }
    for (&tok, dst) in rem_tokens.iter().zip(rem_dst.chunks_exact_mut(24)) {
        if let Some([x, y, z]) = order4_words(token_map, pad, multipliers, &mut history, tok) {
            dst[lane].write(a.row(x));
            dst[lane + 4].write(b.row(x));
            dst[lane + 8].write(c.row(y));
            dst[lane + 12].write(d.row(y));
            dst[lane + 16].write(e.row(z));
            dst[lane + 20].write(f.row(z));
        }
    }
    // SAFETY: `out.reserve(need)` guaranteed capacity `>= base + need`, and
    // every element in `spare[..need]` was initialized to `-1` (and owned
    // columns overwritten) above.
    unsafe {
        out.set_len(base + need);
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct WindowColumn {
    slot: usize,
    block: usize,
    hash: PrefillCol,
}

/// A prefill column with its two possible row bases already folded. The caller
/// proved `2 <= prime` and `offset + prime <= i64::MAX`.
#[derive(Debug, Clone, Copy)]
pub(super) struct PrefillCol {
    recip: u64,
    prime: u64,
    offset: u64,
    end: u64,
}

impl From<OwnedCol> for PrefillCol {
    fn from(col: OwnedCol) -> Self {
        Self {
            // ceil(2^64 / d); the floor is exact only for powers of two.
            recip: col.recip + u64::from(!col.prime.is_power_of_two()),
            prime: col.prime,
            offset: col.offset,
            end: col.offset + col.prime,
        }
    }
}

impl PrefillCol {
    #[inline(always)]
    pub(super) fn row(self, word: u64) -> i64 {
        // Rounding the reciprocal up overestimates word/d by strictly less
        // than one. The residual word - q*d lies in (-d, d), so even when
        // q*d wraps its sign selects the right precomputed row base.
        let q = ((u128::from(word) * u128::from(self.recip)) >> 64) as u64;
        let rem = word.wrapping_sub(q.wrapping_mul(self.prime)) as i64;
        let base = if rem < 0 { self.end } else { self.offset };
        base.wrapping_add_signed(rem) as i64
    }

    #[inline(always)]
    pub(super) fn row_u64(self, word: u64) -> u64 {
        self.row(word) as u64
    }
}

#[derive(Debug, Clone)]
pub(super) enum PartitionedWindow {
    /// DP4-EP4 `SpanLocal` (and full single-rank) DSV4.1 layout: 3 orders × 8 heads = 24.
    Full24 {
        blocks: Box<[[PrefillCol; 8]; 3]>,
        #[cfg(target_arch = "x86_64")]
        avx2_quads: Option<Box<[Avx2QuadCols; 6]>>,
    },
    /// Compact TP2 layout: 3 orders × 4 heads = 12.
    CompactTp2 {
        blocks: Box<[[PrefillCol; 4]; 3]>,
        #[cfg(target_arch = "x86_64")]
        avx2_quads: Option<Box<[Avx2QuadCols; 3]>>,
    },
    /// Compact TP4 layout: 3 orders × 2 heads = 6.
    CompactTp4 {
        live: [PrefillCol; 6],
        #[cfg(target_arch = "x86_64")]
        avx2_quad01: Option<Box<Avx2QuadCols>>,
    },
    /// Arbitrary all-owned 3-block compact layout.
    OwnedBlocks([Box<[PrefillCol]>; 3]),
    /// Strided TP4 layout (24 canonical columns, 6 owned at `4 * i + lane`, 18 DEAD).
    StridedTp4 { lane: usize, live: [PrefillCol; 6] },
    /// General mixed owned/DEAD layout.
    General(Box<[WindowColumn]>),
}

impl PartitionedWindow {
    pub(super) fn compact(blocks: [&[OwnedCol]; 3]) -> Self {
        let [b0, b1, b2] = blocks;
        if let (Ok(a0), Ok(a1), Ok(a2)) = (
            <[OwnedCol; 8]>::try_from(b0),
            <[OwnedCol; 8]>::try_from(b1),
            <[OwnedCol; 8]>::try_from(b2),
        ) {
            let p0 = a0.map(PrefillCol::from);
            let p1 = a1.map(PrefillCol::from);
            let p2 = a2.map(PrefillCol::from);
            #[cfg(target_arch = "x86_64")]
            let avx2_quads = (|| {
                Some(Box::new([
                    Avx2QuadCols::from_cols([p0[0], p0[1], p0[2], p0[3]])?,
                    Avx2QuadCols::from_cols([p0[4], p0[5], p0[6], p0[7]])?,
                    Avx2QuadCols::from_cols([p1[0], p1[1], p1[2], p1[3]])?,
                    Avx2QuadCols::from_cols([p1[4], p1[5], p1[6], p1[7]])?,
                    Avx2QuadCols::from_cols([p2[0], p2[1], p2[2], p2[3]])?,
                    Avx2QuadCols::from_cols([p2[4], p2[5], p2[6], p2[7]])?,
                ]))
            })();
            return Self::Full24 {
                blocks: Box::new([p0, p1, p2]),
                #[cfg(target_arch = "x86_64")]
                avx2_quads,
            };
        }
        if let (Ok(a0), Ok(a1), Ok(a2)) = (
            <[OwnedCol; 4]>::try_from(b0),
            <[OwnedCol; 4]>::try_from(b1),
            <[OwnedCol; 4]>::try_from(b2),
        ) {
            let p0 = a0.map(PrefillCol::from);
            let p1 = a1.map(PrefillCol::from);
            let p2 = a2.map(PrefillCol::from);
            #[cfg(target_arch = "x86_64")]
            let avx2_quads = (|| {
                Some(Box::new([
                    Avx2QuadCols::from_cols(p0)?,
                    Avx2QuadCols::from_cols(p1)?,
                    Avx2QuadCols::from_cols(p2)?,
                ]))
            })();
            return Self::CompactTp2 {
                blocks: Box::new([p0, p1, p2]),
                #[cfg(target_arch = "x86_64")]
                avx2_quads,
            };
        }
        if let (Ok([a, b]), Ok([c, d]), Ok([e, f])) = (
            <[OwnedCol; 2]>::try_from(b0),
            <[OwnedCol; 2]>::try_from(b1),
            <[OwnedCol; 2]>::try_from(b2),
        ) {
            let live = [a, b, c, d, e, f].map(PrefillCol::from);
            #[cfg(target_arch = "x86_64")]
            let avx2_quad01 =
                Avx2QuadCols::from_cols([live[0], live[1], live[2], live[3]]).map(Box::new);
            return Self::CompactTp4 {
                live,
                #[cfg(target_arch = "x86_64")]
                avx2_quad01,
            };
        }
        Self::OwnedBlocks([
            b0.iter().copied().map(Into::into).collect(),
            b1.iter().copied().map(Into::into).collect(),
            b2.iter().copied().map(Into::into).collect(),
        ])
    }

    pub(super) fn new(columns: &[ColumnHash], head_width: usize) -> Self {
        let owned = |c: &ColumnHash| {
            c.offset.map(|offset| OwnedCol {
                prime: c.prime,
                recip: c.recip,
                offset,
            })
        };
        // Infer the owned lane from the signed offsets, not the rank number.
        if columns.len() == 24 && head_width == 8 {
            if let Some(lane) = columns[..4].iter().position(|c| c.offset.is_some()) {
                if columns
                    .iter()
                    .enumerate()
                    .all(|(i, c)| c.offset.is_some() == (i % 4 == lane))
                {
                    return Self::StridedTp4 {
                        lane,
                        live: std::array::from_fn(|i| {
                            owned(&columns[4 * i + lane]).unwrap().into()
                        }),
                    };
                }
            }
        }
        Self::General(
            columns
                .iter()
                .enumerate()
                .filter_map(|(slot, c)| {
                    Some(WindowColumn {
                        slot,
                        block: slot / head_width,
                        hash: owned(c)?.into(),
                    })
                })
                .collect(),
        )
    }

    pub(super) fn hash(
        &self,
        token_map: &[u32],
        pad: u64,
        multipliers: [u64; 4],
        heads: usize,
        prompt: &[u32],
        window: Range<usize>,
    ) -> Vec<i64> {
        let mut out = Vec::new();
        self.hash_into(token_map, pad, multipliers, heads, prompt, window, &mut out);
        out
    }

    /// Hash `prompt[window]` directly into a caller-owned reusable `out` buffer
    /// so repeated prefill chunks avoid per-chunk `Vec<i64>` `mmap`/`munmap`
    /// churn.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn hash_into(
        &self,
        token_map: &[u32],
        pad: u64,
        multipliers: [u64; 4],
        heads: usize,
        prompt: &[u32],
        window: Range<usize>,
        out: &mut Vec<i64>,
    ) {
        out.clear();
        self.hash_append_into(token_map, pad, multipliers, heads, prompt, window, out);
    }

    /// Append hashed row ids for `prompt[window]` directly onto `out` without
    /// zero-filling a staging pass or bouncing through a per-lane scratch `Vec`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn hash_append_into(
        &self,
        token_map: &[u32],
        pad: u64,
        multipliers: [u64; 4],
        heads: usize,
        prompt: &[u32],
        window: Range<usize>,
        out: &mut Vec<i64>,
    ) {
        let tokens = &prompt[window.clone()];
        if tokens.is_empty() {
            return;
        }
        let mut history = order4_history(token_map, pad, prompt, window.start);
        match self {
            Self::Full24 {
                blocks,
                #[cfg(target_arch = "x86_64")]
                avx2_quads,
            } => {
                hash_full24_append(
                    blocks,
                    #[cfg(target_arch = "x86_64")]
                    avx2_quads.as_deref(),
                    token_map,
                    pad,
                    multipliers,
                    history,
                    tokens,
                    out,
                );
            }
            Self::CompactTp2 {
                blocks,
                #[cfg(target_arch = "x86_64")]
                avx2_quads,
            } => {
                hash_compact_tp2_append(
                    blocks,
                    #[cfg(target_arch = "x86_64")]
                    avx2_quads.as_deref(),
                    token_map,
                    pad,
                    multipliers,
                    history,
                    tokens,
                    out,
                );
            }
            Self::CompactTp4 {
                live,
                #[cfg(target_arch = "x86_64")]
                avx2_quad01,
            } => {
                hash_compact_tp4_append(
                    *live,
                    #[cfg(target_arch = "x86_64")]
                    avx2_quad01.as_deref(),
                    token_map,
                    pad,
                    multipliers,
                    history,
                    tokens,
                    out,
                );
            }
            Self::OwnedBlocks(blocks) => {
                let len = tokens.len() * heads;
                let base = out.len();
                out.resize(base + len, -1);
                for (&tok, dst) in tokens.iter().zip(out[base..].chunks_exact_mut(heads)) {
                    if let Some(words) =
                        order4_words(token_map, pad, multipliers, &mut history, tok)
                    {
                        let mut off = 0usize;
                        for (word, cols) in words.into_iter().zip(blocks.iter()) {
                            for (slot, col) in
                                dst[off..off + cols.len()].iter_mut().zip(cols.iter())
                            {
                                *slot = col.row(word);
                            }
                            off += cols.len();
                        }
                    }
                }
            }
            Self::StridedTp4 { lane, live } => {
                hash_strided_tp4_append(
                    *lane,
                    *live,
                    token_map,
                    pad,
                    multipliers,
                    history,
                    tokens,
                    out,
                );
            }
            Self::General(columns) => {
                let len = tokens.len() * heads;
                let base = out.len();
                out.resize(base + len, -1);
                for (&tok, dst) in tokens.iter().zip(out[base..].chunks_exact_mut(heads)) {
                    if let Some(words) =
                        order4_words(token_map, pad, multipliers, &mut history, tok)
                    {
                        for col in columns {
                            dst[col.slot] = col.hash.row(words[col.block]);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounded_up_prefill_rows_match_native_modulo() {
        for d in [
            2,
            3,
            4,
            7,
            16_000_057,
            1 << 32,
            (1 << 62) + 1,
            i64::MAX as u64,
        ] {
            for offset in [0, i64::MAX as u64 - d] {
                let floor = ColumnHash::new(d, Some(offset), i64::MAX as u64);
                let col = PrefillCol::from(OwnedCol {
                    prime: d,
                    recip: floor.recip,
                    offset,
                });
                let last_multiple = u64::MAX / d * d;
                for x in [
                    0,
                    1,
                    d - 1,
                    d,
                    d + 1,
                    last_multiple - 1,
                    last_multiple,
                    u64::MAX,
                ] {
                    assert_eq!(col.row(x), (offset + x % d) as i64);
                }
            }
        }
    }

    #[test]
    fn six_owned_columns_need_not_be_strided() {
        let mut columns = std::array::from_fn::<_, 24, _>(|i| {
            ColumnHash::new(7, (i % 4 == 2).then_some((i * 7) as u64), 200)
        });
        columns.swap(18, 19);
        let layout = PartitionedWindow::new(&columns, 8);
        assert!(matches!(layout, PartitionedWindow::General(_)));
        let got = layout.hash(&[0, 1, 2], 0, [9, 5, 7, 11], 24, &[2, u32::MAX], 0..2);
        for (c, &row) in columns.iter().zip(&got) {
            let expected = c.offset.map(|off| off + (2 * 9) % c.prime);
            assert_eq!(row, expected.map_or(-1, |id| id as i64));
        }
        assert_eq!(&got[24..], &[-1; 24]);
    }

    #[test]
    fn full24_compact_tp2_strided_tp4_and_append_match_reference() {
        let mut token_map: Vec<u32> = (0..128u32).map(|i| (i * 17 + 3) % 97).collect();
        // Verify an actual `u32::MAX` compressed entry never collides with OOV masking.
        token_map[13] = u32::MAX;
        let pad = u64::from(token_map[2]);
        let multipliers = [131u64, 257, 521, 1031];
        // 80-token prompt spanning two full 32-token tiles plus remainder, with
        // OOV markers at tile edges (0, 31, 32, 63, 64, 79) and `token_map[13] == u32::MAX`.
        let prompt: Vec<u32> = (0..80u32)
            .map(|i| match i {
                0 | 31 | 32 | 63 | 64 | 79 => 128 + (i % 4),
                5 | 33 | 66 => 13,
                _ => (i * 7 + 3) % 128,
            })
            .collect();

        // Scalar reference matching `order4_history` + `order4_words` + native `%`.
        let reference =
            |cols: &[ColumnHash], hw: usize, compact: bool, w: Range<usize>| -> Vec<i64> {
                let mut history = order4_history(&token_map, pad, &prompt, w.start);
                let mut out = Vec::new();
                let heads = if compact {
                    cols.iter().filter(|c| c.offset.is_some()).count()
                } else {
                    cols.len()
                };
                for &tok in &prompt[w] {
                    if let Some(words) =
                        order4_words(&token_map, pad, multipliers, &mut history, tok)
                    {
                        for (slot, col) in cols.iter().enumerate() {
                            let word = words[slot / hw];
                            match col.offset {
                                Some(off) => out.push((off + word % col.prime) as i64),
                                None if !compact => out.push(-1),
                                None => {}
                            }
                        }
                    } else {
                        out.resize(out.len() + heads, -1);
                    }
                }
                out
            };

        // 1. All-owned layouts: Full24 (hw=8), CompactTp2 (hw=4), CompactTp4 (hw=2), OwnedBlocks (hw=3).
        for hw in [8usize, 4, 2, 3] {
            let mut cols = Vec::with_capacity(hw * 3);
            let mut off = 0u64;
            for i in 0..(hw * 3) {
                let prime = 1009 + (i as u64) * 12;
                cols.push(ColumnHash::new(prime, Some(off), 1_000_000));
                off += prime;
            }
            let owned: Vec<OwnedCol> = cols
                .iter()
                .map(|c| OwnedCol {
                    prime: c.prime,
                    recip: c.recip,
                    offset: c.offset.unwrap(),
                })
                .collect();
            let layout =
                PartitionedWindow::compact([&owned[..hw], &owned[hw..2 * hw], &owned[2 * hw..]]);
            let mut appended = Vec::new();
            let mut expected_concat = Vec::new();
            // Exercise all-clean tile (1..31), full multi-tile with boundary OOVs (0..80),
            // exact-multiple tile (3..67), empty window, and tail remainder.
            for win in [1..31, 0..80, 3..67, 5..5, 65..80] {
                let expected = reference(&cols, hw, true, win.clone());
                assert_eq!(
                    layout.hash(&token_map, pad, multipliers, hw * 3, &prompt, win.clone()),
                    expected,
                    "hw={hw} win={win:?}"
                );
                layout.hash_append_into(
                    &token_map,
                    pad,
                    multipliers,
                    hw * 3,
                    &prompt,
                    win,
                    &mut appended,
                );
                expected_concat.extend_from_slice(&expected);
            }
            assert_eq!(appended, expected_concat, "append hw={hw}");
        }

        // 2. StridedTp4 across all 4 lanes (0..4), including tile-boundary OOVs and multi-window append.
        for lane in 0..4usize {
            let mut off = 0u64;
            let cols: Vec<ColumnHash> = (0..24)
                .map(|i| {
                    let prime = 2003 + (i as u64) * 6;
                    let col_off = (i % 4 == lane).then(|| {
                        let cur = off;
                        off += prime;
                        cur
                    });
                    ColumnHash::new(prime, col_off, 1_000_000)
                })
                .collect();
            let layout = PartitionedWindow::new(&cols, 8);
            assert!(matches!(layout, PartitionedWindow::StridedTp4 { lane: l, .. } if l == lane));
            let mut appended = Vec::new();
            let mut expected_concat = Vec::new();
            for win in [1..31, 0..80, 3..67, 65..80] {
                let expected = reference(&cols, 8, false, win.clone());
                assert_eq!(
                    layout.hash(&token_map, pad, multipliers, 24, &prompt, win.clone()),
                    expected,
                    "strided lane={lane} win={win:?}"
                );
                layout.hash_append_into(
                    &token_map,
                    pad,
                    multipliers,
                    24,
                    &prompt,
                    win,
                    &mut appended,
                );
                expected_concat.extend_from_slice(&expected);
            }
            assert_eq!(appended, expected_concat, "strided append lane={lane}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_reduce4_matches_native_modulo_across_all_boundary_primes_and_extremes() {
        if !avx2_available() {
            return;
        }
        // Cover every power-of-two boundary `2^k - 1, 2^k, 2^k + 1` for k = 1..=30,
        // `2^31 - 1`, and representative DSV4.1 ~16M primes.
        let mut primes: Vec<u64> = vec![2, 3, 4, 5, 7, 15_999_989, 16_000_057, (1u64 << 31) - 1];
        for k in 2..=30u32 {
            let p2 = 1u64 << k;
            primes.push(p2 - 1);
            primes.push(p2);
            primes.push(p2 + 1);
        }
        // Verify primes >= 2^31 cleanly opt out of AVX2 and fall back to scalar.
        for huge in [1u64 << 31, (1u64 << 32) + 1, i64::MAX as u64] {
            let floor = ColumnHash::new(huge, Some(0), i64::MAX as u64);
            let col = PrefillCol::from(OwnedCol {
                prime: huge,
                recip: floor.recip,
                offset: 0,
            });
            assert!(Avx2ColParams::from_col(col).is_none());
        }

        let mut words: Vec<u64> = vec![
            0,
            1,
            2,
            3,
            (1u64 << 31) - 1,
            1u64 << 31,
            (1u64 << 32) - 1,
            1u64 << 32,
            (1u64 << 32) + 1,
            (1u64 << 62) - 1,
            1u64 << 62,
            (1u64 << 63) - 1,
            1u64 << 63,
            u64::MAX - 2,
            u64::MAX - 1,
            u64::MAX,
        ];
        // Add 256 deterministic SplitMix64 words covering full 64-bit dynamic range.
        let mut z = 0x1234_5678_9abc_def0u64;
        for _ in 0..256 {
            z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut x = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            words.push(x ^ (x >> 31));
        }

        for chunk in primes.chunks(4) {
            let p4: [u64; 4] = std::array::from_fn(|i| chunk[i.min(chunk.len() - 1)]);
            let cols: [PrefillCol; 4] = std::array::from_fn(|i| {
                let d = p4[i];
                let off = (i as u64 + 1) * 1_000_003;
                let floor = ColumnHash::new(d, Some(off), i64::MAX as u64);
                PrefillCol::from(OwnedCol {
                    prime: d,
                    recip: floor.recip,
                    offset: off,
                })
            });
            let quad = Avx2QuadCols::from_cols(cols).expect("all < 2^31");
            // Build 32-word tiles including `d - 1`, `d`, `u64::MAX / d * d - 1`, etc.
            let mut local_words = words.clone();
            for &d in &p4 {
                let last_mul = (u64::MAX / d) * d;
                local_words.extend_from_slice(&[
                    d - 1,
                    d,
                    d + 1,
                    2 * d - 1,
                    2 * d,
                    3 * d - 1,
                    3 * d,
                    last_mul.saturating_sub(1),
                    last_mul,
                ]);
            }
            for tile_words in local_words.chunks(ORDER4_TILE) {
                let mut w_arr = [0u64; ORDER4_TILE];
                for (i, &w) in tile_words.iter().enumerate() {
                    w_arr[i] = w;
                }
                let mut dst = vec![std::mem::MaybeUninit::<i64>::uninit(); ORDER4_TILE * 4];
                // SAFETY: `avx2_available()` checked at top of test; `dst.len() == ORDER4_TILE * 4`.
                unsafe {
                    avx2_fill_quad_group_tile(&quad, &w_arr, &mut dst, 4, 0);
                }
                for (t, &w) in w_arr.iter().enumerate() {
                    for (c, col) in cols.iter().enumerate() {
                        // SAFETY: `avx2_fill_quad_group_tile` initialized every element.
                        let got = unsafe { dst[t * 4 + c].assume_init() };
                        let want = (col.offset + w % col.prime) as i64;
                        assert_eq!(got, want, "quad mismatch prime={} word={w:#x}", col.prime);
                    }
                }
                // Also verify CompactTp4 quad01+scalar kernel against native `%`.
                let mut tp4_dst = vec![std::mem::MaybeUninit::<i64>::uninit(); ORDER4_TILE * 6];
                let words_soa = [w_arr, w_arr, w_arr];
                // SAFETY: `avx2_available()` checked at top of test; `tp4_dst.len() == ORDER4_TILE * 6`.
                unsafe {
                    avx2_fill_compact_tp4_tile(&quad, cols[0], cols[1], &words_soa, &mut tp4_dst);
                }
                for (t, &w) in w_arr.iter().enumerate() {
                    for (c, col) in cols.iter().enumerate() {
                        // SAFETY: `avx2_fill_compact_tp4_tile` initialized all 6 slots per token.
                        let got = unsafe { tp4_dst[t * 6 + c].assume_init() };
                        let want = (col.offset + w % col.prime) as i64;
                        assert_eq!(
                            got, want,
                            "tp4 quad mismatch prime={} word={w:#x}",
                            col.prime
                        );
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "CPU release A/B microbenchmark: AVX2 vs scalar order-4 Engram prefill window hashing"]
    fn bench_engram_order4_prefill_hash_avx2_vs_scalar_ab() {
        use std::time::Instant;
        assert!(avx2_available(), "AVX2 required for A/B benchmark");
        let token_map: Vec<u32> = (0..129_280u32)
            .map(|i| i.wrapping_mul(2_654_435_761) >> 15)
            .collect();
        let pad = u64::from(token_map[0]);
        let multipliers = [
            0x9e37_79b9_7f4a_7c15u64,
            0xbf58_476d_1ce4_e5b9,
            0x94d0_49bb_1331_11eb,
            0x517c_c1b7_2722_0a95,
        ];
        const TOKENS: usize = 4_096;
        const ITERS: usize = 200;
        let prompt: Vec<u32> = (0..TOKENS as u32)
            .map(|i| (i.wrapping_mul(31_337) + 17) % 129_280)
            .collect();

        // Build realistic 24-head DSV4.1 Full24 (~16M primes) + CompactTp2 (12) + CompactTp4 (6).
        let mut off = 0u64;
        let cols24: Vec<OwnedCol> = (0..24)
            .map(|i| {
                let prime = 15_999_989 + (i as u64) * 18;
                let floor = ColumnHash::new(prime, Some(off), i64::MAX as u64);
                let col = OwnedCol {
                    prime,
                    recip: floor.recip,
                    offset: off,
                };
                off += prime;
                col
            })
            .collect();
        let blocks24: [[PrefillCol; 8]; 3] = [
            std::array::from_fn(|i| cols24[i].into()),
            std::array::from_fn(|i| cols24[8 + i].into()),
            std::array::from_fn(|i| cols24[16 + i].into()),
        ];
        let quads24 = [
            Avx2QuadCols::from_cols([
                blocks24[0][0],
                blocks24[0][1],
                blocks24[0][2],
                blocks24[0][3],
            ])
            .unwrap(),
            Avx2QuadCols::from_cols([
                blocks24[0][4],
                blocks24[0][5],
                blocks24[0][6],
                blocks24[0][7],
            ])
            .unwrap(),
            Avx2QuadCols::from_cols([
                blocks24[1][0],
                blocks24[1][1],
                blocks24[1][2],
                blocks24[1][3],
            ])
            .unwrap(),
            Avx2QuadCols::from_cols([
                blocks24[1][4],
                blocks24[1][5],
                blocks24[1][6],
                blocks24[1][7],
            ])
            .unwrap(),
            Avx2QuadCols::from_cols([
                blocks24[2][0],
                blocks24[2][1],
                blocks24[2][2],
                blocks24[2][3],
            ])
            .unwrap(),
            Avx2QuadCols::from_cols([
                blocks24[2][4],
                blocks24[2][5],
                blocks24[2][6],
                blocks24[2][7],
            ])
            .unwrap(),
        ];

        let mut out_scalar = Vec::with_capacity(TOKENS * 24);
        let mut out_avx2 = Vec::with_capacity(TOKENS * 24);
        let history = order4_history(&token_map, pad, &prompt, 0);
        hash_full24_append(
            &blocks24,
            None,
            &token_map,
            pad,
            multipliers,
            history,
            &prompt,
            &mut out_scalar,
        );
        hash_full24_append(
            &blocks24,
            Some(&quads24),
            &token_map,
            pad,
            multipliers,
            history,
            &prompt,
            &mut out_avx2,
        );
        assert_eq!(out_avx2, out_scalar, "Full24 AVX2 must be bit-identical");

        let t0 = Instant::now();
        for _ in 0..ITERS {
            out_scalar.clear();
            hash_full24_append(
                &blocks24,
                None,
                &token_map,
                pad,
                multipliers,
                history,
                &prompt,
                &mut out_scalar,
            );
            std::hint::black_box(&out_scalar);
        }
        let scalar_us = t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;

        let t1 = Instant::now();
        for _ in 0..ITERS {
            out_avx2.clear();
            hash_full24_append(
                &blocks24,
                Some(&quads24),
                &token_map,
                pad,
                multipliers,
                history,
                &prompt,
                &mut out_avx2,
            );
            std::hint::black_box(&out_avx2);
        }
        let avx2_us = t1.elapsed().as_secs_f64() * 1e6 / ITERS as f64;

        // Also benchmark CompactTp4 (6 heads) with hybrid quad01 + scalar e,f.
        let live6: [PrefillCol; 6] = [
            blocks24[0][0],
            blocks24[0][1],
            blocks24[1][0],
            blocks24[1][1],
            blocks24[2][0],
            blocks24[2][1],
        ];
        let quad01 = Avx2QuadCols::from_cols([live6[0], live6[1], live6[2], live6[3]]).unwrap();
        let mut s6 = Vec::with_capacity(TOKENS * 6);
        let mut a6 = Vec::with_capacity(TOKENS * 6);
        hash_compact_tp4_append(
            live6,
            None,
            &token_map,
            pad,
            multipliers,
            history,
            &prompt,
            &mut s6,
        );
        hash_compact_tp4_append(
            live6,
            Some(&quad01),
            &token_map,
            pad,
            multipliers,
            history,
            &prompt,
            &mut a6,
        );
        assert_eq!(a6, s6, "CompactTp4 AVX2 must be bit-identical");

        let t2 = Instant::now();
        for _ in 0..ITERS {
            s6.clear();
            hash_compact_tp4_append(
                live6,
                None,
                &token_map,
                pad,
                multipliers,
                history,
                &prompt,
                &mut s6,
            );
            std::hint::black_box(&s6);
        }
        let tp4_scalar_us = t2.elapsed().as_secs_f64() * 1e6 / ITERS as f64;

        let t3 = Instant::now();
        for _ in 0..ITERS {
            a6.clear();
            hash_compact_tp4_append(
                live6,
                Some(&quad01),
                &token_map,
                pad,
                multipliers,
                history,
                &prompt,
                &mut a6,
            );
            std::hint::black_box(&a6);
        }
        let tp4_avx2_us = t3.elapsed().as_secs_f64() * 1e6 / ITERS as f64;

        println!(
            "EMBER_BENCH_ENGRAM_HASH_4096 Full24: scalar={scalar_us:.1}us avx2={avx2_us:.1}us speedup={:.2}x | CompactTp4: scalar={tp4_scalar_us:.1}us avx2={tp4_avx2_us:.1}us speedup={:.2}x",
            scalar_us / avx2_us.max(0.001),
            tp4_scalar_us / tp4_avx2_us.max(0.001)
        );
    }
}
