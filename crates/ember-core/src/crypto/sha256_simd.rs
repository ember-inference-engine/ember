//! Zen-3-safe runtime-dispatched SHA-256 kernels for `crypto` and Payload-2
//! verification.
//!
//! * On x86_64 hosts with hardware SHA-NI (AMD Zen 3+, Intel Ice Lake+),
//!   [`FastSha256`] delegates to `sha2::Sha256` (which dispatches to SHA-NI via
//!   `cpufeatures` at ~2 GB/s per core), and multi-chunk verification scales
//!   across cgroup-v2-aware workers with native SHA-NI.
//! * On x86_64 hosts with AVX2+BMI1+BMI2 and without SHA-NI (Intel Broadwell /
//!   Skylake / Cascade Lake), [`FastSha256`] runs an interleaved 2-block AVX2
//!   message schedule + BMI2 `rorx` compression kernel, and multi-chunk
//!   verification runs an 8-way AVX2 multi-buffer kernel (`sha256_batch8_avx2`)
//!   that hashes up to 8 independent chunks simultaneously in 256-bit `ymm`
//!   lanes (with zero AVX-512 instructions).
//! * On all other targets, every path falls back cleanly to portable
//!   `sha2::Sha256`.

use sha2::{Digest, Sha256};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
#[cfg(target_arch = "x86_64")]
use std::sync::atomic::{AtomicU8, Ordering};

const SHA256_IV: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

#[cfg(target_arch = "x86_64")]
#[inline]
fn cpu_sha_caps() -> u8 {
    // Bit 0: AVX2+BMI1+BMI2 available without SHA-NI (single-stream & multi-buffer AVX2).
    // Bit 1: AVX2 available without SHA-NI (8-way AVX2 multi-buffer).
    static CACHE: AtomicU8 = AtomicU8::new(0xFF);
    let cached = CACHE.load(Ordering::Relaxed);
    if cached != 0xFF {
        return cached;
    }
    let has_sha = std::is_x86_feature_detected!("sha");
    let has_avx2 = std::is_x86_feature_detected!("avx2");
    let has_bmi = std::is_x86_feature_detected!("bmi1") && std::is_x86_feature_detected!("bmi2");
    let mut caps = 0u8;
    if has_avx2 && !has_sha {
        caps |= 0b10;
        if has_bmi {
            caps |= 0b01;
        }
    }
    CACHE.store(caps, Ordering::Relaxed);
    caps
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn use_avx2_bmi2_single() -> bool {
    (cpu_sha_caps() & 0b01) != 0
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn use_avx2_multibuffer() -> bool {
    (cpu_sha_caps() & 0b10) != 0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn rotr32_avx2<const R: i32, const L: i32>(v: __m256i) -> __m256i {
    _mm256_or_si256(_mm256_srli_epi32::<R>(v), _mm256_slli_epi32::<L>(v))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi1,bmi2")]
unsafe fn sha256_compress_1block_bmi2(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 16];
    for (i, dst) in w.iter_mut().enumerate() {
        let off = i * 4;
        *dst = u32::from_be_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;

    macro_rules! rnd {
        ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $wk:expr) => {{
            let hw = $h.wrapping_add($wk);
            let ch = (($f ^ $g) & $e) ^ $g;
            let s1 = $e.rotate_right(6) ^ $e.rotate_right(11) ^ $e.rotate_right(25);
            let s0 = $a.rotate_right(2) ^ $a.rotate_right(13) ^ $a.rotate_right(22);
            let maj = ($b & $c) ^ ($a & ($b ^ $c));
            let t1 = hw.wrapping_add(ch).wrapping_add(s1);
            let t2 = s0.wrapping_add(maj);
            $d = $d.wrapping_add(t1);
            $h = t1.wrapping_add(t2);
        }};
    }

    macro_rules! upd {
        ($i:expr) => {{
            let s0 = w[($i + 1) & 15].rotate_right(7)
                ^ w[($i + 1) & 15].rotate_right(18)
                ^ (w[($i + 1) & 15] >> 3);
            let s1 = w[($i + 14) & 15].rotate_right(17)
                ^ w[($i + 14) & 15].rotate_right(19)
                ^ (w[($i + 14) & 15] >> 10);
            let nw = w[$i & 15]
                .wrapping_add(s0)
                .wrapping_add(w[($i + 9) & 15])
                .wrapping_add(s1);
            w[$i & 15] = nw;
            nw
        }};
    }

    for i in (0..16).step_by(8) {
        rnd!(a, b, c, d, e, f, g, h, SHA256_K[i].wrapping_add(w[i]));
        rnd!(
            h,
            a,
            b,
            c,
            d,
            e,
            f,
            g,
            SHA256_K[i + 1].wrapping_add(w[i + 1])
        );
        rnd!(
            g,
            h,
            a,
            b,
            c,
            d,
            e,
            f,
            SHA256_K[i + 2].wrapping_add(w[i + 2])
        );
        rnd!(
            f,
            g,
            h,
            a,
            b,
            c,
            d,
            e,
            SHA256_K[i + 3].wrapping_add(w[i + 3])
        );
        rnd!(
            e,
            f,
            g,
            h,
            a,
            b,
            c,
            d,
            SHA256_K[i + 4].wrapping_add(w[i + 4])
        );
        rnd!(
            d,
            e,
            f,
            g,
            h,
            a,
            b,
            c,
            SHA256_K[i + 5].wrapping_add(w[i + 5])
        );
        rnd!(
            c,
            d,
            e,
            f,
            g,
            h,
            a,
            b,
            SHA256_K[i + 6].wrapping_add(w[i + 6])
        );
        rnd!(
            b,
            c,
            d,
            e,
            f,
            g,
            h,
            a,
            SHA256_K[i + 7].wrapping_add(w[i + 7])
        );
    }
    for i in (16..64).step_by(8) {
        let w0 = upd!(i);
        rnd!(a, b, c, d, e, f, g, h, SHA256_K[i].wrapping_add(w0));
        let w1 = upd!(i + 1);
        rnd!(h, a, b, c, d, e, f, g, SHA256_K[i + 1].wrapping_add(w1));
        let w2 = upd!(i + 2);
        rnd!(g, h, a, b, c, d, e, f, SHA256_K[i + 2].wrapping_add(w2));
        let w3 = upd!(i + 3);
        rnd!(f, g, h, a, b, c, d, e, SHA256_K[i + 3].wrapping_add(w3));
        let w4 = upd!(i + 4);
        rnd!(e, f, g, h, a, b, c, d, SHA256_K[i + 4].wrapping_add(w4));
        let w5 = upd!(i + 5);
        rnd!(d, e, f, g, h, a, b, c, SHA256_K[i + 5].wrapping_add(w5));
        let w6 = upd!(i + 6);
        rnd!(c, d, e, f, g, h, a, b, SHA256_K[i + 6].wrapping_add(w6));
        let w7 = upd!(i + 7);
        rnd!(b, c, d, e, f, g, h, a, SHA256_K[i + 7].wrapping_add(w7));
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn sha256_compress_2blocks_avx2_bmi2(state: &mut [u32; 8], blocks: &[u8; 128]) {
    let bswap = _mm256_setr_epi8(
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8,
        15, 14, 13, 12,
    );
    let p = blocks.as_ptr();
    let load_pair = |off: usize| -> __m256i {
        // SAFETY: `blocks` is 128 bytes and `off` is in `{0, 16, 32, 48}`, so `p.add(off)`
        // reads 16 bytes strictly inside block 0 (`0..64`).
        let a = unsafe { _mm_loadu_si128(p.add(off) as *const __m128i) };
        // SAFETY: `blocks` is 128 bytes and `off` is in `{0, 16, 32, 48}`, so `p.add(64 + off)`
        // reads 16 bytes strictly inside block 1 (`64..128`).
        let b = unsafe { _mm_loadu_si128(p.add(64 + off) as *const __m128i) };
        _mm256_shuffle_epi8(
            _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(a), b),
            bswap,
        )
    };
    let mut x0 = load_pair(0);
    let mut x1 = load_pair(16);
    let mut x2 = load_pair(32);
    let mut x3 = load_pair(48);

    let mut wk0 = [0u32; 64];
    let mut wk1 = [0u32; 64];

    macro_rules! store_wk {
        ($v:expr, $off:expr) => {{
            // SAFETY: `$off` is a multiple of 4 in `0..=60`, so 4-u32 loads/stores from
            // `SHA256_K[$off..$off+4]` and into `wk0`/`wk1` are strictly in bounds.
            unsafe {
                let k = _mm_loadu_si128(SHA256_K.as_ptr().add($off) as *const __m128i);
                let kv = _mm256_broadcastsi128_si256(k);
                let s = _mm256_add_epi32($v, kv);
                _mm_storeu_si128(
                    wk0.as_mut_ptr().add($off) as *mut __m128i,
                    _mm256_castsi256_si128(s),
                );
                _mm_storeu_si128(
                    wk1.as_mut_ptr().add($off) as *mut __m128i,
                    _mm256_extracti128_si256::<1>(s),
                );
            }
        }};
    }
    store_wk!(x0, 0);
    store_wk!(x1, 4);
    store_wk!(x2, 8);
    store_wk!(x3, 12);

    macro_rules! msg_step {
        ($x0:ident, $x1:ident, $x2:ident, $x3:ident, $off:expr) => {{
            let w15 = _mm256_alignr_epi8::<4>($x1, $x0);
            let w7 = _mm256_alignr_epi8::<4>($x3, $x2);
            // SAFETY: AVX2+BMI1+BMI2 is active in this function.
            let s0 = unsafe {
                _mm256_xor_si256(
                    _mm256_xor_si256(rotr32_avx2::<7, 25>(w15), rotr32_avx2::<18, 14>(w15)),
                    _mm256_srli_epi32::<3>(w15),
                )
            };
            let tmp = _mm256_add_epi32(_mm256_add_epi32($x0, s0), w7);
            let w2_lo = _mm256_srli_si256::<8>($x3);
            // SAFETY: AVX2+BMI1+BMI2 is active in this function.
            let s1_lo = unsafe {
                _mm256_xor_si256(
                    _mm256_xor_si256(rotr32_avx2::<17, 15>(w2_lo), rotr32_avx2::<19, 13>(w2_lo)),
                    _mm256_srli_epi32::<10>(w2_lo),
                )
            };
            let lo_done = _mm256_add_epi32(tmp, s1_lo);
            let w2_hi = _mm256_slli_si256::<8>(lo_done);
            // SAFETY: AVX2+BMI1+BMI2 is active in this function.
            let s1_hi = unsafe {
                _mm256_xor_si256(
                    _mm256_xor_si256(rotr32_avx2::<17, 15>(w2_hi), rotr32_avx2::<19, 13>(w2_hi)),
                    _mm256_srli_epi32::<10>(w2_hi),
                )
            };
            $x0 = _mm256_add_epi32(lo_done, s1_hi);
            store_wk!($x0, $off);
        }};
    }

    macro_rules! rnd {
        ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $wk:expr) => {{
            let hw = $h.wrapping_add($wk);
            let ch = (($f ^ $g) & $e) ^ $g;
            let s1 = $e.rotate_right(6) ^ $e.rotate_right(11) ^ $e.rotate_right(25);
            let s0 = $a.rotate_right(2) ^ $a.rotate_right(13) ^ $a.rotate_right(22);
            let maj = ($b & $c) ^ ($a & ($b ^ $c));
            let t1 = hw.wrapping_add(ch).wrapping_add(s1);
            let t2 = s0.wrapping_add(maj);
            $d = $d.wrapping_add(t1);
            $h = t1.wrapping_add(t2);
        }};
    }

    let [mut a, mut b0, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    let mut r = 0usize;
    while r < 48 {
        msg_step!(x0, x1, x2, x3, r + 16);
        // SAFETY: `r < 48` and `r` is a multiple of 16, so `r..r+4` are `< 64`.
        unsafe {
            rnd!(a, b0, c, d, e, f, g, h, *wk0.get_unchecked(r));
            rnd!(h, a, b0, c, d, e, f, g, *wk0.get_unchecked(r + 1));
            rnd!(g, h, a, b0, c, d, e, f, *wk0.get_unchecked(r + 2));
            rnd!(f, g, h, a, b0, c, d, e, *wk0.get_unchecked(r + 3));
        }

        msg_step!(x1, x2, x3, x0, r + 20);
        // SAFETY: `r + 4..r + 8` are `< 64`.
        unsafe {
            rnd!(e, f, g, h, a, b0, c, d, *wk0.get_unchecked(r + 4));
            rnd!(d, e, f, g, h, a, b0, c, *wk0.get_unchecked(r + 5));
            rnd!(c, d, e, f, g, h, a, b0, *wk0.get_unchecked(r + 6));
            rnd!(b0, c, d, e, f, g, h, a, *wk0.get_unchecked(r + 7));
        }

        msg_step!(x2, x3, x0, x1, r + 24);
        // SAFETY: `r + 8..r + 12` are `< 64`.
        unsafe {
            rnd!(a, b0, c, d, e, f, g, h, *wk0.get_unchecked(r + 8));
            rnd!(h, a, b0, c, d, e, f, g, *wk0.get_unchecked(r + 9));
            rnd!(g, h, a, b0, c, d, e, f, *wk0.get_unchecked(r + 10));
            rnd!(f, g, h, a, b0, c, d, e, *wk0.get_unchecked(r + 11));
        }

        msg_step!(x3, x0, x1, x2, r + 28);
        // SAFETY: `r + 12..r + 16` are `< 64`.
        unsafe {
            rnd!(e, f, g, h, a, b0, c, d, *wk0.get_unchecked(r + 12));
            rnd!(d, e, f, g, h, a, b0, c, *wk0.get_unchecked(r + 13));
            rnd!(c, d, e, f, g, h, a, b0, *wk0.get_unchecked(r + 14));
            rnd!(b0, c, d, e, f, g, h, a, *wk0.get_unchecked(r + 15));
        }
        r += 16;
    }

    for j in (48..64).step_by(8) {
        // SAFETY: `j` is 48 or 56, so `j..j+8` are `< 64`.
        unsafe {
            rnd!(a, b0, c, d, e, f, g, h, *wk0.get_unchecked(j));
            rnd!(h, a, b0, c, d, e, f, g, *wk0.get_unchecked(j + 1));
            rnd!(g, h, a, b0, c, d, e, f, *wk0.get_unchecked(j + 2));
            rnd!(f, g, h, a, b0, c, d, e, *wk0.get_unchecked(j + 3));
            rnd!(e, f, g, h, a, b0, c, d, *wk0.get_unchecked(j + 4));
            rnd!(d, e, f, g, h, a, b0, c, *wk0.get_unchecked(j + 5));
            rnd!(c, d, e, f, g, h, a, b0, *wk0.get_unchecked(j + 6));
            rnd!(b0, c, d, e, f, g, h, a, *wk0.get_unchecked(j + 7));
        }
    }
    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b0);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);

    let [mut a, mut b0, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for j in (0..64).step_by(8) {
        // SAFETY: `j` is in `{0, 8, .., 56}`, so `j..j+8` are `< 64`.
        unsafe {
            rnd!(a, b0, c, d, e, f, g, h, *wk1.get_unchecked(j));
            rnd!(h, a, b0, c, d, e, f, g, *wk1.get_unchecked(j + 1));
            rnd!(g, h, a, b0, c, d, e, f, *wk1.get_unchecked(j + 2));
            rnd!(f, g, h, a, b0, c, d, e, *wk1.get_unchecked(j + 3));
            rnd!(e, f, g, h, a, b0, c, d, *wk1.get_unchecked(j + 4));
            rnd!(d, e, f, g, h, a, b0, c, *wk1.get_unchecked(j + 5));
            rnd!(c, d, e, f, g, h, a, b0, *wk1.get_unchecked(j + 6));
            rnd!(b0, c, d, e, f, g, h, a, *wk1.get_unchecked(j + 7));
        }
    }
    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b0);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn sha256_compress_blocks_avx2_bmi2(state: &mut [u32; 8], blocks: &[u8]) {
    let mut off = 0usize;
    while off + 128 <= blocks.len() {
        // SAFETY: `off + 128 <= blocks.len()`, so casting to `&[u8; 128]` is in bounds
        // and AVX2+BMI1+BMI2 are active.
        unsafe {
            let pair = &*(blocks.as_ptr().add(off) as *const [u8; 128]);
            sha256_compress_2blocks_avx2_bmi2(state, pair);
        }
        off += 128;
    }
    while off + 64 <= blocks.len() {
        // SAFETY: `off + 64 <= blocks.len()`, so casting to `&[u8; 64]` is in bounds
        // and AVX2+BMI1+BMI2 are active.
        unsafe {
            let blk = &*(blocks.as_ptr().add(off) as *const [u8; 64]);
            sha256_compress_1block_bmi2(state, blk);
        }
        off += 64;
    }
}

/// 8-way AVX2 multi-buffer SHA-256: hashes `2..=8` independent byte slices
/// simultaneously inside 256-bit `ymm` registers (1 lane per input slice).
/// Handles arbitrary unequal slice lengths cleanly via per-lane `active_mask`,
/// finishing any trailing single lane and `< 64`-byte padding via `FastSha256`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sha256_batch8_avx2(chunks: &[&[u8]], out: &mut [[u8; 32]]) {
    debug_assert!(!chunks.is_empty() && chunks.len() <= 8);
    debug_assert_eq!(chunks.len(), out.len());

    let n = chunks.len();
    let zero_block = [0u8; 64];
    let mut ptrs = [zero_block.as_ptr(); 8];
    let mut rem_blocks = [0usize; 8];
    let mut done_bytes = [0usize; 8];
    let mut active_count = 0usize;

    for i in 0..n {
        let blks = chunks[i].len() / 64;
        if blks > 0 {
            ptrs[i] = chunks[i].as_ptr();
            rem_blocks[i] = blks;
            active_count += 1;
        }
    }

    if active_count < 2 {
        for i in 0..n {
            out[i] = FastSha256::digest(chunks[i]);
        }
        return;
    }

    let bswap = _mm256_setr_epi8(
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8,
        15, 14, 13, 12,
    );
    let mut st = [
        _mm256_set1_epi32(SHA256_IV[0] as i32),
        _mm256_set1_epi32(SHA256_IV[1] as i32),
        _mm256_set1_epi32(SHA256_IV[2] as i32),
        _mm256_set1_epi32(SHA256_IV[3] as i32),
        _mm256_set1_epi32(SHA256_IV[4] as i32),
        _mm256_set1_epi32(SHA256_IV[5] as i32),
        _mm256_set1_epi32(SHA256_IV[6] as i32),
        _mm256_set1_epi32(SHA256_IV[7] as i32),
    ];

    macro_rules! load_transpose_4 {
        ($off:expr) => {{
            // SAFETY: every `ptrs[i]` points either to at least 64 unread bytes of `chunks[i]`
            // (when `rem_blocks[i] > 0`) or to the 64-byte `zero_block`, and `$off` is in
            // `{0, 16, 32, 48}`, so all 16-byte loads at `ptrs[i].add($off)` are in bounds.
            let (v0, v1, v2, v3) = unsafe {
                let p = |i: usize| _mm_loadu_si128(ptrs[i].add($off) as *const __m128i);
                let pair = |lo: usize, hi: usize| {
                    _mm256_shuffle_epi8(
                        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(p(lo)), p(hi)),
                        bswap,
                    )
                };
                (pair(0, 4), pair(1, 5), pair(2, 6), pair(3, 7))
            };
            let t0 = _mm256_unpacklo_epi32(v0, v1);
            let t1 = _mm256_unpackhi_epi32(v0, v1);
            let t2 = _mm256_unpacklo_epi32(v2, v3);
            let t3 = _mm256_unpackhi_epi32(v2, v3);
            (
                _mm256_unpacklo_epi64(t0, t2),
                _mm256_unpackhi_epi64(t0, t2),
                _mm256_unpacklo_epi64(t1, t3),
                _mm256_unpackhi_epi64(t1, t3),
            )
        }};
    }

    macro_rules! round8 {
        ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $k:expr, $w:expr) => {{
            // SAFETY: AVX2 is active in `sha256_batch8_avx2`.
            let s1 = unsafe {
                _mm256_xor_si256(
                    _mm256_xor_si256(rotr32_avx2::<6, 26>($e), rotr32_avx2::<11, 21>($e)),
                    rotr32_avx2::<25, 7>($e),
                )
            };
            let ch = _mm256_xor_si256(_mm256_and_si256($e, $f), _mm256_andnot_si256($e, $g));
            let t1 = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_add_epi32($h, s1), ch),
                _mm256_add_epi32(_mm256_set1_epi32($k as i32), $w),
            );
            // SAFETY: AVX2 is active in `sha256_batch8_avx2`.
            let s0 = unsafe {
                _mm256_xor_si256(
                    _mm256_xor_si256(rotr32_avx2::<2, 30>($a), rotr32_avx2::<13, 19>($a)),
                    rotr32_avx2::<22, 10>($a),
                )
            };
            let maj = _mm256_xor_si256(
                _mm256_and_si256($b, $c),
                _mm256_and_si256($a, _mm256_xor_si256($b, $c)),
            );
            let t2 = _mm256_add_epi32(s0, maj);
            $d = _mm256_add_epi32($d, t1);
            $h = _mm256_add_epi32(t1, t2);
        }};
    }

    macro_rules! sched8_no_store {
        ($w:ident, $i:expr) => {{
            let w1 = $w[($i + 1) & 15];
            let w14 = $w[($i + 14) & 15];
            // SAFETY: AVX2 is active in `sha256_batch8_avx2`.
            let s0 = unsafe {
                _mm256_xor_si256(
                    _mm256_xor_si256(rotr32_avx2::<7, 25>(w1), rotr32_avx2::<18, 14>(w1)),
                    _mm256_srli_epi32::<3>(w1),
                )
            };
            // SAFETY: AVX2 is active in `sha256_batch8_avx2`.
            let s1 = unsafe {
                _mm256_xor_si256(
                    _mm256_xor_si256(rotr32_avx2::<17, 15>(w14), rotr32_avx2::<19, 13>(w14)),
                    _mm256_srli_epi32::<10>(w14),
                )
            };
            _mm256_add_epi32(
                _mm256_add_epi32($w[$i & 15], s0),
                _mm256_add_epi32($w[($i + 9) & 15], s1),
            )
        }};
    }

    macro_rules! sched8 {
        ($w:ident, $i:expr) => {{
            let nw = sched8_no_store!($w, $i);
            $w[$i & 15] = nw;
            nw
        }};
    }

    let mut mask_arr = [0i32; 8];
    for i in 0..8 {
        mask_arr[i] = if rem_blocks[i] > 0 { -1 } else { 0 };
    }
    // SAFETY: `mask_arr` is an 8-element `[i32; 8]` (32 bytes) valid for unaligned load.
    let mut active_mask = unsafe { _mm256_loadu_si256(mask_arr.as_ptr() as *const __m256i) };

    while active_count >= 2 {
        // Compute how many blocks all currently-active lanes share so the inner
        // loop stays completely branch-free across thousands of 64-byte blocks.
        let mut step_blocks = usize::MAX;
        for &rb in rem_blocks.iter().take(n) {
            if rb > 0 {
                step_blocks = step_blocks.min(rb);
            }
        }
        debug_assert!(step_blocks > 0 && step_blocks < usize::MAX);

        // Fast path when all 8 lanes are active (common 8-chunk batch): skip
        // per-lane `rem_blocks > 0` branches and `active_mask` masking.
        let all_eight = active_count == 8;
        macro_rules! run_rounds_8 {
            ($w:ident, $a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident) => {{
                macro_rules! r8_init {
                    ($base:expr) => {{
                        round8!($a, $b, $c, $d, $e, $f, $g, $h, SHA256_K[$base], $w[$base]);
                        round8!(
                            $h,
                            $a,
                            $b,
                            $c,
                            $d,
                            $e,
                            $f,
                            $g,
                            SHA256_K[$base + 1],
                            $w[$base + 1]
                        );
                        round8!(
                            $g,
                            $h,
                            $a,
                            $b,
                            $c,
                            $d,
                            $e,
                            $f,
                            SHA256_K[$base + 2],
                            $w[$base + 2]
                        );
                        round8!(
                            $f,
                            $g,
                            $h,
                            $a,
                            $b,
                            $c,
                            $d,
                            $e,
                            SHA256_K[$base + 3],
                            $w[$base + 3]
                        );
                        round8!(
                            $e,
                            $f,
                            $g,
                            $h,
                            $a,
                            $b,
                            $c,
                            $d,
                            SHA256_K[$base + 4],
                            $w[$base + 4]
                        );
                        round8!(
                            $d,
                            $e,
                            $f,
                            $g,
                            $h,
                            $a,
                            $b,
                            $c,
                            SHA256_K[$base + 5],
                            $w[$base + 5]
                        );
                        round8!(
                            $c,
                            $d,
                            $e,
                            $f,
                            $g,
                            $h,
                            $a,
                            $b,
                            SHA256_K[$base + 6],
                            $w[$base + 6]
                        );
                        round8!(
                            $b,
                            $c,
                            $d,
                            $e,
                            $f,
                            $g,
                            $h,
                            $a,
                            SHA256_K[$base + 7],
                            $w[$base + 7]
                        );
                    }};
                }
                macro_rules! r8_sched {
                    ($base:expr) => {{
                        let nw0 = sched8!($w, $base);
                        round8!($a, $b, $c, $d, $e, $f, $g, $h, SHA256_K[$base], nw0);
                        let nw1 = sched8!($w, $base + 1);
                        round8!($h, $a, $b, $c, $d, $e, $f, $g, SHA256_K[$base + 1], nw1);
                        let nw2 = sched8!($w, $base + 2);
                        round8!($g, $h, $a, $b, $c, $d, $e, $f, SHA256_K[$base + 2], nw2);
                        let nw3 = sched8!($w, $base + 3);
                        round8!($f, $g, $h, $a, $b, $c, $d, $e, SHA256_K[$base + 3], nw3);
                        let nw4 = sched8!($w, $base + 4);
                        round8!($e, $f, $g, $h, $a, $b, $c, $d, SHA256_K[$base + 4], nw4);
                        let nw5 = sched8!($w, $base + 5);
                        round8!($d, $e, $f, $g, $h, $a, $b, $c, SHA256_K[$base + 5], nw5);
                        let nw6 = sched8!($w, $base + 6);
                        round8!($c, $d, $e, $f, $g, $h, $a, $b, SHA256_K[$base + 6], nw6);
                        let nw7 = sched8!($w, $base + 7);
                        round8!($b, $c, $d, $e, $f, $g, $h, $a, SHA256_K[$base + 7], nw7);
                    }};
                }
                r8_init!(0);
                r8_init!(8);
                r8_sched!(16);
                r8_sched!(24);
                r8_sched!(32);
                r8_sched!(40);
                r8_sched!(48);
                // Rounds 56..63: rounds 56..61 still feed rounds 58..63's `w[i-2]` / `w[i-15]`,
                // while rounds 62..63 are never read again.
                let nw56 = sched8!($w, 56);
                round8!($a, $b, $c, $d, $e, $f, $g, $h, SHA256_K[56], nw56);
                let nw57 = sched8!($w, 57);
                round8!($h, $a, $b, $c, $d, $e, $f, $g, SHA256_K[57], nw57);
                let nw58 = sched8!($w, 58);
                round8!($g, $h, $a, $b, $c, $d, $e, $f, SHA256_K[58], nw58);
                let nw59 = sched8!($w, 59);
                round8!($f, $g, $h, $a, $b, $c, $d, $e, SHA256_K[59], nw59);
                let nw60 = sched8!($w, 60);
                round8!($e, $f, $g, $h, $a, $b, $c, $d, SHA256_K[60], nw60);
                let nw61 = sched8!($w, 61);
                round8!($d, $e, $f, $g, $h, $a, $b, $c, SHA256_K[61], nw61);
                let nw62 = sched8_no_store!($w, 62);
                round8!($c, $d, $e, $f, $g, $h, $a, $b, SHA256_K[62], nw62);
                let nw63 = sched8_no_store!($w, 63);
                round8!($b, $c, $d, $e, $f, $g, $h, $a, SHA256_K[63], nw63);
            }};
        }

        if all_eight {
            for _ in 0..step_blocks {
                let (w0, w1, w2, w3) = load_transpose_4!(0);
                let (w4, w5, w6, w7) = load_transpose_4!(16);
                let (w8, w9, w10, w11) = load_transpose_4!(32);
                let (w12, w13, w14, w15) = load_transpose_4!(48);
                let mut w = [
                    w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15,
                ];
                let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = st;
                run_rounds_8!(w, a, b, c, d, e, f, g, h);
                st[0] = _mm256_add_epi32(st[0], a);
                st[1] = _mm256_add_epi32(st[1], b);
                st[2] = _mm256_add_epi32(st[2], c);
                st[3] = _mm256_add_epi32(st[3], d);
                st[4] = _mm256_add_epi32(st[4], e);
                st[5] = _mm256_add_epi32(st[5], f);
                st[6] = _mm256_add_epi32(st[6], g);
                st[7] = _mm256_add_epi32(st[7], h);
                for ptr in &mut ptrs {
                    // SAFETY: `all_eight` implies `rem_blocks[i] >= step_blocks > 0` for all 8
                    // lanes, so advancing every pointer by 64 stays within its chunk allocation.
                    *ptr = unsafe { ptr.add(64) };
                }
            }
        } else {
            for _ in 0..step_blocks {
                let (w0, w1, w2, w3) = load_transpose_4!(0);
                let (w4, w5, w6, w7) = load_transpose_4!(16);
                let (w8, w9, w10, w11) = load_transpose_4!(32);
                let (w12, w13, w14, w15) = load_transpose_4!(48);
                let mut w = [
                    w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15,
                ];
                let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = st;
                run_rounds_8!(w, a, b, c, d, e, f, g, h);
                let deltas = [a, b, c, d, e, f, g, h];
                for k in 0..8 {
                    st[k] = _mm256_add_epi32(st[k], _mm256_and_si256(deltas[k], active_mask));
                }
                for i in 0..n {
                    if rem_blocks[i] > 0 {
                        // SAFETY: `rem_blocks[i] >= step_blocks > 0`, so advancing `ptrs[i]` by 64
                        // stays within `chunks[i]`'s allocation (up to one-past-the-end).
                        ptrs[i] = unsafe { ptrs[i].add(64) };
                    }
                }
            }
        }

        active_count = 0;
        for i in 0..n {
            if rem_blocks[i] > 0 {
                rem_blocks[i] -= step_blocks;
                done_bytes[i] += step_blocks * 64;
                if rem_blocks[i] == 0 {
                    ptrs[i] = zero_block.as_ptr();
                    mask_arr[i] = 0;
                } else {
                    active_count += 1;
                }
            }
        }
        // SAFETY: `mask_arr` is an 8-element `[i32; 8]` valid for unaligned load.
        active_mask = unsafe { _mm256_loadu_si256(mask_arr.as_ptr() as *const __m256i) };
    }

    // Extract the 8 transposed state vectors back into per-lane `[u32; 8]` and
    // finish any remaining blocks + `< 64`-byte tail padding cleanly.
    let mut words = [[0u32; 8]; 8];
    for (w_idx, &vec_w) in st.iter().enumerate() {
        // SAFETY: `words[w_idx]` is `[u32; 8]` (32 bytes) valid for unaligned store.
        unsafe {
            _mm256_storeu_si256(words[w_idx].as_mut_ptr() as *mut __m256i, vec_w);
        }
    }

    let use_bmi2 = use_avx2_bmi2_single();
    for i in 0..n {
        let mut lane_state = [0u32; 8];
        for w_idx in 0..8 {
            lane_state[w_idx] = words[w_idx][i];
        }
        let tail = &chunks[i][done_bytes[i]..];
        let total = chunks[i].len() as u64;
        if use_bmi2 {
            // SAFETY: `use_avx2_bmi2_single()` checked AVX2+BMI1+BMI2 at runtime.
            out[i] = unsafe { finish_avx2_bmi2_from_state(lane_state, tail, total) };
        } else {
            out[i] = finish_scalar_from_state(lane_state, tail, total);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn finish_avx2_bmi2_from_state(
    mut state: [u32; 8],
    mut tail: &[u8],
    total_bytes: u64,
) -> [u8; 32] {
    let full = tail.len() & !63usize;
    if full > 0 {
        // SAFETY: AVX2+BMI1+BMI2 active; `full <= tail.len()` is a multiple of 64.
        unsafe { sha256_compress_blocks_avx2_bmi2(&mut state, &tail[..full]) };
        tail = &tail[full..];
    }
    let mut pad = [0u8; 128];
    pad[..tail.len()].copy_from_slice(tail);
    pad[tail.len()] = 0x80;
    let total_bits = total_bytes.wrapping_mul(8);
    let pad_len = if tail.len() + 1 + 8 <= 64 { 64 } else { 128 };
    pad[pad_len - 8..pad_len].copy_from_slice(&total_bits.to_be_bytes());
    // SAFETY: AVX2+BMI1+BMI2 active; `pad_len` is 64 or 128.
    unsafe { sha256_compress_blocks_avx2_bmi2(&mut state, &pad[..pad_len]) };
    state_to_bytes(state)
}

#[cfg(target_arch = "x86_64")]
fn finish_scalar_from_state(mut state: [u32; 8], mut tail: &[u8], total_bytes: u64) -> [u8; 32] {
    let compress_scalar = |st: &mut [u32; 8], block: &[u8; 64]| {
        let mut w = [0u32; 64];
        for (i, slot) in w.iter_mut().enumerate().take(16) {
            let off = i * 4;
            *slot =
                u32::from_be_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *st;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        st[0] = st[0].wrapping_add(a);
        st[1] = st[1].wrapping_add(b);
        st[2] = st[2].wrapping_add(c);
        st[3] = st[3].wrapping_add(d);
        st[4] = st[4].wrapping_add(e);
        st[5] = st[5].wrapping_add(f);
        st[6] = st[6].wrapping_add(g);
        st[7] = st[7].wrapping_add(h);
    };
    while tail.len() >= 64 {
        let blk: &[u8; 64] = tail[..64].try_into().expect("64 bytes");
        compress_scalar(&mut state, blk);
        tail = &tail[64..];
    }
    let mut pad = [0u8; 128];
    pad[..tail.len()].copy_from_slice(tail);
    pad[tail.len()] = 0x80;
    let total_bits = total_bytes.wrapping_mul(8);
    let pad_len = if tail.len() + 1 + 8 <= 64 { 64 } else { 128 };
    pad[pad_len - 8..pad_len].copy_from_slice(&total_bits.to_be_bytes());
    let mut off = 0usize;
    while off < pad_len {
        let blk: &[u8; 64] = pad[off..off + 64].try_into().expect("64 bytes");
        compress_scalar(&mut state, blk);
        off += 64;
    }
    state_to_bytes(state)
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn state_to_bytes(state: [u32; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, word) in state.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

#[derive(Clone)]
enum FastShaBackend {
    #[cfg(target_arch = "x86_64")]
    Avx2Bmi2 {
        state: [u32; 8],
        total_bytes: u64,
        rem: [u8; 64],
        rem_len: usize,
    },
    Native(Sha256),
}

/// Zero-copy streaming FIPS 180-4 SHA-256 hasher that dispatches to hardware
/// SHA-NI (via `sha2`) on Zen 3+/Ice Lake+ or AVX2+BMI2 2-block compression on
/// non-SHA-NI x86_64 CPUs, with portable scalar fallback.
#[derive(Clone)]
pub struct FastSha256 {
    backend: FastShaBackend,
}

impl Default for FastSha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl FastSha256 {
    #[inline]
    pub fn new() -> Self {
        #[cfg(target_arch = "x86_64")]
        let backend = if use_avx2_bmi2_single() {
            FastShaBackend::Avx2Bmi2 {
                state: SHA256_IV,
                total_bytes: 0,
                rem: [0u8; 64],
                rem_len: 0,
            }
        } else {
            FastShaBackend::Native(Sha256::new())
        };
        #[cfg(not(target_arch = "x86_64"))]
        let backend = FastShaBackend::Native(Sha256::new());
        Self { backend }
    }

    #[inline]
    pub fn digest(bytes: &[u8]) -> [u8; 32] {
        #[cfg(target_arch = "x86_64")]
        if use_avx2_bmi2_single() {
            // SAFETY: `use_avx2_bmi2_single()` checked AVX2+BMI1+BMI2 at runtime.
            return unsafe { finish_avx2_bmi2_from_state(SHA256_IV, bytes, bytes.len() as u64) };
        }
        Sha256::digest(bytes).into()
    }

    #[inline]
    pub fn update(&mut self, mut bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        match &mut self.backend {
            #[cfg(target_arch = "x86_64")]
            FastShaBackend::Avx2Bmi2 {
                state,
                total_bytes,
                rem,
                rem_len,
            } => {
                *total_bytes = total_bytes.wrapping_add(bytes.len() as u64);
                if *rem_len > 0 {
                    let take = (64 - *rem_len).min(bytes.len());
                    rem[*rem_len..*rem_len + take].copy_from_slice(&bytes[..take]);
                    *rem_len += take;
                    bytes = &bytes[take..];
                    if *rem_len == 64 {
                        // SAFETY: `Avx2Bmi2` is only built when AVX2+BMI1+BMI2 are available.
                        unsafe { sha256_compress_1block_bmi2(state, rem) };
                        *rem_len = 0;
                    }
                }
                let full = bytes.len() & !63usize;
                if full > 0 {
                    // SAFETY: `Avx2Bmi2` is only built when AVX2+BMI1+BMI2 are available
                    // and `full` is a multiple of 64 within `bytes`.
                    unsafe { sha256_compress_blocks_avx2_bmi2(state, &bytes[..full]) };
                    bytes = &bytes[full..];
                }
                if !bytes.is_empty() {
                    rem[..bytes.len()].copy_from_slice(bytes);
                    *rem_len = bytes.len();
                }
            }
            FastShaBackend::Native(h) => h.update(bytes),
        }
    }

    #[inline]
    pub fn finalize(self) -> [u8; 32] {
        match self.backend {
            #[cfg(target_arch = "x86_64")]
            FastShaBackend::Avx2Bmi2 {
                state,
                total_bytes,
                rem,
                rem_len,
            } => {
                // SAFETY: `Avx2Bmi2` is only built when AVX2+BMI1+BMI2 are available.
                unsafe { finish_avx2_bmi2_from_state(state, &rem[..rem_len], total_bytes) }
            }
            FastShaBackend::Native(h) => h.finalize().into(),
        }
    }
}

/// Hash a slice of independent byte chunks on the calling thread, using 8-way
/// AVX2 multi-buffer SHA-256 on non-SHA-NI AVX2 CPUs whenever a sub-batch has
/// `>= 4` chunks (where 8-way AVX2's ~1.0+ GB/s/core beats sequential
/// single-stream AVX2+BMI2), and [`FastSha256::digest`] (SHA-NI on Zen 3+ or
/// AVX2+BMI2) otherwise.
pub(super) fn sha256_chunks_serial(chunks: &[&[u8]], out: &mut [[u8; 32]]) {
    debug_assert_eq!(chunks.len(), out.len());
    #[cfg(target_arch = "x86_64")]
    if chunks.len() >= 4 && use_avx2_multibuffer() {
        let mut off = 0usize;
        while off < chunks.len() {
            let take = (chunks.len() - off).min(8);
            if take >= 4 {
                // SAFETY: `use_avx2_multibuffer()` verified AVX2 at runtime,
                // `take` is in `4..=8`, and both slices have length `take`.
                unsafe {
                    sha256_batch8_avx2(&chunks[off..off + take], &mut out[off..off + take]);
                }
            } else {
                for i in off..off + take {
                    out[i] = FastSha256::digest(chunks[i]);
                }
            }
            off += take;
        }
        return;
    }
    for (src, dst) in chunks.iter().zip(out.iter_mut()) {
        *dst = FastSha256::digest(src);
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
pub(super) fn force_avx2_batch8_for_test(chunks: &[&[u8]]) -> Vec<[u8; 32]> {
    let mut out = vec![[0u8; 32]; chunks.len()];
    if std::is_x86_feature_detected!("avx2") {
        let mut off = 0usize;
        while off < chunks.len() {
            let take = (chunks.len() - off).min(8);
            // SAFETY: `avx2` verified above and `1 <= take <= 8`.
            unsafe {
                sha256_batch8_avx2(&chunks[off..off + take], &mut out[off..off + take]);
            }
            off += take;
        }
    } else {
        for (src, dst) in chunks.iter().zip(out.iter_mut()) {
            *dst = Sha256::digest(src).into();
        }
    }
    out
}

#[cfg(all(test, target_arch = "x86_64"))]
pub(super) fn force_avx2_bmi2_stream_for_test(chunks: &[&[u8]]) -> [u8; 32] {
    if std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("bmi1")
        && std::is_x86_feature_detected!("bmi2")
    {
        let mut h = FastSha256 {
            backend: FastShaBackend::Avx2Bmi2 {
                state: SHA256_IV,
                total_bytes: 0,
                rem: [0u8; 64],
                rem_len: 0,
            },
        };
        for c in chunks {
            h.update(c);
        }
        h.finalize()
    } else {
        let mut h = Sha256::new();
        for c in chunks {
            h.update(c);
        }
        h.finalize().into()
    }
}
